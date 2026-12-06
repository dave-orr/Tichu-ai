"""The dnet training loop: self-play on the CPU, training on the GPU, overlapped.

    python train/dnet/loop.py --dir runs/dnet --chunks 200

Each chunk:

1. `tichu dselfplay` plays --chunk-rounds rounds with the current player
   net (randomly initialised for the first chunk), writing
   chunks/cNNNNN.rec/.opt. Mixed in: 5% of rounds have one seat played by
   h2, 3% a whole team; once pool/ has older players, 15% of rounds have
   one team played by one of them. Exploration: 3% random moves; Grand and
   Small Tichu calls the net declines are forced 3% of the time, and calls
   it wants dropped 10%; h2 makes a seat's whole pass 8% of the time
   (falling to 1.5% over 100 chunks), else h2 picks its partner card 15% of
   the time. The next chunk's self-play starts as soon
   as this one is written, so the CPU plays while the GPU trains (the actor
   is one chunk behind, as in train/dmc.py).
2. On the newest --window chunks, in order: the critic; the teacher (1024
   wide; call head on the critic); the player (call head on the critic,
   distilled from the teacher); the deal sampler. Each takes about
   --replay samples per new record.
3. current/{player,critic,sampler}.dnet are replaced (atomically), so
   `dnet:DIR/current/player.dnet` and `dsearch:DIR/current` always work.
4. Every --snap-every chunks the player is kept in pool/ (the older
   opponents). Every --eval-every chunks: `tichu arena` of the player against h2, and
   of the search bot against the player; the models are kept in snaps/.

Stop it any time; re-running the same command resumes after the last
finished chunk. Logs: log.txt, log.jsonl.
"""

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from common import Buffer, chunk_prefixes, device_of
from models import export, load_checkpoint, n_params, save_checkpoint
from train import DEFAULTS, load_or_build, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunks", type=int, default=100, help="stop after this many chunks")
    ap.add_argument("--chunk-rounds", type=int, default=10000)
    ap.add_argument("--window", type=int, default=4, help="train on the newest N chunks")
    ap.add_argument("--keep-chunks", action="store_true", help="keep chunk files that left the window")
    ap.add_argument("--replay", type=float, default=2.0, help="training samples per new record, per model")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--sampler-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sampler-every", type=int, default=1, help="train the sampler every N chunks")
    ap.add_argument("--no-teacher", action="store_true", help="train the player directly, no 1024-wide teacher")
    ap.add_argument("--bc", type=float, default=0.5, help="weight of imitating the warm-up chunks' h2 choices")
    ap.add_argument("--explore", type=float, default=0.03)
    ap.add_argument("--call-explore", type=float, default=0.1, help="drop a call the net wants")
    ap.add_argument("--force-grand", type=float, default=0.03, help="force a Grand the net declined")
    ap.add_argument("--force-small", type=float, default=0.03, help="force a Small Tichu the net declined")
    ap.add_argument("--h2-partner", type=float, default=0.05, help="rounds with one seat played by h2")
    ap.add_argument("--h2-opponents", type=float, default=0.03, help="rounds with one team played by h2")
    ap.add_argument("--rule-pass", type=float, nargs=2, default=[0.08, 0.015], metavar=("START", "END"),
                    help="share of passes made by h2, falling linearly from START to END over --rule-pass-chunks")
    ap.add_argument("--rule-pass-chunks", type=int, default=100)
    ap.add_argument("--rule-partner-card", type=float, default=0.15, help="else h2 picks the partner card")
    ap.add_argument("--snap-every", type=int, default=10, help="keep the player in pool/ every N chunks")
    ap.add_argument("--pool-prob", type=float, default=0.15, help="rounds where one team is an older player from pool/")
    ap.add_argument("--pool-size", type=int, default=8, help="older players drawn from pool/ per chunk")
    ap.add_argument("--actor0", default="random", help="first chunk's actor: random (a fresh net) or a bot (h2)")
    ap.add_argument("--init-dir", help="start from another run's ckpt/ (e.g. a finished run)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-rounds", type=int, default=2000)
    ap.add_argument("--eval-search-rounds", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0, help="self-play threads (default: all)")
    ap.add_argument("--tichu", default=None, help="the tichu binary (default target/release/tichu)")
    ap.add_argument("--device")
    ap.add_argument("--small", action="store_true", help="tiny models, for a smoke test")
    a = ap.parse_args()

    dev = device_of(a.device)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tichu = a.tichu or os.path.join(root, "target", "release", "tichu" + (".exe" if os.name == "nt" else ""))
    d = a.dir
    for sub in ("chunks", "ckpt", "current", "snaps", "pool"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    if a.init_dir and not os.path.exists(os.path.join(d, "ckpt", "player.pt")):
        for f in os.listdir(os.path.join(a.init_dir, "ckpt")):
            shutil.copy(os.path.join(a.init_dir, "ckpt", f), os.path.join(d, "ckpt", f))
    logf = open(os.path.join(d, "log.txt"), "a")
    jlog = open(os.path.join(d, "log.jsonl"), "a")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def jl(**kw):
        jlog.write(json.dumps(kw) + "\n")
        jlog.flush()

    cfgs = {k: dict(v) for k, v in DEFAULTS.items()}
    if a.small:
        cfgs = {"player": dict(width=64, blocks=2, move_hidden=64), "teacher": dict(width=96, blocks=2, move_hidden=64),
                "critic": dict(width=64, blocks=2), "sampler": dict(width=64, blocks=2, qwidth=64, qblocks=1, tok_hidden=16)}

    ck = lambda k: os.path.join(d, "ckpt", f"{k}.pt")
    cur = lambda k: os.path.join(d, "current", f"{k}.dnet")
    chunk_path = lambda i: os.path.join(d, "chunks", f"c{i:05d}")

    # Export whatever checkpoints exist (a resumed or --init-dir run).
    for k in ("player", "critic", "sampler"):
        if os.path.exists(ck(k)) and not os.path.exists(cur(k)):
            export(load_checkpoint(ck(k), "cpu")[0], cur(k))

    if a.actor0 == "random" and not os.path.exists(cur("player")):
        # Self-play from random weights (the call head starts at -50 points).
        model = load_or_build("player", None, "cpu", cfgs["player"])[0]
        save_checkpoint(model, None, ck("player"))
        export(model, cur("player"))
        log("chunk 0 starts from a randomly initialised player")

    def selfplay(i):
        out = chunk_path(i)
        actor = f"dnet:{cur('player')}" if os.path.exists(cur("player")) else a.actor0
        frac = min(1.0, i / max(1, a.rule_pass_chunks))
        rule_pass = a.rule_pass[0] + (a.rule_pass[1] - a.rule_pass[0]) * frac
        pool = sorted(glob.glob(os.path.join(d, "pool", "*.dnet")))
        if len(pool) > a.pool_size:
            pool = random.Random(i).sample(pool, a.pool_size)
        args = [tichu, "dselfplay", "--actor", actor, "--rounds", str(a.chunk_rounds), "--out", out + ".part",
                "--explore", str(a.explore), "--call-explore", str(a.call_explore), "--seed", str(1000 + i),
                "--force-grand", str(a.force_grand), "--force-small", str(a.force_small),
                "--h2-partner", str(a.h2_partner), "--h2-opponents", str(a.h2_opponents),
                "--rule-pass", f"{rule_pass:.4f}", "--rule-partner-card", str(a.rule_partner_card)]
        if pool and a.pool_prob > 0:
            args += ["--pool", ",".join(pool), "--pool-prob", str(a.pool_prob)]
        if a.threads:
            args += ["--threads", str(a.threads)]
        log(f"chunk {i}: self-play ({actor})")
        return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), out

    def finish(p, out):
        text = p.communicate()[0]
        if p.returncode != 0:
            raise SystemExit(f"self-play failed:\n{text}")
        for ext in (".rec", ".opt"):
            os.replace(out + ".part" + ext, out + ext)
        log("  " + text.strip().splitlines()[-1])

    state_path = os.path.join(d, "state.json")
    done = json.load(open(state_path))["chunk"] + 1 if os.path.exists(state_path) else 0
    if done >= a.chunks:
        log(f"already ran {done} chunks")
        return

    running = None
    i = done
    if not os.path.exists(chunk_path(i) + ".rec"):
        running = selfplay(i)
    while i < a.chunks:
        if running:
            finish(*running)
            running = None
        # Start the next chunk's self-play now, with the current models.
        if i + 1 < a.chunks and not os.path.exists(chunk_path(i + 1) + ".rec"):
            running = selfplay(i + 1)
        t0 = time.time()
        prefixes = [p for p in chunk_prefixes(os.path.join(d, "chunks")) if int(re.search(r"c(\d+)$", p).group(1)) <= i]
        prefixes = prefixes[-a.window:]
        buf = Buffer.load(prefixes)
        new = len(Buffer.load(prefixes[-1:]))
        steps = min(a.max_steps, max(10, math.ceil(a.replay * new / a.batch)))
        log(f"chunk {i}: training on {len(buf)} records ({len(prefixes)} chunks), {steps} steps per model")
        result = dict(chunk=i, records=len(buf))

        def fit(what, kind_ckpt, extra=None, bs=a.batch, n=steps):
            model, opt = load_or_build(what, ck(kind_ckpt), dev, cfgs[what])
            model, opt, rep = train(what, model, buf, n, bs, a.lr, opt, dev, log=log, extra=extra or {})
            save_checkpoint(model, opt, ck(kind_ckpt))
            result[what] = rep
            return model

        critic = fit("critic", "critic").eval()
        export(critic, cur("critic"))
        teacher = None
        if not a.no_teacher:
            teacher = fit("teacher", "teacher", dict(critic=critic, bc=a.bc)).eval()
        extra = dict(critic=critic, bc=a.bc)
        if teacher is not None:
            extra["teacher"] = teacher
        player = fit("player", "player", extra)
        export(player, cur("player"))
        if i % a.sampler_every == 0:
            n_s = min(a.max_steps, max(10, math.ceil(a.replay * new / a.batch)))
            sampler = fit("sampler", "sampler", bs=a.sampler_batch, n=n_s)
            export(sampler, cur("sampler"))
        log(f"chunk {i}: trained in {time.time() - t0:.0f}s")
        if a.snap_every and (i + 1) % a.snap_every == 0:
            shutil.copy(cur("player"), os.path.join(d, "pool", f"p{i:05d}.dnet"))
            log(f"  kept the player as pool/p{i:05d}.dnet")

        if a.eval_every and (i + 1) % a.eval_every == 0:
            snap = os.path.join(d, "snaps", f"{i:05d}")
            os.makedirs(snap, exist_ok=True)
            for k in ("player", "critic", "sampler"):
                if os.path.exists(cur(k)):
                    shutil.copy(cur(k), os.path.join(snap, f"{k}.dnet"))
            for (x, y, n) in [(f"dnet:{snap}/player.dnet", "h2", a.eval_rounds),
                              (f"dsearch:{snap}", f"dnet:{snap}/player.dnet", a.eval_search_rounds)]:
                if n <= 0:
                    continue
                out = subprocess.run([tichu, "arena", x, y, "--rounds", str(n), "--seed", "77"],
                                     capture_output=True, text=True)
                m = re.search(r"margin per deal \(.*\): ([-+0-9.]+) ± ([0-9.]+)", out.stdout)
                log(f"  eval {x} vs {y}: " + (f"{m.group(1)} ± {m.group(2)} over {n} deals" if m else out.stdout + out.stderr))
                if m:
                    result.setdefault("eval", {})[f"{x.split(':')[0]} vs {y.split(':')[0]}"] = [float(m.group(1)), float(m.group(2)), n]
        jl(**result)
        json.dump(dict(chunk=i), open(state_path, "w"))
        if not a.keep_chunks:
            all_p = chunk_prefixes(os.path.join(d, "chunks"))
            keep = set(prefixes)
            for p in all_p:
                if p not in keep and int(re.search(r"c(\d+)$", p).group(1)) < i - a.window:
                    for ext in (".rec", ".opt"):
                        if os.path.exists(p + ext):
                            os.remove(p + ext)
        i += 1
    if running:
        running[0].kill()


if __name__ == "__main__":
    main()
