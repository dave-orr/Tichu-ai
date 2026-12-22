"""The dnet training loop: self-play on the CPU, training on the GPU, overlapped.

    python train/dnet/loop.py --dir runs/dnet --chunks 200

Each chunk:

1. `tichu dselfplay` plays --chunk-rounds rounds with the current player
   net (randomly initialised for the first chunk), writing
   chunks/cNNNNN.rec/.opt. Mixed in: 5% of rounds have one seat played by
   h2, 3% a whole team; once pool/ has older players, 15% of rounds have
   one team played by one of them. Exploration: random moves 4% of the time,
   falling to 1% over 100 chunks (evaluation plays the top move); Grand and
   Small Tichu calls the net declines are forced 3% of the time, and calls
   it wants dropped 10%; h2 makes a seat's whole pass 8% of the time
   (falling to 1.5% over 100 chunks), else h2 picks its partner card 15% of
   the time. The next chunk's self-play starts as soon
   as this one is written, so the CPU plays while the GPU trains (the actor
   is one chunk behind, as in train/dmc.py).
2. On the fresh chunk only (--window 1), one pass, in order: the critic
   (on half the records, --critic-frac); the teacher (1024 wide; call head
   on the critic); the player (call head on the critic, distilled from the
   teacher); the deal sampler. The critic and the move scores learn
   lambda-returns (--lam 0.93 per decision, over all four seats' turns,
   sign flipped across teams) bootstrapped from the critic of the chunk
   before; the player's side tasks (hidden cards, bombs, first out, double
   win) have weight 1 (--aux).
3. current/{player,critic,sampler}.dnet are replaced (atomically), so
   `dnet:DIR/current/player.dnet` and `dsearch:DIR/current` always work.
4. Every --snap-every chunks the player is kept in pool/ (the older
   opponents). Every --eval-every chunks: `tichu arena` of the player against h2, and
   of the search bot against the player; the models are kept in snaps/.

--pg switches the player to actor-critic: self-play samples moves from
softmax(scores) (no random moves), and the move scores are trained as a
policy, PPO-clipped, on advantages (lambda-return minus the previous
critic's value, from the all-hands critic) with an entropy bonus of 0.04
falling to 0.01 over 200 chunks. It also turns off the h2 mixing and
imitation (their flags turn them back on). Evaluation plays the top move.

--lr START END lowers the learning rate linearly over --lr-chunks;
--eval-vs BOT adds fixed opponents to the evaluation.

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

import numpy as np
import torch

from common import Buffer, chunk_prefixes, device_of
from models import export, load_checkpoint, n_params, objective_of, save_checkpoint, write_atomic
from train import DEFAULTS, critic_values, lambda_returns, load_or_build, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunks", type=int, default=100, help="stop after this many chunks")
    ap.add_argument("--chunk-rounds", type=int, default=10000)
    ap.add_argument("--window", type=int, default=1, help="train on the newest N chunks (1: fresh data only)")
    ap.add_argument("--keep-chunks", action="store_true", help="keep chunk files that left the window")
    ap.add_argument("--replay", type=float, default=1.0, help="training samples per new record, per model (1: one pass)")
    ap.add_argument("--critic-frac", type=float, default=0.5, help="the critic trains on this share of the new records")
    ap.add_argument("--lam", type=float, default=0.93,
                    help="value targets: lambda-return per decision, bootstrapped from the last critic (1: final margin)")
    ap.add_argument("--objective", choices=["margin", "winprob"], default="margin",
                    help="what the values are: the round margin, or the change in the chance of winning the game "
                         "(winprob.py; in thousandths of a game). Changing it in a run "
                         "retrains only the critic for one chunk, on the new outcomes, before the player follows")
    ap.add_argument("--aux", type=float, default=1.0, help="weight of the player's side tasks")
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--sampler-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, nargs="+", default=[2e-4], metavar="LR",
                    help="learning rate: START [END], falling linearly over --lr-chunks")
    ap.add_argument("--lr-chunks", type=int, default=1000)
    ap.add_argument("--sampler-every", type=int, default=1, help="train the sampler every N chunks")
    ap.add_argument("--no-teacher", action="store_true", help="train the player directly, no 1024-wide teacher")
    ap.add_argument("--pg", action="store_true",
                    help="actor-critic: the player is a policy, sampled in self-play and trained on the critic's "
                         "advantages with an entropy bonus; no random moves, h2 seats, h2 passes or imitation "
                         "unless their flags are given")
    ap.add_argument("--entropy", type=float, nargs="+", default=[0.04, 0.01], metavar="W",
                    help="--pg: entropy bonus START [END], falling linearly over --entropy-chunks")
    ap.add_argument("--entropy-chunks", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=1.0, help="--pg: self-play samples softmax(scores / T)")
    ap.add_argument("--bc", type=float, default=None, help="weight of imitating the warm-up chunks' h2 choices")
    ap.add_argument("--explore", type=float, nargs="+", default=None, metavar="RATE",
                    help="random-move rate: START [END], falling linearly over --explore-chunks")
    ap.add_argument("--explore-chunks", type=int, default=100)
    ap.add_argument("--call-explore", type=float, default=0.1, help="drop a call the net wants")
    ap.add_argument("--force-grand", type=float, default=0.03, help="force a Grand the net declined")
    ap.add_argument("--force-small", type=float, default=0.03, help="force a Small Tichu the net declined")
    ap.add_argument("--h2-partner", type=float, default=None, help="rounds with one seat played by h2")
    ap.add_argument("--h2-opponents", type=float, default=None, help="rounds with one team played by h2")
    ap.add_argument("--rule-pass", type=float, nargs=2, default=None, metavar=("START", "END"),
                    help="share of passes made by h2, falling linearly from START to END over --rule-pass-chunks")
    ap.add_argument("--rule-pass-chunks", type=int, default=100)
    ap.add_argument("--rule-partner-card", type=float, default=None, help="else h2 picks the partner card")
    ap.add_argument("--snap-every", type=int, default=10, help="keep the player in pool/ every N chunks")
    ap.add_argument("--pool-prob", type=float, default=0.15, help="rounds where one team is an older player from pool/")
    ap.add_argument("--pool-size", type=int, default=8, help="older players drawn from pool/ per chunk")
    ap.add_argument("--actor0", default="random", help="first chunk's actor: random (a fresh net) or a bot (h2)")
    ap.add_argument("--init-dir", help="start from another run's ckpt/ (e.g. a finished run)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-rounds", type=int, default=2000)
    ap.add_argument("--eval-search-rounds", type=int, default=200)
    ap.add_argument("--eval-vs", nargs="+", default=[], metavar="BOT",
                    help="also play the player against these bots (--eval-rounds deals each)")
    ap.add_argument("--eval-games", type=int, default=0,
                    help="also play full games to 1000 (duplicate pairs) against h2 and each --eval-vs bot, "
                         "logging the game win rate: what --objective winprob optimises")
    ap.add_argument("--seed-base", type=int, default=1000,
                    help="chunk i's deals use seed SEED_BASE + i (a run started with --init-dir wants fresh deals)")
    ap.add_argument("--threads", type=int, default=0, help="self-play threads (default: all)")
    ap.add_argument("--tichu", default=None, help="the tichu binary (default target/release/tichu)")
    ap.add_argument("--device")
    ap.add_argument("--small", action="store_true", help="tiny models, for a smoke test")
    a = ap.parse_args()
    # Defaults that differ between the two recipes (DMC with h2 mixed in, or --pg).
    for k, dmc, pg in [("bc", 0.5, 0.0), ("explore", [0.04, 0.01], [0.0]), ("h2_partner", 0.05, 0.0),
                       ("h2_opponents", 0.03, 0.0), ("rule_pass", [0.08, 0.015], [0.0, 0.0]),
                       ("rule_partner_card", 0.15, 0.0)]:
        if getattr(a, k) is None:
            setattr(a, k, pg if a.pg else dmc)

    dev = device_of(a.device)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    tichu = a.tichu or os.path.join(root, "target", "release", "tichu" + (".exe" if os.name == "nt" else ""))
    d = a.dir
    for sub in ("chunks", "ckpt", "current", "snaps", "pool"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    if a.init_dir and not os.path.exists(os.path.join(d, "ckpt", "player.pt")):
        for f in os.listdir(os.path.join(a.init_dir, "ckpt")):
            shutil.copy(os.path.join(a.init_dir, "ckpt", f), os.path.join(d, "ckpt", f))
    # The arena prints ± and −: keep them readable in console.txt (a cp1252
    # pipe on Windows) and in log.txt.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logf = open(os.path.join(d, "log.txt"), "a", encoding="utf-8")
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
        e0, e1 = a.explore[0], a.explore[-1]
        explore = e0 + (e1 - e0) * min(1.0, i / max(1, a.explore_chunks))
        pool = sorted(glob.glob(os.path.join(d, "pool", "*.dnet")))
        if len(pool) > a.pool_size:
            pool = random.Random(i).sample(pool, a.pool_size)
        args = [tichu, "dselfplay", "--actor", actor, "--rounds", str(a.chunk_rounds), "--out", out + ".part",
                "--explore", f"{explore:.4f}", "--call-explore", str(a.call_explore), "--seed", str(a.seed_base + i),
                "--force-grand", str(a.force_grand), "--force-small", str(a.force_small),
                "--h2-partner", str(a.h2_partner), "--h2-opponents", str(a.h2_opponents),
                "--rule-pass", f"{rule_pass:.4f}", "--rule-partner-card", str(a.rule_partner_card)]
        if a.pg:
            args += ["--temperature", str(a.temperature)]
        if pool and a.pool_prob > 0:
            args += ["--pool", ",".join(pool), "--pool-prob", str(a.pool_prob)]
        if a.threads:
            args += ["--threads", str(a.threads)]
        log(f"chunk {i}: self-play ({actor})")
        return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace"), out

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

    # Chunks past the last finished one may be cut short (a crash or power
    # loss mid-write): play them again.
    for p in glob.glob(os.path.join(d, "chunks", "c*")):
        m = re.match(r"c(\d+)\.", os.path.basename(p))
        if m and int(m.group(1)) >= done:
            os.remove(p)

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
        buf.set_objective(a.objective)
        new = len(Buffer.load(prefixes[-1:]))
        steps = min(a.max_steps, max(10, math.ceil(a.replay * new / a.batch)))
        c_steps = min(a.max_steps, max(10, math.ceil(a.critic_frac * a.replay * new / a.batch)))
        log(f"chunk {i}: training on {len(buf)} records ({len(prefixes)} chunks), {steps} steps per model, "
            f"{c_steps} for the critic")
        result = dict(chunk=i, records=len(buf), objective=a.objective)
        # A critic that learned the other objective: its values are in other
        # units, so this chunk retrains it on the real outcomes alone, on
        # every record, and leaves the player as it is.
        switching = False
        if os.path.exists(ck("critic")):
            # Values, bootstrapped targets and advantages from the critic as it was before this chunk.
            old = load_checkpoint(ck("critic"), dev)[0]
            if objective_of(old) != a.objective:
                switching = True
                log(f"  the critic learned {objective_of(old)}: retraining it on {a.objective} only, this chunk")
                c_steps = steps
            else:
                buf.value = critic_values(old, buf, dev)
                if a.lam < 1:
                    buf.target = lambda_returns(buf.value, buf.recs, a.lam, buf.final)
                    log(f"  lambda-returns (lam {a.lam}): mean |target - outcome| "
                        f"{np.abs(buf.target - buf.final).mean():.1f}")
            del old
        result["switching"] = switching
        e0, e1 = a.entropy[0], a.entropy[-1]
        ent = e0 + (e1 - e0) * min(1.0, i / max(1, a.entropy_chunks))
        lr = a.lr[0] + (a.lr[-1] - a.lr[0]) * min(1.0, i / max(1, a.lr_chunks))
        result["lr"] = lr
        pextra = dict(bc=a.bc, aux_w=a.aux, pg=a.pg, entropy=ent)

        def fit(what, kind_ckpt, extra=None, bs=a.batch, n=steps):
            model, opt = load_or_build(what, ck(kind_ckpt), dev, cfgs[what])
            if what == "critic":
                model.objective = a.objective
            model, opt, rep = train(what, model, buf, n, bs, lr, opt, dev, log=log, extra=extra or {})
            save_checkpoint(model, opt, ck(kind_ckpt))
            result[what] = rep
            return model

        critic = fit("critic", "critic", n=c_steps).eval()
        export(critic, cur("critic"))
        teacher = None
        if not a.no_teacher and not switching:
            teacher = fit("teacher", "teacher", dict(pextra, critic=critic)).eval()
        extra = dict(pextra, critic=critic)
        if teacher is not None:
            extra["teacher"] = teacher
        if not switching:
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
                              *[(f"dnet:{snap}/player.dnet", b, a.eval_rounds) for b in a.eval_vs],
                              (f"dsearch:{snap}", f"dnet:{snap}/player.dnet", a.eval_search_rounds)]:
                if n <= 0:
                    continue
                out = subprocess.run([tichu, "arena", x, y, "--rounds", str(n), "--seed", "77"],
                                     capture_output=True, text=True, encoding="utf-8", errors="replace")
                m = re.search(r"margin per deal \(.*\): ([-+0-9.]+) ± ([0-9.]+)", out.stdout)
                log(f"  eval {x} vs {y}: " + (f"{m.group(1)} ± {m.group(2)} over {n} deals" if m else out.stdout + out.stderr))
                if m:
                    result.setdefault("eval", {})[f"{x.split(':')[0]} vs {y.split(':')[0]}"] = [float(m.group(1)), float(m.group(2)), n]
            for b in ["h2", *a.eval_vs] if a.eval_games > 0 else []:
                x = f"dnet:{snap}/player.dnet"
                out = subprocess.run([tichu, "arena", x, b, "--games", str(a.eval_games), "--seed", "77"],
                                     capture_output=True, text=True, encoding="utf-8", errors="replace")
                m = re.search(r"game win rate for .*: ([0-9.]+)% ± ([0-9.]+)", out.stdout)
                log(f"  eval games {x} vs {b}: " + (f"wins {m.group(1)}% ± {m.group(2)} over {a.eval_games} game pairs"
                                                    if m else out.stdout + out.stderr))
                if m:
                    result.setdefault("eval_games", {})[f"dnet vs {b.split(':')[0]}"] = [float(m.group(1)), float(m.group(2)), a.eval_games]
        jl(**result)
        write_atomic(state_path, lambda f: f.write(json.dumps(dict(chunk=i)).encode()))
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
