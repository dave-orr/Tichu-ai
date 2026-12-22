"""Train the dnet models on `tichu dselfplay` records.

    python train/dnet/train.py critic  --data runs/d/chunks --steps 2000 --out runs/d/critic.pt --export runs/d/current/critic.dnet
    python train/dnet/train.py teacher --data runs/d/chunks --critic runs/d/critic.pt --out runs/d/teacher.pt
    python train/dnet/train.py player  --data runs/d/chunks --critic runs/d/critic.pt --teacher runs/d/teacher.pt \
        --out runs/d/player.pt --export runs/d/current/player.dnet
    python train/dnet/train.py sampler --data runs/d/chunks --out runs/d/sampler.pt --export runs/d/current/sampler.dnet

What each learns (all from the same records):

- critic: the value (61 bins, -600..600, two-hot) from the mover's view plus
  the other three hands; on call decisions also the value under the choice
  made (calling / not calling), and who went out first, and a double win.
  The value is the round's final margin, or with --lam < 1 and a critic to
  bootstrap from, the lambda-return over every recorded decision of the
  round, all four seats in turn, the sign flipped across teams
  (`lambda_returns`).
- teacher / player: move scores regress onto the same value (the played
  option's score, in units of 100 points);
  the call head onto the critic's value of calling minus not calling; aux
  heads (round value, first out, double win, who holds a bomb) and who holds
  each hidden card. On records chosen by a rule bot (the h2 warm-up
  chunks) the scores also imitate its choice (--bc). The player also matches the teacher's scores on every
  option (distillation) when --teacher is given. The teacher is the same
  net, 1024 wide.
- sampler: teacher-forced, the real holder of each hidden card and the real
  rank of each pass between the other seats, question by question.
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (GRAND, MAX_Q, Q_OUT, SMALL, STATE_DIM, VALUE_BINS, Buffer, answer_embedding_index, bin_centres,
                    chunk_prefixes, device_of, gather_options, mover_seat, sampler_arrays, unpack, value_bin)
from models import Critic, Player, Sampler, build, export, load_checkpoint, n_params, objective_of, save_checkpoint

DEFAULTS = {
    "player": dict(width=512, blocks=8, move_hidden=256),
    "teacher": dict(width=1024, blocks=8, move_hidden=256),
    "critic": dict(width=512, blocks=8),
    "sampler": dict(width=1024, blocks=8, qwidth=512, qblocks=4, tok_hidden=128),
}


def expected_value(logits):
    p = torch.softmax(logits.float(), -1)
    return (p * bin_centres(logits.device)).sum(-1)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def two_hot_ce(logits, target):
    """Cross-entropy of value logits against a point value spread over its two nearest bins."""
    pos = ((target + 600.0) / 20.0).clamp(0, VALUE_BINS - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=VALUE_BINS - 1)
    w = pos - lo.float()
    lp = F.log_softmax(logits.float(), -1)
    return -((1 - w) * lp.gather(1, lo[:, None])[:, 0] + w * lp.gather(1, hi[:, None])[:, 0]).mean()


def critic_input(r, dev):
    return torch.cat([unpack(r["state"], dev), unpack(r["crit"], dev)], 1)


def critic_loss(model, buf, idx, dev, stats=None):
    r = buf.recs[idx]
    v, e = model(critic_input(r, dev))
    tgt = torch.from_numpy(buf.target[idx]).to(dev)
    loss = two_hot_ce(v, tgt)
    call = torch.from_numpy(r["kind"] <= SMALL).to(dev)
    if call.any():
        called = torch.from_numpy(r["chosen"] == 1).to(dev)
        logits = torch.where(called[:, None], e[:, :VALUE_BINS], e[:, VALUE_BINS:2 * VALUE_BINS])
        loss = loss + two_hot_ce(logits[call], tgt[call])
    first = torch.from_numpy(r["first"].astype(np.int64)).to(dev)
    double = torch.from_numpy(r["double"].astype(np.int64)).to(dev)
    loss = loss + 0.2 * F.cross_entropy(e[:, 122:126].float(), first) + 0.2 * F.cross_entropy(e[:, 126:129].float(), double)
    if stats is not None:
        stats["ev"].append(expected_value(v).detach().cpu())
        stats["m"].append(tgt.cpu())
    return loss


@torch.no_grad()
def critic_values(critic, buf, dev, bs=4096):
    """The critic's expected value (points, mover's view) of every record."""
    critic.eval()
    out = np.zeros(len(buf), dtype=np.float32)
    for s in range(0, len(buf), bs):
        r = buf.recs[s:s + bs]
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            v, _ = critic(critic_input(r, dev))
        out[s:s + bs] = expected_value(v).cpu().numpy()
    return out


def lambda_returns(values, recs, lam, final=None):
    """TD(lambda) targets over each round's decisions, all seats in turn.

    A round's records are contiguous and in decision order. Going backwards,
    G = margin at the round's last record, else
    G_t = sign * ((1 - lam) * V_{t+1} + lam * G_{t+1}), where sign is -1
    when the next mover is on the other team (values are from the mover's
    view). lam = 1 gives the final margin everywhere. `final` replaces the
    margin (win equity, `Buffer.set_objective`).
    """
    n = len(recs)
    margin = recs["margin"].astype(np.float32) if final is None else np.asarray(final, dtype=np.float32)
    seat = mover_seat(recs).astype(np.int64)
    rnd = recs["round"].astype(np.int64)
    dec = recs["dec"].astype(np.int64)
    last = np.ones(n, dtype=bool)
    last[:-1] = (rnd[1:] != rnd[:-1]) | (dec[1:] <= dec[:-1])
    sign = np.ones(n, dtype=np.float32)
    sign[:-1] = np.where((seat[1:] & 1) == (seat[:-1] & 1), 1.0, -1.0)
    g = margin.copy()
    for i in range(n - 2, -1, -1):
        if not last[i]:
            g[i] = sign[i] * ((1 - lam) * values[i + 1] + lam * g[i + 1])
    return g


def call_targets(critic, buf, idx, dev):
    """Critic's (value if calling - value if not) / 100 for call records."""
    r = buf.recs[idx]
    with torch.no_grad():
        x = torch.cat([unpack(r["state"], dev), unpack(r["crit"], dev)], 1)
        _, e = critic(x)
        return (expected_value(e[:, :VALUE_BINS]) - expected_value(e[:, VALUE_BINS:2 * VALUE_BINS])) / 100.0


def padded(sc, owner, rows, n_rows, dev):
    """Scores of each decision in `rows` as [len(rows), W] logits, padding at -1e4."""
    n = np.bincount(owner, minlength=n_rows)
    first = np.cumsum(n) - n
    width = int(n[rows].max())
    pos = first[rows][:, None] + np.arange(width)[None, :]
    ok = torch.from_numpy(np.arange(width)[None, :] < n[rows][:, None]).to(dev)
    g = sc[torch.from_numpy(np.where(ok.cpu().numpy(), pos, 0)).to(dev)]
    return g.masked_fill(~ok, -1e4), ok


def player_loss(model, buf, idx, dev, critic=None, teacher=None, distill=1.0, bc=0.5, aux_w=1.0, pg=False,
                entropy=0.0, clip=0.2, stats=None):
    """With pg=False, move scores regress onto the value (Deep Monte Carlo).
    With pg=True they are policy logits (actor-critic, PPO-clipped): each
    sampled choice is pushed by its advantage, value target minus the old
    critic's value (`buf.value`), standardised per batch, with an entropy
    bonus; the teacher is distilled by KL instead of MSE."""
    r = buf.recs[idx]
    state = unpack(r["state"], dev)
    trunk = model.trunk(state)
    margin = torch.from_numpy(buf.target[idx] / 100.0).to(dev)
    loss = torch.zeros((), device=dev)
    flat, owner, chosen, move = gather_options(buf, idx)
    if len(flat):
        opts = unpack(flat, dev)
        own = torch.from_numpy(owner).to(dev)
        sc = model.scores(trunk, opts, own).float()
        mv = np.nonzero(move)[0]
        played = sc[torch.from_numpy(chosen[mv]).to(dev)]
        rule = mv[(r["explored"][mv] & 2) != 0]
        net = mv[(r["explored"][mv] & 2) == 0]
        if not pg:
            loss = loss + F.mse_loss(played, margin[torch.from_numpy(mv).to(dev)])
        elif len(net):
            g, ok = padded(sc, owner, net, len(idx), dev)
            lp = F.log_softmax(g, -1)
            tgt = torch.from_numpy(r["chosen"][net].astype(np.int64)).to(dev)
            lp_a = lp.gather(1, tgt[:, None])[:, 0]
            adv = (buf.target[idx[net]] - buf.value[idx[net]]) / 100.0
            adv = torch.from_numpy(((adv - adv.mean()) / (adv.std() + 1e-6)).astype(np.float32)).to(dev)
            ratio = torch.exp(lp_a - torch.from_numpy(r["logp"][net].astype(np.float32)).to(dev))
            surr = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
            ent = -(lp.exp() * lp).masked_fill(~ok, 0).sum(-1)
            loss = loss - surr.mean() - entropy * ent.mean()
            if stats is not None:
                stats["entropy"].append(ent.detach().cpu())
        if bc > 0 and len(rule):
            # Imitate rule-bot choices (the warm-up chunks): cross-entropy of
            # softmax(scores) over each decision's options.
            g, _ = padded(sc, owner, rule, len(idx), dev)
            tgt = torch.from_numpy(r["chosen"][rule].astype(np.int64)).to(dev)
            loss = loss + bc * F.cross_entropy(g, tgt)
        if teacher is not None:
            with torch.no_grad():
                ts = teacher.scores(teacher.trunk(state), opts, own).float()
            if pg and len(mv):
                g, _ = padded(sc, owner, mv, len(idx), dev)
                tg, _ = padded(ts, owner, mv, len(idx), dev)
                loss = loss + distill * F.kl_div(F.log_softmax(g, -1), F.log_softmax(tg, -1), log_target=True,
                                                 reduction="batchmean")
            else:
                loss = loss + distill * F.mse_loss(sc, ts)
        if stats is not None:
            # Did the net's top option match the one played (non-explored)?
            n = np.bincount(owner, minlength=len(idx))
            first = np.cumsum(n) - n
            scn = sc.detach().cpu().numpy()
            for k in mv:
                if r["explored"][k] & 1:
                    continue
                s = scn[first[k]:first[k] + n[k]]
                stats["agree"].append(float(np.argmax(s) == r["chosen"][k]))
            if not pg:
                stats["q"].append(played.detach().cpu())
                stats["qm"].append(margin[torch.from_numpy(mv).to(dev)].cpu())
    call = r["kind"] <= SMALL
    rule_call = call & ((r["explored"] & 2) != 0)
    if bc > 0 and rule_call.any():
        # A rule bot's calls are imitated, not valued: it calls only strong
        # hands, so the critic's call / no-call values on its records are
        # biased towards calling. The gain (units of 100 points) is the logit.
        ci = np.nonzero(rule_call)[0]
        pred = model.call(trunk[torch.from_numpy(ci).to(dev)]).squeeze(-1).float()
        tgt = torch.from_numpy((r["chosen"][ci] == 1).astype(np.float32)).to(dev)
        loss = loss + bc * F.binary_cross_entropy_with_logits(4.0 * pred, tgt)
    net_call = call & ~rule_call
    if critic is not None and net_call.any():
        ci = np.nonzero(net_call)[0]
        tgt = call_targets(critic, buf, idx[ci], dev)
        pred = model.call(trunk[torch.from_numpy(ci).to(dev)]).squeeze(-1).float()
        loss = loss + F.mse_loss(pred, tgt)
        if stats is not None:
            stats["call_pred"].append(pred.detach().cpu())
            stats["call_tgt"].append(tgt.cpu())
    aux = model.aux(trunk).float()
    first = torch.from_numpy(r["first"].astype(np.int64)).to(dev)
    double = torch.from_numpy(r["double"].astype(np.int64)).to(dev)
    bombs = torch.from_numpy(np.unpackbits(r["bombs"][:, None], axis=1, bitorder="little")[:, :3].astype(np.float32)).to(dev)
    # Side tasks (weight aux_w): who goes out first, a double win, who holds a bomb, and below,
    # who holds each hidden card.
    loss = loss + 0.25 * F.mse_loss(aux[:, 0], margin) + aux_w * (F.cross_entropy(aux[:, 1:5], first)
        + F.cross_entropy(aux[:, 5:8], double) + F.binary_cross_entropy_with_logits(aux[:, 8:11], bombs))
    # Who holds each hidden card: the first 56 flags of each hand in the critic block.
    crit = unpack(r["crit"], dev).view(-1, 3, 192)[:, :, :56]  # [B, 3, 56]
    held = crit.sum(1) > 0.5
    if held.any():
        logits = model.hold(trunk).float().view(-1, 3, 56).transpose(1, 2)[held]  # [N, 3]
        tgt = crit.transpose(1, 2)[held].argmax(-1)
        loss = loss + aux_w * F.cross_entropy(logits, tgt)
    return loss


def sampler_loss(model, buf, idx, dev, stats=None):
    r = buf.recs[idx]
    q, a, mask, nq = sampler_arrays(buf, idx)
    valid = np.arange(MAX_Q)[None, :] < nq[:, None]
    q = np.where(valid, q, 0)
    a = np.where(valid, a, 0)
    ctx = model.context(unpack(r["state"], dev), unpack(r["tok"], dev))
    emb = model.aemb(torch.from_numpy(answer_embedding_index(q, a)).to(dev))  # [B, T, Q]
    vt = torch.from_numpy(valid).to(dev)
    emb = emb * vt[..., None]
    acc = torch.cumsum(emb, 1) - emb  # answers before each question
    known = r["known"].astype(np.int64)
    kv = torch.from_numpy(known != 0xFFFF).to(dev)
    kemb = model.aemb(torch.from_numpy(np.where(known != 0xFFFF, known, 0)).to(dev)) * kv[..., None]
    acc = acc + kemb.sum(1, keepdim=True)
    logits = model.steps(ctx, torch.from_numpy(q).to(dev), acc).float()  # [B, T, 20]
    bits = torch.from_numpy(mask.astype(np.int64)).to(dev)
    allowed = ((bits[..., None] >> torch.arange(Q_OUT, device=dev)) & 1).bool()
    logits = logits.masked_fill(~allowed, -1e4)
    at = torch.from_numpy(a.astype(np.int64)).to(dev)
    ce = F.cross_entropy(logits.view(-1, Q_OUT), at.view(-1), reduction="none").view(at.shape)
    loss = (ce * vt).sum() / vt.sum().clamp(min=1)
    if stats is not None:
        stats["nll"].append(float((ce * vt).sum()))
        stats["n"].append(float(vt.sum()))
        hit = (logits.argmax(-1) == at) & vt
        stats["hit"].append(float(hit.sum()))
        # Baseline: uniform over the allowed answers.
        stats["uni"].append(float((torch.log(allowed.sum(-1).clamp(min=1).float()) * vt).sum()))
    return loss


LOSSES = {"critic": critic_loss, "player": player_loss, "teacher": player_loss, "sampler": sampler_loss}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def usable(buf, what):
    if what == "sampler":
        return buf.recs["nq"] > 0
    return np.ones(len(buf), dtype=bool)


def report(what, model, buf, idx, dev, extra, bs=512):
    model.eval()
    stats = {k: [] for k in ["ev", "m", "agree", "q", "qm", "call_pred", "call_tgt", "nll", "n", "hit", "uni", "entropy"]}
    losses = []
    with torch.no_grad():
        for s in range(0, min(len(idx), 20000), bs):
            b = idx[s:s + bs]
            losses.append(float(LOSSES[what](model, buf, b, dev, stats=stats, **extra).detach()))
    model.train()
    out = dict(loss=float(np.mean(losses)) if losses else float("nan"))

    def r2(p, t):
        p, t = torch.cat(p).float(), torch.cat(t).float()
        return float(1 - ((p - t) ** 2).mean() / t.var().clamp(min=1e-9))
    if stats["ev"]:
        out["value_r2"] = r2(stats["ev"], stats["m"])
    if stats["q"]:
        out["q_r2"] = r2(stats["q"], stats["qm"])
    if stats["agree"]:
        out["agree"] = float(np.mean(stats["agree"]))
    if stats["entropy"]:
        out["entropy"] = float(torch.cat(stats["entropy"]).mean())
    if stats["call_pred"]:
        out["call_r2"] = r2(stats["call_pred"], stats["call_tgt"])
    if stats["n"]:
        n = sum(stats["n"])
        out["nll_per_q"] = sum(stats["nll"]) / n
        out["uniform_nll_per_q"] = sum(stats["uni"]) / n
        out["acc"] = sum(stats["hit"]) / n
    return out


def train(what, model, buf, steps, bs=256, lr=3e-4, opt=None, dev=None, log=print, val_frac=0.05, extra=None, amp=None):
    extra = extra or {}
    tr, va = buf.split(val_frac)
    ok = usable(buf, what)
    tr, va = tr[ok[tr]], va[ok[va]]
    if len(tr) == 0:
        log(f"{what}: no usable records")
        return model, opt, {}
    if opt is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for g in opt.param_groups:
        g["lr"] = lr
    amp = (dev.type == "cuda") if amp is None else amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng()
    t0 = time.time()
    model.train()
    # Batches walk a shuffled order without repeats (one pass over the data
    # for steps * bs = len(tr)), reshuffled when it runs out.
    order, at = rng.permutation(tr), 0
    for step in range(steps):
        if at + min(bs, len(tr)) > len(order):
            order, at = rng.permutation(tr), 0
        b = np.sort(order[at:at + bs])
        at += len(b)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            loss = LOSSES[what](model, buf, b, dev, **extra)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % max(1, steps // 5) == 0 or step + 1 == steps:
            log(f"  {what} step {step + 1}/{steps} loss {float(loss.detach()):.4f} ({time.time() - t0:.0f}s)")
    rep = report(what, model, buf, va, dev, extra) if len(va) else {}
    log(f"{what}: validation " + ", ".join(f"{k} {v:.4f}" for k, v in rep.items()))
    return model, opt, rep


def load_or_build(what, init, dev, cfg):
    if init and os.path.exists(init):
        m, ck = load_checkpoint(init, dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        if ck.get("opt"):
            try:
                opt.load_state_dict(ck["opt"])
            except ValueError:
                pass
        return m, opt
    kind = "player" if what == "teacher" else what
    return build(kind, cfg).to(dev), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["critic", "player", "teacher", "sampler"])
    ap.add_argument("--data", nargs="+", required=True, help="chunk prefixes, or directories of them")
    ap.add_argument("--last", type=int, default=0, help="with a directory: only the newest N chunks")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--init", help="checkpoint to continue from")
    ap.add_argument("--out", required=True, help="checkpoint (.pt) to write")
    ap.add_argument("--export", help=".dnet file to write (not for the teacher)")
    ap.add_argument("--critic", help="critic checkpoint, for the call head's targets")
    ap.add_argument("--teacher", help="teacher checkpoint to distil (player only)")
    ap.add_argument("--distill", type=float, default=1.0)
    ap.add_argument("--bc", type=float, default=0.5, help="weight of imitating rule-bot choices")
    ap.add_argument("--lam", type=float, default=1.0,
                    help="value targets: lambda-returns bootstrapped from --critic (1 = the final margin)")
    ap.add_argument("--aux", type=float, default=1.0, help="weight of the player's side tasks")
    ap.add_argument("--pg", action="store_true", help="actor-critic: move scores are a policy (needs --critic)")
    ap.add_argument("--entropy", type=float, default=0.02, help="--pg: entropy bonus")
    ap.add_argument("--objective", choices=["margin", "winprob"], default="margin",
                    help="value targets: the round margin, or the change in game win probability (winprob.py)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--blocks", type=int)
    ap.add_argument("--device")
    a = ap.parse_args()
    dev = device_of(a.device)
    prefixes = []
    for d in a.data:
        prefixes += chunk_prefixes(d, a.last) if os.path.isdir(d) else [d]
    buf = Buffer.load(prefixes)
    buf.set_objective(a.objective)
    print(f"{len(buf)} records from {len(prefixes)} chunk(s); device {dev}")
    cfg = dict(DEFAULTS[a.what])
    if a.width:
        cfg["width"] = a.width
    if a.blocks:
        cfg["blocks"] = a.blocks
    model, opt = load_or_build(a.what, a.init, dev, cfg)
    print(f"{a.what}: {n_params(model) / 1e6:.2f}M weights")
    extra = {}
    critic = load_checkpoint(a.critic, dev)[0].eval() if a.critic else None
    if critic is not None:
        if objective_of(critic) != a.objective:
            raise SystemExit(f"--critic learned {objective_of(critic)}, not {a.objective}: its values can't be used")
        buf.value = critic_values(critic, buf, dev)
        if a.lam < 1:
            buf.target = lambda_returns(buf.value, buf.recs, a.lam, buf.final)
    if a.what == "critic":
        model.objective = a.objective
    if a.what in ("player", "teacher"):
        extra["bc"] = a.bc
        extra["aux_w"] = a.aux
        extra["pg"] = a.pg
        extra["entropy"] = a.entropy
        if critic is not None:
            extra["critic"] = critic
        if a.teacher and a.what == "player":
            extra["teacher"] = load_checkpoint(a.teacher, dev)[0].eval()
            extra["distill"] = a.distill
    model, opt, _ = train(a.what, model, buf, a.steps, a.batch, a.lr, opt, dev, extra=extra)
    save_checkpoint(model, opt, a.out)
    if a.export:
        export(model, a.export)
        print(f"wrote {a.export}")


if __name__ == "__main__":
    main()
