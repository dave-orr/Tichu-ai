"""The three dnet models (player, critic, deal sampler) and .dnet export.

Shapes and tensor names must match src/dnet/nn.rs. A residual block is
layer norm, dense, ReLU, dense, add back to its input.
"""

import copy
import json
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (AUX, CRITIC_EXTRA, DFEATURE_VERSION, MOVE_DIM, N_ANSWERS, N_QUESTIONS, Q_OUT,
                    SAMPLER_TOKENS, STATE_DIM, TOKEN_DIM, VALUE_BINS, SAMPLER_TOKEN_DIM)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.ln = nn.LayerNorm(w)
        self.l1 = nn.Linear(w, w)
        self.l2 = nn.Linear(w, w)

    def forward(self, x):
        return x + self.l2(F.relu(self.l1(self.ln(x))))


# Units of 100 points: a fresh player's predicted gain from any call.
CALL_PRIOR = -0.5


class Player(nn.Module):
    """State trunk -> move scorer (run per legal move), call gain, card holders, aux."""

    def __init__(self, width=512, blocks=8, move_hidden=256):
        super().__init__()
        self.cfg = dict(width=width, blocks=blocks, move_hidden=move_hidden)
        self.inp = nn.Linear(STATE_DIM, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.ln = nn.LayerNorm(width)
        self.mv_s = nn.Linear(width, move_hidden)
        self.mv_m = nn.Linear(MOVE_DIM, move_hidden)
        self.mv_h = nn.Linear(move_hidden, move_hidden)
        self.mv_o = nn.Linear(move_hidden, 1)
        self.call = nn.Linear(width, 1)
        self.hold = nn.Linear(width, 168)
        self.aux = nn.Linear(width, AUX)
        # The call head starts at "calling costs 50 points" whatever the
        # hand, so a fresh net doesn't call until it learns to play.
        nn.init.zeros_(self.call.weight)
        nn.init.constant_(self.call.bias, CALL_PRIOR)

    def trunk(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.ln(h)

    def scores(self, trunk, moves, owner):
        s = self.mv_s(trunk)[owner]
        h = F.relu(s + self.mv_m(moves))
        return self.mv_o(F.relu(self.mv_h(h))).squeeze(-1)


class Critic(nn.Module):
    """View + the other three hands -> margin bins; call / no-call bins, first out, double win."""

    def __init__(self, width=512, blocks=8):
        super().__init__()
        self.cfg = dict(width=width, blocks=blocks)
        self.inp = nn.Linear(STATE_DIM + CRITIC_EXTRA, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.ln = nn.LayerNorm(width)
        self.value = nn.Linear(width, VALUE_BINS)
        self.extra = nn.Linear(width, 2 * VALUE_BINS + 7)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = self.ln(h)
        return self.value(h), self.extra(h)


class Sampler(nn.Module):
    """Autoregressive deal sampler: who holds each hidden card, which rank each other seat passed."""

    def __init__(self, width=1024, blocks=8, qwidth=512, qblocks=4, tok_hidden=128):
        super().__init__()
        self.cfg = dict(width=width, blocks=blocks, qwidth=qwidth, qblocks=qblocks, tok_hidden=tok_hidden)
        self.inp = nn.Linear(STATE_DIM, width)
        self.tok = nn.Linear(TOKEN_DIM, tok_hidden)
        self.tokp = nn.Linear(3 * tok_hidden, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.ln = nn.LayerNorm(width)
        self.proj = nn.Linear(width, qwidth)
        self.qemb = nn.Embedding(N_QUESTIONS, qwidth)
        self.aemb = nn.Embedding(N_ANSWERS, qwidth)
        self.sblocks = nn.ModuleList(Block(qwidth) for _ in range(qblocks))
        self.sln = nn.LayerNorm(qwidth)
        self.out = nn.Linear(qwidth, Q_OUT)
        nn.init.normal_(self.qemb.weight, std=0.02)
        nn.init.normal_(self.aemb.weight, std=0.02)

    def context(self, state, tokens):
        """state [B, 1664], tokens [B, 3*14*64] -> [B, qwidth]."""
        b = state.shape[0]
        t = F.relu(self.tok(tokens.view(b, 3, SAMPLER_TOKENS, TOKEN_DIM))).sum(2)  # [B, 3, H]
        h = self.inp(state) + self.tokp(t.reshape(b, -1))
        for bl in self.blocks:
            h = bl(h)
        return self.proj(self.ln(h))

    def steps(self, ctx, q, acc):
        """ctx [B, Q], q [B, T] question ids, acc [B, T, Q] placed-answer sums -> logits [B, T, 20]."""
        z = ctx.unsqueeze(1) + self.qemb(q) + acc
        for bl in self.sblocks:
            z = bl(z)
        return self.out(self.sln(z))


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def _set_indices(x):
    return [int(i) for i in torch.nonzero(x > 0.5).flatten().tolist()]


def _example_bits(n, seed, density=0.06):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, generator=g) < density).float()


@torch.no_grad()
def check_example(model):
    # On a copy: Module.float()/.cpu()/.eval() work in place, and the caller
    # keeps training or using the model on its own device.
    model = copy.deepcopy(model).float().cpu().eval()
    if isinstance(model, Player):
        x = _example_bits(STATE_DIM, 1).unsqueeze(0)
        moves = torch.stack([_example_bits(MOVE_DIM, 10 + k, 0.1) for k in range(3)])
        t = model.trunk(x)
        sc = model.scores(t, moves, torch.zeros(3, dtype=torch.long))
        return dict(
            state=_set_indices(x[0]), moves=[_set_indices(m) for m in moves],
            scores=sc.tolist(), call=model.call(t)[0].tolist(), aux=model.aux(t)[0].tolist(),
            hold8=model.hold(t)[0, :8].tolist())
    if isinstance(model, Critic):
        x = _example_bits(STATE_DIM + CRITIC_EXTRA, 2).unsqueeze(0)
        v, e = model(x)
        return dict(input=_set_indices(x[0]), value=v[0].tolist(), extra8=e[0, :8].tolist())
    if isinstance(model, Sampler):
        s = _example_bits(STATE_DIM, 3).unsqueeze(0)
        tk = _example_bits(SAMPLER_TOKEN_DIM, 4, 0.03).unsqueeze(0)
        ctx = model.context(s, tk)
        placed = [5, 60, 200]
        acc = model.aemb.weight[placed].sum(0).view(1, 1, -1)
        q = torch.tensor([[17]])
        logits = model.steps(ctx, q, acc)
        return dict(state=_set_indices(s[0]), tokens=_set_indices(tk[0]), placed=placed, question=17,
                    logits=logits[0, 0].tolist())
    raise TypeError(type(model))


def kind_of(model):
    return {Player: "player", Critic: "critic", Sampler: "sampler"}[type(model)]


def export(model, path, extra=None):
    """Write a .dnet file (see src/dnet/nn.rs)."""
    sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    tensors = [dict(name=k, shape=list(v.shape)) for k, v in sd.items()]
    header = dict(kind=kind_of(model), version=DFEATURE_VERSION, tensors=tensors, check=check_example(model),
                  **model.cfg, **(extra or {}))
    if kind_of(model) == "critic":
        header["objective"] = objective_of(model)
    hb = json.dumps(header).encode()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(f):
        f.write(b"DNET")
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        for k, v in sd.items():
            f.write(v.numpy().astype("<f4").tobytes())

    write_atomic(path, write)


def build(kind, cfg):
    return {"player": Player, "critic": Critic, "sampler": Sampler}[kind](**cfg)


def write_atomic(path, write):
    """Write a file through write(f) so a crash or power loss leaves the old or the new one, never half."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(model, opt, path, step=0):
    ck = dict(kind=kind_of(model), cfg=model.cfg, model=model.state_dict(),
              opt=opt.state_dict() if opt else None, step=step)
    if kind_of(model) == "critic":
        ck["objective"] = objective_of(model)
    write_atomic(path, lambda f: torch.save(ck, f))


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build(ck["kind"], ck["cfg"]).to(device)
    m.load_state_dict(ck["model"])
    if ck["kind"] == "critic":
        # What its values are in: the round margin (older checkpoints) or win equity.
        m.objective = ck.get("objective", "margin")
    return m, ck


def objective_of(critic):
    return getattr(critic, "objective", "margin")


def n_params(m):
    return sum(p.numel() for p in m.parameters())
