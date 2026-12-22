"""Shared constants and record reading for the dnet trainers.

Must match src/dnet/feat.rs and src/dnet/selfplay.rs (record layout in the
selfplay.rs docs).
"""

import glob
import os

import numpy as np
import torch

DFEATURE_VERSION = 2
STATE_DIM = 1664
MOVE_DIM = 192
HAND_DIM = 192
CRITIC_EXTRA = 3 * HAND_DIM
TOKEN_DIM = 64
SAMPLER_TOKENS = 14
SAMPLER_TOKEN_DIM = 3 * SAMPLER_TOKENS * TOKEN_DIM
MAX_Q = 48
Q_OUT = 20
N_QUESTIONS = 62
N_ANSWERS = 168 + 6 * 17
VALUE_BINS = 61
AUX = 11
REC_BYTES = 896
OPT_BYTES = MOVE_DIM // 8

# DKind indices (feat.rs DKind::index).
GRAND, SMALL, PLAY, BOMB, WISH, DRAGON = 0, 1, 5, 6, 7, 8

REC = np.dtype([
    ("round", "<u4"), ("opt0", "<u4"), ("nopt", "<u2"), ("chosen", "<u2"),
    ("margin", "<i2"), ("kind", "u1"), ("first", "u1"), ("double", "u1"),
    ("bombs", "u1"), ("explored", "u1"), ("nq", "u1"), ("known", "<u2", (3,)),
    ("dec", "<u2"), ("score_me", "<i2"), ("score_them", "<i2"),
    ("state", "u1", (STATE_DIM // 8,)), ("crit", "u1", (CRITIC_EXTRA // 8,)),
    ("tok", "u1", (SAMPLER_TOKEN_DIM // 8,)), ("qs", "u1", (MAX_Q * 5,)), ("logp", "<f4"),
    ("total_me", "<i2"), ("total_them", "<i2"),
])
assert REC.itemsize == REC_BYTES, REC.itemsize


def value_bin(margin):
    """Margin (points) -> bin 0..60 (-600..600 by 20)."""
    return np.clip(np.rint((np.asarray(margin, dtype=np.float32) + 600.0) / 20.0), 0, VALUE_BINS - 1).astype(np.int64)


def bin_centres(device=None):
    return torch.arange(VALUE_BINS, dtype=torch.float32, device=device) * 20.0 - 600.0


def mover_seat(recs):
    """Absolute seat of each record's mover (explored bits 2-3)."""
    return (recs["explored"] >> 2) & 3


class Buffer:
    """Records and options from one or more chunk files, in memory.

    `target` is the value the critic (and, without --pg, the player's move
    scores) learn, in points from the mover's view: the final margin, or a
    lambda-return (`lambda_returns`) once a critic exists. `value` is that
    critic's own estimate; target - value is the actor-critic advantage.
    """

    def __init__(self, recs, opts):
        self.recs = recs
        self.opts = opts
        self.target = recs["margin"].astype(np.float32)
        # The round's real outcome from the mover's team (margin, or win
        # equity: see set_objective); lambda-returns end at it.
        self.final = self.target.copy()
        # The old critic's value of each record (points), for advantages.
        self.value = np.zeros(len(recs), dtype=np.float32)

    def set_objective(self, objective):
        """Learn the round margin ("margin") or the change in game win probability ("winprob", winprob.py)."""
        from winprob import round_targets
        self.final = round_targets(self.recs, objective)
        self.target = self.final.copy()

    @staticmethod
    def load(prefixes):
        recs, opts, base = [], [], 0
        for p in prefixes:
            if os.path.getsize(p + ".rec") % REC_BYTES:
                raise SystemExit(f"{p}.rec: not {REC_BYTES}-byte records (written by an older tichu build?)")
            r = np.fromfile(p + ".rec", dtype=REC)
            o = np.fromfile(p + ".opt", dtype=np.uint8).reshape(-1, OPT_BYTES)
            r = r.copy()
            r["opt0"] += base
            base += len(o)
            recs.append(r)
            opts.append(o)
        if not recs:
            return Buffer(np.zeros(0, dtype=REC), np.zeros((0, OPT_BYTES), dtype=np.uint8))
        return Buffer(np.concatenate(recs), np.concatenate(opts))

    def __len__(self):
        return len(self.recs)

    def split(self, frac=0.05, seed=0):
        """Train/validation split by round (positions of a round stay together)."""
        rounds = self.recs["round"].astype(np.int64)
        key = (rounds * 2654435761 + seed * 97) % 1000
        val = key < int(frac * 1000)
        return np.nonzero(~val)[0], np.nonzero(val)[0]


def chunk_prefixes(directory, last=None):
    files = sorted(glob.glob(os.path.join(directory, "*.rec")))
    prefixes = [f[:-4] for f in files if not f.endswith(".part.rec")]
    return prefixes[-last:] if last else prefixes


_SHIFTS = {}


def unpack(x, device):
    """uint8 array [..., n] -> float tensor [..., 8n] of 0/1 (little-endian bits)."""
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)
    key = str(device)
    if key not in _SHIFTS:
        _SHIFTS[key] = torch.arange(8, device=device, dtype=torch.uint8)
    bits = (t.unsqueeze(-1) >> _SHIFTS[key]) & 1
    return bits.reshape(*t.shape[:-1], t.shape[-1] * 8).float()


def gather_options(buf, idx):
    """Options of records `idx`: (flat option bytes, owner row per option, chosen flat index per row)."""
    r = buf.recs[idx]
    n = r["nopt"].astype(np.int64)
    move = r["kind"] > SMALL
    n = np.where(move, n, 0)
    starts = r["opt0"].astype(np.int64)
    total = int(n.sum())
    owner = np.repeat(np.arange(len(idx)), n)
    offs = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    flat = buf.opts[np.repeat(starts, n) + offs]
    first = np.cumsum(n) - n
    chosen = first + r["chosen"].astype(np.int64)
    return flat, owner, chosen, move


def sampler_arrays(buf, idx):
    """Questions, answers, masks [B, 48] (mask as int32 bits) and lengths."""
    r = buf.recs[idx]
    qs = r["qs"].reshape(-1, MAX_Q, 5).astype(np.int32)
    q = qs[:, :, 0]
    a = qs[:, :, 1]
    mask = qs[:, :, 2] | (qs[:, :, 3] << 8) | (qs[:, :, 4] << 16)
    return q, a, mask, r["nq"].astype(np.int64)


def answer_embedding_index(q, a):
    """Answer embedding ids for (question, answer) arrays (see feat.rs N_ANSWERS)."""
    holder = q < 56
    return np.where(holder, q * 3 + np.minimum(a, 2), 168 + (q - 56).clip(0, 5) * 17 + (a - 3).clip(0, 16))


def device_of(arg):
    if arg:
        return torch.device(arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
