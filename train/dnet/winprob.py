"""Game win probability from the scores, for training on winning games rather than points.

    python train/dnet/winprob.py build --data runs/d/chunks/c00000 --out nets/winprob.bin
    python train/dnet/winprob.py show nets/winprob.bin

`build` reads the round totals of `tichu dselfplay` records (one per round,
both orientations, so the two teams are alike) and solves, by value
iteration, the chance that a team with score `a` against `b` wins the game
to 1000 if every later round is drawn from those totals: the game ends
after a round with a team at 1000 or more and the scores apart; the higher
score wins. It assumes play doesn't depend on the score, which is what the
nets trained on margin did; rebuilding from a later run's chunks drops that.

The table (`nets/winprob.bin`, read by `src/dnet/winprob.rs` too):
b"WINP", then little-endian i32 lo, step, n, then n * n u16, row a, column
b, P(win) * 65535, for scores lo, lo + step, .. lo + (n - 1) * step (995).
Scores below lo are read as lo.

`equity` turns a round into training units: the change in the mover's
win probability in thousandths of a game (EQUITY_SCALE 1000), so that it
fits the critic's -600..600 bins, which then clip only swings of more than
60% in one round. Near 0-0 a point of margin is worth just over half a
unit (`show` prints the slope); at 900-900 a round won 100-0 is worth 500.
"""

import argparse
import os
import struct

import numpy as np

TARGET = 1000
EQUITY_SCALE = 1000.0
DEFAULT_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "nets",
                             "winprob.bin")


def outcomes(prefixes):
    """Distinct (my total, their total) pairs of the records' rounds and their probabilities, both orientations."""
    # Only the fields needed here (see common.REC), so this runs without PyTorch.
    rec = np.dtype({"names": ["round", "total_me", "total_them"], "formats": ["<u4", "<i2", "<i2"],
                    "offsets": [0, 892, 894], "itemsize": 896})
    pairs = []
    for p in prefixes:
        r = np.fromfile(p + ".rec", dtype=rec)
        first = np.ones(len(r), dtype=bool)
        first[1:] = r["round"][1:] != r["round"][:-1]
        r = r[first]
        pairs.append(np.stack([r["total_me"], r["total_them"]], 1).astype(np.int64))
    p = np.concatenate(pairs)
    p = np.concatenate([p, p[:, ::-1]])
    if (p % 5).any():
        raise SystemExit("round totals that aren't multiples of 5")
    u, n = np.unique(p, axis=0, return_counts=True)
    return u, n / n.sum()


def solve(pairs, probs, lo=-1000, step=5, tol=1e-9, log=print):
    """W[i, j] = P(win) at scores (lo + i * step, lo + j * step), both below TARGET."""
    n = (TARGET - lo) // step
    # Scores reachable after one round: index range padded by the largest move.
    dx = (pairs // step).astype(np.int64)
    pad_lo = max(0, -int(dx.min()))
    pad_hi = max(0, int(dx.max()))
    m = n + pad_lo + pad_hi
    s = lo + (np.arange(m) - pad_lo) * step  # score of each padded index
    a, b = s[:, None], s[None, :]
    over = (a >= TARGET) | (b >= TARGET)
    term = np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5))  # ties at 1000+ are 0.5 by symmetry
    w = np.full((n, n), 0.5)
    for it in range(10000):
        big = np.where(over, term, 0.0)
        core = big[pad_lo:pad_lo + n, pad_lo:pad_lo + n]
        core[:] = w
        # Scores below lo count as lo.
        big[:pad_lo, :] = big[pad_lo:pad_lo + 1, :]
        big[:, :pad_lo] = big[:, pad_lo:pad_lo + 1]
        big = np.where(over, term, big)
        new = np.zeros((n, n))
        for (x, y), p in zip(dx, probs):
            new += p * big[pad_lo + x:pad_lo + x + n, pad_lo + y:pad_lo + y + n]
        d = np.abs(new - w).max()
        w = new
        if d < tol:
            log(f"value iteration converged after {it + 1} sweeps")
            break
    else:
        log(f"value iteration stopped with change {d:.2e}")
    return w


def write(path, w, lo, step):
    n = w.shape[0]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"WINP")
        f.write(struct.pack("<iii", lo, step, n))
        f.write(np.rint(np.clip(w, 0, 1) * 65535).astype("<u2").tobytes())


class Table:
    def __init__(self, path=DEFAULT_TABLE):
        raw = open(path, "rb").read()
        if raw[:4] != b"WINP":
            raise ValueError(f"{path}: not a win-probability table")
        self.lo, self.step, self.n = struct.unpack("<iii", raw[4:16])
        self.w = np.frombuffer(raw[16:], dtype="<u2").reshape(self.n, self.n).astype(np.float64) / 65535.0

    def p(self, a, b):
        """P(win) for scores a (mine) against b (theirs), arrays; at TARGET or more the game is decided (ties 0.5)."""
        a = np.asarray(a, dtype=np.int64)
        b = np.asarray(b, dtype=np.int64)
        over = (a >= TARGET) | (b >= TARGET)
        i = np.clip((a - self.lo) // self.step, 0, self.n - 1)
        j = np.clip((b - self.lo) // self.step, 0, self.n - 1)
        inside = self.w[i, j]
        done = np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5))
        return np.where(over, done, inside)

    def equity(self, score_me, score_them, total_me, total_them):
        """EQUITY_SCALE * (P(win) after the round - before), from the mover's team."""
        before = self.p(score_me, score_them)
        after = self.p(np.asarray(score_me) + total_me, np.asarray(score_them) + total_them)
        return (EQUITY_SCALE * (after - before)).astype(np.float32)


def round_targets(recs, objective, table=None):
    """Each record's final value from the mover's team: the margin, or win equity."""
    if objective == "margin":
        return recs["margin"].astype(np.float32)
    if objective == "winprob":
        t = table or Table()
        return t.equity(recs["score_me"], recs["score_them"], recs["total_me"], recs["total_them"])
    raise ValueError(f"unknown objective {objective}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", nargs="+", required=True, help="chunk prefixes (PREFIX.rec)")
    b.add_argument("--out", default=DEFAULT_TABLE)
    b.add_argument("--lo", type=int, default=-1000)
    s = sub.add_parser("show")
    s.add_argument("table", nargs="?", default=DEFAULT_TABLE)
    a = ap.parse_args()
    if a.cmd == "build":
        pairs, probs = outcomes(a.data)
        print(f"{len(pairs)} distinct round outcomes; mean margin {float((probs * (pairs[:, 0] - pairs[:, 1])).sum()):.2f}")
        w = solve(pairs, probs, lo=a.lo)
        write(a.out, w, a.lo, 5)
        print(f"wrote {a.out}")
        a.table = a.out
    t = Table(a.table)
    print("P(win) for my score (rows) against theirs (columns):")
    cols = [0, 300, 600, 800, 900, 950, 990]
    print("        " + "".join(f"{c:>7}" for c in cols))
    for r in cols:
        print(f"{r:>7} " + "".join(f"{t.p(r, c):7.3f}" for c in cols))
    print(f"slope at 0-0: {EQUITY_SCALE * (t.p(50, -50) - t.p(-50, 50)) / 200:.3f} units per point of margin")
    for (sm, st) in [(0, 0), (900, 900), (950, 700), (700, 950)]:
        e = [t.equity(sm, st, x, 100 - x) for x in (100, 50, 0)]
        print(f"  at {sm}-{st}: a round won 100-0 / 50-50 / lost 0-100 is worth "
              + " / ".join(f"{float(v):+.0f}" for v in e) + " units")


if __name__ == "__main__":
    main()
