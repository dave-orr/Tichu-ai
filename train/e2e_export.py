"""Write an e2e.py checkpoint as a .te2e file for the Rust `e2e:` bot.

    python train/e2e_export.py runs/e2e-s3/wide.pt runs/e2e-s3/wide.te2e --probe runs/e2e-s3/val.bin.gz

File: b"TE2N", u32 version, u32 header length, the header (JSON: dims,
arch, the tensors' names and shapes, the number of probes), every tensor as
little-endian f32 in that order, then the probes. A probe is one decision
from --probe with the values this script computed for it, so the Rust side
can check its arithmetic when it loads the file:

    u32 n tokens | u32 n options | state bytes | tokens | options' candidate
    bytes | f32 V | f32 Q per option     (V and Q in points)

Only what playing needs is written: the body, the value head and the option
head (no card, bomb or first-out heads, no all-seeing input).
"""

import argparse
import json
import struct

import numpy as np
import torch

import e2e

KEEP = ("tok_in.", "pos.", "cls", "attn.", "attn_norm.", "inp.", "blocks.", "value.", "q1.", "q2.", "lp_scale")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--probe", help="an e2edata file to take check decisions from")
    ap.add_argument("--probes", type=int, default=40)
    args = ap.parse_args()
    ck = torch.load(args.model, map_location="cpu")
    arch, dims = dict(ck["arch"]), ck["dims"]
    if arch.get("seq") and arch.get("seq_kind", "gru") != "attn":
        raise SystemExit("only nets without history or with --seq-kind attn can be exported")
    model = e2e.E2ENet(dims, **arch)
    model.load_state_dict(ck["model"])
    model.eval()
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items() if k.startswith(KEEP)}
    probes = []
    if args.probe:
        data = e2e.Data([args.probe])
        b = e2e.Batcher(data, torch.device("cpu"), model.seq)
        # Whole decisions: a branch group's options, in the game and its playouts.
        g = data.group
        order = np.argsort(g, kind="stable")
        order = order[g[order] > 0]
        starts = np.flatnonzero(np.r_[True, g[order][1:] != g[order][:-1]])
        ends = np.r_[starts[1:], len(order)]
        pick = np.linspace(0, len(starts) - 1, min(args.probes, len(starts))).astype(int)
        for a, e in zip(starts[pick], ends[pick]):
            m = order[a:e]
            # The options share the position only up to the generator's
            # bookkeeping; probe each with the first one's state and tokens.
            first = int(m[0])
            idx = torch.full((len(m),), first)
            s, _, toks, lens = b.get(idx)
            c = b.cand[torch.from_numpy(m)].float() / 255.0
            with torch.no_grad():
                v, q = model(s, c, toks, lens)[:2]
            n_tok = int(data.prefix[first])
            off = int(data.tok_off[first])
            probes.append((n_tok, len(m), data.state[first].tobytes(), data.tokens[off:off + n_tok].tobytes(),
                           data.cand[m].tobytes(), float(v[0]) * e2e.SCALE, (q.numpy() * e2e.SCALE).astype("<f4").tobytes()))
    header = json.dumps(dict(dims=dims, arch=arch, scale=e2e.SCALE, max_tokens=e2e.MAX_TOKENS, heads=4,
                             tensors=[dict(name=k, shape=list(v.shape)) for k, v in sd.items()], probes=len(probes))).encode()
    with open(args.out, "wb") as f:
        f.write(b"TE2N" + struct.pack("<II", 1, len(header)) + header)
        for v in sd.values():
            f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
        for n_tok, n_opt, state, toks, cands, v, q in probes:
            f.write(struct.pack("<II", n_tok, n_opt) + state + toks + cands + struct.pack("<f", v) + q)
    print(f"wrote {args.out}: {sum(v.size for v in sd.values())} weights, {len(probes)} probes")


if __name__ == "__main__":
    main()
