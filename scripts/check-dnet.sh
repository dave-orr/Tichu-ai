#!/usr/bin/env bash
# End-to-end check of the dnet pipeline (train/dnet): `tichu dselfplay`
# records are read by train/dnet/common.py, and (if PyTorch is installed)
# the critic, teacher, player and sampler train on them, their .dnet files
# load in Rust (each loader recomputes the trainer's worked example), and
# the dnet: and dsearch: bots play; then loop.py runs two chunks and
# resumes for a third.
#
#   scripts/check-dnet.sh [PYTHON]      (default python3)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-python3}
cargo build --release -q
T=./target/release/tichu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
$T dselfplay --out "$dir/h" --rounds 20 --seed 1 --threads 2 >/dev/null
$T dnet-init --out "$dir/rand" >/dev/null
$T dselfplay --actor "dnet:$dir/rand/player.dnet" --out "$dir/n" --rounds 20 --explore 0.1 --call-explore 0.2 --seed 2 --threads 2 >/dev/null

"$PY" - "$dir/h" "$dir/n" <<'PYEOF'
import sys
import numpy as np
sys.path.insert(0, "train/dnet")
from common import Buffer, gather_options, sampler_arrays, SMALL
b = Buffer.load(sys.argv[1:3])
r = b.recs
assert len(b) > 1000, len(b)
assert (r["chosen"] < r["nopt"]).all()
mv = r["kind"] > SMALL
assert int(r["nopt"][mv].astype(np.int64).sum()) == len(b.opts)
assert (r["explored"][:len(Buffer.load(sys.argv[1:2]))] & 2).all(), "h2 records not flagged as rule-bot choices"
flat, owner, chosen, move = gather_options(b, np.arange(len(b)))
assert len(flat) == len(b.opts) and (owner[chosen[move]] == np.nonzero(move)[0]).all()
q, a, mask, nq = sampler_arrays(b, np.arange(len(b)))
ok = np.arange(48)[None, :] < nq[:, None]
assert (nq > 0).any() and ((mask >> a) & 1)[ok].all()
print(f"common.py: {len(b)} records read")
PYEOF

if "$PY" -c "import torch" 2>/dev/null; then
  tr=(train/dnet/train.py --data "$dir/h" "$dir/n" --steps 3 --batch 16 --width 32 --blocks 1 --device cpu)
  "$PY" "${tr[@]}" critic --out "$dir/critic.pt" --export "$dir/m/critic.dnet" >/dev/null
  "$PY" "${tr[@]}" teacher --out "$dir/teacher.pt" --critic "$dir/critic.pt" >/dev/null
  "$PY" "${tr[@]}" player --out "$dir/player.pt" --critic "$dir/critic.pt" --teacher "$dir/teacher.pt" --export "$dir/m/player.dnet" >/dev/null
  "$PY" "${tr[@]}" sampler --out "$dir/sampler.pt" --export "$dir/m/sampler.dnet" >/dev/null
  $T arena "dnet:$dir/m/player.dnet" random --rounds 6 --threads 2 | grep -q "margin per deal"
  $T arena "dsearch3/4/2:$dir/m" random --rounds 2 --threads 2 | grep -q "margin per deal"
  echo "train.py models load and play in Rust (dnet:, dsearch:)"
  # export() must leave the model alone: loop.py keeps using the critic
  # (on the GPU, in training mode) after exporting it.
  "$PY" - "$dir/m" <<'PYEOF'
import sys
import torch
sys.path.insert(0, "train/dnet")
from models import build, export
for kind in ("player", "critic", "sampler"):
    m = build(kind, dict(width=32, blocks=1)).double().train()
    export(m, f"{sys.argv[1]}/keep-{kind}.dnet")
    assert m.training and all(p.dtype == torch.float64 for p in m.parameters()), kind
print("export leaves the model's mode and dtype alone")
PYEOF
  "$PY" - "$dir/h" "$dir/n" <<'PYEOF'
import sys
import numpy as np
sys.path.insert(0, "train/dnet")
from common import Buffer, mover_seat
from train import lambda_returns
for p in sys.argv[1:3]:
    r = Buffer.load([p]).recs
    m = r["margin"].astype(np.float32)
    same = (r["round"][1:] == r["round"][:-1]) & (r["dec"][1:] > r["dec"][:-1])
    assert same.mean() > 0.9, "a round's records are not contiguous"
    s = mover_seat(r)
    sign = np.where((s[1:] & 1) == (s[:-1] & 1), 1, -1)
    assert (m[:-1][same] == sign[same] * m[1:][same]).all(), "mover seats don't match the margins' signs"
    assert np.allclose(lambda_returns(np.zeros_like(m), r, 1.0), m)
    assert np.allclose(lambda_returns(m, r, 0.93), m), "a perfect critic's lambda-returns are the margin"
    g = lambda_returns(np.zeros_like(m), r, 0.5)
    assert np.abs(g).sum() < np.abs(m).sum()
from winprob import Table, round_targets
t = Table()
for p in sys.argv[1:3]:
    r = Buffer.load([p]).recs
    assert (r["total_me"].astype(int) - r["total_them"] == r["margin"]).all(), "round totals don't give the margin"
    e = round_targets(r, "winprob", t)
    # The other team's view of the same round is the opposite.
    o = t.equity(r["score_them"], r["score_me"], r["total_them"], r["total_me"])
    assert np.abs(e + o).max() < 0.1, np.abs(e + o).max()
    assert np.allclose(lambda_returns(e, r, 0.93, e), e, atol=0.2), "a perfect critic's lambda-returns are the outcome"
print("lambda-returns: records in round order, seats and signs consistent; win equity opposite for the two teams")
PYEOF
  lp=(train/dnet/loop.py --dir "$dir/run" --small --chunk-rounds 12 --eval-every 3 --eval-rounds 4 --eval-search-rounds 1 --threads 2 --device cpu)
  "$PY" "${lp[@]}" --chunks 2 >/dev/null
  echo junk > "$dir/run/chunks/c00002.rec"   # a chunk cut short by a crash is played again
  "$PY" "${lp[@]}" --chunks 3 --lr 2e-4 5e-5 --lr-chunks 4 --eval-vs h2 --seed-base 50 >/dev/null
  grep -q '"lr": 0.000125' "$dir/run/log.jsonl"
  grep -q "chunk 2: self-play (dnet:" "$dir/run/log.txt"
  grep -q "eval dsearch:" "$dir/run/log.txt"
  test "$(wc -l < "$dir/run/log.jsonl")" -eq 3
  # Switching the run to win probability: one chunk retrains the critic
  # alone, then everything trains on it; the critic says so in its header.
  "$PY" "${lp[@]}" --chunks 6 --objective winprob --eval-games 2 >/dev/null
  grep -q "eval games dnet:.* vs h2: wins" "$dir/run/log.txt"
  grep -q "retraining it on winprob only" "$dir/run/log.txt"
  tail -1 "$dir/run/log.jsonl" | grep -q '"objective": "winprob", "switching": false'
  grep -aq '"objective": "winprob"' "$dir/run/current/critic.dnet"
  $T arena "dsearch3/4/2:$dir/run/current" random --rounds 2 --threads 2 | grep -q "margin per deal"
  "$PY" train/dnet/loop.py --dir "$dir/pg" --pg --small --chunk-rounds 12 --chunks 2 --eval-every 2 --eval-rounds 4 \
    --eval-search-rounds 1 --threads 2 --device cpu >/dev/null
  grep -q "player: validation.*entropy" "$dir/pg/log.txt"
  echo "loop.py runs, resumes, and its models play (DMC and --pg)"
else
  echo "PyTorch not installed: skipped the dnet training check"
fi
