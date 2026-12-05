# Models the live bot uses

The model files behind `best` (`src/bots/mod.rs`, `BEST_*`), committed so
that any checkout, the server's included, plays `best` after `git pull` with
nothing copied by hand. Everything else trained stays in the desktop's
`runs/`, which is not in git.

| file | from | what |
|---|---|---|
| `v4-gen3.tnet` | `runs/v4/gen3.tnet` | card-play net behind `search:` |
| `calls3-m3.tcall` | `runs/calls3/m3.tcall` | Grand Tichu calls |
| `calls1-m1.tcall` | `runs/calls1/m1.tcall` | Small Tichu calls |
| `pass1-p1.tpass` | `runs/pass1/p1.tpass` | partner card of the pass (`passnet@5`) |

To promote a new model: copy it here under a name that says which run it came
from, point the `BEST_*` constant at it, and deploy (`~/tichu/scripts/deploy.sh`
on the host). Keep only what `best` uses, so the repo stays small.
