# Models the live bot uses

The model file behind `best` (`src/bots/mod.rs`, `BEST_NET`), committed so
that any checkout, the server's included, plays `best` after `git pull` with
nothing copied by hand. Everything else trained stays in the desktop's
`runs/`, which is not in git.

| file | from | what |
|---|---|---|
| `dnet2-c999.dnet` | `runs/dnet2/snaps/00999/player.dnet` | dnet2's final player net: every decision |

To promote a new model: copy it here under a name that says which run it came
from, point `BEST_NET` at it, delete the old one, and deploy
(`~/tichu/scripts/deploy.sh` on the host). Keep only what `best` uses, so the
repo stays small. The models `best` used before (v4 gen3 net, call and pass
models) are in git history (removed Dec 2026).
