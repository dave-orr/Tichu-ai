# Models the live bot uses

The model file behind `best` (`src/bots/mod.rs`, `BEST_NET`), committed so
that any checkout, the server's included, plays `best` after `git pull` with
nothing copied by hand. Everything else trained stays in the desktop's
`runs/`, which is not in git.

| file | from | what |
|---|---|---|
| `dnet4-c2849.dnet` | `runs/dnet4/snaps/02849/player.dnet` | dnet4's player net at chunk 2849 (of 5000; trained on game win probability): every decision |

To promote a new model: copy it here under a name that says which run it came
from, point `BEST_NET` at it, delete the old one, and deploy
(`~/tichu/scripts/deploy.sh` on the host). Keep only what `best` uses, so the
repo stays small. The models `best` used before are in git history: the v4 gen3 net, call
and pass models (removed Dec 2026) and `dnet2-c999.dnet` (replaced by dnet4,
Dec 31 2026; to roll back, revert that change and deploy).
