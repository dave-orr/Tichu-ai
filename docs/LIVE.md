# Playing on tichu.squidbox.com

`tichu live` puts a bot at real tables on the server in dave-orr/tichu,
through its AI player API (`docs/AI_API.md` there). People create a room as
usual, mark seats "Open for AI" in the waiting room, and the bot fills them.
One `tichu live` process serves every open seat on the server, each on its
own thread.

```sh
BOT_TOKEN=... tichu live --bot best --server http://localhost:3000
```

## How it works

For each seat it claims, it opens the seat's event stream and keeps a
*shadow* game (`src/live.rs`): the real round replayed through our engine
from the server's `roundActions` log, with the hidden hands filled in by a
guess and cards swapped between hidden hands whenever someone plays a card
the guess didn't give them. The bot is handed `shadow.view(seat)`, so it
sees exactly the `PlayerView` (log included) it would see in `tichu arena`,
and every move is checked by the engine before it is sent. `tests/live.rs`
checks the shadow against real engine games, action by action.

Grand Tichu is called by everyone at once on the server, so the bridge makes
its bots take turns: a bot decides only once every person at the table has,
and after any bot in a lower seat, so it sees every call made before it (as
in `tichu arena`, which asks the seats in order). It never calls Grand over
its partner's call.

The server lets anyone bomb at any instant. Like the simulator, the bridge
offers its bot a bomb after every play by another seat and during each trick
countdown (sent at once; the countdown is 3 s). Small Tichu is offered
before each of its turns while allowed. Other moves wait `--delay-ms`
(default 800) so people can follow the table; if the table changes during
the wait, it thinks again.

It needs the server from dave-orr/tichu#148 or later: the bot token, the
`roundActions` log, 409 for refused moves. A seat can move before the first
deal (the organizer swaps seats, or random partners reshuffles the table as
the game starts): the bridge follows `mySeat` and starts its shadow afresh.
With dave-orr/tichu#154 or later it addresses the server by the `player` id
the join returns, which follows it to the new seat; older servers only know
seats, and a moved bot there loses its stream.

## Options

See `tichu` with no arguments. The ones that matter:

- `--bot NAME`: any bundled bot spec. Model paths are relative to the
  working directory.
- `--server URL`: default `http://localhost:3000` (the bot on the same host
  as the server, so nothing goes through the proxy).
- `--name NAME`: shown at the table, default `Tichu AI`.
- `--room CODE`: join one room and exit when its game ends (for testing).
- `BOT_TOKEN` (environment): the server's `BOT_TOKEN` from its `server/.env`.

## Running it on squidbox

Once (on the host):

1. Deploy dave-orr/tichu#148 (`scripts/deploy.sh`), then add the token to
   `server/.env` and restart so the server reads it:
   `echo "BOT_TOKEN=$(openssl rand -hex 24)" >> ~/tichu/server/.env`.
2. Install Rust (`curl https://sh.rustup.rs -sSf | sh`), clone this repo next
   to `~/tichu`, and `cargo build --release`.
3. Nothing to copy: the model file the default `best` needs (the dnet4
   net, a few ms a decision on one core) is committed in `nets/`. Another
   bot spec (`BOT_SPEC=dnet:PATH` on the deploy) works too, but a model
   that isn't in `nets/` has to be copied to the host by hand.
4. Run `~/tichu/scripts/deploy.sh`: it builds this checkout and starts it
   under pm2 as `tichu-bot` (`scripts/live.config.js`, which reads
   `BOT_TOKEN` and `PORT` from `../tichu/server/.env`, so the secret lives in
   one place; `BOT_SPEC=...` on the deploy, or `BOT` in the config, picks
   another bot). It plays at most 60 seats at once (`--max-seats`; set
   `MAX_SEATS` on the deploy to change it); past that, open seats wait until
   one of its games ends.

Logs: `pm2 logs tichu-bot`. The first line of each run says which bot and
build are playing, e.g. `tichu live, build 2ca812c: bot best =
dnet:nets/dnet4-c2849.dnet, ...` (the build is the commit the binary was
compiled from, see `build.rs`; `-dirty` means tracked files had uncommitted
changes). The bot sends the same two things (`bot`, `build`) with every join,
and servers from dave-orr/tichu#167 on show them in the waiting room: on the
Add bot button's tooltip, and under each bot that takes a seat. Each seat logs when it joins and finishes, and
anything odd: a move the server refused, or the shadow out of step with the
server (both should never happen; they mean a bug in the bridge).

To update the bot (and the server, and the hand review's suggestions, which
run this checkout's binary): `~/tichu/scripts/deploy.sh`. It pulls and
builds both repos and restarts both processes. A new model only has to be
committed to `nets/` and named in `src/bots/mod.rs` (`BEST_*`). A restart
abandons the seats it is playing (they can't be taken back over
mid-game yet), so do it between games. Restarting the *server* is fine: the
bot reconnects its streams and carries on.

## Testing locally

`scripts/live-e2e.mjs` plays a full game against three `tichu live` seats on
a local server, with the organizer's seat played by a simple script over
the socket:

```sh
# in dave-orr/tichu: npm run build; then
BOT_TOKEN=test-token-123456 PORT=3999 node server/dist/index.js &
BOT_TOKEN=test-token-123456 tichu live --bot h2 --server http://localhost:3999 --delay-ms 0 &
node scripts/live-e2e.mjs --server http://localhost:3999 --target 500
```

At the end, `tichu live --games N` prints how many seat-games had refused
moves or divergences (it exits non-zero if any did).

## Hand review suggestions

The server's hand review (dave-orr/tichu) can show what the AI would have
done at each turn of the hand just played. For that the server runs this
checkout's binary itself, once per hand someone asks about:

```sh
tichu analyze --bot best --threads 2 < round-log.json
```

It reads the hand as a server round log (`RoundLog`, with `actions`),
rebuilds it through the engine (`humanlog::replay`) and asks a fresh bot at
every decision, from the decider's own `PlayerView` (its hand and the play so
far, never the other hands): each seat's pass, every on-turn play or pass
that had a choice, the Mah Jong wish and the Dragon gift. Grand and Small
Tichu calls and out-of-turn bombs aren't asked. Each decision's bot is seeded
by its place in the hand, so the answer is the same every time. Output:

```json
{"bot":"best","passes":[{"seat":0,"left":…,"partner":…,"right":…}],
 "decisions":[{"action":3,"seat":1,"suggestion":{"type":"play","cards":[…]}},
              {"action":4,"seat":2,"suggestion":{"type":"pass"}}]}
```

`action` indexes the log's `actions`. Suggestion types: `play` (`cards`,
`phoenixAs`), `pass`, `wish` (`rank` or null), `dragon` (`to`). The server
looks for the checkout next to its own (where `scripts/deploy.sh` builds it)
and runs the binary from it, so `best`'s model files are found the same way
as for `tichu live`; nothing else to set up.

## Game analysis

The server's game analysis (dave-orr/tichu) lists the spots in a finished
game where a player's choice and the AI's differ the most, and by how much.
For that it runs, once per hand of the game, for the player's seat:

```sh
tichu evaluate --seat 2 --deals 64 --threads 2 < round-log.json
```

It rebuilds the hand as `analyze` does and asks the player net (`best`'s,
or `--net PATH`) at each of the seat's decisions: the pass, every on-turn
play or pass with a choice, the wish and the Dragon gift. Where the net
picks something else than the player (suits aside), both choices are played
out on the same `--deals` guessed deals (the hidden hands drawn from the
decider's view), then the rest of the hand with the net in every seat. The
deltas are the net's choice minus the player's, for the decider's team,
mean over the deals, each with its standard error: `margin` (round points),
`hand` (change in the chance of winning the game, in thousandths, as if the
hand began at 0-0) and `game` (the same from the real score):

```json
{"net":"nets/dnet4-c2849.dnet","seat":2,"deals":64,
 "decisions":[{"kind":"pass","pass":{"seat":2,"left":…,"partner":…,"right":…},"same":false,
               "delta":{"margin":14.2,"marginSe":9.8,"hand":8.1,"handSe":5.6,"game":12.0,"gameSe":8.3}},
              {"kind":"play","action":7,"suggestion":{"type":"pass"},"same":true}]}
```

Positive deltas: the net's choice looks better; negative: the player's.
About 1 to 2 s per hand at 32 deals on 2 threads (rollouts batched through
the net). Code and details: `src/evaluate.rs`.

## Known limits

- A bot joins only while the room is waiting, so it can't take over a
  dropped player's seat mid-game, and a restarted `tichu live` doesn't pick
  its old seats back up.
- Games with an AI seat aren't Elo-rated (dave-orr/tichu `stats.ts`).
