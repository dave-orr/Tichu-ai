# Putting the bot on tichu.squidbox.com

What it would take to let people play against `best` on the live server.
This was the plan; it is now built: `tichu live` (docs/LIVE.md) and
dave-orr/tichu#148/#149 (bot token, the round's action log, 409 on refused
moves). Games with AI seats aren't Elo-rated.

## The bot

`best` (in `src/bots/mod.rs`) is `dnet:nets/dnet2-c999.dnet`: one deep net
that makes every decision (calls, the pass, plays, bombs, the wish, the
Dragon gift), with no search and no hand-written rules. See the README
section on `best` for how it was measured. The model file (22 MB) is
committed in `nets/`. A bot host needs a checkout and the `tichu` binary;
nothing else (no Python, no GPU).

## Decision speed

`cargo run --release --example decision_time -- best h2 10` times every
decision on one thread: about 4 ms per play and 13 ms per pass. The seats a
`tichu live` process plays share one copy of the net in memory.

## What the server offers today

dave-orr/tichu already has an API for external bots (`docs/AI_API.md`,
`server/src/api.ts`): the room's organizer marks seats "Open for AI", a bot
joins with `POST /api/join` (matchmaking) or `/api/rooms/:code/join`, reads
`game-state` events from an SSE stream and posts actions. So no new
protocol is needed. What's missing:

1. **The action history.** The bots read the whole round's history (the
   net's features and the hand inference replay `PlayerView::log`), but
   `ClientGameState` only has the current trick and the set of played cards.
   The server already records exactly the needed log
   (`room.accumulator.actions`, the `RoundLog.actions` of the round export,
   which `src/humanlog.rs` replays). Cheapest fix: include this round's
   actions (and, for the API seat, its own pass) in the state sent to API
   players. Reconstructing the history client-side by diffing successive
   SSE states would also work but is fragile (bursts of events, bombs in the
   countdown, server auto-passes).
2. **A bridge process** (Rust, in this repo): keeps an SSE connection per
   seat, turns each `game-state` into a `PlayerView` (hand, public players,
   trick, wish, countdown, scores, log), decides when it's this seat's move
   (the flowchart in `AI_API.md`), asks the bot, and posts the action. It
   needs a card/combo JSON mapping (`types.rs` already serializes cards in
   the server's format) and handling for the parts the simulator schedules
   differently from the real server:
   - bombs can be played at any time; offer the bot a bomb decision on every
     new play and when a trick countdown starts (the server's window is ~2 s,
     and the bot's bomb decision is instant);
   - Small Tichu: ask before each of the seat's turns while allowed, as the
     simulator does;
   - Grand Tichu: the server asks everyone at once; the bot only needs its 8
     cards;
   - concessions: accept (the server already auto-accepts for AI seats).
   The bridge should check every action against the engine before posting
   it, so a mapping bug shows up as a logged error, not a stuck game.
3. **Getting bots into rooms.** Today a bot must already be running and call
   `/api/join` after a human opens a seat. Either the bridge polls
   `/api/join` every few seconds (simple, no server change), or the server
   gets an "add bot" button that calls the bot host.
4. **Security, before letting the public at it.** `SECURITY_TODO.md` lists
   the AI API as unauthenticated: anyone who knows a room code can open the
   SSE stream of an API seat (and see that bot's hand) or post its actions.
   With bots playing against strangers that is a real cheating hole. A
   per-seat secret returned by `join` and required on `stream`/`action`
   closes it. Also decide whether games with bots count toward Elo and
   stats (they do today).
5. **Pacing.** Bots answer in about a tenth of a second. A small delay
   (0.5–1 s) per play makes the table readable for humans.

## Testing before going live

Run the server locally (`npm run dev` in dave-orr/tichu), open a room, mark
three seats for AI, and let the bridge fill them; then a full game with a
human. Then the same on staging if there is one. Only then on the live site.
