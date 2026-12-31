# tichu-ai

A fast Tichu rules engine in Rust, plus a harness for writing and evaluating
Tichu bots.

The engine is a port of the production engine behind
[tichu.squidbox.com](https://tichu.squidbox.com) (`shared/src/engine.ts` in
[dave-orr/tichu](https://github.com/dave-orr/tichu)). It follows the same
rules and edge cases (Mah Jong wish, Dog, Dragon giveaway, the trick
countdown during which anyone may bomb), and a differential test checks it
against the real TypeScript code (see [Checking against the TS
engine](#checking-against-the-ts-engine)).

## Quick start

```sh
cargo test --release                              # rule tests
cargo run --release --bin tichu -- bots           # list bundled bots
cargo run --release --bin tichu -- arena heuristic random
cargo run --release --bin tichu -- play heuristic random --seed 3   # narrate one round
cargo run --release --example custom_bot          # write-your-own-bot example
```

Sample output (4 cores):

```
heuristic vs random  (2000 deals)
  margin per deal (heuristic − random): +210.9 ± 2.7  (95% CI)
  heuristic    pts/round  187.9 | first out  98% | 1-2  87% | tichu 305/447 (68%) | grand 9/12 (75%)
  random       pts/round  -23.1 | first out   2% | 1-2   0% | tichu 5/634 (1%) | grand 0/221 (0%)
  (1.0s)
```

## Layout

| | |
|---|---|
| `src/types.rs` | cards, combos, seats, settings. Cards serialize to the server's JSON format |
| `src/combinations.rs` | `identify_combo`, `can_beat`, and `playable_combos`, which lists **every** distinct legal play (suit choices and both readings of an ambiguous Phoenix included) |
| `src/engine.rs` | `GameState`, the rules state machine. `pending()` says who acts next; `legal_plays` / `can_pass` / `legal_bombs` list the options; every accepted `Action` is logged |
| `src/view.rs` | `PlayerView`: what one seat can see. Bots only get this. Has `unseen()`, `known_holdings()` and `sample_hands()` for card tracking and search |
| `src/bot.rs` | the `Bot` trait |
| `src/sim.rs` | plays a round or game between four bots |
| `src/arena.rs` | seeded, duplicate, multithreaded head-to-head evaluation |
| `src/bots/` | `random`, `heuristic` (a simple rule-based baseline), `h2` (stronger rules: card tracking, hand structure, lead planning, defense), `pimcN` (search bot; `/h` h2 rollouts, `/i` inference, `/b` searched bombs, `/s` searched wish and Dragon), and `eg:BOT` (any bot plus the exact endgame solver) |
| `src/infer.rs` | hand inference: weight guessed deals by how well a model player explains the play so far |
| `src/endgame.rs` | exact alpha-beta solver for two-player endgames (see below) |
| `src/humanlog.rs` | real games: rebuilds an `npm run export-rounds` round with a play log through the engine (used by `examples/endgame_audit.rs` and `examples/human_disagree.rs`; findings in [docs/ENDGAME_AUDIT.md](docs/ENDGAME_AUDIT.md)) |
| `src/trace.rs`, `tools/ts-diff/` | JSON round traces and the TS replayer |
| `src/replay.rs`, `viewer/` | game logs and the visual replay viewer (see below) |
| `src/live.rs`, `tichu live` | plays on the real server (tichu.squidbox.com) through its AI API: claims open AI seats and replays each round through the engine so the bot gets its usual `PlayerView`; see [docs/LIVE.md](docs/LIVE.md) |
| `src/analyze.rs`, `tichu analyze` | a bot's second opinion on a real hand: reads one server round log on stdin and prints what the bot would have done at each decision (passes, on-turn plays, the wish, the Dragon gift), from each seat's own view. dave-orr/tichu's hand review runs it for its AI suggestions; see [docs/LIVE.md](docs/LIVE.md#hand-review-suggestions) |
| `src/evaluate.rs`, `tichu evaluate` | grades one seat of a real hand: where the player and the net chose differently, both choices played out on guessed deals with the net, and the gap in points and in win chance. dave-orr/tichu's game analysis runs it; see [docs/LIVE.md](docs/LIVE.md#game-analysis) |
| `src/dnet/`, `train/dnet/` | the "network design" slide built in full: a 5.4M-weight player net that makes every decision, a critic that sees all four hands, an autoregressive deal sampler, and a search over them (`dnet:`, `dsearch:`); self-play, training and the loop are in [train/dnet/README.md](train/dnet/README.md) |
| `src/llm/`, `examples/llm_match.rs` | Claude as a player (via `claude -p` on a subscription) and a resumable Claude-vs-bot match; see [docs/LLM_MATCH.md](docs/LLM_MATCH.md) |

## Writing a bot

Implement `tichu_engine::bot::Bot`. Each method gets your `PlayerView` and,
where there's a choice, the legal options, so a bot can't make an illegal
move:

```rust
impl Bot for MyBot {
    fn name(&self) -> String { "mybot".into() }
    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo { ... }
    /// Index into `plays`, or None to pass (only when `can_pass`).
    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> { ... }
    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat { ... }
    // Optional, with defaults: grand_tichu, small_tichu, bomb, wish, round_over
}
```

`examples/custom_bot.rs` shows a complete bot and how to run it in the arena.
To use a bot from the CLI, add it to `bots::by_name` in `src/bots/mod.rs`.

Search bots: `view.sample_hands(rng)` guesses the hidden hands,
`GameState::from_view(&view, hands)` rebuilds a full state from that guess,
and `sim::play_from` plays it out. `src/bots/pimc.rs` is a small worked
example of this.

### Two-player endgames

Once only two players hold cards, each knows the other's hand exactly: it's
every card that isn't in their own hand and hasn't been played. From there
the round is a perfect-information game. `endgame::solve(&state, budget)`
solves it exactly with alpha-beta search and a transposition table, and
returns the round margin under best play plus the best decision. The search
follows the simulator's decision points, bomb offers included, so solved
values are exactly what the arena realizes.

`eg:BOT` (e.g. `eg:pimc20`) wraps any bot and switches to the solver in
those positions. `cargo run --release --example endgame_stats` shows how
often they come up and how hard they are: about two thirds of heuristic
rounds reach one, and the median solve takes 0.3 ms.

### How the simulator schedules decisions

The real server is asynchronous. The simulator turns that into fixed decision
points:

- Grand Tichu is asked one seat at a time, starting from a seat that
  depends on the deal, and each answer is applied before the next seat is
  asked. A later seat sees an earlier Grand call, as on the real server,
  where somebody always decides first.
- Passing is simultaneous. Every seat decides from a view taken before
  anyone's choice is applied.
- Small Tichu is offered to all four seats when play begins, then before
  each of a seat's own turns while it's still allowed.
- Bombs are offered after every play or bomb (to the other active seats, in
  play order), and again when a trick is about to be awarded (the winner
  too). On your own turn, bombs are in `plays` as well.
- Conceding isn't modelled.

## Evaluating bots

`tichu arena A B` plays A (seats 0/2) against B (seats 1/3):

- **Duplicate** (on by default): every deal is played twice, with the bots
  swapping seats, so both sides get the same cards. This removes most of the
  luck of the deal.
- **Round mode** (default, `--rounds N`): independent deals from 0–0, scored
  by point margin. It separates bots far faster than win/loss.
  `--games N` plays full games to 1000 and reports the win rate too.
- The ± is a 95% confidence interval on the mean margin. If it includes 0,
  run more deals.
- Everything is seeded (`--seed`), so a run can be reproduced exactly.
  `--threads` defaults to all cores.

Rough speed on 4 cores: ~4,000 heuristic-vs-heuristic rounds/s;
`pimc20` vs `heuristic` is about 2 deals/s (it wins by +62 ± 8 per deal over 400 deals).

## The strongest bot: `best`

`best` is the live bot: `dnet:nets/dnet4-c2849.dnet`, the player net of the
dnet4 run at chunk 2849 of 5000 (actor-critic self-play like dnet2, carried
on from dnet3 with `--objective winprob`: its values are the change in the
chance of winning the game, so its calls and plays take the game score into
account; `train/dnet/`, `runs/dnet4`). One net makes every decision: Grand
and Small Tichu calls, the pass, plays, bombs out of turn, the wish and the
Dragon gift. No search and no h2 rules. The model file (22 MB) is committed
in `nets/`; the path is relative to the working directory. It replaced
`dnet:nets/dnet2-c999.dnet` (dnet2's final player net, live from Dec 16
2026), called "dnet2" below, which had replaced the assembled bot of Nov
2026 (`search:` over the v4 gen3 net plus learned call and pass models, with
h2's rules for the rest), called "old `best`".

Against dnet2, Dec 31 2026, duplicate, seed 90001:

| match | size | result |
|---|---|---|
| full games to 1000 (`--games 1000`) | 1000 game pairs | **wins 79.5% ± 1.7**, +379.1 ± 23.8 per game |
| single deals (`--rounds 2000`) | 2000 deals | +45.8 ± 5.5 per deal |

Against `h2` (the run's own eval at chunk 2849): +127.2 ± 5.3 per deal over
2000 deals, and 99.3% ± 0.5 of 500 full-game pairs. In the game match its
calls succeed more often than dnet2's (Tichu 76% against 59%, Grand 70%
against 61%) while it calls more, and it goes out first 60% of the time.

dnet2 against old `best`, Dec 2026, duplicate, seed 77: wins 60.1% ± 2.0 of
1000 full-game pairs (+389.6 ± 35.5 per game), +23.4 ± 6.3 per deal over
2000 deals; `dsearch:` over dnet2 added nothing (+23.4 ± 13.4 over 400
deals).

Decision time (`cargo run --release --example decision_time -- best h2 10`,
one thread): about 3 ms per play and 8 ms per pass, against old `best`'s
0.1 s per play. What putting it on the live server would take is in
[docs/SERVER_BOT.md](docs/SERVER_BOT.md).

`arena --progress FILE` appends one JSON line per finished deal or game, so
long matches can be watched (and combined across seeds); game mode now
prints a 95% CI on the win rate, from the duplicate pairs.

## Watching a game

`tichu replay LOG.json [more logs] --out replay.html` builds one
self-contained HTML page: a card table with all four hands, the trick in
the middle, points and calls per seat, and a play log. Step through it
(← → by play, ↑ ↓ by trick, or the scrubber) or press Play to watch it run.
Where Claude played, its reasoning for each decision sits beside the table,
with the options it was offered and the full prompt.

Game logs come from:

- `tichu arena A B --log DIR [--log-deals N]` (round mode): the first N
  deals (default 20), both seatings, in `DIR/deal-NNNN.json`. Search players
  (`search:`, `labelN/...:net:`) add a note for each play decision: the
  net's probability and the searched value of each option, whether the
  search overrode the net, and exact values in solved two-player endgames.
  The viewer shows these as reasoning.
- `examples/llm_match.rs`: `games/deal-NNNN.json` in the match directory
  (Claude's games and the baseline bot's).

A log (`replay::game_log`, `version: 1`) is the deck, the seat names, the
settings, the result, and `events`: every action in order, with each LLM
question and reply (`{"type": "llm", ...}`) just before the action it led
to. `tichu replay` finds every game log inside a file, re-runs each through
the engine and embeds per-step snapshots (hands, table, points, calls), so
the page needs no game logic of its own. The page's **Open game logs…**
button takes raw logs too (several at once, JSON or JSONL): it runs the same
builder compiled to WebAssembly (`viewer/wasm`, embedded from
`viewer/replay.wasm`; rebuild with `scripts/build-viewer-wasm.sh` after
changing `src/replay.rs` or the rules). `--json` prints the replay data
instead of the page. The card art is the production
client's (`client/public/cards/` in the tichu repo), copied to
`viewer/cards/`.

`--critic FILE` adds a dnet critic's verdict at every step, drawn as a line
under the table (`src/dnet/judge.rs`). A critic trained with `--objective
winprob` gives S0/S2's chance of winning the game: P(win) from the scores
at the start of the round (`nets/winprob.bin`) plus the critic's predicted
change; a margin critic gives the expected round margin. Once the round is
over it is the real result. The critic sees all four hands, so this is an
all-seeing number, not what any player knows; and it is asked from the seat
about to act (the only seat it was trained from), so neighbouring steps can
see the same position from different seats and the line wobbles where the
critic disagrees with itself. Arena logs are rounds from 0-0, where one
round moves the game little; `--start-scores 850,900` replays every round
as if S0/S2 had 850 and S1/S3 900 (the bots played it at 0-0, so only the
verdict changes). A log's own `scores` field is used if it has one.

## Checking against the TS engine

```sh
scripts/ts-diff.sh [ROUNDS] [SEED]     # needs Node 22 and ../tichu (or TICHU_REPO=...)
```

The script plays rounds in Rust (random and heuristic bots) and writes each
as a JSON trace. `tools/ts-diff/diff.mjs` then replays the trace through the
TS engine in `tichu/shared`. At every step it checks:

- the state matches (turn, hands, trick, wish, outs, scores, captured points…)
- TS accepts the action Rust took
- the legal plays Rust lists are exactly the subsets of the hand that TS's
  `playCards` accepts (brute force over every subset and Phoenix reading).
  `canPass`, out-of-turn bombs and Small Tichu eligibility must also agree.

`tools/ts-diff/coverage.py traces.jsonl` counts the rule edge cases a trace
file exercises. Re-run the diff whenever the TS engine's rules change, or
when you touch `engine.rs` / `combinations.rs`.

Known, deliberate difference: TS lets a client claim any `phoenixAs` for a
Phoenix pair or triple (`[3, Phoenix]` as a pair of Aces). Rust always gives
the Phoenix the other card's rank.

## Tests and CI

`cargo test --release` runs the unit tests and the integration tests in
`tests/`:

| | |
|---|---|
| `rules.rs`, `endgame.rs` | rule cases mirrored from the TS tests; the endgame solver |
| `humanlog.rs` | bot rounds written in the server's round-log format rebuild exactly; `solve_options` agrees with `solve` |
| `invariants.rs` | at every decision of whole random/heuristic/h2 rounds: cards conserved, every offered play and bomb accepted, views hide exactly the other hands, `sample_hands` and `from_view` consistent with the real state |
| `bots.rs` | every bundled bot spec (`tests/common/mod.rs`) plays legal rounds and is deterministic given its seed; bot names parse or are rejected; bad `.tnet` files are refused |
| `arena.rs` | results independent of the thread count, duplicate mirror matches exactly even, swapping sides negates |
| `dnet.rs` | deep-net self-play records are consistent (options, margins, sampler masks), model files load and verify, feature sizes pinned |
| `formats.rs` | game logs round-trip through JSON and the engine (including an old LLM-match log in `tests/fixtures/`), card/action JSON, feature bytes pinned to `FEATURE_VERSION`, self-play records |
| `replay.rs`, `cli.rs` | the replay builder; each `tichu` subcommand |

Add a new bot to `bot_specs()` in `tests/common/mod.rs` so these cover it.
If `feature_encoding_is_pinned_to_its_version` fails, the feature bytes
changed: bump `FEATURE_VERSION` (so old models refuse to load) and update
`FEATURE_HASH`.

Pipeline checks, each a script:

```sh
scripts/check-viewer-wasm.sh    # viewer/replay.wasm builds the same replays as tichu replay (else run build-viewer-wasm.sh)
scripts/check-llm-match.sh      # llm_match via scripts/fake-claude.sh: play, usage-limit exit, resume, report
scripts/check-training.sh [PY]  # selfplay -> train/tichu_data.py -> train.py -> net: bot (train step needs PyTorch)
scripts/check-dnet.sh [PY]      # dselfplay -> train/dnet (all four models, loop.py) -> dnet:/dsearch: bots (needs PyTorch)
```

GitHub Actions (`.github/workflows/ci.yml`) runs `cargo test`, these four,
and `scripts/ts-diff.sh 200` against dave-orr/tichu on every PR and push to
main.
