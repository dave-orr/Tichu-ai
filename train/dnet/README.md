# dnet: three deep nets plus search

This is the setup from the "Tichu AI network design" slide, built in full:
a player net, a critic, a deal sampler, a wider teacher for the player, and
a search that uses all three. It sits beside the older pipeline in
`train/` (the 409k-weight `net:` models, `search:`, `best`) and shares
nothing with it except the rules engine.

```
tichu dselfplay ──► chunks/*.rec/.opt ──► train.py critic / teacher / player / sampler ──► current/*.dnet
       ▲                                                                                      │
       └──────────────────────── dnet:current/player.dnet ◄──────────────────────────────────┘
                                 dsearch:current (player + critic + sampler)
```

`loop.py` runs that cycle: self-play on the CPU and training on the GPU, at
the same time, from random weights.

## The nets

All inputs are binary flags (`src/dnet/feat.rs`). A residual block is layer
norm, dense, ReLU, dense, add back to its input. No attention or
convolution.

| | weights | input | outputs |
|---|---|---|---|
| player | 5.40M | 1664 view flags → dense 512 → 8 blocks → layer norm | move score (per legal move, 192 flags each: trunk → 256 + move → 256, add, ReLU, 256 → 256, ReLU, → 1); call gain (512 → 1); who holds each hidden card (512 → 3 × 56); aux (512 → 11: round value, first out, double win, who holds a bomb) |
| teacher | 19.08M | the player at 1024 wide | same; training only |
| critic | 5.46M | 1664 + 576 flags (the view plus the other three hands) → 512 → 8 blocks | margin as 61 bins, -600..+600 (512 → 61); margin if calling or not (2 × 61), first out (4), double win (3) |
| sampler | 21.73M | 1664 view flags → 1024, plus the other seats' last 14 actions (3 × 14 × 64 flags: dense 128, ReLU, sum per seat, 384 → 1024), added → 8 blocks of 1024 → norm, dense 512 | per question, 4 blocks of 512 over (context + learned vectors for the question and for every answer so far) → 20 logits: who holds the next card (3), or which rank was passed (17) |

The view (1664 flags, exactly the slide's count): my hand, the unseen cards,
the cards played; what I passed to and received from each seat; both game
scores; per seat cards left, out order, call, captured points; what is
being decided (Grand, Small, card for each seat, play, bomb, wish, Dragon);
the trick (kind, rank, length, points, holder); what each other seat passed
on while an opponent held the trick; unseen cards per rank; my bombs;
computed hints from h2's hand planner (the fewest combinations to go out,
bosses, ways to regain the lead, losers, whether there is a clear path out,
whether the trick on the table can still be beaten); and the last 14
actions (my last 2 and 4 from each other seat). A move (192 flags): its
type, combo kind, rank, length, the cards used and the cards left, how many
unseen ranks could beat it, whether it goes out, fulfils the wish, its
points, the Dragon's recipient, whose trick it takes, and for a play the
fewest combinations to go out afterwards and whether that leaves a clear
path. The
layouts are documented at the top of `feat.rs`.

The sampler asks up to 48 questions per deal: who holds each hidden card
(42 at most), then which rank each of the other three seats passed to each
other (6). It knows the cards I passed and which seat holds them. Its
answers are masked to what is possible (seats with room left; ranks the
receiving seat has held since the pass).

## Decisions

Every decision goes through the player net, so one net covers all of them:
plays and passes, bombs out of turn (no bomb is an option), the wish (none
or a rank), the Dragon gift (two options), and the pass, one card at a time
(to the partner, then the next seat, then the previous one). Tichu and
Grand calls use the call head: call when the predicted gain is above 0.

`src/dnet/step.rs` turns a round into this sequence of questions with the
simulator's schedule (it replays h2 rounds move for move identically, a
unit test checks that), so many rounds or rollouts can share one batched
forward pass per step.

## Search (`dsearch:DIR`)

For plays, wishes and Dragon gifts with more than one option: the net's top
6 moves; 48 deals drawn from the sampler, keeping up to 32 distinct ones (a
second draw if needed); each move played on each deal, then 6 more
decisions with the player net in every seat; the position reached scored
by the critic from the mover's seat (or the real margin if the round
ended). The best mean wins. Three threads, each running its rollouts in
lockstep. Calls, card passing and bombs out of turn skip search.

`dsearchK/D/H:DIR` changes the 6 / 32 / 6. Without `DIR/sampler.dnet`, the
player's card-holding head guesses the hands (the slide's "backup sampler")
and `passfill` guesses the passes.

Speed, this repo's 4-core cloud box with untrained full-size models
(`cargo run --release --example decision_time -- dsearch:DIR h2 2`): plays
211 ms on average, max 351 ms; forced plays, calls and passes under 10 ms.
A little slower than `best` today (0.12–0.16 s), and CPU only, so the live
server can run it.

## Training

What the slide doesn't say is how the nets learn. Here:

- **Self-play** (`tichu dselfplay`) starts from random weights. The call
  head starts at a predicted gain of -50 points for every hand (zero
  weights, bias -0.5), so a fresh net doesn't call until the critic says
  calling pays. The loop's defaults:
  - Random moves 4% of the time, falling linearly to 1% over 100 chunks
    (`--explore START END`, `--explore-chunks`). Evaluation and play always
    take the top move.
  - Forced calls: a Grand or Small Tichu the net declines is called anyway
    3% of the time (`--force-grand`, `--force-small`); a call it wants is
    dropped 10% of the time (`--call-explore`). So the critic sees both
    sides of a call.
  - h2 at the table: 5% of rounds have one seat played by h2 (its partner
    plays with an h2 partner, `--h2-partner`), 3% one whole team
    (`--h2-opponents`).
  - h2's passing: a net seat makes h2's whole pass 8% of the time, falling
    linearly to 1.5% over 100 chunks (`--rule-pass START END`); otherwise
    h2 picks its partner card 15% of the time (`--rule-partner-card`).
  - Older versions: every 10 chunks the player is kept in `pool/`; once
    there is one, 15% of rounds have one team played by an older player
    (up to 8 drawn per chunk; `--pool-prob`, `--snap-every`). Their
    decisions aren't recorded.

  Each decision with a choice (by the net, or by h2) is one record (896
  bytes plus 24 per option) that feeds all four trainers.
- **Value targets**: a lambda-return per decision (`--lam 0.93`), not the
  final margin. A round's records are walked backwards over all four
  seats' turns: `G_t = ±((1 − λ) V_{t+1} + λ G_{t+1})`, the sign flipped
  when the next mover is an opponent, ending at the real margin. `V` is
  the critic from the chunk before (it sees all four hands), so the
  targets are bootstrapped rather than one noisy round outcome. The first
  chunk, with no critic yet, uses the margin; `--lam 1` always does.
- **Critic**: cross-entropy of that value (two-hot over the 61 bins), from
  the real deal; on call decisions also the value under the choice made
  (call / no call); first out; double win. It trains on half the fresh
  records (`--critic-frac 0.5`).
- **Teacher and player**: move scores regress onto the same value (units
  of 100 points); on
  h2's decisions (its seats and the forced passes) they also imitate h2's
  choice (`--bc`), and the call head imitates h2's calls. On the net's own chunks the call head regresses onto the critic's
  (value if calling − value if not); h2's records can't be used for that,
  since h2 calls only strong hands and the critic would learn that calling
  pays. Side tasks, supervised from the real deal at weight 1 (`--aux`):
  who holds each hidden card, who holds a bomb, who goes out first, a
  double win. The player also matches the
  teacher's scores on every option (distillation, `--distill`).
- **Sampler**: teacher-forced on the real deal, question by question.

Search is used only at play time. Search labels (`selfplay --q` in the old
pipeline) would be the next thing to add if Monte Carlo targets plateau,
as they did for `dmc1`.

### Actor-critic (`--pg`, dnet2)

The recipe above (dnet1) is Deep Monte Carlo: each move's score learns
the value of playing it, the actor plays the top score, and exploration
is random moves. With `--pg` the player is trained as a policy instead:

- Self-play samples each move from softmax(scores) (`--temperature 1`);
  each record keeps the log-probability of its choice.
- The played move's log-probability is pushed by its advantage: the
  lambda-return minus the value the critic of the chunk before gives the
  position (it sees all four hands), standardised per batch, with PPO's
  ratio clip (0.2) since the actor is one chunk behind.
- Entropy bonus 0.04, falling to 0.01 over 200 chunks (`--entropy`).
- No random moves, h2 seats, h2 passes or h2 imitation unless their
  flags are given; forced calls and the older-player pool stay.
- The teacher is distilled by KL between the two policies.
- Play and evaluation take the top move.

### Win probability (`--objective winprob`)

By default every value is the round's point margin, so a net plays each
round as if it were the only one: the game scores are an input, but
nothing it learns from depends on them. With `--objective winprob` the
round's outcome is instead the change in the team's chance of winning the
game to 1000, in thousandths of a game (`train/dnet/winprob.py`). The
critic, the call head (value if calling minus not), the lambda-returns and
the advantages all follow, and `dsearch:` scores a finished rollout the
same way (`src/dnet/winprob.rs`; the critic's header says which it
learned). At 0-0 a point of margin is worth about 0.57 units, so early
rounds play much as before; at 900-900 a round won 100-0 is worth +500
and one lost by any margin about -500, so near the end a safe Tichu, a
risky one, or a play that gives up points but goes out first are weighed
by what they do to the game, not to the round.

The chance of winning comes from a table, `nets/winprob.bin` (P(win) for
every pair of scores below 1000, by 5): value iteration over the round
outcomes (both teams' totals) of 20,000 dnet2 self-play rounds from 0-0,
assuming every later round is drawn from them. `python
train/dnet/winprob.py show` prints it; `build --data CHUNKS` rebuilds it
from a newer run's records, which also carry each team's round total
(896-byte records).

Turning it on in a running loop is safe: the first chunk on the new
objective retrains only the critic, on every record, from the real
outcomes (its old values are in points, so they can't be bootstrapped
from), and the player learns from it from the next chunk. Self-play starts
60% of its rounds from random scores, -200..995 for each team, so the
nets see the end of the game often. Judge the result with full games
(`tichu arena A B --games 1000`), since that is what it optimises; the
per-deal margin can go down.

## Running it

```sh
cargo build --release
python train/dnet/loop.py --dir runs/dnet --chunks 200     # --actor0 h2 to start from h2's games instead
# watch: runs/dnet/log.txt; play: tichu arena dsearch:runs/dnet/current best --rounds 1000
```

Defaults: 10,000 rounds per chunk; fresh data only: each chunk is trained
on once, one pass (`--window 1`, `--replay 1`; the critic on half of it),
batch 512 (sampler 128), lr 2e-4, mixed precision on the GPU. Every 5 chunks it evaluates the player against h2
(2000 deals) and the search bot against the player (200 deals), and keeps
the models in `snaps/`. Stop and re-run to resume. `--small` runs tiny
models for a smoke test; `scripts/check-dnet.sh` is the CI check.

Early evaluations favour small nets: a 512-wide player will look worse
than a small one for the first chunks, and keeps improving after a small
one plateaus. Judge sizes on long runs.

**On Dave's PC, with the pause UI:** `runs/dnet1/run.cmd` runs this loop
(`--dir runs\dnet1 --chunks 1000`, output in `runs\dnet1\console.txt`).
It's committed although `runs/` is ignored, so runctl ("Tichu runs" on
the desktop, or `runctl.cmd start dnet1`) lists it. Pause suspends the
loop and its self-play process; Stop then Start resumes after the last
finished chunk. Run `cargo build --release` first. For another run, copy
the folder and change the name in the file.

**dnet3** (started 2026-12-19) carries dnet2 on from its last checkpoint:
`--lr 2e-4 5e-5 --lr-chunks 4000`, `--entropy 0.01 0.005 --entropy-chunks
4000`, fresh deals (`--seed-base 100000`), six of dnet2's players in the
pool, the sampler trained every 4th chunk, and every 25 chunks an
evaluation against h2 and against dnet2's final player (`--eval-vs`).
Its `run.cmd` runs a copy of the code and `tichu.exe` kept in
`runs/dnet3/code`, so switching branches or rebuilding doesn't disturb
it, and tries again 90 s after a crash. The scheduled task `tichu-dnet3`
starts it at logon. To keep a run from coming back after a reboot,
disable its task as well as stopping it.

**dnet4** (`runs/dnet4/run.cmd`, not started yet) carries dnet3 on with
`--objective winprob`: dnet3's checkpoints and pool as they are when it
first runs, the learning rate from 1.5e-4 down to 5e-5 and the entropy
from 0.01 to 0.005 over 2000 chunks, and every 25 chunks 500 full-game
pairs against h2 and dnet2 (`--eval-games`) besides the usual 2000 deals.
dnet3 and dnet4 share one GPU, so running both at once halves each.

**Leak test:** `swapping_hidden_cards_changes_nothing_the_mover_sees` in
`tests/dnet.rs` shuffles the hidden cards among the other hands at many
points of real rounds and checks that the view, the features, the
player's scores and the searched move stay the same.

Single steps:

```sh
T=target/release/tichu
$T dselfplay --actor h2 --rounds 10000 --out data/d0            # or --actor dnet:PLAYER.dnet --explore 0.03
python train/dnet/train.py critic  --data data --out ck/critic.pt --export cur/critic.dnet
python train/dnet/train.py teacher --data data --critic ck/critic.pt --out ck/teacher.pt
python train/dnet/train.py player  --data data --critic ck/critic.pt --teacher ck/teacher.pt --out ck/player.pt --export cur/player.dnet
python train/dnet/train.py sampler --data data --out ck/sampler.pt --export cur/sampler.dnet
$T arena dsearch:cur dnet:cur/player.dnet --rounds 200
```

## On the desktop (RTX 2070 Super, 8 GB; Ryzen 7 3700X)

Expected, from measurements here and the sizes above (not yet run there):

- Self-play with the full-size player, 4 cores here: 162 rounds/s with no
  mixing, 93 with the loop's defaults. Most of the difference is h2's
  passing (14 ms per pass; its partner-card rule evaluates the hand with
  each possible gift), so it speeds up as `--rule-pass` decays. Expect
  roughly 250–400 rounds/s on the desktop's 16 threads, against 53–58 for
  `dmc.py` with the small net: under a minute per 10,000-round chunk.
- Records: about 66 per round, ~1 KB each, so a chunk is ~0.7 GB on disk and
  the same in RAM while it trains. Lower `--chunk-rounds` if memory is
  short.
- Training: all four models fit in 8 GB with room to spare (weights plus
  Adam state are well under 1 GB). The sampler is the slowest (48
  questions per record); with fp16 expect a few minutes per chunk for it
  and less for the others, so training, not self-play, sets the pace. Use
  `--sampler-every 2` to halve its share.
