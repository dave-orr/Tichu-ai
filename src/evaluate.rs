//! What a real player's choices cost, by the net's reckoning: for one seat
//! of a logged round, every decision where the player and the net chose
//! differently, with how much better (or worse) the net's choice does.
//! dave-orr/tichu's game analysis asks for this through `tichu evaluate`.
//!
//! The round is rebuilt from the server's round log as in `analyze`. At each
//! of the seat's decisions (its pass, every on-turn play or pass with a
//! choice, the Mah Jong wish, the Dragon gift) the net picks from the
//! decider's own view (exactly as `best` would at the table). Where it
//! picks something else than the player did, both choices are played out on
//! the same guessed deals: the hidden hands drawn from the decider's view
//! (for plays, by the player net's card-holding head, with the other seats'
//! passes guessed by `passfill`; for the pass, uniformly, since nothing is
//! known yet), then the rest of the round with the player net in every
//! seat. Each rollout's value is the round's outcome for the decider's team
//! in three units:
//!
//! - `margin`: the round's point margin;
//! - `hand`: the change in the team's chance of winning the game, from 0-0
//!   (thousandths of a game, `dnet::winprob`), as if the hand were the
//!   first of a game;
//! - `game`: the same from the game's real score before the round.
//!
//! The deltas are the net's choice minus the player's, mean over the deals,
//! with their standard errors (the deals are shared, so the pairing cancels
//! most of the deal's luck). Positive: the net's choice looks better.
//!
//! Choices that differ only in suits (the same ranks and specials) count as
//! the same and are not played out. Not covered, as in `analyze`: Grand and
//! Small Tichu calls, and bombs out of turn. Rollouts make no Small Tichu
//! calls, except that during a pass rollout the decider's seat calls Small
//! Tichu if and only if the player did in the real round.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;

use crate::analyze::{PassSuggestion, Suggestion};
use crate::dnet::agent::{self, evaluate as net_eval, featurize, shared_player, Feat};
use crate::dnet::feat::{abs_of, DKind, Opt};
use crate::dnet::nn::Player;
use crate::dnet::search::{rebuild, sample_deals_from_holdings};
use crate::dnet::step::{Query, Stepper};
use crate::dnet::winprob;
use crate::engine::{Action, GameState, Pending};
use crate::humanlog::{self, RoundLog};
use crate::types::*;

#[derive(Debug, Clone)]
pub struct EvalConfig {
    /// The player net (`best`'s by default).
    pub net: String,
    /// Guessed deals per disagreement.
    pub deals: usize,
    pub threads: usize,
}

impl Default for EvalConfig {
    fn default() -> Self {
        EvalConfig { net: crate::bots::BEST_NET.to_string(), deals: 32, threads: 2 }
    }
}

/// Mean (net's choice − player's) over the deals, and its standard error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Delta {
    pub margin: f64,
    pub margin_se: f64,
    pub hand: f64,
    pub hand_se: f64,
    pub game: f64,
    pub game_se: f64,
}

/// One of the seat's decisions.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Graded {
    /// "pass" (the card pass), "play" (an on-turn play or pass), "wish", "dragon".
    pub kind: &'static str,
    /// Index into the log's `actions` of the player's action (None for the card pass).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<usize>,
    /// The net's choice (the pass is in `pass`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<Suggestion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass: Option<PassSuggestion>,
    /// The player chose the same (up to suits).
    pub same: bool,
    /// Only where they differ.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<Delta>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Evaluation {
    pub net: String,
    pub seat: Seat,
    pub deals: usize,
    pub decisions: Vec<Graded>,
}

/// A disagreement to play out: the deals, and the two choices on each.
struct Job {
    /// Index into the output decisions.
    out: usize,
    /// Start states, one per deal.
    starts: Vec<GameState>,
    /// The two choices: [net, player].
    choices: [Choice; 2],
}

#[derive(Clone)]
enum Choice {
    /// Answer the rollout's first question with this option.
    First(Opt),
    /// The seat's whole pass, by rel seat 1..3 (Stepper pick order), and its Small call.
    Pass { picks: [Card; 3], small: bool },
}

/// Ranks and specials of a set of cards, suits ignored.
fn shape(cards: &[Card]) -> Vec<String> {
    let mut v: Vec<String> = cards
        .iter()
        .map(|c| match c.suit() {
            Some(_) => format!("r{:?}", c.rank()),
            None => format!("{c:?}"),
        })
        .collect();
    v.sort();
    v
}

fn same_choice(a: &Opt, b: &Opt) -> bool {
    match (a, b) {
        (Opt::Play(x), Opt::Play(y)) => shape(&x.cards) == shape(&y.cards) && x.phoenix_as == y.phoenix_as,
        _ => a == b,
    }
}

fn suggestion_of(o: &Opt) -> Option<Suggestion> {
    Some(match o {
        Opt::Play(c) => Suggestion::Play { cards: c.cards.clone(), phoenix_as: c.phoenix_as },
        Opt::Pass => Suggestion::Pass,
        Opt::Wish(r) => Suggestion::Wish { rank: *r },
        Opt::Dragon(s) => Suggestion::Dragon { to: *s },
        _ => return None,
    })
}

/// The option matching the player's logged action, from the state before it.
fn player_option(q: &Query, action: &Action, state: &GameState) -> Option<usize> {
    match action {
        Action::PassTurn { .. } => q.options.iter().position(|o| *o == Opt::Pass),
        Action::Play { cards, phoenix_as, .. } => {
            let set = CardSet::from_cards(cards);
            let cands: Vec<usize> = (0..q.options.len())
                .filter(|&i| matches!(&q.options[i], Opt::Play(c) if CardSet::from_cards(&c.cards) == set))
                .collect();
            // An ambiguous Phoenix: the reading the play took.
            let mut g = state.clone();
            let rank = g.apply(action).ok().and_then(|_| g.trick_plays.last().map(|t| t.combo.rank));
            cands
                .iter()
                .copied()
                .find(|&i| matches!(&q.options[i], Opt::Play(c) if phoenix_as.is_some() && c.phoenix_as == *phoenix_as))
                .or_else(|| cands.iter().copied().find(|&i| matches!(&q.options[i], Opt::Play(c) if Some(c.rank) == rank)))
                .or(cands.first().copied())
        }
        Action::Wish { rank, .. } => q.options.iter().position(|o| *o == Opt::Wish(*rank)),
        Action::GiveDragon { to, .. } => q.options.iter().position(|o| *o == Opt::Dragon(*to)),
        _ => None,
    }
}

fn seed_for(round: u32, k: usize) -> u64 {
    0xe7a1_0000_0000 + ((round as u64) << 16) + k as u64
}

/// Grade `seat`'s decisions in the logged round.
pub fn evaluate(log: &RoundLog, seat: Seat, cfg: &EvalConfig) -> Result<Evaluation, String> {
    if seat > 3 {
        return Err("seat must be 0..3".into());
    }
    if log.actions.is_empty() {
        return Err("the log has no actions".into());
    }
    let net = shared_player(&cfg.net)?;
    let deals = cfg.deals.max(2);
    let pass_state = humanlog::pass_state(log)?;
    let replay = humanlog::replay(log)?;
    let me = log.players.iter().find(|p| p.seat == seat).ok_or("seat not in the log")?;
    let called_small = me.tichu_call == TichuCall::Small;

    let mut out: Vec<Graded> = vec![];
    let mut jobs: Vec<Job> = vec![];

    // The card pass.
    if let (Some(l), Some(p), Some(r)) = (me.passed_left, me.passed_partner, me.passed_right) {
        let view = pass_state.view(seat);
        let ai = agent::net_pass(&net, &view);
        let human = PassInfo { left: l, partner: p, right: r };
        let same = shape(&ai.cards()) == shape(&human.cards())
            && [ai.left, ai.partner, ai.right].iter().zip([l, p, r]).all(|(a, h)| shape(&[*a]) == shape(&[h]));
        out.push(Graded {
            kind: "pass",
            action: None,
            suggestion: None,
            pass: Some(PassSuggestion { seat, left: ai.left, partner: ai.partner, right: ai.right }),
            same,
            delta: None,
        });
        if !same {
            let mut rng = StdRng::seed_from_u64(seed_for(log.round_number, 0));
            let mine = &pass_state.players[seat].hand;
            let mut rest: Vec<Card> = crate::deck::create_deck().into_iter().filter(|c| !mine.contains(c)).collect();
            let grand: Vec<bool> = (0..4)
                .map(|s| log.players.iter().any(|p| p.seat == s && p.tichu_call == TichuCall::Grand))
                .collect();
            let starts = (0..deals)
                .map(|_| {
                    rest.shuffle(&mut rng);
                    let mut it = rest.iter().copied();
                    let mut deck = vec![];
                    for s in 0..4 {
                        if s == seat {
                            deck.extend_from_slice(&log.players.iter().find(|p| p.seat == s).unwrap().initial_hand);
                        } else {
                            deck.extend(it.by_ref().take(14));
                        }
                    }
                    let mut g = GameState::new(pass_state.settings);
                    g.start_round(deck);
                    g.scores = log.scores_before_round;
                    for s in 0..4 {
                        g.apply(&Action::GrandTichu { seat: s, call: grand[s] }).expect("grand call");
                    }
                    g
                })
                .collect();
            let cw = pass_state.settings.clockwise;
            let picks = |p: &PassInfo| {
                std::array::from_fn(|k| {
                    let dest = abs_of(seat, k + 1, cw);
                    p.cards().into_iter().find(|&c| p.recipient(seat, c) == Some(dest)).unwrap()
                })
            };
            jobs.push(Job {
                out: out.len() - 1,
                starts,
                choices: [
                    Choice::Pass { picks: picks(&ai), small: called_small },
                    Choice::Pass { picks: picks(&human), small: called_small },
                ],
            });
        }
    }

    // Play-phase decisions, in order (every step but the trick awards is one logged action).
    let mut action = 0usize;
    for step in &replay.steps {
        if matches!(step.action, Action::ResolveTrick) {
            continue;
        }
        let k = action;
        action += 1;
        let state = &step.state;
        let (kind, q) = match (&step.action, state.pending()) {
            (Action::Play { seat: s, .. } | Action::PassTurn { seat: s }, Pending::Turn(t)) if *s == t && t == seat => {
                let plays = state.legal_plays(t);
                if plays.is_empty() {
                    continue;
                }
                ("play", agent::play_query(&state.view(t), &plays, state.can_pass(t)))
            }
            (Action::Wish { seat: s, .. }, _) if *s == seat => ("wish", agent::wish_query(&state.view(seat))),
            (Action::GiveDragon { seat: s, .. }, _) if *s == seat => ("dragon", agent::dragon_query(&state.view(seat))),
            _ => continue,
        };
        if q.options.len() < 2 {
            continue;
        }
        let Some(hi) = player_option(&q, &step.action, state) else { continue };
        let view = state.view(seat);
        let f = featurize(&view, &q);
        let ai = net_eval(&net, &[&f]).pop().unwrap().best(0.0);
        let same = same_choice(&q.options[ai], &q.options[hi]);
        out.push(Graded { kind, action: Some(k), suggestion: suggestion_of(&q.options[ai]), pass: None, same, delta: None });
        if same {
            continue;
        }
        let mut rng = StdRng::seed_from_u64(seed_for(log.round_number, k + 1));
        let starts: Vec<GameState> = if kind == "play" {
            sample_deals_from_holdings(&net, &view, &f.state, deals, &mut rng)
                .iter()
                .map(|d| rebuild(&view, d, &mut rng))
                .collect()
        } else {
            // The wish and the Dragon gift: the holdings head is trained on play questions, so
            // ask it as if this seat were to play; the hidden cards are what matter.
            let pq = Query { seat, kind: DKind::Play, options: vec![Opt::Pass], picks: [None; 3] };
            let pf = featurize(&view, &pq);
            sample_deals_from_holdings(&net, &view, &pf.state, deals, &mut rng)
                .iter()
                .map(|d| rebuild(&view, d, &mut rng))
                .collect()
        };
        jobs.push(Job {
            out: out.len() - 1,
            starts,
            choices: [Choice::First(q.options[ai].clone()), Choice::First(q.options[hi].clone())],
        });
    }

    // Play everything out: rollouts (job, deal, choice), split over threads.
    let mut rolls: Vec<(usize, usize, usize)> = vec![];
    for (j, job) in jobs.iter().enumerate() {
        for d in 0..job.starts.len() {
            for c in 0..2 {
                rolls.push((j, d, c));
            }
        }
    }
    let before = [log.scores_before_round[team_for_seat(seat)], log.scores_before_round[1 - team_for_seat(seat)]];
    let threads = cfg.threads.max(1).min(rolls.len().max(1));
    let mut values: Vec<Option<[f64; 3]>> = vec![None; rolls.len()];
    std::thread::scope(|sc| {
        let chunk = rolls.len().div_ceil(threads).max(1);
        let handles: Vec<_> = rolls
            .chunks(chunk)
            .enumerate()
            .map(|(t, part)| {
                let jobs = &jobs;
                let net = &net;
                sc.spawn(move || (t * chunk, play_out(net, jobs, part, seat, before)))
            })
            .collect();
        for h in handles {
            let (base, vals) = h.join().expect("evaluation thread panicked");
            for (i, v) in vals.into_iter().enumerate() {
                values[base + i] = v;
            }
        }
    });

    for (j, job) in jobs.iter().enumerate() {
        let mut diffs: Vec<[f64; 3]> = vec![];
        for d in 0..job.starts.len() {
            let at = |c: usize| rolls.iter().position(|&r| r == (j, d, c)).and_then(|i| values[i]);
            if let (Some(a), Some(h)) = (at(0), at(1)) {
                diffs.push([a[0] - h[0], a[1] - h[1], a[2] - h[2]]);
            }
        }
        if diffs.len() < 2 {
            continue;
        }
        let n = diffs.len() as f64;
        let stat = |u: usize| {
            let m = diffs.iter().map(|d| d[u]).sum::<f64>() / n;
            let var = diffs.iter().map(|d| (d[u] - m).powi(2)).sum::<f64>() / (n - 1.0);
            (m, (var / n).sqrt())
        };
        let (margin, margin_se) = stat(0);
        let (hand, hand_se) = stat(1);
        let (game, game_se) = stat(2);
        out[job.out].delta = Some(Delta { margin, margin_se, hand, hand_se, game, game_se });
    }

    Ok(Evaluation { net: cfg.net.clone(), seat, deals, decisions: out })
}

/// Most rows in one forward pass.
const BATCH: usize = 1024;

/// Run rollouts in lockstep to the end of the round; each one's value
/// [margin, hand equity, game equity] for `seat`'s team, or None if the
/// choice couldn't be made on that deal.
fn play_out(net: &Player, jobs: &[Job], part: &[(usize, usize, usize)], seat: Seat, before: [i32; 2]) -> Vec<Option<[f64; 3]>> {
    struct R {
        st: Stepper,
        choice: Choice,
        first: bool,
        failed: bool,
    }
    let mut rs: Vec<R> = part
        .iter()
        .map(|&(j, d, c)| {
            let job = &jobs[j];
            let st = match job.choices[c] {
                Choice::First(_) => Stepper::rollout(job.starts[d].clone()),
                Choice::Pass { .. } => Stepper::new(job.starts[d].clone()),
            };
            R { st, choice: job.choices[c].clone(), first: true, failed: false }
        })
        .collect();
    loop {
        let mut feats: Vec<Feat> = vec![];
        let mut who: Vec<usize> = vec![];
        for (i, r) in rs.iter_mut().enumerate() {
            if r.failed || feats.len() >= BATCH {
                continue;
            }
            loop {
                let Some(q) = r.st.query() else { break };
                // The choice being tested.
                let forced = match &r.choice {
                    Choice::First(o) if r.first => {
                        r.first = false;
                        if q.seat != seat {
                            r.failed = true;
                            break;
                        }
                        let found = q.options.iter().position(|x| x == o);
                        if found.is_none() {
                            r.failed = true;
                            break;
                        }
                        found
                    }
                    Choice::Pass { picks, .. } if q.seat == seat && matches!(q.kind, DKind::Give(_)) => {
                        let DKind::Give(k) = q.kind else { unreachable!() };
                        let found = q.options.iter().position(|x| *x == Opt::Give(picks[k]));
                        if found.is_none() {
                            r.failed = true;
                            break;
                        }
                        found
                    }
                    Choice::Pass { small, .. } if q.seat == seat && q.kind == DKind::Small => Some(*small as usize),
                    _ if q.options.len() == 1 => Some(0),
                    _ => None,
                };
                match forced {
                    Some(k) => r.st.answer(k),
                    None => {
                        let q = q.clone();
                        feats.push(featurize(&r.st.state.view(q.seat), &q));
                        who.push(i);
                        break;
                    }
                }
            }
        }
        if who.is_empty() {
            break;
        }
        let refs: Vec<&Feat> = feats.iter().collect();
        for (i, v) in who.into_iter().zip(net_eval(net, &refs)) {
            rs[i].st.answer(v.best(0.0));
        }
    }
    let table = winprob::table();
    let team = team_for_seat(seat);
    rs.into_iter()
        .map(|r| {
            if r.failed {
                return None;
            }
            let res = r.st.state.last_result()?;
            let t = [res.total(team), res.total(1 - team)];
            Some([(t[0] - t[1]) as f64, table.equity([0, 0], t) as f64, table.equity(before, t) as f64])
        })
        .collect()
}
