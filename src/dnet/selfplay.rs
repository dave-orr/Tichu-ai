//! `tichu dselfplay`: rounds played by the player net (or any bot) in all
//! four seats, many at a time in lockstep, recording every decision with a
//! choice. One record feeds all three nets: the player (state, every
//! option, the choice, the round's outcome), the critic (the other three
//! hands from the real deal) and the deal sampler (the other seats' recent
//! actions and the real answers to its questions).
//!
//! Output: `PREFIX.rec` (fixed `REC_BYTES` records) and `PREFIX.opt`
//! (`MOVE_DIM / 8` bytes per option, in order; a record points at its
//! first). Layout of a record:
//!
//! ```text
//!   0 u32 round id        4 u32 first option   8 u16 options   10 u16 chosen
//!  12 i16 margin (mover's team, final)          14 u8 kind (DKind index)
//!  15 u8 first out (rel seat)   16 u8 double win (0 none, 1 us, 2 them)
//!  17 u8 bomb held by rel seat 1..3 (bits)     18 u8 bit 0 explored (random move),
//!                                                    bit 1 chosen by a rule bot,
//!                                                    bits 2-3 the mover's seat
//!  19 u8 sampler questions (0 = none)          20 3 × u16 known answers (0xffff = none)
//!  26 u16 decision index in the round           28 i16 my team's game score
//!  30 i16 their game score
//!  32 state flags (208 bytes)  240 critic hands (72)  312 sampler tokens (336)
//! 648 48 × (u8 question, u8 answer, 3 bytes answer mask)
//! 888 f32 log-probability the actor gave the chosen option when it sampled
//!     (--temperature > 0), else 0
//! 892 i16 my team's round total   894 i16 their round total   = 896 bytes
//! ```
//!
//! A round's records are contiguous, in decision order (seats of the old
//! pool are not recorded, so a round can skip decisions).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::bot::Bot;
use crate::deck::shuffled_deck;
use crate::engine::GameState;
use crate::types::*;

use super::agent::*;
use super::feat::*;
use super::nn::Player;
use super::step::{bot_answer, Stepper};

pub const REC_BYTES: usize = 896;
pub const OPT_BYTES: usize = MOVE_DIM / 8;

#[derive(Clone, Debug)]
pub struct Config {
    /// `dnet:PATH` or any bot name.
    pub actor: String,
    pub rounds: usize,
    pub threads: usize,
    pub seed: u64,
    /// Random move with this probability (net actor only).
    pub explore: f64,
    /// If > 0, sample moves from softmax(scores / temperature) instead
    /// (actor-critic; `explore` is then unused for moves).
    pub temperature: f64,
    /// Flip a Tichu/Grand call with this probability (net actor only).
    pub call_explore: f64,
    /// Games advanced in lockstep per thread.
    pub batch: usize,
    /// Start 60% of rounds from random game scores, -200..995 for each team
    /// (else 0-0).
    pub random_scores: bool,
    /// Net actor only. Share of rounds where one seat is h2 (its partner
    /// plays with an h2 partner).
    pub h2_partner: f64,
    /// Share of rounds where one whole team is h2.
    pub h2_opponents: f64,
    /// Older player nets; with probability `pool_prob` one team is played
    /// by one of them (not recorded).
    pub pool: Vec<String>,
    pub pool_prob: f64,
    /// Force a Grand / Small call the net declined, with this probability.
    pub force_grand: f64,
    pub force_small: f64,
    /// A net seat passes with h2's whole pass with this probability, else
    /// with h2's partner card with probability `rule_partner_card`.
    pub rule_pass: f64,
    pub rule_partner_card: f64,
}

impl Config {
    pub fn new(actor: &str, rounds: usize) -> Config {
        Config {
            actor: actor.into(),
            rounds,
            threads: 1,
            seed: 1,
            explore: 0.0,
            temperature: 0.0,
            call_explore: 0.0,
            batch: 64,
            random_scores: true,
            h2_partner: 0.0,
            h2_opponents: 0.0,
            pool: vec![],
            pool_prob: 0.0,
            force_grand: 0.0,
            force_small: 0.0,
            rule_pass: 0.0,
            rule_partner_card: 0.0,
        }
    }
}

/// Who plays a seat this round.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Net,
    Rule,
    /// Pool net `i` (not recorded).
    Old(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PassMode {
    Net,
    Rule,
    RulePartner,
}

struct Pending {
    rec: Vec<u8>,
    opts: Vec<u8>,
    seat: Seat,
}

struct Game {
    step: Stepper,
    recs: Vec<Pending>,
    roles: [Role; 4],
    pass_mode: [PassMode; 4],
    /// The rule bot for `Role::Rule` seats and forced passes.
    bots: [Option<Box<dyn Bot>>; 4],
    pass_cache: [Option<PassInfo>; 4],
    round: u32,
}

fn holds_bomb(hand: &[Card]) -> bool {
    let s = CardSet::from_cards(hand);
    let mut n = [0u8; 15];
    for c in &s.cards() {
        if let Some(r) = c.rank() {
            n[r as usize] += 1;
        }
    }
    if n.iter().any(|&k| k == 4) {
        return true;
    }
    Suit::ALL.iter().any(|&suit| {
        let mut run = 0;
        (2..=14u8).any(|r| {
            run = if s.contains(Card::normal(suit, r)) { run + 1 } else { 0 };
            run >= 5
        })
    })
}

fn new_game(cfg: &Config, rng: &mut StdRng, round: u32) -> Game {
    let mut st = GameState::new(Settings::default());
    if cfg.random_scores && rng.gen::<f64>() < 0.6 {
        st.scores = [0, 1].map(|_| (rng.gen_range(-40..200) * 5) as i32);
    }
    st.start_round(shuffled_deck(rng));
    let mut roles = [Role::Net; 4];
    let mut pass_mode = [PassMode::Net; 4];
    let rule_name = if cfg.actor.starts_with("dnet:") { "h2" } else { cfg.actor.as_str() };
    if !cfg.actor.starts_with("dnet:") {
        roles = [Role::Rule; 4];
    } else {
        let u = rng.gen::<f64>();
        if u < cfg.h2_partner {
            roles[rng.gen_range(0..4)] = Role::Rule;
        } else if u < cfg.h2_partner + cfg.h2_opponents {
            let t = rng.gen_range(0..2);
            roles[t] = Role::Rule;
            roles[t + 2] = Role::Rule;
        } else if !cfg.pool.is_empty() && rng.gen::<f64>() < cfg.pool_prob {
            let t = rng.gen_range(0..2);
            let i = rng.gen_range(0..cfg.pool.len());
            roles[t] = Role::Old(i);
            roles[t + 2] = Role::Old(i);
        }
        for s in 0..4 {
            if roles[s] == Role::Net {
                let u = rng.gen::<f64>();
                pass_mode[s] = if u < cfg.rule_pass {
                    PassMode::Rule
                } else if u < cfg.rule_pass + cfg.rule_partner_card {
                    PassMode::RulePartner
                } else {
                    PassMode::Net
                };
            }
        }
    }
    let bots: [Option<Box<dyn Bot>>; 4] = std::array::from_fn(|s| {
        let needed = roles[s] == Role::Rule || pass_mode[s] != PassMode::Net;
        let seed = rng.gen::<u64>() ^ s as u64;
        needed.then(|| crate::bots::by_name(rule_name, seed).expect("unknown actor bot"))
    });
    Game { step: Stepper::new(st), recs: vec![], roles, pass_mode, bots, pass_cache: [None; 4], round }
}

/// Should the rule bot answer this question for a net seat (forced pass)?
fn rule_answers(g: &Game, q: &super::step::Query) -> bool {
    match (g.roles[q.seat], g.pass_mode[q.seat], q.kind) {
        (Role::Rule, _, _) => true,
        (Role::Net, PassMode::Rule, DKind::Give(_)) => true,
        // The partner is rel seat 2 (Give index 1).
        (Role::Net, PassMode::RulePartner, DKind::Give(1)) => true,
        _ => false,
    }
}

/// Encode one decision (everything but the outcome).
fn record(
    game: &Game,
    view: &crate::view::PlayerView,
    q: &super::step::Query,
    f: &Feat,
    chosen: usize,
    explored: bool,
    rule: bool,
) -> Pending {
    let st = &game.step.state;
    let me = q.seat;
    let cw = st.settings.clockwise;
    let mut r = vec![0u8; REC_BYTES];
    r[0..4].copy_from_slice(&game.round.to_le_bytes());
    r[8..10].copy_from_slice(&(q.options.len() as u16).to_le_bytes());
    r[10..12].copy_from_slice(&(chosen as u16).to_le_bytes());
    r[14] = match q.kind {
        DKind::Grand => 0,
        DKind::Small => 1,
        DKind::Give(k) => 2 + k as u8,
        DKind::Play => 5,
        DKind::Bomb => 6,
        DKind::Wish => 7,
        DKind::Dragon => 8,
    };
    let mut bombs = 0u8;
    for k in 1..4 {
        if holds_bomb(&st.players[abs_of(me, k, cw)].hand) {
            bombs |= 1 << (k - 1);
        }
    }
    r[17] = bombs;
    r[18] = explored as u8 | (rule as u8) << 1 | (me as u8) << 2;
    r[20..26].copy_from_slice(&[0xff; 6]);
    r[26..28].copy_from_slice(&(game.step.decisions as u16).to_le_bytes());
    let t = team_for_seat(me);
    r[28..30].copy_from_slice(&(st.scores[t].clamp(-32000, 32000) as i16).to_le_bytes());
    r[30..32].copy_from_slice(&(st.scores[1 - t].clamp(-32000, 32000) as i16).to_le_bytes());
    r[32..240].copy_from_slice(&f.state.bytes());
    r[240..312].copy_from_slice(&encode_critic_extra(st, me).bytes());
    if st.phase == Phase::Playing {
        let qs = Questions::of(view);
        if !qs.is_empty() {
            let w = walk(&view.log, me, cw);
            r[312..648].copy_from_slice(&encode_sampler_tokens(&w).bytes());
            let targets = sampler_targets(st, view, &qs);
            r[19] = targets.len() as u8;
            for (k, (qq, a, m)) in targets.iter().enumerate() {
                let o = 648 + 5 * k;
                r[o] = *qq;
                r[o + 1] = *a;
                r[o + 2..o + 5].copy_from_slice(&m.to_le_bytes()[..3]);
            }
            for (k, a) in qs.known.iter().enumerate().take(3) {
                r[20 + 2 * k..22 + 2 * k].copy_from_slice(&(*a as u16).to_le_bytes());
            }
        }
    }
    let opts: Vec<u8> = f.moves.iter().flat_map(|m| m.bytes()).collect();
    Pending { rec: r, opts, seat: me }
}

/// Fill in the outcome of a finished round.
fn finish(game: &mut Game) -> Vec<Pending> {
    let res = game.step.state.last_result().expect("round without result").clone();
    let cw = game.step.state.settings.clockwise;
    let mut out = std::mem::take(&mut game.recs);
    for p in out.iter_mut() {
        let t = team_for_seat(p.seat);
        let margin = (res.total(t) - res.total(1 - t)).clamp(-32000, 32000) as i16;
        p.rec[12..14].copy_from_slice(&margin.to_le_bytes());
        p.rec[892..894].copy_from_slice(&(res.total(t).clamp(-32000, 32000) as i16).to_le_bytes());
        p.rec[894..896].copy_from_slice(&(res.total(1 - t).clamp(-32000, 32000) as i16).to_le_bytes());
        p.rec[15] = rel_of(p.seat, res.out_order[0], cw) as u8;
        p.rec[16] = match res.double_victory {
            None => 0,
            Some(team) if team == t => 1,
            Some(_) => 2,
        };
    }
    out
}

/// Play `cfg.rounds` rounds and write `PREFIX.rec` / `PREFIX.opt`.
/// Returns (rounds, records).
pub fn run(cfg: &Config, prefix: &str) -> Result<(usize, usize), String> {
    // nets[0]: the actor; nets[1 + i]: pool net i.
    let mut nets: Vec<Arc<Player>> = vec![];
    match cfg.actor.strip_prefix("dnet:") {
        Some(p) => nets.push(shared_player(p)?),
        None => {
            crate::bots::by_name(&cfg.actor, 0).ok_or(format!("unknown actor {}", cfg.actor))?;
        }
    }
    for p in &cfg.pool {
        nets.push(shared_player(p)?);
    }
    let mut rec_out = BufWriter::new(File::create(format!("{prefix}.rec")).map_err(|e| e.to_string())?);
    let mut opt_out = BufWriter::new(File::create(format!("{prefix}.opt")).map_err(|e| e.to_string())?);
    let started = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::sync_channel::<Vec<Pending>>(256);
    let threads = cfg.threads.max(1);
    let mut n_recs = 0usize;
    let mut n_rounds = 0usize;
    std::thread::scope(|sc| -> Result<(), String> {
        for t in 0..threads {
            let tx = tx.clone();
            let started = started.clone();
            let nets = nets.clone();
            let cfg = cfg.clone();
            sc.spawn(move || worker(&cfg, &nets, t, &started, tx));
        }
        drop(tx);
        let mut opt_index: u32 = 0;
        for recs in rx {
            n_rounds += 1;
            for mut p in recs {
                p.rec[4..8].copy_from_slice(&opt_index.to_le_bytes());
                opt_index += (p.opts.len() / OPT_BYTES) as u32;
                rec_out.write_all(&p.rec).map_err(|e| e.to_string())?;
                opt_out.write_all(&p.opts).map_err(|e| e.to_string())?;
                n_recs += 1;
            }
        }
        Ok(())
    })?;
    rec_out.flush().map_err(|e| e.to_string())?;
    opt_out.flush().map_err(|e| e.to_string())?;
    Ok((n_rounds, n_recs))
}

fn worker(cfg: &Config, nets: &[Arc<Player>], t: usize, started: &AtomicUsize, tx: mpsc::SyncSender<Vec<Pending>>) {
    let mut rng = StdRng::seed_from_u64(cfg.seed.wrapping_mul(1_000_003).wrapping_add(t as u64));
    let claim = |started: &AtomicUsize| {
        let k = started.fetch_add(1, Ordering::SeqCst);
        if k < cfg.rounds { Some(k as u32) } else { None }
    };
    let mut games: Vec<Game> = vec![];
    for _ in 0..cfg.batch.max(1) {
        match claim(started) {
            Some(k) => games.push(new_game(cfg, &mut rng, k)),
            None => break,
        }
    }
    while !games.is_empty() {
        // Bring every game to a decision for a net (or its end); rule-bot
        // decisions are answered on the way.
        let mut waiting: Vec<(usize, usize, Feat, super::step::Query, crate::view::PlayerView)> = vec![];
        let mut gi = 0;
        while gi < games.len() {
            let g = &mut games[gi];
            loop {
                let Some(q) = g.step.query() else { break };
                if q.options.len() == 1 {
                    g.step.answer(0);
                    continue;
                }
                let q = q.clone();
                if rule_answers(g, &q) {
                    let view = g.step.state.view(q.seat);
                    let bot = g.bots[q.seat].as_mut().expect("rule seat without a bot");
                    let i = bot_answer(bot.as_mut(), &g.step.state, &q, &mut g.pass_cache);
                    let f = featurize(&view, &q);
                    let p = record(g, &view, &q, &f, i, false, true);
                    g.recs.push(p);
                    g.step.answer(i);
                    continue;
                }
                break;
            }
            if g.step.query().is_none() {
                let recs = finish(g);
                if tx.send(recs).is_err() {
                    return;
                }
                match claim(started) {
                    Some(k) => {
                        games[gi] = new_game(cfg, &mut rng, k);
                        continue;
                    }
                    None => {
                        games.swap_remove(gi);
                        continue;
                    }
                }
            }
            let q = g.step.query().unwrap().clone();
            let model = match g.roles[q.seat] {
                Role::Old(i) => 1 + i,
                _ => 0,
            };
            let view = g.step.state.view(q.seat);
            waiting.push((gi, model, featurize(&view, &q), q, view));
            gi += 1;
        }
        for (m, net) in nets.iter().enumerate() {
            let group: Vec<usize> = (0..waiting.len()).filter(|&k| waiting[k].1 == m).collect();
            if group.is_empty() {
                continue;
            }
            let refs: Vec<&Feat> = group.iter().map(|&k| &waiting[k].2).collect();
            let verdicts = evaluate(net, &refs);
            for (&k, v) in group.iter().zip(verdicts) {
                let (gi, _, f, q, view) = &waiting[k];
                let g = &mut games[*gi];
                if m > 0 {
                    g.step.answer(v.best(0.0));
                    continue;
                }
                let greedy = v.best(0.0);
                let force = match q.kind {
                    DKind::Grand => cfg.force_grand,
                    DKind::Small => cfg.force_small,
                    _ => 0.0,
                };
                let (i, logp) = explore_sampled(&v, cfg.explore, cfg.temperature, cfg.call_explore, force, &mut rng);
                let mut p = record(g, view, q, f, i, i != greedy, false);
                p.rec[888..892].copy_from_slice(&logp.to_le_bytes());
                g.recs.push(p);
                g.step.answer(i);
            }
        }
    }
}
