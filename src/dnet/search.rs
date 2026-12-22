//! `dsearch:DIR`: the player net plus search for plays, wishes and Dragon
//! gifts. Calls, card passing and out-of-turn bombs skip search.
//!
//! At a decision with more than one option: take the net's top 6 moves;
//! draw 48 guesses at the hidden hands (and the passes between the other
//! seats) from the deal sampler and keep up to 32 distinct ones (a second
//! draw if the first falls short); play each move on each deal and then 6
//! more decisions with the player net in every seat; score the position
//! reached with the critic (or the real margin if the round ended). The
//! move with the best mean wins. Rollouts are split over 3 threads, and
//! each thread advances its rollouts in lockstep, so every step is one
//! batched forward pass.
//!
//! DIR holds `player.dnet`, `critic.dnet` and (optionally) `sampler.dnet`.
//! Without a sampler, the player's card-holding head guesses the hands
//! (the backup sampler) and `passfill::guess_passes` the passes.

use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::bot::Bot;
use crate::engine::GameState;
use crate::types::*;
use crate::view::PlayerView;

use super::agent::*;
use super::feat::*;
use super::nn::{Critic, Player, Sampler};
use super::step::{Query, Stepper};

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub top_k: usize,
    pub draw: usize,
    pub keep: usize,
    pub rounds: usize,
    pub depth: usize,
    pub threads: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        SearchConfig { top_k: 6, draw: 48, keep: 32, rounds: 2, depth: 6, threads: 3 }
    }
}

pub struct Models {
    pub player: Arc<Player>,
    pub critic: Arc<Critic>,
    pub sampler: Option<Arc<Sampler>>,
}

impl Models {
    pub fn load(dir: &str) -> Result<Models, String> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<String, (Arc<Player>, Arc<Critic>, Option<Arc<Sampler>>)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(Default::default);
        if let Some((p, c, s)) = cache.lock().unwrap().get(dir) {
            return Ok(Models { player: p.clone(), critic: c.clone(), sampler: s.clone() });
        }
        let player = shared_player(&format!("{dir}/player.dnet"))?;
        let critic = Arc::new(Critic::load(&format!("{dir}/critic.dnet"))?);
        let sp = format!("{dir}/sampler.dnet");
        let sampler = if std::path::Path::new(&sp).exists() { Some(Arc::new(Sampler::load(&sp)?)) } else { None };
        cache.lock().unwrap().insert(dir.to_string(), (player.clone(), critic.clone(), sampler.clone()));
        Ok(Models { player, critic, sampler })
    }
}

/// One guessed deal: all four hands and, if guessed, all four passes.
#[derive(Clone, Debug, PartialEq)]
pub struct Deal {
    pub hands: [Vec<Card>; 4],
    pub passes: Option<[PassInfo; 4]>,
}

fn sample_masked<R: Rng>(logits: &[f32], mask: u32, rng: &mut R) -> Option<usize> {
    let m = logits.iter().enumerate().filter(|(i, _)| mask >> i & 1 != 0).map(|(_, &l)| l).fold(f32::MIN, f32::max);
    let mut w = [0f64; 32];
    let mut total = 0.0;
    for (i, &l) in logits.iter().enumerate() {
        if mask >> i & 1 != 0 {
            w[i] = ((l - m) as f64).exp();
            total += w[i];
        }
    }
    if total <= 0.0 {
        return None;
    }
    let mut x = rng.gen::<f64>() * total;
    for (i, &wi) in w.iter().enumerate().take(logits.len()) {
        if mask >> i & 1 != 0 {
            if x < wi {
                return Some(i);
            }
            x -= wi;
        }
    }
    (0..logits.len()).rev().find(|i| mask >> i & 1 != 0)
}

/// Draw `n` deals from the sampler for `view` (during play).
pub fn sample_deals<R: Rng>(s: &Sampler, view: &PlayerView, state_bits: &Bits, n: usize, rng: &mut R) -> Vec<Deal> {
    let q = Questions::of(view);
    let me = view.seat;
    let cw = view.settings.clockwise;
    let w = walk(&view.log, me, cw);
    let mut sx = vec![0.0; STATE_DIM];
    state_bits.write_f32(&mut sx);
    let mut tx = vec![0.0; SAMPLER_TOKEN_DIM];
    encode_sampler_tokens(&w).write_f32(&mut tx);
    let ctx = s.context(&sx, &tx);
    let qw = s.qwidth;
    let mut acc0 = vec![0.0; qw];
    for &a in &q.known {
        s.add_answer(&mut acc0, a);
    }
    let mut acc: Vec<f32> = (0..n).flat_map(|_| acc0.iter().copied()).collect();
    let mut cap: Vec<[usize; 3]> = vec![q.capacity; n];
    let mut hands: Vec<[CardSet; 4]> = vec![[CardSet::EMPTY; 4]; n];
    for &a in &q.known {
        let (ci, r) = (a / 3, a % 3 + 1);
        for h in hands.iter_mut() {
            h[r].insert(Card::from_index(ci));
        }
    }
    for &ci in &q.cards {
        let logits = s.step(&ctx, &acc, &vec![ci; n], n);
        for d in 0..n {
            let mask = (0..3).filter(|&k| cap[d][k] > 0).fold(0u32, |m, k| m | 1 << k);
            let k = sample_masked(&logits[d * Q_OUT..d * Q_OUT + 3], mask, rng).unwrap_or(0);
            cap[d][k] = cap[d][k].saturating_sub(1);
            hands[d][k + 1].insert(Card::from_index(ci));
            s.add_answer(&mut acc[d * qw..(d + 1) * qw], ci * 3 + k);
        }
    }
    let mut ranks: Vec<[Option<usize>; 6]> = vec![[None; 6]; n];
    if q.passes {
        let played = played_by(&view.log);
        for (p, &(_, ta)) in PASS_PAIRS.iter().enumerate() {
            let logits = s.step(&ctx, &acc, &vec![56 + p; n], n);
            let to = abs_of(me, ta, cw);
            let mine = view.my_pass.and_then(|x| x.cards().into_iter().find(|&c| x.recipient(me, c) == Some(to)));
            for d in 0..n {
                let holdings = hands[d][ta].union(played[to]);
                let mask = pass_mask(holdings, mine);
                if let Some(r) = sample_masked(&logits[d * Q_OUT + 3..(d + 1) * Q_OUT], mask, rng) {
                    ranks[d][p] = Some(r);
                    s.add_answer(&mut acc[d * qw..(d + 1) * qw], 168 + p * 17 + r);
                }
            }
        }
    }
    (0..n)
        .map(|d| {
            let mut hs: [Vec<Card>; 4] = Default::default();
            hs[me] = view.hand.clone();
            for r in 1..4 {
                hs[abs_of(me, r, cw)] = hands[d][r].cards();
            }
            let passes = if q.passes { concrete_passes(view, &hands[d], &ranks[d]) } else { None };
            Deal { hands: hs, passes }
        })
        .collect()
}

/// Turn guessed pass ranks into cards: each seat's three passes.
fn concrete_passes(view: &PlayerView, hands: &[CardSet; 4], ranks: &[Option<usize>; 6]) -> Option<[PassInfo; 4]> {
    let me = view.seat;
    let cw = view.settings.clockwise;
    let played = played_by(&view.log);
    let mine = view.my_pass?;
    // to[a][b] by rel seats: the card a passed to b.
    let mut to: [[Option<Card>; 4]; 4] = Default::default();
    for r in 1..4 {
        let s = abs_of(me, r, cw);
        to[0][r] = mine.cards().into_iter().find(|&c| mine.recipient(me, c) == Some(s));
    }
    for &(c, from) in &view.received {
        to[rel_of(me, from, cw)][0] = Some(c);
    }
    for (p, &(fa, ta)) in PASS_PAIRS.iter().enumerate() {
        let tb = abs_of(me, ta, cw);
        let pool = hands[ta].union(played[tb]);
        let used: Vec<Card> = (0..4).filter_map(|a| to[a][ta]).collect();
        let fits = |c: &Card| !used.contains(c) && to[0][ta] != Some(*c);
        let cands: Vec<Card> = pool.cards().into_iter().filter(fits).collect();
        let pick = cands
            .iter()
            .find(|c| Some(rank_class(**c)) == ranks[p])
            .or(cands.first())
            .copied()?;
        to[fa][ta] = Some(pick);
    }
    let mut out = [PassInfo { left: DOG, partner: DOG, right: DOG }; 4];
    for a in 0..4 {
        let s = abs_of(me, a, cw);
        let picks = [1, 2, 3].map(|k| to[a][(a + k) % 4]);
        out[s] = to_pass_info(s, cw, picks);
    }
    Some(out)
}

/// Backup sampler: the player net's card-holding head, card by card.
pub fn sample_deals_from_holdings<R: Rng>(
    net: &Player,
    view: &PlayerView,
    state_bits: &Bits,
    n: usize,
    rng: &mut R,
) -> Vec<Deal> {
    let q = Questions::of(view);
    let me = view.seat;
    let cw = view.settings.clockwise;
    let mut x = vec![0.0; STATE_DIM];
    state_bits.write_f32(&mut x);
    let hold = net.hold(&net.trunk(&x, 1));
    let mut base: [CardSet; 4] = [CardSet::EMPTY; 4];
    for &a in &q.known {
        base[a % 3 + 1].insert(Card::from_index(a / 3));
    }
    (0..n)
        .map(|_| {
            let mut cap = q.capacity;
            let mut h = base;
            for &ci in &q.cards {
                let logits = [hold[ci], hold[56 + ci], hold[112 + ci]];
                let mask = (0..3).filter(|&k| cap[k] > 0).fold(0u32, |m, k| m | 1 << k);
                let k = sample_masked(&logits, mask, rng).unwrap_or(0);
                cap[k] = cap[k].saturating_sub(1);
                h[k + 1].insert(Card::from_index(ci));
            }
            let mut hs: [Vec<Card>; 4] = Default::default();
            hs[me] = view.hand.clone();
            for r in 1..4 {
                hs[abs_of(me, r, cw)] = h[r].cards();
            }
            Deal { hands: hs, passes: None }
        })
        .collect()
}

/// The state a guessed deal stands for.
pub fn rebuild(view: &PlayerView, deal: &Deal, rng: &mut StdRng) -> GameState {
    let mut st = GameState::from_view_with_history(view, deal.hands.clone());
    match deal.passes {
        Some(p) => crate::passfill::restore_passes(&mut st, view, p),
        None => crate::passfill::guess_passes(&mut st, view, rng),
    }
    st
}

/// Value (for `me`'s team, in the critic's units) of each rollout's end:
/// the real outcome if the round is over (its margin, or its win equity
/// for a critic trained on win probability), else the critic from the
/// mover's seat.
fn leaf_values(critic: &Critic, leaves: &mut [Stepper], me: Seat) -> Vec<f32> {
    let mut out = vec![0.0; leaves.len()];
    let mut rows = vec![];
    let mut x = vec![];
    for (i, st) in leaves.iter_mut().enumerate() {
        match st.query().cloned() {
            None => {
                let r = st.state.last_result().expect("finished rollout without a result");
                out[i] = critic.objective.round_value(st.state.scores, r, team_for_seat(me));
            }
            Some(q) => {
                let view = st.state.view(q.seat);
                let mut ctx = Ctx::new(&view, q.kind);
                ctx.picks = q.picks;
                let inp = critic_input(&encode_state(&ctx), &encode_critic_extra(&st.state, q.seat));
                let k = x.len();
                x.resize(k + STATE_DIM + CRITIC_EXTRA, 0.0);
                inp.write_f32(&mut x[k..]);
                rows.push((i, team_for_seat(q.seat) == team_for_seat(me)));
            }
        }
    }
    if !rows.is_empty() {
        let v = critic.values(&x, rows.len());
        for ((i, same), val) in rows.into_iter().zip(v) {
            out[i] = if same { val } else { -val };
        }
    }
    out
}

/// Advance rollouts in lockstep until each has made `depth` more real
/// decisions (two or more options) or the round is over.
pub fn run_rollouts(net: &Player, rollouts: &mut [Stepper], depth: usize) {
    let mut made = vec![0usize; rollouts.len()];
    loop {
        let mut feats = vec![];
        let mut who = vec![];
        for (i, st) in rollouts.iter_mut().enumerate() {
            // Forced decisions don't count and need no net.
            while let Some(q) = st.query() {
                if q.options.len() == 1 && made[i] < depth {
                    st.answer(0);
                } else {
                    break;
                }
            }
            if made[i] >= depth {
                continue;
            }
            if let Some(q) = st.query() {
                let q = q.clone();
                let view = st.state.view(q.seat);
                feats.push(featurize(&view, &q));
                who.push(i);
            }
        }
        if who.is_empty() {
            return;
        }
        let refs: Vec<&Feat> = feats.iter().collect();
        let verdicts = evaluate(net, &refs);
        for (i, v) in who.into_iter().zip(verdicts) {
            rollouts[i].answer(v.best(0.0));
            made[i] += 1;
        }
    }
}

/// The searched choice at `view`'s question `q`, with each candidate's mean
/// value (for logs): (choice, [(option index, mean value)]).
pub fn search(
    models: &Models,
    cfg: &SearchConfig,
    view: &PlayerView,
    q: &Query,
    rng: &mut StdRng,
) -> (usize, Vec<(usize, f32)>) {
    let f = featurize(view, q);
    let v = evaluate(&models.player, &[&f]).pop().unwrap();
    let Verdict::Scores(scores) = v else { return (v.best(0.0), vec![]) };
    if q.options.len() < 2 || view.phase != Phase::Playing {
        return (argmax(&scores), vec![]);
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
    order.truncate(cfg.top_k.max(1));
    if order.len() == 1 {
        return (order[0], vec![]);
    }
    // Deals.
    let mut deals: Vec<Deal> = vec![];
    for _ in 0..cfg.rounds.max(1) {
        let drawn = match &models.sampler {
            Some(s) => sample_deals(s, view, &f.state, cfg.draw, rng),
            None => sample_deals_from_holdings(&models.player, view, &f.state, cfg.draw, rng),
        };
        for d in drawn {
            if deals.len() < cfg.keep && !deals.contains(&d) {
                deals.push(d);
            }
        }
        if deals.len() >= cfg.keep {
            break;
        }
    }
    let states: Vec<GameState> = deals.iter().map(|d| rebuild(view, d, rng)).collect();
    // Rollouts: every (move, deal), split over threads by deal.
    let threads = cfg.threads.max(1).min(states.len().max(1));
    let me = view.seat;
    let mut totals = vec![0.0f64; order.len()];
    let chunk = states.len().div_ceil(threads);
    std::thread::scope(|sc| {
        let mut handles = vec![];
        for part in states.chunks(chunk.max(1)) {
            let order = &order;
            let models = &models;
            let q = q;
            handles.push(sc.spawn(move || {
                let mut rs = vec![];
                let mut tag = vec![];
                for st in part {
                    for (k, &oi) in order.iter().enumerate() {
                        let mut s = Stepper::rollout(st.clone());
                        let first = s.query().cloned();
                        let Some(fq) = first else { continue };
                        if fq.seat != me {
                            continue;
                        }
                        let Some(j) = fq.options.iter().position(|o| *o == q.options[oi]) else { continue };
                        s.answer(j);
                        rs.push(s);
                        tag.push(k);
                    }
                }
                run_rollouts(&models.player, &mut rs, cfg.depth);
                let vals = leaf_values(&models.critic, &mut rs, me);
                let mut t = vec![(0.0f64, 0usize); order.len()];
                for (k, v) in tag.into_iter().zip(vals) {
                    t[k].0 += v as f64;
                    t[k].1 += 1;
                }
                t
            }));
        }
        let mut counts = vec![0usize; order.len()];
        for h in handles {
            for (k, (s, n)) in h.join().unwrap().into_iter().enumerate() {
                totals[k] += s;
                counts[k] += n;
            }
        }
        for k in 0..order.len() {
            totals[k] = if counts[k] > 0 { totals[k] / counts[k] as f64 } else { f64::MIN };
        }
    });
    let mut best = 0;
    for k in 1..order.len() {
        if totals[k] > totals[best] {
            best = k;
        }
    }
    (order[best], order.iter().zip(&totals).map(|(&o, &t)| (o, t as f32)).collect())
}

/// `dsearch:DIR`: see the module docs.
pub struct DsearchBot {
    models: Models,
    cfg: SearchConfig,
    rng: StdRng,
    name: String,
    /// Per-decision notes (option label, searched value) for game logs.
    pub notes: Vec<String>,
}

impl DsearchBot {
    pub fn new(dir: &str, cfg: SearchConfig, seed: u64) -> Result<DsearchBot, String> {
        Ok(DsearchBot { models: Models::load(dir)?, cfg, rng: StdRng::seed_from_u64(seed), name: format!("dsearch:{dir}"), notes: vec![] })
    }

    fn choose(&mut self, view: &PlayerView, q: &Query) -> usize {
        search(&self.models, &self.cfg, view, q, &mut self.rng).0
    }

    fn net(&self) -> DnetBot {
        DnetBot { net: self.models.player.clone(), name: String::new(), call_threshold: 0.0 }
    }
}

impl Bot for DsearchBot {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn grand_tichu(&mut self, view: &PlayerView) -> bool {
        self.net().grand_tichu(view)
    }
    fn small_tichu(&mut self, view: &PlayerView) -> bool {
        self.net().small_tichu(view)
    }
    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo {
        net_pass(&self.models.player, view)
    }
    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> {
        let q = play_query(view, plays, can_pass);
        let i = self.choose(view, &q);
        if i < plays.len() { Some(i) } else { None }
    }
    fn bomb(&mut self, view: &PlayerView, bombs: &[Combo]) -> Option<usize> {
        self.net().bomb(view, bombs)
    }
    fn wish(&mut self, view: &PlayerView) -> Option<Rank> {
        let q = wish_query(view);
        match q.options[self.choose(view, &q)] {
            Opt::Wish(w) => w,
            _ => None,
        }
    }
    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat {
        let q = dragon_query(view);
        match q.options[self.choose(view, &q)] {
            Opt::Dragon(s) => s,
            _ => right_seat(view.seat),
        }
    }
}

/// Parse `dsearch[K/D/H]:DIR` options, e.g. `dsearch6/32/6:runs/d/current`.
pub fn parse_spec(spec: &str) -> Option<(SearchConfig, String)> {
    let rest = spec.strip_prefix("dsearch")?;
    let (opts, dir) = rest.split_once(':')?;
    let mut cfg = SearchConfig::default();
    if !opts.is_empty() {
        let p: Vec<usize> = opts.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<_>>>()?;
        if let Some(&k) = p.first() {
            cfg.top_k = k;
        }
        if let Some(&d) = p.get(1) {
            cfg.keep = d;
            cfg.draw = d + d / 2;
        }
        if let Some(&h) = p.get(2) {
            cfg.depth = h;
        }
    }
    Some((cfg, dir.to_string()))
}
