//! The player net as a decision maker: featurize a batch of questions, run
//! one batched forward pass, read off move scores or call gains. Shared by
//! the `dnet:` bot, self-play and search rollouts.

use std::sync::Arc;

use rand::Rng;

use crate::bot::Bot;
use crate::types::*;
use crate::view::PlayerView;

use super::feat::*;
use super::nn::Player;
use super::step::{Query, GIVE_ORDER};

/// One question's inputs.
pub struct Feat {
    pub state: Bits,
    /// One per option (empty for calls).
    pub moves: Vec<Bits>,
    pub is_call: bool,
}

pub fn featurize(view: &PlayerView, q: &Query) -> Feat {
    let mut ctx = Ctx::new(view, q.kind);
    ctx.picks = q.picks;
    let state = encode_state(&ctx);
    let is_call = matches!(q.kind, DKind::Grand | DKind::Small);
    let moves = if is_call {
        vec![]
    } else {
        let mc = MoveCtx::new(&ctx);
        q.options.iter().map(|o| encode_move(&ctx, &mc, o)).collect()
    };
    Feat { state, moves, is_call }
}

/// What the net says about one question: a score per option (moves), or
/// the predicted gain of calling (calls).
#[derive(Clone, Debug)]
pub enum Verdict {
    Scores(Vec<f32>),
    CallGain(f32),
}

impl Verdict {
    /// The option the net picks: the top score, or call iff the gain is
    /// above `threshold` points.
    pub fn best(&self, threshold: f32) -> usize {
        match self {
            Verdict::Scores(s) => argmax(s),
            Verdict::CallGain(g) => (*g > threshold) as usize,
        }
    }
}

pub fn argmax(s: &[f32]) -> usize {
    let mut b = 0;
    for (i, &v) in s.iter().enumerate() {
        if v > s[b] {
            b = i;
        }
    }
    b
}

/// Run the player net on a batch of featurized questions.
pub fn evaluate(net: &Player, feats: &[&Feat]) -> Vec<Verdict> {
    if feats.is_empty() {
        return vec![];
    }
    let rows = feats.len();
    let mut x = vec![0.0f32; rows * STATE_DIM];
    for (r, f) in feats.iter().enumerate() {
        f.state.write_f32(&mut x[r * STATE_DIM..(r + 1) * STATE_DIM]);
    }
    let trunk = net.trunk(&x, rows);
    let n_moves: usize = feats.iter().map(|f| f.moves.len()).sum();
    let mut m = vec![0.0f32; n_moves * MOVE_DIM];
    let mut owner = Vec::with_capacity(n_moves);
    let mut k = 0;
    for (r, f) in feats.iter().enumerate() {
        for mv in &f.moves {
            mv.write_f32(&mut m[k * MOVE_DIM..(k + 1) * MOVE_DIM]);
            owner.push(r);
            k += 1;
        }
    }
    let scores = if n_moves > 0 { net.scores(&trunk, &m, &owner) } else { vec![] };
    let calls = if feats.iter().any(|f| f.is_call) { net.call(&trunk) } else { vec![] };
    let mut out = Vec::with_capacity(rows);
    let mut k = 0;
    for (r, f) in feats.iter().enumerate() {
        if f.is_call {
            out.push(Verdict::CallGain(calls[r]));
        } else {
            out.push(Verdict::Scores(scores[k..k + f.moves.len()].to_vec()));
            k += f.moves.len();
        }
    }
    out
}

/// Load each model file once per process.
pub fn shared_player(path: &str) -> Result<Arc<Player>, String> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<Player>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(p) = cache.lock().unwrap().get(path) {
        return Ok(p.clone());
    }
    let p = Arc::new(Player::load(path)?);
    cache.lock().unwrap().insert(path.to_string(), p.clone());
    Ok(p)
}

/// Ask the net one question (no search).
pub fn decide(net: &Player, view: &PlayerView, q: &Query) -> (usize, Verdict) {
    if q.options.len() == 1 {
        return (0, Verdict::Scores(vec![0.0]));
    }
    let f = featurize(view, q);
    let v = evaluate(net, &[&f]).pop().unwrap();
    (v.best(0.0), v)
}

/// The question a `Bot` method stands for.
pub fn play_query(view: &PlayerView, plays: &[Combo], can_pass: bool) -> Query {
    let mut options: Vec<Opt> = plays.iter().cloned().map(Opt::Play).collect();
    if can_pass {
        options.push(Opt::Pass);
    }
    Query { seat: view.seat, kind: DKind::Play, options, picks: [None; 3] }
}

pub fn wish_query(view: &PlayerView) -> Query {
    let mut options = vec![Opt::Wish(None)];
    options.extend((2..=14).map(|r| Opt::Wish(Some(r))));
    Query { seat: view.seat, kind: DKind::Wish, options, picks: [None; 3] }
}

pub fn dragon_query(view: &PlayerView) -> Query {
    let s = view.seat;
    Query { seat: s, kind: DKind::Dragon, options: vec![Opt::Dragon(right_seat(s)), Opt::Dragon(left_seat(s))], picks: [None; 3] }
}

/// Pick a whole pass with the net, one card at a time.
pub fn net_pass(net: &Player, view: &PlayerView) -> PassInfo {
    let mut picks: [Option<Card>; 3] = [None; 3];
    for r in GIVE_ORDER {
        let taken: Vec<Card> = picks.iter().flatten().copied().collect();
        let options: Vec<Opt> = view.hand.iter().filter(|c| !taken.contains(c)).map(|&c| Opt::Give(c)).collect();
        let q = Query { seat: view.seat, kind: DKind::Give(r - 1), options, picks };
        let (i, _) = decide(net, view, &q);
        let Opt::Give(c) = q.options[i] else { unreachable!() };
        picks[r - 1] = Some(c);
    }
    to_pass_info(view.seat, view.settings.clockwise, picks)
}

/// Picks by rel seat 1..3 → a `PassInfo`.
pub fn to_pass_info(seat: Seat, clockwise: bool, picks: [Option<Card>; 3]) -> PassInfo {
    let mut p = PassInfo { left: DOG, partner: DOG, right: DOG };
    for (k, c) in picks.iter().enumerate() {
        let dest = abs_of(seat, k + 1, clockwise);
        let c = c.expect("incomplete pass");
        if dest == left_seat(seat) {
            p.left = c;
        } else if dest == partner_seat(seat) {
            p.partner = c;
        } else {
            p.right = c;
        }
    }
    p
}

/// `dnet:PATH`: every decision by the player net, no search.
pub struct DnetBot {
    pub net: Arc<Player>,
    pub name: String,
    /// Call when the predicted gain is above this (points).
    pub call_threshold: f32,
}

impl DnetBot {
    pub fn new(path: &str) -> Result<DnetBot, String> {
        Ok(DnetBot { net: shared_player(path)?, name: format!("dnet:{path}"), call_threshold: 0.0 })
    }

    fn call(&self, view: &PlayerView, kind: DKind) -> bool {
        let q = Query { seat: view.seat, kind, options: vec![Opt::Call(false), Opt::Call(true)], picks: [None; 3] };
        let f = featurize(view, &q);
        evaluate(&self.net, &[&f]).pop().unwrap().best(self.call_threshold) == 1
    }
}

impl Bot for DnetBot {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn grand_tichu(&mut self, view: &PlayerView) -> bool {
        self.call(view, DKind::Grand)
    }
    fn small_tichu(&mut self, view: &PlayerView) -> bool {
        self.call(view, DKind::Small)
    }
    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo {
        net_pass(&self.net, view)
    }
    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> {
        let q = play_query(view, plays, can_pass);
        let (i, _) = decide(&self.net, view, &q);
        if i < plays.len() { Some(i) } else { None }
    }
    fn bomb(&mut self, view: &PlayerView, bombs: &[Combo]) -> Option<usize> {
        let mut options = vec![Opt::NoBomb];
        options.extend(bombs.iter().cloned().map(Opt::Bomb));
        let q = Query { seat: view.seat, kind: DKind::Bomb, options, picks: [None; 3] };
        let (i, _) = decide(&self.net, view, &q);
        if i == 0 { None } else { Some(i - 1) }
    }
    fn wish(&mut self, view: &PlayerView) -> Option<Rank> {
        let q = wish_query(view);
        let (i, _) = decide(&self.net, view, &q);
        match q.options[i] {
            Opt::Wish(w) => w,
            _ => None,
        }
    }
    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat {
        let q = dragon_query(view);
        let (i, _) = decide(&self.net, view, &q);
        match q.options[i] {
            Opt::Dragon(s) => s,
            _ => right_seat(view.seat),
        }
    }
}

/// ε-greedy choice for self-play: a uniformly random option with
/// probability `eps`; a call the net wants is dropped with probability
/// `call_eps`, and one it declines is forced with probability `force`.
/// softmax(scores / temp): the policy the actor-critic trainer learns.
pub fn policy(s: &[f32], temp: f64) -> Vec<f64> {
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = s.iter().map(|&x| (((x - m) as f64) / temp).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|x| x / z).collect()
}

/// The self-play choice and the log-probability the actor gave it. With
/// `temp > 0` moves are sampled from `policy(scores, temp)` (actor-critic);
/// else the top move, or with probability `eps` a uniformly random one.
/// Calls: the call head's choice, flipped as `explore` describes.
pub fn explore_sampled<R: Rng>(v: &Verdict, eps: f64, temp: f64, call_eps: f64, force: f64, rng: &mut R) -> (usize, f32) {
    if let (Verdict::Scores(s), true) = (v, temp > 0.0) {
        let p = policy(s, temp);
        let mut x = rng.gen::<f64>();
        let mut i = p.len() - 1;
        for (k, &pk) in p.iter().enumerate() {
            if x < pk {
                i = k;
                break;
            }
            x -= pk;
        }
        return (i, p[i].max(1e-30).ln() as f32);
    }
    (explore(v, eps, call_eps, force, rng), 0.0)
}

pub fn explore<R: Rng>(v: &Verdict, eps: f64, call_eps: f64, force: f64, rng: &mut R) -> usize {
    match v {
        Verdict::Scores(s) => {
            if rng.gen::<f64>() < eps {
                rng.gen_range(0..s.len())
            } else {
                argmax(s)
            }
        }
        Verdict::CallGain(_) => match v.best(0.0) {
            1 if rng.gen::<f64>() < call_eps => 0,
            0 if rng.gen::<f64>() < force => 1,
            b => b,
        },
    }
}
