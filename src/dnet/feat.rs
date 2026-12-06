//! Binary features for the deep nets (`dnet`): the player's view (1664
//! flags), each legal move (192), the other three hands for the critic
//! (3 × 192), history tokens (64 each) and the deal sampler's questions.
//!
//! Every input is a 0/1 flag, packed little-endian into `u64` words (flag
//! `i` is bit `i % 64` of word `i / 64`), so a record on disk is the same
//! bits Python unpacks with `np.unpackbits(..., bitorder="little")`.
//!
//! Seats are relative, in play order: 0 = me, 1 = the next player, 2 =
//! partner, 3 = the player before me.
//!
//! ```text
//! state (STATE_DIM = 1664)
//!     0  hand 56 · unseen 56 · played 56
//!   168  my pass per rel seat 1..3: rank class 17 + "already played" (54);
//!        what I received from rel seat 1..3: rank class 17 (51)
//!   273  scores: my team ≥ t, their team ≥ t, t = -200, 0, 200, 400,
//!        600..1000 by 100 (18)
//!   291  per rel seat 0..3 (33 each): cards left 0..14, out order 0..4,
//!        call none/small/grand, played a card, captured points <0, ≥5,
//!        ≥10, ≥20, ≥30, ≥50, ≥75, ≥100; won a trick
//!   423  decision: phase (grand window, passing, playing), kind (9),
//!        wish none / 2..14 (14), wish pending, countdown, leading,
//!        may still call Small (30)
//!   453  trick: kind 8 + none, rank 0..15 + half, length 1..14,
//!        points <0 ≥5 ≥10 ≥20 ≥30 ≥50, holder rel 4 (51)
//!   504  passed on (rel seat 1..3 × single/pair/triple/straight × trick
//!        rank 0..15) while an opponent of theirs held the trick (192)
//!   696  unseen cards per rank ≥1..≥4 (52); I hold a four of a kind,
//!        a straight flush (2)
//!   750  hints (h2's plan of my hand, the unseen cards as opponents):
//!        fewest combos to go out ≤1..≤8, bosses ≥1..≥3, ways to regain
//!        the lead ≥1 ≥2, losers ≥1 ≥2 ≥3 ≥5, a clear path out, the trick
//!        on the table can still be beaten (19)
//!   769  history: my last 2 actions, then the last 4 of rel seats 1, 2, 3
//!        (14 tokens × 64 = 896)
//! ```

use crate::bots::h2;
use crate::combinations::identify_combo;
use crate::engine::{Action, GameState};
use crate::scoring::total_points;
use crate::types::*;
use crate::view::PlayerView;

pub const DFEATURE_VERSION: u32 = 2;
pub const STATE_DIM: usize = 1664;
pub const MOVE_DIM: usize = 192;
pub const HAND_DIM: usize = 192;
pub const CRITIC_EXTRA: usize = 3 * HAND_DIM;
pub const TOKEN_DIM: usize = 64;
/// Tokens per other seat the deal sampler reads.
pub const SAMPLER_TOKENS: usize = 14;
pub const SAMPLER_TOKEN_DIM: usize = 3 * SAMPLER_TOKENS * TOKEN_DIM;
/// Questions the deal sampler answers at most: 42 hidden cards plus the 6
/// passes between the other three seats.
pub const MAX_QUESTIONS: usize = 48;
/// Sampler outputs: who holds the card (rel seat 1..3), or the rank class
/// (17) of a passed card.
pub const Q_OUT: usize = 20;
/// Question ids: 0..56 "who holds card i", 56..62 "what did a pass to b"
/// (pair index, see `PASS_PAIRS`).
pub const N_QUESTIONS: usize = 62;
/// Answer embeddings: 0..168 card i held by rel seat s (`i * 3 + s - 1`),
/// 168..270 pair p passed rank class r (`168 + p * 17 + r`).
pub const N_ANSWERS: usize = 168 + 6 * 17;
/// (from, to) rel seats of the passes the sampler guesses.
pub const PASS_PAIRS: [(usize, usize); 6] = [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)];

/// What is being decided. The state features carry it, so one net serves
/// every decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DKind {
    Grand,
    Small,
    /// Choosing the card for rel seat 1, 2 or 3 (index 0..3).
    Give(usize),
    Play,
    Bomb,
    Wish,
    Dragon,
}

impl DKind {
    fn index(self) -> usize {
        match self {
            DKind::Grand => 0,
            DKind::Small => 1,
            DKind::Give(k) => 2 + k,
            DKind::Play => 5,
            DKind::Bomb => 6,
            DKind::Wish => 7,
            DKind::Dragon => 8,
        }
    }
}

/// One option of a decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Opt {
    Play(Combo),
    Pass,
    NoBomb,
    Bomb(Combo),
    Wish(Option<Rank>),
    Dragon(Seat),
    Give(Card),
    Call(bool),
}

// ---------------------------------------------------------------------------
// Bit buffers
// ---------------------------------------------------------------------------

/// A fixed number of flags, packed into `u64`s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bits {
    pub words: Vec<u64>,
    pub dim: usize,
    pos: usize,
}

impl Bits {
    pub fn new(dim: usize) -> Bits {
        Bits { words: vec![0; dim.div_ceil(64)], dim, pos: 0 }
    }
    pub fn get(&self, i: usize) -> bool {
        self.words[i / 64] >> (i % 64) & 1 != 0
    }
    pub fn set_at(&mut self, i: usize) {
        debug_assert!(i < self.dim);
        self.words[i / 64] |= 1 << (i % 64);
    }
    fn bit(&mut self, b: bool) {
        if b {
            self.set_at(self.pos);
        }
        self.pos += 1;
    }
    fn one_hot(&mut self, i: Option<usize>, n: usize) {
        if let Some(i) = i {
            if i < n {
                self.set_at(self.pos + i);
            }
        }
        self.pos += n;
    }
    /// One flag per threshold: `x >= t`.
    fn thermo(&mut self, x: f32, ts: &[f32]) {
        for &t in ts {
            self.bit(x >= t);
        }
    }
    fn cards(&mut self, s: CardSet) {
        for i in 0..56 {
            self.bit(s.0 >> i & 1 != 0);
        }
    }
    /// Copy another buffer's flags in at the current position.
    fn append(&mut self, o: &Bits) {
        for i in 0..o.dim {
            if o.get(i) {
                self.set_at(self.pos + i);
            }
        }
        self.pos += o.dim;
    }
    pub fn used(&self) -> usize {
        self.pos
    }
    fn finish(self, what: &str) -> Bits {
        assert!(self.pos <= self.dim, "{what}: wrote {} flags into {}", self.pos, self.dim);
        self
    }
    /// The flags as 0.0/1.0, written into `out` (length `dim`).
    pub fn write_f32(&self, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.dim);
        for (k, chunk) in out.chunks_mut(64).enumerate() {
            let w = self.words[k];
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = (w >> i & 1) as f32;
            }
        }
    }
    /// Little-endian bytes, `dim / 8` of them (dims are multiples of 8).
    pub fn bytes(&self) -> Vec<u8> {
        let mut v: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        v.truncate(self.dim.div_ceil(8));
        v
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `seat` relative to `me`, in play order.
pub fn rel_of(me: Seat, seat: Seat, clockwise: bool) -> usize {
    if clockwise { (me + 4 - seat) % 4 } else { (seat + 4 - me) % 4 }
}

/// The seat at relative position `r` from `me`.
pub fn abs_of(me: Seat, r: usize, clockwise: bool) -> Seat {
    if clockwise { (me + 4 - r) % 4 } else { (me + r) % 4 }
}

fn kind_index(k: ComboKind) -> usize {
    match k {
        ComboKind::Single => 0,
        ComboKind::Pair => 1,
        ComboKind::Triple => 2,
        ComboKind::FullHouse => 3,
        ComboKind::Straight => 4,
        ComboKind::ConsecutivePairs => 5,
        ComboKind::FourOfAKindBomb => 6,
        ComboKind::StraightFlushBomb => 7,
    }
}

/// A combo rank as an index 0..15 (Dog 0, Mah Jong 1, 2..14, Dragon 15)
/// plus a "half" flag for a following Phoenix single.
fn rank_index(r: f32) -> (usize, bool) {
    let f = r.floor();
    ((f.max(0.0) as usize).min(15), r - f > 0.25)
}

/// A card's rank class: 2..=14 → 0..=12, then Mah Jong, Dog, Phoenix, Dragon.
pub fn rank_class(c: Card) -> usize {
    match c {
        Card::Normal { rank, .. } => rank as usize - 2,
        Card::Special(SpecialKind::MahJong) => 13,
        Card::Special(SpecialKind::Dog) => 14,
        Card::Special(SpecialKind::Phoenix) => 15,
        Card::Special(SpecialKind::Dragon) => 16,
    }
}

fn rank_counts(s: CardSet) -> [u8; 15] {
    let mut n = [0u8; 15];
    for c in s.cards() {
        if let Some(r) = c.rank() {
            n[r as usize] += 1;
        }
    }
    n
}

fn has_straight_flush(s: CardSet) -> bool {
    Suit::ALL.iter().any(|&suit| {
        let mut run = 0;
        (2..=14u8).any(|r| {
            run = if s.contains(Card::normal(suit, r)) { run + 1 } else { 0 };
            run >= 5
        })
    })
}

const POINT_TS: [f32; 6] = [5.0, 10.0, 20.0, 30.0, 50.0, 75.0];

fn points_flags(b: &mut Bits, pts: i32, ts: &[f32]) {
    b.bit(pts < 0);
    b.thermo(pts as f32, ts);
}

// ---------------------------------------------------------------------------
// History walk
// ---------------------------------------------------------------------------

/// The round's history from one seat's point of view.
#[derive(Clone, Debug, Default)]
pub struct Walk {
    /// Tokens per acting rel seat, oldest first.
    pub tokens: [Vec<u64>; 4],
    /// `[rel seat][kind: single, pair, triple, straight]`: bit `r` set if
    /// the seat passed on a trick of rank index `r` held by an opponent.
    pub passed_on: [[u16; 4]; 4],
}

#[derive(Clone, Copy)]
struct Top {
    kind: ComboKind,
    rank: f32,
    seat: Seat,
}

/// Token layout (64 flags): type 8 (lead, follow, bomb, pass, trick won,
/// Dragon given, Small Tichu, wish) · actor rel 4 · other rel 4 (trick
/// holder, Dragon recipient) · combo kind 8 · rank index 16 · half · length
/// 1..8, 9+ (9) · Mah Jong, Dog, Phoenix, Dragon · points <0 ≥5 ≥10 ≥20 ·
/// actor went out, ≤2 left, ≤5 left (61 used).
struct Tok(u64, usize);

impl Tok {
    fn new() -> Tok {
        Tok(0, 0)
    }
    fn one_hot(&mut self, i: Option<usize>, n: usize) {
        if let Some(i) = i {
            if i < n {
                self.0 |= 1 << (self.1 + i);
            }
        }
        self.1 += n;
    }
    fn bit(&mut self, b: bool) {
        if b {
            self.0 |= 1 << self.1;
        }
        self.1 += 1;
    }
}

fn token(
    ty: usize,
    actor: usize,
    other: Option<usize>,
    combo: Option<(ComboKind, f32)>,
    cards: &[Card],
    left: Option<usize>,
) -> u64 {
    let mut t = Tok::new();
    t.one_hot(Some(ty), 8);
    t.one_hot(Some(actor), 4);
    t.one_hot(other, 4);
    t.one_hot(combo.map(|c| kind_index(c.0)), 8);
    let (ri, half) = combo.map_or((None, false), |c| {
        let (i, h) = rank_index(c.1);
        (Some(i), h)
    });
    t.one_hot(ri, 16);
    t.bit(half);
    t.one_hot(if cards.is_empty() { None } else { Some(cards.len().min(9) - 1) }, 9);
    let set = CardSet::from_cards(cards);
    for c in [MAH_JONG, DOG, PHOENIX, DRAGON] {
        t.bit(set.contains(c));
    }
    let pts = total_points(cards);
    t.bit(pts < 0);
    for th in [5, 10, 20] {
        t.bit(pts >= th);
    }
    t.bit(left == Some(0));
    t.bit(left.is_some_and(|l| l <= 2));
    t.bit(left.is_some_and(|l| l <= 5));
    debug_assert!(t.1 <= TOKEN_DIM);
    t.0
}

/// Walk `log` as `me` sees it.
pub fn walk(log: &[Action], me: Seat, clockwise: bool) -> Walk {
    let rel = |s: Seat| rel_of(me, s, clockwise);
    let mut w = Walk::default();
    let mut top: Option<Top> = None;
    let mut left = [14usize; 4];
    for a in log {
        match a {
            Action::Play { seat, cards, phoenix_as } => {
                let lead = top.is_none();
                left[*seat] = left[*seat].saturating_sub(cards.len());
                if cards.as_slice() == [DOG] {
                    w.tokens[rel(*seat)].push(token(0, rel(*seat), None, None, cards, Some(left[*seat])));
                    top = None;
                    continue;
                }
                let Some(mut c) = identify_combo(cards, *phoenix_as) else { continue };
                if let Some(t) = &top {
                    if c.kind == ComboKind::Single && cards[0] == PHOENIX {
                        c.rank = t.rank + 0.5;
                    }
                }
                let ty = if c.is_bomb() { 2 } else if lead { 0 } else { 1 };
                let other = top.map(|t| rel(t.seat));
                w.tokens[rel(*seat)].push(token(ty, rel(*seat), other, Some((c.kind, c.rank)), cards, Some(left[*seat])));
                top = Some(Top { kind: c.kind, rank: c.rank, seat: *seat });
            }
            Action::Bomb { seat, cards } => {
                left[*seat] = left[*seat].saturating_sub(cards.len());
                let Some(c) = identify_combo(cards, None) else { continue };
                let other = top.map(|t| rel(t.seat));
                w.tokens[rel(*seat)].push(token(2, rel(*seat), other, Some((c.kind, c.rank)), cards, Some(left[*seat])));
                top = Some(Top { kind: c.kind, rank: c.rank, seat: *seat });
            }
            Action::PassTurn { seat } => {
                if let Some(t) = &top {
                    let k = match t.kind {
                        ComboKind::Single => Some(0),
                        ComboKind::Pair => Some(1),
                        ComboKind::Triple => Some(2),
                        ComboKind::Straight => Some(3),
                        _ => None,
                    };
                    if let Some(k) = k {
                        if team_for_seat(t.seat) != team_for_seat(*seat) {
                            w.passed_on[rel(*seat)][k] |= 1 << rank_index(t.rank).0;
                        }
                    }
                }
                w.tokens[rel(*seat)].push(token(
                    3,
                    rel(*seat),
                    top.map(|t| rel(t.seat)),
                    top.map(|t| (t.kind, t.rank)),
                    &[],
                    Some(left[*seat]),
                ));
            }
            Action::ResolveTrick => {
                if let Some(t) = top {
                    w.tokens[rel(t.seat)].push(token(4, rel(t.seat), Some(rel(t.seat)), None, &[], None));
                }
                top = None;
            }
            Action::GiveDragon { seat, to } => {
                w.tokens[rel(*seat)].push(token(5, rel(*seat), Some(rel(*to)), None, &[], None));
                top = None;
            }
            Action::SmallTichu { seat } => {
                w.tokens[rel(*seat)].push(token(6, rel(*seat), None, None, &[], Some(left[*seat])));
            }
            Action::Wish { seat, rank } => {
                let combo = rank.map(|r| (ComboKind::Single, r as f32));
                w.tokens[rel(*seat)].push(token(7, rel(*seat), None, combo, &[], None));
            }
            Action::GrandTichu { .. } | Action::PassCards { .. } => {}
        }
    }
    w
}

fn last_n(v: &[u64], n: usize) -> impl Iterator<Item = Option<u64>> + '_ {
    let start = v.len().saturating_sub(n);
    let have = &v[start..];
    // Most recent first, padded with None.
    (0..n).map(move |k| if k < have.len() { Some(have[have.len() - 1 - k]) } else { None })
}

fn push_token(b: &mut Bits, t: Option<u64>) {
    if let Some(t) = t {
        for i in 0..TOKEN_DIM {
            if t >> i & 1 != 0 {
                b.set_at(b.pos + i);
            }
        }
    }
    b.pos += TOKEN_DIM;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// A decision to encode: the view, what is being decided, and (while
/// choosing a pass) the cards already picked for rel seats 1..3.
pub struct Ctx<'a> {
    pub view: &'a PlayerView,
    pub kind: DKind,
    pub picks: [Option<Card>; 3],
    pub walk: Walk,
}

impl<'a> Ctx<'a> {
    pub fn new(view: &'a PlayerView, kind: DKind) -> Ctx<'a> {
        Ctx { view, kind, picks: [None; 3], walk: walk(&view.log, view.seat, view.settings.clockwise) }
    }
    pub fn rel(&self, s: Seat) -> usize {
        rel_of(self.view.seat, s, self.view.settings.clockwise)
    }
    pub fn abs(&self, r: usize) -> Seat {
        abs_of(self.view.seat, r, self.view.settings.clockwise)
    }
    /// The card I passed (or have picked) for rel seat `r` (1..3).
    fn my_pass_to(&self, r: usize) -> Option<Card> {
        match self.view.my_pass {
            Some(p) => {
                let s = self.abs(r);
                p.cards().into_iter().find(|&c| p.recipient(self.view.seat, c) == Some(s))
            }
            None => self.picks[r - 1],
        }
    }
}

const SCORE_TS: [f32; 9] = [-200.0, 0.0, 200.0, 400.0, 600.0, 700.0, 800.0, 900.0, 1000.0];
const CAPTURE_TS: [f32; 7] = [5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0];

pub fn encode_state(ctx: &Ctx) -> Bits {
    let v = ctx.view;
    let mut b = Bits::new(STATE_DIM);
    let hand = CardSet::from_cards(&v.hand);
    let played = CardSet::from_cards(&v.played_cards);
    let unseen = v.unseen();
    b.cards(hand);
    b.cards(unseen);
    b.cards(played);
    for r in 1..4 {
        let c = ctx.my_pass_to(r);
        b.one_hot(c.map(rank_class), 17);
        b.bit(c.is_some_and(|c| played.contains(c)));
    }
    for r in 1..4 {
        let c = v.received.iter().find(|(_, from)| ctx.rel(*from) == r).map(|(c, _)| *c);
        b.one_hot(c.map(rank_class), 17);
    }
    let team = team_for_seat(v.seat);
    b.thermo(v.scores[team] as f32, &SCORE_TS);
    b.thermo(v.scores[1 - team] as f32, &SCORE_TS);
    for r in 0..4 {
        let p = &v.players[ctx.abs(r)];
        b.one_hot(Some(p.card_count.min(14)), 15);
        b.one_hot(Some(p.out_order as usize), 5);
        b.one_hot(Some(p.tichu as usize), 3);
        b.bit(p.has_played_first_card);
        points_flags(&mut b, p.captured_points, &CAPTURE_TS);
        b.bit(p.trick_count > 0);
    }
    b.one_hot(
        match v.phase {
            Phase::GrandTichuWindow => Some(0),
            Phase::Passing => Some(1),
            Phase::Playing => Some(2),
            _ => None,
        },
        3,
    );
    b.one_hot(Some(ctx.kind.index()), 9);
    b.bit(v.wish.is_none());
    b.one_hot(v.wish.map(|w| w as usize - 2), 13);
    b.bit(v.wish_pending);
    b.bit(v.trick_countdown.is_some());
    b.bit(v.current_trick.is_none());
    let me = v.me();
    b.bit(!me.has_played_first_card && me.tichu == TichuCall::None && !me.is_out());
    // Trick.
    b.one_hot(Some(v.current_trick.as_ref().map_or(8, |t| kind_index(t.kind))), 9);
    let (ri, half) = v.current_trick.as_ref().map_or((None, false), |t| {
        let (i, h) = rank_index(t.rank);
        (Some(i), h)
    });
    b.one_hot(ri, 16);
    b.bit(half);
    b.one_hot(v.current_trick.as_ref().map(|t| t.length.clamp(1, 14) - 1), 14);
    points_flags(&mut b, v.trick_points(), &POINT_TS[..5]);
    b.one_hot(v.last_played_by.map(|s| ctx.rel(s)), 4);
    // Passed on.
    for r in 1..4 {
        for k in 0..4 {
            let m = ctx.walk.passed_on[r][k];
            for i in 0..16 {
                b.bit(m >> i & 1 != 0);
            }
        }
    }
    let uc = rank_counts(unseen);
    for r in 2..=14 {
        b.thermo(uc[r] as f32, &[1.0, 2.0, 3.0, 4.0]);
    }
    let hc = rank_counts(hand);
    b.bit((2..=14).any(|r| hc[r] == 4));
    b.bit(has_straight_flush(hand));
    // Hints: how my hand plays out (h2's plan, the unseen cards as opponents).
    let mine = h2::Counts::of(v.hand.iter().copied());
    let uc = h2::Counts::of(unseen.cards());
    let cost = h2::cost(&mine);
    let plan = h2::plan(&mine, &uc, cost);
    b.thermo(-(cost as f32), &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]);
    b.thermo(plan.lead_bosses as f32, &[1.0, 2.0, 3.0]);
    b.thermo(plan.regain as f32, &[1.0, 2.0]);
    b.thermo(plan.losers as f32, &[1.0, 2.0, 3.0, 5.0]);
    b.bit(h2::clear_path(&mine, &uc));
    b.bit(v.current_trick.as_ref().is_some_and(|t| h2::could_beat(&h2::rcombo(t), &uc)));
    // History.
    for t in last_n(&ctx.walk.tokens[0], 2) {
        push_token(&mut b, t);
    }
    for r in 1..4 {
        for t in last_n(&ctx.walk.tokens[r], 4) {
            push_token(&mut b, t);
        }
    }
    b.finish("state")
}

// ---------------------------------------------------------------------------
// Moves
// ---------------------------------------------------------------------------

/// What every move of one decision shares: unseen cards by rank.
pub struct MoveCtx {
    unseen: h2::Counts,
    unseen_counts: [u8; 15],
    phoenix_unseen: bool,
    dragon_unseen: bool,
    hand: CardSet,
}

impl MoveCtx {
    pub fn new(ctx: &Ctx) -> MoveCtx {
        let u = ctx.view.unseen();
        MoveCtx {
            unseen: h2::Counts::of(u.cards()),
            unseen_counts: rank_counts(u),
            phoenix_unseen: u.contains(PHOENIX),
            dragon_unseen: u.contains(DRAGON),
            hand: CardSet::from_cards(&ctx.view.hand),
        }
    }

    /// Distinct unseen ranks that could beat a single/pair/triple of
    /// `rank` (None for other kinds).
    fn beaters(&self, kind: ComboKind, rank: f32) -> Option<usize> {
        let need = match kind {
            ComboKind::Single => 1,
            ComboKind::Pair => 2,
            ComboKind::Triple => 3,
            _ => return None,
        };
        let ph = self.phoenix_unseen as u8;
        let mut n = (2..=14u8)
            .filter(|&r| r as f32 > rank && (self.unseen_counts[r as usize] >= need || self.unseen_counts[r as usize] + ph >= need && self.unseen_counts[r as usize] > 0))
            .count();
        if need == 1 && rank < 15.0 {
            n += self.dragon_unseen as usize + (self.phoenix_unseen && rank < 14.5) as usize;
        }
        Some(n)
    }
}

const MOVE_PTS: [f32; 4] = [5.0, 10.0, 20.0, 25.0];

/// Move layout (192 flags): type 10 (lead, follow, pass, bomb, no bomb,
/// wish, Dragon, give ×3) · combo kind 8 · rank index 16 · half · length
/// 1..14 · cards used 56 · cards left 56 · unseen beaters ≥1 ≥2 ≥3 ≥5 ≥8 ·
/// no non-bomb beater · goes out · fulfils the wish · points <0 ≥5 ≥10 ≥20
/// ≥25 · Dragon to rel seat 4 · takes the trick from partner, from an
/// opponent · cards left ≤1 ≤2 ≤4 ≤7 · after a play, fewest combos to go
/// out ≤1 ≤2 ≤3 and a clear path out (192).
pub fn encode_move(ctx: &Ctx, mc: &MoveCtx, opt: &Opt) -> Bits {
    let v = ctx.view;
    let mut b = Bits::new(MOVE_DIM);
    let leading = v.current_trick.is_none();
    let (ty, combo, used): (usize, Option<(ComboKind, f32, usize)>, CardSet) = match opt {
        Opt::Play(c) => (
            if c.is_bomb() && !leading { 3 } else if leading { 0 } else { 1 },
            Some((c.kind, c.rank, c.length)),
            c.card_set(),
        ),
        Opt::Pass => (2, None, CardSet::EMPTY),
        Opt::Bomb(c) => (3, Some((c.kind, c.rank, c.length)), c.card_set()),
        Opt::NoBomb => (4, None, CardSet::EMPTY),
        Opt::Wish(w) => (5, w.map(|r| (ComboKind::Single, r as f32, 1)), CardSet::EMPTY),
        Opt::Dragon(_) => (6, None, CardSet::EMPTY),
        Opt::Give(c) => {
            let k = match ctx.kind {
                DKind::Give(k) => k,
                _ => 0,
            };
            let mut s = CardSet::EMPTY;
            s.insert(*c);
            (7 + k, Some((ComboKind::Single, crate::combinations::single_card_rank(c), 1)), s)
        }
        Opt::Call(_) => (2, None, CardSet::EMPTY),
    };
    b.one_hot(Some(ty), 10);
    b.one_hot(combo.map(|c| kind_index(c.0)), 8);
    let (ri, half) = combo.map_or((None, false), |c| {
        let (i, h) = rank_index(c.1);
        (Some(i), h)
    });
    b.one_hot(ri, 16);
    b.bit(half);
    b.one_hot(combo.map(|c| c.2.clamp(1, 14) - 1), 14);
    b.cards(used);
    let left = mc.hand.minus(used);
    b.cards(left);
    let is_play = matches!(opt, Opt::Play(_) | Opt::Bomb(_));
    let beat = combo.filter(|_| is_play).and_then(|c| mc.beaters(c.0, c.1));
    b.thermo(beat.unwrap_or(0) as f32, &[1.0, 2.0, 3.0, 5.0, 8.0]);
    b.bit(beat == Some(0));
    b.bit(is_play && left.is_empty());
    b.bit(is_play && v.wish.is_some_and(|w| used.cards().iter().any(|c| c.rank() == Some(w))));
    let pts = total_points(&used.cards());
    b.bit(pts < 0);
    b.thermo(pts as f32, &MOVE_PTS);
    b.one_hot(if let Opt::Dragon(s) = opt { Some(ctx.rel(*s)) } else { None }, 4);
    let holder = v.last_played_by.map(|s| ctx.rel(s));
    b.bit(is_play && holder == Some(2));
    b.bit(is_play && matches!(holder, Some(1) | Some(3)));
    let n = left.len() as f32;
    for t in [1.0, 2.0, 4.0, 7.0] {
        b.bit(n <= t);
    }
    // Hints for the hand left after a play: fewest combos to go out, and
    // whether it has a clear path out.
    if is_play {
        let rest = h2::Counts::of(left.cards());
        let cost = h2::cost(&rest) as f32;
        b.thermo(-cost, &[-1.0, -2.0, -3.0]);
        b.bit(h2::clear_path(&rest, &mc.unseen));
    }
    b.finish("move")
}

// ---------------------------------------------------------------------------
// Critic: the other three hands
// ---------------------------------------------------------------------------

/// One hidden hand (192 flags): cards 56 · per rank ≥1..≥4 (52) · four of
/// a kind per rank 13 · a straight flush · what the seat received in the
/// pass 56 · card count 1..14 (14).
fn encode_hand(b: &mut Bits, hand: CardSet, received: CardSet) {
    let start = b.pos;
    b.cards(hand);
    let c = rank_counts(hand);
    for r in 2..=14 {
        b.thermo(c[r] as f32, &[1.0, 2.0, 3.0, 4.0]);
    }
    for r in 2..=14 {
        b.bit(c[r] == 4);
    }
    b.bit(has_straight_flush(hand));
    b.cards(received);
    let n = hand.len();
    b.one_hot(if n == 0 { None } else { Some(n.min(14) - 1) }, 14);
    debug_assert_eq!(b.pos - start, HAND_DIM - 1);
    b.pos = start + HAND_DIM;
}

/// The other three hands of `state`, from `me`'s seat (rel seats 1, 2, 3).
pub fn encode_critic_extra(state: &GameState, me: Seat) -> Bits {
    let cw = state.settings.clockwise;
    let mut b = Bits::new(CRITIC_EXTRA);
    for r in 1..4 {
        let s = abs_of(me, r, cw);
        let rec = CardSet::from_cards(&state.received[s].iter().map(|(c, _)| *c).collect::<Vec<_>>());
        encode_hand(&mut b, CardSet::from_cards(&state.players[s].hand), rec);
    }
    b.finish("critic")
}

/// The critic's whole input: the state flags followed by the hands.
pub fn critic_input(state_bits: &Bits, extra: &Bits) -> Bits {
    let mut b = Bits::new(STATE_DIM + CRITIC_EXTRA);
    b.append(state_bits);
    b.append(extra);
    b.finish("critic input")
}

// ---------------------------------------------------------------------------
// Deal sampler
// ---------------------------------------------------------------------------

/// The other seats' last 14 tokens each (rel 1, 2, 3; most recent first).
pub fn encode_sampler_tokens(w: &Walk) -> Bits {
    let mut b = Bits::new(SAMPLER_TOKEN_DIM);
    for r in 1..4 {
        for t in last_n(&w.tokens[r], SAMPLER_TOKENS) {
            push_token(&mut b, t);
        }
    }
    b.finish("sampler tokens")
}

/// The sampler's questions for one view during play, and what is already
/// known: cards I passed that are unplayed (and whose holder I know).
#[derive(Clone, Debug)]
pub struct Questions {
    /// Hidden cards to place, in order (card indices).
    pub cards: Vec<usize>,
    /// Known placements, as answer ids (`card * 3 + rel - 1`).
    pub known: Vec<usize>,
    /// How many more cards each rel seat 1..3 holds (after the known ones).
    pub capacity: [usize; 3],
    /// Whether the six passes between the other seats are asked.
    pub passes: bool,
}

impl Questions {
    pub fn of(view: &PlayerView) -> Questions {
        let me = view.seat;
        let cw = view.settings.clockwise;
        let mut capacity = [0usize; 3];
        for r in 1..4 {
            capacity[r - 1] = view.players[abs_of(me, r, cw)].card_count;
        }
        let mut hidden = view.unseen();
        let mut known = vec![];
        for (c, s) in view.known_holdings() {
            let r = rel_of(me, s, cw);
            if r > 0 && capacity[r - 1] > 0 {
                capacity[r - 1] -= 1;
                hidden.remove(c);
                known.push(c.index() * 3 + r - 1);
            }
        }
        let cards: Vec<usize> = hidden.cards().iter().map(|c| c.index()).collect();
        let passes = view.phase == Phase::Playing && view.received.len() == 3 && view.my_pass.is_some();
        Questions { cards, known, capacity, passes }
    }

    pub fn len(&self) -> usize {
        self.cards.len() + if self.passes { 6 } else { 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Which rank classes rel seat `to` could have received from another seat
/// in the pass, given its current hand and what it has played: any card it
/// has held since the pass, except the one I passed it.
pub fn pass_mask(holdings: CardSet, mine_to_it: Option<Card>) -> u32 {
    let mut m = 0u32;
    for c in holdings.cards() {
        if Some(c) != mine_to_it {
            m |= 1 << rank_class(c);
        }
    }
    m
}

/// Cards each seat has played this round, from the log.
pub fn played_by(log: &[Action]) -> [CardSet; 4] {
    let mut out = [CardSet::EMPTY; 4];
    for a in log {
        match a {
            Action::Play { seat, cards, .. } | Action::Bomb { seat, cards } => {
                for c in cards {
                    out[*seat].insert(*c);
                }
            }
            _ => {}
        }
    }
    out
}

/// Teacher-forced sampler targets from the real deal: for each question,
/// (question id, answer index 0..20, mask of allowed answers).
pub fn sampler_targets(state: &GameState, view: &PlayerView, q: &Questions) -> Vec<(u8, u8, u32)> {
    let me = view.seat;
    let cw = view.settings.clockwise;
    let mut cap = q.capacity;
    let mut out = Vec::with_capacity(q.len());
    let mut owner = [0usize; 56];
    for r in 1..4 {
        for c in &state.players[abs_of(me, r, cw)].hand {
            owner[c.index()] = r;
        }
    }
    for &ci in &q.cards {
        let r = owner[ci];
        assert!(r > 0, "hidden card {ci} not in another hand");
        let mut mask = 0u32;
        for k in 0..3 {
            if cap[k] > 0 {
                mask |= 1 << k;
            }
        }
        out.push((ci as u8, (r - 1) as u8, mask));
        cap[r - 1] -= 1;
    }
    if q.passes {
        let played = played_by(&state.log);
        for (p, &(fa, ta)) in PASS_PAIRS.iter().enumerate() {
            let (from, to) = (abs_of(me, fa, cw), abs_of(me, ta, cw));
            let card = state.players[from].pass.map(|x| x.cards().into_iter().find(|&c| x.recipient(from, c) == Some(to)).unwrap());
            let Some(card) = card else { continue };
            let holdings = CardSet::from_cards(&state.players[to].hand).union(played[to]);
            let mine = view.my_pass.and_then(|x| x.cards().into_iter().find(|&c| x.recipient(me, c) == Some(to)));
            let mask = pass_mask(holdings, mine) << 3;
            out.push(((56 + p) as u8, (3 + rank_class(card)) as u8, mask));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_fits() {
        // Build a view at the start of play and encode everything.
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        use rand::SeedableRng;
        let mut st = GameState::new(Settings::default());
        st.start_round(crate::deck::shuffled_deck(&mut rng));
        let v = st.view(0);
        let ctx = Ctx::new(&v, DKind::Grand);
        let s = encode_state(&ctx);
        assert!(s.bytes().len() == STATE_DIM / 8);
        eprintln!("state flags used: {}", s.used());
        let mc = MoveCtx::new(&ctx);
        let m = encode_move(&ctx, &mc, &Opt::Give(v.hand[0]));
        assert_eq!(m.dim, MOVE_DIM);
        let e = encode_critic_extra(&st, 0);
        assert_eq!(e.dim, CRITIC_EXTRA);
    }
}
