//! A round as a sequence of questions: `Stepper` drives a `GameState` with
//! the same schedule as `sim::play_from` (Grand one seat at a time,
//! simultaneous passing, Small offers, bomb offers after every play and in
//! the trick countdown), but stops at every decision instead of calling a
//! bot. That lets many rounds (self-play) or rollouts (search) advance in
//! lockstep and share one batched forward pass per step.
//!
//! Passing is asked as three questions per seat, one card at a time (to rel
//! seat 2, then 1, then 3), all from the state before anyone's pass is
//! applied.

use crate::engine::{Action, GameState, Pending};
use crate::types::*;

use super::feat::{abs_of, DKind, Opt};

/// The order a seat picks its passed cards in (rel seats).
pub const GIVE_ORDER: [usize; 3] = [2, 1, 3];

#[derive(Clone, Debug)]
pub struct Query {
    pub seat: Seat,
    pub kind: DKind,
    pub options: Vec<Opt>,
    /// While passing: the cards this seat already picked, for rel seats 1..3.
    pub picks: [Option<Card>; 3],
}

#[derive(Clone, Debug)]
enum Stage {
    Normal,
    /// Simultaneous passing: seat order, which seat, which pick, the picks.
    Passing { seats: Vec<Seat>, at: usize, pick: usize, picks: [[Option<Card>; 3]; 4] },
    /// The Small Tichu round when play begins: seats to ask, index.
    SmallRound { first: Seat, k: usize },
    /// Small Tichu already handled for this turn: ask the play.
    TurnPlay(Seat),
    /// Offering bombs after a play or bomb by `last`; `k` of 3 seats asked.
    BombRound { last: Seat, k: usize },
    /// Trick countdown last call: from `from`, `k` of 4 seats asked.
    Countdown { from: Seat, k: usize },
}

#[derive(Clone, Debug)]
pub struct Stepper {
    pub state: GameState,
    stage: Stage,
    asked_small: bool,
    allow_small: bool,
    query: Option<Query>,
    /// Questions answered so far (any kind).
    pub decisions: usize,
}

impl Stepper {
    /// Drive a freshly dealt round (or one in progress, with every Small
    /// offer still to come).
    pub fn new(state: GameState) -> Stepper {
        Stepper { state, stage: Stage::Normal, asked_small: false, allow_small: true, query: None, decisions: 0 }
    }

    /// For rollouts from a rebuilt mid-round state: no Small Tichu offers.
    pub fn rollout(state: GameState) -> Stepper {
        Stepper { state, stage: Stage::Normal, asked_small: true, allow_small: false, query: None, decisions: 0 }
    }

    pub fn done(&mut self) -> bool {
        self.query().is_none()
    }

    /// The current question, advancing through automatic steps (resolving a
    /// trick nobody bombs) first. None once the round is over.
    pub fn query(&mut self) -> Option<&Query> {
        if self.query.is_none() {
            self.query = self.advance();
        }
        self.query.as_ref()
    }

    fn apply(&mut self, a: Action) {
        self.state.apply(&a).unwrap_or_else(|e| panic!("stepper: {a:?} refused: {e:?}"));
    }

    fn advance(&mut self) -> Option<Query> {
        for _ in 0..10_000 {
            let st = &self.state;
            match self.stage.clone() {
                Stage::Passing { seats, at, pick, picks } => {
                    let seat = seats[at];
                    let r = GIVE_ORDER[pick];
                    let taken: Vec<Card> = picks[seat].iter().flatten().copied().collect();
                    let options = st.players[seat].hand.iter().filter(|c| !taken.contains(c)).map(|&c| Opt::Give(c)).collect();
                    return Some(Query { seat, kind: DKind::Give(r - 1), options, picks: picks[seat] });
                }
                Stage::SmallRound { first, k } => {
                    if k >= 4 {
                        self.asked_small = true;
                        self.stage = Stage::TurnPlay(first);
                        continue;
                    }
                    let s = (first + k) % 4;
                    if st.can_call_small_tichu(s) {
                        return Some(call_query(s, DKind::Small));
                    }
                    self.stage = Stage::SmallRound { first, k: k + 1 };
                }
                Stage::TurnPlay(seat) => {
                    if st.pending() != Pending::Turn(seat) {
                        self.stage = Stage::Normal;
                        continue;
                    }
                    let mut options: Vec<Opt> = st.legal_plays(seat).into_iter().map(Opt::Play).collect();
                    if st.can_pass(seat) {
                        options.push(Opt::Pass);
                    }
                    return Some(Query { seat, kind: DKind::Play, options, picks: [None; 3] });
                }
                Stage::BombRound { last, k } => {
                    if st.phase != Phase::Playing || st.wish_pending || st.current_trick.is_none() || k >= 3 {
                        self.stage = Stage::Normal;
                        continue;
                    }
                    let mut s = last;
                    for _ in 0..=k {
                        s = st.next_seat(s);
                    }
                    let bombs = st.legal_bombs(s);
                    if bombs.is_empty() {
                        self.stage = Stage::BombRound { last, k: k + 1 };
                        continue;
                    }
                    return Some(bomb_query(s, bombs));
                }
                Stage::Countdown { from, k } => {
                    if k >= 4 {
                        self.apply(Action::ResolveTrick);
                        self.stage = Stage::Normal;
                        continue;
                    }
                    let mut s = from;
                    for _ in 0..k {
                        s = st.next_seat(s);
                    }
                    let bombs = st.legal_bombs(s);
                    if bombs.is_empty() {
                        self.stage = Stage::Countdown { from, k: k + 1 };
                        continue;
                    }
                    return Some(bomb_query(s, bombs));
                }
                Stage::Normal => match st.pending() {
                    Pending::GrandTichu(seats) => {
                        let first = crate::sim::grand_order_start(st);
                        let seat = *seats.iter().min_by_key(|&&s| (s + 4 - first) % 4).unwrap();
                        return Some(call_query(seat, DKind::Grand));
                    }
                    Pending::Passing(seats) => {
                        self.stage = Stage::Passing { seats, at: 0, pick: 0, picks: [[None; 3]; 4] };
                    }
                    Pending::Turn(seat) => {
                        if !self.asked_small {
                            self.stage = Stage::SmallRound { first: seat, k: 0 };
                        } else if self.allow_small && st.can_call_small_tichu(seat) {
                            self.stage = Stage::TurnPlay(seat);
                            return Some(call_query(seat, DKind::Small));
                        } else {
                            self.stage = Stage::TurnPlay(seat);
                        }
                    }
                    Pending::Wish(seat) => {
                        let mut options = vec![Opt::Wish(None)];
                        options.extend((2..=14).map(|r| Opt::Wish(Some(r))));
                        return Some(Query { seat, kind: DKind::Wish, options, picks: [None; 3] });
                    }
                    Pending::TrickCountdown(w) => {
                        self.stage = Stage::Countdown { from: st.next_seat(w), k: 0 };
                    }
                    Pending::DragonGiveaway(seat) => {
                        let options = vec![Opt::Dragon(right_seat(seat)), Opt::Dragon(left_seat(seat))];
                        return Some(Query { seat, kind: DKind::Dragon, options, picks: [None; 3] });
                    }
                    Pending::RoundOver | Pending::GameOver => return None,
                },
            }
        }
        panic!("stepper: no progress");
    }

    /// Answer the current question with option `i`.
    pub fn answer(&mut self, i: usize) {
        let q = self.query.take().expect("answer without a question");
        let opt = q.options[i].clone();
        self.decisions += 1;
        let seat = q.seat;
        match (self.stage.clone(), opt) {
            (Stage::Passing { seats, at, pick, mut picks }, Opt::Give(c)) => {
                let r = GIVE_ORDER[pick];
                picks[seat][r - 1] = Some(c);
                let (mut at, mut pick) = (at, pick + 1);
                if pick == 3 {
                    pick = 0;
                    at += 1;
                }
                if at < seats.len() {
                    self.stage = Stage::Passing { seats, at, pick, picks };
                } else {
                    let cw = self.state.settings.clockwise;
                    self.stage = Stage::Normal;
                    for &s in &seats {
                        let pass = super::agent::to_pass_info(s, cw, picks[s]);
                        self.apply(Action::PassCards { seat: s, pass });
                    }
                }
            }
            (Stage::SmallRound { first, k }, Opt::Call(call)) => {
                if call {
                    self.apply(Action::SmallTichu { seat });
                }
                self.stage = Stage::SmallRound { first, k: k + 1 };
            }
            (_, Opt::Call(call)) if q.kind == DKind::Small => {
                if call {
                    self.apply(Action::SmallTichu { seat });
                }
                // Stage is TurnPlay(seat) already.
            }
            (_, Opt::Call(call)) => {
                self.apply(Action::GrandTichu { seat, call });
            }
            (Stage::TurnPlay(_), Opt::Play(c)) => {
                self.apply(Action::Play { seat, cards: c.cards.clone(), phoenix_as: c.phoenix_as });
                self.stage = Stage::BombRound { last: seat, k: 0 };
            }
            (Stage::TurnPlay(_), Opt::Pass) => {
                self.apply(Action::PassTurn { seat });
                self.stage = Stage::Normal;
            }
            (Stage::BombRound { last, k }, Opt::NoBomb) => {
                self.stage = Stage::BombRound { last, k: k + 1 };
            }
            (Stage::Countdown { from, k }, Opt::NoBomb) => {
                self.stage = Stage::Countdown { from, k: k + 1 };
            }
            (Stage::BombRound { .. } | Stage::Countdown { .. }, Opt::Bomb(c)) => {
                self.apply(Action::Bomb { seat, cards: c.cards.clone() });
                self.stage = Stage::BombRound { last: seat, k: 0 };
            }
            (_, Opt::Wish(r)) => {
                self.apply(Action::Wish { seat, rank: r });
                self.stage = Stage::Normal;
            }
            (_, Opt::Dragon(to)) => {
                self.apply(Action::GiveDragon { seat, to });
                self.stage = Stage::Normal;
            }
            (st, o) => panic!("stepper: option {o:?} doesn't fit stage {st:?}"),
        }
    }
}

fn call_query(seat: Seat, kind: DKind) -> Query {
    Query { seat, kind, options: vec![Opt::Call(false), Opt::Call(true)], picks: [None; 3] }
}

fn bomb_query(seat: Seat, bombs: Vec<Combo>) -> Query {
    let mut options = vec![Opt::NoBomb];
    options.extend(bombs.into_iter().map(Opt::Bomb));
    Query { seat, kind: DKind::Bomb, options, picks: [None; 3] }
}

/// Answer `q` the way a `Bot` would, for running rule bots (h2) through a
/// stepper. `pass_cache` holds a seat's whole pass between its three picks.
pub fn bot_answer(
    bot: &mut dyn crate::bot::Bot,
    state: &GameState,
    q: &Query,
    pass_cache: &mut [Option<PassInfo>; 4],
) -> usize {
    let view = state.view(q.seat);
    let find = |o: &Opt| q.options.iter().position(|x| x == o).expect("bot chose an option not offered");
    match q.kind {
        DKind::Grand => bot.grand_tichu(&view) as usize,
        DKind::Small => bot.small_tichu(&view) as usize,
        DKind::Give(k) => {
            if q.picks.iter().all(|p| p.is_none()) {
                pass_cache[q.seat] = Some(bot.pass_cards(&view));
            }
            let p = pass_cache[q.seat].unwrap();
            let dest = abs_of(q.seat, k + 1, state.settings.clockwise);
            let c = p.cards().into_iter().find(|&c| p.recipient(q.seat, c) == Some(dest)).unwrap();
            find(&Opt::Give(c))
        }
        DKind::Play => {
            let plays: Vec<Combo> =
                q.options.iter().filter_map(|o| if let Opt::Play(c) = o { Some(c.clone()) } else { None }).collect();
            let can_pass = q.options.contains(&Opt::Pass);
            match bot.play(&view, &plays, can_pass) {
                Some(i) => i,
                None => q.options.len() - 1,
            }
        }
        DKind::Bomb => {
            let bombs: Vec<Combo> =
                q.options.iter().filter_map(|o| if let Opt::Bomb(c) = o { Some(c.clone()) } else { None }).collect();
            bot.bomb(&view, &bombs).map_or(0, |i| i + 1)
        }
        DKind::Wish => find(&Opt::Wish(bot.wish(&view))),
        DKind::Dragon => find(&Opt::Dragon(bot.dragon_recipient(&view))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// h2 through the stepper plays exactly the round `sim` plays.
    #[test]
    fn stepper_matches_sim() {
        for seed in 0..30u64 {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            let deck = crate::deck::shuffled_deck(&mut rng);
            let mut a = GameState::new(Settings::default());
            a.start_round(deck.clone());
            let mut b = a.clone();
            let mut bots: [Box<dyn crate::bot::Bot>; 4] =
                std::array::from_fn(|s| crate::bots::by_name("h2", seed * 4 + s as u64).unwrap());
            crate::sim::play_dealt_round(&mut a, &mut bots, None).unwrap();
            let mut bots: [Box<dyn crate::bot::Bot>; 4] =
                std::array::from_fn(|s| crate::bots::by_name("h2", seed * 4 + s as u64).unwrap());
            let mut st = Stepper::new(b.clone());
            let mut cache = [None; 4];
            while let Some(q) = st.query() {
                let q = q.clone();
                let i = bot_answer(bots[q.seat].as_mut(), &st.state, &q, &mut cache);
                st.answer(i);
            }
            b = st.state;
            assert_eq!(a.log, b.log, "seed {seed}");
            assert_eq!(a.scores, b.scores);
        }
    }
}
