//! What a critic thinks of a position, for the replay viewer
//! (`tichu replay --critic`): team S0/S2's expected outcome of the round,
//! and, for a critic trained on win probability, its chance of winning the
//! game.
//!
//! The critic sees all four hands, so this is an all-seeing estimate, not
//! what any player at the table knows. It is asked from the seat about to
//! act (`deciders`), so consecutive steps can see the same position from
//! different seats: the step-to-step wobble is the critic disagreeing with
//! itself, not new information.

use serde_json::{json, Value};

use crate::engine::{GameState, Pending};
use crate::types::*;

use super::feat::{critic_input, encode_critic_extra, encode_state, Ctx, DKind, CRITIC_EXTRA, STATE_DIM};
use super::nn::Critic;
use super::winprob::{table, Objective, EQUITY_SCALE};

/// The seats deciding in this state, and what they decide: the critic
/// only ever saw a state from the seat that was about to act (its value
/// from any other seat is out of its training data and much worse), so it
/// is asked from those seats. Between the last pass and the trick being
/// taken it is asked from the seat about to win it, as if it were leading.
fn deciders(st: &GameState) -> Vec<(Seat, DKind)> {
    match st.pending() {
        Pending::GrandTichu(seats) if !seats.is_empty() => seats.into_iter().map(|s| (s, DKind::Grand)).collect(),
        Pending::GrandTichu(_) | Pending::Passing(_) => (0..4).map(|s| (s, DKind::Give(0))).collect(),
        Pending::Turn(s) | Pending::TrickCountdown(s) => vec![(s, DKind::Play)],
        Pending::Wish(s) => vec![(s, DKind::Wish)],
        Pending::DragonGiveaway(s) => vec![(s, DKind::Dragon)],
        Pending::RoundOver | Pending::GameOver => vec![],
    }
}

/// Team S0/S2's value of the round in the critic's units (point margin,
/// or win equity): the real outcome once the round is over, else the
/// critic's from the deciding seats (averaged if several).
pub fn team0_value(critic: &Critic, st: &GameState) -> f32 {
    let who = deciders(st);
    if who.is_empty() {
        return st.last_result().map_or(0.0, |r| critic.objective.round_value(st.scores, r, 0));
    }
    let w = STATE_DIM + CRITIC_EXTRA;
    let mut x = vec![0.0; who.len() * w];
    for (&(s, kind), row) in who.iter().zip(x.chunks_mut(w)) {
        let view = st.view(s);
        let ctx = Ctx::new(&view, kind);
        critic_input(&encode_state(&ctx), &encode_critic_extra(st, s)).write_f32(row);
    }
    let v = critic.values(&x, who.len());
    let sum: f32 = who.iter().zip(&v).map(|(&(s, _), &v)| if team_for_seat(s) == 0 { v } else { -v }).sum();
    sum / who.len() as f32
}

/// The replay step annotation: `{"margin": m}` (team S0/S2's expected
/// margin) for a margin critic, `{"equity": e, "winp": p}` for a win
/// probability critic, where `p` is S0/S2's chance of winning the game.
/// `start` is the scores at the start of the round.
pub fn annotate(critic: &Critic, st: &GameState, start: [i32; 2]) -> Value {
    let v = team0_value(critic, st);
    let over = matches!(st.phase, Phase::RoundEnd | Phase::GameEnd);
    match critic.objective {
        Objective::Margin => json!({ "margin": round(v as f64, 1) }),
        Objective::WinProb => {
            let p = if over { table().p(st.scores[0], st.scores[1]) } else { table().p(start[0], start[1]) + v / EQUITY_SCALE };
            json!({ "equity": v.round(), "winp": round(p.clamp(0.0, 1.0) as f64, 3) })
        }
    }
}

fn round(x: f64, places: i32) -> f64 {
    let k = 10f64.powi(places);
    (x * k).round() / k
}
