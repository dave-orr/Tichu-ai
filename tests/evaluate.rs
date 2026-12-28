//! `evaluate`: where a seat's choices differ from the net's, and what that costs.

mod common;

use common::server_round_log_json;

use tichu_engine::analyze::Suggestion;
use tichu_engine::evaluate::{evaluate, EvalConfig};
use tichu_engine::humanlog::{LogAction, RoundLog};

fn cfg(deals: usize, threads: usize) -> EvalConfig {
    EvalConfig { deals, threads, ..EvalConfig::default() }
}

/// The net graded on rounds it played itself agrees with every choice, so
/// nothing is played out.
#[test]
fn best_agrees_with_its_own_rounds() {
    for (seed, clockwise) in [(1, false), (2, true)] {
        let (json, _) = server_round_log_json("best", seed, clockwise, true);
        let log: RoundLog = serde_json::from_value(json).unwrap();
        for seat in 0..4 {
            let e = evaluate(&log, seat, &cfg(4, 2)).unwrap();
            assert!(!e.decisions.is_empty());
            assert_eq!(e.decisions[0].kind, "pass");
            for d in &e.decisions {
                assert!(d.same, "seed {seed} seat {seat}: {d:?}");
                assert!(d.delta.is_none());
            }
        }
    }
}

/// h2's rounds: the net disagrees somewhere, each disagreement gets finite
/// deltas, every decision belongs to the graded seat, and the answers don't
/// depend on the thread count.
#[test]
fn h2_rounds_get_graded_deterministically() {
    let (json, _) = server_round_log_json("h2", 3, false, true);
    let log: RoundLog = serde_json::from_value(json).unwrap();
    let t = std::time::Instant::now();
    let one = evaluate(&log, 1, &cfg(6, 1)).unwrap();
    eprintln!("seat 1, 6 deals, 1 thread: {:?}", t.elapsed());
    let three = evaluate(&log, 1, &cfg(6, 3)).unwrap();
    assert_eq!(one, three);
    let differ: Vec<_> = one.decisions.iter().filter(|d| !d.same).collect();
    assert!(!differ.is_empty(), "h2 and the net agreed on everything");
    for d in &one.decisions {
        assert_eq!(d.same, d.delta.is_none() && d.same, "{d:?}");
        if let Some(x) = d.delta {
            for v in [x.margin, x.margin_se, x.hand, x.hand_se, x.game, x.game_se] {
                assert!(v.is_finite(), "{d:?}");
            }
            // At 0-0 the hand and game views coincide.
            assert!((x.hand - x.game).abs() < 1e-9);
        }
        if let Some(a) = d.action {
            let seat = match &log.actions[a] {
                LogAction::Play { seat, .. } | LogAction::Pass { seat } | LogAction::Wish { seat, .. } | LogAction::Dragon { seat, .. } => *seat,
                other => panic!("graded a {other:?}"),
            };
            assert_eq!(seat, 1);
            assert!(!matches!(d.suggestion, None | Some(Suggestion::Dragon { to: 1 | 3 })));
        }
    }
}
