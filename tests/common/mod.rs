//! Helpers shared by the integration tests.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::OnceLock;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use tichu_engine::bot::Bot;
use tichu_engine::bots;
use tichu_engine::engine::{Action, GameState};
use tichu_engine::features::{ACTION_DIM, FEATURE_VERSION, STATE_DIM};
use tichu_engine::sim::play_dealt_round;
use tichu_engine::deck::shuffled_deck;
use tichu_engine::scoring::RoundResult;
use tichu_engine::types::*;

/// A small random model in the `.tnet` format (see `src/bots/net.rs`),
/// written once per test binary. Returns its path.
pub fn random_tnet() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = temp_path("random.tnet");
        std::fs::write(&path, tnet_bytes(5, true)).unwrap();
        path.to_str().unwrap().to_string()
    })
}

/// A small random model in the `.te2e` format (see `src/bots/e2enet.rs`):
/// one attention layer over the history, random weights, no check decisions.
pub fn random_te2e() -> &'static str {
    use tichu_engine::e2e::{CAND_DIM, E_STATE_DIM};
    use tichu_engine::features::TOKEN_DIM;
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let mut rng = StdRng::seed_from_u64(11);
        let (w, k, d) = (16, 8, 8);
        let mut tensors: Vec<(String, Vec<usize>)> = vec![
            ("tok_in.weight".into(), vec![d, TOKEN_DIM]),
            ("tok_in.bias".into(), vec![d]),
            ("pos.weight".into(), vec![257, d]),
            ("cls".into(), vec![d]),
        ];
        let l = "attn.layers.0";
        for (name, shape) in [
            ("self_attn.in_proj_weight", vec![3 * d, d]),
            ("self_attn.in_proj_bias", vec![3 * d]),
            ("self_attn.out_proj.weight", vec![d, d]),
            ("self_attn.out_proj.bias", vec![d]),
            ("linear1.weight", vec![2 * d, d]),
            ("linear1.bias", vec![2 * d]),
            ("linear2.weight", vec![d, 2 * d]),
            ("linear2.bias", vec![d]),
            ("norm1.weight", vec![d]),
            ("norm1.bias", vec![d]),
            ("norm2.weight", vec![d]),
            ("norm2.bias", vec![d]),
        ] {
            tensors.push((format!("{l}.{name}"), shape));
        }
        for (name, shape) in [
            ("attn_norm.weight", vec![d]),
            ("attn_norm.bias", vec![d]),
            ("inp.weight", vec![w, E_STATE_DIM + d]),
            ("inp.bias", vec![w]),
            ("blocks.0.weight", vec![w, w]),
            ("blocks.0.bias", vec![w]),
            ("value.0.weight", vec![k / 2, w]),
            ("value.0.bias", vec![k / 2]),
            ("value.2.weight", vec![1, k / 2]),
            ("value.2.bias", vec![1]),
            ("q1.weight", vec![k, w + CAND_DIM]),
            ("q1.bias", vec![k]),
            ("q2.weight", vec![6, k]),
            ("q2.bias", vec![6]),
        ] {
            tensors.push((name.into(), shape));
        }
        let header = serde_json::json!({
            "dims": {"state_dim": E_STATE_DIM, "cand_dim": CAND_DIM, "token_dim": TOKEN_DIM},
            "arch": {"width": w, "depth": 2, "head": k, "seq": d, "seq_kind": "attn", "seq_layers": 1},
            "scale": 100.0, "max_tokens": 256, "heads": 4, "probes": 0,
            "tensors": tensors.iter().map(|(n, s)| serde_json::json!({"name": n, "shape": s})).collect::<Vec<_>>(),
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut file = b"TE2N".to_vec();
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&(hb.len() as u32).to_le_bytes());
        file.extend_from_slice(&hb);
        for (_, shape) in &tensors {
            for _ in 0..shape.iter().product::<usize>() {
                file.extend_from_slice(&rng.gen_range(-0.3f32..0.3).to_le_bytes());
            }
        }
        let path = temp_path("random.te2e");
        std::fs::write(&path, file).unwrap();
        path.to_str().unwrap().to_string()
    })
}

/// A `.tnet` file with a 16-wide trunk and 8-wide heads, random weights.
pub fn tnet_bytes(seed: u64, with_weights: bool) -> Vec<u8> {
    tnet_with_header(seed, with_weights, |_| {})
}

pub fn tnet_with_header(seed: u64, with_weights: bool, edit: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let mut rng = StdRng::seed_from_u64(seed);
    let (h, k) = (16, 8);
    let shapes = [vec![[h, STATE_DIM], [h, h]], vec![[k, h], [1, k]], vec![[k, h + ACTION_DIM], [1, k]]];
    let mut header = serde_json::json!({
        "feature_version": FEATURE_VERSION, "state_dim": STATE_DIM, "action_dim": ACTION_DIM,
        "trunk": shapes[0], "value": shapes[1], "policy": shapes[2], "value_scale": 100.0,
    });
    edit(&mut header);
    let hb = serde_json::to_vec(&header).unwrap();
    let mut file = b"TNET".to_vec();
    file.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    file.extend_from_slice(&hb);
    if with_weights {
        for group in &shapes {
            for &[out, inp] in group {
                for _ in 0..out * inp + out {
                    file.extend_from_slice(&rng.gen_range(-0.3f32..0.3).to_le_bytes());
                }
            }
        }
    }
    file
}

/// A fresh path under the system temp dir, unique to this process.
pub fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("tichu-test-{}-{name}", std::process::id()))
}

/// Every kind of bundled bot, in the cheapest configuration that still
/// exercises its code paths. Learned bots use `random_tnet()`.
pub fn bot_specs() -> Vec<String> {
    let mut v: Vec<String> = [
        "random",
        "heuristic",
        "h2",
        "h2~fight_pts=5,danger=3,bomb_mode=0",
        "pimc2",
        "pimc2@0.3",
        "pimc2/h",
        "pimc2/hibs",
        "pimc2/i7",
        "oracle1",
        "eg:heuristic",
        "eg:h2",
        "calls:v1:h2",
        "calls:0:heuristic",
        "calls:s-10:h2",
        "calls:g:random",
        "nocalls:random",
        "pass2:h2",
        "pass2~o:heuristic",
        "pass2~mpdx:random",
        "pass2:pimc2",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    v.push(format!("net:{}", random_tnet()));
    v.push(format!("vpimc2:{}", random_tnet()));
    v.push(format!("label2/p3:net:{}", random_tnet()));
    v.push(format!("search:{}", random_tnet()));
    v.push(format!("e2e:{}:h2", random_te2e()));
    v.push(format!("e2e~a@5:{}:heuristic", random_te2e()));
    v.push(format!("e2e~c:{}:h2", random_te2e()));
    v
}

pub fn bot(spec: &str, seed: u64) -> Box<dyn Bot> {
    bots::by_name(spec, seed).unwrap_or_else(|| panic!("by_name rejected '{spec}'"))
}

/// Play one dealt round, logging every action. Seats 0/2 get `a`, 1/3 `b`.
pub fn logged_round(a: &str, b: &str, seed: u64, clockwise: bool) -> (Vec<Card>, Vec<Action>, RoundResult) {
    let mut bots: [Box<dyn Bot>; 4] = [0u64, 1, 2, 3].map(|s| bot(if s % 2 == 0 { a } else { b }, seed * 4 + s));
    let mut state = GameState::new(Settings { clockwise, ..Settings::default() });
    let deck = shuffled_deck(&mut StdRng::seed_from_u64(seed));
    state.start_round(deck.clone());
    let mut actions = Vec::new();
    let mut obs = |_: &GameState, a: &Action| actions.push(a.clone());
    let r = play_dealt_round(&mut state, &mut bots, Some(&mut obs))
        .unwrap_or_else(|e| panic!("{a} vs {b}, seed {seed}: {e}"));
    (deck, actions, r)
}
