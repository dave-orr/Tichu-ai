//! The deep-net pipeline: self-play records, model files, the stepper.

mod common;

use tichu_engine::dnet::feat::*;
use tichu_engine::dnet::nn::{Critic, Player, Sampler};
use tichu_engine::dnet::selfplay::{run, Config, OPT_BYTES, REC_BYTES};

fn records(actor: &str, rounds: usize, name: &str) -> (Vec<u8>, Vec<u8>) {
    records_with(actor, rounds, name, |_| {})
}

fn records_with(actor: &str, rounds: usize, name: &str, tweak: impl FnOnce(&mut Config)) -> (Vec<u8>, Vec<u8>) {
    let prefix = common::temp_path(name);
    let prefix = prefix.to_str().unwrap();
    let mut cfg = Config::new(actor, rounds);
    cfg.threads = 2;
    cfg.seed = 3;
    cfg.explore = 0.1;
    cfg.call_explore = 0.2;
    cfg.batch = 4;
    if actor.starts_with("dnet:") {
        cfg.h2_partner = 0.2;
        cfg.h2_opponents = 0.2;
        cfg.pool = vec![actor[5..].to_string()];
        cfg.pool_prob = 0.3;
        cfg.force_grand = 0.2;
        cfg.force_small = 0.2;
        cfg.rule_pass = 0.2;
        cfg.rule_partner_card = 0.3;
    }
    tweak(&mut cfg);
    let (r, n) = run(&cfg, prefix).unwrap();
    assert_eq!(r, rounds);
    let rec = std::fs::read(format!("{prefix}.rec")).unwrap();
    let opt = std::fs::read(format!("{prefix}.opt")).unwrap();
    assert_eq!(rec.len(), n * REC_BYTES);
    (rec, opt)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn i16_at(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

/// Records are self-consistent: options are contiguous, the choice is in
/// range, call records have two options and none stored, the two teams'
/// margins in a round are opposite, and sampler answers are allowed by
/// their masks.
fn check_records(rec: &[u8], opt: &[u8]) {
    let mut next_opt = 0u32;
    let mut margins: std::collections::HashMap<u32, std::collections::HashSet<i16>> = Default::default();
    let mut with_q = 0;
    for r in rec.chunks(REC_BYTES) {
        let n = u16_at(r, 8) as u32;
        let kind = r[14];
        let total = |i: usize| i16::from_le_bytes(r[i..i + 2].try_into().unwrap());
        assert_eq!(total(892) - total(894), total(12), "round totals don't give the margin");
        assert!(u16_at(r, 10) < n as u16);
        assert_eq!(u32_at(r, 4), next_opt);
        if kind <= 1 {
            assert_eq!(n, 2);
        } else {
            next_opt += n;
        }
        margins.entry(u32_at(r, 0)).or_default().insert(i16_at(r, 12));
        let nq = r[19] as usize;
        if nq > 0 {
            with_q += 1;
        }
        for k in 0..nq {
            let o = 648 + 5 * k;
            let (a, mask) = (r[o + 1] as u32, u32::from_le_bytes([r[o + 2], r[o + 3], r[o + 4], 0]));
            assert!(mask >> a & 1 == 1, "answer {a} not allowed by mask {mask:b}");
        }
        assert!(r[15] < 4 && r[16] < 3);
    }
    assert_eq!(opt.len(), next_opt as usize * OPT_BYTES);
    assert!(with_q > 0, "no sampler targets recorded");
    for (round, m) in margins {
        assert!(m.len() <= 2, "round {round}: margins {m:?}");
        if m.len() == 2 {
            let v: Vec<i16> = m.into_iter().collect();
            assert_eq!(v[0], -v[1], "round {round}");
        }
    }
}

#[test]
fn selfplay_records_with_a_rule_bot() {
    let (rec, opt) = records("h2", 6, "dsp-h2");
    check_records(&rec, &opt);
}

#[test]
fn selfplay_records_with_the_net() {
    let dir = common::random_dnet_dir();
    let (rec, opt) = records(&format!("dnet:{dir}/player.dnet"), 30, "dsp-net");
    check_records(&rec, &opt);
    // Some decisions came from h2 (mixed seats, forced passes), most from the net.
    let rule = rec.chunks(REC_BYTES).filter(|r| r[18] & 2 != 0).count();
    let n = rec.len() / REC_BYTES;
    assert!(rule > 0 && rule < n / 2, "{rule} of {n} records by h2");
    // Forced calls happened: some call records chose to call.
    assert!(rec.chunks(REC_BYTES).any(|r| r[14] <= 1 && r[10] == 1));
}

/// Actor-critic self-play: moves sampled from the policy, each net record
/// carrying the log-probability of its choice.
#[test]
fn selfplay_samples_from_the_policy() {
    let dir = common::random_dnet_dir();
    let (rec, opt) = records_with(&format!("dnet:{dir}/player.dnet"), 20, "dsp-pg", |c| {
        c.temperature = 1.0;
        c.explore = 0.0;
    });
    check_records(&rec, &opt);
    let logp: Vec<f32> = rec
        .chunks(REC_BYTES)
        .filter(|r| r[18] & 2 == 0 && r[14] > 1)
        .map(|r| f32::from_le_bytes(r[888..892].try_into().unwrap()))
        .collect();
    assert!(logp.iter().all(|&x| x.is_finite() && x <= 0.0));
    assert!(logp.iter().filter(|&&x| x < -0.01).count() > logp.len() / 4, "the policy isn't being sampled");
    // Sampled, so often not the top move.
    assert!(rec.chunks(REC_BYTES).filter(|r| r[18] & 1 != 0).count() > 10);
}

#[test]
fn random_models_load_and_pass_their_checks() {
    let dir = common::random_dnet_dir();
    assert!(Player::load(&format!("{dir}/player.dnet")).is_ok());
    assert!(Critic::load(&format!("{dir}/critic.dnet")).is_ok());
    assert!(Sampler::load(&format!("{dir}/sampler.dnet")).is_ok());
    // A player file isn't a critic.
    assert!(Critic::load(&format!("{dir}/player.dnet")).is_err());
}

#[test]
fn a_tampered_model_fails_its_check() {
    let dir = common::random_dnet_dir();
    let mut b = std::fs::read(format!("{dir}/player.dnet")).unwrap();
    let n = b.len();
    for x in &mut b[n / 2..n / 2 + 4000] {
        *x = x.wrapping_add(1);
    }
    let p = common::temp_path("tampered.dnet");
    std::fs::write(&p, b).unwrap();
    assert!(Player::load(p.to_str().unwrap()).is_err());
}

#[test]
fn feature_sizes_are_pinned() {
    // train/dnet/common.py has the same numbers; change both together and
    // bump DFEATURE_VERSION.
    assert_eq!((STATE_DIM, MOVE_DIM, CRITIC_EXTRA, TOKEN_DIM, SAMPLER_TOKEN_DIM), (1664, 192, 576, 64, 2688));
    assert_eq!((REC_BYTES, OPT_BYTES, MAX_QUESTIONS, Q_OUT, N_ANSWERS), (896, 24, 48, 20, 270));
    assert_eq!(DFEATURE_VERSION, 2);
}

/// Leak test: shuffle the hidden cards among the other three hands (each
/// keeping its size) at many points of h2's rounds. The mover's view, its
/// features, the player net's scores and the searched move must not change;
/// if they did, information about the hidden cards would be reaching the
/// player or the search.
#[test]
fn swapping_hidden_cards_changes_nothing_the_mover_sees() {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use tichu_engine::dnet::agent::{evaluate, featurize, shared_player};
    use tichu_engine::dnet::search::{search, Models, SearchConfig};
    use tichu_engine::dnet::step::{bot_answer, Stepper};
    use tichu_engine::engine::GameState;
    use tichu_engine::types::{Phase, Settings};

    let dir = common::random_dnet_dir();
    let net = shared_player(&format!("{dir}/player.dnet")).unwrap();
    let models = Models::load(dir).unwrap();
    let cfg = SearchConfig { top_k: 3, draw: 6, keep: 4, rounds: 1, depth: 3, threads: 1 };
    let (mut checked, mut changed) = (0, 0);
    for seed in 0..6u64 {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut st = GameState::new(Settings::default());
        st.start_round(tichu_engine::deck::shuffled_deck(&mut rng));
        let mut bots: [Box<dyn tichu_engine::bot::Bot>; 4] =
            std::array::from_fn(|s| tichu_engine::bots::by_name("h2", seed * 4 + s as u64).unwrap());
        let mut step = Stepper::new(st);
        let mut cache = [None; 4];
        let mut n = 0;
        while let Some(q) = step.query() {
            let q = q.clone();
            n += 1;
            if step.state.phase == Phase::Playing && n % 3 == 0 {
                let me = q.seat;
                let mut other = step.state.clone();
                let others: Vec<usize> = (0..4).filter(|&s| s != me).collect();
                let mut pool: Vec<_> = others.iter().flat_map(|&s| other.players[s].hand.clone()).collect();
                pool.shuffle(&mut rng);
                for &s in &others {
                    let k = other.players[s].hand.len();
                    let mut h: Vec<_> = pool.drain(..k).collect();
                    tichu_engine::deck::sort_hand(&mut h);
                    other.players[s].hand = h;
                }
                let (a, b) = (step.state.view(me), other.view(me));
                assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap(), "seed {seed}: the view changed");
                let (fa, fb) = (featurize(&a, &q), featurize(&b, &q));
                assert_eq!(fa.state.bytes(), fb.state.bytes(), "seed {seed}: the state features changed");
                for (x, y) in fa.moves.iter().zip(&fb.moves) {
                    assert_eq!(x.bytes(), y.bytes(), "seed {seed}: a move's features changed");
                }
                let (va, vb) = (evaluate(&net, &[&fa]), evaluate(&net, &[&fb]));
                assert_eq!(format!("{va:?}"), format!("{vb:?}"), "seed {seed}: the player's scores changed");
                if q.options.len() > 1 && n % 9 == 0 {
                    let mut ra = rand::rngs::StdRng::seed_from_u64(seed + n);
                    let mut rb = rand::rngs::StdRng::seed_from_u64(seed + n);
                    let sa = search(&models, &cfg, &a, &q, &mut ra);
                    let sb = search(&models, &cfg, &b, &q, &mut rb);
                    assert_eq!(format!("{sa:?}"), format!("{sb:?}"), "seed {seed}: the search changed");
                }
                // The swap is real: the critic, which sees the hidden hands, does see it.
                if encode_critic_extra(&step.state, me).bytes() != encode_critic_extra(&other, me).bytes() {
                    changed += 1;
                }
                checked += 1;
            }
            let i = bot_answer(bots[q.seat].as_mut(), &step.state, &q, &mut cache);
            step.answer(i);
        }
    }
    assert!(checked > 50, "only {checked} positions checked");
    assert!(changed * 10 > checked * 9, "only {changed} of {checked} swaps moved a card");
}
