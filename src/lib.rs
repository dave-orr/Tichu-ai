//! Tichu engine and bot-testing harness.
//!
//! - `engine`: the rules (a faithful port of the production TS engine)
//! - `view`: what one seat can see; the only thing bots receive
//! - `bot`: the `Bot` trait; `bots`: bundled bots
//! - `sim`: plays rounds/games between four bots
//! - `arena`: seeded, duplicate, multithreaded head-to-head evaluation
//! - `endgame`: exact solver for two-player endgames
//! - `features`, `selfplay`: inputs for learned bots and training-data export
//! - `calllabel`: counterfactual call/no-call records for learned calls
//! - `trace`: JSON round traces (used to diff against the TS engine)
//! - `llm`: language-model players and a resumable match runner
//! - `replay`: game logs and the visual replay viewer
//! - `live`: play on the real server through its AI player API
//! - `analyze`: a bot's choice at every decision of a logged real round

pub mod analyze;
pub mod arena;
pub mod bot;
pub mod bots;
pub mod calllabel;
pub mod passlabel;
pub mod combinations;
pub mod deck;
pub mod dnet;
pub mod endgame;
pub mod engine;
pub mod evaluate;
pub mod features;
pub mod hand;
pub mod humanlog;
pub mod infer;
#[cfg(not(target_arch = "wasm32"))]
pub mod live;
pub mod llm;
pub mod passfill;
pub mod replay;
pub mod scoring;
pub mod selfplay;
pub mod sim;
pub mod trace;
pub mod types;
pub mod view;
