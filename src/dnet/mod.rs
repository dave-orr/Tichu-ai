//! Deep nets with search ("dnet"): three fully connected residual nets and
//! a search over guessed deals, following the "Tichu AI network design"
//! slide.
//!
//! - `nn::Player` (about 5.4M weights at width 512): scores every legal
//!   move of every decision (plays, passes, bombs, wishes, Dragon gifts,
//!   cards to pass), predicts the gain of calling Tichu / Grand, who holds
//!   each hidden card, and the round's outcome.
//! - `nn::Critic` (about 5.5M): the same view plus the other three hands;
//!   the round margin as 61 bins, and the margin if calling or not.
//! - `nn::Sampler` (about 21.9M): guesses the hidden hands card by card,
//!   and the passes between the other seats, from the view and the other
//!   seats' recent actions.
//!
//! `feat` encodes the inputs, `step` turns a round into questions so many
//! rounds can share one batched forward pass, `agent` is the player net as
//! a bot (`dnet:`), `search` the searching bot (`dsearch:`), and
//! `selfplay` writes training records for all three nets. Training is in
//! `train/dnet/` (see train/dnet/README.md).

pub mod agent;
pub mod feat;
pub mod judge;
pub mod nn;
pub mod search;
pub mod selfplay;
pub mod step;
pub mod winprob;
