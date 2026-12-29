//! After a Small Tichu call, what does the caller do next? Full games with
//! BOT in all four seats; for every Small Tichu call, one JSON line: whether
//! it came at the round's opening ask or right before the caller's own
//! turn, the caller's next action (play, pass with a legal play, forced pass
//! with none, or an out-of-turn bomb), whether it led, and whether the
//! caller went out first.
//!
//!     cargo run --release --example call_pass -- BOT --games N [--seed S] [--threads T] --out FILE.jsonl

use std::io::Write;
use std::sync::{Arc, Mutex};

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde_json::{json, Value};

use tichu_engine::bot::Bot;
use tichu_engine::bots;
use tichu_engine::scoring::RoundResult;
use tichu_engine::sim::play_game;
use tichu_engine::types::*;
use tichu_engine::view::PlayerView;

struct Wrap {
    bot: Box<dyn Bot>,
    game: u64,
    /// The call of this round, filled in until the round ends.
    call: Option<Value>,
    waiting: bool,
    lines: Arc<Mutex<Vec<String>>>,
}

impl Bot for Wrap {
    fn name(&self) -> String {
        self.bot.name()
    }
    fn grand_tichu(&mut self, view: &PlayerView) -> bool {
        self.bot.grand_tichu(view)
    }
    fn small_tichu(&mut self, view: &PlayerView) -> bool {
        let c = self.bot.small_tichu(view);
        if c {
            let t = view.seat % 2;
            let opening = view.played_cards.is_empty() && view.trick_plays.is_empty();
            self.call = Some(json!({"g": self.game, "r": view.round_number, "s": view.seat, "my": view.scores[t],
                "th": view.scores[1 - t], "my_turn": view.turn == view.seat, "opening": opening,
                "cards_played": view.played_cards.len(), "partner_called": view.players[(view.seat + 2) % 4].tichu != TichuCall::None}));
            self.waiting = true;
        }
        c
    }
    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo {
        self.bot.pass_cards(view)
    }
    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> {
        let a = self.bot.play(view, plays, can_pass);
        if self.waiting {
            self.waiting = false;
            let next = match (a, plays.is_empty()) {
                (Some(_), _) => "play",
                (None, true) => "forced_pass",
                (None, false) => "pass",
            };
            if let Some(Value::Object(o)) = self.call.as_mut() {
                o.insert("next".into(), json!(next));
                o.insert("lead".into(), json!(view.current_trick.is_none()));
                o.insert("n_plays".into(), json!(plays.len()));
            }
        }
        a
    }
    fn bomb(&mut self, view: &PlayerView, bombs: &[Combo]) -> Option<usize> {
        let a = self.bot.bomb(view, bombs);
        if self.waiting && a.is_some() {
            self.waiting = false;
            if let Some(Value::Object(o)) = self.call.as_mut() {
                o.insert("next".into(), json!("bomb"));
            }
        }
        a
    }
    fn wish(&mut self, view: &PlayerView) -> Option<Rank> {
        self.bot.wish(view)
    }
    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat {
        self.bot.dragon_recipient(view)
    }
    fn round_over(&mut self, view: &PlayerView, r: &RoundResult) {
        if let Some(Value::Object(mut o)) = self.call.take() {
            o.insert("first".into(), json!(r.out_order[0] == view.seat));
            let t = view.seat % 2;
            o.insert("margin".into(), json!(r.total(t) - r.total(1 - t)));
            self.lines.lock().unwrap().push(Value::Object(o).to_string());
        }
        self.waiting = false;
        self.bot.round_over(view, r);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args[0].clone();
    let opt = |k: &str, d: &str| -> String {
        args.iter().position(|x| x == k).map(|i| args[i + 1].clone()).unwrap_or(d.to_string())
    };
    let games: u64 = opt("--games", "100").parse().unwrap();
    let seed: u64 = opt("--seed", "1").parse().unwrap();
    let threads: u64 = opt("--threads", "4").parse().unwrap();
    let file = Arc::new(Mutex::new(std::fs::File::create(opt("--out", "calls.jsonl")).unwrap()));
    let next = Arc::new(Mutex::new(0u64));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (name, file, next) = (name.clone(), file.clone(), next.clone());
            sc.spawn(move || loop {
                let g = {
                    let mut n = next.lock().unwrap();
                    *n += 1;
                    *n - 1
                };
                if g >= games {
                    break;
                }
                let lines = Arc::new(Mutex::new(vec![]));
                let mut seats: [Box<dyn Bot>; 4] = [0u64, 1, 2, 3].map(|k| -> Box<dyn Bot> {
                    Box::new(Wrap { bot: bots::by_name(&name, seed * 1000 + k).unwrap(), game: g, call: None, waiting: false, lines: lines.clone() })
                });
                let mut rng = StdRng::seed_from_u64(seed * 1_000_003 + g);
                if let Err(e) = play_game(Settings::default(), &mut seats, &mut rng) {
                    eprintln!("game {g}: {e:?}");
                }
                drop(seats);
                let mut f = file.lock().unwrap();
                for l in lines.lock().unwrap().iter() {
                    writeln!(f, "{l}").unwrap();
                }
            });
        }
    });
}
