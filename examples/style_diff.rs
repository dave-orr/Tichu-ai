//! How differently do two bots play? Full games to 1000 with bot A in all
//! four seats; at every decision B is asked too, on the same view (B's
//! answer is never played). Then the same games with the roles swapped.
//!
//!     cargo run --release --example style_diff -- A B --games N [--seed S] [--threads T] --out FILE.jsonl
//!
//! One JSON line per decision: who played (a / b), the decision kind, the
//! decider's and the other team's score at the start of the round, the
//! number of options, and whether the two bots chose the same; for calls
//! also both answers. One line per seat per round ("round") with the call
//! actually made and whether its caller went out first.

use std::io::Write;
use std::sync::{Arc, Mutex};

use rand::rngs::StdRng;
use rand::SeedableRng;
use serde_json::json;

use tichu_engine::bot::Bot;
use tichu_engine::bots;
use tichu_engine::scoring::RoundResult;
use tichu_engine::sim::play_game;
use tichu_engine::types::*;
use tichu_engine::view::PlayerView;

struct Shadow {
    main: Box<dyn Bot>,
    other: Box<dyn Bot>,
    who: &'static str,
    game: u64,
    out: Arc<Mutex<Vec<String>>>,
    lines: Vec<String>,
}

impl Shadow {
    fn rec(&mut self, view: &PlayerView, kind: &str, n: usize, same: bool, extra: serde_json::Value) {
        let t = view.seat % 2;
        let mut j = json!({"w": self.who, "g": self.game, "r": view.round_number, "s": view.seat, "k": kind,
            "my": view.scores[t], "th": view.scores[1 - t], "n": n, "same": same,
            "cards": view.hand.len()});
        if let (Some(o), Some(e)) = (j.as_object_mut(), extra.as_object()) {
            for (k, v) in e {
                o.insert(k.clone(), v.clone());
            }
        }
        self.lines.push(j.to_string());
    }
}

impl Bot for Shadow {
    fn name(&self) -> String {
        self.main.name()
    }
    fn grand_tichu(&mut self, view: &PlayerView) -> bool {
        let (a, b) = (self.main.grand_tichu(view), self.other.grand_tichu(view));
        self.rec(view, "grand", 2, a == b, json!({"main": a, "other": b}));
        a
    }
    fn small_tichu(&mut self, view: &PlayerView) -> bool {
        let (a, b) = (self.main.small_tichu(view), self.other.small_tichu(view));
        self.rec(view, "small", 2, a == b, json!({"main": a, "other": b}));
        a
    }
    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo {
        let (a, b) = (self.main.pass_cards(view), self.other.pass_cards(view));
        self.rec(view, "pass", 0, a == b, json!({"partner_same": a.partner == b.partner}));
        a
    }
    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> {
        let n = plays.len() + can_pass as usize;
        let a = self.main.play(view, plays, can_pass);
        if n >= 2 {
            let b = self.other.play(view, plays, can_pass);
            let lead = view.current_trick.is_none();
            let left: Vec<usize> = (0..4).map(|x| view.players[x].card_count).collect();
            self.rec(view, "play", n, a == b, json!({"lead": lead, "a_pass": a.is_none(), "b_pass": b.is_none(),
                "left": left}));
        }
        a
    }
    fn bomb(&mut self, view: &PlayerView, bombs: &[Combo]) -> Option<usize> {
        let (a, b) = (self.main.bomb(view, bombs), self.other.bomb(view, bombs));
        self.rec(view, "bomb", bombs.len() + 1, a == b, json!({"main": a.is_some(), "other": b.is_some()}));
        a
    }
    fn wish(&mut self, view: &PlayerView) -> Option<Rank> {
        let (a, b) = (self.main.wish(view), self.other.wish(view));
        self.rec(view, "wish", 0, a == b, json!({}));
        a
    }
    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat {
        let (a, b) = (self.main.dragon_recipient(view), self.other.dragon_recipient(view));
        self.rec(view, "dragon", 2, a == b, json!({}));
        a
    }
    fn round_over(&mut self, view: &PlayerView, r: &RoundResult) {
        let s = view.seat;
        let t = s % 2;
        // view.scores are after the round here; take the round back off.
        let my = view.scores[t] - r.total(t);
        let th = view.scores[1 - t] - r.total(1 - t);
        let call = match r.tichu_calls[s] {
            TichuCall::None => "none",
            TichuCall::Small => "small",
            TichuCall::Grand => "grand",
        };
        self.lines.push(json!({"w": self.who, "g": self.game, "r": view.round_number, "s": s, "k": "round",
            "my": my, "th": th, "call": call, "first": r.out_order[0] == s,
            "margin": r.total(t) - r.total(1 - t)}).to_string());
        self.main.round_over(view, r);
        self.other.round_over(view, r);
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        self.out.lock().unwrap().append(&mut self.lines);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (a, b) = (args[0].clone(), args[1].clone());
    let opt = |k: &str, d: &str| -> String {
        args.iter().position(|x| x == k).map(|i| args[i + 1].clone()).unwrap_or(d.to_string())
    };
    let games: u64 = opt("--games", "100").parse().unwrap();
    let seed: u64 = opt("--seed", "1").parse().unwrap();
    let threads: u64 = opt("--threads", "4").parse().unwrap();
    let path = opt("--out", "style.jsonl");
    let out = Arc::new(Mutex::new(Vec::<String>::new()));
    let file = Arc::new(Mutex::new(std::fs::File::create(&path).unwrap()));
    let next = Arc::new(Mutex::new(0u64));
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (a, b, out, file, next) = (a.clone(), b.clone(), out.clone(), file.clone(), next.clone());
            sc.spawn(move || loop {
                let job = {
                    let mut n = next.lock().unwrap();
                    let j = *n;
                    *n += 1;
                    j
                };
                if job >= 2 * games {
                    break;
                }
                let (g, swap) = (job / 2, job % 2 == 1);
                let (m, o, who) = if swap { (&b, &a, "b") } else { (&a, &b, "a") };
                {
                    let mut seats: [Box<dyn Bot>; 4] = [0u64, 1, 2, 3].map(|k| -> Box<dyn Bot> {
                        Box::new(Shadow {
                            main: bots::by_name(m, seed * 1000 + k).unwrap(),
                            other: bots::by_name(o, seed * 1000 + k).unwrap(),
                            who,
                            game: g,
                            out: out.clone(),
                            lines: vec![],
                        })
                    });
                    let mut rng = StdRng::seed_from_u64(seed * 1_000_003 + g);
                    if let Err(e) = play_game(Settings::default(), &mut seats, &mut rng) {
                        eprintln!("game {g}: {e:?}");
                    }
                }
                let lines: Vec<String> = std::mem::take(&mut *out.lock().unwrap());
                let mut f = file.lock().unwrap();
                for l in lines {
                    writeln!(f, "{l}").unwrap();
                }
                if g % 50 == 0 && !swap {
                    eprintln!("game {g}");
                }
            });
        }
    });
}
