//! Bundled bots. Register new ones in `by_name` to make them available to
//! the `tichu` CLI.

pub mod calls;
pub mod callnet;
pub mod passnet;
pub mod endgame;
pub mod h2;
pub mod heuristic;
pub mod net;
pub mod passing;
pub mod pimc;
pub mod random;

use crate::bot::Bot;

pub use calls::{CallPolicy, CallsBot};
pub use endgame::EndgameBot;
pub use h2::H2Bot;
pub use heuristic::HeuristicBot;
pub use pimc::PimcBot;
pub use random::RandomBot;

/// Names accepted by `by_name`.
pub const NAMES: &[(&str, &str)] = &[
    ("random", "uniformly random legal moves (some Tichu calls and bombs, to exercise the rules)"),
    ("heuristic", "simple rule-based baseline: dump low combos, don't overtake partner, save the Dragon"),
    ("h2", "stronger rule-based player: card tracking (bosses), hand structure, lead planning, Tichu/1-2 defense, v2 passing (Dog to an opponent)"),
    ("pimcN[@x][/F]", "search bot: N sampled deals x heuristic rollouts per candidate play; @x = rollout noise; flags F: h = h2 rollouts, i = hand inference, b = search bombs, s = search wish and Dragon gift (pimc20, pimc20@0.1, pimc10/hibs); passes with the v2 rules"),
    ("oracleN[@x]", "CHEATS (diagnostic): pimc that searches the real hands (oracle1, oracle20@0.1)"),
    ("eg:BOT", "BOT, but two-player endgames are solved exactly (e.g. eg:heuristic, eg:pimc20)"),
    ("calls:P:BOT", "BOT with call policy P: none, v1 (old heuristic rules), T = v2 Tichu threshold T + v2 Grand, sT = v2 Tichu only, TbN = each bomb counts N winners (default 1; 0b2 = bombs count double), g = v2 Grand only (calls:1:pimc20)"),
    ("passnet[@T]:PATH:BOT", "BOT with its partner card chosen by a learned pass model (.tpass from train/passes.py): keeps BOT's pass unless another card is predicted to gain more than T points (default 0)"),
    ("callnet[@T][~F]:PATH:BOT", "BOT with Grand/Small Tichu calls from a learned call model (.tcall from train/calls.py): call when the predicted game-win gain is above T points (default 0); F = g (model Grand only) or s (model Small only)"),
    ("nocalls:BOT", "same as calls:none:BOT"),
    ("pass2[~F]:BOT", "BOT with v2 passing (F = only these rules: o opponents, m Mah Jong vs Grand, p partner; e.g. pass2~o:h2): low singletons odd left / even right, Mah Jong before a Grand, partner gets my best card unless a gift would make me a Tichu hand"),
    ("net:PATH", "learned policy (a .tnet model from train/) plays its top choice; h2 for calls, passes, bombs out of turn"),
    ("labelN[/FLAGS]:BOT", "the selfplay --q labeler as a player: best of N guessed deals with BOT rollouts, h2 for the rest; flags e = --exact-endgame, iK = --infer K (label10/ei4:net:m.tnet)"),
    ("best[:NET]", "the strongest assembled player: learned partner pass (nets/pass1-p1.tpass, threshold 5), learned Grand calls (nets/calls3-m3.tcall) and Small calls (nets/calls1-m1.tcall) on top of search:NET; NET defaults to nets/v4-gen3.tnet. Paths are relative to the working directory"),
    ("search:PATH", "the strongest bundled player: net:PATH plus search at every play (label24/ep3:net:PATH: 24 guessed deals over the net's top 3 moves, exact two-player endgames, keeps the net's move unless another is clearly ahead); about 0.1 s per play"),
    ("net@T:PATH", "net:PATH sampling its play from softmax(logits / T) instead of the top choice (net@0.5:m.tnet)"),
    ("dnet:PATH", "deep player net (a .dnet from train/dnet/) makes every decision: calls, passes, plays, bombs, wish, Dragon; no search"),
    ("dsearch[K/D/H]:DIR", "DIR/player.dnet plus search for plays, wishes and Dragon gifts: the net's top K moves (6) on D guessed deals (32, from DIR/sampler.dnet) played H decisions ahead (6) and scored by DIR/critic.dnet; 3 threads"),
    ("vpimcN:PATH", "pimcN whose rollouts stop at my next turn and are scored by the model's value head"),
];

/// Card-play net and call models behind `best`, committed under `nets/` so a
/// checkout (the live server's included) has them after `git pull`; see
/// nets/README.md for where each came from. Swap the net with `best:PATH`.
pub const BEST_NET: &str = "nets/v4-gen3.tnet";
pub const BEST_GRAND: &str = "nets/calls3-m3.tcall";
pub const BEST_SMALL: &str = "nets/calls1-m1.tcall";
pub const BEST_PASS: &str = "nets/pass1-p1.tpass";
/// Points a learned partner card must be predicted to gain over h2's before
/// `best` passes it instead (train/README, "Learned passing").
pub const BEST_PASS_THRESHOLD: u32 = 5;

/// The full bot name `best[:NET]` stands for.
pub fn best_spec(net: Option<&str>) -> String {
    format!(
        "passnet@{BEST_PASS_THRESHOLD}:{BEST_PASS}:callnet~g:{BEST_GRAND}:callnet~s:{BEST_SMALL}:search:{}",
        net.unwrap_or(BEST_NET)
    )
}

/// Construct a bundled bot by name.
pub fn by_name(name: &str, seed: u64) -> Option<Box<dyn Bot>> {
    match name {
        "random" => Some(Box::new(RandomBot::new(seed))),
        "heuristic" => Some(Box::new(HeuristicBot::new())),
        "h2" => Some(Box::new(H2Bot::new())),
        "best" => by_name(&best_spec(None), seed),
        _ if name.starts_with("best:") => by_name(&best_spec(Some(&name[5..])), seed),
        _ if name.starts_with("h2~") => Some(Box::new(H2Bot::with_params(h2::Params::parse(&name[3..])?))),
        _ if name.starts_with("nocalls:") => Some(Box::new(CallsBot::new(CallPolicy::Never, by_name(&name[8..], seed)?))),
        _ if name.starts_with("pass2") => {
            let (head, inner) = name.split_once(':')?;
            let flags = match head.strip_prefix("pass2")? {
                "" => "",
                f => f.strip_prefix('~')?,
            };
            let cfg = passing::PassConfig::parse(flags)?;
            Some(Box::new(passing::PassBot::new(cfg, by_name(inner, seed)?)))
        }
        _ if name.starts_with("callnet") => Some(Box::new(callnet::CallNetBot::by_name(name, seed)?)),
        _ if name.starts_with("passnet") => Some(Box::new(passnet::PassNetBot::by_name(name, seed)?)),
        _ if name.starts_with("calls:") => {
            let (policy, inner) = name[6..].split_once(':')?;
            Some(Box::new(CallsBot::new(CallPolicy::parse(policy)?, by_name(inner, seed)?)))
        }
        _ if name.starts_with("net:") || name.starts_with("net@") || name.starts_with("vpimc") => net::by_name(name, seed),
        _ if name.starts_with("dnet:") => match crate::dnet::agent::DnetBot::new(&name[5..]) {
            Ok(b) => Some(Box::new(b)),
            Err(e) => {
                eprintln!("{e}");
                None
            }
        },
        _ if name.starts_with("dsearch") => {
            let (cfg, dir) = crate::dnet::search::parse_spec(name)?;
            match crate::dnet::search::DsearchBot::new(&dir, cfg, seed) {
                Ok(b) => Some(Box::new(b)),
                Err(e) => {
                    eprintln!("{e}");
                    None
                }
            }
        }
        _ if name.starts_with("search:") => crate::selfplay::LabelerBot::by_name(&format!("label24/ep3:net:{}", &name[7..]), seed),
        _ if name.starts_with("label") => crate::selfplay::LabelerBot::by_name(name, seed),
        _ if name.starts_with("eg:") => Some(Box::new(EndgameBot::new(by_name(&name[3..], seed)?))),
        _ => {
            // pimcN / oracleN, optionally @noise, optionally /flags.
            let (name, flags) = name.split_once('/').unwrap_or((name, ""));
            let (head, noise) = match name.split_once('@') {
                Some((h, x)) => (h, x.parse::<f64>().ok().filter(|x| (0.0..=1.0).contains(x))?),
                None => (name, 0.0),
            };
            let bot = if let Some(n) = head.strip_prefix("oracle") {
                PimcBot::oracle(if n.is_empty() { 1 } else { n.parse().ok()? }, seed)
            } else {
                PimcBot::new(head.strip_prefix("pimc")?.parse().ok()?, seed)
            };
            let mut bot = bot.with_noise(noise);
            let mut chars = flags.chars().peekable();
            while let Some(f) = chars.next() {
                match f {
                    'h' => bot.h2_rollouts = true,
                    'i' => {
                        // Optional digit: eps_play = 0.d (i7 = 0.7).
                        let mut cfg = crate::infer::InferConfig::default();
                        if let Some(d) = chars.peek().and_then(|c| c.to_digit(10)) {
                            chars.next();
                            cfg.eps_play = d as f64 / 10.0;
                        }
                        bot.infer = Some(cfg);
                    }
                    'b' => bot.search_bombs = true,
                    's' => bot.search_specials = true,
                    _ => return None,
                }
            }
            Some(Box::new(bot))
        }
    }
}
