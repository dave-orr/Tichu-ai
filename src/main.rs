use std::process::exit;

use rand::rngs::StdRng;
use rand::SeedableRng;

use tichu_engine::arena::{self, ArenaConfig, Mode};
use tichu_engine::bot::{Bot, BotFactory};
use tichu_engine::bots;
use tichu_engine::deck::shuffled_deck;
use tichu_engine::engine::{Action, GameState};
use tichu_engine::sim::play_dealt_round;
use tichu_engine::trace::trace_round;
use tichu_engine::types::*;

const USAGE: &str = "\
usage:
  tichu bots                              list bundled bots
  tichu arena <A> <B> [options]           pit bot A against bot B
      --rounds N      score N independent deals by point margin (default 2000)
      --games N       play N full games to 1000 instead
      --seed S        RNG seed (default 1)
      --threads T     worker threads (default: all cores)
      --no-duplicate  play each deal once instead of once per seating
      --clockwise     clockwise play direction
      --progress FILE append a JSON line per finished deal or game to FILE
      --log DIR       write game logs (deal-NNNN.json, both seatings) for
                      the first --log-deals deals (default 20) to DIR
  tichu replay <LOG.json>... [--out FILE] [--json] [--critic FILE] [--start-scores A,B]
                                          build the visual replay viewer
                                          (one HTML file, default replay.html)
                                          from game logs (tichu arena --log,
                                          llm_match games/); --json prints the
                                          replay data instead; --critic adds a
                                          dnet critic's live win % (or expected
                                          margin) to every step; --start-scores
                                          replays each round as if S0/S2 had A
                                          and S1/S3 B (default: the log's, or 0-0)
  tichu play <A> <B> [--seed S]           narrate one round (A = seats 0/2)
  tichu selfplay --out FILE [options]     export training records (see train/README.md)
      --bot NAME      bot in all four seats, and the label unless --q (default heuristic)
      --rounds N      rounds to play (default 10000)
      --q N           label with an N-sample PIMC search instead, and write its Q-values
      --rollout NAME  rollout policy for --q (default heuristic; e.g. net:models/q10.tnet)
      --explore P     play a random option with probability P (the label is still recorded)
      --exact-endgame with --q: label two-player endgames with the solver's exact values
      --pass-fill     with --q: give the other seats of each guessed deal their pass knowledge
      --infer K       with --q: weight guessed deals by the others' plays (K candidates each)
      --q-max M       with --q: keep sampling (up to M) until the best option is clearly ahead
      --anchor K      with --q and a net rollout: search only the net's top K options and
                      keep its choice unless another is clearly ahead
      --played-only   record only the option played (one-option records, no history
                      tokens): Deep Monte Carlo data for train/dmc.py
      --critic P      with --played-only: on this share of decisions, play the round out
                      from the real deal after each of the top --critic-k options (4),
                      with --rollout in all seats, and record those margins as Q
      --seed S, --threads T
  tichu calllabel --out FILE [options]    Tichu / Grand Tichu call records for train/calls.py
      --bot NAME      bot in all four seats and the rollouts (default h2)
      --rounds N      rounds to play (default 1000)
      --later-small P label each Small Tichu offer after a seat's first with probability P
                      (default 0.25)
      --scores FILE   start each round from a game score drawn from FILE (lines
                      'team0 team1'; train/calls.py --write-states makes one)
      --seed S, --threads T
  tichu passlabel --out FILE [options]    pass records for train/passes.py: every partner card of
                                          each seat's pass, played out on the real deal
      --bot NAME      bot in all four seats and the playouts (default h2)
      --rounds N      rounds to label (default 1000; four pass decisions each)
      --seed S, --threads T
  tichu dselfplay --out PREFIX [options]  deep-net training records (PREFIX.rec, PREFIX.opt; see
                                          train/dnet/README.md): every decision with a choice
      --actor NAME    dnet:PATH (a player .dnet) or any bot (default h2)
      --rounds N      rounds to play (default 1000)
      --explore P     dnet actor: a random option with probability P
      --temperature T dnet actor: sample moves from softmax(scores / T) instead (actor-critic)
      --call-explore P  dnet actor: drop a Tichu / Grand call the net wants with probability P
      --force-grand P, --force-small P
                      dnet actor: force a Grand / Small Tichu call the net declined
      --h2-partner P  dnet actor: share of rounds with one seat played by h2
      --h2-opponents P  dnet actor: share of rounds with one whole team played by h2
      --pool A,B,...  older player .dnet files; --pool-prob P: share of rounds where one
                      team is played by one of them (its decisions aren't recorded)
      --rule-pass P   dnet actor: a seat makes h2's whole pass with probability P,
                      else h2's partner card with probability --rule-partner-card
      --batch N       rounds per thread played in lockstep (default 64)
      --zero-scores   start every round at 0-0 (default: 60% from random game scores)
      --seed S, --threads T
  tichu dnet-init --out DIR [--width W] [--blocks B] [--seed S]
                                          random player/critic/sampler .dnet files (tests,
                                          smoke runs; default width 32, 1 block)
  tichu live --bot NAME [options]         play on a real server (dave-orr/tichu) through its AI
                                          API: claim open AI seats and play them, until stopped.
                                          Needs the server's token in the BOT_TOKEN env variable.
      --server URL    the server (default http://localhost:3000)
      --name NAME     the name shown at the table (default Tichu AI; max 20 chars)
      --room CODE     join this room only, then exit (default: any room with an open AI seat)
      --delay-ms MS   pause before each move, so people can follow (default 800; bombs: none)
      --games N       exit after N seat-games (default: run forever)
      --max-seats N   play at most N seats at once (default 8)
      --poll-secs S   how often to look for open seats (default 3)
  tichu analyze --bot NAME [--threads T]  read one server round log (JSON, with `actions`) on
                                          stdin and print, as JSON, what the bot would have done
                                          at each decision: passes, plays, the wish, the Dragon
                                          gift (dave-orr/tichu's hand review; src/analyze.rs)
      --threads T     worker threads (default 2)
  tichu evaluate --seat S [--deals N] [--threads T] [--net PATH]
                                          read one server round log on stdin and grade seat S's
                                          decisions: where the net would have chosen differently,
                                          both choices played out on N guessed deals (default 32),
                                          and the gap in points and in win chance (dave-orr/tichu's
                                          game analysis; src/evaluate.rs)
  tichu trace [--rounds N] [--seed S] [--bot NAME]
                                          JSONL round traces for tools/ts-diff";

fn factory(name: &str) -> Box<BotFactory> {
    if bots::by_name(name, 0).is_none() {
        eprintln!("unknown bot '{name}'. Bundled bots:");
        list_bots();
        exit(2);
    }
    let name = name.to_string();
    Box::new(move |seed| bots::by_name(&name, seed).unwrap())
}

fn list_bots() {
    for (name, desc) in bots::NAMES {
        eprintln!("  {name:<12} {desc}");
    }
}

struct Args {
    positional: Vec<String>,
    flags: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(raw: &[String]) -> Args {
        let mut a = Args { positional: vec![], flags: vec![] };
        let mut i = 0;
        while i < raw.len() {
            let s = &raw[i];
            if let Some(f) = s.strip_prefix("--") {
                let takes_value = !matches!(f, "no-duplicate" | "clockwise" | "json" | "body-only" | "exact-endgame" | "played-only" | "pass-fill" | "zero-scores");
                let v = if takes_value { i += 1; raw.get(i).cloned() } else { None };
                if takes_value && v.is_none() {
                    eprintln!("--{f} needs a value");
                    exit(2);
                }
                a.flags.push((f.to_string(), v));
            } else {
                a.positional.push(s.clone());
            }
            i += 1;
        }
        a
    }
    fn has(&self, f: &str) -> bool {
        self.flags.iter().any(|(k, _)| k == f)
    }
    fn num<T: std::str::FromStr>(&self, f: &str) -> Option<T> {
        self.flags.iter().find(|(k, _)| k == f).map(|(_, v)| {
            v.as_deref().unwrap().parse().unwrap_or_else(|_| {
                eprintln!("bad value for --{f}");
                exit(2)
            })
        })
    }
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = raw.first() else {
        eprintln!("{USAGE}");
        exit(2);
    };
    let args = Args::parse(&raw[1..]);
    let seed: u64 = args.num("seed").unwrap_or(1);
    let settings = Settings { clockwise: args.has("clockwise"), ..Settings::default() };

    match cmd.as_str() {
        "bots" => list_bots(),
        "analyze" => {
            let bot = args.flags.iter().find(|(k, _)| k == "bot").and_then(|(_, v)| v.clone()).unwrap_or_else(|| "best".into());
            let _ = factory(&bot); // exits on an unknown name
            let mut text = String::new();
            if let Err(e) = std::io::Read::read_to_string(&mut std::io::stdin(), &mut text) {
                eprintln!("stdin: {e}");
                exit(1);
            }
            let log: tichu_engine::humanlog::RoundLog = serde_json::from_str(&text).unwrap_or_else(|e| {
                eprintln!("bad round log: {e}");
                exit(1)
            });
            match tichu_engine::analyze::analyze(&log, &bot, args.num("threads").unwrap_or(2)) {
                Ok(a) => println!("{}", serde_json::to_string(&a).unwrap()),
                Err(e) => {
                    eprintln!("{e}");
                    exit(1);
                }
            }
        }
        "evaluate" => {
            let mut cfg = tichu_engine::evaluate::EvalConfig::default();
            if let Some(n) = args.num("deals") {
                cfg.deals = n;
            }
            if let Some(t) = args.num("threads") {
                cfg.threads = t;
            }
            if let Some((_, Some(p))) = args.flags.iter().find(|(k, _)| k == "net") {
                cfg.net = p.clone();
            }
            let Some(seat) = args.num::<usize>("seat") else {
                eprintln!("evaluate needs --seat 0..3");
                exit(2);
            };
            let mut text = String::new();
            if let Err(e) = std::io::Read::read_to_string(&mut std::io::stdin(), &mut text) {
                eprintln!("stdin: {e}");
                exit(1);
            }
            let log: tichu_engine::humanlog::RoundLog = serde_json::from_str(&text).unwrap_or_else(|e| {
                eprintln!("bad round log: {e}");
                exit(1)
            });
            match tichu_engine::evaluate::evaluate(&log, seat, &cfg) {
                Ok(a) => println!("{}", serde_json::to_string(&a).unwrap()),
                Err(e) => {
                    eprintln!("{e}");
                    exit(1);
                }
            }
        }
        "arena" => {
            let [a, b] = two_bots(&args);
            let mut cfg = ArenaConfig { seed, settings, duplicate: !args.has("no-duplicate"), ..Default::default() };
            if let Some(t) = args.num("threads") {
                cfg.threads = t;
            }
            if let Some(n) = args.num("games") {
                cfg.mode = Mode::Games;
                cfg.count = n;
            } else {
                cfg.count = args.num("rounds").unwrap_or(2000);
            }
            if let Some((_, Some(dir))) = args.flags.iter().find(|(k, _)| k == "log") {
                cfg.log_dir = Some(dir.into());
                cfg.log_deals = args.num("log-deals").unwrap_or(20);
            }
            if let Some((_, Some(p))) = args.flags.iter().find(|(k, _)| k == "progress") {
                cfg.progress = Some(p.into());
            }
            let start = std::time::Instant::now();
            let report = arena::run(&a, &*factory(&a), &b, &*factory(&b), &cfg);
            print!("{}", report.summary());
            println!("  ({:.1}s)", start.elapsed().as_secs_f64());
            if !report.errors.is_empty() {
                exit(1);
            }
        }
        "replay" => {
            if args.positional.is_empty() {
                eprintln!("{USAGE}");
                exit(2);
            }
            let critic = args.flags.iter().find(|(k, _)| k == "critic").and_then(|(_, v)| v.clone()).map(|p| {
                tichu_engine::dnet::nn::Critic::load(&p).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    exit(1)
                })
            });
            let judge = |st: &tichu_engine::engine::GameState, start: [i32; 2]| tichu_engine::dnet::judge::annotate(critic.as_ref().unwrap(), st, start);
            let scores = args.flags.iter().find(|(k, _)| k == "start-scores").and_then(|(_, v)| v.clone()).map(|v| {
                let n: Vec<i32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if n.len() != 2 {
                    eprintln!("--start-scores wants A,B (e.g. 850,900)");
                    exit(2);
                }
                [n[0], n[1]]
            });
            let opts = tichu_engine::replay::BuildOpts { eval: if critic.is_some() { Some(&judge) } else { None }, scores };
            let mut replays = Vec::new();
            for path in &args.positional {
                let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
                    eprintln!("{path}: {e}");
                    exit(1)
                });
                let before = replays.len();
                match tichu_engine::replay::build_from_text_with(&text, opts) {
                    Ok(r) => replays.extend(r),
                    Err(e) => {
                        eprintln!("{path}: {e}");
                        exit(1);
                    }
                }
                if replays.len() == before {
                    eprintln!("{path}: no game logs found");
                }
            }
            if args.has("json") {
                println!("{}", serde_json::Value::from(replays));
            } else {
                let out = args.flags.iter().find(|(k, _)| k == "out").and_then(|(_, v)| v.clone()).unwrap_or("replay.html".into());
                let page = if args.has("body-only") { tichu_engine::replay::html_body(&replays) } else { tichu_engine::replay::html(&replays) };
                std::fs::write(&out, page).unwrap_or_else(|e| {
                    eprintln!("{out}: {e}");
                    exit(1)
                });
                eprintln!("wrote {out} ({} game{})", replays.len(), if replays.len() == 1 { "" } else { "s" });
            }
        }
        "play" => {
            let [a, b] = two_bots(&args);
            let (fa, fb) = (factory(&a), factory(&b));
            let mut bots: [Box<dyn Bot>; 4] = [fa(seed), fb(seed + 1), fa(seed + 2), fb(seed + 3)];
            narrate(&mut bots, seed, settings);
        }
        "selfplay" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(out) = flag("out") else {
                eprintln!("selfplay needs --out FILE");
                exit(2);
            };
            let bot = flag("bot").unwrap_or_else(|| "heuristic".into());
            let _ = factory(&bot); // exits on an unknown name
            if let Some(r) = flag("rollout") {
                let _ = factory(&r);
            }
            let cfg = tichu_engine::selfplay::SelfplayConfig {
                bot,
                rounds: args.num("rounds").unwrap_or(10000),
                seed,
                threads: args.num("threads").unwrap_or_else(|| ArenaConfig::default().threads),
                q_samples: args.num("q").unwrap_or(0),
                rollout: flag("rollout").unwrap_or_else(|| "heuristic".into()),
                explore: args.num("explore").unwrap_or(0.0),
                exact_endgame: args.has("exact-endgame"),
                infer: args.num("infer").unwrap_or(0),
                q_max: args.num("q-max").unwrap_or(0),
                anchor: args.num("anchor").unwrap_or(0),
                played_only: args.has("played-only"),
                critic: args.num("critic").unwrap_or(0.0),
                critic_k: args.num("critic-k").unwrap_or(4),
                pass_fill: args.has("pass-fill"),
            };
            let file = std::fs::File::create(&out).unwrap_or_else(|e| {
                eprintln!("{out}: {e}");
                exit(1)
            });
            let start = std::time::Instant::now();
            match tichu_engine::selfplay::run(&cfg, &mut std::io::BufWriter::new(file)) {
                Ok(n) => {
                    println!("wrote {n} records to {out} ({:.1}s)", start.elapsed().as_secs_f64());
                    if let Some(s) = tichu_engine::selfplay::teacher_stats() {
                        println!("{s}");
                    }
                }
                Err(e) => {
                    eprintln!("{out}: {e}");
                    exit(1)
                }
            }
        }
        "dselfplay" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(out) = flag("out") else {
                eprintln!("dselfplay needs --out PREFIX");
                exit(2);
            };
            let cfg = tichu_engine::dnet::selfplay::Config {
                actor: flag("actor").unwrap_or_else(|| "h2".into()),
                rounds: args.num("rounds").unwrap_or(1000),
                threads: args.num("threads").unwrap_or_else(|| ArenaConfig::default().threads),
                seed,
                explore: args.num("explore").unwrap_or(0.0),
                temperature: args.num("temperature").unwrap_or(0.0),
                call_explore: args.num("call-explore").unwrap_or(0.0),
                batch: args.num("batch").unwrap_or(64),
                random_scores: !args.has("zero-scores"),
                h2_partner: args.num("h2-partner").unwrap_or(0.0),
                h2_opponents: args.num("h2-opponents").unwrap_or(0.0),
                pool: flag("pool").map(|p| p.split(',').filter(|x| !x.is_empty()).map(String::from).collect()).unwrap_or_default(),
                pool_prob: args.num("pool-prob").unwrap_or(0.0),
                force_grand: args.num("force-grand").unwrap_or(0.0),
                force_small: args.num("force-small").unwrap_or(0.0),
                rule_pass: args.num("rule-pass").unwrap_or(0.0),
                rule_partner_card: args.num("rule-partner-card").unwrap_or(0.0),
            };
            let start = std::time::Instant::now();
            match tichu_engine::dnet::selfplay::run(&cfg, &out) {
                Ok((r, n)) => {
                    let secs = start.elapsed().as_secs_f64();
                    println!("wrote {n} records from {r} rounds to {out}.rec/.opt ({secs:.1}s, {:.1} rounds/s)", r as f64 / secs)
                }
                Err(e) => {
                    eprintln!("{out}: {e}");
                    exit(1)
                }
            }
        }
        "dnet-init" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(dir) = flag("out") else {
                eprintln!("dnet-init needs --out DIR");
                exit(2);
            };
            let w = args.num("width").unwrap_or(32);
            let b = args.num("blocks").unwrap_or(1);
            std::fs::create_dir_all(&dir).unwrap_or_else(|e| {
                eprintln!("{dir}: {e}");
                exit(1)
            });
            for (k, kind) in ["player", "critic", "sampler"].iter().enumerate() {
                let path = format!("{dir}/{kind}.dnet");
                if let Err(e) = tichu_engine::dnet::nn::write_random(&path, kind, w, b, seed + k as u64) {
                    eprintln!("{e}");
                    exit(1);
                }
            }
            println!("wrote random player/critic/sampler (width {w}, {b} block(s)) to {dir}");
        }
        "passlabel" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(out) = flag("out") else {
                eprintln!("passlabel needs --out FILE");
                exit(2);
            };
            let bot = flag("bot").unwrap_or_else(|| "h2".into());
            let _ = factory(&bot);
            let cfg = tichu_engine::passlabel::PassLabelConfig {
                bot,
                rounds: args.num("rounds").unwrap_or(1000),
                seed,
                threads: args.num("threads").unwrap_or_else(|| ArenaConfig::default().threads),
            };
            let file = std::fs::File::create(&out).unwrap_or_else(|e| {
                eprintln!("{out}: {e}");
                exit(1)
            });
            let start = std::time::Instant::now();
            match tichu_engine::passlabel::run(&cfg, &mut std::io::BufWriter::new(file)) {
                Ok(n) => println!("wrote {n} pass decisions to {out} ({:.1}s)", start.elapsed().as_secs_f64()),
                Err(e) => {
                    eprintln!("{out}: {e}");
                    exit(1)
                }
            }
        }
        "calllabel" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(out) = flag("out") else {
                eprintln!("calllabel needs --out FILE");
                exit(2);
            };
            let bot = flag("bot").unwrap_or_else(|| "h2".into());
            let _ = factory(&bot);
            let cfg = tichu_engine::calllabel::CallLabelConfig {
                bot,
                rounds: args.num("rounds").unwrap_or(1000),
                seed,
                threads: args.num("threads").unwrap_or_else(|| ArenaConfig::default().threads),
                later_small: args.num("later-small").unwrap_or(0.25),
                scores: match flag("scores") {
                    None => vec![],
                    Some(path) => std::fs::read_to_string(&path)
                        .unwrap_or_else(|e| {
                            eprintln!("{path}: {e}");
                            exit(1)
                        })
                        .lines()
                        .filter_map(|l| {
                            let mut it = l.split_whitespace().map(|x| x.parse::<i32>());
                            Some([it.next()?.ok()?, it.next()?.ok()?])
                        })
                        .collect(),
                },
            };
            let file = std::fs::File::create(&out).unwrap_or_else(|e| {
                eprintln!("{out}: {e}");
                exit(1)
            });
            let start = std::time::Instant::now();
            match tichu_engine::calllabel::run(&cfg, &mut std::io::BufWriter::new(file)) {
                Ok((g, s)) => println!("wrote {g} grand + {s} small records to {out} ({:.1}s)", start.elapsed().as_secs_f64()),
                Err(e) => {
                    eprintln!("{out}: {e}");
                    exit(1)
                }
            }
        }
        "live" => {
            let flag = |k: &str| args.flags.iter().find(|(f, _)| f == k).and_then(|(_, v)| v.clone());
            let Some(bot) = flag("bot") else {
                eprintln!("live needs --bot NAME");
                exit(2);
            };
            let _ = factory(&bot); // exits on an unknown name
            let Ok(token) = std::env::var("BOT_TOKEN") else {
                eprintln!("set BOT_TOKEN to the server's bot token (BOT_TOKEN in its server/.env)");
                exit(2);
            };
            let name = flag("name").unwrap_or_else(|| "Tichu AI".into());
            if name.is_empty() || name.chars().count() > 20 {
                eprintln!("--name must be 1 to 20 characters");
                exit(2);
            }
            let cfg = tichu_engine::live::LiveConfig {
                server: flag("server").unwrap_or_else(|| "http://localhost:3000".into()),
                token,
                bot,
                name,
                room: flag("room"),
                delay: std::time::Duration::from_millis(args.num("delay-ms").unwrap_or(800)),
                poll: std::time::Duration::from_secs(args.num("poll-secs").unwrap_or(3)),
                games: args.num("games").unwrap_or(0),
                max_seats: args.num("max-seats").unwrap_or(8),
                seed,
            };
            let reports = tichu_engine::live::run(cfg);
            let bad = reports.iter().filter(|r| r.rejected > 0 || r.divergences > 0).count();
            eprintln!("{} seat-games, {} finished, {bad} with rejected moves or divergences", reports.len(), reports.iter().filter(|r| r.finished).count());
            if bad > 0 {
                exit(1);
            }
        }
        "trace" => {
            let n: usize = args.num("rounds").unwrap_or(100);
            let name = args.flags.iter().find(|(k, _)| k == "bot").and_then(|(_, v)| v.clone());
            let name = name.unwrap_or_else(|| "random".into());
            let f = factory(&name);
            let mut rng = StdRng::seed_from_u64(seed);
            for i in 0..n {
                // Alternate play direction so both are covered.
                let settings = Settings { clockwise: i % 2 == 1, ..Settings::default() };
                let mut state = GameState::new(settings);
                let s = seed.wrapping_mul(1000).wrapping_add(i as u64 * 4);
                let mut bots: [Box<dyn Bot>; 4] = [f(s), f(s + 1), f(s + 2), f(s + 3)];
                let deck = shuffled_deck(&mut rng);
                println!("{}", trace_round(&mut state, &mut bots, deck));
            }
        }
        _ => {
            eprintln!("{USAGE}");
            exit(2);
        }
    }
}

fn two_bots(args: &Args) -> [String; 2] {
    match args.positional.as_slice() {
        [a, b] => [a.clone(), b.clone()],
        _ => {
            eprintln!("{USAGE}");
            exit(2);
        }
    }
}

fn narrate(bots: &mut [Box<dyn Bot>; 4], seed: u64, settings: Settings) {
    let names: Vec<String> = bots.iter().map(|b| b.name()).collect();
    let mut state = GameState::new(settings);
    let mut rng = StdRng::seed_from_u64(seed);
    state.start_round(shuffled_deck(&mut rng));
    let mut obs = |s: &GameState, a: &Action| {
        let who = |seat: &Seat| format!("{} (seat {seat})", names[*seat]);
        let line = match a {
            Action::GrandTichu { seat, call: true } => format!("{} calls GRAND TICHU", who(seat)),
            Action::GrandTichu { .. } => return,
            Action::PassCards { seat, pass } => format!(
                "{} passes {} left, {} partner, {} right",
                who(seat), pass.left, pass.partner, pass.right
            ),
            Action::SmallTichu { seat } => format!("{} calls TICHU", who(seat)),
            Action::Play { seat, cards, .. } => {
                let left: Vec<Card> = s.players[*seat].hand.iter().filter(|c| !cards.contains(c)).copied().collect();
                format!("{} plays {:<22} | left: {}", who(seat), cards_str(cards), cards_str(&left))
            }
            Action::PassTurn { seat } => format!("{} passes", who(seat)),
            Action::Bomb { seat, cards } => format!("{} BOMBS {}", who(seat), cards_str(cards)),
            Action::Wish { seat, rank } => format!("{} wishes for {:?}", who(seat), rank),
            Action::ResolveTrick => {
                let w = s.trick_countdown.unwrap();
                let pts: i32 = s.trick_plays.iter().map(|p| tichu_engine::scoring::total_points(&p.combo.cards)).sum();
                format!("  -> trick to {} ({pts} pts)", who(&w))
            }
            Action::GiveDragon { seat, to } => format!("{} gives the Dragon trick to {}", who(seat), who(to)),
        };
        if let Action::PassCards { seat: 0, .. } = a {
            for (i, p) in s.players.iter().enumerate() {
                println!("seat {i} ({}): {}", names[i], cards_str(&p.hand));
            }
        }
        println!("{line}");
    };
    match play_dealt_round(&mut state, bots, Some(&mut obs)) {
        Ok(r) => println!(
            "\nround over: out order {:?}, card points {:?}, tichu {:?} => team0 {:+}, team1 {:+}",
            r.out_order, r.card_points, r.tichu_bonuses, r.total(0), r.total(1)
        ),
        Err(e) => println!("\nerror: {e}"),
    }
}
