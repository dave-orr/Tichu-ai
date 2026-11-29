//! Load a .te2e model and report how closely this build reproduces the
//! exporter's check decisions: `cargo run --release --example e2e_probe -- m.te2e`.
use tichu_engine::bots::e2enet::E2eNet;

fn main() {
    let path = std::env::args().nth(1).expect("usage: e2e_probe MODEL.te2e");
    match E2eNet::load(&path) {
        Ok(net) => println!("{path}: {} check decisions, largest difference {:.4} points", net.n_probes(), net.probe_error()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
