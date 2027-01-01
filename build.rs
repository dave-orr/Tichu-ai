//! Stamps the binary with the git commit it was built from (`TICHU_BUILD`,
//! e.g. `2ca812c`, or `2ca812c-dirty` with uncommitted changes to tracked
//! files, or `unknown` outside a git checkout). `tichu live` logs it at
//! startup and reports it to the server, so the live site can say which
//! build is playing.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let build = match git(&["rev-parse", "--short=7", "HEAD"]) {
        Some(commit) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty {
                format!("{commit}-dirty")
            } else {
                commit
            }
        }
        None => "unknown".into(),
    };
    println!("cargo:rustc-env=TICHU_BUILD={build}");
    // Build again when the commit moves (a pull, a checkout, a new commit) or
    // files are staged. Edits that are never staged don't rerun this, so a
    // `-dirty` mark can lag behind them; deploys build from a clean pull.
    let mut watch = vec!["HEAD".to_string(), "index".into(), "packed-refs".into()];
    if let Some(head_ref) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watch.push(head_ref);
    }
    for p in watch {
        // Only files that exist: cargo reruns every build for a missing one.
        if let Some(path) = git(&["rev-parse", "--git-path", &p]).filter(|f| std::path::Path::new(f).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
