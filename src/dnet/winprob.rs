//! Game win probability from the scores (`nets/winprob.bin`, built by
//! `train/dnet/winprob.py`), and the "win equity" a critic trained with
//! `--objective winprob` predicts: `EQUITY_SCALE` times the change in the
//! team's chance of winning the game over the round.
//!
//! Table layout: `WINP`, little-endian i32 lo, step, n, then n × n u16
//! (row: my score, column: theirs; P(win) × 65535) for scores
//! lo, lo + step, .., lo + (n − 1) · step, all below the target.

use std::sync::OnceLock;

pub const TARGET: i32 = 1000;
/// Win equity is in thousandths of a game.
pub const EQUITY_SCALE: f32 = 1000.0;

static RAW: &[u8] = include_bytes!("../../nets/winprob.bin");

pub struct Table {
    lo: i32,
    step: i32,
    n: usize,
    w: Vec<u16>,
}

impl Table {
    fn parse(raw: &[u8]) -> Table {
        assert_eq!(&raw[..4], b"WINP", "nets/winprob.bin: not a win-probability table");
        let i = |k: usize| i32::from_le_bytes(raw[4 + 4 * k..8 + 4 * k].try_into().unwrap());
        let (lo, step, n) = (i(0), i(1), i(2) as usize);
        let w: Vec<u16> = raw[16..].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(w.len(), n * n, "nets/winprob.bin: wrong size");
        Table { lo, step, n, w }
    }

    /// P(win) for my team at `me` against `them`. At the target or more the
    /// game is decided (a tie there plays on, and counts as 0.5).
    pub fn p(&self, me: i32, them: i32) -> f32 {
        if me >= TARGET || them >= TARGET {
            return match me.cmp(&them) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Less => 0.0,
                std::cmp::Ordering::Equal => 0.5,
            };
        }
        let idx = |s: i32| (((s - self.lo).div_euclid(self.step)).max(0) as usize).min(self.n - 1);
        self.w[idx(me) * self.n + idx(them)] as f32 / 65535.0
    }

    /// Win equity of a round for my team: scores at its start, and the
    /// two teams' round totals.
    pub fn equity(&self, before: [i32; 2], totals: [i32; 2]) -> f32 {
        EQUITY_SCALE * (self.p(before[0] + totals[0], before[1] + totals[1]) - self.p(before[0], before[1]))
    }
}

pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| Table::parse(RAW))
}

/// What a critic's values are in (its header's `objective`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// The round's point margin.
    Margin,
    /// `EQUITY_SCALE` × the change in P(win the game).
    WinProb,
}

impl Objective {
    pub fn parse(s: Option<&str>) -> Result<Objective, String> {
        match s {
            None | Some("margin") => Ok(Objective::Margin),
            Some("winprob") => Ok(Objective::WinProb),
            Some(o) => Err(format!("unknown objective {o}")),
        }
    }

    /// A finished round's value for `team`, in this objective's units.
    /// `scores` are the game scores after the round.
    pub fn round_value(self, scores: [i32; 2], result: &crate::scoring::RoundResult, team: usize) -> f32 {
        let tot = [result.total(team), result.total(1 - team)];
        match self {
            Objective::Margin => (tot[0] - tot[1]) as f32,
            Objective::WinProb => {
                let before = [scores[team] - tot[0], scores[1 - team] - tot[1]];
                table().equity(before, tot)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sane() {
        let t = table();
        assert!((t.p(0, 0) - 0.5).abs() < 0.01);
        for &(a, b) in &[(0, 300), (500, 900), (-200, 950), (990, 985), (700, 700)] {
            // The two teams are alike: their chances add up to one.
            assert!((t.p(a, b) + t.p(b, a) - 1.0).abs() < 1e-3, "{a}-{b}");
        }
        assert!(t.p(900, 0) > t.p(500, 0) && t.p(500, 0) > t.p(0, 0));
        assert!(t.p(0, 900) < 0.1);
        assert_eq!(t.p(1000, 990), 1.0);
        assert_eq!(t.p(1005, 1005), 0.5);
        // Winning a round that ends the game is worth more than the same
        // round at 0-0.
        assert!(t.equity([950, 950], [100, 0]) > 2.0 * t.equity([0, 0], [100, 0]));
        assert!(t.equity([950, 950], [100, 0]) <= 0.5 * EQUITY_SCALE + 1.0);
        // Opposite for the two teams.
        assert!((t.equity([400, 700], [150, -50]) + t.equity([700, 400], [-50, 150])).abs() < 0.1);
    }
}
