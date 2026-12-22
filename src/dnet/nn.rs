//! The three nets of `dnet` and their batched forward passes on the CPU.
//!
//! Model file (`.dnet`, written by `train/dnet/models.py`): `b"DNET"`, u32
//! header length, a JSON header (`kind`, sizes, `version`, the tensor list
//! with shapes, and a worked example), then every tensor as little-endian
//! f32 in the listed order. Linear weights are PyTorch's `[out][in]`.
//!
//! Every forward pass takes a batch of rows, so the matrix products run as
//! one `sgemm` per layer however many positions (self-play games, search
//! rollouts, guessed deals) are being evaluated.

use std::collections::HashMap;
use std::io::Read;

use serde::Deserialize;
use serde_json::Value;

use super::feat::*;
use super::winprob::Objective;

pub struct Linear {
    pub inp: usize,
    pub out: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    /// `y[rows × out] = x[rows × inp] · Wᵀ + b`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), rows * self.inp);
        let mut y = Vec::with_capacity(rows * self.out);
        for _ in 0..rows {
            y.extend_from_slice(&self.b);
        }
        if rows == 0 {
            return y;
        }
        unsafe {
            matrixmultiply::sgemm(
                rows,
                self.inp,
                self.out,
                1.0,
                x.as_ptr(),
                self.inp as isize,
                1,
                self.w.as_ptr(),
                1,
                self.inp as isize,
                1.0,
                y.as_mut_ptr(),
                self.out as isize,
                1,
            );
        }
        y
    }
}

pub struct LayerNorm {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let n = self.g.len();
        let mut y = vec![0.0; x.len()];
        for (row, out) in x.chunks(n).zip(y.chunks_mut(n)) {
            let mean = row.iter().sum::<f32>() / n as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
            let inv = 1.0 / (var + 1e-5).sqrt();
            for i in 0..n {
                out[i] = (row[i] - mean) * inv * self.g[i] + self.b[i];
            }
        }
        y
    }
}

fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
}

/// Pre-norm residual block: `x + l2(relu(l1(ln(x))))`.
pub struct Block {
    ln: LayerNorm,
    l1: Linear,
    l2: Linear,
}

impl Block {
    fn forward(&self, x: &mut [f32], rows: usize) {
        let mut h = self.l1.forward(&self.ln.forward(x), rows);
        relu(&mut h);
        let h = self.l2.forward(&h, rows);
        for (a, b) in x.iter_mut().zip(h) {
            *a += b;
        }
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TensorInfo {
    name: String,
    shape: Vec<usize>,
}

struct Store {
    header: Value,
    t: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Store {
    fn read(path: &str) -> Result<Store, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut buf = vec![];
        f.read_to_end(&mut buf).map_err(|e| format!("{path}: {e}"))?;
        if buf.len() < 8 || &buf[0..4] != b"DNET" {
            return Err(format!("{path}: not a .dnet file"));
        }
        let hl = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let header: Value =
            serde_json::from_slice(&buf[8..8 + hl]).map_err(|e| format!("{path}: bad header: {e}"))?;
        let version = header["version"].as_u64().unwrap_or(0) as u32;
        if version != DFEATURE_VERSION {
            return Err(format!("{path}: trained on dnet features v{version}, this build has v{DFEATURE_VERSION}"));
        }
        let infos: Vec<TensorInfo> =
            serde_json::from_value(header["tensors"].clone()).map_err(|e| format!("{path}: tensors: {e}"))?;
        let mut at = 8 + hl;
        let mut t = HashMap::new();
        for info in infos {
            let n: usize = info.shape.iter().product();
            if at + 4 * n > buf.len() {
                return Err(format!("{path}: truncated at {}", info.name));
            }
            let v: Vec<f32> =
                buf[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            at += 4 * n;
            t.insert(info.name, (info.shape, v));
        }
        if at != buf.len() {
            return Err(format!("{path}: {} trailing bytes", buf.len() - at));
        }
        Ok(Store { header, t })
    }

    fn take(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        self.t.remove(name).ok_or(format!("missing tensor {name}"))
    }

    fn linear(&mut self, name: &str) -> Result<Linear, String> {
        let (s, w) = self.take(&format!("{name}.weight"))?;
        let (_, b) = self.take(&format!("{name}.bias"))?;
        Ok(Linear { inp: s[1], out: s[0], w, b })
    }

    fn ln(&mut self, name: &str) -> Result<LayerNorm, String> {
        Ok(LayerNorm { g: self.take(&format!("{name}.weight"))?.1, b: self.take(&format!("{name}.bias"))?.1 })
    }

    fn blocks(&mut self, name: &str) -> Result<Vec<Block>, String> {
        let mut v = vec![];
        while self.t.contains_key(&format!("{name}.{}.l1.weight", v.len())) {
            let p = format!("{name}.{}", v.len());
            v.push(Block { ln: self.ln(&format!("{p}.ln"))?, l1: self.linear(&format!("{p}.l1"))?, l2: self.linear(&format!("{p}.l2"))? });
        }
        Ok(v)
    }

    fn kind(&self) -> &str {
        self.header["kind"].as_str().unwrap_or("")
    }
}

fn check_close(what: &str, got: &[f32], want: &Value) -> Result<(), String> {
    let want: Vec<f32> = serde_json::from_value(want.clone()).map_err(|e| format!("check {what}: {e}"))?;
    if want.len() != got.len() {
        return Err(format!("check {what}: {} values, expected {}", got.len(), want.len()));
    }
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        if (a - b).abs() > 2e-3 * (1.0 + b.abs()) {
            return Err(format!("check {what}[{i}]: Rust {a}, PyTorch {b}"));
        }
    }
    Ok(())
}

/// Flags from a list of set indices (how the worked examples store inputs).
fn flags_from(v: &Value, dim: usize) -> Vec<f32> {
    let mut x = vec![0.0; dim];
    for i in v.as_array().into_iter().flatten() {
        x[i.as_u64().unwrap() as usize] = 1.0;
    }
    x
}

fn trunk_forward(inp: &Linear, blocks: &[Block], ln: &LayerNorm, x: &[f32], rows: usize) -> Vec<f32> {
    let mut h = inp.forward(x, rows);
    for b in blocks {
        b.forward(&mut h, rows);
    }
    ln.forward(&h)
}

// ---------------------------------------------------------------------------
// Player
// ---------------------------------------------------------------------------

/// The player net: a residual trunk over the state, a move scorer run once
/// per legal move, and heads for the call decision, who holds each hidden
/// card, and the round's outcome.
pub struct Player {
    inp: Linear,
    blocks: Vec<Block>,
    ln: LayerNorm,
    mv_s: Linear,
    mv_m: Linear,
    mv_h: Linear,
    mv_o: Linear,
    call: Linear,
    hold: Linear,
    aux: Linear,
    pub width: usize,
}

/// Number of aux outputs: round value, first out (rel seat 4), double win
/// (none, us, them), bomb held by rel seat 1..3.
pub const AUX: usize = 11;

impl Player {
    pub fn load(path: &str) -> Result<Player, String> {
        let mut s = Store::read(path)?;
        if s.kind() != "player" {
            return Err(format!("{path}: a {} model, not a player", s.kind()));
        }
        let p = Player::from_store(&mut s).map_err(|e| format!("{path}: {e}"))?;
        p.verify(&s.header["check"]).map_err(|e| format!("{path}: {e}"))?;
        Ok(p)
    }

    fn from_store(s: &mut Store) -> Result<Player, String> {
        let p = Player {
            inp: s.linear("inp")?,
            blocks: s.blocks("blocks")?,
            ln: s.ln("ln")?,
            mv_s: s.linear("mv_s")?,
            mv_m: s.linear("mv_m")?,
            mv_h: s.linear("mv_h")?,
            mv_o: s.linear("mv_o")?,
            call: s.linear("call")?,
            hold: s.linear("hold")?,
            aux: s.linear("aux")?,
            width: 0,
        };
        let p = Player { width: p.inp.out, ..p };
        if p.inp.inp != STATE_DIM || p.mv_m.inp != MOVE_DIM {
            return Err("input sizes don't match this build".into());
        }
        Ok(p)
    }

    fn check(&self, x: &[f32], moves: &[Vec<f32>]) -> Value {
        let t = self.trunk(x, 1);
        let sc = self.scores(&t, &moves.concat(), &vec![0; moves.len()]);
        serde_json::json!({"scores": sc, "call": self.call(&t), "aux": self.aux(&t), "hold8": self.hold(&t)[..8].to_vec()})
    }

    fn verify(&self, c: &Value) -> Result<(), String> {
        let x = flags_from(&c["state"], STATE_DIM);
        let moves: Vec<Vec<f32>> = c["moves"].as_array().ok_or("check: moves")?.iter().map(|m| flags_from(m, MOVE_DIM)).collect();
        let got = self.check(&x, &moves);
        for k in ["scores", "call", "aux", "hold8"] {
            check_close(k, &serde_json::from_value::<Vec<f32>>(got[k].clone()).unwrap(), &c[k])?;
        }
        Ok(())
    }

    /// Trunk outputs (`rows × width`) for `rows` states of `STATE_DIM` flags.
    pub fn trunk(&self, x: &[f32], rows: usize) -> Vec<f32> {
        trunk_forward(&self.inp, &self.blocks, &self.ln, x, rows)
    }

    /// Move scores: `moves` is `n × MOVE_DIM`, `owner[k]` the trunk row the
    /// k-th move belongs to.
    pub fn scores(&self, trunk: &[f32], moves: &[f32], owner: &[usize]) -> Vec<f32> {
        let rows = trunk.len() / self.width;
        let n = owner.len();
        let s = self.mv_s.forward(trunk, rows);
        let mut h = self.mv_m.forward(moves, n);
        let hd = self.mv_s.out;
        for (k, &o) in owner.iter().enumerate() {
            for j in 0..hd {
                h[k * hd + j] = (h[k * hd + j] + s[o * hd + j]).max(0.0);
            }
        }
        let mut h2 = self.mv_h.forward(&h, n);
        relu(&mut h2);
        self.mv_o.forward(&h2, n)
    }

    /// Predicted gain (points) from calling Tichu / Grand now, per row.
    pub fn call(&self, trunk: &[f32]) -> Vec<f32> {
        self.call.forward(trunk, trunk.len() / self.width)
    }

    /// Logits `rows × 168`: card i held by rel seat s at `s * 56 + i`.
    pub fn hold(&self, trunk: &[f32]) -> Vec<f32> {
        self.hold.forward(trunk, trunk.len() / self.width)
    }

    pub fn aux(&self, trunk: &[f32]) -> Vec<f32> {
        self.aux.forward(trunk, trunk.len() / self.width)
    }
}

// ---------------------------------------------------------------------------
// Critic
// ---------------------------------------------------------------------------

pub const VALUE_BINS: usize = 61;
pub const CRITIC_EXTRA_OUT: usize = 129;

/// Centre of value bin `k`: -600 to +600 in steps of 20 points.
pub fn bin_value(k: usize) -> f32 {
    -600.0 + 20.0 * k as f32
}

fn expected(logits: &[f32]) -> f32 {
    let m = logits.iter().cloned().fold(f32::MIN, f32::max);
    let mut z = 0.0;
    let mut e = 0.0;
    for (k, &l) in logits.iter().enumerate() {
        let p = (l - m).exp();
        z += p;
        e += p * bin_value(k);
    }
    e / z
}

/// The critic: sees one seat's view plus the other three hands, and
/// predicts the round margin for that seat's team as 61 bins (or, with
/// `objective` win equity, the change in its chance of winning the game,
/// in the same bins).
pub struct Critic {
    inp: Linear,
    blocks: Vec<Block>,
    ln: LayerNorm,
    value: Linear,
    extra: Linear,
    width: usize,
    /// What its values are in: round margin, or win equity
    /// (`super::winprob`). From the header's `objective`.
    pub objective: Objective,
}

impl Critic {
    pub fn load(path: &str) -> Result<Critic, String> {
        let mut s = Store::read(path)?;
        if s.kind() != "critic" {
            return Err(format!("{path}: a {} model, not a critic", s.kind()));
        }
        let mut c = Critic::from_store(&mut s).map_err(|e| format!("{path}: {e}"))?;
        c.objective = Objective::parse(s.header["objective"].as_str()).map_err(|e| format!("{path}: {e}"))?;
        let ch = &s.header["check"];
        let got = c.check(&flags_from(&ch["input"], STATE_DIM + CRITIC_EXTRA));
        for k in ["value", "extra8"] {
            check_close(k, &serde_json::from_value::<Vec<f32>>(got[k].clone()).unwrap(), &ch[k])
                .map_err(|e| format!("{path}: {e}"))?;
        }
        Ok(c)
    }

    fn from_store(s: &mut Store) -> Result<Critic, String> {
        let inp = s.linear("inp")?;
        let c = Critic { width: inp.out, inp, blocks: s.blocks("blocks")?, ln: s.ln("ln")?, value: s.linear("value")?, extra: s.linear("extra")?, objective: Objective::Margin };
        if c.inp.inp != STATE_DIM + CRITIC_EXTRA {
            return Err("input size doesn't match this build".into());
        }
        Ok(c)
    }

    fn check(&self, x: &[f32]) -> Value {
        let (v, e) = self.forward(x, 1);
        serde_json::json!({"value": v, "extra8": e[..8].to_vec()})
    }

    /// (value logits `rows × 61`, extra `rows × 129`).
    pub fn forward(&self, x: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>) {
        let t = trunk_forward(&self.inp, &self.blocks, &self.ln, x, rows);
        (self.value.forward(&t, rows), self.extra.forward(&t, rows))
    }

    /// Expected value per row (points of margin, or win equity).
    pub fn values(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (v, _) = self.forward(x, rows);
        v.chunks(VALUE_BINS).map(expected).collect()
    }

    pub fn width(&self) -> usize {
        self.width
    }
}

/// Expected margin if calling (first) and if not, from a critic's extra
/// outputs for one row.
pub fn call_values(extra: &[f32]) -> (f32, f32) {
    (expected(&extra[..VALUE_BINS]), expected(&extra[VALUE_BINS..2 * VALUE_BINS]))
}

// ---------------------------------------------------------------------------
// Deal sampler
// ---------------------------------------------------------------------------

/// The deal sampler: an autoregressive model that places the hidden cards
/// one at a time (who holds card i) and guesses the passes between the
/// other three seats (which rank a passed to b).
pub struct Sampler {
    inp: Linear,
    tok: Linear,
    tokp: Linear,
    blocks: Vec<Block>,
    ln: LayerNorm,
    proj: Linear,
    qemb: Vec<f32>,
    aemb: Vec<f32>,
    sblocks: Vec<Block>,
    sln: LayerNorm,
    out: Linear,
    pub qwidth: usize,
}

impl Sampler {
    pub fn load(path: &str) -> Result<Sampler, String> {
        let mut s = Store::read(path)?;
        if s.kind() != "sampler" {
            return Err(format!("{path}: a {} model, not a sampler", s.kind()));
        }
        let sm = Sampler::from_store(&mut s).map_err(|e| format!("{path}: {e}"))?;
        let ch = &s.header["check"];
        let got = sm.check(ch)?;
        check_close("logits", &got, &ch["logits"]).map_err(|e| format!("{path}: {e}"))?;
        Ok(sm)
    }

    fn check(&self, ch: &Value) -> Result<Vec<f32>, String> {
        let x = flags_from(&ch["state"], STATE_DIM);
        let t = flags_from(&ch["tokens"], SAMPLER_TOKEN_DIM);
        let ctx = self.context(&x, &t);
        let mut acc = vec![0.0; self.qwidth];
        for a in ch["placed"].as_array().ok_or("check: placed")? {
            self.add_answer(&mut acc, a.as_u64().unwrap() as usize);
        }
        let q = ch["question"].as_u64().ok_or("check: question")? as usize;
        Ok(self.step(&ctx, &acc, &[q], 1))
    }

    fn from_store(s: &mut Store) -> Result<Sampler, String> {
        let sm = Sampler {
            inp: s.linear("inp")?,
            tok: s.linear("tok")?,
            tokp: s.linear("tokp")?,
            blocks: s.blocks("blocks")?,
            ln: s.ln("ln")?,
            proj: s.linear("proj")?,
            qemb: s.take("qemb.weight")?.1,
            aemb: s.take("aemb.weight")?.1,
            sblocks: s.blocks("sblocks")?,
            sln: s.ln("sln")?,
            out: s.linear("out")?,
            qwidth: 0,
        };
        let sm = Sampler { qwidth: sm.proj.out, ..sm };
        if sm.inp.inp != STATE_DIM || sm.tok.inp != TOKEN_DIM || sm.out.out != Q_OUT {
            return Err("sizes don't match this build".into());
        }
        Ok(sm)
    }

    /// The per-decision context vector (`qwidth`) from the state flags and
    /// the other seats' tokens (`SAMPLER_TOKEN_DIM` flags).
    pub fn context(&self, state: &[f32], tokens: &[f32]) -> Vec<f32> {
        let mut a = self.inp.forward(state, 1);
        let n = 3 * SAMPLER_TOKENS;
        let mut th = self.tok.forward(tokens, n);
        relu(&mut th);
        let hd = self.tok.out;
        let mut pooled = vec![0.0; 3 * hd];
        for s in 0..3 {
            for k in 0..SAMPLER_TOKENS {
                let row = s * SAMPLER_TOKENS + k;
                // Padding tokens (all zero) still pass through the bias;
                // the trainer does the same, so leave them in.
                for j in 0..hd {
                    pooled[s * hd + j] += th[row * hd + j];
                }
            }
        }
        let b = self.tokp.forward(&pooled, 1);
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
        for bl in &self.blocks {
            bl.forward(&mut a, 1);
        }
        self.proj.forward(&self.ln.forward(&a), 1)
    }

    /// Add answer embedding `a` (see `N_ANSWERS`) to a running sum.
    pub fn add_answer(&self, acc: &mut [f32], a: usize) {
        let w = self.qwidth;
        for (x, y) in acc.iter_mut().zip(&self.aemb[a * w..(a + 1) * w]) {
            *x += y;
        }
    }

    /// Logits (`rows × Q_OUT`) for question `q[r]` of each row, given the
    /// context and each row's sum of placed-answer embeddings (`acc`,
    /// `rows × qwidth`).
    pub fn step(&self, ctx: &[f32], acc: &[f32], q: &[usize], rows: usize) -> Vec<f32> {
        let w = self.qwidth;
        let mut z = acc.to_vec();
        for r in 0..rows {
            let qe = &self.qemb[q[r] * w..(q[r] + 1) * w];
            for j in 0..w {
                z[r * w + j] += ctx[j] + qe[j];
            }
        }
        for bl in &self.sblocks {
            bl.forward(&mut z, rows);
        }
        self.out.forward(&self.sln.forward(&z), rows)
    }
}

/// What kind of model a `.dnet` file holds.
pub fn model_kind(path: &str) -> Result<String, String> {
    Ok(Store::read(path)?.kind().to_string())
}

// ---------------------------------------------------------------------------
// Random models (tests, smoke runs)
// ---------------------------------------------------------------------------

fn tensor_list(kind: &str, w: usize, blocks: usize) -> Result<Vec<(String, Vec<usize>)>, String> {
    let mut v: Vec<(String, Vec<usize>)> = vec![];
    let lin = |v: &mut Vec<(String, Vec<usize>)>, n: &str, o: usize, i: usize| {
        v.push((format!("{n}.weight"), vec![o, i]));
        v.push((format!("{n}.bias"), vec![o]));
    };
    let ln = |v: &mut Vec<(String, Vec<usize>)>, n: &str, d: usize| {
        v.push((format!("{n}.weight"), vec![d]));
        v.push((format!("{n}.bias"), vec![d]));
    };
    let blk = |v: &mut Vec<(String, Vec<usize>)>, n: &str, k: usize, d: usize| {
        for b in 0..k {
            ln(v, &format!("{n}.{b}.ln"), d);
            v.push((format!("{n}.{b}.l1.weight"), vec![d, d]));
            v.push((format!("{n}.{b}.l1.bias"), vec![d]));
            v.push((format!("{n}.{b}.l2.weight"), vec![d, d]));
            v.push((format!("{n}.{b}.l2.bias"), vec![d]));
        }
    };
    match kind {
        "player" => {
            let h = w.min(256);
            lin(&mut v, "inp", w, STATE_DIM);
            blk(&mut v, "blocks", blocks, w);
            ln(&mut v, "ln", w);
            lin(&mut v, "mv_s", h, w);
            lin(&mut v, "mv_m", h, MOVE_DIM);
            lin(&mut v, "mv_h", h, h);
            lin(&mut v, "mv_o", 1, h);
            lin(&mut v, "call", 1, w);
            lin(&mut v, "hold", 168, w);
            lin(&mut v, "aux", AUX, w);
        }
        "critic" => {
            lin(&mut v, "inp", w, STATE_DIM + CRITIC_EXTRA);
            blk(&mut v, "blocks", blocks, w);
            ln(&mut v, "ln", w);
            lin(&mut v, "value", VALUE_BINS, w);
            lin(&mut v, "extra", CRITIC_EXTRA_OUT, w);
        }
        "sampler" => {
            let q = w;
            lin(&mut v, "inp", w, STATE_DIM);
            lin(&mut v, "tok", 16, TOKEN_DIM);
            lin(&mut v, "tokp", w, 48);
            blk(&mut v, "blocks", blocks, w);
            ln(&mut v, "ln", w);
            lin(&mut v, "proj", q, w);
            v.push(("qemb.weight".into(), vec![N_QUESTIONS, q]));
            v.push(("aemb.weight".into(), vec![N_ANSWERS, q]));
            blk(&mut v, "sblocks", 1, q);
            ln(&mut v, "sln", q);
            lin(&mut v, "out", Q_OUT, q);
        }
        k => return Err(format!("unknown model kind {k}")),
    }
    Ok(v)
}

/// Write a small randomly initialised model (`kind`: player, critic or
/// sampler) with a worked example, for tests and pipeline smoke runs.
pub fn write_random(path: &str, kind: &str, width: usize, blocks: usize, seed: u64) -> Result<(), String> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let list = tensor_list(kind, width, blocks)?;
    let mut t = HashMap::new();
    for (name, shape) in &list {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = if name.ends_with(".bias") && !name.contains(".ln") && !name.starts_with("ln") && !name.starts_with("sln") {
            vec![0.0; n]
        } else if shape.len() == 1 {
            // Layer norm: weight 1, bias 0.
            vec![if name.ends_with("weight") { 1.0 } else { 0.0 }; n]
        } else {
            let scale = if name.contains("emb") { 0.02 } else { (1.0 / shape[1] as f32).sqrt() };
            (0..n).map(|_| (rng.gen::<f32>() * 2.0 - 1.0) * scale * 1.7).collect()
        };
        t.insert(name.clone(), (shape.clone(), v));
    }
    let mut store = Store { header: Value::Null, t: t.clone() };
    let flags = |n: usize, rng: &mut rand::rngs::StdRng| -> Vec<usize> { (0..n).filter(|_| rng.gen::<f32>() < 0.06).collect() };
    let check = match kind {
        "player" => {
            let p = Player::from_store(&mut store)?;
            let st = flags(STATE_DIM, &mut rng);
            let moves: Vec<Vec<usize>> = (0..3).map(|_| flags(MOVE_DIM, &mut rng)).collect();
            let x = flags_from(&serde_json::json!(st), STATE_DIM);
            let mv: Vec<Vec<f32>> = moves.iter().map(|m| flags_from(&serde_json::json!(m), MOVE_DIM)).collect();
            let mut c = p.check(&x, &mv);
            c["state"] = serde_json::json!(st);
            c["moves"] = serde_json::json!(moves);
            c
        }
        "critic" => {
            let cr = Critic::from_store(&mut store)?;
            let inp = flags(STATE_DIM + CRITIC_EXTRA, &mut rng);
            let mut c = cr.check(&flags_from(&serde_json::json!(inp), STATE_DIM + CRITIC_EXTRA));
            c["input"] = serde_json::json!(inp);
            c
        }
        _ => {
            let sm = Sampler::from_store(&mut store)?;
            let mut c = serde_json::json!({
                "state": flags(STATE_DIM, &mut rng), "tokens": flags(SAMPLER_TOKEN_DIM, &mut rng),
                "placed": [5, 60, 200], "question": 17,
            });
            c["logits"] = serde_json::json!(sm.check(&c)?);
            c
        }
    };
    let header = serde_json::json!({
        "kind": kind, "version": DFEATURE_VERSION, "width": width, "blocks": blocks,
        "tensors": list.iter().map(|(n, s)| serde_json::json!({"name": n, "shape": s})).collect::<Vec<_>>(),
        "check": check,
    });
    let hb = serde_json::to_vec(&header).unwrap();
    let mut out = b"DNET".to_vec();
    out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    out.extend_from_slice(&hb);
    for (name, _) in &list {
        for x in &t[name].1 {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
}
