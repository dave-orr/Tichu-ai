//! `e2e[~KINDS][@M]:PATH:BOT` — BOT with some kinds of decision taken by a
//! one-net-for-every-decision model (`train/e2e.py`, exported by
//! `train/e2e_export.py` as a .te2e file).
//!
//! The model scores every option of a decision (Q, in points of round
//! margin) from what the seat can see: `e2e::encode_decision_state`, the
//! seat's history tokens and the option's candidate features, exactly as
//! `tichu e2edata` records them. The bot takes the best-scored option when
//! it beats the inner bot's own choice by more than M points (default 0).
//!
//! KINDS: p plays (the default), b bombs out of turn, g Grand Tichu,
//! s Small Tichu, x the pass, w the wish, d the Dragon gift; `a` = all.
//! `c` = plays by the model's copying head instead (its policy logits,
//! trained with `--policy-weight` to put a teacher's play first): the top
//! option, whatever the inner bot would play.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use serde::Deserialize;

use crate::bot::Bot;
use crate::e2e::{
    cand_action, cand_call, encode_decision_state, encode_dragon, encode_pass_card, encode_wish, pass_from_steps, pass_steps, wish_of, wish_option, Kind,
    CAND_DIM, E_STATE_DIM, PASS_STEPS, WISH_OPTIONS,
};
use crate::features::{Candidates, HistoryWalk, ACTION_DIM, TOKEN_DIM};
use crate::types::*;
use crate::view::PlayerView;

struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    n_in: usize,
}

impl Lin {
    fn n_out(&self) -> usize {
        self.b.len()
    }

    /// out = W x + b.
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.n_in);
        for (o, (row, b)) in out.iter_mut().zip(self.w.chunks_exact(self.n_in).zip(&self.b)) {
            *o = dot(row, x) + b;
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight running sums, so the compiler can vectorise.
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + tail
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32], out: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for k in 0..x.len() {
            out[k] = (x[k] - mean) * inv * self.w[k] + self.b[k];
        }
    }
}

/// One pre-norm transformer encoder layer (ReLU feed-forward).
struct Layer {
    in_proj: Lin,
    out_proj: Lin,
    lin1: Lin,
    lin2: Lin,
    norm1: Norm,
    norm2: Norm,
}

struct Probe {
    state: Vec<u8>,
    tokens: Vec<u8>,
    cands: Vec<u8>,
    v: f32,
    q: Vec<f32>,
}

pub struct E2eNet {
    /// The copying head corrects the inner bot's net's log-probabilities.
    pub residual: bool,
    lp_scale: f32,
    seq: usize,
    heads: usize,
    max_tokens: usize,
    scale: f32,
    tok_in: Option<Lin>,
    pos: Vec<f32>,
    cls: Vec<f32>,
    layers: Vec<Layer>,
    attn_norm: Option<Norm>,
    inp: Lin,
    blocks: Vec<Lin>,
    value1: Lin,
    value2: Lin,
    q1: Lin,
    q2: Lin,
    probes: Vec<Probe>,
}

#[derive(Deserialize)]
struct Tensor {
    name: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Dims {
    state_dim: usize,
    cand_dim: usize,
    token_dim: usize,
}

#[derive(Deserialize)]
struct Arch {
    width: usize,
    depth: usize,
    seq: usize,
    #[serde(default)]
    seq_layers: usize,
    #[serde(default)]
    residual: bool,
}

#[derive(Deserialize)]
struct Header {
    dims: Dims,
    arch: Arch,
    scale: f32,
    max_tokens: usize,
    heads: usize,
    tensors: Vec<Tensor>,
    probes: usize,
}

impl E2eNet {
    pub fn load(path: &str) -> Result<E2eNet, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if data.len() < 12 || &data[0..4] != b"TE2N" {
            return Err(format!("{path}: not a .te2e model"));
        }
        let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if u32_at(4) != 1 {
            return Err(format!("{path}: .te2e version {}, expected 1", u32_at(4)));
        }
        let hlen = u32_at(8);
        let header = data.get(12..12 + hlen).ok_or_else(|| format!("{path}: truncated header"))?;
        let h: Header = serde_json::from_slice(header).map_err(|e| format!("{path}: {e}"))?;
        if (h.dims.state_dim, h.dims.cand_dim, h.dims.token_dim) != (E_STATE_DIM, CAND_DIM, TOKEN_DIM) {
            return Err(format!("{path}: made for other features (state {}, option {}, token {})", h.dims.state_dim, h.dims.cand_dim, h.dims.token_dim));
        }
        let mut at = 12 + hlen;
        let mut tensors: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for t in &h.tensors {
            let n: usize = t.shape.iter().product();
            let bytes = data.get(at..at + 4 * n).ok_or_else(|| format!("{path}: truncated at {}", t.name))?;
            let v = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            tensors.insert(t.name.clone(), (t.shape.clone(), v));
            at += 4 * n;
        }
        let mut take = |name: &str| tensors.remove(name).ok_or_else(|| format!("{path}: no tensor {name}"));
        let mut lin = |name: &str| -> Result<Lin, String> {
            let (shape, w) = take(&format!("{name}.weight")).or_else(|_| take(&format!("{name}_weight")))?;
            let (_, b) = take(&format!("{name}.bias")).or_else(|_| take(&format!("{name}_bias")))?;
            Ok(Lin { w, b, n_in: shape.get(1).copied().unwrap_or(1) })
        };
        let seq = h.arch.seq;
        let (mut tok_in, mut layers, mut attn_norm) = (None, vec![], None);
        if seq > 0 {
            tok_in = Some(lin("tok_in")?);
            for i in 0..h.arch.seq_layers {
                let p = format!("attn.layers.{i}");
                layers.push(Layer {
                    in_proj: lin(&format!("{p}.self_attn.in_proj"))?,
                    out_proj: lin(&format!("{p}.self_attn.out_proj"))?,
                    lin1: lin(&format!("{p}.linear1"))?,
                    lin2: lin(&format!("{p}.linear2"))?,
                    norm1: lin_as_norm(&mut lin, &format!("{p}.norm1"))?,
                    norm2: lin_as_norm(&mut lin, &format!("{p}.norm2"))?,
                });
            }
            attn_norm = Some(lin_as_norm(&mut lin, "attn_norm")?);
        }
        let inp = lin("inp")?;
        let blocks = (0..h.arch.depth - 1).map(|i| lin(&format!("blocks.{i}"))).collect::<Result<Vec<_>, _>>()?;
        let (value1, value2, q1, q2) = (lin("value.0")?, lin("value.2")?, lin("q1")?, lin("q2")?);
        let lp_scale = take("lp_scale").map(|t| t.1[0]).unwrap_or(1.0);
        let (pos, cls) = if seq > 0 { (take("pos.weight")?.1, take("cls")?.1) } else { (vec![], vec![]) };
        if inp.n_in != E_STATE_DIM + seq || inp.n_out() != h.arch.width {
            return Err(format!("{path}: unexpected input layer"));
        }
        let mut probes = vec![];
        for _ in 0..h.probes {
            let err = || format!("{path}: truncated probes");
            let head = data.get(at..at + 8).ok_or_else(err)?;
            let n_tok = u32::from_le_bytes(head[0..4].try_into().unwrap()) as usize;
            let n_opt = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
            at += 8;
            let mut bytes = |n: usize| -> Result<Vec<u8>, String> {
                let b = data.get(at..at + n).ok_or_else(err)?.to_vec();
                at += n;
                Ok(b)
            };
            let state = bytes(E_STATE_DIM)?;
            let tokens = bytes(n_tok * TOKEN_DIM)?;
            let cands = bytes(n_opt * CAND_DIM)?;
            let f: Vec<f32> = bytes(4 * (1 + n_opt))?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            probes.push(Probe { state, tokens, cands, v: f[0], q: f[1..].to_vec() });
        }
        let net = E2eNet { residual: h.arch.residual, lp_scale, seq, heads: h.heads, max_tokens: h.max_tokens, scale: h.scale, tok_in, pos, cls, layers, attn_norm, inp, blocks, value1, value2, q1, q2, probes };
        let err = net.probe_error();
        if err > 0.05 {
            return Err(format!("{path}: this build computes the model's check decisions {err:.3} points off"));
        }
        Ok(net)
    }

    /// Largest difference, in points, between this build's values for the
    /// file's check decisions and the exporter's.
    pub fn probe_error(&self) -> f32 {
        let mut worst = 0f32;
        for p in &self.probes {
            let h = self.trunk(&p.state, &p.tokens);
            worst = worst.max((self.value(&h) - p.v).abs());
            for (c, q) in p.cands.chunks_exact(CAND_DIM).zip(&p.q) {
                worst = worst.max((self.q(&h, c) - q).abs());
            }
        }
        worst
    }

    pub fn n_probes(&self) -> usize {
        self.probes.len()
    }

    pub fn cached(path: &str) -> Result<Arc<E2eNet>, String> {
        static CACHE: OnceLock<Mutex<HashMap<String, Arc<E2eNet>>>> = OnceLock::new();
        let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
        if let Some(n) = cache.get(path) {
            return Ok(n.clone());
        }
        let n = Arc::new(E2eNet::load(path)?);
        cache.insert(path.to_string(), n.clone());
        Ok(n)
    }

    /// The history summary: attention over the tokens (oldest first; only
    /// the first `max_tokens` are read), taken at the summary slot.
    fn encode_tokens(&self, tokens: &[u8]) -> Vec<f32> {
        let d = self.seq;
        let Some(tok_in) = &self.tok_in else { return vec![] };
        let n_tok = (tokens.len() / TOKEN_DIM).min(self.max_tokens);
        let n = n_tok + 1;
        let mut x = vec![0f32; n * d];
        for k in 0..d {
            x[k] = self.cls[k] + self.pos[k];
        }
        let mut t = vec![0f32; TOKEN_DIM];
        for i in 0..n_tok {
            for (a, b) in t.iter_mut().zip(&tokens[i * TOKEN_DIM..(i + 1) * TOKEN_DIM]) {
                *a = *b as f32 / 255.0;
            }
            let row = &mut x[(i + 1) * d..(i + 2) * d];
            tok_in.apply(&t, row);
            // The trainer adds the summary slot's position to every row.
            for k in 0..d {
                row[k] += self.pos[(i + 1) * d + k] + self.pos[k];
            }
        }
        let dh = d / self.heads;
        let inv = 1.0 / (dh as f32).sqrt();
        let mut y = vec![0f32; n * d];
        let mut qkv = vec![0f32; n * 3 * d];
        let mut att = vec![0f32; d];
        let mut out = vec![0f32; d];
        let mut mid = vec![0f32; 0];
        let mut w = vec![0f32; n];
        for (li, l) in self.layers.iter().enumerate() {
            // After the last layer only the summary slot is read.
            let rows = if li + 1 == self.layers.len() { 1 } else { n };
            for i in 0..n {
                l.norm1.apply(&x[i * d..(i + 1) * d], &mut y[i * d..(i + 1) * d]);
                l.in_proj.apply(&y[i * d..(i + 1) * d], &mut qkv[i * 3 * d..(i + 1) * 3 * d]);
            }
            mid.resize(l.lin1.n_out(), 0.0);
            for i in 0..rows {
                for hd in 0..self.heads {
                    let q = &qkv[i * 3 * d + hd * dh..i * 3 * d + (hd + 1) * dh];
                    let mut top = f32::MIN;
                    for j in 0..n {
                        w[j] = dot(q, &qkv[j * 3 * d + d + hd * dh..j * 3 * d + d + (hd + 1) * dh]) * inv;
                        top = top.max(w[j]);
                    }
                    let mut sum = 0.0;
                    for wj in w.iter_mut() {
                        *wj = (*wj - top).exp();
                        sum += *wj;
                    }
                    let a = &mut att[hd * dh..(hd + 1) * dh];
                    a.fill(0.0);
                    for j in 0..n {
                        let p = w[j] / sum;
                        let v = &qkv[j * 3 * d + 2 * d + hd * dh..j * 3 * d + 2 * d + (hd + 1) * dh];
                        for k in 0..dh {
                            a[k] += p * v[k];
                        }
                    }
                }
                l.out_proj.apply(&att, &mut out);
                let xi = &mut x[i * d..(i + 1) * d];
                for k in 0..d {
                    xi[k] += out[k];
                }
                l.norm2.apply(xi, &mut out);
                l.lin1.apply(&out, &mut mid);
                for m in mid.iter_mut() {
                    *m = m.max(0.0);
                }
                l.lin2.apply(&mid, &mut out);
                for k in 0..d {
                    xi[k] += out[k];
                }
            }
        }
        let mut e = vec![0f32; d];
        self.attn_norm.as_ref().unwrap().apply(&x[..d], &mut e);
        e
    }

    /// The body's output for a position: `state` is `E_STATE_DIM` bytes,
    /// `tokens` the seat's history so far.
    pub fn trunk(&self, state: &[u8], tokens: &[u8]) -> Vec<f32> {
        let mut s: Vec<f32> = state.iter().map(|b| *b as f32 / 255.0).collect();
        s.extend(self.encode_tokens(tokens));
        let width = self.inp.n_out();
        let mut h = vec![0f32; width];
        self.inp.apply(&s, &mut h);
        for v in h.iter_mut() {
            *v = v.max(0.0);
        }
        let mut t = vec![0f32; width];
        for l in &self.blocks {
            l.apply(&h, &mut t);
            for k in 0..width {
                h[k] += t[k].max(0.0);
            }
        }
        h
    }

    fn value_raw(&self, h: &[f32]) -> f32 {
        let mut a = vec![0f32; self.value1.n_out()];
        self.value1.apply(h, &mut a);
        for v in a.iter_mut() {
            *v = v.max(0.0);
        }
        let mut o = [0f32; 1];
        self.value2.apply(&a, &mut o);
        o[0]
    }

    /// The position's value, in points of round margin.
    pub fn value(&self, h: &[f32]) -> f32 {
        self.value_raw(h) * self.scale
    }

    /// An option's score, in points: `cand` is its `CAND_DIM` bytes.
    pub fn q(&self, h: &[f32], cand: &[u8]) -> f32 {
        (self.value_raw(h) + self.option(h, cand)[0]) * self.scale
    }

    /// The copying head's logit for an option.
    pub fn policy(&self, h: &[f32], cand: &[u8]) -> f32 {
        self.option(h, cand)[5]
    }

    /// The option head's outputs: advantage, first-out logits, policy logit.
    fn option(&self, h: &[f32], cand: &[u8]) -> Vec<f32> {
        let mut x = Vec::with_capacity(h.len() + CAND_DIM);
        x.extend_from_slice(h);
        x.extend(cand.iter().map(|b| *b as f32 / 255.0));
        let mut a = vec![0f32; self.q1.n_out()];
        self.q1.apply(&x, &mut a);
        for v in a.iter_mut() {
            *v = v.max(0.0);
        }
        let mut o = vec![0f32; self.q2.n_out()];
        self.q2.apply(&a, &mut o);
        o
    }
}

fn lin_as_norm(lin: &mut impl FnMut(&str) -> Result<Lin, String>, name: &str) -> Result<Norm, String> {
    // A norm's weight is a vector: read it through the same lookup.
    let l = lin(name)?;
    Ok(Norm { w: l.w, b: l.b })
}

/// Which kinds of decision the model takes.
#[derive(Clone, Copy, Default)]
pub struct Kinds {
    pub grand: bool,
    pub small: bool,
    pub pass: bool,
    pub play: bool,
    pub bomb: bool,
    pub wish: bool,
    pub dragon: bool,
    /// Plays by the copying head.
    pub copy: bool,
}

impl Kinds {
    pub fn parse(s: &str) -> Option<Kinds> {
        let mut k = Kinds::default();
        for c in s.chars() {
            match c {
                'g' => k.grand = true,
                's' => k.small = true,
                'x' => k.pass = true,
                'p' => k.play = true,
                'b' => k.bomb = true,
                'w' => k.wish = true,
                'd' => k.dragon = true,
                'c' => k.copy = true,
                'a' => k = Kinds { grand: true, small: true, pass: true, play: true, bomb: true, wish: true, dragon: true, copy: k.copy },
                _ => return None,
            }
        }
        Some(k)
    }
}

pub struct E2eBot {
    net: Arc<E2eNet>,
    kinds: Kinds,
    margin: f32,
    inner: Box<dyn Bot>,
    /// The play net inside the inner bot, for a residual copying head.
    anchor: Option<Arc<crate::bots::net::Net>>,
    walk: HistoryWalk,
}

impl E2eBot {
    pub fn by_name(name: &str, seed: u64) -> Option<E2eBot> {
        let rest = name.strip_prefix("e2e")?;
        let (head, rest) = rest.split_once(':')?;
        // A Windows drive letter ("C:\..." or "C:/...") belongs to the path.
        let skip = match rest.as_bytes() {
            [d, b':', b'\\' | b'/', ..] if d.is_ascii_alphabetic() => 2,
            _ => 0,
        };
        let cut = skip + rest[skip..].find(':')?;
        let (path, inner) = (&rest[..cut], &rest[cut + 1..]);
        let (head, margin) = match head.split_once('@') {
            Some((h, m)) => (h, m.parse().ok()?),
            None => (head, 0.0),
        };
        let kinds = match head {
            "" => Kinds { play: true, ..Default::default() },
            h => Kinds::parse(h.strip_prefix('~')?)?,
        };
        let net = E2eNet::cached(path).map_err(|e| eprintln!("{e}")).ok()?;
        let anchor = crate::e2e::anchor_of(inner);
        if kinds.copy && net.residual && anchor.is_none() {
            eprintln!("{path} corrects a play net's choices: the inner bot must end in net:PATH");
            return None;
        }
        Some(E2eBot { net, kinds, margin, inner: crate::bots::by_name(inner, seed)?, anchor, walk: HistoryWalk::default() })
    }

    /// The body's output at this decision.
    fn trunk(&mut self, view: &PlayerView, kind: Kind) -> Vec<f32> {
        self.walk.update(view);
        let mut state = Vec::with_capacity(E_STATE_DIM);
        encode_decision_state(view, &self.walk, kind, &mut state);
        self.net.trunk(&state, self.walk.tokens())
    }

    /// The best-scored of `cands` if it beats option `own` (the inner
    /// bot's) by more than the margin, else `own`.
    fn pick(&self, h: &[f32], cands: &[Vec<u8>], own: usize) -> usize {
        let q: Vec<f32> = cands.iter().map(|c| self.net.q(h, c)).collect();
        let best = (0..q.len()).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap_or(own);
        if q[best] > q[own] + self.margin {
            best
        } else {
            own
        }
    }
}

impl Bot for E2eBot {
    fn name(&self) -> String {
        format!("e2e:{}", self.inner.name())
    }

    fn grand_tichu(&mut self, view: &PlayerView) -> bool {
        let own = self.inner.grand_tichu(view);
        if !self.kinds.grand {
            return own;
        }
        let h = self.trunk(view, Kind::Grand);
        self.pick(&h, &[cand_call(false), cand_call(true)], own as usize) == 1
    }

    fn small_tichu(&mut self, view: &PlayerView) -> bool {
        let own = self.inner.small_tichu(view);
        if !self.kinds.small {
            return own;
        }
        let h = self.trunk(view, Kind::Small);
        self.pick(&h, &[cand_call(false), cand_call(true)], own as usize) == 1
    }

    fn pass_cards(&mut self, view: &PlayerView) -> PassInfo {
        let own = self.inner.pass_cards(view);
        if !self.kinds.pass {
            return own;
        }
        let h = self.trunk(view, Kind::Pass);
        let mut steps = pass_steps(&own);
        for k in 0..PASS_STEPS {
            let pool: Vec<Card> = view.hand.iter().copied().filter(|c| !steps[..k].contains(c)).collect();
            let cands: Vec<Vec<u8>> = pool.iter().map(|c| encode_pass_card(view, k, *c, &steps[..k])).collect();
            // The inner bot's card for this step, unless an earlier step took it.
            let own_k = pool.iter().position(|c| *c == steps[k]).unwrap_or(0);
            let card = pool[self.pick(&h, &cands, own_k)];
            // If a later step was going to pass this card, the two swap.
            if let Some(j) = (k + 1..PASS_STEPS).find(|&j| steps[j] == card) {
                steps[j] = steps[k];
            }
            steps[k] = card;
        }
        pass_from_steps(steps)
    }

    fn play(&mut self, view: &PlayerView, plays: &[Combo], can_pass: bool) -> Option<usize> {
        let own = self.inner.play(view, plays, can_pass);
        if !self.kinds.play && !self.kinds.copy {
            return own;
        }
        let cands = Candidates::new(view, plays, can_pass);
        let Some(own_k) = cands.option_of(own) else { return own };
        if cands.len() < 2 {
            return own;
        }
        let h = self.trunk(view, Kind::Play);
        let feats: Vec<Vec<u8>> = cands.features.chunks_exact(ACTION_DIM).map(cand_action).collect();
        if self.kinds.copy {
            let mut l: Vec<f32> = feats.iter().map(|c| self.net.policy(&h, c)).collect();
            if let (true, Some(anchor)) = (self.net.residual, &self.anchor) {
                // Plus the play net's log-probabilities, floored as in training.
                let base = anchor.option_logits(view, &cands);
                let top = base.iter().copied().fold(f32::MIN, f32::max);
                let lse = top + base.iter().map(|x| (x - top).exp()).sum::<f32>().ln();
                for (x, b) in l.iter_mut().zip(&base) {
                    *x += self.net.lp_scale * (b - lse).max(-8.0);
                }
            }
            let k = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap_or(own_k);
            // The margin is in logits here: how much likelier the head must
            // think its play than the inner bot's.
            return if k == own_k || l[k] <= l[own_k] + self.margin { own } else { cands.options[k] };
        }
        let k = self.pick(&h, &feats, own_k);
        if k == own_k {
            own
        } else {
            cands.options[k]
        }
    }

    fn bomb(&mut self, view: &PlayerView, bombs: &[Combo]) -> Option<usize> {
        let own = self.inner.bomb(view, bombs);
        if !self.kinds.bomb {
            return own;
        }
        let cands = Candidates::new(view, bombs, true);
        let Some(own_k) = cands.option_of(own) else { return own };
        let h = self.trunk(view, Kind::Bomb);
        let feats: Vec<Vec<u8>> = cands.features.chunks_exact(ACTION_DIM).map(cand_action).collect();
        let k = self.pick(&h, &feats, own_k);
        if k == own_k {
            own
        } else {
            cands.options[k]
        }
    }

    fn wish(&mut self, view: &PlayerView) -> Option<Rank> {
        let own = self.inner.wish(view);
        if !self.kinds.wish {
            return own;
        }
        let h = self.trunk(view, Kind::Wish);
        let cands: Vec<Vec<u8>> = (0..WISH_OPTIONS).map(|k| encode_wish(view, k)).collect();
        wish_of(self.pick(&h, &cands, wish_option(own)))
    }

    fn dragon_recipient(&mut self, view: &PlayerView) -> Seat {
        let own = self.inner.dragon_recipient(view);
        if !self.kinds.dragon {
            return own;
        }
        let opps = view.opponents();
        let Some(own_k) = opps.iter().position(|s| *s == own) else { return own };
        let h = self.trunk(view, Kind::Dragon);
        let cands: Vec<Vec<u8>> = opps.iter().map(|s| encode_dragon(view, *s)).collect();
        opps[self.pick(&h, &cands, own_k)]
    }

    fn round_over(&mut self, view: &PlayerView, result: &crate::scoring::RoundResult) {
        self.inner.round_over(view, result);
    }
}
