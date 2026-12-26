//! Transformer forward pass under a fixed memory budget. Runs on the CPU; on Apple silicon
//! prompts go through the GPU. What differs between model families is described in [`arch`].
//!
//! Always in RAM: attention, norms, routers, output head and the KV cache (about 1 GB for the 30B model).
//! On SSD: the experts (about 95% of the file), read through [`ExpertCache`], and the embedding
//! table, of which a token needs a single row.

use crate::buf::{AlignedBuf, PAGE};
use crate::cache::{ExpertCache, Part};
use crate::gguf::{Gguf, Loaded, TensorInfo};
use crate::pool::{Out, Pool};
use crate::quant::{dequantize_row, dot, dot_rows, mul_add, quantize_row, Kind, Q8K};
use anyhow::{bail, ensure, Context, Result};
use arch::{Arch, Gate, Rope};
use half::slice::HalfFloatSliceExt;
use half::f16;
use std::fs::File;
use std::os::fd::AsRawFd;

mod arch;
#[cfg(target_os = "macos")]
mod gpu;

/// Prompt tokens processed together on the CPU. Each expert is loaded once per batch, so bigger means less I/O.
const BATCH: usize = 1024;
/// Tokenizer, server, thread stacks and allocator slack.
const RUNTIME_RESERVE: usize = 160 << 20;

pub struct Options {
    pub ram_bytes: usize,
    pub ctx: usize,
    /// Conversations kept at the same time, each with its own KV cache.
    pub sessions: usize,
    pub threads: usize,
    pub io_threads: usize,
    pub half_life: f32,
    /// While generating, leave out experts that are not in RAM and weigh less than this.
    pub skip_below: f32,
    /// Process prompts on the GPU where supported.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub gpu: bool,
}

#[derive(Clone, Copy)]
struct Shape {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ctx: usize,
    eps: f32,
    experts: usize,
    experts_used: usize,
    arch: Arch,
}

struct Mat {
    kind: Kind,
    inp: usize,
    out: usize,
    data: Loaded,
}

impl Mat {
    fn row(&self, r: usize) -> &[u8] {
        let n = self.kind.row_bytes(self.inp);
        &self.data.data()[r * n..(r + 1) * n]
    }
}

enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Moe {
        router: Mat,
        router_bias: Option<Vec<f32>>,
        /// Added to the results of gate, up and down: [expert][output]
        bias: Option<[AlignedBuf; 3]>,
    },
}

struct Layer {
    attn_norm: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    /// Over each head, or over all heads together if longer.
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    /// Added to the results of `q`, `k`, `v` and `o`.
    bias: [Option<Vec<f32>>; 4],
    /// For each head, the score of an extra position that says nothing.
    sinks: Option<Vec<f32>>,
    /// Applied to what attention and the feed-forward part add.
    attn_after: Option<Vec<f32>>,
    ffn_after: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

/// Tensor formats and widths of one layer's experts.
#[derive(Clone, Copy)]
struct ExpertFormat {
    gate: Kind,
    up: Kind,
    down: Kind,
    hidden: usize,
    act: Gate,
}

impl ExpertFormat {
    /// How to round the input: see [`quantize_row`].
    fn fine(self) -> bool {
        self.gate.block() <= 32 && self.up.block() <= 32
    }
}

/// A loaded expert and what it has to do.
struct Work<'a> {
    /// Gate, up and down.
    parts: [&'a [u8]; 3],
    /// Added to their results; empty if there is none.
    bias: [&'a [f32]; 3],
    /// (token, slot, weight)
    uses: &'a [(usize, usize, f32)],
}

#[derive(Default, Clone, Copy, Debug, serde::Serialize)]
pub struct MemoryPlan {
    pub limit: usize,
    pub weights: usize,
    /// Most RAM that the KV caches of all sessions take up together.
    pub kv_cache: usize,
    pub scratch: usize,
    pub reserve: usize,
    pub expert_cache: usize,
    pub experts_on_disk: usize,
}

/// Keys and values of one session.
struct Kv {
    /// Half precision: [layer][kv_head][position][head_dim]
    mem: [AlignedBuf; 2],
    /// Bytes that have ever been written.
    used: usize,
}

impl Kv {
    fn new(half: usize) -> Result<Self> {
        Ok(Self { mem: [AlignedBuf::new(half)?, AlignedBuf::new(half)?], used: 0 })
    }
}

/// Consecutive tokens of one session, to be processed along with those of others.
#[derive(Clone, Copy)]
struct Span {
    session: usize,
    pos: usize,
    n: usize,
}

pub struct Model {
    /// Declared first, so that it is dropped before the memory it refers to.
    #[cfg(target_os = "macos")]
    gpu: Option<gpu::Gpu>,
    file: File,
    s: Shape,
    pub vocab: usize,
    embd: TensorInfo,
    layers: Vec<Layer>,
    formats: Vec<ExpertFormat>,
    out_norm: Vec<f32>,
    head: Mat,
    kv: Vec<Kv>,
    kv_limit: usize,
    kv_f32: [Vec<f32>; 2],
    /// For layers that see everything, and for sliding-window layers.
    rope: [Rope; 2],
    moe_out: AlignedBuf,
    cpu_batch: usize,
    /// Experts loaded ahead for the coming layer.
    ahead: Vec<usize>,
    skip_below: f32,
    pub skipped: u64,
    /// RAM that is free even with the expert cache at its largest.
    spare: usize,
    qbuf: Vec<Q8K>,
    pub cache: ExpertCache,
    pool: Pool,
    pub plan: MemoryPlan,
    pub parameters: u64,
}

/// Refuse models that would not run, or not correctly.
pub fn check(g: &Gguf) -> Result<()> {
    let arch = g.str("general.architecture")?;
    ensure!(arch::FAMILIES.contains(&&*arch), "models of the family {arch} are not supported; these are: {}", arch::FAMILIES.join(", "));
    // Nothing may be left out silently: an unknown tensor means that the results would be wrong.
    if let Some(t) = g.tensors.keys().filter(|t| !known_tensor(t)).min() {
        bail!("this {arch} model has a part that is not supported yet: {t}");
    }
    Ok(())
}

/// Whether the loader or the engine uses this tensor.
fn known_tensor(name: &str) -> bool {
    if ["token_embd.weight", "output.weight", "output_norm.weight", "rope_freqs.weight"].contains(&name) {
        return true;
    }
    let part = name.strip_prefix("blk.").and_then(|n| n.split_once('.')).map_or("", |n| n.1);
    let (part, kind) = part.rsplit_once('.').unwrap_or_default();
    const WEIGHTS: [&str; 19] = [
        "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_norm",
        "post_attention_norm", "post_ffw_norm", "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp", "ffn_gate_exps",
        "ffn_up_exps", "ffn_down_exps", "rope_freqs", "attn_sinks",
    ];
    match kind {
        "weight" => WEIGHTS.contains(&part),
        "bias" => [
            "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
        ]
        .contains(&part),
        _ => false,
    }
}

impl Model {
    pub fn load(g: Gguf, opt: &Options) -> Result<Self> {
        let arch = g.str("general.architecture")?;
        let key = |k: &str| format!("{arch}.{k}");
        let dim = g.int(&key("embedding_length"))?;
        let heads = g.int(&key("attention.head_count"))?;
        let n_layers = g.int(&key("block_count"))?;
        ensure!(heads > 0, "bad attention shape");
        let head_dim = g.int(&key("attention.key_length")).unwrap_or(dim / heads);
        let shape = Arch::read(&g, &arch, dim, head_dim)?;
        let moe = g.int(&key("expert_count")).unwrap_or(0) > 0;
        let s = Shape {
            dim,
            heads,
            kv_heads: g.int(&key("attention.head_count_kv")).unwrap_or(heads),
            head_dim,
            ctx: opt.ctx.min(g.int(&key("context_length"))?),
            eps: g.float(&key("attention.layer_norm_rms_epsilon"))?,
            experts: if moe { g.int(&key("expert_count"))? } else { 0 },
            experts_used: if moe { g.int(&key("expert_used_count"))? } else { 0 },
            arch: shape,
        };
        ensure!(s.ctx > 0, "context size must be positive");
        ensure!(s.kv_heads > 0 && heads % s.kv_heads == 0 && s.head_dim % 2 == 0, "bad attention shape");
        ensure!(!moe || (1..=s.experts).contains(&s.experts_used), "bad expert counts");

        let is_expert = |n: &str| n.contains("_exps.weight");
        let embd = g.tensor("token_embd.weight")?.clone();
        ensure!(embd.dims.len() == 2 && embd.dims[0] == dim, "bad embedding shape");
        let vocab = embd.dims[1];
        let head_name = if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };

        // Decide the whole memory layout before loading anything.
        let sum = |f: &dyn Fn(&str) -> bool| -> usize {
            g.tensors.iter().filter(|(n, _)| f(n)).map(|(_, t)| t.bytes).sum()
        };
        let experts_on_disk = sum(&is_expert);
        let weights = sum(&|n| !is_expert(n) && (n != "token_embd.weight" || n == head_name));
        let kv_dim = s.kv_heads * s.head_dim;
        let kv_half = n_layers * s.ctx * kv_dim * 2;
        #[cfg(target_os = "macos")]
        let metal = if opt.gpu { gpu::Metal::for_model(&g, s.head_dim, shape.gate)? } else { None };
        #[cfg(target_os = "macos")]
        let cpu_batch = if metal.is_some() { gpu::MIN_TOKENS } else { BATCH };
        #[cfg(not(target_os = "macos"))]
        let cpu_batch = BATCH;
        let batch = cpu_batch.min(s.ctx);
        #[cfg(target_os = "macos")]
        let reserve = RUNTIME_RESERVE + if metal.is_some() { gpu::RESERVE } else { 0 };
        #[cfg(not(target_os = "macos"))]
        let reserve = RUNTIME_RESERVE;
        let kv_f32 = s.ctx * kv_dim * 4;
        // Activations, attention projections and MoE outputs for one batch.
        // Attention scores: one token chunk against the full context, per thread.
        let scores = opt.threads * 32 * s.ctx * 4;
        let scratch = 2 * kv_f32 + scores + batch * 4 * (8 * dim + 4 * heads * s.head_dim + s.experts_used * dim);
        let fixed = weights + 2 * kv_half + scratch + reserve;
        let gb = |b: usize| b as f64 / 1e9;
        ensure!(
            fixed < opt.ram_bytes,
            "{:.2} GB is not enough: weights {:.2} + KV cache {:.2} + working memory {:.2} GB. \
             Raise --ram-gb or lower --ctx",
            gb(opt.ram_bytes), gb(weights), gb(2 * kv_half), gb(scratch + reserve)
        );
        // The KV cache only takes up RAM as a conversation grows; until then experts use its share.
        let cap = opt.ram_bytes - fixed + 2 * kv_half;
        // One session can always fill its context. More may use up to half of the experts' share.
        let sessions = opt.sessions.clamp(1, batch);
        let kv_limit = (cap / 2).max(2 * kv_half).min(sessions * 2 * kv_half);

        let vec = |name: String, len: usize| -> Result<Vec<f32>> {
            let t = g.tensor(&name)?;
            ensure!(t.kind == Kind::F32 && t.dims == [len], "unexpected format for {name}");
            let l = Loaded::read(&g.file, t.offset, t.bytes)?;
            let mut v = vec![0.0; len];
            dequantize_row(Kind::F32, l.data(), &mut v);
            Ok(v)
        };
        let maybe = |name: String, len: usize| -> Result<Option<Vec<f32>>> {
            if g.tensors.contains_key(&name) { vec(name, len).map(Some) } else { Ok(None) }
        };
        let mat = |name: String, inp: usize, out: usize| -> Result<Mat> {
            let t = g.tensor(&name)?;
            ensure!(t.dims == [inp, out], "{name} has shape {:?}, expected [{inp}, {out}]", t.dims);
            Ok(Mat { kind: t.kind, inp, out, data: Loaded::read(&g.file, t.offset, t.bytes)? })
        };

        let (mut layers, mut formats, mut parts) = (vec![], vec![], vec![]);
        for i in 0..n_layers {
            let n = |t: &str| format!("blk.{i}.{t}.weight");
            let b = |t: &str| format!("blk.{i}.{t}.bias");
            let either = |name: String, short: usize, long: usize| -> Result<Option<Vec<f32>>> {
                let len = g.tensors.get(&name).map_or(0, |t| t.dims[0]);
                if len == long { maybe(name, long) } else { maybe(name, short) }
            };
            let qdim = heads * s.head_dim;
            let ffn = if moe {
                let hidden = g.int(&key("expert_feed_forward_length")).or_else(|_| g.int(&key("feed_forward_length")))?;
                let exp = |t: &str, inp: usize, out: usize| -> Result<&TensorInfo> {
                    let t = g.tensor(&n(t))?;
                    ensure!(t.dims == [inp, out, s.experts], "layer {i}: bad expert shape {:?}", t.dims);
                    Ok(t)
                };
                let ts = [
                    exp("ffn_gate_exps", dim, hidden)?,
                    exp("ffn_up_exps", dim, hidden)?,
                    exp("ffn_down_exps", hidden, dim)?,
                ];
                formats.push(ExpertFormat { gate: ts[0].kind, up: ts[1].kind, down: ts[2].kind, hidden, act: shape.gate });
                for e in 0..s.experts {
                    parts.push(ts.map(|t| {
                        let bytes = t.bytes / s.experts;
                        Part { offset: t.offset + (e * bytes) as u64, bytes }
                    }));
                }
                let bias = |t: &str, len: usize| -> Result<AlignedBuf> {
                    let name = b(t);
                    let t = g.tensor(&name)?;
                    ensure!(t.kind == Kind::F32 && t.dims == [len, s.experts], "unexpected format for {name}");
                    let mut buf = AlignedBuf::new(t.bytes)?;
                    dequantize_row(Kind::F32, Loaded::read(&g.file, t.offset, t.bytes)?.data(), &mut buf.as_f32_mut()[..len * s.experts]);
                    Ok(buf)
                };
                Ffn::Moe {
                    router: mat(n("ffn_gate_inp"), dim, s.experts)?,
                    router_bias: maybe(b("ffn_gate_inp"), s.experts)?,
                    bias: if g.tensors.contains_key(&b("ffn_gate_exps")) {
                        Some([bias("ffn_gate_exps", hidden)?, bias("ffn_up_exps", hidden)?, bias("ffn_down_exps", dim)?])
                    } else {
                        None
                    },
                }
            } else {
                let hidden = g.int(&key("feed_forward_length"))?;
                Ffn::Dense {
                    gate: mat(n("ffn_gate"), dim, hidden)?,
                    up: mat(n("ffn_up"), dim, hidden)?,
                    down: mat(n("ffn_down"), hidden, dim)?,
                }
            };
            layers.push(Layer {
                attn_norm: vec(n("attn_norm"), dim)?,
                q: mat(n("attn_q"), dim, qdim)?,
                k: mat(n("attn_k"), dim, kv_dim)?,
                v: mat(n("attn_v"), dim, kv_dim)?,
                o: mat(n("attn_output"), qdim, dim)?,
                q_norm: either(n("attn_q_norm"), s.head_dim, qdim)?,
                k_norm: either(n("attn_k_norm"), s.head_dim, kv_dim)?,
                bias: [
                    maybe(b("attn_q"), qdim)?,
                    maybe(b("attn_k"), kv_dim)?,
                    maybe(b("attn_v"), kv_dim)?,
                    maybe(b("attn_output"), dim)?,
                ],
                sinks: maybe(n("attn_sinks"), heads)?,
                attn_after: if shape.ffn_norm == "ffn_norm" { maybe(n("post_attention_norm"), dim)? } else { None },
                ffn_after: maybe(n("post_ffw_norm"), dim)?,
                ffn_norm: vec(n(shape.ffn_norm), dim)?,
                ffn,
            });
        }
        let rope = Rope::read(&g, &arch, s.head_dim, maybe("rope_freqs.weight".into(), s.head_dim / 2)?)?;
        let out_norm = vec("output_norm.weight".into(), dim)?;
        let head = mat(head_name.into(), dim, vocab)?;
        let parameters = g.tensors.values().map(|t| t.dims.iter().product::<usize>() as u64).sum();

        let cache = ExpertCache::new(g.file.as_raw_fd(), parts, cap, opt.io_threads, opt.half_life);
        // Even with a full context, one token must be able to hold all of its experts, plus room to swap.
        let least = (cap - 2 * kv_half) / cache.largest().max(1);
        ensure!(
            !moe || least >= 2 * s.experts_used,
            "only {:.2} GB is left for experts. Raise --ram-gb or lower --ctx",
            gb(cap - 2 * kv_half)
        );
        let expert_cache = cache.cap();
        // RAM that would be left if all experts were cached.
        let spare = cap - expert_cache;
        #[allow(unused_mut)]
        let mut model = Self {
            #[cfg(target_os = "macos")]
            gpu: None,
            vocab,
            embd,
            layers,
            formats,
            out_norm,
            head,
            kv: (0..sessions).map(|_| Kv::new(kv_half)).collect::<Result<_>>()?,
            kv_limit,
            kv_f32: [vec![0.0; s.ctx * kv_dim], vec![0.0; s.ctx * kv_dim]],
            rope,
            moe_out: AlignedBuf::new(batch * s.experts_used * dim * 4)?,
            cpu_batch: batch,
            ahead: vec![],
            skip_below: opt.skip_below,
            skipped: 0,
            spare,
            qbuf: vec![],
            cache,
            pool: Pool::new(opt.threads),
            plan: MemoryPlan {
                limit: opt.ram_bytes,
                weights,
                kv_cache: kv_limit,
                scratch,
                reserve,
                expert_cache,
                experts_on_disk,
            },
            parameters,
            file: g.file,
            s,
        };
        #[cfg(target_os = "macos")]
        if let Some(metal) = metal {
            model.gpu = gpu::Gpu::new(metal, &model)?;
        }
        Ok(model)
    }

    pub fn ctx(&self) -> usize {
        self.s.ctx
    }
    pub fn sessions(&self) -> usize {
        self.kv.len()
    }
    /// Most RAM that all sessions together may use, see [`kv_bytes`](Self::kv_bytes).
    pub fn kv_limit(&self) -> usize {
        self.kv_limit
    }
    /// RAM that the KV cache of a session takes up with this many tokens.
    pub fn kv_bytes(&self, tokens: usize) -> usize {
        // One page extra per strip for alignment.
        let strip = (tokens * self.s.head_dim * 2).next_multiple_of(PAGE) + PAGE;
        let full = 2 * self.kv[0].mem[0].len();
        if tokens == 0 { 0 } else { (2 * self.layers.len() * self.s.kv_heads * strip).min(full) }
    }
    /// RAM in use by a session. It only shrinks through [`forget`](Self::forget).
    pub fn kv_used(&self, session: usize) -> usize {
        self.kv[session].used
    }
    /// Give the memory of a session back.
    pub fn forget(&mut self, session: usize) -> Result<()> {
        if self.kv[session].used > 0 {
            let new = Kv::new(self.kv[session].mem[0].len())?;
            #[cfg(target_os = "macos")]
            if let Some(g) = &mut self.gpu {
                g.replace_kv(session, &new)?;
            }
            self.kv[session] = new;
        }
        Ok(())
    }
    /// Copy the first `tokens` positions of one session to another.
    pub fn copy(&mut self, from: usize, to: usize, tokens: usize) {
        let Shape { kv_heads, head_dim: hd, ctx, .. } = self.s;
        assert!(from != to && tokens <= ctx);
        self.kv[to].used = self.kv[to].used.max(self.kv_bytes(tokens));
        for half in 0..2 {
            let [a, b] = self.kv.get_disjoint_mut([from, to]).expect("two sessions");
            let (a, b) = (&*halves(&mut a.mem[half]), Out::new(halves(&mut b.mem[half])));
            self.pool.run(self.layers.len() * kv_heads, |strip| {
                let at = strip * ctx * hd;
                unsafe { b.range(at, tokens * hd) }.copy_from_slice(&a[at..][..tokens * hd]);
            });
        }
    }
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }
    /// Most tokens that [`forward`](Self::forward) accepts at once.
    pub fn max_batch(&self) -> usize {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return g.max_batch;
        }
        self.cpu_batch
    }
    /// Prompt tokens to process at once, given how much RAM other sessions take up.
    pub fn good_batch(&self) -> usize {
        #[cfg(target_os = "macos")]
        if let Some(g) = &self.gpu {
            return self.gpu_batch(g);
        }
        self.cpu_batch
    }
    pub fn uses_gpu(&self) -> bool {
        #[cfg(target_os = "macos")]
        return self.gpu.is_some();
        #[cfg(not(target_os = "macos"))]
        false
    }

    /// Run `tokens` of a session's prompt at position `pos` (at most [`max_batch`](Self::max_batch)).
    /// Returns logits of the last one if asked.
    pub fn forward(&mut self, session: usize, tokens: &[u32], pos: usize, want_logits: bool) -> Result<Vec<f32>> {
        let (n, d) = (tokens.len(), self.s.dim);
        ensure!(n > 0 && n <= self.max_batch(), "bad token batch");
        let x = self.run(tokens, &[Span { session, pos, n }], false)?;
        if !want_logits {
            return Ok(vec![]);
        }
        let last = normed(&mut self.pool, &x[(n - 1) * d..], &self.out_norm, self.s.eps);
        Ok(self.logits(&last))
    }

    /// Write: run one token `(session, token, position)` for each of several sessions together, so that an
    /// expert they share is loaded once. Returns their logits one after another.
    pub fn forward_each(&mut self, rows: &[(usize, u32, usize)]) -> Result<Vec<f32>> {
        ensure!(!rows.is_empty() && rows.len() <= self.kv.len(), "bad token batch");
        let tokens: Vec<u32> = rows.iter().map(|r| r.1).collect();
        let spans: Vec<Span> = rows.iter().map(|&(session, _, pos)| Span { session, pos, n: 1 }).collect();
        let x = self.run(&tokens, &spans, true)?;
        let h = normed(&mut self.pool, &x, &self.out_norm, self.s.eps);
        Ok(self.logits(&h))
    }

    fn logits(&mut self, h: &[f32]) -> Vec<f32> {
        let mut y = matmul(&mut self.pool, &mut self.qbuf, &self.head, h);
        scale(&mut y, self.s.arch.logit_scale);
        y
    }

    /// The state after the last layer, one row per token.
    fn run(&mut self, tokens: &[u32], spans: &[Span], writing: bool) -> Result<Vec<f32>> {
        for s in spans {
            ensure!(s.pos + s.n <= self.s.ctx, "tokens do not fit the context");
            self.kv[s.session].used = self.kv[s.session].used.max(self.kv_bytes(s.pos + s.n));
        }
        let mut x = self.embed(tokens)?;
        self.borrow(0)?;
        self.cache.tick(tokens.len());
        self.run_layers(&mut x, spans, writing)?;
        Ok(x)
    }

    /// Shrink the expert cache to make room for the KV cache and `extra` bytes.
    fn borrow(&mut self, extra: usize) -> Result<()> {
        let kv: usize = self.kv.iter().map(|k| k.used).sum();
        self.cache.lend((kv + extra).saturating_sub(self.spare))
    }

    /// Updates `x` (one row per token) and the KV cache.
    fn run_layers(&mut self, x: &mut [f32], spans: &[Span], writing: bool) -> Result<()> {
        let n = x.len() / self.s.dim;
        #[cfg(target_os = "macos")]
        if let ([span], true) = (spans, n >= gpu::MIN_TOKENS) {
            if let Some(g) = self.gpu.take() {
                let r = self.layers_on_gpu(&g, x, *span);
                self.gpu = Some(g);
                return r;
            }
        }
        let d = self.s.dim;
        for l in 0..self.layers.len() {
            let h = normed(&mut self.pool, x, &self.layers[l].attn_norm, self.s.eps);
            let mut a = self.attention(l, &h, spans);
            finish_part(&mut self.pool, self.s, &self.layers[l].attn_after, &mut a);
            add(&mut self.pool, x, &a, d);
            let h = normed(&mut self.pool, x, &self.layers[l].ffn_norm, self.s.eps);
            match &self.layers[l].ffn {
                Ffn::Dense { gate, up, down } => {
                    let mut g = matmul(&mut self.pool, &mut self.qbuf, gate, &h);
                    let u = matmul(&mut self.pool, &mut self.qbuf, up, &h);
                    let w = gate.out;
                    let o = Out::new(&mut g);
                    self.pool.run(n, |i| glu(unsafe { o.range(i * w, w) }, &u[i * w..(i + 1) * w], self.s.arch.gate));
                    let mut f = matmul(&mut self.pool, &mut self.qbuf, down, &g);
                    finish_part(&mut self.pool, self.s, &self.layers[l].ffn_after, &mut f);
                    add(&mut self.pool, x, &f, d);
                }
                Ffn::Moe { .. } => {
                    let r = self.moe(l, &h, x, writing);
                    if r.is_err() {
                        self.cache.settle();
                        self.ahead.clear();
                    }
                    r.with_context(|| format!("layer {l}"))?
                }
            }
        }
        Ok(())
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let d = self.s.dim;
        let mut x = vec![0.0; tokens.len() * d];
        let rb = self.embd.kind.row_bytes(d);
        for (&t, x) in tokens.iter().zip(x.chunks_exact_mut(d)) {
            ensure!((t as usize) < self.vocab, "token id {t} out of range");
            let row = Loaded::read(&self.file, self.embd.offset + t as u64 * rb as u64, rb)?;
            dequantize_row(self.embd.kind, row.data(), x);
            scale(x, self.s.arch.embed_scale);
        }
        Ok(x)
    }

    fn attention(&mut self, l: usize, h: &[f32], spans: &[Span]) -> Vec<f32> {
        let Shape { heads, kv_heads, head_dim: hd, .. } = self.s;
        let layer = &self.layers[l];
        let pool = &mut self.pool;
        let mut q = matmul(pool, &mut self.qbuf, &layer.q, h);
        let mut k = matmul(pool, &mut self.qbuf, &layer.k, h);
        let mut v = matmul(pool, &mut self.qbuf, &layer.v, h);
        let window = self.s.arch.window(l);
        let rope = &self.rope[(window != usize::MAX) as usize];
        add_bias(pool, &mut v, &layer.bias[2]);
        let mut out = vec![0.0; q.len()];
        let (mut q, mut k, mut v, mut o) = (&mut q[..], &mut k[..], &v[..], &mut out[..]);
        for span in spans {
            let (qn, kn) = (span.n * heads * hd, span.n * kv_heads * hd);
            let (q1, k1, v1, o1);
            (q1, q) = q.split_at_mut(qn);
            (k1, k) = k.split_at_mut(kn);
            (v1, v) = v.split_at(kn);
            (o1, o) = o.split_at_mut(qn);
            position(pool, self.s, layer, rope, q1, k1, span.pos);
            let kv = &mut self.kv[span.session].mem;
            store_kv(pool, self.s, l, kv, k1, v1, span.pos);
            attend(pool, self.s, l, kv, &mut self.kv_f32, &layer.sinks, q1, o1, *span);
        }
        let mut y = matmul(pool, &mut self.qbuf, &layer.o, &out);
        add_bias(pool, &mut y, &layer.bias[3]);
        y
    }

    /// Experts that layer `l` will probably use for the tokens in `x`, judged by the state before the previous layer's
    /// experts have run. The top 8 guesses contain about 87% of the 8 that the router then picks.
    fn predict(&mut self, l: usize, x: &[f32]) -> Vec<usize> {
        let Shape { experts, experts_used: used, eps, .. } = self.s;
        let n = x.len() / self.s.dim;
        // Loading ahead must not crowd out what is cached.
        if l == self.layers.len() || self.cache.window() < 4 * used * n {
            return vec![];
        }
        let Ffn::Moe { router, router_bias, .. } = &self.layers[l].ffn else { unreachable!() };
        let h = normed(&mut self.pool, x, &self.layers[l].ffn_norm, eps);
        let mut logits = matmul(&mut self.pool, &mut self.qbuf, router, &h);
        add_bias(&mut self.pool, &mut logits, router_bias);
        let mut ahead = vec![];
        for row in logits.chunks_exact(experts) {
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]));
            let mut w: Vec<f32> = order[..used].iter().map(|&e| row[e]).collect();
            softmax(&mut w);
            // Lower ranks are often wrong, and a wrong guess costs SSD time.
            for (e, w) in order[..(used * 5).div_ceil(8)].iter().zip(w) {
                if w >= self.skip_below && !ahead.contains(&(l * experts + e)) {
                    ahead.push(l * experts + e);
                }
            }
        }
        ahead
    }

    /// Drop experts that would have to be read from the SSD although they matter little for this token.
    /// What is cached depends on earlier requests, so answers can differ between runs.
    fn skip_light(&mut self, l: usize, uses: &mut [Vec<(usize, usize, f32)>]) {
        let Shape { dim: d, experts, experts_used: used, .. } = self.s;
        let limit = self.skip_below * self.s.arch.residual_scale;
        let mut top = vec![0.0f32; self.kv.len()];
        uses.iter().flatten().for_each(|&(t, _, w)| top[t] = top[t].max(w));
        for (e, u) in uses.iter_mut().enumerate() {
            let light = |&(t, _, w): &(usize, usize, f32)| w < limit && w < top[t];
            if !u.is_empty() && u.iter().all(light) && !self.cache.has(l * experts + e) {
                for (t, slot, _) in u.drain(..) {
                    self.moe_out.as_f32_mut()[(t * used + slot) * d..][..d].fill(0.0);
                }
                self.skipped += 1;
            }
        }
    }

    fn moe(&mut self, l: usize, h: &[f32], x: &mut [f32], writing: bool) -> Result<()> {
        let Shape { dim: d, experts, experts_used: used, .. } = self.s;
        let n = h.len() / d;
        let Ffn::Moe { router, router_bias, .. } = &self.layers[l].ffn else { unreachable!() };
        let mut logits = matmul(&mut self.pool, &mut self.qbuf, router, h);
        add_bias(&mut self.pool, &mut logits, router_bias);

        let mut uses = route(&logits, experts, used, self.s.arch);
        if writing && self.skip_below > 0.0 {
            self.skip_light(l, &mut uses);
        }
        let wanted: Vec<(usize, usize)> =
            (0..experts).filter(|&e| !uses[e].is_empty()).map(|e| (l * experts + e, uses[e].len())).collect();

        let next = if writing || n == 1 { self.predict(l + 1, x) } else { vec![] };
        quantize_rows(&mut self.pool, &mut self.qbuf, h, d, self.formats[l].fine());
        let (fmt, qh) = (self.formats[l], &self.qbuf[..]);
        let Ffn::Moe { bias, .. } = &self.layers[l].ffn else { unreachable!() };
        let results = Out::new(&mut self.moe_out.as_f32_mut()[..n * used * d]);
        // Pinning at most half the cache leaves the hotter half in place during big batches.
        let window = (self.cache.window() / 2).max(used);
        for (i, group) in wanted.chunks(window).enumerate() {
            self.cache.request(group)?;
            if i == 0 {
                self.cache.prefetch(&next)?;
            }
            let mut todo: Vec<usize> = group.iter().map(|g| g.0).collect();
            while !todo.is_empty() {
                let (ready, rest): (Vec<usize>, _) = todo.iter().partition(|&&id| self.cache.is_ready(id));
                todo = rest;
                if ready.is_empty() {
                    self.cache.wait(1)?;
                    continue;
                }
                let experts: Vec<_> = ready
                    .iter()
                    .map(|&id| {
                        let e = id % experts;
                        Work { parts: [0, 1, 2].map(|k| self.cache.part(id, k)), bias: expert_bias(bias, fmt, d, e), uses: &uses[e] }
                    })
                    .collect();
                if writing || n == 1 {
                    run_for_few_tokens(&mut self.pool, fmt, &experts, h, qh, d, &results, used);
                    continue;
                }
                let tasks: Vec<_> = experts.iter().flat_map(|w| w.uses.chunks(16).map(move |uses| Work { uses, ..*w })).collect();
                self.pool.run(tasks.len(), |i| {
                    run_expert(fmt, &tasks[i], h, qh, d, &results, used);
                });
            }
            self.cache.release(group.iter().map(|g| g.0));
        }
        // What was loaded ahead for this layer is now either used or not needed.
        self.cache.release(std::mem::replace(&mut self.ahead, next).into_iter());
        let (moe_out, xo) = (self.moe_out.as_f32(), Out::new(x));
        self.pool.run(n, |t| {
            let x = unsafe { xo.range(t * d, d) };
            for r in moe_out[t * used * d..(t + 1) * used * d].chunks_exact(d) {
                x.iter_mut().zip(r).for_each(|(x, r)| *x += r);
            }
        });
        Ok(())
    }
}

/// For every expert, the (token, slot, weight) of each token routed to it.
fn route(logits: &[f32], experts: usize, used: usize, arch: Arch) -> Vec<Vec<(usize, usize, f32)>> {
    let mut uses = vec![vec![]; experts];
    let mut order: Vec<usize> = Vec::with_capacity(experts);
    for (t, row) in logits.chunks_exact(experts).enumerate() {
        order.clear();
        order.extend(0..experts);
        order.select_nth_unstable_by(used - 1, |&a, &b| row[b].total_cmp(&row[a]));
        // Renormalizing over the chosen experts equals a softmax over just them.
        let mut w: Vec<f32> = order.iter().take(if arch.renormalize { used } else { experts }).map(|&e| row[e]).collect();
        softmax(&mut w);
        scale(&mut w, arch.residual_scale);
        for (k, (&e, w)) in order[..used].iter().zip(w).enumerate() {
            uses[e].push((t, k, w));
        }
    }
    uses
}

/// Normalize queries and keys, then apply rotary position embeddings.
fn position(pool: &mut Pool, s: Shape, layer: &Layer, rope: &Rope, q: &mut [f32], k: &mut [f32], pos: usize) {
    let hd = s.head_dim;
    let n = q.len() / (s.heads * hd);
    add_bias(pool, q, &layer.bias[0]);
    add_bias(pool, k, &layer.bias[1]);
    let (qo, ko) = (Out::new(q), Out::new(k));
    pool.run(n, |i| {
        let (sin, cos): (Vec<f32>, Vec<f32>) = rope.freq.iter().map(|f| ((pos + i) as f32 * f).sin_cos()).unzip();
        let factor = [rope.scale * s.arch.query_scale, rope.scale];
        for ((o, heads, norm), factor) in [(&qo, s.heads, &layer.q_norm), (&ko, s.kv_heads, &layer.k_norm)].into_iter().zip(factor) {
            let all = unsafe { o.range(i * heads * hd, heads * hd) };
            if let Some(norm) = norm {
                all.chunks_exact_mut(norm.len()).for_each(|r| rms_norm(r, norm, s.eps));
            }
            for r in all.chunks_exact_mut(hd) {
                if s.arch.pairs { rotate_pairs(r, &sin, &cos) } else { rotate(r, &sin, &cos) }
            }
            scale(all, factor);
        }
    });
}

/// Attention of one session's new tokens to its whole history in `kv`. `wide` is working memory.
#[allow(clippy::too_many_arguments)]
fn attend(
    pool: &mut Pool,
    s: Shape,
    l: usize,
    kv: &mut [AlignedBuf; 2],
    wide: &mut [Vec<f32>; 2],
    sinks: &Option<Vec<f32>>,
    q: &[f32],
    out: &mut [f32],
    Span { pos, n, .. }: Span,
) {
    let Shape { heads, kv_heads, head_dim: hd, ctx, .. } = s;
    // Expand this layer's history once for all heads.
    let end = pos + n;
    let base = l * kv_heads * ctx * hd;
    let [ks, vs] = kv;
    let (ks, vs) = (halves(ks), halves(vs));
    let [kf, vf] = wide;
    let (kfo, vfo) = (Out::new(&mut *kf), Out::new(&mut *vf));
    const SPAN: usize = 256;
    let spans = end.div_ceil(SPAN);
    pool.run(kv_heads * spans, |t| {
        let (j, from) = (t / spans, t % spans * SPAN);
        let at = (j * ctx + from) * hd;
        let len = (from + SPAN).min(end) * hd - from * hd;
        for (store, wide) in [(&*ks, &kfo), (&*vs, &vfo)] {
            store[base + at..][..len].convert_to_f32_slice(unsafe { wide.range(at, len) });
        }
    });
    let (kf, vf) = (&*kf, &*vf);

    let o = Out::new(out);
    let share = heads / kv_heads;
    let window = s.arch.window(l);
    let scale = 1.0 / (hd as f32).sqrt();
    // Work in tiles of tokens x positions, so that keys and values are read from the L1 cache
    // instead of streaming the whole history from main memory for every token.
    const TOKENS: usize = 32;
    const TILE: usize = 32;
    let chunks = n.div_ceil(TOKENS);
    pool.run(chunks * heads, |t| {
        let (first, j) = (t / heads * TOKENS, t % heads);
        let m = TOKENS.min(n - first);
        let at = j / share * ctx * hd;
        let (keys, values) = (&kf[at..at + end * hd], &vf[at..at + end * hd]);
        // Token `i` of this chunk sees positions unseen(i)..seen(i).
        let seen = |i: usize| pos + first + i + 1;
        let unseen = |i: usize| seen(i).saturating_sub(window);
        let mut w = vec![0.0; m * end];
        for from in (unseen(0) / TILE * TILE..end).step_by(TILE) {
            for i in 0..m {
                let q = &q[((first + i) * heads + j) * hd..][..hd];
                for p in from.max(unseen(i))..(from + TILE).min(seen(i)) {
                    w[i * end + p] = dot(q, &keys[p * hd..][..hd]) * scale;
                }
            }
        }
        let sink = sinks.as_ref().map(|s| s[j]);
        (0..m).for_each(|i| softmax_with(&mut w[i * end..][unseen(i)..seen(i)], sink));
        for from in (unseen(0) / TILE * TILE..end).step_by(TILE) {
            for i in 0..m {
                let (from, to) = (from.max(unseen(i)), (from + TILE).min(seen(i)));
                if from < to {
                    let out = unsafe { o.range(((first + i) * heads + j) * hd, hd) };
                    weighted_sum(out, &w[i * end + from..i * end + to], &values[from * hd..to * hd]);
                }
            }
        }
    });
}

fn halves(b: &mut AlignedBuf) -> &mut [f16] {
    let s = b.as_u16_mut();
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut f16, s.len()) }
}

/// Append new keys and values of layer `l` to the half-precision store.
fn store_kv(pool: &mut Pool, s: Shape, l: usize, kv: &mut [AlignedBuf; 2], k: &[f32], v: &[f32], pos: usize) {
    let (heads, hd) = (s.kv_heads, s.head_dim);
    let base = l * heads * s.ctx * hd;
    let [ks, vs] = kv;
    let (ks, vs) = (Out::new(halves(ks)), Out::new(halves(vs)));
    pool.run(k.len() / (heads * hd), |i| {
        for (store, new) in [(&ks, k), (&vs, v)] {
            for j in 0..heads {
                let to = unsafe { store.range(base + (j * s.ctx + pos + i) * hd, hd) };
                to.convert_from_f32_slice(&new[(i * heads + j) * hd..][..hd]);
            }
        }
    });
}

/// One expert (SwiGLU MLP) applied to a few tokens; weighted results go to `out[token][slot]`.
#[allow(clippy::too_many_arguments)]
fn run_expert(
    f: ExpertFormat,
    &Work { parts: [gate, up, down], bias, uses }: &Work,
    h: &[f32],
    qh: &[Q8K],
    d: usize,
    out: &Out<f32>,
    used: usize,
) {
    let (m, w, qb) = (uses.len(), f.hidden, d.div_ceil(256));
    let project = |kind: Kind, data: &[u8], bias: &[f32]| {
        let mut y = vec![0.0; m * w];
        let mut col = vec![0.0; m];
        for (r, row) in data.chunks_exact(kind.row_bytes(d)).enumerate() {
            let x = |i: usize| &h[uses[i].0 * d..][..d];
            let q = |i: usize| &qh[uses[i].0 * qb..][..qb];
            dot_rows(kind, row, x, q, &mut col);
            let b = bias.get(r).unwrap_or(&0.0);
            col.iter().enumerate().for_each(|(i, v)| y[i * w + r] = *v + b);
        }
        y
    };
    let mut a = project(f.gate, gate, bias[0]);
    let u = project(f.up, up, bias[1]);
    glu(&mut a, &u, f.act);
    let ab = w.div_ceil(256);
    let mut qa = vec![Q8K::ZERO; m * ab];
    a.chunks_exact(w).zip(qa.chunks_exact_mut(ab)).for_each(|(a, q)| quantize_row(a, q, f.down.block() <= 32));
    let mut col = vec![0.0; m];
    for (r, row) in down.chunks_exact(f.down.row_bytes(w)).enumerate() {
        let q = |i: usize| &qa[i * ab..][..ab];
        dot_rows(f.down, row, |i| &a[i * w..][..w], q, &mut col);
        let b = bias[2].get(r).unwrap_or(&0.0);
        for (v, &(t, k, weight)) in col.iter().zip(uses) {
            // Each (token, slot) pair belongs to exactly one task.
            unsafe { out.range((t * used + k) * d + r, 1)[0] = weight * (v + b) };
        }
    }
}

/// Several experts applied to one or a few tokens, each split by rows so that all cores have work even
/// when only one expert is ready.
fn run_for_few_tokens(
    pool: &mut Pool,
    f: ExpertFormat,
    experts: &[Work],
    h: &[f32],
    qh: &[Q8K],
    d: usize,
    out: &Out<f32>,
    used: usize,
) {
    let (w, qb) = (f.hidden, d.div_ceil(256));
    // Tokens rarely share an expert, so each use is computed on its own.
    let work: Vec<_> = experts.iter().flat_map(|w| w.uses.iter().map(move |u| (w.parts, w.bias, *u))).collect();
    // One matrix row times a token's activations.
    let row = |kind: Kind, data: &[u8], r: usize, x: &[f32], q: &[Q8K]| {
        let n = kind.row_bytes(x.len());
        let mut y = [0.0];
        dot_rows(kind, &data[r * n..(r + 1) * n], |_| x, |_| q, &mut y);
        y[0]
    };
    const WIDE: usize = 64;
    let mut act = vec![0.0; work.len() * w];
    let a = Out::new(&mut act);
    let parts = w.div_ceil(WIDE);
    pool.run(work.len() * parts, |t| {
        let ([gate, up, _], bias, (token, ..)) = work[t / parts];
        let h = &h[token * d..][..d];
        let qh = &qh[token * qb..][..qb];
        let from = t % parts * WIDE;
        let a = unsafe { a.range(t / parts * w + from, WIDE.min(w - from)) };
        let mut u = [0.0; WIDE];
        for i in 0..a.len() {
            a[i] = row(f.gate, gate, from + i, h, qh) + bias[0].get(from + i).unwrap_or(&0.0);
            u[i] = row(f.up, up, from + i, h, qh) + bias[1].get(from + i).unwrap_or(&0.0);
        }
        glu(a, &u, f.act);
    });
    let blocks = w.div_ceil(256);
    let mut qa = vec![Q8K::ZERO; work.len() * blocks];
    act.chunks_exact(w).zip(qa.chunks_exact_mut(blocks)).for_each(|(a, q)| quantize_row(a, q, f.down.block() <= 32));
    const ROWS: usize = 128;
    let parts = d.div_ceil(ROWS);
    pool.run(work.len() * parts, |t| {
        let (e, from) = (t / parts, t % parts * ROWS);
        let ([_, _, down], bias, (token, slot, weight)) = work[e];
        let y = unsafe { out.range((token * used + slot) * d + from, ROWS.min(d - from)) };
        for (i, y) in y.iter_mut().enumerate() {
            let v = row(f.down, down, from + i, &act[e * w..][..w], &qa[e * blocks..][..blocks]);
            *y = weight * (v + bias[2].get(from + i).unwrap_or(&0.0));
        }
    });
}

/// The biases of expert `e` for gate, up and down.
fn expert_bias(bias: &Option<[AlignedBuf; 3]>, f: ExpertFormat, d: usize, e: usize) -> [&[f32]; 3] {
    let Some(b) = bias else { return [&[]; 3] };
    [(&b[0], f.hidden), (&b[1], f.hidden), (&b[2], d)].map(|(b, n)| &b.as_f32()[e * n..][..n])
}

/// Quantize activation rows of width `w` into `buf`.
fn quantize_rows(pool: &mut Pool, buf: &mut Vec<Q8K>, x: &[f32], w: usize, fine: bool) {
    let per = w.div_ceil(256);
    let blocks = x.len() / w * per;
    if buf.len() < blocks {
        buf.resize(blocks, Q8K::ZERO);
    }
    let o = Out::new(&mut buf[..blocks]);
    pool.run(x.len() / w, |i| quantize_row(&x[i * w..(i + 1) * w], unsafe { o.range(i * per, per) }, fine));
}

/// `x` holds rows of width `m.inp`; returns rows of width `m.out`.
fn matmul(pool: &mut Pool, qbuf: &mut Vec<Q8K>, m: &Mat, x: &[f32]) -> Vec<f32> {
    const ROWS: usize = 32;
    let n = x.len() / m.inp;
    let per = m.inp.div_ceil(256);
    if !m.kind.is_float() {
        quantize_rows(pool, qbuf, x, m.inp, m.kind.block() <= 32);
    }
    let q = &qbuf[..];
    let mut y = vec![0.0; n * m.out];
    let o = Out::new(&mut y);
    pool.run(m.out.div_ceil(ROWS), |c| {
        // A few input rows at a time, so that they stay in the L1 cache.
        const COLS: usize = 16;
        let mut col = [0.0; COLS];
        for from in (0..n).step_by(COLS) {
            let col = &mut col[..COLS.min(n - from)];
            for r in c * ROWS..((c + 1) * ROWS).min(m.out) {
                let x = |i: usize| &x[(from + i) * m.inp..][..m.inp];
                let q = |i: usize| if m.kind.is_float() { &[][..] } else { &q[(from + i) * per..][..per] };
                dot_rows(m.kind, m.row(r), x, q, col);
                col.iter().enumerate().for_each(|(i, v)| unsafe { o.range((from + i) * m.out + r, 1)[0] = *v });
            }
        }
    });
    y
}

fn add(pool: &mut Pool, x: &mut [f32], y: &[f32], d: usize) {
    let n = x.len() / d;
    let o = Out::new(x);
    pool.run(n, |i| {
        let x = unsafe { o.range(i * d, d) };
        x.iter_mut().zip(&y[i * d..(i + 1) * d]).for_each(|(x, y)| *x += y);
    });
}

fn normed(pool: &mut Pool, x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    norm_into(pool, x, w, eps, &mut y);
    y
}

fn norm_into(pool: &mut Pool, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let d = w.len();
    let o = Out::new(out);
    pool.run(x.len() / d, |i| {
        let y = unsafe { o.range(i * d, d) };
        y.copy_from_slice(&x[i * d..(i + 1) * d]);
        rms_norm(y, w, eps);
    });
}

fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let s = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter_mut().zip(w).for_each(|(x, w)| *x *= s * w);
}

/// `out += sum of w[i] * rows[i]`, four rows per pass to save loads and stores of `out`.
fn weighted_sum(out: &mut [f32], w: &[f32], rows: &[f32]) {
    let d = out.len();
    let (wc, rc) = (w.chunks_exact(4), rows.chunks_exact(4 * d));
    let tail = wc.remainder().iter().zip(rc.remainder().chunks_exact(d));
    for (w, r) in wc.zip(rc) {
        let (ab, cd) = r.split_at(2 * d);
        let ((a, b), (c, e)) = (ab.split_at(d), cd.split_at(d));
        for ((((o, a), b), c), e) in out.iter_mut().zip(a).zip(b).zip(c).zip(e) {
            *o = mul_add(w[3], *e, mul_add(w[2], *c, mul_add(w[1], *b, mul_add(w[0], *a, *o))));
        }
    }
    for (w, r) in tail {
        out.iter_mut().zip(r).for_each(|(o, r)| *o = mul_add(*w, *r, *o));
    }
}

/// Rotary embedding pairing element `i` with `i + len/2`.
fn rotate(x: &mut [f32], sin: &[f32], cos: &[f32]) {
    let (a, b) = x.split_at_mut(sin.len());
    for (((a, b), s), c) in a.iter_mut().zip(b).zip(sin).zip(cos) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
}

fn rotate_pairs(x: &mut [f32], sin: &[f32], cos: &[f32]) {
    for ((x, s), c) in x.chunks_exact_mut(2).zip(sin).zip(cos) {
        (x[0], x[1]) = (x[0] * c - x[1] * s, x[0] * s + x[1] * c);
    }
}

fn scale(x: &mut [f32], by: f32) {
    if by != 1.0 {
        x.iter_mut().for_each(|x| *x *= by);
    }
}

fn add_bias(pool: &mut Pool, x: &mut [f32], bias: &Option<Vec<f32>>) {
    let Some(b) = bias else { return };
    let o = Out::new(x);
    pool.run(x.len() / b.len(), |i| {
        let x = unsafe { o.range(i * b.len(), b.len()) };
        x.iter_mut().zip(b).for_each(|(x, b)| *x += b);
    });
}

/// What happens to the result of attention or of a dense layer before it is added to the state.
fn finish_part(pool: &mut Pool, s: Shape, norm: &Option<Vec<f32>>, y: &mut [f32]) {
    let o = Out::new(y);
    pool.run(y.len() / s.dim, |i| {
        let y = unsafe { o.range(i * s.dim, s.dim) };
        if let Some(n) = norm {
            rms_norm(y, n, s.eps);
        }
        scale(y, s.arch.residual_scale);
    });
}

/// `a = f(a, b)`
fn glu(a: &mut [f32], b: &[f32], act: Gate) {
    match act {
        Gate::Silu => {}
        Gate::Gelu => {
            // tanh(y) = 1 - 2 / (e^2y + 1), so 0.5 * a * (1 + tanh(y)) = a - a / (e^2y + 1).
            const C: f32 = 2.0 * 0.797_884_6;
            a.iter_mut().zip(b).for_each(|(a, b)| *a = (*a - *a / (exp(C * (*a + 0.044715 * *a * *a * *a)) + 1.0)) * b);
            return;
        }
        Gate::OpenAi => {
            a.iter_mut().zip(b).for_each(|(a, b)| {
                let v = a.min(7.0);
                *a = v / (1.0 + exp(-1.702 * v)) * (b.clamp(-7.0, 7.0) + 1.0);
            });
            return;
        }
    }
    a.iter_mut().zip(b).for_each(|(a, b)| *a = *a / (1.0 + exp(-*a)) * b);
}

fn softmax(x: &mut [f32]) {
    softmax_with(x, None);
}

/// Softmax in which one more value takes part.
fn softmax_with(x: &mut [f32], more: Option<f32>) {
    let max = x.iter().copied().fold(more.unwrap_or(f32::NEG_INFINITY), f32::max);
    x.iter_mut().for_each(|v| *v = exp(*v - max));
    let s = 1.0 / (x.iter().sum::<f32>() + more.map_or(0.0, |m| exp(m - max)));
    x.iter_mut().for_each(|v| *v *= s);
}

/// Branch-free e^x (relative error below 1e-6) that the compiler can vectorize.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;
    let r = x - k * 0.693_359_4 + k * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    #[test]
    fn fast_exp_is_accurate() {
        for i in -8700..8700 {
            let x = i as f32 / 100.0;
            assert!((exp(x) / x.exp() - 1.0).abs() < 2e-6, "{x}: {} vs {}", exp(x), x.exp());
        }
    }

    /// Write a tiny random F32 MoE model so the whole path is testable without a download.
    fn tiny(path: &Path) {
        tiny_as(path, "qwen3moe");
    }

    /// The same with the special parts of another family.
    fn tiny_as(path: &Path, arch: &str) {
        // Using all experts leaves no near-ties between them, which rounding on the GPU could decide differently.
        let used = if arch == "qwen3moe" { 4 } else { 16 };
        let (dense, window) = (arch == "gemma3", ["gemma3", "gpt-oss"].contains(&arch));
        let (d, hidden, vocab, layers, experts) = (32usize, 64usize, 64usize, 3usize, 16usize);
        let (mut head, mut data) = (vec![], vec![]);
        let str = |o: &mut Vec<u8>, s: &str| {
            o.extend((s.len() as u64).to_le_bytes());
            o.extend(s.as_bytes());
        };
        let mut ints = vec![
            ("embedding_length", d), ("block_count", layers), ("attention.head_count", 4),
            ("attention.head_count_kv", 2), ("attention.key_length", 8), ("context_length", 256),
            ("expert_count", experts), ("expert_used_count", used), ("expert_feed_forward_length", hidden),
            ("feed_forward_length", hidden),
        ];
        if window {
            ints.push(("attention.sliding_window", 16));
        }
        if dense {
            ints.retain(|i| !i.0.starts_with("expert"));
        }
        let mut floats = vec![("rope.freq_base", 1e4f32), ("attention.layer_norm_rms_epsilon", 1e-6)];
        if arch == "granitemoe" {
            floats.extend([("embedding_scale", 2.0), ("residual_scale", 0.5), ("attention.scale", 0.2), ("logit_scale", 3.0)]);
        }
        let mut tensors = vec![
            ("token_embd.weight".to_string(), vec![d, vocab]),
            ("output.weight".to_string(), vec![d, vocab]),
            ("output_norm.weight".to_string(), vec![d]),
        ];
        for l in 0..layers {
            for (n, dims) in [
                ("attn_norm", vec![d]), ("ffn_norm", vec![d]), ("attn_q", vec![d, 32]), ("attn_k", vec![d, 16]),
                ("attn_v", vec![d, 16]), ("attn_output", vec![32, d]), ("attn_q_norm", vec![8]),
                ("attn_k_norm", vec![8]), ("ffn_gate_inp", vec![d, experts]),
                ("ffn_gate_exps", vec![d, hidden, experts]), ("ffn_up_exps", vec![d, hidden, experts]),
                ("ffn_down_exps", vec![hidden, d, experts]),
            ] {
                let n = match (arch, n) {
                    ("gpt-oss" | "llama" | "granitemoe", "attn_q_norm" | "attn_k_norm") => continue,
                    ("gpt-oss", "ffn_norm") => "post_attention_norm",
                    (_, "ffn_gate_inp") if dense => continue,
                    (_, n) => if dense { n.trim_end_matches("_exps") } else { n },
                };
                let dims = if dense && n.starts_with("ffn") { dims.into_iter().take(2).collect() } else { dims };
                tensors.push((format!("blk.{l}.{n}.weight"), dims));
            }
            if dense {
                tensors.extend(["post_attention_norm", "post_ffw_norm"].map(|n| (format!("blk.{l}.{n}.weight"), vec![d])));
            }
            if arch == "gpt-oss" {
                let bias = [("attn_q", 32), ("attn_k", 16), ("attn_v", 16), ("attn_output", d)];
                tensors.extend(bias.map(|(n, len)| (format!("blk.{l}.{n}.bias"), vec![len])));
                let bias = [("gate_inp", vec![]), ("gate_exps", vec![hidden]), ("up_exps", vec![hidden]), ("down_exps", vec![d])];
                tensors.extend(bias.map(|(n, len)| (format!("blk.{l}.ffn_{n}.bias"), [len, vec![experts]].concat())));
                tensors.push((format!("blk.{l}.attn_sinks.weight"), vec![4]));
            }
        }
        head.extend(b"GGUF");
        head.extend(3u32.to_le_bytes());
        head.extend((tensors.len() as u64).to_le_bytes());
        head.extend(((ints.len() + floats.len()) as u64 + 1).to_le_bytes());
        str(&mut head, "general.architecture");
        head.extend(8u32.to_le_bytes());
        str(&mut head, arch);
        for (k, v) in ints {
            str(&mut head, &format!("{arch}.{k}"));
            head.extend(4u32.to_le_bytes());
            head.extend((v as u32).to_le_bytes());
        }
        for (k, v) in floats {
            str(&mut head, &format!("{arch}.{k}"));
            head.extend(6u32.to_le_bytes());
            head.extend(v.to_le_bytes());
        }
        let mut seed = 1u32;
        for (name, dims) in &tensors {
            str(&mut head, name);
            // Padded to four dimensions, as recent llama.cpp versions write them.
            head.extend(4u32.to_le_bytes());
            (0..4).for_each(|i| head.extend((*dims.get(i).unwrap_or(&1) as u64).to_le_bytes()));
            head.extend(0u32.to_le_bytes());
            head.extend((data.len() as u64).to_le_bytes());
            for _ in 0..dims.iter().product::<usize>() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let r = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                // The GPU computes with 16-bit weights, so give it values that fit.
                let v = if name.contains("norm") { 1.0 + 0.1 * r } else { f16::from_f32(r).to_f32() };
                data.extend(v.to_le_bytes());
            }
            data.resize(data.len().next_multiple_of(32), 0);
        }
        head.resize(head.len().next_multiple_of(32), 0);
        head.extend(data);
        std::fs::write(path, head).unwrap();
    }

    fn load(path: &Path, threads: usize) -> Model {
        load_with(path, threads, false)
    }

    fn load_with(path: &Path, threads: usize, gpu: bool) -> Model {
        let opt = Options { ram_bytes: 400 << 20, ctx: 128, sessions: 4, threads, io_threads: 3, half_life: 16.0, skip_below: 0.0, gpu };
        Model::load(Gguf::open(path).unwrap(), &opt).unwrap()
    }

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("llmfi-{name}-{}.gguf", std::process::id()))
    }

    #[test]
    fn output_does_not_depend_on_cache_size_batching_or_threads() {
        let path = temp("tiny");
        tiny(&path);
        let tokens: Vec<u32> = (0..60).map(|i| (i * 13 + 5) % 64).collect();
        let want = load(&path, 1).forward(0, &tokens, 0, true).unwrap();
        assert!(want.iter().all(|v| v.is_finite()));

        // Room for 8 of 48 experts is the minimum; with 20 there is also loading ahead.
        for room in [8, 20] {
            let mut m = load(&path, 4);
            let cap = m.cache.largest() * room;
            m.cache.set_cap(cap);
            let mut got = vec![];
            for (i, t) in tokens.iter().enumerate() {
                got = m.forward(0, &[*t], i, true).unwrap();
                assert!(m.cache.used() <= cap);
                assert_eq!(m.cache.pinned(), 0);
            }
            assert!(m.cache.stats.bytes_read > 48 * m.cache.largest() as u64, "should have evicted");
            for (a, b) in want.iter().zip(&got) {
                assert!((a - b).abs() < 1e-3, "{a} vs {b}");
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    /// Whether the pieces fit together; that they are the right ones is checked against llama.cpp.
    #[test]
    fn other_families_do_not_depend_on_batching_or_the_gpu() {
        let tokens: Vec<u32> = (0..100).map(|i| (i * 29 + 3) % 64).collect();
        for arch in ["llama", "granitemoe", "gemma3", "gpt-oss"] {
            let path = temp(arch);
            tiny_as(&path, arch);
            let want = load(&path, 2).forward(0, &tokens, 0, true).unwrap();
            for gpu in [false, true] {
                let mut m = load_with(&path, 4, gpu);
                m.forward(0, &tokens[..60], 0, true).unwrap();
                let mut got = vec![];
                (60..100).for_each(|i| got = m.forward(0, &tokens[i..i + 1], i, true).unwrap());
                for (a, b) in want.iter().zip(&got) {
                    // The GPU's 16-bit arithmetic accounts for about 0.02; a wrong piece for far more.
                    assert!((a - b).abs() < 0.05, "{arch}, GPU {gpu}: {a} vs {b}");
                }
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn sessions_write_together_as_they_would_alone() {
        let path = temp("sessions");
        tiny(&path);
        let token = |s: usize, i: usize| ((s * 7 + i * 13 + 5) % 64) as u32;
        let start = [20, 3, 11];
        let alone: Vec<Vec<f32>> = (0..3)
            .map(|s| {
                let text: Vec<u32> = (0..start[s] + 30).map(|i| token(s, i)).collect();
                load(&path, 1).forward(0, &text, 0, true).unwrap()
            })
            .collect();
        for room in [8, 60] {
            let mut m = load(&path, 4);
            m.cache.set_cap(m.cache.largest() * room);
            // The second session starts over, to check that nothing of its past remains, and the third
            // one gets its beginning from another.
            m.forward(1, &[9; 40], 0, false).unwrap();
            m.forget(1).unwrap();
            assert_eq!(m.kv_used(1), 0);
            let text = |s: usize| -> Vec<u32> { (0..start[s]).map(|i| token(s, i)).collect() };
            m.forward(0, &text(0), 0, false).unwrap();
            m.forward(1, &text(2), 0, false).unwrap();
            m.copy(1, 2, 8);
            m.forward(2, &text(2)[8..], 8, false).unwrap();
            m.forward(1, &text(1), 0, false).unwrap();
            let mut got = vec![];
            for i in 0..30 {
                let rows: Vec<_> = (0..3).map(|s| (s, token(s, start[s] + i), start[s] + i)).collect();
                got = m.forward_each(&rows).unwrap();
                assert_eq!(m.cache.pinned(), 0);
            }
            for (a, b) in alone.concat().iter().zip(&got) {
                assert!((a - b).abs() < 1e-3, "{a} vs {b}");
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn fast_mode_skips_light_experts_only_while_generating() {
        let path = temp("fast");
        tiny(&path);
        let tokens: Vec<u32> = (0..60).map(|i| (i * 13 + 5) % 64).collect();
        let run = |skip_below: f32| {
            let mut m = load(&path, 4);
            m.skip_below = skip_below;
            m.cache.set_cap(m.cache.largest() * 20);
            let prompt = m.forward(0, &tokens[..30], 0, true).unwrap();
            assert_eq!(m.skipped, 0, "prompts are read exactly");
            let mut last = vec![];
            for i in 30..60 {
                last = m.forward_each(&[(0, tokens[i], i)]).unwrap();
                assert_eq!(m.cache.pinned(), 0);
            }
            assert!(last.iter().all(|v| v.is_finite()));
            (prompt, last, m.skipped, m.cache.stats.bytes_read)
        };
        let (exact, fast) = (run(0.0), run(1.0));
        assert_eq!(exact.0, fast.0);
        assert_eq!(exact.2, 0);
        assert!(fast.2 > 0 && fast.3 < exact.3, "should have skipped and read less");
        assert_ne!(exact.1, fast.1);
        std::fs::remove_file(path).unwrap();
    }

    /// A long prompt in several batches, then single tokens on the CPU that read the GPU's KV cache.
    #[cfg(target_os = "macos")]
    #[test]
    fn gpu_and_cpu_agree() {
        let path = temp("gpu");
        tiny(&path);
        let tokens: Vec<u32> = (0..125).map(|i| (i * 29 + 3) % 64).collect();
        let (mut cpu, mut gpu) = (load(&path, 4), load_with(&path, 4, true));
        if !gpu.uses_gpu() {
            return; // e.g. a virtual machine
        }
        let cap = gpu.cache.largest() * 8;
        gpu.cache.set_cap(cap);
        let mut pos = 0;
        for n in [70, 33, 20, 1, 1] {
            let batch = &tokens[pos..pos + n];
            let (a, b) = (cpu.forward(0, batch, pos, true).unwrap(), gpu.forward(0, batch, pos, true).unwrap());
            for (a, b) in a.iter().zip(&b) {
                assert!((a - b).abs() < 0.02, "at {pos}: {a} vs {b}");
            }
            assert!(gpu.cache.used() <= cap);
            pos += n;
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn too_small_a_budget_is_refused() {
        let path = temp("small");
        tiny(&path);
        let opt = Options { ram_bytes: 1 << 20, ctx: 128, sessions: 4, threads: 1, io_threads: 1, half_life: 16.0, skip_below: 0.0, gpu: false };
        assert!(Model::load(Gguf::open(&path).unwrap(), &opt).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
