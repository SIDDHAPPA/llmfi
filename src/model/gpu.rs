//! Prompt processing on Apple GPUs.
//!
//! CPU and GPU share memory, so weights and cached experts are used in place. The GPU does the
//! matrix products and attention; the CPU does norms, routing and I/O, and feeds experts to the
//! GPU as they arrive from the SSD.

use super::*;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::ffi::c_void;
use std::ptr::NonNull;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type Commands = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// Smaller batches are left to the CPU.
pub const MIN_TOKENS: usize = 32;
/// Memory that Metal itself takes: compiled kernels, command queue and page tables.
pub const RESERVE: usize = 128 << 20;
/// Prompt tokens processed together. Each expert is loaded once per batch, so bigger means less I/O.
const BATCH: usize = 4096;
/// From this many tokens on, practically every expert of a layer is needed.
const READ_AHEAD_TOKENS: usize = 512;

pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    mul_mm: Vec<(Kind, Pipeline)>,
    glu: Pipeline,
    attention: Pipeline,
}

/// CPU-visible working memory that the GPU can address.
struct Shared {
    gpu: Buffer,
    mem: AlignedBuf,
}

pub struct Gpu {
    m: Metal,
    layers: Vec<LayerBufs>,
    /// Per session.
    kv: Vec<[Buffer; 2]>,
    /// Widest feed-forward layer or expert.
    hidden: usize,
    pub max_batch: usize,
}

/// Working memory for one batch. It exists only while a prompt is processed.
struct Work {
    /// Normalized layer input, and the layer's output.
    h: Shared,
    y: Shared,
    q: Shared,
    k: Shared,
    v: Shared,
    att: Shared,
    router: Shared,
    ids: Shared,
    /// Hidden activations and results of up to `rows` (token, expert) pairs.
    gate: Shared,
    up: Shared,
    out: Shared,
    rows: usize,
}

impl Work {
    /// Rows for expert results, and the number of values in each buffer.
    fn sizes(s: Shape, hidden: usize, n: usize) -> (usize, [usize; 11]) {
        const ROWS: usize = 8192;
        let rows = ROWS.min(n * s.experts_used).max(n);
        let (qdim, kv_dim) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
        let out = if s.experts > 0 { rows * s.dim } else { 0 };
        let (x, act, used) = (n * s.dim, rows * hidden, n * s.experts_used);
        (rows, [x, x, n * qdim, n * kv_dim, n * kv_dim, n * qdim, n * s.experts, used, act, act, out])
    }

    /// Everything a batch of `n` tokens needs, including the CPU's copy of the activations.
    fn bytes(s: Shape, hidden: usize, n: usize) -> usize {
        let values = Self::sizes(s, hidden, n).1;
        values.iter().map(|v| (v * 4).max(1).next_multiple_of(crate::buf::PAGE)).sum::<usize>() + 2 * n * s.dim * 4
    }

    fn new(m: &Metal, s: Shape, hidden: usize, n: usize) -> Result<Self> {
        let (rows, sizes) = Self::sizes(s, hidden, n);
        let mut b = sizes.into_iter().map(|v| m.shared(v));
        let mut next = || b.next().unwrap();
        Ok(Self {
            h: next()?,
            y: next()?,
            q: next()?,
            k: next()?,
            v: next()?,
            att: next()?,
            router: next()?,
            ids: next()?,
            gate: next()?,
            up: next()?,
            out: next()?,
            rows,
        })
    }
}

// Metal devices, queues, pipelines and buffers may be used from any thread; `Gpu` is never shared.
unsafe impl Send for Gpu {}

struct LayerBufs {
    q: Buffer,
    k: Buffer,
    v: Buffer,
    o: Buffer,
    /// Router, or gate, up and down of a dense layer.
    ffn: Vec<Buffer>,
    /// Of the experts' gate and up.
    bias: Option<[Buffer; 2]>,
}

#[repr(C)]
struct MatMulArgs {
    inp: u32,
    out: u32,
    n: u32,
    row_bytes: u32,
    gather: u32,
}

#[repr(C)]
struct AttentionArgs {
    heads: u32,
    share: u32,
    ctx: u32,
    pos: u32,
    n: u32,
    window: u32,
    sinks: u32,
}

fn ggml_type(k: Kind) -> i32 {
    match k {
        Kind::F32 => 0,
        Kind::F16 => 1,
        Kind::Q4_0 => 2,
        Kind::Q4_1 => 3,
        Kind::Q5_0 => 6,
        Kind::Q5_1 => 7,
        Kind::Q8_0 => 8,
        Kind::Q3K => 11,
        Kind::Q4K => 12,
        Kind::Q5K => 13,
        Kind::Q6K => 14,
        Kind::BF16 => 30,
        Kind::MxFp4 => 39,
    }
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize { width, height, depth: 1 }
}

impl Metal {
    /// `Ok(None)` when this model or machine is better served by the CPU.
    pub(super) fn for_model(g: &Gguf, head_dim: usize, act: Gate) -> Result<Option<Self>> {
        let mats: Vec<_> = g.tensors.iter().filter(|(n, t)| n.starts_with("blk.") && t.dims.len() > 1).collect();
        if mats.iter().any(|(_, t)| t.dims[0] % 32 != 0) || head_dim % 8 != 0 || head_dim > 128 {
            return Ok(None);
        }
        Self::new(&mats.iter().map(|(_, t)| t.kind).collect::<Vec<_>>(), head_dim, act)
    }

    /// `Ok(None)` when this machine's GPU lacks something the kernels need.
    fn new(kinds: &[Kind], head_dim: usize, act: Gate) -> Result<Option<Self>> {
        let Some(device) = MTLCreateSystemDefaultDevice() else { return Ok(None) };
        // Apple7 (M1) introduced everything the kernels need.
        if !device.supportsFamily(MTLGPUFamily::Apple7) || !device.hasUnifiedMemory() {
            return Ok(None);
        }
        let source = NSString::from_str(&format!("#define HD {head_dim}\n{}", include_str!("kernels.metal")));
        let lib = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|e| anyhow::anyhow!("Metal compiler: {}", e.localizedDescription()))?;
        let pipeline = |name: &str, kind: i32| -> Result<Pipeline> {
            let c = MTLFunctionConstantValues::new();
            unsafe {
                c.setConstantValue_type_atIndex(NonNull::from(&kind).cast(), MTLDataType::Int, 0);
            }
            let f = lib
                .newFunctionWithName_constantValues_error(&NSString::from_str(name), &c)
                .map_err(|e| anyhow::anyhow!("{name}: {}", e.localizedDescription()))?;
            device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| anyhow::anyhow!("{name}: {}", e.localizedDescription()))
        };
        let mut mul_mm: Vec<(Kind, Pipeline)> = vec![];
        for &k in kinds {
            if mul_mm.iter().all(|(have, _)| *have != k) {
                mul_mm.push((k, pipeline("mul_mm", ggml_type(k))?));
            }
        }
        let (glu, attention) = (pipeline("glu", act as i32)?, pipeline("attention", 0)?);
        // The kernels assume 4 simdgroups of 32 threads.
        let fits = |p: &Pipeline| p.threadExecutionWidth() == 32 && p.maxTotalThreadsPerThreadgroup() >= 128;
        if !mul_mm.iter().map(|p| &p.1).chain([&attention]).all(fits) {
            return Ok(None);
        }
        let queue = device.newCommandQueue().context("no Metal queue")?;
        Ok(Some(Self { device, queue, mul_mm, glu, attention }))
    }

    /// The buffer aliases `b`, which must outlive it and any GPU work that uses it.
    fn wrap(&self, b: &AlignedBuf) -> Result<Buffer> {
        let ptr = NonNull::new(b.as_ptr() as *mut c_void).context("null buffer")?;
        unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                ptr,
                b.len(),
                MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked,
                None,
            )
        }
        .context("the GPU cannot map this memory")
    }

    fn shared(&self, floats: usize) -> Result<Shared> {
        let mem = AlignedBuf::new(floats * 4)?;
        Ok(Shared { gpu: self.wrap(&mem)?, mem })
    }

    fn begin(&self) -> Result<(Commands, Encoder)> {
        let c = self.queue.commandBuffer().context("no Metal command buffer")?;
        let e = c
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("no Metal encoder")?;
        Ok((c, e))
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_mm(
        &self,
        e: &Encoder,
        kind: Kind,
        (inp, out, n): (usize, usize, usize),
        w: (&Buffer, usize),
        x: (&Buffer, usize),
        ids: Option<(&Buffer, usize)>,
        y: (&Buffer, usize),
    ) {
        let p = &self.mul_mm.iter().find(|(k, _)| *k == kind).expect("format checked at load").1;
        let a = MatMulArgs {
            inp: inp as u32,
            out: out as u32,
            n: n as u32,
            row_bytes: kind.row_bytes(inp) as u32,
            gather: ids.is_some() as u32,
        };
        let ids = ids.unwrap_or(x); // must be bound even when unused
        e.setComputePipelineState(p);
        unsafe {
            for (i, (b, floats)) in [(w.0, w.1), (x.0, x.1 * 4), (ids.0, ids.1 * 4), (y.0, y.1 * 4)].into_iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(b), floats, i);
            }
            e.setBytes_length_atIndex(NonNull::from(&a).cast(), size_of_val(&a), 4);
            e.setThreadgroupMemoryLength_atIndex(64 * 32 * 2, 0);
            e.setThreadgroupMemoryLength_atIndex(32 * 32 * 2, 1);
            e.setThreadgroupMemoryLength_atIndex(64 * 32 * 4, 2);
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(32), out.div_ceil(64)), size(128, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, e: &Encoder, s: Shape, (pos, n, window): (usize, usize, usize), sinks: &Option<Vec<f32>>, q: &Buffer, kv: [&Buffer; 2], kv_at: usize, out: &Buffer) {
        let a = AttentionArgs {
            heads: s.heads as u32,
            share: (s.heads / s.kv_heads) as u32,
            ctx: s.ctx as u32,
            pos: pos as u32,
            n: n as u32,
            window: window.min(s.ctx) as u32,
            sinks: sinks.is_some() as u32,
        };
        e.setComputePipelineState(&self.attention);
        unsafe {
            for (i, (b, at)) in [(q, 0), (kv[0], kv_at), (kv[1], kv_at), (out, 0)].into_iter().enumerate() {
                e.setBuffer_offset_atIndex(Some(b), at, i);
            }
            e.setBytes_length_atIndex(NonNull::from(&a).cast(), size_of_val(&a), 4);
            let sinks = sinks.as_deref().unwrap_or(&[0.0]);
            e.setBytes_length_atIndex(NonNull::from(&sinks[0]).cast(), size_of_val(sinks), 5);
            for (i, len) in [32 * s.head_dim * 2, 64 * 32 * 4, 4 * 64 * 4].into_iter().enumerate() {
                e.setThreadgroupMemoryLength_atIndex(len, i);
            }
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(size(n.div_ceil(64), s.heads), size(128, 1));
    }

    /// `bias`: buffers for both, the position in them, and how many values each token has.
    fn glu(&self, e: &Encoder, g: (&Buffer, usize), u: (&Buffer, usize), len: usize, bias: Option<(&[Buffer; 2], usize, usize)>) {
        e.setComputePipelineState(&self.glu);
        unsafe {
            e.setBuffer_offset_atIndex(Some(g.0), g.1 * 4, 0);
            e.setBuffer_offset_atIndex(Some(u.0), u.1 * 4, 1);
            let width = bias.map_or(0, |b| b.2 as u32);
            for i in 0..2 {
                // Must be bound even when unused.
                let (b, at) = bias.map_or((g.0, 0), |(b, at, _)| (&b[i], at));
                e.setBuffer_offset_atIndex(Some(b), at * 4, 2 + i);
            }
            e.setBytes_length_atIndex(NonNull::from(&width).cast(), 4, 4);
        }
        e.dispatchThreads_threadsPerThreadgroup(size(len, 1), size(256, 1));
    }
}

fn barrier(e: &Encoder) {
    e.memoryBarrierWithScope(MTLBarrierScope::Buffers);
}

fn commit(c: &Commands, e: &Encoder) {
    e.endEncoding();
    c.commit();
}

fn finish(c: &Commands) -> Result<()> {
    c.waitUntilCompleted();
    if c.status() != MTLCommandBufferStatus::Completed {
        let why = c.error().map_or("unknown error".into(), |e| e.localizedDescription().to_string());
        bail!("GPU work failed: {why}");
    }
    Ok(())
}

impl Gpu {
    /// `Ok(None)` when there is too little RAM for a useful batch.
    pub(super) fn new(metal: Metal, m: &Model) -> Result<Option<Self>> {
        let s = m.s;
        let hidden = match &m.layers[0].ffn {
            Ffn::Dense { gate, .. } => gate.out,
            Ffn::Moe { .. } => m.formats.iter().map(|f| f.hidden).max().unwrap_or(0),
        };
        // Most of the expert cache should survive a prompt.
        let free = m.spare + m.cache.cap() - 2 * m.kv[0].mem[0].len();
        let experts = free.min(m.cache.cap());
        let budget = free - experts + experts / 3;
        let mut max_batch = BATCH.min(s.ctx);
        while Work::bytes(s, hidden, max_batch) > budget {
            max_batch /= 2;
            if max_batch < MIN_TOKENS {
                return Ok(None);
            }
        }
        let mut layers = vec![];
        for l in &m.layers {
            let w = |m: &Mat| metal.wrap(m.data.buffer());
            layers.push(LayerBufs {
                q: w(&l.q)?,
                k: w(&l.k)?,
                v: w(&l.v)?,
                o: w(&l.o)?,
                ffn: match &l.ffn {
                    Ffn::Dense { gate, up, down } => vec![w(gate)?, w(up)?, w(down)?],
                    Ffn::Moe { router, .. } => vec![w(router)?],
                },
                bias: match &l.ffn {
                    Ffn::Moe { bias: Some(b), .. } => Some([metal.wrap(&b[0])?, metal.wrap(&b[1])?]),
                    _ => None,
                },
            });
        }
        let kv = m.kv.iter().map(|k| Ok([metal.wrap(&k.mem[0])?, metal.wrap(&k.mem[1])?])).collect::<Result<_>>()?;
        Ok(Some(Self { m: metal, layers, kv, hidden, max_batch }))
    }

    pub(super) fn replace_kv(&mut self, session: usize, new: &Kv) -> Result<()> {
        self.kv[session] = [self.m.wrap(&new.mem[0])?, self.m.wrap(&new.mem[1])?];
        Ok(())
    }
}

impl Model {
    /// GPU version of the layer stack: updates `x` (one row per token) and the KV cache.
    pub(super) fn layers_on_gpu(&mut self, g: &Gpu, x: &mut [f32], span: Span) -> Result<()> {
        self.borrow(Work::bytes(self.s, g.hidden, span.n))?;
        let r = self.gpu_layers(g, x, span);
        self.cache.settle();
        self.borrow(0)?;
        r
    }

    /// Largest batch whose working memory leaves most of the expert cache in place.
    pub(super) fn gpu_batch(&self, g: &Gpu) -> usize {
        let used: usize = self.kv.iter().map(|k| k.used).sum();
        // The first session is always given room, as when the largest batch was chosen.
        let free = self.spare + self.cache.cap() - used.max(2 * self.kv[0].mem[0].len());
        let experts = free.min(self.cache.cap());
        let mut n = g.max_batch;
        while n > MIN_TOKENS && Work::bytes(self.s, g.hidden, n) > free - experts + experts / 3 {
            n /= 2;
        }
        n
    }

    fn gpu_layers(&mut self, g: &Gpu, x: &mut [f32], span: Span) -> Result<()> {
        let n = span.n;
        let mut w = Work::new(&g.m, self.s, g.hidden, n)?;
        // Room for the current layer, the next one, and as much again that stays cached.
        let ahead = n >= READ_AHEAD_TOKENS && self.s.experts > 0 && self.cache.window() >= 3 * self.s.experts;
        if ahead {
            self.cache.load(0..self.s.experts)?;
        }
        for l in 0..self.layers.len() {
            autoreleasepool(|_| self.gpu_layer(g, &mut w, l, x, span, ahead)).with_context(|| format!("layer {l}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gpu_layer(&mut self, g: &Gpu, w: &mut Work, l: usize, x: &mut [f32], span: Span, ahead: bool) -> Result<()> {
        let Span { session, pos, n } = span;
        let s = self.s;
        let (d, qdim, kv_dim) = (s.dim, s.heads * s.head_dim, s.kv_heads * s.head_dim);
        let layer = &self.layers[l];
        let bufs = &g.layers[l];
        let m = &g.m;
        let mul = |e: &Encoder, b: &Buffer, mat: &Mat, x: &Buffer, y: &Buffer| {
            m.mul_mm(e, mat.kind, (mat.inp, mat.out, n), (b, mat.data.skip()), (x, 0), None, (y, 0));
        };

        norm_into(&mut self.pool, x, &layer.attn_norm, s.eps, w.h.mem.as_f32_mut());
        let (c, e) = m.begin()?;
        mul(&e, &bufs.q, &layer.q, &w.h.gpu, &w.q.gpu);
        mul(&e, &bufs.k, &layer.k, &w.h.gpu, &w.k.gpu);
        mul(&e, &bufs.v, &layer.v, &w.h.gpu, &w.v.gpu);
        commit(&c, &e);
        finish(&c)?;

        let (q, k) = (&mut w.q.mem.as_f32_mut()[..n * qdim], &mut w.k.mem.as_f32_mut()[..n * kv_dim]);
        let v = &mut w.v.mem.as_f32_mut()[..n * kv_dim];
        let window = s.arch.window(l);
        position(&mut self.pool, s, layer, &self.rope[(window != usize::MAX) as usize], q, k, pos);
        add_bias(&mut self.pool, v, &layer.bias[2]);
        store_kv(&mut self.pool, s, l, &mut self.kv[session].mem, k, v, pos);

        let (c, e) = m.begin()?;
        let base = l * s.ctx * kv_dim * 2;
        m.attention(&e, s, (pos, n, window), &layer.sinks, &w.q.gpu, [&g.kv[session][0], &g.kv[session][1]], base, &w.att.gpu);
        barrier(&e);
        mul(&e, &bufs.o, &layer.o, &w.att.gpu, &w.y.gpu);
        commit(&c, &e);
        finish(&c)?;
        let y = &mut w.y.mem.as_f32_mut()[..n * d];
        add_bias(&mut self.pool, y, &layer.bias[3]);
        finish_part(&mut self.pool, s, &layer.attn_after, y);
        add(&mut self.pool, x, y, d);

        norm_into(&mut self.pool, x, &layer.ffn_norm, s.eps, w.h.mem.as_f32_mut());
        let (c, e) = m.begin()?;
        match &layer.ffn {
            Ffn::Dense { gate, up, down } => {
                mul(&e, &bufs.ffn[0], gate, &w.h.gpu, &w.gate.gpu);
                mul(&e, &bufs.ffn[1], up, &w.h.gpu, &w.up.gpu);
                barrier(&e);
                m.glu(&e, (&w.gate.gpu, 0), (&w.up.gpu, 0), n * gate.out, None);
                barrier(&e);
                mul(&e, &bufs.ffn[2], down, &w.gate.gpu, &w.y.gpu);
                commit(&c, &e);
                finish(&c)?;
                let y = &mut w.y.mem.as_f32_mut()[..n * d];
                finish_part(&mut self.pool, s, &layer.ffn_after, y);
                add(&mut self.pool, x, y, d);
                Ok(())
            }
            Ffn::Moe { router, router_bias, .. } => {
                mul(&e, &bufs.ffn[0], router, &w.h.gpu, &w.router.gpu);
                commit(&c, &e);
                finish(&c)?;
                add_bias(&mut self.pool, &mut w.router.mem.as_f32_mut()[..n * s.experts], router_bias);
                self.gpu_experts(g, w, l, x, n, ahead)
            }
        }
    }

    fn gpu_experts(&mut self, g: &Gpu, w: &mut Work, l: usize, x: &mut [f32], n: usize, ahead: bool) -> Result<()> {
        let Shape { experts, experts_used: used, .. } = self.s;
        let uses = route(&w.router.mem.as_f32()[..n * experts], experts, used, self.s.arch);
        // Which tokens each expert works on, expert after expert.
        let ids = w.ids.mem.as_u32_mut();
        uses.iter().flatten().zip(ids).for_each(|(u, id)| *id = u.0 as u32);
        let mut at = 0;
        let mut jobs = vec![];
        for (e, u) in uses.iter().enumerate().filter(|(_, u)| !u.is_empty()) {
            jobs.push(Job { id: l * experts + e, tokens: at, uses: u });
            at += u.len();
        }
        self.cache.touch(&jobs.iter().map(|j| (j.id, j.uses.len())).collect::<Vec<_>>());

        if ahead {
            if l + 1 < self.layers.len() {
                self.cache.load((l + 1) * experts..(l + 2) * experts)?;
            }
            self.run_jobs(g, w, l, &jobs, x)?;
            let all = l * experts..(l + 1) * experts;
            self.cache.wait_for(all.clone())?;
            self.cache.release(all);
            return Ok(());
        }
        // Pinning at most half the cache leaves the hotter half in place.
        for group in jobs.chunks((self.cache.window() / 2).max(used)) {
            self.cache.load(group.iter().map(|j| j.id))?;
            self.run_jobs(g, w, l, group, x)?;
            self.cache.release(group.iter().map(|j| j.id));
        }
        Ok(())
    }

    /// Run experts that are loaded or loading and add their results to `x`. The order is fixed,
    /// so that rounding, and with it the output, does not depend on when reads complete.
    fn run_jobs(&mut self, g: &Gpu, w: &Work, l: usize, mut jobs: &[Job], x: &mut [f32]) -> Result<()> {
        let (d, experts, fmt) = (self.s.dim, self.s.experts, self.formats[l]);
        while !jobs.is_empty() {
            let mut rows = 0;
            let fit = jobs.iter().take_while(|j| {
                rows += j.uses.len();
                rows <= w.rows
            });
            let (now, later) = jobs.split_at(fit.count());
            jobs = later;
            let mut running = vec![];
            let sent = self.send_jobs(g, w, fmt, &g.layers[l].bias, now, &mut running);
            // Even after an error, the GPU must be idle before any expert can be evicted.
            let ran: Vec<Result<()>> = running.iter().map(finish).collect();
            sent?;
            ran.into_iter().collect::<Result<()>>()?;

            const COLS: usize = 128;
            let Ffn::Moe { bias, .. } = &self.layers[l].ffn else { unreachable!() };
            let (res, xo) = (w.out.mem.as_f32(), Out::new(&mut *x));
            self.pool.run(d.div_ceil(COLS), |c| {
                let (from, len) = (c * COLS, COLS.min(d - c * COLS));
                let mut res = res.chunks_exact(d);
                for j in now {
                    let bias = expert_bias(bias, fmt, d, j.id % experts)[2];
                    for (&(t, _, weight), r) in j.uses.iter().zip(&mut res) {
                        let x = unsafe { xo.range(t * d + from, len) };
                        x.iter_mut().zip(&r[from..from + len]).for_each(|(x, r)| *x += weight * r);
                        if !bias.is_empty() {
                            x.iter_mut().zip(&bias[from..from + len]).for_each(|(x, b)| *x += weight * b);
                        }
                    }
                }
            });
        }
        Ok(())
    }

    fn send_jobs(&mut self, g: &Gpu, w: &Work, f: ExpertFormat, bias: &Option<[Buffer; 2]>, jobs: &[Job], running: &mut Vec<Commands>) -> Result<()> {
        // Small command buffers cost more than they gain.
        const TOGETHER: usize = 16;
        let (d, hid, m) = (self.s.dim, f.hidden, &g.m);
        let mut row = 0;
        for jobs in jobs.chunks(TOGETHER) {
            self.cache.wait_for(jobs.iter().map(|j| j.id))?;
            let mut work = vec![];
            for j in jobs {
                let (buf, parts) = self.cache.buffer(j.id);
                work.push((m.wrap(buf)?, parts, j.tokens, row, j.uses.len()));
                row += j.uses.len();
            }
            // The command buffer keeps the weights' buffers alive.
            let (c, e) = m.begin()?;
            for (b, p, tokens, at, n) in &work {
                let ids = Some((&w.ids.gpu, *tokens));
                m.mul_mm(&e, f.gate, (d, hid, *n), (b, p[0]), (&w.h.gpu, 0), ids, (&w.gate.gpu, at * hid));
                m.mul_mm(&e, f.up, (d, hid, *n), (b, p[1]), (&w.h.gpu, 0), ids, (&w.up.gpu, at * hid));
            }
            barrier(&e);
            for ((.., at, n), j) in work.iter().zip(jobs) {
                let bias = bias.as_ref().map(|b| (b, j.id % self.s.experts * hid, hid));
                m.glu(&e, (&w.gate.gpu, at * hid), (&w.up.gpu, at * hid), n * hid, bias);
            }
            barrier(&e);
            for (b, p, _, at, n) in &work {
                m.mul_mm(&e, f.down, (hid, d, *n), (b, p[2]), (&w.gate.gpu, at * hid), None, (&w.out.gpu, at * d));
            }
            commit(&c, &e);
            running.push(c);
        }
        Ok(())
    }
}

/// One expert and the tokens routed to it, listed from `tokens` on in the id buffer.
struct Job<'a> {
    id: usize,
    tokens: usize,
    uses: &'a [(usize, usize, f32)],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_products_match_the_cpu_decoder() {
        let small = [Kind::Q4_0, Kind::Q4_1, Kind::Q5_0, Kind::Q5_1, Kind::Q8_0, Kind::MxFp4, Kind::F16, Kind::BF16];
        let kinds: Vec<Kind> =
            [Kind::F32, Kind::Q3K, Kind::Q4K, Kind::Q5K, Kind::Q6K].into_iter().chain(small).collect();
        let Some(m) = Metal::new(&kinds, 8, Gate::Silu).unwrap() else { return };
        // Partial tiles in both directions.
        let (inp, out, n) = (512usize, 70usize, 37usize);
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for &kind in &kinds {
            let rb = kind.row_bytes(inp);
            let mut w = AlignedBuf::new(rb * out).unwrap();
            let bytes = unsafe { std::slice::from_raw_parts_mut(w.as_ptr(), rb * out) };
            if kind == Kind::F32 {
                w.as_f32_mut()[..inp * out].fill_with(|| rnd() as f32 / (1 << 24) as f32 - 0.5);
            } else if kind.is_float() {
                for b in bytes.chunks_exact_mut(2) {
                    let v = rnd() as f32 / (1 << 24) as f32 - 0.5;
                    let half = f16::from_f32(v).to_le_bytes();
                    let whole = v.to_le_bytes();
                    b.copy_from_slice(if kind == Kind::F16 { &half } else { &whole[2..] });
                }
            } else if kind == Kind::MxFp4 {
                bytes.fill_with(|| rnd() as u8);
                bytes.chunks_exact_mut(17).for_each(|b| b[0] = 120 + b[0] % 8);
            } else {
                bytes.fill_with(|| rnd() as u8);
                // Give the half-precision scales sane values.
                let (size, at): (usize, &[usize]) = match kind {
                    Kind::Q3K => (110, &[108]),
                    Kind::Q4K => (144, &[0, 2]),
                    Kind::Q5K => (176, &[0, 2]),
                    Kind::Q6K => (210, &[208]),
                    Kind::Q4_1 | Kind::Q5_1 => (kind.row_bytes(32), &[0, 2]),
                    _ => (kind.row_bytes(32), &[0]),
                };
                for b in bytes.chunks_exact_mut(size) {
                    for &a in at {
                        b[a..a + 2].copy_from_slice(&f16::from_f32(1e-3 + rnd() as f32 * 1e-10).to_le_bytes());
                    }
                }
            }
            let mut x = m.shared((n + 3) * inp).unwrap();
            x.mem.as_f32_mut()[..(n + 3) * inp].fill_with(|| rnd() as f32 / (1 << 24) as f32 - 0.5);
            let mut ids = m.shared(n).unwrap();
            ids.mem.as_u32_mut()[..n].iter_mut().enumerate().for_each(|(i, v)| *v = (n + 2 - i) as u32);
            let mut dense = vec![0.0; inp * out];
            (0..out).for_each(|r| dequantize_row(kind, &bytes[r * rb..(r + 1) * rb], &mut dense[r * inp..(r + 1) * inp]));

            for gather in [false, true] {
                let mut y = m.shared(n * out + 1).unwrap();
                y.mem.as_f32_mut()[n * out] = 42.0;
                let wb = m.wrap(&w).unwrap();
                let (c, e) = m.begin().unwrap();
                m.mul_mm(&e, kind, (inp, out, n), (&wb, 0), (&x.gpu, 0), gather.then_some((&ids.gpu, 0)), (&y.gpu, 0));
                commit(&c, &e);
                finish(&c).unwrap();
                for t in 0..n {
                    let row = if gather { n + 2 - t } else { t };
                    let x = &x.mem.as_f32()[row * inp..][..inp];
                    for r in 0..out {
                        let w = &dense[r * inp..][..inp];
                        let size: f32 = x.iter().zip(w).map(|(a, b)| (a * b).abs()).sum();
                        let (want, got) = (dot(x, w), y.mem.as_f32()[t * out + r]);
                        assert!((want - got).abs() < 1e-3 * size, "{kind:?} token {t} row {r}: {want} vs {got}");
                    }
                }
                assert_eq!(y.mem.as_f32()[n * out], 42.0, "wrote past the end");
            }
        }
    }

    /// cargo test --release attention_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn attention_speed() {
        let (heads, kv_heads, head_dim, n) = (32, 4, 128, 3680);
        let Some(m) = Metal::new(&[Kind::F32], head_dim, Gate::Silu).unwrap() else { return };
        let arch = Arch::read(&Gguf::empty(), "qwen3", 2048, head_dim).unwrap();
        let s = Shape { dim: 2048, heads, kv_heads, head_dim, ctx: 4096, eps: 0.0, experts: 0, experts_used: 0, arch };
        let (mut q, o) = (m.shared(n * heads * head_dim).unwrap(), m.shared(n * heads * head_dim).unwrap());
        let mut kv = m.shared(kv_heads * s.ctx * head_dim).unwrap();
        let mut seed = 1u32;
        q.mem.as_f32_mut().fill_with(|| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 22) as f32 - 2.0
        });
        kv.mem.as_u16_mut().iter_mut().zip(q.mem.as_f32()).for_each(|(k, q)| *k = f16::from_f32(*q).to_bits());
        for _ in 0..4 {
            let (c, e) = m.begin().unwrap();
            m.attention(&e, s, (0, n, usize::MAX), &None, &q.gpu, [&kv.gpu, &kv.gpu], 0, &o.gpu);
            commit(&c, &e);
            finish(&c).unwrap();
            let t = c.GPUEndTime() - c.GPUStartTime();
            println!("{:.1} ms, {:.2} TFLOPS", t * 1e3, (n * n * heads * head_dim * 2) as f64 / t / 1e12);
        }
    }
}
