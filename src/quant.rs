//! GGML tensor formats and dot-product kernels.
//!
//! Weights stay quantized. Activations are quantized to 8 bits once per matrix product
//! ([`Q8K`]) and every weight row is reduced with integer arithmetic.
//! Layouts follow ggml's `ggml-common.h`.

use anyhow::{bail, Result};
use half::f16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    /// 4-bit floats with a shared exponent, used by gpt-oss.
    MxFp4,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

const Q3K_BYTES: usize = 110; // high bits:[u8;32], low 2 bits:[u8;64], scales:[u8;12], d:f16
const Q4K_BYTES: usize = 144; // d:f16, dmin:f16, scales:[u8;12], qs:[u8;128]
const Q5K_BYTES: usize = 176; // d:f16, dmin:f16, scales:[u8;12], high bits:[u8;32], low 4 bits:[u8;128]
const Q6K_BYTES: usize = 210; // ql:[u8;128], qh:[u8;64], scales:[i8;16], d:f16
const Q80_BYTES: usize = 34; // d:f16, qs:[i8;32]

impl Kind {
    pub fn from_ggml(t: u32) -> Result<Self> {
        Ok(match t {
            0 => Kind::F32,
            1 => Kind::F16,
            2 => Kind::Q4_0,
            3 => Kind::Q4_1,
            6 => Kind::Q5_0,
            7 => Kind::Q5_1,
            8 => Kind::Q8_0,
            11 => Kind::Q3K,
            12 => Kind::Q4K,
            13 => Kind::Q5K,
            14 => Kind::Q6K,
            30 => Kind::BF16,
            39 => Kind::MxFp4,
            _ => bail!("unsupported tensor type {t}; use a Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 or F16 GGUF"),
        })
    }
    /// Stored as plain numbers: rows are multiplied with floating-point activations.
    pub fn is_float(self) -> bool {
        matches!(self, Kind::F32 | Kind::F16 | Kind::BF16)
    }
    /// Row lengths must be a multiple of this.
    pub fn block(self) -> usize {
        match self {
            Kind::F32 | Kind::F16 | Kind::BF16 => 1,
            Kind::Q3K | Kind::Q4K | Kind::Q5K | Kind::Q6K => 256,
            _ => 32,
        }
    }
    fn block_bytes(self) -> usize {
        match self {
            Kind::F32 => 4,
            Kind::F16 | Kind::BF16 => 2,
            Kind::Q4_0 => 18, // d:f16, qs:[u4;32]
            Kind::Q4_1 => 20, // d:f16, min:f16, qs:[u4;32]
            Kind::Q5_0 => 22, // d:f16, high bits:u32, low 4 bits:[u4;32]
            Kind::Q5_1 => 24, // d:f16, min:f16, high bits:u32, low 4 bits:[u4;32]
            Kind::Q8_0 => Q80_BYTES,
            Kind::MxFp4 => 17, // exponent:u8, qs:[u4;32]
            Kind::Q3K => Q3K_BYTES,
            Kind::Q4K => Q4K_BYTES,
            Kind::Q5K => Q5K_BYTES,
            Kind::Q6K => Q6K_BYTES,
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        (n / self.block()).saturating_mul(self.block_bytes())
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Q8K {
    pub q: [i8; 256],
    /// Sums over groups of 32, used to apply the per-block minimum of Q4_K.
    pub sums: [i32; 8],
    /// Scale of the block, for formats with blocks of 256 weights.
    pub d: f32,
    /// Scale of each group of 32, for the other formats.
    pub ds: [f32; 8],
}

impl Q8K {
    pub const ZERO: Q8K = Q8K { q: [0; 256], sums: [0; 8], d: 0.0, ds: [0.0; 8] };
}

/// One row; a last block that is not full is padded with zeros. With `fine`, every 32 values get
/// their own scale, which is more exact but only useful to formats with blocks of 32 weights.
pub fn quantize_row(x: &[f32], out: &mut [Q8K], fine: bool) {
    debug_assert_eq!(x.len().div_ceil(256), out.len());
    if fine {
        for (x, o) in x.chunks(256).zip(out) {
            *o = Q8K::ZERO;
            for (k, (x, q)) in x.chunks(32).zip(o.q.chunks_exact_mut(32)).enumerate() {
                let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                if amax > 0.0 {
                    let inv = 127.0 / amax;
                    q.iter_mut().zip(x).for_each(|(q, v)| *q = (v * inv).round_ties_even() as i8);
                    o.sums[k] = q.iter().map(|&v| v as i32).sum();
                    o.ds[k] = 1.0 / inv;
                }
            }
        }
        return;
    }
    for (x, o) in x.chunks(256).zip(out) {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            *o = Q8K::ZERO;
            continue;
        }
        let inv = 127.0 / amax;
        o.q[x.len()..].fill(0);
        for (q, v) in o.q.iter_mut().zip(x) {
            *q = (v * inv).round_ties_even() as i8;
        }
        for (s, c) in o.sums.iter_mut().zip(o.q.chunks_exact(32)) {
            *s = c.iter().map(|&v| v as i32).sum();
        }
        o.d = 1.0 / inv;
        o.ds = [o.d; 8];
    }
}

#[inline(always)]
fn rd_f16(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Unpack the eight 6-bit scales and mins of a Q4_K block.
#[inline(always)]
fn q4k_scales(s: &[u8]) -> ([i32; 8], [i32; 8]) {
    // Four 6-bit values per word; the upper halves borrow their top bits from the first two words.
    let w = |i: usize| u32::from_le_bytes([s[i], s[i + 1], s[i + 2], s[i + 3]]);
    let (a, b, c) = (w(0), w(4), w(8));
    let join = |lo: u32, hi: u32| ((lo as u64) | ((hi as u64) << 32)).to_le_bytes().map(|v| v as i32);
    (
        join(a & 0x3f3f3f3f, (c & 0x0f0f0f0f) | ((a >> 2) & 0x30303030)),
        join(b & 0x3f3f3f3f, ((c >> 4) & 0x0f0f0f0f) | ((b >> 2) & 0x30303030)),
    )
}

fn unpack_q4k(qs: &[u8]) -> [i8; 256] {
    let mut a = [0i8; 256];
    for j in 0..4 {
        for l in 0..32 {
            let b = qs[j * 32 + l];
            a[j * 64 + l] = (b & 0xF) as i8;
            a[j * 64 + 32 + l] = (b >> 4) as i8;
        }
    }
    a
}

fn unpack_q5k(b: &[u8]) -> [i8; 256] {
    let mut a = unpack_q4k(&b[48..]);
    let high: &[u8; 32] = b[16..48].try_into().unwrap();
    // Bit `j` of the high bytes belongs to the `j`-th group of 32 weights.
    for (j, a) in a.chunks_exact_mut(32).enumerate() {
        for (a, h) in a.iter_mut().zip(high) {
            *a |= (((h >> j) & 1) << 4) as i8;
        }
    }
    a
}

fn unpack_q3k(b: &[u8]) -> [i8; 256] {
    let mut a = [0i8; 256];
    let high: &[u8; 32] = b[..32].try_into().unwrap();
    for (j, a) in a.chunks_exact_mut(32).enumerate() {
        let low: &[u8; 32] = b[32 + j / 4 * 32..][..32].try_into().unwrap();
        for ((a, h), l) in a.iter_mut().zip(high).zip(low) {
            *a = (((l >> (j % 4 * 2)) & 3) | (((h >> j) & 1) << 2)) as i8 - 4;
        }
    }
    a
}

/// Sixteen 6-bit scales: low four bits first, then all the top bits packed into the last word.
#[inline(always)]
fn q3k_scales(b: &[u8]) -> [i32; 16] {
    let w = |i: usize| u32::from_le_bytes([b[96 + i], b[97 + i], b[98 + i], b[99 + i]]);
    let (lo, hi, top) = (w(0), w(4), w(8));
    let words = [
        (lo & 0x0f0f0f0f) | ((top << 4) & 0x30303030),
        (hi & 0x0f0f0f0f) | ((top << 2) & 0x30303030),
        ((lo >> 4) & 0x0f0f0f0f) | (top & 0x30303030),
        ((hi >> 4) & 0x0f0f0f0f) | ((top >> 2) & 0x30303030),
    ];
    std::array::from_fn(|j| ((words[j / 4] >> (j % 4 * 8)) & 0xff) as i32 - 32)
}

fn unpack_q6k(b: &[u8]) -> [i8; 256] {
    let mut a = [0i8; 256];
    for j in 0..2 {
        let (ql, qh) = (&b[j * 64..j * 64 + 64], &b[128 + j * 32..160 + j * 32]);
        for l in 0..32 {
            let h = qh[l];
            a[j * 128 + l] = ((ql[l] & 0xF) | ((h & 3) << 4)) as i8 - 32;
            a[j * 128 + l + 32] = ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i8 - 32;
            a[j * 128 + l + 64] = ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
            a[j * 128 + l + 96] = ((ql[l + 32] >> 4) | ((h >> 6) << 4)) as i8 - 32;
        }
    }
    a
}

/// Expand one stored row to f32 (used for embedding lookups).
pub fn dequantize_row(kind: Kind, row: &[u8], out: &mut [f32]) {
    match kind {
        Kind::F32 => {
            for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) {
                *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        Kind::F16 | Kind::BF16 => {
            for (o, b) in out.iter_mut().zip(row.chunks_exact(2)) {
                *o = half_float(kind, [b[0], b[1]]);
            }
        }
        Kind::Q4_0 | Kind::Q4_1 | Kind::Q5_0 | Kind::Q5_1 | Kind::Q8_0 | Kind::MxFp4 => {
            for (o, b) in out.chunks_exact_mut(32).zip(row.chunks_exact(kind.block_bytes())) {
                let ((d, min), a) = (small_scale(kind, b), unpack_small(kind, b));
                o.iter_mut().zip(a).for_each(|(o, a)| *o = d * a as f32 + min);
            }
        }
        Kind::Q4K | Kind::Q5K => {
            for (o, b) in out.chunks_exact_mut(256).zip(row.chunks_exact(kind.row_bytes(256))) {
                let (d, dmin) = (rd_f16(b, 0), rd_f16(b, 2));
                let (sc, mn) = q4k_scales(&b[4..16]);
                let a = if kind == Kind::Q4K { unpack_q4k(&b[16..]) } else { unpack_q5k(b) };
                for i in 0..256 {
                    o[i] = d * sc[i / 32] as f32 * a[i] as f32 - dmin * mn[i / 32] as f32;
                }
            }
        }
        Kind::Q3K | Kind::Q6K => {
            for (o, b) in out.chunks_exact_mut(256).zip(row.chunks_exact(kind.row_bytes(256))) {
                let (d, sc, a) = signed_block(kind, b);
                for i in 0..256 {
                    o[i] = d * sc[i / 16] as f32 * a[i] as f32;
                }
            }
        }
    }
}

#[inline(always)]
fn half_float(kind: Kind, b: [u8; 2]) -> f32 {
    if kind == Kind::F16 {
        f16::from_le_bytes(b).to_f32()
    } else {
        f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
    }
}

/// Twice the value of each 4-bit float.
const MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Scale and minimum of a block of 32 weights.
#[inline(always)]
fn small_scale(kind: Kind, b: &[u8]) -> (f32, f32) {
    match kind {
        Kind::Q4_1 | Kind::Q5_1 => (rd_f16(b, 0), rd_f16(b, 2)),
        // 2^(e - 128), including the subnormal results of e < 2.
        Kind::MxFp4 => (f32::from_bits(if b[0] < 2 { 0x0020_0000 << b[0] } else { (b[0] as u32 - 1) << 23 }), 0.0),
        _ => (rd_f16(b, 0), 0.0),
    }
}

/// Weights of a block of 32, before scaling.
#[inline(always)]
fn unpack_small(kind: Kind, b: &[u8]) -> [i8; 32] {
    if kind == Kind::Q8_0 {
        return std::array::from_fn(|i| b[2 + i] as i8);
    }
    let low = &b[b.len() - 16..];
    let q = |i: usize| (low[i % 16] >> (i / 16 * 4)) & 15;
    let high = |at: usize, i: usize| ((b[at + i / 8] >> (i % 8)) & 1) << 4;
    std::array::from_fn(|i| match kind {
        Kind::Q4_0 => q(i) as i8 - 8,
        Kind::Q5_0 => (q(i) | high(2, i)) as i8 - 16,
        Kind::Q5_1 => (q(i) | high(4, i)) as i8,
        Kind::MxFp4 => MXFP4[q(i) as usize],
        _ => q(i) as i8,
    })
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn sum_small_generic(kind: Kind, b: &[u8], q: &[i8; 32]) -> i32 {
    unpack_small(kind, b).iter().zip(q).map(|(&w, &x)| w as i32 * x as i32).sum()
}

/// Scale, group scales and weights of a block without minimums (Q3_K or Q6_K).
#[inline(always)]
fn signed_block(kind: Kind, b: &[u8]) -> (f32, [i32; 16], [i8; 256]) {
    if kind == Kind::Q3K {
        (rd_f16(b, 108), q3k_scales(b), unpack_q3k(b))
    } else {
        (rd_f16(b, 208), std::array::from_fn(|j| b[192 + j] as i8 as i32), unpack_q6k(b))
    }
}

/// Integer sum over `G`-wide groups, each multiplied by its scale.
#[inline(always)]
#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn grouped<const G: usize>(a: &[i8; 256], q: &[i8; 256], scale: impl Fn(usize) -> i32) -> i32 {
    let mut total = 0;
    for (j, (a, q)) in a.chunks_exact(G).zip(q.chunks_exact(G)).enumerate() {
        let s: i32 = a.iter().zip(q).map(|(&a, &q)| a as i32 * q as i32).sum();
        total += s * scale(j);
    }
    total
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn sum_q4k_generic(qs: &[u8], q: &Q8K, sc: &[i32; 8]) -> i32 {
    grouped::<32>(&unpack_q4k(qs), &q.q, |j| sc[j])
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn sum_q6k_generic(b: &[u8], q: &Q8K) -> i32 {
    grouped::<16>(&unpack_q6k(b), &q.q, |j| b[192 + j] as i8 as i32)
}

#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn sum_q3k_generic(b: &[u8], q: &Q8K, sc: &[i32; 16]) -> i32 {
    grouped::<16>(&unpack_q3k(b), &q.q, |j| sc[j])
}

/// Weighted integer sum of already unpacked weights: groups of 32 (Q4_K) or 16 (Q6_K).
#[cfg_attr(all(target_arch = "aarch64", target_feature = "dotprod"), allow(dead_code))]
fn sum_unpacked_generic<const G: usize>(a: &[i8; 256], q: &Q8K, sc: &[i32]) -> i32 {
    grouped::<G>(a, &q.q, |j| sc[j])
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
mod neon {
    use super::{Kind, Q8K, MXFP4};
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        std::arch::asm!("sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
            r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags));
        r
    }

    /// Integer dot product of one block of 32.
    #[inline(always)]
    pub fn sum_small(kind: Kind, b: &[u8], q: &[i8; 32]) -> i32 {
        assert!(b.len() == kind.block_bytes());
        unsafe {
            let (x0, x1) = (vld1q_s8(q.as_ptr()), vld1q_s8(q.as_ptr().add(16)));
            let (w0, w1) = if kind == Kind::Q8_0 {
                (vld1q_s8(b.as_ptr().add(2) as *const i8), vld1q_s8(b.as_ptr().add(18) as *const i8))
            } else {
                let low = vld1q_u8(b.as_ptr().add(b.len() - 16));
                let (l, h) = (vandq_u8(low, vdupq_n_u8(15)), vshrq_n_u8::<4>(low));
                let signed = |a, c, off: i8| {
                    let off = vdupq_n_s8(off);
                    (vsubq_s8(vreinterpretq_s8_u8(a), off), vsubq_s8(vreinterpretq_s8_u8(c), off))
                };
                match kind {
                    Kind::MxFp4 => {
                        let t = vld1q_s8(MXFP4.as_ptr());
                        (vqtbl1q_s8(t, l), vqtbl1q_s8(t, h))
                    }
                    Kind::Q5_0 | Kind::Q5_1 => {
                        let at = if kind == Kind::Q5_0 { 2 } else { 4 };
                        const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
                        let (bits, top) = (vld1q_u8(BITS.as_ptr()), vdupq_n_u8(16));
                        let high = |i: usize| {
                            let v = vcombine_u8(vdup_n_u8(b[at + i]), vdup_n_u8(b[at + i + 1]));
                            vandq_u8(vtstq_u8(v, bits), top)
                        };
                        signed(vorrq_u8(l, high(0)), vorrq_u8(h, high(2)), if kind == Kind::Q5_0 { 16 } else { 0 })
                    }
                    _ => signed(l, h, if kind == Kind::Q4_0 { 8 } else { 0 }),
                }
            };
            vaddvq_s32(sdot(sdot(vdupq_n_s32(0), w0, x0), w1, x1))
        }
    }

    #[inline(always)]
    pub fn sum_unpacked<const G: usize>(a: &[i8; 256], q: &Q8K, sc: &[i32]) -> i32 {
        assert!(sc.len() * G == 256);
        unsafe {
            let (z, step) = (vdupq_n_s32(0), G / 16);
            let mut acc = z;
            for (j, &sc) in sc.iter().enumerate() {
                let mut s = z;
                for k in 0..step {
                    let at = (j * step + k) * 16;
                    s = sdot(s, vld1q_s8(a.as_ptr().add(at)), vld1q_s8(q.q.as_ptr().add(at)));
                }
                acc = vmlaq_n_s32(acc, s, sc);
            }
            vaddvq_s32(acc)
        }
    }

    pub fn sum_q4k(qs: &[u8], q: &Q8K, sc: &[i32; 8]) -> i32 {
        assert!(qs.len() >= 128);
        unsafe {
            let (mask, z) = (vdupq_n_u8(15), vdupq_n_s32(0));
            let mut acc = z;
            for j in 0..4 {
                let (w, x) = (qs.as_ptr().add(j * 32), q.q.as_ptr().add(j * 64));
                let (b0, b1) = (vld1q_u8(w), vld1q_u8(w.add(16)));
                let lo = sdot(z, vreinterpretq_s8_u8(vandq_u8(b0, mask)), vld1q_s8(x));
                let lo = sdot(lo, vreinterpretq_s8_u8(vandq_u8(b1, mask)), vld1q_s8(x.add(16)));
                let hi = sdot(z, vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0)), vld1q_s8(x.add(32)));
                let hi = sdot(hi, vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1)), vld1q_s8(x.add(48)));
                acc = vmlaq_n_s32(acc, lo, sc[j * 2]);
                acc = vmlaq_n_s32(acc, hi, sc[j * 2 + 1]);
            }
            vaddvq_s32(acc)
        }
    }

    pub fn sum_q3k(b: &[u8], q: &Q8K, sc: &[i32; 16]) -> i32 {
        assert!(b.len() >= 96);
        unsafe {
            let (m3, m4, off, z) = (vdupq_n_u8(3), vdupq_n_u8(4), vdupq_n_s8(4), vdupq_n_s32(0));
            let high = [vld1q_u8(b.as_ptr()), vld1q_u8(b.as_ptr().add(16))];
            let mut acc = z;
            for half in 0..2 {
                let at = b.as_ptr().add(32 + half * 32);
                let low = [vld1q_u8(at), vld1q_u8(at.add(16))];
                for k in 0..4 {
                    let j = half * 4 + k; // group of 32 weights
                    let (shift, bit) = (vdupq_n_s8(-2 * k as i8), vdupq_n_u8(1 << j));
                    for h in 0..2 {
                        let l = vandq_u8(vshlq_u8(low[h], shift), m3);
                        let w = vorrq_u8(l, vandq_u8(vtstq_u8(high[h], bit), m4));
                        let a = vsubq_s8(vreinterpretq_s8_u8(w), off);
                        let g = j * 2 + h; // group of 16 weights
                        acc = vmlaq_n_s32(acc, sdot(z, a, vld1q_s8(q.q.as_ptr().add(g * 16))), sc[g]);
                    }
                }
            }
            vaddvq_s32(acc)
        }
    }

    pub fn sum_q6k(b: &[u8], q: &Q8K) -> i32 {
        assert!(b.len() >= 208);
        unsafe {
            let (m4, m2, off, z) = (vdupq_n_u8(15), vdupq_n_u8(0x30), vdupq_n_s8(32), vdupq_n_s32(0));
            let mut acc = z;
            for j in 0..2 {
                for h in 0..2 {
                    // Each qh byte holds the top two bits of four weights that lie 32 apart.
                    let l0 = vld1q_u8(b.as_ptr().add(j * 64 + h * 16));
                    let l1 = vld1q_u8(b.as_ptr().add(j * 64 + 32 + h * 16));
                    let hi = vld1q_u8(b.as_ptr().add(128 + j * 32 + h * 16));
                    let w = [
                        vorrq_u8(vandq_u8(l0, m4), vandq_u8(vshlq_n_u8::<4>(hi), m2)),
                        vorrq_u8(vandq_u8(l1, m4), vandq_u8(vshlq_n_u8::<2>(hi), m2)),
                        vorrq_u8(vshrq_n_u8::<4>(l0), vandq_u8(hi, m2)),
                        vorrq_u8(vshrq_n_u8::<4>(l1), vandq_u8(vshrq_n_u8::<2>(hi), m2)),
                    ];
                    for (k, w) in w.into_iter().enumerate() {
                        let at = j * 128 + k * 32 + h * 16;
                        let a = vsubq_s8(vreinterpretq_s8_u8(w), off);
                        let s = sdot(z, a, vld1q_s8(q.q.as_ptr().add(at)));
                        acc = vmlaq_n_s32(acc, s, b[192 + at / 16] as i8 as i32);
                    }
                }
            }
            vaddvq_s32(acc)
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
use neon::{sum_q3k, sum_q4k, sum_q6k, sum_small, sum_unpacked};
#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
use {
    sum_q3k_generic as sum_q3k, sum_q4k_generic as sum_q4k, sum_q6k_generic as sum_q6k, sum_small_generic as sum_small,
    sum_unpacked_generic as sum_unpacked,
};

/// Dot product of one stored row with an activation row (`x` for plain numbers, `q` otherwise).
#[inline]
pub fn dot_row(kind: Kind, row: &[u8], x: &[f32], q: &[Q8K]) -> f32 {
    if cfg!(feature = "exact") && !kind.is_float() {
        let mut w = vec![0.0; x.len()];
        dequantize_row(kind, row, &mut w);
        return dot(&w, x);
    }
    match kind {
        Kind::F32 => {
            let w = unsafe {
                // Tensor data is at least 32-byte aligned in GGUF and buffers are page aligned.
                assert!(row.as_ptr() as usize % 4 == 0 && row.len() == x.len() * 4);
                std::slice::from_raw_parts(row.as_ptr() as *const f32, x.len())
            };
            dot(w, x)
        }
        Kind::F16 => dot_half::<true>(row, x),
        Kind::BF16 => dot_half::<false>(row, x),
        // Separate copies, so that the compiler leaves out the choice of format in the loop.
        Kind::Q4_0 => dot_small(Kind::Q4_0, row, q),
        Kind::Q4_1 => dot_small(Kind::Q4_1, row, q),
        Kind::Q5_0 => dot_small(Kind::Q5_0, row, q),
        Kind::Q5_1 => dot_small(Kind::Q5_1, row, q),
        Kind::Q8_0 => dot_small(Kind::Q8_0, row, q),
        Kind::MxFp4 => dot_small(Kind::MxFp4, row, q),
        Kind::Q4K => {
            let mut s = 0.0;
            for (b, q) in row.chunks_exact(Q4K_BYTES).zip(q) {
                let (sc, mn) = q4k_scales(&b[4..16]);
                let mins: i32 = mn.iter().zip(&q.sums).map(|(m, s)| m * s).sum();
                let main = sum_q4k(&b[16..], q, &sc);
                s += q.d * (rd_f16(b, 0) * main as f32 - rd_f16(b, 2) * mins as f32);
            }
            s
        }
        Kind::Q3K => {
            let mut s = 0.0;
            for (b, q) in row.chunks_exact(Q3K_BYTES).zip(q) {
                s += q.d * rd_f16(b, 108) * sum_q3k(b, q, &q3k_scales(b)) as f32;
            }
            s
        }
        Kind::Q5K => {
            let mut o = [0.0];
            add_blocks(kind, row, |_| q, &mut o);
            o[0]
        }
        Kind::Q6K => {
            let mut s = 0.0;
            for (b, q) in row.chunks_exact(Q6K_BYTES).zip(q) {
                s += q.d * rd_f16(b, 208) * sum_q6k(b, q) as f32;
            }
            s
        }
    }
}

#[inline(always)]
fn dot_small(kind: Kind, row: &[u8], q: &[Q8K]) -> f32 {
    let mut total = 0.0;
    for (b, q) in row.chunks(8 * kind.block_bytes()).zip(q) {
        for (k, (b, x)) in b.chunks_exact(kind.block_bytes()).zip(q.q.chunks_exact(32)).enumerate() {
            let (d, min) = small_scale(kind, b);
            total += (d * sum_small(kind, b, x.try_into().unwrap()) as f32 + min * q.sums[k] as f32) * q.ds[k];
        }
    }
    total
}

fn dot_half<const F16: bool>(row: &[u8], x: &[f32]) -> f32 {
    const N: usize = 256;
    let kind = if F16 { Kind::F16 } else { Kind::BF16 };
    let mut w = [0.0; N];
    row.chunks(2 * N).zip(x.chunks(N)).map(|(b, x)| {
        for (w, b) in w.iter_mut().zip(b.chunks_exact(2)) {
            *w = half_float(kind, [b[0], b[1]]);
        }
        dot(&w[..x.len()], x)
    }).sum()
}

/// [`dot_row`] for `out.len()` activation rows, given by `x(i)` and `q(i)`.
/// Each weight block is unpacked once and reused, which is what makes prompt processing fast.
/// Results are bit-identical to calling `dot_row` for every row.
pub fn dot_rows<'a>(
    kind: Kind,
    row: &[u8],
    x: impl Fn(usize) -> &'a [f32],
    q: impl Fn(usize) -> &'a [Q8K],
    out: &mut [f32],
) {
    // Unpacking a row once for several inputs only pays off with more than a few of them.
    let whole = kind.block() < 256 || out.len() < 5 || cfg!(feature = "exact");
    if whole {
        for (i, o) in out.iter_mut().enumerate() {
            *o = dot_row(kind, row, x(i), q(i));
        }
        return;
    }
    out.fill(0.0);
    add_blocks(kind, row, q, out);
}

/// Unpack each block of a K-quant row once and add its product with every activation row.
#[inline]
fn add_blocks<'a>(kind: Kind, row: &[u8], q: impl Fn(usize) -> &'a [Q8K], out: &mut [f32]) {
    let blocks = row.chunks_exact(kind.row_bytes(256)).enumerate();
    if matches!(kind, Kind::Q4K | Kind::Q5K) {
        for (b, block) in blocks {
            let (d, dmin) = (rd_f16(block, 0), rd_f16(block, 2));
            let (sc, mn) = q4k_scales(&block[4..16]);
            let w = if kind == Kind::Q4K { unpack_q4k(&block[16..]) } else { unpack_q5k(block) };
            for (i, o) in out.iter_mut().enumerate() {
                let q = &q(i)[b];
                let mins: i32 = mn.iter().zip(&q.sums).map(|(m, s)| m * s).sum();
                *o += q.d * (d * sum_unpacked::<32>(&w, q, &sc) as f32 - dmin * mins as f32);
            }
        }
    } else {
        for (b, block) in blocks {
            let (d, sc, w) = signed_block(kind, block);
            for (i, o) in out.iter_mut().enumerate() {
                let q = &q(i)[b];
                *o += q.d * d * sum_unpacked::<16>(&w, q, &sc) as f32;
            }
        }
    }
}

/// `a * b + c`, fused only where that is a single instruction.
#[inline(always)]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { a * b + c }
}

/// f32 dot product, written in lanes so the compiler can vectorize it.
#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const N: usize = 32;
    let mut l = [0f32; N];
    let (ac, bc) = (a.chunks_exact(N), b.chunks_exact(N));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(x, y)| x * y).sum();
    for (a, b) in ac.zip(bc) {
        let (a, b): (&[f32; N], &[f32; N]) = (a.try_into().unwrap(), b.try_into().unwrap());
        for i in 0..N {
            l[i] = mul_add(a[i], b[i], l[i]);
        }
    }
    // Fold in halves; a plain sum would be sequential.
    let mut n = N;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            l[i] += l[i + n];
        }
    }
    l[0] + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn byte(&mut self) -> u8 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u8
        }
    }

    /// Every kernel must match "expand the weights to f32, then multiply".
    #[test]
    fn kernels_match_dequantized_math() {
        let mut r = Rng(0x9E3779B97F4A7C15);
        let small = [Kind::Q4_0, Kind::Q4_1, Kind::Q5_0, Kind::Q5_1, Kind::Q8_0, Kind::MxFp4, Kind::F16, Kind::BF16];
        for kind in small.into_iter().chain([Kind::Q3K, Kind::Q4K, Kind::Q5K, Kind::Q6K]) {
            for round in 0..50 {
                let n = if kind.block() == 256 { 768 } else { 800 };
                let mut row: Vec<u8> = (0..kind.row_bytes(n)).map(|_| r.byte()).collect();
                let small = f16::from_f32(0.01).to_le_bytes();
                match kind {
                    Kind::F16 | Kind::BF16 => row.chunks_exact_mut(2).for_each(|b| {
                        let v = b[0] as f32 / 64.0 - 2.0;
                        let f = f16::from_f32(v).to_le_bytes();
                        let whole = v.to_le_bytes();
                        b.copy_from_slice(if kind == Kind::F16 { &f } else { &whole[2..] });
                    }),
                    Kind::MxFp4 => row.chunks_exact_mut(17).for_each(|b| b[0] = 120 + b[0] % 8),
                    Kind::Q4_1 | Kind::Q5_1 => row.chunks_exact_mut(kind.block_bytes()).for_each(|b| {
                        b[..2].copy_from_slice(&small);
                        b[2..4].copy_from_slice(&small);
                    }),
                    k if k.block() == 32 => {
                        row.chunks_exact_mut(k.block_bytes()).for_each(|b| b[..2].copy_from_slice(&small))
                    }
                    Kind::Q3K => row.chunks_exact_mut(110).for_each(|b| b[108..].copy_from_slice(&small)),
                    Kind::Q4K | Kind::Q5K => row.chunks_exact_mut(kind.row_bytes(256)).for_each(|b| {
                        b[..2].copy_from_slice(&small);
                        b[2..4].copy_from_slice(&small);
                    }),
                    _ => row.chunks_exact_mut(210).for_each(|b| b[208..].copy_from_slice(&small)),
                }
                let x: Vec<f32> = (0..n).map(|_| r.byte() as f32 / 64.0 - 2.0).collect();
                let mut q = vec![Q8K::ZERO; n.div_ceil(256)];
                let fine = round % 2 == 0 && kind.block() == 32;
                quantize_row(&x, &mut q, fine);
                let xq: Vec<f32> = if kind.is_float() {
                    x.clone()
                } else {
                    q.iter().flat_map(|b| b.q.iter().enumerate().map(|(i, &v)| v as f32 * b.ds[i / 32])).collect()
                };
                let mut w = vec![0.0; n];
                dequantize_row(kind, &row, &mut w);
                let want: f64 = w.iter().zip(&xq).map(|(a, b)| *a as f64 * *b as f64).sum();
                let scale: f64 = w.iter().zip(&xq).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
                let got = dot_row(kind, &row, &x, &q) as f64;
                assert!((got - want).abs() < 1e-5 * scale, "{kind:?}: {got} vs {want}");
                let mut many = [0.0; 3];
                dot_rows(kind, &row, |_| &x, |_| &q, &mut many);
                assert_eq!(many, [dot_row(kind, &row, &x, &q); 3]);
            }
        }
    }
}
