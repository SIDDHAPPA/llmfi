// GPU kernels for prompt processing. Weights stay in their GGUF format and are expanded tile by
// tile into threadgroup memory. Tile layout follows the approach of llama.cpp's mul_mm kernel;
// attention keeps a running softmax, as MLX's steel attention does, so no score matrix is stored.
#include <metal_stdlib>
using namespace metal;

constant int KIND [[function_constant(0)]]; // ggml tensor type
// HD, the attention head size (a multiple of 8 up to 128), is defined when this file is compiled.

// ---- weight formats ----

inline uint4 words(device const uchar *p) {
    device const packed_uchar4 *w = (device const packed_uchar4 *)p;
    return uint4(as_type<uint>(uchar4(w[0])), as_type<uint>(uchar4(w[1])),
                 as_type<uint>(uchar4(w[2])), as_type<uint>(uchar4(w[3])));
}
inline float f16(device const uchar *p) { return float(as_type<half>(uchar2(p[0], p[1]))); }

inline int block_bytes() { return KIND == 11 ? 110 : KIND == 12 ? 144 : KIND == 13 ? 176 : 210; }

// Twice the value of each 4-bit float.
constant char MXFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// The same as weights16, for formats with blocks of 32 weights.
inline half4x4 small16(device const uchar *row, int col) {
    const int bytes = KIND == 2 ? 18 : KIND == 3 ? 20 : KIND == 6 ? 22 : KIND == 7 ? 24 : KIND == 8 ? 34 : 17;
    device const uchar *b = row + (col / 32) * bytes;
    const int h = (col % 32) / 16; // half of the block
    half4x4 r;
    if (KIND == 8) {
        const float scale = f16(b);
        const uint4 q = words(b + 2 + h * 16);
        for (int i = 0; i < 4; i++) r[i] = half4(float4(as_type<char4>(q[i])) * scale);
        return r;
    }
    const uint4 q = (words(b + bytes - 16) >> (h * 4)) & 0x0f0f0f0fu;
    if (KIND == 39) {
        const float scale = ldexp(1.0f, int(b[0]) - 128);
        for (int i = 0; i < 4; i++) {
            const uchar4 c = as_type<uchar4>(q[i]);
            r[i] = half4(float4(MXFP4[c.x], MXFP4[c.y], MXFP4[c.z], MXFP4[c.w]) * scale);
        }
        return r;
    }
    const float scale = f16(b);
    const float base = KIND == 3 || KIND == 7 ? f16(b + 2) : scale * (KIND == 2 ? -8.0f : -16.0f);
    uint high = 0;
    if (KIND == 6 || KIND == 7) {
        device const uchar *p = b + (KIND == 6 ? 2 : 4) + h * 2;
        high = p[0] | (uint(p[1]) << 8);
    }
    for (int i = 0; i < 4; i++) {
        const uint4 top = ((uint4(high) >> (uint4(0, 1, 2, 3) + i * 4)) & 1u) << 4;
        r[i] = half4((float4(as_type<uchar4>(q[i])) + float4(top)) * scale + base);
    }
    return r;
}

// Weights col .. col+16 of one row, for col a multiple of 16.
inline half4x4 weights16(device const uchar *row, int col) {
    if (KIND == 0) {
        device const packed_float4 *f = (device const packed_float4 *)(row + col * 4);
        return half4x4(half4(float4(f[0])), half4(float4(f[1])), half4(float4(f[2])), half4(float4(f[3])));
    }
    if (KIND == 1) {
        device const packed_half4 *f = (device const packed_half4 *)(row + col * 2);
        return half4x4(half4(f[0]), half4(f[1]), half4(f[2]), half4(f[3]));
    }
    if (KIND == 30) {
        device const packed_ushort4 *f = (device const packed_ushort4 *)(row + col * 2);
        half4x4 r;
        for (int i = 0; i < 4; i++) r[i] = half4(as_type<float4>(uint4(ushort4(f[i])) << 16));
        return r;
    }
    if (KIND < 11 || KIND == 39) return small16(row, col);
    device const uchar *b = row + (col / 256) * block_bytes();
    const int g = (col % 256) / 16, h = (g & 1) * 16, j = g >> 1; // j: group of 32 weights
    float scale, base;
    uint4 q;
    if (KIND == 12 || KIND == 13) {
        device const uchar *s = b + 4;
        const int lo = j & 3;
        const int sc = j < 4 ? s[lo] & 63 : (s[lo + 8] & 15) | ((s[lo] >> 6) << 4);
        const int mn = j < 4 ? s[lo + 4] & 63 : (s[lo + 8] >> 4) | ((s[lo + 4] >> 6) << 4);
        scale = f16(b) * sc;
        base = -f16(b + 2) * mn;
        const int at = KIND == 12 ? 16 : 48;
        q = (words(b + at + (j >> 1) * 32 + h) >> ((j & 1) * 4)) & 0x0f0f0f0fu;
        if (KIND == 13) q |= ((words(b + 16 + h) >> j) & 0x01010101u) << 4;
    } else if (KIND == 11) {
        device const uchar *s = b + 96;
        const int low = g < 8 ? s[g] & 15 : s[g - 8] >> 4;
        const int high = (s[8 + (g & 3)] >> ((g >> 2) * 2)) & 3;
        scale = f16(b + 108) * ((low | (high << 4)) - 32);
        base = -4.0f * scale;
        q = (words(b + 32 + (j >> 2) * 32 + h) >> ((j & 3) * 2)) & 0x03030303u;
        q |= ((words(b + h) >> j) & 0x01010101u) << 2;
    } else {
        const int part = j >> 2, k = j & 3;
        scale = f16(b + 208) * as_type<char>(b[192 + g]);
        base = -32.0f * scale;
        q = (words(b + part * 64 + (k & 1) * 32 + h) >> ((k >> 1) * 4)) & 0x0f0f0f0fu;
        q |= ((words(b + 128 + part * 32 + h) >> (k * 2)) & 0x03030303u) << 4;
    }
    half4x4 r;
    for (int i = 0; i < 4; i++) r[i] = half4(float4(as_type<uchar4>(q[i])) * scale + base);
    return r;
}

// ---- y = x * W^T ----

struct MatMul {
    uint inp, out, n, row_bytes;
    uint gather; // rows of x are picked by ids
};

constant int ROWS = 64, TOKS = 32, STEP = 32;

kernel void mul_mm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                   device const uint *ids [[buffer(2)]], device float *y [[buffer(3)]],
                   constant MatMul &a [[buffer(4)]], threadgroup half *wt [[threadgroup(0)]],
                   threadgroup half *xt [[threadgroup(1)]], threadgroup float *yt [[threadgroup(2)]],
                   uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tok0 = tg.x * TOKS, row0 = tg.y * ROWS;
    // Clamping keeps partial tiles inside the buffers; surplus results are not written.
    device const uchar *row = w + min(row0 + t / 2, a.out - 1) * a.row_bytes;
    const uint tok = min(tok0 + t / 4, a.n - 1);
    device const float *src = x + (a.gather ? ids[tok] : tok) * a.inp + (t % 4) * 8;

    // Four simdgroups split the 32 x 64 result into quadrants of 2 x 4 fragments.
    const int tq = (sg / 2) * 2, rq = (sg % 2) * 4;
    simdgroup_float8x8 acc[8];
    for (int i = 0; i < 8; i++) acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k = 0; k < a.inp; k += STEP) {
        const half4x4 v = weights16(row, k + (t % 2) * 16);
        const half4 x0 = half4(float4(*(device const packed_float4 *)(src + k)));
        const half4 x1 = half4(float4(*(device const packed_float4 *)(src + k + 4)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup half4 *wo = (threadgroup half4 *)(wt + (t / 2) * STEP + (t % 2) * 16);
        for (int i = 0; i < 4; i++) wo[i] = v[i];
        threadgroup half4 *xo = (threadgroup half4 *)(xt + (t / 4) * STEP + (t % 4) * 8);
        xo[0] = x0;
        xo[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int c = 0; c < STEP / 8; c++) {
            simdgroup_half8x8 mx[2], mw[4];
            for (int i = 0; i < 2; i++) simdgroup_load(mx[i], xt + (tq + i) * 8 * STEP + c * 8, STEP);
            for (int i = 0; i < 4; i++) simdgroup_load(mw[i], wt + (rq + i) * 8 * STEP + c * 8, STEP, 0, true);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i * 4 + j], mx[i], mw[j], acc[i * 4 + j]);
        }
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++)
            simdgroup_store(acc[i * 4 + j], yt + (tq + i) * 8 * ROWS + (rq + j) * 8, ROWS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = t; i < ROWS * TOKS; i += 128) {
        const uint r = row0 + i % ROWS, k = tok0 + i / ROWS;
        if (r < a.out && k < a.n) y[k * a.out + r] = yt[i];
    }
}

// g = silu(g) * u (KIND 0), gelu(g) * u (KIND 1) or the clipped variant of gpt-oss (KIND 2)
kernel void glu(device float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                device const float *gb [[buffer(2)]], device const float *ub [[buffer(3)]],
                constant uint &width [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float v = g[i], w = u[i];
    if (width > 0) {
        v += gb[i % width];
        w += ub[i % width];
    }
    if (KIND == 1) g[i] = 0.5f * v * (1.0f + tanh(clamp(0.7978846f * (v + 0.044715f * v * v * v), -20.0f, 20.0f))) * w;
    else if (KIND == 2) {
        v = min(v, 7.0f);
        g[i] = v / (1.0f + exp(-1.702f * v)) * (clamp(w, -7.0f, 7.0f) + 1.0f);
    } else g[i] = v / (1.0f + exp(-v)) * w;
}

// ---- causal attention with shared key/value heads ----

struct Attention {
    uint heads, share, ctx, pos, n, window, sinks;
};

// Copy rows from .. from+32 of width HD into a tile; rows past `end` become zero.
template <typename S>
inline void load_tile(threadgroup half *dst, device const S *src, uint stride, uint from, uint end, ushort t) {
    const uint r = t / 4;
    for (int c = (t % 4) * (HD / 4); c < (t % 4 + 1) * (HD / 4); c++)
        dst[r * HD + c] = from + r < end ? half(src[(from + r) * stride + c]) : 0.0h;
}

constant uint QUERIES = 64, KEYS = 32;

kernel void attention(device const float *q [[buffer(0)]], device const half *keys [[buffer(1)]],
                      device const half *values [[buffer(2)]], device float *out [[buffer(3)]],
                      constant Attention &a [[buffer(4)]], constant float *sinks [[buffer(5)]], threadgroup half *kv [[threadgroup(0)]],
                      threadgroup float *sc [[threadgroup(1)]], threadgroup float *tmp [[threadgroup(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint first = tg.x * QUERIES, head = tg.y, end = a.pos + a.n;
    keys += ulong(head / a.share) * a.ctx * HD;
    values += ulong(head / a.share) * a.ctx * HD;
    constexpr int frags = HD / 8;

    // Each simdgroup owns 16 queries as two fragments, so that every key and value fragment it
    // loads is used twice. Within a fragment, each quad of threads owns one query.
    // Q and O exceed the registers, so the loops below visit each fragment once per tile.
    simdgroup_half8x8 Q[2][16];
    simdgroup_float8x8 O[2][16];
    for (uint part = 0; part < 2; part++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile(kv, q + head * HD, a.heads * HD, first + part * 32, a.n, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg / 2 == part)
            for (int i = 0; i < 2; i++)
                for (int d = 0; d < frags; d++) simdgroup_load(Q[i][d], kv + ((sg % 2) * 16 + i * 8) * HD + d * 8, HD);
    }
    for (int i = 0; i < 2; i++)
        for (int d = 0; d < frags; d++) O[i][d] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const uint r = lane / 4, c0 = (lane % 4) * 8; // this thread's query, and first of 8 keys
    threadgroup float *mine = sc + sg * 16 * KEYS, *D = tmp + sg * 64;
    const float scale = 1.0f / sqrt(float(HD)), none = -1e30f;
    // A sink takes part like a key at the start whose value is zero.
    float2 top = a.sinks ? sinks[head] : none, sum = a.sinks ? 1.0f : 0.0f;

    for (uint b = 0; b < min(a.pos + first + QUERIES, end); b += KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile(kv, keys, HD, b, end, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 S[2][4];
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 4; k++) S[i][k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (int d = 0; d < frags; d++) {
            const simdgroup_half8x8 qd[2] = {Q[0][d], Q[1][d]};
            for (int k = 0; k < 4; k++) {
                simdgroup_half8x8 K;
                simdgroup_load(K, kv + k * 8 * HD + d * 8, HD, 0, true);
                for (int i = 0; i < 2; i++) simdgroup_multiply_accumulate(S[i][k], qd[i], K, S[i][k]);
            }
        }
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 4; k++) simdgroup_store(S[i][k], mine + i * 8 * KEYS + k * 8, KEYS);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax over everything seen so far: rescale earlier sums whenever the maximum grows.
        float2 keep;
        for (uint i = 0; i < 2; i++) {
            const uint me = a.pos + first + sg * 16 + i * 8 + r;
            threadgroup float *row = mine + (i * 8 + r) * KEYS + c0;
            float s[8], m = none;
            for (uint c = 0; c < 8; c++) {
                const uint key = b + c0 + c;
                s[c] = key <= me && key + a.window > me ? row[c] * scale : none;
                m = max(m, s[c]);
            }
            const float now = max(top[i], quad_max(m));
            keep[i] = top[i] > none ? exp(max(top[i] - now, -100.0f)) : 0.0f;
            float part = 0.0f;
            for (uint c = 0; c < 8; c++) {
                const float p = s[c] > none ? exp(s[c] - now) : 0.0f;
                row[c] = p;
                part += p;
            }
            sum[i] = sum[i] * keep[i] + quad_sum(part);
            top[i] = now;
        }
        simdgroup_float8x8 M[2];
        bool2 grew = false;
        for (int i = 0; i < 2 && b > 0; i++) {
            grew[i] = simd_any(keep[i] < 1.0f);
            if (!grew[i]) continue;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = lane % 4; c < 8; c += 4) D[r * 8 + c] = c == r ? keep[i] : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(M[i], D, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        load_tile(kv, values, HD, b, end, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 P[2][4];
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 4; k++) simdgroup_load(P[i][k], mine + i * 8 * KEYS + k * 8, KEYS);
        for (int d = 0; d < frags; d++) {
            simdgroup_float8x8 o[2] = {O[0][d], O[1][d]};
            for (int i = 0; i < 2; i++)
                if (grew[i]) simdgroup_multiply(o[i], M[i], simdgroup_float8x8(o[i]));
            for (int k = 0; k < 4; k++) {
                simdgroup_half8x8 V;
                simdgroup_load(V, kv + k * 8 * HD + d * 8, HD);
                for (int i = 0; i < 2; i++) simdgroup_multiply_accumulate(o[i], P[i][k], V, o[i]);
            }
            for (int i = 0; i < 2; i++) O[i][d] = o[i];
        }
    }
    for (uint i = 0; i < 2; i++) {
        const uint token = first + sg * 16 + i * 8 + r;
        for (int d = 0; d < frags; d++) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(O[i][d], D, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (token < a.n)
                for (uint c = lane % 4; c < 8; c += 4) out[(token * a.heads + head) * HD + d * 8 + c] = D[r * 8 + c] / sum[i];
        }
    }
}
