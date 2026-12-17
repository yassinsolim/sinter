// src/gpu/metal/kernels/qsa.metal
// Qwen4-35B-A3B Query-Sparse Attention (QSA) decode kernels (10 of 40 layers):
//   - Q/K/V paged KV cache append (FP16 KV cache first; NVFP4 KV cache next)
//   - GQA decode attention (16 Q heads, 2 KV heads, head_dim = 256, sigmoid output gate)
#include "common.metal"
using namespace metal;
struct QsaDecodeParams {
    uint n_q_heads;     // 16
    uint n_kv_heads;    // 2
    uint head_dim;      // 256
    uint seq_len;       // number of valid KV positions [0, seq_len)
    float scale;        // 1.0f / sqrt(head_dim)
};

// Append single-token K, V [n_kv_heads, head_dim] into FP16 KV cache [max_seq, n_kv_heads, head_dim] at pos.
kernel void kv_append_f16(
    device const float* k_in   [[buffer(0)]],
    device const float* v_in   [[buffer(1)]],
    device half*        k_dst  [[buffer(2)]],
    device half*        v_dst  [[buffer(3)]],
    constant uint&      pos    [[buffer(4)]],
    constant uint&      kv_dim [[buffer(5)]],  // n_kv_heads * head_dim
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= kv_dim) return;
    const ulong off = ulong(pos) * ulong(kv_dim) + ulong(gid);
    k_dst[off] = half(k_in[gid]);
    v_dst[off] = half(v_in[gid]);
}

// Single-token GQA decode attention with online softmax + sigmoid output gate.
// Dispatch: grid = (n_q_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// Each thread owns 1 output dimension d = tid (0..255) for its query head h = tgid.
kernel void qsa_decode_attn_f16kv(
    device const float*  q_in     [[buffer(0)]],  // [n_q_heads, head_dim]
    device const half*   k_cache  [[buffer(1)]],  // [max_seq, n_kv_heads, head_dim]
    device const half*   v_cache  [[buffer(2)]],  // [max_seq, n_kv_heads, head_dim]
    device const float*  gate_in  [[buffer(3)]],  // [n_q_heads, head_dim] (sigmoid gate)
    device float*        out      [[buffer(4)]],  // [n_q_heads, head_dim]
    constant QsaDecodeParams& p   [[buffer(5)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    if (h >= p.n_q_heads || tid >= p.head_dim) return;

    const uint group_size = p.n_q_heads / p.n_kv_heads;
    const uint kvh = h / group_size;
    const ulong kv_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    const ulong kv_head_off = ulong(kvh) * ulong(p.head_dim) + ulong(tid);

    const float q_d = q_in[ulong(h) * ulong(p.head_dim) + ulong(tid)];
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    threadgroup float sg_sum[8];

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = ulong(t) * kv_stride + kv_head_off;
        const float k_d = float(k_cache[idx]);
        const float v_d = float(v_cache[idx]);

        // Cooperative dot(q, k_t) across 256 threads (8 simdgroups)
        float part = simd_sum(q_d * k_d);
        if (lane == 0u) sg_sum[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint s = 0u; s < 8u; ++s) score += sg_sum[s];
        score *= p.scale;

        // Online softmax update
        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        acc_d = fma(acc_d, alpha, w * v_d);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float attn_d = (l_sum > 0.0f) ? (acc_d / l_sum) : 0.0f;
    const float g_d = gate_in[ulong(h) * ulong(p.head_dim) + ulong(tid)];
    const float sig = 1.0f / (1.0f + exp(-g_d));
    out[ulong(h) * ulong(p.head_dim) + ulong(tid)] = attn_d * sig;
}

// -----------------------------------------------------------------------------
// NVFP4 4-bit KV cache (matches basalt/include/basalt/kernels/kv_fp4.cuh):
// Each 256-dim head row is 144 bytes: 128 E2M1 code bytes (2 vals/byte) + 16 UE4M3 scales (1 per 16 vals).
// Keys are rotated by the orthonormal 256-point Hadamard transform before quantization; queries are
// rotated identically at decode time so dot(H*q, H*k) == dot(q, k) with much lower quantization error!
// -----------------------------------------------------------------------------
inline uint kv4_e2m1_encode(float v) {
    const float a = fabs(v);
    uint m;
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return m | ((as_type<uint>(v) >> 31) << 3);
}

// Encode positive float into UE4M3 (E4M3FN, bias 7, 4 exp bits, 3 man bits, ties-to-even,
// saturated at 448.0 = 0x7E; matches __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)).
inline uchar kv4_ue4m3_encode(float v) {
    if (!(v > 0.0f)) return uchar(0u);
    if (v >= 448.0f) return uchar(0x7Eu);
    // Subnormal regime: values < 2^-6 (0.015625f), step = 2^-9 (1/512).
    // rint() uses round-to-nearest-ties-to-even; sub == 8 cleanly crosses into normal 0x08 (2^-6).
    if (v < 0.015625f) {
        const uint sub = uint(rint(v * 512.0f));
        return uchar(sub);  // 0..8 (0x08 is exp=1, man=0 = 2^-6)
    }
    const uint bits = as_type<uint>(v);
    uint exp = ((bits >> 23) & 0xFFu) - 127u + 7u;  // 1..15
    uint man = (bits >> 20) & 0x7u;
    const uint rem = bits & 0xFFFFFu;               // lower 20 mantissa bits; half-ulp = 0x80000
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
        man += 1u;
        if (man == 8u) { man = 0u; exp += 1u; }
    }
    if (exp > 15u || (exp == 15u && man >= 7u)) return uchar(0x7Eu);
    return uchar((exp << 3) | man);
}

inline float kv4_hadamard256(float y, threadgroup float* xs, uint d) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xs[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 256u; h <<= 1) {
        const float a = xs[d];
        const float b = xs[d ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xs[d] = (d & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return xs[d] * 0.0625f;
}

// Append 1 token of K (Hadamard-rotated) and V into NVFP4 KV cache.
// Dispatch: grid = (n_kv_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// Cache layout: [max_seq, n_kv_heads, 144] bytes (128 code bytes + 16 scale bytes).
kernel void kv_append_fp4(
    device const float* k_in    [[buffer(0)]],  // [n_kv_heads, 256]
    device const float* v_in    [[buffer(1)]],  // [n_kv_heads, 256]
    device uchar*       k_dst   [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device uchar*       v_dst   [[buffer(3)]],  // [max_seq, n_kv_heads, 144]
    constant uint&      pos     [[buffer(4)]],
    constant uint&      n_kvh   [[buffer(5)]],
    uint kvh                    [[threadgroup_position_in_grid]],
    uint d                      [[thread_index_in_threadgroup]])
{
    if (kvh >= n_kvh || d >= 256u) return;
    threadgroup float xs[256];
    threadgroup uchar codes_sh[256];

    const ulong row_off = (ulong(pos) * ulong(n_kvh) + ulong(kvh)) * 144ul;
    const uint grp = d >> 4;  // 0..15 (16 values per group)

    // 1. Key: Hadamard-256 rotate -> per-16 group amax -> UE4M3 scale -> E2M1 codes
    const float kr = kv4_hadamard256(k_in[ulong(kvh) * 256ul + d], xs, d);
    xs[d] = fabs(kr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_k = 0.0f;
    for (uint i = 0u; i < 16u; ++i) amax_k = max(amax_k, xs[grp * 16u + i]);
    const uchar sc_kb = kv4_ue4m3_encode(max(amax_k, 6.0f * 0.001953125f) / 6.0f);
    const float sc_k  = decode_ue4m3(sc_kb);
    codes_sh[d] = uchar(kv4_e2m1_encode(clamp(kr / sc_k, -6.0f, 6.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 128u) k_dst[row_off + d] = codes_sh[2u * d] | (codes_sh[2u * d + 1u] << 4);
    if (d < 16u && (d == grp)) {}  // handled below
    if ((d & 15u) == 0u) k_dst[row_off + 128ul + grp] = sc_kb;

    // 2. Value: direct per-16 group quantization (no Hadamard needed)
    const float vr = v_in[ulong(kvh) * 256ul + d];
    xs[d] = fabs(vr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_v = 0.0f;
    for (uint i = 0u; i < 16u; ++i) amax_v = max(amax_v, xs[grp * 16u + i]);
    const uchar sc_vb = kv4_ue4m3_encode(max(amax_v, 6.0f * 0.001953125f) / 6.0f);
    const float sc_v  = decode_ue4m3(sc_vb);
    codes_sh[d] = uchar(kv4_e2m1_encode(clamp(vr / sc_v, -6.0f, 6.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 128u) v_dst[row_off + d] = codes_sh[2u * d] | (codes_sh[2u * d + 1u] << 4);
    if ((d & 15u) == 0u) v_dst[row_off + 128ul + grp] = sc_vb;
}

// Single-token GQA decode attention over NVFP4 KV cache (3.55x smaller than FP16 KV!).
// Dispatch: grid = (n_q_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qsa_decode_attn_fp4kv(
    device const float*  q_in     [[buffer(0)]],  // [n_q_heads, 256]
    device const uchar*  k_cache  [[buffer(1)]],  // [max_seq, n_kv_heads, 144]
    device const uchar*  v_cache  [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device const float*  gate_in  [[buffer(3)]],  // [n_q_heads, 256]
    device float*        out      [[buffer(4)]],  // [n_q_heads, 256]
    constant QsaDecodeParams& p   [[buffer(5)]],
    uint h                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    if (h >= p.n_q_heads || tid >= 256u) return;

    threadgroup float xs[256];
    threadgroup float sg_sum[8];

    // Rotate Q by the same orthonormal Hadamard-256 so dot(H*q, H*k) == dot(q, k)
    const float q_d = kv4_hadamard256(q_in[ulong(h) * 256ul + tid], xs, tid);

    const uint group_size = p.n_q_heads / p.n_kv_heads;
    const uint kvh = h / group_size;
    const uint grp = tid >> 4;
    const uint byte_idx = tid >> 1;
    const uint shift = (tid & 1u) << 2;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong row_off = (ulong(t) * ulong(p.n_kv_heads) + ulong(kvh)) * 144ul;
        const float sc_k = decode_ue4m3(k_cache[row_off + 128ul + grp]);
        const float k_d  = decode_e2m1((uint(k_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_k;

        const float sc_v = decode_ue4m3(v_cache[row_off + 128ul + grp]);
        const float v_d  = decode_e2m1((uint(v_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_v;

        float part = simd_sum(q_d * k_d);
        if (lane == 0u) sg_sum[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint s = 0u; s < 8u; ++s) score += sg_sum[s];
        score *= p.scale;

        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        acc_d = fma(acc_d, alpha, w * v_d);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float attn_d = (l_sum > 0.0f) ? (acc_d / l_sum) : 0.0f;
    const float g_d = gate_in[ulong(h) * 256ul + tid];
    const float sig = 1.0f / (1.0f + exp(-g_d));
    out[ulong(h) * 256ul + tid] = attn_d * sig;
}

// -----------------------------------------------------------------------------
// Qwen4-35B-A3B Query-Sparse Attention (QSA) Indexer (matches native_qsa_indexer_body.inc
// and qsa_select_scores.cuh verbatim):
//   - idx_dim = 128, idx_heads = 4, idx_block (R) = 4, idx_top_k = 2048, n_rot = 64
//   - selection width = min(n_kv, idx_top_k + R - 1) = min(n_kv, 2051)
//   - Below <= 2051 tokens, selection is identity [0..n_kv-1].
//   - Beyond 2051 tokens, only the top-2051 cells (by block score, ties to lowest index,
//     incomplete tail boosted by +1e9f, returned in ascending cell order) are attended!
// -----------------------------------------------------------------------------
struct QsaIdxAppendParams {
    uint pos;
    float eps;
};

// Append 1 raw indexer key [128] (rounded through F16 like upstream SET_ROWS/GET_ROWS).
// At pos == 0: pools 4x incoming -> RMSNorm -> gamma -> RoPE(0) -> dead[128] and pooled[0].
// At pos % 4 == 3: pools (tail[0]+tail[1]+tail[2]+incoming)*0.25 -> RMSNorm -> gamma -> RoPE(4*b) -> pooled[b],
//                  and copies dead -> pooled[b+1].
// Dispatch: grid = (1, 1, 1), tg = (128, 1, 1).
kernel void qsa_indexer_append_f32(
    device const float* raw     [[buffer(0)]],  // [128]
    device const float* gamma   [[buffer(1)]],  // [128] indexer.k_norm.weight
    device const float* cos_tab [[buffer(2)]],  // [max_seq, 32]
    device const float* sin_tab [[buffer(3)]],  // [max_seq, 32]
    device float*       tail    [[buffer(4)]],  // [3, 128]
    device float*       dead    [[buffer(5)]],  // [128]
    device float*       pooled  [[buffer(6)]],  // [max_blocks, 128]
    constant QsaIdxAppendParams& p [[buffer(7)]],
    uint d                      [[thread_index_in_threadgroup]])
{
    if (d >= 128u) return;
    const uint pos  = p.pos;
    const uint slot = pos & 3u;
    const float incoming = float(half(raw[d]));
    if (slot < 3u) tail[slot * 128u + d] = incoming;
    if (pos != 0u && slot != 3u) return;

    threadgroup float vals[128];
    threadgroup float sg_sum[4];

    float sum = (pos == 0u) ? incoming : tail[d];
    for (uint j = 1u; j < 4u; ++j) {
        sum += (pos == 0u || j == 3u) ? incoming : tail[j * 128u + d];
    }
    const float mean = sum * 0.25f;

    float sq = simd_sum(mean * mean);
    if ((d & 31u) == 0u) sg_sum[d >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ss = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
    const float scale = rsqrt(ss / 128.0f + p.eps);
    vals[d] = scale * mean * gamma[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = pos >> 2;
    const uint rope_pos = (pos == 0u) ? 0u : (4u * b);
    float y = vals[d];
    if (d < 64u) {
        const uint pair = d & 31u;
        const float c = cos_tab[ulong(rope_pos) * 32ul + pair];
        const float s = sin_tab[ulong(rope_pos) * 32ul + pair];
        const float a = vals[pair];
        const float z = vals[pair + 32u];
        y = (d < 32u) ? (a * c - z * s) : (a * s + z * c);
    }
    pooled[ulong(b) * 128ul + d] = y;
    if (pos == 0u) dead[d] = y;
    else pooled[ulong(b + 1u) * 128ul + d] = dead[d];
}

struct QsaIdxScoreParams {
    uint n_kv;    // pos + 1
    uint n_bid;   // n_kv / 4
    uint width;   // min(n_kv, 2051)
};

// Score all blocks b in [0, n_bid]: score(b) = sum_{h=0..3} relu(dot(q_idx[h], key[b]))
// where key[n_bid] = dead and if (n_kv % 4 != 0) score(n_bid) += 1e9f.
// Dispatch: grid = ((n_bid + 1 + 3) / 4, 1, 1), tg = (128, 1, 1) (1 simdgroup per block).
kernel void qsa_block_scores_f32(
    device const float*  pooled [[buffer(0)]],  // [max_blocks, 128]
    device const float*  dead   [[buffer(1)]],  // [128]
    device const float*  q_idx  [[buffer(2)]],  // [4, 128]
    device float*        scores [[buffer(3)]],  // [max_blocks]
    constant QsaIdxScoreParams& p [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    const uint b = tgid * 4u + sgid;
    if (b > p.n_bid) return;
    device const float4* k4 = (device const float4*)((b == p.n_bid) ? dead : (pooled + ulong(b) * 128ul));
    const float4 kv = k4[lane];
    float score = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        device const float4* q4 = (device const float4*)(q_idx + ulong(h) * 128ul);
        const float d = simd_sum(dot(kv, q4[lane]));
        score += (d > 0.0f) ? d : 0.0f;
    }
    if (lane == 0u) {
        if (b == p.n_bid && (p.n_kv & 3u) != 0u) score += 1e9f;
        scores[b] = score;
    }
}

// Order-preserving uint32 key for IEEE-754 float (matches qsa_select_common.cuh::order_key).
inline uint f32_order_key(float x) {
    const uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact radix top-k block selection returning `width` cell IDs in ascending order,
// ties broken by lowest cell index (matches qsa_select_scores.cuh::block_topk_kernel).
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1).
kernel void qsa_block_topk_f32(
    device const float*   scores [[buffer(0)]],  // [n_bid + 1]
    device int32_t*       ids    [[buffer(1)]],  // [width]
    constant QsaIdxScoreParams& p [[buffer(2)]],
    uint t                       [[thread_index_in_threadgroup]])
{
    if (p.n_kv <= p.width) {
        for (uint j = t; j < p.n_kv; j += 256u) ids[j] = int32_t(j);
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint s_gt[256], s_eq[256];
    threadgroup uint s_digit, s_above;

    const uint nb  = p.n_bid + 1u;
    const uint per = (nb + 255u) / 256u;
    const uint b0  = t * per;
    const uint b1  = min(b0 + per, nb);

    uint prefix = 0u;
    uint above  = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        for (uint b = b0; b < b1; ++b) {
            const uint w = (b < p.n_bid) ? 4u : (p.n_kv - p.n_bid * 4u);
            if (w == 0u) continue;
            const uint k = f32_order_key(scores[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint cum = above;
            int d = 255;
            for (; d > 0; --d) {
                const uint cnt = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + cnt >= p.width) break;
                cum += cnt;
            }
            s_digit = uint(d);
            s_above = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (s_digit << uint(shift));
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const uint eq_budget = p.width - above;

    uint gt = 0u, eq = 0u;
    for (uint b = b0; b < b1; ++b) {
        const uint w = (b < p.n_bid) ? 4u : (p.n_kv - p.n_bid * 4u);
        if (w == 0u) continue;
        const uint k = f32_order_key(scores[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_gt[t] = gt;
    s_eq[t] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sums over the 256 threads (computed by thread 0 in ~256 ops)
    if (t == 0u) {
        uint g_acc = 0u, e_acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const uint gv = s_gt[i], ev = s_eq[i];
            s_gt[i] = g_acc;
            s_eq[i] = e_acc;
            g_acc += gv;
            e_acc += ev;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gt_off = s_gt[t];
    uint eq_off = s_eq[t];
    uint out_pos = gt_off + min(eq_off, eq_budget);
    for (uint b = b0; b < b1; ++b) {
        const uint w = (b < p.n_bid) ? 4u : (p.n_kv - p.n_bid * 4u);
        if (w == 0u) continue;
        const uint k = f32_order_key(scores[b]);
        if (k > thr) {
            for (uint j = 0u; j < w; ++j) ids[out_pos++] = int32_t(b * 4u + j);
        } else if (k == thr && eq_off < eq_budget) {
            const uint take = min(w, eq_budget - eq_off);
            for (uint j = 0u; j < take; ++j) ids[out_pos++] = int32_t(b * 4u + j);
            eq_off += w;
        }
    }
}

// Single-token GQA decode attention over NVFP4 KV cache attending ONLY selected cell IDs `ids[0..n_ids)`.
// Dispatch: grid = (n_q_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qsa_decode_attn_fp4kv_sel(
    device const float*   q_in     [[buffer(0)]],  // [n_q_heads, 256]
    device const uchar*   k_cache  [[buffer(1)]],  // [max_seq, n_kv_heads, 144]
    device const uchar*   v_cache  [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device const int32_t* sel_ids  [[buffer(3)]],  // [p.seq_len] selected cell indices
    device const float*   gate_in  [[buffer(4)]],  // [n_q_heads, 256]
    device float*         out      [[buffer(5)]],  // [n_q_heads, 256]
    constant QsaDecodeParams& p    [[buffer(6)]],  // p.seq_len = n_ids (width <= 2051)
    uint h                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    if (h >= p.n_q_heads || tid >= 256u) return;

    threadgroup float xs[256];
    threadgroup float sg_sum[8];

    const float q_d = kv4_hadamard256(q_in[ulong(h) * 256ul + tid], xs, tid);

    const uint group_size = p.n_q_heads / p.n_kv_heads;
    const uint kvh = h / group_size;
    const uint grp = tid >> 4;
    const uint byte_idx = tid >> 1;
    const uint shift = (tid & 1u) << 2;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint i = 0u; i < p.seq_len; ++i) {
        const uint t = uint(sel_ids[i]);
        const ulong row_off = (ulong(t) * ulong(p.n_kv_heads) + ulong(kvh)) * 144ul;
        const float sc_k = decode_ue4m3(k_cache[row_off + 128ul + grp]);
        const float k_d  = decode_e2m1((uint(k_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_k;

        const float sc_v = decode_ue4m3(v_cache[row_off + 128ul + grp]);
        const float v_d  = decode_e2m1((uint(v_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_v;

        float part = simd_sum(q_d * k_d);
        if (lane == 0u) sg_sum[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint s = 0u; s < 8u; ++s) score += sg_sum[s];
        score *= p.scale;

        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        acc_d = fma(acc_d, alpha, w * v_d);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float attn_d = (l_sum > 0.0f) ? (acc_d / l_sum) : 0.0f;
    const float g_d = gate_in[ulong(h) * 256ul + tid];
    const float sig = 1.0f / (1.0f + exp(-g_d));
    out[ulong(h) * 256ul + tid] = attn_d * sig;
}

// =============================================================================
// Batched Query-Sparse Attention (>2051 tokens) for T queries in parallel!
// Eliminates T serial GPU barriers per QSA layer during long-context prefill.
// =============================================================================
struct QsaIdxBatchParams {
    uint T;
    uint pos0;
    uint cap;          // 2051 (idx_top_k + idx_block - 1)
    uint max_blocks;   // stride of scores[t, :]
    uint n_q_heads;
    uint n_kv_heads;
    float scale;
};

// Score all blocks for all T queries in ONE dispatch!
// Dispatch: grid = ((max_n_bid + 1 + 3) / 4, T, 1), tg = (128, 1, 1)
kernel void qsa_block_scores_batch_f32(
    device const float*  pooled [[buffer(0)]],  // [max_blocks, 128]
    device const float*  dead   [[buffer(1)]],  // [128]
    device const float*  q_idx  [[buffer(2)]],  // [T, 4, 128]
    device float*        scores [[buffer(3)]],  // [T, max_blocks]
    constant QsaIdxBatchParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  sgid                  [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
    const uint b  = tgid.x * 4u + sgid;
    const uint qi = tgid.y;
    if (qi >= p.T) return;
    const uint n_kv  = p.pos0 + qi + 1u;
    if (n_kv <= p.cap) return;
    const uint n_bid = n_kv >> 2;
    if (b > n_bid) return;

    device const float4* k4 = (device const float4*)((b == n_bid) ? dead : (pooled + ulong(b) * 128ul));
    const float4 kv = k4[lane];
    device const float* q_base = q_idx + ulong(qi) * 512ul;
    float score = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        device const float4* q4 = (device const float4*)(q_base + ulong(h) * 128ul);
        const float d = simd_sum(dot(kv, q4[lane]));
        score += (d > 0.0f) ? d : 0.0f;
    }
    if (lane == 0u) {
        if (b == n_bid && (n_kv & 3u) != 0u) score += 1e9f;
        scores[ulong(qi) * ulong(p.max_blocks) + b] = score;
    }
}

// Exact radix top-k block selection for all T queries in parallel (1 TG per query)!
// Dispatch: grid = (T, 1, 1), tg = (256, 1, 1)
kernel void qsa_block_topk_batch_f32(
    device const float*   scores [[buffer(0)]],  // [T, max_blocks]
    device int32_t*       ids    [[buffer(1)]],  // [T, cap]
    constant QsaIdxBatchParams& p [[buffer(2)]],
    uint qi                      [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]])
{
    if (qi >= p.T) return;
    const uint n_kv  = p.pos0 + qi + 1u;
    const uint width = min(n_kv, p.cap);
    device int32_t* out_ids = ids + ulong(qi) * ulong(p.cap);

    if (n_kv <= width) {
        for (uint j = t; j < n_kv; j += 256u) out_ids[j] = int32_t(j);
        return;
    }

    device const float* sc = scores + ulong(qi) * ulong(p.max_blocks);
    const uint n_bid = n_kv >> 2;

    threadgroup atomic_uint hist[256];
    threadgroup uint s_gt[256], s_eq[256];
    threadgroup uint s_digit, s_above;

    const uint nb  = n_bid + 1u;
    const uint per = (nb + 255u) / 256u;
    const uint b0  = t * per;
    const uint b1  = min(b0 + per, nb);

    uint prefix = 0u;
    uint above  = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        for (uint b = b0; b < b1; ++b) {
            const uint w = (b < n_bid) ? 4u : (n_kv - n_bid * 4u);
            if (w == 0u) continue;
            const uint k = f32_order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) {
                atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint cum = above;
            int d = 255;
            for (; d > 0; --d) {
                const uint cnt = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (cum + cnt >= width) break;
                cum += cnt;
            }
            s_digit = uint(d);
            s_above = cum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (s_digit << uint(shift));
        above = s_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = prefix;
    const uint eq_budget = width - above;

    uint gt = 0u, eq = 0u;
    for (uint b = b0; b < b1; ++b) {
        const uint w = (b < n_bid) ? 4u : (n_kv - n_bid * 4u);
        if (w == 0u) continue;
        const uint k = f32_order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_gt[t] = gt;
    s_eq[t] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0u) {
        uint g_acc = 0u, e_acc = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const uint gv = s_gt[i], ev = s_eq[i];
            s_gt[i] = g_acc;
            s_eq[i] = e_acc;
            g_acc += gv;
            e_acc += ev;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gt_off = s_gt[t];
    uint eq_off = s_eq[t];
    uint out_pos = gt_off + min(eq_off, eq_budget);
    for (uint b = b0; b < b1; ++b) {
        const uint w = (b < n_bid) ? 4u : (n_kv - n_bid * 4u);
        if (w == 0u) continue;
        const uint k = f32_order_key(sc[b]);
        if (k > thr) {
            for (uint j = 0u; j < w; ++j) out_ids[out_pos++] = int32_t(b * 4u + j);
        } else if (k == thr && eq_off < eq_budget) {
            const uint take = min(w, eq_budget - eq_off);
            for (uint j = 0u; j < take; ++j) out_ids[out_pos++] = int32_t(b * 4u + j);
            eq_off += w;
        }
    }
}

// Batched sparse GQA attention for all T queries in parallel!
// Dispatch: grid = (n_q_heads, T, 1), tg = (256, 1, 1)
kernel void qsa_prefill_attn_fp4kv_sel(
    device const float*   q_in     [[buffer(0)]],  // [T, n_q_heads, 256]
    device const uchar*   k_cache  [[buffer(1)]],  // [max_seq, n_kv_heads, 144]
    device const uchar*   v_cache  [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device const int32_t* sel_ids  [[buffer(3)]],  // [T, cap]
    device const float*   gate_in  [[buffer(4)]],  // [T, n_q_heads, 256]
    device float*         out      [[buffer(5)]],  // [T, n_q_heads, 256]
    constant QsaIdxBatchParams& p  [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint  tid                      [[thread_index_in_threadgroup]])
{
    const uint h  = tgid.x;
    const uint qi = tgid.y;
    if (h >= p.n_q_heads || qi >= p.T || tid >= 256u) return;

    threadgroup float xs[256];
    threadgroup float sg_sum[8];

    const ulong q_off = (ulong(qi) * ulong(p.n_q_heads) + ulong(h)) * 256ul + tid;
    const float q_d   = kv4_hadamard256(q_in[q_off], xs, tid);

    const uint n_kv  = p.pos0 + qi + 1u;
    const uint width = min(n_kv, p.cap);
    device const int32_t* my_ids = sel_ids + ulong(qi) * ulong(p.cap);

    const uint group_size = p.n_q_heads / p.n_kv_heads;
    const uint kvh = h / group_size;
    const uint grp = tid >> 4;
    const uint byte_idx = tid >> 1;
    const uint shift = (tid & 1u) << 2;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint i = 0u; i < width; ++i) {
        const uint t = uint(my_ids[i]);
        const ulong row_off = (ulong(t) * ulong(p.n_kv_heads) + ulong(kvh)) * 144ul;
        const float sc_k = decode_ue4m3(k_cache[row_off + 128ul + grp]);
        const float k_d  = decode_e2m1((uint(k_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_k;

        const float sc_v = decode_ue4m3(v_cache[row_off + 128ul + grp]);
        const float v_d  = decode_e2m1((uint(v_cache[row_off + byte_idx]) >> shift) & 0xFu) * sc_v;

        float part = simd_sum(q_d * k_d);
        if (lane == 0u) sg_sum[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint s = 0u; s < 8u; ++s) score += sg_sum[s];
        score *= p.scale;

        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        acc_d = fma(acc_d, alpha, w * v_d);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float attn_d = (l_sum > 0.0f) ? (acc_d / l_sum) : 0.0f;
    const float g_d = gate_in[q_off];
    const float sig = 1.0f / (1.0f + exp(-g_d));
    out[q_off] = attn_d * sig;
}
