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
