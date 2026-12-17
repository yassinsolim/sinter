// src/gpu/metal/kernels/dflash2.metal
// Native Apple Silicon Metal 4 kernels for the DFlash2 5-layer block drafter (block = 8 tokens):
//   - gemm_q8_0_batch_f32: Q8_0 weight [N, K] x F32 activation [M, K] -> F32 [M, N] (4x weight reuse)
//   - rmsnorm_bf16_w_f32:  RMSNorm with BF16 weight vector [cols]
//   - rope_full_f32:       Full-head NeoX RoPE (head_dim = 128, theta = 1e7) on [T, n_heads, 128]
//   - dyn_conv2_f32:       2-tap grouped dynamic convolution along block rows (mode 0 = write, mode 1 = residual add)
//   - df2_kv_ring_append:  Write [T, 2, 128] K/V into circular ring buffer [cap, 2, 128]
//   - df2_gqa_window_attn: Sliding-window causal GQA attention (16 Q heads, 2 KV heads, head_dim = 128)
//   - head_i8_top16_f32:   Fused INT8 LM head top-16 candidate extraction over 248,320 vocab rows (no full logits!)
#include "common.metal"
using namespace metal;

struct Df2GemmParams {
    uint M;  // batch rows (1..64)
    uint N;  // output rows
    uint K;  // input cols (multiple of 32)
};

// 1. Q8_0 Batched GEMM (each block = 34 bytes: 2B f16 scale + 32B int8).
//    1 simdgroup per output row n, processing up to 4 batch rows [m0..m0+3] simultaneously!
//    Dispatch: grid = ((N + 3) / 4, (M + 3) / 4, 1), tg = (128, 1, 1)
kernel void gemm_q8_0_batch_f32(
    device const uchar*  W [[buffer(0)]],  // [N, K/32 * 34]
    device const float*  A [[buffer(1)]],  // [M, K]
    device float*        C [[buffer(2)]],  // [M, N]
    constant Df2GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n  = tgid.x * 4u + sgid;
    const uint m0 = tgid.y * 4u;
    if (n >= p.N || m0 >= p.M) return;

    const uint nb = p.K >> 5;  // K / 32
    const ulong row_bytes = ulong(nb) * 34ul;
    device const uchar* w_row = W + ulong(n) * row_bytes;

    const uint m1 = min(m0 + 1u, p.M - 1u);
    const uint m2 = min(m0 + 2u, p.M - 1u);
    const uint m3 = min(m0 + 3u, p.M - 1u);
    device const float* a0 = A + ulong(m0) * ulong(p.K);
    device const float* a1 = A + ulong(m1) * ulong(p.K);
    device const float* a2 = A + ulong(m2) * ulong(p.K);
    device const float* a3 = A + ulong(m3) * ulong(p.K);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = w_row + ulong(b) * 34ul;
        const float d = float(*(device const half*)blk);
        const float w = float(*(device const char*)(blk + 2u + lane)) * d;
        const uint k = b * 32u + lane;
        s0 = fma(w, a0[k], s0);
        s1 = fma(w, a1[k], s1);
        s2 = fma(w, a2[k], s2);
        s3 = fma(w, a3[k], s3);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);
    if (lane == 0u) {
        C[ulong(m0) * ulong(p.N) + n] = s0;
        if (m0 + 1u < p.M) C[ulong(m0 + 1u) * ulong(p.N) + n] = s1;
        if (m0 + 2u < p.M) C[ulong(m0 + 2u) * ulong(p.N) + n] = s2;
        if (m0 + 3u < p.M) C[ulong(m0 + 3u) * ulong(p.N) + n] = s3;
    }
}

// 2. RMSNorm with BF16 weights [cols]: 1 simdgroup per row, 4 rows/TG.
//    Dispatch: grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1)
struct Df2NormParams {
    uint rows;
    uint cols;
    float eps;
};

kernel void rmsnorm_bf16_w_f32(
    device const float*  x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],  // BF16 [cols]
    device float*        y [[buffer(2)]],
    constant Df2NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;
    device const float* xr = x + ulong(row) * ulong(p.cols);
    device float*       yr = y + ulong(row) * ulong(p.cols);
    float ss = 0.0f;
    for (uint c = lane; c < p.cols; c += 32u) {
        const float v = xr[c];
        ss = fma(v, v, ss);
    }
    const float inv = rsqrt(simd_sum(ss) / float(p.cols) + p.eps);
    for (uint c = lane; c < p.cols; c += 32u) {
        yr[c] = xr[c] * inv * bf16_to_f32(w[c]);
    }
}

// 3. Full-head NeoX RoPE (head_dim = 128, rot = 128) on [T, n_heads, 128]
//    Dispatch: grid = (1, n_heads, T), tg = (64, 1, 1)
struct Df2RopeParams {
    uint T;
    uint n_heads;
    uint head_dim;  // 128
    uint pos0;
    float theta;
};

kernel void df2_rope_f32(
    device float* qk [[buffer(0)]],
    constant Df2RopeParams& p [[buffer(1)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint pair = gid.x;
    const uint h    = gid.y;
    const uint t    = gid.z;
    const uint half_d = p.head_dim >> 1;
    if (pair >= half_d || h >= p.n_heads || t >= p.T) return;
    const float pos  = float(p.pos0 + t);
    const float freq = precise::pow(p.theta, -float(2u * pair) / float(p.head_dim));
    const float ang  = pos * freq;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    const float a = qk[base + pair];
    const float b = qk[base + pair + half_d];
    qk[base + pair]          = a * c - b * s;
    qk[base + pair + half_d] = a * s + b * c;
}

// 4. 2-tap grouped dynamic convolution along block rows (matches dense_ops_attn_prep.cuh::dyn_conv2_kernel):
//    out[t, c] = (base[0, c] + dyn[t, d_off + c/G]) * x[t, c]
//              + (t > 0 ? (base[1, c] + dyn[t, d_off + groups + c/G]) * x[t-1, c] : 0)
//    mode == 0: write out[t, c]; mode == 1: out[t, c] += acc (residual add)
//    Dispatch: grid = ((T * H + 127) / 128, 1, 1), tg = (128, 1, 1)
struct DynConvParams {
    uint T;
    uint H;       // 2048
    uint group;   // 16
    uint ld_dyn;  // 512 = 4 * 128
    uint d_off;   // 0 for prepare, 256 for finish
    uint b_off;   // 0 for prepare, 4096 (2*H) for finish
    uint mode;    // 0 = store, 1 = add
};

kernel void df2_dyn_conv2_f32(
    device const float*  x    [[buffer(0)]],  // [T, H]
    device const float*  dyn  [[buffer(1)]],  // [T, ld_dyn]
    device const ushort* base [[buffer(2)]],  // BF16 [2, 2, H]
    device float*        out  [[buffer(3)]],  // [T, H]
    constant DynConvParams& p [[buffer(4)]],
    uint i                    [[thread_position_in_grid]])
{
    if (i >= p.T * p.H) return;
    const uint t = i / p.H;
    const uint c = i % p.H;
    const uint groups = p.H / p.group;
    const uint g = c / p.group;
    device const float* dr = dyn + ulong(t) * ulong(p.ld_dyn) + p.d_off;
    device const ushort* b0 = base + p.b_off;
    float acc = (bf16_to_f32(b0[c]) + dr[g]) * x[i];
    if (t > 0u) {
        acc += (bf16_to_f32(b0[p.H + c]) + dr[groups + g]) * x[i - p.H];
    }
    if (p.mode == 0u) out[i] = acc;
    else              out[i] += acc;
}

// 5. Append [T, n_kv, head_dim] into circular FP16 ring buffer [cap, n_kv, head_dim]
//    Dispatch: grid = ((T * n_kv * head_dim + 127) / 128, 1, 1), tg = (128, 1, 1)
struct Df2RingParams {
    uint T;
    uint pos0;
    uint cap;
    uint n_kv;
    uint head_dim;
};

kernel void df2_kv_ring_append_f16(
    device const float* k_in  [[buffer(0)]],
    device const float* v_in  [[buffer(1)]],
    device half*        k_dst [[buffer(2)]],
    device half*        v_dst [[buffer(3)]],
    constant Df2RingParams& p [[buffer(4)]],
    uint gid                  [[thread_position_in_grid]])
{
    const uint stride = p.n_kv * p.head_dim;
    if (gid >= p.T * stride) return;
    const uint t   = gid / stride;
    const uint rem = gid % stride;
    const uint slot = (p.pos0 + t) % p.cap;
    const ulong dst = ulong(slot) * ulong(stride) + rem;
    k_dst[dst] = half(k_in[gid]);
    v_dst[dst] = half(v_in[gid]);
}

// 6. Sliding-window causal GQA attention for DFlash2 block [T=8, n_head=16, n_kv=2, head_dim=128]
//    Dispatch: grid = (n_head, T, 1), tg = (128, 1, 1)
struct Df2AttnParams {
    uint T;
    uint pos0;
    uint min_pos;
    uint window;
    uint cap;
    uint n_head;
    uint n_kv;
    uint head_dim;
    float scale;
};

kernel void df2_gqa_window_attn_f32(
    device const float* q_in    [[buffer(0)]],  // [T, n_head, 128]
    device const half*  k_ring  [[buffer(1)]],  // [cap, n_kv, 128]
    device const half*  v_ring  [[buffer(2)]],  // [cap, n_kv, 128]
    device float*       out     [[buffer(3)]],  // [T, n_head, 128]
    constant Df2AttnParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  tid                   [[thread_index_in_threadgroup]])
{
    const uint h  = tgid.x;
    const uint qi = tgid.y;
    if (h >= p.n_head || qi >= p.T || tid >= 128u) return;

    const uint q_pos = p.pos0 + qi;
    const uint lo = (q_pos + 1u > p.window) ? max(p.min_pos, q_pos + 1u - p.window) : p.min_pos;
    const uint hi = q_pos + 1u;  // causal

    const uint kvh = h / (p.n_head / p.n_kv);
    const ulong kv_stride = ulong(p.n_kv) * ulong(p.head_dim);
    const ulong kv_off    = ulong(kvh) * ulong(p.head_dim) + tid;
    const ulong q_off     = (ulong(qi) * ulong(p.n_head) + ulong(h)) * ulong(p.head_dim) + tid;
    const float q_d       = q_in[q_off];

    threadgroup float sg_sum[4];
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint pos = lo; pos < hi; ++pos) {
        const ulong idx = ulong(pos % p.cap) * kv_stride + kv_off;
        const float k_d = float(k_ring[idx]);
        const float v_d = float(v_ring[idx]);

        float part = simd_sum(q_d * k_d);
        if (lane == 0u) sg_sum[sgid] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3]) * p.scale;

        const float m_new = max(m_max, score);
        const float alpha = exp(m_max - m_new);
        const float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        acc_d = fma(acc_d, alpha, w * v_d);
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[q_off] = (l_sum > 0.0f) ? (acc_d / l_sum) : 0.0f;
}

// 7. GPU tap scatter: taps[t, k, d] = mixed[t, d] (eliminates 5 CPU-GPU syncs per verify round!)
//    Dispatch: grid = ((n_embd + 127) / 128, T, 1), tg = (128, 1, 1)
struct Df2TapParams {
    uint T;
    uint n_embd;
    uint slot_k;  // 0..4
};

kernel void df2_copy_tap_f32(
    device const float* mixed [[buffer(0)]],  // [T, n_embd]
    device float*       taps  [[buffer(1)]],  // [T, 5, n_embd]
    constant Df2TapParams& p  [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;
    taps[(ulong(t) * 5ul + ulong(p.slot_k)) * ulong(p.n_embd) + d] = mixed[ulong(t) * ulong(p.n_embd) + d];
}
