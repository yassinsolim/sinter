// src/gpu/metal/kernels/prefill_batch.metal
// Batched prefill kernels for Qwen4-35B-A3B on Apple Silicon Metal 4 (M5 NAX).
// Works alongside gemm_nax_i8_nt (23.8 TOPS INT8 NAX) for all dense_i8 projections.
#include "common.metal"
using namespace metal;

struct BatchGemmParams {
    uint M;  // batch tokens T
    uint N;  // output dim
    uint K;  // input dim
};

// -----------------------------------------------------------------------------
// 1. Per-row FP32 -> INT8 dynamic quantization for M5 NAX gemm_nax_i8_nt:
//    a_scales[m] = max(amax(x[m]) / 127.0f, 1e-8f)
//    x_i8[m, k]  = clamp(rint(x[m, k] / a_scales[m]), -127, 127)
//    Dispatch: grid = (M, 1, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------
struct QuantI8Params {
    uint M;
    uint K;
};

kernel void quantize_f32_to_i8_rows(
    device const float* x        [[buffer(0)]],  // [M, K]
    device int8_t*      x_i8     [[buffer(1)]],  // [M, K]
    device float*       a_scales [[buffer(2)]],  // [M]
    constant QuantI8Params& p    [[buffer(3)]],
    uint m                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float sg_max[8];
    const ulong base = ulong(m) * ulong(p.K);

    float amax = 0.0f;
    for (uint k = tid; k < p.K; k += 256u) {
        amax = max(amax, fabs(x[base + k]));
    }
    amax = simd_max(amax);
    if ((tid & 31u) == 0u) sg_max[tid >> 5] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sg_max[0];
    for (uint s = 1u; s < 8u; ++s) gmax = max(gmax, sg_max[s]);

    const float sc = max(gmax / 127.0f, 1e-8f);
    const float inv = 1.0f / sc;
    if (tid == 0u) a_scales[m] = sc;
    for (uint k = tid; k < p.K; k += 256u) {
        const float q = clamp(rint(x[base + k] * inv), -127.0f, 127.0f);
        x_i8[base + k] = int8_t(int(q));
    }
}

// -----------------------------------------------------------------------------
// 1b. Batched Float-Activation INT8 GEMM (exact parity with gemv_i8_row_f32!):
//     C[m, n] = row_scales[n] * sum_k (float(int8(W[n, k])) * A[m, k])
//     4x weight reuse per simdgroup across tokens [m0..m0+3] with FP32 activations
//     (no INT8 activation quantization error; bit-compatible with step() GEMV!).
//     Dispatch: grid = ((N + 3) / 4, (M + 3) / 4, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_i8_batch_f32(
    device const char4*   W          [[buffer(0)]],  // [N, K/4]
    device const float*   row_scales [[buffer(1)]],  // [N] FP32
    device const float4*  A          [[buffer(2)]],  // [M, K/4]
    device float*         C          [[buffer(3)]],  // [M, N]
    constant BatchGemmParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    const uint n  = tgid.x * 4u + sgid;
    const uint m0 = tgid.y * 4u;
    if (n >= p.N || m0 >= p.M) return;

    const uint K4 = p.K >> 2;
    device const char4* w_row = W + ulong(n) * ulong(K4);

    const uint m1 = min(m0 + 1u, p.M - 1u);
    const uint m2 = min(m0 + 2u, p.M - 1u);
    const uint m3 = min(m0 + 3u, p.M - 1u);
    device const float4* a0 = A + ulong(m0) * ulong(K4);
    device const float4* a1 = A + ulong(m1) * ulong(K4);
    device const float4* a2 = A + ulong(m2) * ulong(K4);
    device const float4* a3 = A + ulong(m3) * ulong(K4);

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    for (uint c = lane; c < K4; c += 32u) {
        const float4 wf = float4(w_row[c]);
        acc0 = fma(wf, a0[c], acc0);
        acc1 = fma(wf, a1[c], acc1);
        acc2 = fma(wf, a2[c], acc2);
        acc3 = fma(wf, a3[c], acc3);
    }
    const float sc = row_scales[n];
    const float s0 = simd_sum(acc0.x + acc0.y + acc0.z + acc0.w) * sc;
    const float s1 = simd_sum(acc1.x + acc1.y + acc1.z + acc1.w) * sc;
    const float s2 = simd_sum(acc2.x + acc2.y + acc2.z + acc2.w) * sc;
    const float s3 = simd_sum(acc3.x + acc3.y + acc3.z + acc3.w) * sc;
    if (lane == 0u) {
        C[ulong(m0) * ulong(p.N) + n] = s0;
        if (m0 + 1u < p.M) C[ulong(m0 + 1u) * ulong(p.N) + n] = s1;
        if (m0 + 2u < p.M) C[ulong(m0 + 2u) * ulong(p.N) + n] = s2;
        if (m0 + 3u < p.M) C[ulong(m0 + 3u) * ulong(p.N) + n] = s3;
    }
}

// -----------------------------------------------------------------------------
// 2. Batched FP8 E4M3 GEMM (hc_fp8 down/up): C[M, N] = A[M, K] * dequant(W_fp8[N, K])^T
//    Each simdgroup computes 1 output row n across 4 tokens [m0..m0+3] simultaneously,
//    reusing every dequantized FP8 weight 4x in registers!
//    Dispatch: grid = ((N + 3) / 4, (M + 3) / 4, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_fp8_batch_f32(
    device const uchar4*  W          [[buffer(0)]],  // [N, K/4]
    device const ushort*  row_scales [[buffer(1)]],  // [N] BF16
    device const float4*  A          [[buffer(2)]],  // [M, K/4]
    device float*         C          [[buffer(3)]],  // [M, N]
    constant BatchGemmParams& p      [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    const uint n  = tgid.x * 4u + sgid;
    const uint m0 = tgid.y * 4u;
    if (n >= p.N || m0 >= p.M) return;

    const uint K4 = p.K >> 2;
    device const uchar4* w_row = W + ulong(n) * ulong(K4);

    const uint m1 = min(m0 + 1u, p.M - 1u);
    const uint m2 = min(m0 + 2u, p.M - 1u);
    const uint m3 = min(m0 + 3u, p.M - 1u);
    device const float4* a0 = A + ulong(m0) * ulong(K4);
    device const float4* a1 = A + ulong(m1) * ulong(K4);
    device const float4* a2 = A + ulong(m2) * ulong(K4);
    device const float4* a3 = A + ulong(m3) * ulong(K4);

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    for (uint c = lane; c < K4; c += 32u) {
        const uchar4 q = w_row[c];
        const float4 wf = float4(decode_fp8_e4m3(q.x), decode_fp8_e4m3(q.y),
                                 decode_fp8_e4m3(q.z), decode_fp8_e4m3(q.w));
        acc0 = fma(wf, a0[c], acc0);
        acc1 = fma(wf, a1[c], acc1);
        acc2 = fma(wf, a2[c], acc2);
        acc3 = fma(wf, a3[c], acc3);
    }
    const float sc = bf16_to_f32(row_scales[n]);
    const float s0 = simd_sum(acc0.x + acc0.y + acc0.z + acc0.w) * sc;
    const float s1 = simd_sum(acc1.x + acc1.y + acc1.z + acc1.w) * sc;
    const float s2 = simd_sum(acc2.x + acc2.y + acc2.z + acc2.w) * sc;
    const float s3 = simd_sum(acc3.x + acc3.y + acc3.z + acc3.w) * sc;
    if (lane == 0u) {
        C[ulong(m0) * ulong(p.N) + n] = s0;
        if (m0 + 1u < p.M) C[ulong(m0 + 1u) * ulong(p.N) + n] = s1;
        if (m0 + 2u < p.M) C[ulong(m0 + 2u) * ulong(p.N) + n] = s2;
        if (m0 + 3u < p.M) C[ulong(m0 + 3u) * ulong(p.N) + n] = s3;
    }
}

// -----------------------------------------------------------------------------
// 3. Batched BF16 GEMM (router, hc_inject, ssm_alpha/beta, indexer q/k, ple_key/value):
//    4x weight reuse per simdgroup across tokens [m0..m0+3].
//    Dispatch: grid = ((N + 3) / 4, (M + 3) / 4, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_bf16_batch_f32(
    device const ushort4* W [[buffer(0)]],  // [N, K/4]
    device const float4*  A [[buffer(1)]],  // [M, K/4]
    device float*         C [[buffer(2)]],  // [M, N]
    constant BatchGemmParams& p [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint  sgid              [[simdgroup_index_in_threadgroup]],
    uint  lane              [[thread_index_in_simdgroup]])
{
    const uint n  = tgid.x * 4u + sgid;
    const uint m0 = tgid.y * 4u;
    if (n >= p.N || m0 >= p.M) return;

    const uint K4 = p.K >> 2;
    device const ushort4* w_row = W + ulong(n) * ulong(K4);

    const uint m1 = min(m0 + 1u, p.M - 1u);
    const uint m2 = min(m0 + 2u, p.M - 1u);
    const uint m3 = min(m0 + 3u, p.M - 1u);
    device const float4* a0 = A + ulong(m0) * ulong(K4);
    device const float4* a1 = A + ulong(m1) * ulong(K4);
    device const float4* a2 = A + ulong(m2) * ulong(K4);
    device const float4* a3 = A + ulong(m3) * ulong(K4);

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    for (uint c = lane; c < K4; c += 32u) {
        const ushort4 q = w_row[c];
        const float4 wf = float4(bf16_to_f32(q.x), bf16_to_f32(q.y),
                                 bf16_to_f32(q.z), bf16_to_f32(q.w));
        acc0 = fma(wf, a0[c], acc0);
        acc1 = fma(wf, a1[c], acc1);
        acc2 = fma(wf, a2[c], acc2);
        acc3 = fma(wf, a3[c], acc3);
    }
    const float s0 = simd_sum(acc0.x + acc0.y + acc0.z + acc0.w);
    const float s1 = simd_sum(acc1.x + acc1.y + acc1.z + acc1.w);
    const float s2 = simd_sum(acc2.x + acc2.y + acc2.z + acc2.w);
    const float s3 = simd_sum(acc3.x + acc3.y + acc3.z + acc3.w);
    if (lane == 0u) {
        C[ulong(m0) * ulong(p.N) + n] = s0;
        if (m0 + 1u < p.M) C[ulong(m0 + 1u) * ulong(p.N) + n] = s1;
        if (m0 + 2u < p.M) C[ulong(m0 + 2u) * ulong(p.N) + n] = s2;
        if (m0 + 3u < p.M) C[ulong(m0 + 3u) * ulong(p.N) + n] = s3;
    }
}

// -----------------------------------------------------------------------------
// 4. Batched Hyper-Connection ops across T tokens:
// -----------------------------------------------------------------------------
struct HcBatchParams {
    uint T;
    uint n_embd;  // 2048
    uint hc;      // 4
    uint hc_lr;   // 256
    float eps;
};

// Dispatch: grid = (hc, T, 1), tg = (256, 1, 1)
kernel void hc_norm_streams_batch_f32(
    device const float* R      [[buffer(0)]],  // [T, hc, n_embd]
    device const float* w_norm [[buffer(1)]],  // [hc, n_embd]
    device float*       xn     [[buffer(2)]],  // [T, hc, n_embd]
    constant HcBatchParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]])
{
    const uint c = tgid.x;
    const uint t = tgid.y;
    if (c >= p.hc || t >= p.T) return;
    threadgroup float sg_buf[8];
    const ulong w_base = ulong(c) * ulong(p.n_embd);
    const ulong r_base = (ulong(t) * ulong(p.hc) + ulong(c)) * ulong(p.n_embd);
    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float v = R[r_base + d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) sg_buf[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
    const float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint d = tid; d < p.n_embd; d += 256u) {
        xn[r_base + d] = R[r_base + d] * inv * w_norm[w_base + d];
    }
}

// Dispatch: grid = ((T * hc_lr + 127) / 128, 1, 1), tg = (128, 1, 1)
kernel void hc_silu_div_batch_f32(
    device float*           lo [[buffer(0)]],
    constant HcBatchParams& p  [[buffer(1)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.T * p.hc_lr) return;
    const float v = lo[gid] / float(p.hc);
    lo[gid] = v / (1.0f + exp(-v));
}

// Dispatch: grid = ((n_embd + 127) / 128, T, 1), tg = (128, 1, 1)
kernel void hc_mix_gate_batch_f32(
    device const float*     xn    [[buffer(0)]],  // [T, hc, n_embd]
    device const float*     up    [[buffer(1)]],  // [T, hc, n_embd]
    device float*           mixed [[buffer(2)]],  // [T, n_embd]
    constant HcBatchParams& p     [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;
    const ulong t_base = ulong(t) * ulong(p.hc) * ulong(p.n_embd);
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        const ulong idx = t_base + ulong(c) * ulong(p.n_embd) + d;
        const float u = up[idx];
        acc += xn[idx] * (1.0f / (1.0f + exp(-u)));
    }
    mixed[ulong(t) * ulong(p.n_embd) + d] = acc / float(p.hc);
}

// Dispatch: grid = ((hc * n_embd + 127) / 128, T, 1), tg = (128, 1, 1)
kernel void hc_write_batch_f32(
    device float*           R   [[buffer(0)]],  // [T, hc, n_embd]
    device const float*     bo  [[buffer(1)]],  // [T, n_embd]
    device const float*     inj [[buffer(2)]],  // [T, hc]
    constant HcBatchParams& p   [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const uint hc_dim = p.hc * p.n_embd;
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= hc_dim || t >= p.T) return;
    const uint c = i / p.n_embd;
    const uint d = i % p.n_embd;
    const float g = 2.0f / (1.0f + exp(-inj[ulong(t) * ulong(p.hc) + c] / float(p.hc)));
    const ulong r_idx = ulong(t) * ulong(hc_dim) + i;
    R[r_idx] = fma(bo[ulong(t) * ulong(p.n_embd) + d], g, R[r_idx]);
}

// -----------------------------------------------------------------------------
// 5. Batched GDN Causal Conv1d + SiLU, AB Epilogue, and Register-Resident Recurrence!
// -----------------------------------------------------------------------------
struct GdnBatchParams {
    uint T;
    uint h_k;      // 16
    uint h_v;      // 32
    uint S;        // 128
    uint C;        // 8192
    float eps;
    int gate_act;
};

// 1 thread per channel c in [0, C): sweeps t=0..T-1 with 3-tap history in registers!
// Dispatch: grid = ((C + 127) / 128, 1, 1), tg = (128, 1, 1)
kernel void gdn_conv1d_silu_batch_f32(
    device const float* qkv       [[buffer(0)]],  // [T, C]
    device const float* conv_w    [[buffer(1)]],  // [C, 4]
    device float*       conv_hist [[buffer(2)]],  // [C, 3]
    device float*       h_out     [[buffer(3)]],  // [T, C]
    constant GdnBatchParams& p    [[buffer(4)]],
    uint c                        [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    device float* hist = conv_hist + ulong(c) * 3ul;
    device const float* w = conv_w + ulong(c) * 4ul;
    float h0 = hist[0], h1 = hist[1], h2 = hist[2];
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (uint t = 0u; t < p.T; ++t) {
        const ulong idx = ulong(t) * ulong(p.C) + c;
        const float x = qkv[idx];
        float val = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
        h_out[idx] = val / (1.0f + exp(-val));
        h0 = h1; h1 = h2; h2 = x;
    }
    hist[0] = h0; hist[1] = h1; hist[2] = h2;
}

// Dispatch: grid = ((T * h_v + 63) / 64, 1, 1), tg = (64, 1, 1)
kernel void gdn_ab_epilogue_batch_f32(
    device const float* alpha [[buffer(0)]],  // [T, h_v]
    device const float* dt    [[buffer(1)]],  // [h_v]
    device const float* ssm_a [[buffer(2)]],  // [h_v]
    device float*       decay [[buffer(3)]],  // [T, h_v]
    device float*       beta  [[buffer(4)]],  // [T, h_v]
    constant GdnBatchParams& p [[buffer(5)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid >= p.T * p.h_v) return;
    const uint h = gid % p.h_v;
    const float v = alpha[gid] + dt[h];
    const float sp = (v > 20.0f) ? v : log(1.0f + exp(v));
    decay[gid] = exp(sp * ssm_a[h]);
    const float b = beta[gid];
    beta[gid] = 1.0f / (1.0f + exp(-b));
}

// Batched GDN recurrence: loads S[0..127, h, tid] ONCE from DRAM into registers,
// advances across all T tokens in registers, and stores S back ONCE! (32x-64x less DRAM traffic!)
// Dispatch: grid = (h_v, 1, 1), tg = (128, 1, 1)
kernel void gdn_recurrence_batch_f32(
    device float*            state [[buffer(0)]],  // [128, h_v, 128]
    device const float*      h_in  [[buffer(1)]],  // [T, C]
    device const float*      decay [[buffer(2)]],  // [T, h_v]
    device const float*      beta  [[buffer(3)]],  // [T, h_v]
    device const float*      z     [[buffer(4)]],  // [T, h_v * 128]
    device const float*      gamma [[buffer(5)]],  // [128]
    device float*            y_out [[buffer(6)]],  // [T, h_v * 128]
    constant GdnBatchParams& p     [[buffer(7)]],
    uint h                         [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    if (h >= p.h_v || tid >= 128u) return;

    const uint hk = h % p.h_k;
    const uint q_off = hk * 128u;
    const uint k_off = (p.h_k + hk) * 128u;
    const uint v_off = (2u * p.h_k + h) * 128u;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float sg_reduce[4];

    const ulong row_stride = ulong(p.h_v) * 128ul;
    device float* col_ptr = state + ulong(h) * 128ul + ulong(tid);

    // Load entire state column S[0..127] into thread-private array once!
    float s_col[128];
    for (uint r = 0u; r < 128u; ++r) s_col[r] = col_ptr[ulong(r) * row_stride];
    const float gam = gamma[tid];

    for (uint t = 0u; t < p.T; ++t) {
        device const float* ht = h_in + ulong(t) * ulong(p.C);
        const float q_raw = ht[q_off + tid];
        const float k_raw = ht[k_off + tid];

        float q2 = simd_sum(q_raw * q_raw);
        if (lane == 0u) sg_reduce[sgid] = q2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_inv = rsqrt(sg_reduce[0] + sg_reduce[1] + sg_reduce[2] + sg_reduce[3] + p.eps);
        q_sh[tid] = q_raw * q_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float k2 = simd_sum(k_raw * k_raw);
        if (lane == 0u) sg_reduce[sgid] = k2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float k_inv = rsqrt(sg_reduce[0] + sg_reduce[1] + sg_reduce[2] + sg_reduce[3] + p.eps);
        k_sh[tid] = k_raw * k_inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = decay[ulong(t) * ulong(p.h_v) + h];
        const float b = beta[ulong(t) * ulong(p.h_v) + h];
        const float v_j = ht[v_off + tid];

        float v_hat = 0.0f;
        for (uint r = 0u; r < 128u; ++r) {
            s_col[r] *= g;
            v_hat = fma(s_col[r], k_sh[r], v_hat);
        }
        const float delta_j = b * (v_j - v_hat);
        float o_j = 0.0f;
        for (uint r = 0u; r < 128u; ++r) {
            s_col[r] = fma(delta_j, k_sh[r], s_col[r]);
            o_j = fma(s_col[r], q_sh[r], o_j);
        }
        o_j *= rsqrt(128.0f);

        float o2 = simd_sum(o_j * o_j);
        if (lane == 0u) sg_reduce[sgid] = o2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float o_inv = rsqrt((sg_reduce[0] + sg_reduce[1] + sg_reduce[2] + sg_reduce[3]) * (1.0f / 128.0f) + p.eps);

        const ulong y_idx = (ulong(t) * ulong(p.h_v) + ulong(h)) * 128ul + ulong(tid);
        const float zv = z[y_idx];
        const float gate_v = (p.gate_act == 0) ? (1.0f / (1.0f + exp(-zv)))
                                               : (zv / (1.0f + exp(-zv)));
        y_out[y_idx] = (o_j * o_inv) * gam * gate_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final state column back to DRAM once!
    for (uint r = 0u; r < 128u; ++r) col_ptr[ulong(r) * row_stride] = s_col[r];
}

// -----------------------------------------------------------------------------
// 6. Batched QSA Split, KV Append (FP4), Indexer Append, and Causal Attention
// -----------------------------------------------------------------------------
struct QsaBatchParams {
    uint T;
    uint pos0;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
    float eps;
};

// Dispatch: grid = ((T * n_q_heads * head_dim + 127) / 128, 1, 1), tg = (128, 1, 1)
kernel void qsa_split_q_gate_batch_f32(
    device const float* q_full [[buffer(0)]],  // [T, n_q_heads, 2 * head_dim]
    device float*       q_out  [[buffer(1)]],  // [T, n_q_heads, head_dim]
    device float*       g_out  [[buffer(2)]],  // [T, n_q_heads, head_dim]
    constant QsaBatchParams& p [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]])
{
    const uint total = p.T * p.n_q_heads * p.head_dim;
    if (gid >= total) return;
    const uint d  = gid % p.head_dim;
    const uint th = gid / p.head_dim;  // t * n_q_heads + h
    const ulong src = ulong(th) * ulong(2u * p.head_dim) + d;
    q_out[gid] = q_full[src];
    g_out[gid] = q_full[src + p.head_dim];
}

// Batch append T raw indexer keys [T, 128] in 1 threadgroup (128 threads).
// Dispatch: grid = (1, 1, 1), tg = (128, 1, 1)
kernel void qsa_indexer_append_batch_f32(
    device const float* raw     [[buffer(0)]],  // [T, 128]
    device const float* gamma   [[buffer(1)]],  // [128]
    device const float* cos_tab [[buffer(2)]],  // [max_seq, 32]
    device const float* sin_tab [[buffer(3)]],  // [max_seq, 32]
    device float*       tail    [[buffer(4)]],  // [3, 128]
    device float*       dead    [[buffer(5)]],  // [128]
    device float*       pooled  [[buffer(6)]],  // [max_blocks, 128]
    constant QsaBatchParams& p  [[buffer(7)]],
    uint d                      [[thread_index_in_threadgroup]])
{
    if (d >= 128u) return;
    threadgroup float vals[128];
    threadgroup float sg_sum[4];
    const float gam = gamma[d];

    for (uint t = 0u; t < p.T; ++t) {
        const uint pos  = p.pos0 + t;
        const uint slot = pos & 3u;
        const float incoming = float(half(raw[ulong(t) * 128ul + d]));
        if (slot < 3u) tail[slot * 128u + d] = incoming;
        if (pos != 0u && slot != 3u) continue;

        float sum = (pos == 0u) ? incoming : tail[d];
        for (uint j = 1u; j < 4u; ++j) {
            sum += (pos == 0u || j == 3u) ? incoming : tail[j * 128u + d];
        }
        const float mean = sum * 0.25f;
        float sq = simd_sum(mean * mean);
        if ((d & 31u) == 0u) sg_sum[d >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float ss = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
        vals[d] = rsqrt(ss / 128.0f + p.eps) * mean * gam;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b = pos >> 2;
        const uint rope_pos = (pos == 0u) ? 0u : (4u * b);
        float y = vals[d];
        if (d < 64u) {
            const uint pair = d & 31u;
            const float c = cos_tab[ulong(rope_pos) * 32ul + pair];
            const float s = sin_tab[ulong(rope_pos) * 32ul + pair];
            const float a = vals[pair], z = vals[pair + 32u];
            y = (d < 32u) ? (a * c - z * s) : (a * s + z * c);
        }
        pooled[ulong(b) * 128ul + d] = y;
        if (pos == 0u) dead[d] = y;
        else pooled[ulong(b + 1u) * 128ul + d] = dead[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Local copies of exact ties-to-even E2M1/UE4M3/Hadamard256 helpers for batched KV append + prefill attn
inline uint pb_e2m1(float v) {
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

inline uchar pb_ue4m3(float v) {
    if (!(v > 0.0f)) return uchar(0u);
    if (v >= 448.0f) return uchar(0x7Eu);
    if (v < 0.015625f) return uchar(uint(rint(v * 512.0f)));
    const uint bits = as_type<uint>(v);
    uint exp = ((bits >> 23) & 0xFFu) - 127u + 7u;
    uint man = (bits >> 20) & 0x7u;
    const uint rem = bits & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
        man += 1u;
        if (man == 8u) { man = 0u; exp += 1u; }
    }
    if (exp > 15u || (exp == 15u && man >= 7u)) return uchar(0x7Eu);
    return uchar((exp << 3) | man);
}

inline float pb_had256(float y, threadgroup float* xs, uint d) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xs[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 256u; h <<= 1) {
        const float a = xs[d], b = xs[d ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        xs[d] = (d & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return xs[d] * 0.0625f;
}

// Batch append T tokens of K (Hadamard-256) and V into NVFP4 KV cache.
// Dispatch: grid = (n_kv_heads, T, 1), tg = (256, 1, 1)
kernel void kv_append_fp4_batch(
    device const float* k_in  [[buffer(0)]],  // [T, n_kv_heads, 256]
    device const float* v_in  [[buffer(1)]],  // [T, n_kv_heads, 256]
    device uchar*       k_dst [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device uchar*       v_dst [[buffer(3)]],  // [max_seq, n_kv_heads, 144]
    constant QsaBatchParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint  d                   [[thread_index_in_threadgroup]])
{
    const uint kvh = tgid.x;
    const uint t   = tgid.y;
    if (kvh >= p.n_kv_heads || t >= p.T || d >= 256u) return;

    threadgroup float xs[256];
    threadgroup uchar codes_sh[256];
    const uint pos = p.pos0 + t;
    const ulong in_off  = (ulong(t) * ulong(p.n_kv_heads) + ulong(kvh)) * 256ul + d;
    const ulong row_off = (ulong(pos) * ulong(p.n_kv_heads) + ulong(kvh)) * 144ul;
    const uint grp = d >> 4;

    const float kr = pb_had256(k_in[in_off], xs, d);
    xs[d] = fabs(kr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_k = 0.0f;
    for (uint i = 0u; i < 16u; ++i) amax_k = max(amax_k, xs[grp * 16u + i]);
    const uchar sc_kb = pb_ue4m3(max(amax_k, 6.0f * 0.001953125f) / 6.0f);
    const float sc_k  = decode_ue4m3(sc_kb);
    codes_sh[d] = uchar(pb_e2m1(clamp(kr / sc_k, -6.0f, 6.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 128u) k_dst[row_off + d] = codes_sh[2u * d] | (codes_sh[2u * d + 1u] << 4);
    if ((d & 15u) == 0u) k_dst[row_off + 128ul + grp] = sc_kb;

    const float vr = v_in[in_off];
    xs[d] = fabs(vr);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_v = 0.0f;
    for (uint i = 0u; i < 16u; ++i) amax_v = max(amax_v, xs[grp * 16u + i]);
    const uchar sc_vb = pb_ue4m3(max(amax_v, 6.0f * 0.001953125f) / 6.0f);
    const float sc_v  = decode_ue4m3(sc_vb);
    codes_sh[d] = uchar(pb_e2m1(clamp(vr / sc_v, -6.0f, 6.0f)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 128u) v_dst[row_off + d] = codes_sh[2u * d] | (codes_sh[2u * d + 1u] << 4);
    if ((d & 15u) == 0u) v_dst[row_off + 128ul + grp] = sc_vb;
}

// Causal batched GQA attention over NVFP4 KV cache for T queries at positions [pos0..pos0+T-1].
// Dispatch: grid = (n_q_heads, T, 1), tg = (256, 1, 1)
kernel void qsa_prefill_attn_fp4kv(
    device const float*   q_in    [[buffer(0)]],  // [T, n_q_heads, 256]
    device const uchar*   k_cache [[buffer(1)]],  // [max_seq, n_kv_heads, 144]
    device const uchar*   v_cache [[buffer(2)]],  // [max_seq, n_kv_heads, 144]
    device const float*   gate_in [[buffer(3)]],  // [T, n_q_heads, 256]
    device float*         out     [[buffer(4)]],  // [T, n_q_heads, 256]
    constant QsaBatchParams& p    [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    const uint h = tgid.x;
    const uint qi = tgid.y;
    if (h >= p.n_q_heads || qi >= p.T || tid >= 256u) return;

    threadgroup float xs[256];
    threadgroup float sg_sum[8];

    const ulong q_off = (ulong(qi) * ulong(p.n_q_heads) + ulong(h)) * 256ul + tid;
    const float q_d = pb_had256(q_in[q_off], xs, tid);

    const uint group_size = p.n_q_heads / p.n_kv_heads;
    const uint kvh = h / group_size;
    const uint grp = tid >> 4;
    const uint byte_idx = tid >> 1;
    const uint shift = (tid & 1u) << 2;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;
    const uint seq_len = p.pos0 + qi + 1u;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc_d = 0.0f;

    for (uint t = 0u; t < seq_len; ++t) {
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
    out[q_off] = attn_d / (1.0f + exp(-g_d));
}

// -----------------------------------------------------------------------------
// 7. Batched Router Top-K, MoE Combine, and PLE Layer-1 Postops
// -----------------------------------------------------------------------------
struct RouterBatchParams {
    uint T;
    uint n_experts;
    uint top_k;
    uint norm_topk;
};

// Dispatch: grid = (T, 1, 1), tg = (256, 1, 1)
kernel void moe_router_topk_batch_f32(
    device const float* logits  [[buffer(0)]],  // [T, n_experts]
    device int32_t*     top_ids [[buffer(1)]],  // [T, top_k]
    device float*       top_w   [[buffer(2)]],  // [T, top_k]
    constant RouterBatchParams& p [[buffer(3)]],
    uint t                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float probs[256];
    threadgroup float sg_buf[8];
    threadgroup float scalars[2];

    const ulong base = ulong(t) * ulong(p.n_experts);
    const float v = (tid < p.n_experts) ? logits[base + tid] : -INFINITY;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    float m = simd_max(v);
    if (lane == 0u) sg_buf[sgid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gmax = sg_buf[0];
        for (uint s = 1u; s < 8u; ++s) gmax = max(gmax, sg_buf[s]);
        scalars[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ex = (tid < p.n_experts) ? exp(v - scalars[0]) : 0.0f;
    float s = simd_sum(ex);
    if (lane == 0u) sg_buf[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gsum = 0.0f;
        for (uint i = 0u; i < 8u; ++i) gsum += sg_buf[i];
        scalars[1] = 1.0f / max(gsum, 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    probs[tid] = ex * scalars[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        device int32_t* ids_t = top_ids + ulong(t) * ulong(p.top_k);
        device float*   w_t   = top_w   + ulong(t) * ulong(p.top_k);
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_v = -1.0f;
            int32_t best_i = 0;
            for (uint e = 0u; e < p.n_experts; ++e) {
                if (probs[e] > best_v) { best_v = probs[e]; best_i = int32_t(e); }
            }
            ids_t[k] = best_i;
            w_t[k]   = best_v;
            w_sum   += best_v;
            probs[best_i] = -2.0f;
        }
        if (p.norm_topk != 0u && w_sum > 0.0f) {
            const float inv = 1.0f / w_sum;
            for (uint k = 0u; k < p.top_k; ++k) w_t[k] *= inv;
        }
    }
}

struct MoeCombineBatchParams {
    uint T;
    uint n_embd;
    uint k;
};

// Dispatch: grid = ((n_embd + 127) / 128, T, 1), tg = (128, 1, 1)
kernel void moe_combine_batch_f32(
    device const float* parts   [[buffer(0)]],  // [T, k, n_embd]
    device const float* w       [[buffer(1)]],  // [T, k]
    device const float* shared  [[buffer(2)]],  // [T, n_embd]
    device const float* sh_gate [[buffer(3)]],  // [T]
    device float*       out     [[buffer(4)]],  // [T, n_embd]
    constant MoeCombineBatchParams& p [[buffer(5)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.n_embd || t >= p.T) return;
    float acc = 0.0f;
    for (uint e = 0u; e < p.k; ++e) {
        acc = fma(w[ulong(t) * ulong(p.k) + e],
                  parts[(ulong(t) * ulong(p.k) + ulong(e)) * ulong(p.n_embd) + d], acc);
    }
    const float sg = 1.0f / (1.0f + exp(-sh_gate[t]));
    out[ulong(t) * ulong(p.n_embd) + d] = fma(shared[ulong(t) * ulong(p.n_embd) + d], sg, acc);
}

// Batched PLE Gate: grid = (hc, T, 1), tg = (256, 1, 1)
kernel void ple_gate_batch_f32(
    device const float* key  [[buffer(0)]],  // [T, hc, n_embd]
    device const float* R    [[buffer(1)]],  // [T, hc, n_embd]
    device const float* w_nk [[buffer(2)]],  // [hc, n_embd]
    device const float* w_nq [[buffer(3)]],  // [hc, n_embd]
    device float*       gate [[buffer(4)]],  // [T, hc]
    constant HcBatchParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint  tid                [[thread_index_in_threadgroup]])
{
    const uint c = tgid.x;
    const uint t = tgid.y;
    if (c >= p.hc || t >= p.T) return;
    threadgroup float sg_k[8], sg_q[8], sg_dot[8];
    const ulong w_base = ulong(c) * ulong(p.n_embd);
    const ulong r_base = (ulong(t) * ulong(p.hc) + ulong(c)) * ulong(p.n_embd);

    float sk = 0.0f, sq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float kv = key[r_base + d], qv = R[r_base + d];
        sk = fma(kv, kv, sk);
        sq = fma(qv, qv, sq);
    }
    sk = simd_sum(sk); sq = simd_sum(sq);
    if ((tid & 31u) == 0u) { sg_k[tid >> 5] = sk; sg_q[tid >> 5] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { tk += sg_k[s]; tq += sg_q[s]; }
    const float inv_k = rsqrt(tk / float(p.n_embd) + p.eps);
    const float inv_q = rsqrt(tq / float(p.n_embd) + p.eps);

    float dp = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        dp = fma(key[r_base + d] * inv_k * w_nk[w_base + d],
                 R[r_base + d]   * inv_q * w_nq[w_base + d], dp);
    }
    dp = simd_sum(dp);
    if ((tid & 31u) == 0u) sg_dot[tid >> 5] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        for (uint s = 0u; s < 8u; ++s) sum += sg_dot[s];
        const float s = sum * rsqrt(float(p.n_embd));
        const float mag = sqrt(max(fabs(s), 1e-6f));
        const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        gate[ulong(t) * ulong(p.hc) + c] = 1.0f / (1.0f + exp(-(sign * mag)));
    }
}

// Batched PLE Norm + Causal 9-tap Conv1d: grid = (hc, 1, 1), tg = (256, 1, 1)
// Sweeps t = 0..T-1 sequentially per stream so the 9-tap history updates causally!
kernel void ple_norm_conv_batch_f32(
    device float*       R      [[buffer(0)]],  // [T, hc, n_embd]
    device const float* value  [[buffer(1)]],  // [T, n_embd]
    device const float* gate   [[buffer(2)]],  // [T, hc]
    device const float* w_nc   [[buffer(3)]],  // [hc, n_embd]
    device const half*  conv_w [[buffer(4)]],  // [hc*n_embd, 4]
    device float*       hist   [[buffer(5)]],  // [hc*n_embd, 9]
    constant HcBatchParams& p  [[buffer(6)]],
    uint c                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (c >= p.hc) return;
    threadgroup float sg_buf[8];
    const ulong w_base = ulong(c) * ulong(p.n_embd);

    for (uint t = 0u; t < p.T; ++t) {
        const float gc = gate[ulong(t) * ulong(p.hc) + c];
        device const float* vt = value + ulong(t) * ulong(p.n_embd);
        float ss = 0.0f;
        for (uint d = tid; d < p.n_embd; d += 256u) {
            const float g = vt[d] * gc;
            ss = fma(g, g, ss);
        }
        ss = simd_sum(ss);
        if ((tid & 31u) == 0u) sg_buf[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
        const float inv = rsqrt(total / float(p.n_embd) + p.eps);

        const ulong r_base = (ulong(t) * ulong(p.hc) + ulong(c)) * ulong(p.n_embd);
        for (uint d = tid; d < p.n_embd; d += 256u) {
            const ulong ch = w_base + d;
            const float g = vt[d] * gc;
            const float nrm = g * inv * w_nc[ch];
            device float* hcol = hist + ch * 9ul;
            device const half* cw = conv_w + ch * 4ul;
            const float sum = hcol[0] * float(cw[0]) + hcol[3] * float(cw[1])
                            + hcol[6] * float(cw[2]) + nrm     * float(cw[3]);
            const float act = sum / (1.0f + exp(-sum));
            R[r_base + d] = R[r_base + d] + g + act;
            for (uint r = 0u; r < 8u; ++r) hcol[r] = hcol[r + 1u];
            hcol[8] = nrm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
