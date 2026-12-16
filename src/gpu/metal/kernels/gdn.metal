// src/gpu/metal/kernels/gdn.metal
// Gated Delta-Net (GDN) single-token decode kernel for Qwen4-Exp (30 of 40 layers).
// Geometry (Qwen4-35B-A3B kA3b): S = 128, h_k = 16, h_v = 32, C = 8192 (2*16*128 + 32*128).
// Implements:
//   1) Causal 4-tap depthwise conv1d + SiLU over [C] channels (updating 3-tap conv history)
//   2) Q/K L2 normalization per head
//   3) Delta-rule recurrent state update:
//        S_new = decay * S_old + beta * (v - (S_old^T @ k)) * k^T   (rank-1 outer update)
//        o     = S_new^T @ q
//   4) Gated RMSNorm output: y = rms_norm(o) * gamma * act(z)
//
// Thread mapping: 1 threadgroup (128 threads = 4 simdgroups) per value head h in [0, h_v).
// Each thread owns 1 state column j = tid (0..127), keeping S[0..127][h][j] or streaming
// coalesced across rows r = 0..127 — zero threadgroup bank conflicts!
#include <metal_stdlib>
using namespace metal;

struct GdnDecodeParams {
    uint h_k;      // 16
    uint h_v;      // 32
    uint S;        // 128
    uint C;        // 8192 = (2*h_k + h_v) * S
    float eps;
    int gate_act;  // 0 = Sigmoid, 1 = SiLU
};

// Stage 1: Causal 4-tap conv1d + SiLU over all C channels (1 thread per channel).
// conv_hist layout: [C][3] (oldest -> newest). Updates conv_hist in-place if commit != 0.
kernel void gdn_conv1d_silu_f32(
    device const float* qkv       [[buffer(0)]],  // [C] raw projection
    device const float* conv_w    [[buffer(1)]],  // [C][4]
    device float*       conv_hist [[buffer(2)]],  // [C][3]
    device float*       h_out     [[buffer(3)]],  // [C] conv+SiLU output
    constant uint&      C         [[buffer(4)]],
    constant uint&      commit    [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (gid >= C) return;
    device float* hist = conv_hist + ulong(gid) * 3ul;
    device const float* w = conv_w + ulong(gid) * 4ul;

    const float h0 = hist[0];
    const float h1 = hist[1];
    const float h2 = hist[2];
    const float x  = qkv[gid];

    float val = fma(h0, w[0], fma(h1, w[1], fma(h2, w[2], x * w[3])));
    val = val / (1.0f + exp(-val));  // SiLU
    h_out[gid] = val;

    if (commit != 0u) {
        hist[0] = h1;
        hist[1] = h2;
        hist[2] = x;
    }
}

// Stage 2: Q/K L2 normalization + Delta-rule recurrent state update + Gated RMSNorm.
// Dispatch: grid = (h_v, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// State layout matches Basalt: state[r * h_v * S + h * S + c] where r,c in [0, 128).
// Note: key head for value head h is hk = h % h_k.
kernel void gdn_recurrence_decode_f32(
    device float*            state    [[buffer(0)]],  // [S][h_v][S]
    device const float*      h_in     [[buffer(1)]],  // [C] = [Q: h_k*S | K: h_k*S | V: h_v*S]
    device const float*      decay    [[buffer(2)]],  // [h_v] = exp(gate)
    device const float*      beta     [[buffer(3)]],  // [h_v]
    device const float*      z        [[buffer(4)]],  // [h_v * S]
    device const float*      gamma    [[buffer(5)]],  // [S]
    device float*            y_out    [[buffer(6)]],  // [h_v * S]
    constant GdnDecodeParams& p       [[buffer(7)]],
    uint h                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    if (h >= p.h_v || tid >= 128u) return;

    const uint hk = h % p.h_k;
    const uint q_off = hk * 128u;
    const uint k_off = (p.h_k + hk) * 128u;
    const uint v_off = (2u * p.h_k + h) * 128u;

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float sg_reduce[4];

    const float q_raw = h_in[q_off + tid];
    const float k_raw = h_in[k_off + tid];

    // Cooperative L2 norm of q and k across 128 threads (4 simdgroups)
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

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

    const float g = decay[h];
    const float b = beta[h];
    const float v_j = h_in[v_off + tid];
    const ulong row_stride = ulong(p.h_v) * 128ul;
    device float* col_ptr = state + ulong(h) * 128ul + ulong(tid);

    // Pass 1: decay state & compute predicted v_hat[tid] = sum_r (g * S[r, h, tid]) * k[r]
    float v_hat = 0.0f;
    for (uint r = 0u; r < 128u; ++r) {
        const float s_val = col_ptr[ulong(r) * row_stride] * g;
        v_hat = fma(s_val, k_sh[r], v_hat);
    }
    // Pass 2: delta update S[r, h, tid] = g * S[r, h, tid] + (b * (v_j - v_hat)) * k[r]
    //         and accumulate output o[tid] = (sum_r S_new[r, h, tid] * q[r]) * rsqrt(S)
    //         (matches upstream fused_gdn.cu:59 / verify_kernels_gdn.cuh:612).
    const float delta_j = b * (v_j - v_hat);
    float o_j = 0.0f;
    for (uint r = 0u; r < 128u; ++r) {
        const ulong idx = ulong(r) * row_stride;
        const float s_new = fma(delta_j, k_sh[r], col_ptr[idx] * g);
        col_ptr[idx] = s_new;
        o_j = fma(s_new, q_sh[r], o_j);
    }
    o_j *= rsqrt(128.0f);

    // Gated RMSNorm over scaled o[0..127]
    float o2 = simd_sum(o_j * o_j);
    if (lane == 0u) sg_reduce[sgid] = o2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float o_inv = rsqrt((sg_reduce[0] + sg_reduce[1] + sg_reduce[2] + sg_reduce[3]) * (1.0f / 128.0f) + p.eps);

    const float zv = z[ulong(h) * 128ul + ulong(tid)];
    const float gate_v = (p.gate_act == 0) ? (1.0f / (1.0f + exp(-zv)))
                                           : (zv / (1.0f + exp(-zv)));
    y_out[ulong(h) * 128ul + ulong(tid)] = (o_j * o_inv) * gamma[tid] * gate_v;
}
