// src/gpu/metal/kernels/norm_rope.metal
// Core elementwise/sequence kernels for Qwen4-Exp on Apple Silicon Metal:
// RMSNorm, weighted RMSNorm, partial M-RoPE, SwiGLU/SiLU, and 4-stream hyper-connection mix.
#include <metal_stdlib>
using namespace metal;

struct RmsNormParams {
    uint rows;
    uint cols;
    float eps;
};

// One simdgroup (32 lanes) per row; 4 simdgroups (128 threads) per threadgroup = 4 rows/TG.
kernel void rmsnorm_f32(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device float*       y       [[buffer(2)]],
    constant RmsNormParams& p   [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;

    device const float* xr = x + ulong(row) * ulong(p.cols);
    device float*       yr = y + ulong(row) * ulong(p.cols);

    float ss = 0.0f;
    const uint cols4 = p.cols >> 2;
    device const float4* xr4 = (device const float4*) xr;
    for (uint i = lane; i < cols4; i += 32u) {
        const float4 v = xr4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    const float inv_rms = rsqrt(ss / float(p.cols) + p.eps);

    device const float4* w4 = (device const float4*) weight;
    device float4*       y4 = (device float4*) yr;
    for (uint i = lane; i < cols4; i += 32u) {
        y4[i] = xr4[i] * inv_rms * w4[i];
    }
}

struct SwigluParams {
    uint n;
};

// out[i] = silu(gate[i]) * up[i]
kernel void swiglu_f32(
    device const float4* gate   [[buffer(0)]],
    device const float4* up     [[buffer(1)]],
    device float4*       out    [[buffer(2)]],
    constant SwigluParams& p    [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]])
{
    const uint n4 = p.n >> 2;
    if (gid >= n4) return;
    const float4 g = gate[gid];
    const float4 u = up[gid];
    const float4 sig = 1.0f / (1.0f + exp(-g));
    out[gid] = (g * sig) * u;
}

struct RopeParams {
    uint n_tokens;
    uint n_heads;
    uint head_dim;
    uint rope_dim;   // partial rotary dim (e.g. 64 for Qwen4 head_dim=256)
    float theta;
};

// Partial NeoX RoPE in-place on [n_tokens, n_heads, head_dim], matching basalt native_rope.cu:64-66:
// pairs element `pair` with `pair + rope_dim / 2` for pair in [0, rope_dim / 2).
kernel void rope_partial_f32(
    device float*          qk   [[buffer(0)]],
    device const int32_t*  pos  [[buffer(1)]],
    constant RopeParams&   p    [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]])
{
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint tok  = gid.z;
    const uint half_rot = p.rope_dim >> 1;
    if (pair >= half_rot || head >= p.n_heads || tok >= p.n_tokens) return;

    const float position = float(pos[tok]);
    const float freq = precise::pow(p.theta, -float(2u * pair) / float(p.rope_dim));
    const float angle = position * freq;
    const float c = precise::cos(angle);
    const float s = precise::sin(angle);

    const ulong base = (ulong(tok) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim);
    const float a = qk[base + pair];
    const float b = qk[base + pair + half_rot];
    qk[base + pair]            = a * c - b * s;
    qk[base + pair + half_rot] = a * s + b * c;
}

// Table-driven Partial NeoX RoPE using host-built FP64 cos/sin tables [max_pos, rope_dim/2]
// for exact long-context (128K+) precision matching upstream qwen4exp/kernels/rope.cu.
kernel void rope_partial_tab_f32(
    device float*          qk      [[buffer(0)]],
    device const int32_t*  pos     [[buffer(1)]],
    device const float*    cos_tab [[buffer(2)]],
    device const float*    sin_tab [[buffer(3)]],
    constant RopeParams&   p       [[buffer(4)]],
    uint3 gid                      [[thread_position_in_grid]])
{
    const uint pair = gid.x;
    const uint head = gid.y;
    const uint tok  = gid.z;
    const uint half_rot = p.rope_dim >> 1;
    if (pair >= half_rot || head >= p.n_heads || tok >= p.n_tokens) return;

    const ulong tab_idx = ulong(pos[tok]) * ulong(half_rot) + ulong(pair);
    const float c = cos_tab[tab_idx];
    const float s = sin_tab[tab_idx];

    const ulong base = (ulong(tok) * ulong(p.n_heads) + ulong(head)) * ulong(p.head_dim);
    const float a = qk[base + pair];
    const float b = qk[base + pair + half_rot];
    qk[base + pair]            = a * c - b * s;
    qk[base + pair + half_rot] = a * s + b * c;
}
