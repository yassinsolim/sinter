// src/gpu/metal/kernels/qwen4_ops.metal
// Remaining Qwen4-35B-A3B decode kernels for end-to-end Metal 4 inference:
//   - gemv_bf16_row_f32 (router, ssm_alpha/beta, hc_inject, ple_key/value, ffn_gate_inp_shexp)
//   - hc_norm_streams_f32 (4-stream per-stream RMSNorm with hc_dim weight)
//   - hc_silu_div_f32 (silu(x / hc) for hyper-connection bottleneck)
//   - hc_mix_gate_f32 (mixed[d] = mean_c xn[c,d] * sigmoid(up[c,d]))
//   - hc_write_f32 (R[c,d] += bo[d] * 2 * sigmoid(inj[c] / hc))
//   - gdn_ab_epilogue_f32 (decay[h] = exp(softplus(alpha[h] + dt[h]) * ssm_a[h]); beta[h] = sigmoid(beta_raw[h]))
//   - qsa_split_q_gate_f32 (split [n_head, 2*head_dim] -> q[n_head, head_dim] + gate[n_head, head_dim])
//   - moe_combine_f32 (out[d] = sum_k w[k] * routed[k, d] + shared[d] * sigmoid(sh_gate))
//   - ple_postops_f32 (Layer 1 PLE: grouped RMSNorm key/hidden -> gate -> broadcast -> RMSNorm -> 4-tap F16 conv1d -> R += gated + silu(conv) + history shift)
//   - stq_fwht128_scale_f32 (fused x_prep = H(suh * x) and y = H(y_inner) * svh for STQ-PAIR1 experts)
#include "common.metal"
using namespace metal;

struct GemvParams {
    uint rows;
    uint cols;
    float matrix_scale;
};

// -----------------------------------------------------------------------------
// 1. BF16 row-major GEMV: y[row] = sum_k bf16(W[row, k]) * x[k]
// -----------------------------------------------------------------------------
kernel void gemv_bf16_row_f32(
    device const ushort4* W [[buffer(0)]],
    device const float4*  x [[buffer(1)]],
    device float*         y [[buffer(2)]],
    constant GemvParams&  p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;
    const uint cols4 = p.cols >> 2;
    device const ushort4* rw = W + ulong(row) * ulong(cols4);
    float4 acc4 = float4(0.0f);
    for (uint c = lane; c < cols4; c += 32u) {
        const ushort4 q = rw[c];
        const float4 wf = float4(bf16_to_f32(q.x), bf16_to_f32(q.y),
                                 bf16_to_f32(q.z), bf16_to_f32(q.w));
        acc4 = fma(wf, x[c], acc4);
    }
    const float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    if (lane == 0u) y[row] = acc * p.matrix_scale;
}

// -----------------------------------------------------------------------------
// 2. Hyper-connection 4-stream per-stream RMSNorm:
//    For each stream c in [0, hc): xn[c, d] = R[c, d] * rsqrt(mean(R[c]^2) + eps) * w_norm[c, d]
//    Dispatch: grid = (hc, 1, 1), tg = (256, 1, 1).
// -----------------------------------------------------------------------------
struct HcParams {
    uint n_embd;  // 2048
    uint hc;      // 4
    uint hc_lr;   // 256
    float eps;    // 1e-6
};

kernel void hc_norm_streams_f32(
    device const float* R      [[buffer(0)]],  // [hc, n_embd]
    device const float* w_norm [[buffer(1)]],  // [hc, n_embd]
    device float*       xn     [[buffer(2)]],  // [hc, n_embd]
    constant HcParams&  p      [[buffer(3)]],
    uint c                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (c >= p.hc) return;
    threadgroup float sg_buf[8];
    const ulong base = ulong(c) * ulong(p.n_embd);
    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float v = R[base + d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) sg_buf[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
    const float inv = rsqrt(total / float(p.n_embd) + p.eps);
    for (uint d = tid; d < p.n_embd; d += 256u) {
        xn[base + d] = R[base + d] * inv * w_norm[base + d];
    }
}

// lo[k] = silu(lo[k] / hc)
kernel void hc_silu_div_f32(
    device float*      lo [[buffer(0)]],
    constant HcParams& p  [[buffer(1)]],
    uint gid              [[thread_position_in_grid]])
{
    if (gid >= p.hc_lr) return;
    const float v = lo[gid] / float(p.hc);
    lo[gid] = v / (1.0f + exp(-v));
}

// mixed[d] = mean_c (xn[c, d] * sigmoid(up[c, d]))
kernel void hc_mix_gate_f32(
    device const float* xn    [[buffer(0)]],  // [hc, n_embd]
    device const float* up    [[buffer(1)]],  // [hc, n_embd]
    device float*       mixed [[buffer(2)]],  // [n_embd]
    constant HcParams&  p     [[buffer(3)]],
    uint d                    [[thread_position_in_grid]])
{
    if (d >= p.n_embd) return;
    float acc = 0.0f;
    for (uint c = 0u; c < p.hc; ++c) {
        const ulong idx = ulong(c) * ulong(p.n_embd) + d;
        const float u = up[idx];
        acc += xn[idx] * (1.0f / (1.0f + exp(-u)));
    }
    mixed[d] = acc / float(p.hc);
}

// R[c, d] += bo[d] * 2.0f * sigmoid(inj[c] / hc)
kernel void hc_write_f32(
    device float*       R   [[buffer(0)]],  // [hc, n_embd]
    device const float* bo  [[buffer(1)]],  // [n_embd]
    device const float* inj [[buffer(2)]],  // [hc]
    constant HcParams&  p   [[buffer(3)]],
    uint gid                [[thread_position_in_grid]])
{
    const uint total = p.hc * p.n_embd;
    if (gid >= total) return;
    const uint c = gid / p.n_embd;
    const uint d = gid % p.n_embd;
    const float g = 2.0f / (1.0f + exp(-inj[c] / float(p.hc)));
    R[gid] = fma(bo[d], g, R[gid]);
}

// -----------------------------------------------------------------------------
// 3. GDN alpha/beta epilogue:
//    decay[h] = exp(softplus(alpha[h] + dt[h]) * ssm_a[h])
//    beta[h]  = sigmoid(beta[h])
// -----------------------------------------------------------------------------
kernel void gdn_ab_epilogue_f32(
    device const float* alpha [[buffer(0)]],
    device const float* dt    [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    device float*       decay [[buffer(3)]],
    device float*       beta  [[buffer(4)]],
    constant uint&      h_v   [[buffer(5)]],
    uint h                    [[thread_position_in_grid]])
{
    if (h >= h_v) return;
    const float v = alpha[h] + dt[h];
    const float sp = (v > 20.0f) ? v : log(1.0f + exp(v));
    decay[h] = exp(sp * ssm_a[h]);
    const float b = beta[h];
    beta[h] = 1.0f / (1.0f + exp(-b));
}

// -----------------------------------------------------------------------------
// 4. QSA Q/Gate split: q_full[n_head, 2 * head_dim] -> q[n_head, head_dim], gate[n_head, head_dim]
// -----------------------------------------------------------------------------
struct SplitParams {
    uint n_head;
    uint head_dim;
};

kernel void qsa_split_q_gate_f32(
    device const float* q_full [[buffer(0)]],
    device float*       q_out  [[buffer(1)]],
    device float*       g_out  [[buffer(2)]],
    constant SplitParams& p    [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]])
{
    const uint total = p.n_head * p.head_dim;
    if (gid >= total) return;
    const uint h = gid / p.head_dim;
    const uint d = gid % p.head_dim;
    const ulong src = ulong(h) * ulong(2u * p.head_dim) + d;
    q_out[gid] = q_full[src];
    g_out[gid] = q_full[src + p.head_dim];
}

// -----------------------------------------------------------------------------
// 5. MoE combine: out[d] = sum_{e=0..k-1} w[e] * parts[e, d] + shared[d] * sigmoid(sh_gate[0])
// -----------------------------------------------------------------------------
struct MoeCombineParams {
    uint n_embd;
    uint k;
};

kernel void moe_combine_f32(
    device const float* parts   [[buffer(0)]],  // [k, n_embd]
    device const float* w       [[buffer(1)]],  // [k]
    device const float* shared  [[buffer(2)]],  // [n_embd]
    device const float* sh_gate [[buffer(3)]],  // [1] raw dot product
    device float*       out     [[buffer(4)]],  // [n_embd]
    constant MoeCombineParams& p [[buffer(5)]],
    uint d                      [[thread_position_in_grid]])
{
    if (d >= p.n_embd) return;
    float acc = 0.0f;
    for (uint e = 0u; e < p.k; ++e) {
        acc = fma(w[e], parts[ulong(e) * ulong(p.n_embd) + d], acc);
    }
    const float sg = 1.0f / (1.0f + exp(-sh_gate[0]));
    out[d] = fma(shared[d], sg, acc);
}

// -----------------------------------------------------------------------------
// 6. STQ-PAIR1 fused Hadamard-128 with FP16 diagonal sign/scale vector:
//    mode == 0 (pre):  y = H(x * half_vec)   (x_prep = H(suh * x))
//    mode == 1 (post): y = H(x) * half_vec   (y_out  = H(y_inner) * svh)
//    Dispatch: grid = (n / 128, 1, 1), tg = (128, 1, 1).
// -----------------------------------------------------------------------------
struct StqHadParams {
    uint n;
    uint mode;
};

kernel void stq_fwht128_vec_f32(
    device const float*  x   [[buffer(0)]],
    device const half*   vec [[buffer(1)]],
    device float*        y   [[buffer(2)]],
    constant StqHadParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    const uint base = tgid * 128u;
    if (base + tid >= p.n) return;
    threadgroup float buf[128];
    const float s = float(vec[base + tid]);
    buf[tid] = (p.mode == 0u) ? (x[base + tid] * s) : x[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 128u; h <<= 1) {
        const uint partner = tid ^ h;
        const float a = buf[tid];
        const float b = buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float res = buf[tid] * rsqrt(128.0f);
    y[base + tid] = (p.mode == 1u) ? (res * s) : res;
}

// -----------------------------------------------------------------------------
// 7. Layer 1 PLE Postops (matches native_ple_postops_body.inc for n_embd=2048, hc=4):
//    Step A (ple_gate_f32): grid = (4, 1, 1), tg = (256, 1, 1)
//      Per stream c: RMSNorm(key[c]) * w_nk[c], RMSNorm(R[c]) * w_nq[c],
//      dot = sum(nk * nq) / sqrt(n_embd), gate[c] = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//    Step B (ple_norm_conv_f32): grid = (4, 1, 1), tg = (256, 1, 1)
//      gated[c, d] = value[d] * gate[c]
//      norm[c, d]  = RMSNorm(gated[c]) * w_nc[c, d]
//      conv[c, d]  = silu(sum_{k=0..3} hist_or_norm * f16(conv_w[c, d, k]))
//      R[c, d]    += gated[c, d] + conv[c, d]
//      shift history[c, d, 0..8] left by 1 and store norm[c, d] at slot 8.
// -----------------------------------------------------------------------------
kernel void ple_gate_f32(
    device const float* key  [[buffer(0)]],  // [4, 2048]
    device const float* R    [[buffer(1)]],  // [4, 2048]
    device const float* w_nk [[buffer(2)]],  // [4, 2048]
    device const float* w_nq [[buffer(3)]],  // [4, 2048]
    device float*       gate [[buffer(4)]],  // [4]
    constant HcParams&  p    [[buffer(5)]],
    uint c                   [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    if (c >= p.hc) return;
    threadgroup float sg_k[8], sg_q[8], sg_dot[8];
    const ulong base = ulong(c) * ulong(p.n_embd);

    float sk = 0.0f, sq = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float kv = key[base + d];
        const float qv = R[base + d];
        sk = fma(kv, kv, sk);
        sq = fma(qv, qv, sq);
    }
    sk = simd_sum(sk);
    sq = simd_sum(sq);
    if ((tid & 31u) == 0u) { sg_k[tid >> 5] = sk; sg_q[tid >> 5] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) { tk += sg_k[s]; tq += sg_q[s]; }
    const float inv_k = rsqrt(tk / float(p.n_embd) + p.eps);
    const float inv_q = rsqrt(tq / float(p.n_embd) + p.eps);

    float dp = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float nk = key[base + d] * inv_k * w_nk[base + d];
        const float nq = R[base + d]   * inv_q * w_nq[base + d];
        dp = fma(nk, nq, dp);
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
        gate[c] = 1.0f / (1.0f + exp(-(sign * mag)));
    }
}

kernel void ple_norm_conv_f32(
    device float*       R      [[buffer(0)]],  // [4, 2048] in-place residual
    device const float* value  [[buffer(1)]],  // [2048]
    device const float* gate   [[buffer(2)]],  // [4]
    device const float* w_nc   [[buffer(3)]],  // [4, 2048]
    device const half*  conv_w [[buffer(4)]],  // [8192, 4] F16
    device float*       hist   [[buffer(5)]],  // [8192, 9] F32
    constant HcParams&  p      [[buffer(6)]],
    uint c                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (c >= p.hc) return;
    threadgroup float sg_buf[8];
    const ulong base = ulong(c) * ulong(p.n_embd);
    const float gc = gate[c];

    float ss = 0.0f;
    for (uint d = tid; d < p.n_embd; d += 256u) {
        const float g = value[d] * gc;
        ss = fma(g, g, ss);
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) sg_buf[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += sg_buf[s];
    const float inv = rsqrt(total / float(p.n_embd) + p.eps);

    for (uint d = tid; d < p.n_embd; d += 256u) {
        const ulong ch = base + d;
        const float g = value[d] * gc;
        const float nrm = g * inv * w_nc[ch];
        device float* hcol = hist + ch * 9ul;
        device const half* cw = conv_w + ch * 4ul;
        float sum = hcol[0] * float(cw[0]) + hcol[3] * float(cw[1])
                  + hcol[6] * float(cw[2]) + nrm     * float(cw[3]);
        const float act = sum / (1.0f + exp(-sum));
        R[ch] = R[ch] + g + act;
        for (uint r = 0u; r < 8u; ++r) hcol[r] = hcol[r + 1u];
        hcol[8] = nrm;
    }
}
