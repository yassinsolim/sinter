// src/gpu/metal/kernels/moe_qwen4.metal
// Qwen4-35B-A3B Mixture-of-Experts decode kernels:
//   - Top-8 router selection over 256 experts (softmax + top-k + renormalization)
//   - Grouped NVFP4 expert FFN decode (gate + up + fused SwiGLU -> down + weighted accumulate)
#include "common.metal"

struct RouterParams {
    uint n_experts;  // 256
    uint top_k;      // 8
    uint norm_topk;  // 1 = renormalize selected weights to sum to 1
};

// Single-threadgroup (256 threads) softmax + top-k selection for 1 token over <=256 experts.
kernel void moe_router_topk_f32(
    device const float* logits     [[buffer(0)]],  // [n_experts]
    device int32_t*     top_ids    [[buffer(1)]],  // [top_k]
    device float*       top_w      [[buffer(2)]],  // [top_k]
    constant RouterParams& p       [[buffer(3)]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup float probs[256];
    threadgroup float sg_buf[8];
    threadgroup float scalars[2];  // [0]=gmax, [1]=inv_sum (distinct from sg_buf to avoid reuse race)

    const float v = (tid < p.n_experts) ? logits[tid] : -INFINITY;
    const uint sgid = tid >> 5;
    const uint lane = tid & 31u;

    // 1. Max across 256 threads
    float m = simd_max(v);
    if (lane == 0u) sg_buf[sgid] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gmax = sg_buf[0];
        for (uint s = 1u; s < 8u; ++s) gmax = max(gmax, sg_buf[s]);
        scalars[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = scalars[0];

    // 2. Exp + sum (sg_buf is safe to reuse after scalars[0] barrier)
    const float ex = (tid < p.n_experts) ? exp(v - gmax) : 0.0f;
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
    // 3. Deterministic top-k selection on thread 0 (k=8 over 256 is ~2000 comparisons, <2 us)
    if (tid == 0u) {
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_v = -1.0f;
            int32_t best_i = 0;
            for (uint e = 0u; e < p.n_experts; ++e) {
                if (probs[e] > best_v) {
                    best_v = probs[e];
                    best_i = int32_t(e);
                }
            }
            top_ids[k] = best_i;
            top_w[k]   = best_v;
            w_sum     += best_v;
            probs[best_i] = -2.0f;
        }
        if (p.norm_topk != 0u && w_sum > 0.0f) {
            const float inv = 1.0f / w_sum;
            for (uint k = 0u; k < p.top_k; ++k) top_w[k] *= inv;
        }
    }
}
