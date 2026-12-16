// src/gpu/metal/kernels/qsa.metal
// Qwen4-35B-A3B Query-Sparse Attention (QSA) decode kernels (10 of 40 layers):
//   - Q/K/V paged KV cache append (FP16 KV cache first; NVFP4 KV cache next)
//   - GQA decode attention (16 Q heads, 2 KV heads, head_dim = 256, sigmoid output gate)
#include <metal_stdlib>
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
