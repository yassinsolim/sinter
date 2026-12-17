// src/gpu/metal/kernels/gemv_quant.metal
// Bandwidth-optimized decode GEMV kernels for native Basalt weight formats on Apple Silicon.
#include "common.metal"

struct GemvParams {
    uint rows;
    uint cols;
    float matrix_scale;  // extra multiplier (e.g. NVFP4 expert trailer scale; 1.0f otherwise)
};

// -----------------------------------------------------------------------------
// 1. Native NVFP4 GEMV: y[rows] = matrix_scale * W_nvfp4[rows, cols] * x[cols]
//    1 row per simdgroup (4 rows/TG, 128 threads/TG) for maximum M5 GPU occupancy and
//    register pressure reduction. 32 lanes = 8 blocks x 4 sub-blocks per iteration.
// -----------------------------------------------------------------------------
kernel void gemv_nvfp4_f32(
    device const block_nvfp4* W      [[buffer(0)]],
    device const float*       x      [[buffer(1)]],
    device float*             y      [[buffer(2)]],
    constant GemvParams&      p      [[buffer(3)]],
    uint  tgid                       [[threadgroup_position_in_grid]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;

    const uint n_blocks = p.cols / 64u;
    const uint b_lane = lane >> 2;   // 0..7
    const uint sb     = lane & 3u;   // 0..3

    device const block_nvfp4* w_row = W + ulong(row) * ulong(n_blocks);
    float acc = 0.0f;

    for (uint b = b_lane; b < n_blocks; b += 8u) {
        device const block_nvfp4& blk = w_row[b];
        const float sc = decode_ue4m3(blk.d[sb]);
        const ushort4 q = *(device const ushort4*)(blk.qs + sb * 8u);
        const uint x_base = b * 64u + sb * 16u;
        const float4 xl0 = *(device const float4*)(x + x_base + 0u);
        const float4 xl1 = *(device const float4*)(x + x_base + 4u);
        const float4 xh0 = *(device const float4*)(x + x_base + 8u);
        const float4 xh1 = *(device const float4*)(x + x_base + 12u);

        float s = 0.0f;
        s = fma(decode_e2m1((q.x >>  0) & 0xFu), xl0.x, s);
        s = fma(decode_e2m1((q.x >>  4) & 0xFu), xh0.x, s);
        s = fma(decode_e2m1((q.x >>  8) & 0xFu), xl0.y, s);
        s = fma(decode_e2m1((q.x >> 12) & 0xFu), xh0.y, s);
        s = fma(decode_e2m1((q.y >>  0) & 0xFu), xl0.z, s);
        s = fma(decode_e2m1((q.y >>  4) & 0xFu), xh0.z, s);
        s = fma(decode_e2m1((q.y >>  8) & 0xFu), xl0.w, s);
        s = fma(decode_e2m1((q.y >> 12) & 0xFu), xh0.w, s);
        s = fma(decode_e2m1((q.z >>  0) & 0xFu), xl1.x, s);
        s = fma(decode_e2m1((q.z >>  4) & 0xFu), xh1.x, s);
        s = fma(decode_e2m1((q.z >>  8) & 0xFu), xl1.y, s);
        s = fma(decode_e2m1((q.z >> 12) & 0xFu), xh1.y, s);
        s = fma(decode_e2m1((q.w >>  0) & 0xFu), xl1.z, s);
        s = fma(decode_e2m1((q.w >>  4) & 0xFu), xh1.z, s);
        s = fma(decode_e2m1((q.w >>  8) & 0xFu), xl1.w, s);
        s = fma(decode_e2m1((q.w >> 12) & 0xFu), xh1.w, s);
        acc = fma(sc, s, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc * p.matrix_scale;
    }
}
// -----------------------------------------------------------------------------
// 2. Native IQ4_NL GEMV: y[rows] = W_iq4_nl[rows, cols] * x[cols]
//    4 simdgroups (128 threads) per threadgroup = 4 rows/TG.
// -----------------------------------------------------------------------------
kernel void gemv_iq4_nl_f32(
    device const block_iq4_nl* W     [[buffer(0)]],
    device const float*        x     [[buffer(1)]],
    device float*              y     [[buffer(2)]],
    constant GemvParams&       p     [[buffer(3)]],
    uint  tgid                       [[threadgroup_position_in_grid]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;

    const uint n_blocks = p.cols / 32u;
    device const block_iq4_nl* row_w = W + ulong(row) * ulong(n_blocks);

    float acc = 0.0f;
    const uint b_lane = lane >> 1;   // 0..15
    const uint half_i = lane & 1u;   // 0 -> bytes 0..7, 1 -> bytes 8..15

    for (uint b = b_lane; b < n_blocks; b += 16u) {
        device const block_iq4_nl& blk = row_w[b];
        const float sc = float(blk.d);
        const uint j0 = half_i * 8u;
        const uint x_base = b * 32u + j0;

        const float4 xl0 = *(device const float4*)(x + x_base + 0u);
        const float4 xl1 = *(device const float4*)(x + x_base + 4u);
        const float4 xh0 = *(device const float4*)(x + x_base + 16u);
        const float4 xh1 = *(device const float4*)(x + x_base + 20u);

        float s = 0.0f;
        const uchar b0 = blk.qs[j0 + 0u], b1 = blk.qs[j0 + 1u], b2 = blk.qs[j0 + 2u], b3 = blk.qs[j0 + 3u];
        const uchar b4 = blk.qs[j0 + 4u], b5 = blk.qs[j0 + 5u], b6 = blk.qs[j0 + 6u], b7 = blk.qs[j0 + 7u];

        s = fma(kIQ4NLLut[b0 & 0xFu], xl0.x, s); s = fma(kIQ4NLLut[b0 >> 4], xh0.x, s);
        s = fma(kIQ4NLLut[b1 & 0xFu], xl0.y, s); s = fma(kIQ4NLLut[b1 >> 4], xh0.y, s);
        s = fma(kIQ4NLLut[b2 & 0xFu], xl0.z, s); s = fma(kIQ4NLLut[b2 >> 4], xh0.z, s);
        s = fma(kIQ4NLLut[b3 & 0xFu], xl0.w, s); s = fma(kIQ4NLLut[b3 >> 4], xh0.w, s);

        s = fma(kIQ4NLLut[b4 & 0xFu], xl1.x, s); s = fma(kIQ4NLLut[b4 >> 4], xh1.x, s);
        s = fma(kIQ4NLLut[b5 & 0xFu], xl1.y, s); s = fma(kIQ4NLLut[b5 >> 4], xh1.y, s);
        s = fma(kIQ4NLLut[b6 & 0xFu], xl1.z, s); s = fma(kIQ4NLLut[b6 >> 4], xh1.z, s);
        s = fma(kIQ4NLLut[b7 & 0xFu], xl1.w, s); s = fma(kIQ4NLLut[b7 >> 4], xh1.w, s);

        acc = fma(sc, s, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[row] = acc * p.matrix_scale;
    }
}

// -----------------------------------------------------------------------------
// 3. Row-wise INT8 GEMV (Qwen4 dense_i8 & head_i8):
//    y[row] = row_scales[row] * sum_k (int8(W[row, k]) * x[k])
// -----------------------------------------------------------------------------
kernel void gemv_i8_row_f32(
    device const char4*  W           [[buffer(0)]],
    device const float*  row_scales  [[buffer(1)]],
    device const float4* x           [[buffer(2)]],
    device float*        y           [[buffer(3)]],
    constant GemvParams& p           [[buffer(4)]],
    uint  tgid                       [[threadgroup_position_in_grid]],
    uint  sgid                       [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;

    const uint cols4 = p.cols >> 2;
    device const char4* row_w = W + ulong(row) * ulong(cols4);

    float4 acc4 = float4(0.0f);
    for (uint c = lane; c < cols4; c += 32u) {
        acc4 = fma(float4(row_w[c]), x[c], acc4);
    }
    float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    if (lane == 0u) {
        y[row] = acc * row_scales[row] * p.matrix_scale;
    }
}

// -----------------------------------------------------------------------------
// 4. Row-wise FP8 E4M3 GEMV with BF16 per-row scales (Qwen4 hc_fp8 hyper-connections):
//    y[row] = bf16_to_f32(row_scales[row]) * sum_k (fp8_e4m3(W[row, k]) * x[k])
// -----------------------------------------------------------------------------
kernel void gemv_fp8_row_f32(
    device const uchar4*  W           [[buffer(0)]],
    device const ushort*  row_scales  [[buffer(1)]],
    device const float4*  x           [[buffer(2)]],
    device float*         y           [[buffer(3)]],
    constant GemvParams&  p           [[buffer(4)]],
    uint  tgid                        [[threadgroup_position_in_grid]],
    uint  sgid                        [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sgid;
    if (row >= p.rows) return;

    const uint cols4 = p.cols >> 2;
    device const uchar4* row_w = W + ulong(row) * ulong(cols4);

    float4 acc4 = float4(0.0f);
    for (uint c = lane; c < cols4; c += 32u) {
        const uchar4 q = row_w[c];
        const float4 wf = float4(decode_fp8_e4m3(q.x), decode_fp8_e4m3(q.y),
                                 decode_fp8_e4m3(q.z), decode_fp8_e4m3(q.w));
        acc4 = fma(wf, x[c], acc4);
    }
    float acc = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    if (lane == 0u) {
        y[row] = acc * bf16_to_f32(row_scales[row]) * p.matrix_scale;
    }
}
