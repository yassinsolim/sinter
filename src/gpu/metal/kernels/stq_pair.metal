// src/gpu/metal/kernels/stq_pair.metal
// Native Apple Silicon Metal 4 STQ-Trellis (PAIR1) routed expert kernels for Qwen4-35B-A3B.
// Ported from Basalt's exl3_common.cuh (Sushi PAIR1_ROWS codebook, bit-exact FP16 decode).
//
// An STQ-PAIR1 matrix W = diag(svh) * H * inner * H * diag(suh):
//   - Input x[n_in]:  x_prep = H(suh * x)   (128-point normalized FWHT per block)
//   - Inner trellis:  y_inner = inner * x_prep   (pair-major tiles [OT/2][IT][2][n] halfwords)
//   - Output y[n_out]: y = H(y_inner) * svh
//
// Supported rates: even n in [24, 64] (1.50 to 4.00 bpw), type id = 192 + (n - 24) / 2.
#include <metal_stdlib>
using namespace metal;

struct PairRow {
    uint mult;
    uint rot;
    uint mask0;
    uint mask1;
};

constant PairRow kPairRows[21] = {
    {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u},   // n24 (1.500 bpw)
    {0x58F41BF3u,  3u, 0x8ED78C13u, 0x8EEE8C03u},   // n26 (1.625 bpw)
    {0x7AA2BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u},   // n28 (1.750 bpw)
    {0x7B229E11u,  3u, 0x8ED78C13u, 0x8ECE8C03u},   // n30 (1.875 bpw)
    {0x3B22BE15u,  3u, 0x8ED78C13u, 0x8ECE8C03u},   // n32 (2.000 bpw)
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},   // n34 (2.125 bpw)
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},   // n36 (2.250 bpw)
    {0x46C63E17u, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n38 (2.375 bpw)
    {0x46C63E17u, 19u, 0x8F9A8E6Eu, 0x8E258FFEu},   // n40 (2.500 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n42 (2.625 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n44 (2.750 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n46 (2.875 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n48 (3.000 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n50 (3.125 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n52 (3.250 bpw)
    {0xF75D60FFu, 19u, 0x8E6E8F9Au, 0x8E258FFEu},   // n54 (3.375 bpw)
    {0x82439F67u, 19u, 0x8E6E8F9Au, 0x8E258FAEu},   // n56 (3.500 bpw)
    {0xE2C7FC0Du, 19u, 0x8F408FB0u, 0x8F918F89u},   // n58 (3.625 bpw)
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},   // n60 (3.750 bpw)
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},   // n62 (3.875 bpw)
    {0xE2C7FC0Du, 19u, 0x8F408FA0u, 0x8F118FC9u},   // n64 (4.000 bpw)
};

// Decode one 16-bit PAIR1 codeword into two FP16 weights (exact match to exl3_common.cuh::pair_bits).
// Note: halfSum produces weights scaled down by 4096; multiplying by 4096.0h recovers the true weight.
inline half2 decode_pair1(uint cw, PairRow pr) {
    const uint product = cw * pr.mult;
    const uint h0 = product & pr.mask0;
    const uint rotated = (pr.rot == 19u) ? ((product << 19) | (product >> 13))
                                         : ((product <<  3) | (product >> 29));
    const uint h1 = rotated & pr.mask1;
    const half w0 = (as_type<half>(ushort(h0 & 0xFFFFu)) + as_type<half>(ushort(h0 >> 16))) * half(4096.0h);
    const half w1 = (as_type<half>(ushort(h1 & 0xFFFFu)) + as_type<half>(ushort(h1 >> 16))) * half(4096.0h);
    return half2(w0, w1);
}

// Read the 16-bit tail-biting window ending at bit `e` from `W_words` uint32 words (MSB-first).
inline uint read_window16(device const uint* tile, uint W_words, int e) {
    const int hi = (e - 1) >> 5;
    const int s  = ((hi + 1) << 5) - e;  // 0..31
    const uint w_hi = tile[hi];
    if (s == 0) return w_hi & 0xFFFFu;
    const int prev = (hi == 0) ? int(W_words - 1u) : (hi - 1);
    const uint w_lo = tile[prev];
    const uint combined = (w_hi >> s) | (w_lo << (32 - s));
    return combined & 0xFFFFu;
}

// 128-point normalized Fast Walsh-Hadamard Transform in threadgroup memory (128 threads/TG).
// If scale_before != 0: y = H(scale * x). If scale_before == 0: y = H(x) * scale.
struct Fwht128Params {
    uint n;             // multiple of 128
    uint scale_before;  // 1 = input prep H(suh * x), 0 = output finish H(v) * svh
};

kernel void stq_fwht128_f32(
    device const float*  x     [[buffer(0)]],
    device const half*   scale [[buffer(1)]],  // [n] fp16 (suh or svh)
    device float*        y     [[buffer(2)]],
    constant Fwht128Params& p  [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    const uint base = tgid * 128u;
    if (base + tid >= p.n) return;

    threadgroup float buf[128];
    const float sc = float(scale[base + tid]);
    buf[tid] = (p.scale_before != 0u) ? (x[base + tid] * sc) : x[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 1u; h < 128u; h <<= 1) {
        const uint partner = tid ^ h;
        const float a = buf[tid];
        const float b = buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid < partner) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float v = buf[tid] * rsqrt(128.0f);
    y[base + tid] = (p.scale_before != 0u) ? v : (v * sc);
}

// Exact upstream kExl3Perm formula from src/kernels/cpu/exl3_cpu.cpp:35-38:
// step s = t * 8 + j (t in 0..31, j in 0..7):
//   in  = (t % 4) * 2 + {0, 1, 8, 9}[j % 4]
//   out = (t / 4) + 8 * (j / 4)
// For pair p = 0..127 (steps 2*p and 2*p+1):
//   t = p >> 2, j0 = (p & 3) * 2, j1 = j0 + 1
//   out0 == out1 == (t / 4) + 8 * (j0 / 4)
//   in0 = (t % 4) * 2 + ((j0 & 2) ? 8 : 0),  in1 = in0 + 1  (adjacent inputs for the SAME output!)
struct StqGemvParams {
    uint n_in;
    uint n_out;
    uint rate_n;  // even, 24..64
};

// Dispatch: grid = (n_out / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// Each threadgroup computes 16 output rows (1 tile-row `nt = tgid`).
// The 128 threads split the 128 odd pairs of each 16x16 tile (1 pair per thread) across input tiles kt.
kernel void gemv_stq_pair1_f32(
    device const uint*       W      [[buffer(0)]],
    device const float*      x_prep [[buffer(1)]],
    device float*            y      [[buffer(2)]],
    constant StqGemvParams&  p      [[buffer(3)]],
    uint nt                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    const uint ot_n = p.n_out >> 4;
    if (nt >= ot_n) return;

    const uint kt_n = p.n_in >> 4;
    const uint W_words = p.rate_n >> 1;
    const PairRow pr = kPairRows[(p.rate_n - 24u) >> 1];

    // Pair-major offset for band `nt`: [nt/2][kt][nt&1][W_words]
    const ulong band_base = ulong(nt >> 1) * ulong(kt_n) * 2ul * ulong(W_words) + ulong(nt & 1u) * ulong(W_words);
    const ulong kt_stride = 2ul * ulong(W_words);

    // Exact kExl3Perm mapping for pair `tid` (steps 2*tid and 2*tid+1):
    const uint t_idx = tid >> 2;          // 0..31
    const uint j0    = (tid & 3u) << 1;   // 0, 2, 4, 6
    const uint out_r = (t_idx >> 2) + 8u * (j0 >> 2);         // 0..15 (same for w0 and w1!)
    const uint in0   = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);  // 0,2,4,6,8,10,12,14
    const uint in1   = in0 + 1u;
    const int  end_bit = int(((2u * tid + 2u) * p.rate_n) >> 4);

    float acc = 0.0f;
    for (uint kt = 0u; kt < kt_n; ++kt) {
        device const uint* tile = W + band_base + ulong(kt) * kt_stride;
        const uint cw = read_window16(tile, W_words, end_bit);
        const half2 w = decode_pair1(cw, pr);
        acc = fma(float(w.x), x_prep[kt * 16u + in0], acc);
        acc = fma(float(w.y), x_prep[kt * 16u + in1], acc);
    }

    // 8 threads per output row (in0 in {0,2,4,6,8,10,12,14}) -> reduce cleanly via threadgroup [16][8]
    threadgroup float partial[16][8];
    partial[out_r][in0 >> 1] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        float sum = 0.0f;
        for (uint i = 0u; i < 8u; ++i) sum += partial[tid][i];
        y[nt * 16u + tid] = sum;
    }
}
