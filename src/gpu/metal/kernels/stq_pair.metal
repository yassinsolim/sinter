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

// -----------------------------------------------------------------------------
// GPU-indexed Top-K Batched STQ-PAIR1 Expert Kernels (zero CPU-GPU sync per layer!)
// ExpertDesc table lives in GPU memory: [n_layers * n_expert] entries.
// -----------------------------------------------------------------------------
struct ExpertDesc {
    ulong gate_off;   // byte offset in experts_buf
    ulong up_off;     // byte offset
    ulong down_off;   // byte offset
    ulong vec_off;    // byte offset of 6 FP16 vectors: [suh_g, svh_g, suh_u, svh_u, suh_d, svh_d]
    uint  n_gu;       // rate_n for gate & up (even 24..64)
    uint  n_dn;       // rate_n for down (even 24..64)
};

struct BatchedStqParams {
    uint n_embd;      // 2048
    uint n_ff;        // 512
    uint layer_base;  // layer * n_expert
    uint top_k;       // 8
    uint n_tokens;    // 1 for decode, T for batched prefill (grid.y = n_tokens * top_k)
};

// Batched pre-Hadamard for all (n_tokens * top_k) slots' gate & up:
//   slot = t * top_k + k, reads mixed[t, :]
// Dispatch: grid = (n_embd / 128, n_tokens * top_k, 2), tg = (128, 1, 1)  (z=0: gate, z=1: up)
kernel void stq_batched_gu_prep_f32(
    device const uchar*      experts [[buffer(0)]],
    device const ExpertDesc* descs   [[buffer(1)]],
    device const int32_t*    top_ids [[buffer(2)]],  // [n_tokens * top_k]
    device const float*      mixed   [[buffer(3)]],  // [n_tokens, n_embd]
    device float*            x_prep  [[buffer(4)]],  // [2, n_tokens * top_k, n_embd]
    constant BatchedStqParams& p     [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    const uint blk   = tgid.x;
    const uint slot  = tgid.y;
    const uint gu    = tgid.z;
    const uint total = p.n_tokens * p.top_k;
    const uint idx   = blk * 128u + tid;
    if (slot >= total || idx >= p.n_embd) return;
    const uint tok   = slot / p.top_k;

    const ExpertDesc ed = descs[p.layer_base + uint(top_ids[slot])];
    const ulong suh_off = ed.vec_off + (gu == 0u ? 0ul : 2ul * ulong(p.n_embd + p.n_ff));
    device const half* suh = (device const half*)(experts + suh_off);

    threadgroup float buf[128];
    buf[tid] = mixed[ulong(tok) * ulong(p.n_embd) + idx] * float(suh[idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 128u; h <<= 1) {
        const float a = buf[tid];
        const float b = buf[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    x_prep[(ulong(gu) * ulong(total) + ulong(slot)) * ulong(p.n_embd) + idx] = buf[tid] * rsqrt(128.0f);
}

// Batched STQ-PAIR1 Gate & Up inner GEMV across all top_k experts in parallel!
// Dispatch: grid = (n_ff / 16, top_k, 2), tg = (128, 1, 1)  (z=0: gate, z=1: up)
kernel void stq_batched_gu_gemv_f32(
    device const uchar*      experts [[buffer(0)]],
    device const ExpertDesc* descs   [[buffer(1)]],
    device const int32_t*    top_ids [[buffer(2)]],
    device const float*      x_prep  [[buffer(3)]],  // [2, top_k, n_embd]
    device float*            y_inner [[buffer(4)]],  // [2, top_k, n_ff]
    constant BatchedStqParams& p     [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    const uint nt    = tgid.x;
    const uint k     = tgid.y;
    const uint gu    = tgid.z;
    const uint total = p.n_tokens * p.top_k;
    if (k >= total || nt >= (p.n_ff >> 4)) return;

    const ExpertDesc ed = descs[p.layer_base + uint(top_ids[k])];
    const uint rate_n = ed.n_gu;
    const uint W_words = rate_n >> 1;
    const PairRow pr = kPairRows[(rate_n - 24u) >> 1];
    const uint kt_n = p.n_embd >> 4;
    device const uint* W = (device const uint*)(experts + (gu == 0u ? ed.gate_off : ed.up_off));
    device const float* xp = x_prep + (ulong(gu) * ulong(total) + ulong(k)) * ulong(p.n_embd);
    const ulong band_base = ulong(nt >> 1) * ulong(kt_n) * 2ul * ulong(W_words) + ulong(nt & 1u) * ulong(W_words);
    const ulong kt_stride = 2ul * ulong(W_words);

    const uint t_idx = tid >> 2;
    const uint j0    = (tid & 3u) << 1;
    const uint out_r = (t_idx >> 2) + 8u * (j0 >> 2);
    const uint in0   = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);
    const uint in1   = in0 + 1u;
    const int  end_bit = int(((2u * tid + 2u) * rate_n) >> 4);

    float acc = 0.0f;
    for (uint kt = 0u; kt < kt_n; ++kt) {
        device const uint* tile = W + band_base + ulong(kt) * kt_stride;
        const uint cw = read_window16(tile, W_words, end_bit);
        const half2 w = decode_pair1(cw, pr);
        acc = fma(float(w.x), xp[kt * 16u + in0], acc);
        acc = fma(float(w.y), xp[kt * 16u + in1], acc);
    }

    threadgroup float partial[16][8];
    partial[out_r][in0 >> 1] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sum = 0.0f;
        for (uint i = 0u; i < 8u; ++i) sum += partial[tid][i];
        y_inner[(ulong(gu) * ulong(total) + ulong(k)) * ulong(p.n_ff) + nt * 16u + tid] = sum;
    }
}

// Fused post-Hadamard (gate & up) + SwiGLU + pre-Hadamard (down) for all top_k experts in ONE dispatch!
//   g = H(y_g) * svh_g,  u = H(y_u) * svh_u,  h = silu(g) * u,  h_prep = H(suh_d * h)
// Dispatch: grid = (n_ff / 128, top_k, 1), tg = (128, 1, 1)
kernel void stq_batched_swiglu_dprep_f32(
    device const uchar*      experts [[buffer(0)]],
    device const ExpertDesc* descs   [[buffer(1)]],
    device const int32_t*    top_ids [[buffer(2)]],
    device const float*      y_inner [[buffer(3)]],  // [2, top_k, n_ff]
    device float*            h_prep  [[buffer(4)]],  // [top_k, n_ff]
    constant BatchedStqParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    const uint blk   = tgid.x;
    const uint k     = tgid.y;
    const uint total = p.n_tokens * p.top_k;
    const uint idx   = blk * 128u + tid;
    if (k >= total || idx >= p.n_ff) return;

    const ExpertDesc ed = descs[p.layer_base + uint(top_ids[k])];
    device const half* svh_g = (device const half*)(experts + ed.vec_off + 2ul * ulong(p.n_embd));
    device const half* svh_u = (device const half*)(experts + ed.vec_off + 2ul * ulong(2u * p.n_embd + p.n_ff));
    device const half* suh_d = (device const half*)(experts + ed.vec_off + 4ul * ulong(p.n_embd + p.n_ff));

    threadgroup float bg[128], bu[128];
    bg[tid] = y_inner[ulong(k) * ulong(p.n_ff) + idx];
    bu[tid] = y_inner[(ulong(total) + ulong(k)) * ulong(p.n_ff) + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 128u; h <<= 1) {
        const float ag = bg[tid], bbg = bg[tid ^ h];
        const float au = bu[tid], bbu = bu[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bg[tid] = (tid & h) ? (bbg - ag) : (ag + bbg);
        bu[tid] = (tid & h) ? (bbu - au) : (au + bbu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(128.0f);
    const float gv = bg[tid] * inv * float(svh_g[idx]);
    const float uv = bu[tid] * inv * float(svh_u[idx]);
    const float hv = (gv / (1.0f + exp(-gv))) * uv;

    // Now pre-Hadamard for down: H(suh_d * hv)
    bg[tid] = hv * float(suh_d[idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 128u; h <<= 1) {
        const float a = bg[tid], b = bg[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bg[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    h_prep[ulong(k) * ulong(p.n_ff) + idx] = bg[tid] * inv;
}

// Batched STQ-PAIR1 Down inner GEMV across all top_k experts in parallel!
// Dispatch: grid = (n_embd / 16, top_k, 1), tg = (128, 1, 1)
kernel void stq_batched_down_gemv_f32(
    device const uchar*      experts [[buffer(0)]],
    device const ExpertDesc* descs   [[buffer(1)]],
    device const int32_t*    top_ids [[buffer(2)]],
    device const float*      h_prep  [[buffer(3)]],  // [top_k, n_ff]
    device float*            d_inner [[buffer(4)]],  // [top_k, n_embd]
    constant BatchedStqParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    const uint nt    = tgid.x;
    const uint k     = tgid.y;
    const uint total = p.n_tokens * p.top_k;
    if (k >= total || nt >= (p.n_embd >> 4)) return;
    const ExpertDesc ed = descs[p.layer_base + uint(top_ids[k])];
    const uint rate_n = ed.n_dn;
    const uint W_words = rate_n >> 1;
    const PairRow pr = kPairRows[(rate_n - 24u) >> 1];
    const uint kt_n = p.n_ff >> 4;
    device const uint* W = (device const uint*)(experts + ed.down_off);
    device const float* hp = h_prep + ulong(k) * ulong(p.n_ff);

    const ulong band_base = ulong(nt >> 1) * ulong(kt_n) * 2ul * ulong(W_words) + ulong(nt & 1u) * ulong(W_words);
    const ulong kt_stride = 2ul * ulong(W_words);

    const uint t_idx = tid >> 2;
    const uint j0    = (tid & 3u) << 1;
    const uint out_r = (t_idx >> 2) + 8u * (j0 >> 2);
    const uint in0   = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);
    const uint in1   = in0 + 1u;
    const int  end_bit = int(((2u * tid + 2u) * rate_n) >> 4);

    float acc = 0.0f;
    for (uint kt = 0u; kt < kt_n; ++kt) {
        device const uint* tile = W + band_base + ulong(kt) * kt_stride;
        const uint cw = read_window16(tile, W_words, end_bit);
        const half2 w = decode_pair1(cw, pr);
        acc = fma(float(w.x), hp[kt * 16u + in0], acc);
        acc = fma(float(w.y), hp[kt * 16u + in1], acc);
    }

    threadgroup float partial[16][8];
    partial[out_r][in0 >> 1] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float sum = 0.0f;
        for (uint i = 0u; i < 8u; ++i) sum += partial[tid][i];
        d_inner[ulong(k) * ulong(p.n_embd) + nt * 16u + tid] = sum;
    }
}

// Batched post-Hadamard (down) for all top_k experts -> parts[top_k, n_embd]
// Dispatch: grid = (n_embd / 128, top_k, 1), tg = (128, 1, 1)
kernel void stq_batched_down_post_f32(
    device const uchar*      experts [[buffer(0)]],
    device const ExpertDesc* descs   [[buffer(1)]],
    device const int32_t*    top_ids [[buffer(2)]],
    device const float*      d_inner [[buffer(3)]],  // [top_k, n_embd]
    device float*            parts   [[buffer(4)]],  // [top_k, n_embd]
    constant BatchedStqParams& p     [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint  tid                        [[thread_index_in_threadgroup]])
{
    const uint blk   = tgid.x;
    const uint k     = tgid.y;
    const uint total = p.n_tokens * p.top_k;
    const uint idx   = blk * 128u + tid;
    if (k >= total || idx >= p.n_embd) return;
    const ExpertDesc ed = descs[p.layer_base + uint(top_ids[k])];
    device const half* svh_d = (device const half*)(experts + ed.vec_off + 4ul * ulong(p.n_embd + p.n_ff) + 2ul * ulong(p.n_ff));

    threadgroup float buf[128];
    buf[tid] = d_inner[ulong(k) * ulong(p.n_embd) + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1u; h < 128u; h <<= 1) {
        const float a = buf[tid], b = buf[tid ^ h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = (tid & h) ? (b - a) : (a + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    parts[ulong(k) * ulong(p.n_embd) + idx] = buf[tid] * rsqrt(128.0f) * float(svh_d[idx]);
}

// =============================================================================
// Expert-Grouped Batched STQ-PAIR1 Prefill (eliminates redundant weight reads!)
// =============================================================================
// For a chunk of T tokens (T <= 64, total_slots = T * top_k <= 512):
//   1. stq_group_slots_f32 (1 TG, 256 threads): counts slots per expert e in [0, 512),
//      partitions each expert's slots into groups of up to 4 slots, and writes:
//        - grp_expert[g] : expert id
//        - grp_count[g]  : 1..4 slots in this group
//        - grp_slots[g*4 + 0..3] : original slot indices [0..total_slots-1]
//        - n_groups[0]   : total number of groups (typically 30-50% fewer than total_slots!)
//   2. stq_grouped_gu_gemm_f32: dispatches grid = (n_ff / 16, total_slots, 2) with early-exit
//      when g >= n_groups[0], decoding each 16x16 STQ tile ONCE and multiplying by up to 4
//      x_prep vectors in registers!
//   3. stq_grouped_down_gemm_f32: same for down projection (grid = (n_embd / 16, total_slots, 1)).

struct GroupSlotsParams {
    uint total_slots;  // T * top_k (<= 512)
    uint n_expert;     // 512
};

kernel void stq_group_slots_f32(
    device const int32_t*      top_ids    [[buffer(0)]],  // [total_slots]
    device uint*               grp_expert [[buffer(1)]],  // [total_slots]
    device uint*               grp_count  [[buffer(2)]],  // [total_slots]
    device uint*               grp_slots  [[buffer(3)]],  // [total_slots * 4]
    device uint*               n_groups   [[buffer(4)]],  // [1]
    constant GroupSlotsParams& p          [[buffer(5)]],
    uint tid                              [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    // 512 experts, <= 1024 slots (T <= 128): O(N) counting sort in threadgroup memory!
    threadgroup int head[512];
    threadgroup int next_s[1024];
    for (uint e = 0u; e < p.n_expert; ++e) head[e] = -1;
    for (uint s = 0u; s < p.total_slots; ++s) {
        const uint e = uint(top_ids[s]);
        next_s[s] = head[e];
        head[e] = int(s);
    }
    uint g = 0u;
    for (uint e = 0u; e < p.n_expert; ++e) {
        int cur = head[e];
        while (cur >= 0) {
            uint cnt = 0u;
            while (cur >= 0 && cnt < 4u) {
                grp_slots[g * 4u + cnt] = uint(cur);
                cur = next_s[cur];
                ++cnt;
            }
            grp_expert[g] = e;
            grp_count[g]  = cnt;
            ++g;
        }
    }
    n_groups[0] = g;
}

// Grouped STQ-PAIR1 Gate & Up GEMM: decodes each 16x16 STQ weight tile ONCE across 1..4 slots!
// Dispatch: grid = (n_ff / 16, total_slots, 2), tg = (128, 1, 1)
kernel void stq_grouped_gu_gemm_f32(
    device const uchar*      experts    [[buffer(0)]],
    device const ExpertDesc* descs      [[buffer(1)]],
    device const uint*       grp_expert [[buffer(2)]],
    device const uint*       grp_count  [[buffer(3)]],
    device const uint*       grp_slots  [[buffer(4)]],
    device const uint*       n_groups   [[buffer(5)]],
    device const float*      x_prep     [[buffer(6)]],  // [2, total_slots, n_embd]
    device float*            y_inner    [[buffer(7)]],  // [2, total_slots, n_ff]
    constant BatchedStqParams& p        [[buffer(8)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    const uint nt = tgid.x;
    const uint g  = tgid.y;
    const uint gu = tgid.z;
    if (g >= n_groups[0] || nt >= (p.n_ff >> 4)) return;

    const uint total = p.n_tokens * p.top_k;
    const uint e     = grp_expert[g];
    const uint cnt   = grp_count[g];
    const uint s0    = grp_slots[g * 4u + 0u];
    const uint s1    = (cnt > 1u) ? grp_slots[g * 4u + 1u] : s0;
    const uint s2    = (cnt > 2u) ? grp_slots[g * 4u + 2u] : s0;
    const uint s3    = (cnt > 3u) ? grp_slots[g * 4u + 3u] : s0;

    const ExpertDesc ed = descs[p.layer_base + e];
    const uint rate_n   = ed.n_gu;
    const uint W_words  = rate_n >> 1;
    const PairRow pr    = kPairRows[(rate_n - 24u) >> 1];
    const uint kt_n     = p.n_embd >> 4;
    device const uint* W = (device const uint*)(experts + (gu == 0u ? ed.gate_off : ed.up_off));
    const ulong gu_off   = ulong(gu) * ulong(total);
    device const float* xp0 = x_prep + (gu_off + ulong(s0)) * ulong(p.n_embd);
    device const float* xp1 = x_prep + (gu_off + ulong(s1)) * ulong(p.n_embd);
    device const float* xp2 = x_prep + (gu_off + ulong(s2)) * ulong(p.n_embd);
    device const float* xp3 = x_prep + (gu_off + ulong(s3)) * ulong(p.n_embd);

    const ulong band_base = ulong(nt >> 1) * ulong(kt_n) * 2ul * ulong(W_words) + ulong(nt & 1u) * ulong(W_words);
    const ulong kt_stride = 2ul * ulong(W_words);

    const uint t_idx = tid >> 2;
    const uint j0    = (tid & 3u) << 1;
    const uint out_r = (t_idx >> 2) + 8u * (j0 >> 2);
    const uint in0   = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);
    const uint in1   = in0 + 1u;
    const int  end_bit = int(((2u * tid + 2u) * rate_n) >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kt = 0u; kt < kt_n; ++kt) {
        device const uint* tile = W + band_base + ulong(kt) * kt_stride;
        const uint cw = read_window16(tile, W_words, end_bit);
        const half2 w = decode_pair1(cw, pr);
        const float wx = float(w.x), wy = float(w.y);
        const uint k0 = kt * 16u + in0;
        const uint k1 = kt * 16u + in1;
        a0 = fma(wx, xp0[k0], a0); a0 = fma(wy, xp0[k1], a0);
        if (cnt > 1u) { a1 = fma(wx, xp1[k0], a1); a1 = fma(wy, xp1[k1], a1); }
        if (cnt > 2u) { a2 = fma(wx, xp2[k0], a2); a2 = fma(wy, xp2[k1], a2); }
        if (cnt > 3u) { a3 = fma(wx, xp3[k0], a3); a3 = fma(wy, xp3[k1], a3); }
    }

    threadgroup float p0[16][8], p1[16][8], p2[16][8], p3[16][8];
    p0[out_r][in0 >> 1] = a0;
    if (cnt > 1u) p1[out_r][in0 >> 1] = a1;
    if (cnt > 2u) p2[out_r][in0 >> 1] = a2;
    if (cnt > 3u) p3[out_r][in0 >> 1] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            r0 += p0[tid][i];
            if (cnt > 1u) r1 += p1[tid][i];
            if (cnt > 2u) r2 += p2[tid][i];
            if (cnt > 3u) r3 += p3[tid][i];
        }
        y_inner[(gu_off + ulong(s0)) * ulong(p.n_ff) + nt * 16u + tid] = r0;
        if (cnt > 1u) y_inner[(gu_off + ulong(s1)) * ulong(p.n_ff) + nt * 16u + tid] = r1;
        if (cnt > 2u) y_inner[(gu_off + ulong(s2)) * ulong(p.n_ff) + nt * 16u + tid] = r2;
        if (cnt > 3u) y_inner[(gu_off + ulong(s3)) * ulong(p.n_ff) + nt * 16u + tid] = r3;
    }
}

// Grouped STQ-PAIR1 Down GEMM: decodes each 16x16 STQ weight tile ONCE across 1..4 slots!
// Dispatch: grid = (n_embd / 16, total_slots, 1), tg = (128, 1, 1)
kernel void stq_grouped_down_gemm_f32(
    device const uchar*      experts    [[buffer(0)]],
    device const ExpertDesc* descs      [[buffer(1)]],
    device const uint*       grp_expert [[buffer(2)]],
    device const uint*       grp_count  [[buffer(3)]],
    device const uint*       grp_slots  [[buffer(4)]],
    device const uint*       n_groups   [[buffer(5)]],
    device const float*      h_prep     [[buffer(6)]],  // [total_slots, n_ff]
    device float*            d_inner    [[buffer(7)]],  // [total_slots, n_embd]
    constant BatchedStqParams& p        [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint  tid                           [[thread_index_in_threadgroup]])
{
    const uint nt = tgid.x;
    const uint g  = tgid.y;
    if (g >= n_groups[0] || nt >= (p.n_embd >> 4)) return;

    const uint e   = grp_expert[g];
    const uint cnt = grp_count[g];
    const uint s0  = grp_slots[g * 4u + 0u];
    const uint s1  = (cnt > 1u) ? grp_slots[g * 4u + 1u] : s0;
    const uint s2  = (cnt > 2u) ? grp_slots[g * 4u + 2u] : s0;
    const uint s3  = (cnt > 3u) ? grp_slots[g * 4u + 3u] : s0;

    const ExpertDesc ed = descs[p.layer_base + e];
    const uint rate_n   = ed.n_dn;
    const uint W_words  = rate_n >> 1;
    const PairRow pr    = kPairRows[(rate_n - 24u) >> 1];
    const uint kt_n     = p.n_ff >> 4;
    device const uint* W = (device const uint*)(experts + ed.down_off);
    device const float* hp0 = h_prep + ulong(s0) * ulong(p.n_ff);
    device const float* hp1 = h_prep + ulong(s1) * ulong(p.n_ff);
    device const float* hp2 = h_prep + ulong(s2) * ulong(p.n_ff);
    device const float* hp3 = h_prep + ulong(s3) * ulong(p.n_ff);

    const ulong band_base = ulong(nt >> 1) * ulong(kt_n) * 2ul * ulong(W_words) + ulong(nt & 1u) * ulong(W_words);
    const ulong kt_stride = 2ul * ulong(W_words);

    const uint t_idx = tid >> 2;
    const uint j0    = (tid & 3u) << 1;
    const uint out_r = (t_idx >> 2) + 8u * (j0 >> 2);
    const uint in0   = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);
    const uint in1   = in0 + 1u;
    const int  end_bit = int(((2u * tid + 2u) * rate_n) >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kt = 0u; kt < kt_n; ++kt) {
        device const uint* tile = W + band_base + ulong(kt) * kt_stride;
        const uint cw = read_window16(tile, W_words, end_bit);
        const half2 w = decode_pair1(cw, pr);
        const float wx = float(w.x), wy = float(w.y);
        const uint k0 = kt * 16u + in0;
        const uint k1 = kt * 16u + in1;
        a0 = fma(wx, hp0[k0], a0); a0 = fma(wy, hp0[k1], a0);
        if (cnt > 1u) { a1 = fma(wx, hp1[k0], a1); a1 = fma(wy, hp1[k1], a1); }
        if (cnt > 2u) { a2 = fma(wx, hp2[k0], a2); a2 = fma(wy, hp2[k1], a2); }
        if (cnt > 3u) { a3 = fma(wx, hp3[k0], a3); a3 = fma(wy, hp3[k1], a3); }
    }

    threadgroup float p0[16][8], p1[16][8], p2[16][8], p3[16][8];
    p0[out_r][in0 >> 1] = a0;
    if (cnt > 1u) p1[out_r][in0 >> 1] = a1;
    if (cnt > 2u) p2[out_r][in0 >> 1] = a2;
    if (cnt > 3u) p3[out_r][in0 >> 1] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            r0 += p0[tid][i];
            if (cnt > 1u) r1 += p1[tid][i];
            if (cnt > 2u) r2 += p2[tid][i];
            if (cnt > 3u) r3 += p3[tid][i];
        }
        d_inner[ulong(s0) * ulong(p.n_embd) + nt * 16u + tid] = r0;
        if (cnt > 1u) d_inner[ulong(s1) * ulong(p.n_embd) + nt * 16u + tid] = r1;
        if (cnt > 2u) d_inner[ulong(s2) * ulong(p.n_embd) + nt * 16u + tid] = r2;
        if (cnt > 3u) d_inner[ulong(s3) * ulong(p.n_embd) + nt * 16u + tid] = r3;
    }
}

// =============================================================================
// Fused Decode Epilogue: STQ Down Post-Hadamard + MoE Combine + HC Residual Write
// Eliminates 2 dispatches, 2 GPU memory barriers, and parts[8, 2048] DRAM traffic
// per layer (80 dispatches & 80 barriers saved per decoded token!).
// Dispatch: grid = (n_embd / 128, 1, 1), tg = (128, 1, 1)
// =============================================================================
struct FusedMoeHcParams {
    uint n_embd;
    uint n_ff;
    uint layer_base;
    uint top_k;
    uint hc;
};

kernel void stq_down_post_combine_hc_f32(
    device const uchar*      experts   [[buffer(0)]],
    device const ExpertDesc* descs     [[buffer(1)]],
    device const int32_t*    top_ids   [[buffer(2)]],
    device const float*      top_w     [[buffer(3)]],  // [top_k]
    device const float*      d_inner   [[buffer(4)]],  // [top_k, n_embd]
    device const float*      sh_out    [[buffer(5)]],  // [n_embd]
    device const float*      sh_scalar [[buffer(6)]],  // [1]
    device const float*      inj       [[buffer(7)]],  // [hc]
    device float*            R         [[buffer(8)]],  // [hc, n_embd]
    constant FusedMoeHcParams& p       [[buffer(9)]],
    uint blk                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    const uint idx = blk * 128u + tid;
    if (idx >= p.n_embd) return;

    threadgroup float buf[128];
    const float inv = rsqrt(128.0f);
    float acc = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        const ExpertDesc ed = descs[p.layer_base + uint(top_ids[k])];
        device const half* svh_d = (device const half*)(experts + ed.vec_off + 4ul * ulong(p.n_embd + p.n_ff) + 2ul * ulong(p.n_ff));
        buf[tid] = d_inner[ulong(k) * ulong(p.n_embd) + idx];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 1u; h < 128u; h <<= 1) {
            const float a = buf[tid], b = buf[tid ^ h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[tid] = (tid & h) ? (b - a) : (a + b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float part_d = buf[tid] * inv * float(svh_d[idx]);
        acc = fma(top_w[k], part_d, acc);
    }

    const float sg = 1.0f / (1.0f + exp(-sh_scalar[0]));
    const float bo_d = fma(sh_out[idx], sg, acc);
    const float inv_hc = 1.0f / float(p.hc);
    for (uint c = 0u; c < p.hc; ++c) {
        const float g = 2.0f / (1.0f + exp(-inj[c] * inv_hc));
        R[ulong(c) * ulong(p.n_embd) + idx] += bo_d * g;
    }
}
