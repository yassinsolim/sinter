// src/gpu/metal/kernels/gemm_nax.metal
// Metal 4 M5 Neural Accelerator (NAX) prefill GEMM kernels using mpp::tensor_ops::matmul2d.
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmParams {
    int M;
    int N;
    int K;
};

// -----------------------------------------------------------------------------
// 1. NAX FP16 x FP16 -> FP32 GEMM (C[M, N] = A[M, K] * B[N, K]^T)
//    Uses 64x64 output tile with 4 simdgroups (128 threads/TG) targeting M5 NAX.
//    Note: Metal tensor<T, dextents<int32_t, 2>> uses extent(0)=inner(cols), extent(1)=outer(rows).
// -----------------------------------------------------------------------------
kernel void gemm_nax_f16_nt(
    device half*         A_ptr [[buffer(0)]],
    device half*         B_ptr [[buffer(1)]],
    device float*        C_ptr [[buffer(2)]],
    constant GemmParams& p     [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]])
{
    // A is [M, K] row-major -> extents(K, M)
    // B is [N, K] row-major (transposed right) -> extents(K, N)
    // C is [M, N] row-major -> extents(N, M)
    auto A = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(p.K, p.M));
    auto B = tensor<device half,  dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(p.K, p.N));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(p.N, p.M));

    constexpr auto desc = matmul2d_descriptor(
        64,                                  // m tile
        64,                                  // n tile
        static_cast<int>(dynamic_extent),    // k dynamic
        false,                               // transpose_left
        true,                                // transpose_right (B is [N, K])
        false                                // relaxed_precision
    );

    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tgid.y) * 64;
    const int n0 = int(tgid.x) * 64;
    if (m0 >= p.M || n0 >= p.N) return;

    auto sA = A.slice(0, m0);
    auto sB = B.slice(0, n0);
    auto sC = C.slice(n0, m0);

    // Zero-init cooperative accumulator so C doesn't need a separate memset pass
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(sA, sB, cT);
    cT.store(sC);
}

// -----------------------------------------------------------------------------
// 2. NAX INT8 x INT8 -> FP32 GEMM with per-row weight scales (Qwen4 dense_i8 prefill!)
//    C[M, N] = (A_i8[M, K] * B_i8[N, K]^T) * (a_scales[M] * b_scales[N])
// -----------------------------------------------------------------------------
kernel void gemm_nax_i8_nt(
    device int8_t*       A_ptr    [[buffer(0)]],
    device int8_t*       B_ptr    [[buffer(1)]],
    device const float*  a_scales [[buffer(2)]],
    device const float*  b_scales [[buffer(3)]],
    device float*        C_ptr    [[buffer(4)]],
    constant GemmParams& p        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]])
{
    auto A = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(p.K, p.M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(p.K, p.N));
    auto C = tensor<device float,  dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(p.N, p.M));

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false
    );

    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tgid.y) * 64;
    const int n0 = int(tgid.x) * 64;
    if (m0 >= p.M || n0 >= p.N) return;

    auto sA = A.slice(0, m0);
    auto sB = B.slice(0, n0);
    auto sC = C.slice(n0, m0);

    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(sA, sB, cT);

    // Epilogue: apply per-row activation scale * per-output-row weight scale in registers
    auto fT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i); // idx[0]=n_local, idx[1]=m_local
            const int gm = m0 + idx[1];
            const int gn = n0 + idx[0];
            const float sc = (gm < p.M && gn < p.N) ? (a_scales[gm] * b_scales[gn]) : 0.0f;
            fT[i] = float(cT[i]) * sc;
        }
    }
    fT.store(sC);
}

// -----------------------------------------------------------------------------
// 3. NAX NVFP4 Prefill GEMM: C[M, N] = matrix_scale * A_f16[M, K] * dequant(W_nvfp4[N, K])^T
//    Keeps weights compressed in NVFP4 (4.5 bits/weight) and expands a 64x64 K-tile into
//    threadgroup FP16 memory (8 KiB), then invokes M5 NAX mpp::tensor_ops::matmul2d on the tile!
//    No full-weight FP16 copy in RAM; 4 simdgroups (128 threads) per threadgroup.
// -----------------------------------------------------------------------------
struct GemmNvfp4Params {
    int M;
    int N;
    int K;
    float matrix_scale;
};

kernel void gemm_nax_nvfp4_nt(
    device half*              A_ptr [[buffer(0)]],
    device const block_nvfp4* W_ptr [[buffer(1)]],
    device float*             C_ptr [[buffer(2)]],
    constant GemmNvfp4Params& p     [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint  tid                       [[thread_index_in_threadgroup]])
{
    const int m0 = int(tgid.y) * 64;
    const int n0 = int(tgid.x) * 64;
    if (m0 >= p.M || n0 >= p.N) return;

    // Threadgroup staging tile for dequantized B: 64 rows (N) x 64 cols (K) of half = 8192 bytes
    threadgroup half B_tile[64 * 64];

    auto A = tensor<device half,      dextents<int32_t, 2>, tensor_inline>(A_ptr,  dextents<int32_t, 2>(p.K, p.M));
    auto B = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B_tile, dextents<int32_t, 2>(64, 64));
    auto C = tensor<device float,     dextents<int32_t, 2>, tensor_inline>(C_ptr,  dextents<int32_t, 2>(p.N, p.M));

    constexpr auto desc = matmul2d_descriptor(
        64,                                              // m tile
        64,                                              // n tile
        64,                                              // k tile (exact match to 1 NVFP4 block = 64 values!)
        false,                                           // transpose_left
        true,                                            // transpose_right (B_tile is [64, 64] row-major)
        false,                                           // relaxed_precision
        matmul2d_descriptor::mode::multiply_accumulate   // accumulate across K-blocks!
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA_init = A.slice(0, m0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA_init), decltype(B), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint n_blocks = uint(p.K) / 64u;
    // 128 threads cooperatively dequantize 64 rows x 1 block (64 vals/row) = 4096 halfs = 32 halfs/thread
    // Each thread handles 2 sub-blocks (tid >> 1 = row_local 0..63, (tid & 1) * 2 + {0,1} = sub-blocks)
    const uint row_local = tid >> 1;          // 0..63
    const uint sb_pair   = (tid & 1u) * 2u;   // 0 or 2
    const int  g_row     = n0 + int(row_local);

    for (uint b = 0; b < n_blocks; ++b) {
        if (g_row < p.N) {
            device const block_nvfp4& blk = W_ptr[ulong(g_row) * ulong(n_blocks) + ulong(b)];
            for (uint s_off = 0; s_off < 2u; ++s_off) {
                const uint sb = sb_pair + s_off;
                const float sc = decode_ue4m3(blk.d[sb]);
                const ushort4 q = *(device const ushort4*)(blk.qs + sb * 8u);
                threadgroup half* dst = B_tile + row_local * 64u + sb * 16u;

                dst[ 0] = half(decode_e2m1((q.x >>  0) & 0xFu) * sc);
                dst[ 8] = half(decode_e2m1((q.x >>  4) & 0xFu) * sc);
                dst[ 1] = half(decode_e2m1((q.x >>  8) & 0xFu) * sc);
                dst[ 9] = half(decode_e2m1((q.x >> 12) & 0xFu) * sc);

                dst[ 2] = half(decode_e2m1((q.y >>  0) & 0xFu) * sc);
                dst[10] = half(decode_e2m1((q.y >>  4) & 0xFu) * sc);
                dst[ 3] = half(decode_e2m1((q.y >>  8) & 0xFu) * sc);
                dst[11] = half(decode_e2m1((q.y >> 12) & 0xFu) * sc);

                dst[ 4] = half(decode_e2m1((q.z >>  0) & 0xFu) * sc);
                dst[12] = half(decode_e2m1((q.z >>  4) & 0xFu) * sc);
                dst[ 5] = half(decode_e2m1((q.z >>  8) & 0xFu) * sc);
                dst[13] = half(decode_e2m1((q.z >> 12) & 0xFu) * sc);

                dst[ 6] = half(decode_e2m1((q.w >>  0) & 0xFu) * sc);
                dst[14] = half(decode_e2m1((q.w >>  4) & 0xFu) * sc);
                dst[ 7] = half(decode_e2m1((q.w >>  8) & 0xFu) * sc);
                dst[15] = half(decode_e2m1((q.w >> 12) & 0xFu) * sc);
            }
        } else {
            threadgroup half* dst = B_tile + row_local * 64u + sb_pair * 16u;
            for (uint i = 0; i < 32u; ++i) dst[i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = A.slice(int(b * 64u), m0);
        op.run(sA, B, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.matrix_scale != 1.0f) {
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] *= p.matrix_scale;
        }
    }
    auto sC = C.slice(n0, m0);
    cT.store(sC);
}

// -----------------------------------------------------------------------------
// 4. FP32 -> FP16 row cast for FP16-activation NAX GEMM (no INT8 quant error!)
//    Dispatch: grid = ((M * K + 255) / 256, 1, 1), tg = (256, 1, 1)
// -----------------------------------------------------------------------------
kernel void cast_f32_to_f16_vec(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid < n) dst[gid] = half(src[gid]);
}

// -----------------------------------------------------------------------------
// 5. NAX FP16-activation x INT8-weight -> FP32 GEMM (Qwen4 dense_i8 prefill!)
//    C[M, N] = (A_f16[M, K] * float(B_i8[N, K])^T) * b_scales[N]
//    Eliminates INT8 activation quantization error while using M5 NAX tensor_ops!
//    Stages 64x64 INT8 weight tile into threadgroup FP16 (8 KiB) per K-block.
//    Dispatch: grid = ((N + 63) / 64, (M + 63) / 64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_nax_f16_i8w_nt(
    device half*         A_ptr    [[buffer(0)]],  // [M, K] FP16
    device const char4*  B_ptr    [[buffer(1)]],  // [N, K/4] INT8
    device const float*  b_scales [[buffer(2)]],  // [N] FP32
    device float*        C_ptr    [[buffer(3)]],  // [M, N] FP32
    constant GemmParams& p        [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint  tid                     [[thread_index_in_threadgroup]])
{
    const int m0 = int(tgid.y) * 64;
    const int n0 = int(tgid.x) * 64;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half B_tile[64 * 64];

    auto A = tensor<device half,      dextents<int32_t, 2>, tensor_inline>(A_ptr,  dextents<int32_t, 2>(p.K, p.M));
    auto B = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(B_tile, dextents<int32_t, 2>(64, 64));
    auto C = tensor<device float,     dextents<int32_t, 2>, tensor_inline>(C_ptr,  dextents<int32_t, 2>(p.N, p.M));

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA_init = A.slice(0, m0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA_init), decltype(B), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    const uint K4 = uint(p.K) >> 2;
    const uint n_blocks = uint(p.K) / 64u;
    // 128 threads load 64 rows x 64 INT8 = 1024 char4 (8 char4 = 32 halfs per thread)
    const uint row_local = tid >> 1;          // 0..63
    const uint half_blk  = (tid & 1u) * 8u;   // 0 or 8 (char4 units -> 32 elements)
    const int  g_row     = n0 + int(row_local);

    for (uint b = 0; b < n_blocks; ++b) {
        threadgroup half* dst = B_tile + row_local * 64u + half_blk * 4u;
        if (g_row < p.N) {
            device const char4* src = B_ptr + ulong(g_row) * ulong(K4) + ulong(b * 16u + half_blk);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8u; ++i) {
                const char4 q = src[i];
                dst[i * 4u + 0u] = half(q.x);
                dst[i * 4u + 1u] = half(q.y);
                dst[i * 4u + 2u] = half(q.z);
                dst[i * 4u + 3u] = half(q.w);
            }
        } else {
            for (uint i = 0; i < 32u; ++i) dst[i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = A.slice(int(b * 64u), m0);
        op.run(sA, B, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int gn = n0 + idx[0];
            cT[i] *= (gn < p.N) ? b_scales[gn] : 0.0f;
        }
    }
    auto sC = C.slice(n0, m0);
    cT.store(sC);
}
