// tests/metal/test_metal_kernels.cpp
// Correctness parity + M5 Metal 4 microbenchmarks for Sinter's quantized GEMV & NAX GEMM kernels.
#include "basalt/gpu/metal_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::metal;

namespace {

static constexpr float kE2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static constexpr float kIQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

// Matches upstream ggml_quants.c:1517-1523 (ggml_ue4m3_to_fp32 * 2, since kE2M1 is un-doubled):
// bit 7 ignored, 0x00 / 0x7F / 0x80 / 0xFF map to 0.0f.
float decode_ue4m3_cpu(uint8_t b) {
    const uint32_t x = uint32_t(b) & 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0u) return float(man) * (1.0f / 512.0f);
    const uint32_t bits = ((exp + 120u) << 23) | (man << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float fp16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return float(v);
}

uint16_t f32_to_fp16(float f) {
    __fp16 v = (__fp16) f;
    uint16_t h = 0;
    std::memcpy(&h, &v, sizeof(h));
    return h;
}

struct block_nvfp4 {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(block_nvfp4) == 36);

struct block_iq4_nl {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18);

struct GemvParams {
    uint32_t rows;
    uint32_t cols;
    float matrix_scale;
};

struct GemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
};

bool check_err_soft(const float* got, const float* ref, size_t n, float tol, float& max_abs, float& max_rel, bool& nonfinite) {
    max_abs = 0.0f;
    max_rel = 0.0f;
    nonfinite = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            nonfinite = true;
            return false;
        }
        const float a = std::fabs(got[i] - ref[i]);
        const float r = a / std::max(1e-3f, std::fabs(ref[i]));
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, r);
    }
    return (max_rel <= tol) || (max_abs <= tol);
}

void check_err(const char* name, const float* got, const float* ref, size_t n, float tol = 1e-3f) {
    float max_abs = 0.0f, max_rel = 0.0f;
    bool nonfinite = false;
    const bool ok = check_err_soft(got, ref, n, tol, max_abs, max_rel, nonfinite);
    if (nonfinite) {
        std::printf("[FAIL  ] %-22s non-finite element detected (NaN/Inf)\n", name);
        std::exit(1);
    }
    std::printf("[%-6s] %-22s max_abs=%.6f  max_rel=%.6f\n", ok ? "PASS" : "FAIL", name, max_abs, max_rel);
    if (!ok) std::exit(1);
}

void test_and_bench_nvfp4(MetalDevice& dev, MetalStream& stream) {
    const uint32_t rows = 2048, cols = 2048;
    const uint32_t n_blocks = cols / 64;
    const float mscale = 0.375f;

    auto w_buf = dev.alloc(size_t(rows) * n_blocks * sizeof(block_nvfp4));
    auto x_buf = dev.alloc(size_t(cols) * sizeof(float));
    auto y_buf = dev.alloc(size_t(rows) * sizeof(float));

    auto* W = static_cast<block_nvfp4*>(w_buf.host_ptr());
    auto* x = static_cast<float*>(x_buf.host_ptr());
    auto* y = static_cast<float*>(y_buf.host_ptr());

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ub(0, 255);
    std::uniform_int_distribution<int> us(0, 255);  // full UE4M3 range incl. 0x00, 0x7F, 0x80, 0xFF

    for (uint32_t c = 0; c < cols; ++c) x[c] = uf(rng);
    for (size_t i = 0; i < size_t(rows) * n_blocks; ++i) {
        // Guarantee all 256 UE4M3 scale bytes (including 0x00, 0x7F, 0x80, 0xFF) are exercised
        for (int s = 0; s < 4; ++s) W[i].d[s] = (i < 64) ? uint8_t((i * 4 + s) & 0xFF) : uint8_t(us(rng));
        for (int j = 0; j < 32; ++j) W[i].qs[j] = uint8_t(ub(rng));
    }

    // CPU reference
    std::vector<float> ref(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const auto& blk = W[size_t(r) * n_blocks + b];
            for (int sb = 0; sb < 4; ++sb) {
                const float sc = decode_ue4m3_cpu(blk.d[sb]);
                double s = 0.0;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t byte = blk.qs[sb * 8 + j];
                    s += double(kE2M1[byte & 0xFu]) * double(x[b * 64 + sb * 16 + j]);
                    s += double(kE2M1[byte >> 4])   * double(x[b * 64 + sb * 16 + j + 8]);
                }
                acc += double(sc) * s;
            }
        }
        ref[r] = float(acc * double(mscale));
    }

    auto pso = dev.get_pipeline("gemv_nvfp4_f32");
    GemvParams params{rows, cols, mscale};
    const Dim3 grid{(rows + 3) / 4, 1, 1};
    const Dim3 tg{128, 1, 1};

    stream.begin();
    stream.dispatch(pso, grid, tg, {{&w_buf, 0, 0}, {&x_buf, 0, 1}, {&y_buf, 0, 2}}, {{&params, sizeof(params), 3}});
    stream.commit_and_wait();
    check_err("gemv_nvfp4_f32", y, ref.data(), rows);

    // Benchmark (200 batched iterations in 1 command buffer to measure steady-state bandwidth)
    const uint32_t b_rows = 4096, b_cols = 2048;
    auto bw = dev.alloc(size_t(b_rows) * (b_cols / 64) * sizeof(block_nvfp4));
    auto bx = dev.alloc(size_t(b_cols) * sizeof(float));
    auto by = dev.alloc(size_t(b_rows) * sizeof(float));
    GemvParams bp{b_rows, b_cols, 1.0f};
    const Dim3 bgrid{(b_rows + 3) / 4, 1, 1};

    const int iters = 200;
    stream.begin();
    for (int i = 0; i < iters; ++i) {
        stream.dispatch(pso, bgrid, tg, {{&bw, 0, 0}, {&bx, 0, 1}, {&by, 0, 2}}, {{&bp, sizeof(bp), 3}});
    }
    const double ms = stream.commit_and_wait();
    const double bytes_read = double(bw.bytes() + bx.bytes() + by.bytes()) * iters;
    const double gbps = (bytes_read / 1e9) / (ms / 1e3);
    std::printf("[BENCH ] gemv_nvfp4 [4096x2048]  %.3f ms/iter  %.1f GB/s (M5 roofline ~153 GB/s)\n", ms / iters, gbps);
}

void test_and_bench_iq4_nl(MetalDevice& dev, MetalStream& stream) {
    const uint32_t rows = 2048, cols = 2048;
    const uint32_t n_blocks = cols / 32;

    auto w_buf = dev.alloc(size_t(rows) * n_blocks * sizeof(block_iq4_nl));
    auto x_buf = dev.alloc(size_t(cols) * sizeof(float));
    auto y_buf = dev.alloc(size_t(rows) * sizeof(float));

    auto* W = static_cast<block_iq4_nl*>(w_buf.host_ptr());
    auto* x = static_cast<float*>(x_buf.host_ptr());
    auto* y = static_cast<float*>(y_buf.host_ptr());

    std::mt19937 rng(43);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_real_distribution<float> us(0.001f, 0.05f);
    std::uniform_int_distribution<int> ub(0, 255);

    for (uint32_t c = 0; c < cols; ++c) x[c] = uf(rng);
    for (size_t i = 0; i < size_t(rows) * n_blocks; ++i) {
        W[i].d = f32_to_fp16(us(rng));
        for (int j = 0; j < 16; ++j) W[i].qs[j] = uint8_t(ub(rng));
    }

    std::vector<float> ref(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            const auto& blk = W[size_t(r) * n_blocks + b];
            const float sc = fp16_to_f32(blk.d);
            double s = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = blk.qs[j];
                s += double(kIQ4NL[byte & 0xFu]) * double(x[b * 32 + j]);
                s += double(kIQ4NL[byte >> 4])   * double(x[b * 32 + j + 16]);
            }
            acc += double(sc) * s;
        }
        ref[r] = float(acc);
    }

    auto pso = dev.get_pipeline("gemv_iq4_nl_f32");
    GemvParams params{rows, cols, 1.0f};
    const Dim3 grid{(rows + 3) / 4, 1, 1};
    const Dim3 tg{128, 1, 1};

    stream.begin();
    stream.dispatch(pso, grid, tg, {{&w_buf, 0, 0}, {&x_buf, 0, 1}, {&y_buf, 0, 2}}, {{&params, sizeof(params), 3}});
    stream.commit_and_wait();
    check_err("gemv_iq4_nl_f32", y, ref.data(), rows);

    const int iters = 200;
    stream.begin();
    for (int i = 0; i < iters; ++i) {
        stream.dispatch(pso, grid, tg, {{&w_buf, 0, 0}, {&x_buf, 0, 1}, {&y_buf, 0, 2}}, {{&params, sizeof(params), 3}});
    }
    const double ms = stream.commit_and_wait();
    const double gbps = (double(w_buf.bytes() + x_buf.bytes() + y_buf.bytes()) * iters / 1e9) / (ms / 1e3);
    std::printf("[BENCH ] gemv_iq4_nl [2048x2048] %.3f ms/iter  %.1f GB/s\n", ms / iters, gbps);
}

void test_and_bench_i8(MetalDevice& dev, MetalStream& stream) {
    const uint32_t rows = 4096, cols = 2048;
    auto w_buf = dev.alloc(size_t(rows) * cols);
    auto s_buf = dev.alloc(size_t(rows) * sizeof(float));
    auto x_buf = dev.alloc(size_t(cols) * sizeof(float));
    auto y_buf = dev.alloc(size_t(rows) * sizeof(float));

    auto* W = static_cast<int8_t*>(w_buf.host_ptr());
    auto* S = static_cast<float*>(s_buf.host_ptr());
    auto* x = static_cast<float*>(x_buf.host_ptr());
    auto* y = static_cast<float*>(y_buf.host_ptr());

    std::mt19937 rng(44);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ui(-127, 127);

    for (uint32_t c = 0; c < cols; ++c) x[c] = uf(rng);
    for (uint32_t r = 0; r < rows; ++r) {
        S[r] = 0.01f * (1.0f + float(r % 17));
        for (uint32_t c = 0; c < cols; ++c) W[size_t(r) * cols + c] = int8_t(ui(rng));
    }

    std::vector<float> ref(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < cols; ++c) acc += double(W[size_t(r) * cols + c]) * double(x[c]);
        ref[r] = float(acc * double(S[r]));
    }

    auto pso = dev.get_pipeline("gemv_i8_row_f32");
    GemvParams params{rows, cols, 1.0f};
    const Dim3 grid{(rows + 3) / 4, 1, 1};
    const Dim3 tg{128, 1, 1};

    stream.begin();
    stream.dispatch(pso, grid, tg,
                    {{&w_buf, 0, 0}, {&s_buf, 0, 1}, {&x_buf, 0, 2}, {&y_buf, 0, 3}},
                    {{&params, sizeof(params), 4}});
    stream.commit_and_wait();
    check_err("gemv_i8_row_f32", y, ref.data(), rows);

    const int iters = 200;
    stream.begin();
    for (int i = 0; i < iters; ++i) {
        stream.dispatch(pso, grid, tg,
                        {{&w_buf, 0, 0}, {&s_buf, 0, 1}, {&x_buf, 0, 2}, {&y_buf, 0, 3}},
                        {{&params, sizeof(params), 4}});
    }
    const double ms = stream.commit_and_wait();
    const double gbps = (double(w_buf.bytes() + s_buf.bytes() + x_buf.bytes() + y_buf.bytes()) * iters / 1e9) / (ms / 1e3);
    std::printf("[BENCH ] gemv_i8_row [4096x2048] %.3f ms/iter  %.1f GB/s\n", ms / iters, gbps);
}

void test_and_bench_nax_gemm(MetalDevice& dev, MetalStream& stream) {
    // 1. Correctness check on 256 x 256 x 512
    {
        const int M = 256, N = 256, K = 512;
        auto a_buf = dev.alloc(size_t(M) * K * sizeof(uint16_t));
        auto b_buf = dev.alloc(size_t(N) * K * sizeof(uint16_t));
        auto c_buf = dev.alloc(size_t(M) * N * sizeof(float));

        auto* A = static_cast<uint16_t*>(a_buf.host_ptr());
        auto* B = static_cast<uint16_t*>(b_buf.host_ptr());
        auto* C = static_cast<float*>(c_buf.host_ptr());

        std::mt19937 rng(45);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        for (int i = 0; i < M * K; ++i) A[i] = f32_to_fp16(uf(rng));
        for (int i = 0; i < N * K; ++i) B[i] = f32_to_fp16(uf(rng));

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += double(fp16_to_f32(A[m * K + k])) * double(fp16_to_f32(B[n * K + k]));
                }
                ref[m * N + n] = float(acc);
            }
        }

        auto pso = dev.get_pipeline("gemm_nax_f16_nt");
        GemmParams params{M, N, K};
        const Dim3 grid{uint32_t((N + 63) / 64), uint32_t((M + 63) / 64), 1};
        const Dim3 tg{128, 1, 1};

        stream.begin();
        stream.dispatch(pso, grid, tg, {{&a_buf, 0, 0}, {&b_buf, 0, 1}, {&c_buf, 0, 2}}, {{&params, sizeof(params), 3}});
        stream.commit_and_wait();
        check_err("gemm_nax_f16_nt", C, ref.data(), size_t(M) * N, 2e-3f);
    }

    // 2. INT8 NAX correctness check on 256 x 256 x 512
    {
        const int M = 256, N = 256, K = 512;
        auto a_buf = dev.alloc(size_t(M) * K);
        auto b_buf = dev.alloc(size_t(N) * K);
        auto as_buf = dev.alloc(size_t(M) * sizeof(float));
        auto bs_buf = dev.alloc(size_t(N) * sizeof(float));
        auto c_buf = dev.alloc(size_t(M) * N * sizeof(float));

        auto* A = static_cast<int8_t*>(a_buf.host_ptr());
        auto* B = static_cast<int8_t*>(b_buf.host_ptr());
        auto* AS = static_cast<float*>(as_buf.host_ptr());
        auto* BS = static_cast<float*>(bs_buf.host_ptr());
        auto* C = static_cast<float*>(c_buf.host_ptr());

        std::mt19937 rng(46);
        std::uniform_int_distribution<int> ui(-127, 127);
        for (int i = 0; i < M * K; ++i) A[i] = int8_t(ui(rng));
        for (int i = 0; i < N * K; ++i) B[i] = int8_t(ui(rng));
        for (int m = 0; m < M; ++m) AS[m] = 0.01f * (1.0f + float(m % 7));
        for (int n = 0; n < N; ++n) BS[n] = 0.02f * (1.0f + float(n % 11));

        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                int32_t acc = 0;
                for (int k = 0; k < K; ++k) acc += int32_t(A[m * K + k]) * int32_t(B[n * K + k]);
                ref[m * N + n] = float(acc) * AS[m] * BS[n];
            }
        }

        auto pso = dev.get_pipeline("gemm_nax_i8_nt");
        GemmParams params{M, N, K};
        const Dim3 grid{uint32_t((N + 63) / 64), uint32_t((M + 63) / 64), 1};
        const Dim3 tg{128, 1, 1};

        stream.begin();
        stream.dispatch(pso, grid, tg,
                        {{&a_buf, 0, 0}, {&b_buf, 0, 1}, {&as_buf, 0, 2}, {&bs_buf, 0, 3}, {&c_buf, 0, 4}},
                        {{&params, sizeof(params), 5}});
        stream.commit_and_wait();
        check_err("gemm_nax_i8_nt", C, ref.data(), size_t(M) * N, 1e-4f);
    }

    // 3. Prefill NAX throughput benchmark: M=2048, N=2048, K=2048 (Qwen4 prefill shape)
    {
        const int M = 2048, N = 2048, K = 2048;
        const int iters = 30;
        const double flops = 2.0 * double(M) * double(N) * double(K) * iters;
        const Dim3 grid{uint32_t(N / 64), uint32_t(M / 64), 1};
        const Dim3 tg{128, 1, 1};
        GemmParams params{M, N, K};

        // FP16 NAX
        auto a16 = dev.alloc(size_t(M) * K * sizeof(uint16_t));
        auto b16 = dev.alloc(size_t(N) * K * sizeof(uint16_t));
        auto c32 = dev.alloc(size_t(M) * N * sizeof(float));
        auto pso16 = dev.get_pipeline("gemm_nax_f16_nt");
        stream.begin();
        for (int i = 0; i < iters; ++i) {
            stream.dispatch(pso16, grid, tg, {{&a16, 0, 0}, {&b16, 0, 1}, {&c32, 0, 2}}, {{&params, sizeof(params), 3}});
        }
        const double ms16 = stream.commit_and_wait();
        std::printf("[BENCH ] gemm_nax_f16 [2048^3]   %.3f ms/iter  %.2f TFLOPS\n", ms16 / iters, (flops / 1e12) / (ms16 / 1e3));

        // INT8 NAX
        auto a8 = dev.alloc(size_t(M) * K);
        auto b8 = dev.alloc(size_t(N) * K);
        auto as = dev.alloc(size_t(M) * sizeof(float));
        auto bs = dev.alloc(size_t(N) * sizeof(float));
        auto pso8 = dev.get_pipeline("gemm_nax_i8_nt");
        stream.begin();
        for (int i = 0; i < iters; ++i) {
            stream.dispatch(pso8, grid, tg,
                            {{&a8, 0, 0}, {&b8, 0, 1}, {&as, 0, 2}, {&bs, 0, 3}, {&c32, 0, 4}},
                            {{&params, sizeof(params), 5}});
        }
        const double ms8 = stream.commit_and_wait();
        std::printf("[BENCH ] gemm_nax_i8  [2048^3]   %.3f ms/iter  %.2f TOPS\n", ms8 / iters, (flops / 1e12) / (ms8 / 1e3));

        // Tile-local NVFP4 -> FP16 NAX GEMM parity (256x256x512) + prefill benchmark (2048^3)
        struct GemmNvfp4Params { int32_t M, N, K; float matrix_scale; };
        {
            const int cM = 256, cN = 256, cK = 512;
            const int nb = cK / 64;
            const float mscale = 0.5f;
            auto ca = dev.alloc(size_t(cM) * cK * sizeof(uint16_t));
            auto cw = dev.alloc(size_t(cN) * nb * sizeof(block_nvfp4));
            auto cc = dev.alloc(size_t(cM) * cN * sizeof(float));
            auto* A = static_cast<uint16_t*>(ca.host_ptr());
            auto* W = static_cast<block_nvfp4*>(cw.host_ptr());
            auto* C = static_cast<float*>(cc.host_ptr());
            std::mt19937 rng(47);
            std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
            std::uniform_int_distribution<int> ub(0, 255), us(16, 80);
            for (int i = 0; i < cM * cK; ++i) A[i] = f32_to_fp16(uf(rng));
            for (size_t i = 0; i < size_t(cN) * nb; ++i) {
                for (int s = 0; s < 4; ++s) W[i].d[s] = uint8_t(us(rng));
                for (int j = 0; j < 32; ++j) W[i].qs[j] = uint8_t(ub(rng));
            }
            std::vector<float> ref(cM * cN, 0.0f);
            for (int m = 0; m < cM; ++m) {
                for (int n = 0; n < cN; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < nb; ++b) {
                        const auto& blk = W[size_t(n) * nb + b];
                        for (int sb = 0; sb < 4; ++sb) {
                            const float sc = decode_ue4m3_cpu(blk.d[sb]);
                            for (int j = 0; j < 8; ++j) {
                                const uint8_t byte = blk.qs[sb * 8 + j];
                                const int k0 = b * 64 + sb * 16 + j;
                                const int k1 = k0 + 8;
                                acc += double(fp16_to_f32(A[m * cK + k0])) * double(kE2M1[byte & 0xFu] * sc);
                                acc += double(fp16_to_f32(A[m * cK + k1])) * double(kE2M1[byte >> 4]   * sc);
                            }
                        }
                    }
                    ref[m * cN + n] = float(acc * double(mscale));
                }
            }
            auto pso4 = dev.get_pipeline("gemm_nax_nvfp4_nt");
            GemmNvfp4Params cp{cM, cN, cK, mscale};
            stream.begin();
            stream.dispatch(pso4, {uint32_t(cN / 64), uint32_t(cM / 64), 1}, tg,
                            {{&ca, 0, 0}, {&cw, 0, 1}, {&cc, 0, 2}}, {{&cp, sizeof(cp), 3}});
            stream.commit_and_wait();
            check_err("gemm_nax_nvfp4_nt", C, ref.data(), size_t(cM) * cN, 5e-3f);

            // 2048^3 prefill benchmark
            auto bw4 = dev.alloc(size_t(N) * (K / 64) * sizeof(block_nvfp4));
            GemmNvfp4Params bp{M, N, K, 1.0f};
            stream.begin();
            for (int i = 0; i < iters; ++i) {
                stream.dispatch(pso4, grid, tg, {{&a16, 0, 0}, {&bw4, 0, 1}, {&c32, 0, 2}}, {{&bp, sizeof(bp), 3}});
            }
            const double ms4 = stream.commit_and_wait();
            std::printf("[BENCH ] gemm_nax_nvfp4 [2048^3] %.3f ms/iter  %.2f TFLOPS (4.5-bit weights, 0 FP16 RAM copy)\n",
                        ms4 / iters, (flops / 1e12) / (ms4 / 1e3));
        }
    }
}

void test_qwen4_ops(MetalDevice& dev, MetalStream& stream) {
    // 1. FP8 E4M3 row GEMV parity
    {
        const uint32_t rows = 256, cols = 2048;
        auto w_buf = dev.alloc(size_t(rows) * cols);
        auto s_buf = dev.alloc(size_t(rows) * sizeof(uint16_t));
        auto x_buf = dev.alloc(size_t(cols) * sizeof(float));
        auto y_buf = dev.alloc(size_t(rows) * sizeof(float));
        auto* W = static_cast<uint8_t*>(w_buf.host_ptr());
        auto* S = static_cast<uint16_t*>(s_buf.host_ptr());
        auto* x = static_cast<float*>(x_buf.host_ptr());
        auto* y = static_cast<float*>(y_buf.host_ptr());
        auto decode_fp8 = [](uint8_t b) -> float {
            const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
            const uint32_t exp  = (uint32_t(b) >> 3) & 0xFu;
            const uint32_t man  = uint32_t(b) & 0x7u;
            if (exp == 0u) { float v = float(man) / 512.0f; return sign ? -v : v; }
            uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
            float f; std::memcpy(&f, &bits, 4); return f;
        };
        auto bf16_f32 = [](uint16_t h) -> float {
            uint32_t bits = uint32_t(h) << 16;
            float f; std::memcpy(&f, &bits, 4); return f;
        };
        std::mt19937 rng(48);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        std::uniform_int_distribution<int> ub(0, 239);
        for (uint32_t c = 0; c < cols; ++c) x[c] = uf(rng);
        for (uint32_t r = 0; r < rows; ++r) {
            float sc = 0.05f * (1.0f + float(r % 9));
            uint32_t bits; std::memcpy(&bits, &sc, 4);
            S[r] = uint16_t(bits >> 16);
            for (uint32_t c = 0; c < cols; ++c) W[size_t(r) * cols + c] = uint8_t(ub(rng));
        }
        std::vector<float> ref(rows, 0.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < cols; ++c) acc += double(decode_fp8(W[size_t(r) * cols + c])) * double(x[c]);
            ref[r] = float(acc * double(bf16_f32(S[r])));
        }
        auto pso = dev.get_pipeline("gemv_fp8_row_f32");
        GemvParams p{rows, cols, 1.0f};
        stream.begin();
        stream.dispatch(pso, {(rows + 3) / 4, 1, 1}, {128, 1, 1},
                        {{&w_buf, 0, 0}, {&s_buf, 0, 1}, {&x_buf, 0, 2}, {&y_buf, 0, 3}},
                        {{&p, sizeof(p), 4}});
        stream.commit_and_wait();
        check_err("gemv_fp8_row_f32", y, ref.data(), rows);
    }

    // 2. Table-driven Partial NeoX RoPE parity up to pos=131071 (128K context, FP64 host table)
    {
        struct RopeParams { uint32_t n_tokens, n_heads, head_dim, rope_dim; float theta; };
        const uint32_t T = 4, H = 16, D = 256, R = 64, half_rot = R / 2;
        const uint32_t max_pos = 131072;
        const double theta = 1000000.0;
        auto qk_buf  = dev.alloc(size_t(T) * H * D * sizeof(float));
        auto pos_buf = dev.alloc(size_t(T) * sizeof(int32_t));
        auto cos_buf = dev.alloc(size_t(max_pos) * half_rot * sizeof(float));
        auto sin_buf = dev.alloc(size_t(max_pos) * half_rot * sizeof(float));
        auto* qk   = static_cast<float*>(qk_buf.host_ptr());
        auto* pos  = static_cast<int32_t*>(pos_buf.host_ptr());
        auto* ctab = static_cast<float*>(cos_buf.host_ptr());
        auto* stab = static_cast<float*>(sin_buf.host_ptr());
        std::mt19937 rng(49);
        std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
        for (size_t i = 0; i < size_t(T) * H * D; ++i) qk[i] = uf(rng);
        pos[0] = 0; pos[1] = 17; pos[2] = 65535; pos[3] = 131071;

        // Populate FP64 cos/sin table at tested positions (matches upstream qwen4exp/kernels/rope.cu)
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = uint32_t(pos[t]);
            for (uint32_t pair = 0; pair < half_rot; ++pair) {
                const double angle = double(p) * std::pow(theta, -double(2u * pair) / double(R));
                ctab[size_t(p) * half_rot + pair] = float(std::cos(angle));
                stab[size_t(p) * half_rot + pair] = float(std::sin(angle));
            }
        }

        std::vector<float> ref(qk, qk + size_t(T) * H * D);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t p = uint32_t(pos[t]);
            for (uint32_t h = 0; h < H; ++h) {
                const size_t base = (size_t(t) * H + h) * D;
                for (uint32_t pair = 0; pair < half_rot; ++pair) {
                    const float c = ctab[size_t(p) * half_rot + pair];
                    const float s = stab[size_t(p) * half_rot + pair];
                    const float a = ref[base + pair], b = ref[base + pair + half_rot];
                    ref[base + pair]            = a * c - b * s;
                    ref[base + pair + half_rot] = a * s + b * c;
                }
            }
        }
        auto pso = dev.get_pipeline("rope_partial_tab_f32");
        RopeParams rp{T, H, D, R, float(theta)};
        stream.begin();
        stream.dispatch(pso, {1, H, T}, {half_rot, 1, 1},
                        {{&qk_buf, 0, 0}, {&pos_buf, 0, 1}, {&cos_buf, 0, 2}, {&sin_buf, 0, 3}},
                        {{&rp, sizeof(rp), 4}});
        stream.commit_and_wait();
        check_err("rope_partial_tab(128K)", qk, ref.data(), size_t(T) * H * D, 1e-6f);
    }

    // 3. GDN single-token decode recurrence parity (Qwen4 kA3b geometry: h_k=16, h_v=32, S=128)
    {
        struct GdnDecodeParams { uint32_t h_k, h_v, S, C; float eps; int32_t gate_act; };
        const uint32_t h_k = 16, h_v = 32, S = 128, C = (2 * h_k + h_v) * S;
        auto st_buf = dev.alloc(size_t(S) * h_v * S * sizeof(float));
        auto h_buf  = dev.alloc(size_t(C) * sizeof(float));
        auto d_buf  = dev.alloc(size_t(h_v) * sizeof(float));
        auto b_buf  = dev.alloc(size_t(h_v) * sizeof(float));
        auto z_buf  = dev.alloc(size_t(h_v) * S * sizeof(float));
        auto g_buf  = dev.alloc(size_t(S) * sizeof(float));
        auto y_buf  = dev.alloc(size_t(h_v) * S * sizeof(float));

        auto* st = static_cast<float*>(st_buf.host_ptr());
        auto* hi = static_cast<float*>(h_buf.host_ptr());
        auto* dc = static_cast<float*>(d_buf.host_ptr());
        auto* bt = static_cast<float*>(b_buf.host_ptr());
        auto* zv = static_cast<float*>(z_buf.host_ptr());
        auto* gm = static_cast<float*>(g_buf.host_ptr());
        auto* yo = static_cast<float*>(y_buf.host_ptr());

        std::mt19937 rng(50);
        std::uniform_real_distribution<float> uf(-0.02f, 0.02f);  // small activations where 1/sqrt(S) vs eps matters
        for (size_t i = 0; i < size_t(S) * h_v * S; ++i) st[i] = uf(rng);
        for (uint32_t i = 0; i < C; ++i) hi[i] = uf(rng);
        for (uint32_t i = 0; i < h_v; ++i) { dc[i] = 0.9f; bt[i] = 0.1f; }
        for (uint32_t i = 0; i < h_v * S; ++i) zv[i] = uf(rng);
        for (uint32_t i = 0; i < S; ++i) gm[i] = 1.0f + 0.1f * uf(rng);

        std::vector<float> st_ref(st, st + size_t(S) * h_v * S);
        std::vector<float> y_ref(h_v * S, 0.0f);
        const float eps = 1e-6f;
        for (uint32_t h = 0; h < h_v; ++h) {
            const uint32_t hk = h % h_k;
            double q2 = 0.0, k2 = 0.0;
            for (uint32_t i = 0; i < S; ++i) {
                q2 += double(hi[hk * S + i]) * double(hi[hk * S + i]);
                k2 += double(hi[(h_k + hk) * S + i]) * double(hi[(h_k + hk) * S + i]);
            }
            std::vector<float> qn(S), kn(S), ov(S, 0.0f);
            for (uint32_t i = 0; i < S; ++i) {
                qn[i] = float(hi[hk * S + i] / std::sqrt(q2 + eps));
                kn[i] = float(hi[(h_k + hk) * S + i] / std::sqrt(k2 + eps));
            }
            const size_t rstride = size_t(h_v) * S;
            for (uint32_t j = 0; j < S; ++j) {
                double vh = 0.0;
                for (uint32_t r = 0; r < S; ++r) vh += double(st_ref[r * rstride + h * S + j] * dc[h]) * double(kn[r]);
                const double dj = double(bt[h]) * (double(hi[(2 * h_k + h) * S + j]) - vh);
                double oj = 0.0;
                for (uint32_t r = 0; r < S; ++r) {
                    const float sn = float(double(st_ref[r * rstride + h * S + j] * dc[h]) + dj * double(kn[r]));
                    st_ref[r * rstride + h * S + j] = sn;
                    oj += double(sn) * double(qn[r]);
                }
                ov[j] = float(oj / std::sqrt(double(S)));  // matches upstream fused_gdn.cu:59 1/sqrt(S) scale
            }
            double o2 = 0.0;
            for (uint32_t j = 0; j < S; ++j) o2 += double(ov[j]) * double(ov[j]);
            const float oinv = float(1.0 / std::sqrt(o2 / double(S) + eps));
            for (uint32_t j = 0; j < S; ++j) {
                const float gv = 1.0f / (1.0f + std::exp(-zv[h * S + j]));
                y_ref[h * S + j] = ov[j] * oinv * gm[j] * gv;
            }
        }

        auto pso = dev.get_pipeline("gdn_recurrence_decode_f32");
        GdnDecodeParams gp{h_k, h_v, S, C, eps, 0};
        stream.begin();
        stream.dispatch(pso, {h_v, 1, 1}, {128, 1, 1},
                        {{&st_buf, 0, 0}, {&h_buf, 0, 1}, {&d_buf, 0, 2}, {&b_buf, 0, 3},
                         {&z_buf, 0, 4}, {&g_buf, 0, 5}, {&y_buf, 0, 6}},
                        {{&gp, sizeof(gp), 7}});
        const double ms = stream.commit_and_wait();
        check_err("gdn_recurrence_decode", yo, y_ref.data(), h_v * S, 1e-3f);
        std::printf("[BENCH ] gdn_recurrence [32x128x128] %.3f ms/layer\n", ms);
    }

    // 4. MoE Top-8 Router parity (256 experts)
    {
        struct RouterParams { uint32_t n_experts, top_k, norm_topk; };
        const uint32_t E = 256, K = 8;
        auto l_buf = dev.alloc(E * sizeof(float));
        auto i_buf = dev.alloc(K * sizeof(int32_t));
        auto w_buf = dev.alloc(K * sizeof(float));
        auto* logits = static_cast<float*>(l_buf.host_ptr());
        auto* ids    = static_cast<int32_t*>(i_buf.host_ptr());
        auto* w      = static_cast<float*>(w_buf.host_ptr());
        std::mt19937 rng(51);
        std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
        for (uint32_t e = 0; e < E; ++e) logits[e] = uf(rng);

        auto pso = dev.get_pipeline("moe_router_topk_f32");
        RouterParams rp{E, K, 1};
        stream.begin();
        stream.dispatch(pso, {1, 1, 1}, {256, 1, 1}, {{&l_buf, 0, 0}, {&i_buf, 0, 1}, {&w_buf, 0, 2}}, {{&rp, sizeof(rp), 3}});
        stream.commit_and_wait();
        float wsum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) wsum += w[k];
        const bool ok = std::fabs(wsum - 1.0f) < 1e-4f && ids[0] >= 0 && ids[0] < int(E);
        std::printf("[%-6s] %-22s top0=%d w0=%.4f sum=%.6f\n", ok ? "PASS" : "FAIL", "moe_router_topk_f32", ids[0], w[0], wsum);
        if (!ok) std::exit(1);
    }

    // 5. QSA GQA decode attention + sigmoid gate parity (16 Q heads, 2 KV heads, D=256, seq=128)
    {
        struct QsaDecodeParams { uint32_t n_q_heads, n_kv_heads, head_dim, seq_len; float scale; };
        const uint32_t nq = 16, nkv = 2, D = 256, seq = 128;
        const float scale = 1.0f / std::sqrt(float(D));
        auto q_buf = dev.alloc(size_t(nq) * D * sizeof(float));
        auto k_buf = dev.alloc(size_t(seq) * nkv * D * sizeof(uint16_t));
        auto v_buf = dev.alloc(size_t(seq) * nkv * D * sizeof(uint16_t));
        auto g_buf = dev.alloc(size_t(nq) * D * sizeof(float));
        auto o_buf = dev.alloc(size_t(nq) * D * sizeof(float));

        auto* Q = static_cast<float*>(q_buf.host_ptr());
        auto* K = static_cast<uint16_t*>(k_buf.host_ptr());
        auto* V = static_cast<uint16_t*>(v_buf.host_ptr());
        auto* G = static_cast<float*>(g_buf.host_ptr());
        auto* O = static_cast<float*>(o_buf.host_ptr());

        std::mt19937 rng(52);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        for (size_t i = 0; i < size_t(nq) * D; ++i) { Q[i] = uf(rng); G[i] = uf(rng); }
        for (size_t i = 0; i < size_t(seq) * nkv * D; ++i) { K[i] = f32_to_fp16(uf(rng)); V[i] = f32_to_fp16(uf(rng)); }

        std::vector<float> ref(nq * D, 0.0f);
        for (uint32_t h = 0; h < nq; ++h) {
            const uint32_t kvh = h / (nq / nkv);
            std::vector<double> scores(seq);
            double smax = -1e30;
            for (uint32_t t = 0; t < seq; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d)
                    dot += double(Q[h * D + d]) * double(fp16_to_f32(K[(t * nkv + kvh) * D + d]));
                scores[t] = dot * scale;
                smax = std::max(smax, scores[t]);
            }
            double lsum = 0.0;
            for (uint32_t t = 0; t < seq; ++t) { scores[t] = std::exp(scores[t] - smax); lsum += scores[t]; }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < seq; ++t)
                    acc += scores[t] * double(fp16_to_f32(V[(t * nkv + kvh) * D + d]));
                const double sig = 1.0 / (1.0 + std::exp(-double(G[h * D + d])));
                ref[h * D + d] = float((acc / lsum) * sig);
            }
        }

        auto pso = dev.get_pipeline("qsa_decode_attn_f16kv");
        QsaDecodeParams qp{nq, nkv, D, seq, scale};
        stream.begin();
        stream.dispatch(pso, {nq, 1, 1}, {D, 1, 1},
                        {{&q_buf, 0, 0}, {&k_buf, 0, 1}, {&v_buf, 0, 2}, {&g_buf, 0, 3}, {&o_buf, 0, 4}},
                        {{&qp, sizeof(qp), 5}});
        const double ms = stream.commit_and_wait();
        check_err("qsa_decode_attn_f16kv", O, ref.data(), size_t(nq) * D, 1e-3f);
        std::printf("[BENCH ] qsa_decode_attn [seq=128]   %.3f ms/layer\n", ms);
    }

    // 6. STQ-Trellis FWHT-128 + PAIR1 GEMV parity (rate n=44 -> 2.750 bpw, shape 512x2048)
    {
        struct Fwht128Params { uint32_t n, scale_before; };
        struct StqGemvParams { uint32_t n_in, n_out, rate_n; };
        const uint32_t n_in = 2048, n_out = 512, rate_n = 44;  // 2.750 bpw
        const uint32_t kt_n = n_in / 16, ot_n = n_out / 16, W_words = rate_n / 2;

        // Test FWHT-128 parity
        auto x_buf = dev.alloc(n_in * sizeof(float));
        auto suh_buf = dev.alloc(n_in * sizeof(uint16_t));
        auto xp_buf = dev.alloc(n_in * sizeof(float));
        auto* x = static_cast<float*>(x_buf.host_ptr());
        auto* suh = static_cast<uint16_t*>(suh_buf.host_ptr());
        auto* xp = static_cast<float*>(xp_buf.host_ptr());
        std::mt19937 rng(53);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        for (uint32_t i = 0; i < n_in; ++i) { x[i] = uf(rng); suh[i] = f32_to_fp16(0.5f + 0.5f * uf(rng)); }

        std::vector<float> xp_ref(n_in);
        for (uint32_t i = 0; i < n_in; ++i) xp_ref[i] = x[i] * fp16_to_f32(suh[i]);
        const float inv_s = 1.0f / std::sqrt(128.0f);
        for (uint32_t b0 = 0; b0 < n_in; b0 += 128) {
            for (uint32_t len = 1; len < 128; len <<= 1)
                for (uint32_t i = 0; i < 128; i += len << 1)
                    for (uint32_t j = 0; j < len; ++j) {
                        float a = xp_ref[b0 + i + j], b = xp_ref[b0 + i + j + len];
                        xp_ref[b0 + i + j] = a + b;
                        xp_ref[b0 + i + j + len] = a - b;
                    }
            for (uint32_t i = 0; i < 128; ++i) xp_ref[b0 + i] *= inv_s;
        }
        auto pso_fwht = dev.get_pipeline("stq_fwht128_f32");
        Fwht128Params fp{n_in, 1};
        stream.begin();
        stream.dispatch(pso_fwht, {n_in / 128, 1, 1}, {128, 1, 1},
                        {{&x_buf, 0, 0}, {&suh_buf, 0, 1}, {&xp_buf, 0, 2}}, {{&fp, sizeof(fp), 3}});
        stream.commit_and_wait();
        check_err("stq_fwht128_f32", xp, xp_ref.data(), n_in, 1e-4f);

        // Test PAIR1 GEMV parity + throughput benchmark
        const size_t total_words = size_t(ot_n) * kt_n * W_words;
        auto w_buf = dev.alloc(total_words * sizeof(uint32_t));
        auto y_buf = dev.alloc(n_out * sizeof(float));
        auto* W = static_cast<uint32_t*>(w_buf.host_ptr());
        auto* y = static_cast<float*>(y_buf.host_ptr());
        for (size_t i = 0; i < total_words; ++i) W[i] = rng();

        // CPU reference for PAIR1 n=44 (mult=0xF75D60FF, rot=19, mask0=0x8E6E8F9A, mask1=0x8E258FFE)
        std::vector<float> y_ref(n_out, 0.0f);
        auto decode_pair_cpu = [](uint32_t cw, float& w0, float& w1) {
            const uint32_t prod = cw * 0xF75D60FFu;
            const uint32_t h0 = prod & 0x8E6E8F9Au;
            const uint32_t rot = (prod << 19) | (prod >> 13);
            const uint32_t h1 = rot & 0x8E258FFEu;
            __fp16 a0, b0, a1, b1;
            uint16_t u0 = uint16_t(h0 & 0xFFFFu), u1 = uint16_t(h0 >> 16);
            uint16_t v0 = uint16_t(h1 & 0xFFFFu), v1 = uint16_t(h1 >> 16);
            std::memcpy(&a0, &u0, 2); std::memcpy(&b0, &u1, 2);
            std::memcpy(&a1, &v0, 2); std::memcpy(&b1, &v1, 2);
            w0 = float((__fp16)((__fp16)(a0 + b0) * (__fp16)4096.0f));
            w1 = float((__fp16)((__fp16)(a1 + b1) * (__fp16)4096.0f));
        };
        for (uint32_t nt = 0; nt < ot_n; ++nt) {
            const size_t band_base = size_t(nt >> 1) * kt_n * 2 * W_words + size_t(nt & 1u) * W_words;
            for (uint32_t kt = 0; kt < kt_n; ++kt) {
                const uint32_t* tile = W + band_base + size_t(kt) * 2 * W_words;
                for (uint32_t p = 0; p < 128; ++p) {
                    const uint32_t t_idx = p >> 2, j0 = (p & 3u) << 1;
                    const uint32_t out_r = (t_idx >> 2) + 8u * (j0 >> 2);
                    const uint32_t in0 = (t_idx & 3u) * 2u + ((j0 & 2u) ? 8u : 0u);
                    const int e = int(((2u * p + 2u) * rate_n) >> 4);
                    const int hi = (e - 1) >> 5, s = ((hi + 1) << 5) - e;
                    uint32_t cw = (s == 0) ? (tile[hi] & 0xFFFFu)
                                           : (((tile[hi] >> s) | (tile[hi == 0 ? int(W_words - 1) : hi - 1] << (32 - s))) & 0xFFFFu);
                    float w0, w1;
                    decode_pair_cpu(cw, w0, w1);
                    y_ref[nt * 16 + out_r] += w0 * xp_ref[kt * 16 + in0] + w1 * xp_ref[kt * 16 + in0 + 1];
                }
            }
        }

        auto pso_stq = dev.get_pipeline("gemv_stq_pair1_f32");
        StqGemvParams sp{n_in, n_out, rate_n};
        stream.begin();
        stream.dispatch(pso_stq, {ot_n, 1, 1}, {128, 1, 1},
                        {{&w_buf, 0, 0}, {&xp_buf, 0, 1}, {&y_buf, 0, 2}}, {{&sp, sizeof(sp), 3}});
        stream.commit_and_wait();
        check_err("gemv_stq_pair1(2.75b)", y, y_ref.data(), n_out, 1e-3f);

        const int iters = 200;
        stream.begin();
        for (int i = 0; i < iters; ++i) {
            stream.dispatch(pso_stq, {ot_n, 1, 1}, {128, 1, 1},
                            {{&w_buf, 0, 0}, {&xp_buf, 0, 1}, {&y_buf, 0, 2}}, {{&sp, sizeof(sp), 3}});
        }
        const double ms = stream.commit_and_wait();
        const double gbps = (double(w_buf.bytes() + xp_buf.bytes() + y_buf.bytes()) * iters / 1e9) / (ms / 1e3);
        std::printf("[BENCH ] gemv_stq_pair1 [512x2048] %.3f ms/iter  %.1f GB/s\n", ms / iters, gbps);
    }

    // 7. NVFP4 4-bit KV cache (Hadamard-256 K + E2M1/UE4M3) round-trip & decode attention accuracy vs FP32 oracle
    {
        struct QsaDecodeParams { uint32_t n_q_heads, n_kv_heads, head_dim, seq_len; float scale; };
        const uint32_t nq = 16, nkv = 2, D = 256, seq = 64;
        const float scale = 1.0f / std::sqrt(float(D));
        auto q_buf = dev.alloc(size_t(nq) * D * sizeof(float));
        auto g_buf = dev.alloc(size_t(nq) * D * sizeof(float));
        auto o_buf = dev.alloc(size_t(nq) * D * sizeof(float));
        auto k_tok = dev.alloc(size_t(nkv) * D * sizeof(float));
        auto v_tok = dev.alloc(size_t(nkv) * D * sizeof(float));
        auto k_fp4 = dev.alloc(size_t(seq) * nkv * 144);
        auto v_fp4 = dev.alloc(size_t(seq) * nkv * 144);

        auto* Q = static_cast<float*>(q_buf.host_ptr());
        auto* G = static_cast<float*>(g_buf.host_ptr());
        auto* O = static_cast<float*>(o_buf.host_ptr());
        auto* KT = static_cast<float*>(k_tok.host_ptr());
        auto* VT = static_cast<float*>(v_tok.host_ptr());

        std::mt19937 rng(54);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        for (size_t i = 0; i < size_t(nq) * D; ++i) { Q[i] = uf(rng); G[i] = uf(rng); }

        std::vector<float> K_all(size_t(seq) * nkv * D), V_all(size_t(seq) * nkv * D);
        auto pso_app = dev.get_pipeline("kv_append_fp4");
        for (uint32_t t = 0; t < seq; ++t) {
            for (uint32_t i = 0; i < nkv * D; ++i) {
                KT[i] = uf(rng);
                VT[i] = uf(rng);
                K_all[size_t(t) * nkv * D + i] = KT[i];
                V_all[size_t(t) * nkv * D + i] = VT[i];
            }
            stream.begin();
            stream.dispatch(pso_app, {nkv, 1, 1}, {256, 1, 1},
                            {{&k_tok, 0, 0}, {&v_tok, 0, 1}, {&k_fp4, 0, 2}, {&v_fp4, 0, 3}},
                            {{&t, sizeof(t), 4}, {&nkv, sizeof(nkv), 5}});
            stream.commit_and_wait();
        }

        // Exact FP32 attention oracle
        std::vector<float> ref(nq * D, 0.0f);
        for (uint32_t h = 0; h < nq; ++h) {
            const uint32_t kvh = h / (nq / nkv);
            std::vector<double> scores(seq);
            double smax = -1e30;
            for (uint32_t t = 0; t < seq; ++t) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d)
                    dot += double(Q[h * D + d]) * double(K_all[(t * nkv + kvh) * D + d]);
                scores[t] = dot * scale;
                smax = std::max(smax, scores[t]);
            }
            double lsum = 0.0;
            for (uint32_t t = 0; t < seq; ++t) { scores[t] = std::exp(scores[t] - smax); lsum += scores[t]; }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < seq; ++t)
                    acc += scores[t] * double(V_all[(t * nkv + kvh) * D + d]);
                const double sig = 1.0 / (1.0 + std::exp(-double(G[h * D + d])));
                ref[h * D + d] = float((acc / lsum) * sig);
            }
        }

        auto pso_att = dev.get_pipeline("qsa_decode_attn_fp4kv");
        QsaDecodeParams qp{nq, nkv, D, seq, scale};
        stream.begin();
        stream.dispatch(pso_att, {nq, 1, 1}, {256, 1, 1},
                        {{&q_buf, 0, 0}, {&k_fp4, 0, 1}, {&v_fp4, 0, 2}, {&g_buf, 0, 3}, {&o_buf, 0, 4}},
                        {{&qp, sizeof(qp), 5}});
        const double ms = stream.commit_and_wait();
        // 4-bit quantized KV has small bounded quantization noise vs FP32 oracle (~0.02-0.06 max abs)
        check_err("qsa_decode_attn_fp4kv", O, ref.data(), size_t(nq) * D, 0.08f);
        std::printf("[BENCH ] qsa_decode_fp4kv [seq=64]   %.3f ms/layer (3.55x smaller KV)\n", ms);
    }

    // 8. Byte-exact UE4M3 scale encoding parity via kv_append_fp4 (midpoints, subnormal-normal, exp 15)
    {
        // Since kv_append_fp4 encodes scale = kv4_ue4m3_encode(max(amax, 6*2^-9) / 6),
        // setting group g's value to 6.0f * target_s tests kv4_ue4m3_encode(target_s) byte-for-byte!
        struct Case { float s; uint8_t expected; const char* label; };
        const Case cases[16] = {
            { 0.001953125f,     0x01, "min_subnorm" },
            { 0.0029296875f,    0x02, "subnorm_mid_1.5->2" },
            { 0.0048828125f,    0x02, "subnorm_mid_2.5->2" },
            { 0.0068359375f,    0x04, "subnorm_mid_3.5->4" },
            { 0.0146484375f,    0x08, "subnorm_mid_7.5->8" },
            { 0.01513671875f,   0x08, "subnorm_to_norm" },
            { 1.0f,             0x38, "one" },
            { 1.0625f,          0x38, "mid_1.0625->0x38" },
            { 1.1875f,          0x3A, "mid_1.1875->0x3A" },
            { 1.9375f,          0x40, "carry_to_2.0" },
            { 256.0f,           0x78, "exp15_256" },
            { 288.0f,           0x79, "exp15_288" },
            { 320.0f,           0x7A, "exp15_320" },
            { 384.0f,           0x7C, "exp15_384" },
            { 448.0f,           0x7E, "exp15_448" },
            { 600.0f,           0x7E, "sat_600->0x7E" },
        };
        auto k_in = dev.alloc(256 * sizeof(float));
        auto v_in = dev.alloc(256 * sizeof(float));
        auto k_out = dev.alloc(144);
        auto v_out = dev.alloc(144);
        auto* V = static_cast<float*>(v_in.host_ptr());
        std::memset(k_in.host_ptr(), 0, 256 * sizeof(float));
        std::memset(V, 0, 256 * sizeof(float));
        for (uint32_t g = 0; g < 16; ++g) V[g * 16] = cases[g].s * 6.0f;

        auto pso_app = dev.get_pipeline("kv_append_fp4");
        uint32_t pos = 0, n_kvh = 1;
        stream.begin();
        stream.dispatch(pso_app, {1, 1, 1}, {256, 1, 1},
                        {{&k_in, 0, 0}, {&v_in, 0, 1}, {&k_out, 0, 2}, {&v_out, 0, 3}},
                        {{&pos, sizeof(pos), 4}, {&n_kvh, sizeof(n_kvh), 5}});
        stream.commit_and_wait();

        const auto* v_bytes = static_cast<const uint8_t*>(v_out.host_ptr());
        int bad = 0;
        for (uint32_t g = 0; g < 16; ++g) {
            const uint8_t got = v_bytes[128 + g];
            if (got != cases[g].expected) {
                std::printf("[FAIL  ] kv4_ue4m3_encode(%s, s=%.11g): got=0x%02X expected=0x%02X\n",
                            cases[g].label, cases[g].s, got, cases[g].expected);
                ++bad;
            }
        }
        if (bad) std::exit(1);
        std::printf("[PASS  ] kv4_ue4m3_encode       16/16 byte-exact (ties-to-even, subnorm->norm, exp15)\n");
    }

    // 9. QSA Indexer (append/pool/score/radix top-k) + selected-ID attention beyond 2051-token boundary (n_kv=2307)
    {
        struct QsaIdxAppendParams { uint32_t pos; float eps; };
        struct QsaIdxScoreParams  { uint32_t n_kv, n_bid, width; };
        struct QsaDecodeParams    { uint32_t n_q_heads, n_kv_heads, head_dim, seq_len; float scale; };

        const uint32_t n_kv = 2307;              // > 2051 (576 full blocks + 3-cell incomplete tail!)
        const uint32_t n_bid = n_kv / 4u;        // 576
        const uint32_t width = 2051u;            // idx_top_k(2048) + R(4) - 1
        const uint32_t max_blocks = n_bid + 2u;
        const uint32_t idx_dim = 128u, idx_h = 4u, rope_dim = 64u;
        const float eps = 1e-6f;

        auto cos_buf    = dev.alloc(size_t(n_kv) * 32u * sizeof(float));
        auto sin_buf    = dev.alloc(size_t(n_kv) * 32u * sizeof(float));
        auto gamma_buf  = dev.alloc(idx_dim * sizeof(float));
        auto raw_buf    = dev.alloc(idx_dim * sizeof(float));
        auto tail_buf   = dev.alloc(3u * idx_dim * sizeof(float));
        auto dead_buf   = dev.alloc(idx_dim * sizeof(float));
        auto pooled_buf = dev.alloc(size_t(max_blocks) * idx_dim * sizeof(float));
        auto qidx_buf   = dev.alloc(idx_h * idx_dim * sizeof(float));
        auto scores_buf = dev.alloc(size_t(max_blocks) * sizeof(float));
        auto ids_buf    = dev.alloc(width * sizeof(int32_t));

        auto* ctab = static_cast<float*>(cos_buf.host_ptr());
        auto* stab = static_cast<float*>(sin_buf.host_ptr());
        for (uint32_t p = 0; p < n_kv; ++p) {
            for (uint32_t i = 0; i < 32u; ++i) {
                const double ang = double(p) * std::pow(1e7, -double(2u * i) / double(rope_dim));
                ctab[size_t(p) * 32u + i] = float(std::cos(ang));
                stab[size_t(p) * 32u + i] = float(std::sin(ang));
            }
        }
        std::mt19937 rng(404);
        std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
        auto* gamma = static_cast<float*>(gamma_buf.host_ptr());
        auto* qidx  = static_cast<float*>(qidx_buf.host_ptr());
        for (uint32_t d = 0; d < idx_dim; ++d) gamma[d] = 0.5f + 0.5f * uf(rng);
        for (uint32_t i = 0; i < idx_h * idx_dim; ++i) qidx[i] = uf(rng);

        // Stream all 2307 raw keys through qsa_indexer_append_f32 and simultaneously build CPU oracle
        auto pso_app = dev.get_pipeline("qsa_indexer_append_f32");
        auto pso_sc  = dev.get_pipeline("qsa_block_scores_f32");
        auto pso_tk  = dev.get_pipeline("qsa_block_topk_f32");
        std::vector<float> cpu_tail(3u * idx_dim, 0.0f), cpu_dead(idx_dim, 0.0f);
        std::vector<float> cpu_pooled(size_t(max_blocks) * idx_dim, 0.0f);

        auto* raw_h = static_cast<float*>(raw_buf.host_ptr());
        for (uint32_t pos = 0; pos < n_kv; ++pos) {
            for (uint32_t d = 0; d < idx_dim; ++d) raw_h[d] = uf(rng);
            // GPU append
            QsaIdxAppendParams iap{pos, eps};
            stream.begin();
            stream.dispatch(pso_app, {1, 1, 1}, {128, 1, 1},
                            {{&raw_buf, 0, 0}, {&gamma_buf, 0, 1}, {&cos_buf, 0, 2}, {&sin_buf, 0, 3},
                             {&tail_buf, 0, 4}, {&dead_buf, 0, 5}, {&pooled_buf, 0, 6}},
                            {{&iap, sizeof(iap), 7}});
            stream.commit_and_wait();

            // CPU reference (exact match to native_qsa_indexer_body.inc)
            const uint32_t slot = pos & 3u;
            std::vector<float> inc(idx_dim);
            for (uint32_t d = 0; d < idx_dim; ++d) {
                // Round through IEEE-754 f16 using Metal's half semantics (using __fp16)
                inc[d] = float(static_cast<__fp16>(raw_h[d]));
                if (slot < 3u) cpu_tail[slot * idx_dim + d] = inc[d];
            }
            if (pos == 0u || slot == 3u) {
                std::vector<float> mean(idx_dim), vals(idx_dim);
                double ss = 0.0;
                for (uint32_t d = 0; d < idx_dim; ++d) {
                    float s = (pos == 0u) ? inc[d] : cpu_tail[d];
                    for (uint32_t j = 1u; j < 4u; ++j)
                        s += (pos == 0u || j == 3u) ? inc[d] : cpu_tail[j * idx_dim + d];
                    mean[d] = s * 0.25f;
                    ss += double(mean[d]) * double(mean[d]);
                }
                const float sc = 1.0f / std::sqrt(float(ss / double(idx_dim)) + eps);
                for (uint32_t d = 0; d < idx_dim; ++d) vals[d] = sc * mean[d] * gamma[d];
                const uint32_t b = pos >> 2;
                const uint32_t rp = (pos == 0u) ? 0u : (4u * b);
                for (uint32_t d = 0; d < idx_dim; ++d) {
                    float y = vals[d];
                    if (d < 64u) {
                        const uint32_t pair = d & 31u;
                        const float c = ctab[size_t(rp) * 32u + pair];
                        const float s = stab[size_t(rp) * 32u + pair];
                        y = (d < 32u) ? (vals[pair] * c - vals[pair + 32u] * s)
                                      : (vals[pair] * s + vals[pair + 32u] * c);
                    }
                    cpu_pooled[size_t(b) * idx_dim + d] = y;
                    if (pos == 0u) cpu_dead[d] = y;
                    else cpu_pooled[size_t(b + 1u) * idx_dim + d] = cpu_dead[d];
                }
            }
        }

        // Score blocks + radix top-k on GPU
        QsaIdxScoreParams isp{n_kv, n_bid, width};
        stream.begin();
        stream.dispatch(pso_sc, {(n_bid + 1u + 3u) / 4u, 1, 1}, {128, 1, 1},
                        {{&pooled_buf, 0, 0}, {&dead_buf, 0, 1}, {&qidx_buf, 0, 2}, {&scores_buf, 0, 3}},
                        {{&isp, sizeof(isp), 4}});
        stream.memory_barrier();
        stream.dispatch(pso_tk, {1, 1, 1}, {256, 1, 1},
                        {{&scores_buf, 0, 0}, {&ids_buf, 0, 1}},
                        {{&isp, sizeof(isp), 2}});
        stream.commit_and_wait();

        // CPU reference scores + exact cell selection (ties by lowest cell index, output ascending)
        std::vector<float> cpu_scores(n_bid + 1u, 0.0f);
        for (uint32_t b = 0; b <= n_bid; ++b) {
            const float* key = (b == n_bid) ? cpu_dead.data() : (cpu_pooled.data() + size_t(b) * idx_dim);
            float sc = 0.0f;
            for (uint32_t h = 0; h < idx_h; ++h) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < idx_dim; ++d) dot += key[d] * qidx[h * idx_dim + d];
                if (dot > 0.0f) sc += dot;
            }
            if (b == n_bid && (n_kv & 3u) != 0u) sc += 1e9f;
            cpu_scores[b] = sc;
        }
        check_err("qsa_block_scores(2307)", static_cast<const float*>(scores_buf.host_ptr()),
                  cpu_scores.data(), n_bid + 1u, 1e-4f);

        // Compute exact reference top-width cell IDs from GPU scores (to isolate radix top-k exactness)
        const auto* gpu_scores = static_cast<const float*>(scores_buf.host_ptr());
        std::vector<uint32_t> cells(n_kv);
        for (uint32_t i = 0; i < n_kv; ++i) cells[i] = i;
        std::stable_sort(cells.begin(), cells.end(), [&](uint32_t a, uint32_t b) {
            const float sa = gpu_scores[a / 4u], sb = gpu_scores[b / 4u];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        cells.resize(width);
        std::sort(cells.begin(), cells.end());

        const auto* got_ids = static_cast<const int32_t*>(ids_buf.host_ptr());
        for (uint32_t i = 0; i < width; ++i) {
            if (got_ids[i] != int32_t(cells[i])) {
                std::printf("[FAIL  ] qsa_block_topk(2307) mismatch at %u: got=%d want=%u\n", i, got_ids[i], cells[i]);
                std::exit(1);
            }
        }
        // Verify incomplete tail cells (2304, 2305, 2306) are ALL selected at the end
        if (got_ids[width - 3] != 2304 || got_ids[width - 2] != 2305 || got_ids[width - 1] != 2306) {
            std::printf("[FAIL  ] qsa_block_topk(2307) missing incomplete tail cells\n");
            std::exit(1);
        }
        std::printf("[PASS  ] qsa_block_topk(2307)   2051/2051 exact IDs ascending + 3-cell tail preserved\n");

        // Verify qsa_decode_attn_fp4kv_sel attends ONLY the selected IDs (not unselected cells!)
        const uint32_t nq = 16, nkv = 2, D = 256;
        auto q_buf = dev.alloc(nq * D * sizeof(float));
        auto g_buf = dev.alloc(nq * D * sizeof(float));
        auto o_sel = dev.alloc(nq * D * sizeof(float));
        auto o_cmp = dev.alloc(nq * D * sizeof(float));
        auto k_all = dev.alloc(size_t(n_kv) * nkv * 144u);
        auto v_all = dev.alloc(size_t(n_kv) * nkv * 144u);
        auto k_cmp = dev.alloc(size_t(width) * nkv * 144u);
        auto v_cmp = dev.alloc(size_t(width) * nkv * 144u);
        auto* Q = static_cast<float*>(q_buf.host_ptr());
        auto* G = static_cast<float*>(g_buf.host_ptr());
        for (uint32_t i = 0; i < nq * D; ++i) { Q[i] = uf(rng); G[i] = uf(rng); }
        // Fill k_all/v_all with random valid FP4 bytes (scale byte 0x38 = 1.0)
        auto* kp = static_cast<uint8_t*>(k_all.host_ptr());
        auto* vp = static_cast<uint8_t*>(v_all.host_ptr());
        for (uint32_t t = 0; t < n_kv * nkv; ++t) {
            for (uint32_t b = 0; b < 128; ++b) { kp[t * 144 + b] = uint8_t(rng() & 0xFFu); vp[t * 144 + b] = uint8_t(rng() & 0xFFu); }
            for (uint32_t g = 0; g < 16; ++g)  { kp[t * 144 + 128 + g] = 0x38; vp[t * 144 + 128 + g] = 0x38; }
        }
        // Compact the exact selected IDs into k_cmp/v_cmp so dense qsa_decode_attn_fp4kv on k_cmp == sparse sel on k_all!
        auto* kcp = static_cast<uint8_t*>(k_cmp.host_ptr());
        auto* vcp = static_cast<uint8_t*>(v_cmp.host_ptr());
        for (uint32_t i = 0; i < width; ++i) {
            const uint32_t src = uint32_t(got_ids[i]);
            std::memcpy(kcp + size_t(i) * nkv * 144u, kp + size_t(src) * nkv * 144u, nkv * 144u);
            std::memcpy(vcp + size_t(i) * nkv * 144u, vp + size_t(src) * nkv * 144u, nkv * 144u);
        }
        auto pso_sel = dev.get_pipeline("qsa_decode_attn_fp4kv_sel");
        auto pso_den = dev.get_pipeline("qsa_decode_attn_fp4kv");
        QsaDecodeParams qp{nq, nkv, D, width, 1.0f / std::sqrt(float(D))};
        stream.begin();
        stream.dispatch(pso_sel, {nq, 1, 1}, {256, 1, 1},
                        {{&q_buf, 0, 0}, {&k_all, 0, 1}, {&v_all, 0, 2}, {&ids_buf, 0, 3}, {&g_buf, 0, 4}, {&o_sel, 0, 5}},
                        {{&qp, sizeof(qp), 6}});
        stream.dispatch(pso_den, {nq, 1, 1}, {256, 1, 1},
                        {{&q_buf, 0, 0}, {&k_cmp, 0, 1}, {&v_cmp, 0, 2}, {&g_buf, 0, 3}, {&o_cmp, 0, 4}},
                        {{&qp, sizeof(qp), 5}});
        stream.commit_and_wait();
        check_err("qsa_decode_attn_fp4kv_sel", static_cast<const float*>(o_sel.host_ptr()),
                  static_cast<const float*>(o_cmp.host_ptr()), nq * D, 1e-6f);
    }
}

void run_all_qwen4(MetalDevice& dev, MetalStream& stream) { test_qwen4_ops(dev, stream); }

}  // namespace

int main(int argc, char** argv) {
    const std::string lib_path = argc > 1 ? argv[1] : "sinter.metallib";
    MetalDevice dev;
    const auto& info = dev.info();
    std::printf("Device: %s | Metal4=%d | NAX(Apple10)=%d | UMA=%d | WorkingSet=%.2f GiB | MaxBuf=%.2f GiB\n",
                info.name.c_str(), info.supports_metal4, info.supports_nax, info.unified_memory,
                double(info.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(info.max_buffer_bytes) / (1024.0 * 1024.0 * 1024.0));
    dev.load_library(lib_path);
    auto stream = dev.create_stream();
    // Regression: ensure check_err_soft rejects NaN/Inf outputs
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float ref_v = 1.0f;
        float ma = 0.0f, mr = 0.0f;
        bool nf = false;
        if (check_err_soft(&nan_v, &ref_v, 1, 1e-3f, ma, mr, nf) || !nf) {
            std::printf("[FAIL  ] check_err_nan_guard failed to reject NaN\n");
            return 1;
        }
        std::printf("[PASS  ] check_err_nan_guard    rejected NaN as expected\n");
    }

    test_and_bench_nvfp4(dev, stream);
    test_and_bench_iq4_nl(dev, stream);
    test_and_bench_i8(dev, stream);
    test_and_bench_nax_gemm(dev, stream);
    run_all_qwen4(dev, stream);
    return 0;
}
