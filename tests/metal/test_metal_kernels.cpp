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

float decode_ue4m3_cpu(uint8_t b) {
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t man = b & 0x7u;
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

void check_err(const char* name, const float* got, const float* ref, size_t n, float tol = 1e-3f) {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(got[i] - ref[i]);
        const float r = a / std::max(1e-3f, std::fabs(ref[i]));
        max_abs = std::max(max_abs, a);
        max_rel = std::max(max_rel, r);
    }
    const bool ok = (max_rel <= tol) || (max_abs <= tol);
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
    std::uniform_int_distribution<int> us(16, 96);  // modest UE4M3 scales

    for (uint32_t c = 0; c < cols; ++c) x[c] = uf(rng);
    for (size_t i = 0; i < size_t(rows) * n_blocks; ++i) {
        for (int s = 0; s < 4; ++s) W[i].d[s] = uint8_t(us(rng));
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
    const Dim3 grid{(rows + 15) / 16, 1, 1};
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
    const Dim3 bgrid{(b_rows + 15) / 16, 1, 1};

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

    test_and_bench_nvfp4(dev, stream);
    test_and_bench_iq4_nl(dev, stream);
    test_and_bench_i8(dev, stream);
    test_and_bench_nax_gemm(dev, stream);
    return 0;
}
