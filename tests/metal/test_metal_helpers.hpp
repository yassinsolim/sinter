// tests/metal/test_metal_helpers.hpp - see the metal kernel tests.
// Codebook tables, fp16 helpers and the PASS/FAIL check shared by both metal kernel test TUs.
#pragma once

#include "basalt/gpu/metal_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

// __fp16 exists on Apple clang; gcc spells the half type _Float16.
#if !defined(__APPLE__) && defined(__GNUC__) && !defined(__clang__)
#define __fp16 _Float16
#endif

using namespace basalt::metal;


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

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t m = man, e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t f32_to_fp16(float f) {
    // Round-to-nearest-even through the shared bit helper's inverse used by the kernel tests.
    __fp16 v = static_cast<__fp16>(f);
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
}  // namespace
