// src/gpu/metal/kernels/common.metal
// Shared block definitions and dequantization helpers matching basalt/include/basalt/ggml/ggml_common.h.
#pragma once

#include <metal_stdlib>
using namespace metal;

// E2M1 FP4 LUT: 4-bit code -> exact float value ({0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3).
constant float kE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// IQ4_NL 4-bit non-linear codebook (matches ggml kvalues_iq4nl).
constant float kIQ4NLLut[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

// Decode unsigned FP8 E4M3 (UE4M3, bias 7, no sign bit) scale byte to float.
inline float decode_ue4m3(uchar b) {
    const uint exp = (b >> 3) & 0xFu;
    const uint man = b & 0x7u;
    if (exp == 0u) {
        // Subnormal: (man / 8) * 2^-6 = man * 2^-9
        return float(man) * (1.0f / 512.0f);
    }
    // Normal: (1 + man/8) * 2^(exp - 7)
    const uint bits = ((exp + 120u) << 23) | (man << 20);
    return as_type<float>(bits);
}

// Native NVFP4 block: 64 values in 36 bytes (4 UE4M3 scales + 32 packed code bytes).
// Sub-block s (0..3) has scale d[s] and 8 code bytes qs[s*8 + j], where byte j holds
// value s*16 + j (low nibble) and s*16 + j + 8 (high nibble).
struct block_nvfp4 {
    uchar d[4];
    uchar qs[32];
};

// Native IQ4_NL block: 32 values in 18 bytes (1 FP16 scale + 16 packed code bytes).
// Byte j (0..15) holds value j (low nibble) and j + 16 (high nibble).
struct block_iq4_nl {
    half  d;
    uchar qs[16];
};
