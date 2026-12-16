// src/gpu/metal/kernels/common.metal
// Shared block definitions and fast register-only dequantization helpers matching basalt/include/basalt/ggml/ggml_common.h.
#pragma once

#include <metal_stdlib>
using namespace metal;

// Fast branchless E2M1 FP4 decode (no constant-memory LUT gather):
// code in 0..15 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit 3.
inline float decode_e2m1(uint code) {
    const uint mag = code & 7u;
    // mag: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    // Packed into a 32-bit immediate as 8 x 4-bit doubled integers: {0,1,2,3,4,6,8,12}
    constexpr uint kDoubled = (0u << 0) | (1u << 4) | (2u << 8) | (3u << 12)
                            | (4u << 16) | (6u << 20) | (8u << 24) | (12u << 28);
    const float v = float((kDoubled >> (mag << 2)) & 0xFu) * 0.5f;
    return (code & 8u) ? -v : v;
}

// IQ4_NL 4-bit non-linear codebook (matches ggml kvalues_iq4nl).
constant float kIQ4NLLut[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

// Decode unsigned FP8 E4M3 (UE4M3, bias 7, no sign bit) scale byte to float.
// Decode unsigned FP8 E4M3 (UE4M3, bias 7) scale byte to float, matching ggml_quants.c:1517-1523:
// bit 7 is ignored, and 0x00 / 0x7F (0x80 / 0xFF) decode to 0.0f (NaN -> 0).
inline float decode_ue4m3(uchar b) {
    const uint x = uint(b) & 0x7Fu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint exp = (x >> 3) & 0xFu;
    const uint man = x & 0x7u;
    if (exp == 0u) {
        return float(man) * (1.0f / 512.0f);
    }
    const uint bits = ((exp + 120u) << 23) | (man << 20);
    return as_type<float>(bits);
}

// Decode signed FP8 E4M3 (E4M3FN, bias 7, sign bit 7) weight byte to float.
inline float decode_fp8_e4m3(uchar b) {
    const uint sign = (uint(b) & 0x80u) << 24;
    const uint exp  = (uint(b) >> 3) & 0xFu;
    const uint man  = uint(b) & 0x7u;
    if (exp == 0u) {
        const float v = float(man) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    const uint bits = sign | ((exp + 120u) << 23) | (man << 20);
    return as_type<float>(bits);
}

// Decode UE8M0 power-of-two scale byte (MXFP4/MXFP8): 2^(b - 127).
inline float decode_ue8m0(uchar b) {
    if (b == 0u) return as_type<float>(0x00400000u);  // 2^-127
    return as_type<float>(uint(b) << 23);
}

// Decode BF16 uint16_t to float.
inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

// Native NVFP4 block: 64 values in 36 bytes (4 UE4M3 scales + 32 packed code bytes).
// Sub-block s (0..3) has scale d[s] and 8 code bytes qs[s*8 + j], where byte j holds
// value s*16 + j (low nibble) and s*16 + j + 8 (high nibble).
struct block_nvfp4 {
    uchar d[4];
    uchar qs[32];
};

// Native MXFP4 block: 32 values in 17 bytes (1 UE8M0 scale + 16 packed code bytes).
// Byte j (0..15) holds value j (low nibble) and j + 16 (high nibble).
struct block_mxfp4 {
    uchar e;
    uchar qs[16];
};

// Native IQ4_NL block: 32 values in 18 bytes (1 FP16 scale + 16 packed code bytes).
// Byte j (0..15) holds value j (low nibble) and j + 16 (high nibble).
struct block_iq4_nl {
    half  d;
    uchar qs[16];
};

// Native Q8_0 block: 32 values in 34 bytes (1 FP16 scale + 32 int8 codes).
struct block_q8_0 {
    half  d;
    char  qs[32];
};
