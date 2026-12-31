// src/gpu/metal/qwen4_metal_disk_cache.hpp - see qwen4_metal_disk_cache.cpp.
// Internal to the Metal engine: the on-disk prefix cache's format, its validation and the
// save/restore the engine's own methods call into. Not part of the public interface.
#pragma once

#include "qwen4_metal_engine.hpp"

#include <cstdint>
#include <cstring>

namespace basalt::metal {

// The engine's model id (pack + metallib + PLE override hashes): every cache file names it, so a
// restore refuses anything another build or model wrote.
std::string disk_cache_model_hash(const std::string& basalt_path, const std::string& metallib_path,
                                  const std::string& ple_override_path, const std::string& ple_override_dtype);

// Header of a .sintercache file, laid out and read exactly as the save and the restore spell it.
struct DiskHdr {
    uint32_t magic;
    uint32_t version;
    uint64_t model_hash;
    uint32_t n_tokens;
    uint32_t n_gdn;
    uint32_t n_qsa;
    uint32_t n_head_kv;
    uint32_t idx_block;
    uint32_t pooled_rows;
};

// Writes `n_tokens` tokens' recurrent state into `prefix_cache_dir` under a name made of
// `mid_hash` and the tokens' hash: structurally valid content is left as it is, anything else is
// replaced in one rename.
void save_prefix_to_disk(const std::string& prefix_cache_dir, uint64_t mid_hash, const std::vector<int32_t>& tokens,
                         uint32_t n_tokens, const Qwen4MetalConfig& cfg, size_t n_gdn, size_t n_qsa,
                         const MetalBuffer& ple_hist, const std::vector<MetalBuffer>& gdn_state,
                         const std::vector<MetalBuffer>& gdn_conv_hist, const std::vector<MetalBuffer>& qsa_idx_tail,
                         const std::vector<MetalBuffer>& qsa_idx_dead, const std::vector<MetalBuffer>& qsa_idx_pooled,
                         const std::vector<MetalBuffer>& qsa_k_fp4, const std::vector<MetalBuffer>& qsa_v_fp4,
                         uint64_t model_size_bytes);

// Returns the longest checkpoint among the saved files whose tokens are exactly the first
// `hdr.n_tokens` of `tokens`, or 0. The state buffers the caller passes in are filled and its
// n_tokens is returned through `out_n_tokens`.
uint32_t restore_prefix_from_disk(const std::string& prefix_cache_dir, uint64_t mid_hash,
                                  const std::vector<int32_t>& tokens, const Qwen4MetalConfig& cfg, size_t n_gdn,
                                  size_t n_qsa, const MetalBuffer& ple_hist,
                                  const std::vector<MetalBuffer>& gdn_state,
                                  const std::vector<MetalBuffer>& gdn_conv_hist,
                                  const std::vector<MetalBuffer>& qsa_idx_tail,
                                  const std::vector<MetalBuffer>& qsa_idx_dead,
                                  const std::vector<MetalBuffer>& qsa_idx_pooled,
                                  const std::vector<MetalBuffer>& qsa_k_fp4, const std::vector<MetalBuffer>& qsa_v_fp4,
                                  uint32_t& out_n_tokens);

// Shared numeric helpers (IQ4_NL codebook + fp16 decode): the disk cache validates buffer shapes
// that match the Metal shaders, and the engine's PLE decoder uses the same tables.
inline constexpr int8_t kIq4NlShared[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Half-precision (IEEE 754 binary16) to float32.
inline uint32_t fp16_bits_to_f32_bits(uint16_t h) noexcept {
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
    return bits;
}

// Dequantize one IQ4_NL row of `hd` elements (hd=128 -> 4 blocks x 18 bytes = 72 bytes), keeping
// the codebook and fp16 tables the engine's PLE decoder also uses.
inline void dequant_iq4_nl_row(const uint8_t* raw, float* out, uint32_t hd) noexcept {
    const uint32_t nb = hd / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 18u;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_bits_to_f32_bits(dh);
        const uint8_t* qs = blk + 2;
        float* dst = out + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t byte = qs[j];
            dst[j]      = d * float(kIq4NlShared[byte & 0xFu]);
            dst[j + 16] = d * float(kIq4NlShared[byte >> 4]);
        }
    }
}

// 144 bytes per (2 heads, head_dim) KV row the cache format keeps; shared with the format's callers.
constexpr uint32_t kDiskCacheKvRowBytes = 144u;

// The header size a file must have beyond its buffers: the disk cache's own size check against
// what the caller's buffers can hold.
size_t disk_cache_payload_bytes(uint32_t n_tokens, const Qwen4MetalConfig& cfg, size_t n_gdn, size_t n_qsa,
                                size_t ple_bytes, size_t pooled_bytes, size_t kv_bytes);

// Shader parameter structs (must match Metal shaders verbatim)
struct GemvParams       { uint32_t rows, cols; float matrix_scale; };
struct HcParams         { uint32_t n_embd, hc, hc_lr; float eps; };
struct RmsNormParams    { uint32_t rows, cols; float eps; };
struct RopeParams       { uint32_t n_tokens, n_heads, head_dim, rope_dim; float theta; };
struct GdnDecodeParams  { uint32_t h_k, h_v, S, C; float eps; int32_t gate_act; };
struct QsaDecodeParams  { uint32_t n_q_heads, n_kv_heads, head_dim, seq_len; float scale; };
struct QsaIdxAppendParams { uint32_t pos; float eps; };
struct QsaIdxScoreParams  { uint32_t n_kv, n_bid, width; };
struct ExpertDesc {
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t down_off;
    uint64_t vec_off;
    uint32_t n_gu;
    uint32_t n_dn;
};
struct BatchedStqParams      { uint32_t n_embd, n_ff, layer_base, top_k, n_tokens; };
struct GemmNaxParams         { int32_t M, N, K; };
struct BatchGemmParams       { uint32_t M, N, K; };
struct QuantI8Params         { uint32_t M, K; };
struct HcBatchParams         { uint32_t T, n_embd, hc, hc_lr; float eps; };
struct GdnBatchParams        { uint32_t T, h_k, h_v, S, C; float eps; int32_t gate_act; };
struct QsaBatchParams        { uint32_t T, pos0, n_q_heads, n_kv_heads, head_dim; float scale, eps; };
struct RouterBatchParams     { uint32_t T, n_experts, top_k, norm_topk; };
struct MoeCombineBatchParams { uint32_t T, n_embd, k; };
struct SplitParams           { uint32_t n_head, head_dim; };
struct RouterParams          { uint32_t n_experts, top_k, norm_topk; };
struct SwigluParams          { uint32_t n; };
struct GroupSlotsParams { uint32_t total_slots, n_expert; };
struct FusedMoeHcParams { uint32_t n_embd, n_ff, layer_base, top_k, hc; };
struct QsaIdxBatchParams { uint32_t T, pos0, cap, max_blocks, n_q_heads, n_kv_heads; float scale; };
struct MoeCombineParams      { uint32_t n_embd, k; };
struct StqHadParams          { uint32_t n, mode; };
struct StqGemvParams    { uint32_t n_in, n_out, rate_n, row_idx; };
struct Df2GemmParams  { uint32_t M, N, K; };
struct Df2NormParams  { uint32_t rows, cols; float eps; };
struct Df2RopeParams  { uint32_t T, n_heads, head_dim, pos0; float theta; };
struct DynConvParams  { uint32_t T, H, group, ld_dyn, d_off, b_off, mode; };
struct Df2RingParams  { uint32_t T, pos0, cap, n_kv, head_dim; };
struct Df2AttnParams  { uint32_t T, pos0, min_pos, window, cap, n_head, n_kv, head_dim; float scale; };
struct Df2TapParams   { uint32_t T, n_embd, slot_k; };

}  // namespace basalt::metal
