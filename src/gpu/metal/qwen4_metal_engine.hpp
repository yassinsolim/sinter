// src/gpu/metal/qwen4_metal_engine.hpp
// End-to-end Apple Silicon Metal 4 inference engine for Qwen4-35B-A3B (.basalt STQ-PAIR1 pack).
// Features:
//   - Zero-copy UMA loading of dense, dense_i8, hc_fp8, head_i8, and STQ-PAIR1 experts
//   - Direct-SSD F_NOCACHE PLE n-gram table reader (~0 RAM overhead for 11.5 GiB table)
//   - 4-bit NVFP4 KV cache (Hadamard-256 K + E2M1/UE4M3) for 128K+ context on 24 GiB UMA
//   - Single-encoder command-buffer batching per token (minimal Metal dispatch overhead)
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/gpu/metal_runtime.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/program/tokenizer.hpp"

#include <functional>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::metal {

struct Qwen4MetalConfig {
    uint32_t n_layers = 40;
    uint32_t n_embd = 2048;
    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff = 512;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    uint32_t qsa_interval = 4;
    uint32_t idx_n_head = 4;
    uint32_t idx_dim = 128;
    uint32_t idx_block = 4;
    uint32_t idx_top_k = 2048;
    uint32_t hc = 4;
    uint32_t hc_lr = 256;
    uint32_t rope_dim = 64;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_k_heads = 16;
    uint32_t ssm_v_heads = 32;
    uint32_t ssm_d_conv = 4;
    uint32_t vocab_size = 248320;
    int32_t eos_token_id = 248046;
    int32_t ple_eos_token_id = 248044;
    uint32_t ple_dim = 128;
    uint64_t ple_mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    uint64_t ple_vocab[16] = {};
    uint64_t ple_offset[16] = {};
    uint32_t max_seq = 4096;  // configurable up to 131072
};

/// Exact PLE n-gram row-index hash matching src/models/qwen4exp/kernels/ngram.cpp:74-109:
/// missing (< 0) or EOS predecessors cut history forward and substitute `cfg.ple_eos_token_id`.
void compute_ple_rows(int32_t token, int32_t prev0, int32_t prev1,
                      const Qwen4MetalConfig& cfg, uint32_t out_rows[16]) noexcept;

struct SamplingParams {
    float temperature = 0.0f;       // 0.0 = greedy argmax
    int32_t top_k = 20;             // <= 0 disables top-k
    float top_p = 0.95f;            // >= 1.0 disables top-p
    float min_p = 0.0f;             // <= 0.0 disables min-p
    uint64_t seed = 0;              // 0 = random_device
    std::vector<std::string> stop;  // optional stop sequences
};

/// Callback invoked for each generated token's UTF-8 piece. Return false to abort generation early.
using TokenCallback = std::function<bool(const std::string& token_text, int32_t token_id)>;

/// Optional callback polled between prefill chunks. Return true to abort prefill immediately.
using CancelCallback = std::function<bool()>;

/// Sample one token ID from FP32 logits[vocab_size] according to SamplingParams.
int32_t sample_logits(const float* logits, uint32_t vocab_size, const SamplingParams& sp, uint64_t& rng_state);

struct Qwen4MetalStats {
    double load_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    uint32_t spec_rounds = 0;
    uint32_t spec_accepted = 0;
    uint64_t gpu_allocated_bytes = 0;
    std::string finish_reason = "stop";
};
class Qwen4MetalEngine {
public:
    Qwen4MetalEngine() = default;
    ~Qwen4MetalEngine();

    bool load(const std::string& basalt_path,
              const std::string& metallib_path,
              uint32_t max_seq,
              std::string& err);

    /// Release all model weight & KV buffers (for idle sleep / deallocation).
    void unload();
    bool is_loaded() const noexcept { return loaded_; }

    /// Reset recurrent GDN state, PLE conv history, and KV cache position for a new sequence.
    void reset_state();

    /// Run one token through all 40 layers + lm_head, returning argmax next token ID (or -1 if !compute_logits).
    int32_t step(int32_t token, int32_t prev0, int32_t prev1, uint32_t pos, bool compute_logits = true);

    /// Batched prefill for a contiguous chunk of T tokens (1 <= T <= kMaxPrefillChunk) at [pos0..pos0+T-1].
    /// When `exact_f32_i8` is true, uses FP32-activation INT8 GEMM (bit-compatible with step() GEMV)
    /// instead of INT8-quantized NAX GEMM, so speculative verification matches the target decode path exactly.
    void prefill_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                       int32_t prev0_init, int32_t prev1_init, bool compute_last_logits,
                       bool compute_all_logits = false, bool exact_f32_i8 = false);

    /// Direct access to last computed logits (for parity/regression tests).
    const float* last_logits() const noexcept { return static_cast<const float*>(buf_logits_.host_ptr()); }
    const float* df2_verify_logits() const noexcept { return static_cast<const float*>(df2_logits_.host_ptr()); }

    /// Enable NVMe disk-backed prefix cache directory (persists recurrent + QSA KV/indexer state across idle unloads & new sessions).
    void set_prefix_cache_dir(const std::string& dir) { prefix_cache_dir_ = dir; }

    /// Enable/disable DFlash2 speculative decoding (loaded automatically when pack contains `dflash2`).
    bool has_dflash2() const noexcept { return df2_loaded_; }
    void set_speculative(bool on) noexcept { use_speculative_ = on; }

    /// Override the pack's PLE lookup table with an external flat NVMe file (e.g. lossless BF16 `ple_bf16.bin`, 0 extra RAM!).
    /// Supported dtypes: "iq4_nl" (72 B/row), "q8_0" (136 B/row), "bf16" (256 B/row).
    void set_ple_override(const std::string& path, const std::string& dtype = "bf16") {
        ple_override_path_ = path;
        ple_override_dtype_ = dtype;
    }
    bool generate(const std::string& prompt,
                  uint32_t max_tokens,
                  const SamplingParams& sp,
                  std::string& output_text,
                  Qwen4MetalStats& stats,
                  std::string& err,
                  const TokenCallback& on_token = nullptr,
                  const CancelCallback& is_cancelled = nullptr);
    /// Legacy greedy overload for CLI convenience.
    bool generate(const std::string& prompt,
                  uint32_t max_tokens,
                  bool greedy,
                  std::string& output_text,
                  Qwen4MetalStats& stats,
                  std::string& err);
    const Qwen4MetalConfig& config() const noexcept { return cfg_; }
    const basalt::program::Tokenizer& tokenizer() const noexcept { return tok_; }
    basalt::program::Tokenizer& tokenizer() noexcept { return tok_; }

private:
    struct DenseEntry {
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t kind = 0;
        uint32_t ne0 = 0;
        uint32_t ne1 = 0;
    };
    struct I8Entry {
        uint64_t codes_off = 0;
        uint64_t scales_off = 0;
        uint32_t in_dim = 0;
        uint32_t out_dim = 0;
    };
    struct Fp8Entry {
        uint64_t codes_off = 0;
        uint64_t scales_off = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
    };
    struct ExpertMeta {
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t gu_type = 0;
        uint32_t d_type = 0;
    };

    static constexpr uint32_t kMaxPrefillChunk = 128;

    void run_hc_read(const std::string& prefix, bool compute_inject, MetalBuffer& inj_out);
    void run_i8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
    void run_bf16_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
    void run_fp8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
    void run_hc_read_batch(const std::string& prefix, uint32_t T, bool compute_inject, MetalBuffer& inj_out);
    void run_i8_gemm_nax(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T, bool exact_f32 = false);
    void run_bf16_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T);
    void run_fp8_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T);
    void run_stq_expert(uint32_t layer, uint32_t expert_id, uint32_t slot);
    void embed_token_q8_0(int32_t token, float* dst_2048);
    Qwen4MetalConfig cfg_;
    basalt::core::ModelFile mf_;
    basalt::program::Tokenizer tok_;
    basalt::ngram::PleReader ple_reader_;

    std::unique_ptr<MetalDevice> dev_;
    std::unique_ptr<MetalStream> stream_;
    bool loaded_ = false;

    // Pipelines
    MetalPipeline p_gemv_i8_, p_gemv_fp8_, p_gemv_bf16_;
    MetalPipeline p_hc_norm_, p_hc_silu_div_, p_hc_mix_gate_, p_hc_write_;
    MetalPipeline p_gdn_conv_, p_gdn_ab_, p_gdn_rec_;
    MetalPipeline p_qsa_split_, p_rmsnorm_, p_rope_tab_, p_kv_append_fp4_, p_qsa_attn_fp4_;
    MetalPipeline p_qsa_idx_append_, p_qsa_block_scores_, p_qsa_block_topk_, p_qsa_attn_fp4_sel_;
    MetalPipeline p_moe_router_, p_swiglu_, p_moe_combine_;
    MetalPipeline p_stq_had_, p_stq_gemv_;
    MetalPipeline p_stq_b_gu_prep_, p_stq_b_gu_gemv_, p_stq_b_swiglu_, p_stq_b_dn_gemv_, p_stq_b_dn_post_;
    MetalPipeline p_stq_group_slots_, p_stq_grp_gu_gemm_, p_stq_grp_dn_gemm_;
    MetalPipeline p_stq_fused_epilogue_;
    MetalPipeline p_ple_gate_, p_ple_norm_conv_;
    // Batched NAX prefill pipelines
    MetalPipeline p_quant_i8_rows_, p_gemm_nax_i8_, p_gemm_i8_batch_, p_gemm_fp8_batch_, p_gemm_bf16_batch_;
    MetalPipeline p_cast_f16_vec_, p_gemm_nax_f16_i8w_;
    MetalPipeline p_hc_norm_b_, p_hc_silu_b_, p_hc_mix_b_, p_hc_write_b_;
    MetalPipeline p_gdn_conv_b_, p_gdn_ab_b_, p_gdn_rec_b_;
    MetalPipeline p_qsa_block_scores_b_, p_qsa_block_topk_b_, p_qsa_prefill_fp4_sel_;
    MetalPipeline p_qsa_split_b_, p_qsa_idx_app_b_, p_kv_app_fp4_b_, p_qsa_prefill_fp4_;
    MetalPipeline p_moe_router_b_, p_moe_combine_b_, p_ple_gate_b_, p_ple_norm_conv_b_;
    // DFlash2 drafter pipelines
    MetalPipeline p_df2_q8_gemm_, p_df2_rmsnorm_, p_df2_rope_, p_df2_dynconv_, p_df2_ring_app_, p_df2_attn_, p_df2_copy_tap_;
    MetalBuffer buf_dense_;      // 124 MiB
    MetalBuffer buf_dense_i8_;   // 1355 MiB
    MetalBuffer buf_hc_fp8_;     // 337 MiB
    MetalBuffer buf_head_i8_;    // 486 MiB
    MetalBuffer buf_experts_;    // 10.46 GiB (STQ 2.75 bpw)
    MetalBuffer buf_exp_descs_;  // [n_layers * n_expert] ExpertDesc GPU table

    // token_embd.weight kept in host memory (515 MiB Q8_0) for O(1) CPU row lookup
    std::vector<uint8_t> token_embd_q8_0_;

    // Metadata maps
    std::unordered_map<std::string, DenseEntry> dense_map_;
    std::unordered_map<std::string, I8Entry> i8_map_;
    std::unordered_map<std::string, Fp8Entry> fp8_map_;
    std::vector<std::vector<ExpertMeta>> experts_;  // [layer][expert]
    uint64_t head_scales_off_ = 0;

    // RoPE FP64-built cos/sin tables [max_seq, 32]
    MetalBuffer buf_cos_tab_, buf_sin_tab_;

    // Persistent recurrent & KV state
    std::vector<MetalBuffer> gdn_state_;      // 30 layers x [128, 32, 128] f32 = 60 MiB
    std::vector<MetalBuffer> gdn_conv_hist_;  // 30 layers x [8192, 3] f32 = 2.8 MiB
    std::vector<MetalBuffer> qsa_k_fp4_;      // 10 layers x [max_seq, 2, 144] u8
    std::vector<MetalBuffer> qsa_v_fp4_;      // 10 layers x [max_seq, 2, 144] u8
    std::vector<MetalBuffer> qsa_idx_tail_;   // 10 layers x [3, 128] f32
    std::vector<MetalBuffer> qsa_idx_dead_;   // 10 layers x [128] f32
    std::vector<MetalBuffer> qsa_idx_pooled_; // 10 layers x [max_blocks, 128] f32
    MetalBuffer ple_hist_;                    // [8192, 9] f32

    // Per-token scratch buffers
    MetalBuffer buf_R_, buf_xn_, buf_lo_, buf_up_, buf_mixed_, buf_bo_;
    MetalBuffer buf_inj_, buf_inj2_;
    MetalBuffer buf_qkv_, buf_h_, buf_alpha_, buf_beta_, buf_decay_, buf_z_, buf_y_;
    MetalBuffer buf_qfull_, buf_qcur_, buf_qgate_, buf_kcur_, buf_vcur_, buf_attn_;
    MetalBuffer buf_idx_raw_, buf_q_idx_, buf_idx_scores_, buf_idx_ids_;
    MetalBuffer buf_pos_;
    MetalBuffer buf_router_logits_, buf_top_ids_, buf_top_w_;
    MetalBuffer buf_sh_gate_, buf_sh_up_, buf_sh_h_, buf_sh_out_, buf_sh_scalar_;
    MetalBuffer buf_exp_xprep_, buf_exp_g_in_, buf_exp_u_in_, buf_exp_g_, buf_exp_u_, buf_exp_h_;
    MetalBuffer buf_exp_hprep_, buf_exp_d_in_, buf_exp_parts_;
    MetalBuffer buf_b_xprep_, buf_b_yinner_, buf_b_hprep_, buf_b_dinner_;
    MetalBuffer buf_ple_emb_, buf_ple_key_, buf_ple_val_, buf_ple_gate_;
    MetalBuffer buf_logits_;
    // Batched NAX prefill scratch (sized for kMaxPrefillChunk = 64 tokens; ~85 MiB total)
    MetalBuffer pbuf_act_f16_;
    MetalBuffer pbuf_R_, pbuf_xn_, pbuf_lo_, pbuf_up_, pbuf_mixed_, pbuf_bo_, pbuf_inj_, pbuf_inj2_;
    MetalBuffer pbuf_act_i8_, pbuf_act_sc_;
    MetalBuffer pbuf_qkv_, pbuf_h_, pbuf_alpha_, pbuf_beta_, pbuf_decay_, pbuf_z_, pbuf_y_;
    MetalBuffer pbuf_qfull_, pbuf_qcur_, pbuf_qgate_, pbuf_kcur_, pbuf_vcur_, pbuf_attn_;
    MetalBuffer pbuf_idx_raw_, pbuf_q_idx_, pbuf_pos_;
    MetalBuffer pbuf_router_logits_, pbuf_top_ids_, pbuf_top_w_;
    MetalBuffer pbuf_idx_scores_, pbuf_idx_ids_;
    MetalBuffer pbuf_sh_gate_, pbuf_sh_up_, pbuf_sh_h_, pbuf_sh_out_, pbuf_sh_scalar_;
    MetalBuffer pbuf_b_xprep_, pbuf_b_yinner_, pbuf_b_hprep_, pbuf_b_dinner_, pbuf_exp_parts_;
    MetalBuffer pbuf_grp_expert_, pbuf_grp_count_, pbuf_grp_slots_, pbuf_n_groups_;
    MetalBuffer pbuf_ple_emb_, pbuf_ple_key_, pbuf_ple_val_, pbuf_ple_gate_;

    // DFlash2 5-layer speculative drafter (block=8, targets=[19,23,27,31,35], 524 MiB)
    struct Df2Tensor { uint64_t offset = 0; uint64_t bytes = 0; uint32_t rows = 0; uint32_t cols = 0; };
    bool df2_loaded_ = false;
    bool use_speculative_ = false;
    uint32_t df2_layers_ = 5, df2_block_ = 8, df2_window_ = 2048, df2_cap_ = 2112;
    uint32_t df2_n_head_ = 16, df2_n_kv_ = 2, df2_head_dim_ = 128, df2_ff_ = 6144;
    uint32_t df2_conv_group_ = 16, df2_rank_ = 256, df2_top_k_ = 16;
    int32_t  df2_mask_id_ = 248077;
    float    df2_theta_ = 10000000.0f, df2_eps_ = 1e-6f;
    uint32_t df2_targets_[5] = {19, 23, 27, 31, 35};
    std::unordered_map<std::string, Df2Tensor> df2_map_;
    MetalBuffer buf_df2_;                           // 524 MiB DFlash2 weights
    std::vector<MetalBuffer> df2_k_ring_, df2_v_ring_; // 5 layers x [2112, 2, 128] f16
    MetalBuffer df2_taps_;                          // [kMaxPrefillChunk, 5 * 2048] f32
    MetalBuffer df2_ctx_, df2_x_, df2_xn_, df2_dyn_, df2_tmp_;
    MetalBuffer df2_q_, df2_k_, df2_v_, df2_attn_, df2_gate_, df2_up_, df2_h_, df2_selh_;
    MetalBuffer df2_logits_;                        // [8, vocab_size] f32
    std::vector<uint8_t> snap_gdn_state_;
    std::vector<uint8_t> snap_gdn_conv_;
    std::vector<uint8_t> snap_qsa_tail_;
    std::vector<uint8_t> snap_qsa_dead_;
    std::vector<uint8_t> snap_ple_hist_;

    // Multi-turn prompt prefix cache (checkpoints recurrent state at prompt end & every ~512 tokens)
    struct PrefixCheckpoint {
        uint32_t n_tokens = 0;
        std::vector<uint8_t> gdn_state;
        std::vector<uint8_t> gdn_conv;
        std::vector<uint8_t> qsa_tail;
        std::vector<uint8_t> qsa_dead;
        std::vector<uint8_t> ple_hist;
    };
    std::vector<int32_t> cached_tokens_;
    std::vector<PrefixCheckpoint> prefix_checkpoints_;
    void save_prefix_checkpoint(uint32_t n_tokens);
    std::string model_id_;
    std::string prefix_cache_dir_;
    void save_prefix_to_disk(const std::vector<int32_t>& tokens, uint32_t n_tokens);
    uint32_t try_restore_prefix_from_disk(const std::vector<int32_t>& tokens);
    void restore_prefix_checkpoint(const PrefixCheckpoint& cp);
    void clear_prefix_cache();
    std::string ple_override_path_;
    std::string ple_override_dtype_ = "iq4_nl";
    uint32_t ple_row_bytes_ = 72;   // 72 (IQ4_NL), 136 (Q8_0), or 256 (BF16)
    uint32_t ple_format_ = 0;       // 0 = IQ4_NL, 1 = Q8_0, 2 = BF16
    void decode_ple_row(const uint8_t* src, float* dst, uint32_t dim) const noexcept;

    void df2_commit_taps(uint32_t T, uint32_t pos0);
    void df2_draft_block(int32_t anchor, uint32_t pos0, int32_t out_drafts[7]);
    void snapshot_recurrent_state();
    void restore_recurrent_state();
};

}  // namespace basalt::metal
