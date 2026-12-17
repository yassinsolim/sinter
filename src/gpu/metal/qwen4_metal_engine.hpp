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

struct Qwen4MetalStats {
    double load_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    uint32_t prompt_tokens = 0;
    uint32_t gen_tokens = 0;
    uint64_t gpu_allocated_bytes = 0;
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

    /// Run one token through all 40 layers + lm_head, returning argmax next token ID (and filling logits if non-null).
    int32_t step(int32_t token, int32_t prev0, int32_t prev1, uint32_t pos, bool compute_logits = true);

    /// Generate up to max_tokens from a UTF-8 prompt string.
    bool generate(const std::string& prompt,
                  uint32_t max_tokens,
                  bool greedy,
                  std::string& output_text,
                  Qwen4MetalStats& stats,
                  std::string& err);

    const Qwen4MetalConfig& config() const noexcept { return cfg_; }
    const basalt::program::Tokenizer& tokenizer() const noexcept { return tok_; }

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

    void run_hc_read(const std::string& prefix, bool compute_inject, MetalBuffer& inj_out);
    void run_i8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
    void run_bf16_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
    void run_fp8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y);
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
    MetalPipeline p_ple_gate_, p_ple_norm_conv_;

    // Weight sections in UMA MetalBuffers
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
};

}  // namespace basalt::metal
