// src/gpu/metal/qwen4_metal_engine.cpp
// End-to-end Apple Silicon Metal 4 inference engine for Qwen4-35B-A3B (.basalt STQ-PAIR1 pack).
#include "qwen4_metal_engine.hpp"
#include "qwen4_metal_disk_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/program/qwen_forms.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include "basalt/platform/file.hpp"
namespace basalt::metal {
namespace {

bool pread_all(int fd, void* dst, uint64_t n, uint64_t off, std::string& err) {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const uint64_t want = std::min<uint64_t>(n - done, 64ull << 20);
        const int64_t r = basalt::platform::pread(fd, p + done, size_t(want), off + done);
        if (r <= 0) {
            err = "pread failed at offset " + std::to_string(off + done);
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

}  // namespace

Qwen4MetalEngine::~Qwen4MetalEngine() {
    unload();
}

void Qwen4MetalEngine::unload() {
    ple_reader_.close();
    buf_dense_ = {};
    buf_dense_i8_ = {};
    buf_hc_fp8_ = {};
    buf_head_i8_ = {};
    buf_experts_ = {};
    token_embd_q8_0_.clear();
    token_embd_q8_0_.shrink_to_fit();
    gdn_state_.clear();
    gdn_conv_hist_.clear();
    qsa_k_fp4_.clear();
    qsa_v_fp4_.clear();
    qsa_idx_tail_.clear();
    qsa_idx_dead_.clear();
    qsa_idx_pooled_.clear();
    ple_hist_ = {};
    clear_prefix_cache();
    buf_df2_ = {};
    df2_k_ring_.clear();
    df2_v_ring_.clear();
    df2_loaded_ = false;
    dev_.reset();
    loaded_ = false;
}

bool Qwen4MetalEngine::load(const std::string& basalt_path,
                            const std::string& metallib_path,
                            uint32_t max_seq,
                            std::string& err) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();

    if (!mf_.open(basalt_path, err, /*allow_parts=*/true)) return false;
    if (!mf_.load_meta(err)) return false;
    model_id_ = disk_cache_model_hash(basalt_path, metallib_path, ple_override_path_, ple_override_dtype_);

    cfg_.max_seq = max_seq;
    const auto* kv = mf_.meta().get("gguf_kv");
    if (!kv) { err = "meta missing gguf_kv"; return false; }
    auto get_u = [&](const char* k, uint32_t& dst) {
        if (const auto* v = kv->get(k)) dst = uint32_t(v->u64());
    };
    get_u("qwen4exp.block_count", cfg_.n_layers);
    get_u("qwen4exp.embedding_length", cfg_.n_embd);
    get_u("qwen4exp.expert_count", cfg_.n_expert);
    get_u("qwen4exp.expert_used_count", cfg_.n_expert_used);
    get_u("qwen4exp.expert_feed_forward_length", cfg_.n_ff);
    get_u("qwen4exp.attention.head_count", cfg_.n_head);
    get_u("qwen4exp.attention.head_count_kv", cfg_.n_head_kv);
    get_u("qwen4exp.attention.key_length", cfg_.head_dim);
    get_u("qwen4exp.full_attention_interval", cfg_.qsa_interval);
    get_u("qwen4exp.hyper_connection.count", cfg_.hc);
    get_u("qwen4exp.hyper_connection.low_rank", cfg_.hc_lr);
    get_u("qwen4exp.rope.dimension_count", cfg_.rope_dim);
    get_u("qwen4exp.embedding_length_per_layer_input", cfg_.ple_dim);
    if (const auto* v = kv->get("qwen4exp.rope.freq_base")) cfg_.rope_theta = float(v->num());
    if (const auto* v = kv->get("qwen4exp.attention.layer_norm_rms_epsilon")) cfg_.rms_eps = float(v->num());
    if (const auto* v = kv->get("tokenizer.ggml.eos_token_id")) cfg_.eos_token_id = int32_t(v->i64());
    if (const auto* v = kv->get("qwen4exp.ple.eos_token_id")) cfg_.ple_eos_token_id = int32_t(v->i64());

    if (const auto* vm = kv->get("qwen4exp.ple.layer_multipliers"); vm && vm->items.size() == 3) {
        for (int i = 0; i < 3; ++i) cfg_.ple_mult[i] = vm->items[i].u64();
    }
    if (const auto* vv = kv->get("qwen4exp.ple.head_vocab_sizes"); vv && vv->items.size() == 16) {
        for (int i = 0; i < 16; ++i) cfg_.ple_vocab[i] = vv->items[i].u64();
    }
    if (const auto* vo = kv->get("qwen4exp.ple.head_offsets"); vo && vo->items.size() == 16) {
        for (int i = 0; i < 16; ++i) cfg_.ple_offset[i] = vo->items[i].u64();
    }

    // 2. Load BPE tokenizer from pack sections
    {
        std::vector<uint8_t> vocab, merges, types;
        if (!mf_.read("tokenizer/vocab.json", vocab, err) ||
            !mf_.read("tokenizer/merges.txt", merges, err) ||
            !mf_.read("tokenizer/token_type.json", types, err)) {
            return false;
        }
        tok_.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
        if (!tok_.load(std::string_view(reinterpret_cast<const char*>(vocab.data()), vocab.size()),
                       std::string_view(reinterpret_cast<const char*>(merges.data()), merges.size()),
                       std::string_view(reinterpret_cast<const char*>(types.data()), types.size()),
                       err)) {
            return false;
        }
    }

    // 3. Parse dense.index
    {
        std::vector<uint8_t> raw;
        if (!mf_.read("dense.index", raw, err)) return false;
        std::istringstream iss(std::string(raw.begin(), raw.end()));
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string name;
            uint64_t f0, kind, off, bytes, f4, f5, ne0, ne1;
            if (!(ls >> name >> f0 >> kind >> off >> bytes >> f4 >> f5 >> ne0 >> ne1)) continue;
            dense_map_[name] = DenseEntry{off, bytes, uint32_t(kind), uint32_t(ne0), uint32_t(ne1)};
        }
    }

    // 4. Parse dense_i8, hc_fp8, head_i8 metadata
    if (const auto* di8 = mf_.meta().get("dense_i8")) {
        if (const auto* ts = di8->get("tensors")) {
            for (const auto& [name, obj] : ts->members) {
                I8Entry e;
                if (const auto* v = obj.get("offset")) e.codes_off = v->u64();
                if (const auto* v = obj.get("scales_offset")) e.scales_off = v->u64();
                if (const auto* v = obj.get("in")) e.in_dim = uint32_t(v->u64());
                if (const auto* v = obj.get("out")) e.out_dim = uint32_t(v->u64());
                i8_map_[name] = e;
            }
        }
    }
    if (const auto* hc = mf_.meta().get("hc_fp8")) {
        if (const auto* ts = hc->get("tensors")) {
            for (const auto& [name, obj] : ts->members) {
                Fp8Entry e;
                if (const auto* v = obj.get("codes")) e.codes_off = v->u64();
                if (const auto* v = obj.get("scales")) e.scales_off = v->u64();
                if (const auto* v = obj.get("rows")) e.rows = uint32_t(v->u64());
                if (const auto* v = obj.get("cols")) e.cols = uint32_t(v->u64());
                fp8_map_[name] = e;
            }
        }
    }
    if (const auto* hi8 = mf_.meta().get("head_i8")) {
        if (const auto* v = hi8->get("scales_offset")) head_scales_off_ = v->u64();
        if (const auto* v = hi8->get("out")) cfg_.vocab_size = uint32_t(v->u64());
    }

    // 5. Parse experts.layout (v8 per-expert variable-rate STQ-PAIR1)
    {
        std::vector<uint8_t> raw;
        if (!mf_.read("experts.layout", raw, err)) return false;
        experts_.assign(cfg_.n_layers, std::vector<ExpertMeta>(cfg_.n_expert));
        std::vector<uint64_t> layer_cursor(cfg_.n_layers, 0);
        std::istringstream iss(std::string(raw.begin(), raw.end()));
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            if (line[0] == 'e') {
                char tag;
                uint32_t l, e, gu, dn, up;
                uint64_t bsz;
                if (ls >> tag >> l >> e >> gu >> dn >> up >> bsz) {
                    if (l < cfg_.n_layers && e < cfg_.n_expert) {
                        experts_[l][e] = ExpertMeta{layer_cursor[l], bsz, gu, dn};
                        layer_cursor[l] += bsz;
                    }
                }
            } else {
                uint32_t l, gu, dn;
                uint64_t off, max_b;
                if (ls >> l >> gu >> dn >> off >> max_b) {
                    if (l < cfg_.n_layers) layer_cursor[l] = off;
                }
            }
        }
    }

    // 6. Initialize MetalDevice, load metallib, compile pipelines
    dev_ = std::make_unique<MetalDevice>();
    dev_->load_library(metallib_path);
    stream_ = std::make_unique<MetalStream>(dev_->create_stream());

    p_gemv_i8_       = dev_->get_pipeline("gemv_i8_row_f32");
    p_gemv_fp8_      = dev_->get_pipeline("gemv_fp8_row_f32");
    p_gemv_bf16_     = dev_->get_pipeline("gemv_bf16_row_f32");
    p_hc_norm_       = dev_->get_pipeline("hc_norm_streams_f32");
    p_hc_silu_div_   = dev_->get_pipeline("hc_silu_div_f32");
    p_hc_mix_gate_   = dev_->get_pipeline("hc_mix_gate_f32");
    p_hc_write_      = dev_->get_pipeline("hc_write_f32");
    p_gdn_conv_      = dev_->get_pipeline("gdn_conv1d_silu_f32");
    p_gdn_ab_        = dev_->get_pipeline("gdn_ab_epilogue_f32");
    p_gdn_rec_       = dev_->get_pipeline("gdn_recurrence_decode_f32");
    p_qsa_split_     = dev_->get_pipeline("qsa_split_q_gate_f32");
    p_rmsnorm_       = dev_->get_pipeline("rmsnorm_f32");
    p_rope_tab_      = dev_->get_pipeline("rope_partial_tab_f32");
    p_kv_append_fp4_ = dev_->get_pipeline("kv_append_fp4");
    p_qsa_attn_fp4_  = dev_->get_pipeline("qsa_decode_attn_fp4kv");
    p_qsa_idx_append_   = dev_->get_pipeline("qsa_indexer_append_f32");
    p_qsa_block_scores_ = dev_->get_pipeline("qsa_block_scores_f32");
    p_qsa_block_topk_   = dev_->get_pipeline("qsa_block_topk_f32");
    p_qsa_attn_fp4_sel_ = dev_->get_pipeline("qsa_decode_attn_fp4kv_sel");
    p_moe_router_    = dev_->get_pipeline("moe_router_topk_f32");
    p_swiglu_        = dev_->get_pipeline("swiglu_f32");
    p_moe_combine_   = dev_->get_pipeline("moe_combine_f32");
    p_stq_had_       = dev_->get_pipeline("stq_fwht128_vec_f32");
    p_stq_gemv_      = dev_->get_pipeline("gemv_stq_pair1_f32");
    p_stq_b_gu_prep_ = dev_->get_pipeline("stq_batched_gu_prep_f32");
    p_stq_b_gu_gemv_ = dev_->get_pipeline("stq_batched_gu_gemv_f32");
    p_stq_b_swiglu_  = dev_->get_pipeline("stq_batched_swiglu_dprep_f32");
    p_stq_b_dn_gemv_ = dev_->get_pipeline("stq_batched_down_gemv_f32");
    p_stq_fused_epilogue_ = dev_->get_pipeline("stq_down_post_combine_hc_f32");
    p_stq_b_dn_post_ = dev_->get_pipeline("stq_batched_down_post_f32");
    p_stq_group_slots_ = dev_->get_pipeline("stq_group_slots_f32");
    p_stq_grp_gu_gemm_ = dev_->get_pipeline("stq_grouped_gu_gemm_f32");
    p_stq_grp_dn_gemm_ = dev_->get_pipeline("stq_grouped_down_gemm_f32");
    p_quant_i8_rows_   = dev_->get_pipeline("quantize_f32_to_i8_rows");
    p_cast_f16_vec_    = dev_->get_pipeline("cast_f32_to_f16_vec");
    p_gemm_nax_f16_i8w_= dev_->get_pipeline("gemm_nax_f16_i8w_nt");
    p_gemm_nax_i8_     = dev_->get_pipeline("gemm_nax_i8_nt");
    p_gemm_i8_batch_   = dev_->get_pipeline("gemm_i8_batch_f32");
    p_gemm_fp8_batch_  = dev_->get_pipeline("gemm_fp8_batch_f32");
    p_gemm_bf16_batch_ = dev_->get_pipeline("gemm_bf16_batch_f32");
    p_hc_norm_b_       = dev_->get_pipeline("hc_norm_streams_batch_f32");
    p_hc_silu_b_       = dev_->get_pipeline("hc_silu_div_batch_f32");
    p_hc_mix_b_        = dev_->get_pipeline("hc_mix_gate_batch_f32");
    p_hc_write_b_      = dev_->get_pipeline("hc_write_batch_f32");
    p_gdn_conv_b_      = dev_->get_pipeline("gdn_conv1d_silu_batch_f32");
    p_gdn_ab_b_        = dev_->get_pipeline("gdn_ab_epilogue_batch_f32");
    p_gdn_rec_b_       = dev_->get_pipeline("gdn_recurrence_batch_f32");
    p_qsa_split_b_     = dev_->get_pipeline("qsa_split_q_gate_batch_f32");
    p_qsa_idx_app_b_   = dev_->get_pipeline("qsa_indexer_append_batch_f32");
    p_kv_app_fp4_b_    = dev_->get_pipeline("kv_append_fp4_batch");
    p_qsa_prefill_fp4_ = dev_->get_pipeline("qsa_prefill_attn_fp4kv");
    p_qsa_block_scores_b_  = dev_->get_pipeline("qsa_block_scores_batch_f32");
    p_qsa_block_topk_b_    = dev_->get_pipeline("qsa_block_topk_batch_f32");
    p_qsa_prefill_fp4_sel_ = dev_->get_pipeline("qsa_prefill_attn_fp4kv_sel");
    p_moe_router_b_    = dev_->get_pipeline("moe_router_topk_batch_f32");
    p_moe_combine_b_   = dev_->get_pipeline("moe_combine_batch_f32");
    p_ple_gate_b_      = dev_->get_pipeline("ple_gate_batch_f32");
    p_ple_norm_conv_b_ = dev_->get_pipeline("ple_norm_conv_batch_f32");
    p_ple_gate_      = dev_->get_pipeline("ple_gate_f32");
    p_ple_norm_conv_ = dev_->get_pipeline("ple_norm_conv_f32");
    p_df2_q8_gemm_   = dev_->get_pipeline("gemm_q8_0_batch_f32");
    p_df2_rmsnorm_   = dev_->get_pipeline("rmsnorm_bf16_w_f32");
    p_df2_rope_      = dev_->get_pipeline("df2_rope_f32");
    p_df2_dynconv_   = dev_->get_pipeline("df2_dyn_conv2_f32");
    p_df2_ring_app_  = dev_->get_pipeline("df2_kv_ring_append_f16");
    p_df2_attn_      = dev_->get_pipeline("df2_gqa_window_attn_f32");
    p_df2_copy_tap_  = dev_->get_pipeline("df2_copy_tap_f32");
    const int fd = basalt::platform::open_unbuffered(basalt_path);
    if (fd < 0) { err = "failed to open " + basalt_path; return false; }

    auto load_section = [&](const char* name, MetalBuffer& dst) -> bool {
        const auto r = mf_.range(name);
        if (r.empty()) { err = std::string("missing section ") + name; return false; }
        dst = dev_->alloc(r.bytes);
        return pread_all(fd, dst.host_ptr(), r.bytes, r.offset, err);
    };

    if (!load_section("dense", buf_dense_) ||
        !load_section("dense_i8", buf_dense_i8_) ||
        !load_section("hc_fp8", buf_hc_fp8_) ||
        !load_section("head_i8", buf_head_i8_) ||
        !load_section("experts", buf_experts_)) {
        basalt::platform::close_fd(fd);
        return false;
    }

    // Load token_embd.weight (Q8_0, 515 MiB) into host vector for instant CPU lookup
    const auto gguf_sec = mf_.range("gguf");
    const auto* ts = mf_.meta().get("tensors");
    if (!ts) { basalt::platform::close_fd(fd); err = "meta missing tensors"; return false; }
    if (const auto* te = ts->get("token_embd.weight")) {
        const uint64_t off = te->get("offset")->u64();
        const uint64_t sz  = te->get("bytes")->u64();
        token_embd_q8_0_.resize(sz);
        if (!pread_all(fd, token_embd_q8_0_.data(), sz, gguf_sec.offset + off, err)) {
            basalt::platform::close_fd(fd);
            return false;
        }
    }
    basalt::platform::close_fd(fd);

    // 8. Open direct-SSD PLE reader (pack IQ4_NL by default, or external lossless BF16/Q8_0 override, 0 RAM!)
    if (!ple_override_path_.empty()) {
        if (ple_override_dtype_ == "bf16" || ple_override_dtype_ == "BF16") {
            ple_format_ = 2u;
            ple_row_bytes_ = cfg_.ple_dim * 2u;           // 256 bytes for hd=128
        } else if (ple_override_dtype_ == "q8_0" || ple_override_dtype_ == "Q8_0") {
            ple_format_ = 1u;
            ple_row_bytes_ = (cfg_.ple_dim / 32u) * 34u;  // 136 bytes for hd=128
        } else {
            ple_format_ = 0u;
            ple_row_bytes_ = (cfg_.ple_dim / 32u) * 18u;  // 72 bytes for hd=128
        }
        uint64_t ple_bytes = 0;
        if (!basalt::platform::file_size(ple_override_path_, ple_bytes) || ple_bytes == 0) {
            err = "ple override file not found: " + ple_override_path_;
            return false;
        }
        const uint64_t n_rows = ple_bytes / ple_row_bytes_;
        if (const auto* ple_t = ts->get("per_layer_token_embd.weight")) {
            const uint64_t pack_rows = ple_t->get("bytes")->u64() / ((cfg_.ple_dim / 32u) * 18u);
            if (n_rows != pack_rows) {
                err = "ple override row count mismatch: file has " + std::to_string(n_rows) +
                      ", pack expects " + std::to_string(pack_rows);
                return false;
            }
        }
        if (!ple_reader_.open(ple_override_path_, 0, n_rows, /*max_inflight=*/32, /*cache_rows=*/0, err, ple_row_bytes_)) {
            return false;
        }
        basalt::log::info("basalt metal", "using external %s PLE table (%llu rows, %u B/row, 0 RAM): %s",
                          ple_override_dtype_.c_str(), (unsigned long long)n_rows, ple_row_bytes_, ple_override_path_.c_str());
    } else if (const auto* ple_t = ts->get("per_layer_token_embd.weight")) {
        ple_format_ = 0u;
        ple_row_bytes_ = (cfg_.ple_dim / 32u) * 18u;  // 72 bytes for hd=128
        const uint64_t ple_off = gguf_sec.offset + ple_t->get("offset")->u64();
        const uint64_t n_rows = ple_t->get("bytes")->u64() / ple_row_bytes_;
        if (!ple_reader_.open(basalt_path, ple_off, n_rows, /*max_inflight=*/32, /*cache_rows=*/0, err, ple_row_bytes_)) {
            return false;
        }
    }
    // 9. Build FP64 RoPE cos/sin tables [max_seq, 32]
    const uint32_t half_rot = cfg_.rope_dim / 2u;
    buf_cos_tab_ = dev_->alloc(size_t(cfg_.max_seq) * half_rot * sizeof(float));
    buf_sin_tab_ = dev_->alloc(size_t(cfg_.max_seq) * half_rot * sizeof(float));
    auto* ctab = static_cast<float*>(buf_cos_tab_.host_ptr());
    auto* stab = static_cast<float*>(buf_sin_tab_.host_ptr());
    for (uint32_t p = 0; p < cfg_.max_seq; ++p) {
        for (uint32_t i = 0; i < half_rot; ++i) {
            const double freq = std::pow(double(cfg_.rope_theta), -double(2u * i) / double(cfg_.rope_dim));
            const double ang  = double(p) * freq;
            ctab[size_t(p) * half_rot + i] = float(std::cos(ang));
            stab[size_t(p) * half_rot + i] = float(std::sin(ang));
        }
    }

    // 10. Allocate persistent state (GDN states, QSA NVFP4 KV cache, PLE conv history)
    const uint32_t C = (2u * cfg_.ssm_k_heads + cfg_.ssm_v_heads) * cfg_.ssm_state_size;  // 8192
    const uint32_t max_blocks = (cfg_.max_seq / cfg_.idx_block) + 2u;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        if ((l % cfg_.qsa_interval) == (cfg_.qsa_interval - 1u)) {
            const size_t kv_bytes = size_t(cfg_.max_seq) * cfg_.n_head_kv * 144u;
            qsa_k_fp4_.push_back(dev_->alloc(kv_bytes));
            qsa_v_fp4_.push_back(dev_->alloc(kv_bytes));
            qsa_idx_tail_.push_back(dev_->alloc(size_t(cfg_.idx_block - 1u) * cfg_.idx_dim * sizeof(float)));
            qsa_idx_dead_.push_back(dev_->alloc(size_t(cfg_.idx_dim) * sizeof(float)));
            qsa_idx_pooled_.push_back(dev_->alloc(size_t(max_blocks) * cfg_.idx_dim * sizeof(float)));
        } else {
            gdn_state_.push_back(dev_->alloc(size_t(cfg_.ssm_state_size) * cfg_.ssm_v_heads * cfg_.ssm_state_size * sizeof(float)));
            gdn_conv_hist_.push_back(dev_->alloc(size_t(C) * 3u * sizeof(float)));
        }
    }
    ple_hist_ = dev_->alloc(size_t(cfg_.hc * cfg_.n_embd) * 9u * sizeof(float));

    // 11. Allocate per-token scratch buffers
    const uint32_t hc_dim = cfg_.hc * cfg_.n_embd;  // 8192
    buf_R_      = dev_->alloc(hc_dim * sizeof(float));
    buf_xn_     = dev_->alloc(hc_dim * sizeof(float));
    buf_lo_     = dev_->alloc(cfg_.hc_lr * sizeof(float));
    buf_up_     = dev_->alloc(hc_dim * sizeof(float));
    buf_mixed_  = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_bo_     = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_inj_    = dev_->alloc(cfg_.hc * sizeof(float));
    buf_inj2_   = dev_->alloc(cfg_.hc * sizeof(float));

    buf_qkv_    = dev_->alloc(C * sizeof(float));
    buf_h_      = dev_->alloc(C * sizeof(float));
    buf_alpha_  = dev_->alloc(cfg_.ssm_v_heads * sizeof(float));
    buf_beta_   = dev_->alloc(cfg_.ssm_v_heads * sizeof(float));
    buf_decay_  = dev_->alloc(cfg_.ssm_v_heads * sizeof(float));
    buf_z_      = dev_->alloc(cfg_.ssm_v_heads * cfg_.ssm_state_size * sizeof(float));
    buf_y_      = dev_->alloc(cfg_.ssm_v_heads * cfg_.ssm_state_size * sizeof(float));

    buf_qfull_  = dev_->alloc(cfg_.n_head * 2u * cfg_.head_dim * sizeof(float));
    buf_qcur_   = dev_->alloc(cfg_.n_head * cfg_.head_dim * sizeof(float));
    buf_qgate_  = dev_->alloc(cfg_.n_head * cfg_.head_dim * sizeof(float));
    buf_kcur_   = dev_->alloc(cfg_.n_head_kv * cfg_.head_dim * sizeof(float));
    buf_idx_raw_    = dev_->alloc(cfg_.idx_dim * sizeof(float));
    buf_q_idx_      = dev_->alloc(cfg_.idx_n_head * cfg_.idx_dim * sizeof(float));
    buf_idx_scores_ = dev_->alloc(size_t(max_blocks) * sizeof(float));
    buf_idx_ids_    = dev_->alloc(size_t(cfg_.idx_top_k + cfg_.idx_block - 1u) * sizeof(int32_t));
    buf_vcur_   = dev_->alloc(cfg_.n_head_kv * cfg_.head_dim * sizeof(float));
    buf_attn_   = dev_->alloc(cfg_.n_head * cfg_.head_dim * sizeof(float));
    buf_pos_    = dev_->alloc(sizeof(int32_t));

    buf_router_logits_ = dev_->alloc(cfg_.n_expert * sizeof(float));
    buf_top_ids_       = dev_->alloc(cfg_.n_expert_used * sizeof(int32_t));
    buf_top_w_         = dev_->alloc(cfg_.n_expert_used * sizeof(float));

    buf_sh_gate_   = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_sh_up_     = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_sh_h_      = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_sh_out_    = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_sh_scalar_ = dev_->alloc(sizeof(float));

    buf_exp_xprep_ = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_exp_g_in_  = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_u_in_  = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_g_     = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_u_     = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_h_     = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_hprep_ = dev_->alloc(cfg_.n_ff * sizeof(float));
    buf_exp_d_in_  = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_exp_parts_ = dev_->alloc(cfg_.n_expert_used * cfg_.n_embd * sizeof(float));

    // Batched Top-K STQ expert scratch + GPU ExpertDesc table [n_layers * n_expert]
    buf_b_xprep_  = dev_->alloc(2u * cfg_.n_expert_used * cfg_.n_embd * sizeof(float));
    buf_b_yinner_ = dev_->alloc(2u * cfg_.n_expert_used * cfg_.n_ff * sizeof(float));
    buf_b_hprep_  = dev_->alloc(cfg_.n_expert_used * cfg_.n_ff * sizeof(float));
    buf_b_dinner_ = dev_->alloc(cfg_.n_expert_used * cfg_.n_embd * sizeof(float));
    buf_exp_descs_ = dev_->alloc(size_t(cfg_.n_layers) * cfg_.n_expert * sizeof(ExpertDesc));
    {
        auto* descs = static_cast<ExpertDesc*>(buf_exp_descs_.host_ptr());
        const uint32_t ne = cfg_.n_embd, nf = cfg_.n_ff;
        const uint64_t vec_bytes = 2ull * (2ull * (ne + nf) + nf + ne);
        for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
            for (uint32_t e = 0; e < cfg_.n_expert; ++e) {
                const auto& em = experts_[l][e];
                const uint32_t n_gu = 24u + 2u * (em.gu_type - 192u);
                const uint32_t n_dn = 24u + 2u * (em.d_type  - 192u);
                const uint64_t gu_bytes = (uint64_t(ne) * nf * n_gu) / 128ull;
                ExpertDesc d;
                d.gate_off = em.offset;
                d.up_off   = em.offset + gu_bytes;
                d.down_off = em.offset + 2ull * gu_bytes;
                d.vec_off  = em.offset + em.bytes - vec_bytes;
                d.n_gu     = n_gu;
                d.n_dn     = n_dn;
                descs[size_t(l) * cfg_.n_expert + e] = d;
            }
        }
    }

    buf_ple_emb_   = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_ple_key_   = dev_->alloc(hc_dim * sizeof(float));
    buf_ple_val_   = dev_->alloc(cfg_.n_embd * sizeof(float));
    buf_ple_gate_  = dev_->alloc(cfg_.hc * sizeof(float));

    buf_logits_    = dev_->alloc(cfg_.vocab_size * sizeof(float));

    // 12. Allocate batched NAX prefill scratch (T <= kMaxPrefillChunk = 64)
    const uint32_t Tmax = kMaxPrefillChunk;
    pbuf_R_      = dev_->alloc(size_t(Tmax) * hc_dim * sizeof(float));
    pbuf_xn_     = dev_->alloc(size_t(Tmax) * hc_dim * sizeof(float));
    pbuf_lo_     = dev_->alloc(size_t(Tmax) * cfg_.hc_lr * sizeof(float));
    pbuf_up_     = dev_->alloc(size_t(Tmax) * hc_dim * sizeof(float));
    pbuf_mixed_  = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
    pbuf_act_f16_ = dev_->alloc(size_t(Tmax) * std::max<uint32_t>(cfg_.n_embd, cfg_.n_head * cfg_.head_dim) * sizeof(uint16_t));
    pbuf_bo_     = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
    pbuf_inj_    = dev_->alloc(size_t(Tmax) * cfg_.hc * sizeof(float));
    pbuf_inj2_   = dev_->alloc(size_t(Tmax) * cfg_.hc * sizeof(float));
    pbuf_act_i8_ = dev_->alloc(size_t(Tmax) * std::max<uint32_t>(cfg_.n_embd, cfg_.n_head * cfg_.head_dim));
    pbuf_act_sc_ = dev_->alloc(size_t(Tmax) * sizeof(float));

    pbuf_qkv_    = dev_->alloc(size_t(Tmax) * C * sizeof(float));
    pbuf_h_      = dev_->alloc(size_t(Tmax) * C * sizeof(float));
    pbuf_alpha_  = dev_->alloc(size_t(Tmax) * cfg_.ssm_v_heads * sizeof(float));
    pbuf_beta_   = dev_->alloc(size_t(Tmax) * cfg_.ssm_v_heads * sizeof(float));
    pbuf_decay_  = dev_->alloc(size_t(Tmax) * cfg_.ssm_v_heads * sizeof(float));
    pbuf_z_      = dev_->alloc(size_t(Tmax) * cfg_.ssm_v_heads * cfg_.ssm_state_size * sizeof(float));
    pbuf_y_      = dev_->alloc(size_t(Tmax) * cfg_.ssm_v_heads * cfg_.ssm_state_size * sizeof(float));

    pbuf_qfull_  = dev_->alloc(size_t(Tmax) * cfg_.n_head * 2u * cfg_.head_dim * sizeof(float));
    pbuf_qcur_   = dev_->alloc(size_t(Tmax) * cfg_.n_head * cfg_.head_dim * sizeof(float));
    pbuf_qgate_  = dev_->alloc(size_t(Tmax) * cfg_.n_head * cfg_.head_dim * sizeof(float));
    pbuf_kcur_   = dev_->alloc(size_t(Tmax) * cfg_.n_head_kv * cfg_.head_dim * sizeof(float));
    pbuf_vcur_   = dev_->alloc(size_t(Tmax) * cfg_.n_head_kv * cfg_.head_dim * sizeof(float));
    pbuf_attn_   = dev_->alloc(size_t(Tmax) * cfg_.n_head * cfg_.head_dim * sizeof(float));
    pbuf_idx_raw_= dev_->alloc(size_t(Tmax) * cfg_.idx_dim * sizeof(float));
    pbuf_q_idx_  = dev_->alloc(size_t(Tmax) * cfg_.idx_n_head * cfg_.idx_dim * sizeof(float));
    pbuf_pos_    = dev_->alloc(size_t(Tmax) * sizeof(int32_t));
    pbuf_idx_scores_ = dev_->alloc(size_t(Tmax) * max_blocks * sizeof(float));
    pbuf_idx_ids_    = dev_->alloc(size_t(Tmax) * (cfg_.idx_top_k + cfg_.idx_block - 1u) * sizeof(int32_t));

    pbuf_router_logits_ = dev_->alloc(size_t(Tmax) * cfg_.n_expert * sizeof(float));
    pbuf_top_ids_       = dev_->alloc(size_t(Tmax) * cfg_.n_expert_used * sizeof(int32_t));
    pbuf_top_w_         = dev_->alloc(size_t(Tmax) * cfg_.n_expert_used * sizeof(float));
    pbuf_sh_gate_   = dev_->alloc(size_t(Tmax) * cfg_.n_ff * sizeof(float));
    pbuf_sh_up_     = dev_->alloc(size_t(Tmax) * cfg_.n_ff * sizeof(float));
    pbuf_sh_h_      = dev_->alloc(size_t(Tmax) * cfg_.n_ff * sizeof(float));
    pbuf_sh_out_    = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
    pbuf_sh_scalar_ = dev_->alloc(size_t(Tmax) * sizeof(float));

    const uint32_t max_slots = Tmax * cfg_.n_expert_used;
    pbuf_b_xprep_   = dev_->alloc(size_t(2u) * max_slots * cfg_.n_embd * sizeof(float));
    pbuf_b_yinner_  = dev_->alloc(size_t(2u) * max_slots * cfg_.n_ff * sizeof(float));
    pbuf_b_hprep_   = dev_->alloc(size_t(max_slots) * cfg_.n_ff * sizeof(float));
    pbuf_b_dinner_  = dev_->alloc(size_t(max_slots) * cfg_.n_embd * sizeof(float));
    pbuf_exp_parts_ = dev_->alloc(size_t(max_slots) * cfg_.n_embd * sizeof(float));
    pbuf_grp_expert_ = dev_->alloc(size_t(max_slots) * sizeof(uint32_t));
    pbuf_grp_count_  = dev_->alloc(size_t(max_slots) * sizeof(uint32_t));
    pbuf_grp_slots_  = dev_->alloc(size_t(max_slots) * 4u * sizeof(uint32_t));
    pbuf_n_groups_   = dev_->alloc(sizeof(uint32_t));

    pbuf_ple_emb_   = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
    pbuf_ple_key_   = dev_->alloc(size_t(Tmax) * hc_dim * sizeof(float));
    pbuf_ple_val_   = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
    pbuf_ple_gate_  = dev_->alloc(size_t(Tmax) * cfg_.hc * sizeof(float));

    // 13. Load optional DFlash2 5-layer speculative drafter (524 MiB) ONLY when SINTER_SPECULATIVE=1
    //     or SINTER_LOAD_DFLASH2=1 to keep Metal GPU memory well below the 24 GB UMA threshold!
    bool want_df2 = false;
    if (const char* env = std::getenv("SINTER_SPECULATIVE")) {
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0) {
            want_df2 = true;
            use_speculative_ = true;
        }
    }
    if (const char* env = std::getenv("SINTER_LOAD_DFLASH2")) {
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0) want_df2 = true;
    }
    if (want_df2) if (const auto* df2_meta = mf_.meta().get("dflash2")) {
        const auto r_df2 = mf_.range("dflash2");
        if (!r_df2.empty()) {
            if (const auto* v = df2_meta->get("layers"))        df2_layers_ = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("block"))         df2_block_  = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("mask_token_id")) df2_mask_id_= int32_t(v->i64());
            if (const auto* v = df2_meta->get("window"))        df2_window_ = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("heads"))         df2_n_head_ = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("kv_heads"))      df2_n_kv_   = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("head_dim"))      df2_head_dim_ = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("ff"))            df2_ff_     = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("conv_group"))    df2_conv_group_ = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("rank"))          df2_rank_   = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("top_k"))         df2_top_k_  = uint32_t(v->u64());
            if (const auto* v = df2_meta->get("rope_theta"))    df2_theta_  = float(v->num());
            if (const auto* v = df2_meta->get("eps"))           df2_eps_    = float(v->num());
            if (const auto* tl = df2_meta->get("target_layers"); tl && tl->items.size() == 5) {
                for (int i = 0; i < 5; ++i) df2_targets_[i] = uint32_t(tl->items[i].u64());
            }
            if (const auto* tmap = df2_meta->get("tensors"); tmap && tmap->is_object()) {
                for (const auto& [name, obj] : tmap->members) {
                    Df2Tensor t;
                    if (const auto* v = obj.get("offset")) t.offset = v->u64();
                    if (const auto* v = obj.get("bytes"))  t.bytes  = v->u64();
                    if (const auto* sh = obj.get("shape"); sh && sh->is_array()) {
                        if (sh->items.size() >= 1) t.rows = uint32_t(sh->items[0].u64());
                        if (sh->items.size() >= 2) t.cols = uint32_t(sh->items[1].u64());
                    }
                    df2_map_[name] = t;
                }
            }
            const int dfd = basalt::platform::open_unbuffered(basalt_path);
            if (dfd >= 0) {
                buf_df2_ = dev_->alloc(r_df2.bytes);
                std::string derr;
                if (pread_all(dfd, buf_df2_.host_ptr(), r_df2.bytes, r_df2.offset, derr)) {
                    df2_cap_ = df2_window_ + 64u;
                    for (uint32_t l = 0; l < df2_layers_; ++l) {
                        const size_t rbytes = size_t(df2_cap_) * df2_n_kv_ * df2_head_dim_ * sizeof(uint16_t);
                        df2_k_ring_.push_back(dev_->alloc(rbytes));
                        df2_v_ring_.push_back(dev_->alloc(rbytes));
                    }
                    df2_taps_   = dev_->alloc(size_t(Tmax) * 5u * cfg_.n_embd * sizeof(float));
                    df2_ctx_    = dev_->alloc(size_t(Tmax) * cfg_.n_embd * sizeof(float));
                    df2_x_      = dev_->alloc(size_t(df2_block_) * cfg_.n_embd * sizeof(float));
                    df2_xn_     = dev_->alloc(size_t(df2_block_) * cfg_.n_embd * sizeof(float));
                    df2_dyn_    = dev_->alloc(size_t(df2_block_) * 512u * sizeof(float));
                    df2_tmp_    = dev_->alloc(size_t(df2_block_) * cfg_.n_embd * sizeof(float));
                    df2_q_      = dev_->alloc(size_t(df2_block_) * df2_n_head_ * df2_head_dim_ * sizeof(float));
                    df2_k_      = dev_->alloc(size_t(Tmax) * df2_n_kv_ * df2_head_dim_ * sizeof(float));
                    df2_v_      = dev_->alloc(size_t(Tmax) * df2_n_kv_ * df2_head_dim_ * sizeof(float));
                    df2_attn_   = dev_->alloc(size_t(df2_block_) * df2_n_head_ * df2_head_dim_ * sizeof(float));
                    df2_gate_   = dev_->alloc(size_t(df2_block_) * df2_ff_ * sizeof(float));
                    df2_up_     = dev_->alloc(size_t(df2_block_) * df2_ff_ * sizeof(float));
                    df2_h_      = dev_->alloc(size_t(df2_block_) * df2_ff_ * sizeof(float));
                    df2_selh_   = dev_->alloc(size_t(df2_block_) * df2_rank_ * sizeof(float));
                    df2_logits_ = dev_->alloc(size_t(df2_block_) * cfg_.vocab_size * sizeof(float));
                    df2_loaded_ = true;
                    if (const char* env = std::getenv("SINTER_SPECULATIVE")) {
                        use_speculative_ = (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
                    }
                }
            }
        }
    }

    reset_state();
    loaded_ = true;
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Sinter] Loaded Qwen4-35B-A3B STQ-2.75bpw%s in %.2fs | Metal GPU alloc = %.2f GiB\n",
                df2_loaded_ ? " + DFlash2" : "",
                load_s, double(dev_->current_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

void Qwen4MetalEngine::reset_state() {
    for (auto& b : gdn_state_) std::memset(b.host_ptr(), 0, b.bytes());
    for (auto& b : gdn_conv_hist_) std::memset(b.host_ptr(), 0, b.bytes());
    std::memset(ple_hist_.host_ptr(), 0, ple_hist_.bytes());
}

void Qwen4MetalEngine::embed_token_q8_0(int32_t token, float* dst) {
    // Q8_0 row: n_embd/32 blocks x 34 bytes (2B f16 scale + 32B int8)
    const uint32_t nb = cfg_.n_embd / 32u;
    const uint64_t row_bytes = uint64_t(nb) * 34ull;
    const uint8_t* row = token_embd_q8_0_.data() + uint64_t(token) * row_bytes;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + b * 34u;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_bits_to_f32_bits(dh);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * 32u;
        for (uint32_t j = 0; j < 32u; ++j) out[j] = d * float(qs[j]);
    }
}

void Qwen4MetalEngine::run_i8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y) {
    const auto& e = i8_map_.at(name);
    GemvParams p{e.out_dim, e.in_dim, 1.0f};
    stream_->dispatch(p_gemv_i8_, {(e.out_dim + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_dense_i8_, e.codes_off, 0},
                       {&buf_dense_i8_, e.scales_off, 1},
                       {&x, 0, 2},
                       {&y, 0, 3}},
                      {{&p, sizeof(p), 4}});
}

void Qwen4MetalEngine::run_fp8_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y) {
    const auto& e = fp8_map_.at(name);
    GemvParams p{e.rows, e.cols, 1.0f};
    stream_->dispatch(p_gemv_fp8_, {(e.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_hc_fp8_, e.codes_off, 0},
                       {&buf_hc_fp8_, e.scales_off, 1},
                       {&x, 0, 2},
                       {&y, 0, 3}},
                      {{&p, sizeof(p), 4}});
}

void Qwen4MetalEngine::run_bf16_gemv(const std::string& name, const MetalBuffer& x, MetalBuffer& y) {
    const auto& e = dense_map_.at(name);
    const uint32_t rows = (e.ne1 == 0) ? 1u : e.ne1;
    const uint32_t cols = e.ne0;
    GemvParams p{rows, cols, 1.0f};
    stream_->dispatch(p_gemv_bf16_, {(rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_dense_, e.offset, 0}, {&x, 0, 1}, {&y, 0, 2}},
                      {{&p, sizeof(p), 3}});
}

void Qwen4MetalEngine::run_hc_read(const std::string& prefix, bool compute_inject, MetalBuffer& inj_out) {
    const auto& wn = dense_map_.at(prefix + "norm.weight");
    HcParams hp{cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};
    // 1. Per-stream RMSNorm -> buf_xn_
    stream_->dispatch(p_hc_norm_, {cfg_.hc, 1, 1}, {256, 1, 1},
                      {{&buf_R_, 0, 0}, {&buf_dense_, wn.offset, 1}, {&buf_xn_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
    // 2. Down projection (FP8) -> buf_lo_, and optional inject (BF16) -> inj_out
    run_fp8_gemv(prefix + "down.weight", buf_xn_, buf_lo_);
    if (compute_inject) {
        run_bf16_gemv(prefix + "inject.weight", buf_xn_, inj_out);
    }
    stream_->memory_barrier();
    // 3. lo = silu(lo / hc)
    stream_->dispatch(p_hc_silu_div_, {(cfg_.hc_lr + 63u) / 64u, 1, 1}, {64, 1, 1},
                      {{&buf_lo_, 0, 0}}, {{&hp, sizeof(hp), 1}});
    stream_->memory_barrier();
    // 4. Up projection (FP8) -> buf_up_
    run_fp8_gemv(prefix + "up.weight", buf_lo_, buf_up_);
    stream_->memory_barrier();
    // 5. mixed[d] = mean_c xn[c,d] * sigmoid(up[c,d])
    stream_->dispatch(p_hc_mix_gate_, {(cfg_.n_embd + 127u) / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_xn_, 0, 0}, {&buf_up_, 0, 1}, {&buf_mixed_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
}

void Qwen4MetalEngine::run_stq_expert(uint32_t layer, uint32_t expert_id, uint32_t slot) {
    const auto& em = experts_[layer][expert_id];
    const uint32_t ne = cfg_.n_embd;  // 2048
    const uint32_t nf = cfg_.n_ff;    // 512
    const uint32_t n_gu = 24u + 2u * (em.gu_type - 192u);
    const uint32_t n_dn = 24u + 2u * (em.d_type  - 192u);
    const uint64_t gu_bytes = (uint64_t(ne) * nf * n_gu) / 128ull;
    const uint64_t dn_bytes = (uint64_t(nf) * ne * n_dn) / 128ull;
    const uint64_t gate_off = em.offset;
    const uint64_t up_off   = gate_off + gu_bytes;
    const uint64_t down_off = up_off + gu_bytes;
    // Six FP16 scale/sign vectors at tail of blob (matches exl3_cpu.cpp:287-318):
    // [suh_g (ne), svh_g (nf), suh_u (ne), svh_u (nf), suh_d (nf), svh_d (ne)]
    const uint64_t vec_bytes = 2ull * (2ull * (ne + nf) + nf + ne);  // 2*(5120 + 2560) = 15360 B
    const uint64_t vec_off   = em.offset + em.bytes - vec_bytes;
    const uint64_t suh_g = vec_off;
    const uint64_t svh_g = vec_off + 2ull * ne;
    const uint64_t suh_u = vec_off + 2ull * (ne + nf);
    const uint64_t svh_u = vec_off + 2ull * (2ull * ne + nf);
    const uint64_t suh_d = vec_off + 4ull * (ne + nf);
    const uint64_t svh_d = vec_off + 4ull * (ne + nf) + 2ull * nf;
    (void)dn_bytes;

    // Gate: x_prep = H(suh_g * mixed) -> inner -> H(g_in) * svh_g
    StqHadParams hp_pre_ne{ne, 0u}, hp_post_nf{nf, 1u}, hp_pre_nf{nf, 0u}, hp_post_ne{ne, 1u};
    StqGemvParams gp_gu{ne, nf, n_gu, (n_gu - 24u) / 2u};
    StqGemvParams gp_dn{nf, ne, n_dn, (n_dn - 24u) / 2u};

    stream_->dispatch(p_stq_had_, {ne / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_mixed_, 0, 0}, {&buf_experts_, suh_g, 1}, {&buf_exp_xprep_, 0, 2}},
                      {{&hp_pre_ne, sizeof(hp_pre_ne), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_gemv_, {nf / 16u, 1, 1}, {128, 1, 1},
                      {{&buf_experts_, gate_off, 0}, {&buf_exp_xprep_, 0, 1}, {&buf_exp_g_in_, 0, 2}},
                      {{&gp_gu, sizeof(gp_gu), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_had_, {nf / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_exp_g_in_, 0, 0}, {&buf_experts_, svh_g, 1}, {&buf_exp_g_, 0, 2}},
                      {{&hp_post_nf, sizeof(hp_post_nf), 3}});

    // Up: x_prep = H(suh_u * mixed) -> inner -> H(u_in) * svh_u
    stream_->dispatch(p_stq_had_, {ne / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_mixed_, 0, 0}, {&buf_experts_, suh_u, 1}, {&buf_exp_xprep_, 0, 2}},
                      {{&hp_pre_ne, sizeof(hp_pre_ne), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_gemv_, {nf / 16u, 1, 1}, {128, 1, 1},
                      {{&buf_experts_, up_off, 0}, {&buf_exp_xprep_, 0, 1}, {&buf_exp_u_in_, 0, 2}},
                      {{&gp_gu, sizeof(gp_gu), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_had_, {nf / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_exp_u_in_, 0, 0}, {&buf_experts_, svh_u, 1}, {&buf_exp_u_, 0, 2}},
                      {{&hp_post_nf, sizeof(hp_post_nf), 3}});
    stream_->memory_barrier();

    // SwiGLU: h = silu(g) * u
    SwigluParams sp{nf};
    stream_->dispatch(p_swiglu_, {(nf / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_exp_g_, 0, 0}, {&buf_exp_u_, 0, 1}, {&buf_exp_h_, 0, 2}},
                      {{&sp, sizeof(sp), 3}});
    stream_->memory_barrier();

    // Down: h_prep = H(suh_d * h) -> inner -> H(d_in) * svh_d -> buf_exp_parts_[slot]
    stream_->dispatch(p_stq_had_, {nf / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_exp_h_, 0, 0}, {&buf_experts_, suh_d, 1}, {&buf_exp_hprep_, 0, 2}},
                      {{&hp_pre_nf, sizeof(hp_pre_nf), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_gemv_, {ne / 16u, 1, 1}, {128, 1, 1},
                      {{&buf_experts_, down_off, 0}, {&buf_exp_hprep_, 0, 1}, {&buf_exp_d_in_, 0, 2}},
                      {{&gp_dn, sizeof(gp_dn), 3}});
    stream_->memory_barrier();
    stream_->dispatch(p_stq_had_, {ne / 128u, 1, 1}, {128, 1, 1},
                      {{&buf_exp_d_in_, 0, 0}, {&buf_experts_, svh_d, 1},
                       {&buf_exp_parts_, size_t(slot) * ne * sizeof(float), 2}},
                      {{&hp_post_ne, sizeof(hp_post_ne), 3}});
    stream_->memory_barrier();
}

void Qwen4MetalEngine::decode_ple_row(const uint8_t* src, float* dst, uint32_t dim) const noexcept {
    if (ple_format_ == 2u) {
        // Lossless BF16: 2 bytes/elem
        for (uint32_t i = 0; i < dim; ++i) {
            uint16_t b;
            std::memcpy(&b, src + size_t(i) * 2u, 2u);
            uint32_t f = uint32_t(b) << 16;
            std::memcpy(&dst[i], &f, 4u);
        }
    } else if (ple_format_ == 1u) {
        // Q8_0: 34 bytes per 32 values
        const uint32_t nb = dim / 32u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + size_t(b) * 34u;
            uint16_t dh;
            std::memcpy(&dh, blk, 2u);
            const float d = fp16_bits_to_f32_bits(dh);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
            for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = float(qs[j]) * d;
        }
    } else {
        dequant_iq4_nl_row(src, dst, dim);
    }
}

void Qwen4MetalEngine::snapshot_recurrent_state() {
    size_t gs_tot = 0, gc_tot = 0, qt_tot = 0, qd_tot = 0;
    for (const auto& b : gdn_state_) gs_tot += b.bytes();
    for (const auto& b : gdn_conv_hist_) gc_tot += b.bytes();
    for (const auto& b : qsa_idx_tail_) qt_tot += b.bytes();
    for (const auto& b : qsa_idx_dead_) qd_tot += b.bytes();
    snap_gdn_state_.resize(gs_tot);
    snap_gdn_conv_.resize(gc_tot);
    snap_ple_hist_.resize(ple_hist_.bytes());
    snap_qsa_tail_.resize(qt_tot);
    snap_qsa_dead_.resize(qd_tot);
    size_t off = 0;
    for (const auto& b : gdn_state_) { std::memcpy(snap_gdn_state_.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    off = 0;
    for (const auto& b : gdn_conv_hist_) { std::memcpy(snap_gdn_conv_.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    std::memcpy(snap_ple_hist_.data(), ple_hist_.host_ptr(), ple_hist_.bytes());
    off = 0;
    for (const auto& b : qsa_idx_tail_) { std::memcpy(snap_qsa_tail_.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    off = 0;
    for (const auto& b : qsa_idx_dead_) { std::memcpy(snap_qsa_dead_.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
}

void Qwen4MetalEngine::restore_recurrent_state() {
    size_t off = 0;
    for (auto& b : gdn_state_) { std::memcpy(b.host_ptr(), snap_gdn_state_.data() + off, b.bytes()); off += b.bytes(); }
    off = 0;
    for (auto& b : gdn_conv_hist_) { std::memcpy(b.host_ptr(), snap_gdn_conv_.data() + off, b.bytes()); off += b.bytes(); }
    std::memcpy(ple_hist_.host_ptr(), snap_ple_hist_.data(), ple_hist_.bytes());
    off = 0;
    for (auto& b : qsa_idx_tail_) { std::memcpy(b.host_ptr(), snap_qsa_tail_.data() + off, b.bytes()); off += b.bytes(); }
    off = 0;
    for (auto& b : qsa_idx_dead_) { std::memcpy(b.host_ptr(), snap_qsa_dead_.data() + off, b.bytes()); off += b.bytes(); }
}

void Qwen4MetalEngine::clear_prefix_cache() {
    cached_tokens_.clear();
    prefix_checkpoints_.clear();
}

void Qwen4MetalEngine::save_prefix_checkpoint(uint32_t n_tokens) {
    // Keep at most 12 checkpoints (~300 MiB host RAM max) by dropping intermediate ones if needed
    if (prefix_checkpoints_.size() >= 12u) {
        prefix_checkpoints_.erase(prefix_checkpoints_.begin() + 1);
    }
    PrefixCheckpoint cp;
    cp.n_tokens = n_tokens;
    size_t gs = 0, gc = 0, qt = 0, qd = 0;
    for (const auto& b : gdn_state_) gs += b.bytes();
    for (const auto& b : gdn_conv_hist_) gc += b.bytes();
    for (const auto& b : qsa_idx_tail_) qt += b.bytes();
    for (const auto& b : qsa_idx_dead_) qd += b.bytes();
    cp.gdn_state.resize(gs);
    cp.gdn_conv.resize(gc);
    cp.qsa_tail.resize(qt);
    cp.qsa_dead.resize(qd);
    cp.ple_hist.resize(ple_hist_.bytes());
    size_t off = 0;
    for (const auto& b : gdn_state_) { std::memcpy(cp.gdn_state.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    off = 0;
    for (const auto& b : gdn_conv_hist_) { std::memcpy(cp.gdn_conv.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    off = 0;
    for (const auto& b : qsa_idx_tail_) { std::memcpy(cp.qsa_tail.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    off = 0;
    for (const auto& b : qsa_idx_dead_) { std::memcpy(cp.qsa_dead.data() + off, b.host_ptr(), b.bytes()); off += b.bytes(); }
    std::memcpy(cp.ple_hist.data(), ple_hist_.host_ptr(), ple_hist_.bytes());
    prefix_checkpoints_.push_back(std::move(cp));
}

// SplitMix64-style FNV-1a over the model id: names the disk cache files, so one build's files
// never satisfy another's restore.
static uint64_t mid_hash_64(std::string_view id) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (const char c : id) {
        h ^= static_cast<uint8_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

void Qwen4MetalEngine::save_prefix_to_disk(const std::vector<int32_t>& tokens, uint32_t n_tokens) {
    if (prefix_cache_dir_.empty() || model_id_.empty()) return;
    const uint64_t hash = mid_hash_64(model_id_);
    ::basalt::metal::save_prefix_to_disk(prefix_cache_dir_, hash, tokens, n_tokens, cfg_, gdn_state_.size(),
                                         qsa_k_fp4_.size(), ple_hist_, gdn_state_, gdn_conv_hist_, qsa_idx_tail_,
                                         qsa_idx_dead_, qsa_idx_pooled_, qsa_k_fp4_, qsa_v_fp4_, 0);
}

uint32_t Qwen4MetalEngine::try_restore_prefix_from_disk(const std::vector<int32_t>& tokens) {
    if (prefix_cache_dir_.empty() || model_id_.empty()) return 0;
    const uint64_t hash = mid_hash_64(model_id_);
    uint32_t n_tokens = 0;
    const uint32_t got = ::basalt::metal::restore_prefix_from_disk(
        prefix_cache_dir_, hash, tokens, cfg_, gdn_state_.size(), qsa_k_fp4_.size(), ple_hist_, gdn_state_,
        gdn_conv_hist_, qsa_idx_tail_, qsa_idx_dead_, qsa_idx_pooled_, qsa_k_fp4_, qsa_v_fp4_, n_tokens);
    if (got == 0) return 0;
    reset_state();
    cached_tokens_.assign(tokens.begin(), tokens.begin() + got);
    save_prefix_checkpoint(got);
    return got;
}

void Qwen4MetalEngine::restore_prefix_checkpoint(const PrefixCheckpoint& cp) {
    size_t off = 0;
    for (auto& b : gdn_state_) { std::memcpy(b.host_ptr(), cp.gdn_state.data() + off, b.bytes()); off += b.bytes(); }
    off = 0;
    for (auto& b : gdn_conv_hist_) { std::memcpy(b.host_ptr(), cp.gdn_conv.data() + off, b.bytes()); off += b.bytes(); }
    off = 0;
    for (auto& b : qsa_idx_tail_) { std::memcpy(b.host_ptr(), cp.qsa_tail.data() + off, b.bytes()); off += b.bytes(); }
    off = 0;
    for (auto& b : qsa_idx_dead_) { std::memcpy(b.host_ptr(), cp.qsa_dead.data() + off, b.bytes()); off += b.bytes(); }
    std::memcpy(ple_hist_.host_ptr(), cp.ple_hist.data(), ple_hist_.bytes());
}
}  // namespace basalt::metal
