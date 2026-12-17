// src/gpu/metal/qwen4_metal_engine.cpp
// End-to-end Apple Silicon Metal 4 inference engine for Qwen4-35B-A3B (.basalt STQ-PAIR1 pack).
#include "qwen4_metal_engine.hpp"
#include "basalt/program/qwen_forms.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
namespace basalt::metal {
namespace {

// Half-precision (IEEE 754 binary16) to float32
inline float fp16_to_f32(uint16_t h) noexcept {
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
    std::memcpy(&f, &bits, 4);
    return f;
}

// IQ4_NL codebook (matches ggml-common.h kvalues_iq4nl, no -8 shift)
constexpr int8_t kIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Dequantize one IQ4_NL row of `hd` elements (hd=128 -> 4 blocks x 18 bytes = 72 bytes)
inline void dequant_iq4_nl_row(const uint8_t* raw, float* out, uint32_t hd) noexcept {
    const uint32_t nb = hd / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 18u;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        float* dst = out + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t byte = qs[j];
            dst[j]      = d * float(kIq4Nl[byte & 0xFu]);
            dst[j + 16] = d * float(kIq4Nl[byte >> 4]);
        }
    }
}

// (compute_ple_rows is defined in namespace basalt::metal below to share with unit tests)

bool pread_all(int fd, void* dst, uint64_t n, uint64_t off, std::string& err) {
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(n - done, 64ull << 20));
        const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(off + done));
        if (r <= 0) {
            err = "pread failed at offset " + std::to_string(off + done);
            return false;
        }
        done += static_cast<uint64_t>(r);
    }
    return true;
}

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

}  // namespace

void compute_ple_rows(int32_t token, int32_t prev0, int32_t prev1,
                      const Qwen4MetalConfig& cfg, uint32_t out_rows[16]) noexcept {
    // prev0 = oldest (t-2), prev1 = newest (t-1); matches src/models/qwen4exp/kernels/ngram.cpp:83-109.
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    const int32_t preds[2] = {prev1, prev0};  // s=1 -> prev1 (newest), s=2 -> prev0 (oldest)
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? -1 : preds[s - 1];
        cut = cut || t < 0 || t == cfg.ple_eos_token_id;
        ctx[s] = cut ? cfg.ple_eos_token_id : t;
    }
    const uint64_t mixed2 = (uint64_t(ctx[0]) * cfg.ple_mult[0]) ^ (uint64_t(ctx[1]) * cfg.ple_mult[1]);
    const uint64_t mixed3 = mixed2 ^ (uint64_t(ctx[2]) * cfg.ple_mult[2]);
    for (int h = 0; h < 8; ++h) {
        out_rows[h]     = uint32_t(cfg.ple_offset[h]     + (mixed2 % cfg.ple_vocab[h]));
        out_rows[h + 8] = uint32_t(cfg.ple_offset[h + 8] + (mixed3 % cfg.ple_vocab[h + 8]));
    }
}

// SplitMix64 PRNG for reproducible/fast sampling
static uint64_t next_u64(uint64_t& state) noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

int32_t sample_logits(const float* logits, uint32_t vocab_size, const SamplingParams& sp, uint64_t& rng_state) {
    if (vocab_size == 0) return 0;
    if (sp.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = int32_t(i); }
        }
        return best;
    }
    const uint32_t k_cap = (sp.top_k > 0 && uint32_t(sp.top_k) < vocab_size)
                               ? uint32_t(sp.top_k)
                               : std::min<uint32_t>(vocab_size, 256u);
    struct Cand { float v; int32_t id; };
    std::vector<Cand> cands(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) cands[i] = {logits[i], int32_t(i)};
    std::partial_sort(cands.begin(), cands.begin() + k_cap, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.v > b.v; });
    cands.resize(k_cap);

    const float inv_t = 1.0f / sp.temperature;
    const float max_v = cands[0].v;
    double sum = 0.0;
    std::vector<double> probs(k_cap);
    for (uint32_t i = 0; i < k_cap; ++i) {
        probs[i] = std::exp(double((cands[i].v - max_v) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (uint32_t i = 0; i < k_cap; ++i) probs[i] *= inv_sum;

    uint32_t keep = k_cap;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
        const double thresh = double(sp.min_p) * probs[0];
        uint32_t n = 1;
        while (n < keep && probs[n] >= thresh) ++n;
        keep = n;
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        uint32_t n = 0;
        while (n < keep) {
            cum += probs[n++];
            if (cum >= double(sp.top_p)) break;
        }
        keep = std::max<uint32_t>(1u, n);
    }

    double renorm = 0.0;
    for (uint32_t i = 0; i < keep; ++i) renorm += probs[i];
    const double u = (double(next_u64(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * renorm;
    double acc = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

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
    {
        auto hash_file_identity = [](const std::string& p) -> std::string {
            struct stat st{};
            if (::stat(p.c_str(), &st) != 0) return p + "|missing";
            uint64_t h = 14695981039346656037ull;
            auto mix = [&](const void* data, size_t n) {
                const auto* b = static_cast<const uint8_t*>(data);
                for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
            };
            const uint64_t meta[6] = {
                uint64_t(st.st_size),
                uint64_t(st.st_mtimespec.tv_sec), uint64_t(st.st_mtimespec.tv_nsec),
                uint64_t(st.st_ctimespec.tv_sec), uint64_t(st.st_ctimespec.tv_nsec),
                uint64_t(st.st_ino)
            };
            mix(meta, sizeof(meta));
            const int fd = ::open(p.c_str(), O_RDONLY);
            if (fd >= 0) {
                std::vector<uint8_t> buf(65536);
                const ssize_t r1 = ::pread(fd, buf.data(), buf.size(), 0);
                if (r1 > 0) mix(buf.data(), size_t(r1));
                if (st.st_size > 65536) {
                    const ssize_t r2 = ::pread(fd, buf.data(), buf.size(), st.st_size - 65536);
                    if (r2 > 0) mix(buf.data(), size_t(r2));
                }
                ::close(fd);
            }
            char hex[32];
            std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
            return std::string(hex);
        };
        const std::string ple_id = ple_override_path_.empty()
            ? "pack_ple"
            : (hash_file_identity(ple_override_path_) + ":" + ple_override_dtype_);
        model_id_ = hash_file_identity(basalt_path) + "|" + hash_file_identity(metallib_path) + "|" + ple_id + "|f16nax_v2";
    }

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
    const int fd = ::open(basalt_path.c_str(), O_RDONLY);
    if (fd < 0) { err = "failed to open " + basalt_path; return false; }
    ::fcntl(fd, F_NOCACHE, 1);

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
        ::close(fd);
        return false;
    }

    // Load token_embd.weight (Q8_0, 515 MiB) into host vector for instant CPU lookup
    const auto gguf_sec = mf_.range("gguf");
    const auto* ts = mf_.meta().get("tensors");
    if (!ts) { ::close(fd); err = "meta missing tensors"; return false; }
    if (const auto* te = ts->get("token_embd.weight")) {
        const uint64_t off = te->get("offset")->u64();
        const uint64_t sz  = te->get("bytes")->u64();
        token_embd_q8_0_.resize(sz);
        if (!pread_all(fd, token_embd_q8_0_.data(), sz, gguf_sec.offset + off, err)) {
            ::close(fd);
            return false;
        }
    }
    ::close(fd);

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
        struct stat pst{};
        if (::stat(ple_override_path_.c_str(), &pst) != 0 || pst.st_size <= 0) {
            err = "ple override file not found: " + ple_override_path_;
            return false;
        }
        const uint64_t n_rows = uint64_t(pst.st_size) / ple_row_bytes_;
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
        std::fprintf(stderr, "[Sinter] Using external %s PLE table (%llu rows, %u B/row, 0 RAM): %s\n",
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
            const int dfd = ::open(basalt_path.c_str(), O_RDONLY);
            if (dfd >= 0) {
                ::fcntl(dfd, F_NOCACHE, 1);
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
        const float d = fp16_to_f32(dh);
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
            const float d = fp16_to_f32(dh);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2u);
            for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = float(qs[j]) * d;
        }
    } else {
        dequant_iq4_nl_row(src, dst, dim);
    }
}

int32_t Qwen4MetalEngine::step(int32_t token, int32_t prev0, int32_t prev1, uint32_t pos, bool compute_logits) {
    // 1. Issue async direct-SSD PLE read for this token (overlaps embedding + Layer 0!)
    uint32_t ple_rows[16];
    uint8_t ple_raw[16 * 256];
    compute_ple_rows(token, prev0, prev1, cfg_, ple_rows);
    auto ple_ticket = ple_reader_.issue(ple_rows, 16, ple_raw);
    // 2. Token embedding lookup (Q8_0) -> broadcast across 4 HC streams in buf_R_
    float emb[2048];
    embed_token_q8_0(token, emb);
    auto* R = static_cast<float*>(buf_R_.host_ptr());
    for (uint32_t c = 0; c < cfg_.hc; ++c) {
        std::memcpy(R + size_t(c) * cfg_.n_embd, emb, cfg_.n_embd * sizeof(float));
    }
    *static_cast<int32_t*>(buf_pos_.host_ptr()) = int32_t(pos);

    const uint32_t C = (2u * cfg_.ssm_k_heads + cfg_.ssm_v_heads) * cfg_.ssm_state_size;
    const uint32_t hc_dim = cfg_.hc * cfg_.n_embd;
    HcParams hp{cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};
    // Start command buffer 1 (Layer 0) while SSD PLE read is in-flight!
    stream_->begin();
    uint32_t gdn_idx = 0, qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const bool is_qsa = (l % cfg_.qsa_interval) == (cfg_.qsa_interval - 1u);

        // Before Layer 1: flush Layer 0, collect SSD PLE rows -> buf_ple_emb_, then keep layers 1..39 + head in ONE encoder!
        if (l == 1) {
            stream_->commit_and_wait();
            std::string perr;
            ple_reader_.collect(ple_ticket, perr);
            auto* pe = static_cast<float*>(buf_ple_emb_.host_ptr());
            for (uint32_t h = 0; h < 16u; ++h) {
                decode_ple_row(ple_raw + size_t(h) * ple_row_bytes_, pe + h * cfg_.ple_dim, cfg_.ple_dim);
            }
            stream_->begin();
            run_bf16_gemv("blk.1.ple_key.weight", buf_ple_emb_, buf_ple_key_);
            run_bf16_gemv("blk.1.ple_value.weight", buf_ple_emb_, buf_ple_val_);
            stream_->memory_barrier();
            stream_->dispatch(p_ple_gate_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&buf_ple_key_, 0, 0},
                               {&buf_R_, 0, 1},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_key.weight").offset, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_query.weight").offset, 3},
                               {&buf_ple_gate_, 0, 4}},
                              {{&hp, sizeof(hp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_ple_norm_conv_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&buf_R_, 0, 0},
                               {&buf_ple_val_, 0, 1},
                               {&buf_ple_gate_, 0, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_conv.weight").offset, 3},
                               {&buf_dense_, dense_map_.at("blk.1.ple_conv1d.weight").offset, 4},
                               {&ple_hist_, 0, 5}},
                              {{&hp, sizeof(hp), 6}});
            stream_->memory_barrier();
        }
        // ---- Half 1: Attention / GDN mixer ----
        run_hc_read(pfx + "hc_attn_", /*compute_inject=*/true, buf_inj_);

        if (!is_qsa) {
            // GDN layer
            run_i8_gemv(pfx + "attn_qkv.weight", buf_mixed_, buf_qkv_);
            run_i8_gemv(pfx + "attn_gate.weight", buf_mixed_, buf_z_);
            run_bf16_gemv(pfx + "ssm_alpha.weight", buf_mixed_, buf_alpha_);
            run_bf16_gemv(pfx + "ssm_beta.weight", buf_mixed_, buf_beta_);
            stream_->memory_barrier();

            uint32_t commit = 1u;
            stream_->dispatch(p_gdn_conv_, {(C + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&buf_qkv_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_conv1d.weight").offset, 1},
                               {&gdn_conv_hist_[gdn_idx], 0, 2},
                               {&buf_h_, 0, 3}},
                              {{&C, sizeof(C), 4}, {&commit, sizeof(commit), 5}});
            stream_->dispatch(p_gdn_ab_, {1, 1, 1}, {32, 1, 1},
                              {{&buf_alpha_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_dt.bias").offset, 1},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_a").offset, 2},
                               {&buf_decay_, 0, 3},
                               {&buf_beta_, 0, 4}},
                              {{&cfg_.ssm_v_heads, sizeof(cfg_.ssm_v_heads), 5}});
            stream_->memory_barrier();

            GdnDecodeParams gp{cfg_.ssm_k_heads, cfg_.ssm_v_heads, cfg_.ssm_state_size, C, cfg_.rms_eps, 0};
            stream_->dispatch(p_gdn_rec_, {cfg_.ssm_v_heads, 1, 1}, {128, 1, 1},
                              {{&gdn_state_[gdn_idx], 0, 0},
                               {&buf_h_, 0, 1},
                               {&buf_decay_, 0, 2},
                               {&buf_beta_, 0, 3},
                               {&buf_z_, 0, 4},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_norm.weight").offset, 5},
                               {&buf_y_, 0, 6}},
                              {{&gp, sizeof(gp), 7}});
            stream_->memory_barrier();
            run_i8_gemv(pfx + "ssm_out.weight", buf_y_, buf_bo_);
            ++gdn_idx;
        } else {
            // QSA layer (NVFP4 4-bit KV cache + Query-Sparse Indexer top-2051 selection)
            run_bf16_gemv(pfx + "indexer.k_proj.weight", buf_mixed_, buf_idx_raw_);
            run_bf16_gemv(pfx + "indexer.q_proj.weight", buf_mixed_, buf_q_idx_);
            run_i8_gemv(pfx + "attn_q.weight", buf_mixed_, buf_qfull_);
            run_i8_gemv(pfx + "attn_k.weight", buf_mixed_, buf_kcur_);
            run_i8_gemv(pfx + "attn_v.weight", buf_mixed_, buf_vcur_);
            stream_->memory_barrier();

            // Indexer key append (pools every 4 cells, RMSNorm + gamma + RoPE at block start)
            QsaIdxAppendParams iap{pos, cfg_.rms_eps};
            stream_->dispatch(p_qsa_idx_append_, {1, 1, 1}, {128, 1, 1},
                              {{&buf_idx_raw_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.k_norm.weight").offset, 1},
                               {&buf_cos_tab_, 0, 2},
                               {&buf_sin_tab_, 0, 3},
                               {&qsa_idx_tail_[qsa_idx], 0, 4},
                               {&qsa_idx_dead_[qsa_idx], 0, 5},
                               {&qsa_idx_pooled_[qsa_idx], 0, 6}},
                              {{&iap, sizeof(iap), 7}});

            SplitParams sp{cfg_.n_head, cfg_.head_dim};
            stream_->dispatch(p_qsa_split_, {(cfg_.n_head * cfg_.head_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&buf_qfull_, 0, 0}, {&buf_qcur_, 0, 1}, {&buf_qgate_, 0, 2}},
                              {{&sp, sizeof(sp), 3}});
            stream_->memory_barrier();

            // RMSNorm Q, K, and indexer Q
            RmsNormParams rq{cfg_.n_head, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams rk{cfg_.n_head_kv, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams riq{cfg_.idx_n_head, cfg_.idx_dim, cfg_.rms_eps};
            stream_->dispatch(p_rmsnorm_, {(cfg_.n_head + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_qcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_q_norm.weight").offset, 1},
                               {&buf_qcur_, 0, 2}},
                              {{&rq, sizeof(rq), 3}});
            stream_->dispatch(p_rmsnorm_, {(cfg_.n_head_kv + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_kcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_k_norm.weight").offset, 1},
                               {&buf_kcur_, 0, 2}},
                              {{&rk, sizeof(rk), 3}});
            stream_->dispatch(p_rmsnorm_, {(cfg_.idx_n_head + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&buf_q_idx_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.q_norm.weight").offset, 1},
                               {&buf_q_idx_, 0, 2}},
                              {{&riq, sizeof(riq), 3}});
            stream_->memory_barrier();

            // Partial NeoX RoPE (table-driven FP64) on Q, K, and indexer Q
            RopeParams rpq{1, cfg_.n_head, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpk{1, cfg_.n_head_kv, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpiq{1, cfg_.idx_n_head, cfg_.idx_dim, cfg_.rope_dim, cfg_.rope_theta};
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_qcur_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpq, sizeof(rpq), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head_kv, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_kcur_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpk, sizeof(rpk), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.idx_n_head, 1}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&buf_q_idx_, 0, 0}, {&buf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpiq, sizeof(rpiq), 4}});
            stream_->memory_barrier();

            // Append K, V to NVFP4 4-bit KV cache
            stream_->dispatch(p_kv_append_fp4_, {cfg_.n_head_kv, 1, 1}, {256, 1, 1},
                              {{&buf_kcur_, 0, 0}, {&buf_vcur_, 0, 1},
                               {&qsa_k_fp4_[qsa_idx], 0, 2}, {&qsa_v_fp4_[qsa_idx], 0, 3}},
                              {{&pos, sizeof(pos), 4}, {&cfg_.n_head_kv, sizeof(cfg_.n_head_kv), 5}});
            stream_->memory_barrier();

            // Query-Sparse selection: width = min(n_kv, idx_top_k + idx_block - 1) = min(pos+1, 2051).
            // Below 2051 tokens, identity attends [0..n_kv-1]; beyond 2051 tokens, indexer selects top-2051 cells!
            const uint32_t n_kv  = pos + 1u;
            const uint32_t cap   = cfg_.idx_top_k + cfg_.idx_block - 1u;
            const uint32_t width = (n_kv < cap) ? n_kv : cap;
            if (n_kv <= cap) {
                QsaDecodeParams qp{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, n_kv,
                                   1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_attn_fp4_, {cfg_.n_head, 1, 1}, {256, 1, 1},
                                  {{&buf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&buf_qgate_, 0, 3}, {&buf_attn_, 0, 4}},
                                  {{&qp, sizeof(qp), 5}});
            } else {
                const uint32_t n_bid = n_kv / cfg_.idx_block;
                QsaIdxScoreParams isp{n_kv, n_bid, width};
                stream_->dispatch(p_qsa_block_scores_, {(n_bid + 1u + 3u) / 4u, 1, 1}, {128, 1, 1},
                                  {{&qsa_idx_pooled_[qsa_idx], 0, 0},
                                   {&qsa_idx_dead_[qsa_idx], 0, 1},
                                   {&buf_q_idx_, 0, 2},
                                   {&buf_idx_scores_, 0, 3}},
                                  {{&isp, sizeof(isp), 4}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_block_topk_, {1, 1, 1}, {256, 1, 1},
                                  {{&buf_idx_scores_, 0, 0}, {&buf_idx_ids_, 0, 1}},
                                  {{&isp, sizeof(isp), 2}});
                stream_->memory_barrier();
                QsaDecodeParams qp{cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, width,
                                   1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_attn_fp4_sel_, {cfg_.n_head, 1, 1}, {256, 1, 1},
                                  {{&buf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&buf_idx_ids_, 0, 3}, {&buf_qgate_, 0, 4}, {&buf_attn_, 0, 5}},
                                  {{&qp, sizeof(qp), 6}});
            }
            stream_->memory_barrier();
            run_i8_gemv(pfx + "attn_output.weight", buf_attn_, buf_bo_);
            ++qsa_idx;
        }
        stream_->memory_barrier();

        // Residual write after mixer
        stream_->dispatch(p_hc_write_, {(hc_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_R_, 0, 0}, {&buf_bo_, 0, 1}, {&buf_inj_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();

        // ---- Half 2: MoE (HC read -> Router -> Shared Expert + Top-8 STQ-PAIR1 Routed Experts) ----
        run_hc_read(pfx + "hc_ffn_", /*compute_inject=*/true, buf_inj2_);

        // Router logits (BF16) -> Top-8 selection
        run_bf16_gemv(pfx + "ffn_gate_inp.weight", buf_mixed_, buf_router_logits_);
        // Shared expert (i8 gate/up/down + bf16 scalar gate)
        run_i8_gemv(pfx + "ffn_gate_shexp.weight", buf_mixed_, buf_sh_gate_);
        run_i8_gemv(pfx + "ffn_up_shexp.weight", buf_mixed_, buf_sh_up_);
        run_bf16_gemv(pfx + "ffn_gate_inp_shexp.weight", buf_mixed_, buf_sh_scalar_);
        stream_->memory_barrier();

        RouterParams rp{cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_moe_router_, {1, 1, 1}, {256, 1, 1},
                          {{&buf_router_logits_, 0, 0}, {&buf_top_ids_, 0, 1}, {&buf_top_w_, 0, 2}},
                          {{&rp, sizeof(rp), 3}});
        SwigluParams sp{cfg_.n_ff};
        stream_->dispatch(p_swiglu_, {(cfg_.n_ff / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_sh_gate_, 0, 0}, {&buf_sh_up_, 0, 1}, {&buf_sh_h_, 0, 2}},
                          {{&sp, sizeof(sp), 3}});
        stream_->memory_barrier();
        run_i8_gemv(pfx + "ffn_down_shexp.weight", buf_sh_h_, buf_sh_out_);

        // GPU-indexed Batched Top-8 STQ-PAIR1 experts in 5 parallel dispatches (zero CPU-GPU sync!)
        BatchedStqParams bsp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_stq_b_gu_prep_, {cfg_.n_embd / 128u, cfg_.n_expert_used, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_mixed_, 0, 3}, {&buf_b_xprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_gu_gemv_, {cfg_.n_ff / 16u, cfg_.n_expert_used, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_xprep_, 0, 3}, {&buf_b_yinner_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_swiglu_, {cfg_.n_ff / 128u, cfg_.n_expert_used, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_yinner_, 0, 3}, {&buf_b_hprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_dn_gemv_, {cfg_.n_embd / 16u, cfg_.n_expert_used, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_b_hprep_, 0, 3}, {&buf_b_dinner_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        FusedMoeHcParams fmp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, cfg_.hc};
        stream_->dispatch(p_stq_fused_epilogue_, {cfg_.n_embd / 128u, 1, 1}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&buf_top_ids_, 0, 2},
                           {&buf_top_w_, 0, 3}, {&buf_b_dinner_, 0, 4}, {&buf_sh_out_, 0, 5},
                           {&buf_sh_scalar_, 0, 6}, {&buf_inj2_, 0, 7}, {&buf_R_, 0, 8}},
                          {{&fmp, sizeof(fmp), 9}});
        stream_->memory_barrier();
    }

    if (!compute_logits) {
        stream_->commit_and_wait();
        return -1;
    }

    // 3. Final output_hc mix + head_i8 (248320 x 2048 INT8 GEMV) in the SAME command buffer!
    run_hc_read("output_hc_", /*compute_inject=*/false, buf_inj_);
    GemvParams head_p{cfg_.vocab_size, cfg_.n_embd, 1.0f};
    stream_->dispatch(p_gemv_i8_, {(cfg_.vocab_size + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_head_i8_, 0, 0},
                       {&buf_head_i8_, head_scales_off_, 1},
                       {&buf_mixed_, 0, 2},
                       {&buf_logits_, 0, 3}},
                      {{&head_p, sizeof(head_p), 4}});
    stream_->commit_and_wait();

    // Greedy argmax on CPU (UMA zero-copy read)
    const auto* logits = static_cast<const float*>(buf_logits_.host_ptr());
    int32_t best_id = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < cfg_.vocab_size; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_id = int32_t(i);
        }
    }
    return best_id;
}
void Qwen4MetalEngine::run_i8_gemm_nax(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T, bool exact_f32) {
    const auto& e = i8_map_.at(name);
    if (exact_f32) {
        BatchGemmParams bp{T, e.out_dim, e.in_dim};
        stream_->dispatch(p_gemm_i8_batch_, {(e.out_dim + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_dense_i8_, e.codes_off, 0},
                           {&buf_dense_i8_, e.scales_off, 1},
                           {&x_f32, 0, 2},
                           {&y_f32, 0, 3}},
                          {{&bp, sizeof(bp), 4}});
        return;
    }
    // FP16-activation x INT8-weight M5 NAX GEMM (no INT8 activation quantization error!)
    const uint32_t n_elems = T * e.in_dim;
    stream_->dispatch(p_cast_f16_vec_, {(n_elems + 255u) / 256u, 1, 1}, {256, 1, 1},
                      {{&x_f32, 0, 0}, {&pbuf_act_f16_, 0, 1}},
                      {{&n_elems, sizeof(n_elems), 2}});
    stream_->memory_barrier();
    GemmNaxParams gp{int32_t(T), int32_t(e.out_dim), int32_t(e.in_dim)};
    stream_->dispatch(p_gemm_nax_f16_i8w_, {(e.out_dim + 63u) / 64u, (T + 63u) / 64u, 1}, {128, 1, 1},
                      {{&pbuf_act_f16_, 0, 0},
                       {&buf_dense_i8_, e.codes_off, 1},
                       {&buf_dense_i8_, e.scales_off, 2},
                       {&y_f32, 0, 3}},
                      {{&gp, sizeof(gp), 4}});
}

void Qwen4MetalEngine::run_fp8_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T) {
    const auto& e = fp8_map_.at(name);
    BatchGemmParams bp{T, e.rows, e.cols};
    stream_->dispatch(p_gemm_fp8_batch_, {(e.rows + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_hc_fp8_, e.codes_off, 0},
                       {&buf_hc_fp8_, e.scales_off, 1},
                       {&x_f32, 0, 2},
                       {&y_f32, 0, 3}},
                      {{&bp, sizeof(bp), 4}});
}

void Qwen4MetalEngine::run_bf16_gemm_batch(const std::string& name, const MetalBuffer& x_f32, MetalBuffer& y_f32, uint32_t T) {
    const auto& e = dense_map_.at(name);
    const uint32_t rows = (e.ne1 == 0) ? 1u : e.ne1;
    BatchGemmParams bp{T, rows, e.ne0};
    stream_->dispatch(p_gemm_bf16_batch_, {(rows + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_dense_, e.offset, 0}, {&x_f32, 0, 1}, {&y_f32, 0, 2}},
                      {{&bp, sizeof(bp), 3}});
}

void Qwen4MetalEngine::run_hc_read_batch(const std::string& prefix, uint32_t T, bool compute_inject, MetalBuffer& inj_out) {
    const auto& wn = dense_map_.at(prefix + "norm.weight");
    HcBatchParams hp{T, cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};
    stream_->dispatch(p_hc_norm_b_, {cfg_.hc, T, 1}, {256, 1, 1},
                      {{&pbuf_R_, 0, 0}, {&buf_dense_, wn.offset, 1}, {&pbuf_xn_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
    run_fp8_gemm_batch(prefix + "down.weight", pbuf_xn_, pbuf_lo_, T);
    if (compute_inject) {
        run_bf16_gemm_batch(prefix + "inject.weight", pbuf_xn_, inj_out, T);
    }
    stream_->memory_barrier();
    stream_->dispatch(p_hc_silu_b_, {(T * cfg_.hc_lr + 127u) / 128u, 1, 1}, {128, 1, 1},
                      {{&pbuf_lo_, 0, 0}}, {{&hp, sizeof(hp), 1}});
    stream_->memory_barrier();
    run_fp8_gemm_batch(prefix + "up.weight", pbuf_lo_, pbuf_up_, T);
    stream_->memory_barrier();
    stream_->dispatch(p_hc_mix_b_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                      {{&pbuf_xn_, 0, 0}, {&pbuf_up_, 0, 1}, {&pbuf_mixed_, 0, 2}},
                      {{&hp, sizeof(hp), 3}});
    stream_->memory_barrier();
}

void Qwen4MetalEngine::prefill_chunk(const int32_t* tokens, uint32_t T, uint32_t pos0,
                                     int32_t prev0_init, int32_t prev1_init, bool compute_last_logits,
                                     bool compute_all_logits, bool exact_f32_i8) {
    if (T == 0 || T > kMaxPrefillChunk) return;
    // 1. Issue async direct-SSD PLE reads for all T tokens simultaneously (overlaps embedding + Layer 0!)
    std::vector<uint32_t> ple_rows(size_t(T) * 16u);
    std::vector<uint8_t> ple_raw(size_t(T) * 16u * ple_row_bytes_);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t p0 = (t >= 2) ? tokens[t - 2] : ((t == 1) ? prev1_init : prev0_init);
        const int32_t p1 = (t >= 1) ? tokens[t - 1] : prev1_init;
        compute_ple_rows(tokens[t], p0, p1, cfg_, ple_rows.data() + size_t(t) * 16u);
    }
    auto ple_ticket = ple_reader_.issue(ple_rows.data(), size_t(T) * 16u, ple_raw.data());

    // 2. Embed all T tokens -> broadcast across 4 HC streams in pbuf_R_[T, 4, 2048]
    auto* R = static_cast<float*>(pbuf_R_.host_ptr());
    auto* pos_arr = static_cast<int32_t*>(pbuf_pos_.host_ptr());
    float emb[2048];
    for (uint32_t t = 0; t < T; ++t) {
        embed_token_q8_0(tokens[t], emb);
        for (uint32_t c = 0; c < cfg_.hc; ++c) {
            std::memcpy(R + (size_t(t) * cfg_.hc + c) * cfg_.n_embd, emb, cfg_.n_embd * sizeof(float));
        }
        pos_arr[t] = int32_t(pos0 + t);
    }

    const uint32_t C = (2u * cfg_.ssm_k_heads + cfg_.ssm_v_heads) * cfg_.ssm_state_size;
    const uint32_t hc_dim = cfg_.hc * cfg_.n_embd;
    HcBatchParams hp{T, cfg_.n_embd, cfg_.hc, cfg_.hc_lr, cfg_.rms_eps};

    stream_->begin();
    uint32_t gdn_idx = 0, qsa_idx = 0;
    for (uint32_t l = 0; l < cfg_.n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        const bool is_qsa = (l % cfg_.qsa_interval) == (cfg_.qsa_interval - 1u);

        if (l == 1) {
            stream_->commit_and_wait();
            std::string perr;
            ple_reader_.collect(ple_ticket, perr);
            auto* pe = static_cast<float*>(pbuf_ple_emb_.host_ptr());
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < 16u; ++h) {
                    decode_ple_row(ple_raw.data() + (size_t(t) * 16u + h) * ple_row_bytes_,
                                   pe + size_t(t) * cfg_.n_embd + h * cfg_.ple_dim, cfg_.ple_dim);
                }
            }
            stream_->begin();
            run_bf16_gemm_batch("blk.1.ple_key.weight", pbuf_ple_emb_, pbuf_ple_key_, T);
            run_bf16_gemm_batch("blk.1.ple_value.weight", pbuf_ple_emb_, pbuf_ple_val_, T);
            stream_->memory_barrier();
            stream_->dispatch(p_ple_gate_b_, {cfg_.hc, T, 1}, {256, 1, 1},
                              {{&pbuf_ple_key_, 0, 0},
                               {&pbuf_R_, 0, 1},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_key.weight").offset, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_query.weight").offset, 3},
                               {&pbuf_ple_gate_, 0, 4}},
                              {{&hp, sizeof(hp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_ple_norm_conv_b_, {cfg_.hc, 1, 1}, {256, 1, 1},
                              {{&pbuf_R_, 0, 0},
                               {&pbuf_ple_val_, 0, 1},
                               {&pbuf_ple_gate_, 0, 2},
                               {&buf_dense_, dense_map_.at("blk.1.ple_norm_conv.weight").offset, 3},
                               {&buf_dense_, dense_map_.at("blk.1.ple_conv1d.weight").offset, 4},
                               {&ple_hist_, 0, 5}},
                              {{&hp, sizeof(hp), 6}});
            stream_->memory_barrier();
        }

        // ---- Half 1: Mixer (M5 NAX INT8 GEMM for all dense_i8 projections!) ----
        run_hc_read_batch(pfx + "hc_attn_", T, /*compute_inject=*/true, pbuf_inj_);

        // DFlash2 GPU tap capture (zero CPU-GPU sync!)
        if (df2_loaded_ && use_speculative_) {
            for (uint32_t k = 0; k < 5u; ++k) {
                if (l == df2_targets_[k] + 1u) {
                    Df2TapParams tp{T, cfg_.n_embd, k};
                    stream_->dispatch(p_df2_copy_tap_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                                      {{&pbuf_mixed_, 0, 0}, {&df2_taps_, 0, 1}},
                                      {{&tp, sizeof(tp), 2}});
                    break;
                }
            }
        }

        if (!is_qsa) {
            run_i8_gemm_nax(pfx + "attn_qkv.weight", pbuf_mixed_, pbuf_qkv_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_gate.weight", pbuf_mixed_, pbuf_z_, T, exact_f32_i8);
            run_bf16_gemm_batch(pfx + "ssm_alpha.weight", pbuf_mixed_, pbuf_alpha_, T);
            run_bf16_gemm_batch(pfx + "ssm_beta.weight", pbuf_mixed_, pbuf_beta_, T);
            stream_->memory_barrier();
            GdnBatchParams gp{T, cfg_.ssm_k_heads, cfg_.ssm_v_heads, cfg_.ssm_state_size, C, cfg_.rms_eps, 0};
            stream_->dispatch(p_gdn_conv_b_, {(C + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qkv_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_conv1d.weight").offset, 1},
                               {&gdn_conv_hist_[gdn_idx], 0, 2},
                               {&pbuf_h_, 0, 3}},
                              {{&gp, sizeof(gp), 4}});
            stream_->dispatch(p_gdn_ab_b_, {(T * cfg_.ssm_v_heads + 63u) / 64u, 1, 1}, {64, 1, 1},
                              {{&pbuf_alpha_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_dt.bias").offset, 1},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_a").offset, 2},
                               {&pbuf_decay_, 0, 3},
                               {&pbuf_beta_, 0, 4}},
                              {{&gp, sizeof(gp), 5}});
            stream_->memory_barrier();
            stream_->dispatch(p_gdn_rec_b_, {cfg_.ssm_v_heads, 1, 1}, {128, 1, 1},
                              {{&gdn_state_[gdn_idx], 0, 0},
                               {&pbuf_h_, 0, 1},
                               {&pbuf_decay_, 0, 2},
                               {&pbuf_beta_, 0, 3},
                               {&pbuf_z_, 0, 4},
                               {&buf_dense_, dense_map_.at(pfx + "ssm_norm.weight").offset, 5},
                               {&pbuf_y_, 0, 6}},
                              {{&gp, sizeof(gp), 7}});
            stream_->memory_barrier();
            run_i8_gemm_nax(pfx + "ssm_out.weight", pbuf_y_, pbuf_bo_, T, exact_f32_i8);
            ++gdn_idx;
        } else {
            run_bf16_gemm_batch(pfx + "indexer.k_proj.weight", pbuf_mixed_, pbuf_idx_raw_, T);
            run_bf16_gemm_batch(pfx + "indexer.q_proj.weight", pbuf_mixed_, pbuf_q_idx_, T);
            run_i8_gemm_nax(pfx + "attn_q.weight", pbuf_mixed_, pbuf_qfull_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_k.weight", pbuf_mixed_, pbuf_kcur_, T, exact_f32_i8);
            run_i8_gemm_nax(pfx + "attn_v.weight", pbuf_mixed_, pbuf_vcur_, T, exact_f32_i8);
            stream_->memory_barrier();
            QsaBatchParams qp{T, pos0, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
                              1.0f / std::sqrt(float(cfg_.head_dim)), cfg_.rms_eps};
            stream_->dispatch(p_qsa_idx_app_b_, {1, 1, 1}, {128, 1, 1},
                              {{&pbuf_idx_raw_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "indexer.k_norm.weight").offset, 1},
                               {&buf_cos_tab_, 0, 2},
                               {&buf_sin_tab_, 0, 3},
                               {&qsa_idx_tail_[qsa_idx], 0, 4},
                               {&qsa_idx_dead_[qsa_idx], 0, 5},
                               {&qsa_idx_pooled_[qsa_idx], 0, 6}},
                              {{&qp, sizeof(qp), 7}});
            stream_->dispatch(p_qsa_split_b_, {(T * cfg_.n_head * cfg_.head_dim + 127u) / 128u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qfull_, 0, 0}, {&pbuf_qcur_, 0, 1}, {&pbuf_qgate_, 0, 2}},
                              {{&qp, sizeof(qp), 3}});
            stream_->memory_barrier();

            RmsNormParams rq{T * cfg_.n_head, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams rk{T * cfg_.n_head_kv, cfg_.head_dim, cfg_.rms_eps};
            RmsNormParams riq{T * cfg_.idx_n_head, cfg_.idx_dim, cfg_.rms_eps};
            stream_->dispatch(p_rmsnorm_, {(rq.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&pbuf_qcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_q_norm.weight").offset, 1},
                               {&pbuf_qcur_, 0, 2}},
                              {{&rq, sizeof(rq), 3}});
            stream_->dispatch(p_rmsnorm_, {(rk.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                              {{&pbuf_kcur_, 0, 0},
                               {&buf_dense_, dense_map_.at(pfx + "attn_k_norm.weight").offset, 1},
                               {&pbuf_kcur_, 0, 2}},
                              {{&rk, sizeof(rk), 3}});
            const uint32_t cap = cfg_.idx_top_k + cfg_.idx_block - 1u;
            const bool need_sparse = (pos0 + T > cap);
            if (need_sparse) {
                stream_->dispatch(p_rmsnorm_, {(riq.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                                  {{&pbuf_q_idx_, 0, 0},
                                   {&buf_dense_, dense_map_.at(pfx + "indexer.q_norm.weight").offset, 1},
                                   {&pbuf_q_idx_, 0, 2}},
                                  {{&riq, sizeof(riq), 3}});
            }
            stream_->memory_barrier();

            RopeParams rpq{T, cfg_.n_head, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpk{T, cfg_.n_head_kv, cfg_.head_dim, cfg_.rope_dim, cfg_.rope_theta};
            RopeParams rpiq{T, cfg_.idx_n_head, cfg_.idx_dim, cfg_.rope_dim, cfg_.rope_theta};
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head, T}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&pbuf_qcur_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpq, sizeof(rpq), 4}});
            stream_->dispatch(p_rope_tab_, {1, cfg_.n_head_kv, T}, {cfg_.rope_dim / 2u, 1, 1},
                              {{&pbuf_kcur_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                              {{&rpk, sizeof(rpk), 4}});
            if (need_sparse) {
                stream_->dispatch(p_rope_tab_, {1, cfg_.idx_n_head, T}, {cfg_.rope_dim / 2u, 1, 1},
                                  {{&pbuf_q_idx_, 0, 0}, {&pbuf_pos_, 0, 1}, {&buf_cos_tab_, 0, 2}, {&buf_sin_tab_, 0, 3}},
                                  {{&rpiq, sizeof(rpiq), 4}});
            }
            stream_->memory_barrier();

            stream_->dispatch(p_kv_app_fp4_b_, {cfg_.n_head_kv, T, 1}, {256, 1, 1},
                              {{&pbuf_kcur_, 0, 0}, {&pbuf_vcur_, 0, 1},
                               {&qsa_k_fp4_[qsa_idx], 0, 2}, {&qsa_v_fp4_[qsa_idx], 0, 3}},
                              {{&qp, sizeof(qp), 4}});
            stream_->memory_barrier();

            if (!need_sparse) {
                // All T positions <= 2051: full causal attention matches step() identically
                stream_->dispatch(p_qsa_prefill_fp4_, {cfg_.n_head, T, 1}, {256, 1, 1},
                                  {{&pbuf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&pbuf_qgate_, 0, 3}, {&pbuf_attn_, 0, 4}},
                                  {{&qp, sizeof(qp), 5}});
            } else {
                // Beyond 2051 tokens: batched parallel Query-Sparse Indexer top-2051 selection (3 dispatches for all T queries!)
                const uint32_t max_blocks_stride = (cfg_.max_seq / cfg_.idx_block) + 2u;
                const uint32_t max_n_bid = (pos0 + T) / cfg_.idx_block;
                QsaIdxBatchParams ibp{T, pos0, cap, max_blocks_stride, cfg_.n_head, cfg_.n_head_kv,
                                      1.0f / std::sqrt(float(cfg_.head_dim))};
                stream_->dispatch(p_qsa_block_scores_b_, {(max_n_bid + 1u + 3u) / 4u, T, 1}, {128, 1, 1},
                                  {{&qsa_idx_pooled_[qsa_idx], 0, 0},
                                   {&qsa_idx_dead_[qsa_idx], 0, 1},
                                   {&pbuf_q_idx_, 0, 2},
                                   {&pbuf_idx_scores_, 0, 3}},
                                  {{&ibp, sizeof(ibp), 4}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_block_topk_b_, {T, 1, 1}, {256, 1, 1},
                                  {{&pbuf_idx_scores_, 0, 0}, {&pbuf_idx_ids_, 0, 1}},
                                  {{&ibp, sizeof(ibp), 2}});
                stream_->memory_barrier();
                stream_->dispatch(p_qsa_prefill_fp4_sel_, {cfg_.n_head, T, 1}, {256, 1, 1},
                                  {{&pbuf_qcur_, 0, 0}, {&qsa_k_fp4_[qsa_idx], 0, 1}, {&qsa_v_fp4_[qsa_idx], 0, 2},
                                   {&pbuf_idx_ids_, 0, 3}, {&pbuf_qgate_, 0, 4}, {&pbuf_attn_, 0, 5}},
                                  {{&ibp, sizeof(ibp), 6}});
            }
            stream_->memory_barrier();
            run_i8_gemm_nax(pfx + "attn_output.weight", pbuf_attn_, pbuf_bo_, T, exact_f32_i8);
            ++qsa_idx;
        }
        stream_->memory_barrier();
        stream_->dispatch(p_hc_write_b_, {(hc_dim + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_R_, 0, 0}, {&pbuf_bo_, 0, 1}, {&pbuf_inj_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();

        // ---- Half 2: MoE (NAX shared expert + batched Top-8 STQ-PAIR1 across all T tokens!) ----
        run_hc_read_batch(pfx + "hc_ffn_", T, /*compute_inject=*/true, pbuf_inj2_);
        run_bf16_gemm_batch(pfx + "ffn_gate_inp.weight", pbuf_mixed_, pbuf_router_logits_, T);
        run_i8_gemm_nax(pfx + "ffn_gate_shexp.weight", pbuf_mixed_, pbuf_sh_gate_, T, exact_f32_i8);
        run_i8_gemm_nax(pfx + "ffn_up_shexp.weight", pbuf_mixed_, pbuf_sh_up_, T, exact_f32_i8);
        run_bf16_gemm_batch(pfx + "ffn_gate_inp_shexp.weight", pbuf_mixed_, pbuf_sh_scalar_, T);
        stream_->memory_barrier();

        RouterBatchParams rbp{T, cfg_.n_expert, cfg_.n_expert_used, 1u};
        stream_->dispatch(p_moe_router_b_, {T, 1, 1}, {256, 1, 1},
                          {{&pbuf_router_logits_, 0, 0}, {&pbuf_top_ids_, 0, 1}, {&pbuf_top_w_, 0, 2}},
                          {{&rbp, sizeof(rbp), 3}});
        SwigluParams sp{T * cfg_.n_ff};
        stream_->dispatch(p_swiglu_, {((T * cfg_.n_ff) / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&pbuf_sh_gate_, 0, 0}, {&pbuf_sh_up_, 0, 1}, {&pbuf_sh_h_, 0, 2}},
                          {{&sp, sizeof(sp), 3}});
        stream_->memory_barrier();
        run_i8_gemm_nax(pfx + "ffn_down_shexp.weight", pbuf_sh_h_, pbuf_sh_out_, T, exact_f32_i8);
        const uint32_t total_slots = T * cfg_.n_expert_used;
        BatchedStqParams bsp{cfg_.n_embd, cfg_.n_ff, l * cfg_.n_expert, cfg_.n_expert_used, T};
        const bool use_grouped = (T >= 4u);
        if (use_grouped) {
            GroupSlotsParams gsp{total_slots, cfg_.n_expert};
            stream_->dispatch(p_stq_group_slots_, {1, 1, 1}, {1, 1, 1},
                              {{&pbuf_top_ids_, 0, 0}, {&pbuf_grp_expert_, 0, 1},
                               {&pbuf_grp_count_, 0, 2}, {&pbuf_grp_slots_, 0, 3},
                               {&pbuf_n_groups_, 0, 4}},
                              {{&gsp, sizeof(gsp), 5}});
        }
        stream_->dispatch(p_stq_b_gu_prep_, {cfg_.n_embd / 128u, total_slots, 2u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_mixed_, 0, 3}, {&pbuf_b_xprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        if (use_grouped) {
            stream_->dispatch(p_stq_grp_gu_gemm_, {cfg_.n_ff / 16u, total_slots, 2u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1},
                               {&pbuf_grp_expert_, 0, 2}, {&pbuf_grp_count_, 0, 3},
                               {&pbuf_grp_slots_, 0, 4}, {&pbuf_n_groups_, 0, 5},
                               {&pbuf_b_xprep_, 0, 6}, {&pbuf_b_yinner_, 0, 7}},
                              {{&bsp, sizeof(bsp), 8}});
        } else {
            stream_->dispatch(p_stq_b_gu_gemv_, {cfg_.n_ff / 16u, total_slots, 2u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                               {&pbuf_b_xprep_, 0, 3}, {&pbuf_b_yinner_, 0, 4}},
                              {{&bsp, sizeof(bsp), 5}});
        }
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_swiglu_, {cfg_.n_ff / 128u, total_slots, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_b_yinner_, 0, 3}, {&pbuf_b_hprep_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();
        if (use_grouped) {
            stream_->dispatch(p_stq_grp_dn_gemm_, {cfg_.n_embd / 16u, total_slots, 1u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1},
                               {&pbuf_grp_expert_, 0, 2}, {&pbuf_grp_count_, 0, 3},
                               {&pbuf_grp_slots_, 0, 4}, {&pbuf_n_groups_, 0, 5},
                               {&pbuf_b_hprep_, 0, 6}, {&pbuf_b_dinner_, 0, 7}},
                              {{&bsp, sizeof(bsp), 8}});
        } else {
            stream_->dispatch(p_stq_b_dn_gemv_, {cfg_.n_embd / 16u, total_slots, 1u}, {128, 1, 1},
                              {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                               {&pbuf_b_hprep_, 0, 3}, {&pbuf_b_dinner_, 0, 4}},
                              {{&bsp, sizeof(bsp), 5}});
        }
        stream_->memory_barrier();
        stream_->dispatch(p_stq_b_dn_post_, {cfg_.n_embd / 128u, total_slots, 1u}, {128, 1, 1},
                          {{&buf_experts_, 0, 0}, {&buf_exp_descs_, 0, 1}, {&pbuf_top_ids_, 0, 2},
                           {&pbuf_b_dinner_, 0, 3}, {&pbuf_exp_parts_, 0, 4}},
                          {{&bsp, sizeof(bsp), 5}});
        stream_->memory_barrier();

        MoeCombineBatchParams mcp{T, cfg_.n_embd, cfg_.n_expert_used};
        stream_->dispatch(p_moe_combine_b_, {(cfg_.n_embd + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_exp_parts_, 0, 0}, {&pbuf_top_w_, 0, 1},
                           {&pbuf_sh_out_, 0, 2}, {&pbuf_sh_scalar_, 0, 3}, {&pbuf_bo_, 0, 4}},
                          {{&mcp, sizeof(mcp), 5}});
        stream_->memory_barrier();
        stream_->dispatch(p_hc_write_b_, {(hc_dim + 127u) / 128u, T, 1}, {128, 1, 1},
                          {{&pbuf_R_, 0, 0}, {&pbuf_bo_, 0, 1}, {&pbuf_inj2_, 0, 2}},
                          {{&hp, sizeof(hp), 3}});
        stream_->memory_barrier();
    }

    stream_->commit_and_wait();

    if (!compute_last_logits && !compute_all_logits) return;

    if (compute_all_logits && T <= df2_block_) {
        // Compute output_hc + float-activation head_i8 GEMM for ALL T rows (exact parity with step() GEMV!)
        stream_->begin();
        run_hc_read_batch("output_hc_", T, /*compute_inject=*/false, pbuf_inj_);
        if (exact_f32_i8) {
            BatchGemmParams hbp{T, cfg_.vocab_size, cfg_.n_embd};
            stream_->dispatch(p_gemm_i8_batch_, {(cfg_.vocab_size + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                              {{&buf_head_i8_, 0, 0},
                               {&buf_head_i8_, head_scales_off_, 1},
                               {&pbuf_mixed_, 0, 2},
                               {&df2_logits_, 0, 3}},
                              {{&hbp, sizeof(hbp), 4}});
        } else {
            QuantI8Params qp{T, cfg_.n_embd};
            stream_->dispatch(p_quant_i8_rows_, {T, 1, 1}, {256, 1, 1},
                              {{&pbuf_mixed_, 0, 0}, {&pbuf_act_i8_, 0, 1}, {&pbuf_act_sc_, 0, 2}},
                              {{&qp, sizeof(qp), 3}});
            stream_->memory_barrier();
            GemmNaxParams hgp{int32_t(T), int32_t(cfg_.vocab_size), int32_t(cfg_.n_embd)};
            stream_->dispatch(p_gemm_nax_i8_, {(cfg_.vocab_size + 63u) / 64u, (T + 63u) / 64u, 1}, {128, 1, 1},
                              {{&pbuf_act_i8_, 0, 0},
                               {&buf_head_i8_, 0, 1},
                               {&pbuf_act_sc_, 0, 2},
                               {&buf_head_i8_, head_scales_off_, 3},
                               {&df2_logits_, 0, 4}},
                              {{&hgp, sizeof(hgp), 5}});
        }
        stream_->commit_and_wait();
        if (compute_last_logits) {
            std::memcpy(buf_logits_.host_ptr(),
                        static_cast<const float*>(df2_logits_.host_ptr()) + size_t(T - 1u) * cfg_.vocab_size,
                        size_t(cfg_.vocab_size) * sizeof(float));
        }
        return;
    }

    // Copy last token's final residual pbuf_R_[T-1] -> buf_R_ and run output_hc + head_i8 once!
    std::memcpy(buf_R_.host_ptr(),
                static_cast<const float*>(pbuf_R_.host_ptr()) + size_t(T - 1u) * hc_dim,
                size_t(hc_dim) * sizeof(float));
    stream_->begin();
    run_hc_read("output_hc_", /*compute_inject=*/false, buf_inj_);
    GemvParams head_p{cfg_.vocab_size, cfg_.n_embd, 1.0f};
    stream_->dispatch(p_gemv_i8_, {(cfg_.vocab_size + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&buf_head_i8_, 0, 0},
                       {&buf_head_i8_, head_scales_off_, 1},
                       {&buf_mixed_, 0, 2},
                       {&buf_logits_, 0, 3}},
                      {{&head_p, sizeof(head_p), 4}});
    stream_->commit_and_wait();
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

namespace {
constexpr uint32_t kDiskCacheMagic   = 0x534E5450u; // "SNTP"
constexpr uint32_t kDiskCacheVersion = 1u;

uint64_t fnv1a_64(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool write_all_fd(int fd, const void* buf, size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        const ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += size_t(w);
        n -= size_t(w);
    }
    return true;
}

bool read_all_fd(int fd, void* buf, size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        const ssize_t r = ::read(fd, p, n);
        if (r <= 0) return false;
        p += size_t(r);
        n -= size_t(r);
    }
    return true;
}
}  // namespace

void Qwen4MetalEngine::save_prefix_to_disk(const std::vector<int32_t>& tokens, uint32_t n_tokens) {
    if (prefix_cache_dir_.empty() || n_tokens < 256u || n_tokens > tokens.size()) return;
    ::mkdir(prefix_cache_dir_.c_str(), 0755);

    const uint64_t mid_hash = fnv1a_64(model_id_.data(), model_id_.size());
    const uint64_t tok_hash = fnv1a_64(tokens.data(), size_t(n_tokens) * sizeof(int32_t));
    char fname[160];
    std::snprintf(fname, sizeof(fname), "pfx_%016llx_%016llx_%u.sintercache",
                  (unsigned long long)mid_hash, (unsigned long long)tok_hash, n_tokens);
    const std::string final_path = prefix_cache_dir_ + "/" + fname;
    const std::string tmp_path   = final_path + ".tmp";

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
    const uint32_t pooled_rows = (n_tokens / cfg_.idx_block) + 2u;
    const size_t kv_bytes_chk = size_t(n_tokens) * cfg_.n_head_kv * 144u;
    const size_t pooled_bytes_chk = size_t(pooled_rows) * cfg_.idx_dim * sizeof(float);
    size_t expected_size = sizeof(DiskHdr) + size_t(n_tokens) * sizeof(int32_t) + ple_hist_.bytes();
    for (const auto& b : gdn_state_)     expected_size += b.bytes();
    for (const auto& b : gdn_conv_hist_) expected_size += b.bytes();
    for (size_t i = 0; i < qsa_k_fp4_.size(); ++i) {
        expected_size += qsa_idx_tail_[i].bytes() + qsa_idx_dead_[i].bytes() + pooled_bytes_chk + 2u * kv_bytes_chk;
    }

    // Only skip writing if an existing file is already structurally valid for this exact model & token prefix.
    // Any corrupt, truncated, or stale entry is atomically overwritten below!
    {
        const int efd = ::open(final_path.c_str(), O_RDONLY);
        if (efd >= 0) {
            DiskHdr ehdr{};
            struct stat est{};
            const bool valid_existing =
                (::fstat(efd, &est) == 0 && est.st_size >= 0 && size_t(est.st_size) == expected_size) &&
                read_all_fd(efd, &ehdr, sizeof(ehdr)) &&
                ehdr.magic == kDiskCacheMagic &&
                ehdr.version == kDiskCacheVersion &&
                ehdr.model_hash == mid_hash &&
                ehdr.n_tokens == n_tokens &&
                ehdr.n_gdn == gdn_state_.size() &&
                ehdr.n_qsa == qsa_k_fp4_.size() &&
                ehdr.n_head_kv == cfg_.n_head_kv &&
                ehdr.idx_block == cfg_.idx_block &&
                ehdr.pooled_rows == pooled_rows;
            ::close(efd);
            if (valid_existing) return;
        }
    }

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;

    DiskHdr hdr{
        kDiskCacheMagic, kDiskCacheVersion, mid_hash, n_tokens,
        uint32_t(gdn_state_.size()), uint32_t(qsa_k_fp4_.size()),
        cfg_.n_head_kv, cfg_.idx_block, pooled_rows
    };
    bool ok = write_all_fd(fd, &hdr, sizeof(hdr));
    if (ok) ok = write_all_fd(fd, tokens.data(), size_t(n_tokens) * sizeof(int32_t));
    for (size_t i = 0; ok && i < gdn_state_.size(); ++i) {
        ok = write_all_fd(fd, gdn_state_[i].host_ptr(), gdn_state_[i].bytes());
    }
    for (size_t i = 0; ok && i < gdn_conv_hist_.size(); ++i) {
        ok = write_all_fd(fd, gdn_conv_hist_[i].host_ptr(), gdn_conv_hist_[i].bytes());
    }
    if (ok) ok = write_all_fd(fd, ple_hist_.host_ptr(), ple_hist_.bytes());
    const size_t kv_bytes = size_t(n_tokens) * cfg_.n_head_kv * 144u;
    const size_t pooled_bytes = size_t(pooled_rows) * cfg_.idx_dim * sizeof(float);
    for (size_t i = 0; ok && i < qsa_k_fp4_.size(); ++i) {
        ok = write_all_fd(fd, qsa_idx_tail_[i].host_ptr(), qsa_idx_tail_[i].bytes());
        if (ok) ok = write_all_fd(fd, qsa_idx_dead_[i].host_ptr(), qsa_idx_dead_[i].bytes());
        if (ok) ok = write_all_fd(fd, qsa_idx_pooled_[i].host_ptr(), pooled_bytes);
        if (ok) ok = write_all_fd(fd, qsa_k_fp4_[i].host_ptr(), kv_bytes);
        if (ok) ok = write_all_fd(fd, qsa_v_fp4_[i].host_ptr(), kv_bytes);
    }
    ::close(fd);
    if (ok) {
        ::rename(tmp_path.c_str(), final_path.c_str());
        std::fprintf(stderr, "[Sinter] Saved disk prefix cache (%u tok) -> %s\n", n_tokens, final_path.c_str());
    } else {
        ::unlink(tmp_path.c_str());
    }
}

uint32_t Qwen4MetalEngine::try_restore_prefix_from_disk(const std::vector<int32_t>& tokens) {
    if (prefix_cache_dir_.empty() || tokens.size() < 257u) return 0;
    DIR* dir = ::opendir(prefix_cache_dir_.c_str());
    if (!dir) return 0;

    const uint64_t mid_hash = fnv1a_64(model_id_.data(), model_id_.size());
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

    auto validate_disk_hdr = [&](int fd, const DiskHdr& hdr, size_t& out_kv_bytes, size_t& out_pooled_bytes) -> bool {
        if (hdr.magic != kDiskCacheMagic || hdr.version != kDiskCacheVersion ||
            hdr.model_hash != mid_hash ||
            hdr.n_gdn != gdn_state_.size() ||
            hdr.n_qsa != qsa_k_fp4_.size() ||
            hdr.n_head_kv != cfg_.n_head_kv ||
            hdr.idx_block == 0 || hdr.idx_block != cfg_.idx_block ||
            hdr.n_tokens == 0 || hdr.n_tokens >= cfg_.max_seq ||
            hdr.n_tokens >= tokens.size()) {
            return false;
        }
        const uint32_t expected_pooled = (hdr.n_tokens / cfg_.idx_block) + 2u;
        if (hdr.pooled_rows != expected_pooled) return false;

        const size_t kv_bytes     = size_t(hdr.n_tokens) * cfg_.n_head_kv * 144u;
        const size_t pooled_bytes = size_t(hdr.pooled_rows) * cfg_.idx_dim * sizeof(float);
        for (size_t i = 0; i < qsa_k_fp4_.size(); ++i) {
            if (pooled_bytes > qsa_idx_pooled_[i].bytes() ||
                kv_bytes > qsa_k_fp4_[i].bytes() ||
                kv_bytes > qsa_v_fp4_[i].bytes()) {
                return false;
            }
        }
        size_t expected_size = sizeof(DiskHdr) + size_t(hdr.n_tokens) * sizeof(int32_t) + ple_hist_.bytes();
        for (const auto& b : gdn_state_)     expected_size += b.bytes();
        for (const auto& b : gdn_conv_hist_) expected_size += b.bytes();
        for (size_t i = 0; i < qsa_k_fp4_.size(); ++i) {
            expected_size += qsa_idx_tail_[i].bytes() + qsa_idx_dead_[i].bytes() + pooled_bytes + 2u * kv_bytes;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0 || size_t(st.st_size) != expected_size) {
            return false;
        }
        out_kv_bytes = kv_bytes;
        out_pooled_bytes = pooled_bytes;
        return true;
    };

    std::string best_path;
    uint32_t best_n = 0;
    while (dirent* de = ::readdir(dir)) {
        const std::string name(de->d_name);
        if (name.size() < 16 || name.compare(name.size() - 12, 12, ".sintercache") != 0) continue;
        const std::string full = prefix_cache_dir_ + "/" + name;
        const int fd = ::open(full.c_str(), O_RDONLY);
        if (fd < 0) continue;
        DiskHdr hdr{};
        size_t kv_b = 0, pooled_b = 0;
        if (read_all_fd(fd, &hdr, sizeof(hdr)) &&
            hdr.n_tokens > best_n &&
            validate_disk_hdr(fd, hdr, kv_b, pooled_b)) {
            std::vector<int32_t> file_toks(hdr.n_tokens);
            if (read_all_fd(fd, file_toks.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) &&
                std::memcmp(file_toks.data(), tokens.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) == 0) {
                best_n = hdr.n_tokens;
                best_path = full;
            }
        }
        ::close(fd);
    }
    ::closedir(dir);
    if (best_n == 0 || best_path.empty()) return 0;

    const int fd = ::open(best_path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    DiskHdr hdr{};
    size_t kv_bytes = 0, pooled_bytes = 0;
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr)) && validate_disk_hdr(fd, hdr, kv_bytes, pooled_bytes);
    std::vector<int32_t> file_toks(ok ? hdr.n_tokens : 0u);
    if (ok) ok = read_all_fd(fd, file_toks.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) &&
                 std::memcmp(file_toks.data(), tokens.data(), size_t(hdr.n_tokens) * sizeof(int32_t)) == 0;
    if (ok) reset_state();
    for (size_t i = 0; ok && i < gdn_state_.size(); ++i) {
        ok = read_all_fd(fd, gdn_state_[i].host_ptr(), gdn_state_[i].bytes());
    }
    for (size_t i = 0; ok && i < gdn_conv_hist_.size(); ++i) {
        ok = read_all_fd(fd, gdn_conv_hist_[i].host_ptr(), gdn_conv_hist_[i].bytes());
    }
    if (ok) ok = read_all_fd(fd, ple_hist_.host_ptr(), ple_hist_.bytes());
    for (size_t i = 0; ok && i < qsa_k_fp4_.size(); ++i) {
        ok = read_all_fd(fd, qsa_idx_tail_[i].host_ptr(), qsa_idx_tail_[i].bytes());
        if (ok) ok = read_all_fd(fd, qsa_idx_dead_[i].host_ptr(), qsa_idx_dead_[i].bytes());
        if (ok) ok = read_all_fd(fd, qsa_idx_pooled_[i].host_ptr(), pooled_bytes);
        if (ok) ok = read_all_fd(fd, qsa_k_fp4_[i].host_ptr(), kv_bytes);
        if (ok) ok = read_all_fd(fd, qsa_v_fp4_[i].host_ptr(), kv_bytes);
    }
    ::close(fd);
    if (!ok) {
        reset_state();
        return 0;
    }
    clear_prefix_cache();
    cached_tokens_ = std::move(file_toks);
    save_prefix_checkpoint(hdr.n_tokens);
    std::fprintf(stderr, "[Sinter] Restored disk prefix cache (%u tok) from %s\n", hdr.n_tokens, best_path.c_str());
    return hdr.n_tokens;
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
void Qwen4MetalEngine::df2_commit_taps(uint32_t T, uint32_t pos0) {
    if (!df2_loaded_ || T == 0) return;
    stream_->begin();
    // 1. ctx = fc(taps[T, 10240]) -> [T, 2048]
    const auto& fc = df2_map_.at("fc.weight");
    Df2GemmParams gfc{T, cfg_.n_embd, 5u * cfg_.n_embd};
    stream_->dispatch(p_df2_q8_gemm_, {(cfg_.n_embd + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_df2_, fc.offset, 0}, {&df2_taps_, 0, 1}, {&df2_ctx_, 0, 2}},
                      {{&gfc, sizeof(gfc), 3}});
    stream_->memory_barrier();
    // 2. ctx = RMSNorm(ctx, hidden_norm.weight)
    Df2NormParams np{T, cfg_.n_embd, df2_eps_};
    stream_->dispatch(p_df2_rmsnorm_, {(T + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&df2_ctx_, 0, 0}, {&buf_df2_, df2_map_.at("hidden_norm.weight").offset, 1}, {&df2_ctx_, 0, 2}},
                      {{&np, sizeof(np), 3}});
    stream_->memory_barrier();
    // 3. For each of 5 drafter layers: K/V proj -> k_norm -> RoPE -> ring append
    const uint32_t KV = df2_n_kv_ * df2_head_dim_;
    for (uint32_t l = 0; l < df2_layers_; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".self_attn.";
        Df2GemmParams gkv{T, KV, cfg_.n_embd};
        stream_->dispatch(p_df2_q8_gemm_, {(KV + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "k_proj.weight").offset, 0}, {&df2_ctx_, 0, 1}, {&df2_k_, 0, 2}},
                          {{&gkv, sizeof(gkv), 3}});
        stream_->dispatch(p_df2_q8_gemm_, {(KV + 3u) / 4u, (T + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "v_proj.weight").offset, 0}, {&df2_ctx_, 0, 1}, {&df2_v_, 0, 2}},
                          {{&gkv, sizeof(gkv), 3}});
        stream_->memory_barrier();
        Df2NormParams knp{T * df2_n_kv_, df2_head_dim_, df2_eps_};
        stream_->dispatch(p_df2_rmsnorm_, {(knp.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                          {{&df2_k_, 0, 0}, {&buf_df2_, df2_map_.at(lp + "k_norm.weight").offset, 1}, {&df2_k_, 0, 2}},
                          {{&knp, sizeof(knp), 3}});
        stream_->memory_barrier();
        Df2RopeParams rp{T, df2_n_kv_, df2_head_dim_, pos0, df2_theta_};
        stream_->dispatch(p_df2_rope_, {1, df2_n_kv_, T}, {df2_head_dim_ / 2u, 1, 1},
                          {{&df2_k_, 0, 0}}, {{&rp, sizeof(rp), 1}});
        stream_->memory_barrier();
        Df2RingParams rgp{T, pos0, df2_cap_, df2_n_kv_, df2_head_dim_};
        stream_->dispatch(p_df2_ring_app_, {(T * KV + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_k_, 0, 0}, {&df2_v_, 0, 1}, {&df2_k_ring_[l], 0, 2}, {&df2_v_ring_[l], 0, 3}},
                          {{&rgp, sizeof(rgp), 4}});
        stream_->memory_barrier();
    }
    stream_->commit_and_wait();
}

void Qwen4MetalEngine::df2_draft_block(int32_t anchor, uint32_t pos0, int32_t out_drafts[7]) {
    const uint32_t B = df2_block_;      // 8
    const uint32_t D1 = B - 1u;         // 7
    const uint32_t N = cfg_.n_embd;     // 2048
    const uint32_t KV = df2_n_kv_ * df2_head_dim_;

    // Row 0 = anchor embedding, Rows 1..7 = mask_token_id embedding
    auto* x_h = static_cast<float*>(df2_x_.host_ptr());
    embed_token_q8_0(anchor, x_h);
    float mask_emb[2048];
    embed_token_q8_0(df2_mask_id_, mask_emb);
    for (uint32_t r = 1; r < B; ++r) std::memcpy(x_h + size_t(r) * N, mask_emb, N * sizeof(float));

    stream_->begin();
    for (uint32_t l = 0; l < df2_layers_; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        // ---- Attention sublayer ----
        Df2NormParams np{B, N, df2_eps_};
        stream_->dispatch(p_df2_rmsnorm_, {(B + 3u) / 4u, 1, 1}, {128, 1, 1},
                          {{&df2_x_, 0, 0}, {&buf_df2_, df2_map_.at(lp + "input_layernorm.weight").offset, 1}, {&df2_xn_, 0, 2}},
                          {{&np, sizeof(np), 3}});
        stream_->memory_barrier();
        BatchGemmParams gconv{B, 512u, N};
        stream_->dispatch(p_gemm_bf16_batch_, {(512u + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "attention_conv.kernel_projection.weight").offset, 0},
                           {&df2_xn_, 0, 1}, {&df2_dyn_, 0, 2}},
                          {{&gconv, sizeof(gconv), 3}});
        stream_->memory_barrier();
        DynConvParams dc0{B, N, df2_conv_group_, 512u, 0u, 0u, 0u};
        stream_->dispatch(p_df2_dynconv_, {(B * N + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_xn_, 0, 0}, {&df2_dyn_, 0, 1},
                           {&buf_df2_, df2_map_.at(lp + "attention_conv.base_kernel").offset, 2}, {&df2_tmp_, 0, 3}},
                          {{&dc0, sizeof(dc0), 4}});
        stream_->memory_barrier();
        Df2GemmParams gq{B, N, N}, gkv{B, KV, N};
        stream_->dispatch(p_df2_q8_gemm_, {(N + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "self_attn.q_proj.weight").offset, 0}, {&df2_tmp_, 0, 1}, {&df2_q_, 0, 2}},
                          {{&gq, sizeof(gq), 3}});
        stream_->dispatch(p_df2_q8_gemm_, {(KV + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "self_attn.k_proj.weight").offset, 0}, {&df2_tmp_, 0, 1}, {&df2_k_, 0, 2}},
                          {{&gkv, sizeof(gkv), 3}});
        stream_->dispatch(p_df2_q8_gemm_, {(KV + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "self_attn.v_proj.weight").offset, 0}, {&df2_tmp_, 0, 1}, {&df2_v_, 0, 2}},
                          {{&gkv, sizeof(gkv), 3}});
        stream_->memory_barrier();
        Df2NormParams qnp{B * df2_n_head_, df2_head_dim_, df2_eps_};
        Df2NormParams knp{B * df2_n_kv_, df2_head_dim_, df2_eps_};
        stream_->dispatch(p_df2_rmsnorm_, {(qnp.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                          {{&df2_q_, 0, 0}, {&buf_df2_, df2_map_.at(lp + "self_attn.q_norm.weight").offset, 1}, {&df2_q_, 0, 2}},
                          {{&qnp, sizeof(qnp), 3}});
        stream_->dispatch(p_df2_rmsnorm_, {(knp.rows + 3u) / 4u, 1, 1}, {128, 1, 1},
                          {{&df2_k_, 0, 0}, {&buf_df2_, df2_map_.at(lp + "self_attn.k_norm.weight").offset, 1}, {&df2_k_, 0, 2}},
                          {{&knp, sizeof(knp), 3}});
        stream_->memory_barrier();
        Df2RopeParams rpq{B, df2_n_head_, df2_head_dim_, pos0, df2_theta_};
        Df2RopeParams rpk{B, df2_n_kv_, df2_head_dim_, pos0, df2_theta_};
        stream_->dispatch(p_df2_rope_, {1, df2_n_head_, B}, {df2_head_dim_ / 2u, 1, 1}, {{&df2_q_, 0, 0}}, {{&rpq, sizeof(rpq), 1}});
        stream_->dispatch(p_df2_rope_, {1, df2_n_kv_, B},   {df2_head_dim_ / 2u, 1, 1}, {{&df2_k_, 0, 0}}, {{&rpk, sizeof(rpk), 1}});
        stream_->memory_barrier();
        Df2RingParams rgp{B, pos0, df2_cap_, df2_n_kv_, df2_head_dim_};
        stream_->dispatch(p_df2_ring_app_, {(B * KV + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_k_, 0, 0}, {&df2_v_, 0, 1}, {&df2_k_ring_[l], 0, 2}, {&df2_v_ring_[l], 0, 3}},
                          {{&rgp, sizeof(rgp), 4}});
        stream_->memory_barrier();
        Df2AttnParams ap{B, pos0, 0u, df2_window_, df2_cap_, df2_n_head_, df2_n_kv_, df2_head_dim_,
                         1.0f / std::sqrt(float(df2_head_dim_))};
        stream_->dispatch(p_df2_attn_, {df2_n_head_, B, 1}, {128, 1, 1},
                          {{&df2_q_, 0, 0}, {&df2_k_ring_[l], 0, 1}, {&df2_v_ring_[l], 0, 2}, {&df2_attn_, 0, 3}},
                          {{&ap, sizeof(ap), 4}});
        stream_->memory_barrier();
        stream_->dispatch(p_df2_q8_gemm_, {(N + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "self_attn.o_proj.weight").offset, 0}, {&df2_attn_, 0, 1}, {&df2_tmp_, 0, 2}},
                          {{&gq, sizeof(gq), 3}});
        stream_->memory_barrier();
        DynConvParams dc1{B, N, df2_conv_group_, 512u, 256u, 2u * N, 1u};
        stream_->dispatch(p_df2_dynconv_, {(B * N + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_tmp_, 0, 0}, {&df2_dyn_, 0, 1},
                           {&buf_df2_, df2_map_.at(lp + "attention_conv.base_kernel").offset, 2}, {&df2_x_, 0, 3}},
                          {{&dc1, sizeof(dc1), 4}});
        stream_->memory_barrier();

        // ---- MLP sublayer ----
        stream_->dispatch(p_df2_rmsnorm_, {(B + 3u) / 4u, 1, 1}, {128, 1, 1},
                          {{&df2_x_, 0, 0}, {&buf_df2_, df2_map_.at(lp + "post_attention_layernorm.weight").offset, 1}, {&df2_xn_, 0, 2}},
                          {{&np, sizeof(np), 3}});
        stream_->memory_barrier();
        stream_->dispatch(p_gemm_bf16_batch_, {(512u + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "mlp_conv.kernel_projection.weight").offset, 0},
                           {&df2_xn_, 0, 1}, {&df2_dyn_, 0, 2}},
                          {{&gconv, sizeof(gconv), 3}});
        stream_->memory_barrier();
        stream_->dispatch(p_df2_dynconv_, {(B * N + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_xn_, 0, 0}, {&df2_dyn_, 0, 1},
                           {&buf_df2_, df2_map_.at(lp + "mlp_conv.base_kernel").offset, 2}, {&df2_tmp_, 0, 3}},
                          {{&dc0, sizeof(dc0), 4}});
        stream_->memory_barrier();
        Df2GemmParams gup{B, df2_ff_, N}, gdn{B, N, df2_ff_};
        stream_->dispatch(p_df2_q8_gemm_, {(df2_ff_ + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "mlp.gate_proj.weight").offset, 0}, {&df2_tmp_, 0, 1}, {&df2_gate_, 0, 2}},
                          {{&gup, sizeof(gup), 3}});
        stream_->dispatch(p_df2_q8_gemm_, {(df2_ff_ + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "mlp.up_proj.weight").offset, 0}, {&df2_tmp_, 0, 1}, {&df2_up_, 0, 2}},
                          {{&gup, sizeof(gup), 3}});
        stream_->memory_barrier();
        SwigluParams swp{B * df2_ff_};
        stream_->dispatch(p_swiglu_, {((B * df2_ff_) / 4u + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_gate_, 0, 0}, {&df2_up_, 0, 1}, {&df2_h_, 0, 2}},
                          {{&swp, sizeof(swp), 3}});
        stream_->memory_barrier();
        stream_->dispatch(p_df2_q8_gemm_, {(N + 3u) / 4u, (B + 3u) / 4u, 1}, {128, 1, 1},
                          {{&buf_df2_, df2_map_.at(lp + "mlp.down_proj.weight").offset, 0}, {&df2_h_, 0, 1}, {&df2_tmp_, 0, 2}},
                          {{&gdn, sizeof(gdn), 3}});
        stream_->memory_barrier();
        stream_->dispatch(p_df2_dynconv_, {(B * N + 127u) / 128u, 1, 1}, {128, 1, 1},
                          {{&df2_tmp_, 0, 0}, {&df2_dyn_, 0, 1},
                           {&buf_df2_, df2_map_.at(lp + "mlp_conv.base_kernel").offset, 2}, {&df2_x_, 0, 3}},
                          {{&dc1, sizeof(dc1), 4}});
        stream_->memory_barrier();
    }

    // Final norm on rows 1..7 + target head_i8 scoring + candidate selector hidden projection
    Df2NormParams fn_p{D1, N, df2_eps_};
    stream_->dispatch(p_df2_rmsnorm_, {(D1 + 3u) / 4u, 1, 1}, {128, 1, 1},
                      {{&df2_x_, size_t(N) * sizeof(float), 0},
                       {&buf_df2_, df2_map_.at("norm.weight").offset, 1},
                       {&df2_xn_, 0, 2}},
                      {{&fn_p, sizeof(fn_p), 3}});
    stream_->memory_barrier();
    BatchGemmParams gsel{D1, df2_rank_, N};
    stream_->dispatch(p_gemm_bf16_batch_, {(df2_rank_ + 3u) / 4u, (D1 + 3u) / 4u, 1}, {128, 1, 1},
                      {{&buf_df2_, df2_map_.at("candidate_selector.hidden_projection.weight").offset, 0},
                       {&df2_xn_, 0, 1}, {&df2_selh_, 0, 2}},
                      {{&gsel, sizeof(gsel), 3}});
    // Project rows 1..7 through target head_i8 via NAX INT8 GEMM (all 7 rows at once!)
    QuantI8Params qp{D1, N};
    stream_->dispatch(p_quant_i8_rows_, {D1, 1, 1}, {256, 1, 1},
                      {{&df2_xn_, 0, 0}, {&pbuf_act_i8_, 0, 1}, {&pbuf_act_sc_, 0, 2}},
                      {{&qp, sizeof(qp), 3}});
    stream_->memory_barrier();
    GemmNaxParams hgp{int32_t(D1), int32_t(cfg_.vocab_size), int32_t(N)};
    stream_->dispatch(p_gemm_nax_i8_, {(cfg_.vocab_size + 63u) / 64u, (D1 + 63u) / 64u, 1}, {128, 1, 1},
                      {{&pbuf_act_i8_, 0, 0},
                       {&buf_head_i8_, 0, 1},
                       {&pbuf_act_sc_, 0, 2},
                       {&buf_head_i8_, head_scales_off_, 3},
                       {&df2_logits_, 0, 4}},
                      {{&hgp, sizeof(hgp), 5}});
    stream_->commit_and_wait();

    // Bilinear candidate path walk on CPU over top-16 candidates per position (7 x 16 x 256 = 28K ops, <50 us!)
    const auto* logits = static_cast<const float*>(df2_logits_.host_ptr());
    const auto* sel_h  = static_cast<const float*>(df2_selh_.host_ptr());
    const auto* pred_cb = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(buf_df2_.host_ptr()) + df2_map_.at("candidate_selector.predecessor_codebook").offset);
    const auto* succ_cb = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(buf_df2_.host_ptr()) + df2_map_.at("candidate_selector.successor_codebook").offset);

    auto bf16_f = [](uint16_t b) noexcept -> float {
        uint32_t u = uint32_t(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };

    int32_t prev_tok = anchor;
    for (uint32_t p = 0; p < D1; ++p) {
        const float* row = logits + size_t(p) * cfg_.vocab_size;
        // Top-16 candidates from row
        std::pair<float, int32_t> top[16];
        for (int k = 0; k < 16; ++k) top[k] = {-1e30f, -1};
        for (uint32_t v = 0; v < cfg_.vocab_size; ++v) {
            const float val = row[v];
            if (val > top[15].first) {
                int k = 15;
                while (k > 0 && val > top[k - 1].first) { top[k] = top[k - 1]; --k; }
                top[k] = {val, int32_t(v)};
            }
        }
        // Log-softmax over top-16 (exact invariance of argmax) + bilinear selector dot
        const float mx = top[0].first;
        double z = 0.0;
        for (int k = 0; k < 16; ++k) z += std::exp(double(top[k].first - mx));
        const float lse = mx + float(std::log(z));

        const uint16_t* pr = pred_cb + size_t(prev_tok) * df2_rank_;
        const float* hp = sel_h + size_t(p) * df2_rank_;
        int32_t best_id = top[0].second;
        float best_sc = -1e30f;
        for (int k = 0; k < 16; ++k) {
            const int32_t cid = top[k].second;
            const uint16_t* sr = succ_cb + size_t(cid) * df2_rank_;
            float dot = 0.0f;
            for (uint32_t r = 0; r < df2_rank_; ++r) {
                dot += bf16_f(pr[r]) * hp[r] * bf16_f(sr[r]);
            }
            const float sc = (top[k].first - lse) + dot;
            if (sc > best_sc) { best_sc = sc; best_id = cid; }
        }
        out_drafts[p] = best_id;
        prev_tok = best_id;
    }
}

bool Qwen4MetalEngine::generate(const std::string& prompt,
                                uint32_t max_tokens,
                                const SamplingParams& sp,
                                std::string& output_text,
                                Qwen4MetalStats& stats,
                                std::string& err,
                                const TokenCallback& on_token,
                                const CancelCallback& is_cancelled) {
    if (!loaded_) { err = "engine not loaded"; return false; }

    std::vector<int32_t> tokens;
    if (!tok_.encode(prompt, /*parse_special=*/true, {}, {}, tokens, err)) return false;
    if (tokens.empty()) { err = "empty prompt"; return false; }
    if (tokens.size() >= cfg_.max_seq) {
        err = "prompt length (" + std::to_string(tokens.size()) + ") exceeds max_seq (" + std::to_string(cfg_.max_seq) + ")";
        return false;
    }

    stats = Qwen4MetalStats{};
    stats.prompt_tokens = uint32_t(tokens.size());
    stats.gpu_allocated_bytes = dev_->current_allocated_bytes();
    stats.finish_reason = "length";

    uint64_t rng = sp.seed ? sp.seed
                           : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());

    // Batched M5 NAX prefill with automatic multi-turn prefix caching!
    // When speculative mode is off, find the longest saved checkpoint matching `tokens`
    // (strictly < n_prompt so we still evaluate at least 1 token to produce fresh logits).
    const auto t_pre0 = std::chrono::steady_clock::now();
    const uint32_t n_prompt = uint32_t(tokens.size());
    const bool spec_on = df2_loaded_ && use_speculative_ && (sp.temperature <= 0.0f) && (max_tokens >= 8u);

    uint32_t reused = 0;
    if (!spec_on && !cached_tokens_.empty() && !prefix_checkpoints_.empty()) {
        uint32_t lcp = 0;
        const uint32_t lim = std::min<uint32_t>(uint32_t(cached_tokens_.size()), n_prompt - 1u);
        while (lcp < lim && cached_tokens_[lcp] == tokens[lcp]) ++lcp;
        int best_idx = -1;
        for (int i = int(prefix_checkpoints_.size()) - 1; i >= 0; --i) {
            if (prefix_checkpoints_[i].n_tokens <= lcp) {
                best_idx = i;
                break;
            }
        }
        if (best_idx >= 0) {
            restore_prefix_checkpoint(prefix_checkpoints_[best_idx]);
            reused = prefix_checkpoints_[best_idx].n_tokens;
            prefix_checkpoints_.resize(size_t(best_idx + 1));
            cached_tokens_.resize(reused);
        } else {
            reset_state();
            clear_prefix_cache();
        }
    } else {
        reset_state();
        clear_prefix_cache();
    }
    if (!spec_on && reused == 0 && !prefix_cache_dir_.empty()) {
        reused = try_restore_prefix_from_disk(tokens);
    }
    stats.cached_tokens = reused;

    // Detect end of first <|im_end|> (system prompt boundary) so we can save a reusable
    // disk checkpoint right at the system prompt end, making ALL new OMP sessions instant!
    uint32_t sys_end_tok = 0;
    if (!spec_on && !prefix_cache_dir_.empty() && n_prompt > 1024u) {
        for (uint32_t i = 256u; i + 1u < n_prompt; ++i) {
            if (tokens[i] == cfg_.eos_token_id) {
                sys_end_tok = i + 1u;
                break;
            }
        }
    }

    uint32_t off = reused;
    uint32_t last_cp_pos = reused;
    if (n_prompt - off == 1u && !spec_on) {
        const int32_t p0 = (off >= 2) ? tokens[off - 2] : -1;
        const int32_t p1 = (off >= 1) ? tokens[off - 1] : -1;
        step(tokens[off], p0, p1, off, /*compute_logits=*/true);
        off = n_prompt;
    } else {
        while (off < n_prompt) {
            if (is_cancelled && is_cancelled()) {
                stats.finish_reason = "cancelled";
                stats.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
                if (!spec_on && off > last_cp_pos) {
                    cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                    save_prefix_checkpoint(off);
                }
                return true;
            }
            uint32_t chunk = std::min<uint32_t>(kMaxPrefillChunk, n_prompt - off);
            if (sys_end_tok > off && off + chunk > sys_end_tok) {
                chunk = sys_end_tok - off;
            }
            const int32_t p0 = (off >= 2) ? tokens[off - 2] : -1;
            const int32_t p1 = (off >= 1) ? tokens[off - 1] : -1;
            const bool is_last = (off + chunk == n_prompt);
            if (chunk == 1u && !spec_on) {
                step(tokens[off], p0, p1, off, is_last);
            } else {
                prefill_chunk(tokens.data() + off, chunk, off, p0, p1, is_last);
                if (spec_on) df2_commit_taps(chunk, off);
            }
            off += chunk;
            if (!spec_on && off == sys_end_tok) {
                cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                save_prefix_checkpoint(off);
                save_prefix_to_disk(tokens, off);
                last_cp_pos = off;
            } else if (!spec_on && !is_last && (off - last_cp_pos >= 512u)) {
                cached_tokens_.assign(tokens.begin(), tokens.begin() + off);
                save_prefix_checkpoint(off);
                if (!prefix_cache_dir_.empty() && (off % 4096u == 0u)) {
                    save_prefix_to_disk(tokens, off);
                }
                last_cp_pos = off;
            }
        }
    }
    if (!spec_on && n_prompt > last_cp_pos) {
        cached_tokens_.assign(tokens.begin(), tokens.begin() + n_prompt);
        save_prefix_checkpoint(n_prompt);
    }
    stats.prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();

    int32_t next_tok = sample_logits(static_cast<const float*>(buf_logits_.host_ptr()),
                                     cfg_.vocab_size, sp, rng);

    output_text.clear();
    const auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t pos = n_prompt;
    int32_t prev0 = (n_prompt >= 2) ? tokens[n_prompt - 2] : -1;
    int32_t prev1 = tokens.back();
    auto emit_token = [&](int32_t tok) -> bool {
        if (tok == cfg_.eos_token_id || tok == cfg_.ple_eos_token_id) {
            stats.finish_reason = "stop";
            return false;
        }
        const std::string& piece = tok_.token_bytes(tok);
        output_text += piece;
        ++stats.gen_tokens;
        for (const auto& s : sp.stop) {
            if (!s.empty() && output_text.size() >= s.size() &&
                output_text.compare(output_text.size() - s.size(), s.size(), s) == 0) {
                output_text.resize(output_text.size() - s.size());
                stats.finish_reason = "stop";
                return false;
            }
        }
        if (on_token && !on_token(piece, tok)) {
            stats.finish_reason = "stop";
            return false;
        }
        return stats.gen_tokens < max_tokens;
    };

    if (!emit_token(next_tok)) {
        stats.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        return true;
    }

    if (spec_on) {
        // Speculative DFlash2 block-8 loop (greedy exact verification)
        while (stats.gen_tokens < max_tokens && pos + df2_block_ < cfg_.max_seq) {
            int32_t drafts[7] = {};
            df2_draft_block(next_tok, pos, drafts);

            int32_t block[8];
            block[0] = next_tok;
            for (int j = 0; j < 7; ++j) block[1 + j] = drafts[j];
            snapshot_recurrent_state();
            prefill_chunk(block, 8u, pos, prev0, prev1, /*compute_last_logits=*/false, /*compute_all_logits=*/true, /*exact_f32_i8=*/true);

            const auto* lg = static_cast<const float*>(df2_logits_.host_ptr());
            uint32_t accepted = 0;
            int32_t bonus_tok = 0;
            for (uint32_t j = 0; j < 8u; ++j) {
                const int32_t tgt = sample_logits(lg + size_t(j) * cfg_.vocab_size, cfg_.vocab_size, sp, rng);
                if (j < 7u && tgt == drafts[j]) {
                    ++accepted;
                } else {
                    bonus_tok = tgt;
                    break;
                }
            }
            ++stats.spec_rounds;
            stats.spec_accepted += accepted;

            const uint32_t keep = 1u + accepted;
            if (keep < 8u) {
                restore_recurrent_state();
                prefill_chunk(block, keep, pos, prev0, prev1, /*compute_last_logits=*/false, /*compute_all_logits=*/false, /*exact_f32_i8=*/true);
            }
            df2_commit_taps(keep, pos);
            bool cont = true;
            for (uint32_t j = 0; j < accepted && cont; ++j) cont = emit_token(drafts[j]);
            if (cont) cont = emit_token(bonus_tok);

            prev0 = (keep >= 2u) ? block[keep - 2u] : prev1;
            prev1 = block[keep - 1u];
            pos  += keep;
            next_tok = bonus_tok;
            if (!cont) break;
        }
    } else {
        while (stats.gen_tokens < max_tokens && pos < cfg_.max_seq) {
            const int32_t cur = next_tok;
            step(cur, prev0, prev1, pos, /*compute_logits=*/true);
            next_tok = sample_logits(static_cast<const float*>(buf_logits_.host_ptr()),
                                     cfg_.vocab_size, sp, rng);
            prev0 = prev1;
            prev1 = cur;
            ++pos;
            if (!emit_token(next_tok)) break;
        }
    }
    stats.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    return true;
}

bool Qwen4MetalEngine::generate(const std::string& prompt,
                                uint32_t max_tokens,
                                bool greedy,
                                std::string& output_text,
                                Qwen4MetalStats& stats,
                                std::string& err) {
    SamplingParams sp;
    sp.temperature = greedy ? 0.0f : 0.7f;
    return generate(prompt, max_tokens, sp, output_text, stats, err,
                    [](const std::string& piece, int32_t) {
                        std::fwrite(piece.data(), 1, piece.size(), stdout);
                        std::fflush(stdout);
                        return true;
                    });
}

}  // namespace basalt::metal
