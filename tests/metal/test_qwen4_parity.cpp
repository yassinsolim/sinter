// tests/metal/test_qwen4_parity.cpp
// End-to-end Metal 4 parity tests for Qwen4MetalEngine:
//   1. Logit & argmax parity between single-token step() and exact-mode prefill_chunk()
//      across a multi-token block (same path used by DFlash2 block-8 verification).
//   2. Greedy token-for-token parity between baseline autoregressive decode and
//      DFlash2 speculative decode (exercises partial-accept state snapshot & replay).
//   3. Long-context (>2051 tokens) Query-Sparse Attention (QSA) parity between
//      step() and exact-mode prefill_chunk() (exercises indexer block scoring,
//      radix top-2051 selection, and sparse attention in batched verification +
//      speculative decode past the 2051-token sparse threshold).
#include "qwen4_metal_engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::metal;

static int32_t argmax_f32(const float* p, uint32_t n) {
    int32_t best = 0;
    float bv = p[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (p[i] > bv) {
            bv = p[i];
            best = int32_t(i);
        }
    }
    return best;
}

static bool test_step_vs_exact_prefill_logits(Qwen4MetalEngine& eng,
                                            const std::vector<int32_t>& seq,
                                            const char* label) {
    const uint32_t V = eng.config().vocab_size;
    const uint32_t T = uint32_t(seq.size());

    // Reference: step-by-step single-token decode
    eng.reset_state();
    std::vector<int32_t> ref_ids(T);
    std::vector<std::vector<float>> ref_logits(T);
    for (uint32_t t = 0; t < T; ++t) {
        const int32_t p0 = (t >= 2) ? seq[t - 2] : -1;
        const int32_t p1 = (t >= 1) ? seq[t - 1] : -1;
        ref_ids[t] = eng.step(seq[t], p0, p1, t, /*compute_logits=*/true);
        ref_logits[t].assign(eng.last_logits(), eng.last_logits() + V);
    }

    // Batched exact_f32_i8 verification path (compute_all_logits=true, exact_f32_i8=true)
    eng.reset_state();
    eng.prefill_chunk(seq.data(), T, /*pos0=*/0, -1, -1,
                      /*compute_last_logits=*/true, /*compute_all_logits=*/true, /*exact_f32_i8=*/true);
    const float* bat = eng.df2_verify_logits();

    float worst_abs = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        const float* bl = bat + size_t(t) * V;
        const int32_t bid = argmax_f32(bl, V);
        float max_diff = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            const float d = std::fabs(ref_logits[t][i] - bl[i]);
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > worst_abs) worst_abs = max_diff;
        if (bid != ref_ids[t] || max_diff > 1e-2f) {
            std::fprintf(stderr,
                         "[FAIL] %s: pos=%u ref_id=%d bat_id=%d max_abs_logit_diff=%.6f\n",
                         label, t, ref_ids[t], bid, max_diff);
            return false;
        }
    }
    std::printf("[PASS] %s: %u tokens exact argmax match, worst_abs_logit_diff=%.6f\n",
                label, T, worst_abs);
    return true;
}

static bool test_greedy_baseline_vs_dflash2(Qwen4MetalEngine& eng,
                                            const std::string& prompt,
                                            uint32_t max_tokens,
                                            const char* label) {
    if (!eng.has_dflash2()) {
        std::fprintf(stderr, "[FAIL] %s: pack has no DFlash2 section\n", label);
        return false;
    }
    SamplingParams sp;
    sp.temperature = 0.0f;

    std::vector<int32_t> base_toks, spec_toks;
    std::string base_txt, spec_txt, err;
    Qwen4MetalStats base_st, spec_st;

    eng.set_speculative(false);
    if (!eng.generate(prompt, max_tokens, sp, base_txt, base_st, err,
                      [&](const std::string&, int32_t id) { base_toks.push_back(id); return true; })) {
        std::fprintf(stderr, "[FAIL] %s: baseline generate failed: %s\n", label, err.c_str());
        return false;
    }

    eng.set_speculative(true);
    if (!eng.generate(prompt, max_tokens, sp, spec_txt, spec_st, err,
                      [&](const std::string&, int32_t id) { spec_toks.push_back(id); return true; })) {
        std::fprintf(stderr, "[FAIL] %s: speculative generate failed: %s\n", label, err.c_str());
        return false;
    }
    eng.set_speculative(false);

    if (spec_st.spec_rounds == 0) {
        std::fprintf(stderr, "[FAIL] %s: DFlash2 ran 0 speculative rounds\n", label);
        return false;
    }
    if (base_toks != spec_toks || base_txt != spec_txt) {
        std::fprintf(stderr, "[FAIL] %s: token/text mismatch!\n  base (%zu): %s\n  spec (%zu): %s\n",
                     label, base_toks.size(), base_txt.c_str(), spec_toks.size(), spec_txt.c_str());
        for (size_t i = 0; i < std::min(base_toks.size(), spec_toks.size()); ++i) {
            if (base_toks[i] != spec_toks[i]) {
                std::fprintf(stderr, "  first diff at gen_idx=%zu: base=%d spec=%d\n",
                             i, base_toks[i], spec_toks[i]);
                break;
            }
        }
        return false;
    }
    std::printf("[PASS] %s: %zu greedy tokens identical (DFlash2 rounds=%u, avg_accept=%.2f)\n",
                label, base_toks.size(), spec_st.spec_rounds,
                double(spec_st.spec_accepted) / double(spec_st.spec_rounds));
    return true;
}

static bool test_long_context_sparse_qsa_parity(Qwen4MetalEngine& eng) {
    // Build a >2051-token context (2056 prefix tokens + 8 test tokens = 2064 total),
    // crossing the QSA sparse indexer threshold (idx_top_k + idx_block - 1 = 2051).
    std::string prefix_unit = "Apple Silicon unified memory enables local Mixture-of-Experts inference. ";
    std::vector<int32_t> unit_toks;
    std::string err;
    if (!eng.tokenizer().encode(prefix_unit, false, {}, {}, unit_toks, err) || unit_toks.empty()) {
        std::fprintf(stderr, "[FAIL] long_context_sparse_qsa: tokenize failed: %s\n", err.c_str());
        return false;
    }
    const uint32_t kPrefixLen = 2056;
    const uint32_t kVerifyLen = 8;
    std::vector<int32_t> all_toks;
    all_toks.reserve(kPrefixLen + kVerifyLen);
    while (all_toks.size() < kPrefixLen + kVerifyLen) {
        for (int32_t id : unit_toks) {
            if (all_toks.size() < kPrefixLen + kVerifyLen) all_toks.push_back(id);
        }
    }

    auto prefill_prefix = [&](Qwen4MetalEngine& e) {
        e.reset_state();
        uint32_t off = 0;
        while (off < kPrefixLen) {
            const uint32_t chunk = std::min<uint32_t>(64u, kPrefixLen - off);
            const int32_t p0 = (off >= 2) ? all_toks[off - 2] : -1;
            const int32_t p1 = (off >= 1) ? all_toks[off - 1] : -1;
            e.prefill_chunk(all_toks.data() + off, chunk, off, p0, p1,
                            /*compute_last_logits=*/false, /*compute_all_logits=*/false, /*exact_f32_i8=*/false);
            off += chunk;
        }
    };

    const uint32_t V = eng.config().vocab_size;

    // 1) Reference: 8 single-token step() calls at pos = 2056..2063 (all > 2051 -> sparse QSA!)
    prefill_prefix(eng);
    std::vector<int32_t> ref_ids(kVerifyLen);
    std::vector<std::vector<float>> ref_logits(kVerifyLen);
    for (uint32_t j = 0; j < kVerifyLen; ++j) {
        const uint32_t pos = kPrefixLen + j;
        ref_ids[j] = eng.step(all_toks[pos], all_toks[pos - 2], all_toks[pos - 1], pos, /*compute_logits=*/true);
        ref_logits[j].assign(eng.last_logits(), eng.last_logits() + V);
    }

    // 2) Batched exact verification: prefill_chunk(T=8, pos0=2056, compute_all_logits=true, exact_f32_i8=true)
    prefill_prefix(eng);
    eng.prefill_chunk(all_toks.data() + kPrefixLen, kVerifyLen, kPrefixLen,
                      all_toks[kPrefixLen - 2], all_toks[kPrefixLen - 1],
                      /*compute_last_logits=*/true, /*compute_all_logits=*/true, /*exact_f32_i8=*/true);
    const float* bat = eng.df2_verify_logits();

    float worst_abs = 0.0f;
    for (uint32_t j = 0; j < kVerifyLen; ++j) {
        const float* bl = bat + size_t(j) * V;
        const int32_t bid = argmax_f32(bl, V);
        float max_diff = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            const float d = std::fabs(ref_logits[j][i] - bl[i]);
            if (d > max_diff) max_diff = d;
        }
        if (max_diff > worst_abs) worst_abs = max_diff;
        if (bid != ref_ids[j] || max_diff > 1e-2f) {
            std::fprintf(stderr,
                         "[FAIL] long_context_sparse_qsa (>2051): pos=%u ref_id=%d bat_id=%d max_abs_diff=%.6f\n",
                         kPrefixLen + j, ref_ids[j], bid, max_diff);
            return false;
        }
    }
    std::printf("[PASS] long_context_sparse_qsa (pos %u..%u > 2051): 8/8 exact argmax match, worst_abs_logit_diff=%.6f\n",
                kPrefixLen, kPrefixLen + kVerifyLen - 1u, worst_abs);

    // 3) Also verify baseline vs DFlash2 greedy generation starting past 2051 tokens!
    std::string long_prompt;
    for (int r = 0; r < 180; ++r) long_prompt += prefix_unit;
    long_prompt += "In summary, the capital of France is";
    if (!test_greedy_baseline_vs_dflash2(eng, long_prompt, 24, "greedy_baseline_vs_dflash2_long_ctx_gt2051")) {
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const char* env_model = std::getenv("SINTER_TEST_MODEL");
    const std::string model_path = (argc >= 2 && argv[1][0])
        ? argv[1]
        : (env_model ? env_model
                     : "/Users/ysoli/Models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt");
    const std::string metallib_path = (argc >= 3 && argv[2][0]) ? argv[2] : "sinter.metallib";

    FILE* f = std::fopen(model_path.c_str(), "rb");
    if (!f) {
        std::printf("[SKIP] Model pack not found at %s\n", model_path.c_str());
        return 0;
    }
    std::fclose(f);

    Qwen4MetalEngine eng;
    std::string err;
    if (!eng.load(model_path, metallib_path, /*max_seq=*/4096, err)) {
        std::fprintf(stderr, "[FAIL] engine.load failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> short_seq;
    if (!eng.tokenizer().encode("The capital of France is Paris.", false, {}, {}, short_seq, err)) {
        std::fprintf(stderr, "[FAIL] tokenize failed: %s\n", err.c_str());
        return 1;
    }

    if (!test_step_vs_exact_prefill_logits(eng, short_seq, "step_vs_exact_prefill_short")) return 1;
    if (!test_greedy_baseline_vs_dflash2(eng, "The capital of France is", 32, "greedy_baseline_vs_dflash2_short")) return 1;
    if (!test_long_context_sparse_qsa_parity(eng)) return 1;

    std::printf("[ALL PASS] Qwen4 Metal 4 parity suite passed.\n");
    return 0;
}
