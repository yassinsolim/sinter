// tests/metal/test_ple_hash.cpp
// Parity test for Qwen4MetalEngine's compute_ple_rows against the authoritative
// basalt::kernels::ngram_rows contract (src/models/qwen4exp/kernels/ngram.cpp:83-109),
// specifically covering startup missing predecessors (< 0), token 0, EOS cuts, and
// forward propagation of EOS cuts across the 3-gram window.
#include "qwen4_metal_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace {

// Independent reference transcription of src/models/qwen4exp/kernels/ngram.cpp:74-109
void ref_ngram_rows(int32_t token, int32_t prev0, int32_t prev1,
                    const basalt::metal::Qwen4MetalConfig& cfg, uint32_t out[16]) {
    const int32_t prev[2] = {prev0, prev1};  // oldest first
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int32_t t = cut ? -1 : prev[2 - s];
        cut = cut || t < 0 || t == cfg.ple_eos_token_id;
        ctx[s] = cut ? cfg.ple_eos_token_id : t;
    }
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * cfg.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * cfg.ple_mult[j];
        const int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            const int h = base + g;
            out[h] = (uint32_t) (mixed % cfg.ple_vocab[h] + cfg.ple_offset[h]);
        }
    }
}

void check_case(const char* label, int32_t token, int32_t prev0, int32_t prev1,
                const basalt::metal::Qwen4MetalConfig& cfg) {
    uint32_t got[16] = {}, want[16] = {};
    basalt::metal::compute_ple_rows(token, prev0, prev1, cfg, got);
    ref_ngram_rows(token, prev0, prev1, cfg, want);
    for (int h = 0; h < 16; ++h) {
        if (got[h] != want[h]) {
            std::fprintf(stderr, "[FAIL] %s head %d: got=%u want=%u\n", label, h, got[h], want[h]);
            std::exit(1);
        }
    }
}

}  // namespace

int main() {
    basalt::metal::Qwen4MetalConfig cfg;
    // Exact Qwen4-35B-A3B pack constants
    const uint64_t vocab[16] = {
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    };
    uint64_t off = 0;
    for (int i = 0; i < 16; ++i) {
        cfg.ple_vocab[i] = vocab[i];
        cfg.ple_offset[i] = off;
        off += vocab[i];
    }
    const int32_t eos = cfg.ple_eos_token_id;  // 248044

    // 1. Startup token 0: both predecessors missing (-1, -1) -> must substitute eos for both
    check_case("startup_pos0", 785, -1, -1, cfg);
    // 2. Startup token 1: oldest missing (-1), newest real -> must substitute eos only for ctx[2]
    check_case("startup_pos1", 6722, -1, 785, cfg);
    // 3. Normal interior token: both predecessors real
    check_case("interior", 315, 785, 6722, cfg);
    // 4. Token ID 0 is a REAL token, NOT missing!
    check_case("token_zero_real", 42, 0, 0, cfg);
    check_case("token_zero_as_cur", 0, 123, 456, cfg);
    // 5. EOS as newest predecessor cuts BOTH ctx[1] and ctx[2] (forward propagation!)
    check_case("eos_prev1_cuts_prev0", 999, 12345, eos, cfg);
    // 6. EOS as oldest predecessor cuts only ctx[2]
    check_case("eos_prev0_only", 999, eos, 12345, cfg);
    // 7. Current token itself is EOS: does NOT cut its own predecessors
    check_case("cur_is_eos", eos, 111, 222, cfg);

    // Explicit structural assertions:
    // (a) startup (-1, -1) must equal (eos, eos)
    uint32_t r_missing[16], r_eos[16];
    basalt::metal::compute_ple_rows(785, -1, -1, cfg, r_missing);
    basalt::metal::compute_ple_rows(785, eos, eos, cfg, r_eos);
    for (int h = 0; h < 16; ++h) {
        if (r_missing[h] != r_eos[h]) {
            std::fprintf(stderr, "[FAIL] startup (-1,-1) != (eos,eos) at head %d\n", h);
            return 1;
        }
    }
    // (b) (12345, eos) must equal (eos, eos) because EOS at prev1 cuts prev0
    uint32_t r_cut[16];
    basalt::metal::compute_ple_rows(785, 12345, eos, cfg, r_cut);
    for (int h = 0; h < 16; ++h) {
        if (r_cut[h] != r_eos[h]) {
            std::fprintf(stderr, "[FAIL] (12345, eos) did not cut prev0 at head %d\n", h);
            return 1;
        }
    }
    // (c) token 0 must differ from missing (-1)
    uint32_t r_zero[16], r_m1[16];
    basalt::metal::compute_ple_rows(42, 100, 0, cfg, r_zero);
    basalt::metal::compute_ple_rows(42, 100, -1, cfg, r_m1);
    bool any_diff = false;
    for (int h = 0; h < 16; ++h) if (r_zero[h] != r_m1[h]) any_diff = true;
    if (!any_diff) {
        std::fprintf(stderr, "[FAIL] token 0 collided with missing predecessor (-1)\n");
        return 1;
    }

    std::printf("[PASS  ] ple_hash_parity        8/8 cases + 3 structural EOS/startup invariants\n");
    return 0;
}
