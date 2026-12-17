// tools/sinter_run.cpp
// CLI runner for Sinter's native Apple Silicon Metal 4 Qwen4-35B-A3B engine.
#include "qwen4_metal_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: sinter-run <model.basalt> <sinter.metallib> [prompt] [max_tokens] [max_seq] [ple_bf16.bin]\n");
        return 1;
    }
    const std::string basalt_path   = argv[1];
    const std::string metallib_path = argv[2];
    const std::string prompt        = (argc >= 4) ? argv[3] : "The capital of France is";
    const uint32_t    max_tokens    = (argc >= 5) ? uint32_t(std::atoi(argv[4])) : 32;
    const uint32_t    max_seq       = (argc >= 6) ? uint32_t(std::atoi(argv[5])) : 4096;
    const std::string ple_override  = (argc >= 7) ? argv[6] : "";

    basalt::metal::Qwen4MetalEngine engine;
    if (!ple_override.empty()) engine.set_ple_override(ple_override, "bf16");
    std::string err;
    if (!engine.load(basalt_path, metallib_path, max_seq, err)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("Prompt: %s\nOutput: ", prompt.c_str());
    std::fflush(stdout);

    std::string output;
    basalt::metal::Qwen4MetalStats stats;
    if (!engine.generate(prompt, max_tokens, /*greedy=*/true, output, stats, err)) {
        std::fprintf(stderr, "\nGenerate failed: %s\n", err.c_str());
        return 1;
    }

    const double pre_tps = (stats.prefill_s > 0.0) ? (double(stats.prompt_tokens) / stats.prefill_s) : 0.0;
    const double dec_tps = (stats.decode_s > 0.0 && stats.gen_tokens > 1)
                               ? (double(stats.gen_tokens - 1) / stats.decode_s)
                               : 0.0;
    std::printf("\n\n[Stats] prompt=%u tok (%.2fs, %.1f tok/s) | decode=%u tok (%.2fs, %.1f tok/s) | GPU=%.2f GiB",
                stats.prompt_tokens, stats.prefill_s, pre_tps,
                stats.gen_tokens, stats.decode_s, dec_tps,
                double(stats.gpu_allocated_bytes) / (1024.0 * 1024.0 * 1024.0));
    if (stats.spec_rounds > 0) {
        std::printf(" | DFlash2: %u rounds, %.2f avg accept (+1 bonus = %.2f tok/round)",
                    stats.spec_rounds, double(stats.spec_accepted) / stats.spec_rounds,
                    1.0 + double(stats.spec_accepted) / stats.spec_rounds);
    }
    std::printf("\n");
    return 0;
}
