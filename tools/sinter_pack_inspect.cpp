// tools/sinter_pack_inspect.cpp
// Minimal CLI tool using Sinter's Darwin platform + model_file + MetalDevice to inspect a .basalt pack
// and print its exact sections, metadata, and 24 GiB Apple Silicon UMA residency budget.
#include "basalt/core/model_file.hpp"
#include "basalt/gpu/metal_runtime.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    basalt::metal::MetalDevice dev;
    const auto& info = dev.info();
    const auto ci = basalt::platform::cpu_info();
    const auto topo = basalt::platform::detect_cpu_topology(false);

    std::printf("Sinter Apple Silicon Probe\n");
    std::printf("  CPU: %s (%d cores: %dP + %dE, dotprod=%d, i8mm=%d)\n",
                ci.name.c_str(), ci.physical_cores, topo.p_cores, topo.e_cores,
                basalt::platform::cpu_has_arm_dotprod(), basalt::platform::cpu_has_arm_i8mm());
    std::printf("  GPU: %s (Metal4=%d, NAX/Apple10=%d, UMA=%d)\n",
                info.name.c_str(), info.supports_metal4, info.supports_nax, info.unified_memory);
    std::printf("  Memory: %.2f GiB total | %.2f GiB avail | %.2f GiB Metal working set | %.2f GiB max buffer\n",
                double(basalt::platform::total_physical_memory()) / (1024.0 * 1024.0 * 1024.0),
                double(basalt::platform::available_memory()) / (1024.0 * 1024.0 * 1024.0),
                double(info.recommended_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                double(info.max_buffer_bytes) / (1024.0 * 1024.0 * 1024.0));

    if (argc < 2) {
        std::printf("\nUsage: sinter-inspect <path/to/model.basalt>\n");
        return 0;
    }

    const std::string path = argv[1];
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(path, err, /*allow_parts=*/true)) {
        std::fprintf(stderr, "Error opening %s: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    std::printf("\nPack: %s (%zu parts, %.2f GiB, %zu sections)\n",
                path.c_str(), mf.part_paths().size(),
                double(mf.pack_bytes()) / (1024.0 * 1024.0 * 1024.0),
                mf.sections().size());
    uint64_t total_bytes = 0;
    for (const auto& s : mf.sections()) {
        total_bytes += s.bytes;
        std::printf("  %-24s %10.2f MiB\n", s.name.c_str(), double(s.bytes) / (1024.0 * 1024.0));
    }
    std::printf("  %-24s %10.2f GiB\n", "TOTAL", double(total_bytes) / (1024.0 * 1024.0 * 1024.0));

    if (!mf.load_meta(err)) {
        std::fprintf(stderr, "Error loading meta: %s\n", err.c_str());
        return 1;
    }
    std::printf("\nMeta top-level keys:\n");
    for (const auto& [k, v] : mf.meta().members) {
        std::printf("  %s (type=%d)\n", k.c_str(), int(v.type));
    }
    if (const auto* kv = mf.meta().get("gguf_kv")) {
        std::printf("\nKey gguf_kv fields:\n");
        for (const char* key : {
                 "general.architecture", "general.name", "qwen4exp.block_count",
                 "qwen4exp.embedding_length", "qwen4exp.expert_count", "qwen4exp.expert_used_count",
                 "qwen4exp.expert_feed_forward_length", "qwen4exp.attention.head_count",
                 "qwen4exp.attention.head_count_kv", "qwen4exp.attention.key_length",
                 "qwen4exp.full_attention_interval", "qwen4exp.hyper_connection.count",
                 "qwen4exp.hyper_connection.low_rank", "qwen4exp.embedding_length_per_layer_input",
                 "qwen4exp.ssm.state_size", "qwen4exp.ssm.group_count", "qwen4exp.ssm.time_step_rank"}) {
            if (const auto* v = kv->get(key)) {
                if (v->is_string()) std::printf("  %-44s = %s\n", key, v->s.c_str());
                else std::printf("  %-44s = %lld\n", key, (long long)v->i64());
            }
        }
    }
    std::vector<uint8_t> raw;
    if (mf.read("experts.layout", raw, err)) {
        std::printf("\nexperts.layout (first 10 lines):\n");
        std::string txt(raw.begin(), raw.end());
        size_t pos = 0;
        for (int i = 0; i < 10 && pos < txt.size(); ++i) {
            size_t nl = txt.find('\n', pos);
            if (nl == std::string::npos) nl = txt.size();
            std::printf("  %s\n", txt.substr(pos, nl - pos).c_str());
            pos = nl + 1;
        }
    }
    if (mf.read("dense.index", raw, err)) {
        std::printf("\ndense.index (first 15 lines):\n");
        std::string txt(raw.begin(), raw.end());
        size_t pos = 0;
        for (int i = 0; i < 15 && pos < txt.size(); ++i) {
            size_t nl = txt.find('\n', pos);
            if (nl == std::string::npos) nl = txt.size();
            std::printf("  %s\n", txt.substr(pos, nl - pos).c_str());
            pos = nl + 1;
        }
    }
}
