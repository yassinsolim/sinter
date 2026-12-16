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
}
