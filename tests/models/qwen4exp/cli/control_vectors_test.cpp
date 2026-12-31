// tests/models/qwen4exp/cli/control_vectors_test.cpp - load_control_vectors on synthetic GGUFs: a complete file's
// directions reach the upload scaled, and a file that ends before a direction does is refused, not read past its end.
#include "models/qwen4exp/cli/control_vectors.hpp"

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include "../../../core/gguf_fixture.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

std::vector<float> g_dir;   // what the loader handed to the upload; empty when it did not get that far
}  // namespace

// The upload's place in this host-only program.
namespace basalt::kernels {
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>&, int, int, int, int64_t, int64_t, std::string&) {
    g_dir = dir;
    return true;
}
}  // namespace basalt::kernels

int main() {
    namespace m = basalt::models::qwen4exp;
    constexpr int64_t N = 4096, L = 4;
    const auto path = std::filesystem::temp_directory_path() / "control_vectors_test.gguf";
    basalt::core::ModelGeometry g;
    g.n_embd = N;
    g.n_layers = L;
    m::Options o;
    o.cvec_mode = 1;
    o.cvec_files.push_back({path.string(), 2.0f});

    const auto load = [&](uint64_t cut, std::string& err) {
        fixture::write(path, {fixture::str("general.architecture", "controlvector")}, {{"direction.1", {(uint64_t) N}, 0, 1}}, cut);
        g_dir.clear();
        err.clear();
        std::string summary;
        return m::cli::load_control_vectors(o, g, summary, err);
    };
    std::string err;
    check(load(0, err) && g_dir.size() == (size_t) (N * L), "a complete file loads");
    bool scaled = g_dir.size() == (size_t) (N * L);
    for (int64_t j = 0; scaled && j < N; ++j) {
        uint8_t b[4];
        for (int k = 0; k < 4; ++k) b[k] = fixture::pattern(1, (uint64_t) (j * 4 + k));
        float v;
        std::memcpy(&v, b, 4);
        const float want = 0.0f + 2.0f * v, got = g_dir[(size_t) (N + j)];
        scaled = got == want || (got != got && want != want);
    }
    check(scaled, "its direction is scaled into its layer's row");
    for (const uint64_t cut : {4, 384, 16384}) {
        check(!load(cut, err) && g_dir.empty() && err.find("direction.1") != std::string::npos,
              ("a file " + std::to_string(cut) + " bytes short is refused, naming the tensor").c_str());
    }
    std::filesystem::remove(path);
    std::printf("control_vectors_test: %s\n", g_fail ? "FAIL" : "all passed");
    return g_fail ? 1 : 0;
}
