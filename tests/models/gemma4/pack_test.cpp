// tests/models/gemma4/pack_test.cpp - the Gemma 4 pack reader's tensor table against a synthetic pack: a tensor is read
// at its own offset inside its section, and one without a usable offset is refused at the open.
#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"
#include "models/gemma4/pack.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL: %s\n", what);
}

constexpr uint64_t kGgufBytes = 4096;

/// A dense one-layer pack whose only tensor has `offset_field` in its table row.
std::string meta_json(const std::string& offset_field) {
    return "{\"arch\":\"gemma4\",\"gguf_kv\":{"
           "\"gemma4.block_count\":1,\"gemma4.embedding_length\":128,\"gemma4.feed_forward_length\":256,"
           "\"gemma4.attention.head_count\":1,\"gemma4.attention.head_count_kv\":1,"
           "\"gemma4.attention.head_count_kv_full\":1,\"gemma4.attention.key_length\":256,"
           "\"gemma4.attention.key_length_full\":512,\"gemma4.attention.sliding_window\":1024,"
           "\"gemma4.attention.k_eq_v\":false,\"gemma4.attention.sliding_window_pattern\":[true],"
           "\"gemma4.attention.layer_norm_rms_epsilon\":1e-6,\"gemma4.rope.freq_base\":1000000.0,"
           "\"gemma4.rope.freq_base_swa\":10000.0,\"gemma4.rope.partial_rotary_factor\":1.0,"
           "\"gemma4.final_logit_softcapping\":30.0,\"gemma4.embedding_scale\":11.3,\"gemma4.image_token_id\":5,"
           "\"gemma4.context_length\":4096,\"tokenizer.ggml.tokens\":[\"a\",\"b\"]},"
           "\"tensors\":{\"output_norm.weight\":{\"type_id\":0,\"shape\":[128],\"bytes\":512" +
           offset_field + "}}}";
}

bool write_pack(const std::string& path, const std::string& meta) {
    const uint64_t gguf_at = kSectionAlign * (1 + (meta.size() + kSectionAlign - 1) / kSectionAlign);
    std::vector<uint8_t> bytes((size_t) (gguf_at + kSectionAlign), 0);
    FileHeader fh{};
    std::memcpy(fh.magic, kModelMagic, sizeof(kModelMagic));
    fh.version = kModelVersion;
    fh.n_sections = 2;
    fh.file_bytes = bytes.size();
    std::memcpy(bytes.data(), &fh, sizeof(fh));
    SectionEntry table[2]{};
    std::memcpy(table[0].name, "meta", 4);
    table[0].offset = kSectionAlign;
    table[0].bytes = meta.size();
    std::memcpy(table[1].name, "gguf", 4);
    table[1].offset = gguf_at;
    table[1].bytes = kGgufBytes;
    std::memcpy(bytes.data() + sizeof(fh), table, sizeof(table));
    std::memcpy(bytes.data() + kSectionAlign, meta.data(), meta.size());

    std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
    if (!f) return false;
    const bool wrote = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && wrote;
}

}  // namespace

int main() {
    using basalt::models::gemma4::open_pack;
    using basalt::models::gemma4::Pack;
    const std::string path =
        (std::filesystem::path(basalt::platform::temp_dir()) / "basalt_gemma4_pack_test.basalt").string();

    expect(write_pack(path, meta_json(",\"offset\":1024")), "the valid pack was written");
    {
        Pack p;
        std::string err;
        expect(open_pack(path, p, err), "the valid pack opens");
        if (!err.empty()) std::printf("      error: %s\n", err.c_str());
        const auto* t = p.find("output_norm.weight");
        const auto* sec = p.file.find("gguf");
        expect(t && sec && t->offset == sec->offset + 1024, "the tensor's offset is inside its section");
    }
    for (const char* field : {"", ",\"offset\":\"0\"", ",\"offset\":-64"}) {
        expect(write_pack(path, meta_json(field)), "the pack without a usable offset was written");
        Pack p;
        std::string err;
        expect(!open_pack(path, p, err), "a tensor without a usable offset is refused at the open");
        expect(err.find("tensor output_norm.weight has no offset") != std::string::npos, "the refusal names the tensor");
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::printf("gemma4_pack_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
