// A Qwen4MetalEngine with no GPU behind it, so tools/test_sinter_serve.py can run the real server on any POSIX host.
// The model file is a JSON script, read again for every request:
//   pieces         the tokens to produce, each as hex bytes, space-separated (a piece may split a UTF-8 character)
//   piece_ms       the time one token takes
//   prefill_ms     the time the prompt takes, cancellation polled every 10 ms
//   error          generate() refuses the prompt with this text
//   throw_at       generate() throws before this token
//   load_error     load() fails with this text after it took its memory
// What the server did is appended to <model file>.log, one event a line.
#include "qwen4_metal_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace basalt::metal {

struct MetalBuffer::Impl {};
MetalBuffer::MetalBuffer() noexcept = default;
MetalBuffer::~MetalBuffer() = default;
struct MetalPipeline::Impl {};
MetalPipeline::MetalPipeline() noexcept = default;
MetalPipeline::~MetalPipeline() = default;
struct MetalStream::Impl {};
MetalStream::~MetalStream() = default;
struct MetalDevice::Impl {};
MetalDevice::~MetalDevice() = default;

namespace {

std::string g_script_path;

core::Json script() {
    std::ifstream in(g_script_path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    core::Json j;
    std::string err;
    if (!core::parse_json(text.str().data(), text.str().size(), j, err)) throw std::runtime_error("stub script: " + err);
    return j;
}

std::string text_of(const core::Json& j, const char* key) {
    const auto* v = j.get(key);
    return v ? v->s : std::string();
}

int64_t int_of(const core::Json& j, const char* key, int64_t fallback) {
    const auto* v = j.get(key);
    return v ? v->i64() : fallback;
}

void event(const std::string& line) {
    std::ofstream(g_script_path + ".log", std::ios::app | std::ios::binary) << line << "\n";
}

std::string to_hex(const std::string& s) {
    std::string out;
    char b[3];
    for (const unsigned char c : s) {
        std::snprintf(b, sizeof(b), "%02x", c);
        out += b;
    }
    return out;
}

std::string from_hex(const std::string& h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out += char(std::stoi(h.substr(i, 2), nullptr, 16));
    return out;
}

void sleep_ms(int64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

}  // namespace

Qwen4MetalEngine::~Qwen4MetalEngine() = default;

void Qwen4MetalEngine::unload() {
    event("unload");
    loaded_ = false;
}

bool Qwen4MetalEngine::load(const std::string& path, const std::string&, uint32_t, std::string& err) {
    g_script_path = path;
    event("load");
    err = text_of(script(), "load_error");
    loaded_ = err.empty();
    return loaded_;
}

bool Qwen4MetalEngine::generate(const std::string& prompt, uint32_t max_tokens, const SamplingParams& sp,
                                std::string& output_text, Qwen4MetalStats& stats, std::string& err,
                                const TokenCallback& on_token, const CancelCallback& is_cancelled) {
    const core::Json s = script();
    event("prompt " + to_hex(prompt));
    event("max_tokens " + std::to_string(max_tokens));
    event("seed " + std::to_string(sp.seed));
    err = text_of(s, "error");
    if (!err.empty()) return false;

    stats = Qwen4MetalStats{};
    stats.prompt_tokens = 7;
    stats.finish_reason = "length";
    for (int64_t left = int_of(s, "prefill_ms", 10); left > 0; left -= 10) {
        if (is_cancelled && is_cancelled()) {
            stats.finish_reason = "cancelled";
            event("end cancelled 0");
            return true;
        }
        sleep_ms(10);
    }

    const int64_t throw_at = int_of(s, "throw_at", -1);
    std::istringstream pieces(text_of(s, "pieces"));
    std::string hex;
    while (stats.gen_tokens < max_tokens) {
        if (int64_t(stats.gen_tokens) == throw_at) throw std::runtime_error("stub GPU fault");
        if (!(pieces >> hex)) {
            stats.finish_reason = "stop";
            break;
        }
        const std::string piece = from_hex(hex);
        output_text += piece;
        ++stats.gen_tokens;
        if (on_token && !on_token(piece, 1)) {
            stats.finish_reason = "stop";
            break;
        }
        sleep_ms(int_of(s, "piece_ms", 0));
    }
    event("end " + stats.finish_reason + " " + std::to_string(stats.gen_tokens));
    return true;
}

}  // namespace basalt::metal
