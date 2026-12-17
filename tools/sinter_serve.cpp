// tools/sinter_serve.cpp
// Lightweight, zero-dependency OpenAI-compatible HTTP server for Sinter (Qwen4-35B-A3B Metal 4).
// Features:
//   - Starts unloaded (~10 MB idle RSS), auto-loads model on first inference request (~4.5s)
//   - Automatically unloads and frees all ~12.8 GiB Metal UMA buffers after `--idle-seconds` (default 300s)
//   - Manual `POST /models/unload` and `GET /health`, `GET /v1/models`, `GET /props`
//   - `POST /v1/chat/completions` (streaming SSE + non-streaming) and `POST /v1/completions`
//   - Drops straight into OMP's `llama.cpp` provider discovery on `127.0.0.1:8080` (or custom port)
#include "qwen4_metal_engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

bool send_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = ::send(fd, p + sent, n - sent, 0);
        if (w <= 0) return false;
        sent += size_t(w);
    }
    return true;
}

void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string s = oss.str();
    send_all(fd, s.data(), s.size());
}

// Parse one HTTP/1.1 request (headers + Content-Length body)
bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) return false;
        raw.append(buf, size_t(r));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > (16u << 20)) return false;
    }
    const std::string hdrs = raw.substr(0, header_end);
    body = raw.substr(header_end + 4);

    // Request line
    const size_t rl_end = hdrs.find("\r\n");
    const std::string rl = hdrs.substr(0, rl_end);
    std::istringstream iss(rl);
    iss >> method >> path;
    const size_t q = path.find('?');
    if (q != std::string::npos) path.resize(q);

    // Content-Length
    size_t content_len = 0;
    size_t pos = (rl_end == std::string::npos) ? hdrs.size() : rl_end + 2;
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        if (nl == std::string::npos) nl = hdrs.size();
        const std::string line = hdrs.substr(pos, nl - pos);
        if (line.size() > 15 && ::strncasecmp(line.c_str(), "Content-Length:", 15) == 0) {
            content_len = std::strtoull(line.c_str() + 15, nullptr, 10);
        }
        pos = nl + 2;
    }
    while (body.size() < content_len) {
        const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) break;
        body.append(buf, size_t(r));
    }
    if (body.size() > content_len && content_len > 0) body.resize(content_len);
    return !method.empty();
}

// Build Qwen4 chatml prompt from OpenAI messages[] array
std::string build_chat_prompt(const basalt::core::Json& req) {
    std::ostringstream oss;
    if (const auto* msgs = req.get("messages"); msgs && msgs->is_array()) {
        for (const auto& m : msgs->items) {
            std::string role = "user";
            if (const auto* r = m.get("role"); r && r->is_string()) role = r->s;
            std::string content;
            if (const auto* c = m.get("content")) {
                if (c->is_string()) {
                    content = c->s;
                } else if (c->is_array()) {
                    for (const auto& part : c->items) {
                        if (const auto* t = part.get("text"); t && t->is_string()) content += t->s;
                    }
                }
            }
            oss << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
        }
    }
    oss << "<|im_start|>assistant\n";
    return oss.str();
}

struct ServerState {
    std::string model_path;
    std::string metallib_path;
    std::string alias = "qwen4-sinter";
    uint32_t max_seq = 131072;
    uint32_t idle_seconds = 300;

    std::mutex mu;
    basalt::metal::Qwen4MetalEngine engine;
    std::chrono::steady_clock::time_point last_used = std::chrono::steady_clock::now();

    bool ensure_loaded(std::string& err) {
        if (!engine.is_loaded()) {
            std::fprintf(stderr, "[sinter-serve] Loading %s (max_seq=%u)...\n",
                         model_path.c_str(), max_seq);
            if (!engine.load(model_path, metallib_path, max_seq, err)) return false;
        }
        last_used = std::chrono::steady_clock::now();
        return true;
    }

    void unload_now() {
        if (engine.is_loaded()) {
            std::fprintf(stderr, "[sinter-serve] Unloading model to free Metal UMA memory.\n");
            engine.unload();
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    ServerState st;
    std::string host = "127.0.0.1";
    int port = 8080;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--model" || a == "-m")             st.model_path = next();
        else if (a == "--metallib")                  st.metallib_path = next();
        else if (a == "--alias" || a == "-a")        st.alias = next();
        else if (a == "--host")                      host = next();
        else if (a == "--port" || a == "-p")         port = std::atoi(next().c_str());
        else if (a == "--ctx-size" || a == "-c")     st.max_seq = uint32_t(std::atoi(next().c_str()));
        else if (a == "--sleep-idle-seconds")        st.idle_seconds = uint32_t(std::atoi(next().c_str()));
    }
    if (st.model_path.empty() || st.metallib_path.empty()) {
        std::fprintf(stderr,
                     "Usage: sinter-serve --model <pack.basalt> --metallib <sinter.metallib> "
                     "[--alias qwen4-sinter] [--host 127.0.0.1] [--port 8080] "
                     "[--ctx-size 131072] [--sleep-idle-seconds 300]\n");
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    // Idle watcher thread: auto-deallocate all ~12.8 GiB UMA buffers after idle_seconds
    std::thread reaper([&]() {
        while (!g_stop.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (st.idle_seconds == 0) continue;
            std::lock_guard<std::mutex> lk(st.mu);
            if (st.engine.is_loaded()) {
                const auto idle = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - st.last_used).count();
                if (idle >= int64_t(st.idle_seconds)) {
                    std::fprintf(stderr, "[sinter-serve] Idle for %llds >= %us; auto-unloading.\n",
                                 (long long)idle, st.idle_seconds);
                    st.unload_now();
                }
            }
        }
    });

    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return 1; }
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 16) != 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }

    std::fprintf(stderr, "[sinter-serve] Listening on http://%s:%d (model=%s, ctx=%u, idle=%us, unloaded)\n",
                 host.c_str(), port, st.alias.c_str(), st.max_seq, st.idle_seconds);

    while (!g_stop.load()) {
        timeval tv{1, 0};
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        if (::select(sfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            ::close(cfd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            std::lock_guard<std::mutex> lk(st.mu);
            send_http(cfd, 200, "OK", "application/json",
                      st.engine.is_loaded() ? "{\"status\":\"ok\",\"loaded\":true}"
                                            : "{\"status\":\"ok\",\"loaded\":false}");
        } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
            std::lock_guard<std::mutex> lk(st.mu);
            const char* status = st.engine.is_loaded() ? "loaded" : "unloaded";
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(st.alias)
                << "\",\"object\":\"model\",\"owned_by\":\"sinter\",\"context_length\":" << st.max_seq
                << ",\"meta\":{\"n_ctx_train\":" << st.max_seq << "},\"status\":{\"value\":\"" << status << "\"}}]}";
            send_http(cfd, 200, "OK", "application/json", oss.str());
        } else if (method == "GET" && path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << st.max_seq
                << "},\"model_alias\":\"" << json_escape(st.alias) << "\"}";
            send_http(cfd, 200, "OK", "application/json", oss.str());
        } else if (method == "POST" && path == "/models/unload") {
            std::lock_guard<std::mutex> lk(st.mu);
            st.unload_now();
            send_http(cfd, 200, "OK", "application/json", "{\"success\":true}");
        } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
            basalt::core::Json req;
            std::string perr;
            if (!basalt::core::parse_json(body.data(), body.size(), req, perr)) {
                send_http(cfd, 400, "Bad Request", "application/json",
                          "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}");
                ::close(cfd);
                continue;
            }
            const bool is_chat = (path == "/v1/chat/completions");
            bool stream_sse = false;
            if (const auto* s = req.get("stream"); s && s->type == basalt::core::Json::Type::Bool) stream_sse = s->b;
            uint32_t max_tokens = 512;
            if (const auto* m = req.get("max_tokens"); m && m->is_number()) max_tokens = uint32_t(std::max<int64_t>(1, m->i64()));
            if (const auto* m = req.get("max_completion_tokens"); m && m->is_number()) max_tokens = uint32_t(std::max<int64_t>(1, m->i64()));

            std::string prompt;
            if (is_chat) {
                prompt = build_chat_prompt(req);
            } else if (const auto* p = req.get("prompt"); p && p->is_string()) {
                prompt = p->s;
            }

            std::lock_guard<std::mutex> lk(st.mu);
            std::string lerr;
            if (!st.ensure_loaded(lerr)) {
                send_http(cfd, 500, "Internal Server Error", "application/json",
                          "{\"error\":{\"message\":\"" + json_escape(lerr) + "\"}}");
                ::close(cfd);
                continue;
            }

            std::string out_text;
            basalt::metal::Qwen4MetalStats stats;
            if (!st.engine.generate(prompt, max_tokens, /*greedy=*/true, out_text, stats, lerr)) {
                send_http(cfd, 500, "Internal Server Error", "application/json",
                          "{\"error\":{\"message\":\"" + json_escape(lerr) + "\"}}");
                ::close(cfd);
                continue;
            }
            st.last_used = std::chrono::steady_clock::now();

            const double pre_tps = stats.prefill_s > 0 ? stats.prompt_tokens / stats.prefill_s : 0.0;
            const double dec_tps = (stats.decode_s > 0 && stats.gen_tokens > 1) ? (stats.gen_tokens - 1) / stats.decode_s : 0.0;

            if (stream_sse && is_chat) {
                const std::string hdr =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                send_all(cfd, hdr.data(), hdr.size());
                std::ostringstream c1;
                c1 << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\""
                   << json_escape(out_text) << "\"},\"finish_reason\":null}]}\n\n";
                const std::string s1 = c1.str();
                send_all(cfd, s1.data(), s1.size());
                std::ostringstream c2;
                c2 << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                const std::string s2 = c2.str();
                send_all(cfd, s2.data(), s2.size());
            } else if (is_chat) {
                std::ostringstream oss;
                oss << "{\"id\":\"sinter-1\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(st.alias)
                    << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(out_text) << "\"},\"finish_reason\":\"stop\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                    << ",\"completion_tokens\":" << stats.gen_tokens
                    << ",\"total_tokens\":" << (stats.prompt_tokens + stats.gen_tokens) << "},"
                    << "\"timings\":{\"prompt_n\":" << stats.prompt_tokens
                    << ",\"prompt_per_second\":" << pre_tps
                    << ",\"predicted_n\":" << stats.gen_tokens
                    << ",\"predicted_per_second\":" << dec_tps << "}}";
                send_http(cfd, 200, "OK", "application/json", oss.str());
            } else {
                std::ostringstream oss;
                oss << "{\"id\":\"sinter-1\",\"object\":\"text_completion\",\"model\":\"" << json_escape(st.alias)
                    << "\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(out_text)
                    << "\",\"finish_reason\":\"stop\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                    << ",\"completion_tokens\":" << stats.gen_tokens
                    << ",\"total_tokens\":" << (stats.prompt_tokens + stats.gen_tokens) << "},"
                    << "\"timings\":{\"prompt_n\":" << stats.prompt_tokens
                    << ",\"prompt_per_second\":" << pre_tps
                    << ",\"predicted_n\":" << stats.gen_tokens
                    << ",\"predicted_per_second\":" << dec_tps << "}}";
                send_http(cfd, 200, "OK", "application/json", oss.str());
            }
        } else {
            send_http(cfd, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
        }
        ::close(cfd);
    }

    ::close(sfd);
    reaper.join();
    st.unload_now();
    return 0;
}
