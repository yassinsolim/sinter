// tools/sinter_serve.cpp
// Lightweight, zero-dependency OpenAI-compatible HTTP server for Sinter (Qwen4-35B-A3B Metal 4).
// Features:
//   - Starts unloaded (~6 MB idle RSS), auto-loads model on first inference request (~4.5s)
//   - Automatically unloads and frees all ~12.8 GiB Metal UMA buffers after `--idle-seconds` (default 300s)
//   - Live token-by-token SSE streaming (`stream: true`) with reasoning_content (<think>...</think>) split
//   - Full sampling parameters: temperature, top_k, top_p, min_p, seed, stop sequences
//   - Qwen4 XML tool-call prompt formatting (`tools[]`) and response parsing (`<tool_call><function=...>`)
//   - Drops straight into OMP's `llama.cpp` provider discovery on `127.0.0.1:8080`
#include "qwen4_metal_engine.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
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

// Re-serialize a basalt::core::Json value to JSON text (for tool parameter schemas & arguments).
std::string json_stringify(const basalt::core::Json& j) {
    using T = basalt::core::Json::Type;
    switch (j.type) {
        case T::Null:   return "null";
        case T::Bool:   return j.b ? "true" : "false";
        case T::Int:    return j.neg ? ("-" + std::to_string(j.u)) : std::to_string(j.u);
        case T::Float: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", j.f);
            return buf;
        }
        case T::String: return "\"" + json_escape(j.s) + "\"";
        case T::Array: {
            std::string out = "[";
            for (size_t i = 0; i < j.items.size(); ++i) {
                if (i) out += ",";
                out += json_stringify(j.items[i]);
            }
            out += "]";
            return out;
        }
        case T::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& [k, v] : j.members) {
                if (!first) out += ",";
                first = false;
                out += "\"" + json_escape(k) + "\":" + json_stringify(v);
            }
            out += "}";
            return out;
        }
    }
    return "null";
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

bool client_disconnected(int fd) {
    pollfd pfd{fd, POLLIN | POLLHUP | POLLERR, 0};
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLIN) {
        char b;
        const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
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

    const size_t rl_end = hdrs.find("\r\n");
    const std::string rl = hdrs.substr(0, rl_end);
    std::istringstream iss(rl);
    iss >> method >> path;
    const size_t q = path.find('?');
    if (q != std::string::npos) path.resize(q);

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

// Extract SamplingParams from OpenAI request JSON
basalt::metal::SamplingParams parse_sampling(const basalt::core::Json& req) {
    basalt::metal::SamplingParams sp;
    if (const auto* v = req.get("temperature"); v && v->is_number()) sp.temperature = float(v->num());
    if (const auto* v = req.get("top_k"); v && v->is_number())       sp.top_k = int32_t(v->i64());
    if (const auto* v = req.get("top_p"); v && v->is_number())       sp.top_p = float(v->num());
    if (const auto* v = req.get("min_p"); v && v->is_number())       sp.min_p = float(v->num());
    if (const auto* v = req.get("seed"); v && v->is_number())        sp.seed = v->u64();
    if (const auto* v = req.get("stop")) {
        if (v->is_string() && !v->s.empty()) sp.stop.push_back(v->s);
        else if (v->is_array()) {
            for (const auto& item : v->items) {
                if (item.is_string() && !item.s.empty()) sp.stop.push_back(item.s);
            }
        }
    }
    return sp;
}

// Format OpenAI `tools[]` into Qwen4's native XML tool-calling system block
std::string format_tools_block(const basalt::core::Json& tools) {
    std::ostringstream oss;
    oss << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n"
        << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools.items) {
        const auto* fn = t.get("function");
        oss << json_stringify(fn ? *fn : t) << "\n";
    }
    oss << "</tools>\n\nFor each function call, return a function call within <tool_call></tool_call> XML tags:\n"
        << "<tool_call>\n<function=function-name>\n<parameter=param-name>\nvalue\n</parameter>\n</function>\n</tool_call>";
    return oss.str();
}

// Build Qwen4 chatml prompt from OpenAI messages[] + optional tools[]
std::string build_chat_prompt(const basalt::core::Json& req) {
    std::string tools_block;
    if (const auto* tools = req.get("tools"); tools && tools->is_array() && !tools->items.empty()) {
        tools_block = format_tools_block(*tools);
    }

    std::ostringstream oss;
    bool injected_tools = false;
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
            if (role == "system" && !tools_block.empty() && !injected_tools) {
                content += tools_block;
                injected_tools = true;
            }
            if (role == "tool") {
                oss << "<|im_start|>user\n<tool_response>\n" << content << "\n</tool_response><|im_end|>\n";
                continue;
            }
            if (role == "assistant") {
                if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                    for (const auto& tc : tcs->items) {
                        const auto* fn = tc.get("function");
                        if (!fn) continue;
                        std::string fname;
                        if (const auto* n = fn->get("name"); n && n->is_string()) fname = n->s;
                        std::string args_str;
                        if (const auto* a = fn->get("arguments"); a && a->is_string()) args_str = a->s;
                        content += "\n<tool_call>\n<function=" + fname + ">\n";
                        basalt::core::Json parsed_args;
                        std::string perr;
                        if (basalt::core::parse_json(args_str.data(), args_str.size(), parsed_args, perr) &&
                            parsed_args.is_object()) {
                            for (const auto& [pk, pv] : parsed_args.members) {
                                content += "<parameter=" + pk + ">\n"
                                        + (pv.is_string() ? pv.s : json_stringify(pv))
                                        + "\n</parameter>\n";
                            }
                        }
                        content += "</function>\n</tool_call>";
                    }
                }
            }
            if (!tools_block.empty() && !injected_tools && role != "system") {
                oss << "<|im_start|>system\nYou are a helpful assistant." << tools_block << "<|im_end|>\n";
                injected_tools = true;
            }
            oss << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
        }
    }
    oss << "<|im_start|>assistant\n";
    return oss.str();
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Parse Qwen4 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` blocks
// and `<think>...</think>` reasoning blocks out of assistant output text.
void parse_assistant_output(const std::string& raw,
                            std::string& reasoning_out,
                            std::string& content_out,
                            std::vector<ParsedToolCall>& tool_calls_out) {
    std::string work = raw;
    // 1. Extract <think>...</think> if present at start
    const size_t t_open = work.find("<think>");
    if (t_open != std::string::npos) {
        const size_t t_close = work.find("</think>", t_open + 7);
        if (t_close != std::string::npos) {
            reasoning_out = work.substr(t_open + 7, t_close - (t_open + 7));
            work = work.substr(0, t_open) + work.substr(t_close + 8);
        } else {
            reasoning_out = work.substr(t_open + 7);
            work.clear();
        }
    }
    // 2. Extract <tool_call>...</tool_call> blocks
    size_t pos = 0;
    int call_idx = 0;
    while (true) {
        const size_t c_open = work.find("<tool_call>", pos);
        if (c_open == std::string::npos) {
            content_out += work.substr(pos);
            break;
        }
        content_out += work.substr(pos, c_open - pos);
        const size_t c_close = work.find("</tool_call>", c_open + 11);
        if (c_close == std::string::npos) {
            content_out += work.substr(c_open);
            break;
        }
        const std::string block = work.substr(c_open + 11, c_close - (c_open + 11));
        pos = c_close + 12;

        // Parse <function=NAME> ... </function>
        const size_t fn_pos = block.find("<function=");
        if (fn_pos == std::string::npos) continue;
        const size_t fn_gt = block.find('>', fn_pos + 10);
        if (fn_gt == std::string::npos) continue;
        const std::string fn_name = block.substr(fn_pos + 10, fn_gt - (fn_pos + 10));

        std::ostringstream args;
        args << "{";
        bool first = true;
        size_t pcur = fn_gt + 1;
        while (true) {
            const size_t p_open = block.find("<parameter=", pcur);
            if (p_open == std::string::npos) break;
            const size_t p_gt = block.find('>', p_open + 11);
            if (p_gt == std::string::npos) break;
            const std::string pname = block.substr(p_open + 11, p_gt - (p_open + 11));
            const size_t p_end = block.find("</parameter>", p_gt + 1);
            if (p_end == std::string::npos) break;
            std::string pval = block.substr(p_gt + 1, p_end - (p_gt + 1));
            // Trim single leading/trailing newline from XML parameter body
            if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
            if (!pval.empty() && pval.back() == '\n')  pval.pop_back();

            if (!first) args << ",";
            first = false;
            args << "\"" << json_escape(pname) << "\":";
            // Preserve valid JSON literals (numbers/bools/objects/arrays) when possible; otherwise quote as string
            basalt::core::Json tmp;
            std::string perr;
            if (!pval.empty() &&
                (pval[0] == '{' || pval[0] == '[' || pval == "true" || pval == "false" || pval == "null" ||
                 (pval[0] >= '0' && pval[0] <= '9') || pval[0] == '-') &&
                basalt::core::parse_json(pval.data(), pval.size(), tmp, perr)) {
                args << pval;
            } else {
                args << "\"" << json_escape(pval) << "\"";
            }
            pcur = p_end + 12;
        }
        args << "}";
        tool_calls_out.push_back({"call_sinter_" + std::to_string(++call_idx), fn_name, args.str()});
    }
    // Trim leading whitespace from content_out if reasoning or tool calls were extracted
    while (!content_out.empty() && (content_out.front() == '\n' || content_out.front() == '\r')) {
        content_out.erase(content_out.begin());
    }
}

std::string serialize_tool_calls_json(const std::vector<ParsedToolCall>& tcs) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < tcs.size(); ++i) {
        if (i) oss << ",";
        oss << "{\"id\":\"" << json_escape(tcs[i].id)
            << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tcs[i].name)
            << "\",\"arguments\":\"" << json_escape(tcs[i].arguments_json) << "\"}}";
    }
    oss << "]";
    return oss.str();
}

struct ServerState {
    std::string model_path;
    std::string metallib_path;
    std::string alias = "qwen4-local";
    std::string cache_dir;
    std::string ple_override;
    std::string ple_dtype = "bf16";
    uint32_t max_seq = 65536;
    uint32_t idle_seconds = 300;

    std::mutex mu;
    basalt::metal::Qwen4MetalEngine engine;
    std::chrono::steady_clock::time_point last_used = std::chrono::steady_clock::now();

    bool ensure_loaded(std::string& err) {
        if (!engine.is_loaded()) {
            std::fprintf(stderr, "[sinter-serve] Loading %s (max_seq=%u)...\n",
                         model_path.c_str(), max_seq);
            if (!cache_dir.empty()) engine.set_prefix_cache_dir(cache_dir);
            if (!ple_override.empty()) engine.set_ple_override(ple_override, ple_dtype);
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
        else if (a == "--cache-dir")                 st.cache_dir = next();
        else if (a == "--ple-override")              st.ple_override = next();
        else if (a == "--ple-dtype")                 st.ple_dtype = next();
    }
    if (st.cache_dir.empty()) {
        if (const char* home = std::getenv("HOME")) {
            st.cache_dir = std::string(home) + "/.cache/sinter";
        }
    }
    if (st.model_path.empty() || st.metallib_path.empty()) {
        std::fprintf(stderr,
                     "Usage: sinter-serve --model <pack.basalt> --metallib <sinter.metallib> "
                     "[--alias qwen4-local] [--host 127.0.0.1] [--port 8080] "
                     "[--ctx-size 65536] [--sleep-idle-seconds 300] [--cache-dir ~/.cache/sinter]\n");
        return 1;
    }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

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
        g_stop.store(true);
        if (reaper.joinable()) reaper.join();
        return 1;
    }
    if (::listen(sfd, 16) != 0) {
        std::perror("listen");
        ::close(sfd);
        g_stop.store(true);
        if (reaper.joinable()) reaper.join();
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
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        try {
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
            const bool has_tools = (req.get("tools") && req.get("tools")->is_array() && !req.get("tools")->items.empty());
            uint32_t max_tokens = 2048;
            if (const auto* m = req.get("max_tokens"); m && m->is_number()) max_tokens = uint32_t(std::max<int64_t>(1, m->i64()));
            if (const auto* m = req.get("max_completion_tokens"); m && m->is_number()) max_tokens = uint32_t(std::max<int64_t>(1, m->i64()));

            const auto sp = parse_sampling(req);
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

            if (stream_sse && is_chat) {
                // Live token-by-token SSE streaming!
                const std::string hdr =
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
                send_all(cfd, hdr.data(), hdr.size());

                // Initial role chunk
                {
                    std::ostringstream c0;
                    c0 << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                       << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    const std::string s0 = c0.str();
                    send_all(cfd, s0.data(), s0.size());
                }

                bool in_think = false;
                bool in_tool_call = false;
                std::string tool_buf;
                std::string pending_buf;

                auto emit_delta = [&](const char* field, const std::string& text) -> bool {
                    if (text.empty()) return true;
                    std::ostringstream ck;
                    ck << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                       << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"" << field << "\":\""
                       << json_escape(text) << "\"},\"finish_reason\":null}]}\n\n";
                    const std::string sk = ck.str();
                    return send_all(cfd, sk.data(), sk.size());
                };

                auto on_tok = [&](const std::string& piece, int32_t) -> bool {
                    if (piece == "<think>")  { in_think = true; return true; }
                    if (piece == "</think>") { in_think = false; return true; }
                    if (in_tool_call) {
                        tool_buf += piece;
                        return true;
                    }
                    if (has_tools && !in_think) {
                        pending_buf += piece;
                        const size_t tc_pos = pending_buf.find("<tool_call>");
                        if (tc_pos != std::string::npos) {
                            if (tc_pos > 0 && !emit_delta("content", pending_buf.substr(0, tc_pos))) return false;
                            tool_buf = pending_buf.substr(tc_pos);
                            pending_buf.clear();
                            in_tool_call = true;
                            return true;
                        }
                        static const std::string kTag = "<tool_call>";
                        size_t hold = 0;
                        for (size_t k = std::min(pending_buf.size(), kTag.size() - 1); k > 0; --k) {
                            if (pending_buf.compare(pending_buf.size() - k, k, kTag, 0, k) == 0) {
                                hold = k;
                                break;
                            }
                        }
                        if (pending_buf.size() > hold) {
                            const std::string flush = pending_buf.substr(0, pending_buf.size() - hold);
                            pending_buf.erase(0, pending_buf.size() - hold);
                            return emit_delta("content", flush);
                        }
                        return true;
                    }
                    return emit_delta(in_think ? "reasoning_content" : "content", piece);
                };
                auto is_cancelled = [&]() -> bool { return g_stop.load() || client_disconnected(cfd); };
                st.engine.generate(prompt, max_tokens, sp, out_text, stats, lerr, on_tok, is_cancelled);
                if (!pending_buf.empty() && stats.finish_reason != "cancelled") {
                    emit_delta("content", pending_buf);
                    pending_buf.clear();
                }
                st.last_used = std::chrono::steady_clock::now();
                std::fprintf(stderr, "[sinter-serve] SSE prompt=%u (cached=%u, %.2fs, %.1f tok/s) | gen=%u (%.2fs, %.1f tok/s) | %s\n",
                             stats.prompt_tokens, stats.cached_tokens, stats.prefill_s,
                             stats.prefill_s > 0 ? double(stats.prompt_tokens - stats.cached_tokens) / stats.prefill_s : 0.0,
                             stats.gen_tokens, stats.decode_s,
                             (stats.decode_s > 0 && stats.gen_tokens > 1) ? double(stats.gen_tokens - 1) / stats.decode_s : 0.0,
                             stats.finish_reason.c_str());
                if (stats.finish_reason == "cancelled") { ::close(cfd); continue; }
                std::string finish = stats.finish_reason;
                if (!tool_buf.empty()) {
                    std::string r_tmp, c_tmp;
                    std::vector<ParsedToolCall> tcs;
                    parse_assistant_output(tool_buf, r_tmp, c_tmp, tcs);
                    if (!tcs.empty()) {
                        finish = "tool_calls";
                        for (size_t i = 0; i < tcs.size(); ++i) {
                            std::ostringstream tc_ck;
                            tc_ck << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                                  << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << i
                                  << ",\"id\":\"" << json_escape(tcs[i].id)
                                  << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tcs[i].name)
                                  << "\",\"arguments\":\"" << json_escape(tcs[i].arguments_json) << "\"}}]},\"finish_reason\":null}]}\n\n";
                            const std::string s = tc_ck.str();
                            send_all(cfd, s.data(), s.size());
                        }
                    }
                }
                std::ostringstream cf;
                cf << "data: {\"id\":\"sinter-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                   << json_escape(st.alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                   << finish << "\"}],\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                   << ",\"completion_tokens\":" << stats.gen_tokens
                   << ",\"total_tokens\":" << (stats.prompt_tokens + stats.gen_tokens) << "}}\n\ndata: [DONE]\n\n";
                const std::string sf = cf.str();
                send_all(cfd, sf.data(), sf.size());
            } else {
                if (!st.engine.generate(prompt, max_tokens, sp, out_text, stats, lerr)) {
                    send_http(cfd, 500, "Internal Server Error", "application/json",
                              "{\"error\":{\"message\":\"" + json_escape(lerr) + "\"}}");
                    ::close(cfd);
                    continue;
                }
                st.last_used = std::chrono::steady_clock::now();

                const double pre_tps = stats.prefill_s > 0 ? stats.prompt_tokens / stats.prefill_s : 0.0;
                const double dec_tps = (stats.decode_s > 0 && stats.gen_tokens > 1) ? (stats.gen_tokens - 1) / stats.decode_s : 0.0;

                if (is_chat) {
                    std::string reasoning, content;
                    std::vector<ParsedToolCall> tcs;
                    parse_assistant_output(out_text, reasoning, content, tcs);
                    const std::string finish = tcs.empty() ? stats.finish_reason : "tool_calls";
                    std::ostringstream oss;
                    oss << "{\"id\":\"sinter-1\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(st.alias)
                        << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                        << json_escape(content) << "\"";
                    if (!reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
                    if (!tcs.empty())       oss << ",\"tool_calls\":" << serialize_tool_calls_json(tcs);
                    oss << "},\"finish_reason\":\"" << finish << "\"}],"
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
                        << "\",\"finish_reason\":\"" << stats.finish_reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
                        << ",\"completion_tokens\":" << stats.gen_tokens
                        << ",\"total_tokens\":" << (stats.prompt_tokens + stats.gen_tokens) << "},"
                        << "\"timings\":{\"prompt_n\":" << stats.prompt_tokens
                        << ",\"prompt_per_second\":" << pre_tps
                        << ",\"predicted_n\":" << stats.gen_tokens
                        << ",\"predicted_per_second\":" << dec_tps << "}}";
                    send_http(cfd, 200, "OK", "application/json", oss.str());
                }
            }
        } else {
            send_http(cfd, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
        }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[sinter-serve] Request exception: %s\n", ex.what());
            send_http(cfd, 500, "Internal Server Error", "application/json",
                      "{\"error\":{\"message\":\"" + json_escape(ex.what()) + "\"}}");
        } catch (...) {
            std::fprintf(stderr, "[sinter-serve] Unknown request exception\n");
            send_http(cfd, 500, "Internal Server Error", "application/json",
                      "{\"error\":{\"message\":\"internal error\"}}");
        }
        ::close(cfd);
    }
    ::close(sfd);
    reaper.join();
    st.unload_now();
    return 0;
}
