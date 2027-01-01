// tools/sinter_serve.cpp
// Lightweight, zero-dependency OpenAI-compatible HTTP server for Sinter (Qwen4-35B-A3B Metal 4).
// Features:
//   - Starts unloaded (~6 MB idle RSS), auto-loads model on first inference request (~4.5s)
//   - Automatically unloads and frees all ~12.8 GiB Metal UMA buffers after `--sleep-idle-seconds` (default 300s)
//   - Live token-by-token SSE streaming (`stream: true`) with reasoning_content (<think>...</think>) split
//   - Full sampling parameters: temperature, top_k, top_p, min_p, seed, stop sequences
//   - Qwen4 XML tool-call prompt formatting and response parsing (sinter_serve_chat.hpp)
//   - One thread per connection; generations run one at a time, the other routes answer meanwhile
//   - Drops straight into OMP's `llama.cpp` provider discovery on `127.0.0.1:8080`
#include "qwen4_metal_engine.hpp"
#include "sinter_serve_chat.hpp"
#include "basalt/platform/file.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

namespace {

using basalt::metal::Qwen4MetalStats;
using sinter::BadRequest;
using sinter::Json;
using sinter::json_text;
using sinter::json_string;

constexpr int kIoTimeoutSeconds = 30;             // a client that neither sends nor reads for this long is dropped
constexpr size_t kMaxHeaderBytes = 64u << 10;
constexpr size_t kMaxBodyBytes = 64u << 20;
constexpr int kMaxConnections = 64;

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

// ================================ HTTP ================================

bool send_all(int fd, std::string_view data) {
    while (!data.empty()) {
        const ssize_t w = ::send(fd, data.data(), data.size(), 0);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
        data.remove_prefix(size_t(w));
    }
    return true;
}

bool client_disconnected(int fd) {
    pollfd pfd{fd, POLLIN, 0};
    if (::poll(&pfd, 1, 0) <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    char b;
    return ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
}

const char* reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Content Too Large";
        case 431: return "Request Header Fields Too Large";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

void send_json(int fd, int status, const std::string& body) {
    send_all(fd, "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) +
                     "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                     "\r\nConnection: close\r\n\r\n" + body);
}

std::string error_json(int status, const std::string& message) {
    return std::string("{\"error\":{\"message\":") + json_string(message) + ",\"type\":\"" +
           (status < 500 ? "invalid_request_error" : "server_error") + "\",\"code\":" + std::to_string(status) + "}}";
}

/// A request the server refuses before it has read it all.
struct HttpError {
    int status;
    const char* message;
};

struct Request {
    std::string method, path, body;
};

/// Appends what the client sends next to `raw`: false when it closed or the server stops, HttpError when it went silent.
bool receive(int fd, std::string& raw) {
    constexpr int kSliceMs = 250;
    for (int waited = 0; waited < kIoTimeoutSeconds * 1000 && !g_stop.load(); waited += kSliceMs) {
        pollfd pfd{fd, POLLIN, 0};
        const int rc = ::poll(&pfd, 1, kSliceMs);
        if (rc == 0 || (rc < 0 && errno == EINTR)) continue;
        char buf[16384];
        const ssize_t r = rc < 0 ? -1 : ::recv(fd, buf, sizeof(buf), 0);
        if (r <= 0) return false;
        raw.append(buf, size_t(r));
        return true;
    }
    if (g_stop.load() || raw.empty()) return false;
    throw HttpError{408, "the request did not arrive in time"};
}

size_t content_length(std::string_view value) {
    value = sinter::trimmed(value);
    size_t n = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (end != value.data() + value.size() || ec == std::errc::invalid_argument)
        throw HttpError{400, "Content-Length is not a number"};
    if (ec != std::errc() || n > kMaxBodyBytes) throw HttpError{413, "the request body is too large"};
    return n;
}

/// Whether a Host header names this machine or an address: a web page can point a name of its own at the server, and
/// would then be taken for the server's own page.
bool host_allowed(std::string_view value, const std::string& own) {
    std::string host(sinter::trimmed(value));
    if (host.starts_with('[')) return host.find(']') != host.npos;   // an IPv6 address
    host.resize(std::min(host.size(), host.find(':')));
    in_addr address{};
    return ::strcasecmp(host.c_str(), "localhost") == 0 || ::strcasecmp(host.c_str(), own.c_str()) == 0 ||
           ::inet_pton(AF_INET, host.c_str(), &address) == 1;
}

/// Reads one request to the server at `own`: false when the client left before it was complete. What a web page sends
/// is refused: a browser names the page in Origin, and no page is served here.
bool read_request(int fd, const std::string& own, Request& out) {
    std::string raw;
    size_t header_end;
    while ((header_end = raw.find("\r\n\r\n")) == std::string::npos) {
        if (raw.size() > kMaxHeaderBytes) throw HttpError{431, "the request headers are too large"};
        if (!receive(fd, raw)) return false;
    }
    const std::string head = raw.substr(0, header_end + 2);
    size_t line_end = head.find("\r\n");
    const std::string_view start = std::string_view(head).substr(0, line_end);
    const size_t path_at = start.find(' ');
    if (path_at == start.npos) throw HttpError{400, "malformed request line"};
    out.method = start.substr(0, path_at);
    out.path = start.substr(path_at + 1, start.find_first_of(" ?", path_at + 1) - (path_at + 1));

    size_t length = 0;
    for (size_t at = line_end + 2; at < head.size(); at = line_end + 2) {
        line_end = head.find("\r\n", at);
        const std::string line = head.substr(at, line_end - at);
        if (::strncasecmp(line.c_str(), "Content-Length:", 15) == 0) length = content_length(std::string_view(line).substr(15));
        if (::strncasecmp(line.c_str(), "Transfer-Encoding:", 18) == 0)
            throw HttpError{411, "send the body with a Content-Length, not a Transfer-Encoding"};
        if (::strncasecmp(line.c_str(), "Origin:", 7) == 0) throw HttpError{403, "requests from web pages are not served"};
        if (::strncasecmp(line.c_str(), "Host:", 5) == 0 && !host_allowed(std::string_view(line).substr(5), own))
            throw HttpError{403, "the Host is not this server: use its address, localhost or the --host name"};
    }
    out.body = raw.substr(header_end + 4);
    while (out.body.size() < length)
        if (!receive(fd, out.body)) return false;
    out.body.resize(length);
    return true;
}

/// Refuses a request whose body may still be arriving. Closing with unread bytes would reset the connection and can
/// take the answer with it, so what is on its way is read first.
void refuse(int fd, const HttpError& e) {
    send_json(fd, e.status, error_json(e.status, e.message));
    ::shutdown(fd, SHUT_WR);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    char buf[16384];
    for (pollfd pfd{fd, POLLIN, 0}; std::chrono::steady_clock::now() < deadline && ::poll(&pfd, 1, 100) >= 0;)
        if (pfd.revents && ::recv(fd, buf, sizeof(buf), 0) <= 0) break;
}

// ================================ one completion ================================

std::string new_id(const char* prefix) {
    static const uint64_t start = (uint64_t(std::random_device{}()) << 32) | std::random_device{}();
    static std::atomic<uint64_t> count{0};
    char b[32];
    return prefix + std::string(b, std::to_chars(b, b + sizeof(b), start + count.fetch_add(1), 16).ptr);
}

/// Writes one completion, whole or as server-sent events.
class Reply {
public:
    Reply(int fd, bool chat, bool stream, const std::string& model)
        : fd_(fd), chat_(chat), stream_(stream),
          head_("{\"id\":\"" + new_id(chat ? "chatcmpl-" : "cmpl-") + "\",\"object\":\"" +
                (!chat ? "text_completion" : stream ? "chat.completion.chunk" : "chat.completion") +
                "\",\"created\":" + std::to_string(std::time(nullptr)) + ",\"model\":" + json_string(model) + ",\"choices\":[{\"index\":0,") {}

    /// Opens the event stream, once the engine has accepted the prompt. False when the client is gone.
    bool start() {
        if (!stream_ || started_) return true;
        started_ = true;
        return send_all(fd_, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                             "X-Accel-Buffering: no\r\nConnection: close\r\n\r\n") &&
               (!chat_ || delta("\"role\":\"assistant\""));
    }
    bool reasoning(const std::string& text) {
        if (stream_) return delta("\"reasoning_content\":" + json_string(text));
        reasoning_ += text;
        return true;
    }
    bool content(const std::string& text) {
        if (stream_) return chat_ ? delta("\"content\":" + json_string(text)) : event("\"text\":" + json_string(text), "null");
        content_ += text;
        return true;
    }
    bool call(const sinter::ToolCall& c) {
        const std::string index = stream_ ? "\"index\":" + std::to_string(calls_) + "," : "";
        const std::string json = "{" + index + "\"id\":\"" + new_id("call_") + "\",\"type\":\"function\",\"function\":{\"name\":" +
                                 json_string(c.name) + ",\"arguments\":" + json_string(c.arguments) + "}}";
        ++calls_;
        if (stream_) return delta("\"tool_calls\":[" + json + "]");
        calls_json_ += (calls_json_.empty() ? "" : ",") + json;
        return true;
    }
    void finish(const Qwen4MetalStats& stats) {
        const std::string reason = json_string(calls_ ? "tool_calls" : stats.finish_reason);
        const std::string usage = ",\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens) +
                                  ",\"completion_tokens\":" + std::to_string(stats.gen_tokens) +
                                  ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.gen_tokens) + "}";
        if (stream_) {
            if (start() && event(chat_ ? "\"delta\":{}" : "\"text\":\"\"", reason, usage)) send_all(fd_, "data: [DONE]\n\n");
            return;
        }
        std::string choice = "\"text\":" + json_string(content_);
        if (chat_) {
            choice = "\"message\":{\"role\":\"assistant\",\"content\":" + json_string(content_);
            if (!reasoning_.empty()) choice += ",\"reasoning_content\":" + json_string(reasoning_);
            if (calls_) choice += ",\"tool_calls\":[" + calls_json_ + "]";
            choice += "}";
        }
        const double prefill = stats.prefill_s > 0 ? stats.prompt_tokens / stats.prefill_s : 0.0;
        const double decode = stats.decode_s > 0 && stats.gen_tokens > 1 ? (stats.gen_tokens - 1) / stats.decode_s : 0.0;
        send_json(fd_, 200, head_ + choice + ",\"finish_reason\":" + reason + "}]" + usage +
                                ",\"timings\":{\"prompt_n\":" + std::to_string(stats.prompt_tokens) +
                                ",\"prompt_per_second\":" + std::to_string(prefill) +
                                ",\"predicted_n\":" + std::to_string(stats.gen_tokens) +
                                ",\"predicted_per_second\":" + std::to_string(decode) + "}}");
    }
    /// Ends the reply with an error: an HTTP status, or an event once the stream is open.
    void fail(int status, const std::string& message) {
        if (started_) send_all(fd_, "data: " + error_json(status, message) + "\n\n");
        else send_json(fd_, status, error_json(status, message));
    }

private:
    bool delta(const std::string& fields) { return event("\"delta\":{" + fields + "}", "null"); }
    bool event(const std::string& choice, const std::string& reason, const std::string& more = "") {
        return send_all(fd_, "data: " + head_ + choice + ",\"finish_reason\":" + reason + "}]" + more + "}\n\n");
    }

    int fd_;
    bool chat_;
    bool stream_;
    std::string head_;   ///< the fields every chunk repeats, up to the choice's own
    std::string reasoning_, content_, calls_json_;
    int calls_ = 0;
    bool started_ = false;
};

struct ServerState {
    std::string model_path;
    std::string metallib_path;
    std::string alias = "qwen4-local";
    std::string cache_dir;
    std::string host = "127.0.0.1";
    std::string ple_override;
    std::string ple_dtype = "bf16";
    uint32_t max_seq = 65536;
    uint32_t idle_seconds = 300;

    std::timed_mutex mu;   ///< the engine and last_used
    basalt::metal::Qwen4MetalEngine engine;
    std::chrono::steady_clock::time_point last_used = std::chrono::steady_clock::now();
    std::atomic<bool> loaded{false};   ///< the engine's state for routes that do not wait for `mu`

    void ensure_loaded() {
        if (engine.is_loaded()) return;
        std::fprintf(stderr, "[sinter-serve] Loading %s (max_seq=%u)...\n", model_path.c_str(), max_seq);
        std::string err;
        try {
            if (!cache_dir.empty()) engine.set_prefix_cache_dir(cache_dir);
            if (!ple_override.empty()) engine.set_ple_override(ple_override, ple_dtype);
            loaded = engine.load(model_path, metallib_path, max_seq, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (loaded) return;
        engine.unload();   // a load that failed part-way still holds buffers
        throw std::runtime_error(err);
    }
    void unload_now() {
        if (!engine.is_loaded()) return;
        std::fprintf(stderr, "[sinter-serve] Unloading model to free Metal UMA memory.\n");
        engine.unload();
        loaded = false;
    }
};

basalt::metal::SamplingParams sampling_of(const Json& req) {
    basalt::metal::SamplingParams sp;
    const auto number = [&](const char* key) {
        const Json* v = req.get(key);
        return v && v->is_number() ? v : nullptr;
    };
    if (const auto* v = number("temperature")) sp.temperature = float(v->num());
    if (const auto* v = number("top_k")) sp.top_k = int32_t(sinter::clamped(*v, 0, std::numeric_limits<int32_t>::max()));
    if (const auto* v = number("top_p")) sp.top_p = float(v->num());
    if (const auto* v = number("min_p")) sp.min_p = float(v->num());
    if (const auto* v = number("seed")) sp.seed = uint64_t(sinter::clamped(*v, 0, std::numeric_limits<int64_t>::max()));
    return sp;
}

uint32_t max_tokens_of(const Json& req) {
    for (const char* key : {"max_completion_tokens", "max_tokens"})
        if (const Json* v = req.get(key); v && v->is_number())
            return uint32_t(sinter::clamped(*v, 1, std::numeric_limits<uint32_t>::max()));
    return 2048;
}

void log_stats(const Qwen4MetalStats& s, bool stream) {
    std::fprintf(stderr, "[sinter-serve] %s prompt=%u (cached=%u, %.2fs, %.1f tok/s) | gen=%u (%.2fs, %.1f tok/s) | %s\n",
                 stream ? "SSE" : "JSON", s.prompt_tokens, s.cached_tokens, s.prefill_s,
                 s.prefill_s > 0 ? double(s.prompt_tokens - s.cached_tokens) / s.prefill_s : 0.0, s.gen_tokens, s.decode_s,
                 s.decode_s > 0 && s.gen_tokens > 1 ? double(s.gen_tokens - 1) / s.decode_s : 0.0, s.finish_reason.c_str());
}

void handle_completion(ServerState& st, int fd, const std::string& body, bool chat) {
    Json req;
    std::string err;
    if (!sinter::parse_all(body, req, err)) throw BadRequest(err);
    if (!req.is_object()) throw BadRequest("the request body must be a JSON object");
    sinter::ToolUse tools;
    std::string prompt;
    if (chat) {
        tools = sinter::tool_use(req);
        prompt = sinter::chat_prompt(req, tools);
    } else {
        const Json* p = req.get("prompt");
        if (!p || !p->is_string()) throw BadRequest("prompt must be a string");
        prompt = p->s;
    }
    sinter::StopFilter stops(sinter::stop_strings(req));
    const Json* stream_flag = req.get("stream");
    const bool stream = stream_flag && stream_flag->b;
    Reply reply(fd, chat, stream, st.alias);

    const auto gone = [&] { return g_stop.load() || client_disconnected(fd); };
    const auto abandon = [&] { if (g_stop.load()) reply.fail(503, "the server is shutting down"); };
    std::unique_lock<std::timed_mutex> lock(st.mu, std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(200)))
        if (gone()) return abandon();
    if (gone()) return abandon();
    st.ensure_loaded();

    sinter::ReplyParser parser(chat, tools.tools,
                               {[&](const std::string& t) { return reply.reasoning(t); },
                                [&](const std::string& t) { return reply.content(t); },
                                [&](const sinter::ToolCall& c) { return reply.call(c); }});
    parser.feed(tools.opening);
    bool cancelled = false;
    const auto is_cancelled = [&] { return cancelled = gone() || !reply.start(); };
    const auto on_token = [&](const std::string& piece, int32_t) {
        if (is_cancelled() || !parser.feed(stops.feed(piece))) {
            cancelled = true;
            return false;
        }
        return !stops.stopped();
    };
    std::string text;
    Qwen4MetalStats stats;
    bool accepted = false;
    try {
        accepted = st.engine.generate(prompt, max_tokens_of(req), sampling_of(req), text, stats, err, on_token, is_cancelled);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[sinter-serve] Generation failed: %s\n", e.what());
        st.last_used = std::chrono::steady_clock::now();
        return reply.fail(500, e.what());
    }
    st.last_used = std::chrono::steady_clock::now();
    if (!accepted) return reply.fail(400, err);
    if (cancelled) stats.finish_reason = "cancelled";
    log_stats(stats, stream);
    if (cancelled) return abandon();
    parser.feed(stops.finish());
    parser.finish();
    reply.finish(stats);
}

// ================================ routes and connections ================================

void handle_request(ServerState& st, int fd, const Request& r) {
    const std::string alias = json_string(st.alias), ctx = std::to_string(st.max_seq);
    if (r.method == "GET" && r.path == "/health") {
        send_json(fd, 200, std::string("{\"status\":\"ok\",\"loaded\":") + (st.loaded ? "true}" : "false}"));
    } else if (r.method == "GET" && (r.path == "/v1/models" || r.path == "/models")) {
        send_json(fd, 200, "{\"object\":\"list\",\"data\":[{\"id\":" + alias +
                               ",\"object\":\"model\",\"owned_by\":\"sinter\",\"context_length\":" + ctx +
                               ",\"meta\":{\"n_ctx_train\":" + ctx + "},\"status\":{\"value\":\"" +
                               (st.loaded ? "loaded" : "unloaded") + "\"}}]}");
    } else if (r.method == "GET" && r.path == "/props") {
        send_json(fd, 200, "{\"default_generation_settings\":{\"n_ctx\":" + ctx + "},\"model_alias\":" + alias + "}");
    } else if (r.method == "POST" && r.path == "/models/unload") {
        std::lock_guard<std::timed_mutex> lock(st.mu);
        st.unload_now();
        send_json(fd, 200, "{\"success\":true}");
    } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/v1/completions")) {
        handle_completion(st, fd, r.body, r.path == "/v1/chat/completions");
    } else {
        send_json(fd, 404, error_json(404, "not found"));
    }
}

void serve_connection(ServerState& st, int fd) {
    const int one = 1;
    const timeval timeout{kIoTimeoutSeconds, 0};
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    try {
        Request request;
        if (read_request(fd, st.host, request)) handle_request(st, fd, request);
    } catch (const HttpError& e) {
        refuse(fd, e);
    } catch (const BadRequest& e) {
        send_json(fd, 400, error_json(400, e.what()));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[sinter-serve] Request failed: %s\n", e.what());
        send_json(fd, 500, error_json(500, e.what()));
    }
}

/// The threads serving a connection each. `wait` returns when all are done.
class Connections {
public:
    void serve(ServerState& st, int fd) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++open_;
        }
        const auto close = [this, fd] {
            basalt::platform::close_fd(fd);
            std::lock_guard<std::mutex> lock(mu_);
            --open_;
            done_.notify_all();
        };
        try {
            if (count() > kMaxConnections) throw HttpError{503, "too many connections"};
            std::thread([&st, fd, close] {
                serve_connection(st, fd);
                close();
            }).detach();
        } catch (const HttpError& e) {
            send_json(fd, e.status, error_json(e.status, e.message));
            close();
        } catch (const std::system_error& e) {
            send_json(fd, 503, error_json(503, e.what()));
            close();
        }
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return open_ == 0; });
    }

private:
    int count() {
        std::lock_guard<std::mutex> lock(mu_);
        return open_;
    }

    std::mutex mu_;
    std::condition_variable done_;
    int open_ = 0;
};

/// A listening socket on `host` (an IPv4 address or a name), or -1 after saying why not.
int listen_on(const std::string& host, uint16_t port) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (const int rc = ::getaddrinfo(host.c_str(), nullptr, &hints, &found); rc != 0) {
        std::fprintf(stderr, "sinter-serve: --host %s: %s\n", host.c_str(), ::gai_strerror(rc));
        return -1;
    }
    sockaddr_in addr{};
    std::memcpy(&addr, found->ai_addr, sizeof(addr));
    ::freeaddrinfo(found);
    addr.sin_port = htons(port);
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    if (fd >= 0) ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (fd < 0 || ::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(fd, 64) != 0) {
        std::fprintf(stderr, "sinter-serve: cannot listen on %s:%u: %s\n", host.c_str(), port, std::strerror(errno));
        if (fd >= 0) basalt::platform::close_fd(fd);
        return -1;
    }
    return fd;
}

// ================================ command line ================================

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void parse_args(int argc, char** argv, ServerState& st, uint16_t& port) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError(a + " needs a value");
            return argv[++i];
        };
        const auto number = [&](uint32_t lo, uint32_t hi) {
            const std::string v = next();
            uint32_t n = 0;
            const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
            if (ec != std::errc() || end != v.data() + v.size() || n < lo || n > hi)
                throw UsageError(a + " " + v + " is not a whole number from " + std::to_string(lo) + " to " + std::to_string(hi));
            return n;
        };
        constexpr uint32_t kMax = std::numeric_limits<int32_t>::max();
        if (a == "--model" || a == "-m") st.model_path = next();
        else if (a == "--metallib") st.metallib_path = next();
        else if (a == "--alias" || a == "-a") st.alias = next();
        else if (a == "--host") st.host = next();
        else if (a == "--port" || a == "-p") port = uint16_t(number(1, 65535));
        else if (a == "--ctx-size" || a == "-c") st.max_seq = number(1, kMax);
        else if (a == "--sleep-idle-seconds") st.idle_seconds = number(0, kMax);
        else if (a == "--cache-dir") st.cache_dir = next();
        else if (a == "--ple-override") st.ple_override = next();
        else if (a == "--ple-dtype") st.ple_dtype = next();
        else throw UsageError("unknown option " + a);
    }
    if (st.model_path.empty() || st.metallib_path.empty()) throw UsageError("--model and --metallib are required");
    if (st.cache_dir.empty())
        if (const char* home = std::getenv("HOME")) st.cache_dir = std::string(home) + "/.cache/sinter";
}

}  // namespace

int main(int argc, char** argv) {
    ServerState st;
    uint16_t port = 8080;
    try {
        parse_args(argc, argv, st, port);
    } catch (const UsageError& e) {
        std::fprintf(stderr,
                     "sinter-serve: %s\n"
                     "Usage: sinter-serve --model <pack.basalt> --metallib <sinter.metallib> "
                     "[--alias qwen4-local] [--host 127.0.0.1] [--port 8080] "
                     "[--ctx-size 65536] [--sleep-idle-seconds 300] [--cache-dir ~/.cache/sinter]\n", e.what());
        return 1;
    }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    const int sfd = listen_on(st.host, port);
    if (sfd < 0) return 1;
    std::fprintf(stderr, "[sinter-serve] Listening on http://%s:%u (model=%s, ctx=%u, idle=%us, unloaded)\n",
                 st.host.c_str(), port, st.alias.c_str(), st.max_seq, st.idle_seconds);

    std::thread reaper([&]() {
        while (!g_stop.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            // A generation in progress is not idle: its lock is left alone.
            std::unique_lock<std::timed_mutex> lock(st.mu, std::try_to_lock);
            if (st.idle_seconds == 0 || !lock || !st.engine.is_loaded()) continue;
            const auto idle = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - st.last_used).count();
            if (idle >= int64_t(st.idle_seconds)) {
                std::fprintf(stderr, "[sinter-serve] Idle for %llds >= %us; auto-unloading.\n",
                             (long long)idle, st.idle_seconds);
                st.unload_now();
            }
        }
    });

    Connections connections;
    while (!g_stop.load()) {
        pollfd pfd{sfd, POLLIN, 0};
        if (::poll(&pfd, 1, 500) <= 0) continue;
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd >= 0) connections.serve(st, cfd);
        // Out of descriptors: the pending connection stays readable, so wait for one to close.
        else if (errno == EMFILE || errno == ENFILE) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    basalt::platform::close_fd(sfd);
    connections.wait();
    reaper.join();
    st.unload_now();
    return 0;
}
