// The text side of sinter-serve: an OpenAI request as the model's prompt, and the model's reply as reasoning, content
// and tool calls. No sockets and no engine.
#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sinter {

using basalt::core::Json;

/// A request the client has to change (HTTP 400).
struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ================================ JSON and UTF-8 text ================================

/// The length of the UTF-8 character at the start of `s`: 0 when the bytes are not one, -1 when more bytes may finish it.
inline int utf8_length(std::string_view s) {
    const auto at = [&](size_t i) { return uint8_t(s[i]); };
    const uint8_t c = at(0);
    if (c < 0x80) return 1;
    const int n = c >= 0xC2 && c <= 0xDF ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
    if (n == 0) return 0;
    // The second byte's range excludes overlong forms, surrogates and code points past U+10FFFF.
    const uint8_t lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
    const uint8_t hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    for (int i = 1; i < n; ++i) {
        if (size_t(i) == s.size()) return -1;
        if (at(size_t(i)) < (i == 1 ? lo : 0x80) || at(size_t(i)) > (i == 1 ? hi : 0xBF)) return 0;
    }
    return n;
}

/// How many bytes at the end of `s` are the start of a character the next token may finish.
inline size_t unfinished_utf8(std::string_view s) {
    for (size_t n = 1; n <= std::min<size_t>(3, s.size()); ++n) {
        const uint8_t c = uint8_t(s[s.size() - n]);
        if ((c & 0xC0) != 0x80) return c >= 0xC0 && utf8_length(s.substr(s.size() - n)) == -1 ? n : 0;
    }
    return 0;
}

/// `s` as a JSON string. Bytes that are not UTF-8, and a character `s` ends inside, become U+FFFD.
inline std::string json_string(std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out = "\"";
    out.reserve(s.size() + 8);
    while (!s.empty()) {
        const int n = utf8_length(s);
        const char c = s[0];
        if (n <= 0) out += "\xEF\xBF\xBD";
        else if (c == '"' || c == '\\') (out += '\\') += c;
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (uint8_t(c) < 0x20) ((out += "\\u00") += kHex[c >> 4]) += kHex[c & 15];
        else out += s.substr(0, size_t(n));
        s.remove_prefix(n < 0 ? s.size() : size_t(std::max(n, 1)));
    }
    return out += '"';
}

inline std::string json_text(const Json& j) {
    switch (j.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return j.b ? "true" : "false";
        case Json::Type::Int: return (j.neg ? "-" : "") + std::to_string(j.u);
        case Json::Type::Float: {
            if (!std::isfinite(j.f)) return j.f < 0 ? "-1e999" : "1e999";   // read back as the same value
            char b[32];
            return {b, std::to_chars(b, b + sizeof(b), j.f).ptr};
        }
        case Json::Type::String: return json_string(j.s);
        case Json::Type::Array: {
            std::string out = "[";
            for (const auto& v : j.items) out += (out.size() > 1 ? "," : "") + json_text(v);
            return out + "]";
        }
        case Json::Type::Object: {
            std::string out = "{";
            for (const auto& [k, v] : j.members) out += (out.size() > 1 ? "," : "") + json_string(k) + ":" + json_text(v);
            return out + "}";
        }
    }
    return "null";
}

/// Parses client or model text with every array item kept.
inline bool parse_all(const std::string& text, Json& out, std::string& err) {
    return basalt::core::parse_json(text.data(), text.size(), out, err, std::numeric_limits<size_t>::max());
}

/// `key` of `j`, with a JSON null read as absent.
inline const Json* given(const Json& j, const char* key) {
    const Json* v = j.get(key);
    return v && v->type != Json::Type::Null ? v : nullptr;
}

/// A JSON number as an integer in [lo, hi].
inline int64_t clamped(const Json& v, int64_t lo, int64_t hi) {
    const double d = v.num();
    if (!(d > double(lo))) return lo;
    return d >= double(hi) ? hi : v.i64();
}

inline std::string_view trimmed(std::string_view s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    return a == s.npos ? std::string_view() : s.substr(a, s.find_last_not_of(" \t\r\n") + 1 - a);
}

// ================================ request -> prompt ================================

inline const Json& tool_function(const Json& tool) {
    const Json* fn = tool.get("function");
    return fn ? *fn : tool;
}

inline std::string string_of(const Json& j, const char* key) {
    const Json* v = j.get(key);
    return v && v->is_string() ? v->s : std::string();
}

/// The tools the reply may call and the text it has to open with.
struct ToolUse {
    const Json* tools = nullptr;   ///< nullptr when the reply may not call any
    std::string opening;           ///< the start of the call `tool_choice` demands
};

inline ToolUse tool_use(const Json& req) {
    ToolUse use;
    if (const Json* tools = given(req, "tools")) {
        if (!tools->is_array()) throw BadRequest("tools must be an array");
        for (const auto& t : tools->items)
            if (string_of(tool_function(t), "name").empty()) throw BadRequest("each tool needs a function with a name");
        if (!tools->items.empty()) use.tools = tools;
    }
    const Json* choice = given(req, "tool_choice");
    if (!choice || (choice->is_string() && choice->s == "auto")) return use;
    if (choice->is_string() && choice->s == "none") return {};
    if (choice->is_string() && choice->s == "required") {
        if (!use.tools) throw BadRequest("tool_choice 'required' needs tools");
        use.opening = "<tool_call>\n";
        return use;
    }
    const std::string name = string_of(tool_function(*choice), "name");
    if (name.empty()) throw BadRequest("tool_choice must be 'auto', 'none', 'required' or a function's name");
    if (!use.tools || std::none_of(use.tools->items.begin(), use.tools->items.end(),
                                   [&](const Json& t) { return string_of(tool_function(t), "name") == name; }))
        throw BadRequest("tool_choice names '" + name + "', which is not in tools");
    use.opening = "<tool_call>\n<function=" + name + ">\n";
    return use;
}

inline std::string tools_block(const Json& tools) {
    std::string out =
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& t : tools.items) out += json_text(tool_function(t)) + "\n";
    return out +
           "</tools>\n\nFor each function call, return a function call within <tool_call></tool_call> XML tags:\n"
           "<tool_call>\n<function=function-name>\n<parameter=param-name>\nvalue\n</parameter>\n</function>\n</tool_call>";
}

inline std::string message_text(const Json& message) {
    const Json* content = given(message, "content");
    if (!content) return "";
    if (content->is_string()) return content->s;
    if (!content->is_array()) throw BadRequest("message content must be a string or an array of parts");
    std::string out;
    for (const auto& part : content->items) {
        const Json* text = part.get("text");
        if (!text || !text->is_string())
            throw BadRequest("content parts of type '" + string_of(part, "type") + "' are not supported (text is)");
        out += text->s;
    }
    return out;
}

/// An assistant message's tool calls in the form the model writes them.
inline std::string call_history(const Json& calls, bool after_text) {
    std::string out;
    for (const auto& call : calls.items) {
        const Json& fn = tool_function(call);
        out += out.empty() ? (after_text ? "\n\n" : "") : "\n";
        out += "<tool_call>\n<function=" + string_of(fn, "name") + ">\n";
        Json parsed;
        std::string err;
        const Json* args = fn.get("arguments");
        if (args && args->is_string() && parse_all(args->s, parsed, err)) args = &parsed;
        if (args && args->is_object())
            for (const auto& [k, v] : args->members)
                out += "<parameter=" + k + ">\n" + (v.is_string() ? v.s : json_text(v)) + "\n</parameter>\n";
        out += "</function>\n</tool_call>";
    }
    return out;
}

/// The ChatML prompt of a chat request, up to where the reply starts.
inline std::string chat_prompt(const Json& req, const ToolUse& use) {
    const Json* messages = given(req, "messages");
    if (!messages || !messages->is_array() || messages->items.empty()) throw BadRequest("messages must be a non-empty array");
    std::string tools = use.tools ? tools_block(*use.tools) : "";
    std::string out, last;
    for (const auto& m : messages->items) {
        std::string role = string_of(m, "role");
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool")
            throw BadRequest("message role must be system, developer, user, assistant or tool");
        std::string text = message_text(m);
        if (!tools.empty()) {
            if (role == "system") text += tools;
            else out += "<|im_start|>system\nYou are a helpful assistant." + tools + "<|im_end|>\n";
            tools.clear();
        }
        // Tool results in a row are one user turn.
        if (last == "tool" && role != "tool") out += "<|im_end|>\n";
        if (role == "tool") {
            if (last != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n" + text + "\n</tool_response>";
        } else {
            if (const Json* calls = m.get("tool_calls"); calls && role == "assistant") text += call_history(*calls, !text.empty());
            out += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
        }
        last = role;
    }
    if (last == "tool") out += "<|im_end|>\n";
    return out + "<|im_start|>assistant\n" + use.opening;
}

/// The `stop` strings of a request.
inline std::vector<std::string> stop_strings(const Json& req) {
    const Json* stop = given(req, "stop");
    if (!stop) return {};
    const std::vector<Json> one{*stop};
    std::vector<std::string> out;
    for (const auto& s : stop->is_array() ? stop->items : one) {
        if (!s.is_string()) throw BadRequest("stop must be a string or an array of strings");
        if (!s.s.empty()) out.push_back(s.s);
    }
    return out;
}

// ================================ reply -> reasoning, content, tool calls ================================

/// How much of the end of `s` is the start of `tag`.
inline size_t partial_tag(std::string_view s, std::string_view tag) {
    for (size_t n = std::min(s.size(), tag.size() - 1); n > 0; --n)
        if (s.substr(s.size() - n) == tag.substr(0, n)) return n;
    return 0;
}

/// Cuts a reply at the first stop string and holds back text that may turn out to be the start of one.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    /// The text that is certain once `piece` has arrived. Nothing follows once `stopped()`.
    std::string feed(std::string_view piece) {
        held_ += piece;
        size_t cut = std::string::npos, hold = 0;
        for (const auto& s : stops_) {
            cut = std::min(cut, held_.find(s));
            hold = std::max(hold, partial_tag(held_, s));
        }
        stopped_ = cut != std::string::npos;
        std::string out = held_.substr(0, stopped_ ? cut : held_.size() - hold);
        held_.erase(0, stopped_ ? held_.size() : out.size());
        return out;
    }
    bool stopped() const { return stopped_; }
    /// The text held back when the reply ends without a stop string.
    std::string finish() { return std::exchange(held_, {}); }

private:
    std::vector<std::string> stops_;
    std::string held_;
    bool stopped_ = false;
};

struct ToolCall {
    std::string name;
    std::string arguments;   ///< a JSON object
};

/// Where a reply's parts go, in order. Each returns false to end the reply.
struct ReplySink {
    std::function<bool(const std::string&)> reasoning;
    std::function<bool(const std::string&)> content;
    std::function<bool(const ToolCall&)> call;
};

/// Splits a reply as it arrives: `<think>` opens the reasoning only at the start, and `<tool_call>` a call only when the
/// request has tools. A call that is cut short or is not in the model's format is content.
class ReplyParser {
public:
    /// `chat` false passes everything on as content.
    ReplyParser(bool chat, const Json* tools, ReplySink sink)
        : tools_(tools), sink_(std::move(sink)), state_(chat ? State::Start : State::Content) {}

    bool feed(std::string_view text) {
        buf_ += text;
        while (alive_ && step()) {}
        return alive_;
    }

    bool finish() {
        if (state_ == State::Call) buf_.insert(0, kCallOpen);
        if (state_ == State::Think) emit(sink_.reasoning, buf_.size());
        else emit(sink_.content, buf_.size());
        return alive_;
    }

private:
    enum class State { Start, Think, Content, Call };
    enum class Block { Call, Unfinished, Malformed };
    static constexpr std::string_view kThinkOpen = "<think>", kThinkClose = "</think>";
    static constexpr std::string_view kCallOpen = "<tool_call>", kCallClose = "</tool_call>";
    static constexpr std::string_view kFunction = "<function=", kFunctionClose = "</function>";
    static constexpr std::string_view kParameter = "<parameter=", kParameterClose = "</parameter>";

    /// Passes on the first `n` buffered bytes.
    void emit(const std::function<bool(const std::string&)>& to, size_t n) {
        if (n > 0 && alive_) alive_ = to(buf_.substr(0, n));
        buf_.erase(0, n);
    }

    /// Passes text on up to `tag` and takes the tag out: true when it was there.
    bool emit_until(const std::function<bool(const std::string&)>& to, std::string_view tag) {
        const size_t at = tag.empty() ? std::string::npos : buf_.find(tag);
        if (at == std::string::npos) {
            const size_t partial = tag.empty() ? 0 : partial_tag(buf_, tag);
            emit(to, buf_.size() - std::max(partial, unfinished_utf8(buf_)));
            return false;
        }
        emit(to, at);
        buf_.erase(0, tag.size());
        return true;
    }

    /// Takes one part off the buffer: false when it needs more text.
    bool step() {
        switch (state_) {
            case State::Start:
                buf_.erase(0, std::min(buf_.find_first_not_of("\r\n"), buf_.size()));
                if (buf_.empty()) return false;
                if (!thought_ && buf_.size() < kThinkOpen.size() && kThinkOpen.starts_with(buf_)) return false;
                state_ = State::Content;
                if (!thought_ && buf_.starts_with(kThinkOpen)) {
                    buf_.erase(0, kThinkOpen.size());
                    state_ = State::Think;
                }
                thought_ = true;
                return true;
            case State::Think:
                if (!emit_until(sink_.reasoning, kThinkClose)) return false;
                state_ = State::Start;
                return true;
            case State::Content:
                if (!emit_until(sink_.content, tools_ ? kCallOpen : std::string_view())) return false;
                state_ = State::Call;
                scan_ = 0;
                return true;
            case State::Call: return step_call();
        }
        return false;
    }

    bool step_call() {
        const size_t close = buf_.find(kCallClose, scan_);
        if (close == std::string::npos) {
            scan_ = buf_.size() - std::min(buf_.size(), kCallClose.size() - 1);
            return false;
        }
        scan_ = close + kCallClose.size();
        ToolCall call;
        switch (parse_call(std::string_view(buf_).substr(0, close), call)) {
            case Block::Unfinished: return true;   // the closing tag was part of a value
            case Block::Call:
                alive_ = sink_.call(call);
                buf_.erase(0, scan_);
                state_ = State::Start;
                return true;
            case Block::Malformed:
                buf_.insert(0, kCallOpen);
                emit(sink_.content, scan_ + kCallOpen.size());
                state_ = State::Content;
                return true;
        }
        return false;
    }

    Block parse_call(std::string_view s, ToolCall& call) const {
        s = trimmed(s);
        if (!s.starts_with(kFunction)) return Block::Malformed;
        if (s.ends_with(kFunctionClose)) s.remove_suffix(kFunctionClose.size());
        else if (!s.ends_with(kParameterClose)) return Block::Unfinished;
        const size_t name_end = s.find('>');
        if (name_end == s.npos || name_end == kFunction.size()) return Block::Malformed;
        call.name = s.substr(kFunction.size(), name_end - kFunction.size());
        call.arguments = "{";
        for (s = trimmed(s.substr(name_end + 1)); !s.empty();) {
            const size_t key_end = s.find('>');
            if (!s.starts_with(kParameter) || key_end == s.npos) return Block::Malformed;
            const std::string key(s.substr(kParameter.size(), key_end - kParameter.size()));
            s.remove_prefix(key_end + 1);
            // A value ends at the closing tag that another parameter or the end of the call follows.
            std::string_view rest;
            size_t end = s.find(kParameterClose);
            for (; end != s.npos; end = s.find(kParameterClose, end + 1)) {
                rest = trimmed(s.substr(end + kParameterClose.size()));
                if (rest.empty() || rest.starts_with(kParameter)) break;
            }
            if (end == s.npos) return Block::Unfinished;
            std::string_view value = s.substr(0, end);
            if (value.starts_with('\n')) value.remove_prefix(1);
            if (value.ends_with('\n')) value.remove_suffix(1);
            call.arguments += (call.arguments.size() > 1 ? "," : "") + json_string(key) + ":" +
                              argument(std::string(value), parameter_kinds(call.name, key));
            s = rest;
        }
        call.arguments += "}";
        return Block::Call;
    }

    enum Kinds : unsigned { kText = 1, kNull = 2, kOther = 4 };

    /// The kinds of value a function declares for a parameter; 0 when it declares none.
    unsigned parameter_kinds(const std::string& function, const std::string& key) const {
        for (const auto& t : tools_->items) {
            const Json& fn = tool_function(t);
            if (string_of(fn, "name") != function) continue;
            const Json* params = fn.get("parameters");
            const Json* properties = params ? params->get("properties") : nullptr;
            const Json* schema = properties ? properties->get(key) : nullptr;
            return schema ? kinds(*schema, *params, 0) : 0;
        }
        return 0;
    }

    /// `root` is what a "#/..." reference starts from; `depth` ends a reference that leads back to itself.
    static unsigned kinds(const Json& schema, const Json& root, int depth) {
        if (depth > 16) return 0;
        if (const std::string ref = string_of(schema, "$ref"); ref.starts_with("#/")) {
            const Json* target = &root;
            for (size_t at = 1; target && at < ref.size();) {
                const size_t end = std::min(ref.find('/', at + 1), ref.size());
                target = target->get(ref.substr(at + 1, end - at - 1));
                at = end;
            }
            return target ? kinds(*target, root, depth + 1) : 0;
        }
        const auto of_value = [](const Json& v) {
            return v.is_string() ? kText : v.type == Json::Type::Null ? kNull : kOther;
        };
        const auto of_type = [](const Json& t) { return t.s == "string" ? kText : t.s == "null" ? kNull : kOther; };
        unsigned k = 0;
        if (const Json* values = schema.get("enum")) {
            for (const auto& v : values->items) k |= of_value(v);
        } else if (const Json* value = schema.get("const")) {
            k = of_value(*value);
        } else if (const Json* type = schema.get("type")) {
            if (!type->is_array()) return of_type(*type);
            for (const auto& t : type->items) k |= of_type(t);
            if (k & kText) k &= ~unsigned(kOther);   // any value fits a type list that names string
        } else {
            for (const char* key : {"anyOf", "oneOf", "allOf"})
                if (const Json* of = schema.get(key))
                    for (const auto& s : of->items) k |= kinds(s, root, depth + 1);
        }
        return k;
    }

    /// A parameter's text as JSON: text where the schema declares a string, else the JSON value it spells, else text.
    static std::string argument(const std::string& value, unsigned declared) {
        if ((declared & kText) && !(declared & kOther))
            return (declared & kNull) && trimmed(value) == "null" ? "null" : json_string(value);
        Json v;
        std::string err;
        if (!parse_all(value, v, err)) return json_string(value);
        if (v.is_number()) {
            std::string_view digits = trimmed(value);
            if (digits.starts_with('-')) digits.remove_prefix(1);
            const bool padded = digits.size() > 1 && digits[0] == '0' && digits[1] >= '0' && digits[1] <= '9';
            if (padded || !std::isfinite(v.num())) return json_string(value);   // an identifier, not a number
        }
        return json_text(v);
    }

    const Json* tools_;
    ReplySink sink_;
    State state_;
    std::string buf_;
    size_t scan_ = 0;        ///< Call: where the search for the closing tag goes on
    bool thought_ = false;   ///< the reply is past the only place reasoning may open
    bool alive_ = true;
};

}  // namespace sinter
