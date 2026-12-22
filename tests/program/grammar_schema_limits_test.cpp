// tests/program/grammar_schema_limits_test.cpp - grammar_schema_test cases: schemas that repeat or nest a part of
// themselves without bound are refused with a reason, and large ones within the limits are built.
#include "grammar_schema_fixture.hpp"

#include <string_view>

namespace grammar_schema_test {
namespace {

std::string repeat(std::string_view text, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += text;
    return out;
}

/// The error of a schema that is not built ("" when it is).
std::string refusal(const std::string& schema) {
    std::string err;
    return json_schema_to_gbnf(schema, err).empty() ? err : "";
}
bool says(const std::string& err, const char* what) { return err.find(what) != std::string::npos; }

/// {"$ref": a0}, where each of a0 .. a(n-1) is `before` + a $ref to the next + `after`, and a(n) is a string.
std::string chain(int n, const std::string& before, const std::string& after) {
    std::string defs;
    for (int i = 0; i < n; ++i)
        defs += "\"a" + std::to_string(i) + "\":" + before + "{\"$ref\":\"#/$defs/a" + std::to_string(i + 1) + "\"}" + after + ",";
    return "{\"$ref\":\"#/$defs/a0\",\"$defs\":{" + defs + "\"a" + std::to_string(n) + "\":{\"type\":\"string\"}}}";
}

std::string tool(const std::string& name, const std::string& parameters) {
    return "{\"name\":\"" + name + "\",\"parameters\":" + parameters + "}";
}

}  // namespace

void test_schema_limits() {
    // each level doubles what is built
    CHECK(says(refusal(repeat(R"({"type":["array","array"],"items":)", 40) + "{}" + repeat("}", 40)), "too large"));
    CHECK(says(refusal(repeat(R"({"type":["string","object"],"allOf":[)", 40) + "{}" + repeat("]}", 40)), "too large"));
    {
        std::string defs;
        for (int i = 0; i < 40; ++i) {
            const std::string next = "{\"$ref\":\"#/$defs/a" + std::to_string(i + 1) + "\"}";
            defs += "\"a" + std::to_string(i) + "\":{\"allOf\":[" + next + "," + next + "]},";
        }
        CHECK(says(refusal(R"({"$ref":"#/$defs/a0","$defs":{)" + defs + R"("a40":{"type":"object"}}})"), "too large"));
    }

    // each level recurses
    CHECK(says(refusal(chain(1000, "", "")), "too deeply"));
    CHECK(says(refusal(chain(600, R"({"type":"array","items":)", "}")), "too deeply"));
    CHECK(says(refusal(R"({"type":"object","properties":{")" + std::string(3000, 'a') + R"(":{}},"additionalProperties":true})"),
               "too deeply"));
    if (auto g = build(chain(100, R"({"type":"array","items":)", "}")); g) {
        CHECK(ok(g, repeat("[", 100) + "\"x\"" + repeat("]", 100)));
    } else {
        CHECK(false);
    }
    if (auto g = build(R"({"type":"object","properties":{")" + std::string(200, 'a') + R"(":{"type":"integer"}},"additionalProperties":true})"); g) {
        CHECK(ok(g, "{\"" + std::string(200, 'a') + "\":1}") && ok(g, "{\"" + std::string(199, 'a') + "\":\"x\"}"));
        CHECK(!pre(g, "{\"" + std::string(200, 'a') + "\":\"x"));
    } else {
        CHECK(false);
    }

    // many optional properties: any of them may be left out, the order stays
    {
        std::string props;
        for (int i = 0; i < 2000; ++i) props += (i ? ",\"p" : "\"p") + std::to_string(i) + "\":{\"type\":\"integer\"}";
        auto g = build(R"({"type":"object","properties":{)" + props + "}}");
        CHECK(g && ok(g, "{}") && ok(g, R"({"p0":1,"p1000":2,"p1999":3})") && ok(g, R"({"p1999":3})"));
        CHECK(g && !pre(g, R"({"p1999":3,"p0")"));
    }

    // a GBNF text of its own
    {
        std::string err;
        CHECK(!Grammar::parse("root ::= " + repeat("(", 100000) + "\"a\"" + repeat(")", 100000), err) &&
              says(err, "too many nested groups"));
        auto g = Grammar::parse("root ::= " + repeat("(", 200) + "\"a\"" + repeat(")", 200) + repeat(" (\"b\")", 1000), err);
        CHECK(g && ok(g, "a" + repeat("b", 1000)));
    }
}

void test_tool_limits() {
    set_test_tool_form();
    std::string err;
    const ToolGrammarOptions opt;

    // a union of itself, many times over, lists no variant
    {
        const std::string self = R"({"$ref":"#/$defs/U"})";
        const std::string u = R"({"oneOf":[)" + self + R"(],"$defs":{"U":{"oneOf":[)" + self + repeat("," + self, 19) + "]}}}";
        (void) tool_call_gbnf("[" + tool("f", u) + "]", opt, err);
    }
    // a parameter whose union branches each refer to every other
    {
        std::string branches, defs;
        for (int i = 0; i < 12; ++i) branches += "{\"$ref\":\"#/$defs/a" + std::to_string(i) + "\"},";
        for (int i = 0; i < 12; ++i)
            defs += (i ? ",\"a" : "\"a") + std::to_string(i) + "\":{\"anyOf\":[" + branches + "{\"type\":\"string\"}]}";
        const std::string p = R"({"type":"object","properties":{"p":{"$ref":"#/$defs/a0"}},"$defs":{)" + defs + "}}";
        err.clear();
        const ToolForm saved = tool_form();
        ToolForm split = saved;   // text and JSON values open differently, which splits the union
        split.param_mid_value = split.param_mid_text + "=";
        set_tool_form(split);
        CHECK(tool_call_gbnf("[" + tool("f", p) + "]", opt, err).empty() && says(err, "too large"));
        set_tool_form(saved);
    }
    // the tools of a request share one limit
    {
        std::string values = "0";
        for (int i = 1; i < 60000; ++i) values += "," + std::to_string(i);
        const std::string p = R"({"type":"object","properties":{"p":{"enum":[)" + values + "]}}}";
        err.clear();
        CHECK(!tool_call_gbnf("[" + tool("f", p) + "]", opt, err).empty());
        CHECK(tool_call_gbnf("[" + tool("f", p) + "," + tool("g", p) + "]", opt, err).empty() && says(err, "too large"));
    }
}
}  // namespace grammar_schema_test
