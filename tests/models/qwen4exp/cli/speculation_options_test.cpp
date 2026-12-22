// tests/models/qwen4exp/cli/speculation_options_test.cpp - --spec against the verify rows one sequence may take.
#include "models/qwen4exp/cli/options.hpp"

#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdio>

using basalt::kernels::kVerifySegMaxT;
using basalt::models::qwen4exp::Options;
using basalt::models::qwen4exp::cli::normalize_speculation_options;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static Options with(int spec, int suffix_draft) {
    Options o;
    o.serve = true;
    o.spec = spec;
    o.suffix_draft = suffix_draft;
    return o;
}

int main() {
    for (int lookup : {0, 1})
        for (int spec = 0; spec <= 64; ++spec) {
            Options o = with(spec, lookup);
            CHECK(normalize_speculation_options(o) == (spec < 2));
            CHECK(o.spec >= 1 && o.spec <= kVerifySegMaxT);
            if (!lookup && spec >= 2) CHECK(o.spec == std::min(spec, kVerifySegMaxT));
        }
    // prompt lookup gets two rows past the drafter's window, inside the same limit
    Options o = with(4, 1);
    normalize_speculation_options(o);
    CHECK(o.spec == 6 && o.mtp_max_t == 4);
    if (g_fail) return 1;
    std::printf("speculation_options_test: ok\n");
    return 0;
}
