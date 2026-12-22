// tests/prefill/expert_groups_test.cpp - a second card's staging groups: the ones staged before the routing is known are the
// first ones the layer runs.
#include "basalt/prefill/expert_groups.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace basalt::prefill;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    using Groups = std::vector<std::pair<size_t, size_t>>;
    constexpr int kPer = 6;
    std::vector<PeerShare::Expert> plain(14);
    CHECK((cut_groups(plain, kPer) == Groups{{0, 6}, {6, 12}, {12, 14}}));
    std::vector<PeerShare::Expert> marked = plain;
    marked[4].group = true;
    CHECK((cut_groups(marked, kPer) == Groups{{0, 4}, {4, 10}, {10, 14}}));
    // the second card's own experts are staged early, the rest of the layer's follow: at every split, and with one buffer
    // or more, the staged groups come back unchanged and every expert is in one group
    for (const auto& experts : {plain, marked})
        for (size_t known = 1; known <= experts.size(); ++known)
            for (size_t buffers = 1; buffers <= 3; ++buffers) {
                Groups staged = cut_groups({experts.begin(), experts.begin() + (std::ptrdiff_t) known}, kPer);
                if (staged.size() > buffers) staged.resize(buffers);
                const Groups run = cut_groups(experts, kPer, staged.back().second);
                CHECK(run.size() >= staged.size() && std::equal(staged.begin(), staged.end(), run.begin()));
                size_t at = 0;
                for (const auto& [first, end] : run) {
                    CHECK(first == at && end > first && end - first <= (size_t) kPer);
                    at = end;
                }
                CHECK(at == experts.size());
            }
    if (g_fail) return 1;
    std::printf("expert_groups_test: ok\n");
    return 0;
}
