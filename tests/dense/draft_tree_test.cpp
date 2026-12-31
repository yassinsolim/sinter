// tests/dense/draft_tree_test.cpp - a drafted token tree on the host: its deepest path and the penalty histories of its rows.
#include "basalt/dense/draft_tree.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::dense;
using basalt::kernels::DraftTree;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

static DraftTree make_tree(const std::vector<int>& tokens, const std::vector<int>& parents) {
    DraftTree t{};
    t.n_nodes = (int) tokens.size();
    for (int i = 0; i < t.n_nodes; ++i) {
        const int p = parents[(size_t) i];
        t.tokens[i] = tokens[(size_t) i];
        t.parent[i] = p;
        t.depth[i] = p < 0 ? 0 : t.depth[p] + 1;
        t.mask[i] = (p < 0 ? 0u : t.mask[p]) | 1u << i;
        t.edge_p[i] = 1.0f / (float) (i + 1);
    }
    return t;
}

int main() {
    // 10 -> {20, 30 -> 40 -> 50}
    const DraftTree tree = make_tree({10, 20, 30, 40, 50}, {-1, 0, 0, 2, 3});
    CHECK(tree_branches(tree, 5));
    CHECK(!tree_branches(tree, 2));   // cut before the second child, the window is causal
    CHECK(deepest_node(tree) == 4);

    // a row's history ends in its own path, never in a sibling's token
    const int32_t root[4] = {1, 2, 3, 10};
    CHECK((tree_histories(tree, 5, root, 4) == std::vector<int32_t>{1, 2, 3, 10, 2, 3, 10, 20, 2, 3, 10, 30, 3, 10, 30, 40, 10, 30, 40, 50}));
    CHECK((tree_histories(tree, 3, root + 3, 1) == std::vector<int32_t>{10, 20, 30}));

    // the path keeps each node's token and chance, with a causal window's parents, depths and masks
    DraftTree path = tree;
    keep_tree_path(path, deepest_node(path));
    CHECK(path.n_nodes == 4 && !tree_branches(path, path.n_nodes));
    const int from[4] = {0, 2, 3, 4};
    for (int i = 0; i < 4; ++i) {
        CHECK(path.tokens[i] == tree.tokens[from[i]] && path.edge_p[i] == tree.edge_p[from[i]]);
        CHECK(path.parent[i] == i - 1 && path.depth[i] == i && path.mask[i] == (1u << (i + 1)) - 1);
    }

    // a full causal tree is its own path
    std::vector<int> tokens(32), parents(32);
    for (int i = 0; i < 32; ++i) {
        tokens[(size_t) i] = 100 + i;
        parents[(size_t) i] = i - 1;
    }
    DraftTree full = make_tree(tokens, parents);
    keep_tree_path(full, deepest_node(full));
    CHECK(full.n_nodes == 32 && full.tokens[31] == 131 && full.mask[31] == ~0u);

    if (g_fail) return EXIT_FAILURE;
    std::printf("draft_tree_test: ok\n");
    return EXIT_SUCCESS;
}
