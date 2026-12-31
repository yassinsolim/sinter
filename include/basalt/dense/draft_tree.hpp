// include/basalt/dense/draft_tree.hpp - the host's view of a drafted token tree: its shape, its deepest path, and the
// penalty histories of its rows.
#pragma once

#include "basalt/kernels/dense_ops.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::dense {

/// Whether one of the first `rows` nodes does not extend the node before it. A tree that never branches is the ordinary
/// causal window.
inline bool tree_branches(const kernels::DraftTree& t, int rows) {
    for (int i = 1; i < rows; ++i)
        if (t.parent[i] != i - 1) return true;
    return false;
}

/// The first of the deepest nodes.
inline int deepest_node(const kernels::DraftTree& t) {
    int leaf = 0;
    for (int i = 1; i < t.n_nodes; ++i)
        if (t.depth[i] > t.depth[leaf]) leaf = i;
    return leaf;
}

/// Reduce the tree to the path from its root to `leaf`: node i of the result is that path's node at depth i.
inline void keep_tree_path(kernels::DraftTree& t, int leaf) {
    const int length = t.depth[leaf] + 1;
    int path[32];
    for (int i = length - 1, u = leaf; i >= 0; --i, u = t.parent[u]) path[i] = u;
    for (int i = 0; i < length; ++i) {   // path[i] >= i, so a node is read before it is overwritten
        t.tokens[i] = t.tokens[path[i]];
        t.edge_p[i] = t.edge_p[path[i]];
    }
    for (int i = 0; i < length; ++i) {
        t.parent[i] = i - 1;
        t.depth[i] = i;
        t.mask[i] = i == 31 ? ~0u : (1u << (i + 1)) - 1;
    }
    t.n_nodes = length;
}

/// Each row's `h` tokens of repetition-penalty history: row 0's from the caller, every other row's its parent's with the
/// row's own token appended.
inline std::vector<int32_t> tree_histories(const kernels::DraftTree& t, int rows, const int32_t* root, int h) {
    std::vector<int32_t> out((size_t) rows * h);
    std::copy_n(root, h, out.data());
    for (int i = 1; i < rows; ++i) {
        const int32_t* parent = out.data() + (size_t) t.parent[i] * h;
        int32_t* row = out.data() + (size_t) i * h;
        std::copy_n(parent + 1, h - 1, row);
        row[h - 1] = t.tokens[i];
    }
    return out;
}

}  // namespace basalt::dense
