// include/basalt/prefill/expert_groups.hpp - how a second card's experts are cut into staging groups.
#pragma once

#include "basalt/prefill/peer_share.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace basalt::prefill {

/// The groups of `experts`: [first, end) runs of at most `per` experts, a new one also at an expert that starts one and
/// after the first `prepared` experts. Those were staged before the rest of the list was known: an expert that joined
/// their last group would never be staged.
inline std::vector<std::pair<size_t, size_t>> cut_groups(const std::vector<PeerShare::Expert>& experts, int per,
                                                         size_t prepared = 0) {
    std::vector<std::pair<size_t, size_t>> g;
    for (size_t i = 0; i < experts.size(); ++i)
        if (g.empty() || experts[i].group || i == prepared || i - g.back().first == (size_t) per) g.push_back({i, i + 1});
        else g.back().second = i + 1;
    return g;
}

}  // namespace basalt::prefill
