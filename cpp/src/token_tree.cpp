#include "specdec/token_tree.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace specdec {

void TokenTree::begin(int cache_len) {
  base_ = cache_len;
  parents_.clear();
  depth_.clear();
}

TokenTree::Layout TokenTree::layout(std::span<const int> parents) const {
  if (!is_open()) throw std::logic_error("TokenTree::layout: no open tree");
  const int existing = size();
  for (size_t i = 0; i < parents.size(); ++i)
    if (parents[i] < -1 || parents[i] >= existing + static_cast<int>(i))
      throw std::invalid_argument("forward_tree: parent of node " + std::to_string(existing + i) +
                                  " must be -1 or an earlier node");

  // Parents and depths of the whole tree as it will be, new nodes included.
  std::vector<int> all_parents = parents_, all_depth = depth_;
  Layout out;
  out.offsets.push_back(0);
  for (int p : parents) {
    const int node = static_cast<int>(all_parents.size());
    all_parents.push_back(p);
    all_depth.push_back(p < 0 ? 0 : all_depth[p] + 1);
    out.positions.push_back(base_ + all_depth[node]);
    // Walk up to the root, then reverse: ancestors first, ascending rows.
    const size_t first = out.rows.size();
    for (int a = node; a >= 0; a = all_parents[a]) out.rows.push_back(base_ + a);
    std::reverse(out.rows.begin() + static_cast<std::ptrdiff_t>(first), out.rows.end());
    out.offsets.push_back(static_cast<int>(out.rows.size()));
  }
  return out;
}

void TokenTree::add(std::span<const int> parents) {
  for (int p : parents) {
    parents_.push_back(p);
    depth_.push_back(p < 0 ? 0 : depth_[p] + 1);
  }
}

void TokenTree::check_path(std::span<const int> path) const {
  if (!is_open()) throw std::runtime_error("keep_tree_path: no open tree");
  for (size_t d = 0; d < path.size(); ++d) {
    const int expected_parent = d == 0 ? -1 : path[d - 1];
    if (path[d] < 0 || path[d] >= size() || parents_[path[d]] != expected_parent)
      throw std::invalid_argument("keep_tree_path: not a root-to-node path of the open tree");
  }
}

}  // namespace specdec
