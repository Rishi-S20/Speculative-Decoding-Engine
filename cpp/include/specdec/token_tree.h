// Host-side bookkeeping for an open token tree (the tree API in model.h).
//
// Backend-independent: it checks parents and paths, and works out where each
// new node goes and what it may attend to. The CPU and CUDA backends both use
// it, so they agree on tree semantics by construction.
//
// Nodes are numbered 0, 1, 2, ... in the order they are added; node i lives in
// cache row base() + i and sits at position base() + depth(i). It attends to
// every cache row before base() plus the rows of its ancestors and itself.
#pragma once

#include <span>
#include <vector>

namespace specdec {

class TokenTree {
 public:
  // Where a batch of new nodes goes and what each one may attend to.
  struct Layout {
    std::vector<int> positions;  // RoPE position of each new node
    // CSR form of the tree rows (cache rows >= base) node i attends to,
    // ancestors first, itself last: rows[offsets[i] .. offsets[i + 1]).
    std::vector<int> offsets;
    std::vector<int> rows;
  };

  bool is_open() const { return base_ >= 0; }
  int base() const { return base_; }
  int size() const { return static_cast<int>(parents_.size()); }

  // Opens an empty tree whose nodes will hang off the `cache_len` cached tokens.
  void begin(int cache_len);
  void close() { base_ = -1; }

  // Layout for new nodes with these parents (indices into the whole tree,
  // this batch included; -1 for a root). Throws std::invalid_argument if a
  // parent is not an earlier node. Does not change the tree.
  Layout layout(std::span<const int> parents) const;
  // Records the new nodes; call after the backend has run them.
  void add(std::span<const int> parents);

  // Throws std::invalid_argument unless `path` (node indices, root first) is
  // a root-to-node path of this tree. An empty path is valid.
  void check_path(std::span<const int> path) const;

 private:
  int base_ = -1;
  std::vector<int> parents_, depth_;
};

}  // namespace specdec
