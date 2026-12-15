// The interface every model backend implements (CpuModel, CudaModel).
//
// A Model owns its weights AND its KV cache. The cache holds the keys and
// values of every token already fed, so each forward() call only processes
// the new tokens. The speculative loop relies on two properties:
//
//  * forward() accepts several new tokens at once and returns logits for each
//    of them (the target verifies γ drafts in a single pass);
//  * truncate_cache() forgets the newest tokens (rolling back rejected
//    drafts).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <span>
#include <vector>

#include "specdec/config.h"

namespace specdec {

// Row-major [rows, vocab] logits.
struct Logits {
  std::vector<float> data;
  int rows = 0;
  int vocab = 0;

  std::span<const float> row(int i) const {
    return {data.data() + static_cast<size_t>(i) * vocab, static_cast<size_t>(vocab)};
  }
  std::span<const float> last() const { return row(rows - 1); }
};

class Model {
 public:
  Model() = default;
  virtual ~Model() = default;
  // A model owns gigabytes of weights: never copy one by accident.
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  virtual const ModelConfig& config() const = 0;

  // Feed `tokens`, which continue the sequence already in the cache: token i
  // gets position cache_len() + i. Appends them to the cache and returns the
  // logits of the last `num_logits` of them (all of them when num_logits < 0;
  // at least 1).
  // Row r predicts the token that FOLLOWS the r-th returned position.
  virtual Logits forward(std::span<const int32_t> tokens, int num_logits = -1) = 0;

  // Number of tokens currently in the KV cache.
  virtual int cache_len() const = 0;

  // Keep only the first `len` cached tokens (len <= cache_len()).
  virtual void truncate_cache(int len) = 0;

  void reset() { truncate_cache(0); }

  // ---- Token trees (for tree drafting). Optional; the default throws.
  //
  //   begin_tree()            the next nodes hang off the current cache
  //   forward_tree(t, p, k)   add nodes; p[i] = index of node i's parent in
  //                           the tree (all nodes since begin_tree, this call's
  //                           included), or -1 for a child of the last cached
  //                           token. Node i sits at position base + depth and
  //                           attends to the pre-tree cache plus its ancestors,
  //                           so its logits are those of the sequence
  //                           cache + root..i path. Returns logits for the
  //                           last k nodes of this call (all when k < 0).
  //                           Can be called repeatedly to grow the tree.
  //   keep_tree_path(path)    keep one root-to-node path (tree node indices,
  //                           root first) as ordinary cached tokens and drop
  //                           every other node; closes the tree.
  // truncate_cache() also closes an open tree.
  virtual bool supports_tree() const { return false; }
  virtual void begin_tree() { no_tree(); }
  virtual Logits forward_tree(std::span<const int32_t>, std::span<const int>, int = -1) { no_tree(); }
  virtual void keep_tree_path(std::span<const int>) { no_tree(); }

 private:
  [[noreturn]] static void no_tree();
};

inline void Model::no_tree() { throw std::runtime_error("this model backend does not support token trees"); }

}  // namespace specdec
