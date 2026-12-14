// The interface every model backend implements (CPU now, CUDA next).
//
// A Model owns its weights AND its KV cache. The cache holds the keys and
// values of every token already fed, so each forward() call only processes
// the new tokens. The speculative loop relies on two properties:
//
//  * forward() accepts several new tokens at once and returns logits for each
//    of them (the target verifies γ drafts in a single pass);
//  * truncate_cache() forgets the newest tokens (rolling back rejected
//    drafts; roadmap step 4).
#pragma once

#include <cstdint>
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
  virtual ~Model() = default;

  virtual const ModelConfig& config() const = 0;

  // Feed `tokens`, which continue the sequence already in the cache: token i
  // gets position cache_len() + i. Appends them to the cache and returns the
  // logits of the last `num_logits` of them (all of them when num_logits < 0).
  // Row r predicts the token that FOLLOWS the r-th returned position.
  virtual Logits forward(std::span<const int32_t> tokens, int num_logits = -1) = 0;

  // Number of tokens currently in the KV cache.
  virtual int cache_len() const = 0;

  // Keep only the first `len` cached tokens (len <= cache_len()).
  virtual void truncate_cache(int len) = 0;

  void reset() { truncate_cache(0); }
};

}  // namespace specdec
