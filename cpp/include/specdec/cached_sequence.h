// Keeps a Model's KV cache in step with a growing-and-shrinking token
// sequence.
//
// The speculative loop only ever says "here is the sequence now, give me
// logits for its last k tokens". CachedSequence remembers which tokens the
// cache holds, keeps the longest prefix the new sequence shares with them,
// truncates the rest (rolling back rejected drafts) and feeds only what is
// new. This is the C++ version of CachedModel.feed + rollback in Python.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "specdec/model.h"

namespace specdec {

class CachedSequence {
 public:
  explicit CachedSequence(Model& model) : model_(model) { model_.reset(); }
  CachedSequence(const CachedSequence&) = delete;
  CachedSequence& operator=(const CachedSequence&) = delete;

  // Run the model on the part of `seq` not already cached (at least the
  // last token is always re-fed, so there are logits to return) and return
  // logits for the last `num_logits` positions of `seq`.
  // num_logits must be <= the number of tokens actually fed; asking for at
  // most 1 + (tokens appended since the last call) is always safe.
  Logits feed(std::span<const int32_t> seq, int num_logits = 1);

  // Drop cached tokens past `len` (no-op if fewer are cached).
  void rollback(int len);

  // Empty the model's cache, even if something else fed the model since.
  void reset();

  int cached_len() const { return static_cast<int>(cached_.size()); }
  Model& model() { return model_; }

 private:
  Model& model_;
  std::vector<int32_t> cached_;  // tokens currently in the model's KV cache
};

}  // namespace specdec
