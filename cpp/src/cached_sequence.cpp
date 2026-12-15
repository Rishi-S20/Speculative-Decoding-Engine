#include "specdec/cached_sequence.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace specdec {

void CachedSequence::rollback(int len) {
  if (len < cached_len()) {
    cached_.resize(std::max(len, 0));
    model_.truncate_cache(cached_len());
  }
}

void CachedSequence::reset() {
  cached_.clear();
  model_.reset();
}

Logits CachedSequence::feed(std::span<const int32_t> seq, int num_logits) {
  if (seq.empty()) throw std::invalid_argument("CachedSequence::feed: empty sequence");
  // Longest common prefix of what is cached and the new sequence...
  size_t common = 0;
  while (common < cached_.size() && common < seq.size() && cached_[common] == seq[common]) ++common;
  // ...but always leave at least one token to feed, so we get logits.
  common = std::min(common, seq.size() - 1);
  auto fresh = seq.subspan(common);
  if (num_logits > static_cast<int>(fresh.size()))
    throw std::invalid_argument("CachedSequence::feed: asked for " + std::to_string(num_logits) +
                                " logit rows but only " + std::to_string(fresh.size()) +
                                " tokens are new");
  rollback(static_cast<int>(common));
  Logits out = model_.forward(fresh, num_logits);
  cached_.insert(cached_.end(), fresh.begin(), fresh.end());
  return out;
}

}  // namespace specdec
