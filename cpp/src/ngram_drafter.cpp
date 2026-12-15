#include "specdec/ngram_drafter.h"

#include <algorithm>

namespace specdec {

std::vector<int32_t> NgramDrafter::lookup(std::span<const int32_t> seq, int gamma, int max_ngram,
                                          int min_ngram) {
  const int len = static_cast<int>(seq.size());
  if (gamma <= 0) return {};
  for (int n = std::min(max_ngram, len - 1); n >= std::max(min_ngram, 1); --n) {
    // The key is the last n tokens. Scan earlier start positions from the
    // most recent backwards (recent context predicts best). A match may
    // overlap the key, but must start before it so at least one token
    // follows it to copy.
    const int key = len - n;
    for (int start = key - 1; start >= 0; --start) {
      if (!std::equal(seq.begin() + start, seq.begin() + start + n, seq.begin() + key)) continue;
      const int from = start + n;  // first token after the match (<= len - 1)
      const int count = std::min(gamma, len - from);
      return {seq.begin() + from, seq.begin() + from + count};
    }
  }
  return {};
}

Draft NgramDrafter::propose(std::span<const int32_t> seq, int gamma, double temperature, Rng&) {
  Draft d;
  d.tokens = lookup(seq, gamma, max_n_, min_n_);
  if (temperature > 0) {
    // A deterministic draft is a sample from a one-hot q. verify_sample then
    // accepts x with probability p(x) and otherwise samples from
    // normalize(p - onehot(x)), which keeps the output exactly the target's.
    for (int32_t t : d.tokens) {
      std::vector<double> q(vocab_, 0.0);
      q[t] = 1.0;
      d.q.push_back(std::move(q));
    }
  }
  return d;
}

Draft CombinedDrafter::propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) {
  if (gamma <= 0) return {};
  Draft d = ngram_.propose(seq, gamma, temperature, rng);
  if (!d.tokens.empty()) {
    ++ngram_rounds;
    return d;
  }
  ++fallback_rounds;
  return fallback_.propose(seq, gamma, temperature, rng);
}

}  // namespace specdec
