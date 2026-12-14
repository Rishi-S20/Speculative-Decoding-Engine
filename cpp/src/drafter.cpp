#include "specdec/drafter.h"

#include "specdec/ops.h"

namespace specdec {

Draft ModelDrafter::propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) {
  Draft d;
  work_.assign(seq.begin(), seq.end());
  for (int i = 0; i < gamma; ++i) {
    // The cache already holds most of `work_`; only the newest 1-2 tokens
    // are actually run through the model.
    Logits logits = cache_.feed(work_, 1);
    int32_t tok;
    if (temperature <= 0) {
      tok = ops::argmax(logits.last());
    } else {
      d.q.push_back(probs_from_logits(logits.last(), temperature));
      tok = sample_index(d.q.back(), rng);
    }
    d.tokens.push_back(tok);
    work_.push_back(tok);
  }
  return d;
}

}  // namespace specdec
