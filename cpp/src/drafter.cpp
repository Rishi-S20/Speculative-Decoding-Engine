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
    double confidence = 1.0;
    if (temperature <= 0) {
      tok = ops::argmax(logits.last());
      if (stop_below_ > 0) confidence = probs_from_logits(logits.last(), 1.0)[tok];
    } else {
      d.q.push_back(probs_from_logits(logits.last(), temperature));
      tok = sample_index(d.q.back(), rng);
      confidence = d.q.back()[tok];
    }
    d.tokens.push_back(tok);
    work_.push_back(tok);
    if (confidence < stop_below_) break;
  }
  return d;
}

}  // namespace specdec
