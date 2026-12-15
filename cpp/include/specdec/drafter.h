// Where draft tokens come from: a small model, n-gram lookup, or both
// combined. The speculative loop only sees this interface. (Tree drafting
// has its own interface; see tree_speculative.h.)
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "specdec/cached_sequence.h"
#include "specdec/model.h"
#include "specdec/sampling.h"

namespace specdec {

struct Draft {
  std::vector<int32_t> tokens;
  // For sampling (temperature > 0): q[i] is the distribution tokens[i] was
  // drawn from. Empty for greedy drafting.
  std::vector<std::vector<double>> q;
};

class Drafter {
 public:
  virtual ~Drafter() = default;
  // Propose up to `gamma` tokens to follow `seq`. temperature == 0 means
  // greedy; otherwise sample and fill Draft::q.
  virtual Draft propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) = 0;
  // Called before a new generation starts.
  virtual void reset() {}
};

// Drafts with a small language model that has its own KV cache.
//
// stop_below: after each draft token, stop drafting this round if the draft
// model gave that token less than this probability (at temperature 1 when
// greedy, at the sampling temperature otherwise). An unsure draft is likely
// to be rejected, so there's no point drafting past it. 0 disables it
// (always draft γ tokens).
class ModelDrafter : public Drafter {
 public:
  explicit ModelDrafter(Model& model, double stop_below = 0.0) : cache_(model), stop_below_(stop_below) {}
  Draft propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) override;
  void reset() override { cache_.reset(); }

 private:
  CachedSequence cache_;
  double stop_below_;
  std::vector<int32_t> work_;
};

}  // namespace specdec
