// Where draft tokens come from. The plan has several kinds of drafter
// (small model, n-gram lookup, tree); the speculative loop only sees this
// interface.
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
class ModelDrafter : public Drafter {
 public:
  explicit ModelDrafter(Model& model) : cache_(model) {}
  Draft propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) override;
  void reset() override { cache_.rollback(0); }

 private:
  CachedSequence cache_;
  std::vector<int32_t> work_;
};

}  // namespace specdec
