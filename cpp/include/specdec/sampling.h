// Turning logits into probabilities and sampling from them.
//
// All probability maths is done in double: the rows are small (vocab sized)
// and this keeps the accept/reject decisions identical across machines.
#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace specdec {

// A seeded random source that gives the same numbers on every platform
// (std::uniform_real_distribution is implementation-defined, so we don't use it).
class Rng {
 public:
  explicit Rng(uint64_t seed = 0) : gen_(seed) {}
  // Uniform in [0, 1).
  double uniform() { return static_cast<double>(gen_() >> 11) * 0x1.0p-53; }

 private:
  std::mt19937_64 gen_;
};

// softmax(logits / temperature). temperature must be > 0.
std::vector<double> probs_from_logits(std::span<const float> logits, double temperature);

// softmax(logits)[index], without building the whole distribution. Equal,
// bit for bit, to probs_from_logits(logits, 1.0)[index].
double softmax_prob(std::span<const float> logits, int index);

// Draw an index with probability weights[i] / sum(weights). Weights need not
// be normalised but must be non-negative with a positive sum.
int sample_index(std::span<const double> weights, Rng& rng);

}  // namespace specdec
