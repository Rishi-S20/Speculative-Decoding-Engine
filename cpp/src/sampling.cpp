#include "specdec/sampling.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace specdec {

std::vector<double> probs_from_logits(std::span<const float> logits, double temperature) {
  if (!(temperature > 0)) throw std::invalid_argument("probs_from_logits: temperature must be > 0");
  std::vector<double> p(logits.size());
  double m = -INFINITY;
  for (float x : logits) m = std::max(m, static_cast<double>(x));
  double z = 0;
  for (size_t i = 0; i < p.size(); ++i) z += (p[i] = std::exp((logits[i] - m) / temperature));
  for (double& v : p) v /= z;
  return p;
}

int sample_index(std::span<const double> weights, Rng& rng) {
  double total = 0;
  for (double w : weights) total += w;
  if (!(total > 0)) throw std::invalid_argument("sample_index: weights sum to zero");
  double r = rng.uniform() * total;
  int last_positive = -1;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] <= 0) continue;
    last_positive = static_cast<int>(i);
    r -= weights[i];
    if (r < 0) return last_positive;
  }
  return last_positive;  // rounding left r a hair above zero
}

}  // namespace specdec
