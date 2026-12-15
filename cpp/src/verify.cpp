#include "specdec/verify.h"

#include <algorithm>
#include <stdexcept>

#include "specdec/ops.h"

namespace specdec {

VerifyResult verify_greedy(std::span<const int32_t> drafts, const Logits& target) {
  const int g = static_cast<int>(drafts.size());
  if (target.rows != g + 1) throw std::invalid_argument("verify_greedy: need γ+1 target rows");
  for (int n = 0;; ++n) {
    const int32_t best = ops::argmax(target.row(n));
    if (n == g || drafts[n] != best) return {n, best};
  }
}

VerifyResult verify_sample(std::span<const int32_t> drafts,
                           const std::vector<std::vector<double>>& q,
                           const std::vector<std::vector<double>>& p, Rng& rng) {
  const int g = static_cast<int>(drafts.size());
  if (static_cast<int>(q.size()) != g || static_cast<int>(p.size()) != g + 1)
    throw std::invalid_argument("verify_sample: need γ rows of q and γ+1 rows of p");
  for (int i = 0; i < g; ++i) {
    const int x = drafts[i];
    const double r = rng.uniform();
    // "r < p/q" written as "r * q < p" so we never divide.
    if (r * q[i][x] < p[i][x]) continue;
    // The draft's vocabulary may be shorter than the target's (Qwen2.5-7B
    // pads its embedding table to 152064 rows, the 0.5B to 151936): tokens
    // the draft cannot produce have q = 0.
    std::vector<double> residual(p[i].size());
    double total = 0;
    for (size_t t = 0; t < residual.size(); ++t) {
      const double qt = t < q[i].size() ? q[i][t] : 0.0;
      total += (residual[t] = std::max(0.0, p[i][t] - qt));
    }
    // total == 0 is only possible through rounding when p == q.
    const int tok = sample_index(total > 0 ? residual : p[i], rng);
    return {i, tok};
  }
  return {g, sample_index(p[g], rng)};
}

}  // namespace specdec
