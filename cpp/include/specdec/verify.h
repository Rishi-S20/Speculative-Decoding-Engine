// The two acceptance rules of speculative decoding, as pure functions
// (ported from python/specdec/speculative.py, where they are explained).
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "specdec/model.h"
#include "specdec/sampling.h"

namespace specdec {

struct VerifyResult {
  int accepted;      // how many drafts were accepted (0..γ)
  int32_t next;      // the token emitted after them: correction or bonus
};

// Greedy rule. `target` has γ+1 rows; row i is the target's view of draft
// position i (row γ = the bonus slot). Accept while the draft equals the
// target's argmax; then emit the target's own argmax.
VerifyResult verify_greedy(std::span<const int32_t> drafts, const Logits& target);

// Rejection-sampling rule (Leviathan et al. 2023; Chen et al. 2023).
//   q[i] — draft distribution draft i was sampled from (γ rows)
//   p[i] — target distribution at draft position i (γ+1 rows)
// Accept draft x with probability min(1, p(x)/q(x)); on the first rejection
// emit a sample from normalize(max(0, p - q)) and stop; if all are accepted
// emit a bonus sample from p[γ]. Every emitted token is then distributed
// exactly as if sampled from the target.
VerifyResult verify_sample(std::span<const int32_t> drafts,
                           const std::vector<std::vector<double>>& q,
                           const std::vector<std::vector<double>>& p, Rng& rng);

}  // namespace specdec
