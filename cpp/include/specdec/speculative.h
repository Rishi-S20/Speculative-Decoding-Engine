// The speculative decoding loop.
//
// Each round:
//   1. DRAFT    the drafter proposes up to γ tokens d_1..d_γ.
//   2. VERIFY   the target reads [uncached tokens.., d_1..d_γ] in ONE forward
//               pass and returns γ+1 rows of logits.
//   3. ACCEPT   verify_greedy / verify_sample decide how many drafts to keep
//               and which token comes next (correction or bonus).
//   4. ROLLBACK the target's KV cache drops the rejected drafts; the draft
//               model's cache catches up at the start of its next feed.
// So a round emits between 1 and γ+1 tokens per target pass.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "specdec/drafter.h"
#include "specdec/gamma_policy.h"
#include "specdec/model.h"

namespace specdec {

struct SpecConfig {
  int gamma = 4;
  // When set, chooses γ each round instead of the fixed `gamma` above
  // (reset() is called at the start of the generation).
  GammaPolicy* gamma_policy = nullptr;
  double temperature = 0;  // 0 = greedy (output equals plain greedy decoding)
  int max_new_tokens = 128;
  std::vector<int> eos_ids;
  uint64_t seed = 0;
};

// Counters for one generation. Drafts accepted in the round that hits
// end-of-sequence are counted even if they fall after the EOS token.
struct SpecStats {
  int rounds = 0;    // target forward passes (the first also prefills the prompt)
  int drafted = 0;   // draft tokens proposed
  int accepted = 0;  // draft tokens accepted
  std::vector<int> accepted_per_round;
  std::vector<int> gamma_per_round;  // drafts actually proposed each round
  double draft_seconds = 0;
  double target_seconds = 0;  // includes the prompt prefill
  int generated = 0;

  void record_round(int n_drafted, int n_accepted, double draft_s, double target_s) {
    ++rounds;
    drafted += n_drafted;
    accepted += n_accepted;
    accepted_per_round.push_back(n_accepted);
    gamma_per_round.push_back(n_drafted);
    draft_seconds += draft_s;
    target_seconds += target_s;
  }

  // α: fraction of draft tokens the target accepted.
  double acceptance_rate() const { return drafted ? double(accepted) / drafted : 0; }
  // Mean tokens emitted per target pass.
  double tokens_per_round() const { return rounds ? double(accepted + rounds) / rounds : 0; }
  double tokens_per_second() const {
    double t = draft_seconds + target_seconds;
    return t > 0 ? generated / t : 0;
  }
};

// Generate up to cfg.max_new_tokens tokens after `prompt` (which must not be
// empty). Returns only the new tokens, ending with the EOS token if one was
// produced. Resets the target model's cache and the drafter first.
std::vector<int32_t> speculative_generate(Drafter& drafter, Model& target,
                                          std::span<const int32_t> prompt, const SpecConfig& cfg,
                                          SpecStats* stats = nullptr);

}  // namespace specdec
