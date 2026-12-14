// Plain (non-speculative) decoding: the baseline the speculative loop must
// match token for token in greedy mode.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "specdec/model.h"

namespace specdec {

struct GenerateStats {
  double prefill_seconds = 0;
  double decode_seconds = 0;
  int prompt_tokens = 0;
  int generated_tokens = 0;

  double decode_tokens_per_second() const {
    return decode_seconds > 0 ? (generated_tokens - 1) / decode_seconds : 0;
  }
};

// Greedy decoding from an empty cache: feeds the prompt in one pass, then
// one token at a time. Stops after `max_new_tokens` or right after emitting
// a token in `eos_ids` (which is included in the output).
std::vector<int32_t> greedy_generate(Model& model, std::span<const int32_t> prompt,
                                     int max_new_tokens, std::span<const int> eos_ids = {},
                                     GenerateStats* stats = nullptr);

}  // namespace specdec
