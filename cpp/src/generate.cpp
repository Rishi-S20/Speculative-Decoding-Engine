#include "specdec/generate.h"

#include <algorithm>
#include <chrono>

#include "specdec/ops.h"

namespace specdec {

std::vector<int32_t> greedy_generate(Model& model, std::span<const int32_t> prompt,
                                     int max_new_tokens, std::span<const int> eos_ids,
                                     GenerateStats* stats) {
  using clock = std::chrono::steady_clock;
  std::vector<int32_t> out;
  if (max_new_tokens <= 0) return out;
  model.reset();

  auto t0 = clock::now();
  Logits logits = model.forward(prompt, /*num_logits=*/1);
  auto t1 = clock::now();
  int32_t tok = ops::argmax(logits.last());
  out.push_back(tok);

  while (static_cast<int>(out.size()) < max_new_tokens &&
         std::find(eos_ids.begin(), eos_ids.end(), tok) == eos_ids.end()) {
    logits = model.forward(std::span<const int32_t>(&tok, 1));
    tok = ops::argmax(logits.last());
    out.push_back(tok);
  }
  auto t2 = clock::now();

  if (stats) {
    stats->prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
    stats->decode_seconds = std::chrono::duration<double>(t2 - t1).count();
    stats->prompt_tokens = static_cast<int>(prompt.size());
    stats->generated_tokens = static_cast<int>(out.size());
  }
  return out;
}

std::vector<int32_t> sample_generate(Model& model, std::span<const int32_t> prompt,
                                     int max_new_tokens, double temperature, Rng& rng,
                                     std::span<const int> eos_ids) {
  std::vector<int32_t> out;
  if (max_new_tokens <= 0) return out;
  model.reset();
  Logits logits = model.forward(prompt, 1);
  while (true) {
    int32_t tok = sample_index(probs_from_logits(logits.last(), temperature), rng);
    out.push_back(tok);
    if (static_cast<int>(out.size()) >= max_new_tokens ||
        std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end())
      break;
    logits = model.forward(std::span<const int32_t>(&tok, 1));
  }
  return out;
}

}  // namespace specdec
