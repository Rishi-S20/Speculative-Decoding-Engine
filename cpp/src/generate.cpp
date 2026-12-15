#include "specdec/generate.h"

#include "loop_util.h"
#include "specdec/ops.h"

namespace specdec {

using detail::Clock;
using detail::seconds_since;

namespace {

// Prefill the prompt in one pass, then feed back one token at a time.
// `pick` turns the last row of logits into the next token.
template <class Pick>
std::vector<int32_t> decode(Model& model, std::span<const int32_t> prompt, int max_new_tokens,
                            std::span<const int> eos_ids, Pick pick, GenerateStats* stats) {
  std::vector<int32_t> out;
  if (max_new_tokens <= 0) return out;
  model.reset();

  const auto t0 = Clock::now();
  Logits logits = model.forward(prompt, /*num_logits=*/1);
  const double prefill_s = seconds_since(t0);
  const auto t1 = Clock::now();
  while (true) {
    const int32_t tok = pick(logits.last());
    out.push_back(tok);
    if (static_cast<int>(out.size()) >= max_new_tokens || detail::is_eos(eos_ids, tok)) break;
    logits = model.forward(std::span<const int32_t>(&tok, 1));
  }

  if (stats) {
    stats->prefill_seconds = prefill_s;
    stats->decode_seconds = seconds_since(t1);
    stats->prompt_tokens = static_cast<int>(prompt.size());
    stats->generated_tokens = static_cast<int>(out.size());
  }
  return out;
}

}  // namespace

std::vector<int32_t> greedy_generate(Model& model, std::span<const int32_t> prompt,
                                     int max_new_tokens, std::span<const int> eos_ids,
                                     GenerateStats* stats) {
  return decode(model, prompt, max_new_tokens, eos_ids,
                [](std::span<const float> row) { return ops::argmax(row); }, stats);
}

std::vector<int32_t> sample_generate(Model& model, std::span<const int32_t> prompt,
                                     int max_new_tokens, double temperature, Rng& rng,
                                     std::span<const int> eos_ids) {
  return decode(
      model, prompt, max_new_tokens, eos_ids,
      [&](std::span<const float> row) { return sample_index(probs_from_logits(row, temperature), rng); },
      nullptr);
}

}  // namespace specdec
