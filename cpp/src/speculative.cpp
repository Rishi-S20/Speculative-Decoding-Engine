#include "specdec/speculative.h"

#include <algorithm>
#include <chrono>

#include "specdec/cached_sequence.h"
#include "specdec/verify.h"

namespace specdec {

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
}  // namespace

std::vector<int32_t> speculative_generate(Drafter& drafter, Model& target,
                                          std::span<const int32_t> prompt, const SpecConfig& cfg,
                                          SpecStats* stats_out) {
  SpecStats stats;
  Rng rng(cfg.seed);
  const bool greedy = cfg.temperature <= 0;
  CachedSequence tgt(target);
  drafter.reset();
  std::vector<int32_t> seq(prompt.begin(), prompt.end());
  const size_t n_prompt = seq.size();
  auto generated = [&] { return static_cast<int>(seq.size() - n_prompt); };
  auto is_eos = [&](int32_t t) {
    return std::find(cfg.eos_ids.begin(), cfg.eos_ids.end(), t) != cfg.eos_ids.end();
  };

  while (generated() < cfg.max_new_tokens) {
    // Never draft past the token budget: the round also emits one extra token.
    const int g = std::max(0, std::min(cfg.gamma, cfg.max_new_tokens - generated() - 1));

    // 1. DRAFT
    auto t0 = Clock::now();
    Draft draft = drafter.propose(seq, g, cfg.temperature, rng);
    stats.draft_seconds += since(t0);
    const int n_draft = static_cast<int>(draft.tokens.size());  // a drafter may propose fewer

    // 2. VERIFY: one target pass; keep the last n_draft+1 rows.
    t0 = Clock::now();
    std::vector<int32_t> candidate = seq;
    candidate.insert(candidate.end(), draft.tokens.begin(), draft.tokens.end());
    Logits logits = tgt.feed(candidate, n_draft + 1);
    stats.target_seconds += since(t0);

    // 3. ACCEPT / REJECT
    VerifyResult v;
    if (greedy) {
      v = verify_greedy(draft.tokens, logits);
    } else {
      std::vector<std::vector<double>> p;
      for (int i = 0; i <= n_draft; ++i) p.push_back(probs_from_logits(logits.row(i), cfg.temperature));
      v = verify_sample(draft.tokens, draft.q, p, rng);
    }
    stats.rounds++;
    stats.drafted += n_draft;
    stats.accepted += v.accepted;
    stats.accepted_per_round.push_back(v.accepted);

    std::vector<int32_t> new_tokens(draft.tokens.begin(), draft.tokens.begin() + v.accepted);
    new_tokens.push_back(v.next);
    // Stop at end-of-sequence, which may sit in the middle of the accepted run.
    bool done = false;
    for (size_t j = 0; j < new_tokens.size(); ++j)
      if (is_eos(new_tokens[j])) {
        new_tokens.resize(j + 1);
        done = true;
        break;
      }
    seq.insert(seq.end(), new_tokens.begin(), new_tokens.end());
    if (done) break;
    // 4. ROLLBACK happens inside the next feed(): the newest token has not
    // been fed to either model, and anything cached past the common prefix
    // with `seq` (the rejected drafts) is truncated there.
  }

  std::vector<int32_t> out(seq.begin() + n_prompt, seq.end());
  if (static_cast<int>(out.size()) > cfg.max_new_tokens) out.resize(cfg.max_new_tokens);
  stats.generated = static_cast<int>(out.size());
  if (stats_out) *stats_out = stats;
  return out;
}

}  // namespace specdec
