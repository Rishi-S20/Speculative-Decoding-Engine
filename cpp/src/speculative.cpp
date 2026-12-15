#include "specdec/speculative.h"

#include <algorithm>
#include <stdexcept>

#include "loop_util.h"
#include "specdec/cached_sequence.h"
#include "specdec/verify.h"

namespace specdec {

using detail::Clock;
using detail::seconds_since;

std::vector<int32_t> speculative_generate(Drafter& drafter, Model& target,
                                          std::span<const int32_t> prompt, const SpecConfig& cfg,
                                          SpecStats* stats_out) {
  if (prompt.empty()) throw std::invalid_argument("speculative_generate: empty prompt");
  SpecStats stats;
  Rng rng(cfg.seed);
  const bool greedy = cfg.temperature <= 0;
  CachedSequence tgt(target);
  drafter.reset();
  if (cfg.gamma_policy) cfg.gamma_policy->reset();
  std::vector<int32_t> seq(prompt.begin(), prompt.end());
  const size_t n_prompt = seq.size();
  auto generated = [&] { return static_cast<int>(seq.size() - n_prompt); };

  while (generated() < cfg.max_new_tokens) {
    // Never draft past the token budget: the round also emits one extra token.
    const int want = cfg.gamma_policy ? cfg.gamma_policy->next_gamma() : cfg.gamma;
    const int g = std::max(0, std::min(want, cfg.max_new_tokens - generated() - 1));

    // 1. DRAFT (a drafter may propose fewer than g tokens)
    auto t0 = Clock::now();
    Draft draft = drafter.propose(seq, g, cfg.temperature, rng);
    const double draft_s = seconds_since(t0);
    const int n_draft = static_cast<int>(draft.tokens.size());
    if (n_draft > g) throw std::logic_error("speculative_generate: drafter proposed more than γ tokens");

    // 2. VERIFY: one target pass over the uncached tokens plus the drafts;
    // keep the last n_draft+1 rows of logits.
    t0 = Clock::now();
    const size_t n_seq = seq.size();
    seq.insert(seq.end(), draft.tokens.begin(), draft.tokens.end());
    Logits logits = tgt.feed(seq, n_draft + 1);
    const double target_s = seconds_since(t0);

    // 3. ACCEPT / REJECT
    VerifyResult v;
    if (greedy) {
      v = verify_greedy(draft.tokens, logits);
    } else {
      std::vector<std::vector<double>> p;
      for (int i = 0; i <= n_draft; ++i) p.push_back(probs_from_logits(logits.row(i), cfg.temperature));
      v = verify_sample(draft.tokens, draft.q, p, rng);
    }
    stats.record_round(n_draft, v.accepted, draft_s, target_s);
    if (cfg.gamma_policy) cfg.gamma_policy->observe(n_draft, v.accepted, draft_s, target_s);

    // 4. ROLLBACK the rejected drafts, then append the target's own token
    // (not fed to either model yet). Stop at end-of-sequence, which may sit
    // in the middle of the accepted run.
    seq.resize(n_seq + v.accepted);
    tgt.rollback(static_cast<int>(seq.size()));
    seq.push_back(v.next);
    if (detail::cut_at_eos(seq, n_seq, cfg.eos_ids)) break;
  }

  std::vector<int32_t> out(seq.begin() + static_cast<std::ptrdiff_t>(n_prompt), seq.end());
  stats.generated = static_cast<int>(out.size());
  if (stats_out) *stats_out = std::move(stats);
  return out;
}

}  // namespace specdec
