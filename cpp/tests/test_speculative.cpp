// Step 3: the acceptance rules and the full speculative loop on tiny random
// models. The real-model check (output equals transformers, same accepted
// counts as Python) is in test_reference.cpp.
#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <map>

#include "specdec/cached_sequence.h"
#include "specdec/drafter.h"
#include "specdec/generate.h"
#include "specdec/speculative.h"
#include "specdec/verify.h"
#include "tiny_model.h"

using namespace specdec;
using specdec::testing::tiny_model;

namespace {

// Pearson chi-square statistic of observed counts against expected
// probabilities. Cells with tiny expectations are merged into one.
double chi_square(const std::vector<double>& counts, const std::vector<double>& probs, int* dof) {
  double n = 0;
  for (double c : counts) n += c;
  double stat = 0, small_obs = 0, small_exp = 0;
  int cells = 0;
  for (size_t i = 0; i < counts.size(); ++i) {
    double e = probs[i] * n;
    if (e < 5) {
      small_obs += counts[i];
      small_exp += e;
      continue;
    }
    stat += (counts[i] - e) * (counts[i] - e) / e;
    ++cells;
  }
  if (small_exp > 0) {
    stat += (small_obs - small_exp) * (small_obs - small_exp) / std::max(small_exp, 1e-9);
    ++cells;
  }
  *dof = cells - 1;
  return stat;
}

// A loose but safe bound: the chi-square 99.99th percentile is below
// dof + 4.5*sqrt(2*dof) + 10 for every dof we use. Seeds are fixed, so this
// is deterministic; the bound is there to catch a wrong rule, which shows up
// as a statistic in the hundreds or thousands.
void expect_fits(const std::vector<double>& counts, const std::vector<double>& probs) {
  int dof = 0;
  double stat = chi_square(counts, probs, &dof);
  EXPECT_LT(stat, dof + 4.5 * std::sqrt(2.0 * dof) + 10) << "chi-square " << stat << " with " << dof << " dof";
}

std::vector<double> normalise(std::vector<double> v) {
  double s = 0;
  for (double x : v) s += x;
  for (double& x : v) x /= s;
  return v;
}

Logits logits_from(std::vector<std::vector<float>> rows) {
  Logits l;
  l.rows = static_cast<int>(rows.size());
  l.vocab = static_cast<int>(rows[0].size());
  for (auto& r : rows) l.data.insert(l.data.end(), r.begin(), r.end());
  return l;
}

}  // namespace

TEST(VerifyGreedy, AcceptsMatchingPrefixThenCorrects) {
  // argmax per row: 2, 0, 1, 3
  Logits t = logits_from({{0, 1, 5, 0}, {9, 1, 5, 0}, {0, 7, 5, 0}, {0, 1, 5, 8}});
  auto r = verify_greedy(std::vector<int32_t>{2, 0, 3}, t);
  EXPECT_EQ(r.accepted, 2);
  EXPECT_EQ(r.next, 1);  // the target's choice at the first mismatch
  r = verify_greedy(std::vector<int32_t>{2, 0, 1}, t);
  EXPECT_EQ(r.accepted, 3);
  EXPECT_EQ(r.next, 3);  // bonus token
  r = verify_greedy(std::vector<int32_t>{1, 0, 1}, t);
  EXPECT_EQ(r.accepted, 0);
  EXPECT_EQ(r.next, 2);
}

TEST(Sampling, SampleIndexMatchesWeights) {
  Rng rng(1);
  std::vector<double> w = {0.1, 0.0, 0.6, 0.3};
  std::vector<double> counts(4);
  for (int i = 0; i < 100000; ++i) counts[sample_index(w, rng)]++;
  EXPECT_EQ(counts[1], 0);
  expect_fits(counts, w);
}

// The core guarantee: whatever the draft distribution q, the first emitted
// token is distributed exactly like the target's p.
TEST(VerifySample, FirstTokenFollowsTarget) {
  const std::vector<double> p0 = {0.05, 0.4, 0.25, 0.3, 0.0};
  const std::vector<double> p1 = {0.2, 0.2, 0.2, 0.2, 0.2};
  for (auto q0 : {std::vector<double>{0.6, 0.1, 0.1, 0.1, 0.1},   // very wrong draft
                  std::vector<double>{0.05, 0.4, 0.25, 0.3, 0.0},  // perfect draft
                  std::vector<double>{0.0, 0.0, 0.0, 0.0, 1.0}}) { // draft proposes p=0 token
    Rng rng(7);
    std::vector<double> counts(5);
    int accepted = 0;
    const int N = 100000;
    for (int i = 0; i < N; ++i) {
      std::vector<int32_t> drafts = {sample_index(q0, rng)};
      auto r = verify_sample(drafts, {q0}, {p0, p1}, rng);
      counts[r.accepted ? drafts[0] : r.next]++;
      accepted += r.accepted;
    }
    expect_fits(counts, p0);
    // Acceptance probability is sum_x min(p(x), q(x)).
    double expected_alpha = 0;
    for (int x = 0; x < 5; ++x) expected_alpha += std::min(p0[x], q0[x]);
    EXPECT_NEAR(double(accepted) / N, expected_alpha, 0.01);
  }
}

TEST(VerifySample, BonusTokenComesFromLastRow) {
  // q == p means every draft is accepted, so the emitted token is the bonus.
  const std::vector<double> p = {0.5, 0.5, 0.0}, bonus = {0.1, 0.2, 0.7};
  Rng rng(3);
  std::vector<double> counts(3);
  for (int i = 0; i < 50000; ++i) {
    std::vector<int32_t> d = {sample_index(p, rng), sample_index(p, rng)};
    auto r = verify_sample(d, {p, p}, {p, p, bonus}, rng);
    ASSERT_EQ(r.accepted, 2);
    counts[r.next]++;
  }
  expect_fits(counts, bonus);
}

TEST(VerifySample, DraftVocabularyMayBeShorter) {
  // Target has 4 tokens, draft only knows the first 3 (padded tables).
  const std::vector<double> p0 = {0.1, 0.2, 0.3, 0.4}, p1 = {0.25, 0.25, 0.25, 0.25};
  const std::vector<double> q0 = {0.5, 0.25, 0.25};
  Rng rng(11);
  std::vector<double> counts(4);
  for (int i = 0; i < 50000; ++i) {
    std::vector<int32_t> d = {sample_index(q0, rng)};
    auto r = verify_sample(d, {q0}, {p0, p1}, rng);
    counts[r.accepted ? d[0] : r.next]++;
  }
  expect_fits(counts, p0);
}

TEST(CachedSequence, BranchingMatchesFreshModel) {
  auto m = tiny_model(1);
  CachedSequence cs(*m);
  std::vector<int32_t> a = {1, 2, 3, 4, 5, 6};
  cs.feed(a, 1);
  std::vector<int32_t> b = {1, 2, 3, 9, 9};  // shares 3 tokens with a
  Logits got = cs.feed(b, 2);
  EXPECT_EQ(cs.cached_len(), 5);
  EXPECT_EQ(m->cache_len(), 5);

  auto fresh = tiny_model(1);
  Logits want = fresh->forward(b, 2);
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < got.vocab; ++i) ASSERT_NEAR(got.row(r)[i], want.row(r)[i], 1e-4);
  // Same sequence again: nothing new, so the last token is re-fed.
  EXPECT_NO_THROW(cs.feed(b, 1));
  EXPECT_THROW(cs.feed(b, 2), std::invalid_argument);
}

// Greedy speculative output must equal plain greedy output token for token,
// for any draft model and any γ.
TEST(Speculative, GreedyEqualsPlainGreedy) {
  auto target = tiny_model(10);
  std::vector<int32_t> prompt = {3, 14, 15, 9, 26};
  auto want = greedy_generate(*target, prompt, 40);
  for (uint32_t draft_seed : {10u, 11u}) {  // 10 = same weights as the target
    auto draft_model = tiny_model(draft_seed);
    ModelDrafter drafter(*draft_model);
    for (int gamma : {0, 1, 2, 4, 7}) {
      SpecConfig cfg;
      cfg.gamma = gamma;
      cfg.max_new_tokens = 40;
      SpecStats st;
      auto got = speculative_generate(drafter, *target, prompt, cfg, &st);
      EXPECT_EQ(got, want) << "draft seed " << draft_seed << " gamma " << gamma;
      EXPECT_EQ(st.generated, 40);
      if (draft_seed == 10 && gamma > 0) EXPECT_EQ(st.acceptance_rate(), 1.0);
      if (draft_seed == 11 && gamma > 0) EXPECT_LT(st.acceptance_rate(), 1.0);
    }
  }
}

TEST(Speculative, StopsAtEos) {
  auto target = tiny_model(10);
  auto draft_model = tiny_model(10);
  ModelDrafter drafter(*draft_model);
  std::vector<int32_t> prompt = {3, 14, 15};
  auto plain = greedy_generate(*target, prompt, 30);
  int eos = plain[5];  // pretend the 6th token is end-of-sequence
  auto want = greedy_generate(*target, prompt, 30, std::vector<int>{eos});
  SpecConfig cfg;
  cfg.gamma = 4;
  cfg.max_new_tokens = 30;
  cfg.eos_ids = {eos};
  EXPECT_EQ(speculative_generate(drafter, *target, prompt, cfg), want);
}

// Full loop with sampling: the joint distribution of the first two tokens
// must equal the target's, computed exactly from its logits. Uses a 6-token
// vocabulary so the 36 pairs can be counted.
TEST(Speculative, SamplingMatchesTargetDistribution) {
  const int V = 6;
  const double T = 1.0;
  auto target = tiny_model(20, V, 0.2f);
  auto draft_model = tiny_model(21, V, 0.2f);
  std::vector<int32_t> prompt = {1, 4, 2};

  std::vector<double> exact(V * V);
  auto p0 = probs_from_logits(target->forward(prompt, 1).last(), T);
  for (int a = 0; a < V; ++a) {
    std::vector<int32_t> pa = prompt;
    pa.push_back(a);
    target->reset();
    auto p1 = probs_from_logits(target->forward(pa, 1).last(), T);
    for (int b = 0; b < V; ++b) exact[a * V + b] = p0[a] * p1[b];
  }

  ModelDrafter drafter(*draft_model);
  for (int gamma : {1, 3}) {
    std::vector<double> counts(V * V);
    SpecStats total;
    for (int trial = 0; trial < 12000; ++trial) {
      SpecConfig cfg;
      cfg.gamma = gamma;
      cfg.temperature = T;
      cfg.max_new_tokens = 2;
      cfg.seed = 1000 * gamma + trial;
      SpecStats st;
      auto out = speculative_generate(drafter, *target, prompt, cfg, &st);
      ASSERT_EQ(out.size(), 2u);
      counts[out[0] * V + out[1]]++;
      total.accepted += st.accepted;
      total.drafted += st.drafted;
    }
    expect_fits(counts, exact);
    // Not a trivial test: the draft must disagree with the target sometimes.
    double alpha = double(total.accepted) / total.drafted;
    std::cout << "  gamma " << gamma << ": alpha " << alpha << "\n";
    EXPECT_GT(alpha, 0.05);
    EXPECT_LT(alpha, 0.95);
  }
}
