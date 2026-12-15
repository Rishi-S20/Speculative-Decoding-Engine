#include <gtest/gtest.h>

#include "specdec/drafter.h"
#include "specdec/gamma_policy.h"
#include "specdec/generate.h"
#include "specdec/speculative.h"
#include "tiny_model.h"

using namespace specdec;

TEST(AdaptiveGamma, ExpectedTokensFormula) {
  EXPECT_NEAR(AdaptiveGamma::expected_tokens(0.8, 4), 3.3616, 1e-4);  // plan's table: 3.36
  EXPECT_NEAR(AdaptiveGamma::expected_tokens(0.5, 8), 1.99609375, 1e-9);
  EXPECT_EQ(AdaptiveGamma::expected_tokens(1.0, 4), 5.0);
  EXPECT_EQ(AdaptiveGamma::expected_tokens(0.0, 4), 1.0);
}

TEST(AdaptiveGamma, HighAcceptanceDraftsMoreLowAcceptanceLess) {
  AdaptiveGamma::Options o;
  o.cost_ratio = 0.1;
  AdaptiveGamma hi(o), lo(o);
  for (int r = 0; r < 20; ++r) {
    hi.observe(4, 4, 0, 0);  // everything accepted
    lo.observe(4, 0, 0, 0);  // nothing accepted
  }
  EXPECT_GT(hi.alpha(), 0.9);
  EXPECT_LT(lo.alpha(), 0.1);
  EXPECT_GE(hi.next_gamma(), 8);
  EXPECT_EQ(lo.next_gamma(), 1);
}

TEST(AdaptiveGamma, ExpensiveDraftsMeanShorterDrafts) {
  AdaptiveGamma::Options cheap, dear;
  cheap.cost_ratio = 0.02;
  dear.cost_ratio = 0.5;
  AdaptiveGamma a(cheap), b(dear);
  for (int r = 0; r < 20; ++r) {
    a.observe(4, 3, 0, 0);
    b.observe(4, 3, 0, 0);
  }
  EXPECT_GT(a.next_gamma(), b.next_gamma());
}

TEST(AdaptiveGamma, MeasuresCostRatioAndSkipsPrefill) {
  AdaptiveGamma g;  // cost_ratio < 0: measure
  g.observe(4, 4, /*draft*/ 0.4, /*target incl. prefill*/ 50.0);
  EXPECT_DOUBLE_EQ(g.cost_ratio(), 0.2);  // no target timing yet -> default
  g.observe(4, 4, 0.4, 1.4);              // 1.4 = 1.0 * (1 + 0.1 * 4)
  EXPECT_NEAR(g.cost_ratio(), 0.1, 1e-9);  // 0.1 s per draft token / 1.0 s per pass
}

TEST(AdaptiveGamma, FollowsAChangeInAcceptance) {
  AdaptiveGamma::Options o;
  o.cost_ratio = 0.1;
  AdaptiveGamma g(o);
  for (int r = 0; r < 15; ++r) g.observe(6, 6, 0, 0);
  const int high = g.next_gamma();
  for (int r = 0; r < 15; ++r) g.observe(6, 0, 0, 0);
  EXPECT_LT(g.next_gamma(), high);
}

TEST(AdaptiveGamma, GreedyOutputUnchanged) {
  auto target = specdec::testing::tiny_model(10);
  auto draft_model = specdec::testing::tiny_model(11);
  ModelDrafter drafter(*draft_model);
  std::vector<int32_t> prompt = {3, 14, 15, 9, 26};
  auto want = greedy_generate(*target, prompt, 50);
  AdaptiveGamma policy;
  SpecConfig cfg;
  cfg.max_new_tokens = 50;
  cfg.gamma_policy = &policy;
  SpecStats st;
  EXPECT_EQ(speculative_generate(drafter, *target, prompt, cfg, &st), want);
  EXPECT_EQ(st.gamma_per_round.size(), st.accepted_per_round.size());
}

TEST(ModelDrafter, StopsWhenUnsure) {
  auto target = specdec::testing::tiny_model(10);
  auto draft_model = specdec::testing::tiny_model(11);
  std::vector<int32_t> prompt = {3, 14, 15, 9, 26};
  auto want = greedy_generate(*target, prompt, 40);
  SpecConfig cfg;
  cfg.gamma = 6;
  cfg.max_new_tokens = 40;
  for (double threshold : {0.0, 0.3, 1.01}) {
    ModelDrafter drafter(*draft_model, threshold);
    SpecStats st;
    EXPECT_EQ(speculative_generate(drafter, *target, prompt, cfg, &st), want) << threshold;
    int longest = 0;
    for (int g : st.gamma_per_round) longest = std::max(longest, g);
    if (threshold == 0.0) {
      EXPECT_EQ(longest, 6);
    }
    if (threshold > 1.0) {
      EXPECT_EQ(longest, 1);  // always "unsure": one draft per round
    }
  }
}
