#include <gtest/gtest.h>

#include "specdec/generate.h"
#include "specdec/ngram_drafter.h"
#include "specdec/speculative.h"
#include "tiny_model.h"

using namespace specdec;
using V = std::vector<int32_t>;

TEST(NgramLookup, CopiesWhatFollowedTheLastMatch) {
  //            0  1  2  3  4  5  6  7  8
  V seq = {5, 6, 7, 8, 9, 1, 5, 6, 7};
  // key [5,6,7] matched at 0 -> continuation 8, 9, 1, 5
  EXPECT_EQ(NgramDrafter::lookup(seq, 4, 3, 1), (V{8, 9, 1, 5}));
  EXPECT_EQ(NgramDrafter::lookup(seq, 2, 3, 1), (V{8, 9}));
  EXPECT_EQ(NgramDrafter::lookup(seq, 0, 3, 1), V{});
}

TEST(NgramLookup, PrefersLongestThenMostRecentMatch) {
  // "3" occurs twice; with key length 1 the most recent earlier one wins.
  V seq = {3, 10, 4, 3, 20, 9, 3};
  EXPECT_EQ(NgramDrafter::lookup(seq, 2, 1, 1), (V{20, 9}));
  // [4,3] matches only at position 2: the 2-gram beats the more recent 1-gram.
  V seq2 = {4, 3, 11, 12, 3, 13, 4, 3};
  EXPECT_EQ(NgramDrafter::lookup(seq2, 2, 2, 1), (V{11, 12}));
}

TEST(NgramLookup, ContinuationCanRunIntoTheKey) {
  // Repeating pattern: the match at the very end proposes only what exists.
  V seq = {1, 2, 1, 2, 1, 2};
  EXPECT_EQ(NgramDrafter::lookup(seq, 5, 2, 1), (V{1, 2}));
}

TEST(NgramLookup, NoMatchProposesNothing) {
  EXPECT_EQ(NgramDrafter::lookup(V{1, 2, 3, 4}, 4, 3, 1), V{});
  EXPECT_EQ(NgramDrafter::lookup(V{7}, 4, 3, 1), V{});
  EXPECT_EQ(NgramDrafter::lookup(V{}, 4, 3, 1), V{});
  // min_ngram = 2 ignores single-token matches.
  EXPECT_EQ(NgramDrafter::lookup(V{9, 1, 8, 1}, 3, 3, 2), V{});
}

TEST(NgramDrafter, OneHotQForSampling) {
  NgramDrafter d(12, 2, 1);
  Rng rng(0);
  Draft g = d.propose(V{1, 2, 3, 1, 2}, 3, 0.0, rng);
  EXPECT_EQ(g.tokens, (V{3, 1, 2}));
  EXPECT_TRUE(g.q.empty());
  Draft s = d.propose(V{1, 2, 3, 1, 2}, 3, 1.0, rng);
  ASSERT_EQ(s.q.size(), 3u);
  EXPECT_EQ(s.q[0][3], 1.0);
  EXPECT_EQ(s.q[0][2], 0.0);
}

// Exactness: n-gram drafting must not change greedy output, whatever it guesses.
TEST(NgramDrafter, GreedySpeculativeEqualsGreedy) {
  auto target = specdec::testing::tiny_model(10);
  // A repetitive prompt gives the lookup plenty of matches.
  V prompt = {3, 4, 5, 6, 3, 4, 5, 6, 3, 4};
  auto want = greedy_generate(*target, prompt, 40);
  NgramDrafter ngram(target->config().vocab_size);
  for (int gamma : {1, 3, 6}) {
    SpecConfig cfg;
    cfg.gamma = gamma;
    cfg.max_new_tokens = 40;
    SpecStats st;
    EXPECT_EQ(speculative_generate(ngram, *target, prompt, cfg, &st), want) << gamma;
    EXPECT_GT(st.drafted, 0);
  }
}

TEST(CombinedDrafter, FallsBackToTheModelWhenNoMatch) {
  auto target = specdec::testing::tiny_model(10);
  auto draft_model = specdec::testing::tiny_model(11);
  ModelDrafter model_drafter(*draft_model);
  NgramDrafter ngram(target->config().vocab_size);
  CombinedDrafter both(ngram, model_drafter);
  V prompt = {3, 4, 5, 6, 3, 4, 5};
  auto want = greedy_generate(*target, prompt, 30);
  SpecConfig cfg;
  cfg.max_new_tokens = 30;
  EXPECT_EQ(speculative_generate(both, *target, prompt, cfg), want);
  EXPECT_GT(both.ngram_rounds, 0);
  EXPECT_GT(both.fallback_rounds, 0);
}
