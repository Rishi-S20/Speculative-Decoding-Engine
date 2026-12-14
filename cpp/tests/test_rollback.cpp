// Step 4: KV cache rollback, tested hard for off-by-one errors.
//
// A random walk of "feed k tokens" / "roll back to length L" operations is
// replayed against a model that keeps its cache, and after every feed the
// logits must equal a fresh model that only ever saw the current sequence.
// Any stale key/value row or wrong RoPE position after a rollback shows up
// as a mismatch.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "specdec/cached_sequence.h"
#include "specdec/cpu_model.h"
#include "tiny_model.h"

using namespace specdec;
using specdec::testing::tiny_model;

namespace {

void expect_same(const Logits& a, const Logits& b, const std::string& where) {
  ASSERT_EQ(a.rows, b.rows) << where;
  for (size_t i = 0; i < a.data.size(); ++i)
    ASSERT_NEAR(a.data[i], b.data[i], 1e-4) << where << ", element " << i;
}

// Replays `steps` random operations on `model`; `fresh` is rebuilt from scratch
// for each check.
void random_walk(Model& model, Model& fresh, uint32_t seed, int steps) {
  std::mt19937 rng(seed);
  std::vector<int32_t> seq;
  model.reset();
  for (int step = 0; step < steps; ++step) {
    // Roll back a random amount about half the time (sometimes to 0,
    // sometimes by exactly 1, sometimes not at all).
    if (!seq.empty() && rng() % 2 == 0) {
      int keep;
      switch (rng() % 4) {
        case 0: keep = 0; break;
        case 1: keep = static_cast<int>(seq.size()) - 1; break;
        case 2: keep = static_cast<int>(seq.size()); break;  // no-op rollback
        default: keep = static_cast<int>(rng() % (seq.size() + 1));
      }
      model.truncate_cache(keep);
      seq.resize(keep);
      ASSERT_EQ(model.cache_len(), keep);
    }
    const int k = 1 + static_cast<int>(rng() % 6);  // 1..6 new tokens, like a verify pass
    std::vector<int32_t> fresh_tokens(k);
    for (auto& t : fresh_tokens) t = static_cast<int32_t>(rng() % model.config().vocab_size);
    Logits got = model.forward(fresh_tokens);
    seq.insert(seq.end(), fresh_tokens.begin(), fresh_tokens.end());
    ASSERT_EQ(model.cache_len(), static_cast<int>(seq.size()));

    fresh.reset();
    Logits want = fresh.forward(seq, k);
    expect_same(got, want, "step " + std::to_string(step) + " (len " + std::to_string(seq.size()) + ")");
  }
}

}  // namespace

TEST(Rollback, RandomFeedAndTruncateMatchesFreshModel) {
  auto m = tiny_model(5), fresh = tiny_model(5);
  for (uint32_t seed : {1u, 2u, 3u}) random_walk(*m, *fresh, seed, 60);
}

// Block sizes 1 and 3 put block boundaries everywhere, so rollbacks and
// multi-token feeds constantly start, end and straddle blocks.
TEST(Rollback, RandomWalkAcrossBlockSizes) {
  for (int bs : {1, 2, 3, 7, 16, 64}) {
    auto m = tiny_model(5, 61, 0.3f, bs), fresh = tiny_model(5);
    m->kv_cache().set_poison_freed_blocks(true);
    SCOPED_TRACE("block size " + std::to_string(bs));
    random_walk(*m, *fresh, 100 + bs, 80);
  }
}

TEST(Rollback, TruncateReturnsBlocksToThePool) {
  auto m = tiny_model(5, 61, 0.3f, /*kv_block_size=*/4);
  std::vector<int32_t> seq(30, 3);
  m->forward(seq);
  EXPECT_EQ(m->kv_cache().blocks_in_use(), 8);  // ceil(30 / 4)
  const int pool = m->kv_cache().blocks_allocated();
  m->truncate_cache(9);
  EXPECT_EQ(m->kv_cache().blocks_in_use(), 3);
  EXPECT_EQ(m->kv_cache().blocks_free(), pool - 3);
  m->forward(std::span(seq).subspan(0, 21));  // back to 30 tokens
  EXPECT_EQ(m->kv_cache().blocks_allocated(), pool);  // reused, did not grow
}

TEST(Rollback, TruncateEdgeCases) {
  auto m = tiny_model(5);
  std::vector<int32_t> seq = {1, 2, 3, 4, 5};
  m->forward(seq);
  EXPECT_NO_THROW(m->truncate_cache(5));  // same length: no-op
  EXPECT_EQ(m->cache_len(), 5);
  EXPECT_THROW(m->truncate_cache(6), std::runtime_error);  // cannot grow
  EXPECT_THROW(m->truncate_cache(-1), std::runtime_error);
  m->truncate_cache(0);
  EXPECT_EQ(m->cache_len(), 0);
  // After a full reset, position 0 again: same logits as the first time.
  auto fresh = tiny_model(5);
  expect_same(m->forward(seq), fresh->forward(seq), "after reset");
}

// The speculative loop's view: CachedSequence must roll back exactly the
// rejected drafts, for every split between accepted and rejected.
TEST(Rollback, CachedSequenceEveryAcceptedCount) {
  auto m = tiny_model(6), fresh = tiny_model(6);
  const std::vector<int32_t> prefix = {7, 8, 9, 10, 11, 12, 13};
  const std::vector<int32_t> drafts = {20, 21, 22, 23, 24};
  for (int accepted = 0; accepted <= static_cast<int>(drafts.size()); ++accepted) {
    CachedSequence cs(*m);
    std::vector<int32_t> seq = prefix;
    seq.insert(seq.end(), drafts.begin(), drafts.end());
    cs.feed(seq, static_cast<int>(drafts.size()) + 1);  // verify pass
    // Keep the accepted drafts, then a correction token the cache never saw.
    seq.resize(prefix.size() + accepted);
    seq.push_back(40);
    seq.push_back(41);  // and one more round's worth
    Logits got = cs.feed(seq, 2);
    fresh->reset();
    expect_same(got, fresh->forward(seq, 2), "accepted " + std::to_string(accepted));
    EXPECT_EQ(cs.cached_len(), static_cast<int>(seq.size()));
  }
}
