// KV-cache behaviour on a tiny random model (no downloads needed):
// processing tokens all at once, one by one, or in chunks must give the same
// logits, and truncating the cache must behave like never having seen the
// dropped tokens.
#include <gtest/gtest.h>

#include <random>

#include "specdec/cpu_model.h"

using namespace specdec;

namespace {

ModelConfig tiny_config() {
  ModelConfig c;
  c.vocab_size = 61;
  c.hidden_size = 32;
  c.intermediate_size = 48;
  c.num_layers = 3;
  c.num_heads = 4;
  c.num_kv_heads = 2;
  c.head_dim = 8;
  c.rope_theta = 10000.f;
  c.max_position_embeddings = 512;
  c.tie_word_embeddings = true;
  return c;
}

std::unique_ptr<CpuModel> tiny_model(uint32_t seed = 0) {
  std::mt19937 rng(seed);
  auto w = [&](const std::string& name, const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    bool is_norm = name.find("norm") != std::string::npos;
    std::normal_distribution<float> d(is_norm ? 1.f : 0.f, is_norm ? 0.1f : 0.3f);
    for (auto& x : v) x = d(rng);
    return v;
  };
  return std::make_unique<CpuModel>(tiny_config(), w);
}

void expect_rows_near(const Logits& a, int ra, const Logits& b, int rb, float tol = 1e-4f) {
  auto x = a.row(ra), y = b.row(rb);
  ASSERT_EQ(x.size(), y.size());
  for (size_t i = 0; i < x.size(); ++i) ASSERT_NEAR(x[i], y[i], tol) << "vocab index " << i;
}

const std::vector<int32_t> kSeq = {5, 17, 3, 60, 0, 22, 9, 9, 41, 13, 7, 2};

}  // namespace

TEST(TinyModel, BatchedEqualsOneAtATime) {
  auto m = tiny_model();
  Logits all = m->forward(kSeq);
  ASSERT_EQ(all.rows, static_cast<int>(kSeq.size()));
  EXPECT_EQ(m->cache_len(), static_cast<int>(kSeq.size()));

  m->reset();
  for (size_t i = 0; i < kSeq.size(); ++i) {
    Logits one = m->forward(std::span(&kSeq[i], 1));
    expect_rows_near(all, static_cast<int>(i), one, 0);
  }
}

TEST(TinyModel, ChunkedPrefillAndNumLogits) {
  auto m = tiny_model();
  Logits all = m->forward(kSeq);
  m->reset();
  std::span<const int32_t> s(kSeq);
  Logits a = m->forward(s.subspan(0, 5), 2);   // last 2 of the first 5
  Logits b = m->forward(s.subspan(5));         // the remaining 7, all rows
  ASSERT_EQ(a.rows, 2);
  expect_rows_near(all, 3, a, 0);
  expect_rows_near(all, 4, a, 1);
  for (int i = 0; i < b.rows; ++i) expect_rows_near(all, 5 + i, b, i);
}

TEST(TinyModel, TruncateForgetsDroppedTokens) {
  // Feed a prefix plus 4 "rejected drafts", roll back, feed different tokens:
  // must equal a fresh model that only ever saw prefix + new tokens.
  auto m = tiny_model();
  std::vector<int32_t> prefix(kSeq.begin(), kSeq.begin() + 6);
  std::vector<int32_t> rejected = {1, 2, 3, 4};
  std::vector<int32_t> accepted = {50, 51, 52};
  m->forward(prefix);
  m->forward(rejected);
  EXPECT_EQ(m->cache_len(), 10);
  m->truncate_cache(6);
  EXPECT_EQ(m->cache_len(), 6);
  Logits after = m->forward(accepted);

  auto fresh = tiny_model();
  std::vector<int32_t> full = prefix;
  full.insert(full.end(), accepted.begin(), accepted.end());
  Logits ref = fresh->forward(full);
  for (int i = 0; i < 3; ++i) expect_rows_near(ref, 6 + i, after, i);

  EXPECT_THROW(m->truncate_cache(100), std::runtime_error);
}

TEST(TinyModel, CacheGrowsPastInitialCapacity) {
  auto m = tiny_model();
  std::vector<int32_t> long_seq(300);
  for (size_t i = 0; i < long_seq.size(); ++i) long_seq[i] = static_cast<int32_t>((i * 7) % 61);
  Logits all = m->forward(long_seq);
  m->reset();
  m->forward(std::span(long_seq).subspan(0, 250));
  Logits tail = m->forward(std::span(long_seq).subspan(250));
  for (int i = 0; i < tail.rows; ++i) expect_rows_near(all, 250 + i, tail, i);
}

TEST(TinyModel, RejectsBadTokens) {
  auto m = tiny_model();
  std::vector<int32_t> bad = {1, 61};
  EXPECT_THROW(m->forward(bad), std::runtime_error);
  EXPECT_EQ(m->cache_len(), 0);
}
