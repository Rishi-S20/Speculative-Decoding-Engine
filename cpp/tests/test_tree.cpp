// Step 7: tree attention. Every node of a token tree, fed in one pass, must
// get the logits a fresh model gives for the path from the root to it.
#include <gtest/gtest.h>

#include "specdec/cpu_model.h"
#include "tiny_model.h"

using namespace specdec;
using specdec::testing::tiny_model;

namespace {

void expect_rows_near(std::span<const float> a, std::span<const float> b, const std::string& where) {
  ASSERT_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) ASSERT_NEAR(a[i], b[i], 1e-4) << where << " [" << i << "]";
}

// Tokens of the path from the root to `node`.
std::vector<int32_t> path_tokens(const std::vector<int32_t>& tokens, const std::vector<int>& parents, int node) {
  std::vector<int32_t> out;
  for (int i = node; i >= 0; i = parents[i]) out.insert(out.begin(), tokens[i]);
  return out;
}

const std::vector<int32_t> kPrefix = {5, 17, 3, 60, 22};
//        node:  0   1   2   3   4   5   6   7
// tree:   0 ── 1 ── 2          (chain under the first root)
//         └─── 3 ── 4
//                └── 5
//         6 ── 7               (a second root)
const std::vector<int32_t> kTokens = {10, 11, 12, 13, 14, 15, 16, 17};
const std::vector<int> kParents = {-1, 0, 1, 0, 3, 3, -1, 6};

}  // namespace

TEST(Tree, ChainEqualsPlainForward) {
  auto a = tiny_model(1), b = tiny_model(1);
  a->forward(kPrefix);
  b->forward(kPrefix);
  std::vector<int32_t> chain = {10, 11, 12, 13};
  Logits plain = a->forward(chain);
  Logits tree = b->forward_tree(chain, std::vector<int>{-1, 0, 1, 2});
  for (int i = 0; i < 4; ++i) expect_rows_near(plain.row(i), tree.row(i), "node " + std::to_string(i));
}

TEST(Tree, EveryNodeMatchesItsPath) {
  auto m = tiny_model(1), fresh = tiny_model(1);
  m->forward(kPrefix);
  Logits t = m->forward_tree(kTokens, kParents);
  EXPECT_EQ(m->cache_len(), static_cast<int>(kPrefix.size() + kTokens.size()));
  for (int i = 0; i < static_cast<int>(kTokens.size()); ++i) {
    std::vector<int32_t> seq = kPrefix;
    auto p = path_tokens(kTokens, kParents, i);
    seq.insert(seq.end(), p.begin(), p.end());
    fresh->reset();
    Logits want = fresh->forward(seq, 1);
    expect_rows_near(t.row(i), want.last(), "node " + std::to_string(i));
  }
}

TEST(Tree, KeepPathLeavesCacheAsIfOnlyThePathWasFed) {
  for (const std::vector<int>& path : {std::vector<int>{0, 3, 4}, std::vector<int>{0, 1, 2},
                                       std::vector<int>{0, 3, 5}, std::vector<int>{6, 7},
                                       std::vector<int>{0}, std::vector<int>{}}) {
    for (int bs : {1, 3, 16}) {
      auto m = tiny_model(1, 61, 0.3f, bs), fresh = tiny_model(1);
      m->kv_cache().set_poison_freed_blocks(true);
      const int past = static_cast<int>(kPrefix.size());
      m->forward(kPrefix);
      m->forward_tree(kTokens, kParents);
      m->keep_tree_path(past, path);
      ASSERT_EQ(m->cache_len(), past + static_cast<int>(path.size()));
      // Continue with two more tokens: must match a model that saw prefix + path.
      std::vector<int32_t> next = {40, 41};
      Logits got = m->forward(next);
      std::vector<int32_t> seq = kPrefix;
      for (int node : path) seq.push_back(kTokens[node]);
      seq.insert(seq.end(), next.begin(), next.end());
      Logits want = fresh->forward(seq, 2);
      for (int r = 0; r < 2; ++r)
        expect_rows_near(got.row(r), want.row(r), "path size " + std::to_string(path.size()) + " first " + (path.empty() ? std::string("-") : std::to_string(path[0])) + " bs " + std::to_string(bs));
    }
  }
}

TEST(Tree, RejectsBadParents) {
  auto m = tiny_model(1);
  m->forward(kPrefix);
  m->forward_tree(kTokens, kParents);
  // Not a root-to-node path: node 3's parent is 0, not a root.
  EXPECT_THROW(m->keep_tree_path(static_cast<int>(kPrefix.size()), std::vector<int>{3, 4}), std::invalid_argument);
  m->reset();
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1, 1}), std::invalid_argument);
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1}), std::invalid_argument);
}
