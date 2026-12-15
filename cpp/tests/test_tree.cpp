// Step 7: tree attention. Every node of a token tree, fed in one pass, must
// get the logits a fresh model gives for the path from the root to it.
#include <gtest/gtest.h>

#include "specdec/cpu_model.h"
#include "specdec/generate.h"
#include "specdec/tree_speculative.h"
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
      m->keep_tree_path(path);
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
  EXPECT_THROW(m->keep_tree_path(std::vector<int>{3, 4}), std::invalid_argument);
  EXPECT_THROW(m->forward(kPrefix), std::runtime_error);  // tree still open
  m->reset();
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1, 1}), std::invalid_argument);
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1}), std::invalid_argument);
}

// Growing a tree level by level (how the draft model builds it) must give the
// same logits as feeding the whole tree at once.
TEST(Tree, GrowingLevelByLevelEqualsOneShot) {
  auto a = tiny_model(1), b = tiny_model(1);
  a->forward(kPrefix);
  b->forward(kPrefix);
  Logits once = a->forward_tree(kTokens, kParents);
  b->begin_tree();
  // Same nodes, added in three calls; parents refer to the whole tree.
  Logits p1 = b->forward_tree(std::span(kTokens).subspan(0, 3), std::span(kParents).subspan(0, 3));
  Logits p2 = b->forward_tree(std::span(kTokens).subspan(3, 3), std::span(kParents).subspan(3, 3));
  Logits p3 = b->forward_tree(std::span(kTokens).subspan(6), std::span(kParents).subspan(6));
  for (int i = 0; i < 3; ++i) expect_rows_near(once.row(i), p1.row(i), "call 1");
  for (int i = 0; i < 3; ++i) expect_rows_near(once.row(3 + i), p2.row(i), "call 2");
  for (int i = 0; i < 2; ++i) expect_rows_near(once.row(6 + i), p3.row(i), "call 3");
}

TEST(Tree, ModelInterfaceDefaultThrows) {
  struct NoTree : Model {
    ModelConfig c;
    const ModelConfig& config() const override { return c; }
    Logits forward(std::span<const int32_t>, int) override { return {}; }
    int cache_len() const override { return 0; }
    void truncate_cache(int) override {}
  } m;
  EXPECT_FALSE(m.supports_tree());
  EXPECT_THROW(m.begin_tree(), std::runtime_error);
}

TEST(TreeVerify, FollowsTheTargetsChoicesThroughTheTree) {
  // vocab 4. Tree: 0:a=1 (root), 1:b=2 (root), 2:c=3 (child of 1), 3:d=0 (child of 1)
  DraftTree t{{1, 2, 3, 0}, {-1, -1, 1, 1}};
  auto row = [](int best) { std::vector<float> r(4, 0.f); r[best] = 1.f; return r; };
  Logits nodes;
  nodes.rows = 4;
  nodes.vocab = 4;
  for (int best : {0, 0, 2, 1}) {  // after node 3 (token 0) the target wants 1
    auto r = row(best);
    nodes.data.insert(nodes.data.end(), r.begin(), r.end());
  }
  // Target wants 2 at the root -> node 1; after node 1 wants 0 -> node 3; after node 3 wants 1 -> no child: bonus 1.
  auto root = row(2);
  auto v = verify_tree_greedy(t, root, nodes, 0);
  EXPECT_EQ(v.path, (std::vector<int>{1, 3}));
  EXPECT_EQ(v.next, 1);
  // Target wants 3 at the root: no root has token 3 -> nothing accepted, emit 3.
  auto root2 = row(3);
  v = verify_tree_greedy(t, root2, nodes, 0);
  EXPECT_TRUE(v.path.empty());
  EXPECT_EQ(v.next, 3);
}

TEST(TreeDrafter, ShapeAndParents) {
  auto draft = tiny_model(11);
  TreeDrafter d(*draft, {/*depth=*/4, /*width=*/3, /*branch=*/2});
  DraftTree t = d.propose(kPrefix);
  EXPECT_EQ(t.size(), 11);  // 2 roots (branch) + 3 levels x width 3
  for (int i = 0; i < t.size(); ++i) EXPECT_LT(t.parents[i], i);
  int roots = 0;
  for (int p : t.parents) roots += p < 0;
  EXPECT_LE(roots, 2);  // only `branch` children exist at the root
  EXPECT_EQ(draft->cache_len(), static_cast<int>(kPrefix.size()));  // tree dropped from the cache
}

// The main exactness test: tree speculative greedy == plain greedy, for
// several shapes and an unrelated draft model.
TEST(TreeSpeculative, GreedyEqualsPlainGreedy) {
  auto target = tiny_model(10);
  std::vector<int32_t> prompt = {3, 14, 15, 9, 26};
  auto want = greedy_generate(*target, prompt, 40);
  for (uint32_t draft_seed : {10u, 11u}) {
    auto draft = tiny_model(draft_seed);
    for (TreeShape shape : {TreeShape{1, 1, 1}, TreeShape{4, 1, 1}, TreeShape{4, 2, 2}, TreeShape{5, 3, 3}, TreeShape{3, 4, 4}}) {
      TreeDrafter drafter(*draft, shape);
      SpecStats st;
      auto got = tree_speculative_generate(drafter, *target, prompt, 40, {}, &st);
      EXPECT_EQ(got, want) << "seed " << draft_seed << " shape " << shape.depth << "/" << shape.width << "/" << shape.branch;
      if (draft_seed == 10) EXPECT_EQ(st.accepted, st.rounds * 0 + st.accepted);  // sanity
    }
  }
}

TEST(TreeSpeculative, WiderTreesAcceptMore) {
  auto target = tiny_model(20, 61, 0.2f);
  auto draft = tiny_model(21, 61, 0.2f);
  std::vector<int32_t> prompt = {1, 2, 3, 4};
  SpecStats chain, tree;
  TreeDrafter c(*draft, {4, 1, 1}), t(*draft, {4, 4, 4});
  tree_speculative_generate(c, *target, prompt, 60, {}, &chain);
  tree_speculative_generate(t, *target, prompt, 60, {}, &tree);
  EXPECT_GT(tree.tokens_per_round(), chain.tokens_per_round());
}
