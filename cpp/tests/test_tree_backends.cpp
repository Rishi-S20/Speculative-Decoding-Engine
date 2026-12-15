// Token trees on every backend, checked against the CPU reference.
//
// Each test runs once per backend: "cpu" always (which also proves the
// checks themselves are right, since CI has no GPU) and "cuda" when built
// with -DSPECDEC_CUDA=ON and a GPU is visible. The reference is always a
// fresh CpuModel fed the plain sequence a tree node stands for, so a backend
// passes only if its tree attention, node positions and keep_tree_path
// compaction all agree with ordinary causal decoding.
#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <string>

#include "specdec/cpu_model.h"
#include "specdec/generate.h"
#include "specdec/tree_speculative.h"
#include "tiny_model.h"
#ifdef SPECDEC_HAVE_CUDA
#include "specdec/cuda_model.h"
#endif

using namespace specdec;
using specdec::testing::tiny_config;
using specdec::testing::tiny_model;
using specdec::testing::tiny_weights;

namespace {

constexpr double kTol = 1e-4;  // f32 GPU vs CPU, as in test_cuda.cpp

double max_diff(std::span<const float> a, std::span<const float> b) {
  EXPECT_EQ(a.size(), b.size());
  double m = 0;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
  return m;
}

// Tokens of the path from the root to `node`.
std::vector<int32_t> path_tokens(std::span<const int32_t> tokens, std::span<const int> parents, int node) {
  std::vector<int32_t> out;
  for (int i = node; i >= 0; i = parents[i]) out.insert(out.begin(), tokens[i]);
  return out;
}

// Logits a fresh CPU model gives for the last `rows` tokens of `seq`.
Logits reference(uint32_t seed, const std::vector<int32_t>& seq, int rows) {
  auto cpu = tiny_model(seed);
  return cpu->forward(seq, rows);
}

const std::vector<int32_t> kPrefix = {5, 17, 3, 60, 22};
//        node:  0   1   2   3   4   5   6   7
// tree:   0 ── 1 ── 2
//         └─── 3 ── 4
//                └── 5
//         6 ── 7
const std::vector<int32_t> kTokens = {10, 11, 12, 13, 14, 15, 16, 17};
const std::vector<int> kParents = {-1, 0, 1, 0, 3, 3, -1, 6};

class TreeBackend : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
#ifdef SPECDEC_HAVE_CUDA
    if (GetParam() == "cuda" && !CudaModel::device_available()) GTEST_SKIP() << "no CUDA device";
#endif
  }

  // A tiny random model on the backend under test.
  std::unique_ptr<Model> make(uint32_t seed, float scale = 0.3f) const {
#ifdef SPECDEC_HAVE_CUDA
    if (GetParam() == "cuda")
      return std::make_unique<CudaModel>(tiny_config(), tiny_weights(seed, scale), WeightType::F32);
#endif
    return tiny_model(seed, 61, scale);
  }
};

}  // namespace

TEST_P(TreeBackend, EveryNodeMatchesItsPathOnTheCpu) {
  auto m = make(1);
  ASSERT_TRUE(m->supports_tree());
  m->forward(kPrefix);
  Logits t = m->forward_tree(kTokens, kParents);
  ASSERT_EQ(t.rows, static_cast<int>(kTokens.size()));
  EXPECT_EQ(m->cache_len(), static_cast<int>(kPrefix.size() + kTokens.size()));
  for (int i = 0; i < t.rows; ++i) {
    std::vector<int32_t> seq = kPrefix;
    auto p = path_tokens(kTokens, kParents, i);
    seq.insert(seq.end(), p.begin(), p.end());
    EXPECT_LT(max_diff(t.row(i), reference(1, seq, 1).last()), kTol) << "node " << i;
  }
}

TEST_P(TreeBackend, ChainTreeEqualsPlainForward) {
  auto a = make(1), b = make(1);
  a->forward(kPrefix);
  b->forward(kPrefix);
  const std::vector<int32_t> chain = {10, 11, 12, 13};
  Logits plain = a->forward(chain);
  Logits tree = b->forward_tree(chain, std::vector<int>{-1, 0, 1, 2});
  EXPECT_LT(max_diff(plain.data, tree.data), kTol);
}

// The tree can also start the sequence (empty cache): node positions start at 0.
TEST_P(TreeBackend, TreeOnAnEmptyCache) {
  auto m = make(2);
  Logits t = m->forward_tree(kTokens, kParents);
  for (int i = 0; i < t.rows; ++i)
    EXPECT_LT(max_diff(t.row(i), reference(2, path_tokens(kTokens, kParents, i), 1).last()), kTol) << "node " << i;
}

TEST_P(TreeBackend, KeepPathThenContinueMatchesCpu) {
  for (const std::vector<int>& path : {std::vector<int>{0, 3, 4}, std::vector<int>{0, 1, 2},
                                       std::vector<int>{0, 3, 5}, std::vector<int>{6, 7},
                                       std::vector<int>{0}, std::vector<int>{}}) {
    auto m = make(1);
    m->forward(kPrefix);
    m->forward_tree(kTokens, kParents);
    m->keep_tree_path(path);
    ASSERT_EQ(m->cache_len(), static_cast<int>(kPrefix.size() + path.size()));
    const std::vector<int32_t> next = {40, 41};
    Logits got = m->forward(next);
    std::vector<int32_t> seq = kPrefix;
    for (int node : path) seq.push_back(kTokens[node]);
    seq.insert(seq.end(), next.begin(), next.end());
    EXPECT_LT(max_diff(got.data, reference(1, seq, 2).data), kTol) << "path of " << path.size();
  }
}

TEST_P(TreeBackend, GrowingLevelByLevelEqualsOneShot) {
  auto a = make(1), b = make(1);
  a->forward(kPrefix);
  b->forward(kPrefix);
  Logits once = a->forward_tree(kTokens, kParents);
  b->begin_tree();
  std::span<const int32_t> tok(kTokens);
  std::span<const int> par(kParents);
  Logits p1 = b->forward_tree(tok.subspan(0, 3), par.subspan(0, 3));
  Logits p2 = b->forward_tree(tok.subspan(3, 3), par.subspan(3, 3));
  Logits p3 = b->forward_tree(tok.subspan(6), par.subspan(6));
  for (int i = 0; i < 3; ++i) EXPECT_LT(max_diff(once.row(i), p1.row(i)), kTol);
  for (int i = 0; i < 3; ++i) EXPECT_LT(max_diff(once.row(3 + i), p2.row(i)), kTol);
  for (int i = 0; i < 2; ++i) EXPECT_LT(max_diff(once.row(6 + i), p3.row(i)), kTol);
}

TEST_P(TreeBackend, RejectsMisuse) {
  auto m = make(1);
  m->forward(kPrefix);
  m->forward_tree(kTokens, kParents);
  EXPECT_THROW(m->keep_tree_path(std::vector<int>{3, 4}), std::invalid_argument);  // 3 is not a root
  EXPECT_THROW(m->forward(kPrefix), std::runtime_error);                          // tree still open
  m->truncate_cache(static_cast<int>(kPrefix.size()));                            // closes the tree
  EXPECT_THROW(m->keep_tree_path(std::vector<int>{}), std::runtime_error);        // no open tree
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1, 1}), std::invalid_argument);
  EXPECT_THROW(m->forward_tree(std::vector<int32_t>{1, 2}, std::vector<int>{-1}), std::invalid_argument);
  // A rejected call leaves the model usable.
  m->reset();
  Logits got = m->forward(kPrefix);
  EXPECT_LT(max_diff(got.data, reference(1, kPrefix, static_cast<int>(kPrefix.size())).data), kTol);
}

// Random walk over everything the speculative loop does to a model: feed a
// chain, grow a random tree in random batches, keep a random path or roll
// back. After every step the backend's logits must match a fresh CPU model
// on the sequence it should now hold.
TEST_P(TreeBackend, RandomTreesMatchCpu) {
  auto m = make(7);
  std::mt19937 rng(123);
  auto rand_int = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
  std::vector<int32_t> seq;  // what the model's cache should hold
  for (int step = 0; step < 40; ++step) {
    // A chain of 1-6 tokens (always at least one, so the tree has a parent).
    std::vector<int32_t> add(rand_int(1, 6));
    for (auto& t : add) t = rand_int(0, 60);
    if (static_cast<int>(seq.size() + add.size()) + 30 > tiny_config().max_position_embeddings) {
      m->reset();
      seq.clear();
    }
    Logits got = m->forward(add);
    seq.insert(seq.end(), add.begin(), add.end());
    ASSERT_LT(max_diff(got.data, reference(7, seq, static_cast<int>(add.size())).data), kTol) << "step " << step;

    // A random tree of up to 12 nodes, fed in 1-3 calls.
    std::vector<int32_t> tokens;
    std::vector<int> parents;
    m->begin_tree();
    const int calls = rand_int(1, 3);
    for (int c = 0; c < calls; ++c) {
      const int first = static_cast<int>(tokens.size()), k = rand_int(1, 4);
      for (int j = 0; j < k; ++j) {
        tokens.push_back(rand_int(0, 60));
        parents.push_back(rand_int(-1, first + j - 1));
      }
      Logits nodes = m->forward_tree(std::span(tokens).subspan(first), std::span(parents).subspan(first));
      for (int j = 0; j < k; ++j) {
        std::vector<int32_t> s = seq;
        auto p = path_tokens(tokens, parents, first + j);
        s.insert(s.end(), p.begin(), p.end());
        ASSERT_LT(max_diff(nodes.row(j), reference(7, s, 1).last()), kTol) << "step " << step << " node " << first + j;
      }
    }

    if (rng() % 4 == 0) {  // roll back instead of keeping a path
      const int keep = rand_int(0, static_cast<int>(seq.size()));
      m->truncate_cache(keep);
      seq.resize(keep);
      continue;
    }
    // Keep the path to a random node (or nothing).
    std::vector<int> path;
    const int leaf = rand_int(-1, static_cast<int>(tokens.size()) - 1);
    for (int i = leaf; i >= 0; i = parents[i]) path.insert(path.begin(), i);
    m->keep_tree_path(path);
    for (int node : path) seq.push_back(tokens[node]);
    ASSERT_EQ(m->cache_len(), static_cast<int>(seq.size())) << "step " << step;
  }
}

// End to end: tree speculative decoding with draft and target on this
// backend gives exactly the CPU's plain greedy output.
TEST_P(TreeBackend, TreeSpeculativeEqualsCpuGreedy) {
  auto cpu_target = tiny_model(10);
  const std::vector<int32_t> prompt = {3, 14, 15, 9, 26};
  const auto want = greedy_generate(*cpu_target, prompt, 40);
  auto target = make(10);
  for (uint32_t draft_seed : {10u, 11u}) {
    auto draft = make(draft_seed);
    for (TreeShape shape : {TreeShape{1, 1, 1}, TreeShape{4, 1, 1}, TreeShape{4, 2, 2}, TreeShape{5, 3, 3}}) {
      TreeDrafter drafter(*draft, shape);
      SpecStats st;
      EXPECT_EQ(tree_speculative_generate(drafter, *target, prompt, 40, {}, &st), want)
          << "draft seed " << draft_seed << " shape " << shape.depth << "x" << shape.width << "x" << shape.branch;
    }
  }
}

// Name each instance after its backend: Cpu/TreeBackend.X/cpu, Cuda/TreeBackend.X/cuda.
const auto kBackendName = [](const ::testing::TestParamInfo<std::string>& info) { return info.param; };
INSTANTIATE_TEST_SUITE_P(Cpu, TreeBackend, ::testing::Values("cpu"), kBackendName);
#ifdef SPECDEC_HAVE_CUDA
INSTANTIATE_TEST_SUITE_P(Cuda, TreeBackend, ::testing::Values("cuda"), kBackendName);
#endif
