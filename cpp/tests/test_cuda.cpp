// CUDA backend tests. Compiled only with -DSPECDEC_CUDA=ON and skipped when
// no GPU is visible. The CPU backend is the reference: it already matches
// transformers (test_reference.cpp), so the GPU must match the CPU.
#include <gtest/gtest.h>

#ifdef SPECDEC_HAVE_CUDA

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>

#include "specdec/cpu_model.h"
#include "specdec/cuda_model.h"
#include "specdec/drafter.h"
#include "specdec/generate.h"
#include "specdec/json.h"
#include "specdec/ops.h"
#include "specdec/safetensors.h"
#include "specdec/speculative.h"
#include "specdec/tree_speculative.h"
#include "tiny_model.h"

using namespace specdec;
namespace fs = std::filesystem;

namespace {

std::unique_ptr<CudaModel> tiny_cuda(uint32_t seed, WeightType t, int vocab = 61) {
  return std::make_unique<CudaModel>(specdec::testing::tiny_config(vocab), specdec::testing::tiny_weights(seed), t);
}

double max_diff(std::span<const float> a, std::span<const float> b) {
  EXPECT_EQ(a.size(), b.size());
  if (a.size() != b.size()) return INFINITY;
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, double(std::fabs(a[i] - b[i])));
  return m;
}

class Cuda : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!CudaModel::device_available()) GTEST_SKIP() << "no CUDA device";
  }
};

const std::vector<int32_t> kSeq = {5, 17, 3, 60, 0, 22, 9, 9, 41, 13, 7, 2};

// cuBLAS has no bf16 GEMM on some older GPUs (e.g. the P100, sm_60) and
// reports CUBLAS_STATUS_NOT_SUPPORTED (15). bf16 tests skip there; any other
// error still fails them.
bool bf16_gemm_supported() {
  static const bool ok = [] {
    try {
      tiny_cuda(0, WeightType::BF16)->forward(kSeq);
      return true;
    } catch (const std::runtime_error& e) {
      if (std::string(e.what()).find("status 15") == std::string::npos) return true;  // let the test fail
      std::cout << "  bf16 GEMM not supported on this GPU: " << e.what() << "\n";
      return false;
    }
  }();
  return ok;
}

std::string models_dir() {
  if (const char* e = std::getenv("SPECDEC_MODELS_DIR")) return e;
  if (const char* h = std::getenv("HOME")) return std::string(h) + "/models";
  return "models";
}

}  // namespace

TEST_F(Cuda, TinyModelMatchesCpu) {
  auto cpu = specdec::testing::tiny_model(0);
  auto gpu = tiny_cuda(0, WeightType::F32);
  Logits a = cpu->forward(kSeq), b = gpu->forward(kSeq);
  ASSERT_EQ(a.rows, b.rows);
  EXPECT_LT(max_diff(a.data, b.data), 1e-4);

  std::vector<std::vector<float>> hc, hg;
  cpu->reset();
  gpu->reset();
  cpu->forward_with_hidden_states(kSeq, 1, &hc);
  gpu->forward_with_hidden_states(kSeq, 1, &hg);
  ASSERT_EQ(hc.size(), hg.size());
  for (size_t l = 0; l < hc.size(); ++l) EXPECT_LT(max_diff(hc[l], hg[l]), 1e-4) << "layer " << l;
}

TEST_F(Cuda, BatchedEqualsOneAtATimeAndTruncate) {
  auto gpu = tiny_cuda(0, WeightType::F32);
  Logits all = gpu->forward(kSeq);
  gpu->reset();
  for (size_t i = 0; i < kSeq.size(); ++i) {
    Logits one = gpu->forward(std::span(&kSeq[i], 1));
    EXPECT_LT(max_diff(all.row(static_cast<int>(i)), one.row(0)), 1e-4) << i;
  }
  // Roll back 4 tokens and re-feed them: same logits as the first time.
  gpu->truncate_cache(8);
  Logits again = gpu->forward(std::span(kSeq).subspan(8));
  for (int i = 0; i < 4; ++i) EXPECT_LT(max_diff(all.row(8 + i), again.row(i)), 1e-4);
}

// Random feed / rollback walk: GPU logits must equal a fresh CPU model on
// the current sequence after every feed (step 4 rollback on the GPU).
TEST_F(Cuda, RollbackRandomWalkMatchesCpu) {
  auto gpu = tiny_cuda(4, WeightType::F32);
  auto cpu = specdec::testing::tiny_model(4);
  std::mt19937 rng(42);
  std::vector<int32_t> seq;
  for (int step = 0; step < 60; ++step) {
    if (!seq.empty() && rng() % 2 == 0) {
      const int keep = static_cast<int>(rng() % (seq.size() + 1));
      gpu->truncate_cache(keep);
      seq.resize(keep);
    }
    const int k = 1 + static_cast<int>(rng() % 6);
    std::vector<int32_t> add(k);
    for (auto& t : add) t = static_cast<int32_t>(rng() % 61);
    Logits got = gpu->forward(add);
    seq.insert(seq.end(), add.begin(), add.end());
    cpu->reset();
    Logits want = cpu->forward(seq, k);
    ASSERT_LT(max_diff(got.data, want.data), 1e-4) << "step " << step;
  }
}

TEST_F(Cuda, LongSequence) {
  auto cpu = specdec::testing::tiny_model(3);
  auto gpu = tiny_cuda(3, WeightType::F32);
  std::vector<int32_t> seq(400);
  for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>((i * 13) % 61);
  Logits a = cpu->forward(seq, 3), b = gpu->forward(seq, 3);
  EXPECT_LT(max_diff(a.data, b.data), 2e-4);
}

// Same, with the attention scratch capped so the 400 tokens go through
// attention in chunks of 7 (4 heads x 400 rows of scores each).
TEST_F(Cuda, ChunkedAttention) {
  auto cpu = specdec::testing::tiny_model(3);
  auto gpu = tiny_cuda(3, WeightType::F32);
  gpu->set_attention_scratch_limit(4 * 400 * 7);
  std::vector<int32_t> seq(400);
  for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>((i * 13) % 61);
  Logits a = cpu->forward(seq), b = gpu->forward(seq);
  EXPECT_LT(max_diff(a.data, b.data), 2e-4);
}

// The KV cache starts at 256 rows; growing it must keep the cached rows.
TEST_F(Cuda, CacheGrowthKeepsRows) {
  auto cpu = specdec::testing::tiny_model(5);
  auto gpu = tiny_cuda(5, WeightType::F32);
  std::vector<int32_t> seq(300);
  for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>((i * 7 + 3) % 61);
  gpu->forward(std::span(seq).subspan(0, 200));  // capacity 256
  Logits got = gpu->forward(std::span(seq).subspan(200));  // grows past 256, copying 200 rows
  EXPECT_LT(max_diff(got.data, cpu->forward(seq, 100).data), 2e-4);
}

// num_logits = 0 still fills the cache (like the CPU) and returns no rows.
TEST_F(Cuda, ZeroLogitsStillCaches) {
  auto cpu = specdec::testing::tiny_model(0);
  auto gpu = tiny_cuda(0, WeightType::F32);
  Logits none = gpu->forward(std::span(kSeq).subspan(0, 8), 0);
  EXPECT_EQ(none.rows, 0);
  EXPECT_EQ(gpu->cache_len(), 8);
  Logits rest = gpu->forward(std::span(kSeq).subspan(8));
  EXPECT_LT(max_diff(rest.data, cpu->forward(kSeq, 4).data), 1e-4);
}

// Tree attention through the chunked path, on a tree hanging off a long prefix.
TEST_F(Cuda, TreeWithChunkedAttention) {
  auto cpu = specdec::testing::tiny_model(6);
  auto gpu = tiny_cuda(6, WeightType::F32);
  gpu->set_attention_scratch_limit(4 * 60 * 3);  // 3 tokens per chunk
  std::vector<int32_t> prefix(50);
  for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = static_cast<int32_t>((i * 11) % 61);
  const std::vector<int32_t> tokens = {10, 11, 12, 13, 14, 15, 16, 17};
  const std::vector<int> parents = {-1, 0, 1, 0, 3, 3, -1, 6};
  cpu->forward(prefix);
  gpu->forward(prefix);
  Logits a = cpu->forward_tree(tokens, parents), b = gpu->forward_tree(tokens, parents);
  EXPECT_LT(max_diff(a.data, b.data), 1e-4);
}

TEST_F(Cuda, Bf16WeightsAreClose) {
  if (!bf16_gemm_supported()) GTEST_SKIP() << "no bf16 GEMM on this GPU";
  auto f32 = tiny_cuda(0, WeightType::F32);
  auto bf16 = tiny_cuda(0, WeightType::BF16);
  Logits a = f32->forward(kSeq), b = bf16->forward(kSeq);
  // bf16 keeps ~3 significant digits; this only guards against garbage.
  EXPECT_LT(max_diff(a.data, b.data), 0.1);
}

// Real models: logits against the Python reference, and greedy generation.
TEST_F(Cuda, QwenMatchesReference) {
  const std::string ref_dir = SPECDEC_REFERENCE_DIR;
  for (std::string role : {"draft", "target"}) {
    fs::path dir = fs::path(models_dir()) / (role == "draft" ? "Qwen2.5-0.5B-Instruct" : "Qwen2.5-1.5B-Instruct");
    if (!fs::exists(dir / "config.json")) GTEST_SKIP() << "models not found under " << models_dir();
    auto m = CudaModel::load(dir.string(), WeightType::F32);
    SafeTensors ref(ref_dir + "/logits_" + role + ".safetensors");
    auto ids64 = ref.to_int("input_ids");
    std::vector<int32_t> ids(ids64.begin(), ids64.end());
    Logits got = m->forward(ids);
    double d = max_diff(got.data, ref.to_float("logits"));
    std::cout << "  [" << role << "] CUDA f32 logits max |diff| vs transformers: " << d << "\n";
    EXPECT_LT(d, 2e-3);

    auto doc = json::parse_file(ref_dir + "/reference.json");
    int bf16_same = 0, total = 0;
    const bool bf16 = bf16_gemm_supported();
    auto mb = bf16 ? CudaModel::load(dir.string(), WeightType::BF16) : nullptr;
    for (const auto& p : doc.at("prompts").as_array()) {
      auto pid = p.at("prompt_ids").as_int_vector();
      std::vector<int32_t> prompt(pid.begin(), pid.end());
      auto want64 = p.at(role == "draft" ? "draft_greedy" : "target_greedy").as_int_vector();
      std::vector<int32_t> want(want64.begin(), want64.end());
      GenerateStats st;
      auto out = greedy_generate(*m, prompt, static_cast<int>(want.size()), {}, &st);
      EXPECT_EQ(out, want) << role << " " << p.at("task").as_string();
      std::cout << "  [" << role << "] " << p.at("task").as_string() << ": " << st.decode_tokens_per_second()
                << " tokens/s (f32)\n";
      if (!bf16) continue;
      auto outb = greedy_generate(*mb, prompt, static_cast<int>(want.size()));
      // Count the matching prefix: bf16 rounding eventually changes the text.
      size_t k = 0;
      while (k < want.size() && outb[k] == want[k]) ++k;
      bf16_same += static_cast<int>(k);
      total += static_cast<int>(want.size());
    }
    if (bf16)
      std::cout << "  [" << role << "] bf16 greedy matches f32 for " << bf16_same << "/" << total
                << " tokens (prefix per prompt)\n";
  }
}

TEST_F(Cuda, SpeculativeGreedyMatchesReference) {
  fs::path d = fs::path(models_dir()) / "Qwen2.5-0.5B-Instruct", t = fs::path(models_dir()) / "Qwen2.5-1.5B-Instruct";
  if (!fs::exists(d / "config.json") || !fs::exists(t / "config.json")) GTEST_SKIP() << "models not found";
  auto draft = CudaModel::load(d.string(), WeightType::F32);
  auto target = CudaModel::load(t.string(), WeightType::F32);
  auto doc = json::parse_file(std::string(SPECDEC_REFERENCE_DIR) + "/reference.json");
  for (const auto& p : doc.at("prompts").as_array()) {
    auto pid = p.at("prompt_ids").as_int_vector();
    std::vector<int32_t> prompt(pid.begin(), pid.end());
    auto want64 = p.at("target_greedy").as_int_vector();
    std::vector<int32_t> want(want64.begin(), want64.end());
    SpecConfig cfg;
    cfg.gamma = 4;
    cfg.max_new_tokens = static_cast<int>(want.size());
    ModelDrafter drafter(*draft);
    SpecStats st;
    EXPECT_EQ(speculative_generate(drafter, *target, prompt, cfg, &st), want) << p.at("task").as_string();
    std::cout << "  " << p.at("task").as_string() << ": alpha " << st.acceptance_rate() << ", "
              << st.tokens_per_second() << " tokens/s\n";
  }
}

// Tree attention on the real target: every node of a small tree of real
// tokens must get the logits a plain chain forward of its path gets.
// (Tiny-model tree tests against the CPU are in test_tree_backends.cpp.)
TEST_F(Cuda, QwenTreeNodesMatchTheirPaths) {
  fs::path dir = fs::path(models_dir()) / "Qwen2.5-1.5B-Instruct";
  if (!fs::exists(dir / "config.json")) GTEST_SKIP() << "models not found under " << models_dir();
  auto m = CudaModel::load(dir.string(), WeightType::F32);
  auto doc = json::parse_file(std::string(SPECDEC_REFERENCE_DIR) + "/reference.json");
  const auto& p = doc.at("prompts").as_array().at(0);
  auto pid = p.at("prompt_ids").as_int_vector();
  std::vector<int32_t> prompt(pid.begin(), pid.end());
  auto greedy64 = p.at("target_greedy").as_int_vector();
  // Branch A follows the target's greedy text; branch B starts with another token.
  const std::vector<int32_t> tokens = {int32_t(greedy64[0]), int32_t(greedy64[1]), int32_t(greedy64[2]),
                                       int32_t(greedy64[3]), 13, int32_t(greedy64[1])};
  const std::vector<int> parents = {-1, 0, 1, 1, -1, 4};
  m->forward(prompt);
  Logits tree = m->forward_tree(tokens, parents);
  double worst = 0;
  for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
    std::vector<int32_t> path;
    for (int a = i; a >= 0; a = parents[a]) path.insert(path.begin(), tokens[a]);
    m->truncate_cache(static_cast<int>(prompt.size()));
    Logits chain = m->forward(path, 1);
    const double d = max_diff(tree.row(i), chain.last());
    worst = std::max(worst, d);
    EXPECT_LT(d, 2e-3) << "node " << i;
    EXPECT_EQ(ops::argmax(tree.row(i)), ops::argmax(chain.last())) << "node " << i;
  }
  std::cout << "  tree vs chain logits max |diff| on the 1.5B target: " << worst << "\n";

  // Keep the greedy branch (nodes 0, 1, 2), then decode one more token: the
  // compacted cache must act like the chain prompt + those three tokens.
  m->truncate_cache(static_cast<int>(prompt.size()));
  m->forward_tree(tokens, parents);
  m->keep_tree_path(std::vector<int>{0, 1, 2});
  Logits kept = m->forward(std::vector<int32_t>{int32_t(greedy64[3])}, 1);
  m->truncate_cache(static_cast<int>(prompt.size()));
  Logits chain = m->forward(std::vector<int32_t>(tokens.begin(), tokens.begin() + 4), 1);
  EXPECT_LT(max_diff(kept.last(), chain.last()), 2e-3);
}

// Tree speculative decoding on the GPU gives exactly the reference greedy text.
TEST_F(Cuda, TreeSpeculativeGreedyMatchesReference) {
  fs::path d = fs::path(models_dir()) / "Qwen2.5-0.5B-Instruct", t = fs::path(models_dir()) / "Qwen2.5-1.5B-Instruct";
  if (!fs::exists(d / "config.json") || !fs::exists(t / "config.json")) GTEST_SKIP() << "models not found";
  auto draft = CudaModel::load(d.string(), WeightType::F32);
  auto target = CudaModel::load(t.string(), WeightType::F32);
  auto doc = json::parse_file(std::string(SPECDEC_REFERENCE_DIR) + "/reference.json");
  for (TreeShape shape : {TreeShape{4, 2, 2}, TreeShape{5, 3, 3}}) {
    for (const auto& p : doc.at("prompts").as_array()) {
      auto pid = p.at("prompt_ids").as_int_vector();
      std::vector<int32_t> prompt(pid.begin(), pid.end());
      auto want64 = p.at("target_greedy").as_int_vector();
      std::vector<int32_t> want(want64.begin(), want64.end());
      TreeDrafter drafter(*draft, shape);
      SpecStats st;
      EXPECT_EQ(tree_speculative_generate(drafter, *target, prompt, static_cast<int>(want.size()), {}, &st), want)
          << p.at("task").as_string() << " tree " << shape.depth << "x" << shape.width << "x" << shape.branch;
      std::cout << "  tree " << shape.depth << "x" << shape.width << "x" << shape.branch << " "
                << p.at("task").as_string() << ": " << st.tokens_per_round() << " tokens/round, "
                << st.tokens_per_second() << " tokens/s\n";
    }
  }
}

#endif  // SPECDEC_HAVE_CUDA
