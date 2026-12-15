// CUDA backend tests. Compiled only with -DSPECDEC_CUDA=ON and skipped when
// no GPU is visible. The CPU backend is the reference: it already matches
// transformers (test_reference.cpp), so the GPU must match the CPU.
#include <gtest/gtest.h>

#ifdef SPECDEC_HAVE_CUDA

#include <cuda_bf16.h>
#include <cuda_fp16.h>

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
#include "real_models.h"
#include "tiny_model.h"

using namespace specdec;
using specdec::testing::model_dir;
using specdec::testing::models_dir;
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

// The 16-bit weight types to test on this GPU (float16 works on all of them).
std::vector<WeightType> half_types() {
  if (bf16_gemm_supported()) return {WeightType::BF16, WeightType::F16};
  return {WeightType::F16};
}

const char* type_name(WeightType t) { return t == WeightType::BF16 ? "bf16" : t == WeightType::F16 ? "f16" : "f32"; }

// Tiny-model weights as CudaModel stores them in 16 bits: the matrices
// (embedding, projections) rounded to `t` the same way upload() does; norms
// and biases stay float32. A CPU model built from these differs from the GPU
// only in the GPU also rounding each matmul's input activations.
CpuModel::WeightFn rounded_weights(uint32_t seed, WeightType t) {
  return [base = specdec::testing::tiny_weights(seed), t](const std::string& name, const std::vector<int64_t>& shape) {
    std::vector<float> v = base(name, shape);
    if (name.find("norm") != std::string::npos || name.find("bias") != std::string::npos) return v;
    for (float& x : v)
      x = t == WeightType::BF16 ? __bfloat162float(__float2bfloat16(x)) : __half2float(__float2half_rn(x));
    return v;
  };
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
// the current sequence after every feed (rollback on the GPU).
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

// 16-bit weights against a CPU model with the same rounded weights. What is
// left is the rounding of activations before each matmul: up to ~0.09 in
// bf16 on these random tiny models (measured with a CPU emulation of it), and
// ~8x less in f16, which keeps 3 more mantissa bits. A conversion bug (wrong
// type, byte order, scaling) would be off by whole logits (they reach ~5).
// (The old check compared against unrounded f32 weights with a 0.1 bound,
// which the weight rounding alone already uses up.)
//
// The same bound holds for feeding the tokens one at a time against the
// batch. In f32 those agree to summation order (BatchedEqualsOneAtATime-
// AndTruncate), but in 16 bits they can differ by up to the rounding error
// itself: cuBLAS runs one row and many rows through different kernels, so a
// matmul output can differ in its last f32 bit, and that can round the next
// matmul's 16-bit input to the neighbouring value. A CPU emulation of exactly
// that (16-bit inputs, another summation order for one-row calls) over 60
// seeds gave f16 a median of 0.002 and a max of 0.010, and bf16 usually 5e-7
// (no input flipped) but up to 0.033; no row's argmax changed. A T4 measured
// f16 0.004 and bf16 5e-7. A wrong cache row or position would again be off
// by whole logits.
TEST_F(Cuda, HalfWeightsMatchRoundedCpu) {
  for (WeightType t : half_types()) {
    const double tol = t == WeightType::BF16 ? 0.15 : 0.03;
    double worst_vs_cpu = 0, worst_one_by_one = 0;
    for (uint32_t seed : {0u, 1u, 2u}) {
      CpuModel cpu(specdec::testing::tiny_config(), rounded_weights(seed, t));
      auto gpu = tiny_cuda(seed, t);
      Logits want = cpu.forward(kSeq), got = gpu->forward(kSeq);
      const double d = max_diff(got.data, want.data);
      EXPECT_LT(d, tol) << type_name(t) << " seed " << seed;
      worst_vs_cpu = std::max(worst_vs_cpu, d);

      gpu->reset();
      double one_by_one = 0;
      for (size_t i = 0; i < kSeq.size(); ++i)
        one_by_one = std::max(one_by_one, max_diff(gpu->forward(std::span(&kSeq[i], 1)).row(0), got.row(int(i))));
      EXPECT_LT(one_by_one, tol) << type_name(t) << " seed " << seed;
      worst_one_by_one = std::max(worst_one_by_one, one_by_one);
    }
    std::cout << "  " << type_name(t) << " vs CPU with rounded weights: max |diff| " << worst_vs_cpu
              << " (bound " << tol << ", 3 seeds)\n";
    std::cout << "  " << type_name(t) << " one token at a time vs batched: max |diff| " << worst_one_by_one
              << " (bound " << tol << ", 3 seeds)\n";
  }
}

// Real models: logits against the Python reference, and greedy generation.
TEST_F(Cuda, QwenMatchesReference) {
  const std::string ref_dir = SPECDEC_REFERENCE_DIR;
  for (std::string role : {"draft", "target"}) {
    fs::path dir = model_dir(role);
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
    }

    // 16-bit weights, one type at a time (the f32 model is still loaded):
    // how long greedy output stays identical to f32's, and decode speed.
    for (WeightType t : half_types()) {
      auto mh = CudaModel::load(dir.string(), t);
      int same = 0, total = 0;
      double tps = 0;
      for (const auto& p : doc.at("prompts").as_array()) {
        auto pid = p.at("prompt_ids").as_int_vector();
        std::vector<int32_t> prompt(pid.begin(), pid.end());
        auto want64 = p.at(role == "draft" ? "draft_greedy" : "target_greedy").as_int_vector();
        GenerateStats st;
        auto out = greedy_generate(*mh, prompt, static_cast<int>(want64.size()), {}, &st);
        size_t k = 0;  // matching prefix: rounding eventually changes the text
        while (k < want64.size() && out[k] == want64[k]) ++k;
        same += static_cast<int>(k);
        total += static_cast<int>(want64.size());
        tps += st.decode_tokens_per_second();
      }
      std::cout << "  [" << role << "] " << type_name(t) << " greedy matches f32 for " << same << "/" << total
                << " tokens (prefix per prompt), " << tps / doc.at("prompts").size() << " tokens/s\n";
    }
  }
}

TEST_F(Cuda, SpeculativeGreedyMatchesReference) {
  fs::path d = model_dir("draft"), t = model_dir("target");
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
  fs::path dir = model_dir("target");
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
  fs::path d = model_dir("draft"), t = model_dir("target");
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
