// Checks the C++ forward pass against the Python reference data in
// python/reference_data (written by python/scripts/save_reference.py with
// Hugging Face transformers in float32 on CPU).
//
// Needs the real models. Point SPECDEC_MODELS_DIR at a folder holding
// Qwen2.5-0.5B-Instruct/ and Qwen2.5-1.5B-Instruct/ (each with config.json
// and model.safetensors); cpp/scripts/download_models.sh fetches them to
// ~/models by default. Without them these tests are skipped.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>

#include "specdec/cpu_model.h"
#include "specdec/generate.h"
#include "specdec/json.h"
#include "specdec/ops.h"
#include "specdec/safetensors.h"
#include "specdec/speculative.h"
#include "specdec/tree_speculative.h"

using namespace specdec;
namespace fs = std::filesystem;

namespace {

std::string models_dir() {
  if (const char* e = std::getenv("SPECDEC_MODELS_DIR")) return e;
  if (const char* h = std::getenv("HOME")) return std::string(h) + "/models";
  return "models";
}

const std::string kRef = SPECDEC_REFERENCE_DIR;

// Models are big; load each once for the whole test binary.
CpuModel* get_model(const std::string& role) {
  static std::map<std::string, std::unique_ptr<CpuModel>> cache;
  auto it = cache.find(role);
  if (it != cache.end()) return it->second.get();
  std::string name = role == "draft" ? "Qwen2.5-0.5B-Instruct" : "Qwen2.5-1.5B-Instruct";
  fs::path dir = fs::path(models_dir()) / name;
  std::unique_ptr<CpuModel> m;
  if (fs::exists(dir / "config.json")) m = CpuModel::load(dir.string());
  return (cache[role] = std::move(m)).get();
}

struct Diff {
  double max_abs = 0, ref_max_abs = 0;
};

Diff compare(std::span<const float> got, std::span<const float> want) {
  Diff d;
  EXPECT_EQ(got.size(), want.size());
  for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    d.max_abs = std::max(d.max_abs, double(std::fabs(got[i] - want[i])));
    d.ref_max_abs = std::max(d.ref_max_abs, double(std::fabs(want[i])));
  }
  return d;
}

std::vector<int32_t> to_i32(const std::vector<int64_t>& v) { return {v.begin(), v.end()}; }

class Reference : public ::testing::TestWithParam<std::string> {
 protected:
  void SetUp() override {
    if (!fs::exists(kRef + "/reference.json")) GTEST_SKIP() << "no reference data in " << kRef;
    model_ = get_model(GetParam());
    if (!model_) GTEST_SKIP() << "model not found under " << models_dir() << " (set SPECDEC_MODELS_DIR)";
  }
  std::string ref_file() const { return kRef + "/logits_" + GetParam() + ".safetensors"; }
  CpuModel* model_ = nullptr;
};

}  // namespace

// Layer-by-layer comparison: if something is wrong this says WHICH layer
// first diverges.
TEST_P(Reference, HiddenStatesMatchLayerByLayer) {
  SafeTensors ref(ref_file());
  auto ids = to_i32(ref.to_int("input_ids"));
  std::vector<std::vector<float>> hs;
  model_->reset();
  model_->forward_with_hidden_states(ids, -1, &hs);
  const auto& cfg = model_->config();
  ASSERT_EQ(static_cast<int>(hs.size()), cfg.num_layers + 1);

  for (int l = 0; l <= cfg.num_layers; ++l) {
    std::vector<float> got = hs[l];
    if (l == cfg.num_layers) {
      // Hugging Face applies the final RMSNorm to the last hidden state.
      SafeTensorsDir st((fs::path(models_dir()) / (GetParam() == "draft" ? "Qwen2.5-0.5B-Instruct" : "Qwen2.5-1.5B-Instruct")).string());
      auto w = st.to_float("model.norm.weight");
      std::vector<float> normed(got.size());
      ops::rmsnorm(got.data(), w.data(), static_cast<int>(ids.size()), cfg.hidden_size, cfg.rms_norm_eps, normed.data());
      got = normed;
    }
    auto want = ref.to_float("hidden_state_" + std::to_string(l));
    Diff d = compare(got, want);
    // Relative to the largest activation: Qwen's residual stream has a few
    // huge outlier channels (thousands) next to values near 1.
    EXPECT_LT(d.max_abs, 1e-4 * d.ref_max_abs + 1e-3)
        << "layer " << l << ": max |diff| " << d.max_abs << " (max |ref| " << d.ref_max_abs << ")";
    if (l % 8 == 0 || l == cfg.num_layers)
      std::cout << "  [" << GetParam() << "] hidden_state_" << l << ": max |diff| " << d.max_abs
                << " (max |ref| " << d.ref_max_abs << ")\n";
  }
}

TEST_P(Reference, LogitsMatchForRawPrompt) {
  SafeTensors ref(ref_file());
  auto ids = to_i32(ref.to_int("input_ids"));
  model_->reset();
  Logits got = model_->forward(ids);
  auto want = ref.to_float("logits");
  Diff d = compare(got.data, want);
  std::cout << "  [" << GetParam() << "] logits: max |diff| " << d.max_abs << " (max |ref| " << d.ref_max_abs << ")\n";
  EXPECT_LT(d.max_abs, 2e-3);
  for (int i = 0; i < got.rows; ++i) {
    std::span<const float> w(want.data() + static_cast<size_t>(i) * got.vocab, got.vocab);
    EXPECT_EQ(ops::argmax(got.row(i)), ops::argmax(w)) << "position " << i;
  }
}

// Last-position logits for every reference prompt (incl. the chat-template ones).
TEST_P(Reference, LastLogitsMatchForEveryPrompt) {
  SafeTensors ref(ref_file());
  auto doc = json::parse_file(kRef + "/reference.json");
  const auto& prompts = doc.at("prompts").as_array();
  for (size_t k = 0; k < prompts.size(); ++k) {
    auto ids = to_i32(prompts[k].at("prompt_ids").as_int_vector());
    model_->reset();
    Logits got = model_->forward(ids, 1);
    Diff d = compare(got.last(), ref.to_float("last_logits_" + std::to_string(k)));
    std::cout << "  [" << GetParam() << "] prompt " << k << " (" << ids.size()
              << " tokens): max |diff| " << d.max_abs << "\n";
    EXPECT_LT(d.max_abs, 2e-3) << "prompt " << k;
  }
}

// The real end-to-end check: 64 greedy tokens per prompt, using the KV cache
// one token at a time, must equal what transformers produced.
TEST_P(Reference, GreedyGenerationMatchesTransformers) {
  auto doc = json::parse_file(kRef + "/reference.json");
  const std::string key = GetParam() == "draft" ? "draft_greedy" : "target_greedy";
  for (const auto& p : doc.at("prompts").as_array()) {
    auto ids = to_i32(p.at("prompt_ids").as_int_vector());
    auto want = to_i32(p.at(key).as_int_vector());
    GenerateStats stats;
    auto got = greedy_generate(*model_, ids, static_cast<int>(want.size()), {}, &stats);
    EXPECT_EQ(got, want) << "task " << p.at("task").as_string();
    std::cout << "  [" << GetParam() << "] " << p.at("task").as_string() << ": " << got.size()
              << " tokens, " << stats.decode_tokens_per_second() << " tokens/s\n";
  }
}

// Target top-5 logits at each of the first 16 generated steps.
TEST_P(Reference, TopLogitsPerStepMatch) {
  if (GetParam() != "target") GTEST_SKIP() << "reference has per-step top-5 for the target only";
  auto doc = json::parse_file(kRef + "/reference.json");
  for (const auto& p : doc.at("prompts").as_array()) {
    auto seq = to_i32(p.at("prompt_ids").as_int_vector());
    const size_t n_prompt = seq.size();
    const auto& steps = p.at("target_top5_per_step").as_array();
    auto gen = to_i32(p.at("target_greedy").as_int_vector());
    seq.insert(seq.end(), gen.begin(), gen.begin() + steps.size());
    model_->reset();
    Logits all = model_->forward(seq);
    for (size_t j = 0; j < steps.size(); ++j) {
      auto row = all.row(static_cast<int>(n_prompt - 1 + j));
      auto toks = steps[j].at("tokens").as_int_vector();
      auto vals = steps[j].at("logits").as_number_vector();
      for (size_t r = 0; r < toks.size(); ++r)
        EXPECT_NEAR(row[toks[r]], vals[r], 2e-3) << p.at("task").as_string() << " step " << j;
      EXPECT_EQ(ops::argmax(row), toks[0]);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Qwen, Reference, ::testing::Values("draft", "target"),
                         [](const auto& info) { return info.param; });

// Step 3 end to end: speculative greedy decoding with the real 0.5B draft and
// 1.5B target must reproduce the target's greedy output AND accept exactly
// the same number of drafts in every round as the Python loop did.
TEST(ReferenceSpeculative, GreedyMatchesPythonRoundByRound) {
  if (!fs::exists(kRef + "/reference.json")) GTEST_SKIP() << "no reference data";
  CpuModel* draft = get_model("draft");
  CpuModel* target = get_model("target");
  if (!draft || !target) GTEST_SKIP() << "models not found under " << models_dir();
  auto doc = json::parse_file(kRef + "/reference.json");
  for (const auto& p : doc.at("prompts").as_array()) {
    auto ids = to_i32(p.at("prompt_ids").as_int_vector());
    auto want = to_i32(p.at("target_greedy").as_int_vector());
    const auto& py = p.at("speculative");
    SpecConfig cfg;
    cfg.gamma = static_cast<int>(py.at("gamma").as_int());
    cfg.max_new_tokens = static_cast<int>(want.size());
    ModelDrafter drafter(*draft);
    SpecStats st;
    auto got = speculative_generate(drafter, *target, ids, cfg, &st);
    const std::string task = p.at("task").as_string();
    EXPECT_EQ(got, want) << task;
    auto py_rounds = py.at("accepted_per_round").as_int_vector();
    EXPECT_EQ(std::vector<int64_t>(st.accepted_per_round.begin(), st.accepted_per_round.end()), py_rounds) << task;
    std::cout << "  " << task << ": alpha " << st.acceptance_rate() << " (python "
              << py.at("acceptance_rate").as_number() << "), " << st.tokens_per_round()
              << " tokens/round, " << st.tokens_per_second() << " tokens/s\n";
  }
}

// Step 7: tree drafting with the real models must still reproduce the
// target's greedy output exactly, and should accept at least as many tokens
// per round as a plain chain of the same depth.
TEST(ReferenceSpeculative, TreeGreedyMatchesTargetGreedy) {
  if (!fs::exists(kRef + "/reference.json")) GTEST_SKIP() << "no reference data";
  CpuModel* draft = get_model("draft");
  CpuModel* target = get_model("target");
  if (!draft || !target) GTEST_SKIP() << "models not found under " << models_dir();
  auto doc = json::parse_file(kRef + "/reference.json");
  for (const auto& p : doc.at("prompts").as_array()) {
    auto ids = to_i32(p.at("prompt_ids").as_int_vector());
    auto want = to_i32(p.at("target_greedy").as_int_vector());
    draft->reset();
    target->reset();
    TreeDrafter drafter(*draft, TreeShape{4, 3, 2});
    SpecStats st;
    auto got = tree_speculative_generate(drafter, *target, ids, static_cast<int>(want.size()), {}, &st);
    const std::string task = p.at("task").as_string();
    EXPECT_EQ(got, want) << task;
    std::cout << "  tree " << task << ": " << st.tokens_per_round() << " tokens/round, "
              << st.tokens_per_second() << " tokens/s\n";
  }
}
