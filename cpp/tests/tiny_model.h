// A tiny Qwen2-shaped model with random weights, for tests that need a real
// forward pass but no downloads.
#pragma once

#include <memory>
#include <random>
#include <string>
#include <vector>

#include "specdec/cpu_model.h"

namespace specdec::testing {

inline ModelConfig tiny_config(int vocab = 61) {
  ModelConfig c;
  c.vocab_size = vocab;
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

// Random weights, drawn in the order the model constructors ask for them, so
// a CPU and a CUDA model built with the same seed get identical weights.
inline CpuModel::WeightFn tiny_weights(uint32_t seed, float scale = 0.3f) {
  auto rng = std::make_shared<std::mt19937>(seed);
  return [rng, scale](const std::string& name, const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    std::vector<float> v(n);
    bool is_norm = name.find("norm") != std::string::npos;
    std::normal_distribution<float> d(is_norm ? 1.f : 0.f, is_norm ? 0.1f : scale);
    for (auto& x : v) x = d(*rng);
    return v;
  };
}

inline std::unique_ptr<CpuModel> tiny_model(uint32_t seed = 0, int vocab = 61, float scale = 0.3f) {
  return std::make_unique<CpuModel>(tiny_config(vocab), tiny_weights(seed, scale));
}

}  // namespace specdec::testing
