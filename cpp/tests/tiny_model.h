// A tiny Qwen2-shaped model with random weights, for tests that need a real
// forward pass but no downloads.
#pragma once

#include <cmath>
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
    const float mean = is_norm ? 1.f : 0.f, stddev = is_norm ? 0.1f : scale;
    // Box-Muller on raw mt19937 output: unlike std::normal_distribution
    // (which differs between libstdc++ and libc++), this gives the same
    // weights on Linux and macOS, so test outcomes don't depend on the OS.
    auto uniform = [&] { return ((*rng)() + 0.5) / 4294967296.0; };  // (0, 1)
    for (auto& x : v) {
      const double r = std::sqrt(-2.0 * std::log(uniform())), t = 6.283185307179586 * uniform();
      x = mean + stddev * static_cast<float>(r * std::cos(t));
    }
    return v;
  };
}

inline std::unique_ptr<CpuModel> tiny_model(uint32_t seed = 0, int vocab = 61, float scale = 0.3f,
                                            int kv_block_size = 16) {
  return std::make_unique<CpuModel>(tiny_config(vocab), tiny_weights(seed, scale), kv_block_size);
}

}  // namespace specdec::testing
