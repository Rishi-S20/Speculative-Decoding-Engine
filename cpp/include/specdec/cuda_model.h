// Qwen2 / Llama decoder on an NVIDIA GPU (CUDA kernels + cuBLAS).
//
// Same maths and same Model interface as CpuModel; only built when CMake is
// configured with -DSPECDEC_CUDA=ON. This header has no CUDA includes, so
// plain C++ code can use it.
//
// Weights can live on the GPU as float32 (exact comparisons against the
// Python reference; 1.5B needs ~6 GB) or as 16-bit floats (half the memory,
// needed for a 7B target on a 24 GB card): bfloat16 on Ampere and newer,
// float16 on older cards (T4, V100). Those have no bfloat16 tensor cores, so
// cuBLAS falls back to a slow kernel for bfloat16 matmuls over more than one
// row: on a T4, verifying 2-33 tokens took 3-6x as long as decoding one,
// against 1.0-2.4x with float16 (see cpp/bench/results_cuda_t4.md).
// Activations, the KV cache and all reductions are float32 either way; only
// the inputs of each matrix multiply are rounded to the weights' type.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "specdec/cpu_model.h"  // for CpuModel::WeightFn
#include "specdec/model.h"

namespace specdec {

enum class WeightType { F32, BF16, F16 };

class CudaModel : public Model {
 public:
  CudaModel(ModelConfig config, const CpuModel::WeightFn& weights, WeightType wtype, int device = 0);
  ~CudaModel() override;

  static std::unique_ptr<CudaModel> load(const std::string& dir, WeightType wtype = WeightType::BF16,
                                         int device = 0);
  // True if the CUDA runtime finds at least one GPU.
  static bool device_available();
  // True if the GPU has bfloat16 tensor cores (compute capability 8.0+). If
  // not, use WeightType::F16 for 16-bit weights.
  static bool fast_bf16(int device = 0);

  const ModelConfig& config() const override;
  Logits forward(std::span<const int32_t> tokens, int num_logits = -1) override;
  int cache_len() const override;
  void truncate_cache(int len) override;

  // As CpuModel::forward_with_hidden_states (copies each layer's output back).
  Logits forward_with_hidden_states(std::span<const int32_t> tokens, int num_logits,
                                    std::vector<std::vector<float>>* hidden_states);

  // Token trees; see Model. Same semantics as CpuModel's.
  bool supports_tree() const override { return true; }
  void begin_tree() override;
  Logits forward_tree(std::span<const int32_t> tokens, std::span<const int> parents,
                      int num_logits = -1) override;
  void keep_tree_path(std::span<const int> path) override;

  size_t weight_bytes() const;

  // Attention works through the new tokens in chunks so its score scratch
  // stays under this many floats (default 64M, 256 MB). Tests lower it to
  // exercise the chunking on small inputs.
  void set_attention_scratch_limit(size_t floats);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace specdec
