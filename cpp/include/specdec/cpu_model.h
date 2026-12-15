// Qwen2 / Llama-style decoder running on the CPU in float32.
//
// Per layer (pre-norm residual blocks):
//   h  = x + o_proj( attention( rope(q_proj(rmsnorm(x))), rope(k_proj(..)), v_proj(..) ) )
//   x' = h + down_proj( silu(gate_proj(rmsnorm(h))) * up_proj(rmsnorm(h)) )
// then a final RMSNorm and lm_head (tied to the embedding matrix for Qwen2.5
// 0.5B/1.5B).
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "specdec/config.h"
#include "specdec/kv_cache.h"
#include "specdec/model.h"

namespace specdec {

class CpuModel : public Model {
 public:
  // Returns the float32 values of a named Hugging Face weight, checking it
  // has `shape`. Lets tests build models from made-up weights.
  using WeightFn =
      std::function<std::vector<float>(const std::string& name, const std::vector<int64_t>& shape)>;

  // kv_block_size: token rows per KV-cache block (see kv_cache.h).
  CpuModel(ModelConfig config, const WeightFn& weights, int kv_block_size = 16);

  // Load from a Hugging Face model directory (config.json + *.safetensors).
  static std::unique_ptr<CpuModel> load(const std::string& dir);

  const ModelConfig& config() const override { return cfg_; }
  Logits forward(std::span<const int32_t> tokens, int num_logits = -1) override;
  int cache_len() const override { return kv_.length(); }
  void truncate_cache(int len) override;

  // Like forward(), and also returns the residual stream for each new token
  // after the embedding (index 0) and after each layer (index 1..num_layers),
  // matching Hugging Face's `output_hidden_states` (whose last entry has the
  // final norm applied; ours is the raw residual, the test accounts for that).
  // Each entry is [tokens.size(), hidden_size].
  Logits forward_with_hidden_states(std::span<const int32_t> tokens, int num_logits,
                                    std::vector<std::vector<float>>* hidden_states);

  // Token trees (step 7); see Model.
  bool supports_tree() const override { return true; }
  void begin_tree() override;
  Logits forward_tree(std::span<const int32_t> tokens, std::span<const int> parents) override;
  void keep_tree_path(std::span<const int> path) override;

  size_t weight_bytes() const;
  const PagedKvCache& kv_cache() const { return kv_; }
  PagedKvCache& kv_cache() { return kv_; }

 private:
  struct Layer {
    std::vector<float> attn_norm;  // [hidden]
    std::vector<float> wqkv;       // [q_dim + 2*kv_dim, hidden]  q, k, v stacked
    std::vector<float> bqkv;       // [q_dim + 2*kv_dim] (empty if no bias)
    std::vector<float> wo;         // [hidden, q_dim]
    std::vector<float> mlp_norm;   // [hidden]
    std::vector<float> wgate_up;   // [2*intermediate, hidden]  gate, up stacked
    std::vector<float> wdown;      // [hidden, intermediate]
  };

  // Tree layout for run(): positions per new token and, in CSR form, the
  // extra (tree) cache rows each may attend to besides rows < base.
  struct TreeInput {
    int base = 0;
    std::vector<int> positions, offsets, rows;
  };
  Logits run(std::span<const int32_t> tokens, const TreeInput* tree, int num_logits,
             std::vector<std::vector<float>>* hidden_states);

  ModelConfig cfg_;
  // Open tree: cache rows >= tree_base_ are tree nodes (-1: no open tree).
  int tree_base_ = -1;
  std::vector<int> tree_parents_, tree_depth_;
  std::vector<float> embed_;    // [vocab, hidden]
  std::vector<float> norm_;     // [hidden]
  std::vector<float> lm_head_;  // [vocab, hidden]; empty when tied to embed_
  std::vector<Layer> layers_;
  PagedKvCache kv_;
};

}  // namespace specdec
