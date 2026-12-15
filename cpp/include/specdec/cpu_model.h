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

  // ---- Tree verification (step 7)
  //
  // Feed a tree of new tokens in one pass. parents[i] is the index of node
  // i's parent among `tokens` (it must be < i), or -1 if node i follows the
  // last cached token directly. Node i gets position cache_len() + depth(i)
  // and attends to the whole cache plus its own ancestors, so its logits are
  // exactly those of the sequence cache + (root..i path). All nodes are
  // appended to the cache in node order; call keep_tree_path() afterwards.
  // Returns logits for every node.
  Logits forward_tree(std::span<const int32_t> tokens, std::span<const int> parents);

  // After forward_tree() fed nodes at rows past..past+n-1: keep the rows of
  // `path` (node indices, root first, each the parent of the next) and move
  // them to rows past, past+1, ..., then drop the other nodes. Their keys
  // were rotated for position past + depth, which is exactly where they land.
  void keep_tree_path(int past, std::span<const int> path);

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

  Logits run(std::span<const int32_t> tokens, std::span<const int> parents, int num_logits,
             std::vector<std::vector<float>>* hidden_states);

  ModelConfig cfg_;
  std::vector<int> tree_parents_;  // parents from the last forward_tree(), for checking paths
  std::vector<float> embed_;    // [vocab, hidden]
  std::vector<float> norm_;     // [hidden]
  std::vector<float> lm_head_;  // [vocab, hidden]; empty when tied to embed_
  std::vector<Layer> layers_;
  PagedKvCache kv_;
};

}  // namespace specdec
