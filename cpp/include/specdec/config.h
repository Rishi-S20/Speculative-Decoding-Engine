// Model hyper-parameters, read from a Hugging Face config.json.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace specdec {

struct ModelConfig {
  std::string model_type = "qwen2";
  int vocab_size = 0;
  int hidden_size = 0;         // d_model
  int intermediate_size = 0;   // MLP width
  int num_layers = 0;
  int num_heads = 0;           // query heads
  int num_kv_heads = 0;        // key/value heads (grouped-query attention)
  int head_dim = 0;            // hidden_size / num_heads unless set explicitly
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  int max_position_embeddings = 32768;
  bool tie_word_embeddings = false;
  bool attention_bias = true;  // Qwen2 has biases on q/k/v (not on o)
  std::vector<int> eos_token_ids;

  // Query heads that share one key/value head.
  int group_size() const { return num_heads / num_kv_heads; }
  int q_dim() const { return num_heads * head_dim; }
  int kv_dim() const { return num_kv_heads * head_dim; }

  // Reads `<dir>/config.json` (and eos ids from generation_config.json when present).
  static ModelConfig from_dir(const std::string& dir);
  static ModelConfig from_json_text(const std::string& text);

  // Throws std::runtime_error if the values are inconsistent or unsupported.
  void validate() const;
};

}  // namespace specdec
