#include "specdec/config.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include "specdec/json.h"

namespace specdec {

namespace {

// Adds the id or ids in `v` (a number or an array) to `out`, skipping repeats.
void add_eos(std::vector<int>& out, const json::Value* v) {
  if (!v || v->is_null()) return;
  auto push = [&](int id) {
    if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
  };
  if (v->is_number()) push(static_cast<int>(v->as_int()));
  else if (v->is_array())
    for (const auto& e : v->as_array()) push(static_cast<int>(e.as_int()));
}

ModelConfig from_value(const json::Value& j) {
  ModelConfig c;
  if (const auto* mt = j.find("model_type"); mt && mt->is_string()) c.model_type = mt->as_string();
  c.vocab_size = static_cast<int>(j.at("vocab_size").as_int());
  c.hidden_size = static_cast<int>(j.at("hidden_size").as_int());
  c.intermediate_size = static_cast<int>(j.at("intermediate_size").as_int());
  c.num_layers = static_cast<int>(j.at("num_hidden_layers").as_int());
  c.num_heads = static_cast<int>(j.at("num_attention_heads").as_int());
  c.num_kv_heads = static_cast<int>(j.int_or("num_key_value_heads", c.num_heads));
  // (num_heads == 0 is caught by validate(); don't divide by it here.)
  c.head_dim = static_cast<int>(j.int_or("head_dim", c.num_heads > 0 ? c.hidden_size / c.num_heads : 0));
  c.rms_norm_eps = static_cast<float>(j.number_or("rms_norm_eps", 1e-6));
  c.rope_theta = static_cast<float>(j.number_or("rope_theta", 10000.0));
  c.max_position_embeddings = static_cast<int>(j.int_or("max_position_embeddings", 32768));
  c.tie_word_embeddings = j.bool_or("tie_word_embeddings", false);
  c.attention_bias = j.bool_or("attention_bias", c.model_type == "qwen2");
  add_eos(c.eos_token_ids, j.find("eos_token_id"));

  if (const auto* rs = j.find("rope_scaling"); rs && !rs->is_null())
    throw std::runtime_error("config: rope_scaling is not supported yet");
  if (j.bool_or("use_sliding_window", false))
    throw std::runtime_error("config: sliding-window attention is not supported yet");
  return c;
}

}  // namespace

ModelConfig ModelConfig::from_dir(const std::string& dir) {
  namespace fs = std::filesystem;
  ModelConfig c = from_value(json::parse_file((fs::path(dir) / "config.json").string()));
  fs::path gen = fs::path(dir) / "generation_config.json";
  if (fs::exists(gen)) {
    // generation_config.json lists every token that ends a reply (for Qwen
    // instruct models that is both <|im_end|> and <|endoftext|>).
    json::Value g = json::parse_file(gen.string());
    add_eos(c.eos_token_ids, g.find("eos_token_id"));
  }
  c.validate();
  return c;
}

void ModelConfig::validate() const {
  auto need = [](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("config: ") + what);
  };
  need(model_type == "qwen2" || model_type == "llama", "only qwen2 / llama architectures are supported");
  need(vocab_size > 0 && hidden_size > 0 && intermediate_size > 0, "sizes must be positive");
  need(num_layers > 0 && num_heads > 0 && num_kv_heads > 0, "layer/head counts must be positive");
  need(num_heads % num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads");
  need(head_dim > 0 && head_dim % 2 == 0, "head_dim must be even (RoPE rotates pairs)");
}

}  // namespace specdec
