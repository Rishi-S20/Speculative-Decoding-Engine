#include "specdec/cpu_model.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "specdec/ops.h"
#include "specdec/safetensors.h"
#include "specdec/thread_pool.h"

namespace specdec {

namespace {

// Stack several [rows_i, cols] matrices (or vectors) into one.
std::vector<float> concat(std::initializer_list<std::vector<float>> parts) {
  size_t total = 0;
  for (const auto& p : parts) total += p.size();
  std::vector<float> out;
  out.reserve(total);
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

}  // namespace

CpuModel::CpuModel(ModelConfig config, const WeightFn& w) : cfg_(std::move(config)) {
  cfg_.validate();
  const int64_t H = cfg_.hidden_size, I = cfg_.intermediate_size, V = cfg_.vocab_size;
  const int64_t Q = cfg_.q_dim(), KV = cfg_.kv_dim();

  embed_ = w("model.embed_tokens.weight", {V, H});
  norm_ = w("model.norm.weight", {H});
  if (!cfg_.tie_word_embeddings) lm_head_ = w("lm_head.weight", {V, H});

  layers_.resize(cfg_.num_layers);
  for (int l = 0; l < cfg_.num_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = layers_[l];
    L.attn_norm = w(p + "input_layernorm.weight", {H});
    // q, k and v read the same input, so one matmul with the three weight
    // matrices stacked does the work of three (fewer, bigger calls).
    L.wqkv = concat({w(p + "self_attn.q_proj.weight", {Q, H}),
                     w(p + "self_attn.k_proj.weight", {KV, H}),
                     w(p + "self_attn.v_proj.weight", {KV, H})});
    if (cfg_.attention_bias)
      L.bqkv = concat({w(p + "self_attn.q_proj.bias", {Q}), w(p + "self_attn.k_proj.bias", {KV}),
                       w(p + "self_attn.v_proj.bias", {KV})});
    L.wo = w(p + "self_attn.o_proj.weight", {H, Q});
    L.mlp_norm = w(p + "post_attention_layernorm.weight", {H});
    L.wgate_up = concat({w(p + "mlp.gate_proj.weight", {I, H}), w(p + "mlp.up_proj.weight", {I, H})});
    L.wdown = w(p + "mlp.down_proj.weight", {H, I});
  }
}

std::unique_ptr<CpuModel> CpuModel::load(const std::string& dir) {
  ModelConfig cfg = ModelConfig::from_dir(dir);
  SafeTensorsDir st(dir);
  // Some checkpoints say tie_word_embeddings=false yet ship no lm_head, and
  // vice versa; trust the file.
  if (!st.contains("lm_head.weight")) cfg.tie_word_embeddings = true;
  return std::make_unique<CpuModel>(
      cfg, [&](const std::string& name, const std::vector<int64_t>& shape) {
        return st.to_float(name, shape);
      });
}

size_t CpuModel::weight_bytes() const {
  size_t n = embed_.size() + norm_.size() + lm_head_.size();
  for (const auto& L : layers_)
    n += L.attn_norm.size() + L.wqkv.size() + L.bqkv.size() + L.wo.size() + L.mlp_norm.size() +
         L.wgate_up.size() + L.wdown.size();
  return n * sizeof(float);
}

void CpuModel::ensure_capacity(int len) {
  if (len <= capacity_) return;
  if (len > cfg_.max_position_embeddings)
    throw std::runtime_error("CpuModel: sequence of " + std::to_string(len) +
                             " tokens exceeds max_position_embeddings");
  int cap = std::max({len, 2 * capacity_, 256});
  cap = std::min(cap, cfg_.max_position_embeddings);
  const size_t sz = static_cast<size_t>(cap) * cfg_.kv_dim();
  for (auto& L : layers_) {
    L.k_cache.resize(sz);
    L.v_cache.resize(sz);
  }
  capacity_ = cap;
}

void CpuModel::truncate_cache(int len) {
  if (len < 0 || len > cache_len_)
    throw std::runtime_error("CpuModel::truncate_cache: " + std::to_string(len) +
                             " is outside [0, " + std::to_string(cache_len_) + "]");
  // The stale entries past `len` are simply overwritten by the next forward().
  cache_len_ = len;
}

Logits CpuModel::forward(std::span<const int32_t> tokens, int num_logits) {
  return forward_with_hidden_states(tokens, num_logits, nullptr);
}

Logits CpuModel::forward_with_hidden_states(std::span<const int32_t> tokens, int num_logits,
                                            std::vector<std::vector<float>>* hidden_states) {
  const int n = static_cast<int>(tokens.size());
  if (n == 0) throw std::runtime_error("CpuModel::forward: no tokens");
  if (num_logits < 0 || num_logits > n) num_logits = n;

  const int H = cfg_.hidden_size, I = cfg_.intermediate_size, V = cfg_.vocab_size;
  const int Q = cfg_.q_dim(), KV = cfg_.kv_dim(), QKV = Q + 2 * KV;
  const int past = cache_len_;
  ensure_capacity(past + n);

  std::vector<int> positions(n);
  for (int i = 0; i < n; ++i) positions[i] = past + i;

  // Residual stream x [n, H] starts as the token embeddings.
  std::vector<float> x(static_cast<size_t>(n) * H);
  for (int i = 0; i < n; ++i) {
    const int t = tokens[i];
    if (t < 0 || t >= V) throw std::runtime_error("CpuModel::forward: token id " + std::to_string(t) + " out of range");
    std::memcpy(&x[static_cast<size_t>(i) * H], &embed_[static_cast<size_t>(t) * H], H * sizeof(float));
  }
  if (hidden_states) {
    hidden_states->clear();
    hidden_states->push_back(x);
  }

  std::vector<float> h(static_cast<size_t>(n) * H);
  std::vector<float> qkv(static_cast<size_t>(n) * QKV);
  std::vector<float> q(static_cast<size_t>(n) * Q);
  std::vector<float> att(static_cast<size_t>(n) * Q);
  std::vector<float> proj(static_cast<size_t>(n) * H);
  std::vector<float> gate_up(static_cast<size_t>(n) * 2 * I);
  std::vector<float> act(static_cast<size_t>(n) * I);

  for (int l = 0; l < cfg_.num_layers; ++l) {
    Layer& L = layers_[l];

    // ---- attention block
    ops::rmsnorm(x.data(), L.attn_norm.data(), n, H, cfg_.rms_norm_eps, h.data());
    ops::linear(h.data(), n, H, L.wqkv.data(), L.bqkv.empty() ? nullptr : L.bqkv.data(), QKV, qkv.data());

    // Split the fused output; keys/values go straight into the cache at
    // rows past..past+n-1.
    float* kc = L.k_cache.data() + static_cast<size_t>(past) * KV;
    float* vc = L.v_cache.data() + static_cast<size_t>(past) * KV;
    for (int i = 0; i < n; ++i) {
      const float* row = &qkv[static_cast<size_t>(i) * QKV];
      std::memcpy(&q[static_cast<size_t>(i) * Q], row, Q * sizeof(float));
      std::memcpy(kc + static_cast<size_t>(i) * KV, row + Q, KV * sizeof(float));
      std::memcpy(vc + static_cast<size_t>(i) * KV, row + Q + KV, KV * sizeof(float));
    }
    ops::rope(q.data(), n, cfg_.num_heads, cfg_.head_dim, positions.data(), cfg_.rope_theta);
    ops::rope(kc, n, cfg_.num_kv_heads, cfg_.head_dim, positions.data(), cfg_.rope_theta);

    ops::attention(q.data(), L.k_cache.data(), L.v_cache.data(), n, past, cfg_.num_heads,
                   cfg_.num_kv_heads, cfg_.head_dim, att.data());
    ops::linear(att.data(), n, Q, L.wo.data(), nullptr, H, proj.data());
    ops::add_inplace(x.data(), proj.data(), static_cast<int64_t>(n) * H);

    // ---- MLP block (SwiGLU)
    ops::rmsnorm(x.data(), L.mlp_norm.data(), n, H, cfg_.rms_norm_eps, h.data());
    ops::linear(h.data(), n, H, L.wgate_up.data(), nullptr, 2 * I, gate_up.data());
    for (int i = 0; i < n; ++i) {
      const float* gu = &gate_up[static_cast<size_t>(i) * 2 * I];
      ops::silu_mul(gu, gu + I, I, &act[static_cast<size_t>(i) * I]);
    }
    ops::linear(act.data(), n, I, L.wdown.data(), nullptr, H, proj.data());
    ops::add_inplace(x.data(), proj.data(), static_cast<int64_t>(n) * H);

    if (hidden_states) hidden_states->push_back(x);
  }
  cache_len_ = past + n;

  // Final norm + lm_head, only for the rows the caller wants.
  const int first = n - num_logits;
  ops::rmsnorm(x.data() + static_cast<size_t>(first) * H, norm_.data(), num_logits, H,
               cfg_.rms_norm_eps, h.data());
  Logits out;
  out.rows = num_logits;
  out.vocab = V;
  out.data.resize(static_cast<size_t>(num_logits) * V);
  const float* head = lm_head_.empty() ? embed_.data() : lm_head_.data();
  ops::linear(h.data(), num_logits, H, head, nullptr, V, out.data.data());
  return out;
}

}  // namespace specdec
