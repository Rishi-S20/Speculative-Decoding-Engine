#include "specdec/cpu_model.h"

#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>

#include "specdec/ops.h"
#include "specdec/safetensors.h"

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

namespace {
ModelConfig validated(ModelConfig c) {
  c.validate();
  return c;
}
}  // namespace

CpuModel::CpuModel(ModelConfig config, const WeightFn& w, int kv_block_size)
    : cfg_(validated(std::move(config))),
      kv_(cfg_.num_layers, cfg_.kv_dim(), kv_block_size) {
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
      std::move(cfg), [&](const std::string& name, const std::vector<int64_t>& shape) {
        return st.to_float(name, shape);
      });
}

void CpuModel::truncate_cache(int len) {
  // Frees whole blocks past `len`; rows left in the last kept block are
  // overwritten by the next forward().
  kv_.truncate(len);
  tree_.close();
}

Logits CpuModel::forward(std::span<const int32_t> tokens, int num_logits) {
  return forward_with_hidden_states(tokens, num_logits, nullptr);
}

Logits CpuModel::forward_with_hidden_states(std::span<const int32_t> tokens, int num_logits,
                                            std::vector<std::vector<float>>* hidden_states) {
  require_no_open_tree("CpuModel::forward");
  tree_.close();
  return run(tokens, nullptr, num_logits, hidden_states);
}

void CpuModel::require_no_open_tree(const char* who) const {
  if (tree_.is_open() && kv_.length() > tree_.base())
    throw std::runtime_error(std::string(who) +
                             ": a token tree is open; call keep_tree_path() or truncate_cache() first");
}

void CpuModel::begin_tree() {
  require_no_open_tree("CpuModel::begin_tree");
  tree_.begin(kv_.length());
}

Logits CpuModel::forward_tree(std::span<const int32_t> tokens, std::span<const int> parents,
                              int num_logits) {
  if (!tree_.is_open()) tree_.begin(kv_.length());
  if (parents.size() != tokens.size())
    throw std::invalid_argument("CpuModel::forward_tree: need one parent per token");
  const TokenTree::Layout layout = tree_.layout(parents);
  Logits out = run(tokens, &layout, num_logits, nullptr);
  tree_.add(parents);
  return out;
}

void CpuModel::keep_tree_path(std::span<const int> path) {
  tree_.check_path(path);
  const int base = tree_.base(), kept = static_cast<int>(path.size());
  const int KV = cfg_.kv_dim();
  for (int d = 0; d < kept; ++d) {
    // A node's index is at least its depth, so src >= dst and moving rows in
    // path order never overwrites one still needed. Keys were rotated for
    // position base + depth, which is exactly the row they move to.
    const int src = base + path[d], dst = base + d;
    if (src == dst) continue;
    for (int l = 0; l < cfg_.num_layers; ++l) {
      std::memmove(kv_.k_row(l, dst), kv_.k_row(l, src), KV * sizeof(float));
      std::memmove(kv_.v_row(l, dst), kv_.v_row(l, src), KV * sizeof(float));
    }
  }
  kv_.truncate(base + kept);
  tree_.close();
}

Logits CpuModel::run(std::span<const int32_t> tokens, const TokenTree::Layout* tree, int num_logits,
                     std::vector<std::vector<float>>* hidden_states) {
  const int n = static_cast<int>(tokens.size());
  if (n == 0) throw std::runtime_error("CpuModel::forward: no tokens");
  if (num_logits < 0 || num_logits > n) num_logits = n;

  const int H = cfg_.hidden_size, I = cfg_.intermediate_size, V = cfg_.vocab_size;
  const int Q = cfg_.q_dim(), KV = cfg_.kv_dim(), QKV = Q + 2 * KV;
  const int past = kv_.length();
  if (past + n > cfg_.max_position_embeddings)  // (tree depth <= n, so this also bounds trees)
    throw std::runtime_error("CpuModel: sequence of " + std::to_string(past + n) +
                             " tokens exceeds max_position_embeddings");

  for (int i = 0; i < n; ++i)
    if (tokens[i] < 0 || tokens[i] >= V)
      throw std::runtime_error("CpuModel::forward: token id " + std::to_string(tokens[i]) + " out of range");

  // RoPE angles depend only on positions, so build them once for all layers.
  std::vector<int> positions(n);
  if (tree) positions = tree->positions;  // tree nodes sit at base + depth
  else
    for (int i = 0; i < n; ++i) positions[i] = past + i;
  const int half = cfg_.head_dim / 2;
  std::vector<float> rope_cos(static_cast<size_t>(n) * half), rope_sin(rope_cos.size());
  ops::rope_tables(positions.data(), n, cfg_.head_dim, cfg_.rope_theta, rope_cos.data(), rope_sin.data());

  // Scratch, allocated before the cache grows so a failed allocation leaves
  // the cache as it was.
  std::vector<float> x(static_cast<size_t>(n) * H);  // residual stream
  std::vector<float> h(static_cast<size_t>(n) * H);
  std::vector<float> qkv(static_cast<size_t>(n) * QKV);
  std::vector<float> q(static_cast<size_t>(n) * Q);
  std::vector<float> att(static_cast<size_t>(n) * Q);
  std::vector<float> proj(static_cast<size_t>(n) * H);
  std::vector<float> gate_up(static_cast<size_t>(n) * 2 * I);
  std::vector<float> act(static_cast<size_t>(n) * I);

  // Claim cache rows past..past+n-1 (may move the pool).
  kv_.resize(past + n);
  // The residual stream starts as the token embeddings.
  for (int i = 0; i < n; ++i)
    std::memcpy(&x[static_cast<size_t>(i) * H], &embed_[static_cast<size_t>(tokens[i]) * H], H * sizeof(float));
  if (hidden_states) {
    hidden_states->clear();
    hidden_states->push_back(x);
  }

  for (int l = 0; l < cfg_.num_layers; ++l) {
    const Layer& L = layers_[l];

    // ---- attention block
    ops::rmsnorm(x.data(), L.attn_norm.data(), n, H, cfg_.rms_norm_eps, h.data());
    ops::linear(h.data(), n, H, L.wqkv.data(), L.bqkv.empty() ? nullptr : L.bqkv.data(), QKV, qkv.data());

    // Split the fused output; keys/values go straight into the cache rows
    // for positions past..past+n-1 (which may sit in different blocks).
    for (int i = 0; i < n; ++i) {
      const float* row = &qkv[static_cast<size_t>(i) * QKV];
      float* kc = kv_.k_row(l, past + i);
      std::memcpy(&q[static_cast<size_t>(i) * Q], row, Q * sizeof(float));
      std::memcpy(kc, row + Q, KV * sizeof(float));
      std::memcpy(kv_.v_row(l, past + i), row + Q + KV, KV * sizeof(float));
      ops::rope_apply(kc, 1, cfg_.num_kv_heads, cfg_.head_dim, &rope_cos[static_cast<size_t>(i) * half],
                      &rope_sin[static_cast<size_t>(i) * half]);
    }
    ops::rope_apply(q.data(), n, cfg_.num_heads, cfg_.head_dim, rope_cos.data(), rope_sin.data());

    if (tree)
      ops::attention_tree(q.data(), kv_.view(l), n, tree_.base(), tree->offsets.data(),
                          tree->rows.data(), cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim, att.data());
    else
      ops::attention(q.data(), kv_.view(l), n, past, cfg_.num_heads, cfg_.num_kv_heads,
                     cfg_.head_dim, att.data());
    ops::linear(att.data(), n, Q, L.wo.data(), nullptr, H, proj.data());
    ops::add_inplace(x.data(), proj.data(), static_cast<int64_t>(n) * H);

    // ---- MLP block (SwiGLU)
    ops::rmsnorm(x.data(), L.mlp_norm.data(), n, H, cfg_.rms_norm_eps, h.data());
    ops::linear(h.data(), n, H, L.wgate_up.data(), nullptr, 2 * I, gate_up.data());
    ops::swiglu(gate_up.data(), n, I, act.data());
    ops::linear(act.data(), n, I, L.wdown.data(), nullptr, H, proj.data());
    ops::add_inplace(x.data(), proj.data(), static_cast<int64_t>(n) * H);

    if (hidden_states) hidden_states->push_back(x);
  }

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
