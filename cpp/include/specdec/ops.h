// CPU kernels for the transformer forward pass. All tensors are float32,
// row-major, and passed as raw pointers plus sizes (the shapes are noted in
// brackets). Each function is a plain loop first; the hot ones (linear,
// attention) run on the global thread pool.
#pragma once

#include <cstdint>
#include <span>

#include "specdec/kv_cache.h"

namespace specdec::ops {

// y[n, out] = x[n, in] · w[out, in]ᵀ (+ bias[out]).
// `w` uses PyTorch's nn.Linear layout: one row per output feature.
// Uses BLAS for n >= 16 when the build found one, else a threaded loop.
void linear(const float* x, int n, int in, const float* w, const float* bias, int out, float* y);

// Same maths, always the plain threaded loop (used to test the BLAS path).
void linear_reference(const float* x, int n, int in, const float* w, const float* bias, int out,
                      float* y);

// RMSNorm over each of the n rows of length d:
//   y = x / sqrt(mean(x²) + eps) * weight
void rmsnorm(const float* x, const float* weight, int n, int d, float eps, float* y);

// Rotary position embedding, in place, Hugging Face "rotate_half" layout:
// within each head the pairs are (j, j + head_dim/2), not (2j, 2j+1).
// x is [n, num_heads * head_dim]; token i sits at position positions[i].
void rope(float* x, int n, int num_heads, int head_dim, const int* positions, float theta);

// out[i] = silu(gate[i]) * up[i], silu(z) = z * sigmoid(z).
void silu_mul(const float* gate, const float* up, int64_t n, float* out);

// In-place softmax of one row.
void softmax(float* x, int n);

// Causal grouped-query attention for n new tokens.
//   q        [n, num_heads * head_dim]       (already rotated)
//   k_cache  [total, num_kv_heads * head_dim] keys for positions 0..total-1
//   v_cache  [total, num_kv_heads * head_dim]
//   out      [n, num_heads * head_dim]
// New token i sits at position past + i (so total = past + n) and attends to
// positions 0..past+i. Query head h uses key/value head h / (num_heads / num_kv_heads).
void attention(const float* q, const float* k_cache, const float* v_cache, int n, int past,
               int num_heads, int num_kv_heads, int head_dim, float* out);

// Same, reading keys/values through a (possibly paged) KvView.
void attention(const float* q, const KvView& kv, int n, int past, int num_heads, int num_kv_heads,
               int head_dim, float* out);

// Tree attention (step 7): new token i sees every cache row < base, plus
// the rows extra_rows[extra_offsets[i] .. extra_offsets[i+1]) (its ancestors
// in the draft tree and itself, ascending).
void attention_tree(const float* q, const KvView& kv, int n, int base, const int* extra_offsets,
                    const int* extra_rows, int num_heads, int num_kv_heads, int head_dim, float* out);

// x[i] += y[i]
void add_inplace(float* x, const float* y, int64_t n);

// Index of the largest value (first one on ties, like torch.argmax).
int argmax(std::span<const float> x);

// Name of the matmul backend compiled in ("Accelerate", "cblas" or "threaded loop").
const char* linear_backend();

}  // namespace specdec::ops
