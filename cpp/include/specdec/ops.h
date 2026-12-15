// CPU kernels for the transformer forward pass. All tensors are float32,
// row-major, and passed as raw pointers plus sizes (the shapes are noted in
// brackets). linear, swiglu and attention run on the global thread pool.
#pragma once

#include <cstdint>
#include <span>

#include "specdec/kv_cache.h"

namespace specdec::ops {

// y[n, out] = x[n, in] · w[out, in]ᵀ (+ bias[out]).
// `w` uses PyTorch's nn.Linear layout: one row per output feature.
// Uses BLAS for n >= 16 when the build found one, else linear_threaded.
void linear(const float* x, int n, int in, const float* w, const float* bias, int out, float* y);

// Same maths, always our own SIMD loop on the thread pool (the fast path for
// a few rows, and what the BLAS path is tested against).
void linear_threaded(const float* x, int n, int in, const float* w, const float* bias, int out,
                     float* y);

// RMSNorm over each of the n rows of length d:
//   y = x / sqrt(mean(x²) + eps) * weight
void rmsnorm(const float* x, const float* weight, int n, int d, float eps, float* y);

// Rotary position embedding, in place, Hugging Face "rotate_half" layout:
// within each head the pairs are (j, j + head_dim/2), not (2j, 2j+1).
// x is [n, num_heads * head_dim]; token i sits at position positions[i].
void rope(float* x, int n, int num_heads, int head_dim, const int* positions, float theta);

// rope() in two steps, so one forward pass builds the tables once for all
// layers. rope_tables fills cos_t and sin_t [n, head_dim/2] for the given
// positions; rope_apply rotates x [n, num_heads * head_dim] with them.
void rope_tables(const int* positions, int n, int head_dim, float theta, float* cos_t, float* sin_t);
void rope_apply(float* x, int n, int num_heads, int head_dim, const float* cos_t, const float* sin_t);

// SwiGLU on the fused gate/up projection: for each of the n rows of
// gate_up [n, 2*width] = [gate | up], out[i, j] = silu(gate[i, j]) * up[i, j]
// with silu(z) = z * sigmoid(z). out is [n, width].
void swiglu(const float* gate_up, int n, int width, float* out);

// In-place softmax of one row.
void softmax(float* x, int n);

// Causal grouped-query attention for n new tokens.
//   q    [n, num_heads * head_dim]   (already rotated)
//   kv   keys and values for positions 0..past+n-1, [num_kv_heads * head_dim] per row
//   out  [n, num_heads * head_dim]
// New token i sits at position past + i and attends to positions 0..past+i.
// Query head h uses key/value head h / (num_heads / num_kv_heads).
void attention(const float* q, const KvView& kv, int n, int past, int num_heads, int num_kv_heads,
               int head_dim, float* out);

// Tree attention: new token i sees every cache row < base, plus the rows
// extra_rows[extra_offsets[i] .. extra_offsets[i+1]) (its ancestors in the
// draft tree and itself, ascending).
void attention_tree(const float* q, const KvView& kv, int n, int base, const int* extra_offsets,
                    const int* extra_rows, int num_heads, int num_kv_heads, int head_dim, float* out);

// x[i] += y[i]
void add_inplace(float* x, const float* y, int64_t n);

// Index of the largest value (first one on ties, like torch.argmax). NaNs
// are skipped; returns 0 if there is no value above -inf.
int argmax(std::span<const float> x);

// log(sum(exp(x))), computed stably (relative to the max). Uses a fast
// vectorised exp, accurate to ~1e-5 relative: enough to turn logits into
// log-probabilities for ranking, not for exact probabilities.
double log_sum_exp(std::span<const float> x);

// Name of the matmul backend compiled in ("Accelerate", "cblas" or "threaded loop").
const char* linear_backend();

}  // namespace specdec::ops
