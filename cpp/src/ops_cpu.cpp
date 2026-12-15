#include "specdec/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "specdec/thread_pool.h"

#ifdef SPECDEC_HAVE_CBLAS
#ifdef SPECDEC_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace specdec::ops {

namespace {

// 8-wide float vectors via the GCC/Clang vector extension. The compiler maps
// them to AVX on x86 and to pairs of NEON registers on Apple Silicon, so we
// get SIMD without writing platform-specific intrinsics.
typedef float v8f __attribute__((vector_size(32)));

inline v8f load8(const float* p) {
  v8f v;
  std::memcpy(&v, p, sizeof(v));  // unaligned-safe; compiles to one load
  return v;
}

inline float hsum(v8f v) {
  float s = 0.f;
  for (int k = 0; k < 8; ++k) s += v[k];
  return s;
}

// Dot product with two vector accumulators (hides the add latency).
inline float dot(const float* a, const float* b, int n) {
  v8f acc0 = {}, acc1 = {};
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 += load8(a + i) * load8(b + i);
    acc1 += load8(a + i + 8) * load8(b + i + 8);
  }
  for (; i + 8 <= n; i += 8) acc0 += load8(a + i) * load8(b + i);
  float s = hsum(acc0 + acc1);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// R dot products of R x rows against the same w row: each chunk of w is
// loaded once and used R times. This is what makes verifying γ drafts cost
// about the same memory traffic as decoding one token.
template <int R>
inline void dot_rows(const float* x, int64_t x_stride, const float* w, int n, float* out) {
  v8f acc[R] = {};
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const v8f wv = load8(w + i);
    for (int r = 0; r < R; ++r) acc[r] += load8(x + r * x_stride + i) * wv;
  }
  for (int r = 0; r < R; ++r) {
    float s = hsum(acc[r]);
    for (int k = i; k < n; ++k) s += x[r * x_stride + k] * w[k];
    out[r] = s;
  }
}

}  // namespace

const char* linear_backend() {
#if defined(SPECDEC_ACCELERATE)
  return "Accelerate";
#elif defined(SPECDEC_HAVE_CBLAS)
  return "cblas";
#else
  return "threaded loop";
#endif
}

void linear_threaded(const float* x, int n, int in, const float* w, const float* bias, int out,
                     float* y) {
  constexpr int kRows = 4;
  // Parallelise over output features: each thread streams through its own
  // slice of the weight matrix (the big thing) exactly once, applying every
  // row of x to each weight row while it is in cache.
  ThreadPool::global().parallel_for(
      out,
      [&](int64_t j0, int64_t j1) {
        for (int64_t j = j0; j < j1; ++j) {
          const float* wj = w + j * static_cast<int64_t>(in);
          const float b = bias ? bias[j] : 0.f;
          int i = 0;
          float r[kRows];
          for (; i + kRows <= n; i += kRows) {
            dot_rows<kRows>(x + static_cast<int64_t>(i) * in, in, wj, in, r);
            for (int k = 0; k < kRows; ++k) y[static_cast<int64_t>(i + k) * out + j] = r[k] + b;
          }
          for (; i < n; ++i) y[static_cast<int64_t>(i) * out + j] = dot(x + static_cast<int64_t>(i) * in, wj, in) + b;
        }
      },
      // Give each thread at least ~64K multiply-adds, so small matrices
      // (tiny test models) don't pay thread wake-up costs for no gain.
      /*min_chunk=*/std::max<int64_t>(16, 65536 / (static_cast<int64_t>(in) * n + 1)));
}

void linear(const float* x, int n, int in, const float* w, const float* bias, int out, float* y) {
#ifdef SPECDEC_HAVE_CBLAS
  // Few rows (decoding, verifying a handful of drafts): the job is streaming
  // the weights from memory once, which our loop already does well, and
  // BLAS's own thread start-up costs more than it saves. Many rows (prompt
  // prefill): BLAS's cache-blocked kernels are several times faster.
  constexpr int kBlasMinRows = 16;
  if (n < kBlasMinRows) {
    linear_threaded(x, n, in, w, bias, out, y);
    return;
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1.0f, x, in, w, in, 0.0f, y,
              out);
  if (bias)
    for (int i = 0; i < n; ++i) add_inplace(y + static_cast<int64_t>(i) * out, bias, out);
#else
  linear_threaded(x, n, in, w, bias, out, y);
#endif
}

void rmsnorm(const float* x, const float* weight, int n, int d, float eps, float* y) {
  for (int i = 0; i < n; ++i) {
    const float* xi = x + static_cast<int64_t>(i) * d;
    float* yi = y + static_cast<int64_t>(i) * d;
    float ss = dot(xi, xi, d);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + eps);
    for (int k = 0; k < d; ++k) yi[k] = weight[k] * (xi[k] * inv);
  }
}

void rope_tables(const int* positions, int n, int head_dim, float theta, float* cos_t, float* sin_t) {
  const int half = head_dim / 2;
  // inv_freq[j] = theta^(-2j / head_dim), computed in float32 like Hugging Face.
  std::vector<float> inv_freq(half);
  for (int j = 0; j < half; ++j)
    inv_freq[j] = 1.0f / std::pow(theta, static_cast<float>(2 * j) / static_cast<float>(head_dim));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < half; ++j) {
      const float angle = static_cast<float>(positions[i]) * inv_freq[j];
      cos_t[static_cast<int64_t>(i) * half + j] = std::cos(angle);
      sin_t[static_cast<int64_t>(i) * half + j] = std::sin(angle);
    }
}

void rope_apply(float* x, int n, int num_heads, int head_dim, const float* cos_t, const float* sin_t) {
  const int half = head_dim / 2;
  for (int i = 0; i < n; ++i) {
    const float* c = cos_t + static_cast<int64_t>(i) * half;
    const float* s = sin_t + static_cast<int64_t>(i) * half;
    for (int h = 0; h < num_heads; ++h) {
      float* v = x + (static_cast<int64_t>(i) * num_heads + h) * head_dim;
      for (int j = 0; j < half; ++j) {
        const float a = v[j], b = v[j + half];
        v[j] = a * c[j] - b * s[j];
        v[j + half] = b * c[j] + a * s[j];
      }
    }
  }
}

void rope(float* x, int n, int num_heads, int head_dim, const int* positions, float theta) {
  const size_t table = static_cast<size_t>(n) * (head_dim / 2);
  std::vector<float> cos_t(table), sin_t(table);
  rope_tables(positions, n, head_dim, theta, cos_t.data(), sin_t.data());
  rope_apply(x, n, num_heads, head_dim, cos_t.data(), sin_t.data());
}

void swiglu(const float* gate_up, int n, int width, float* out) {
  // One parallel loop over all n * width outputs; a chunk may span rows.
  ThreadPool::global().parallel_for(
      static_cast<int64_t>(n) * width,
      [&](int64_t a, int64_t b) {
        for (int64_t k = a; k < b;) {
          const int64_t i = k / width, j0 = k % width;
          const int64_t j1 = std::min<int64_t>(width, j0 + (b - k));
          const float* gate = gate_up + i * 2 * width;
          const float* up = gate + width;
          float* o = out + i * width;
          for (int64_t j = j0; j < j1; ++j) {
            const float g = gate[j];
            o[j] = g / (1.0f + std::exp(-g)) * up[j];
          }
          k += j1 - j0;
        }
      },
      /*min_chunk=*/4096);
}

void softmax(float* x, int n) {
  float m = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) m = std::max(m, x[i]);
  float s = 0.f;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - m);
    s += x[i];
  }
  float inv = 1.0f / s;
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

namespace {

// One query head against `len` cache rows: o = softmax(q·kᵀ · scale) · v,
// where row_of(r) is the cache position of the r-th row attended to.
// `scores` is scratch for len floats.
template <class RowOf>
inline void attend(const float* q, const KvView& kv, int64_t head_offset, int head_dim, float scale,
                   int len, RowOf row_of, float* scores, float* o) {
  for (int r = 0; r < len; ++r)
    scores[r] = dot(q, kv.k_row(row_of(r)) + head_offset, head_dim) * scale;
  softmax(scores, len);
  std::fill(o, o + head_dim, 0.f);
  for (int r = 0; r < len; ++r) {
    const float* v = kv.v_row(row_of(r)) + head_offset;
    const float p = scores[r];
    for (int d = 0; d < head_dim; ++d) o[d] += p * v[d];
  }
}

// Runs fn(token, head, kv_head) for every (new token, query head) pair on
// the thread pool, plus a scratch buffer of `max_len` floats per chunk.
template <class Fn>
void for_each_token_head(int n, int num_heads, int num_kv_heads, int head_dim, int max_len, Fn fn) {
  const int group = num_heads / num_kv_heads;
  // Batch tasks so each chunk has real work.
  const int64_t work_per_task = static_cast<int64_t>(max_len) * head_dim * 2;
  const int64_t min_chunk = std::max<int64_t>(1, 65536 / work_per_task);
  ThreadPool::global().parallel_for(
      static_cast<int64_t>(n) * num_heads,
      [&](int64_t t0, int64_t t1) {
        std::vector<float> scores(max_len);
        for (int64_t t = t0; t < t1; ++t) {
          const int i = static_cast<int>(t / num_heads), h = static_cast<int>(t % num_heads);
          fn(i, h, h / group, scores.data());
        }
      },
      min_chunk);
}

}  // namespace

void attention(const float* q, const KvView& kv, int n, int past, int num_heads, int num_kv_heads,
               int head_dim, float* out) {
  const int64_t q_stride = static_cast<int64_t>(num_heads) * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for_each_token_head(n, num_heads, num_kv_heads, head_dim, past + n, [&](int i, int h, int kvh, float* scores) {
    const int64_t at = i * q_stride + static_cast<int64_t>(h) * head_dim;
    // Causal: token i sees itself and everything before it.
    attend(q + at, kv, static_cast<int64_t>(kvh) * head_dim, head_dim, scale, past + i + 1,
           [](int r) { return r; }, scores, out + at);
  });
}

void attention_tree(const float* q, const KvView& kv, int n, int base, const int* extra_offsets,
                    const int* extra_rows, int num_heads, int num_kv_heads, int head_dim, float* out) {
  const int64_t q_stride = static_cast<int64_t>(num_heads) * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  int max_extra = 0;
  for (int i = 0; i < n; ++i) max_extra = std::max(max_extra, extra_offsets[i + 1] - extra_offsets[i]);
  for_each_token_head(n, num_heads, num_kv_heads, head_dim, base + max_extra, [&](int i, int h, int kvh, float* scores) {
    const int64_t at = i * q_stride + static_cast<int64_t>(h) * head_dim;
    // Everything before the tree, then the token's ancestors and itself.
    const int* extra = extra_rows + extra_offsets[i];
    const int len = base + (extra_offsets[i + 1] - extra_offsets[i]);
    attend(q + at, kv, static_cast<int64_t>(kvh) * head_dim, head_dim, scale, len,
           [&](int r) { return r < base ? r : extra[r - base]; }, scores, out + at);
  });
}

void add_inplace(float* x, const float* y, int64_t n) {
  for (int64_t i = 0; i < n; ++i) x[i] += y[i];
}

int argmax(std::span<const float> x) {
  int best = 0;
  for (size_t i = 1; i < x.size(); ++i)
    if (x[i] > x[best]) best = static_cast<int>(i);
  return best;
}

}  // namespace specdec::ops
