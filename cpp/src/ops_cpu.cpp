#include "specdec/ops.h"

#include <algorithm>
#include <cmath>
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

// Dot product with 16 independent accumulators. Without -ffast-math the
// compiler may not reorder a single running sum, so splitting it by hand is
// what lets it use SIMD registers (and hides the add latency).
inline float dot(const float* a, const float* b, int n) {
  float acc[16] = {};
  int i = 0;
  for (; i + 16 <= n; i += 16)
    for (int k = 0; k < 16; ++k) acc[k] += a[i + k] * b[i + k];
  float s = 0.f;
  for (int k = 0; k < 16; ++k) s += acc[k];
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// Four dot products against the same w row: loads w once for four x rows.
inline void dot4(const float* x0, const float* x1, const float* x2, const float* x3,
                 const float* w, int n, float out[4]) {
  float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int k = 0; k < 8; ++k) {
      float wk = w[i + k];
      a0[k] += x0[i + k] * wk;
      a1[k] += x1[i + k] * wk;
      a2[k] += x2[i + k] * wk;
      a3[k] += x3[i + k] * wk;
    }
  }
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int k = 0; k < 8; ++k) {
    s0 += a0[k];
    s1 += a1[k];
    s2 += a2[k];
    s3 += a3[k];
  }
  for (; i < n; ++i) {
    s0 += x0[i] * w[i];
    s1 += x1[i] * w[i];
    s2 += x2[i] * w[i];
    s3 += x3[i] * w[i];
  }
  out[0] = s0;
  out[1] = s1;
  out[2] = s2;
  out[3] = s3;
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

void linear_reference(const float* x, int n, int in, const float* w, const float* bias, int out,
                      float* y) {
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
          for (; i + 4 <= n; i += 4) {
            float r[4];
            const float* xi = x + static_cast<int64_t>(i) * in;
            dot4(xi, xi + in, xi + 2 * in, xi + 3 * in, wj, in, r);
            for (int k = 0; k < 4; ++k) y[static_cast<int64_t>(i + k) * out + j] = r[k] + b;
          }
          for (; i < n; ++i) y[static_cast<int64_t>(i) * out + j] = dot(x + static_cast<int64_t>(i) * in, wj, in) + b;
        }
      },
      /*min_chunk=*/16);
}

void linear(const float* x, int n, int in, const float* w, const float* bias, int out, float* y) {
#ifdef SPECDEC_HAVE_CBLAS
  // Few rows (decoding, verifying a handful of drafts): the job is streaming
  // the weights from memory once, which our loop already does well, and
  // BLAS's own thread start-up costs more than it saves. Many rows (prompt
  // prefill): BLAS's cache-blocked kernels are several times faster.
  constexpr int kBlasMinRows = 16;
  if (n < kBlasMinRows) {
    linear_reference(x, n, in, w, bias, out, y);
    return;
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1.0f, x, in, w, in, 0.0f, y,
              out);
  if (bias)
    for (int i = 0; i < n; ++i) add_inplace(y + static_cast<int64_t>(i) * out, bias, out);
#else
  linear_reference(x, n, in, w, bias, out, y);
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

void rope(float* x, int n, int num_heads, int head_dim, const int* positions, float theta) {
  const int half = head_dim / 2;
  // inv_freq[j] = theta^(-2j / head_dim), computed in float32 like Hugging Face.
  std::vector<float> inv_freq(half);
  for (int j = 0; j < half; ++j)
    inv_freq[j] = 1.0f / std::pow(theta, static_cast<float>(2 * j) / static_cast<float>(head_dim));
  std::vector<float> cos_t(half), sin_t(half);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < half; ++j) {
      float angle = static_cast<float>(positions[i]) * inv_freq[j];
      cos_t[j] = std::cos(angle);
      sin_t[j] = std::sin(angle);
    }
    for (int h = 0; h < num_heads; ++h) {
      float* v = x + (static_cast<int64_t>(i) * num_heads + h) * head_dim;
      for (int j = 0; j < half; ++j) {
        float a = v[j], b = v[j + half];
        v[j] = a * cos_t[j] - b * sin_t[j];
        v[j + half] = b * cos_t[j] + a * sin_t[j];
      }
    }
  }
}

void silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  ThreadPool::global().parallel_for(
      n,
      [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) {
          float g = gate[i];
          out[i] = g / (1.0f + std::exp(-g)) * up[i];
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

void attention(const float* q, const float* k_cache, const float* v_cache, int n, int past,
               int num_heads, int num_kv_heads, int head_dim, float* out) {
  const int group = num_heads / num_kv_heads;
  const int64_t q_stride = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t kv_stride = static_cast<int64_t>(num_kv_heads) * head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  // One task per (token, head) pair.
  ThreadPool::global().parallel_for(static_cast<int64_t>(n) * num_heads, [&](int64_t t0, int64_t t1) {
    std::vector<float> scores(past + n);
    for (int64_t t = t0; t < t1; ++t) {
      const int i = static_cast<int>(t / num_heads);
      const int h = static_cast<int>(t % num_heads);
      const int kvh = h / group;
      const int len = past + i + 1;  // causal: see self and everything before
      const float* qi = q + i * q_stride + static_cast<int64_t>(h) * head_dim;
      for (int s = 0; s < len; ++s)
        scores[s] = dot(qi, k_cache + s * kv_stride + static_cast<int64_t>(kvh) * head_dim, head_dim) * scale;
      softmax(scores.data(), len);
      float* o = out + i * q_stride + static_cast<int64_t>(h) * head_dim;
      std::fill(o, o + head_dim, 0.f);
      for (int s = 0; s < len; ++s) {
        const float* vs = v_cache + s * kv_stride + static_cast<int64_t>(kvh) * head_dim;
        const float p = scores[s];
        for (int d = 0; d < head_dim; ++d) o[d] += p * vs[d];
      }
    }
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
