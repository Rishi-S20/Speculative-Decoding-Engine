#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "specdec/ops.h"
#include "specdec/thread_pool.h"

using namespace specdec;

namespace {

std::vector<float> randn(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, 1.f);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

// A contiguous (unpaged) cache: row p of k/v holds position p.
KvView contiguous(const std::vector<float>& k, const std::vector<float>& v, int kv_dim) {
  KvView kv;
  kv.k = k.data();
  kv.v = v.data();
  kv.kv_dim = kv_dim;
  return kv;
}

}  // namespace

TEST(ThreadPool, CoversEveryIndexOnce) {
  ThreadPool pool(4);
  for (int64_t n : {1, 3, 17, 1000, 100003}) {
    std::vector<std::atomic<int>> hits(n);
    for (int rep = 0; rep < 20; ++rep)
      pool.parallel_for(n, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; ++i) hits[i]++;
      });
    for (int64_t i = 0; i < n; ++i) ASSERT_EQ(hits[i].load(), 20) << "n=" << n << " i=" << i;
  }
}

TEST(Ops, LinearMatchesNaive) {
  // 1-7 rows take the SIMD loop; 16 and 33 take BLAS when the build has it.
  for (int n : {1, 3, 4, 7, 16, 33}) {
    const int in = 37, out = 53;
    auto x = randn(n * in, 1), w = randn(out * in, 2), b = randn(out, 3);
    std::vector<float> y(n * out), y_ref(n * out);
    ops::linear(x.data(), n, in, w.data(), b.data(), out, y.data());
    ops::linear_threaded(x.data(), n, in, w.data(), b.data(), out, y_ref.data());
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < out; ++j) {
        double s = b[j];
        for (int k = 0; k < in; ++k) s += double(x[i * in + k]) * w[j * in + k];
        EXPECT_NEAR(y[i * out + j], s, 1e-4);
        EXPECT_NEAR(y_ref[i * out + j], s, 1e-4);
      }
  }
}

TEST(Ops, RmsNorm) {
  std::vector<float> x = {1, 2, 3, 4, -1, -1, -1, -1};
  std::vector<float> w = {1, 1, 2, 0.5f};
  std::vector<float> y(8);
  ops::rmsnorm(x.data(), w.data(), 2, 4, 0.f, y.data());
  float r = std::sqrt((1 + 4 + 9 + 16) / 4.f);
  EXPECT_NEAR(y[0], 1 / r, 1e-6);
  EXPECT_NEAR(y[2], 2 * 3 / r, 1e-6);
  EXPECT_NEAR(y[3], 0.5f * 4 / r, 1e-6);
  EXPECT_NEAR(y[4], -1.f, 1e-6);
}

TEST(Ops, RopeRotatesHalfPairs) {
  // One head of dim 4: pairs are (0,2) and (1,3).
  const float theta = 10000.f;
  std::vector<float> x = {1, 2, 3, 4};
  int pos = 0;
  ops::rope(x.data(), 1, 1, 4, &pos, theta);
  EXPECT_EQ(x, (std::vector<float>{1, 2, 3, 4}));  // position 0 is identity

  x = {1, 2, 3, 4};
  pos = 5;
  ops::rope(x.data(), 1, 1, 4, &pos, theta);
  float a0 = 5.f, a1 = 5.f / 100.f;  // inv_freq = theta^(-0/4), theta^(-2/4)
  EXPECT_NEAR(x[0], 1 * std::cos(a0) - 3 * std::sin(a0), 1e-5);
  EXPECT_NEAR(x[2], 3 * std::cos(a0) + 1 * std::sin(a0), 1e-5);
  EXPECT_NEAR(x[1], 2 * std::cos(a1) - 4 * std::sin(a1), 1e-5);
  EXPECT_NEAR(x[3], 4 * std::cos(a1) + 2 * std::sin(a1), 1e-5);
}

TEST(Ops, RopeDotProductDependsOnlyOnRelativePosition) {
  auto q = randn(8, 4), k = randn(8, 5);
  auto score = [&](int pq, int pk) {
    auto a = q, b = k;
    ops::rope(a.data(), 1, 1, 8, &pq, 1e6f);
    ops::rope(b.data(), 1, 1, 8, &pk, 1e6f);
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
  };
  EXPECT_NEAR(score(10, 7), score(110, 107), 1e-4);
}

TEST(Ops, SwigluMatchesNaive) {
  // Enough rows that the thread pool's chunks start and end mid-row.
  const int n = 7, width = 1500;
  auto gate_up = randn(static_cast<size_t>(n) * 2 * width, 21);
  std::vector<float> out(static_cast<size_t>(n) * width);
  ops::swiglu(gate_up.data(), n, width, out.data());
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < width; ++j) {
      const float g = gate_up[i * 2 * width + j], u = gate_up[i * 2 * width + width + j];
      ASSERT_EQ(out[i * width + j], g / (1.0f + std::exp(-g)) * u) << i << "," << j;
    }
}

TEST(Ops, SoftmaxAndArgmax) {
  std::vector<float> x = {1000.f, 1000.f, -1000.f};
  ops::softmax(x.data(), 3);
  EXPECT_NEAR(x[0], 0.5f, 1e-6);
  EXPECT_NEAR(x[2], 0.f, 1e-6);
  std::vector<float> y = {1, 3, 3, 2};
  EXPECT_EQ(ops::argmax(y), 1);  // first of the tied maxima, like torch
}

// The vectorised argmax must agree with the plain loop: first index of the
// maximum, at every position relative to the 8-lane and 2048-value blocks.
TEST(Ops, ArgmaxMatchesNaiveOnVocabSizedRows) {
  auto naive = [](std::span<const float> x) {
    int best = 0;
    for (size_t i = 1; i < x.size(); ++i)
      if (x[i] > x[best]) best = static_cast<int>(i);
    return best;
  };
  for (size_t n : {1u, 7u, 8u, 9u, 2047u, 2048u, 2049u, 151936u}) {
    auto x = randn(n, static_cast<uint32_t>(n));
    EXPECT_EQ(ops::argmax(x), naive(x)) << "n " << n;
    for (size_t at : {size_t(0), n / 2, n - 1}) {  // a planted maximum, then a tie after it
      auto y = x;
      y[at] = 100.f;
      EXPECT_EQ(ops::argmax(y), static_cast<int>(at)) << "n " << n << " at " << at;
      if (at + 1 < n) {
        y[n - 1] = 100.f;
        EXPECT_EQ(ops::argmax(y), static_cast<int>(at)) << "tie, n " << n << " at " << at;
      }
    }
  }
  std::vector<float> all_inf(10, -INFINITY);
  EXPECT_EQ(ops::argmax(all_inf), 0);
}

TEST(Ops, LogSumExpMatchesDouble) {
  for (size_t n : {1u, 9u, 2049u, 151936u}) {
    for (float scale : {1.f, 10.f, 50.f}) {  // logits from flat to very peaked
      auto x = randn(n, static_cast<uint32_t>(n) + 1);
      for (float& v : x) v = v * scale + 7.f;
      double m = -INFINITY, z = 0;
      for (float v : x) m = std::max(m, double(v));
      for (float v : x) z += std::exp(double(v) - m);
      EXPECT_NEAR(ops::log_sum_exp(x), m + std::log(z), 1e-4) << "n " << n << " scale " << scale;
    }
  }
}

TEST(Ops, AttentionMatchesNaiveCausalGqa) {
  const int past = 3, n = 4, heads = 4, kv_heads = 2, d = 8, total = past + n;
  auto q = randn(n * heads * d, 7), k = randn(total * kv_heads * d, 8), v = randn(total * kv_heads * d, 9);
  std::vector<float> out(n * heads * d);
  ops::attention(q.data(), contiguous(k, v, kv_heads * d), n, past, heads, kv_heads, d, out.data());
  for (int i = 0; i < n; ++i)
    for (int h = 0; h < heads; ++h) {
      int kvh = h / (heads / kv_heads), len = past + i + 1;
      std::vector<double> s(len);
      double m = -1e30, z = 0;
      for (int t = 0; t < len; ++t) {
        double dot = 0;
        for (int e = 0; e < d; ++e) dot += q[(i * heads + h) * d + e] * k[(t * kv_heads + kvh) * d + e];
        s[t] = dot / std::sqrt(double(d));
        m = std::max(m, s[t]);
      }
      for (auto& e : s) z += (e = std::exp(e - m));
      for (int e = 0; e < d; ++e) {
        double o = 0;
        for (int t = 0; t < len; ++t) o += s[t] / z * v[(t * kv_heads + kvh) * d + e];
        EXPECT_NEAR(out[(i * heads + h) * d + e], o, 1e-5);
      }
    }
}

TEST(Ops, PagedAttentionMatchesContiguous) {
  const int past = 9, n = 3, heads = 4, kv_heads = 2, d = 8, total = past + n, kvd = kv_heads * d;
  auto q = randn(n * heads * d, 11), k = randn(total * kvd, 12), v = randn(total * kvd, 13);
  // Scatter rows into a paged cache with block size 5 after some churn, so
  // the physical blocks are out of order.
  PagedKvCache cache(1, kvd, 5);
  cache.resize(30);
  cache.truncate(2);
  cache.resize(total);
  for (int p = 0; p < total; ++p) {
    std::copy(&k[p * kvd], &k[p * kvd] + kvd, cache.k_row(0, p));
    std::copy(&v[p * kvd], &v[p * kvd] + kvd, cache.v_row(0, p));
  }
  std::vector<float> a(n * heads * d), b(n * heads * d);
  ops::attention(q.data(), contiguous(k, v, kvd), n, past, heads, kv_heads, d, a.data());
  ops::attention(q.data(), cache.view(0), n, past, heads, kv_heads, d, b.data());
  EXPECT_EQ(a, b);
}
