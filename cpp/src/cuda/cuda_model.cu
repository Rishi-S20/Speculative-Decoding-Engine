// CUDA backend for the Qwen2 forward pass. Mirrors src/cpu_model.cpp step by
// step; read that file first. Matrix multiplies go to cuBLAS, everything
// else is a small kernel below.
//
// Layout conventions (all row-major, like the CPU code):
//   x        [n, H]          residual stream, float32
//   weights  [out, in]       nn.Linear layout, float32 or bfloat16
//   k/v cache [capacity, KV] per layer, float32, keys stored after RoPE
#include "specdec/cuda_model.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "specdec/safetensors.h"
#include "specdec/token_tree.h"

namespace specdec {

namespace {

// ------------------------------------------------------------------ errors

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    cudaGetLastError();  // clear it, so a caller that catches this doesn't see it again at the next check
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
  }
}
void check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLAS error in ") + what + ": status " + std::to_string(int(s)));
}
#define CK(call) check((call), #call)
// After a kernel launch: catches bad launch configurations immediately.
#define CK_LAUNCH() check(cudaGetLastError(), "kernel launch")

// ------------------------------------------------------------------ device memory

// Owns one cudaMalloc'd block. Movable, not copyable (RAII).
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t bytes) { resize(bytes); }
  ~DeviceBuffer() { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : p_(o.p_), bytes_(o.bytes_) { o.p_ = nullptr; o.bytes_ = 0; }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      release();
      p_ = o.p_;
      bytes_ = o.bytes_;
      o.p_ = nullptr;
      o.bytes_ = 0;
    }
    return *this;
  }

  // Grow to at least `bytes`, discarding the contents.
  void resize(size_t bytes) {
    if (bytes <= bytes_) return;
    release();
    CK(cudaMalloc(&p_, bytes));
    bytes_ = bytes;
  }
  // Grow to at least `bytes`, keeping the first `keep` bytes.
  void grow_keep(size_t bytes, size_t keep) {
    if (bytes <= bytes_) return;
    void* q = nullptr;
    CK(cudaMalloc(&q, bytes));
    if (keep) CK(cudaMemcpy(q, p_, std::min(keep, bytes_), cudaMemcpyDeviceToDevice));
    release();
    p_ = q;
    bytes_ = bytes;
  }

  template <typename T> T* as() { return static_cast<T*>(p_); }
  template <typename T> const T* as() const { return static_cast<const T*>(p_); }
  size_t bytes() const { return bytes_; }

 private:
  void release() {
    if (p_) cudaFree(p_);
    p_ = nullptr;
    bytes_ = 0;
  }
  void* p_ = nullptr;
  size_t bytes_ = 0;
};

template <typename T>
DeviceBuffer upload_as(const std::vector<T>& host) {
  DeviceBuffer d(host.size() * sizeof(T));
  CK(cudaMemcpy(d.as<void>(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

// Upload a float vector as weights of type t (rounding to nearest even).
DeviceBuffer upload(const std::vector<float>& host, WeightType t) {
  switch (t) {
    case WeightType::F32:
      return upload_as(host);
    case WeightType::BF16: {
      std::vector<__nv_bfloat16> tmp(host.size());
      for (size_t i = 0; i < host.size(); ++i) tmp[i] = __float2bfloat16(host[i]);
      return upload_as(tmp);
    }
    case WeightType::F16: {
      std::vector<__half> tmp(host.size());
      for (size_t i = 0; i < host.size(); ++i) tmp[i] = __float2half_rn(host[i]);
      return upload_as(tmp);
    }
  }
  throw std::logic_error("upload: unknown weight type");
}

DeviceBuffer upload_f32(const std::vector<float>& host) { return upload(host, WeightType::F32); }

// ------------------------------------------------------------------ kernels

__device__ inline float to_float(float v) { return v; }
__device__ inline float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ inline float to_float(__half v) { return __half2float(v); }

// Sum across one warp, then across the block. `shared` needs 32 floats.
__device__ float block_sum(float v, float* shared) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __syncthreads();  // `shared` may still be in use by a previous reduction
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + 31) / 32;
  v = (threadIdx.x < warps) ? shared[threadIdx.x] : 0.f;
  if (warp == 0)
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}

__device__ float block_max(float v, float* shared) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __syncthreads();
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  const int warps = (blockDim.x + 31) / 32;
  v = (threadIdx.x < warps) ? shared[threadIdx.x] : -INFINITY;
  if (warp == 0)
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  if (threadIdx.x == 0) shared[0] = v;
  __syncthreads();
  return shared[0];
}

// x[i, :] = table[tokens[i], :]
template <typename T>
__global__ void embed_kernel(const T* table, const int* tokens, int H, float* x) {
  const int i = blockIdx.x;
  const T* row = table + static_cast<size_t>(tokens[i]) * H;
  for (int k = threadIdx.x; k < H; k += blockDim.x) x[static_cast<size_t>(i) * H + k] = to_float(row[k]);
}

// One block per row: y = x / sqrt(mean(x²) + eps) * w
__global__ void rmsnorm_kernel(const float* x, const float* w, int d, float eps, float* y) {
  __shared__ float shared[32];
  const float* xi = x + static_cast<size_t>(blockIdx.x) * d;
  float* yi = y + static_cast<size_t>(blockIdx.x) * d;
  float ss = 0.f;
  for (int k = threadIdx.x; k < d; k += blockDim.x) ss += xi[k] * xi[k];
  ss = block_sum(ss, shared);
  const float inv = 1.0f / sqrtf(ss / d + eps);
  for (int k = threadIdx.x; k < d; k += blockDim.x) yi[k] = w[k] * (xi[k] * inv);
}

// y[i, j] += b[j]
__global__ void add_bias_kernel(float* y, const float* b, int n, int out) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < static_cast<size_t>(n) * out) y[idx] += b[idx % out];
}

__global__ void add_kernel(float* x, const float* y, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] += y[idx];
}

// Round activations to the 16-bit type of the weights, for cuBLAS. float16
// saturates at ±65504 instead of overflowing to inf, so a rare huge
// activation is clipped rather than turning the logits into NaN.
__global__ void to_bf16_kernel(const float* x, __nv_bfloat16* y, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] = __float2bfloat16(x[idx]);
}

__global__ void to_f16_kernel(const float* x, __half* y, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] = __float2half_rn(fminf(fmaxf(x[idx], -65504.f), 65504.f));
}

// Split the fused projection qkv [n, Q + 2KV] into q [n, Q] and the cache
// rows k_cache/v_cache [past + i, KV], applying RoPE ("rotate half" layout)
// to q and k. Token i is rotated for position positions[i], or past + i when
// positions is null (a plain chain; tree nodes sit at base + depth instead).
// inv_freq [head_dim / 2] comes from the host, computed exactly as the CPU
// does. One block per token.
__global__ void qkv_rope_kernel(const float* qkv, int num_heads, int num_kv_heads, int head_dim,
                                int past, const int* positions, const float* inv_freq, float* q,
                                float* k_cache, float* v_cache) {
  const int i = blockIdx.x;
  const int Q = num_heads * head_dim, KV = num_kv_heads * head_dim, half = head_dim / 2;
  const float* row = qkv + static_cast<size_t>(i) * (Q + 2 * KV);
  const int pos = positions ? positions[i] : past + i;
  float* qi = q + static_cast<size_t>(i) * Q;
  float* ki = k_cache + static_cast<size_t>(past + i) * KV;
  float* vi = v_cache + static_cast<size_t>(past + i) * KV;

  // Rotate (head, j) pairs of q and k.
  const int pairs = (num_heads + num_kv_heads) * half;
  for (int t = threadIdx.x; t < pairs; t += blockDim.x) {
    const int head = t / half, j = t % half;
    const float angle = static_cast<float>(pos) * inv_freq[j];
    const float c = cosf(angle), s = sinf(angle);
    const float* src;
    float* dst;
    if (head < num_heads) {
      src = row + head * head_dim;
      dst = qi + head * head_dim;
    } else {
      src = row + Q + (head - num_heads) * head_dim;
      dst = ki + (head - num_heads) * head_dim;
    }
    const float a = src[j], b = src[j + half];
    dst[j] = a * c - b * s;
    dst[j + half] = b * c + a * s;
  }
  for (int t = threadIdx.x; t < KV; t += blockDim.x) vi[t] = row[Q + KV + t];
}

// Which cache rows new token i attends to: count(i) of them, the s-th being
// row(i, s). Plain causal attention sees every row up to its own...
struct CausalRows {
  int past;
  __device__ int count(int i) const { return past + i + 1; }
  __device__ int row(int, int s) const { return s; }
};

// ...a tree node sees every row before the tree, then its ancestors and
// itself (TokenTree::Layout's CSR lists, uploaded to the GPU).
struct TreeRows {
  int base;
  const int* offsets;  // [n + 1]
  const int* rows;     // [offsets[n]]
  __device__ int count(int i) const { return base + offsets[i + 1] - offsets[i]; }
  __device__ int row(int i, int s) const { return s < base ? s : rows[offsets[i] + s - base]; }
};

// Grouped-query attention over the cache rows `Rows` picks (see above), one
// block per (token, head). scores: scratch [n_tokens * num_heads, stride]
// floats, stride >= the longest count(). Tokens are numbered from `first`, so
// long batches can be split into chunks that fit the scratch.
template <class Rows>
__global__ void attention_kernel(const float* q, const float* k_cache, const float* v_cache, int first,
                                 Rows rows, int num_heads, int num_kv_heads, int head_dim, float* scores,
                                 int stride, float* out) {
  extern __shared__ float qs[];  // head_dim floats
  __shared__ float red[32];
  const int i = first + blockIdx.x, h = blockIdx.y;
  const int kvh = h / (num_heads / num_kv_heads);
  const int Q = num_heads * head_dim, KV = num_kv_heads * head_dim;
  const int len = rows.count(i);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const float* qi = q + static_cast<size_t>(i) * Q + h * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) qs[d] = qi[d];
  __syncthreads();

  float* sc = scores + (static_cast<size_t>(blockIdx.x) * num_heads + h) * stride;
  float local_max = -INFINITY;
  for (int s = threadIdx.x; s < len; s += blockDim.x) {
    const float* ks = k_cache + static_cast<size_t>(rows.row(i, s)) * KV + kvh * head_dim;
    float dot = 0.f;
    for (int d = 0; d < head_dim; ++d) dot += qs[d] * ks[d];
    dot *= scale;
    sc[s] = dot;
    local_max = fmaxf(local_max, dot);
  }
  const float m = block_max(local_max, red);
  float local_sum = 0.f;
  for (int s = threadIdx.x; s < len; s += blockDim.x) {
    const float e = expf(sc[s] - m);
    sc[s] = e;
    local_sum += e;
  }
  const float inv = 1.0f / block_sum(local_sum, red);  // block_sum syncs, so sc[] is complete

  float* o = out + static_cast<size_t>(i) * Q + h * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    float acc = 0.f;
    for (int s = 0; s < len; ++s)
      acc += sc[s] * v_cache[static_cast<size_t>(rows.row(i, s)) * KV + kvh * head_dim + d];
    o[d] = acc * inv;
  }
}

// keep_tree_path: move cache row base + path[d] to base + d, for d in order,
// in every buffer (each layer's K and V; one block per buffer). path[d] >= d,
// so a row is always read before a later step overwrites it, as long as the
// steps run in order, hence the barrier after each one.
__global__ void keep_path_kernel(float* const* buffers, const int* path, int path_len, int base,
                                 int row_floats) {
  float* buf = buffers[blockIdx.x];
  for (int d = 0; d < path_len; ++d) {
    const size_t src = static_cast<size_t>(base + path[d]) * row_floats;
    const size_t dst = static_cast<size_t>(base + d) * row_floats;
    if (src != dst)  // same for every thread, so all of them reach the barrier
      for (int t = threadIdx.x; t < row_floats; t += blockDim.x) buf[dst + t] = buf[src + t];
    __syncthreads();
  }
}

// act[i, j] = silu(gu[i, j]) * gu[i, I + j]   (gu is [n, 2I]: gate then up)
__global__ void silu_mul_kernel(const float* gu, int n, int I, float* act) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(n) * I) return;
  const size_t i = idx / I, j = idx % I;
  const float g = gu[i * 2 * I + j], u = gu[i * 2 * I + I + j];
  act[idx] = g / (1.0f + expf(-g)) * u;
}

inline unsigned blocks_for(size_t n, unsigned threads) { return static_cast<unsigned>((n + threads - 1) / threads); }

}  // namespace

// ------------------------------------------------------------------ model

struct CudaModel::Impl {
  struct Layer {
    DeviceBuffer attn_norm, wqkv, bqkv, wo, mlp_norm, wgate_up, wdown, k_cache, v_cache;
  };

  ModelConfig cfg;
  WeightType wtype;
  int device = 0;
  cublasHandle_t cublas = nullptr;
  DeviceBuffer embed, norm, lm_head;  // lm_head empty when tied
  DeviceBuffer inv_freq;              // RoPE frequencies [head_dim / 2]
  std::vector<Layer> layers;
  bool has_bias = false;
  int cache_len = 0, capacity = 0;
  size_t weight_bytes = 0;
  TokenTree tree;  // the open token tree, if any (cache rows >= tree.base())
  size_t max_score_floats = size_t(64) << 20;  // attention scratch cap (see run())

  // Activation scratch, grown on demand.
  DeviceBuffer token_ids, x, h, qkv, q, att, proj, gate_up, act, logits, scores, act16;
  // Tree inputs: node positions and the CSR attention lists (TokenTree::Layout),
  // and for keep_tree_path the kept path and a table of the K/V cache buffers.
  DeviceBuffer positions, tree_offsets, tree_rows, path, cache_table;

  ~Impl() {
    if (cublas) cublasDestroy(cublas);
  }

  // y[n, out] = x[n, in] · W[out, in]ᵀ, row-major. cuBLAS is column-major,
  // and a row-major matrix is its transpose in column-major, so this is
  // yᵀ[out, n] = W[out, in] · xᵀ[in, n] with W read transposed.
  void linear(const float* xin, int n, int in, const DeviceBuffer& w, int out, float* y) {
    const float alpha = 1.f, beta = 0.f;
    if (wtype == WeightType::F32) {
      CK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, w.as<void>(), CUDA_R_32F, in,
                      xin, CUDA_R_32F, in, &beta, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT));
    } else {
      // 16-bit weights: round the activations to the same type (cuBLAS wants
      // both inputs in one type); products are accumulated in float32.
      // float16 runs on the tensor cores of every GPU since Volta (V100,
      // T4); bfloat16 only on Ampere (A100, sm_80) and newer, and falls back
      // to much slower kernels before that.
      const size_t cnt = static_cast<size_t>(n) * in;
      act16.resize(cnt * sizeof(__half));  // same size as __nv_bfloat16
      cudaDataType_t type;
      if (wtype == WeightType::BF16) {
        to_bf16_kernel<<<blocks_for(cnt, 256), 256>>>(xin, act16.as<__nv_bfloat16>(), cnt);
        type = CUDA_R_16BF;
      } else {
        to_f16_kernel<<<blocks_for(cnt, 256), 256>>>(xin, act16.as<__half>(), cnt);
        type = CUDA_R_16F;
      }
      CK_LAUNCH();
      CK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, &alpha, w.as<void>(), type, in,
                      act16.as<void>(), type, in, &beta, y, CUDA_R_32F, out, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT));
    }
  }

  void ensure_capacity(int len) {
    if (len <= capacity) return;
    if (len > cfg.max_position_embeddings)
      throw std::runtime_error("CudaModel: sequence exceeds max_position_embeddings");
    int cap = std::min(std::max({len, 2 * capacity, 256}), cfg.max_position_embeddings);
    const size_t row = static_cast<size_t>(cfg.kv_dim()) * sizeof(float);
    for (auto& L : layers) {
      L.k_cache.grow_keep(cap * row, static_cast<size_t>(cache_len) * row);
      L.v_cache.grow_keep(cap * row, static_cast<size_t>(cache_len) * row);
    }
    capacity = cap;
  }

  // The forward pass behind forward(), forward_with_hidden_states() and
  // forward_tree(): feeds `tokens` into cache rows cache_len.., as a chain
  // (layout == nullptr) or as nodes of the open tree, laid out by `layout`.
  Logits run(std::span<const int32_t> tokens, const TokenTree::Layout* layout, int num_logits,
             std::vector<std::vector<float>>* hidden_states);
};

// Copy a host vector into a device buffer (growing it as needed).
template <typename T>
void upload_into(DeviceBuffer& d, const std::vector<T>& host) {
  d.resize(host.size() * sizeof(T));
  CK(cudaMemcpy(d.as<void>(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

bool CudaModel::device_available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

bool CudaModel::fast_bf16(int device) {
  int major = 0;
  CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 8;
}

CudaModel::CudaModel(ModelConfig config, const CpuModel::WeightFn& w, WeightType wtype, int device)
    : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  config.validate();
  m.cfg = std::move(config);
  m.wtype = wtype;
  m.device = device;
  CK(cudaSetDevice(device));
  CK(cublasCreate(&m.cublas));
  // Plain float32 maths for F32 weights (no TF32 tensor-core shortcuts), so
  // results stay comparable with the CPU reference.
  CK(cublasSetMathMode(m.cublas, CUBLAS_DEFAULT_MATH));

  const auto& c = m.cfg;
  const int64_t H = c.hidden_size, I = c.intermediate_size, V = c.vocab_size, Q = c.q_dim(), KV = c.kv_dim();
  auto big = [&](const std::vector<float>& v) {
    DeviceBuffer d = upload(v, wtype);
    m.weight_bytes += d.bytes();
    return d;
  };
  auto small = [&](const std::vector<float>& v) {
    DeviceBuffer d = upload_f32(v);
    m.weight_bytes += d.bytes();
    return d;
  };
  auto cat = [](std::initializer_list<std::vector<float>> parts) {
    std::vector<float> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
  };

  // RoPE frequencies, with the CPU's formula (ops::rope), so both backends
  // use bit-identical frequencies (device powf can differ by an ulp).
  std::vector<float> inv_freq(c.head_dim / 2);
  for (int j = 0; j < c.head_dim / 2; ++j)
    inv_freq[j] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2 * j) / static_cast<float>(c.head_dim));
  m.inv_freq = upload_f32(inv_freq);

  m.embed = big(w("model.embed_tokens.weight", {V, H}));
  m.norm = small(w("model.norm.weight", {H}));
  if (!c.tie_word_embeddings) m.lm_head = big(w("lm_head.weight", {V, H}));
  m.has_bias = c.attention_bias;
  m.layers.resize(c.num_layers);
  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    auto& L = m.layers[l];
    L.attn_norm = small(w(p + "input_layernorm.weight", {H}));
    L.wqkv = big(cat({w(p + "self_attn.q_proj.weight", {Q, H}), w(p + "self_attn.k_proj.weight", {KV, H}),
                      w(p + "self_attn.v_proj.weight", {KV, H})}));
    if (m.has_bias)
      L.bqkv = small(cat({w(p + "self_attn.q_proj.bias", {Q}), w(p + "self_attn.k_proj.bias", {KV}),
                          w(p + "self_attn.v_proj.bias", {KV})}));
    L.wo = big(w(p + "self_attn.o_proj.weight", {H, Q}));
    L.mlp_norm = small(w(p + "post_attention_layernorm.weight", {H}));
    L.wgate_up = big(cat({w(p + "mlp.gate_proj.weight", {I, H}), w(p + "mlp.up_proj.weight", {I, H})}));
    L.wdown = big(w(p + "mlp.down_proj.weight", {H, I}));
  }
}

CudaModel::~CudaModel() = default;

std::unique_ptr<CudaModel> CudaModel::load(const std::string& dir, WeightType wtype, int device) {
  ModelConfig cfg = ModelConfig::from_dir(dir);
  SafeTensorsDir st(dir);
  if (!st.contains("lm_head.weight")) cfg.tie_word_embeddings = true;
  return std::make_unique<CudaModel>(
      cfg, [&](const std::string& name, const std::vector<int64_t>& shape) { return st.to_float(name, shape); },
      wtype, device);
}

const ModelConfig& CudaModel::config() const { return impl_->cfg; }
int CudaModel::cache_len() const { return impl_->cache_len; }
size_t CudaModel::weight_bytes() const { return impl_->weight_bytes; }
void CudaModel::set_attention_scratch_limit(size_t floats) { impl_->max_score_floats = std::max<size_t>(floats, 1); }

void CudaModel::truncate_cache(int len) {
  if (len < 0 || len > impl_->cache_len)
    throw std::runtime_error("CudaModel::truncate_cache: " + std::to_string(len) + " out of range");
  impl_->cache_len = len;
  impl_->tree.close();
}

Logits CudaModel::forward(std::span<const int32_t> tokens, int num_logits) {
  return forward_with_hidden_states(tokens, num_logits, nullptr);
}

Logits CudaModel::forward_with_hidden_states(std::span<const int32_t> tokens, int num_logits,
                                             std::vector<std::vector<float>>* hidden_states) {
  Impl& m = *impl_;
  if (m.tree.is_open() && m.cache_len > m.tree.base())
    throw std::runtime_error("CudaModel::forward: a token tree is open; call keep_tree_path() or truncate_cache() first");
  m.tree.close();
  return m.run(tokens, nullptr, num_logits, hidden_states);
}

void CudaModel::begin_tree() { impl_->tree.begin(impl_->cache_len); }

Logits CudaModel::forward_tree(std::span<const int32_t> tokens, std::span<const int> parents,
                               int num_logits) {
  Impl& m = *impl_;
  if (!m.tree.is_open()) m.tree.begin(m.cache_len);
  if (parents.size() != tokens.size())
    throw std::invalid_argument("CudaModel::forward_tree: need one parent per token");
  const TokenTree::Layout layout = m.tree.layout(parents);
  Logits out = m.run(tokens, &layout, num_logits, nullptr);
  m.tree.add(parents);
  return out;
}

void CudaModel::keep_tree_path(std::span<const int> path) {
  Impl& m = *impl_;
  m.tree.check_path(path);
  const int base = m.tree.base(), kept = static_cast<int>(path.size());
  // Same compaction as CpuModel::keep_tree_path: node path[d] moves to row
  // base + d. Its key was rotated for position base + d already.
  bool moves = false;
  for (int d = 0; d < kept; ++d) moves |= path[d] != d;
  if (moves) {
    CK(cudaSetDevice(m.device));
    std::vector<float*> buffers;
    for (auto& L : m.layers) {
      buffers.push_back(L.k_cache.as<float>());
      buffers.push_back(L.v_cache.as<float>());
    }
    upload_into(m.cache_table, buffers);
    upload_into(m.path, std::vector<int>(path.begin(), path.end()));
    keep_path_kernel<<<static_cast<unsigned>(buffers.size()), 256>>>(
        m.cache_table.as<float*>(), m.path.as<int>(), kept, base, m.cfg.kv_dim());
    CK_LAUNCH();
  }
  m.cache_len = base + kept;
  m.tree.close();
}

Logits CudaModel::Impl::run(std::span<const int32_t> tokens, const TokenTree::Layout* layout, int num_logits,
                            std::vector<std::vector<float>>* hidden_states) {
  const auto& c = cfg;
  const int n = static_cast<int>(tokens.size());
  if (n == 0) throw std::runtime_error("CudaModel::forward: no tokens");
  if (num_logits < 0 || num_logits > n) num_logits = n;
  for (int32_t t : tokens)
    if (t < 0 || t >= c.vocab_size) throw std::runtime_error("CudaModel::forward: token id out of range");
  CK(cudaSetDevice(device));

  const int H = c.hidden_size, I = c.intermediate_size, V = c.vocab_size;
  const int Q = c.q_dim(), KV = c.kv_dim(), QKV = Q + 2 * KV;
  const int past = cache_len;
  ensure_capacity(past + n);

  const size_t f = sizeof(float);
  token_ids.resize(n * sizeof(int));
  x.resize(static_cast<size_t>(n) * H * f);
  h.resize(static_cast<size_t>(n) * H * f);
  qkv.resize(static_cast<size_t>(n) * QKV * f);
  q.resize(static_cast<size_t>(n) * Q * f);
  att.resize(static_cast<size_t>(n) * Q * f);
  proj.resize(static_cast<size_t>(n) * H * f);
  gate_up.resize(static_cast<size_t>(n) * 2 * I * f);
  act.resize(static_cast<size_t>(n) * I * f);

  // Attention scores scratch: process tokens in chunks so it stays within
  // max_score_floats. No token attends to more than past + n rows (a tree
  // node sees at most the rows up to its own), so that is the row stride.
  const int total = past + n;
  const size_t per_token = static_cast<size_t>(c.num_heads) * total;
  const int att_chunk = static_cast<int>(std::max<size_t>(1, std::min<size_t>(n, max_score_floats / per_token)));
  scores.resize(per_token * att_chunk * f);

  CK(cudaMemcpy(token_ids.as<int>(), tokens.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  const int* node_positions = nullptr;
  if (layout) {
    upload_into(positions, layout->positions);
    upload_into(tree_offsets, layout->offsets);
    upload_into(tree_rows, layout->rows);
    node_positions = positions.as<int>();
  }
  const CausalRows causal_rows{past};
  const TreeRows node_rows{layout ? tree.base() : 0, tree_offsets.as<int>(), tree_rows.as<int>()};

  switch (wtype) {
    case WeightType::F32:
      embed_kernel<<<n, 256>>>(embed.as<float>(), token_ids.as<int>(), H, x.as<float>());
      break;
    case WeightType::BF16:
      embed_kernel<<<n, 256>>>(embed.as<__nv_bfloat16>(), token_ids.as<int>(), H, x.as<float>());
      break;
    case WeightType::F16:
      embed_kernel<<<n, 256>>>(embed.as<__half>(), token_ids.as<int>(), H, x.as<float>());
      break;
  }
  CK_LAUNCH();

  auto capture = [&]() {
    if (!hidden_states) return;
    std::vector<float> host(static_cast<size_t>(n) * H);
    CK(cudaMemcpy(host.data(), x.as<float>(), host.size() * f, cudaMemcpyDeviceToHost));
    hidden_states->push_back(std::move(host));
  };
  if (hidden_states) hidden_states->clear();
  capture();

  const unsigned T = 256;
  for (int l = 0; l < c.num_layers; ++l) {
    auto& L = layers[l];
    // ---- attention block
    rmsnorm_kernel<<<n, T>>>(x.as<float>(), L.attn_norm.as<float>(), H, c.rms_norm_eps, h.as<float>());
    CK_LAUNCH();
    linear(h.as<float>(), n, H, L.wqkv, QKV, qkv.as<float>());
    if (has_bias) {
      add_bias_kernel<<<blocks_for(size_t(n) * QKV, T), T>>>(qkv.as<float>(), L.bqkv.as<float>(), n, QKV);
      CK_LAUNCH();
    }
    qkv_rope_kernel<<<n, 128>>>(qkv.as<float>(), c.num_heads, c.num_kv_heads, c.head_dim, past, node_positions,
                                inv_freq.as<float>(), q.as<float>(), L.k_cache.as<float>(), L.v_cache.as<float>());
    CK_LAUNCH();
    for (int first = 0; first < n; first += att_chunk) {
      const int cnt = std::min(att_chunk, n - first);
      const dim3 grid(cnt, c.num_heads);
      const size_t shared = c.head_dim * sizeof(float);
      if (layout)
        attention_kernel<<<grid, 128, shared>>>(q.as<float>(), L.k_cache.as<float>(), L.v_cache.as<float>(),
                                                first, node_rows, c.num_heads, c.num_kv_heads, c.head_dim,
                                                scores.as<float>(), total, att.as<float>());
      else
        attention_kernel<<<grid, 128, shared>>>(q.as<float>(), L.k_cache.as<float>(), L.v_cache.as<float>(),
                                                first, causal_rows, c.num_heads, c.num_kv_heads, c.head_dim,
                                                scores.as<float>(), total, att.as<float>());
      CK_LAUNCH();
    }
    linear(att.as<float>(), n, Q, L.wo, H, proj.as<float>());
    add_kernel<<<blocks_for(size_t(n) * H, T), T>>>(x.as<float>(), proj.as<float>(), size_t(n) * H);
    CK_LAUNCH();

    // ---- MLP block (SwiGLU)
    rmsnorm_kernel<<<n, T>>>(x.as<float>(), L.mlp_norm.as<float>(), H, c.rms_norm_eps, h.as<float>());
    CK_LAUNCH();
    linear(h.as<float>(), n, H, L.wgate_up, 2 * I, gate_up.as<float>());
    silu_mul_kernel<<<blocks_for(size_t(n) * I, T), T>>>(gate_up.as<float>(), n, I, act.as<float>());
    CK_LAUNCH();
    linear(act.as<float>(), n, I, L.wdown, H, proj.as<float>());
    add_kernel<<<blocks_for(size_t(n) * H, T), T>>>(x.as<float>(), proj.as<float>(), size_t(n) * H);
    CK_LAUNCH();
    capture();
  }

  Logits out;
  out.rows = num_logits;
  out.vocab = V;
  if (num_logits == 0) {  // nothing to project; just wait for the layers and check them
    CK(cudaDeviceSynchronize());
    cache_len = past + n;
    return out;
  }

  // Final norm + lm_head for the last num_logits rows only.
  const int first = n - num_logits;
  rmsnorm_kernel<<<num_logits, T>>>(x.as<float>() + static_cast<size_t>(first) * H, norm.as<float>(), H,
                                    c.rms_norm_eps, h.as<float>());
  CK_LAUNCH();
  logits.resize(static_cast<size_t>(num_logits) * V * f);
  linear(h.as<float>(), num_logits, H, lm_head.bytes() ? lm_head : embed, V, logits.as<float>());

  out.data.resize(static_cast<size_t>(num_logits) * V);
  // cudaMemcpy waits for all queued kernels, and reports any error they hit.
  CK(cudaMemcpy(out.data.data(), logits.as<float>(), out.data.size() * f, cudaMemcpyDeviceToHost));
  // Only now, with every kernel finished without error, do the new rows count.
  cache_len = past + n;
  return out;
}

}  // namespace specdec
