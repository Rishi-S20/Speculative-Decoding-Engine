#include "specdec/kv_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace specdec {

PagedKvCache::PagedKvCache(int num_layers, int kv_dim, int block_size)
    : num_layers_(num_layers), kv_dim_(kv_dim), block_size_(block_size),
      k_pool_(num_layers), v_pool_(num_layers) {
  if (num_layers <= 0 || kv_dim <= 0 || block_size <= 0)
    throw std::invalid_argument("PagedKvCache: sizes must be positive");
}

int32_t PagedKvCache::take_block() {
  if (free_.empty()) {
    // Grow the pool (by half again, at least 16 blocks) and add the new
    // blocks to the free list. Growing moves the storage, so callers must
    // re-fetch row pointers / views after resize().
    const int add = std::max(16, pool_blocks_ / 2);
    const size_t new_size = static_cast<size_t>(pool_blocks_ + add) * block_size_ * kv_dim_;
    for (int l = 0; l < num_layers_; ++l) {
      k_pool_[l].resize(new_size);
      v_pool_[l].resize(new_size);
    }
    // Push in reverse so the lowest-numbered new block is handed out first.
    for (int b = pool_blocks_ + add - 1; b >= pool_blocks_; --b) free_.push_back(b);
    pool_blocks_ += add;
  }
  const int32_t b = free_.back();
  free_.pop_back();
  return b;
}

void PagedKvCache::resize(int len) {
  if (len < 0) throw std::invalid_argument("PagedKvCache::resize: negative length");
  if (len < length_) {
    truncate(len);
    return;
  }
  const int blocks_needed = (len + block_size_ - 1) / block_size_;
  while (static_cast<int>(table_.size()) < blocks_needed) table_.push_back(take_block());
  length_ = len;
}

void PagedKvCache::truncate(int len) {
  if (len < 0 || len > length_)
    throw std::runtime_error("PagedKvCache::truncate: " + std::to_string(len) + " is outside [0, " +
                             std::to_string(length_) + "]");
  // Keep the block holding position len-1; free every block after it.
  const int blocks_needed = (len + block_size_ - 1) / block_size_;
  while (static_cast<int>(table_.size()) > blocks_needed) {
    if (poison_) {
      const size_t rows = static_cast<size_t>(block_size_) * kv_dim_;
      const size_t at = static_cast<size_t>(table_.back()) * rows;
      for (int l = 0; l < num_layers_; ++l) {
        std::fill_n(k_pool_[l].begin() + at, rows, std::numeric_limits<float>::quiet_NaN());
        std::fill_n(v_pool_[l].begin() + at, rows, std::numeric_limits<float>::quiet_NaN());
      }
    }
    free_.push_back(table_.back());
    table_.pop_back();
  }
  length_ = len;
}

KvView PagedKvCache::view(int layer) const {
  KvView v;
  v.k = k_pool_[layer].data();
  v.v = v_pool_[layer].data();
  v.block_table = table_.data();
  v.block_size = block_size_;
  v.kv_dim = kv_dim_;
  return v;
}

}  // namespace specdec
