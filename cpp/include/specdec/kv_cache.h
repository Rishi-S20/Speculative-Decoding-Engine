// Paged KV cache (roadmap step 4).
//
// Keys and values are stored in fixed-size blocks of `block_size` token rows
// taken from a shared pool, and a block table maps the sequence's logical
// block i to a physical block. Rolling back frees whole blocks past the new
// length back to the pool; growing takes blocks from the free list. This is
// the vLLM "PagedAttention" layout in miniature: with several sequences
// (batching, step 7) they share one pool and no sequence needs a contiguous
// worst-case reservation.
//
// Row for token position `pos` in layer `l`:
//   pool_k[l] + (block_table[pos / block_size] * block_size + pos % block_size) * kv_dim
#pragma once

#include <cstdint>
#include <vector>

namespace specdec {

// What attention needs to find a row: the layer's pool base pointers plus
// the block table. A contiguous cache is block_table == nullptr.
struct KvView {
  const float* k = nullptr;
  const float* v = nullptr;
  const int32_t* block_table = nullptr;  // nullptr: rows are contiguous
  int block_size = 0;
  int kv_dim = 0;

  const float* k_row(int pos) const { return k + offset(pos); }
  const float* v_row(int pos) const { return v + offset(pos); }
  size_t offset(int pos) const {
    if (!block_table) return static_cast<size_t>(pos) * kv_dim;
    const size_t block = static_cast<size_t>(block_table[pos / block_size]);
    return (block * block_size + pos % block_size) * kv_dim;
  }
};

class PagedKvCache {
 public:
  PagedKvCache(int num_layers, int kv_dim, int block_size = 16);

  int length() const { return length_; }
  int block_size() const { return block_size_; }

  // Make room for positions [0, len) — allocating blocks as needed — and set
  // the length to len. Rows past the old length are uninitialised.
  void resize(int len);
  // Shorten to len and return the blocks past it to the free list.
  void truncate(int len);

  float* k_row(int layer, int pos) { return const_cast<float*>(view(layer).k_row(pos)); }
  float* v_row(int layer, int pos) { return const_cast<float*>(view(layer).v_row(pos)); }
  KvView view(int layer) const;

  int blocks_in_use() const { return static_cast<int>(table_.size()); }
  int blocks_free() const { return static_cast<int>(free_.size()); }
  int blocks_allocated() const { return pool_blocks_; }
  const std::vector<int32_t>& block_table() const { return table_; }

  // Testing aid: fill freed blocks with NaN, so a rollback that frees a
  // block still in use (an off-by-one) poisons the logits instead of
  // silently working because the block came straight back.
  void set_poison_freed_blocks(bool on) { poison_ = on; }

 private:
  int32_t take_block();

  int num_layers_, kv_dim_, block_size_;
  int length_ = 0;
  int pool_blocks_ = 0;
  bool poison_ = false;
  std::vector<std::vector<float>> k_pool_, v_pool_;  // [layer][pool_blocks * block_size * kv_dim]
  std::vector<int32_t> table_;                       // logical block -> physical block
  std::vector<int32_t> free_;                        // physical blocks not in use (LIFO)
};

}  // namespace specdec
