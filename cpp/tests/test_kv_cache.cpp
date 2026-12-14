#include <gtest/gtest.h>

#include <set>

#include "specdec/kv_cache.h"

using namespace specdec;

TEST(PagedKvCache, BlocksFollowLengthAtBoundaries) {
  PagedKvCache c(2, 4, /*block_size=*/16);
  // length -> blocks: 0->0, 1->1, 15->1, 16->1, 17->2, 32->2, 33->3
  for (auto [len, blocks] : std::vector<std::pair<int, int>>{
           {1, 1}, {15, 1}, {16, 1}, {17, 2}, {32, 2}, {33, 3}, {16, 1}, {0, 0}, {48, 3}, {31, 2}}) {
    c.resize(len);
    EXPECT_EQ(c.length(), len);
    EXPECT_EQ(c.blocks_in_use(), blocks) << "len " << len;
    EXPECT_EQ(c.blocks_in_use() + c.blocks_free(), c.blocks_allocated());
  }
}

TEST(PagedKvCache, TruncateFreesAndReusesBlocks) {
  PagedKvCache c(1, 2, 4);
  c.resize(40);  // 10 blocks
  const int allocated = c.blocks_allocated();
  c.truncate(9);  // keeps 3 blocks
  EXPECT_EQ(c.blocks_in_use(), 3);
  c.resize(40);  // must reuse freed blocks, not grow the pool
  EXPECT_EQ(c.blocks_allocated(), allocated);
  std::set<int32_t> distinct(c.block_table().begin(), c.block_table().end());
  EXPECT_EQ(distinct.size(), c.block_table().size());  // no block used twice
  EXPECT_THROW(c.truncate(41), std::runtime_error);
}

TEST(PagedKvCache, RowsAreDistinctAndSurviveRollback) {
  const int L = 3, D = 5, B = 4;
  PagedKvCache c(L, D, B);
  c.resize(23);
  for (int l = 0; l < L; ++l)
    for (int p = 0; p < 23; ++p)
      for (int d = 0; d < D; ++d) {
        c.k_row(l, p)[d] = 1000.f * l + 10.f * p + d;
        c.v_row(l, p)[d] = -(1000.f * l + 10.f * p + d);
      }
  c.truncate(10);  // mid-block
  c.resize(30);    // regrow: positions 10..29 may land in recycled blocks
  for (int l = 0; l < L; ++l)
    for (int p = 10; p < 30; ++p)
      for (int d = 0; d < D; ++d) c.k_row(l, p)[d] = c.v_row(l, p)[d] = 7.f;
  // Positions 0..9 must be untouched by the writes to 10..29.
  for (int l = 0; l < L; ++l)
    for (int p = 0; p < 10; ++p)
      for (int d = 0; d < D; ++d) {
        ASSERT_EQ(c.k_row(l, p)[d], 1000.f * l + 10.f * p + d) << l << " " << p;
        ASSERT_EQ(c.v_row(l, p)[d], -(1000.f * l + 10.f * p + d));
      }
}

TEST(PagedKvCache, ViewAddressesMatchRowPointers) {
  PagedKvCache c(2, 3, 5);
  c.resize(17);
  c.truncate(6);
  c.resize(21);
  for (int l = 0; l < 2; ++l) {
    KvView v = c.view(l);
    for (int p = 0; p < 21; ++p) {
      EXPECT_EQ(v.k_row(p), c.k_row(l, p));
      EXPECT_EQ(v.v_row(p), c.v_row(l, p));
    }
  }
}
