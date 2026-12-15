// TokenTree: the backend-independent tree bookkeeping behind forward_tree()
// and keep_tree_path() (CPU and CUDA).
#include <gtest/gtest.h>

#include <stdexcept>

#include "specdec/token_tree.h"

using specdec::TokenTree;

namespace {

//        node:  0   1   2   3   4   5   6   7
// tree:   0 ── 1 ── 2
//         └─── 3 ── 4
//                └── 5
//         6 ── 7
const std::vector<int> kParents = {-1, 0, 1, 0, 3, 3, -1, 6};

}  // namespace

TEST(TokenTree, LayoutPositionsAndAncestorRows) {
  TokenTree t;
  t.begin(10);
  auto l = t.layout(kParents);
  EXPECT_EQ(l.positions, (std::vector<int>{10, 11, 12, 11, 12, 12, 10, 11}));
  EXPECT_EQ(l.offsets, (std::vector<int>{0, 1, 3, 6, 8, 11, 14, 15, 17}));
  EXPECT_EQ(l.rows, (std::vector<int>{10, 10, 11, 10, 11, 12, 10, 13, 10, 13, 14, 10, 13, 15, 16, 16, 17}));
}

TEST(TokenTree, GrowingInBatchesGivesTheSameLayout) {
  TokenTree once, grown;
  once.begin(4);
  grown.begin(4);
  auto all = once.layout(kParents);
  std::span<const int> p(kParents);
  auto a = grown.layout(p.subspan(0, 5));
  grown.add(p.subspan(0, 5));
  auto b = grown.layout(p.subspan(5));
  grown.add(p.subspan(5));
  EXPECT_EQ(grown.size(), 8);
  std::vector<int> positions = a.positions, rows = a.rows;
  positions.insert(positions.end(), b.positions.begin(), b.positions.end());
  rows.insert(rows.end(), b.rows.begin(), b.rows.end());
  EXPECT_EQ(positions, all.positions);
  EXPECT_EQ(rows, all.rows);
}

TEST(TokenTree, RejectsBadParentsAndPaths) {
  TokenTree t;
  EXPECT_FALSE(t.is_open());
  t.begin(0);
  EXPECT_THROW(t.layout(std::vector<int>{-1, 1}), std::invalid_argument);  // not an earlier node
  EXPECT_THROW(t.layout(std::vector<int>{-2}), std::invalid_argument);
  t.add(kParents);
  EXPECT_NO_THROW(t.check_path(std::vector<int>{0, 3, 5}));
  EXPECT_NO_THROW(t.check_path(std::vector<int>{}));
  EXPECT_THROW(t.check_path(std::vector<int>{3, 4}), std::invalid_argument);  // 3 is not a root
  EXPECT_THROW(t.check_path(std::vector<int>{0, 4}), std::invalid_argument);  // 4's parent is 3
  EXPECT_THROW(t.check_path(std::vector<int>{6, 8}), std::invalid_argument);  // no node 8
  t.close();
  EXPECT_THROW(t.check_path(std::vector<int>{}), std::runtime_error);
}
