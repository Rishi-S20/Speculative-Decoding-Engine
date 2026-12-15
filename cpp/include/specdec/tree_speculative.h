// Tree drafting (SpecInfer / Medusa / EAGLE style).
//
// A chain of γ drafts dies at the first wrong guess. A tree hedges: where
// the draft model is unsure it keeps its 2nd (or 3rd) choice too. The target
// scores every node of the tree in ONE forward pass, each node attending
// only to its own ancestors (tree attention), and we keep the longest branch
// that matches the target's own greedy choices.
//
//            ┌─ "mat" ── "."          the draft's best guesses...
//   "the" ───┤
//            └─ "rug" ── "and"        ...and an alternative branch
//
// Tree shape here: `depth` levels; at each level every frontier node offers
// its top-`branch` next tokens, and the `width` most likely of those (by the
// draft's cumulative probability) join the tree. So the tree has at most
// depth × width nodes and costs `depth` draft passes, like a chain of γ = depth.
//
// Greedy only: the output equals plain greedy decoding token for token.
#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "specdec/cached_sequence.h"
#include "specdec/model.h"
#include "specdec/speculative.h"

namespace specdec {

struct DraftTree {
  std::vector<int32_t> tokens;
  std::vector<int> parents;  // index of the parent node, -1 for a root (child of the last token)
  int size() const { return static_cast<int>(tokens.size()); }
};

struct TreeShape {
  int depth = 5;
  int width = 2;   // nodes kept per level
  int branch = 2;  // children considered per frontier node
};

// Builds draft trees with a small model (which must support token trees).
class TreeDrafter {
 public:
  TreeDrafter(Model& draft, TreeShape shape);
  // A tree to follow `seq`, at most min(shape.depth, max_depth) levels deep.
  DraftTree propose(std::span<const int32_t> seq, int max_depth = std::numeric_limits<int>::max());
  void reset() { cache_.reset(); }

 private:
  CachedSequence cache_;  // the draft model's cache holds `seq` between calls
  TreeShape shape_;
};

struct TreeVerifyResult {
  std::vector<int> path;  // accepted nodes, root first
  int32_t next = 0;       // the target's token after them: correction or bonus
};

// Greedy verification of a tree whose node logits come from the target.
// `root_logits` is the target's view after the last sequence token; row
// node_row_offset + i of `node_logits` is its view after node i. Walks down
// the tree while a child matches the target's argmax.
TreeVerifyResult verify_tree_greedy(const DraftTree& tree, std::span<const float> root_logits,
                                    const Logits& node_logits, int node_row_offset);

// The tree version of speculative_generate (greedy). The target must support
// token trees and the prompt must not be empty. stats->drafted counts tree
// nodes; accepted counts accepted nodes.
std::vector<int32_t> tree_speculative_generate(TreeDrafter& drafter, Model& target,
                                               std::span<const int32_t> prompt, int max_new_tokens,
                                               std::span<const int> eos_ids = {},
                                               SpecStats* stats = nullptr);

}  // namespace specdec
