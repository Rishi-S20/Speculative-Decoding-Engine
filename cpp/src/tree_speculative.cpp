#include "specdec/tree_speculative.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "loop_util.h"
#include "specdec/ops.h"

namespace specdec {

using detail::Clock;
using detail::seconds_since;

namespace {

// The k most likely tokens and their log-probabilities, most likely first
// (ties: lower id first, like argmax).
std::vector<std::pair<double, int32_t>> top_k_logprobs(std::span<const float> logits, int k) {
  k = std::min<int>(k, static_cast<int>(logits.size()));
  // Best k (logit, id) so far, in descending order. A later id must be
  // strictly greater to get in, and goes after any equal logits, so ties keep
  // the lower id first.
  std::vector<std::pair<float, int32_t>> best;
  best.reserve(k + 1);
  for (size_t i = 0; i < logits.size(); ++i) {
    const float x = logits[i];
    if (static_cast<int>(best.size()) == k && !(x > best.back().first)) continue;
    auto at = std::upper_bound(best.begin(), best.end(), x,
                               [](float v, const std::pair<float, int32_t>& e) { return v > e.first; });
    best.insert(at, {x, static_cast<int32_t>(i)});
    if (static_cast<int>(best.size()) > k) best.pop_back();
  }
  double m = -std::numeric_limits<double>::infinity();
  for (float x : logits) m = std::max(m, double(x));
  double z = 0;
  for (float x : logits) z += std::exp(double(x) - m);
  const double log_z = m + std::log(z);
  std::vector<std::pair<double, int32_t>> out;
  for (const auto& [x, id] : best) out.emplace_back(double(x) - log_z, id);
  return out;
}

}  // namespace

TreeDrafter::TreeDrafter(Model& draft, TreeShape shape) : cache_(draft), shape_(shape) {
  if (!draft.supports_tree())
    throw std::invalid_argument("TreeDrafter: the draft model does not support token trees");
  if (shape.depth < 0 || shape.width < 1 || shape.branch < 1)
    throw std::invalid_argument("TreeDrafter: bad shape");
}

DraftTree TreeDrafter::propose(std::span<const int32_t> seq, int max_depth) {
  DraftTree tree;
  const int depth = std::min(shape_.depth, max_depth);
  if (depth <= 0) return tree;
  Logits logits = cache_.feed(seq, 1);  // the draft's view after seq
  Model& m = cache_.model();

  struct Frontier {
    int node;     // -1: the root position (after seq)
    int row;      // row in `logits`
    double logp;  // cumulative log-probability of the path
  };
  std::vector<Frontier> frontier = {{-1, 0, 0.0}};

  m.begin_tree();
  for (int level = 0; level < depth; ++level) {
    // Every frontier node offers its top-`branch` children; keep the
    // `width` most likely paths.
    struct Cand {
      double logp;
      int parent;
      int32_t token;
    };
    std::vector<Cand> cands;
    for (const auto& f : frontier)
      for (const auto& [lp, tok] : top_k_logprobs(logits.row(f.row), shape_.branch))
        cands.push_back({f.logp + lp, f.node, tok});
    const int keep = std::min<int>(shape_.width, static_cast<int>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.logp > b.logp; });

    const int first = tree.size();
    for (int i = 0; i < keep; ++i) {
      tree.tokens.push_back(cands[i].token);
      tree.parents.push_back(cands[i].parent);
    }
    if (level + 1 == depth) break;  // the last level's logits aren't needed
    logits = m.forward_tree(std::span(tree.tokens).subspan(first),
                            std::span(tree.parents).subspan(first));
    frontier.clear();
    for (int i = 0; i < keep; ++i) frontier.push_back({first + i, i, cands[i].logp});
  }
  // Drop the tree from the draft's cache, which again holds exactly `seq`.
  m.truncate_cache(static_cast<int>(seq.size()));
  return tree;
}

TreeVerifyResult verify_tree_greedy(const DraftTree& tree, std::span<const float> root_logits,
                                    const Logits& node_logits, int node_row_offset) {
  TreeVerifyResult r;
  int cur = -1;
  std::span<const float> view = root_logits;
  while (true) {
    const int32_t want = ops::argmax(view);
    int next_node = -1;
    for (int j = 0; j < tree.size(); ++j)
      if (tree.parents[j] == cur && tree.tokens[j] == want) {
        next_node = j;
        break;
      }
    if (next_node < 0) {
      r.next = want;  // correction, or bonus after the deepest accepted node
      return r;
    }
    r.path.push_back(next_node);
    cur = next_node;
    view = node_logits.row(node_row_offset + next_node);
  }
}

std::vector<int32_t> tree_speculative_generate(TreeDrafter& drafter, Model& target,
                                               std::span<const int32_t> prompt, int max_new_tokens,
                                               std::span<const int> eos_ids, SpecStats* stats_out) {
  if (!target.supports_tree())
    throw std::invalid_argument("tree_speculative_generate: target does not support token trees");
  if (prompt.empty()) throw std::invalid_argument("tree_speculative_generate: empty prompt");
  SpecStats stats;
  drafter.reset();
  target.reset();
  std::vector<int32_t> seq(prompt.begin(), prompt.end());
  const size_t n_prompt = seq.size();
  auto generated = [&] { return static_cast<int>(seq.size() - n_prompt); };
  int target_cached = 0;  // the target's cache always holds a prefix of seq

  while (generated() < max_new_tokens) {
    // The round emits up to depth + 1 tokens: don't draft past the budget.
    auto t0 = Clock::now();
    DraftTree tree = drafter.propose(seq, max_new_tokens - generated() - 1);
    const double draft_s = seconds_since(t0);

    // One target pass: the not-yet-cached tail of seq as a chain, with the
    // draft tree hanging off its last token. Only that last chain token and
    // the tree nodes need logits: row 0 is the view after seq, row 1 + j the
    // view after node j.
    t0 = Clock::now();
    const int chain = static_cast<int>(seq.size()) - target_cached;
    std::vector<int32_t> toks(seq.begin() + target_cached, seq.end());
    std::vector<int> parents(chain);
    std::iota(parents.begin(), parents.end(), -1);
    for (int j = 0; j < tree.size(); ++j) {
      toks.push_back(tree.tokens[j]);
      parents.push_back(tree.parents[j] < 0 ? chain - 1 : chain + tree.parents[j]);
    }
    target.begin_tree();
    Logits logits = target.forward_tree(toks, parents, tree.size() + 1);
    TreeVerifyResult v = verify_tree_greedy(tree, logits.row(0), logits, 1);

    // Keep the chain and the accepted path in the target's cache.
    std::vector<int> keep(chain);
    std::iota(keep.begin(), keep.end(), 0);
    for (int node : v.path) keep.push_back(chain + node);
    target.keep_tree_path(keep);
    const double target_s = seconds_since(t0);
    stats.record_round(tree.size(), static_cast<int>(v.path.size()), draft_s, target_s);

    const size_t n_seq = seq.size();
    for (int node : v.path) seq.push_back(tree.tokens[node]);
    target_cached = static_cast<int>(seq.size());  // `next` is not cached yet
    seq.push_back(v.next);
    if (detail::cut_at_eos(seq, n_seq, eos_ids)) break;
  }
  std::vector<int32_t> out(seq.begin() + static_cast<std::ptrdiff_t>(n_prompt), seq.end());
  stats.generated = static_cast<int>(out.size());
  if (stats_out) *stats_out = std::move(stats);
  return out;
}

}  // namespace specdec
