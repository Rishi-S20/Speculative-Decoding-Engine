#include "specdec/tree_speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "specdec/ops.h"

namespace specdec {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Indices and log-probabilities of the k most likely tokens.
std::vector<std::pair<double, int32_t>> top_k_logprobs(std::span<const float> logits, int k) {
  double m = -INFINITY;
  for (float x : logits) m = std::max(m, double(x));
  double z = 0;
  for (float x : logits) z += std::exp(double(x) - m);
  const double log_z = m + std::log(z);
  std::vector<int32_t> idx(logits.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int32_t>(i);
  k = std::min<int>(k, static_cast<int>(idx.size()));
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);  // ties: lower id, like argmax
  });
  std::vector<std::pair<double, int32_t>> out;
  for (int i = 0; i < k; ++i) out.emplace_back(double(logits[idx[i]]) - log_z, idx[i]);
  return out;
}

// Bring a model's cache in line with `seq` (keep the common prefix, at
// least one token left to feed) and return the logits after seq's last token.
Logits sync_and_feed(Model& m, std::vector<int32_t>& cached, std::span<const int32_t> seq) {
  size_t common = 0;
  while (common < cached.size() && common < seq.size() && cached[common] == seq[common]) ++common;
  common = std::min(common, seq.size() - 1);
  m.truncate_cache(static_cast<int>(common));
  Logits out = m.forward(seq.subspan(common), 1);
  cached.assign(seq.begin(), seq.end());
  return out;
}

}  // namespace

TreeDrafter::TreeDrafter(Model& draft, TreeShape shape) : m_(draft), shape_(shape) {
  if (!draft.supports_tree()) throw std::invalid_argument("TreeDrafter: the draft model does not support token trees");
  if (shape.depth < 0 || shape.width < 1 || shape.branch < 1) throw std::invalid_argument("TreeDrafter: bad shape");
}

void TreeDrafter::reset() {
  m_.reset();
  cached_.clear();
}

DraftTree TreeDrafter::propose(std::span<const int32_t> seq) {
  DraftTree tree;
  if (shape_.depth == 0) return tree;
  Logits root = sync_and_feed(m_, cached_, seq);

  struct Frontier {
    int node;        // -1: the root position (after seq)
    int row;         // row in `logits`
    double logp;     // cumulative log-probability of the path
  };
  std::vector<Frontier> frontier = {{-1, 0, 0.0}};
  Logits logits = std::move(root);

  m_.begin_tree();
  for (int level = 0; level < shape_.depth; ++level) {
    // Every frontier node offers its top-`branch` children; keep the
    // `width` most likely paths.
    struct Cand { double logp; int parent; int32_t token; };
    std::vector<Cand> cands;
    for (const auto& f : frontier)
      for (const auto& [lp, tok] : top_k_logprobs(logits.row(f.row), shape_.branch))
        cands.push_back({f.logp + lp, f.node, tok});
    const int keep = std::min<int>(shape_.width, static_cast<int>(cands.size()));
    std::partial_sort(cands.begin(), cands.begin() + keep, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.logp > b.logp; });
    cands.resize(keep);

    std::vector<int32_t> toks;
    std::vector<int> parents;
    for (const auto& c : cands) {
      toks.push_back(c.token);
      parents.push_back(c.parent);
    }
    const int first = tree.size();
    tree.tokens.insert(tree.tokens.end(), toks.begin(), toks.end());
    tree.parents.insert(tree.parents.end(), parents.begin(), parents.end());
    if (level + 1 == shape_.depth) break;  // the last level's logits aren't needed
    logits = m_.forward_tree(toks, parents);
    frontier.clear();
    for (int i = 0; i < keep; ++i) frontier.push_back({first + i, i, cands[i].logp});
  }
  // Drop the tree from the draft's cache; the next round re-syncs to the
  // accepted sequence.
  m_.truncate_cache(static_cast<int>(seq.size()));
  cached_.assign(seq.begin(), seq.end());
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
  if (!target.supports_tree()) throw std::invalid_argument("tree_speculative_generate: target does not support token trees");
  SpecStats stats;
  drafter.reset();
  target.reset();
  std::vector<int32_t> seq(prompt.begin(), prompt.end());
  const size_t n_prompt = seq.size();
  int target_cached = 0;  // the target's cache always holds a prefix of seq
  auto is_eos = [&](int32_t t) { return std::find(eos_ids.begin(), eos_ids.end(), t) != eos_ids.end(); };

  while (static_cast<int>(seq.size() - n_prompt) < max_new_tokens) {
    auto t0 = Clock::now();
    DraftTree tree = drafter.propose(seq);
    stats.draft_seconds += since(t0);

    // One target pass: the not-yet-cached tail of seq as a chain, with the
    // draft tree hanging off its last token.
    t0 = Clock::now();
    const int chain = static_cast<int>(seq.size()) - target_cached;
    std::vector<int32_t> toks(seq.begin() + target_cached, seq.end());
    std::vector<int> parents;
    for (int i = 0; i < chain; ++i) parents.push_back(i - 1);
    for (int j = 0; j < tree.size(); ++j) {
      toks.push_back(tree.tokens[j]);
      parents.push_back(tree.parents[j] < 0 ? chain - 1 : chain + tree.parents[j]);
    }
    target.begin_tree();
    Logits logits = target.forward_tree(toks, parents);
    TreeVerifyResult v = verify_tree_greedy(tree, logits.row(chain - 1), logits, chain);

    std::vector<int> keep;
    for (int i = 0; i < chain; ++i) keep.push_back(i);
    for (int node : v.path) keep.push_back(chain + node);
    target.keep_tree_path(keep);
    stats.target_seconds += since(t0);

    const int accepted = static_cast<int>(v.path.size());
    stats.rounds++;
    stats.drafted += tree.size();
    stats.accepted += accepted;
    stats.accepted_per_round.push_back(accepted);
    stats.gamma_per_round.push_back(tree.size());

    std::vector<int32_t> new_tokens;
    for (int node : v.path) new_tokens.push_back(tree.tokens[node]);
    new_tokens.push_back(v.next);
    target_cached = static_cast<int>(seq.size()) + accepted;  // `next` is not cached yet
    bool done = false;
    for (size_t j = 0; j < new_tokens.size(); ++j)
      if (is_eos(new_tokens[j])) {
        new_tokens.resize(j + 1);
        done = true;
        break;
      }
    seq.insert(seq.end(), new_tokens.begin(), new_tokens.end());
    if (done) break;
  }
  std::vector<int32_t> out(seq.begin() + n_prompt, seq.end());
  if (static_cast<int>(out.size()) > max_new_tokens) out.resize(max_new_tokens);
  stats.generated = static_cast<int>(out.size());
  if (stats_out) *stats_out = stats;
  return out;
}

}  // namespace specdec
