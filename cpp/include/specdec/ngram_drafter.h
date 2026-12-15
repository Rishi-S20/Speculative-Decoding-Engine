// N-gram ("prompt lookup") drafter: no model at all.
//
// Find the most recent earlier place where the last n tokens of the sequence
// appeared before, and propose the tokens that followed them there. It
// costs nothing to run, and it is right surprisingly often when the output
// repeats its input: code that edits code, JSON that echoes field names,
// summaries that quote the source, agents re-reading tool output.
//
// Tries n = max_ngram down to min_ngram and uses the first (longest) match.
// When nothing matches it proposes no tokens, and the speculative loop falls
// back to one ordinary target step.
#pragma once

#include "specdec/drafter.h"

namespace specdec {

class NgramDrafter : public Drafter {
 public:
  // vocab_size is needed for sampling, where the draft distribution q is a
  // one-hot vector on the proposed token.
  NgramDrafter(int vocab_size, int max_ngram = 3, int min_ngram = 1)
      : vocab_(vocab_size), max_n_(max_ngram), min_n_(min_ngram) {}

  Draft propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) override;

  // The lookup on its own (used by propose and the tests).
  static std::vector<int32_t> lookup(std::span<const int32_t> seq, int gamma, int max_ngram,
                                     int min_ngram);

 private:
  int vocab_, max_n_, min_n_;
};

// Uses the n-gram drafter when it finds a match, and the fallback drafter
// (usually a small model) otherwise: free drafts when the text repeats,
// model drafts when it doesn't.
class CombinedDrafter : public Drafter {
 public:
  CombinedDrafter(NgramDrafter& ngram, Drafter& fallback) : ngram_(ngram), fallback_(fallback) {}
  Draft propose(std::span<const int32_t> seq, int gamma, double temperature, Rng& rng) override;
  void reset() override {
    ngram_.reset();
    fallback_.reset();
    ngram_rounds = fallback_rounds = 0;
  }
  // Rounds drafted by each source since the last reset().
  int ngram_rounds = 0, fallback_rounds = 0;

 private:
  NgramDrafter& ngram_;
  Drafter& fallback_;
};

}  // namespace specdec
