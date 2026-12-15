// Choosing γ, the number of tokens to draft per round (roadmap step 6).
//
// The best γ depends on how often drafts are accepted (α) and on how much a
// draft token costs compared with a target pass, and both change with the
// task and even within one answer. AdaptiveGamma estimates them as it goes
// and picks the γ with the highest expected tokens per second:
//
//   expected tokens per round  E(α, γ) = (1 − α^(γ+1)) / (1 − α)
//   time per round             T(γ)    = t_target·(1 + β·γ) + γ·t_draft
//   choose γ maximising E(α, γ) / T(γ)
//
// t_target is one target pass for a single token; β is how much each extra
// verified token adds to that pass (about 0.1 on a CPU, less on a GPU);
// t_draft is one draft token. α and the times are exponential moving
// averages, so the choice follows the text as it changes.
#pragma once

namespace specdec {

class GammaPolicy {
 public:
  virtual ~GammaPolicy() = default;
  // γ for the next round (the loop caps it at the remaining token budget).
  virtual int next_gamma() = 0;
  // Called after every round with what happened in it.
  virtual void observe(int drafted, int accepted, double draft_seconds, double target_seconds) = 0;
  // Called when a new generation starts.
  virtual void reset() = 0;
};

class FixedGamma : public GammaPolicy {
 public:
  explicit FixedGamma(int gamma) : gamma_(gamma) {}
  int next_gamma() override { return gamma_; }
  void observe(int, int, double, double) override {}
  void reset() override {}

 private:
  int gamma_;
};

class AdaptiveGamma : public GammaPolicy {
 public:
  struct Options {
    int min_gamma = 1;
    int max_gamma = 10;
    double decay = 0.8;          // weight of the past in the moving averages
    double prior_alpha = 0.7;    // α before any evidence
    double prior_weight = 2.0;   // how many rounds of evidence the prior is worth
    double beta = 0.1;           // extra target cost per verified token
    double cost_ratio = -1;      // t_draft / t_target; < 0 means measure it
  };

  AdaptiveGamma() : AdaptiveGamma(Options{}) {}
  explicit AdaptiveGamma(Options o) : o_(o) { reset(); }

  int next_gamma() override;
  void observe(int drafted, int accepted, double draft_seconds, double target_seconds) override;
  void reset() override;

  double alpha() const;
  double cost_ratio() const;

  static double expected_tokens(double alpha, int gamma);
  // Expected tokens per unit of target time for a given α and cost ratio.
  static double expected_speed(double alpha, int gamma, double cost_ratio, double beta);

 private:
  Options o_;
  // Moving averages of accepted drafts and of rejections. Under the
  // independent-acceptance model a round that accepts n and then rejects
  // contributes n successes and 1 failure, so α ≈ acc / (acc + rej).
  double acc_ = 0, rej_ = 0;
  double t_draft_ = 0, t_target_ = 0;  // per draft token, per 1-token target pass
  bool have_draft_time_ = false, have_target_time_ = false;
  int rounds_ = 0;
  int last_gamma_ = 0;
};

}  // namespace specdec
