#include "specdec/gamma_policy.h"

#include <algorithm>
#include <cmath>

namespace specdec {

double AdaptiveGamma::expected_tokens(double alpha, int gamma) {
  if (alpha >= 1.0) return gamma + 1.0;
  return (1.0 - std::pow(alpha, gamma + 1)) / (1.0 - alpha);
}

double AdaptiveGamma::expected_speed(double alpha, int gamma, double cost_ratio, double beta) {
  return expected_tokens(alpha, gamma) / (1.0 + beta * gamma + gamma * cost_ratio);
}

void AdaptiveGamma::reset() {
  acc_ = o_.prior_alpha * o_.prior_weight;
  rej_ = (1.0 - o_.prior_alpha) * o_.prior_weight;
  t_draft_ = t_target_ = 0;
  have_draft_time_ = have_target_time_ = false;
  rounds_ = 0;
  last_gamma_ = 0;
}

double AdaptiveGamma::alpha() const { return acc_ / std::max(acc_ + rej_, 1e-9); }

double AdaptiveGamma::cost_ratio() const {
  if (o_.cost_ratio >= 0) return o_.cost_ratio;
  if (!have_draft_time_ || !have_target_time_ || t_target_ <= 0) return 0.2;  // until measured
  return t_draft_ / t_target_;
}

int AdaptiveGamma::next_gamma() {
  const double a = alpha(), c = cost_ratio();
  int best = o_.min_gamma;
  double best_speed = -1;
  for (int g = o_.min_gamma; g <= o_.max_gamma; ++g) {
    const double s = expected_speed(a, g, c, o_.beta);
    if (s > best_speed + 1e-12) {
      best_speed = s;
      best = g;
    }
  }
  last_gamma_ = best;
  return best;
}

void AdaptiveGamma::observe(int drafted, int accepted, double draft_seconds, double target_seconds) {
  const double d = o_.decay;
  ++rounds_;
  if (drafted > 0) {
    acc_ = d * acc_ + accepted;
    rej_ = d * rej_ + (accepted < drafted ? 1.0 : 0.0);
    const double per_token = draft_seconds / drafted;
    t_draft_ = have_draft_time_ ? d * t_draft_ + (1 - d) * per_token : per_token;
    have_draft_time_ = true;
  }
  // The first round's target pass includes the prompt prefill: skip it.
  if (rounds_ > 1 && target_seconds > 0) {
    const double one_token = target_seconds / (1.0 + o_.beta * drafted);
    t_target_ = have_target_time_ ? d * t_target_ + (1 - d) * one_token : one_token;
    have_target_time_ = true;
  }
}

}  // namespace specdec
