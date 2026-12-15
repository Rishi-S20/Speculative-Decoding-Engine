// Where the time goes in one forward pass, by number of rows.
//
//   specdec_profile --models ~/models/Qwen2.5-0.5B-Instruct,~/models/Qwen2.5-1.5B-Instruct
//                   --device cuda --dtypes f32,f16,bf16 [--rows 1,2,4,8,16,32] [--context 256]
//
// Speculative decoding is only as good as the price of a wide pass: verifying
// γ drafts costs one target pass over γ + 1 rows, a token tree one pass over
// all its nodes. This times, after a `--context`-token prompt:
//
//   chain  forward() over n new tokens, returning all n logit rows
//          (verification: every row is needed)
//   1 row  the same pass returning only the last row: the difference is the
//          lm_head for the other rows plus copying them back to the host
//   tree   forward_tree() over n nodes (a 4-wide tree), all rows returned
//
// and prints each as milliseconds and as a multiple of the first --rows pass
// (1 token by default: a plain decode step). On a
// GPU the ideal is a flat line (the weights are read once whatever n is); a
// line that climbs with n means the matmuls are compute-bound or on a slow
// path. Also times the host-side work per logit row (argmax, log-softmax).
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "cli_util.h"
#include "specdec/load.h"
#include "specdec/ops.h"

namespace {

using specdec::Model;

[[noreturn]] void usage() {
  std::cerr << "usage: specdec_profile --models DIR[,DIR...] [--device cpu|cuda] [--dtypes f32,f16,bf16]\n"
               "                       [--rows 1,2,4,8,16,32] [--context N] [--reps N]\n";
  std::exit(2);
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median milliseconds of `pass` over `reps` runs (after one warm-up), with
// the cache cut back to `context` tokens after each.
template <class Pass>
double time_ms(Model& m, int context, int reps, Pass pass) {
  std::vector<double> ms;
  for (int r = 0; r <= reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    pass();
    const double t = specdec::cli::seconds_since(t0) * 1e3;
    m.truncate_cache(context);
    if (r > 0) ms.push_back(t);
  }
  return median(ms);
}

std::string name_of(const std::string& dir) {
  std::string s = dir;
  while (!s.empty() && s.back() == '/') s.pop_back();
  return s.substr(s.find_last_of('/') + 1);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace specdec;
  try {
    std::string models_arg, device = "cuda", dtypes_arg = "f32", rows_arg = "1,2,4,8,16,32";
    int context = 256, reps = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) usage();
        return argv[++i];
      };
      if (a == "--models") models_arg = next();
      else if (a == "--device") device = next();
      else if (a == "--dtypes") dtypes_arg = next();
      else if (a == "--rows") rows_arg = next();
      else if (a == "--context") context = std::stoi(next());
      else if (a == "--reps") reps = std::stoi(next());
      else usage();
    }
    const auto models = cli::split(models_arg, ',');
    const auto dtypes = cli::split(dtypes_arg, ',');
    std::vector<int> rows;
    for (const auto& r : cli::split(rows_arg, ',')) rows.push_back(std::stoi(r));
    if (models.empty() || dtypes.empty() || rows.empty() || context < 1 || reps < 1) usage();

    std::cout << "| Model | dtype | Rows | Chain ms | × first | Chain, last row only, ms | Tree ms | × first |\n"
                 "|---|---|---|---|---|---|---|---|\n";
    int vocab = 0;
    for (const auto& dir : models) {
      for (const auto& dtype : dtypes) {
        std::unique_ptr<Model> m;
        try {
          m = load_model(dir, device, dtype);
        } catch (const std::exception& e) {
          std::cout << "| " << name_of(dir) << " | " << dtype << " | – | failed to load: " << e.what() << " |||||\n";
          continue;
        }
        vocab = m->config().vocab_size;
        std::mt19937 rng(1);
        auto random_tokens = [&](int n) {
          std::vector<int32_t> t(n);
          for (auto& x : t) x = static_cast<int32_t>(rng() % 20000);  // ordinary text-range ids
          return t;
        };
        m->forward(random_tokens(context), 1);
        double one = 0;
        for (int n : rows) {
          const auto toks = random_tokens(n);
          std::vector<int> parents(n);  // a 4-wide tree: 4 roots, then each node under the one 4 back
          for (int i = 0; i < n; ++i) parents[i] = i < 4 ? -1 : i - 4;
          const double chain = time_ms(*m, context, reps, [&] { m->forward(toks); });
          const double last = time_ms(*m, context, reps, [&] { m->forward(toks, 1); });
          const double tree = m->supports_tree() ? time_ms(*m, context, reps, [&] {
            m->begin_tree();
            m->forward_tree(toks, parents);
          }) : 0;
          if (n == rows.front()) one = chain;  // the multiples are relative to the first (smallest) pass
          std::cout << std::fixed << std::setprecision(2) << "| " << name_of(dir) << " | " << dtype << " | " << n
                    << " | " << chain << " | " << chain / one << " | " << last << " | " << tree << " | "
                    << tree / one << " |\n"
                    << std::flush;
        }
      }
    }

    // Host-side work per vocabulary-sized logit row.
    if (vocab > 0) {
      std::vector<float> row(vocab);
      std::mt19937 rng(2);
      std::normal_distribution<float> normal(0.f, 3.f);
      for (auto& x : row) x = normal(rng);
      const int iters = 200;
      double sink = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        row[(i * 7919) % vocab] += 1e-3f;  // keep the compiler from hoisting the call
        sink += ops::argmax(row);
      }
      const double argmax_ms = cli::seconds_since(t0) * 1e3 / iters;
      t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        row[(i * 7919) % vocab] += 1e-3f;
        sink += ops::log_sum_exp(row);
      }
      const double lse_ms = cli::seconds_since(t0) * 1e3 / iters;
      std::cout << "\nHost work per " << vocab << "-logit row: argmax " << std::setprecision(3) << argmax_ms
                << " ms, log-softmax normaliser " << lse_ms << " ms" << (sink == 0.5 ? " " : "") << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
