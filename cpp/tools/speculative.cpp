// Speculative decoding from token ids, compared against plain decoding.
//
//   specdec_speculative --draft ~/models/Qwen2.5-0.5B-Instruct \
//                       --target ~/models/Qwen2.5-1.5B-Instruct \
//                       --ids "$(python python/scripts/tokenize_prompt.py 'Write a quicksort in C')" \
//                       --gamma 4 --max-new 128 [--temperature 0.8] [--seed 1] [--baseline]
//
// Prints the generated ids on stdout and statistics on stderr. --baseline
// also runs plain decoding with the target alone, for the speedup, and (when
// greedy) checks the outputs are identical.
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "specdec/load.h"
#include "specdec/generate.h"
#include "specdec/speculative.h"

namespace {

void usage() {
  std::cerr << "usage: specdec_speculative --draft DIR --target DIR --ids 1,2,3 [--gamma 4]\n"
               "                           [--max-new 128] [--temperature 0] [--seed 0]\n"
               "                           [--baseline] [--no-eos]\n"
               "                           [--device cpu|cuda] [--dtype f32|bf16]\n";
  std::exit(2);
}

std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> ids;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty()) ids.push_back(static_cast<int32_t>(std::stol(item)));
  return ids;
}

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string draft_dir, target_dir, ids_arg, device = "cpu", dtype = "f32";
  specdec::SpecConfig cfg;
  bool baseline = false, stop_at_eos = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--draft") draft_dir = next();
    else if (a == "--target") target_dir = next();
    else if (a == "--ids") ids_arg = next();
    else if (a == "--gamma") cfg.gamma = std::stoi(next());
    else if (a == "--max-new") cfg.max_new_tokens = std::stoi(next());
    else if (a == "--temperature") cfg.temperature = std::stod(next());
    else if (a == "--seed") cfg.seed = std::stoull(next());
    else if (a == "--baseline") baseline = true;
    else if (a == "--no-eos") stop_at_eos = false;
    else if (a == "--device") device = next();
    else if (a == "--dtype") dtype = next();
    else usage();
  }
  if (draft_dir.empty() || target_dir.empty() || ids_arg.empty()) usage();

  try {
    auto draft = specdec::load_model(draft_dir, device, dtype);
    auto target = specdec::load_model(target_dir, device, dtype);
    // Same tokenizer is required; the embedding tables may be padded to
    // different sizes (Qwen2.5-7B: 152064 rows, 0.5B: 151936).
    if (draft->config().vocab_size > target->config().vocab_size)
      throw std::runtime_error("draft vocabulary is larger than the target's");
    if (stop_at_eos) cfg.eos_ids = target->config().eos_token_ids;
    auto prompt = parse_ids(ids_arg);

    specdec::ModelDrafter drafter(*draft);
    specdec::SpecStats st;
    auto t0 = std::chrono::steady_clock::now();
    auto out = specdec::speculative_generate(drafter, *target, prompt, cfg, &st);
    double spec_s = seconds_since(t0);

    for (size_t i = 0; i < out.size(); ++i) std::cout << (i ? "," : "") << out[i];
    std::cout << "\n";
    std::cerr << std::fixed << std::setprecision(3)
              << "speculative: " << out.size() << " tokens in " << spec_s << " s ("
              << out.size() / spec_s << " tokens/s), gamma " << cfg.gamma << ", temperature "
              << cfg.temperature << "\n"
              << "  acceptance rate " << st.acceptance_rate() << ", " << st.tokens_per_round()
              << " tokens per target pass, " << st.rounds << " rounds\n"
              << "  time in draft " << st.draft_seconds << " s, in target " << st.target_seconds
              << " s (incl. prompt prefill)\n";

    if (baseline) {
      t0 = std::chrono::steady_clock::now();
      std::vector<int32_t> base;
      if (cfg.temperature > 0) {
        specdec::Rng rng(cfg.seed);
        base = specdec::sample_generate(*target, prompt, cfg.max_new_tokens, cfg.temperature, rng, cfg.eos_ids);
      } else {
        base = specdec::greedy_generate(*target, prompt, cfg.max_new_tokens, cfg.eos_ids);
      }
      double base_s = seconds_since(t0);
      std::cerr << "baseline:    " << base.size() << " tokens in " << base_s << " s ("
                << base.size() / base_s << " tokens/s)\n"
                << "speedup:     " << base_s / spec_s * out.size() / base.size() << "x\n";
      if (cfg.temperature <= 0)
        std::cerr << "identical to baseline: " << (base == out ? "yes" : "NO") << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
