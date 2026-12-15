// Greedy generation from token ids, with timing.
//
//   specdec_generate --model ~/models/Qwen2.5-1.5B-Instruct
//                    --ids 785,6722,315,9625,374 --max-new 32
//
// There is no tokenizer in C++: get ids with
//   python python/scripts/tokenize_prompt.py "The capital of France is"
// and turn the output back into text with
//   python python/scripts/tokenize_prompt.py --decode 12095,13,...
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "cli_util.h"
#include "specdec/generate.h"
#include "specdec/load.h"
#include "specdec/ops.h"
#include "specdec/thread_pool.h"

namespace {

[[noreturn]] void usage() {
  std::cerr << "usage: specdec_generate --model DIR --ids 1,2,3 [--max-new N] [--no-eos]\n"
               "                        [--device cpu|cuda] [--dtype f32|bf16|f16]\n";
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  using namespace specdec;
  try {
    std::string model_dir, ids_arg, device = "cpu", dtype = "f32";
    int max_new = 32;
    bool stop_at_eos = true;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) usage();
        return argv[++i];
      };
      if (a == "--model") model_dir = next();
      else if (a == "--ids") ids_arg = next();
      else if (a == "--max-new") max_new = std::stoi(next());
      else if (a == "--no-eos") stop_at_eos = false;
      else if (a == "--device") device = next();
      else if (a == "--dtype") dtype = next();
      else usage();
    }
    if (model_dir.empty() || ids_arg.empty()) usage();

    const auto t0 = std::chrono::steady_clock::now();
    auto model = load_model(model_dir, device, dtype);
    const double load_s = cli::seconds_since(t0);
    const auto& cfg = model->config();
    std::cerr << "loaded " << model_dir << ": " << cfg.num_layers << " layers, hidden "
              << cfg.hidden_size << ", on " << device << " (" << dtype << ") in " << load_s << " s\n";
    if (device == "cpu")
      std::cerr << "matmul: " << ops::linear_backend() << ", threads: " << ThreadPool::global().size()
                << "\n";

    const std::vector<int32_t> prompt = cli::parse_ids(ids_arg);
    GenerateStats stats;
    const std::vector<int> eos = stop_at_eos ? cfg.eos_token_ids : std::vector<int>{};
    auto out = greedy_generate(*model, prompt, max_new, eos, &stats);

    for (size_t i = 0; i < out.size(); ++i) std::cout << (i ? "," : "") << out[i];
    std::cout << "\n";
    std::cerr << "prefill: " << stats.prompt_tokens << " tokens in " << stats.prefill_seconds
              << " s; decode: " << stats.generated_tokens << " tokens, "
              << stats.decode_tokens_per_second() << " tokens/s\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
