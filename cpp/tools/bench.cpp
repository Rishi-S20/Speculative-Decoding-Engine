// Benchmark drafters and γ across task types (roadmap step 5).
//
//   specdec_bench --draft ~/models/Qwen2.5-0.5B-Instruct \
//                 --target ~/models/Qwen2.5-1.5B-Instruct \
//                 --prompts bench/prompts.json --max-new 128 \
//                 --configs baseline,model:2,model:4,model:8,ngram:4,ngram:8,combined:4 \
//                           (also: adaptive, stop:8, adaptive-stop: step 6; \
//                            tree:5x2x2 = depth x width x branch: step 7) \
//                 --out bench/results_cpu.json [--device cuda --dtype bf16] [--tasks code,json]
//
// Every config runs greedily on every prompt. Greedy speculative output must
// equal the baseline's token for token; any difference is reported (it would
// be a bug, or a floating-point near-tie on GPU in bf16). Prints a summary
// table per task and writes every run to --out as JSON.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <algorithm>
#include <string>
#include <vector>

#include "specdec/generate.h"
#include "specdec/json.h"
#include "specdec/load.h"
#include "specdec/ngram_drafter.h"
#include "specdec/speculative.h"
#include "specdec/tree_speculative.h"

using namespace specdec;

namespace {

struct Config {
  // baseline | model | ngram | combined | adaptive (model drafter, adaptive γ)
  // | stop (model drafter that stops below 0.4 confidence, max γ given)
  // | adaptive-stop (both) | tree (tree:DxWxB, depth x width x branch; step 7)
  std::string kind;
  int gamma = 0;
  TreeShape tree;
  std::string name() const {
    if (kind == "tree")
      return "tree:" + std::to_string(tree.depth) + "x" + std::to_string(tree.width) + "x" +
             std::to_string(tree.branch);
    return gamma == 0 ? kind : kind + ":" + std::to_string(gamma);
  }
};

struct Run {
  std::string task, config;
  int prompt = 0, tokens = 0, rounds = 0, drafted = 0, accepted = 0;
  double seconds = 0, draft_seconds = 0, mean_gamma = 0;
  bool matches_baseline = true;
};

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep))
    if (!item.empty()) out.push_back(item);
  return out;
}

[[noreturn]] void usage() {
  std::cerr << "usage: specdec_bench --draft DIR --target DIR --prompts FILE [--max-new N]\n"
               "                     [--configs baseline,model:4,ngram:4,combined:4] [--tasks a,b]\n"
               "                     [--out FILE] [--device cpu|cuda] [--dtype f32|bf16]\n";
  std::exit(2);
}

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string draft_dir, target_dir, prompts_path, out_path, device = "cpu", dtype = "f32";
  std::string configs_arg = "baseline,model:2,model:4,model:8,ngram:4,ngram:8,combined:4", tasks_arg;
  int max_new = 128;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--draft") draft_dir = next();
    else if (a == "--target") target_dir = next();
    else if (a == "--prompts") prompts_path = next();
    else if (a == "--out") out_path = next();
    else if (a == "--configs") configs_arg = next();
    else if (a == "--tasks") tasks_arg = next();
    else if (a == "--max-new") max_new = std::stoi(next());
    else if (a == "--device") device = next();
    else if (a == "--dtype") dtype = next();
    else usage();
  }
  if (target_dir.empty() || prompts_path.empty()) usage();

  std::vector<Config> configs;
  bool need_draft = false;
  for (const auto& c : split(configs_arg, ',')) {
    auto parts = split(c, ':');
    Config cfg;
    cfg.kind = parts[0];
    if (cfg.kind == "tree") {
      auto dims = split(parts.size() > 1 ? parts[1] : "5x2x2", 'x');
      if (dims.size() != 3) usage();
      cfg.tree = TreeShape{std::stoi(dims[0]), std::stoi(dims[1]), std::stoi(dims[2])};
    } else if (parts.size() > 1) {
      cfg.gamma = std::stoi(parts[1]);
    }
    static const std::vector<std::string> kinds = {"baseline", "model", "ngram", "combined",
                                                   "adaptive", "stop", "adaptive-stop", "tree"};
    if (std::find(kinds.begin(), kinds.end(), cfg.kind) == kinds.end()) usage();
    if (cfg.kind != "baseline" && cfg.kind != "ngram") need_draft = true;
    configs.push_back(cfg);
  }
  if (configs.empty() || configs[0].kind != "baseline") {
    std::cerr << "the first config must be baseline (speedups are relative to it)\n";
    return 2;
  }
  if (need_draft && draft_dir.empty()) usage();

  try {
    auto target = load_model(target_dir, device, dtype);
    std::unique_ptr<Model> draft;
    if (need_draft) draft = load_model(draft_dir, device, dtype);
    const auto eos = target->config().eos_token_ids;
    auto doc = json::parse_file(prompts_path);
    std::vector<std::string> only = split(tasks_arg, ',');

    std::vector<Run> runs;
    for (const auto& [task, items] : doc.at("tasks").as_object()) {
      if (!only.empty() && std::find(only.begin(), only.end(), task) == only.end()) continue;
      for (size_t k = 0; k < items.size(); ++k) {
        auto ids64 = items[k].at("ids").as_int_vector();
        std::vector<int32_t> prompt(ids64.begin(), ids64.end());
        std::vector<int32_t> base_out;
        for (const auto& c : configs) {
          Run r;
          r.task = task;
          r.config = c.name();
          r.prompt = static_cast<int>(k);
          std::vector<int32_t> out;
          double t0 = now();
          if (c.kind == "baseline") {
            out = greedy_generate(*target, prompt, max_new, eos);
          } else if (c.kind == "tree") {
            TreeDrafter td(*draft, c.tree);
            SpecStats st;
            out = tree_speculative_generate(td, *target, prompt, max_new, eos, &st);
            r.rounds = st.rounds;
            r.drafted = st.drafted;
            r.accepted = st.accepted;
            r.draft_seconds = st.draft_seconds;
            r.mean_gamma = st.rounds ? double(st.drafted) / st.rounds : 0;
          } else {
            SpecConfig sc;
            sc.gamma = c.gamma;
            sc.max_new_tokens = max_new;
            sc.eos_ids = eos;
            SpecStats st;
            NgramDrafter ngram(target->config().vocab_size);
            const bool stop = c.kind == "stop" || c.kind == "adaptive-stop";
            const bool adaptive = c.kind == "adaptive" || c.kind == "adaptive-stop";
            std::unique_ptr<ModelDrafter> md;
            if (draft) md = std::make_unique<ModelDrafter>(*draft, stop ? 0.4 : 0.0);
            AdaptiveGamma policy;
            if (adaptive) sc.gamma_policy = &policy;
            if (stop && !adaptive && sc.gamma == 0) sc.gamma = 8;
            std::unique_ptr<CombinedDrafter> both;
            if (md) both = std::make_unique<CombinedDrafter>(ngram, *md);
            Drafter* d = c.kind == "ngram"      ? static_cast<Drafter*>(&ngram)
                         : c.kind == "combined" ? static_cast<Drafter*>(both.get())
                                                : static_cast<Drafter*>(md.get());
            out = speculative_generate(*d, *target, prompt, sc, &st);
            r.rounds = st.rounds;
            r.drafted = st.drafted;
            r.accepted = st.accepted;
            r.draft_seconds = st.draft_seconds;
            for (int g : st.gamma_per_round) r.mean_gamma += g;
            if (st.rounds) r.mean_gamma /= st.rounds;
          }
          r.seconds = now() - t0;
          r.tokens = static_cast<int>(out.size());
          if (c.kind == "baseline") base_out = out;
          else r.matches_baseline = (out == base_out);
          std::cerr << std::fixed << std::setprecision(2) << task << "[" << k << "] " << std::setw(11)
                    << r.config << ": " << r.tokens << " tokens in " << r.seconds << " s"
                    << (r.matches_baseline ? "" : "  OUTPUT DIFFERS FROM BASELINE") << "\n";
          runs.push_back(r);
        }
      }
    }

    // ---- summary: per task and config, totals over prompts
    struct Agg { double sec = 0, base_sec = 0, gamma_rounds = 0; int tokens = 0, rounds = 0, drafted = 0, accepted = 0, mismatches = 0; };
    std::map<std::string, std::map<std::string, Agg>> agg;
    std::map<std::pair<std::string, int>, double> base_time;
    for (const auto& r : runs)
      if (r.config == "baseline") base_time[{r.task, r.prompt}] = r.seconds;
    for (const auto& r : runs) {
      Agg& a = agg[r.task][r.config];
      a.sec += r.seconds;
      a.base_sec += base_time[{r.task, r.prompt}];
      a.tokens += r.tokens;
      a.rounds += r.rounds;
      a.drafted += r.drafted;
      a.accepted += r.accepted;
      a.mismatches += !r.matches_baseline;
      a.gamma_rounds += r.mean_gamma * r.rounds;
    }
    std::cout << "\n| Task | Config | Tokens/s | Speedup | α | Tokens per target pass | Mean γ (tree: nodes) |\n|---|---|---|---|---|---|---|\n";
    for (const auto& [task, by_cfg] : agg)
      for (const auto& c : configs) {
        auto it = by_cfg.find(c.name());
        if (it == by_cfg.end()) continue;
        const Agg& a = it->second;
        std::cout << std::fixed << std::setprecision(2) << "| " << task << " | " << c.name() << " | "
                  << a.tokens / a.sec << " | " << a.base_sec / a.sec << "× | ";
        if (c.kind == "baseline") std::cout << "– | 1.00 | – |\n";
        else
          std::cout << (a.drafted ? double(a.accepted) / a.drafted : 0) << " | "
                    << (a.rounds ? double(a.accepted + a.rounds) / a.rounds : 0) << " | "
                    << (a.rounds ? a.gamma_rounds / a.rounds : 0) << " |"
                    << (a.mismatches ? " ⚠ " + std::to_string(a.mismatches) + " differ" : "") << "\n";
      }

    if (!out_path.empty()) {
      std::ofstream f(out_path);
      f << "{\n \"device\": \"" << device << "\", \"dtype\": \"" << dtype << "\", \"max_new\": " << max_new
        << ",\n \"runs\": [\n";
      for (size_t i = 0; i < runs.size(); ++i) {
        const Run& r = runs[i];
        f << "  {\"task\": \"" << r.task << "\", \"prompt\": " << r.prompt << ", \"config\": \"" << r.config
          << "\", \"tokens\": " << r.tokens << ", \"seconds\": " << r.seconds << ", \"draft_seconds\": "
          << r.draft_seconds << ", \"mean_gamma\": " << r.mean_gamma << ", \"rounds\": " << r.rounds << ", \"drafted\": " << r.drafted
          << ", \"accepted\": " << r.accepted << ", \"matches_baseline\": "
          << (r.matches_baseline ? "true" : "false") << "}" << (i + 1 < runs.size() ? "," : "") << "\n";
      }
      f << " ]\n}\n";
      std::cerr << "wrote " << out_path << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
