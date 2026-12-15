// Where the tests find the real Qwen2.5 checkpoints and the Python reference
// data. Tests that need them skip themselves when the files are missing.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace specdec::testing {

// python/reference_data, written by python/scripts/save_reference.py.
inline const std::string kReferenceDir = SPECDEC_REFERENCE_DIR;

// $SPECDEC_MODELS_DIR, else ~/models (where cpp/scripts/download_models.sh
// puts the checkpoints).
inline std::string models_dir() {
  if (const char* e = std::getenv("SPECDEC_MODELS_DIR")) return e;
  if (const char* h = std::getenv("HOME")) return std::string(h) + "/models";
  return "models";
}

// The checkpoint directory for "draft" (Qwen2.5-0.5B-Instruct) or "target"
// (Qwen2.5-1.5B-Instruct).
inline std::filesystem::path model_dir(const std::string& role) {
  return std::filesystem::path(models_dir()) /
         (role == "draft" ? "Qwen2.5-0.5B-Instruct" : "Qwen2.5-1.5B-Instruct");
}

inline bool have_model(const std::string& role) {
  return std::filesystem::exists(model_dir(role) / "config.json");
}

// Token ids come out of JSON as int64.
inline std::vector<int32_t> to_i32(const std::vector<int64_t>& v) { return {v.begin(), v.end()}; }

}  // namespace specdec::testing
