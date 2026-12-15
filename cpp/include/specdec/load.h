// Pick a backend at run time: load_model(dir, "cpu") or load_model(dir, "cuda", "bf16").
#pragma once

#include <memory>
#include <string>

#include "specdec/model.h"

namespace specdec {

// device: "cpu" or "cuda" (or "cuda:N"). dtype (CUDA only): "f32", "bf16" or "f16".
// Throws if CUDA is asked for but the build has no CUDA support.
std::unique_ptr<Model> load_model(const std::string& dir, const std::string& device = "cpu",
                                  const std::string& dtype = "f32");

}  // namespace specdec
