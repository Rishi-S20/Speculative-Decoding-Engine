#include "specdec/load.h"

#include <stdexcept>

#include "specdec/cpu_model.h"
#ifdef SPECDEC_HAVE_CUDA
#include "specdec/cuda_model.h"
#endif

namespace specdec {

bool cuda_built() {
#ifdef SPECDEC_HAVE_CUDA
  return true;
#else
  return false;
#endif
}

std::unique_ptr<Model> load_model(const std::string& dir, const std::string& device,
                                  const std::string& dtype) {
  if (device == "cpu") {
    if (dtype != "f32") throw std::invalid_argument("the CPU backend only supports --dtype f32");
    return CpuModel::load(dir);
  }
  if (device.rfind("cuda", 0) == 0) {
#ifdef SPECDEC_HAVE_CUDA
    int index = device.size() > 5 ? std::stoi(device.substr(5)) : 0;
    WeightType t;
    if (dtype == "f32") t = WeightType::F32;
    else if (dtype == "bf16") t = WeightType::BF16;
    else throw std::invalid_argument("unknown dtype '" + dtype + "' (use f32 or bf16)");
    return CudaModel::load(dir, t, index);
#else
    throw std::runtime_error("this build has no CUDA support: configure with -DSPECDEC_CUDA=ON");
#endif
  }
  throw std::invalid_argument("unknown device '" + device + "' (use cpu or cuda)");
}

}  // namespace specdec
