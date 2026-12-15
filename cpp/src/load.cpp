#include "specdec/load.h"

#include <stdexcept>

#include "specdec/cpu_model.h"
#ifdef SPECDEC_HAVE_CUDA
#include "specdec/cuda_model.h"
#endif

namespace specdec {

std::unique_ptr<Model> load_model(const std::string& dir, const std::string& device,
                                  const std::string& dtype) {
  if (device == "cpu") {
    if (dtype != "f32") throw std::invalid_argument("the CPU backend only supports --dtype f32");
    return CpuModel::load(dir);
  }
  if (device == "cuda" || device.starts_with("cuda:")) {
#ifdef SPECDEC_HAVE_CUDA
    int index = 0;
    if (device.size() > 5) {
      size_t used = 0;
      try {
        index = std::stoi(device.substr(5), &used);
      } catch (const std::exception&) {
      }
      if (used != device.size() - 5 || index < 0)
        throw std::invalid_argument("bad device '" + device + "' (use cuda or cuda:N)");
    }
    WeightType t;
    if (dtype == "f32") t = WeightType::F32;
    else if (dtype == "bf16") t = WeightType::BF16;
    else if (dtype == "f16") t = WeightType::F16;
    else throw std::invalid_argument("unknown dtype '" + dtype + "' (use f32, bf16 or f16)");
    return CudaModel::load(dir, t, index);
#else
    throw std::runtime_error("this build has no CUDA support: configure with -DSPECDEC_CUDA=ON");
#endif
  }
  throw std::invalid_argument("unknown device '" + device + "' (use cpu or cuda)");
}

}  // namespace specdec
