// Reader for the .safetensors format used by Hugging Face checkpoints.
//
// File layout:
//   [8 bytes]  little-endian uint64 N = size of the JSON header
//   [N bytes]  JSON: { "<name>": {"dtype": "BF16", "shape": [..],
//                                  "data_offsets": [begin, end]}, ...,
//                      "__metadata__": {...} }
//   [rest]     raw tensor bytes; offsets are relative to the start of this
//              section, tensors are stored row-major (C order)
//
// The file is memory-mapped, so opening a multi-GB checkpoint is instant and
// only the tensors you read are paged in.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace specdec {

enum class DType { F32, F16, BF16, F64, I64, I32, I16, I8, U8, BOOL };

size_t dtype_size(DType d);
const char* dtype_name(DType d);

struct TensorInfo {
  DType dtype;
  std::vector<int64_t> shape;
  const std::byte* data = nullptr;  // points into the mapped file
  size_t nbytes = 0;

  int64_t numel() const;
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;
  SafeTensors(SafeTensors&& other) noexcept;
  SafeTensors& operator=(SafeTensors&& other) noexcept;

  bool contains(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  std::vector<std::string> names() const;
  const std::map<std::string, std::string>& metadata() const { return metadata_; }
  const std::string& path() const { return path_; }

  // Copy a floating-point tensor out as float32, converting from
  // F32/F16/BF16/F64. Throws if `expected_shape` is non-empty and differs.
  std::vector<float> to_float(const std::string& name,
                              const std::vector<int64_t>& expected_shape = {}) const;
  // Copy an integer tensor out as int64 (I64/I32/I16/I8/U8).
  std::vector<int64_t> to_int(const std::string& name) const;

 private:
  void unmap();

  std::string path_;
  void* map_ = nullptr;
  size_t map_size_ = 0;
  std::map<std::string, TensorInfo> tensors_;
  std::map<std::string, std::string> metadata_;
};

// A model split across several files ("model-00001-of-00002.safetensors" +
// "model.safetensors.index.json") or stored in one "model.safetensors".
class SafeTensorsDir {
 public:
  explicit SafeTensorsDir(const std::string& dir);

  bool contains(const std::string& name) const { return where_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  std::vector<float> to_float(const std::string& name,
                              const std::vector<int64_t>& expected_shape = {}) const;

 private:
  const SafeTensors& file_for(const std::string& name) const;

  std::vector<SafeTensors> files_;
  std::map<std::string, size_t> where_;
};

// Bit-exact conversions to float32.
float bf16_to_float(uint16_t h);
float f16_to_float(uint16_t h);

}  // namespace specdec
