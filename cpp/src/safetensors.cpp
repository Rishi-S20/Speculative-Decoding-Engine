#include "specdec/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "specdec/json.h"

namespace specdec {

namespace {

DType parse_dtype(const std::string& s) {
  static const std::map<std::string, DType> table = {
      {"F32", DType::F32}, {"F16", DType::F16}, {"BF16", DType::BF16}, {"F64", DType::F64},
      {"I64", DType::I64}, {"I32", DType::I32}, {"I16", DType::I16},   {"I8", DType::I8},
      {"U8", DType::U8},   {"BOOL", DType::BOOL}};
  auto it = table.find(s);
  if (it == table.end()) throw std::runtime_error("safetensors: unsupported dtype " + s);
  return it->second;
}

template <typename T>
T load(const std::byte* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));  // unaligned-safe
  return v;
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

}  // namespace

size_t dtype_size(DType d) {
  switch (d) {
    case DType::F64: case DType::I64: return 8;
    case DType::F32: case DType::I32: return 4;
    case DType::F16: case DType::BF16: case DType::I16: return 2;
    case DType::I8: case DType::U8: case DType::BOOL: return 1;
  }
  return 0;
}

const char* dtype_name(DType d) {
  switch (d) {
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::BF16: return "BF16";
    case DType::F64: return "F64";
    case DType::I64: return "I64";
    case DType::I32: return "I32";
    case DType::I16: return "I16";
    case DType::I8: return "I8";
    case DType::U8: return "U8";
    case DType::BOOL: return "BOOL";
  }
  return "?";
}

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

float bf16_to_float(uint16_t h) {
  // bfloat16 is the top 16 bits of a float32.
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float f16_to_float(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;  // +-0
    } else {  // subnormal: normalise
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);  // inf / nan
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("safetensors: cannot open " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error("safetensors: cannot stat " + path);
  }
  map_size_ = static_cast<size_t>(st.st_size);
  if (map_size_ < 8) {
    ::close(fd);
    throw std::runtime_error("safetensors: file too small: " + path);
  }
  map_ = ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);  // the mapping stays valid after close
  if (map_ == MAP_FAILED) {
    map_ = nullptr;
    throw std::runtime_error("safetensors: mmap failed for " + path);
  }

  try {
    const auto* base = static_cast<const std::byte*>(map_);
    uint64_t header_len = load<uint64_t>(base);  // little-endian on every target we care about
    if (header_len > map_size_ - 8) throw std::runtime_error("header length past end of file");
    std::string_view header(reinterpret_cast<const char*>(base + 8), header_len);
    const std::byte* data = base + 8 + header_len;
    size_t data_size = map_size_ - 8 - header_len;

    json::Value root = json::parse(header);
    for (const auto& [name, v] : root.as_object()) {
      if (name == "__metadata__") {
        for (const auto& [k, mv] : v.as_object())
          if (mv.is_string()) metadata_[k] = mv.as_string();
        continue;
      }
      TensorInfo t;
      t.dtype = parse_dtype(v.at("dtype").as_string());
      t.shape = v.at("shape").as_int_vector();
      auto off = v.at("data_offsets").as_int_vector();
      if (off.size() != 2 || off[0] < 0 || off[1] < off[0] ||
          static_cast<size_t>(off[1]) > data_size)
        throw std::runtime_error("bad data_offsets for " + name);
      t.nbytes = static_cast<size_t>(off[1] - off[0]);
      if (t.nbytes != static_cast<size_t>(t.numel()) * dtype_size(t.dtype))
        throw std::runtime_error("size mismatch for " + name);
      t.data = data + off[0];
      tensors_.emplace(name, std::move(t));
    }
  } catch (const std::exception& e) {
    unmap();
    throw std::runtime_error("safetensors: " + path + ": " + e.what());
  }
}

SafeTensors::~SafeTensors() { unmap(); }

void SafeTensors::unmap() {
  if (map_) ::munmap(map_, map_size_);
  map_ = nullptr;
  map_size_ = 0;
}

SafeTensors::SafeTensors(SafeTensors&& o) noexcept
    : path_(std::move(o.path_)),
      map_(o.map_),
      map_size_(o.map_size_),
      tensors_(std::move(o.tensors_)),
      metadata_(std::move(o.metadata_)) {
  o.map_ = nullptr;
  o.map_size_ = 0;
}

SafeTensors& SafeTensors::operator=(SafeTensors&& o) noexcept {
  if (this != &o) {
    unmap();
    path_ = std::move(o.path_);
    map_ = o.map_;
    map_size_ = o.map_size_;
    tensors_ = std::move(o.tensors_);
    metadata_ = std::move(o.metadata_);
    o.map_ = nullptr;
    o.map_size_ = 0;
  }
  return *this;
}

const TensorInfo& SafeTensors::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end())
    throw std::runtime_error("safetensors: no tensor '" + name + "' in " + path_);
  return it->second;
}

std::vector<std::string> SafeTensors::names() const {
  std::vector<std::string> out;
  for (const auto& [k, _] : tensors_) out.push_back(k);
  return out;
}

std::vector<float> SafeTensors::to_float(const std::string& name,
                                         const std::vector<int64_t>& expected_shape) const {
  const TensorInfo& t = info(name);
  if (!expected_shape.empty() && t.shape != expected_shape)
    throw std::runtime_error("safetensors: '" + name + "' has shape " + shape_str(t.shape) +
                             ", expected " + shape_str(expected_shape));
  const size_t n = static_cast<size_t>(t.numel());
  std::vector<float> out(n);
  const std::byte* p = t.data;
  switch (t.dtype) {
    case DType::F32:
      std::memcpy(out.data(), p, n * 4);
      break;
    case DType::BF16:
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float(load<uint16_t>(p + 2 * i));
      break;
    case DType::F16:
      for (size_t i = 0; i < n; ++i) out[i] = f16_to_float(load<uint16_t>(p + 2 * i));
      break;
    case DType::F64:
      for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(load<double>(p + 8 * i));
      break;
    default:
      throw std::runtime_error(std::string("safetensors: '") + name + "' is " +
                               dtype_name(t.dtype) + ", not a float type");
  }
  return out;
}

std::vector<int64_t> SafeTensors::to_int(const std::string& name) const {
  const TensorInfo& t = info(name);
  const size_t n = static_cast<size_t>(t.numel());
  std::vector<int64_t> out(n);
  const std::byte* p = t.data;
  for (size_t i = 0; i < n; ++i) {
    switch (t.dtype) {
      case DType::I64: out[i] = load<int64_t>(p + 8 * i); break;
      case DType::I32: out[i] = load<int32_t>(p + 4 * i); break;
      case DType::I16: out[i] = load<int16_t>(p + 2 * i); break;
      case DType::I8: out[i] = load<int8_t>(p + i); break;
      case DType::U8: out[i] = load<uint8_t>(p + i); break;
      default:
        throw std::runtime_error(std::string("safetensors: '") + name + "' is " +
                                 dtype_name(t.dtype) + ", not an integer type");
    }
  }
  return out;
}

SafeTensorsDir::SafeTensorsDir(const std::string& dir) {
  namespace fs = std::filesystem;
  fs::path d(dir);
  std::vector<std::string> paths;
  if (fs::exists(d / "model.safetensors")) {
    paths.push_back((d / "model.safetensors").string());
  } else if (fs::exists(d / "model.safetensors.index.json")) {
    json::Value idx = json::parse_file((d / "model.safetensors.index.json").string());
    std::set<std::string> shard_names;
    for (const auto& [_, f] : idx.at("weight_map").as_object()) shard_names.insert(f.as_string());
    for (const auto& s : shard_names) paths.push_back((d / s).string());
  } else {
    throw std::runtime_error("safetensors: no model.safetensors or index in " + dir);
  }
  for (const auto& p : paths) {
    files_.emplace_back(p);
    for (const auto& name : files_.back().names()) where_[name] = files_.size() - 1;
  }
}

const SafeTensors& SafeTensorsDir::file_for(const std::string& name) const {
  auto it = where_.find(name);
  if (it == where_.end()) throw std::runtime_error("safetensors: no tensor '" + name + "'");
  return files_[it->second];
}

const TensorInfo& SafeTensorsDir::info(const std::string& name) const {
  return file_for(name).info(name);
}

std::vector<float> SafeTensorsDir::to_float(const std::string& name,
                                            const std::vector<int64_t>& expected_shape) const {
  return file_for(name).to_float(name, expected_shape);
}

}  // namespace specdec
