#include <gtest/gtest.h>

#include <cmath>

#include <cstring>
#include <filesystem>
#include <fstream>

#include "specdec/safetensors.h"

using namespace specdec;
namespace fs = std::filesystem;

namespace {

// Write a safetensors file by hand, so the reader is tested against the
// format itself and not against our own writer.
std::string write_file(const std::string& name, const std::string& header, const std::string& data) {
  fs::path p = fs::temp_directory_path() / name;
  std::ofstream f(p, std::ios::binary);
  uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << header << data;
  return p.string();
}

template <typename T>
std::string bytes(std::initializer_list<T> vals) {
  std::string s;
  for (T v : vals) s.append(reinterpret_cast<const char*>(&v), sizeof(T));
  return s;
}

}  // namespace

TEST(SafeTensors, HalfPrecisionConversions) {
  EXPECT_EQ(bf16_to_float(0x3F80), 1.0f);
  EXPECT_EQ(bf16_to_float(0xC040), -3.0f);
  EXPECT_EQ(f16_to_float(0x3C00), 1.0f);
  EXPECT_EQ(f16_to_float(0xC000), -2.0f);
  EXPECT_EQ(f16_to_float(0x7BFF), 65504.0f);
  EXPECT_EQ(f16_to_float(0x0001), std::ldexp(1.0f, -24));  // smallest subnormal
  EXPECT_TRUE(std::isinf(f16_to_float(0x7C00)));
}

TEST(SafeTensors, ReadsHandWrittenFile) {
  std::string f32 = bytes<float>({1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
  std::string bf16 = bytes<uint16_t>({0x3F80, 0x4000});      // 1, 2
  std::string f16 = bytes<uint16_t>({0x3C00, 0xC000});       // 1, -2
  std::string i64 = bytes<int64_t>({-7, 151936});
  std::string data = f32 + bf16 + f16 + i64;
  std::string header =
      R"({"__metadata__":{"format":"pt"},)"
      R"("a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
      R"("b":{"dtype":"BF16","shape":[2],"data_offsets":[24,28]},)"
      R"("c":{"dtype":"F16","shape":[2],"data_offsets":[28,32]},)"
      R"("d":{"dtype":"I64","shape":[2],"data_offsets":[32,48]}})";
  SafeTensors st(write_file("specdec_test.safetensors", header, data));

  EXPECT_EQ(st.metadata().at("format"), "pt");
  EXPECT_EQ(st.names().size(), 4u);
  EXPECT_EQ(st.info("a").shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(st.to_float("a"), (std::vector<float>{1, 2, 3, 4, 5, 6}));
  EXPECT_EQ(st.to_float("b"), (std::vector<float>{1, 2}));
  EXPECT_EQ(st.to_float("c"), (std::vector<float>{1, -2}));
  EXPECT_EQ(st.to_int("d"), (std::vector<int64_t>{-7, 151936}));
  EXPECT_THROW(st.to_float("a", {3, 2}), std::runtime_error);  // wrong shape
  EXPECT_THROW(st.to_float("d"), std::runtime_error);          // not a float
  EXPECT_THROW(st.info("nope"), std::runtime_error);
}

TEST(SafeTensors, RejectsCorruptOffsets) {
  std::string header = R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
  EXPECT_THROW(SafeTensors(write_file("specdec_bad.safetensors", header, "short")), std::runtime_error);
}

TEST(SafeTensors, ReadsPythonReferenceData) {
  std::string path = std::string(SPECDEC_REFERENCE_DIR) + "/logits_target.safetensors";
  if (!fs::exists(path)) GTEST_SKIP() << "no reference data at " << path;
  SafeTensors st(path);
  EXPECT_EQ(st.to_int("input_ids"), (std::vector<int64_t>{785, 6722, 315, 9625, 374}));
  EXPECT_EQ(st.info("logits").shape, (std::vector<int64_t>{5, 151936}));
}
