#include <gtest/gtest.h>

#include <cmath>
#include <string>

#include "specdec/json.h"

using specdec::json::parse;

TEST(Json, ParsesScalars) {
  EXPECT_TRUE(parse("null").is_null());
  EXPECT_TRUE(parse(" true ").as_bool());
  EXPECT_FALSE(parse("false").as_bool());
  EXPECT_DOUBLE_EQ(parse("-12.5e2").as_number(), -1250.0);
  EXPECT_EQ(parse("151936").as_int(), 151936);
  EXPECT_EQ(parse(R"("a\"b\\c\né😀")").as_string(), "a\"b\\c\n\xC3\xA9\xF0\x9F\x98\x80");
}

TEST(Json, ParsesNestedStructures) {
  auto v = parse(R"({"a": [1, 2, {"b": null}], "c": {"d": "e"}, "f": []})");
  EXPECT_EQ(v.at("a").size(), 3u);
  EXPECT_EQ(v.at("a")[1].as_int(), 2);
  EXPECT_TRUE(v.at("a")[2].at("b").is_null());
  EXPECT_EQ(v.at("c").at("d").as_string(), "e");
  EXPECT_EQ(v.at("f").size(), 0u);
  EXPECT_EQ(v.find("missing"), nullptr);
  EXPECT_EQ(v.int_or("missing", 7), 7);
  EXPECT_EQ(parse("[1,2,3]").as_int_vector(), (std::vector<int64_t>{1, 2, 3}));
}

TEST(Json, PythonNonFiniteFloats) {
  auto v = parse("[NaN, Infinity, -Infinity]");
  EXPECT_TRUE(std::isnan(v[0].as_number()));
  EXPECT_TRUE(std::isinf(v[1].as_number()));
  EXPECT_LT(v[2].as_number(), 0);
}

TEST(Json, RejectsMalformedInput) {
  for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "tru", "\"unterminated", "[1] 2", "{1: 2}"})
    EXPECT_THROW(parse(bad), std::runtime_error) << bad;
}

TEST(Json, TypeErrorsThrow) {
  auto v = parse(R"({"a": "x", "b": 1.5})");
  EXPECT_THROW(v.at("a").as_number(), std::runtime_error);
  EXPECT_THROW(v.at("b").as_int(), std::runtime_error);
  EXPECT_THROW(v.at("zzz"), std::runtime_error);
}

TEST(Json, IntegersOutsideInt64AreRejected) {
  EXPECT_THROW(parse("1e300").as_int(), std::runtime_error);
  EXPECT_THROW(parse("[1e999]")[0].as_int(), std::runtime_error);  // inf
  EXPECT_EQ(parse("-9007199254740992").as_int(), -9007199254740992LL);
}

TEST(Json, SurrogatePairs) {
  // A valid pair (U+1F600, an emoji) and a high surrogate followed by a plain "A".
  auto json_string = [](const char* body) { return "\"" + std::string(body) + "\""; };
  EXPECT_EQ(parse(json_string("\\ud83d\\ude00")).as_string(), "\xF0\x9F\x98\x80");
  EXPECT_THROW(parse(json_string("\\ud83d\\u0041")), std::runtime_error);
}
