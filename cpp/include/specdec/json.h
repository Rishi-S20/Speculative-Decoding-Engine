// A small JSON parser: enough for safetensors headers, Hugging Face
// config.json files and the Python reference data. Not a general-purpose
// library (no streaming, no unicode escapes beyond \uXXXX -> UTF-8).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace specdec::json {

class Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value, std::less<>>;

class Value {
 public:
  Value() : v_(nullptr) {}
  Value(std::nullptr_t) : v_(nullptr) {}
  Value(bool b) : v_(b) {}
  // Without this, a string literal would pick the bool constructor.
  Value(const char* s) : v_(std::string(s)) {}
  Value(double d) : v_(d) {}
  Value(std::string s) : v_(std::move(s)) {}
  Value(Array a) : v_(std::make_shared<Array>(std::move(a))) {}
  Value(Object o) : v_(std::make_shared<Object>(std::move(o))) {}

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(v_); }
  bool is_bool() const { return std::holds_alternative<bool>(v_); }
  bool is_number() const { return std::holds_alternative<double>(v_); }
  bool is_string() const { return std::holds_alternative<std::string>(v_); }
  bool is_array() const { return std::holds_alternative<std::shared_ptr<Array>>(v_); }
  bool is_object() const { return std::holds_alternative<std::shared_ptr<Object>>(v_); }

  // Accessors throw std::runtime_error on a type mismatch.
  bool as_bool() const;
  double as_number() const;
  int64_t as_int() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  // Object lookup. `at` throws if the key is missing; `find` returns nullptr.
  const Value& at(std::string_view key) const;
  const Value* find(std::string_view key) const;
  // Array index.
  const Value& operator[](size_t i) const { return as_array().at(i); }
  size_t size() const;

  // Convenience: object value with a default when missing or null.
  double number_or(std::string_view key, double fallback) const;
  int64_t int_or(std::string_view key, int64_t fallback) const;
  bool bool_or(std::string_view key, bool fallback) const;

  // Array of numbers -> std::vector.
  std::vector<int64_t> as_int_vector() const;
  std::vector<double> as_number_vector() const;

 private:
  std::variant<std::nullptr_t, bool, double, std::string, std::shared_ptr<Array>,
               std::shared_ptr<Object>>
      v_;
};

// Parse a complete JSON document. Throws std::runtime_error with the byte
// offset on malformed input.
Value parse(std::string_view text);

// Read and parse a file.
Value parse_file(const std::string& path);

}  // namespace specdec::json
