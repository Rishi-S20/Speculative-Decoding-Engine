// Small helpers shared by the specdec_* command-line tools.
#pragma once

#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace specdec::cli {

// Splits on `sep`, dropping empty items: "a,,b" -> {"a", "b"}.
inline std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep))
    if (!item.empty()) out.push_back(item);
  return out;
}

// "1,2,3" -> {1, 2, 3}
inline std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> ids;
  for (const auto& item : split(s, ',')) ids.push_back(static_cast<int32_t>(std::stol(item)));
  return ids;
}

inline double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace specdec::cli
