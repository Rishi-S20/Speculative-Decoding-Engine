// Small helpers shared by the decoding loops (generate.cpp, speculative.cpp,
// tree_speculative.cpp). Internal: not part of the public headers.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#include <vector>

namespace specdec::detail {

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

inline bool is_eos(std::span<const int> eos_ids, int32_t token) {
  return std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end();
}

// Cuts `seq` right after the first end-of-sequence token at or after index
// `from`. Returns true if there was one.
inline bool cut_at_eos(std::vector<int32_t>& seq, size_t from, std::span<const int> eos_ids) {
  auto it = std::find_first_of(seq.begin() + static_cast<std::ptrdiff_t>(from), seq.end(),
                               eos_ids.begin(), eos_ids.end());
  if (it == seq.end()) return false;
  seq.erase(it + 1, seq.end());
  return true;
}

}  // namespace specdec::detail
