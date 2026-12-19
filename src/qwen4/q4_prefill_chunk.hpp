// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>
#include <cstring>

namespace yskn_q4 {
// Qualification only. Read once per process, like YSKN_Q4_PLE_PIPELINE.
inline bool align_prefill_tail() {
#if defined(YSKN_HIP)
  return false;
#else
  static const bool on = [] {
    const char* v = std::getenv("YSKN_Q4_GDN_ALIGN_TAIL");
    return v && std::strcmp(v, "1") == 0;
  }();
  return on;
#endif
}

// Move one complete GDN block to a short tail so it can use chunked GDN.
constexpr int prefill_chunk_rows(int remaining, int cap, bool align_tail) {
  if (remaining <= cap) return remaining;
  if (align_tail && cap >= 128 && cap % 64 == 0 && remaining - cap < 64) return cap - 64;
  return cap;
}
}  // namespace yskn_q4
