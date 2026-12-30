// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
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

// Stage A (YSKN_Q4_PF_STAGE_HOST=1): copy the host-resident LNORD expert codes of each layer into one
// VRAM staging buffer for prefill chunks of exactly 512 tokens, so the routed MoE reads VRAM instead of
// pinned host RAM. Qualification only; read once per process, like YSKN_Q4_PLE_PIPELINE. HIP keeps today's path.
inline bool pf_stage_host_enabled() {
#if defined(YSKN_HIP)
  return false;
#else
  static const bool on = [] {
    const char* v = std::getenv("YSKN_Q4_PF_STAGE_HOST");
    return v && std::strcmp(v, "1") == 0;
  }();
  return on;
#endif
}

// When to stage: option on, prefill path, chunk of exactly 512 tokens (kTmax), the layer's experts in
// host RAM, and the loop adapter off. Decode, verify blocks, shorter chunks, loop_.on and HIP keep today's path.
constexpr bool pf_stage_chunk(bool enabled, bool is_prefill, int T, bool host_lnord_layer, bool loop_on) {
  return enabled && is_prefill && !loop_on && host_lnord_layer && T == 512;
}

// Byte size of one LNORD matrix [N, Kc] at trellis width K in {4, 6, 8}; mirrors q4_lnord_matrix_bytes
// in q4_moe_lnord.cuh, kept here so a host test can cover the staging arithmetic without CUDA headers.
constexpr size_t pf_lnord_matrix_bytes(int N, int Kc, int K) {
  return static_cast<size_t>(N) * static_cast<size_t>(Kc) * static_cast<size_t>(K) / 16u;
}

// Bytes of one host layer's codes: E experts x (W13 [2*I, H] + W2 [H, I]).
constexpr size_t pf_stage_layer_bytes(int E, int H, int I, int k_w13, int k_w2) {
  return static_cast<size_t>(E) * (pf_lnord_matrix_bytes(2 * I, H, k_w13) + pf_lnord_matrix_bytes(H, I, k_w2));
}

// Offset of W2 inside the staging buffer: right after this layer's W13 codes.
constexpr size_t pf_stage_w2_offset(int E, int H, int I, int k_w13) {
  return static_cast<size_t>(E) * pf_lnord_matrix_bytes(2 * I, H, k_w13);
}

// The staging buffer is its own allocation in this stage, sized for the largest host layer.
constexpr size_t pf_stage_buffer_bytes(const size_t* layer_bytes, int n_layers) {
  size_t m = 0;
  for (int i = 0; i < n_layers; ++i) {
    if (layer_bytes[i] > m) m = layer_bytes[i];
  }
  return m;
}
}  // namespace yskn_q4
