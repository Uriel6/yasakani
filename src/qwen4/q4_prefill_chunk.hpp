// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>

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

// The block size YSKN_Q4_PF_BLOCK names: the plain decimal 1024, 2048 or 4096 (S9), without a sign, spaces or leading
// zeros. Any other value is off (0).
constexpr int pf_block_parse(std::string_view v) {
  return v == "1024" ? 1024 : v == "2048" ? 2048 : v == "4096" ? 4096 : 0;
}

// Stage B (YSKN_Q4_PF_BLOCK=N): large prefill blocks for host-resident experts. Only N = 1024, 2048 or
// 4096 form a block of N/512 full 512-token sub-chunks; anything else is off (S9). Read once per
// process, like the stage A one. HIP keeps today's path.
inline int pf_block_size() {
#if defined(YSKN_HIP)
  return 0;
#else
  static const int size = [] {
    const char* v = std::getenv("YSKN_Q4_PF_BLOCK");
    return v ? pf_block_parse(v) : 0;
  }();
  return size;
#endif
}

// S9: how many full 512-token sub-chunks the next block takes, or 0 when today's path must run.
// k = min(block/512, (n_left - 1)/512): the last chunk of a prefill is never in a block, so the end
// of a block never passes 512 * floor((n_left - 1)/512). A block forms when k >= 2, and with k < 2
// today's path runs unchanged. Fallbacks (S10) keep today's path: the loop adapter, a loaded drafter,
// active taps, HIP, the aligned tail option, fewer than one host layer, non-LNORD host layers,
// a PLE layer among the host layers, or when layer checksums or hidden rows are requested.
// Image chunks never get here: prefill_multimodal has its own loop.
constexpr int pf_block_subchunks(int n_left, int block, bool loop_on, bool drafter_loaded, bool taps_active,
                                 bool hip, bool align_tail, int host_layers, bool host_layers_lnord,
                                 bool host_layers_have_ple, bool diag_requested) {
  if (block != 1024 && block != 2048 && block != 4096) return 0;
  if (loop_on || drafter_loaded || taps_active || hip || align_tail) return 0;
  if (host_layers < 1 || !host_layers_lnord || host_layers_have_ple) return 0;
  if (diag_requested) return 0;
  int k = (n_left - 1) / 512;
  const int sub_cap = block / 512;
  if (k > sub_cap) k = sub_cap;
  return k >= 2 ? k : 0;
}

// S10: decided at load.  The rows of d_H_ to reserve for blocks, or 0 when blocks can never form in this
// configuration; only a non-zero answer reserves extra memory.  The same fallbacks as the planner, which still
// applies them at run time (a drafter loaded later).  The option itself is 0 on HIP.
constexpr int pf_block_rows(int block, int max_ctx, bool loop_on, bool drafter_requested, bool align_tail, int host_layers,
                            bool host_layers_lnord, bool host_layers_have_ple) {
  const int longest = max_ctx < block + 1 ? max_ctx : block + 1;  // no prefill can be longer than the context
  return pf_block_subchunks(longest, block, loop_on, drafter_requested, false, false, align_tail, host_layers,
                            host_layers_lnord, host_layers_have_ple, false) > 0
             ? block
             : 0;
}

// S11: a block that fails half done leaves the layers at different positions.  The mark is set before the block
// changes any state and cleared only by done(), after the block's last sync.  Leaving the block any other way
// runs `drain` (it must not throw) and keeps the mark, so the engine refuses the state until a reset or a restore.
template <class Drain>
class PfBlockMark {
 public:
  PfBlockMark(bool& half_done, Drain drain) : half_done_(half_done), drain_(drain) { half_done_ = true; }
  ~PfBlockMark() {
    if (half_done_) drain_();
  }
  void done() { half_done_ = false; }
  PfBlockMark(const PfBlockMark&) = delete;
  PfBlockMark& operator=(const PfBlockMark&) = delete;

 private:
  bool& half_done_;
  Drain drain_;
};

// Test hook: YSKN_Q4_PF_BLOCK_FAULT=N makes the first N blocks of the process fail after some layers have run.
inline void pf_block_fault_point() {
  static int left = [] {
    const char* v = std::getenv("YSKN_Q4_PF_BLOCK_FAULT");
    return v ? std::atoi(v) : 0;
  }();
  if (left > 0) {
    --left;
    throw std::runtime_error("EngineQwen4: injected prefill block failure (YSKN_Q4_PF_BLOCK_FAULT)");
  }
}

inline void pf_require_whole_state(bool half_done) {
  if (half_done)
    throw std::runtime_error(
        "EngineQwen4: a large prefill block failed half done, so the conversation state is unusable; "
        "call reset() or restore a full saved state");
}
}  // namespace yskn_q4
