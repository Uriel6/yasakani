// SPDX-License-Identifier: Apache-2.0
#include "q4_prefill_chunk.hpp"

#include <initializer_list>

using yskn_q4::prefill_chunk_rows;
static_assert(prefill_chunk_rows(513, 512, true) == 448);
static_assert(prefill_chunk_rows(575, 512, true) == 448);
static_assert(prefill_chunk_rows(576, 512, true) == 512);
static_assert(prefill_chunk_rows(1025, 512, true) == 512);

// Stage A (YSKN_Q4_PF_STAGE_HOST): when to stage, and the staging-buffer size arithmetic.
using yskn_q4::pf_stage_chunk;
using yskn_q4::pf_lnord_matrix_bytes;
using yskn_q4::pf_stage_layer_bytes;
using yskn_q4::pf_stage_buffer_bytes;

// The decision: option on, prefill path, chunk of exactly 512 tokens, host LNORD layer, loop off.
static_assert(pf_stage_chunk(true, true, 512, true, false));                  // stage
static_assert(!pf_stage_chunk(false, true, 512, true, false));               // option off (S2 default)
static_assert(!pf_stage_chunk(true, false, 512, true, false));               // decode / verify path
static_assert(!pf_stage_chunk(true, true, 511, true, false));                // shorter chunk
static_assert(!pf_stage_chunk(true, true, 513, true, false));                // tail chunk above 512
static_assert(!pf_stage_chunk(true, true, 1, true, false));                  // decode T=1
static_assert(!pf_stage_chunk(true, true, 512, false, false));               // layer resident in VRAM
static_assert(!pf_stage_chunk(true, true, 512, true, true));                 // loop adapter on

// Size arithmetic: one host layer holds E experts x (W13 [2*I, H] + W2 [H, I]) LNORD codes,
// the same formula as the expert cache (q4_lnord_matrix_bytes). Qwen4-35B-A3B: E=256, H=2048, I=512.
static_assert(pf_lnord_matrix_bytes(1024, 2048, 8) == 1024 * 2048 * 8 / 16);
static_assert(pf_lnord_matrix_bytes(2048, 512, 6) == 2048 * 512 * 6 / 16);
static_assert(pf_stage_layer_bytes(256, 2048, 512, 8, 8) ==
              256 * (1024 * 2048 * 8 / 16 + 2048 * 512 * 8 / 16));
static_assert(pf_stage_layer_bytes(256, 2048, 512, 6, 8) ==
              256 * (1024 * 2048 * 6 / 16 + 2048 * 512 * 8 / 16));
static_assert(yskn_q4::pf_stage_w2_offset(256, 2048, 512, 8) == 256 * pf_lnord_matrix_bytes(1024, 2048, 8));

int main(int argc, char** argv) {
  // The "stage" entry sets YSKN_Q4_PF_STAGE_HOST=1; the other entries leave it unset.
  const bool stage_mode = (argc == 2 && std::strcmp(argv[1], "stage") == 0);
  if (yskn_q4::align_prefill_tail() != (argc == 2 && std::strcmp(argv[1], "aligned") == 0)) return 7;
  for (int cap = 1; cap <= 512; ++cap) {
    for (int n = 1; n <= 4096; ++n) {
      if (prefill_chunk_rows(n, cap, false) != (n < cap ? n : cap)) return 6;
      const int rows = prefill_chunk_rows(n, cap, true);
      if (rows <= 0 || rows > n || rows > cap) return 1;
      if (n <= cap && rows != n) return 2;
      if (n <= cap) continue;
      if (cap < 128 || cap % 64) {
        if (rows != cap) return 3;
      } else {
        if (rows % 64 || n - rows < 64) return 4;
        if (rows != cap && n - rows > cap) return 5;
      }
    }
  }

  // Runtime truth table over every combination of the five decision inputs.
  for (int en = 0; en < 2; ++en) {
    for (int pf = 0; pf < 2; ++pf) {
      for (const int t : {1, 32, 511, 512, 513, 1024}) {
        for (int hl = 0; hl < 2; ++hl) {
          for (int lp = 0; lp < 2; ++lp) {
            const bool expect = en && pf && !lp && hl && t == 512;
            if (pf_stage_chunk(en != 0, pf != 0, t, hl != 0, lp != 0) != expect) return 8;
          }
        }
      }
    }
  }
  // Runtime size arithmetic: the buffer is sized for the largest host layer.
  const size_t sizes[3] = {pf_stage_layer_bytes(256, 2048, 512, 4, 6),
                           pf_stage_layer_bytes(256, 2048, 512, 8, 8),
                           pf_stage_layer_bytes(256, 2048, 512, 6, 8)};
  if (pf_stage_buffer_bytes(sizes, 3) != sizes[1]) return 9;
  if (pf_stage_buffer_bytes(sizes, 1) != sizes[0]) return 10;
  // Option read once per process: only the "stage" entry sets the variable.
  if (yskn_q4::pf_stage_host_enabled() != stage_mode) return 11;
  return 0;
}
