// SPDX-License-Identifier: Apache-2.0
#include "q4_prefill_chunk.hpp"

#include <initializer_list>
#include <stdexcept>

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

// Stage B (YSKN_Q4_PF_BLOCK): the pure sub-chunk planner. k = min(block/512, (tokens left - 1)/512):
// the last chunk of a prefill is never in a block. A block forms when k >= 2, and with k < 2 today's
// path runs unchanged (S9).
using yskn_q4::pf_block_subchunks;

static_assert(pf_block_subchunks(512, 1024, false, false, false, false, false, 10, true, false, false) == 0);   // 1 chunk left: k < 2
static_assert(pf_block_subchunks(1024, 1024, false, false, false, false, false, 10, true, false, false) == 0);  // the last chunk is never in a block: (1024-1)/512 = 1
static_assert(pf_block_subchunks(1025, 1024, false, false, false, false, false, 10, true, false, false) == 2);  // 2 full chunks + a 1-token tail on today's path
static_assert(pf_block_subchunks(1100, 1024, false, false, false, false, false, 10, true, false, false) == 2);  // block of 1024, a 76-token tail
static_assert(pf_block_subchunks(4096, 4096, false, false, false, false, false, 10, true, false, false) == 7);  // (4096-1)/512 = 7 sub-chunks, the last 512 stay out
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 10, true, false, false) == 8);  // exactly 8 sub-chunks + a 1-token tail
static_assert(pf_block_subchunks(4700, 4096, false, false, false, false, false, 10, true, false, false) == 8);  // 8 sub-chunks, a 604-token tail
static_assert(pf_block_subchunks(1536, 1024, false, false, false, false, false, 10, true, false, false) == 2);  // block 1024, the 512-token tail stays out

// Each S10 fallback keeps today's path.
static_assert(pf_block_subchunks(4097, 4096, true, false, false, false, false, 10, true, false, false) == 0);   // loop adapter on
static_assert(pf_block_subchunks(4097, 4096, false, true, false, false, false, 10, true, false, false) == 0);   // loaded drafter
static_assert(pf_block_subchunks(4097, 4096, false, false, true, false, false, 10, true, false, false) == 0);   // active taps
static_assert(pf_block_subchunks(4097, 4096, false, false, false, true, false, 10, true, false, false) == 0);   // HIP
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, true, 10, true, false, false) == 0);   // aligned tail option
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 0, true, true, false) == 0);   // fewer than one host layer
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 10, false, true, false) == 0); // non-LNORD host layers
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 10, true, true, false) == 0);   // a PLE layer among the host layers
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 10, true, false, true) == 0);   // layer checksums or hidden rows requested
static_assert(pf_block_subchunks(4097, 4096, false, false, false, false, false, 10, true, false, false) == 8);  // qualified: 8 sub-chunks

// Invalid block sizes are off (S9: only 1024, 2048 or 4096).
static_assert(pf_block_subchunks(4097, 0, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, 1, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, 512, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, 1023, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, 1025, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, 8192, false, false, false, false, false, 10, true, false, false) == 0);
static_assert(pf_block_subchunks(4097, -1024, false, false, false, false, false, 10, true, false, false) == 0);

// Only the plain decimal sizes name a block; a sign, a space, a leading zero or anything else is off.
using yskn_q4::pf_block_parse;
static_assert(pf_block_parse("1024") == 1024);
static_assert(pf_block_parse("2048") == 2048);
static_assert(pf_block_parse("4096") == 4096);
static_assert(pf_block_parse("02048") == 0);
static_assert(pf_block_parse("+2048") == 0);
static_assert(pf_block_parse("-2048") == 0);
static_assert(pf_block_parse(" 2048") == 0);
static_assert(pf_block_parse("2048 ") == 0);
static_assert(pf_block_parse("2048.0") == 0);
static_assert(pf_block_parse("0x800") == 0);
static_assert(pf_block_parse("20480") == 0);
static_assert(pf_block_parse("512") == 0);
static_assert(pf_block_parse("8192") == 0);
static_assert(pf_block_parse("0") == 0);
static_assert(pf_block_parse("") == 0);
static_assert(pf_block_parse("yes") == 0);

// S10: rows of d_H_ reserved at load.  0 whenever blocks can never form, so no extra memory is reserved.
using yskn_q4::pf_block_rows;
//                          block, loop, drafter, aligned, host layers, all LNORD, PLE among them
static_assert(pf_block_rows(4096, 192000, false, false, false, 10, true, false) == 4096);
static_assert(pf_block_rows(1024, 192000, false, false, false, 1, true, false) == 1024);
static_assert(pf_block_rows(4096, 1024, false, false, false, 10, true, false) == 0);    // no block fits in the context
static_assert(pf_block_rows(4096, 1025, false, false, false, 10, true, false) == 4096);
static_assert(pf_block_rows(0, 192000, false, false, false, 10, true, false) == 0);      // option off
static_assert(pf_block_rows(4096, 192000, true, false, false, 10, true, false) == 0);    // loop adapter
static_assert(pf_block_rows(4096, 192000, false, true, false, 10, true, false) == 0);    // drafter requested at load
static_assert(pf_block_rows(4096, 192000, false, false, true, 10, true, false) == 0);    // aligned tail option
static_assert(pf_block_rows(4096, 192000, false, false, false, 0, true, false) == 0);    // no host layers
static_assert(pf_block_rows(4096, 192000, false, false, false, 10, false, false) == 0);  // non-LNORD host layers
static_assert(pf_block_rows(4096, 192000, false, false, false, 10, true, true) == 0);    // a PLE layer among the host layers

// S11: the half-done mark.  Set while a block changes state, cleared only by done(); leaving the block any
// other way drains once and keeps the mark.
static int check_half_done_mark() {
  bool half = false;
  int drains = 0;
  auto drain = [&]() noexcept { ++drains; };
  {
    yskn_q4::PfBlockMark mark(half, drain);
    if (!half) return 20;
    mark.done();
    if (half) return 21;
  }
  if (half || drains != 0) return 22;
  try {
    yskn_q4::PfBlockMark mark(half, drain);
    throw std::runtime_error("launch failed");
  } catch (const std::runtime_error& ex) {
    if (std::strcmp(ex.what(), "launch failed") != 0) return 23;  // the original error goes on
  }
  if (!half || drains != 1) return 24;
  try {
    yskn_q4::pf_require_whole_state(half);
    return 25;
  } catch (const std::runtime_error& ex) {
    if (!std::strstr(ex.what(), "reset()")) return 26;
    // Words that yskn_q4's map_exception would turn into an unrelated status code.
    for (const char* word : {"cancelled", "exceeds max_ctx", "Invalid", "not found", "out of memory", "CUDA", "HIP"})
      if (std::strstr(ex.what(), word)) return 27;
  }
  yskn_q4::pf_require_whole_state(false);
  return 0;
}

int main(int argc, char** argv) {
  // The "stage" entry sets YSKN_Q4_PF_STAGE_HOST=1; the other entries leave it unset.
  const bool stage_mode = (argc == 2 && std::strcmp(argv[1], "stage") == 0);
  if (yskn_q4::align_prefill_tail() != (argc == 2 && std::strcmp(argv[1], "aligned") == 0)) return 7;
  // The "block" entry sets YSKN_Q4_PF_BLOCK=1024; "block_bad" sets an invalid value; the others leave it unset.
  int expect_block = 0;
  if (argc == 2 && std::strcmp(argv[1], "block") == 0) {
    expect_block = 1024;
  } else if (argc == 2 && std::strcmp(argv[1], "block_bad") == 0) {
    expect_block = 0;
  }
  if (yskn_q4::pf_block_size() != expect_block) return 12;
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
  // The end of a block never passes 512 * floor((n_left - 1)/512): k is capped by that floor, so
  // k * 512 <= 512 * ((n_left - 1)/512) for every n_left and every valid block size.
  for (int n_left = 1; n_left <= 9000; ++n_left) {
    for (const int block : {1024, 2048, 4096}) {
      const int k = pf_block_subchunks(n_left, block, false, false, false, false, false, 10, true, false, false);
      if (k < 0 || k > block / 512) return 13;
      if ((k >= 2) != (n_left >= 1025)) return 15;
      if (k >= 2 && k * 512 > 512 * ((n_left - 1) / 512)) return 14;
    }
  }
  return check_half_done_mark();
}
