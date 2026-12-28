// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace yskn_q4 {
// Host-resident segments must partition [0, rows), in order. Offsets index u.
struct LoraSegment { int row_begin, row_end, u_offset; };
// Callers with no adapter must not call launch_q4_lora: it rejects null pointers.
// A zero scale returns without launching.
// A [R_total,d_in], B [rows,r], x [T,x_stride], y [T,y_stride], u [T,R_total].
// All buffers are device-resident and must not overlap. Segment metadata is copied
// by value into launches; it need only remain valid for the duration of this call.
cudaError_t launch_q4_lora(const __half* a, const __half* b, const float* x, float* y, float* u,
                           int T, int d_in, int rows, int r, int R_total,
                           int x_stride, int y_stride, const LoraSegment* segments,
                           int n_segments, float scale, cudaStream_t stream);
}
