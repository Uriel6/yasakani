// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_lora.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace yskn_q4 {
namespace {
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlocks = 65535;

__device__ float warp_sum(float v) {
  for (int offset = 16; offset; offset /= 2) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

// One warp per dot product. Grid-stride loops handle T beyond grid size limits.
__global__ void project_a(const __half* a, const float* x, float* u,
                          int T, int d, int R, int xs) {
  const int lane = threadIdx.x % 32;
  const int64_t first = int64_t(blockIdx.x) * kWarps + threadIdx.x / 32;
  const int64_t step = int64_t(gridDim.x) * kWarps;
  for (int64_t idx = first; idx < int64_t(T) * R; idx += step) {
    int t = int(idx / R), j = int(idx % R);
    float sum = 0;
    for (int64_t k = lane; k < d; k += 32)
      sum += __half2float(a[int64_t(j) * d + k]) * x[int64_t(t) * xs + k];
    sum = warp_sum(sum);
    if (!lane) u[idx] = sum;
  }
}
__global__ void project_b(const __half* b, const float* u, float* y,
                          int T, int r, int R, int ys, LoraSegment seg, float scale) {
  const int lane = threadIdx.x % 32;
  const int64_t first = int64_t(blockIdx.x) * kWarps + threadIdx.x / 32;
  const int64_t step = int64_t(gridDim.x) * kWarps;
  const int width = seg.row_end - seg.row_begin;
  for (int64_t idx = first; idx < int64_t(T) * width; idx += step) {
    int t = int(idx / width), row = seg.row_begin + int(idx % width);
    float sum = 0;
    for (int64_t j = lane; j < r; j += 32)
      sum += __half2float(b[int64_t(row) * r + j]) * u[int64_t(t) * R + seg.u_offset + j];
    sum = warp_sum(sum);
    if (!lane) y[int64_t(t) * ys + row] += scale * sum;
  }
}
int blocks(int64_t jobs) {
  int64_t n = (jobs + kWarps - 1) / kWarps;
  return int(n < kMaxBlocks ? n : kMaxBlocks);
}
}  // namespace

cudaError_t launch_q4_lora(const __half* a, const __half* b, const float* x, float* y, float* u,
                           int T, int d_in, int rows, int r, int R_total,
                           int x_stride, int y_stride, const LoraSegment* segments,
                           int n_segments, float scale, cudaStream_t stream) {
  if (!a || !b || !x || !y || !u || !segments || T < 1 || d_in < 1 || rows < 1 || r < 1 ||
      R_total < r || x_stride < d_in || y_stride < rows || n_segments < 1 || n_segments > rows)
    return cudaErrorInvalidValue;
  int next = 0;
  for (int i = 0; i < n_segments; ++i) {
    const LoraSegment s = segments[i];
    if (s.row_begin != next || s.row_end <= s.row_begin || s.row_end > rows ||
        s.u_offset < 0 || s.u_offset > R_total - r) return cudaErrorInvalidValue;
    next = s.row_end;
  }
  if (next != rows) return cudaErrorInvalidValue;
  if (scale == 0.f) return cudaSuccess;
  project_a<<<blocks(int64_t(T) * R_total), kThreads, 0, stream>>>(a,x,u,T,d_in,R_total,x_stride);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  for (int i = 0; i < n_segments; ++i) {
    const LoraSegment s = segments[i];
    project_b<<<blocks(int64_t(T) * (s.row_end - s.row_begin)), kThreads, 0, stream>>>(b,u,y,T,r,R_total,y_stride,s,scale);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}
}  // namespace yskn_q4
