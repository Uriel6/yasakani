// SPDX-License-Identifier: Apache-2.0
#include "q4_mtp.cuh"

namespace yskn_q4 {
namespace {
__global__ void k_mtp_rms(const float* __restrict__ x, int stride, const float* __restrict__ w, int n, float eps,
                          float* __restrict__ out) {
  __shared__ float part[256];
  const float* row = x + size_t(blockIdx.x) * stride;
  float* dst = out + size_t(blockIdx.x) * n;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < n; i += 256) sum += row[i] * row[i];
  part[threadIdx.x] = sum;
  for (int h = 128; h > 0; h >>= 1) {
    __syncthreads();
    if (int(threadIdx.x) < h) part[threadIdx.x] += part[threadIdx.x + h];
  }
  __syncthreads();
  const float r = rsqrtf(part[0] / float(n) + eps);
  for (int i = threadIdx.x; i < n; i += 256) dst[i] = row[i] * r * w[i];
}

__global__ void k_mtp_add(const float* __restrict__ hidden, const float* __restrict__ emb, float* __restrict__ H) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const float e = emb[size_t(blockIdx.y) * 2048 + i];
  for (int k = 0; k < 4; ++k) {
    const size_t at = size_t(blockIdx.y) * 8192 + size_t(k) * 2048 + i;
    H[at] = hidden[at] + e;
  }
}
}  // namespace

void launch_q4_mtp_rms(const float* x, int stride, const float* w1p, int n, float eps, float* out, int T, cudaStream_t s) {
  k_mtp_rms<<<T, 256, 0, s>>>(x, stride, w1p, n, eps, out);
}
void launch_q4_mtp_add(const float* hidden, const float* emb, float* H, int T, cudaStream_t s) {
  k_mtp_add<<<dim3(8, T), 256, 0, s>>>(hidden, emb, H);
}
}  // namespace yskn_q4
