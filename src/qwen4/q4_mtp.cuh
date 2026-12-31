// SPDX-License-Identifier: Apache-2.0
// Input projection helpers of the MTP (multi-token prediction) layer.
#pragma once
#include <cuda_runtime.h>

namespace yskn_q4 {
// out[t, i] = x[t * stride + i] * rsqrt(mean_i(x^2) + eps) * w1p[i], for i < n (n a multiple of 256).
void launch_q4_mtp_rms(const float* x, int stride, const float* w1p, int n, float eps, float* out, int T, cudaStream_t s);
// H[t, k, i] = hidden[t, k, i] + emb[t, i], for the four 2048-wide streams k.
void launch_q4_mtp_add(const float* hidden, const float* emb, float* H, int T, cudaStream_t s);
}  // namespace yskn_q4
