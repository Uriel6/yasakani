// Two-row dense (Q8, BF16) and LM head kernels against two one-row calls (reference) and the eight-row kernels, with GPU times.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

#include "q4_dense_turbo.cuh"
#include "q4_kernels.cuh"

using namespace yskn_q4;

static void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> static T* upload(const std::vector<T>& v) {
  T* p = nullptr;
  ck(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
  ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  return p;
}
static double time_us(const std::function<void()>& f) {
  cudaEvent_t a, b;
  ck(cudaEventCreate(&a), "event"); ck(cudaEventCreate(&b), "event");
  for (int i = 0; i < 20; ++i) f();
  ck(cudaEventRecord(a), "record");
  for (int i = 0; i < 200; ++i) f();
  ck(cudaEventRecord(b), "record");
  ck(cudaEventSynchronize(b), "sync");
  float ms = 0;
  ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
  cudaEventDestroy(a); cudaEventDestroy(b);
  return ms * 1000.0 / 200;
}

static bool run(int N, int K) {
  std::mt19937 rng(N + K);
  const int blks = K / 32;
  std::vector<int8_t> wq(size_t(N) * K);
  for (auto& v : wq) v = int8_t(int(rng() % 255) - 127);
  std::vector<__half> ws(size_t(N) * blks);
  for (auto& v : ws) v = __float2half(0.001f + float(rng() % 1000) * 1e-5f);
  std::vector<int32_t> qx(size_t(2) * K / 4);
  for (auto& v : qx) {
    uint32_t u = 0;
    for (int i = 0; i < 4; ++i) u |= uint32_t(uint8_t(int8_t(int(rng() % 255) - 127))) << (8 * i);
    v = int32_t(u);
  }
  std::vector<float> xsc(size_t(2) * blks);
  for (auto& v : xsc) v = 0.01f + float(rng() % 1000) * 1e-4f;
  Q4Q8WeightView view;
  view.wq = upload(wq); view.ws = upload(ws); view.N = N; view.K = K;
  Q4Weight w;
  w.dtype = 2; w.rows = N; w.cols = K; w.data = view.wq; w.scale = view.ws;
  int32_t* dq = upload(qx);
  float* ds = upload(xsc);
  // One guard row after the output: the kernel must not write past 2 * N.
  const std::vector<float> init(size_t(3) * N, -12345.0f);
  float *ref = upload(init), *m2 = upload(init), *m8 = upload(init);
  auto one = [&](int t) { ck(q4_dense_gemv_q8(view, dq + size_t(t) * K / 4, ds + size_t(t) * blks, ref + size_t(t) * N, 1, false, nullptr), "m1"); };
  auto two = [&] { ck(q4_dense_gemv_q8_m2(view, dq, ds, m2, nullptr), "m2"); };
  auto eight = [&] { launch_q4_linear_tc_m8(w, nullptr, nullptr, dq, ds, m8, 2, nullptr, false); };
  one(0); one(1); two(); eight();
  ck(cudaGetLastError(), "launch"); ck(cudaDeviceSynchronize(), "sync");
  std::vector<float> a(init.size()), b(init.size()), c(init.size());
  ck(cudaMemcpy(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost), "read");
  ck(cudaMemcpy(b.data(), m2, b.size() * 4, cudaMemcpyDeviceToHost), "read");
  ck(cudaMemcpy(c.data(), m8, c.size() * 4, cudaMemcpyDeviceToHost), "read");
  double scale = 0, em2 = 0, em8 = 0;
  size_t same = 0;
  for (size_t i = 0; i < size_t(2) * N; ++i) {
    scale = std::max(scale, double(std::fabs(a[i])));
    em2 = std::max(em2, double(std::fabs(a[i] - b[i])));
    em8 = std::max(em8, double(std::fabs(a[i] - c[i])));
    same += a[i] == b[i];
  }
  bool ok = std::isfinite(scale) && scale > 0 && em2 / scale < 1e-6;
  for (size_t i = size_t(2) * N; i < b.size(); ++i) ok = ok && b[i] == -12345.0f;
  const double t1 = time_us([&] { one(0); }), t2 = time_us(two), t8 = time_us(eight);
  std::printf("%s %5dx%4d equal to 1-row %.2f%%, rel err new %.1e old %.1e | us: 1 row %.1f, 2 rows new %.1f (%.2fx), 2 rows old %.1f (%.2fx)\n",
              ok ? "ok  " : "FAIL", N, K, 100.0 * same / (2.0 * N), em2 / scale, em8 / scale, t1, t2, t2 / t1, t8, t8 / t1);
  cudaFree(const_cast<int8_t*>(view.wq)); cudaFree(const_cast<__half*>(view.ws));
  cudaFree(dq); cudaFree(ds); cudaFree(ref); cudaFree(m2); cudaFree(m8);
  return ok;
}

static void report(bool ok, int N, int K, const char* what, double same, double en, double eo, double t1, double t2, double t8) {
  std::printf("%s %5dx%4d %s equal to 1-row %.2f%%, rel err new %.1e old %.1e | us: 1 row %.1f, 2 rows new %.1f (%.2fx), 2 rows old %.1f (%.2fx)\n",
              ok ? "ok  " : "FAIL", N, K, what, same, en, eo, t1, t2, t2 / t1, t8, t8 / t1);
}

static std::vector<float> random_floats(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<float> v(n);
  for (auto& f : v) f = float(int(rng() % 20001) - 10000) * 1e-4f;
  return v;
}

static bool run_bf16(int N, int K) {
  std::vector<uint16_t> wv(size_t(N) * K);
  const std::vector<float> wf = random_floats(wv.size(), N);
  for (size_t i = 0; i < wv.size(); ++i) { uint32_t u; std::memcpy(&u, &wf[i], 4); wv[i] = uint16_t(u >> 16); }
  uint16_t* dw = upload(wv);
  float* x = upload(random_floats(size_t(2) * K, K));
  Q4Weight w;
  w.dtype = 1; w.rows = N; w.cols = K; w.data = dw;
  const std::vector<float> init(size_t(3) * N, -12345.0f);
  float *ref = upload(init), *m2 = upload(init), *m8 = upload(init);
  auto one = [&](int t) { launch_q4_linear(w, x + size_t(t) * K, nullptr, ref + size_t(t) * N, 1, nullptr, false); };
  auto two = [&] { ck(q4_dense_gemv_bf16_m2(dw, x, m2, N, K, nullptr), "bf16 m2"); };
  auto eight = [&] { launch_q4_linear_tc_m8(w, x, nullptr, nullptr, nullptr, m8, 2, nullptr, false); };
  one(0); one(1); two(); eight();
  ck(cudaGetLastError(), "launch"); ck(cudaDeviceSynchronize(), "sync");
  std::vector<float> a(init.size()), b(init.size()), c(init.size());
  ck(cudaMemcpy(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost), "read");
  ck(cudaMemcpy(b.data(), m2, b.size() * 4, cudaMemcpyDeviceToHost), "read");
  ck(cudaMemcpy(c.data(), m8, c.size() * 4, cudaMemcpyDeviceToHost), "read");
  double scale = 0, em2 = 0, em8 = 0;
  size_t same = 0;
  for (size_t i = 0; i < size_t(2) * N; ++i) {
    scale = std::max(scale, double(std::fabs(a[i])));
    em2 = std::max(em2, double(std::fabs(a[i] - b[i])));
    em8 = std::max(em8, double(std::fabs(a[i] - c[i])));
    same += a[i] == b[i];
  }
  bool ok = std::isfinite(scale) && scale > 0 && em2 / scale < 1e-6;
  for (size_t i = size_t(2) * N; i < b.size(); ++i) ok = ok && b[i] == -12345.0f;
  const double t1 = time_us([&] { one(0); }), t2 = time_us(two), t8 = time_us(eight);
  report(ok, N, K, "bf16", 100.0 * same / (2.0 * N), em2 / scale, em8 / scale, t1, t2, t8);
  cudaFree(dw); cudaFree(x); cudaFree(ref); cudaFree(m2); cudaFree(m8);
  return ok;
}

// Tokens and the best value of every block must equal the one-row head bit for bit: both quantize and add in the same order.
static bool run_head(int V) {
  const int K = 2048;
  std::vector<int32_t> wq(size_t(V) * K / 4);
  std::mt19937 rng(V);
  for (auto& v : wq) v = int32_t(uint32_t(rng()) & 0x7f7f7f7fu) ^ int32_t(uint32_t(rng()) & 0x80808080u);
  for (auto& v : wq) { auto* b = reinterpret_cast<int8_t*>(&v); for (int i = 0; i < 4; ++i) if (b[i] == -128) b[i] = -127; }
  std::vector<__half> ws(size_t(V) * K / 32);
  for (auto& v : ws) v = __float2half(0.001f + float(rng() % 1000) * 1e-5f);
  Q4Q8WeightView view;
  view.wq = reinterpret_cast<const int8_t*>(upload(wq)); view.ws = upload(ws); view.N = V; view.K = K;
  Q4Weight w;
  w.dtype = 2; w.rows = V; w.cols = K; w.data = view.wq; w.scale = view.ws;
  const std::vector<float> zf(2 * 1024, 0.0f);
  const std::vector<int32_t> zi(2 * 1024, 0), zt(8, -7);
  Q4DenseTurboWorkspace one_ws[2];
  for (auto& s : one_ws) { s.d_lm_val = upload(zf); s.d_lm_idx = upload(zi); }
  float *val = upload(zf), *xsc = upload(std::vector<float>(size_t(2) * K / 32, 0.0f));
  int32_t *idx = upload(zi), *qx = upload(std::vector<int32_t>(size_t(2) * K / 4, 0));
  int32_t *t_ref = upload(zt), *t_new = upload(zt), *t_old = upload(zt);
  float *val8 = upload(std::vector<float>(8 * 1024, 0.0f));
  int32_t* idx8 = upload(std::vector<int32_t>(8 * 1024, 0));
  bool ok = true;
  int old_same = 0;
  float* x = nullptr;
  const int trials = 8;
  auto one = [&](int t) { ck(q4_lm_head_argmax_q8(one_ws[t], view, x + size_t(t) * K, t_ref + t, nullptr, nullptr, false, nullptr), "head m1"); };
  auto two = [&] { ck(q4_lm_head_argmax_q8_m2(view, x, val, idx, t_new, nullptr), "head m2"); };
  auto eight = [&] {
    ck(q4_dense_quant_q8(x, qx, xsc, 2, K, false, nullptr), "quant");
    launch_q4_lm_head_tc_m8_argmax(w, x, nullptr, qx, xsc, nullptr, val8, idx8, t_old, 2, nullptr);
  };
  for (int trial = 0; trial < trials; ++trial) {
    if (x) cudaFree(x);
    x = upload(random_floats(size_t(2) * K, 100 + trial));
    one(0); one(1); two(); eight();
    ck(cudaGetLastError(), "launch"); ck(cudaDeviceSynchronize(), "sync");
    int32_t a[8], b[8], c[8];
    ck(cudaMemcpy(a, t_ref, sizeof a, cudaMemcpyDeviceToHost), "read");
    ck(cudaMemcpy(b, t_new, sizeof b, cudaMemcpyDeviceToHost), "read");
    ck(cudaMemcpy(c, t_old, sizeof c, cudaMemcpyDeviceToHost), "read");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    const int ctas = std::min(1024, prop.multiProcessorCount * 6);
    std::vector<float> va(ctas), vb(size_t(2) * ctas);
    ck(cudaMemcpy(vb.data(), val, vb.size() * 4, cudaMemcpyDeviceToHost), "read");
    for (int t = 0; t < 2; ++t) {
      ck(cudaMemcpy(va.data(), one_ws[t].d_lm_val, va.size() * 4, cudaMemcpyDeviceToHost), "read");
      ok = ok && a[t] >= 0 && a[t] < V && a[t] == b[t] && std::equal(va.begin(), va.end(), vb.begin() + size_t(t) * ctas);
      old_same += a[t] == c[t];
    }
    ok = ok && a[0] != a[1] && b[2] == -7;
  }
  const double t1 = time_us([&] { one(0); }), t2 = time_us(two), t8 = time_us(eight);
  report(ok, V, K, "head", ok ? 100.0 : 0.0, 0.0, 1.0 - old_same / (2.0 * trials), t1, t2, t8);
  return ok;  // the process ends next: buffers are left to the driver
}

int main() {
  bool ok = true;
  // gdn.qkvz, full-attention sizes, an output projection, and an N that does not fill the last block.
  const std::pair<int, int> shapes[] = {{12288, 2048}, {9216, 2048}, {512, 2048}, {2048, 4096}, {1027, 1024}};
  for (const auto& s : shapes) ok = run(s.first, s.second) && ok;
  ok = run_bf16(640, 2048) && ok;   // qsa.idx_qk
  ok = run_bf16(642, 1024) && ok;   // an N that does not fill the last block
  ok = run_head(248320) && ok;
  ok = run_head(1501) && ok;
  Q4Q8WeightView bad;
  bad.N = 16; bad.K = 512;
  ok = q4_dense_gemv_q8_m2(bad, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue && ok;
  ok = q4_lm_head_argmax_q8_m2(bad, nullptr, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue && ok;
  ok = q4_dense_gemv_bf16_m2(nullptr, nullptr, nullptr, 640, 100, nullptr) == cudaErrorInvalidValue && ok;
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
