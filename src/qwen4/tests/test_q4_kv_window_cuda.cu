// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA test of the YSKN_Q4_KV_HOST=window kernels: writes, wraparound, reads, reset and refill.
#define launch_q4_qsa_prep test_launch_q4_qsa_prep
#define launch_q4_qsa_pointer test_launch_q4_qsa_pointer
#define launch_q4_qsa_rotg4_snap_all test_launch_q4_qsa_rotg4_snap_all
#define launch_q4_qsa_restore_all test_launch_q4_qsa_restore_all
#define launch_q4_qsa_index_select test_launch_q4_qsa_index_select
#define launch_q4_qsa_attn test_launch_q4_qsa_attn
#define launch_q4_rotg4_window_reset test_launch_q4_rotg4_window_reset
#define launch_q4_rotg4_window_fill test_launch_q4_rotg4_window_fill
#include "../q4_qsa_rotg4.cu"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace yskn_q4;

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}

static void require(bool ok, const char* what, int pos = -1) {
  if (!ok) {
    std::fprintf(stderr, "KV window: %s (position %d)\n", what, pos);
    std::exit(1);
  }
}

template <typename T>
struct DeviceBuffer {
  explicit DeviceBuffer(size_t count) : size(count) {
    check(cudaMalloc(&data, size * sizeof(T)));
    zero();
  }
  ~DeviceBuffer() { check(cudaFree(data)); }
  void zero() { check(cudaMemset(data, 0, size * sizeof(T))); }
  void upload(const std::vector<T>& host) { check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> read() const {
    std::vector<T> host(size);
    check(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
  T* data = nullptr;
  size_t size;
};

constexpr int kCtx = 2624;
constexpr int kWin = 1024;
constexpr int kMaxRows = 2048;

struct Cache {
  DeviceBuffer<uint8_t> kp{2 * kCtx * 128}, vp{2 * kCtx * 128}, wkp{2 * kWin * 128}, wvp{2 * kWin * 128};
  DeviceBuffer<uint64_t> ks{2 * kCtx}, vs{2 * kCtx}, wks{2 * kWin}, wvs{2 * kWin};
  DeviceBuffer<uint16_t> ksink{2 * kQsaSinks * 256}, vsink{2 * kQsaSinks * 256}, kring{2 * kQsaRing * 256}, vring{2 * kQsaRing * 256};
  DeviceBuffer<int32_t> rtag{kQsaRing}, wtag{kWin};

  Q4RotG4Layer layer(int win) {
    Q4RotG4Layer r;
    r.enabled = true;
    r.kp = kp.data; r.vp = vp.data; r.ks = ks.data; r.vs = vs.data;
    r.ksink = ksink.data; r.vsink = vsink.data; r.kring = kring.data; r.vring = vring.data; r.rtag = rtag.data;
    r.max_ctx = kCtx;
    r.wkp = wkp.data; r.wvp = wvp.data; r.wks = wks.data; r.wvs = wvs.data; r.wtag = wtag.data;
    r.win = win;
    return r;
  }

  // The window holds exactly the positions [p0, p1), with the codes of the full buffers.
  void holds(int p0, int p1) {
    const auto fkp = kp.read(), fvp = vp.read(), hkp = wkp.read(), hvp = wvp.read();
    const auto fks = ks.read(), fvs = vs.read(), hks = wks.read(), hvs = wvs.read();
    const auto tag = wtag.read();
    require(std::count_if(tag.begin(), tag.end(), [](int t) { return t != 0; }) == p1 - p0, "wrong number of valid slots");
    for (int pos = p0; pos < p1; ++pos) {
      const int slot = pos % kWin;
      require(tag[slot] == pos + 1, "wrong tag", pos);
      for (int h = 0; h < 2; ++h) {
        const size_t f = size_t(h) * kCtx + pos, w = size_t(h) * kWin + slot;
        require(fks[f] != 0 && fks[f] == hks[w] && fvs[f] == hvs[w], "scales differ", pos);
        require(!std::memcmp(&fkp[f * 128], &hkp[w * 128], 128), "K codes differ", pos);
        require(!std::memcmp(&fvp[f * 128], &hvp[w * 128], 128), "V codes differ", pos);
      }
    }
  }
};

static void prefill(const Q4RotG4Layer& r, const std::vector<float>& input, const std::vector<int>& ends) {
  constexpr int groups = kCtx / 4;
  DeviceBuffer<float> qkv(size_t(kMaxRows) * 9856), norm(256), q(size_t(kMaxRows) * 4096), gate(size_t(kMaxRows) * 4096),
      iq(size_t(kMaxRows) * 512), idx_sc(groups), tail(128);
  DeviceBuffer<uint8_t> idx_keys(groups * 128);
  DeviceBuffer<int32_t> pos(1), tail_pos(1), tail_len(1);
  norm.upload(std::vector<float>(norm.size, 1.0f));
  int start = 0;
  for (const int end : ends) {
    const int rows = end - start;
    check(cudaMemcpy(qkv.data, input.data() + size_t(start) * 9856, size_t(rows) * 9856 * sizeof(float), cudaMemcpyHostToDevice));
    pos.upload({start});
    launch_q4_qsa_prep(qkv.data, norm.data, norm.data, norm.data, norm.data, pos.data, rows, kCtx, 10000.0f, 1e-6f, q.data,
                     gate.data, iq.data, nullptr, nullptr, r, idx_keys.data, idx_sc.data, tail.data, tail_pos.data,
                     tail_len.data, nullptr);
    check(cudaDeviceSynchronize());
    start = end;
  }
}

static std::vector<uint16_t> decoded(const Q4RotG4Layer& r, int n) {
  DeviceBuffer<uint16_t> k(size_t(2) * n * 256), v(size_t(2) * n * 256);
  k_qsa_rotg4_decode_all_kv<<<dim3(2, (n + 3) / 4), 128>>>(r, kCtx, n, k.data, v.data);
  check(cudaGetLastError());
  auto out = k.read();
  const auto values = v.read();
  out.insert(out.end(), values.begin(), values.end());
  return out;
}

int main() {
  q4_set_pdl_mask(0);
  std::vector<float> input(size_t(kCtx) * 9856);
  uint32_t seed = 1;
  for (auto& x : input) {
    seed = seed * 1664525u + 1013904223u;
    x = float(int(seed >> 24) - 128) / 128.0f;
  }
  // Blocks shorter than the window, equal to it, and twice as long; then single tokens across a wrap.
  for (const auto& ends : {std::vector<int>{600, 1200, 1800, 2400}, std::vector<int>{1024, 2048, 2049, 2050, 2400},
                           std::vector<int>{2048, 2400}, std::vector<int>{352, 2400}}) {
    Cache c;
    prefill(c.layer(kWin), input, ends);
    const int n = ends.back();
    c.holds(n - kWin, n);

    const auto expected = decoded(c.layer(0), n);
    require(decoded(c.layer(kWin), n) == expected, "reads through the window differ");

    // Reset, then refill as state_restore does; a range longer than the window keeps its end.
    launch_q4_rotg4_window_reset(c.layer(kWin), 0);
    check(cudaDeviceSynchronize());
    c.holds(0, 0);
    require(decoded(c.layer(kWin), n) == expected, "reads without a valid window differ");
    launch_q4_rotg4_window_fill(c.layer(kWin), 0, n, 0);
    check(cudaDeviceSynchronize());
    c.holds(n - kWin, n);
    launch_q4_rotg4_window_reset(c.layer(kWin), 0);
    launch_q4_rotg4_window_fill(c.layer(kWin), n - 301, n, 0);
    check(cudaDeviceSynchronize());
    c.holds(n - 301, n);

    // Without the full copy of its positions, the window must be what is read.
    launch_q4_rotg4_window_fill(c.layer(kWin), 0, n, 0);
    check(cudaDeviceSynchronize());
    for (int h = 0; h < 2; ++h) {
      const size_t at = size_t(h) * kCtx + n - kWin;
      check(cudaMemset(c.kp.data + at * 128, 0, size_t(kWin) * 128));
      check(cudaMemset(c.vp.data + at * 128, 0, size_t(kWin) * 128));
      check(cudaMemset(c.ks.data + at, 0, size_t(kWin) * sizeof(uint64_t)));
      check(cudaMemset(c.vs.data + at, 0, size_t(kWin) * sizeof(uint64_t)));
    }
    require(decoded(c.layer(kWin), n) == expected, "a position of the window was read from the full buffers");
    require(decoded(c.layer(0), n) != expected, "the check above proves nothing");
  }
  std::puts("Qwen4 KV host window: writes, wraparound, reads, reset and refill match the full buffers");
}
