// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Host ASan/LSan lifecycle, fault-injection, and ABI v2 test for EngineQwen4 (NO libcudart).
#define YSKN_Q4_BUILD  // the C ABI is defined in this binary, not imported (Windows)
#include "mock_cuda_runtime.hpp"
#include "engine_qwen4.hpp"
#include "q4_logit_readout.hpp"
#include "qwen4_capi.cpp"  // the Qwen4 C ABI, compiled into this test binary
#include "yskn_v2_abi.h"
#include <nlohmann/json.hpp>
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// A VMM driver for the resizable expert cache: address space bookkeeping only, nothing is ever touched.
namespace fake_vmm {
constexpr size_t kGranularity = size_t(2) << 20;
inline bool enabled = false;
inline std::map<CUdeviceptr, size_t> reserved, resident;
inline CUdeviceptr next_address = CUdeviceptr(1) << 32;
inline int fail_create_after = -1;
inline bool fail_unmap = false, fail_access = false;
inline int fail_unmap_after = -1;  // this many unmaps succeed, the following ones fail
inline CUdeviceptr stuck = 0;      // the last mapping whose unmap failed
inline void (*before_unmap)() = nullptr;

inline size_t mapped_bytes() {
  size_t n = 0;
  for (const auto& r : resident) n += r.second;
  return n;
}
CUresult CUDAAPI device_get(CUdevice* d, int ordinal) { *d = ordinal; return CUDA_SUCCESS; }
CUresult CUDAAPI attribute(int* value, CUdevice_attribute, CUdevice) { *value = 1; return CUDA_SUCCESS; }
CUresult CUDAAPI granularity(size_t* g, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) {
  *g = kGranularity;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI reserve(CUdeviceptr* p, size_t n, size_t, CUdeviceptr, unsigned long long) {
  *p = next_address;
  next_address += n;
  reserved.emplace(*p, n);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI address_free(CUdeviceptr p, size_t n) {
  yskn_mock_cuda::require(reserved.count(p) && reserved.at(p) == n, "freed an unknown address range");
  reserved.erase(p);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI create(CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*, unsigned long long) {
  if (fail_create_after == 0) return CUDA_ERROR_OUT_OF_MEMORY;
  if (fail_create_after > 0) --fail_create_after;
  *h = 1;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI release(CUmemGenericAllocationHandle) { return CUDA_SUCCESS; }
CUresult CUDAAPI map(CUdeviceptr p, size_t n, size_t, CUmemGenericAllocationHandle, unsigned long long) {
  yskn_mock_cuda::require(resident.emplace(p, n).second, "overlapping mapping");
  return CUDA_SUCCESS;
}
CUresult CUDAAPI unmap(CUdeviceptr p, size_t n) {
  if (before_unmap) before_unmap();
  if (fail_unmap || fail_unmap_after == 0) {
    stuck = p;
    return CUDA_ERROR_UNKNOWN;
  }
  if (fail_unmap_after > 0) --fail_unmap_after;
  yskn_mock_cuda::require(resident.count(p) && resident.at(p) == n, "an unmap must cover exactly one mapping");
  resident.erase(p);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI access(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) {
  return fail_access ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}

inline void* entry_point(const char* name) {
  const std::pair<const char*, void*> table[] = {
      {"cuDeviceGet", reinterpret_cast<void*>(&device_get)},
      {"cuDeviceGetAttribute", reinterpret_cast<void*>(&attribute)},
      {"cuMemGetAllocationGranularity", reinterpret_cast<void*>(&granularity)},
      {"cuMemAddressReserve", reinterpret_cast<void*>(&reserve)},
      {"cuMemAddressFree", reinterpret_cast<void*>(&address_free)},
      {"cuMemCreate", reinterpret_cast<void*>(&create)},
      {"cuMemRelease", reinterpret_cast<void*>(&release)},
      {"cuMemMap", reinterpret_cast<void*>(&map)},
      {"cuMemUnmap", reinterpret_cast<void*>(&unmap)},
      {"cuMemSetAccess", reinterpret_cast<void*>(&access)}};
  for (const auto& e : table)
    if (std::strcmp(e.first, name) == 0) return e.second;
  return nullptr;
}
}  // namespace fake_vmm

// The lifecycle binary links no CUDA runtime. Its mock device has no VMM driver unless a test enables the fake one.
#if CUDART_VERSION >= 12050
extern "C" cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char* name, void** entry, unsigned int, unsigned long long, cudaDriverEntryPointQueryResult* status) {
#else
extern "C" cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char* name, void** entry, unsigned long long, cudaDriverEntryPointQueryResult* status) {
#endif
  void* found = fake_vmm::enabled ? fake_vmm::entry_point(name) : nullptr;
  if (entry) *entry = found;
  if (status && found) *status = cudaDriverEntryPointSuccess;
  return found ? cudaSuccess : cudaErrorNotSupported;
}

namespace {
using yskn_mock_cuda::Fault;
using yskn_mock_cuda::Kind;
using yskn_mock_cuda::live_count;
using yskn_mock_cuda::require;
using yskn_mock_cuda::reset;
using yskn_mock_cuda::watch_teardown;
using nlohmann::json;

// Rows the MTP layer processed (position, next token), taken from what the engine passes to the kernels.
std::map<const int32_t*, int32_t> device_ints;
struct MtpCall { int pos, rows; int32_t next; };  // next: token of the first row, -1 when it came by a copy
std::vector<MtpCall> mtp_calls;
int32_t last_embedded = -1;
bool verify_accepts = true;
// KV host window launches, recorded by the mocked launchers below.
int kv_window_resets = 0;
struct KvWindowFill { yskn_q4::Q4RotG4Layer layer; int p0, p1; };
std::vector<KvWindowFill> kv_window_fills;
// Rows of each expert cache resolve launch (a captured graph launches its stubs only while it is captured).
std::vector<int> resolve_rows;

struct Q4Writer {
  json meta;
  json tensors = json::array();
  std::vector<uint8_t> data;

  void add_tensor(const std::string& name, int dtype, const std::vector<int>& shape, size_t nbytes) {
    const uint64_t off = data.size();
    data.resize(data.size() + ((nbytes + 15u) & ~size_t(15u)), 0);
    tensors.push_back({{"name", name}, {"dtype", dtype}, {"shape", shape}, {"offset", off}, {"bytes", nbytes}});
  }

  void write(const std::string& path) {
    const std::string js = json{{"model", meta}, {"tensors", tensors}}.dump();
    const uint32_t ver = 1;
    const uint64_t jlen = js.size();
    const uint64_t data_off = 32 + jlen;
    const uint64_t data_sz = data.size();
    // Adjust tensor offsets to include header size
    json adj = json::array();
    for (auto t : tensors) {
      t["offset"] = t["offset"].get<uint64_t>() + data_off;
      adj.push_back(std::move(t));
    }
    std::string final_js = json{{"model", meta}, {"tensors", adj}}.dump();
    // Pad header json length stably in a second pass if string grew
    while (final_js.size() != jlen) {
      const uint64_t new_off = 32 + final_js.size();
      adj = json::array();
      for (auto t : tensors) {
        t["offset"] = t["offset"].get<uint64_t>() + new_off;
        adj.push_back(std::move(t));
      }
      final_js = json{{"model", meta}, {"tensors", adj}}.dump();
      if (final_js.size() + 32 == new_off) break;
    }
    const uint64_t final_jlen = final_js.size();
    const uint64_t final_off = 32 + final_jlen;
    std::ofstream out(path, std::ios::binary);
    out.write("YQK4", 4);
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&final_jlen), 8);
    out.write(reinterpret_cast<const char*>(&final_off), 8);
    out.write(reinterpret_cast<const char*>(&data_sz), 8);
    out.write(final_js.data(), static_cast<std::streamsize>(final_js.size()));
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    require(out.good(), "could not write YQK4 fixture");
  }
};

void write_ple8(const std::string& path) {
  std::array<uint8_t, 512 + 128> buf{};
  std::memcpy(buf.data(), "PLE8", 4);
  uint32_t ver = 1, dim = 128;
  uint64_t total_rows = 1;
  int32_t eos = 0;
  float ws = 1.0f;
  std::memcpy(buf.data() + 4, &ver, 4);
  std::memcpy(buf.data() + 8, &total_rows, 8);
  std::memcpy(buf.data() + 16, &dim, 4);
  std::memcpy(buf.data() + 20, &eos, 4);
  std::memcpy(buf.data() + 24, &ws, 4);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  require(out.good(), "could not write PLE8 fixture");
}

// One QSA layer with placeholder tensors: the mock kernels never read the weights.
void add_qsa_layer(Q4Writer& w) {
  for (const char* n : {"attn_hc.down", "attn_hc.inj", "attn_hc.up", "mlp_hc.down", "mlp_hc.inj", "mlp_hc.up",
                        "qsa.qkv_idx", "qsa.o", "moe.router", "sh.gu", "sh.down"}) {
    w.add_tensor(std::string("L0.") + n, yskn_q4::DT_BF16, {1, 1}, 2u);
  }
  for (const char* n : {"attn_hc.norm", "mlp_hc.norm", "qsa.q_norm", "qsa.k_norm", "qsa.iq_norm", "qsa.ik_norm",
                        "sh.gate", "moe.w13", "moe.w13_sc", "moe.w13_outer", "moe.w2", "moe.w2_sc", "moe.w2_outer"}) {
    w.add_tensor(std::string("L0.") + n, yskn_q4::DT_F32, {1}, 4u);
  }
}

// One GDN layer with LNORD routed experts, the least an expert cache needs. Nothing reads the weights.
void add_moe_layer(Q4Writer& w) {
  for (const char* name : {"attn_hc.norm", "mlp_hc.norm", "gdn.conv1d", "gdn.A_log", "gdn.dt_bias", "gdn.norm", "sh.gate"})
    w.add_tensor(std::string("L0.") + name, yskn_q4::DT_F32, {4}, 16);
  for (const char* name : {"attn_hc.down", "attn_hc.inj", "attn_hc.up", "mlp_hc.down", "mlp_hc.inj", "mlp_hc.up",
                           "gdn.qkvz", "gdn.ab", "gdn.out", "moe.router", "sh.gu", "sh.down"})
    w.add_tensor(std::string("L0.") + name, yskn_q4::DT_BF16, {1, 8}, 16);
  w.add_tensor("lnord.lut8_k4", yskn_q4::DT_U8, {4096}, 8192u);
  for (const char* name : {"moe.w13", "moe.w2"}) {
    w.add_tensor(std::string("L0.") + name + ".lno", yskn_q4::DT_LNORD_K4, {1, 16}, 16);
    w.add_tensor(std::string("L0.") + name + ".sc", yskn_q4::DT_F16, {8}, 16);
  }
}

void write_model_dir(const std::filesystem::path& dir, bool use_lnord_head, bool qsa_layer = false, bool moe_layer = false) {
  std::filesystem::create_directories(dir);
  Q4Writer w;
  w.meta = {
      {"hidden_size", 2048},
      {"num_layers", moe_layer ? 1 : 0},
      {"vocab_size", 128},
      {"hc_count", 4},
      {"hc_lowrank", 256},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000000.0},
      {"ple_layer", -1},
      {"layer_types", moe_layer ? json::array({0}) : json::array()},
  };
  if (qsa_layer) {
    w.meta["num_layers"] = 1;
    w.meta["layer_types"] = json::array({1});
    add_qsa_layer(w);
  }
  if (moe_layer) add_moe_layer(w);
  w.add_tensor("embed", yskn_q4::DT_BF16, {128, 2048}, 128u * 2048u * 2u);
  if (use_lnord_head) {
    // Exercises upload_f16_as_tau() RAII cleanup on injected alloc failure.
    w.add_tensor("lnord.lut8_k8", yskn_q4::DT_U8, {4096}, 8192u);
    w.add_tensor("lm_head.lno", yskn_q4::DT_LNORD_K8, {128, 2048}, 128u * 2048u);
    w.add_tensor("lm_head.sc", yskn_q4::DT_F16, {128}, 128u * 2u);
  } else {
    w.add_tensor("lm_head", yskn_q4::DT_BF16, {128, 2048}, 128u * 2048u * 2u);
  }
  w.add_tensor("final_hc.norm", yskn_q4::DT_F32, {4 * 2048}, 4u * 2048u * 4u);
  w.add_tensor("final_hc.down", yskn_q4::DT_BF16, {256, 4 * 2048}, 256u * 4u * 2048u * 2u);
  w.add_tensor("final_hc.up", yskn_q4::DT_BF16, {4, 256}, 4u * 256u * 2u);
  w.write((dir / "model.yq4").string());
  write_ple8((dir / "model.ple8").string());
}

bool try_open(const std::string& yq4, const std::string& ple, int ple_mode,
              std::unique_ptr<yskn_q4::EngineQwen4>& out) {
  try {
    out = std::make_unique<yskn_q4::EngineQwen4>(yq4, ple, 64, true, "", ple_mode);
    return true;
  } catch (const std::exception&) {
    out.reset();
    return false;
  }
}

void test_open_and_faults(const std::filesystem::path& dir) {
  const std::string yq4 = (dir / "model.yq4").string();
  const std::string ple = (dir / "model.ple8").string();

  for (int ple_mode : {1, 3}) {
    reset(0, true);
    std::unique_ptr<yskn_q4::EngineQwen4> eng;
    require(try_open(yq4, ple, ple_mode, eng), "valid mock Qwen4 failed to open");
    const int total_acq = yskn_mock_cuda::acquisition;
    watch_teardown();
    eng.reset();
    reset();

    for (int i = 1; i <= total_acq; ++i) {
      reset(i, true);
      (void)try_open(yq4, ple, ple_mode, eng);
      eng.reset();
      require(yskn_mock_cuda::total_live() == 0, "partial Qwen4 constructor leaked CUDA resources");
    }
    reset();
    std::printf("Qwen4 (ple_mode=%d): %d fault-injected open teardowns passed\n", ple_mode, total_acq);
  }
}

void test_graphs_and_v2_abi(const std::filesystem::path& dir) {
  const std::string yq4 = (dir / "model.yq4").string();
  const std::string ple = (dir / "model.ple8").string();

  reset();
  auto eng = std::make_unique<yskn_q4::EngineQwen4>(yq4, ple, 64, true, "", 3);
  for (auto failure : {Fault::begin, Fault::end, Fault::instantiate}) {
    yskn_mock_cuda::fault = failure;
    bool threw = false;
    try {
      (void)eng->decode_one(1, /*use_graph=*/true, /*update_draft=*/false);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw, "injected graph fault did not throw in Qwen4 decode_one");
    require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 0, "failed Qwen4 graph retained");
  }
  (void)eng->decode_one(1, /*use_graph=*/true, /*update_draft=*/false);
  require(live_count(Kind::exec) == 1 && yskn_mock_cuda::graph_launches == 1, "Qwen4 decode graph retry failed");
  watch_teardown();
  eng.reset();
  reset();

  // Exercise unified v2 C ABI via auto-registered qwen4_v2_adapter.cpp
  require(yskn_v2_abi_version() == YSKN_V2_ABI_VERSION, "v2 abi version mismatch");
  require(std::strstr(yskn_v2_build_info(), "abi=20000") != nullptr, "v2 build info missing abi=20000");

  // Non-Qwen4 path returns nullptr cleanly
  require(yskn_v2_open("nonexistent_qwen4.yskn", nullptr) == nullptr, "nonexistent model should fail v2 open");

  // Open directory path
  yskn_v2_open_params params{};
  params.struct_size = sizeof(params);
  params.max_ctx = 64;
  params.device = 0;
  yskn_v2_engine* h = yskn_v2_open(dir.string().c_str(), &params);
  require(h != nullptr, "yskn_v2_open(qwen4 dir) failed");
  yskn_v2_info info{};
  info.struct_size = sizeof(info);
  require(yskn_v2_get_info(h, &info) == YSKN_V2_OK, "yskn_v2_get_info failed");
  require(std::strcmp(info.arch, "qwen4") == 0, "arch != qwen4");
  require(info.vocab_size == 128 && info.hidden_size == 2048, "unexpected Qwen4 v2 geometry");
  require((yskn_v2_caps(h) & YSKN_CAP_VERIFY_COMMIT) != 0, "missing YSKN_CAP_VERIFY_COMMIT");
  require(yskn_v2_position(h) == 0, "initial position != 0");
  int32_t ids[2] = {1, 2};
  int32_t am[2] = {};
  require(yskn_v2_cancel(h) == YSKN_V2_OK, "yskn_v2_cancel failed");
  require(yskn_v2_verify(h, ids, nullptr, 2, 1, am, nullptr, nullptr, nullptr) == YSKN_V2_ERR_CANCELLED,
          "cancelled verify should return YSKN_V2_ERR_CANCELLED");
  require(yskn_v2_reset(h) == YSKN_V2_OK, "v2 reset after cancel failed");
  require(yskn_v2_verify(h, ids, nullptr, 2, 1, am, nullptr, nullptr, nullptr) == YSKN_V2_OK, "v2 verify failed");
  require(yskn_v2_position(h) == 0, "verify should not advance position before commit");
  require(yskn_v2_commit(h, 1) == YSKN_V2_OK, "v2 commit failed");
  require(yskn_v2_position(h) == 2, "commit(1) should advance position by 2");

  int32_t sc = 0;
  uint64_t sb = 0;
  require(yskn_v2_steer_info(h, &sc, &sb) == YSKN_V2_OK && sc == 0 && sb == 0, "steer_info mismatch");
  require(yskn_v2_reset(h) == YSKN_V2_OK && yskn_v2_position(h) == 0, "v2 reset failed");
  watch_teardown();
  yskn_v2_close(h);
  reset();

  // Direct YQK4 file path
  h = yskn_v2_open(yq4.c_str(), &params);
  require(h != nullptr, "yskn_v2_open(direct YQK4) failed");
  watch_teardown();
  yskn_v2_close(h);
  reset();
  std::puts("Qwen4: graph capture faults, 2-phase verify/commit, and v2 C ABI passed");
}

// One GDN layer with its LNORD experts in host RAM: enough for a large prefill block.
void write_host_layer_model_dir(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  Q4Writer w;
  w.meta = {
      {"hidden_size", 64},
      {"num_layers", 1},
      {"vocab_size", 128},
      {"hc_count", 4},
      {"hc_lowrank", 16},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000000.0},
      {"ple_layer", -1},
      {"layer_types", json::array({0})},
  };
  auto bf16 = [&](const std::string& name) { w.add_tensor(name, yskn_q4::DT_BF16, {4, 4}, 32); };
  auto f32 = [&](const std::string& name) { w.add_tensor(name, yskn_q4::DT_F32, {4}, 16); };
  bf16("embed");
  bf16("lm_head");
  f32("final_hc.norm");
  bf16("final_hc.down");
  bf16("final_hc.up");
  for (const char* n : {"attn_hc.down", "attn_hc.inj", "attn_hc.up", "mlp_hc.down", "mlp_hc.inj", "mlp_hc.up",
                        "gdn.qkvz", "gdn.ab", "gdn.out", "moe.router", "sh.gu", "sh.down"}) {
    bf16(std::string("L0.") + n);
  }
  for (const char* n : {"attn_hc.norm", "mlp_hc.norm", "gdn.conv1d", "gdn.A_log", "gdn.dt_bias", "gdn.norm", "sh.gate"}) {
    f32(std::string("L0.") + n);
  }
  w.add_tensor("lnord.lut8_k8", yskn_q4::DT_U8, {4096}, 8192u);
  for (const char* n : {"L0.moe.w13", "L0.moe.w2"}) {
    w.add_tensor(std::string(n) + ".lno", yskn_q4::DT_LNORD_K8, {4, 4}, 16);
    w.add_tensor(std::string(n) + ".sc", yskn_q4::DT_F16, {4}, 8);
  }
  w.write((dir / "model.yq4").string());
  write_ple8((dir / "model.ple8").string());
}

void require_unusable(int32_t rc, int32_t code, const char* err, const char* what) {
  require(rc == code && std::strstr(err, "the conversation state is unusable") && std::strstr(err, "reset()"), what);
}

// After a block fails half done, truncate reports the unusable state and does not blame new_pos.
void test_half_done_block(const std::filesystem::path& dir) {
  const std::string yq4 = (dir / "model.yq4").string();
  const std::string ple = (dir / "model.ple8").string();
  const std::vector<int32_t> ids(1025, 1);  // the shortest prompt that forms a block
  int32_t next = 0;
  reset();
  yskn_mock_cuda::set_env("YSKN_Q4_HOST_EXPERT_LAYERS", "1");

  yskn_q4_create_params q4{};
  q4.struct_size = sizeof(q4);
  q4.yq4_path = yq4.c_str();
  q4.ple_path = ple.c_str();
  q4.max_ctx = 2048;
  q4.ple_mode = 3;
  yskn_q4_engine* e = yskn_q4_create(&q4);
  require(e != nullptr, "yskn_q4_create(host layer model) failed");
  // Whole state: truncate answers as it always did.
  require(yskn_q4_prefill(e, ids.data(), 4, &next) == YSKN_Q4_OK && yskn_q4_position(e) == 4, "short prefill failed");
  for (int32_t pos : {-1, 5}) {
    require(yskn_q4_truncate(e, pos) == YSKN_Q4_ERR_INVALID_ARG &&
                std::strcmp(yskn_q4_last_error(), "Invalid new_pos for yskn_q4_truncate") == 0,
            "truncate out of range changed");
  }
  require(yskn_q4_truncate(e, 4) == YSKN_Q4_OK && yskn_q4_position(e) == 4, "truncate(position) changed");
  require(yskn_q4_truncate(e, 0) == YSKN_Q4_OK && yskn_q4_position(e) == 0, "truncate(0) changed");

  require(yskn_q4_prefill(e, ids.data(), int32_t(ids.size()), &next) != YSKN_Q4_OK &&
              std::strstr(yskn_q4_last_error(), "injected prefill block failure"),
          "the block fault was not injected");
  require(yskn_q4_position(e) == YSKN_Q4_ERR_INTERNAL, "a half-done block still reports a position");
  for (int32_t pos : {0, 1, -1}) {
    const int32_t rc = yskn_q4_truncate(e, pos);
    require_unusable(rc, YSKN_Q4_ERR_INTERNAL, yskn_q4_last_error(), "q4 truncate blamed the argument");
    require(yskn_q4_position(e) == YSKN_Q4_ERR_INTERNAL, "q4 truncate recovered a half-done state");
  }
  require(yskn_q4_reset(e) == YSKN_Q4_OK && yskn_q4_position(e) == 0, "reset did not recover");
  require(yskn_q4_truncate(e, 0) == YSKN_Q4_OK, "truncate(0) after reset failed");
  watch_teardown();
  yskn_q4_free(e);
  reset();

  yskn_v2_open_params params{};
  params.struct_size = sizeof(params);
  params.max_ctx = 2048;
  yskn_v2_engine* h = yskn_v2_open(dir.string().c_str(), &params);
  require(h != nullptr, "yskn_v2_open(host layer model) failed");
  require(yskn_v2_truncate(h, 1) == YSKN_V2_ERR_INVALID_ARG &&
              std::strstr(yskn_v2_last_error(), "truncate: new_pos out of range"),
          "v2 truncate out of range changed");
  require(yskn_v2_truncate(h, 0) == YSKN_V2_OK, "v2 truncate(0) changed");
  require(yskn_v2_prefill(h, ids.data(), int32_t(ids.size()), &next) != YSKN_V2_OK &&
              std::strstr(yskn_v2_last_error(), "injected prefill block failure"),
          "the v2 block fault was not injected");
  require(yskn_v2_position(h) == YSKN_V2_ERR_BACKEND, "a half-done block still reports a v2 position");
  for (int32_t pos : {0, 1, -1}) {
    const int32_t rc = yskn_v2_truncate(h, pos);
    require_unusable(rc, YSKN_V2_ERR_BACKEND, yskn_v2_last_error(), "v2 truncate blamed the argument");
    require(yskn_v2_position(h) == YSKN_V2_ERR_BACKEND, "v2 truncate recovered a half-done state");
  }
  require(yskn_v2_reset(h) == YSKN_V2_OK && yskn_v2_position(h) == 0, "v2 reset did not recover");
  watch_teardown();
  yskn_v2_close(h);
  reset();
  yskn_mock_cuda::set_env("YSKN_Q4_HOST_EXPERT_LAYERS", nullptr);
  std::puts("Qwen4: truncate after a half-done prefill block reports the unusable state");
}

void test_kv_host_window(const std::filesystem::path& dir) {
  constexpr int kWin = 1024, kCtx = 4096, kPrompt = 2000;
  reset();
  yskn_mock_cuda::set_env("YSKN_Q4_KV_HOST", "window:1024");
  auto eng = std::make_unique<yskn_q4::EngineQwen4>((dir / "model.yq4").string(), (dir / "model.ple8").string(), kCtx,
                                                    true, "", 3);
  yskn_mock_cuda::set_env("YSKN_Q4_KV_HOST", nullptr);
  kv_window_resets = 0;
  kv_window_fills.clear();

  (void)eng->prefill(std::vector<int32_t>(kPrompt, 1));
  require(eng->position() == kPrompt, "prefill longer than the KV window failed");
  require(kv_window_resets == 0 && kv_window_fills.empty(), "prefill refilled the KV window");
  std::vector<uint8_t> state(eng->state_bytes());
  (void)eng->state_save(state.data(), state.size());

  eng->reset();
  require(eng->position() == 0, "reset did not rewind");
  require(kv_window_resets == 1 && kv_window_fills.size() == 1, "reset did not empty the KV window");
  require(kv_window_fills[0].p0 == 0 && kv_window_fills[0].p1 == 0, "reset copied positions into the KV window");

  const yskn_q4::Q4RotG4Layer& r = kv_window_fills[0].layer;
  require(r.win == kWin && r.max_ctx == kCtx, "wrong KV window geometry");
  const auto is_kind = [](const void* p, Kind kind) {
    const auto it = yskn_mock_cuda::live.find(const_cast<void*>(p));
    return it != yskn_mock_cuda::live.end() && it->second.kind == kind;
  };
  for (const void* p : {static_cast<const void*>(r.kp), static_cast<const void*>(r.vp), static_cast<const void*>(r.ks),
                        static_cast<const void*>(r.vs)}) {
    require(is_kind(p, Kind::pinned), "KV codes are not in pinned host RAM");
  }
  for (const void* p : {static_cast<const void*>(r.wkp), static_cast<const void*>(r.wvp), static_cast<const void*>(r.wks),
                        static_cast<const void*>(r.wvs), static_cast<const void*>(r.wtag)}) {
    require(is_kind(p, Kind::device), "KV window is not in VRAM");
  }

  eng->state_restore(state.data(), state.size());
  require(eng->position() == kPrompt, "state_restore lost the position");
  require(kv_window_resets == 2 && kv_window_fills.size() == 2, "state_restore did not refill the KV window");
  require(kv_window_fills[1].p0 == kPrompt - kWin && kv_window_fills[1].p1 == kPrompt,
          "state_restore refilled the wrong positions");

  watch_teardown();
  eng.reset();
  require(yskn_mock_cuda::total_live() == 0, "KV host window leaked CUDA resources");
  reset();
  std::puts("Qwen4: KV host window prefill, reset and state_restore passed");
}

// The expert cache as the engine streams see it: the stamps the resolve kernel reads (it evicts the smallest, so 0 is
// taken first and ~0 last) and the writes of a resize that no sync has confirmed yet.
constexpr int kCacheCapacity = 256, kCacheLoaded = 16;
constexpr unsigned long long kClock0 = 7, kOff = ~0ull;
struct QueuedWrite {
  cudaStream_t stream;
  const void* src;            // null for a memset
  std::vector<uint8_t> sent;  // what the source held when the copy was issued
  void* dst;
};
struct CacheModel {
  uintptr_t base = 0;
  std::vector<unsigned long long> stamp;
  std::vector<QueuedWrite> queued;
  bool resizing = false;  // only the writes and syncs of resize_expert_cache are tracked and faulted
  int pass_writes = 0, fail_writes = 0, fail_reads = 0, fail_syncs = 0, resolves = 0;

  bool all(int from, int to, unsigned long long value) const {
    for (int i = from; i < to; ++i)
      if (stamp[size_t(i)] != value) return false;
    return true;
  }
} cache;

cudaError_t cache_write(void* dst, const void* src, int value, size_t bytes, cudaStream_t stream) {
  bool fail = false;
  if (cache.pass_writes > 0) {
    --cache.pass_writes;
  } else if (cache.fail_writes > 0) {
    --cache.fail_writes;
    fail = true;
  }
  const uintptr_t to = reinterpret_cast<uintptr_t>(dst);
  if (to >= cache.base && to + bytes <= cache.base + kCacheCapacity * sizeof(unsigned long long)) {
    auto* at = reinterpret_cast<char*>(cache.stamp.data()) + (to - cache.base);
    const size_t delivered = fail ? bytes / 2 : bytes;  // a failed write still delivers half of the data
    if (src) std::memcpy(at, src, delivered);
    else std::memset(at, value, delivered);
  }
  const auto* from = static_cast<const uint8_t*>(src);
  cache.queued.push_back({stream, src, from ? std::vector<uint8_t>(from, from + bytes) : std::vector<uint8_t>(), dst});
  return fail ? cudaErrorUnknown : cudaSuccess;
}

cudaError_t cache_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  if (!cache.base) {  // the load's upload of the whole stamp array
    const auto* v = static_cast<const unsigned long long*>(src);
    if (kind == cudaMemcpyHostToDevice && bytes == kCacheCapacity * sizeof(*v) && v[0] == kClock0 && v[kCacheLoaded] == kOff) {
      cache.base = reinterpret_cast<uintptr_t>(dst);
      cache.stamp.assign(v, v + kCacheCapacity);
    }
    return cudaSuccess;
  }
  if (!cache.resizing) return cudaSuccess;
  if (kind == cudaMemcpyHostToDevice) return cache_write(dst, src, 0, bytes, stream);
  if (cache.fail_reads > 0) {
    --cache.fail_reads;
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

cudaError_t cache_memset(void* dst, int value, size_t bytes, cudaStream_t stream) {
  return cache.resizing ? cache_write(dst, nullptr, value, bytes, stream) : cudaSuccess;
}

cudaError_t cache_sync(cudaStream_t stream) {
  const auto on_stream = [&](const QueuedWrite& w) { return w.stream == stream; };
  if (cache.fail_syncs > 0 && std::any_of(cache.queued.begin(), cache.queued.end(), on_stream)) {
    --cache.fail_syncs;
    return cudaErrorUnknown;
  }
  cache.queued.erase(std::remove_if(cache.queued.begin(), cache.queued.end(), on_stream), cache.queued.end());
  return cudaSuccess;
}

// Called by the resolve kernel's launch stub: whatever is still queued has to be ahead of it on its own stream, with the
// source it was issued from still intact (ASan reports a freed one).
void check_resolve(cudaStream_t stream) {
  ++cache.resolves;
  for (const auto& w : cache.queued) {
    require(w.stream == stream, "inference resumed with a table write queued on a stream it does not wait for");
    require(!w.src || std::memcmp(w.src, w.sent.data(), w.sent.size()) == 0, "the source of a queued copy changed");
  }
}
void (*on_resolve)(cudaStream_t) = nullptr;

// Every checked unmap of these tests returns to the loaded size: by then no slot beyond it may be choosable.
void check_before_unmap() {
  require(cache.queued.empty(), "unmapped while a table write could still be pending");
  require(cache.all(kCacheLoaded, kCacheCapacity, kOff), "unmapped a slot the kernel could pick");
}

template <class E = std::runtime_error, class F>
std::string error_of(F f) {
  try {
    f();
  } catch (const E& ex) {
    return ex.what();
  }
  return "";
}

const std::string kStampError = "CUDA error in xcache stamp: injected CUDA error";
const std::string kSyncError = "CUDA error in xcache sync: injected CUDA error";
const std::string kUnmapError = "CUDA expert cache unmap failed; reopen engine";

// One engine with a resizable cache: 16 slots loaded, room for 256.
struct CacheEngine {
  std::unique_ptr<yskn_q4::EngineQwen4> eng;
  size_t loaded = 0;

  explicit CacheEngine(const std::filesystem::path& dir) {
    cache = CacheModel{};
    reset();
    eng = std::make_unique<yskn_q4::EngineQwen4>((dir / "model.yq4").string(), (dir / "model.ple8").string(), 64, true,
                                                 "", 3);
    require(eng->elastic_expert_cache() && eng->expert_cache_capacity() == kCacheCapacity, "no resizable cache");
    require(cache.base != 0, "the load did not upload the stamps");
    loaded = eng->expert_cache_mapped_bytes();
    fake_vmm::before_unmap = check_before_unmap;
  }
  ~CacheEngine() {
    fake_vmm::before_unmap = nullptr;
    fake_vmm::fail_create_after = fake_vmm::fail_unmap_after = -1;
    fake_vmm::fail_unmap = fake_vmm::fail_access = false;
    watch_teardown();
    eng.reset();
    reset();
    require(fake_vmm::resident.empty() && fake_vmm::reserved.empty(), "expert cache pages leaked");
  }

  template <class E = std::runtime_error>
  std::string resize(int slots) {
    cache.resizing = true;
    const std::string error = error_of<E>([&] { eng->resize_expert_cache(slots); });
    cache.resizing = false;
    return error;
  }
  int slots() const { return eng->expert_cache_slots(); }
  bool backed() const { return eng->expert_cache_mapped_bytes() == fake_vmm::mapped_bytes(); }

  void infer() {
    const int before = cache.resolves;
    (void)eng->decode_one(1, /*use_graph=*/false, /*update_draft=*/false);
    require(cache.resolves == before + 1, "inference did not launch the resolve kernel");
  }
  void unchanged() {
    require(slots() == kCacheLoaded, "a failed growth must keep the previous size");
    require(eng->expert_cache_mapped_bytes() == loaded && backed(), "new pages stayed mapped");
    require(cache.all(kCacheLoaded, kCacheCapacity, kOff) && cache.queued.empty(), "a dropped slot can be picked");
    infer();
  }
  void grows(int to) {
    require(resize(to).empty(), "a growth that must work failed");
    require(slots() == to && eng->expert_cache_mapped_bytes() > loaded && backed(), "the cache did not grow");
    require(cache.all(kCacheLoaded, to, 0) && cache.all(to, kCacheCapacity, kOff) && cache.queued.empty(),
            "the new slots were not stamped");
    infer();
  }
  void shrinks() {
    require(resize(kCacheLoaded).empty(), "a shrink that must work failed");
    unchanged();
  }
  // Close while the sync of a teardown fails too: nothing a queued write may still use goes away.
  void closes_unconfirmed() {
    require(!cache.queued.empty(), "no write is queued");
    const auto mapped = fake_vmm::resident;
    cache.fail_syncs = 1;
    eng.reset();
    require(cache.fail_syncs == 0, "the teardown did not try to sync");
    require(fake_vmm::resident == mapped, "close unmapped the cache with writes still queued");
    for (const auto& w : cache.queued)
      require(!w.src || std::memcmp(w.src, w.sent.data(), w.sent.size()) == 0, "close freed the source of a queued copy");
    require(cache.queued.size() == 5 && yskn_mock_cuda::total_live() == 5, "close must keep the five tables and nothing else");
    for (const auto& w : cache.queued)  // aborts if the handle is not live
      require(cudaFree(w.dst) == cudaSuccess, "close freed the destination of a queued copy");
    fake_vmm::resident.clear();  // the engine keeps them until the process ends
    fake_vmm::reserved.clear();
  }
  // No request is accepted any more (the current size, shrinks and growths), and nothing is written or moved.
  void refuses(int size) {
    require(slots() == size && backed(), "wrong size after the failure");
    require(cache.all(size, kCacheCapacity, kOff), "a slot beyond the reported size can be picked");
    const size_t mapped = eng->expert_cache_mapped_bytes();
    const size_t queued = cache.queued.size();
    for (int to : {size, kCacheLoaded, 100, kCacheCapacity})
      require(resize(to) == "CUDA expert cache failed before; reopen engine", "a resize was accepted after the failure");
    require(slots() == size && eng->expert_cache_mapped_bytes() == mapped && backed(), "a refused resize moved pages");
    require(cache.queued.size() == queued, "a refused resize wrote the tables");
    infer();
  }
};

// One failure: the previous size comes back (or nothing was written) and the next request works.
void test_cache_retries(const std::filesystem::path& dir) {
  CacheEngine c(dir);
  cache.fail_writes = 1;
  require(c.resize(200) == kStampError, "a failed stamp write must be reported");
  c.unchanged();
  c.grows(200);
  c.shrinks();

  cache.fail_syncs = 1;
  require(c.resize(200) == kSyncError, "a failed stamp sync must be reported");
  c.unchanged();
  c.grows(200);

  cache.fail_reads = 1;  // a shrink that has written nothing yet
  require(c.resize(kCacheLoaded) == "CUDA error in xcache map: injected CUDA error", "a failed read must be reported");
  require(c.slots() == 200, "a failed read changed the size");
  c.shrinks();

  fake_vmm::fail_create_after = 2;
  require(c.resize<yskn_q4::Q4KvRefused>(200) == "expert cache growth refused: CUDA KV create out of memory",
          "out of memory must be the refusal");
  c.unchanged();
  fake_vmm::fail_create_after = -1;
  c.grows(200);
  c.shrinks();
}

// The stamps could not be written nor reset: the pages stay, so every slot the kernel can pick is backed. Only reopening
// the engine resizes again; its teardown (~CacheEngine) still releases every page.
void test_cache_unwritable_stamps(const std::filesystem::path& dir) {
  struct Case { int pass_writes, fail_writes, fail_syncs; const std::string& error; };
  for (const Case& k : {Case{0, 0, 2, kSyncError}, Case{0, 2, 0, kStampError}, Case{1, 1, 1, kSyncError},
                        Case{0, 1, 1, kStampError}}) {
    CacheEngine c(dir);
    cache.pass_writes = k.pass_writes;
    cache.fail_writes = k.fail_writes;
    cache.fail_syncs = k.fail_syncs;
    require(c.resize(200) == k.error, "a failed rollback must not replace the error");
    require(c.eng->expert_cache_mapped_bytes() > c.loaded && c.backed(), "slots the kernel could pick must stay backed");
    c.infer();
    c.refuses(200);
  }
}

// The rollback cannot unmap: at the first chunk, inside the first pool, or on the second pool after the first.
void test_cache_partial_rollback(const std::filesystem::path& dir) {
  for (int unmaps : {0, 1, 6}) {
    CacheEngine c(dir);
    cache.fail_writes = 1;
    fake_vmm::fail_unmap_after = unmaps;
    require(c.resize(200) == kStampError, "a failed rollback must not replace the error");
    require(cache.all(kCacheLoaded, kCacheCapacity, kOff) && cache.queued.empty(), "a slot without pages can be picked");
    c.refuses(kCacheLoaded);
  }
}

void test_cache_failed_shrink(const std::filesystem::path& dir) {
  // Each of the five table writes, then their sync. Nothing may be unmapped.
  for (int write = 0; write <= 5; ++write) {
    CacheEngine c(dir);
    c.grows(200);
    const size_t mapped = c.eng->expert_cache_mapped_bytes();
    if (write < 5) {
      cache.pass_writes = write;
      cache.fail_writes = 1;
    } else {
      cache.fail_syncs = 1;
    }
    const std::string error = c.resize(kCacheLoaded);
    require(error.rfind("CUDA error in xcache ", 0) == 0, "a failed shrink must be reported");
    require(c.eng->expert_cache_mapped_bytes() == mapped, "a failed shrink unmapped slots");
    c.infer();
    c.refuses(200);
  }
  for (int unmaps : {0, 6}) {
    CacheEngine c(dir);
    c.grows(200);
    fake_vmm::fail_unmap_after = unmaps;
    require(c.resize(kCacheLoaded) == kUnmapError, "a failed unmap must be reported");
    c.refuses(kCacheLoaded);
  }
}

// A growth whose own mapping fails and cannot be cleaned up.
void test_cache_failed_map(const std::filesystem::path& dir) {
  {
    CacheEngine c(dir);
    fake_vmm::fail_create_after = 2;
    fake_vmm::fail_unmap = true;
    require(c.resize<yskn_q4::Q4KvRefused>(200) == "expert cache growth refused: CUDA KV create out of memory",
            "a failed rollback must not replace the out-of-memory refusal");
    fake_vmm::fail_unmap = false;
    c.refuses(kCacheLoaded);
  }
  CacheEngine c(dir);
  fake_vmm::fail_access = fake_vmm::fail_unmap = true;
  require(c.resize(200) == "CUDA KV map cleanup failed; reopen engine", "a failed map cleanup must be reported");
  fake_vmm::fail_access = fake_vmm::fail_unmap = false;
  require(c.slots() == kCacheLoaded, "wrong size after a failed map cleanup");
  require(c.resize(kCacheLoaded).find("reopen engine") != std::string::npos, "a resize was accepted after the failure");
  // That chunk stayed mapped and the pool does not count it (q4_kv_vmm.hpp, shared with the dynamic KV): drop it here.
  require(fake_vmm::resident.erase(fake_vmm::stuck) == 1, "no mapping was left behind");
}

void test_cache_unconfirmed_close(const std::filesystem::path& dir) {
  CacheEngine e(dir);
  e.grows(200);
  cache.fail_syncs = 1;
  require(!e.resize(kCacheLoaded).empty(), "a failed shrink sync was not reported");
  e.closes_unconfirmed();
}

// An open that runs out of memory half-way has no cache to keep, also when its teardown cannot sync.
void test_cache_failed_open(const std::filesystem::path& dir) {
  cache = CacheModel{};
  reset();
  fake_vmm::fail_create_after = 1;
  yskn_mock_cuda::on_sync = [](cudaStream_t stream) {
    if (!stream || fake_vmm::fail_create_after != 0) return cudaSuccess;
    std::lock_guard<std::mutex> lock(yskn_mock_cuda::mu);
    yskn_mock_cuda::resource_locked(stream, Kind::stream).drained = true;  // the mock's own check is not under test
    return cudaErrorUnknown;
  };
  const std::string error = error_of([&] {
    yskn_q4::EngineQwen4((dir / "model.yq4").string(), (dir / "model.ple8").string(), 64, true, "", 3);
  });
  fake_vmm::fail_create_after = -1;
  yskn_mock_cuda::on_sync = cache_sync;
  require(error.find("CUDA KV create out of memory") != std::string::npos, "the open lost its error");
  require(yskn_mock_cuda::total_live() == 0 && fake_vmm::resident.empty() && fake_vmm::reserved.empty(),
          "a failed open kept cache resources");
}

void test_expert_cache_failures(const std::filesystem::path& dir) {
  using yskn_mock_cuda::set_env;
  set_env("YSKN_Q4_HOST_EXPERT_LAYERS", "1");
  set_env("YSKN_Q4_EXPERT_CACHE_SLOTS", "16");
  set_env("YSKN_Q4_EXPERT_CACHE_MAX_SLOTS", "256");
  set_env("YSKN_Q4_EXPERT_CACHE_CLOCK0", "7");
  fake_vmm::enabled = true;
  yskn_mock_cuda::on_copy = cache_copy;
  yskn_mock_cuda::on_memset = cache_memset;
  yskn_mock_cuda::on_sync = cache_sync;
  on_resolve = check_resolve;

  test_cache_retries(dir);
  test_cache_partial_rollback(dir);
  test_cache_unwritable_stamps(dir);
  test_cache_failed_shrink(dir);
  test_cache_failed_map(dir);
  test_cache_unconfirmed_close(dir);
  test_cache_failed_open(dir);

  yskn_mock_cuda::on_copy = nullptr;
  yskn_mock_cuda::on_memset = nullptr;
  yskn_mock_cuda::on_sync = nullptr;
  on_resolve = nullptr;
  fake_vmm::enabled = false;
  for (const char* name : {"YSKN_Q4_HOST_EXPERT_LAYERS", "YSKN_Q4_EXPERT_CACHE_SLOTS", "YSKN_Q4_EXPERT_CACHE_MAX_SLOTS",
                           "YSKN_Q4_EXPERT_CACHE_CLOCK0"})
    set_env(name, nullptr);
  std::puts("Qwen4: expert cache resize failures passed");
}

}  // namespace

// No-op stubs for Qwen4 CUDA kernel / subsystem TUs (ZERO .cu files / ZERO libcudart).
namespace yskn_q4 {
void q4_set_pdl_mask(int) {}
int q4_get_pdl_mask() { return 0; }
void launch_q4_f16_to_tau(const uint16_t*, float, float*, size_t, cudaStream_t) {}
void launch_q4_embed_broadcast(const Q4Weight&, const int32_t* ids, float*, int T, cudaStream_t) {
  const auto it = device_ints.find(ids);
  last_embedded = T == 1 && it != device_ints.end() ? it->second : -1;
}
void launch_q4_mtp_rms(const float*, int, const float*, int, float, float*, int, cudaStream_t) {}
void launch_q4_mtp_add(const float*, const float*, float*, int, cudaStream_t) {}
void launch_q4_embed_inject_vision(float*, const uint16_t*, const int32_t*, int, int, cudaStream_t) {}
void launch_q4_hc_norm(float const*, float const*, float*, __half*, int*, float*, int, int, int, float, cudaStream_t, uint16_t const*, float*, bool, float*) {}
void launch_q4_hc_up_mix_mean(yskn_q4::Q4Weight const&, float const*, float const*, __half const*, float*, __half*, int, cudaStream_t, int*, float*) {}
void launch_q4_hc_up_mix_mean_mxfp8(uint8_t const*, uint8_t const*, float const*, float const*, float*, __half*, int, cudaStream_t) {}
void launch_q4_hc_combine_norm(float*, float const*, float const*, float const*, float*, __half*, int*, float*, int, int, int, float, cudaStream_t, float const*, uint16_t const*, float*, bool, float*, float const*, float const*) {}
void launch_q4_hc_down_inj_act(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const*, float const*, __half const*, int const*, float const*, float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_down_inj_mxfp8(uint8_t const*, uint8_t const*, uint16_t const*, float const*, float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_post_down_inj(float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_post_up_mix(float const*, float const*, float*, __half*, int, cudaStream_t) {}
void launch_q4_hc_pre_prefill(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const*, yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, __half*, float*, float*, __half*, float*, int, cudaStream_t, int*, float*, float const*, bool, bool) {}
void launch_q4_argmax(const float*, int, float*, int32_t*, int32_t*, cudaStream_t) {}
void launch_q4_argmax_batch(const float*, int, int, float*, int32_t*, int32_t*, cudaStream_t) {}
cudaError_t launch_q4_gather_logits(const float*, const int32_t*, int, float*, cudaStream_t) { return cudaSuccess; }
cudaError_t launch_q4_topk_logits(const float*, int, int, LogitTile*, int32_t*, float*, cudaStream_t) { return cudaSuccess; }
void launch_q4_ple_hash_gather(yskn_q4::PleGpuMeta const&, int const*, int*, float*, __half*, int, cudaStream_t, bool) {}
void launch_q4_ple_gate_conv(float*, float const*, float const*, float const*, float const*, float const*, float const*, float*, float*, float*, int, float, cudaStream_t, bool) {}
void launch_q4_ple_commit_all(float*, const float*, const int32_t*, int32_t*, const int32_t*, cudaStream_t) {}
void launch_q4_gdn_conv_l2_ab(float const*, float const*, float const*, float*, float const*, float const*, float*, float*, float*, float*, float*, int, cudaStream_t, bool, float*) {}
void launch_q4_gdn_qkvz_ab(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const&, float const*, __half const*, float*, float*, int, cudaStream_t) {}
void launch_q4_gdn_state(float const*, float const*, float const*, float const*, float const*, float*, float*, int, cudaStream_t, bool) {}
void launch_q4_gdn_norm_gate(float const*, float const*, float const*, float*, __half*, int, float, cudaStream_t) {}
void launch_q4_gdn_norm_gate_lnord_rot(float const*, float const*, float const*, int8_t const*, int8_t*, float*, int, float, cudaStream_t) {}
void launch_q4_gdn_norm_gate_q8(float const*, float const*, float const*, int*, float*, int, float, cudaStream_t) {}
void launch_q4_gdn_prefill_chunk64(float const*, float const*, float const*, float*, float const*, float const*, float*, float*, float*, float*, float*, float*, float*, float*, int, yskn_q4::Q4GdnChunkHandle const&) {}
void launch_q4_gdn_commit_all(const float*, const float*, const float*, const float*, const float*, float*, const int32_t*, int, cudaStream_t, int) {}
void launch_q4_gdn_conv_commit_all(const float*, float*, const int32_t*, int, cudaStream_t) {}
void launch_q4_qsa_prep(float const*, float const*, float const*, float const*, float const*, int const* d_pos0, int T, int, float, float, float*, float*, float*, uint16_t*, uint16_t*, yskn_q4::Q4RotG4Layer, uint8_t*, float*, float*, int*, int*, cudaStream_t, float*, int*, int const*, int, float const*, yskn_q4::Q4QsaPrefillView) {
  // Only positions the MTP test fed through copies are known; the MTP fixture's trunk has no attention layer.
  if (const auto it = device_ints.find(d_pos0); it != device_ints.end()) mtp_calls.push_back({it->second, T, last_embedded});
}
void launch_q4_qsa_concat_qkv_idx(float const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_qsa_index_select(float const*, uint8_t const*, float const*, int const*, int, int, int*, float*, cudaStream_t, int) {}
void launch_q4_qsa_pointer(float const*, uint16_t const*, yskn_q4::Q4RotG4Layer, int, int, int, int, int, float*, cudaStream_t) {}
void launch_q4_qsa_attn(float const*, float const*, uint16_t const*, uint16_t const*, yskn_q4::Q4RotG4Layer, int const*, int const*, int, int, float*, float*, float*, float*, __half*, cudaStream_t, uint16_t*, uint16_t*, int, uint32_t*, bool, yskn_q4::Q4QsaRingSnapshot, yskn_q4::Q4QsaPrefillView) {}
void launch_q4_qsa_rotg4_snap_all(yskn_q4::Q4QsaVerifyMeta const*, int const*, int, cudaStream_t, int) {}
void launch_q4_rotg4_window_reset(const Q4RotG4Layer&, cudaStream_t) { ++kv_window_resets; }
void launch_q4_rotg4_window_fill(const Q4RotG4Layer& r, int p0, int p1, cudaStream_t) {
  kv_window_fills.push_back({r, p0, p1});
}
void launch_q4_qsa_restore_all(const Q4QsaVerifyMeta*, const int32_t*, const int32_t*, int, cudaStream_t, int) {}
void launch_q4_moe_router_route(yskn_q4::Q4Weight const&, float const*, float const*, float*, uint32_t*, float*, float*, int, int, int, int, cudaStream_t, int8_t const*, int8_t*, float*, int*, int*, int*, int*, uint32_t*) {}
void launch_q4_moe_lnord_fused9(float const*, uint32_t const*, float const*, yskn_q4::Q4MoeLnordWeights const&, yskn_q4::Q4MoeLnordShared const*, yskn_q4::Q4MoeLnordHcDesc const*, float*, int, int, bool, yskn_q4::Q4MoeLnordWorkspace&, cudaStream_t, bool) {}
void launch_q4_moe_nvfp4_fused9(__half const*, uint32_t const*, float const*, float const*, uint8_t const*, uint8_t const*, float const*, uint8_t const*, uint8_t const*, float const*, yskn_q4::Q4Weight const*, yskn_q4::Q4Weight const*, __half*, float*, int, int, int, int, cudaStream_t) {}
void launch_q4_moe_nvfp4_turbo(float const*, uint32_t const*, float const*, uint8_t const*, uint8_t const*, float const*, uint8_t const*, uint8_t const*, float const*, float*, int, int, int, int, yskn_q4::Q4MoeTurboWorkspace&, cudaStream_t, int, yskn_q4::Q4MoeForcePath) {}
void launch_q4_xcache_resolve_fill(yskn_q4::Q4XCache const&, int, uint32_t const*, cudaStream_t stream, int T) {
  resolve_rows.push_back(T);
  if (on_resolve) on_resolve(stream);
}
// Same rule as the real launcher (q4_moe_lnord.cu).
bool q4_xcache_can_resolve(yskn_q4::Q4XCache const& c, int T) { return (T >= 1 && T <= 4) && c.S >= 16 * T; }
void launch_q4_linear(yskn_q4::Q4Weight const&, float const*, __half const*, float*, int, cudaStream_t, bool) {}
void launch_q4_quant_q8_prefill(float const*, int*, float*, int, int, cudaStream_t) {}
void launch_q4_linear_q8_prepped(yskn_q4::Q4Weight const&, int const*, float const*, float*, int, cudaStream_t, bool) {}
void launch_q4_linear_tc_m8(yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, int, cudaStream_t, bool) {}
void launch_q4_linear_tc_m8_q8_sk2(yskn_q4::Q4Weight const&, int const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lm_head_tc_m8_argmax(yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, float*, int*, int*, int, cudaStream_t) {}
void launch_q4_lnord_dense_linear(uint4 const*, uint16_t const*, float const*, int8_t const*, int8_t const*, int, float const*, float*, int, int, int, int8_t*, float*, bool, cudaStream_t) {}
void launch_q4_lnord_dense_linear_prepped(uint4 const*, uint16_t const*, float const*, int8_t const*, int, int8_t const*, float const*, float*, int, int, int, bool, cudaStream_t) {}
void launch_q4_lnord_rot_out_gdn_ab(float*, int8_t const*, uint16_t const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lnord_rot_out_hc_combine_norm(float const*, int8_t const*, float*, float const*, float const*, float*, __half*, int*, float*, int, float, cudaStream_t) {}
void launch_q4_lnord_rot_out_inplace(float*, int8_t const*, int, int, cudaStream_t) {}
void launch_q4_lnord_sh_down_rotout_gate_add(float const*, int8_t const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lnord_sh_gu_swiglu_rotin(float const*, int8_t const*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_q4_shared_swiglu(float const*, float*, __half*, int, int, bool, cudaStream_t) {}
void launch_q4_shared_swiglu_q8(float const*, int*, float*, int, int, bool, cudaStream_t) {}
void launch_q4_shared_gate_add(float const*, float const*, float const*, float const*, float*, int, int, cudaStream_t) {}
void launch_q4_loop_think_mask(int const*, int, bool, int, int, int*, int*, cudaStream_t) {}
void launch_q4_loop_think_commit(int const*, int const*, int*, cudaStream_t) {}
void launch_q4_loop_workspace_entry(const float*, const float*, const Q4LoopWorkspaceEntry&, int, bool, bool, float, float*, float*, float*, float*, float*, const Q4LoopHcNextNormDesc*, int, cudaStream_t) {}
void launch_q4_loop_cross_mixer(float*, const float*, const Q4LoopCrossMixer&, int, bool, float, float*, float*, const Q4LoopHcNextNormDesc*, int, cudaStream_t) {}
void launch_q4_loop_cd_hidden(float*, const float*, float, bool, bool, float, float, const int32_t*, int, cudaStream_t) {}
void q4_loop_load(Q4LoopState&, const Q4LoopLoadOptions&, int, bool) {}
void q4_loop_ensure_cd_buffers(Q4LoopState&) {}
void q4_loop_reset_state(Q4LoopState&, cudaStream_t) {}
void Q4LoopState::free_all() noexcept {}

cudaError_t q4_h2d_staged(void* dst, const void* src, size_t bytes, cudaStream_t st) {
  return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
}

cudaError_t Q4DenseTurboWorkspace::allocate(int) { return cudaSuccess; }
void Q4DenseTurboWorkspace::free_all() {}
cudaError_t Q4MoeTurboWorkspace::allocate(int, int, int, int) { return cudaSuccess; }
void Q4MoeTurboWorkspace::free_all() {}
cudaError_t Q4MoeLnordWorkspace::allocate(int, int, int) { return cudaSuccess; }
void Q4MoeLnordWorkspace::free_all() {}

Q4GdnChunkHandle* q4_gdn_chunk_create(int, cudaStream_t) { return nullptr; }
Q4GdnChunkHandle* q4_gdn_chunk_try_create_fallback(cudaStream_t) { return nullptr; }
void q4_gdn_chunk_destroy(Q4GdnChunkHandle*) {}

cudaError_t q4_dense_quant_q8(float const*, int*, float*, int, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_lnord(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_lnord_ext(yskn_q4::Q4LnordDenseWeightView const&, int8_t const*, float const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_nvfp4(yskn_q4::Q4Nvfp4WeightView const&, __half const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_q8(yskn_q4::Q4Q8WeightView const&, int const*, float const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_q8_m2(yskn_q4::Q4Q8WeightView const&, int const*, float const*, float*, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_bf16_m2(uint16_t const*, float const*, float*, int, int, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_q8_m2(yskn_q4::Q4Q8WeightView const&, float const*, float*, int*, int*, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_out_hc_lnord(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, yskn_q4::Q4HcCombineNormDesc const&, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_mxfp8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Mxfp8WeightView const&, uint16_t const*, yskn_q4::Q4Mxfp8WeightView const&, float const*, __half const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_nvfp4(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Nvfp4WeightView const&, uint16_t const*, yskn_q4::Q4Nvfp4WeightView const&, float const*, __half const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_q8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Q8WeightView const&, uint16_t const*, yskn_q4::Q4Q8WeightView const&, float const*, int const*, float const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_nvfp4(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Nvfp4WeightView const&, __half const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_q8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Q8WeightView const&, float const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_lnord_k8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_lnord_k8_m8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, float*, float*, int*, int*, int, cudaStream_t) { return cudaSuccess; }

Q4DFlash2::~Q4DFlash2() { release_all(); }
void Q4DFlash2::init(const std::string&, const DFlashWeight&, cudaStream_t, int) {}
void Q4DFlash2::reset() {}
int Q4DFlash2::tap_slot(int) const { return -1; }
void Q4DFlash2::capture_tap(int, const float*, int, int) {}
void Q4DFlash2::capture_tap_1stream(int, const float*, int, int) {}
void Q4DFlash2::commit_kv(int, int, bool) {}
void Q4DFlash2::record_commit_kv_dyn(const int32_t*, const int32_t*, cudaStream_t) {}
void Q4DFlash2::set_int_async(int32_t* d, int32_t v, cudaStream_t) { device_ints[d] = v; }
void Q4DFlash2::set_two_ints_async(int32_t* a, int32_t va, int32_t* b, int32_t vb, cudaStream_t) {
  device_ints[a] = va;
  device_ints[b] = vb;
}
void Q4DFlash2::set_verify_ids8_pos_async(int32_t*, const int32_t[8], int32_t*, int32_t, cudaStream_t) {}
void Q4DFlash2::draft_block(int32_t, int, int32_t[7], const DFlashWeight&, bool) {}
void Q4DFlash2::draft_block_async(const int32_t*, const int32_t*, int32_t*, const DFlashWeight&, bool) {}
void Q4DFlash2::draft_backbone_async(int32_t, int, bool) {}
void Q4DFlash2::destroy_graphs() {}
void Q4DFlash2::release_all() {}

void Q4SteerEngine::clear() noexcept { entries_.clear(); any_active_ = false; total_vram_bytes_ = 0; }
void Q4SteerEngine::add_spec(const std::string&, int, int, cudaStream_t) {}
void Q4SteerEngine::apply_attn(int, float*, int, cudaStream_t) const {}
void Q4SteerEngine::apply_ffn(int, float*, int, cudaStream_t) const {}
void Q4SteerEngine::stats(uint64_t* f, uint64_t* t, cudaStream_t) const { if (f) *f = 0; if (t) *t = 0; }
void Q4SteerEngine::reset_stats(cudaStream_t) {}

struct Qwen4VisionEngine::Impl {};
Qwen4VisionEngine::Qwen4VisionEngine() = default;
Qwen4VisionEngine::~Qwen4VisionEngine() { unload(); }
bool Qwen4VisionEngine::load(const std::string&, int, cudaStream_t, std::string*) { return false; }
void Qwen4VisionEngine::unload() {}
bool Qwen4VisionEngine::is_loaded() const { return false; }
std::string Qwen4VisionEngine::mode() const { return ""; }
size_t Qwen4VisionEngine::weight_bytes() const { return 0; }
size_t Qwen4VisionEngine::scratch_bytes() const { return 0; }
bool Qwen4VisionEngine::encode_image(const float*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
bool Qwen4VisionEngine::encode_image_bf16(const uint16_t*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
bool Qwen4VisionEngine::encode_rgb_u8(const uint8_t*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
}  // namespace yskn_q4


namespace {
// A trunk without layers and an MTP layer with NVFP4 experts: enough to follow which rows the MTP layer gets.
void write_mtp_layer(const std::filesystem::path& dir);

void write_mtp_fixture(const std::filesystem::path& dir, bool moe_layer = false) {
  std::filesystem::create_directories(dir);
  Q4Writer w;
  w.meta = {{"hidden_size", 2048}, {"num_layers", 0}, {"vocab_size", 128}, {"hc_count", 4}, {"hc_lowrank", 256},
            {"rms_norm_eps", 1e-6}, {"rope_theta", 10000000.0}, {"ple_layer", -1}, {"layer_types", json::array()}};
  if (moe_layer) {
    w.meta["num_layers"] = 1;
    w.meta["layer_types"] = json::array({0});
    add_moe_layer(w);
  }
  auto bf16 = [](Q4Writer& f, const std::string& n, int r, int c) { f.add_tensor(n, yskn_q4::DT_BF16, {r, c}, size_t(r) * c * 2); };
  auto f32 = [](Q4Writer& f, const std::string& n, int k) { f.add_tensor(n, yskn_q4::DT_F32, {k}, size_t(k) * 4); };
  bf16(w, "embed", 128, 2048);
  w.add_tensor("lm_head.q", yskn_q4::DT_Q8_32, {128, 2048}, 128u * 2048u);
  w.add_tensor("lm_head.s", yskn_q4::DT_F16, {128, 64}, 128u * 64u * 2u);
  f32(w, "final_hc.norm", 8192);
  bf16(w, "final_hc.down", 256, 8192);
  bf16(w, "final_hc.up", 4, 256);
  w.write((dir / "model.yq4").string());
  write_ple8((dir / "model.ple8").string());
  write_mtp_layer(dir);
}

void write_mtp_layer(const std::filesystem::path& dir) {
  auto bf16 = [](Q4Writer& f, const std::string& n, int r, int c) { f.add_tensor(n, yskn_q4::DT_BF16, {r, c}, size_t(r) * c * 2); };
  auto f32 = [](Q4Writer& f, const std::string& n, int k) { f.add_tensor(n, yskn_q4::DT_F32, {k}, size_t(k) * 4); };
  Q4Writer m;
  m.meta = {{"arch", "test_mtp"}};
  for (const std::string hc : {"L40.attn_hc", "L40.mlp_hc"}) {
    f32(m, hc + ".norm", 8192);
    bf16(m, hc + ".down", 256, 8192);
    bf16(m, hc + ".inj", 4, 8192);
    bf16(m, hc + ".up", 4, 256);
  }
  bf16(m, "L40.qsa.qkv", 9216, 2048);
  bf16(m, "L40.qsa.idx_qk", 640, 2048);
  bf16(m, "L40.qsa.o", 2048, 4096);
  for (const char* n : {"q_norm", "k_norm", "iq_norm", "ik_norm"}) f32(m, std::string("L40.qsa.") + n, 256);
  bf16(m, "L40.moe.router", 256, 2048);
  bf16(m, "L40.sh.gu", 1024, 2048);
  bf16(m, "L40.sh.down", 2048, 512);
  f32(m, "L40.sh.gate", 2048);
  for (const char* n : {"w13", "w13_sc", "w13_outer", "w2", "w2_sc", "w2_outer"}) f32(m, std::string("L40.moe.") + n, 16);
  f32(m, "mtp.norm_hidden", 8192);
  f32(m, "mtp.norm_embedding", 2048);
  bf16(m, "mtp.fc_hidden", 2048, 2048);
  bf16(m, "mtp.fc_embedding", 2048, 2048);
  f32(m, "mtp.final_hc.norm", 8192);
  bf16(m, "mtp.final_hc.down", 256, 8192);
  bf16(m, "mtp.final_hc.up", 4, 256);
  m.write((dir / "mtp.yskn").string());
}

// 4-byte reads are the draft (or the token of a prompt or plain step), 8-byte reads the two verified tokens.
void choose_tokens(void* dst, size_t bytes) {
  int32_t* t = static_cast<int32_t*>(dst);
  if (bytes == 4) t[0] = 7;
  if (bytes == 8) { t[0] = verify_accepts ? 7 : 5; t[1] = 9; }
}

void test_mtp_rows(const std::filesystem::path& dir) {
  write_mtp_fixture(dir);
  reset(0, true);
  yskn_mock_cuda::on_read = choose_tokens;
  setenv("YSKN_Q4_MTP", (dir / "mtp.yskn").string().c_str(), 1);
  {
    yskn_q4::EngineQwen4 eng((dir / "model.yq4").string(), (dir / "model.ple8").string(), 4096, true, "", 1);
    require(eng.has_mtp(), "YSKN_Q4_MTP did not load the layer");
    for (const int prompt : {1, 2, 512, 513, 1030}) {
      eng.reset();
      mtp_calls.clear();
      std::vector<int32_t> ids(prompt);
      for (int i = 0; i < prompt; ++i) ids[i] = i % 100;
      int32_t tok = eng.prefill(ids);
      const std::vector<bool> accepts = {true, true, false, false, true, false, true};
      std::vector<int32_t> all = ids;
      for (const bool accept : accepts) {
        verify_accepts = accept;
        const auto r = eng.mtp_round(tok, 100, /*use_graph=*/false);
        require(r.drafted && r.accepted == accept && r.n_tokens == (accept ? 2 : 1), "wrong MTP round result");
        require(r.tokens[0] == (accept ? 7 : 5) && (!accept || r.tokens[1] == 9), "MTP emitted something else than the trunk");
        all.push_back(tok);
        if (accept) all.push_back(7);
        tok = r.tokens[r.n_tokens - 1];
        require(eng.position() == static_cast<int>(all.size()), "MTP committed the wrong number of rows");
      }
      // Continue with a second prompt while rows are pending, then one more round.
      const std::vector<int32_t> more = {tok, 11, 12};
      tok = eng.prefill(more);
      all.insert(all.end(), more.begin(), more.end());
      verify_accepts = false;
      require(eng.mtp_round(tok, 100, false).drafted, "MTP stopped drafting after a second prompt");
      all.push_back(tok);
      // Every committed row but the newest one went through the layer once, in order.
      int next = 0, checked = 0;
      for (const MtpCall& c : mtp_calls) {
        require(c.pos == next, "MTP row skipped, repeated or out of order");
        if (c.next >= 0) {
          require(c.next == all.at(size_t(c.pos) + 1), "MTP row got the wrong next token");
          ++checked;
        }
        next += c.rows;
      }
      require(checked >= static_cast<int>(accepts.size()), "MTP next tokens were not checked");
      require(next == static_cast<int>(all.size()) - 1, "MTP rows do not reach the committed position");
      // Plain steps keep their rows too, so the drafter goes on after them, a saved state and a rewind.
      auto rows_from = [&](size_t first_call, int expected) {
        for (size_t i = first_call; i < mtp_calls.size(); ++i) {
          const MtpCall& c = mtp_calls[i];
          require(c.pos == expected, "MTP row skipped, repeated or out of order after a plain step or a restored state");
          require(c.next < 0 || c.next == all.at(size_t(c.pos) + 1), "MTP row got the wrong next token after a plain step or a restored state");
          expected += c.rows;
        }
        return expected;
      };
      size_t calls = mtp_calls.size();
      for (int i = 0; i < 3; ++i) {
        all.push_back(tok);
        tok = eng.decode_one(tok, false, false);
      }
      std::vector<uint8_t> saved(eng.state_bytes());
      eng.state_save(saved.data(), saved.size());
      const auto all_saved = all;
      const int32_t tok_saved = tok;
      auto round = [&](bool accept) {
        verify_accepts = accept;
        const auto r = eng.mtp_round(tok, 100, false);
        require(r.drafted, "MTP stopped drafting after a plain step or a restored state");
        all.push_back(tok);
        if (accept) all.push_back(7);
        tok = r.tokens[r.n_tokens - 1];
      };
      round(true);
      round(false);
      require(rows_from(calls, next) == static_cast<int>(all.size()) - 1, "MTP rows do not reach the position after plain steps");
      all = all_saved;
      tok = tok_saved;
      calls = mtp_calls.size();
      eng.state_restore(saved.data(), saved.size());
      round(true);
      round(false);
      require(rows_from(calls, static_cast<int>(all_saved.size()) - 2) == static_cast<int>(all.size()) - 1, "MTP rows after a restored state");
      if (prompt >= 512) {
        eng.reset();
        tok = eng.prefill(ids);
        all = ids;
        round(true);
        round(false);
        calls = mtp_calls.size();
        const int keep = prompt - 3;
        require(eng.truncate(keep), "truncate failed");
        all.resize(keep);
        tok = 42;
        round(false);
        require(rows_from(calls, mtp_calls.at(calls).pos) == keep, "MTP rows after a rewind");
        // 1030 rewinds to the checkpoint at 1024, whose newest row is still pending; the short prompts are read again.
        require(mtp_calls.at(calls).pos == (prompt == 1030 ? 1023 : 0), "the rewind replayed the MTP layer from the wrong row");
      }
      // The server's entry point: stop tokens and the token budget.
      eng.reset();
      tok = eng.prefill(ids);
      verify_accepts = true;
      int32_t out[2] = {-1, -1};
      const int32_t stop7 = 7, stop9 = 9;
      auto sr = eng.decode_speculative_round(tok, 1, &stop7, 1, out, 2, false);
      require(sr.stopped && sr.n_tokens == 1 && out[0] == 7 && eng.position() == prompt + 1, "MTP went past a stop token");
      sr = eng.decode_speculative_round(tok, 1, &stop9, 1, out, 2, false);
      require(sr.stopped && sr.n_tokens == 2 && out[1] == 9 && sr.n_accepted == 1 && eng.position() == prompt + 3, "MTP missed the stop token of the second row");
      sr = eng.decode_speculative_round(tok, 0, nullptr, 0, out, 2, false);
      require(!sr.stopped && sr.n_tokens == 1 && sr.n_drafted == 0, "MTP drafted with a draft budget of 0");
      eng.reset();
      eng.prefill(ids);
      require(!eng.mtp_round(3, 1, false).drafted, "MTP exceeded the token budget");
    }
  }
  unsetenv("YSKN_Q4_MTP");
  yskn_mock_cuda::on_read = nullptr;
  require(yskn_mock_cuda::total_live() == 0, "MTP engine leaked CUDA resources");
  std::puts("Qwen4 MTP: row bookkeeping passed");
}

bool pinned_host(const void* p) {
  const auto it = yskn_mock_cuda::live.find(const_cast<void*>(p));
  return it != yskn_mock_cuda::live.end() && it->second.kind == Kind::pinned;
}

// MTP with the KV codes in host RAM: the draft layer's VRAM window is emptied and refilled like the trunk's.
void test_mtp_kv_host(const std::filesystem::path& dir) {
  constexpr int kWin = 1024, kPrompt = 2000;
  reset(0, true);
  yskn_mock_cuda::on_read = choose_tokens;
  yskn_mock_cuda::set_env("YSKN_Q4_MTP", (dir / "mtp.yskn").string().c_str());
  yskn_mock_cuda::set_env("YSKN_Q4_KV_HOST", "window:1024");
  {
    yskn_q4::EngineQwen4 eng((dir / "model.yq4").string(), (dir / "model.ple8").string(), 4096, true, "", 1);
    int32_t tok = eng.prefill(std::vector<int32_t>(kPrompt, 1));
    std::vector<uint8_t> saved(eng.state_bytes());
    eng.state_save(saved.data(), saved.size());

    kv_window_resets = 0;
    kv_window_fills.clear();
    eng.reset();
    require(kv_window_resets == 1 && kv_window_fills.size() == 1, "reset did not empty the MTP KV window");
    require(kv_window_fills[0].p0 == 0 && kv_window_fills[0].p1 == 0, "reset copied positions into the MTP KV window");
    require(pinned_host(kv_window_fills[0].layer.kp) && pinned_host(kv_window_fills[0].layer.vp), "MTP KV codes are not in host RAM");

    eng.state_restore(saved.data(), saved.size());
    require(kv_window_resets == 2 && kv_window_fills.size() == 2, "state_restore did not refill the MTP KV window");
    // The prompt's last row is still pending: the MTP layer has no K/V for it, so it must not be marked valid.
    require(kv_window_fills[1].p0 == kPrompt - 1 - kWin && kv_window_fills[1].p1 == kPrompt - 1,
            "state_restore refilled the wrong MTP positions");
    require(eng.mtp_round(tok, 100, false).drafted, "MTP stopped drafting after a restored state with host KV");
    saved.resize(eng.state_bytes());  // after an accepted draft two rows are pending
    eng.state_save(saved.data(), saved.size());
    yskn_q4::Q4StateHeader hd{};
    std::memcpy(&hd, saved.data(), sizeof hd);
    require(hd.mtp_pending == 2, "the test needs two pending MTP rows");
    eng.state_restore(saved.data(), saved.size());
    require(kv_window_fills.back().p0 == hd.pos - 2 - kWin && kv_window_fills.back().p1 == hd.pos - 2,
            "state_restore refilled a pending MTP position");
    require(eng.truncate(kPrompt - 3) && eng.position() == kPrompt - 3, "truncate failed with MTP and host KV");
    require(eng.mtp_round(tok, 100, false).drafted, "MTP stopped drafting after a rewind with host KV");
    watch_teardown();
  }
  yskn_mock_cuda::set_env("YSKN_Q4_KV_HOST", nullptr);
  yskn_mock_cuda::set_env("YSKN_Q4_MTP", nullptr);
  yskn_mock_cuda::on_read = nullptr;
  require(yskn_mock_cuda::total_live() == 0, "MTP engine with host KV leaked CUDA resources");
  reset();
  std::puts("Qwen4 MTP + KV host: reset, state_restore and truncate passed");
}

// MTP with the resizable expert cache, and with host KV on top: a verify round (2 rows, up to 16 experts) may fill the
// slots only while 32 of them are backed, as with a fixed cache, whatever the captured graphs saw before a resize.
void test_mtp_elastic_cache(const std::filesystem::path& dir, const char* kv_host) {
  using yskn_mock_cuda::set_env;
  reset(0, true);
  yskn_mock_cuda::on_read = choose_tokens;
  fake_vmm::enabled = true;
  set_env("YSKN_Q4_MTP", (dir / "mtp.yskn").string().c_str());
  set_env("YSKN_Q4_KV_HOST", kv_host);
  set_env("YSKN_Q4_HOST_EXPERT_LAYERS", "1");
  set_env("YSKN_Q4_EXPERT_CACHE_SLOTS", "16");
  set_env("YSKN_Q4_EXPERT_CACHE_MAX_SLOTS", "256");
  set_env("YSKN_Q4_EXPERT_CACHE_PREFILL", "1");
  {
    yskn_q4::EngineQwen4 eng((dir / "model.yq4").string(), (dir / "model.ple8").string(), 4096, true, "", 1);
    require(eng.has_mtp() && eng.elastic_expert_cache(), "MTP and the resizable cache did not load together");
    int32_t tok = eng.prefill(std::vector<int32_t>(2000, 1));
    // Rows of the resolve launches of one round, graphs on.
    const auto round = [&] {
      resolve_rows.clear();
      require(eng.mtp_round(tok, 100, /*use_graph=*/true).drafted, "MTP stopped drafting with the resizable cache");
      return std::count(resolve_rows.begin(), resolve_rows.end(), 2);
    };
    require(round() == 0, "a verify round filled a cache with 16 backed slots");
    eng.resize_expert_cache(200);
    require(round() == 1, "the verify graph was not captured again after the growth");
    eng.resize_expert_cache(16);
    require(round() == 0, "a verify round filled the cache after the shrink");
    eng.resize_expert_cache(32);
    require(round() == 1, "32 backed slots must let a verify round fill them");
    std::vector<uint8_t> saved(eng.state_bytes());
    eng.state_save(saved.data(), saved.size());
    eng.resize_expert_cache(16);
    eng.state_restore(saved.data(), saved.size());
    require(round() == 0, "a restored state brought back the old slot count");
    require(eng.truncate(eng.position() - 3), "truncate failed with MTP and the resizable cache");
    eng.resize_expert_cache(200);
    require(round() == 1, "a verify round did not fill the cache after a rewind and a growth");
    require(eng.expert_cache_slots() == 200 && eng.expert_cache_mapped_bytes() == fake_vmm::mapped_bytes(), "wrong mapping");
    watch_teardown();
  }
  for (const char* name : {"YSKN_Q4_MTP", "YSKN_Q4_KV_HOST", "YSKN_Q4_HOST_EXPERT_LAYERS", "YSKN_Q4_EXPERT_CACHE_SLOTS",
                           "YSKN_Q4_EXPERT_CACHE_MAX_SLOTS", "YSKN_Q4_EXPERT_CACHE_PREFILL"})
    set_env(name, nullptr);
  fake_vmm::enabled = false;
  yskn_mock_cuda::on_read = nullptr;
  require(yskn_mock_cuda::total_live() == 0 && fake_vmm::resident.empty() && fake_vmm::reserved.empty(),
          "MTP with the resizable cache leaked resources");
  reset();
  std::printf("Qwen4 MTP + elastic cache%s: shrink, growth, restore and truncate passed\n", kv_host ? " + KV host" : "");
}
}  // namespace

int main() {
  yskn_mock_cuda::error_cb = yskn_v2_last_error;
  // EngineQwen4 intentionally catches pinned PLE cudaHostAlloc OOM and falls back to NVMe mmap.
  yskn_mock_cuda::fail_drains = false;
  // Both are read once per process. Only a model with host expert layers forms a block; its first two blocks fail.
  yskn_mock_cuda::set_env("YSKN_Q4_PF_BLOCK", "1024");
  yskn_mock_cuda::set_env("YSKN_Q4_PF_BLOCK_FAULT", "2");
  yskn_mock_cuda::set_env("YSKN_Q4_HOST_EXPERT_LAYERS", nullptr);
  const auto build_dir = std::filesystem::current_path();
  const auto fixture_dir = yskn_mock_cuda::make_temp_dir("qwen4-fixtures");
  const auto dir_bf16 = fixture_dir / "q4_bf16";
  const auto dir_lno = fixture_dir / "q4_lnord";
  write_model_dir(dir_bf16, /*use_lnord_head=*/false);
  write_model_dir(dir_lno, /*use_lnord_head=*/true);
  const auto dir_host = fixture_dir / "q4_host_layer";
  write_host_layer_model_dir(dir_host);
  const auto dir_qsa = fixture_dir / "q4_qsa";
  write_model_dir(dir_qsa, /*use_lnord_head=*/false, /*qsa_layer=*/true);
  const auto dir_moe = fixture_dir / "q4_moe";
  write_model_dir(dir_moe, /*use_lnord_head=*/false, /*qsa_layer=*/false, /*moe_layer=*/true);

  test_open_and_faults(dir_bf16);
  test_open_and_faults(dir_lno);
  test_graphs_and_v2_abi(dir_bf16);
  test_half_done_block(dir_host);
  test_mtp_rows(fixture_dir / "q4_mtp");
  test_kv_host_window(dir_qsa);
  test_mtp_kv_host(fixture_dir / "q4_mtp");
  const auto dir_mtp_moe = fixture_dir / "q4_mtp_moe";
  write_mtp_fixture(dir_mtp_moe, /*moe_layer=*/true);
  test_mtp_elastic_cache(dir_mtp_moe, nullptr);
  test_mtp_elastic_cache(dir_mtp_moe, "window:1024");
  test_expert_cache_failures(dir_moe);

  std::filesystem::current_path(build_dir);
  std::filesystem::remove_all(fixture_dir);
  std::puts("EngineQwen4 failed open, upload_f16_as_tau RAII, graph capture, and v2 ABI passed");
}
