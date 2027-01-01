// SPDX-License-Identifier: Apache-2.0
// Page backing of the resizable expert cache, checked against an independent model of the address space.
#include "../q4_elastic_pool.hpp"
#include <cstdio>
#include <map>
#include <new>

namespace {
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
constexpr size_t kMiB = size_t(1) << 20;

struct Memory {
  uintptr_t next = 1 << 24;
  std::map<uintptr_t, size_t> reserved, resident;
  int fail_after = -1;
  bool fail_unmap = false;
  int fail_unmap_after = -1;  // this many unmaps succeed, the following ones fail
  size_t bytes() const {
    size_t n = 0;
    for (const auto& r : resident) n += r.second;
    return n;
  }
  bool covers(uintptr_t p, size_t n) const {  // every byte of [p, p + n) is mapped
    while (n) {
      auto it = resident.upper_bound(p);
      if (it == resident.begin()) return false;
      --it;
      const size_t off = p - it->first;
      if (off >= it->second) return false;
      const size_t step = std::min(n, it->second - off);
      p += step;
      n -= step;
    }
    return true;
  }
};
struct Device {
  Memory& mem;
  size_t granularity() const { return 2 * kMiB; }
  uintptr_t reserve(size_t n) {
    require(n % granularity() == 0, "unaligned reservation");
    const auto p = mem.next;
    mem.next += n;
    mem.reserved.emplace(p, n);
    return p;
  }
  void release(uintptr_t p, size_t n) {
    require(mem.reserved.at(p) == n, "wrong address size");
    mem.reserved.erase(p);
  }
  void map(uintptr_t p, size_t n) {
    if (mem.fail_after == 0) throw std::bad_alloc();
    if (mem.fail_after > 0) --mem.fail_after;
    require(p % granularity() == 0 && n % granularity() == 0, "unaligned mapping");
    require(mem.resident.emplace(p, n).second, "overlapping mapping");
  }
  bool unmap(uintptr_t p, size_t n) {
    if (mem.fail_unmap || mem.fail_unmap_after == 0) return false;
    if (mem.fail_unmap_after > 0) --mem.fail_unmap_after;
    require(mem.resident.at(p) == n, "an unmap must cover exactly one mapping");
    mem.resident.erase(p);
    return true;
  }
};
using Pools = yskn_q4::Q4ElasticPools<Device>;

const std::vector<size_t> kSlot{600000, 310000};  // not page aligned, like the real matrices

void backed(const Pools& p, const Memory& m, int slots) {
  require(p.slots() == slots, "wrong slot count");
  for (size_t i = 0; i < kSlot.size(); ++i)
    require(m.covers(reinterpret_cast<uintptr_t>(p.base(i)), size_t(slots) * kSlot[i]), "an active slot is not backed");
  require(p.bytes() == m.bytes(), "wrong byte count");
}

template<class E, class F>
void throws(F f, const char* what) {
  try {
    f();
  } catch (const E&) {
    return;
  }
  throw std::runtime_error(what);
}

void resizes() {
  Memory m;
  {
    Pools p(2048, kSlot, Device{m});
    require(p.capacity() == 2048 && p.slots() == 0 && m.resident.empty(), "nothing is backed before the first resize");
    const void* b0 = p.base(0);
    const void* b1 = p.base(1);
    size_t at512 = 0;
    for (int slots : {512, 2048, 16, 777, 776, 2048, 512}) {
      p.resize(slots);
      backed(p, m, slots);
      if (slots == 512 && !at512) at512 = m.bytes();
    }
    require(m.bytes() == at512, "the same size must take the same memory");
    require(at512 < 512 * (kSlot[0] + kSlot[1]) + 2 * Pools::kChunk, "too much padding");
    require(p.base(0) == b0 && p.base(1) == b1, "addresses must never move");
  }
  require(m.resident.empty() && m.reserved.empty(), "leak");
}

void refused_growth() {
  Memory m;
  Pools p(2048, kSlot, Device{m});
  p.resize(512);
  const auto before = m.resident;
  for (int k : {0, 1, 30, 60}) {
    m.fail_after = k;
    throws<std::bad_alloc>([&] { p.resize(2048); }, "growth without memory must fail");
    require(m.resident == before, "a refused growth must leave the previous pages only");
    backed(p, m, 512);
  }
  m.fail_after = -1;
  p.resize(2048);
  backed(p, m, 2048);
}

void refused_growth_with_failed_rollback() {
  Memory m;
  Pools p(2048, kSlot, Device{m});
  p.resize(512);
  m.fail_after = 2;
  m.fail_unmap = true;
  throws<std::bad_alloc>([&] { p.resize(2048); }, "a failed rollback must not replace the out-of-memory error");
  backed(p, m, 512);
  m.fail_after = -1;
  m.fail_unmap = false;
  throws<std::runtime_error>([&] { p.resize(2048); }, "no resize after a failed unmap");
}

void bad_input() {
  Memory m;
  Pools p(64, kSlot, Device{m});
  p.resize(32);
  throws<std::invalid_argument>([&] { p.resize(65); }, "above capacity");
  throws<std::invalid_argument>([&] { p.resize(-1); }, "negative");
  backed(p, m, 32);
  throws<std::invalid_argument>([&] { Pools(0, kSlot, Device{m}); }, "zero capacity");
}

void failed_unmap() {
  Memory m;
  Pools p(2048, kSlot, Device{m});
  p.resize(2048);
  m.fail_unmap = true;
  throws<std::runtime_error>([&] { p.resize(512); }, "a failed unmap must be reported");
  m.fail_unmap = false;
  throws<std::runtime_error>([&] { p.resize(2048); }, "no resize after a failed unmap");
  require(p.slots() == 512, "a failed shrink must not claim the slots it was dropping");
}

// 2048 slots are 74 and 38 chunks: fail at the first unmap, inside the first pool, and on the second pool.
void partly_failed_unmap() {
  for (int unmaps : {0, 1, 44, 80}) {
    Memory m;
    Pools p(2048, kSlot, Device{m});
    p.resize(2048);
    m.fail_unmap_after = unmaps;
    throws<std::runtime_error>([&] { p.resize(512); }, "a failed unmap must be reported");
    backed(p, m, 512);
    m.fail_unmap_after = -1;
    throws<std::runtime_error>([&] { p.require_usable(); }, "the pools stay failed");
    throws<std::runtime_error>([&] { p.resize(512); }, "no resize after a failed unmap, not even to the same size");
  }
}

void given_up() {
  Memory m;
  Pools p(64, kSlot, Device{m});
  p.resize(32);
  p.require_usable();
  p.fail();
  throws<std::runtime_error>([&] { p.resize(64); }, "no resize once the owner gave up");
  backed(p, m, 32);
}

void tail_goes_back_to_host() {
  // 2 layers of 256 experts, 8 slots; slots 4..7 are dropped. Host pointers are numbers here.
  std::vector<int> map(512, -1), owner(8, -1), host(512), eptr(512);
  std::vector<unsigned long long> stamp{5, 6, 7, 8, 9, 0, 11, 12};
  for (int k = 0; k < 512; ++k) host[k] = eptr[k] = 1000 + k;
  const auto put = [&](int slot, int key) { owner[slot] = key; map[key] = slot; eptr[key] = slot; };
  put(0, 3); put(3, 300); put(4, 7); put(6, 511); put(7, 256);  // 1, 2 and 5 are empty
  yskn_q4::q4_xcache_drop_tail(4, owner, stamp, map, [&](int key) { eptr[key] = host[key]; });
  require(owner == std::vector<int>({3, -1, -1, 300, -1, -1, -1, -1}), "owner");
  const auto off = ~0ull;
  require(stamp == std::vector<unsigned long long>({5, 6, 7, 8, off, off, off, off}), "stamp");
  for (int k = 0; k < 512; ++k) {
    const int want = k == 3 ? 0 : k == 300 ? 3 : -1;
    require(map[k] == want, "map");
    require(eptr[k] == (want < 0 ? host[k] : want), "pointer");
  }
}
}  // namespace

int main() {
  try {
    resizes();
    refused_growth();
    refused_growth_with_failed_rollback();
    bad_input();
    failed_unmap();
    partly_failed_unmap();
    given_up();
    tail_goes_back_to_host();
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
  std::puts("q4_elastic_pool: ok");
  return 0;
}
