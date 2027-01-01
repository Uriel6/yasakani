// SPDX-License-Identifier: Apache-2.0
// Host bookkeeping for the resizable expert cache: slot arrays at fixed addresses, backed only up to the active slots.
#pragma once

#include "q4_kv_pages.hpp"  // Q4KvFatal

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace yskn_q4 {

// Device is Q4KvDevice (q4_kv_vmm.hpp) or a test double with the same five members.
template<class Device>
class Q4ElasticPools {
  struct Pool { uintptr_t base; size_t slot_bytes, reserved, mapped; };
  Device device_;
  const int capacity_;
  int slots_ = 0;
  size_t chunk_ = 0;
  std::vector<Pool> pools_;
  bool failed_ = false;

  size_t wanted(const Pool& p, int slots) const {
    return std::min(p.reserved, (size_t(slots) * p.slot_bytes + chunk_ - 1) / chunk_ * chunk_);
  }
  // Each chunk is one mapping, and an unmap has to cover whole mappings.
  void trim(Pool& p, size_t want) {
    while (p.mapped > want) {
      const size_t off = (p.mapped - 1) / chunk_ * chunk_;
      if (!device_.unmap(p.base + off, p.mapped - off)) {
        failed_ = true;
        throw std::runtime_error("CUDA expert cache unmap failed; reopen engine");
      }
      p.mapped = off;
    }
  }

 public:
  static constexpr size_t kChunk = size_t(16) << 20;

  Q4ElasticPools(int capacity, const std::vector<size_t>& slot_bytes, Device device)
      : device_(device), capacity_(capacity) {
    const size_t g = device_.granularity();
    if (capacity < 1 || slot_bytes.empty() || !g) throw std::invalid_argument("Invalid expert cache capacity");
    chunk_ = (kChunk + g - 1) / g * g;
    pools_.reserve(slot_bytes.size());
    try {
      for (size_t b : slot_bytes) {
        const size_t size = (size_t(capacity) * b + g - 1) / g * g;
        pools_.push_back({device_.reserve(size), b, size, 0});
      }
    } catch (...) {
      for (const auto& p : pools_) device_.release(p.base, p.reserved);
      throw;
    }
  }
  Q4ElasticPools(const Q4ElasticPools&) = delete;
  Q4ElasticPools& operator=(const Q4ElasticPools&) = delete;
  ~Q4ElasticPools() {
    for (auto& p : pools_) {
      while (p.mapped) {
        const size_t off = (p.mapped - 1) / chunk_ * chunk_;
        device_.unmap(p.base + off, p.mapped - off);
        p.mapped = off;
      }
      device_.release(p.base, p.reserved);
    }
  }

  void* base(size_t i) const { return reinterpret_cast<void*>(pools_.at(i).base); }
  int capacity() const { return capacity_; }
  int slots() const { return slots_; }
  size_t bytes() const {
    size_t n = 0;
    for (const auto& p : pools_) n += p.mapped;
    return n;
  }

  // Set for good by a failed unmap or map cleanup, or by an owner that no longer knows what its slot tables hold.
  void fail() { failed_ = true; }
  void require_usable() const {
    if (failed_) throw std::runtime_error("CUDA expert cache failed before; reopen engine");
  }

  // The caller has drained the streams, and before a shrink nothing may point at the slots being dropped.
  // A growth that does not fit leaves the previous pages and slot count.
  void resize(int slots) {
    require_usable();
    if (slots < 0 || slots > capacity_) throw std::invalid_argument("Invalid expert cache slot count");
    std::vector<size_t> previous;
    for (const auto& p : pools_) previous.push_back(p.mapped);
    try {
      for (auto& p : pools_) {
        const size_t want = wanted(p, slots);
        while (p.mapped < want) {
          const size_t n = std::min(chunk_, want - p.mapped);
          device_.map(p.base + p.mapped, n);
          p.mapped += n;
        }
      }
    } catch (const Q4KvFatal&) {
      failed_ = true;
      throw;
    } catch (...) {
      for (size_t i = 0; i < pools_.size(); ++i) {
        try {
          trim(pools_[i], previous[i]);
        } catch (const std::runtime_error&) {
          // trim has set failed_, so the next resize reports it; here the error that stopped the growth is the one to report.
        }
      }
      throw;
    }
    try {
      for (auto& p : pools_) trim(p, wanted(p, slots));
    } catch (...) {
      slots_ = std::min(slots_, slots);  // nothing below `slots` was unmapped, so every pool still backs these
      throw;
    }
    slots_ = slots;
  }
};

// Take the slots from `slots` on out of the cache tables: their experts go back to host RAM (`to_host(key)` restores the
// pointers) and a stamp of ~0 keeps the LRU, which takes the smallest one, from choosing them while any other slot is free.
template<class Owner, class Stamp, class Map, class ToHost>
void q4_xcache_drop_tail(int slots, Owner& owner, Stamp& stamp, Map& map, ToHost to_host) {
  for (size_t v = size_t(slots); v < owner.size(); ++v) {
    if (const int key = owner[v]; key >= 0) {
      map[size_t(key)] = -1;
      to_host(key);
    }
    owner[v] = -1;
    stamp[v] = ~0ull;
  }
}

}  // namespace yskn_q4
