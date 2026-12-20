// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/capture_gate.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"   // what the layout rounds to (the device ranges are core::ElasticArray), and a host arena's mappings
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <utility>

namespace basalt::core {

namespace {
std::atomic<uint64_t> g_host_bytes{0};

// a host arena's backing changed by `bytes`: pinned memory counts it, and the promise shrinks by as much
void host_moved(int64_t bytes) {
    g_host_bytes += (uint64_t) bytes;
    basalt::platform::ram_promise(-bytes);
}

// the cards' reservoirs by device (set while a start makes its sessions, on its one thread)
std::vector<KvReservoir*>& card_reservoirs() {
    static std::vector<KvReservoir*> by_device;
    return by_device;
}
}  // namespace

void KvArena::set_card_reservoir(int device, KvReservoir* reservoir) {
    if (device < 0) return;
    std::vector<KvReservoir*>& r = card_reservoirs();
    if ((size_t) device >= r.size()) r.resize((size_t) device + 1, nullptr);
    r[(size_t) device] = reservoir;
}

namespace {
// the current device's reservoir, as set_card_reservoir left it (null: none)
KvReservoir* current_card_reservoir() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    return dev >= 0 && (size_t) dev < card_reservoirs().size() ? card_reservoirs()[(size_t) dev] : nullptr;
}
}  // namespace

uint64_t KvArena::host_bytes() { return g_host_bytes.load(); }

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (host_) {   // pinned system memory, mapped here (not an ElasticArray, which backs device memory)
        flat_ = false;
        if (!vmm::supported() || (gran_ = vmm::host_granularity()) == 0) {
            err = "KvArena: no host virtual memory management";
            return false;
        }
        reservoir_ = nullptr;
        pages_ = pages;
        page_cells_ = page_cells;
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            Array a;
            a.page_bytes = page_bytes[i];
            a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
            a.reserved = (a.page_bytes * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
            a.host = vmm::reserve(a.reserved);
            if (a.host == nullptr) {
                err = "KvArena: cannot reserve the address range of a KV store in RAM";
                close();
                return false;
            }
            arrays_.push_back(std::move(a));
            basalt::platform::ram_promise((int64_t) arrays_.back().reserved);
        }
        return true;
    }
    flat_ = !vmm::supported() || vmm::granularity() == 0;
    gran_ = map_granularity();
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        // a range the driver would not reserve is not allocated whole instead: the arena is elastic or it is not
        if (!a.range->open(a.reserved, why, 1) || a.range->plain() != flat_) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

bool KvArena::open_at(const std::vector<uint8_t*>& bases, const std::vector<uint64_t>& page_bytes, int64_t pages,
                      int64_t page_cells, std::string& err) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty() || bases.size() != page_bytes.size() ||
        std::find(page_bytes.begin(), page_bytes.end(), 0ull) != page_bytes.end()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (host_) { err = "KvArena: a host arena does not borrow a range"; return false; }
    flat_ = false;
    gran_ = vmm::supported() ? vmm::granularity() : 0;
    if (gran_ == 0) { err = "KvArena: a borrowed range needs virtual memory management"; return false; }
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        Array a;
        a.page_bytes = page_bytes[i];
        a.reserved = (page_bytes[i] * (uint64_t) pages + gran_ - 1) / gran_ * gran_;
        if (bases[i] == nullptr || (uint64_t) (uintptr_t) bases[i] % gran_ != 0) {
            err = "KvArena: a borrowed range does not start on a granule";
            close();
            return false;
        }
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        if (!a.range->open_at(bases[i], a.reserved, why, 1)) {
            err = "KvArena: " + why;
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    // the device-wide synchronize below must not meet another thread's graph capture
    const DeviceGate gate;
    if (!arrays_.empty()) basalt::core::device_sync();
    for (Array& a : arrays_) {
        if (a.host == nullptr) continue;
        // a host arena: the backing goes, and what was never backed is promised no more
        g_host_bytes -= a.mapped();
        basalt::platform::ram_promise(-(int64_t) (a.reserved - a.mapped()));
        for (const Extent& x : a.extents) vmm::unmap(a.host + x.off, x.bytes, x.handle);
        vmm::release_range(a.host, a.reserved);
    }
    arrays_.clear();   // each range gives its backing back (to the reservoir, the pages it took from it)
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::map_granularity() {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    return g != 0 ? g : 2ull << 20;   // a flat arena: the same rounding as a typical VMM granularity
}

uint64_t KvArena::array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                              uint64_t gran, int64_t cells) {
    const auto whole = [gran](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const int64_t want = cells > 0 ? cells + margin_cells : 0;
    const int64_t n = std::min<int64_t>(pages, (want + page_cells - 1) / page_cells);
    if (n == 0) return 0;
    return std::min(whole(page_bytes * (uint64_t) pages + tail_bytes), whole((uint64_t) n * page_bytes + tail_bytes));
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    return array_bytes(a.page_bytes, a.tail_bytes, pages_, page_cells_, margin_, gran_, cells);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

bool KvArena::releasable(int64_t cells) const {
    for (const Array& a : arrays_)
        if (!a.extents.empty() && a.extents.back().off >= need(a, cells)) return true;
    return false;
}

uint64_t KvArena::mapped_bytes() const {
    if (host_) return 0;   // (the counts are VRAM's)
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    if (host_) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    if (flat_ || host_) return 0;   // already backed, or no VRAM
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    // the zeroing below is on the legacy stream: no other thread may be capturing a graph meanwhile
    const DeviceGate gate;
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            if (host_) {   // pinned RAM the CPU reaches: mapped and zeroed here, with no stream work
                const unsigned long long h = vmm::map_host(a.host + at, end - at);
                if (h == 0) {
                    (void) cudaGetLastError();
                    recount();
                    err = "no pinned RAM for the KV store (" + std::to_string((end - at) >> 20) + " MiB wanted)";
                    return false;
                }
                a.extents.push_back({at, end - at, h});
                host_moved((int64_t) (end - at));
                std::memset(a.host + at, 0, (size_t) (end - at));
                continue;
            }
            uint8_t* const base = a.range->data();
            // the range backs [at, end) and zeroes it (a flat range is backed already: it is zeroed here)
            std::string why;
            if (!flat_ && !a.range->ensure(end, 0, why, nullptr, reservoir_)) {
                (void) cudaGetLastError();
                recount();
                if (!a.range->out_of_memory()) {
                    err = "backing new KV pages failed: " + why;
                    return false;
                }
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string((end - at) >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, end - at});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if ((flat_ && cudaMemset(base + at, 0, (size_t) (end - at)) != cudaSuccess) ||
                (have > 0 && basalt::core::device_copy(base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && basalt::core::device_sync() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    // the device-wide synchronizes below (and in ElasticArray::trim) must not meet another thread's graph capture
    const DeviceGate gate;
    bool synced = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        if (a.host != nullptr) {   // a host arena: its own mappings, given back from the top once the device is idle
            while (!a.extents.empty() && a.extents.back().off >= want) {
                if (!synced) {
                    if (basalt::core::device_sync() != cudaSuccess) {
                        err = std::string("the device failed before the KV store shrank: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    synced = true;
                }
                const Extent x = a.extents.back();
                if (!vmm::unmap(a.host + x.off, x.bytes, x.handle)) {
                    recount();
                    err = "the KV store did not shrink: the driver refused to release a mapping";
                    return false;
                }
                a.extents.pop_back();
                host_moved(-(int64_t) x.bytes);
            }
            continue;
        }
        // the cut: the start of the first mapping at or above `want`
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep == a.extents.size()) continue;
        const uint64_t cut = a.extents[keep].off;
        if (!flat_) {
            a.range->trim(cut, reservoir_);   // waits for the device first
            if (const uint64_t left = a.range->backed(); left > cut) {
                // the device failed or the driver kept a mapping: the mappings still backed stay counted, the last one cut
                // to what is left of it
                while (!a.extents.empty() && a.extents.back().off >= left) a.extents.pop_back();
                if (!a.extents.empty()) a.extents.back().bytes = left - a.extents.back().off;
                recount();
                err = "the KV pools did not shrink: the device failed, or the driver refused to release a mapping";
                return false;
            }
        }
        a.extents.resize(keep);
    }
    recount();
    return true;
}

uint64_t KvArena::unmap_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it) b += it->bytes;
    }
    return b;
}

}  // namespace basalt::core
