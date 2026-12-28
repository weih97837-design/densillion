// src/core/conversation_arena.cpp - the reservation the conversation K/V segments are carved from (conversation_arena.hpp).
#include "basalt/core/conversation_arena.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {

struct Chunk {
    uint64_t bytes = 0;
    bool nonpageable = false;   // large pages: the OS keeps them, there is nothing to lock
    bool locked = false;        // page-locked, to unlock before the region goes back
    ArenaSource source{0, nullptr, nullptr};  // the one that made it: the one that gives it back
    HostRangeLock lock{nullptr, nullptr};
};

struct Arena {
    std::mutex mu;
    std::map<uint8_t*, Chunk> chunks;        // the reservation's regions by base address, in address order
    std::map<uint8_t*, uint64_t> free;       // free blocks by start address, never across two regions
    std::map<uint8_t*, size_t> live;         // the segments handed out: their start, and the bytes each asked for
    ArenaBacking backing = ArenaBacking::None;
    uint64_t capacity = 0, used = 0, high_water = 0, bypassed = 0;
};

// Never destroyed: a segment may outlive static destruction, and its bytes go back here.
Arena& arena() {
    static Arena* a = new Arena;
    return *a;
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

ArenaBacking backing_of(const Arena& a) {
    if (a.chunks.empty()) return ArenaBacking::None;
    bool all_large = true, all_resident = true;
    for (const auto& [base, c] : a.chunks) {
        (void) base;
        all_large = all_large && c.nonpageable;
        all_resident = all_resident && (c.nonpageable || c.locked);
    }
    return all_large ? ArenaBacking::LargePages : all_resident ? ArenaBacking::Locked : ArenaBacking::Committed;
}

/// The region `p` falls in, or chunks.end().
std::map<uint8_t*, Chunk>::iterator chunk_at(Arena& a, const uint8_t* p) {
    auto it = a.chunks.upper_bound(const_cast<uint8_t*>(p));
    if (it == a.chunks.begin()) return a.chunks.end();
    --it;
    return p < it->first + it->second.bytes ? it : a.chunks.end();
}

/// The RAM the host can spare a reservation of `bytes`: false, `note` saying so, when the reading is known and
/// short. What stays free is the RAM guard's floor, and never less than the hard floor a running request needs: a
/// reservation does not take the last of a machine even with --ram-reserve-mib 0. No reading refuses nothing: the OS
/// then decides each region.
bool host_spares(uint64_t bytes, bool lock, std::string& note) {
    bool known = false;
    uint64_t spare = 0;
    const uint64_t keep = std::max(basalt::platform::ram_reserve(), basalt::platform::kRamHardFloor);
    basalt::platform::HostMemory hm;
    if (basalt::platform::host_available_memory(hm)) {
        known = true;
        spare = basalt::platform::ram_usable(hm, keep, lock);
    } else {
        spare = basalt::platform::ram_budget(&known, lock);
    }
    if (!known || bytes <= spare) return true;
    note = mib(bytes) + " asked for and " + mib(spare) + " of RAM to spare" +
           (hm.commit_short() ? basalt::platform::commit_headroom_note() : "");
    return false;
}

/// One region, written and (pageable, and asked so) page-locked whole. False, the region given back, when the OS or
/// the lock refuses: what the lock took of it is unlocked first, so nothing of a refused region is kept.
bool make_chunk(uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                uint8_t*& base, Chunk& c, std::string& note) {
    base = nullptr;
    c = Chunk{};
    c.bytes = bytes;
    c.source = source;
    c.lock = range_lock;
    void* p = nullptr;
    if (!source.take(bytes, p, c.nonpageable, note)) return false;
    base = static_cast<uint8_t*>(p);
    if (c.nonpageable || !lock) return true;
    const size_t got = range_lock.lock(base, bytes);
    if (got == bytes) {
        c.locked = true;
        return true;
    }
    if (got) range_lock.unlock(base, got);
    source.drop(base, bytes);
    base = nullptr;
    note = "the OS page-locked " + mib(got) + " of a " + mib(bytes) + " region and refused the rest";
    return false;
}

/// Gives whole regions back, each unlocked first, with their free blocks.
void drop_chunks(Arena& a, std::map<uint8_t*, Chunk>::iterator first, std::map<uint8_t*, Chunk>::iterator last) {
    for (auto it = first; it != last;) {
        uint8_t* base = it->first;
        const Chunk c = it->second;
        it = a.chunks.erase(it);
        a.free.erase(a.free.lower_bound(base), a.free.lower_bound(base + c.bytes));
        if (c.locked) c.lock.unlock(base, c.bytes);
        c.source.drop(base, c.bytes);
    }
}

bool release_locked(Arena& a, std::string& note) {
    if (a.backing == ArenaBacking::None) return true;
    if (!a.live.empty()) {
        note = mib(a.used) + " of the reservation is still in parked conversations";
        return false;
    }
    drop_chunks(a, a.chunks.begin(), a.chunks.end());
    a.free.clear();
    a.backing = ArenaBacking::None;
    a.capacity = a.used = a.high_water = a.bypassed = 0;
    return true;
}

/// More regions, `bytes` in all. A refusal gives the new regions back and leaves what was held as it was:
/// nothing is booked until every region is made, and what the booking cannot take is given back too.
bool grow_locked(Arena& a, uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                 std::string& note) {
    if (!host_spares(bytes - a.capacity, lock, note)) return false;
    std::vector<std::pair<uint8_t*, Chunk>> made;
    const auto give_back = [&] {
        for (auto it = made.rbegin(); it != made.rend(); ++it) {
            if (it->second.locked) it->second.lock.unlock(it->first, it->second.bytes);
            it->second.source.drop(it->first, it->second.bytes);
        }
    };
    for (uint64_t left = bytes - a.capacity; left > 0;) {
        const uint64_t n = source.chunk ? std::min(left, source.chunk) : left;
        uint8_t* base = nullptr;
        Chunk c;
        if (!make_chunk(n, lock, source, range_lock, base, c, note)) {
            give_back();
            return false;
        }
        try {
            made.emplace_back(base, c);
        } catch (const std::bad_alloc&) {
            if (c.locked) c.lock.unlock(base, c.bytes);
            c.source.drop(base, c.bytes);
            give_back();
            note = "out of memory booking the regions";
            return false;
        }
        left -= n;
    }
    try {
        for (const auto& [base, c] : made) {
            a.free.emplace(base, c.bytes);
            a.chunks.emplace(base, c);
        }
    } catch (const std::bad_alloc&) {
        for (const auto& [base, c] : made) a.free.erase(base), a.chunks.erase(base);
        give_back();
        note = "out of memory booking the regions";
        return false;
    }
    a.capacity = bytes;
    a.backing = backing_of(a);
    return true;
}

/// The whole regions that lie beyond `bytes` in memory go back: `bytes` may not split one, and none going back may
/// hold a segment.
bool shrink_locked(Arena& a, uint64_t bytes, std::string& note) {
    uint64_t kept = 0;
    auto first = a.chunks.end();
    for (auto it = a.chunks.begin(); it != a.chunks.end(); ++it) {
        if (kept + it->second.bytes <= bytes) {
            kept += it->second.bytes;
            continue;
        }
        if (kept != bytes) {
            note = mib(bytes) + " would split the region that ends at " + mib(kept + it->second.bytes);
            return false;
        }
        first = it;
        break;
    }
    if (first == a.chunks.end()) return true;
    for (auto it = first; it != a.chunks.end(); ++it) {
        const auto segment = a.live.lower_bound(it->first);
        if (segment != a.live.end() && segment->first < it->first + it->second.bytes) {
            note = "a parked conversation is in the regions beyond " + mib(bytes);
            return false;
        }
    }
    drop_chunks(a, first, a.chunks.end());
    a.capacity = bytes;
    a.backing = backing_of(a);
    return true;
}

/// A reservation of `bytes` where one may already be: nothing when they are 0, more regions or fewer, as the size asks.
bool resize_locked(Arena& a, uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                   std::string& note) {
    if (a.backing == ArenaBacking::None) return bytes == 0 || grow_locked(a, bytes, lock, source, range_lock, note);
    if (bytes == 0) return release_locked(a, note);
    if (bytes > a.capacity) return grow_locked(a, bytes, lock, source, range_lock, note);
    if (bytes < a.capacity) return shrink_locked(a, bytes, note);
    return true;
}

// alloc_region's regions by base address, each with the length it was mapped with: what free_region releases.
std::map<void*, uint64_t>& region_mappings() {
    static std::map<void*, uint64_t>* m = new std::map<void*, uint64_t>;
    return *m;
}

bool region_take(uint64_t bytes, void*& base, bool& nonpageable, std::string& note) {
    basalt::platform::RegionBacking got = basalt::platform::RegionBacking::NormalPages;
    void* mapping_base = nullptr;
    uint64_t mapping_bytes = 0;
    base = basalt::platform::alloc_region(bytes, got, note, "", 0, mapping_base, mapping_bytes);
    if (base == nullptr) return false;
    nonpageable = got == basalt::platform::RegionBacking::LargePages;
    if (!nonpageable) basalt::platform::map_fresh(base, bytes);   // every page exists before it is locked or handed out
    try {
        region_mappings()[base] = mapping_bytes;
    } catch (const std::bad_alloc&) {
        basalt::platform::free_region(mapping_base, mapping_bytes);
        base = nullptr;
        note = "out of memory booking the region";
        return false;
    }
    return true;
}

void region_drop(void* base, uint64_t bytes) {
    auto& mappings = region_mappings();
    const auto it = mappings.find(base);
    const uint64_t mapped = it != mappings.end() ? it->second : bytes;
    if (it != mappings.end()) mappings.erase(it);
    basalt::platform::free_region(base, mapped);
}

}  // namespace

const ArenaSource kRegionSource = {1ull << 30, region_take, region_drop};

void* conversation_arena_take(size_t bytes) { return ConversationArena::take(bytes); }
bool conversation_arena_give(void* p, size_t bytes) noexcept { return ConversationArena::give(p, bytes); }
bool conversation_arena_holds(const void* p) { return ConversationArena::holds(p); }

bool ConversationArena::active() {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return a.backing != ArenaBacking::None;
}

ArenaBacking ConversationArena::backing() {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return a.backing;
}

ArenaFigures ConversationArena::figures() {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return {a.capacity, a.used, a.high_water, a.bypassed, a.backing};
}

bool ConversationArena::reserve(uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                                std::string& note) {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return resize_locked(a, bytes, lock, source, range_lock, note);
}

bool ConversationArena::resize(uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                               std::string& note) {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return resize_locked(a, bytes, lock, source, range_lock, note);
}

bool ConversationArena::release() {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    std::string note;
    return release_locked(a, note);
}

bool ConversationArena::holds(const void* p) {
    Arena& a = arena();
    std::lock_guard<std::mutex> lk(a.mu);
    return p != nullptr && a.live.count(reinterpret_cast<uint8_t*>(const_cast<void*>(p))) != 0;
}

void* ConversationArena::take(size_t bytes) {
    Arena& a = arena();
    if (bytes == 0) return nullptr;
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.backing == ArenaBacking::None) return nullptr;
    const size_t page = basalt::platform::system_page_size();
    if (page == 0 || bytes > SIZE_MAX - (page - 1)) return nullptr;
    // A block that will ask for huge pages starts on one, so the hint covers it whole.
    const size_t align = bytes >= (size_t(2) << 20) && basalt::platform::hugepages_on_request() ? size_t(2) << 20 : page;
    const size_t block = (bytes + page - 1) / page * page;
    for (auto it = a.free.begin(); it != a.free.end(); ++it) {
        uint8_t* const start = it->first;
        const uintptr_t base = reinterpret_cast<uintptr_t>(start), end = base + it->second;
        const uintptr_t at = (base + align - 1) & ~(uintptr_t) (align - 1);
        if (at > end || block > end - at) continue;
        uint8_t* const p = reinterpret_cast<uint8_t*>(at);
        a.free.erase(it);
        try {
            // the room before and after the block stays free; the block itself is the segment's
            if (at != base) a.free.emplace(start, at - base);
            if (at + block != end) a.free.emplace(p + block, end - (at + block));
            a.live.emplace(p, bytes);
        } catch (const std::bad_alloc&) {
            // the bytes are the reservation's but off its map until the reservation is released; nothing unsafe is left
            a.bypassed += bytes;
            return nullptr;
        }
        a.used += block;
        a.high_water = std::max(a.high_water, a.used);
        return p;
    }
    a.bypassed += bytes;
    return nullptr;
}

bool ConversationArena::give(void* p, size_t bytes) noexcept {
    Arena& a = arena();
    if (p == nullptr) return false;
    std::lock_guard<std::mutex> lk(a.mu);
    uint8_t* const start = static_cast<uint8_t*>(p);
    const auto it = a.live.find(start);
    if (it == a.live.end() || it->second != bytes) {
        // inside the reservation but not a segment of its bookkeeping: never the caller's to give the OS
        return chunk_at(a, start) != a.chunks.end();
    }
    const size_t page = basalt::platform::system_page_size();
    const uint64_t block = ((uint64_t) bytes + page - 1) / page * page;
    a.live.erase(it);
    a.used -= block;
    // Joined with the free neighbours inside the same region: two regions may sit beside each other in memory.
    uint8_t* lo = start;
    uint8_t* hi = start + block;
    const auto chunk = chunk_at(a, start);
    const auto next = a.free.lower_bound(hi);
    if (next != a.free.end() && next->first == hi && chunk_at(a, next->first) == chunk) hi += next->second;
    auto prev = a.free.lower_bound(lo);
    if (prev != a.free.begin()) {
        --prev;
        if (prev->first + prev->second == lo && chunk_at(a, prev->first) == chunk) lo = prev->first;
    }
    try {
        a.free[lo] = (uint64_t) (hi - lo);   // a merged neighbour's entry grows in place; else this is a new one
    } catch (...) {
        return true;   // the bytes are the reservation's again but off its map until it is released: nothing unsafe is left
    }
    if (hi != start + block) a.free.erase(start + block);   // the neighbour after: its entry is the joined one now
    return true;
}

}  // namespace basalt::core
