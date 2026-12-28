// tests/core/conversation_arena_test.cpp - the RAM tier's reservation: whole or refused, the segments carved from it and
// given back, its resize and release, its figures, and the cache that reserves it (conversation_arena.hpp). The last
// part takes a small reservation from the real OS and reads its pages back from it.
#include "basalt/core/conversation_arena.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>   // QueryWorkingSetEx
#else
#include <sys/resource.h>
#endif

using namespace basalt::core;

namespace {

constexpr uint64_t MiB = 1ull << 20;

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

size_t round_page(uint64_t bytes) {
    const size_t page = basalt::platform::system_page_size();
    return (size_t) ((bytes + page - 1) / page * page);
}

// The OS's page lock, counted: every ask, what it gave, what it got back.
size_t lock_calls = 0, locked_bytes = 0, unlock_calls = 0, unlocked_bytes = 0;
size_t lock_full(const void*, size_t bytes) { ++lock_calls; locked_bytes += bytes; return bytes; }
size_t lock_none(const void*, size_t) { ++lock_calls; return 0; }
size_t lock_half(const void*, size_t bytes) { ++lock_calls; locked_bytes += bytes / 2; return bytes / 2; }
void unlock_count(const void*, size_t bytes) {
    ++unlock_calls;
    unlocked_bytes += bytes;
    locked_bytes -= std::min(locked_bytes, bytes);
}
const HostRangeLock kFullLock{lock_full, unlock_count}, kNoLock{lock_none, unlock_count},
    kHalfLock{lock_half, unlock_count};

// The OS's regions, counted, with a refusal to order: small real regions, so a segment carved from them is real memory.
struct StandIn {
    int fail_at = 0;        // the Nth region asked for is refused (0: none)
    bool nonpageable = false;
    int taken = 0, dropped = 0, refused = 0;
};
StandIn os;
bool standin_take(uint64_t bytes, void*& base, bool& nonpageable, std::string& note) {
    if (os.fail_at && os.taken + os.refused + 1 == os.fail_at) {
        ++os.refused;
        base = nullptr;
        note = "the stand-in OS refuses the region";
        return false;
    }
    basalt::platform::RegionBacking got = basalt::platform::RegionBacking::NormalPages;
    void* mapping_base = nullptr;
    uint64_t mapping_bytes = 0;
    base = basalt::platform::alloc_region(bytes, got, note, "", 0, mapping_base, mapping_bytes);
    if (base == nullptr) {
        ++os.refused;
        return false;
    }
    basalt::platform::map_fresh(base, bytes);
    ++os.taken;
    nonpageable = os.nonpageable;
    return true;
}
void standin_drop(void* base, uint64_t bytes) {
    ++os.dropped;
    basalt::platform::free_region(base, bytes);
}
// Regions of 4 MiB: a few of them make a tier the tests can fill, evict from and resize in kilobytes of bookkeeping.
const ArenaSource kStandIn{4 * MiB, standin_take, standin_drop};
void reset_os(int fail_at = 0, bool nonpageable = false) {
    os.fail_at = fail_at;
    os.nonpageable = nonpageable;
    os.taken = os.dropped = os.refused = 0;
    lock_calls = locked_bytes = unlock_calls = unlocked_bytes = 0;
}

bool reserve_stand_in(uint64_t bytes, bool lock, const HostRangeLock& rl, std::string& note) {
    return ConversationArena::reserve(bytes, lock, kStandIn, rl, note);
}

/// The first byte of the buffer's first segment.
const uint8_t* data_of(const ConversationBuffer& b) {
    const uint8_t* p = nullptr;
    b.visit(0, 1, [&](const uint8_t* q, size_t, size_t) { p = q; return false; });
    return p;
}

bool ids_are(const SavedConversation& s, std::initializer_list<int32_t> ids) {
    return s.live.ids == std::vector<int32_t>(ids);
}

SavedConversation kv_image(std::initializer_list<int32_t> ids, size_t kv_bytes) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.state_a.resize(64, 7);
    ConversationKv layer;
    layer.k.resize(kv_bytes, 3);
    layer.v.resize(kv_bytes, 5);
    s.kv.push_back(std::move(layer));
    return s;
}

// ---- nothing reserved -------------------------------------------------------------------------------------------

int nothing_reserved() {
    std::string note;
    check(!ConversationArena::active(), "nothing is reserved at start");
    check(ConversationArena::backing() == ArenaBacking::None, "no backing at start");
    const ArenaFigures f = ConversationArena::figures();
    check(f.capacity == 0 && f.used == 0 && f.high_water == 0 && f.bypassed == 0, "no figures at start");
    check(ConversationArena::take(4096) == nullptr, "a segment finds nothing reserved");
    int local = 0;
    check(!ConversationArena::holds(&local), "no address is the reservation's");
    check(!ConversationArena::give(&local, sizeof local), "the OS's memory is not given to the reservation");
    check(ConversationArena::release(), "releasing nothing is fine");
    reset_os();
    check(ConversationArena::reserve(0, true, kStandIn, kFullLock, note), "0 reserves nothing");
    check(!ConversationArena::active() && os.taken == 0 && lock_calls == 0, "0 takes no memory and asks no lock");
    return 0;
}

// ---- segments come out of it -------------------------------------------------------------------------------------

int segments_from_it() {
    std::string note;
    reset_os();
    check(reserve_stand_in(4 * MiB, true, kFullLock, note), "a 4 MiB reservation with the lock");
    check(ConversationArena::active(), "reserved");
    check(ConversationArena::backing() == ArenaBacking::Locked, "page-locked backing");
    check(os.taken == 1 && lock_calls == 1 && locked_bytes == 4 * MiB, "one region, locked whole");
    ArenaFigures f = ConversationArena::figures();
    check(f.capacity == 4 * MiB && f.used == 0 && f.bypassed == 0, "the figures start at the capacity and nothing used");

    {
        ConversationBuffer a;
        a.resize(3 * MiB + 1000, 0xAB);
        uint8_t* pa = const_cast<uint8_t*>(data_of(a));
        check(pa != nullptr && ConversationArena::holds(pa), "the segment is the reservation's");
        f = ConversationArena::figures();
        check(f.used == round_page(3 * MiB + 1000), "its pages are what the reservation has handed out");
        check(f.high_water == f.used && f.bypassed == 0, "nothing went past the reservation");
        bool filled = true;
        a.visit(0, a.size(), [&](const uint8_t* p, size_t n, size_t) {
            for (size_t i = 0; i < n; ++i) filled = filled && p[i] == 0xAB;
            return true;
        });
        check(filled, "the reservation's memory is the segment's, written and read back");

        ConversationBuffer b;
        b.resize(2 * MiB, 1);
        check(!ConversationArena::holds(data_of(b)), "a segment past the reservation's room is not the reservation's");
        f = ConversationArena::figures();
        check(f.bypassed == 2 * MiB && f.used == round_page(3 * MiB + 1000), "what went past it is counted, and only that");

        check(ConversationArena::give(pa, 1), "the reservation's address is never the OS's to free, whatever bytes are named");
        check(ConversationArena::holds(pa) && ConversationArena::figures().used == round_page(3 * MiB + 1000),
              "but other bytes than it took do not give a segment back");
        check(ConversationArena::give(pa, 3 * MiB + 1000), "given back with its own bytes");
        check(!ConversationArena::holds(pa) && ConversationArena::figures().used == 0, "the room is the reservation's again");
        check(ConversationArena::give(pa, 3 * MiB + 1000), "its address again is still not the OS's to free");
        a = ConversationBuffer{};   // its allocator gives the segment back a third time: nothing reaches the OS
        check(ConversationArena::figures().used == 0, "still nothing used");
    }
    f = ConversationArena::figures();
    check(f.used == 0 && f.high_water == round_page(3 * MiB + 1000), "the high water is kept, the used is not");
    check(ConversationArena::release(), "released");
    check(os.taken == 1 && os.dropped == 1 && unlocked_bytes == 4 * MiB && locked_bytes == 0,
          "the region went back, its lock first");
    return 0;
}

// ---- freed segments rejoin their free neighbours ------------------------------------------------------------------

int coalesce_and_room() {
    std::string note;
    reset_os();
    check(reserve_stand_in(4 * MiB, false, kFullLock, note), "a 4 MiB reservation without the lock");
    check(ConversationArena::backing() == ArenaBacking::Committed && lock_calls == 0, "committed backing asks no lock");
    void* a = ConversationArena::take(1 * MiB);
    void* b = ConversationArena::take(2 * MiB);
    void* c = ConversationArena::take(1 * MiB);
    check(a && b && c, "three segments fill the reservation");
    check(ConversationArena::figures().used == 4 * MiB, "all of it handed out");
    check(ConversationArena::take(4096) == nullptr, "no page is left");
    check(ConversationArena::give(b, 2 * MiB), "the middle one back");
    check(ConversationArena::take(2 * MiB) == b, "a 2 MiB segment takes exactly the hole");
    check(ConversationArena::give(b, 2 * MiB), "the hole again");
    check(ConversationArena::take(3 * MiB) == nullptr, "a hole is not joined with a segment still out beside it");
    check(ConversationArena::give(a, 1 * MiB), "the first one back");
    void* joined = ConversationArena::take(3 * MiB);
    check(joined == a, "two free neighbours beside each other are one block again");
    check(ConversationArena::take(4096) == nullptr, "still nothing left");
    check(ConversationArena::give(joined, 3 * MiB) && ConversationArena::give(c, 1 * MiB), "both back");
    void* whole = ConversationArena::take(4 * MiB);
    check(whole == a, "and all of it together is the whole reservation");
    check(ConversationArena::give(whole, 4 * MiB) && ConversationArena::release(), "released");
    check(os.dropped == os.taken, "the region went back");
    return 0;
}

// ---- release: refused while a segment is out, clean after ----------------------------------------------------------

int release_lifecycle() {
    std::string note;
    reset_os();
    check(reserve_stand_in(4 * MiB, true, kFullLock, note), "reserved");
    ConversationBuffer a;
    a.resize(1 * MiB, 9);
    check(!ConversationArena::release(), "the reservation stays while a segment is out of it");
    check(ConversationArena::active() && ConversationArena::figures().capacity == 4 * MiB, "unchanged");
    check(os.dropped == 0 && unlock_calls == 0, "nothing was given back or unlocked");
    check(!ConversationArena::reserve(0, true, kStandIn, kFullLock, note), "0 does not release it under a segment either");
    check(ConversationArena::active(), "still reserved");
    check(!note.empty(), "and the refusal says why");
    a = ConversationBuffer{};
    check(ConversationArena::release(), "released once the segment is back");
    check(!ConversationArena::active() && os.dropped == 1 && unlocked_bytes == 4 * MiB, "region back, lock first");
    const ArenaFigures f = ConversationArena::figures();
    check(f.capacity == 0 && f.used == 0 && f.high_water == 0 && f.bypassed == 0 && f.backing == ArenaBacking::None,
          "a released reservation leaves no figures");
    check(ConversationArena::release(), "releasing again is fine");
    check(reserve_stand_in(4 * MiB, true, kFullLock, note), "reserved again");
    check(ConversationArena::reserve(0, true, kStandIn, kFullLock, note) && !ConversationArena::active(),
          "0 releases a reservation with nothing out of it");
    check(os.dropped == 2, "both regions went back in the end");
    return 0;
}

// ---- a refusal keeps nothing -------------------------------------------------------------------------------------

int refused_whole() {
    std::string note;
    reset_os();
    check(!reserve_stand_in(8 * MiB, true, kNoLock, note), "a lock that gives nothing refuses the reservation");
    check(note.find("page-locked 0 MiB") != std::string::npos, "the refusal says how little was locked");
    check(!ConversationArena::active(), "nothing is kept");
    check(os.taken == 1 && os.dropped == 1 && os.refused == 0, "the region made was given back");
    check(ConversationArena::figures().capacity == 0, "no figures");

    reset_os();
    check(!reserve_stand_in(8 * MiB, true, kHalfLock, note), "a half-locked region refuses the reservation");
    check(!ConversationArena::active() && os.taken == 1 && os.dropped == 1, "nothing kept, the region back");
    check(unlocked_bytes == 2 * MiB && locked_bytes == 0, "what the lock took of it, and only that, was unlocked");

    reset_os(/*fail_at=*/2);
    check(!reserve_stand_in(8 * MiB, true, kFullLock, note), "a second region the OS refuses refuses the whole");
    check(note.find("stand-in") != std::string::npos, "the OS's reason is the refusal's");
    check(!ConversationArena::active(), "nothing kept");
    check(os.taken == 1 && os.dropped == 1 && os.refused == 1, "the first region went back when the second was refused");
    check(locked_bytes == 0 && unlocked_bytes == 4 * MiB, "and its lock with it");

    reset_os();
    check(!ConversationArena::reserve(1ull << 50, true, kRegionSource, kMlockRange, note), "more than the host has is refused");
    check(note.find("asked for") != std::string::npos && note.find("to spare") != std::string::npos,
          "with what was asked and what there is");
    check(!ConversationArena::active(), "nothing kept, nothing taken");

    reset_os(0, /*nonpageable=*/true);
    check(reserve_stand_in(4 * MiB, true, kNoLock, note), "large pages need no lock");
    check(ConversationArena::backing() == ArenaBacking::LargePages && lock_calls == 0, "and say so");
    check(ConversationArena::release(), "released");
    return 0;
}

// ---- resize: more regions, fewer, or a refusal that leaves it as it was -----------------------------------------------

int resized() {
    std::string note;
    reset_os();
    check(reserve_stand_in(8 * MiB, true, kFullLock, note), "8 MiB in two regions");
    check(os.taken == 2 && locked_bytes == 8 * MiB, "two regions, both locked");
    check(ConversationArena::resize(12 * MiB, true, kStandIn, kFullLock, note), "grown to 12 MiB");
    check(os.taken == 3 && ConversationArena::figures().capacity == 12 * MiB && locked_bytes == 12 * MiB,
          "a third region after the last");

    void* a = ConversationArena::take(1 * MiB);
    check(a != nullptr, "a segment in the first region");
    check(ConversationArena::resize(8 * MiB, true, kStandIn, kFullLock, note), "shrunk to 8 MiB: the free third region goes");
    check(os.dropped == 1 && ConversationArena::figures().capacity == 8 * MiB, "one region back");
    check(ConversationArena::holds(a) && unlocked_bytes == 4 * MiB, "the segment stays, the region's lock went first");

    void* b = ConversationArena::take(3 * MiB);   // the first region has 3 MiB left: this one takes exactly that
    void* c = ConversationArena::take(4 * MiB);   // and this one the whole of the second
    check(b != nullptr && c != nullptr, "both regions in use");
    check(!ConversationArena::resize(4 * MiB, true, kStandIn, kFullLock, note),
          "a shrink past a region with a segment in it is refused");
    check(ConversationArena::figures().capacity == 8 * MiB && os.dropped == 1, "and changes nothing");
    check(!note.empty(), "the refusal says why");
    check(ConversationArena::give(c, 4 * MiB) && ConversationArena::resize(4 * MiB, true, kStandIn, kFullLock, note),
          "the same shrink goes once that region's segment is back");
    check(os.dropped == 2 && ConversationArena::figures().capacity == 4 * MiB, "the second region back");

    check(!ConversationArena::resize(2 * MiB, true, kStandIn, kFullLock, note), "a size that splits a region is refused");
    check(ConversationArena::figures().capacity == 4 * MiB, "unchanged");
    check(ConversationArena::resize(4 * MiB, true, kStandIn, kFullLock, note), "the same size is nothing to do");
    check(ConversationArena::resize(6 * MiB, true, kStandIn, kFullLock, note) && os.taken == 4, "grown by a 2 MiB region");
    check(ConversationArena::figures().capacity == 6 * MiB && ConversationArena::holds(a) && ConversationArena::holds(b),
          "with the segments where they were");
    check(ConversationArena::give(a, 1 * MiB) && ConversationArena::give(b, 3 * MiB), "the segments back");
    check(ConversationArena::resize(0, true, kStandIn, kFullLock, note), "0 releases it");
    check(!ConversationArena::active() && os.dropped == 4 && locked_bytes == 0, "every region back, every lock gone");

    reset_os(/*fail_at=*/3);   // a 12 MiB tier needs three regions; the third is refused
    check(reserve_stand_in(4 * MiB, true, kFullLock, note), "4 MiB to grow from");
    check(!ConversationArena::resize(12 * MiB, true, kStandIn, kFullLock, note), "a growth the OS refuses part-way is refused");
    check(ConversationArena::figures().capacity == 4 * MiB && ConversationArena::backing() == ArenaBacking::Locked,
          "the reservation is as it was");
    check(os.taken == 2 && os.dropped == 1 && os.refused == 1, "the region made for the growth went back");
    check(locked_bytes == 4 * MiB && unlocked_bytes == 4 * MiB, "with its lock, and the first region's kept");
    check(ConversationArena::release(), "released");
    return 0;
}

// ---- one reservation for the process: the same budget is never taken twice ---------------------------------------------

int never_twice() {
    std::string note;
    reset_os();
    check(reserve_stand_in(8 * MiB, true, kFullLock, note), "8 MiB");
    check(reserve_stand_in(12 * MiB, true, kFullLock, note), "asked again for 12 MiB");
    check(ConversationArena::figures().capacity == 12 * MiB && os.taken == 3, "it is 12 MiB in all, not 20");
    check(ConversationArena::take(5 * MiB) == nullptr, "a segment never spans two regions");
    void* one = ConversationArena::take(4 * MiB);
    check(one != nullptr && ConversationArena::give(one, 4 * MiB), "a region whole is one segment's");
    ConversationCache first(8 * MiB, 4), second(12 * MiB, 4);
    check(first.reserve_backing(true, kStandIn, kFullLock), "a tier of 8 MiB");
    check(ConversationArena::figures().capacity == 8 * MiB && os.taken == 3 && os.dropped == 1, "shrinks the one reservation");
    check(second.reserve_backing(true, kStandIn, kFullLock), "a tier of 12 MiB");
    check(ConversationArena::figures().capacity == 12 * MiB && os.taken == 4, "grows it back: one more region, not three");
    check(second.reserve_backing(true, kStandIn, kFullLock) && os.taken == 4, "asked again at the same size, nothing more");
    ConversationCache off(0, 4);
    check(off.reserve_backing(true, kStandIn, kFullLock) && !ConversationArena::active(), "a tier of 0 releases it");
    check(os.dropped == os.taken, "every region back");
    return 0;
}

// ---- the cache on the reservation ---------------------------------------------------------------------------------

int cache_tier() {
    std::string note;
    reset_os();
    ConversationBuffer before;   // taken before any reservation: the OS's memory, as every segment was without one
    before.resize(1 * MiB, 11);
    check(!ConversationArena::holds(data_of(before)), "it is not a reservation's");

    ConversationCache cache(8 * MiB, 4);
    cache.set_lock(&kFullLock, 1ull << 40);   // the per-park lock, generous: an ask would show in the counts
    check(cache.reserve_backing(true, kStandIn, kFullLock), "the tier's reservation");
    check(cache.enabled() && cache.refusal().empty(), "enabled with its memory");
    check(lock_calls == 2, "two regions locked once: no park has asked yet");

    check(cache.put(kv_image({1, 2, 3}, 3 * MiB)), "a park of 6 MiB");
    check(ConversationArena::figures().used == 6 * MiB, "its K/V is the reservation's");
    check(cache.locked_bytes() == 6 * MiB && lock_calls == 2,
          "counted as locked with no ask: it was locked since the reservation");
    check(cache.put(kv_image({4, 5}, 1 * MiB)), "a park of 2 MiB");
    check(cache.put(kv_image({6}, 1 * MiB)), "a third park evicts the first");
    check(cache.size() == 2 && ConversationArena::figures().used == 4 * MiB, "the first park's segments are the reservation's again");
    check(cache.locked_bytes() == 4 * MiB && unlock_calls == 0, "and its locked bytes left the count with no unlock");
    check(ids_are(cache.take(0), {4, 5}) && ids_are(cache.take(0), {6}), "the oldest left first");
    cache.clear();
    check(cache.locked_bytes() == 0 && ConversationArena::figures().used == 0, "clear hands every segment back");
    check(lock_calls == 2 && unlock_calls == 0, "the reservation's pages were never asked for per park, nor given to the OS");

    // A segment taken before the reservation is the OS's: the per-park lock asks for it, and counts it apart.
    SavedConversation mixed;
    mixed.live.ids = {7, 8};
    mixed.live.state_a.resize(64, 7);
    ConversationKv layer;
    layer.k = std::move(before);
    layer.v.resize(1 * MiB, 5);
    mixed.kv.push_back(std::move(layer));
    check(cache.put(std::move(mixed)), "a park of the OS's K and the reservation's V");
    check(lock_calls == 3 && cache.locked_bytes() == 2 * MiB, "one ask, for the OS's segment; both counted");
    check(ConversationArena::figures().used == 1 * MiB, "the reservation holds the V");
    check(ids_are(cache.take(0), {7, 8}), "taken again");
    check(lock_calls == 3 && unlock_calls == 1 && cache.locked_bytes() == 0, "one unlock: the OS's segment only");

    // Past the reservation's room a segment still gets memory, the OS's, and that is counted.
    ConversationBuffer held[2];
    for (ConversationBuffer& b : held) {
        b.resize(3 * MiB, 1);
        check(ConversationArena::holds(data_of(b)), "the first two are the reservation's");
    }
    ConversationBuffer past;
    past.resize(3 * MiB, 1);
    check(!ConversationArena::holds(data_of(past)) && ConversationArena::figures().bypassed == 3 * MiB,
          "the third, past the room, is the OS's memory, and counted");
    check(!ConversationArena::release(), "the reservation stays while its segments are out");
    past = ConversationBuffer{};
    held[0] = held[1] = ConversationBuffer{};
    check(ConversationArena::release(), "released once they are back");

    // A refused reservation turns the tier off: no park is taken, the refusal is there, and a later one turns it back on.
    reset_os();
    ConversationCache tier(8 * MiB, 4);
    check(!tier.reserve_backing(true, kStandIn, kNoLock), "the OS refuses");
    check(!tier.enabled() && !tier.refusal().empty(), "the tier is off, and says why");
    check(!tier.put(kv_image({9}, 1 * MiB)), "no park is taken");
    check(!ConversationArena::active() && os.taken == 1 && os.dropped == 1, "nothing kept");
    check(tier.reserve_backing(true, kStandIn, kFullLock) && tier.enabled() && tier.refusal().empty(), "on again later");
    check(tier.put(kv_image({9}, 1 * MiB)), "and it parks");
    tier.clear();
    check(ConversationArena::release(), "released");
    return 0;
}

// ---- the real OS, small -------------------------------------------------------------------------------------------

/// `want` where the locked-memory limit allows it, else what the limit leaves, else none.
uint64_t locked_bytes_to_ask(uint64_t want) {
#if defined(_WIN32)
    return want;
#else
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return want;
    if (rl.rlim_max == RLIM_INFINITY || rl.rlim_max >= want + 8 * MiB) return want;   // the soft limit is raised to the hard one
    const uint64_t half = rl.rlim_max / 2 / 4096 * 4096;
    return half >= 16 * 4096 ? half : 0;
#endif
}

#if defined(_WIN32)
/// The reservation's pages as the working set has them: all valid, and all locked when it was locked.
void page_states(const void* p, uint64_t bytes, bool& all_valid, bool& all_locked) {
    SYSTEM_INFO si {};
    GetSystemInfo(&si);
    const size_t page = si.dwPageSize, n = (size_t) (bytes / page);
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(n);
    for (size_t i = 0; i < n; ++i) info[i].VirtualAddress = (char*) const_cast<void*>(p) + i * page;
    all_valid = all_locked = false;
    if (!QueryWorkingSetEx(GetCurrentProcess(), info.data(), (DWORD) (n * sizeof info[0]))) return;
    size_t valid = 0, locked = 0;
    for (const auto& i : info) {
        valid += i.VirtualAttributes.Valid != 0;
        locked += i.VirtualAttributes.Locked != 0;
    }
    std::printf("  the reservation's pages: %zu of %zu valid, %zu locked\n", valid, n, locked);
    all_valid = valid == n;
    all_locked = locked == n;
}
bool hard_ws_min() {
    SIZE_T a = 0, b = 0;
    DWORD f = 0;
    return GetProcessWorkingSetSizeEx(GetCurrentProcess(), &a, &b, &f) && (f & QUOTA_LIMITS_HARDWS_MIN_ENABLE);
}
#endif

int real_os(uint64_t want) {
    std::string note;
    const uint64_t bytes = locked_bytes_to_ask(want);
    if (bytes == 0) {
        std::printf("a page-locked reservation: SKIPPED, the locked-memory limit allows none (raise ulimit -l)\n");
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ConversationArena::reserve(bytes, true, kRegionSource, kMlockRange, note);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("reserve %llu MiB, page-locked: %s in %.0f ms (%.1f GiB/s) (%s)\n",
                    (unsigned long long) (bytes >> 20), ok ? "ok" : "REFUSED", ms, (double) bytes / (1ull << 30) / (ms / 1000.0),
                    note.c_str());
        if (ok) {
            const ArenaBacking b = ConversationArena::backing();
            const bool locked = b == ArenaBacking::Locked;
            check(b == ArenaBacking::Locked || b == ArenaBacking::LargePages, "a reservation made with the lock is never pageable");
            // A segment never spans two regions (and none is larger than the 16 MiB the tier's segments come in): one
            // per region here, whole.
            const uint64_t chunk = kRegionSource.chunk;
            std::vector<std::pair<void*, uint64_t>> parts;
            for (uint64_t left = bytes; left > 0;) {
                const uint64_t n = std::min(left, chunk);
                void* part = ConversationArena::take(n);
                check(part != nullptr, "each region is one segment's, whole");
                check(basalt::platform::in_memory(part, n), "every page of it is in memory");
                parts.emplace_back(part, n);
                left -= n;
            }
            check(ConversationArena::figures().used == bytes, "the whole reservation handed out");
#if defined(_WIN32)
            bool valid = true, pages_locked = true;
            for (const auto& [part, n] : parts) {
                bool v = false, l = false;
                page_states(part, n, v, l);
                valid = valid && v;
                pages_locked = pages_locked && l;
            }
            check(valid, "every page resident");
            if (locked) check(pages_locked, "every page locked");
            check(hard_ws_min() == locked, "a locked reservation holds the hard working-set minimum, and only it does");
#endif
            for (auto it = parts.rbegin(); it != parts.rend(); ++it) check(ConversationArena::give(it->first, it->second), "given back");
            check(ConversationArena::release(), "released");
#if defined(_WIN32)
            if (locked) check(!hard_ws_min(), "released, the process's working-set minimum is its own again");
#endif
        } else {
            check(!ConversationArena::active() && ConversationArena::figures().capacity == 0, "a refused reservation keeps nothing");
            check(!note.empty(), "and says why");
        }
    }

    check(ConversationArena::reserve(16 * MiB, false, kRegionSource, kMlockRange, note), "16 MiB committed and written");
    const ArenaBacking committed = ConversationArena::backing();
    check(committed == ArenaBacking::Committed || committed == ArenaBacking::LargePages, "committed (or large pages): not called locked");
    void* p = ConversationArena::take(16 * MiB);
    check(p != nullptr && basalt::platform::in_memory(p, 16 * MiB), "its pages are there");
    check(ConversationArena::give(p, 16 * MiB) && ConversationArena::release(), "released");

    if (ConversationArena::reserve(16 * MiB, true, kRegionSource, kMlockRange, note)) {
        const char* how = ConversationArena::backing() == ArenaBacking::Locked ? "page-locked" : "large-page";
        std::printf("a segment of a real %s reservation\n", how);
        const size_t page = basalt::platform::system_page_size();
        ConversationBuffer buffer;
        buffer.resize(16 * MiB - page, 7);
        check(ConversationArena::holds(data_of(buffer)), "the segment is the reservation's");
        check(ConversationArena::figures().used == 16 * MiB - page, "the reservation's figures say so");
        std::vector<uint8_t> back(buffer.size());
        check(buffer.read(back.data(), 0, buffer.size()) && std::all_of(back.begin(), back.end(), [](uint8_t b) { return b == 7; }),
              "and it reads back what was written");
        check(!ConversationArena::release(), "not released under the segment");
        buffer = ConversationBuffer{};
        check(ConversationArena::release(), "released after it");
    } else {
        std::printf("a real page-locked reservation was refused here: %s\n", note.c_str());
        check(!ConversationArena::active(), "nothing kept");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // the real reservation's size in MiB: 64, or what was asked (a bigger run measures the rate at which a tier is made)
    const uint64_t want = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 64;
    int fail = nothing_reserved() | segments_from_it() | coalesce_and_room() | release_lifecycle() | refused_whole() |
               resized() | never_twice() | cache_tier() | real_os(want * MiB);
    std::printf("conversation_arena_test: %s (%d checks)\n", fail ? "FAILED" : "OK", checks);
    return fail;
}
