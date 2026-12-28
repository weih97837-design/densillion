// include/basalt/core/conversation_arena.hpp - the reservation a parked conversation's K/V segments are carved from.
//
// --conversation-cache-mib is a cap on what the RAM tier holds. Left to itself the tier takes each park's memory from
// the OS as it parks and locks what it can then: a cap, not a reservation, so the RAM is anyone's until a park takes
// it, and a park refused a lock stays pageable. The arena is the other way round: the tier's bytes are taken from the
// OS once, before the first park, and kept for the tier until it goes. A park then carves its segments from them.
#pragma once

#include "basalt/core/conversation_pool.hpp"
#include "basalt/platform/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

/// What keeps a reservation's pages for the engine, as the OS gave it.
enum class ArenaBacking {
    None,        ///< nothing is reserved
    Committed,   ///< committed and written, but pageable: under memory pressure the OS may still swap these pages out
    Locked,      ///< every page page-locked until the reservation goes
    LargePages,  ///< large pages, which the OS never pages out
};

/// A reservation's memory as the OS gives it, or a test's stand-in: one region per call, none larger than `chunk`
/// (0: any size), each handed out in address order and taken back through the same source.
struct ArenaSource {
    uint64_t chunk = 0;
    /// A committed region of `bytes`, every page written. `nonpageable` is true when the OS keeps it resident by itself
    /// (large pages). False, the reason in `note`, when it is refused: nothing is kept then.
    bool (*take)(uint64_t bytes, void*& base, bool& nonpageable, std::string& note);
    /// Takes a region back, its pages unlocked by the caller first.
    void (*drop)(void* base, uint64_t bytes);
};

/// The OS's regions through the platform: large pages where the machine gives them, else committed pages, a GiB at a time.
extern const ArenaSource kRegionSource;

struct ArenaFigures {
    uint64_t capacity = 0;    ///< the bytes reserved
    uint64_t used = 0;        ///< of them, in the segments handed out now
    uint64_t high_water = 0;  ///< the most handed out at once
    uint64_t bypassed = 0;    ///< bytes of segments that found the reservation full since it was made and took the OS's memory instead
    ArenaBacking backing = ArenaBacking::None;
};

/// The reserved host memory the conversation K/V segments are carved from: one for the process, so a second tier that
/// asks reserves again only grows or shrinks it and the same bytes are never taken twice. A reservation is whole
/// regions of at most the source's `chunk` (the last one smaller), each committed and written when it is made and, asked
/// so, page-locked; one the OS cannot give refuses the whole reservation, and nothing is kept. Segments come out of it
/// in address order and go back to it; one that finds no room is told so and its caller allocates as with no reservation.
/// The reservation outlives the tier's parks: they come and go, it stays until released or the process ends.
class ConversationArena {
public:
    static bool active();
    static ArenaBacking backing();
    static ArenaFigures figures();

    /// Reserves `bytes`: nothing when they are 0 (which releases a reservation). With `lock` every page is page-locked
    /// through `range_lock`, and a region the OS locks only in part refuses the reservation: a part-locked tier would
    /// call itself reserved while the OS pages out its tail. The machine is asked first for the RAM to spare, so a
    /// reservation the host cannot give is refused without taking any. `note` says why on a refusal, and what the OS
    /// gave on success. False: nothing is kept, whatever was held before stays as it was.
    static bool reserve(uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                        std::string& note);
    /// Grows it with more regions, or shrinks it by giving back the whole regions that lie beyond `bytes` in memory
    /// (the last any segment takes): a size that would split one, or that leaves a segment in a region going back, is
    /// refused; 0 releases it. False: the reservation is exactly as it was.
    static bool resize(uint64_t bytes, bool lock, const ArenaSource& source, const HostRangeLock& range_lock,
                       std::string& note);
    /// Gives the reservation back, every region unlocked. False, and it stays, while a segment is still out of it.
    static bool release();

    /// Whether `p` is a segment handed out of the reservation.
    static bool holds(const void* p);
    /// `bytes` for a segment, or nullptr when nothing is reserved or no room is left.
    static void* take(size_t bytes);
    /// A segment back. True whenever its bytes lie in the reservation (so they are never the caller's to give the OS),
    /// false when they do not.
    static bool give(void* p, size_t bytes) noexcept;
};

/// `take`, `give` and `holds` under the names the segment allocator and the cache's page-lock bookkeeping reach
/// without this header: conversation_buffer.hpp and conversation_cache.hpp stay as lean as they were.
void* conversation_arena_take(size_t bytes);
bool conversation_arena_give(void* p, size_t bytes) noexcept;
bool conversation_arena_holds(const void* p);

}  // namespace basalt::core
