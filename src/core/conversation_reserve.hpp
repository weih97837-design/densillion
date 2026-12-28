// src/core/conversation_reserve.hpp - the conversation store's reserved container, the file layer under its
// multi-file layout.
//
// One versioned file in the store directory's shared folder holds the store's conversation images at fixed
// ranges, so the disk tier's bytes are pinned to the drive in one piece: the volume sets the storage aside when
// the container opens, a write spends ranges of it instead of asking the volume for more, and the space is
// already there at the moment of the write.  The container sits beside the old layout (a listing of the
// directory never meets it) and the store keeps writing plain files beside it until its entries name regions
// here.
//
// Layout, in blocks of 4096 bytes: two superblock slots, two copies of the table of records, then the payload
// area.  A commit writes the table copy the live superblock does not name, then a superblock that names it and
// carries the next sequence number, each flushed before the next goes out: an interruption at any point leaves
// the previous superblock and its table as the truth, and an image whose record never landed is free space with
// orphan bytes in it, not a half-kept one.  A record is [first block, block count, tag], the tag a name's hash
// the store's index matches against.
#pragma once

#include "basalt/platform/file.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// The block every region and the container's own tables keep to (the format's alignment).
inline constexpr uint32_t kReserveBlock = 4096;

/// The store directory's container file and its locks, in the shared folder beside the locks (a listing of the
/// directory's files never meets them).  The name carries the format's version: a v2 container is another file,
/// and a v1 file means nothing to it.  The holder lock is taken for the container's whole life: one process
/// owns the container, and a second one that wants it fails outright (its reservation fails) rather than share
/// the table - ranges are handed out only by the holder.
inline constexpr const char* kReserveContainerName = ".shared/reserve-v1";
inline constexpr const char* kReserveLockName = ".shared/reserve-lock";
inline constexpr const char* kReserveHolderName = ".shared/reserve-holder";

/// Whether the store's reserved container is in use.
enum class ReserveState {
    Off,       ///< not in use: never opened, or the volume cannot hold a reservation or even account one
    Reserved,  ///< open, and the volume holds every byte of the container (verified at open)
    Failed,    ///< asked for and refused: `open()`'s `why` says what failed
};

class ConversationReserve {
public:
    /// A range of the container: `off` from the file's start, block-aligned, and the bytes it covers, at least
    /// the image written there (a write's own answer names its exact size).
    struct Range {
        uint64_t off = 0, bytes = 0;
    };

    ConversationReserve() = default;
    ~ConversationReserve() { close(); }
    ConversationReserve(const ConversationReserve&) = delete;
    ConversationReserve& operator=(const ConversationReserve&) = delete;

    /// Opens `dir`'s container, taking the holder lock for this process's whole use of it (a second process
    /// that wants the same container fails outright), and creating it under the shared lock when missing and
    /// pinning `want_bytes` of the volume for it then; an open of an existing one keeps the size it was created
    /// with (no resize: nothing in it moves).  False with `why` and the state Off or Failed when the container
    /// cannot be used - the holder is another process, the volume cannot hold or verify the reservation, too
    /// little free room to keep the store's floor free, or a file of another version or a broken one.  A caller
    /// that asked for the container treats that as its reservation failed: it never falls back to plain files
    /// while saying the reserve is on.
    bool open(const std::string& dir, uint64_t want_bytes, std::string& why);

    /// Marks [a region of at least `bytes`, block-aligned] as holding an image tagged `tag`, written `mtime`
    /// (the clock list_files gives: the record's age after a restart): where it is in `out`.  The record stays
    /// this process's own until commit() lands it.  False when the payload area has no room left for it (or
    /// holds no room for one more record).
    bool alloc(uint64_t bytes, uint64_t tag, int64_t mtime, Range& out, std::string& why);

    /// Gives a range alloc() handed out back (its record goes; the bytes stay until a later write covers them).
    /// The caller commits to land the giving back; an uncommitted give-back is forgotten at close, and the
    /// record stands again after a restart, so a crash never reclaims a place whose image may still be read.
    void free(const Range& r);

    /// Lands this process's records (allocs and frees since the last one) in the container's table: the other
    /// processes' committed records are read again under the shared lock first, and a location this process
    /// also holds — or has freed — keeps this process's view of it.  False with `why` when the table could not
    /// be written.
    bool commit(std::string& why);

    ReserveState state() const { return state_; }
    /// The bytes the volume was verified to hold for the container (its whole size); 0 when Off.
    uint64_t held_bytes() const { return file_bytes_; }
    /// The ranges the volume reported for the container at open, ascending; empty where it cannot report.
    const std::vector<basalt::platform::AllocatedRange>& held_ranges() const { return ranges_; }
    /// The payload bytes the committed and uncommitted records together hold.
    uint64_t used_bytes() const;
    /// The payload bytes the container offers its records (the reserved span less its own tables).
    uint64_t payload_bytes() const { return payload_blocks_ * (uint64_t) kReserveBlock; }
    /// The directory the container was opened in, with no trailing separator; empty when closed.
    const std::string& dir() const { return dir_; }
    /// Every record, oldest placement first as the table holds them: where it is (bytes from the file's
    /// start), what it covers, its tag, and its placement time.  Under the caller's own serialisation (the
    /// store's locks; the container holds none of its own for reads).
    void each_record(const std::function<void(uint64_t off, uint64_t bytes, uint64_t tag, int64_t mtime)>& f) const;
    /// The descriptor every region is read and written through, at its offset from the file's start.
    int fd() const { return fd_; }
    void close();

private:
    struct Record {
        uint64_t first_block = 0, n_blocks = 0, tag = 0;
        int64_t mtime = 0;
    };

    /// The records on disk, read again under the shared lock: 1 when a committed container read, 0 when the
    /// file holds no committed one yet (a fresh file, or one a crashed create left), -1 with `why` when what is
    /// there cannot be trusted.
    int load_locked(std::string& why);
    /// Lands `records_` as the next table copy and superblock; the shared lock is the caller's.
    bool write_table_locked(std::string& why);
    /// Whether `rec` fits the payload area and no record holds a block of it.
    bool fits_locked(const Record& rec) const;
    /// The table copy `seq` names.
    static uint64_t super_slot_of(uint64_t seq) { return (seq - 1) % 2; }

    std::string path_;
    int fd_ = -1;
    ReserveState state_ = ReserveState::Off;
    uint64_t file_bytes_ = 0, blocks_ = 0, payload_block_ = 0, payload_blocks_ = 0;
    uint64_t toc_bytes_ = 0, records_max_ = 0, seq_ = 0, toc_slot_ = 0;
    std::vector<Record> records_;   ///< by first block, ascending
    std::vector<uint64_t> dropped_;  ///< first blocks this process freed since its last commit (the merge may
                                     ///< not resurrect a record the disk still holds for one of them)
    std::vector<basalt::platform::AllocatedRange> ranges_;
    std::string dir_;               ///< the store directory the container lives in
    std::string lock_path_;         ///< the commit lock, in the store directory's shared folder
    basalt::platform::FileLock holder_;   ///< the whole-life holder lock: one process owns the container
};

}  // namespace basalt::core
