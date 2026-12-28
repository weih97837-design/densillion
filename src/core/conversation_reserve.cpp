// src/core/conversation_reserve.cpp - the conversation store's reserved container: opening it (the volume pins
// the bytes, the ranges are verified), the records' first-fit allocator, and the two-copy table commits land
// under the shared lock.
#include "conversation_reserve.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {

namespace {

constexpr char kReserveMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'R', 'S'};
constexpr uint32_t kReserveFormat = 1;
constexpr uint64_t kReserveRecordsMax = 65536;   // table slots; a block a record at least means it always fits
constexpr uint64_t kReserveLockWaitMs = 10000;   // as the directory lock: one holder that stays costs a commit
constexpr int kReserveSeedSuper = 23;
constexpr int kReserveSeedTable = 19;

// A block record as the table holds it: [first block, block count, tag], and when it was placed.
struct TableRecord {
    uint64_t first_block = 0, n_blocks = 0, tag = 0;
    int64_t mtime = 0;
};
static_assert(sizeof(TableRecord) == 32, "a fixed table record");

// The superblock: which table copy is live and what the container's shape is.
struct Super {
    char magic[8];
    uint32_t version, block_bytes;
    uint64_t file_bytes, blocks, toc_blocks, payload_block, records, seq, toc_slot, toc_hash, super_hash;
};
static_assert(sizeof(Super) <= kReserveBlock, "the superblock fits its block");

uint64_t records_max_of(uint64_t blocks) { return std::min(blocks, kReserveRecordsMax); }

uint64_t toc_blocks_of(uint64_t records_max) {
    return align_up(records_max * sizeof(TableRecord), kReserveBlock) / kReserveBlock;
}

// After both superblocks and both table copies.
uint64_t payload_block_of(uint64_t toc_blocks) { return 2 + 2 * toc_blocks; }

uint64_t toc_bytes_of(uint64_t records_max) { return records_max * sizeof(TableRecord); }

bool super_valid(const Super& s, uint64_t file_bytes) {
    if (std::memcmp(s.magic, kReserveMagic, sizeof kReserveMagic) != 0 || s.version != kReserveFormat ||
        s.block_bytes != kReserveBlock || s.file_bytes != file_bytes || s.blocks != file_bytes / kReserveBlock ||
        s.toc_slot > 1 || s.records > kReserveRecordsMax || s.seq == 0)
        return false;
    const uint64_t records_max = records_max_of(s.blocks), toc_blocks = toc_blocks_of(records_max);
    if (s.toc_blocks != toc_blocks || s.payload_block != payload_block_of(toc_blocks) ||
        s.payload_block >= s.blocks || s.records > records_max)
        return false;
    Super z = s;
    z.super_hash = 0;
    return conversation_store_hash(&z, sizeof z, kReserveSeedSuper) == s.super_hash;
}

// The container file's own size, from the file system; 0 when it cannot be asked (a container is never created
// empty).
uint64_t file_size_of(const std::string& path) {
    uint64_t bytes = 0;
    return basalt::platform::file_size(path, bytes) ? bytes : 0;
}

}  // namespace

uint64_t ConversationReserve::used_bytes() const {
    uint64_t n = 0;
    for (const Record& r : records_) n += r.n_blocks * kReserveBlock;
    return n;
}

bool ConversationReserve::fits_locked(const Record& rec) const {
    if (rec.first_block < payload_block_ || rec.n_blocks == 0 || rec.first_block + rec.n_blocks > blocks_)
        return false;
    uint64_t at = payload_block_;
    for (const Record& r : records_) {   // by first block, ascending: nothing reaches into its neighbour
        if (r.first_block < at) return false;
        if (r.first_block < rec.first_block + rec.n_blocks && rec.first_block < r.first_block + r.n_blocks)
            return false;
        at = r.first_block + r.n_blocks;
    }
    return true;
}

bool ConversationReserve::open(const std::string& dir, uint64_t want_bytes, std::string& why) {
    close();
    why.clear();
    const auto refuse = [&](const std::string& reason) {
        close();
        state_ = ReserveState::Failed;   // close() puts the state back to off; the refusal is the answer here
        why = reason;
        basalt::log::warn("basalt serve", "conversation cache: reserve container refused: %s", why.c_str());
        return false;
    };
    const std::string shared = dir + "/.shared";
    if (!basalt::platform::make_dirs(shared)) return refuse("cannot make " + shared);
    path_ = dir + "/" + kReserveContainerName;
    lock_path_ = dir + "/" + kReserveLockName;
    dir_ = dir;
    // the holder lock, for this process's whole use of the container: ranges are handed out only by the
    // holder, so a second process that wants it fails here rather than double-place an image
    if (!basalt::platform::try_lock_file(dir + "/" + kReserveHolderName, holder_)) {
        return refuse(basalt::platform::lock_failed_on_contention()
                          ? "another process holds the reserve container"
                          : "cannot open " + dir + "/" + kReserveHolderName + " (" +
                                basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + ")");
    }
    // One process at a time decides what the container file is and creates it: a second one recreating the
    // file under the first's descriptor would leave it writing a file nobody names.
    basalt::platform::FileLock lock;
    if (!basalt::platform::lock_file_within(lock_path_, kReserveLockWaitMs, lock,
                                            [] { basalt::core::progress_beat(); })) {
        return refuse("cannot lock the reserve (" +
                      basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + ", " +
                      std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)");
    }
    struct Release {
        basalt::platform::FileLock& lock;
        ~Release() { basalt::platform::unlock_file(lock); }
    } release{lock};
    const uint64_t existing = file_size_of(path_);
    const uint64_t want_blocks = want_bytes == 0 ? 0 : align_up(want_bytes, kReserveBlock) / kReserveBlock;
    const uint64_t want_toc = toc_blocks_of(records_max_of(want_blocks));
    bool fresh = existing == 0;   // missing, or an empty file a crashed create left: nothing was ever committed
    if (!fresh) {
        fd_ = basalt::platform::open_rw_utf8(path_);
        if (fd_ < 0) return refuse("cannot open " + path_);
        const int loaded = load_locked(why);
        if (loaded < 0) return refuse(why);   // it has been a container, and no longer reads: not ours to remake
        fresh = loaded == 0;
    }
    if (fresh) {
        if (want_blocks == 0) return refuse("the reserve wants no bytes");
        if (want_blocks <= payload_block_of(want_toc))
            return refuse(std::to_string(want_bytes) + " bytes leave no payload for the reserve's own table");
        const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir);
        if (free_bytes < kSpaceFloor + want_bytes) {
            char text[512];
            std::snprintf(text, sizeof text,
                          "%s has %.1f GiB free, the reserve wants %.1f MiB, %.0f GiB kept free", dir.c_str(),
                          (double) free_bytes / 1073741824.0, (double) want_bytes / 1048576.0,
                          (double) kSpaceFloor / 1073741824.0);
            return refuse(text);
        }
        uint64_t held = 0;
        std::string reserve_why;
        if (!basalt::platform::reserve_file_bytes(path_, want_blocks * kReserveBlock, held, reserve_why) ||
            held == 0)
            return refuse(reserve_why.empty() ? "the volume cannot hold the reservation" : reserve_why);
        if (fd_ >= 0) basalt::platform::close_fd(fd_);   // the reserve replaced the file: a new descriptor
        fd_ = basalt::platform::open_rw_utf8(path_);
        if (fd_ < 0) return refuse("cannot open " + path_ + " after the reservation");
        blocks_ = held / kReserveBlock;
        file_bytes_ = held;
        records_max_ = records_max_of(blocks_);
        toc_bytes_ = toc_bytes_of(records_max_);
        payload_block_ = payload_block_of(toc_blocks_of(records_max_));
        payload_blocks_ = blocks_ - payload_block_;
        records_.clear();
        dropped_.clear();
        seq_ = 0;
        toc_slot_ = 0;
        state_ = ReserveState::Reserved;
        ranges_.clear();
        std::string verify_why;
        if (!basalt::platform::verify_reserved_bytes(path_, file_bytes_, ranges_, verify_why))
            return refuse("the reservation cannot be verified: " + verify_why);
        std::string commit_why;
        if (!write_table_locked(commit_why)) return refuse(commit_why);   // the empty table and its superblock
        basalt::log::info("basalt serve",
                          "conversation cache: %s holds %.1f MiB of conversations in one reserve", path_.c_str(),
                          (double) held / 1048576.0);
        return true;
    }
    state_ = ReserveState::Reserved;
    ranges_.clear();
    std::string verify_why;
    if (!basalt::platform::verify_reserved_bytes(path_, file_bytes_, ranges_, verify_why))
        return refuse("the reservation cannot be verified: " + verify_why);
    basalt::log::info("basalt serve", "conversation cache: %s holds %.1f MiB of conversations in one reserve",
                      path_.c_str(), (double) file_bytes_ / 1048576.0);
    return true;
}

// 0: no container ever committed here (a fresh file, or one a crashed create left); 1: read; -1: refused.
int ConversationReserve::load_locked(std::string& why) {
    uint8_t raw[2 * kReserveBlock];
    if (!basalt::platform::pread_all(fd_, raw, sizeof raw, 0)) {
        why = "cannot read the superblocks of " + path_;
        return -1;
    }
    bool any = false;
    for (size_t i = 0; i < sizeof raw; ++i) any = any || raw[i] != 0;
    if (!any) return 0;   // two empty slots: the file exists but no container ever landed in it
    const uint64_t actual = file_size_of(path_);
    Super best{};
    bool found = false;
    for (int slot = 0; slot < 2; ++slot) {
        Super s;
        std::memcpy(&s, raw + slot * kReserveBlock, sizeof s);
        if (!super_valid(s, actual)) continue;
        if (!found || s.seq > best.seq) best = s;
        found = true;
    }
    if (!found) {
        why = "neither superblock of " + path_ + " reads";
        return -1;
    }
    const uint64_t records_max = records_max_of(best.blocks);
    const uint64_t toc_blocks = toc_blocks_of(records_max);
    std::vector<uint8_t> table(toc_blocks * kReserveBlock);
    const uint64_t table_at = (2 + best.toc_slot * toc_blocks) * kReserveBlock;
    if (!basalt::platform::pread_all(fd_, table.data(), table.size(), table_at)) {
        why = "cannot read the table of " + path_;
        return -1;
    }
    if (conversation_store_hash(table.data(), table.size(), kReserveSeedTable) != best.toc_hash) {
        why = "the table of " + path_ + " does not match its superblock";
        return -1;
    }
    std::vector<Record> records;
    records.reserve((size_t) best.records);
    for (uint64_t i = 0; i < best.records; ++i) {
        TableRecord t;
        std::memcpy(&t, table.data() + i * sizeof t, sizeof t);
        records.push_back({t.first_block, t.n_blocks, t.tag, t.mtime});
    }
    std::sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
        return a.first_block != b.first_block ? a.first_block < b.first_block : a.n_blocks < b.n_blocks;
    });
    for (const Record& r : records)
        if (r.first_block < best.payload_block || r.n_blocks == 0 || r.first_block + r.n_blocks > best.blocks) {
            why = "a record of " + path_ + " sits outside its payload";
            return -1;
        }
    for (size_t i = 1; i < records.size(); ++i)
        if (records[i - 1].first_block + records[i - 1].n_blocks > records[i].first_block) {
            why = "two records of " + path_ + " claim the same blocks";
            return -1;
        }
    file_bytes_ = best.file_bytes;
    blocks_ = best.blocks;
    records_max_ = records_max;
    toc_bytes_ = toc_bytes_of(records_max);
    payload_block_ = best.payload_block;
    payload_blocks_ = blocks_ - payload_block_;
    seq_ = best.seq;
    toc_slot_ = best.toc_slot;
    records_ = std::move(records);
    return 1;
}

bool ConversationReserve::alloc(uint64_t bytes, uint64_t tag, int64_t mtime, Range& out, std::string& why) {
    out = {};
    if (state_ != ReserveState::Reserved) {
        why = "the reserve container is not open";
        return false;
    }
    if (bytes == 0) {
        why = "nothing to place";
        return false;
    }
    if (records_.size() >= records_max_) {
        why = "the reserve's table is full";
        return false;
    }
    const uint64_t need = align_up(bytes, kReserveBlock) / kReserveBlock;
    uint64_t at = payload_block_;
    size_t before = records_.size();
    for (size_t i = 0; i < records_.size(); ++i) {
        if (records_[i].first_block - at >= need) {   // the gap before this record holds it
            before = i;
            break;
        }
        at = records_[i].first_block + records_[i].n_blocks;
    }
    if (before == records_.size() && blocks_ - at < need) {
        why = "the reserve's payload is full";
        return false;
    }
    const Record rec{at, need, tag, mtime};
    if (!fits_locked(rec)) {   // the search above cannot hand out an overlapping place; the guard stays
        why = "the reserve's arithmetic refused a place";
        return false;
    }
    records_.insert(records_.begin() + (std::ptrdiff_t) before, rec);
    for (size_t i = 0; i < dropped_.size(); ++i)   // this place is spoken for again
        if (dropped_[i] == rec.first_block) {
            dropped_.erase(dropped_.begin() + (std::ptrdiff_t) i);
            break;
        }
    out = {rec.first_block * kReserveBlock, rec.n_blocks * kReserveBlock};
    return true;
}

void ConversationReserve::each_record(
    const std::function<void(uint64_t, uint64_t, uint64_t, int64_t)>& f) const {
    for (const Record& r : records_) f(r.first_block * kReserveBlock, r.n_blocks * kReserveBlock, r.tag, r.mtime);
}

void ConversationReserve::free(const Range& r) {
    if (r.off == 0 && r.bytes == 0) return;
    const uint64_t first = r.off / kReserveBlock, n = r.bytes / kReserveBlock;
    for (size_t i = 0; i < records_.size(); ++i)
        if (records_[i].first_block == first && records_[i].n_blocks == n) {
            records_.erase(records_.begin() + (std::ptrdiff_t) i);
            if (dropped_.empty() || dropped_.back() != first) dropped_.push_back(first);
            return;
        }
}

bool ConversationReserve::commit(std::string& why) {
    if (state_ != ReserveState::Reserved || fd_ < 0) {
        why = "the reserve container is not open";
        return false;
    }
    if (records_.size() > records_max_) {
        why = "the reserve's table is over full";
        return false;
    }
    basalt::platform::FileLock lock;
    if (!basalt::platform::lock_file_within(lock_path_, kReserveLockWaitMs, lock,
                                            [] { basalt::core::progress_beat(); })) {
        why = "cannot lock the reserve (" +
              basalt::platform::os_error_text((uint32_t) basalt::platform::lock_errno()) + ", " +
              std::to_string(basalt::platform::lock_waited_ms()) + " ms waited)";
        return false;
    }
    struct Release {
        basalt::platform::FileLock& lock;
        ~Release() { basalt::platform::unlock_file(lock); }
    } release{lock};
    // What the other processes committed since this one last looked: their records stand, unless this process
    // also holds one at the same place (it is about to write there) or freed that place (it stays free).
    std::vector<Record> merged = records_;
    const int loaded = load_locked(why);
    if (loaded < 0) return false;
    if (loaded == 1) {
        for (const Record& disk : records_) {
            bool mine = false, freed = false;
            for (const Record& m : merged) mine = mine || m.first_block == disk.first_block;
            for (uint64_t d : dropped_) freed = freed || d == disk.first_block;
            if (!mine && !freed) merged.push_back(disk);
        }
        std::sort(merged.begin(), merged.end(), [](const Record& a, const Record& b) {
            return a.first_block != b.first_block ? a.first_block < b.first_block : a.n_blocks < b.n_blocks;
        });
        for (size_t i = 1; i < merged.size(); ++i)
            if (merged[i - 1].first_block + merged[i - 1].n_blocks > merged[i].first_block) {
                why = "two records claim the same blocks of " + path_;
                return false;
            }
        if (merged.size() > records_max_) {
            why = "the reserve's table is over full";
            return false;
        }
    }
    records_ = std::move(merged);
    if (!write_table_locked(why)) return false;
    dropped_.clear();   // the table landed what this process holds now, frees and all
    return true;
}

// Lands `records_` as the table copy the live superblock does not name, then a superblock naming it with the
// next sequence number, each flushed before the next goes out.  The shared lock is the caller's.
bool ConversationReserve::write_table_locked(std::string& why) {
    seq_ = seq_ + 1;   // load_locked() put the disk's sequence in, when there was one
    const uint64_t slot = super_slot_of(seq_);
    toc_slot_ = seq_ == 1 ? 0 : 1 - toc_slot_;   // always the copy the live superblock does not name
    const uint64_t toc_blocks = toc_blocks_of(records_max_);
    std::vector<uint8_t> table(toc_blocks * kReserveBlock, 0);
    for (size_t i = 0; i < records_.size(); ++i) {
        const TableRecord t{records_[i].first_block, records_[i].n_blocks, records_[i].tag, records_[i].mtime};
        std::memcpy(table.data() + i * sizeof t, &t, sizeof t);
    }
    const uint64_t toc_hash = conversation_store_hash(table.data(), table.size(), kReserveSeedTable);
    const uint64_t toc_at = (2 + toc_slot_ * toc_blocks) * kReserveBlock;
    if (!basalt::platform::pwrite_all(fd_, table.data(), table.size(), toc_at) ||
        !basalt::platform::sync_fd(fd_)) {
        why = "cannot write the table of " + path_;
        return false;
    }
    Super s;
    std::memset(&s, 0, sizeof s);
    std::memcpy(s.magic, kReserveMagic, sizeof s.magic);
    s.version = kReserveFormat;
    s.block_bytes = kReserveBlock;
    s.file_bytes = file_bytes_;
    s.blocks = blocks_;
    s.toc_blocks = toc_blocks;
    s.payload_block = payload_block_;
    s.records = records_.size();
    s.seq = seq_;
    s.toc_slot = toc_slot_;
    s.toc_hash = toc_hash;
    s.super_hash = 0;
    s.super_hash = conversation_store_hash(&s, sizeof s, kReserveSeedSuper);
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&s);
    if (!basalt::platform::pwrite_all(fd_, raw, sizeof s, slot * kReserveBlock) ||
        !basalt::platform::sync_fd(fd_)) {
        why = "cannot write the superblock of " + path_;
        return false;
    }
    return true;
}

void ConversationReserve::close() {
    if (fd_ >= 0) basalt::platform::close_fd(fd_);
    fd_ = -1;
    state_ = ReserveState::Off;
    records_.clear();
    dropped_.clear();
    ranges_.clear();
    file_bytes_ = blocks_ = payload_block_ = payload_blocks_ = toc_bytes_ = records_max_ = seq_ = toc_slot_ = 0;
    path_.clear();
    lock_path_.clear();
    dir_.clear();
    basalt::platform::unlock_file(holder_);   // a lock not held is left alone
}

}  // namespace basalt::core
