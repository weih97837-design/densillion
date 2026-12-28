// src/core/conversation_store.cpp - see include/basalt/core/conversation_store.hpp.
//
// Three kinds of file share one container (little-endian, every offset a multiple of 4096):
//   header (4096 B)       magic, version, file kind, identity, keys, geometry, counts, table and hash-table places
//   section table         one Section per payload part: kind, owner (a checkpoint, the live state, a K/V layer),
//                         offset, bytes, its first block hash, kind fields (a K/V layer's format and extents in its
//                         head section's meta[0..6]; meta[7] one past the first cell a draft layer's pages hold as
//                         written, 0 when not known, which is what a writer that leaves meta[7] zero records)
//   block hashes          one per 1 MiB block of every section, in section order
//   payload               each section at its own aligned offset, zero padded to 4096
// A conversation file `<identity>-<key>.bcs` holds the live tokens, pictures and state, the checkpoint lengths with
// their state files' keys, the K/V layers' shapes, the K/V past its last whole block and the keys of the blocks below.
// A block file `<identity>-b<key>.bcs` holds kBlockCells cells of every K/V layer, a state file `<identity>-s<key>.bcs`
// one checkpoint's state.  Both are keyed by the token prefix they belong to and by their bytes, so a conversation
// written again a few turns on, or another one that starts the same way with the same bytes, refers to the files that
// are there and writes only the new ones.  Block and state files nobody refers to are removed between writes.
// A conversation stores every checkpoint in its image. Earlier images stay available until the disk budget evicts
// them, including checkpoints that a later image no longer holds.
#include "basalt/core/conversation_store.hpp"
#include "conversation_reserve.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>


namespace basalt::core {


// ------------------------------------------------------------------------------------------------ open and index

ConversationStore::ConversationStore() = default;

ConversationStore::~ConversationStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool ConversationStore::another_writes_locked() {
    if (writer_lock_.handle != -1) return false;
    basalt::platform::FileLock probe;
    if (basalt::platform::try_lock_file(dir_ + "/" + kWriterName, probe)) {
        basalt::platform::unlock_file(probe);
        return false;
    }
    // Only contention says another process writes: a lock file that cannot be opened (a missing .shared, a
    // directory in its place) is a permanent failure, not a writer - gc proceeds instead of skipping forever.
    return basalt::platform::lock_failed_on_contention();
}

bool ConversationStore::open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error) {
    if (open_) { error = "conversation store: already open"; return false; }
    if (dir.empty() || !basalt::platform::make_dirs(dir)) {
        error = "conversation store: cannot create the directory " + dir;
        return false;
    }
    dir_ = dir;
    identity_ = identity;
    budget_ = budget;
    if (!basalt::platform::make_dirs(dir_ + "/" + kShared)) {
        error = "conversation store: cannot create " + dir_ + "/" + kShared;
        return false;
    }
    DirLock dl(*this);   // before mu_: no conversation is placed while the directory is listed
    if (!dl.held()) {    // another process owns the directory: a failed open deletes and indexes nothing
        error = "conversation store: cannot lock " + dir_ + "/" + kLockName;
        return false;
    }
    // A container handed over before open(): kept when it is Reserved and on this directory, refused with a
    // failed open otherwise - a store handed one never writes plain files while saying the reserve is on.
    if (adopt_) {
        std::string why;
        if (adopt_->state() != ReserveState::Reserved || adopt_->dir() != dir_) {
            why = adopt_->dir() != dir_ && !adopt_->dir().empty()
                      ? "the reserve container is on " + adopt_->dir() + ", not " + dir_
                      : "the reserve container is " +
                            std::string(adopt_->state() == ReserveState::Failed ? "refused" : "not open");
            error = "conversation store: " + why;
            adopt_.reset();
            return false;
        }
        reserve_ = std::move(adopt_);
    }
    auto reset_index = [&] {   // a failed open leaves no partial index: a retry on this object starts clean
        entries_.clear();
        parts_.clear();
        queue_.clear();
        queue_bytes_ = 0;
        writing_bytes_ = 0;
    };
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) {
        error = "conversation store: cannot list " + dir;
        reset_index();
        return false;
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    const int64_t now = basalt::platform::file_time_now();
    const std::string prefix = hex16(identity_) + "-";
    for (const auto& f : files) {
        const std::string path = dir_ + "/" + f.name;
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) {
            // a write cut short an hour ago or more (a newer one may be another process's write in progress)
            if (now - f.mtime >= 3600) basalt::platform::remove_file(path);
            continue;
        }
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        const NameKind nk = name_kind(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {   // checked when a conversation reads it
            PartFile& p = parts_[f.name];
            p.bytes = f.bytes;
            p.mtime = f.mtime;
            continue;
        }
        std::string why;
        bool stopped = false;
        auto e = index_file(f, why, stopped);
        if (stopped) {   // no read buffer: the files stay, for an open that has one
            error = "conversation store: cannot index " + dir + " (" + why + ")";
            reset_index();
            return false;
        }
        if (!e) {   // fail closed: a file of this identity that does not check out is removed
            basalt::log::warn("basalt serve", "conversation cache: %s dropped (%s)", f.name.c_str(), why.c_str());
            basalt::platform::remove_file(path);
            ++stats_.dropped;
            continue;
        }
        entries_.push_back(std::move(e));
    }
    // the container's records join the index: the store's new files land in its ranges, the plain ones stay
    if (reserve_ && !index_reserve_locked(error)) {
        reset_index();
        return false;
    }
    // a conversation whose block or state files are gone is gone too; the rest count their parts
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        bool whole = true;
        for (const auto& r : e.refs) whole = whole && parts_.count(r) != 0;
        if (!whole) {
            basalt::log::warn("basalt serve", "conversation cache: %s dropped (a block or state file is missing)",
                              e.name.c_str());
            basalt::platform::remove_file(dir_ + "/" + e.name);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++stats_.dropped;
            continue;
        }
        for (const auto& r : e.refs) ++parts_[r].refs;
        ++i;
    }
    open_ = true;
    refreshed_at_ = now;
    gc_locked(kOrphanAge);
    evict_locked();
    thread_ = std::thread([this] { writer(); });
    return true;
}

std::unique_ptr<ConversationStore::Entry> ConversationStore::index_file(const basalt::platform::DirFile& f,
                                                                      std::string& why, bool& stopped) {
    ReadFd rf(dir_ + "/" + f.name);
    return index_image(rf.fd, 0, f.bytes, f.name, f.mtime, false, why, stopped);
}

std::unique_ptr<ConversationStore::Entry> ConversationStore::index_image(int fd, uint64_t off, uint64_t region_bytes,
                                                                         const std::string& name, int64_t mtime,
                                                                         bool reserve, std::string& why,
                                                                         bool& stopped) {
    stopped = false;
    auto e = std::make_unique<Entry>();
    e->id = ++next_id_;
    e->name = name;
    e->bytes = region_bytes;
    e->used = ++clock_;
    e->mtime = mtime;
    e->mine = name_kind(name, hex16(identity_) + "-") == NameKind::kConversation;
    e->reserve = reserve;
    e->region_off = off;
    e->region_bytes = region_bytes;
    if (!e->mine) return e;   // another identity's: counted for the budget only (its container records likewise)
    std::vector<uint64_t> hashes;
    bool ok = fd >= 0 && read_index(fd, region_bytes, e->head, e->table, hashes, why, off) &&
              e->head.identity == identity_ && e->head.file_kind == kConversationFile;
    if (ok) {
        const Section* ids = nullptr;
        const Section* imgs = nullptr;
        const Section* refs = nullptr;
        for (const Section& s : e->table) {
            if (s.kind == kIds) ids = &s;
            if (s.kind == kImgs) imgs = &s;
            if (s.kind == kRefs) refs = &s;
            if (s.kind == kCheck) {
                e->checks.push_back(s.meta[0]);
                e->check_keys.push_back((uint64_t) s.meta[2]);
                e->sources.push_back(s.meta[3] == ConversationCheckpoint::kPeriodic ||
                                             s.meta[3] == ConversationCheckpoint::kRoot
                                         ? (uint8_t) s.meta[3] : (uint8_t) ConversationCheckpoint::kTurnEnd);
            }
        }
        ok = ids && imgs && refs && ids->bytes == (uint64_t) e->head.n_ids * 4 &&
             imgs->bytes == (uint64_t) e->head.n_imgs * sizeof(ConversationImageKey) &&
             refs->bytes == (uint64_t) e->head.n_blocks * 8 &&
             (int64_t) e->checks.size() == e->head.n_checks;
        if (ok) {
            e->ids.resize((size_t) e->head.n_ids);
            e->imgs.resize((size_t) e->head.n_imgs);
            e->blocks.resize((size_t) e->head.n_blocks);
            std::vector<Part> parts(3);
            parts[0] = {0, ids, ids->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                            std::memcpy(reinterpret_cast<uint8_t*>(e->ids.data()) + at, p, n);
                            return true; }};
            parts[1] = {0, imgs, imgs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                            std::memcpy(reinterpret_cast<uint8_t*>(e->imgs.data()) + at, p, n);
                            return true; }};
            parts[2] = {0, refs, refs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                            std::memcpy(reinterpret_cast<uint8_t*>(e->blocks.data()) + at, p, n);
                            return true; }};
            uint64_t read = 0;
            size_t bad = 0;
            // not read_bufs_: a load on another thread may be using them
            std::vector<std::unique_ptr<ConversationStoreBuffer>> bufs;
            const Read end = read_parts({Source{fd, &hashes, off}}, parts, read, why, bad, bufs);
            if (end == Read::kStopped) {
                stopped = true;
                return nullptr;
            }
            ok = end == Read::kDone;
        }
        ok = ok && key_of(e->ids, e->imgs, (uint64_t) e->head.position) == e->head.key;
        for (int64_t c : e->checks) ok = ok && c > 0 && c <= e->head.n_ids;
        if (ok) e->bytes = e->head.file_bytes;   // the image's own size, within its region
    }
    if (!ok) {
        if (why.empty()) why = "its tokens do not match its key";
        return nullptr;
    }
    e->key = e->head.key;
    e->adapter = (uint64_t) e->head.position;
    for (uint64_t k : e->blocks) e->refs.push_back(part_name(identity_, 'b', k));
    for (uint64_t k : e->check_keys) e->refs.push_back(part_name(identity_, 's', k));
    return e;
}

// The name a conversation image answers to: its key folded with every checkpoint's boundary, as the write
// spelled it (a conversation file's key is the tokens' key; its name's key carries the boundaries).
std::string conversation_image_name(int fd, uint64_t off, uint64_t region_bytes, const Header& h,
                                    std::string& why);

// Indexes the container's records: the images name themselves through their headers, a record whose image no
// longer checks out is given back, and the same name twice keeps the newer placement (a crash between a
// rewrite's landing and the old record's give-back).
bool ConversationStore::index_reserve_locked(std::string& error) {
    struct Found {
        Header h{};
        uint64_t off = 0, bytes = 0;
        int64_t mtime = 0;
    };
    std::map<std::string, Found> found;
    std::vector<std::pair<uint64_t, uint64_t>> gone;
    reserve_->each_record([&](uint64_t off, uint64_t bytes, uint64_t tag, int64_t mtime) {
        Aligned buf(kAlign);
        if (!buf.p || !basalt::platform::pread_all(reserve_->fd(), buf.data(), kAlign, off)) {
            gone.push_back({off, bytes});
            return;
        }
        Header h;
        std::memcpy(&h, buf.data(), sizeof h);
        Header z = h;
        z.header_hash = 0;
        if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0 || h.version != kConversationFormat ||
            h.header_bytes != kAlign || h.one != 1 || h.file_kind > kStateFile || h.file_bytes == 0 ||
            h.file_bytes > bytes || conversation_store_hash(&z, sizeof z, 7) != h.header_hash) {
            gone.push_back({off, bytes});
            return;
        }
        std::string name;
        if (h.file_kind == kConversationFile) {
            std::string index_why;
            name = conversation_image_name(reserve_->fd(), off, bytes, h, index_why);
            if (name.empty()) {   // its table does not read: the image goes back (its bytes stay until reused)
                gone.push_back({off, bytes});
                return;
            }
        } else {
            name = part_name(h.identity, h.file_kind == kBlockFile ? 'b' : 's', h.key);
        }
        if (reserve_tag(name) != tag) {
            gone.push_back({off, bytes});
            return;
        }
        auto [it, fresh] = found.try_emplace(name, Found{h, off, bytes, mtime});
        if (!fresh) {   // the same name twice: the later placement stands
            if (it->second.mtime >= mtime) gone.push_back({off, bytes});
            else {
                gone.push_back({it->second.off, it->second.bytes});
                it->second = Found{h, off, bytes, mtime};
            }
        }
    });
    for (const auto& [name, im] : found) {
        if (im.h.file_kind != kConversationFile) {   // a block or state file: checked when a conversation reads it
            if (parts_.count(name) != 0) {   // a plain file of the same name stands (older, already shared)
                gone.push_back({im.off, im.bytes});
                continue;
            }
            PartFile& p = parts_[name];
            p.bytes = im.h.file_bytes;
            p.mtime = im.mtime;
            p.reserve = true;
            p.region_off = im.off;
            p.region_bytes = im.bytes;
            continue;
        }
        const bool known =
            std::any_of(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == name; });
        if (known) {   // a plain file of the same name stands
            gone.push_back({im.off, im.bytes});
            continue;
        }
        std::string why;
        bool stopped = false;
        auto e = index_image(reserve_->fd(), im.off, im.bytes, name, im.mtime, true, why, stopped);
        if (stopped) {   // no read buffer: the records stay, for an open that has one
            error = "conversation store: cannot index the reserve (" + why + ")";
            return false;
        }
        if (!e) {   // fail closed: an image that does not check out is given back
            basalt::log::warn("basalt serve", "conversation cache: %s dropped from the reserve (%s)", name.c_str(),
                              why.c_str());
            gone.push_back({im.off, im.bytes});
            ++stats_.dropped;
            continue;
        }
        entries_.push_back(std::move(e));
    }
    for (const auto& [off, bytes] : gone) reserve_->free({off, bytes});
    if (!gone.empty()) {
        std::string why;
        if (!commit_reserve(why))
            basalt::log::warn("basalt serve", "conversation cache: the reserve's table did not land (%s); the "
                              "next open tries the give-back again", why.c_str());
    }
    return true;
}

// The name a conversation image answers to: its key folded with every checkpoint's boundary, as the write
// spelled it (a conversation file's key is the tokens' key; its name's key carries the boundaries).
std::string conversation_image_name(int fd, uint64_t off, uint64_t region_bytes, const Header& h,
                                    std::string& why) {
    Header head = h;
    std::vector<Section> table;
    std::vector<uint64_t> hashes;
    if (!read_index(fd, region_bytes, head, table, hashes, why, off)) return {};
    uint64_t key = head.key;
    for (const Section& s : table)
        if (s.kind == kCheck) {
            const uint64_t boundary[] = {(uint64_t) s.meta[0], (uint64_t) s.meta[3]};
            key = conversation_store_hash(boundary, sizeof boundary, key);
        }
    return conversation_name(head.identity, key);
}

void ConversationStore::refresh_locked() {
    refreshed_at_ = basalt::platform::file_time_now();
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) return;
    const std::string prefix = hex16(identity_) + "-";
    std::map<std::string, const basalt::platform::DirFile*> on_disk;
    for (const auto& f : files) {
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        on_disk[f.name] = &f;
        const NameKind nk = name_kind(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {
            auto [it, fresh] = parts_.try_emplace(f.name);
            if (fresh) {   // another process's
                it->second.bytes = f.bytes;
                it->second.mtime = f.mtime;
            } else {
                it->second.mtime = std::max(it->second.mtime, f.mtime);
            }
        }
    }
    // the entries whose files another process removed (evicted, superseded) leave the index; their files
    // are not this process's to remove
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        auto it = on_disk.find(e.name);
        if (e.job || reading_.count(e.name)) { ++i; continue; }
        if (e.reserve) {   // the container's images are this holder's alone: the directory does not hold them
            ++i;
            continue;
        }
        if (it == on_disk.end()) {
            release_locked(e.refs);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            continue;
        }
        if (it->second->bytes != e.bytes) {   // written again by another process: indexed again below
            release_locked(e.refs);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            continue;
        }
        e.mtime = std::max(e.mtime, it->second->mtime);
        ++i;
    }
    // the conversations another process placed: indexed as open() indexes them, a bad one skipped (open() removes it)
    for (const auto& [name, f] : on_disk) {
        const NameKind nk = name_kind(name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) continue;
        const bool known = std::any_of(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == name; });
        // one this process dropped while a read held it open stays on disk until the read closes: not indexed again
        if (known || unlinked_.count(name)) continue;
        std::string why;
        bool stopped = false;
        auto e = index_file(*f, why, stopped);
        if (!e) continue;
        bool whole = true;
        for (const auto& r : e->refs) whole = whole && parts_.count(r) != 0;
        if (!whole) continue;   // its parts are not all there (yet): the next look
        for (const auto& r : e->refs) ++parts_[r].refs;
        entries_.push_back(std::move(e));
    }
    // a part file gone from the directory that nothing here refers to is forgotten; the container's parts are
    // the holder's own, not the directory's, and stay
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.reserve) { ++it; continue; }
        if (it->second.refs == 0 && !on_disk.count(it->first) && !reading_.count(it->first)) it = parts_.erase(it);
        else ++it;
    }
}

// ------------------------------------------------------------------------------------------------ matching

void ConversationStore::each_live(uint64_t adapter, const std::function<void(const std::vector<int32_t>&,
                                                                             const std::vector<ConversationImageKey>&)>& f) const {
    if (!open_) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->adapter == adapter && !e->ids.empty()) f(e->ids, e->imgs);
}

ConversationStore::Match ConversationStore::best(const int32_t* prompt, size_t n,
                                                 const std::vector<ConversationImageKey>& images, uint64_t adapter) {
    Match best;
    if (!open_ || n < 2) return best;
    std::lock_guard<std::mutex> lk(mu_);
    if (basalt::platform::file_time_now() - refreshed_at_ >= kRefreshEvery) refresh_locked();
    uint64_t best_used = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = *entries_[i];
        if (!e.mine || e.adapter != adapter || e.ids.empty()) continue;
        // the common prefix, in bulk first
        const size_t lim = std::min(e.ids.size(), n - 1);
        size_t common = 0;
        constexpr size_t kChunk = 4096;
        while (common + kChunk <= lim && std::memcmp(e.ids.data() + common, prompt + common, kChunk * 4) == 0) common += kChunk;
        while (common < lim && e.ids[common] == prompt[common]) ++common;
        auto usable = [&](int64_t len) {
            if (len <= 0 || (size_t) len > common) return false;
            // the pictures below `len` must be the same ones at the same places
            size_t j = 0;
            for (const auto& im : images) {
                if (im.start >= len) continue;
                if (j == e.imgs.size() || !(e.imgs[j++] == im)) return false;
            }
            return j == count_imgs_below(e.imgs, len);
        };
        auto consider = [&](int64_t len) {
            if (usable(len) && (len > best.tokens || (len == best.tokens && e.used > best_used))) {
                best = {i, len, e.id};
                best_used = e.used;
            }
        };
        consider((int64_t) e.ids.size());
        for (int64_t c : e.checks) consider(c);
    }
    return best;
}

bool ConversationStore::holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                              uint64_t adapter) const {
    if (!open_) return false;
    const uint64_t key = key_of(ids, images, adapter);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->key == key && e->ids == ids && e->imgs == images && e->adapter == adapter) return true;
    return false;
}

bool ConversationStore::holds_checkpoints(const std::vector<ConversationCheckpoint>& checks, uint64_t adapter) const {
    if (!open_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& c : checks) {
        const int64_t len = (int64_t) c.ids.size();
        if (len <= 0) return false;
        const auto covers = [&](const auto& e) {
            if (!e->mine || e->adapter != adapter || e->ids.size() < c.ids.size()) return false;
            if (e->ids.size() != c.ids.size() && std::find(e->checks.begin(), e->checks.end(), len) == e->checks.end())
                return false;
            return std::equal(c.ids.begin(), c.ids.end(), e->ids.begin()) &&
                   count_imgs_below(e->imgs, len) == c.imgs.size() &&
                   std::equal(c.imgs.begin(), c.imgs.end(), e->imgs.begin());
        };
        if (std::none_of(entries_.begin(), entries_.end(), covers)) return false;
    }
    return true;
}


// ------------------------------------------------------------------------------------------------ loading

ConversationStore::Entry* ConversationStore::find_entry_locked(const Match& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_)
        if (e->id == m.entry_id) return e.get();
    return nullptr;
}

void ConversationStore::touch(const Match& m) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Entry* e = find_entry_locked(m)) {
        e->used = ++clock_;
        // the other processes on the directory read its use from the file's write time; a container image's
        // use is this holder's alone, and lives as long as it does
        if (e->reserve) e->mtime = basalt::platform::file_time_now();
        else if (!e->job && basalt::platform::touch_file(dir_ + "/" + e->name)) e->mtime = basalt::platform::file_time_now();
    }
}

uint64_t ConversationStore::load_bytes(const Match& m, bool kv) const {
    if (m.tokens <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    const Entry* ep = find_entry_locked(m);
    if (ep == nullptr) return 0;
    const Entry& e = *ep;
    uint64_t n = (uint64_t) m.tokens * 4 * 3, state = 0;
    if (e.job) {
        if (kv) return e.job->image.bytes();   // an upper bound for a copy out of the queue
        state = state_size(e.job->image.live);
        for (const auto& c : e.job->image.checkpoints) state = std::max(state, state_size(c));
        return n + state * 3;   // its K/V stays in the queued image
    }
    for (const Section& s : e.table) {
        if (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive) state += s.bytes;
        if (kv && s.kind == kKvRate) {   // the cells up to the match, at most the stored ones
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0 || s.meta[5] < 0)
                continue;
            const int64_t limit = m.tokens <= std::numeric_limits<int64_t>::max() - 4
                                      ? m.tokens + 4
                                      : std::numeric_limits<int64_t>::max();
            const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(limit, s.meta[5]));
            const uint64_t per_cell = (uint64_t) s.meta[0] + (uint64_t) s.meta[1] + (uint64_t) s.meta[2] + (uint64_t) s.meta[3];
            n += per_cell * (uint64_t) cells +
                 (uint64_t) s.meta[4] * (uint64_t) (cells / std::max<int64_t>(1, row_cells_) + 1);
        }
    }
    if (state == 0)   // stored as of a checkpoint: its state file's size
        for (uint64_t k : e.check_keys) {
            auto it = parts_.find(part_name(identity_, 's', k));
            if (it != parts_.end()) state = std::max(state, it->second.bytes);
        }
    // the state at the match, once more as its checkpoint, and the root; K/V left in its files passes through the
    // read buffers
    return n + state * 3 + (kv ? 0 : (uint64_t) kReaders * kPiece);
}

void ConversationStore::release_locked(const std::vector<std::string>& refs) {
    for (const auto& r : refs) {
        auto it = parts_.find(r);
        if (it != parts_.end() && it->second.refs > 0) --it->second.refs;
    }
}

void ConversationStore::drop_locked(size_t index, bool keep_file) {
    ++revision_;
    Entry& e = *entries_[index];
    if (e.job) {   // queued: it never reaches the disk
        auto it = std::find(queue_.begin(), queue_.end(), e.job);
        if (it != queue_.end()) {
            queue_bytes_ -= (*it)->bytes;
            queue_.erase(it);
        }
        // a write in progress finishes into a file nobody indexes: the writer removes it (see writer)
    } else {
        if (reading_.count(e.name)) {   // a read is in flight: its image's bytes must not be reused under it
            unlinked_[e.name] += e.bytes;
            if (e.reserve) unlinked_regions_[e.name] = {e.region_off, e.region_bytes};
        } else if (e.reserve) {
            release_region_locked(e.name, e.bytes);   // the table lands the give-back with the next commit
        } else if (!keep_file) {
            const auto path = dir_ + "/" + e.name;
            uint64_t bytes = 0;
            if (!basalt::platform::remove_file(path) && basalt::platform::file_size(path, bytes))
                unlinked_[e.name] += bytes;
        }
        release_locked(e.refs);
    }
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void ConversationStore::unlink_unread_locked() {
    bool freed = false;
    for (auto it = unlinked_.begin(); it != unlinked_.end();) {
        const std::string& name = it->first;
        const auto again =
            std::find_if(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == name; });
        // open for a read still, or queued again under the name: the next pass
        if (reading_.count(name) || (again != entries_.end() && (*again)->job)) { ++it; continue; }
        if (again == entries_.end()) {
            if (auto r = unlinked_regions_.find(name); r != unlinked_regions_.end()) {
                // the read closed: the region's bytes may be reused again, and the table lands it
                reserve_->free({r->second.first, r->second.second});
                unlinked_regions_.erase(r);
                it = unlinked_.erase(it);
                freed = true;
                continue;
            }
            const auto path = dir_ + "/" + name;
            uint64_t bytes = 0;
            if (!basalt::platform::remove_file(path) && basalt::platform::file_size(path, bytes)) { ++it; continue; }
        }
        it = unlinked_.erase(it);
    }
    if (freed) {
        std::string why;
        if (!commit_reserve(why))
            basalt::log::warn("basalt serve", "conversation cache: the reserve's table did not land (%s); the "
                              "next commit tries the give-back again", why.c_str());
    }
}

void ConversationStore::gc_locked(int64_t min_age) {
    // the references are every process's: what the directory holds is indexed first, under the lock that keeps
    // another process from placing or removing files meanwhile
    DirLock dl(*this);
    if (!dl.held()) return;   // unguarded removal is worse than a skipped pass
    refresh_locked();
    if (another_writes_locked()) return;   // the files it takes up again are not told apart: that process's next pass
    const int64_t now = basalt::platform::file_time_now();
    bool freed = false;
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.reserve) {   // the container's own bookkeeping: give the region back, the table lands it
            if (it->second.refs > 0 || reading_.count(it->first) ||
                (min_age > 0 && now - it->second.mtime < min_age)) {
                ++it;
                continue;
            }
            reserve_->free({it->second.region_off, it->second.region_bytes});
            it = parts_.erase(it);
            freed = true;
            continue;
        }
        if (it->second.refs > 0 || reading_.count(it->first) || (min_age > 0 && now - it->second.mtime < min_age)) {
            ++it;
            continue;
        }
        const std::string path = dir_ + "/" + it->first;
        uint64_t bytes = 0;
        if (basalt::platform::remove_file(path) || !basalt::platform::file_size(path, bytes)) it = parts_.erase(it);
        else ++it;   // open somewhere (a read in progress): the next pass
    }
    if (freed) {
        std::string why;
        if (!commit_reserve(why))
            basalt::log::warn("basalt serve", "conversation cache: the reserve's table did not land (%s); the "
                              "next commit tries the give-back again", why.c_str());
    }
}

void ConversationStore::evict_locked(uint64_t need) {
    if (need > budget_) return;
    if (counted_bytes_locked() <= budget_ - need) return;
    DirLock dl(*this);
    if (!dl.held()) return;
    unlink_unread_locked();   // what nobody uses goes first
    gc_locked(0);
    // what of it has to wait for another process's write is not for an eviction to make up
    const auto over = [&]() {
        uint64_t unused = 0;
        for (const auto& [n, p] : parts_) if (p.refs == 0 && !reading_.count(n)) unused += p.bytes;
        return counted_bytes_locked() - unused > budget_ - need;
    };
    while (over()) {
        // the least recently used, by the files' times (every process's use) and then this process's own order
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = *entries_[i];
            if (e.job || reading_.count(e.name)) continue;
            if (victim == SIZE_MAX || e.mtime < entries_[victim]->mtime ||
                (e.mtime == entries_[victim]->mtime && e.used < entries_[victim]->used))
                victim = i;
        }
        if (victim == SIZE_MAX) break;
        drop_locked(victim);
        gc_locked(0);
        ++stats_.evicted;
    }
}

ConversationStore::Cleared ConversationStore::clear() {
    Cleared out;
    if (!open_) return out;
    DirLock dl(*this);
    if (!dl.held()) return out;   // nothing is dropped without the directory's lock
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t before = counted_bytes_locked();
    for (size_t i = entries_.size(); i-- > 0;) {
        if (!entries_[i]->mine) continue;
        drop_locked(i);
        ++out.conversations;
    }
    gc_locked(0);
    unlink_unread_locked();
    const uint64_t after = counted_bytes_locked();
    out.bytes = before > after ? before - after : 0;
    return out;
}

void ConversationStore::flush(const std::function<void()>& waiting) {
    std::unique_lock<std::mutex> lk(mu_);
    while (!idle_.wait_for(lk, std::chrono::seconds(1), [&] { return queue_.empty() && !busy_; })) {
        if (!waiting) continue;
        lk.unlock();
        waiting();
        lk.lock();
    }
}

ConversationStore::Stats ConversationStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.files = 0;
    s.bytes = 0;
    for (const auto& e : entries_)
        if (e->mine) { ++s.files; s.bytes += e->bytes; }
    for (const auto& [n, p] : parts_) s.bytes += p.bytes;
    s.counted = counted_bytes_locked();
    s.budget = budget_;
    if (reserve_) {
        s.reserve_on = true;
        s.reserve_bytes = reserve_->held_bytes();
        s.reserve_used = reserve_->used_bytes();
    } else {
        s.reserve_on = false;
        s.reserve_bytes = 0;
        s.reserve_used = 0;
    }
    s.refused_budget = refused_budget_.load();
    s.refused_volume = refused_volume_.load();
    s.refused_queue = refused_queue_.load();
    return s;
}

bool ConversationStore::within_volume(uint64_t bytes, uint64_t queued, uint64_t free_bytes) {
    return free_bytes >= kSpaceFloor && queued <= free_bytes - kSpaceFloor &&
           bytes <= free_bytes - kSpaceFloor - queued;
}

ConversationStore::PutRoom ConversationStore::put_room(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_) return PutRoom::Closed;
    if (bytes > budget_) return PutRoom::Budget;
    if (bytes > queue_cap) return PutRoom::QueueCap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!projected_budget_locked(bytes, counted_bytes_locked())) return PutRoom::Budget;
    }
    const uint64_t queued = queued_bytes();
    if (!reserve_mode() && !within_volume(bytes, queued, basalt::platform::disk_free_bytes(dir_)))
        return PutRoom::Volume;   // the container's room was set aside when it was created: no volume ask
    if (!conversation_queue_takes(queued, bytes, queue_cap)) return PutRoom::QueueFull;
    return PutRoom::Ok;
}

const char* ConversationStore::room_text(PutRoom room) {
    switch (room) {
        case PutRoom::Ok: return "room";
        case PutRoom::Closed: return "the disk tier is not open";
        case PutRoom::Budget: return "it is larger than the disk budget (--conversation-cache-disk-mib)";
        case PutRoom::QueueCap: return "it is larger than the RAM one write may hold "
                                       "(--conversation-cache-disk-queue-mib)";
        case PutRoom::Volume: return "its files would leave less of the volume free than the floor keeps";
        case PutRoom::QueueFull: return "the conversations waiting for the writer fill that RAM";
    }
    return "it is not written";
}

uint64_t ConversationStore::volume_free() const { return basalt::platform::disk_free_bytes(dir_); }

uint64_t ConversationStore::counted_bytes_locked() const {
    uint64_t t = 0;
    // The active reservation survives superseding its queued entry. Parts already held by the writer
    // are paid out of its reservation as their on-disk sizes become known, so they count only once.
    for (const auto& e : entries_)
        if (!e->job || e->job.get() != active_write_) t += e->bytes;
    if (active_write_) {
        uint64_t remaining = active_write_->bytes;
        for (const auto& name : active_write_->held) {
            auto it = parts_.find(name);
            if (it != parts_.end()) remaining -= std::min(remaining, it->second.bytes);
        }
        t += remaining;
    }
    for (const auto& [n, p] : parts_) t += p.bytes;
    for (const auto& [n, bytes] : unlinked_) t += bytes;
    return t;
}

uint64_t ConversationStore::evictable_bytes_locked() const {
    uint64_t t = 0;
    std::map<std::string, int> removable_refs;
    for (const auto& e : entries_) {
        if (e->job || reading_.count(e->name)) continue;
        t += e->bytes;
        for (const auto& name : e->refs) ++removable_refs[name];
    }
    for (const auto& [name, part] : parts_)
        if (!reading_.count(name) && part.refs <= removable_refs[name]) t += part.bytes;
    return t;
}

bool ConversationStore::projected_budget_locked(uint64_t need, uint64_t counted) const {
    if (need > budget_) return false;
    const uint64_t room = budget_ - need;
    return counted <= room || counted - std::min(counted, evictable_bytes_locked()) <= room;
}

uint64_t ConversationStore::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_bytes_ + writing_bytes_;
}

bool ConversationStore::takes(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_) return false;
    if (!conversation_queue_takes(queued_bytes(), bytes, queue_cap)) {
        ++refused_queue_;
        return false;
    }
    return true;
}

bool ConversationStore::within_budget(uint64_t bytes) const {
    if (bytes <= budget_) return true;
    ++refused_budget_;
    if (!over_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: the "
                          "budget is %llu MiB (--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                          (unsigned long long) (budget_ >> 20));
    return false;
}

bool ConversationStore::within_queue(uint64_t bytes, uint64_t queue_cap) const {
    if (bytes <= queue_cap) return true;
    if (!queue_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: larger "
                          "than the %llu MiB of RAM a write may hold (--conversation-cache-disk-queue-mib)",
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queue_cap >> 20));
    return false;
}

bool ConversationStore::fits(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_ || !within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    // the projection: what the folder holds plus what would join it.  fits() is a question and never evicts, so it
    // refuses only when not even evicting everything evictable could make room (put() makes room first).  The
    // figures are captured under mu_; queued_bytes() takes mu_ itself and is called after the lock is released.
    uint64_t counted = 0;
    bool projected = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        counted = counted_bytes_locked();
        projected = projected_budget_locked(bytes, counted);
    }
    if (!projected) {
        ++refused_budget_;
        if (!over_said_.exchange(true))
            basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: "
                              "the folder holds %llu MiB of %llu MiB and no eviction can make room "
                              "(--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                            (unsigned long long) (counted >> 20), (unsigned long long) (budget_ >> 20));
        return false;
    }
    const uint64_t queued = queued_bytes(), free_bytes = basalt::platform::disk_free_bytes(dir_);
    const bool room = reserve_mode() || within_volume(bytes, queued, free_bytes);   // the container was set aside
    if (!room && !reserve_mode()) ++refused_volume_;
    if (!room && !full_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: %s has %.1f GiB free, so conversations are not written "
                          "to disk until it has room (%.0f GiB kept free)", dir_.c_str(), (double) free_bytes / 1073741824.0,
                          (double) kSpaceFloor / 1073741824.0);
    else if (room && full_said_.exchange(false))
        basalt::log::info("basalt serve", "conversation cache: %s has room again", dir_.c_str());
    return room;
}

void ConversationStore::adopt_reserve(std::unique_ptr<ConversationReserve> r) {
    std::lock_guard<std::mutex> lk(mu_);
    if (open_) return;   // the hand-over is the start's business, before open(); a late one is refused
    adopt_ = std::move(r);
}

bool ConversationStore::commit_reserve(std::string& why) {
    if (!reserve_) return true;
    try {   // the table write allocates: a failed one is a false, never an exception out of the store
        return reserve_->commit(why);
    } catch (const std::bad_alloc&) {
        why = "conversation store: allocation failed";
        return false;
    }
}

int ConversationStore::reserve_fd() const { return reserve_ ? reserve_->fd() : -1; }

void ConversationStore::drop_reserve() { reserve_.reset(); }

bool ConversationStore::region_of_locked(const std::string& name, uint64_t& off, uint64_t& bytes) const {
    if (auto it = parts_.find(name); it != parts_.end() && it->second.reserve) {
        off = it->second.region_off;
        bytes = it->second.region_bytes;
        return true;
    }
    for (const auto& e : entries_)
        if (e->reserve && e->name == name) {
            off = e->region_off;
            bytes = e->region_bytes;
            return true;
        }
    return false;
}

void ConversationStore::release_region_locked(const std::string& name, uint64_t bytes) {
    uint64_t off = 0, region = 0;
    if (!region_of_locked(name, off, region)) return;
    if (reading_.count(name)) {   // a read is in flight: the image's bytes must not be reused under it
        unlinked_[name] += bytes;
        unlinked_regions_[name] = {off, region};
        return;
    }
    reserve_->free({off, region});   // the table lands the give-back with the operation's next commit
}

ConversationSource conversation_image_source(const SavedConversation& image) { return image_source(image); }

ConversationsToStore conversation_cache_to_store(ConversationCache& cache, ConversationStore& store, int64_t shortest,
                                                 const std::function<bool(const SavedConversation&)>& stored,
                                                 const std::function<bool()>& admitted,
                                                 const std::function<void()>& waiting) {
    ConversationsToStore r;
    r.admitted = admitted();
    while (!r.admitted) {
        // one write at most: what the store holds already leaves without one, the rest waits for a later step
        auto image = cache.take_oldest([&](const SavedConversation& c) {
            return (int64_t) c.live.ids.size() >= shortest && c.bytes() <= store.budget() && c.stage_images.empty() &&
                   (r.written == 0 || stored(c));
        });
        if (!image) break;
        if (!stored(*image)) {
            // written here, from the image: one the store does not hold once the write returns goes back to the cache
            std::string error;
            if (!store.write(image_source(*image), error, waiting)) {
                const size_t tokens = image->live.ids.size();
                bool back = true;
                if (image->from_slot) cache.put_slot(std::move(*image), SIZE_MAX);
                else back = cache.put(std::move(*image));
                basalt::log::warn("basalt serve", "conversation cache: %zu tokens not moved to disk (%s); %s", tokens,
                                  error.c_str(), back ? "they stay in RAM" : "dropped");
                break;
            }
            ++r.written;
        }
        ++r.left;
        r.bytes += image->bytes();
        image.reset();
        r.admitted = admitted();
    }
    return r;
}

uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed) {
    uint64_t h = seed, size = 0;
    basalt::platform::file_size(path, size);
    h = conversation_store_hash(&size, sizeof size, h);
    const int fd = basalt::platform::open_fd_utf8(path);
    std::vector<uint8_t> buf((size_t) 64 << 10);
    const uint64_t n = std::min<uint64_t>(buf.size(), size);
    for (int i = 0; i < 16 && fd >= 0 && n > 0; ++i) {
        const uint64_t off = (size - n) / 15 * (uint64_t) i;
        if (!basalt::platform::pread_all(fd, buf.data(), n, off)) break;
        h = conversation_store_hash(buf.data(), (size_t) n, h);
    }
    basalt::platform::close_fd(fd);
    return h;
}

}  // namespace basalt::core
