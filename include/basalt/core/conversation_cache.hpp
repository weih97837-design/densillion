// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "basalt/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <new>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// Monotonic nanoseconds for the value policy's idle-time weight (SavedConversation's parked_at / last_hit).
inline uint64_t conversation_monotonic_ns() {
    return (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
}

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
                for (size_t i = 0; i < p.blocks.size(); ++i) {
                    const Block& c = p.blocks[i];
                    if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
                    if (at == p.blocks.size()) { at = i; continue; }
                    const Block& o = p.blocks[at];
                    const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
                    if (cl != ol ? cl : c.bytes < o.bytes) at = i;
                }
                if (at < p.blocks.size()) {
                    Block& c = p.blocks[at];
                    T* r = static_cast<T*>(c.ptr);
                    const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
                    if (c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                        c.ptr = static_cast<uint8_t*>(c.ptr) + take;
                        c.bytes -= take;
                        p.out[r] = take;
                    } else {
                        if (c.bytes != bytes) p.out[r] = c.bytes;
                        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                    }
                    return r;
                }
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (in(p.reserved, p.blocks[i].ptr)) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (const auto& r : p.reserved) n += r.second;
        return n;
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        std::mutex mu;
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
    };
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    /// What took the checkpoint: the end of a prompt, a fixed stride inside a long one, or the end of the system prompt.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity() +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

inline constexpr std::array<CheckpointBytes ConversationCheckpoint::*, 5> kConversationStates = {
    &ConversationCheckpoint::state_a, &ConversationCheckpoint::state_b, &ConversationCheckpoint::state_c,
    &ConversationCheckpoint::state_d, &ConversationCheckpoint::state_e};

/// A parked checkpoint's state array while the cache holds it apart from the checkpoint (whose field is then empty),
/// so that parked conversations with the same bytes there hold them once.
struct ConversationParkedState {
    size_t checkpoint = 0, field = 0;   ///< into checkpoints and kConversationStates
    std::shared_ptr<CheckpointBytes> bytes;
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    /// A draft layer whose pages may hold another sequence's cells below some cell: the first cell they hold as
    /// written (-1: not known; such an image proves no draft window)
    int64_t held_from = -1;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    for (auto& c : checks) {
        const bool whole = c.stage_parts.size() == stages;
        out.complete.push_back(whole);
        if (!whole) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part = std::move(c.stage_parts[k]);
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.stage_parts.clear();
            out.parts[k].push_back(std::move(part));
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): outside the byte budget
    bool from_slot = false;
    // Value-eviction bookkeeping (the RAM tier only): how many requests took it since it first parked, and the
    // monotonic nanoseconds it parked and was last taken (0: never stamped)
    uint64_t hits = 0, parked_at = 0, last_hit = 0;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    // the RAM tier only, empty outside it: the checkpoint states it holds apart (bytes() does not count them)
    std::vector<ConversationParkedState> parked_states;

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(c.ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

inline const uint8_t* conversation_block_data(const ConversationBuffer::Chunk& c) { return c.data.get(); }
inline size_t conversation_block_capacity(const ConversationBuffer::Chunk& c) { return c.capacity; }
inline const uint8_t* conversation_block_data(const CheckpointBytes& b) { return b.data(); }
inline size_t conversation_block_capacity(const CheckpointBytes& b) { return b.capacity(); }

/// A hash of a few bytes of each page: it only picks the candidates, which a full compare then confirms, so a block
/// that matches no other costs next to nothing.
inline uint64_t conversation_sample_hash(const uint8_t* p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    const auto mix = [&h](const uint8_t* at, size_t count) {
        for (size_t i = 0; i < count; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, at + i, std::min<size_t>(8, count - i));
            h = (h ^ w) * 0x100000001B3ull;
            h ^= h >> 29;
        }
    };
    for (size_t at = 0; at < n; at += 4096) mix(p + at, std::min<size_t>(64, n - at));
    if (n > 64) mix(p + n - 64, 64);
    return h;
}

/// The blocks (K/V segments, or checkpoint state arrays) of what a cache holds, each counted once however many refer
/// to it: as budgeted while any budgeted holder does, else as an idle slot's.  It keeps a reference of its own, so a
/// block here is never written: a buffer that still refers to one copies it first.
template <class Block>
class ConversationLedger {
public:
    using Ref = std::shared_ptr<Block>;
    /// `block` replaced by a held one of the same capacity and bytes [0, size), when there is one.
    void share(Ref& block, size_t size) const {
        if (held_.count(block.get()) != 0) return;
        const uint8_t* data = conversation_block_data(*block);
        const auto range = by_hash_.equal_range(conversation_sample_hash(data, size));
        for (auto it = range.first; it != range.second; ++it) {
            const Held& h = held_.at(it->second);
            if (h.size == size && conversation_block_capacity(*h.block) == conversation_block_capacity(*block) &&
                std::memcmp(conversation_block_data(*h.block), data, size) == 0) {
                block = h.block;
                return;
            }
        }
    }
    void add(const Ref& block, size_t size, bool slot) {
        const auto [it, fresh] = held_.try_emplace(block.get());
        Held& h = it->second;
        if (fresh) {
            h.block = block;
            h.size = size;
            h.hash = conversation_sample_hash(conversation_block_data(*block), size);
            by_hash_.emplace(h.hash, block.get());
            total_ += conversation_block_capacity(*block);
        }
        slot_only_ -= slot_only_of(h);
        ++(slot ? h.slot : h.budgeted);
        slot_only_ += slot_only_of(h);
    }
    void remove(const Ref& block, bool slot) {
        const auto it = held_.find(block.get());
        if (it == held_.end()) return;
        Held& h = it->second;
        slot_only_ -= slot_only_of(h);
        --(slot ? h.slot : h.budgeted);
        slot_only_ += slot_only_of(h);
        if (h.slot != 0 || h.budgeted != 0) return;
        total_ -= conversation_block_capacity(*h.block);
        const auto range = by_hash_.equal_range(h.hash);
        for (auto at = range.first; at != range.second; ++at)
            if (at->second == it->first) { by_hash_.erase(at); break; }
        held_.erase(it);
    }
    void clear() {
        held_.clear();
        by_hash_.clear();
        total_ = slot_only_ = 0;
    }
    size_t total() const { return total_; }
    size_t slot_only() const { return slot_only_; }
    size_t holders(const Block* block) const {
        const auto it = held_.find(block);
        return it == held_.end() ? 0 : it->second.budgeted + it->second.slot;
    }
    /// Whether one more holder of this kind adds nothing to that kind's bytes.
    bool counted(const Block* block, bool slot) const {
        const auto it = held_.find(block);
        return it != held_.end() && (slot || it->second.budgeted != 0);
    }

private:
    struct Held {
        Ref block;
        size_t size = 0;
        uint64_t hash = 0;
        size_t budgeted = 0, slot = 0;
    };
    static size_t slot_only_of(const Held& h) {
        return h.budgeted == 0 && h.slot != 0 ? conversation_block_capacity(*h.block) : 0;
    }
    std::unordered_map<const Block*, Held> held_;
    std::unordered_multimap<uint64_t, const Block*> by_hash_;
    size_t total_ = 0, slot_only_ = 0;
};

/// fn(chunk, size) for every K/V segment of `layers`, of an image (its stage images too) and of retained buffers.
template <class Layers, class Fn>
void conversation_kv_chunks(Layers& layers, Fn& fn) {
    for (auto& l : layers)
        for (auto* b : {&l.k, &l.v, &l.k_scale, &l.v_scale, &l.pooled}) b->for_chunks(fn);
}
template <class Image, class Fn>
void conversation_image_chunks(Image& image, Fn& fn) {
    conversation_kv_chunks(image.kv, fn);
    for (auto& s : image.stage_images) conversation_image_chunks(s, fn);
}
template <class Reuse, class Fn>
void conversation_reuse_chunks(Reuse& reuse, Fn& fn) {
    conversation_kv_chunks(reuse.kv, fn);
    for (auto& s : reuse.stages) conversation_reuse_chunks(s, fn);
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots, bool value_eviction = false)
        : budget_(budget), slots_(slots), value_eviction_(value_eviction) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// the RAM held: every shared K/V segment and checkpoint state once
    size_t bytes() const { return own_ + reuse_own_ + chunks_.total() + states_.total(); }
    size_t size() const { return entries_.size(); }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_own_ + chunks_.slot_only() + states_.slot_only(); }
    size_t evictions() const { return evictions_; }
    /// the entry at `index` was just taken for a request: it paid for its RAM, so the value policy weighs its
    /// reuse. Out-of-range indices are ignored.
    void note_hit(size_t index) {
        if (index >= entries_.size()) return;
        entries_[index].hits += 1;
        entries_[index].last_hit = conversation_monotonic_ns();
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `owner`: the session the buffers were restored into; only that session's own state may be captured with them.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const void* owner = nullptr) {
        drop_reuse();
        reuse_owner_ = owner;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}});
        if (!enabled()) return;
        auto share_chunk = [&](auto& chunk, size_t size) { chunks_.share(chunk, size); };
        conversation_reuse_chunks(candidate, share_chunk);
        size_t in_chunks = 0, fresh = 0;
        std::unordered_set<const void*> seen;
        auto count = [&](const auto& chunk, size_t) {
            in_chunks += chunk->capacity;
            if (seen.insert(chunk.get()).second && !chunks_.counted(chunk.get(), false)) fresh += chunk->capacity;
        };
        conversation_reuse_chunks(std::as_const(candidate), count);
        const size_t own = candidate.bytes() - in_chunks;
        if (budgeted_bytes() > budget_ || own + fresh > budget_ - budgeted_bytes()) return;
        reuse_ = std::move(candidate);
        reuse_own_ = own;
        auto hold_chunk = [&](const auto& chunk, size_t size) { chunks_.add(chunk, size, false); };
        conversation_reuse_chunks(std::as_const(reuse_), hold_chunk);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) drop_reuse();
    }
    // Buffers retained for another session (a batch slot's, or the one a slot's copy has since overwritten) hold
    // another conversation's K/V: they are dropped, never handed to this session's capture.
    void drop_reuse_unless(const void* owner) {
        if (owner != reuse_owner_) drop_reuse();
    }
    ConversationKvReuse take_reuse(const void* owner = nullptr) {
        drop_reuse_unless(owner);
        release_reuse();
        return std::exchange(reuse_, {});
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() - slot_count_ < slots_ && budgeted_bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// `m` reaches its entry through a checkpoint the entry holds a deeper one than: the prompt shares the
    /// conversation's start (a system prompt) and leaves it before its last turn boundary, so it is another
    /// conversation by the rule drop_superseded keeps one by.  A request copies that checkpoint out and the entry
    /// stays parked; a match through the deepest checkpoint, or the live tokens, is the conversation itself.
    bool shares_start_only(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size()) return false;
        for (const auto& c : entries_[m.index].checkpoints)
            if ((int64_t) c.ids.size() > m.tokens) return true;
        return false;
    }

    /// The entry comes out whole; what it shared stays with the others.
    SavedConversation take(size_t index) {
        (void) entries_.at(index);
        return leave(index, true);
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // The idle slots' conversations are outside the budget: they stay.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        make_room_for([incoming] { return incoming; }, budget_ - held);
        return true;
    }

    /// An idle batch slot's conversation, out of VRAM: kept up to `keep` slots regardless of the byte budget (the caller
    /// has admitted its RAM), and when the cache is enabled (`conversation-cache-mib > 0`) up to `max(keep, slots_)`
    /// distinct conversations within `budget_` so serial multi-session workflows (e.g. planner/worker hand-offs with
    /// `max-running=1`) keep waiting conversations parked; the longest parked leaves first (to disk when spilling).
    void put_slot(SavedConversation&& image, size_t keep) {
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        const size_t limit = keep == 0 ? 0 : (enabled() ? std::max(keep, slots_) : keep);
        if (limit != 0) {
            thin_checkpoints(image);
            share(image);
        }
        while (slot_count_ > 0 &&
               (slot_count_ >= limit ||
                (enabled() && slot_count_ >= keep && slot_bytes() + added_bytes(image, true) > budget_)) &&
               evict_oldest(true)) {}
        if (limit == 0) {
            if (spill_) spilled_.push_back(std::move(image));
            return;
        }
        image.from_slot = true;
        image.parked_at = image.last_hit = conversation_monotonic_ns();
        entries_.push_back(std::move(image));
        hold(entries_.back());
    }

    /// The caller's own PHYSICAL-RAM admission of a snapshot `need` it knows
    /// and the cache does not: shed the oldest parked conversations, the
    /// budgeted ones first and then the idle slots' (a shared KV pool parks
    /// only those, and its keep rule counts slots, not RAM), until the caller's
    /// recheck passes or the park tier is gone; returns how many were shed.
    /// make_room evicts this way for the CONTAINER budget; without this loop
    /// the RAM gate refuses every new session while every old park stays.
    template <class Fits>
    size_t evict_until_fits(Fits fits) { return evict_until_fits(fits, [] {}); }

    /// With spilling on, evict_oldest only MOVES the park into spilled_ (which otherwise
    /// waits for the RAM guard to drain it), so the RAM this gate is short of comes back
    /// only once drain() hands those parks to the tier below; without that the loop can
    /// empty the park tier and free nothing.
    template <class Fits, class Drain>
    size_t evict_until_fits(Fits fits, Drain drain) {
        size_t n = 0;
        while (!fits()) {
            if (!evict_oldest(false) && !evict_oldest(true)) break;
            ++n;
            if (spill_) drain();
        }
        return n;
    }

    /// Which parked conversations the tier below holds already: under pressure those of a kind leave first, and they
    /// are not handed to it again.
    void set_stored(std::function<bool(const SavedConversation&)> stored) { stored_ = std::move(stored); }
    /// Parked conversations whose K/V is smaller than their checkpoints' states keep only the root (system prompt) and
    /// the deepest checkpoint.
    void set_thin_checkpoints(bool on) { thin_ = on; }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec == cvec && deepest && !deepest->ids.empty() && held(*deepest)) {
                (void) leave(i, false);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    size_t superseded() const { return superseded_; }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear() {
        const size_t freed = bytes();
        if (spill_)
            while (!entries_.empty()) evict_to_spill(0, stored_ && stored_(entries_.front()));
        entries_.clear();
        reuse_ = {};
        reuse_owner_ = nullptr;
        chunks_.clear();
        states_.clear();
        own_ = slot_own_ = reuse_own_ = 0;
        slot_count_ = 0;
        return freed;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        thin_checkpoints(image);
        share(image);
        make_room_for([&] { return added_bytes(image, false); }, budget_ - held);
        image.from_slot = false;
        image.parked_at = image.last_hit = conversation_monotonic_ns();   // a re-park after take() keeps `hits`
        entries_.push_back(std::move(image));
        hold(entries_.back());
        return true;
    }

private:
    size_t budgeted_bytes() const { return bytes() - slot_bytes(); }
    // Evicts until `incoming()` more budgeted bytes fit in `room` and a slot is free; what an image adds depends on
    // what is still held, so it is asked again after each eviction.
    template <class Incoming>
    void make_room_for(Incoming incoming, size_t room) {
        if (budgeted_bytes() + incoming() > room) drop_reuse();
        while (entries_.size() - slot_count_ >= slots_ || budgeted_bytes() + incoming() > room)
            if (!evict_oldest(false)) break;
    }
    // an image about to be parked takes the held blocks where its bytes are the same
    void share(SavedConversation& e) {
        auto chunk = [&](auto& ref, size_t size) { chunks_.share(ref, size); };
        conversation_image_chunks(e, chunk);
        for (size_t j = 0; j < e.checkpoints.size(); ++j)
            for (size_t f = 0; f < kConversationStates.size(); ++f) {
                CheckpointBytes& field = e.checkpoints[j].*kConversationStates[f];
                if (field.empty()) continue;
                auto ref = std::make_shared<CheckpointBytes>(std::move(field));
                field = CheckpointBytes();
                states_.share(ref, ref->size());   // a duplicate's own bytes are freed here
                e.parked_states.push_back({j, f, std::move(ref)});
            }
    }
    // what a shared image would add to the bytes of its kind
    size_t added_bytes(const SavedConversation& e, bool slot) const {
        size_t in_chunks = 0, fresh = 0;
        std::unordered_set<const void*> seen;
        auto chunk = [&](const auto& ref, size_t) {
            in_chunks += ref->capacity;
            if (seen.insert(ref.get()).second && !chunks_.counted(ref.get(), slot)) fresh += ref->capacity;
        };
        conversation_image_chunks(e, chunk);
        for (const auto& s : e.parked_states)
            if (seen.insert(s.bytes.get()).second && !states_.counted(s.bytes.get(), slot)) fresh += s.bytes->capacity();
        return e.bytes() - in_chunks + fresh;
    }
    // the bookkeeping of an entry that has entered `entries_`, and of one about to leave it
    void hold(const SavedConversation& e) {
        size_t in_chunks = 0;
        auto chunk = [&](const auto& ref, size_t size) {
            in_chunks += ref->capacity;
            chunks_.add(ref, size, e.from_slot);
        };
        conversation_image_chunks(e, chunk);
        for (const auto& s : e.parked_states) states_.add(s.bytes, s.bytes->size(), e.from_slot);
        const size_t own = e.bytes() - in_chunks;
        own_ += own;
        if (e.from_slot) { slot_own_ += own; ++slot_count_; }
    }
    void forget(const SavedConversation& e) {
        size_t in_chunks = 0;
        auto chunk = [&](const auto& ref, size_t) {
            in_chunks += ref->capacity;
            chunks_.remove(ref, e.from_slot);
        };
        conversation_image_chunks(e, chunk);
        for (const auto& s : e.parked_states) states_.remove(s.bytes, e.from_slot);
        const size_t own = e.bytes() - in_chunks;
        own_ -= own;
        if (e.from_slot) { slot_own_ -= own; --slot_count_; }
    }
    // Takes entry `at` out.  `whole`: with its checkpoint states back in place, a copy of those another entry holds too
    // (bad_alloc leaves the cache as it was); else without them, for an entry that is only dropped.
    SavedConversation leave(size_t at, bool whole) {
        SavedConversation& e = entries_[at];
        std::vector<CheckpointBytes> copies(whole ? e.parked_states.size() : size_t(0));
        for (size_t i = 0; i < copies.size(); ++i) {
            const CheckpointBytes& from = *e.parked_states[i].bytes;
            if (states_.holders(&from) < 2) continue;
            copies[i].resize(from.size());
            std::memcpy(copies[i].data(), from.data(), from.size());
        }
        forget(e);
        for (size_t i = 0; i < copies.size(); ++i) {
            ConversationParkedState& s = e.parked_states[i];
            CheckpointBytes& field = e.checkpoints[s.checkpoint].*kConversationStates[s.field];
            if (copies[i].empty()) field = std::move(*s.bytes);
            else field = std::move(copies[i]);
        }
        e.parked_states.clear();
        SavedConversation out = std::move(e);
        entries_.erase(entries_.begin() + (std::ptrdiff_t) at);
        return out;
    }
    // entry `at` leaves under pressure: to the tier below, unless that holds it already or RAM cannot make it whole
    void evict_to_spill(size_t at, bool stored) {
        if (spill_ && !stored) {
            try {
                spilled_.reserve(spilled_.size() + 1);
                spilled_.push_back(leave(at, true));
                return;
            } catch (const std::bad_alloc&) {}
        }
        (void) leave(at, false);
    }
    void release_reuse() {
        auto chunk = [&](const auto& ref, size_t) { chunks_.remove(ref, false); };
        conversation_reuse_chunks(std::as_const(reuse_), chunk);
        reuse_own_ = 0;
    }
    void drop_reuse() {
        release_reuse();
        reuse_ = {};
    }
    void thin_checkpoints(SavedConversation& e) const {
        std::vector<ConversationCheckpoint>& cks = e.checkpoints;
        if (!thin_ || !e.stage_images.empty() || cks.size() < 2) return;
        size_t kv = 0, states = 0, deepest = 0, shallowest = 0;
        bool root = false;
        for (const auto& k : e.kv) kv += k.bytes();
        for (size_t i = 0; i < cks.size(); ++i) {
            if (!cks[i].stage_parts.empty()) return;
            for (const auto field : kConversationStates) states += (cks[i].*field).capacity();
            if (cks[i].ids.size() > cks[deepest].ids.size()) deepest = i;
            if (cks[i].ids.size() < cks[shallowest].ids.size()) shallowest = i;
            root = root || cks[i].source == ConversationCheckpoint::kRoot;
        }
        if (kv >= states) return;
        std::vector<ConversationCheckpoint> kept;
        for (size_t i = 0; i < cks.size(); ++i)   // without a marked root the shortest stands for it
            if (i == deepest || cks[i].source == ConversationCheckpoint::kRoot || (!root && i == shallowest))
                kept.push_back(std::move(cks[i]));
        cks = std::move(kept);
    }
    // the entry that leaves first: under Lru the oldest of one kind (an idle slot's or a budgeted one); under the
    // value policy the lowest score instead -- expected prefill tokens saved per MiB of RAM kept, (1 + hits) over
    // the hours idle since the last take. Either policy picks within the kind asked for: each kind has its own
    // limit, and an idle slot's park is usually the one the next turn makes room for. False when there is none of
    // that kind.
    bool evict_oldest(bool from_slot) {
        size_t pick = entries_.size();
        double best = 0;
        bool stored = false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot) continue;
            const bool below = stored_ && stored_(entries_[i]);   // cheap to lose: those go first
            if (pick != entries_.size() && stored && !below) continue;
            const double score = value_eviction_ ? eviction_score(entries_[i]) : 0;   // Lru: the first stays picked
            if (pick == entries_.size() || (below && !stored) || score < best) {
                pick = i;
                best = score;
                stored = below;
            }
        }
        if (pick == entries_.size()) return false;
        evict_to_spill(pick, stored);
        ++evictions_;
        return true;
    }
    /// the value policy's eviction score: expected prefill tokens saved per MiB of RAM kept, damped by idle time; a
    /// shared block counts to each of its holders in equal parts
    double eviction_score(const SavedConversation& e) const {
        const double hours = (double) (conversation_monotonic_ns() - e.last_hit) / 3600e9;
        const double weight = (double) (1 + e.hits) / (1.0 + hours);
        size_t in_chunks = 0;
        double shared = 0;
        auto chunk = [&](const auto& ref, size_t) {
            in_chunks += ref->capacity;
            shared += (double) ref->capacity / (double) std::max<size_t>(1, chunks_.holders(ref.get()));
        };
        conversation_image_chunks(e, chunk);
        for (const auto& s : e.parked_states)
            shared += (double) s.bytes->capacity() / (double) std::max<size_t>(1, states_.holders(s.bytes.get()));
        const double mib = ((double) (e.bytes() - in_chunks) + shared) / (1024.0 * 1024.0);
        return mib > 0 ? weight * (double) e.live.ids.size() / mib : 0;
    }
    size_t budget_ = 0, slots_ = 0, evictions_ = 0, superseded_ = 0;
    // what is not in the ledgers: of the parked entries (the idle slots' part of it) and of the retained buffers
    size_t own_ = 0, slot_own_ = 0, reuse_own_ = 0, slot_count_ = 0;
    ConversationLedger<ConversationBuffer::Chunk> chunks_;
    ConversationLedger<CheckpointBytes> states_;
    std::function<bool(const SavedConversation&)> stored_;
    bool thin_ = false;
    bool value_eviction_ = false;
    std::deque<SavedConversation> entries_; // oldest first; the value policy removes budgeted entries by score
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
};

} // namespace basalt::core
