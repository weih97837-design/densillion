// include/basalt/core/conversation_cache_ledger.hpp - the RAM tier's dedup ledger: each K/V segment or checkpoint
// state array counted once however many hold it, and the walks over an image's segments (split from
// conversation_cache.hpp).
#pragma once

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_cache_checkpoint.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace basalt::core {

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
/// to it.  Its holders are of three kinds: budgeted parks, idle slots' parks and the retained buffers.  It keeps a
/// reference of its own, so a block here is never written: a buffer that still refers to one copies it first.
template <class Block>
class ConversationLedger {
public:
    using Ref = std::shared_ptr<Block>;
    static constexpr int kBudgeted = 0, kSlot = 1, kRetained = 2;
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
    void add(const Ref& block, size_t size, int kind) {
        const auto [it, fresh] = held_.try_emplace(block.get());
        Held& h = it->second;
        if (fresh) {
            h.block = block;
            h.size = size;
            h.hash = conversation_sample_hash(conversation_block_data(*block), size);
            by_hash_.emplace(h.hash, block.get());
            total_ += conversation_block_capacity(*block);
        }
        untally(h);
        ++h.count[kind];
        tally(h);
    }
    void remove(const Ref& block, int kind) {
        const auto it = held_.find(block.get());
        if (it == held_.end()) return;
        Held& h = it->second;
        untally(h);
        --h.count[kind];
        tally(h);
        if (h.count[kBudgeted] != 0 || h.count[kSlot] != 0 || h.count[kRetained] != 0) return;
        total_ -= conversation_block_capacity(*h.block);
        const auto range = by_hash_.equal_range(h.hash);
        for (auto at = range.first; at != range.second; ++at)
            if (at->second == it->first) { by_hash_.erase(at); break; }
        held_.erase(it);
    }
    void clear() {
        held_.clear();
        by_hash_.clear();
        total_ = slot_only_ = parked_ = 0;
    }
    /// every block once
    size_t total() const { return total_; }
    /// the blocks only idle slots' parks hold
    size_t slot_only() const { return slot_only_; }
    /// the blocks a park holds (not only the retained buffers)
    size_t parked() const { return parked_; }
    size_t holders(const Block* block) const {
        const auto it = held_.find(block);
        return it == held_.end() ? 0
                                 : it->second.count[kBudgeted] + it->second.count[kSlot] + it->second.count[kRetained];
    }
    /// Whether one more holder adds nothing to the bytes held.
    bool counted(const Block* block) const { return held_.count(block) != 0; }

private:
    struct Held {
        Ref block;
        size_t size = 0;
        uint64_t hash = 0;
        size_t count[3] = {0, 0, 0};
    };
    void untally(const Held& h) {
        slot_only_ -= slot_only_of(h);
        parked_ -= parked_of(h);
    }
    void tally(const Held& h) {
        slot_only_ += slot_only_of(h);
        parked_ += parked_of(h);
    }
    static size_t slot_only_of(const Held& h) {
        return h.count[kBudgeted] == 0 && h.count[kRetained] == 0 && h.count[kSlot] != 0
            ? conversation_block_capacity(*h.block) : 0;
    }
    static size_t parked_of(const Held& h) {
        return h.count[kBudgeted] != 0 || h.count[kSlot] != 0 ? conversation_block_capacity(*h.block) : 0;
    }
    std::unordered_map<const Block*, Held> held_;
    std::unordered_multimap<uint64_t, const Block*> by_hash_;
    size_t total_ = 0, slot_only_ = 0, parked_ = 0;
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

} // namespace basalt::core
