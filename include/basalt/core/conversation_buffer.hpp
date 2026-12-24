#pragma once

#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace basalt::core {

class ConversationSegmentPool;

// Snapshot-owned host storage. Appending never relocates existing payloads;
// only the small segment directory can move. A copy of a buffer has segments of
// its own; parked conversations with the same bytes share them (ConversationCache),
// and every write to a shared one copies it first, so no buffer's write changes
// another's bytes.
class ConversationBuffer {
public:
    /// small enough that the shared start of two conversations (a system prompt's K/V) is mostly whole segments
    static constexpr size_t segment_bytes = 256 * 1024;
    struct Chunk {
        explicit Chunk(size_t n) : data(new uint8_t[n]), capacity(n) {}
        std::unique_ptr<uint8_t[]> data;   ///< not zeroed: the writer of a byte fills it
        size_t capacity;
    };
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer& other) : segments_(other.segments_), size_(other.size_) {
        for (auto& segment : segments_) segment.chunk = duplicate(segment);
    }
    ConversationBuffer& operator=(const ConversationBuffer& other) {
        if (this != &other) *this = ConversationBuffer(other);
        return *this;
    }
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    size_t bytes() const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& segment : segments_) n += segment.chunk->capacity;
        return n;
    }
    size_t full_segments() const {
        size_t n = 0;
        for (const auto& segment : segments_)
            if (segment.size == segment.capacity() && segment.capacity() == segment_bytes) ++n;
        return n;
    }
    // Includes the old directory while reserve allocates its replacement.
    // Saturation makes an overflowing estimate fail admission before resize.
    // `held_refs`: references to every chunk that are no other owner (the cache's ledger holding a retained image).
    size_t allocation_peak(size_t n, bool compact_growth = false, long held_refs = 0) const {
        size_t total = bytes();
        for (const auto& segment : segments_)   // a write copies a shared segment first
            if (segment.chunk.use_count() > 1 + held_refs && !add(total, segment.chunk->capacity)) return SIZE_MAX;
        if (n <= size_) return total;
        const size_t spare = segments_.empty() ? 0 : segments_.back().chunk->capacity - segments_.back().size;
        const size_t extra = n - size_ - std::min(n - size_, spare);
        const size_t full = extra / segment_bytes, tail = extra % segment_bytes;
        if (!add(total, full * segment_bytes)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full ? segment_bytes :
                segments_.empty() ? 0 : segments_.back().capacity(), size_ != 0, compact_growth))) return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { grow_or_shrink(n, &value); }
    /// The same without writing the new bytes: for a caller that overwrites every one of them (a read from a file).
    void resize_for_overwrite(size_t n, ConversationSegmentPool* pool = nullptr, bool compact_growth = false) {
        grow_or_shrink(n, nullptr, pool, compact_growth);
    }
    void pop_back() { resize(size_ - 1); }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    // The non-const one is a write: it takes its own copy of a shared segment.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        return visit_impl(*this, offset, count, [&](auto& segment, size_t in, size_t n, size_t at) {
            own(segment);
            return fn(segment.chunk->data.get() + in, n, at);
        });
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, [&](const auto& segment, size_t in, size_t n, size_t at) {
            return fn(static_cast<const uint8_t*>(segment.chunk->data.get()) + in, n, at);
        });
    }
    /// The cache's sharing: fn(chunk, bytes of it in use) per segment.  It may put in a chunk's place only another of
    /// the same capacity holding the same bytes.
    template<class Fn> void for_chunks(Fn&& fn) {
        for (auto& segment : segments_) fn(segment.chunk, segment.size);
    }
    template<class Fn> void for_chunks(Fn&& fn) const {
        for (const auto& segment : segments_) fn(segment.chunk, segment.size);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + at - offset, p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size - x, right.size - y);
            if (std::memcmp(left.chunk->data.get() + x, right.chunk->data.get() + y, n)) return false;
            x += n; y += n;
            if (x == left.size) { ++a; x = 0; }
            if (y == right.size) { ++b; y = 0; }
        }
        return true;
    }

private:
    struct Segment {
        std::shared_ptr<Chunk> chunk;
        size_t size = 0;   ///< this buffer's bytes of the chunk
        size_t capacity() const { return chunk ? chunk->capacity : 0; }
    };
    friend class ConversationSegmentPool;
    // a recycled chunk of a compatible capacity from `pool`, or none (an empty chunk pointer)
    static Segment take_segment(ConversationSegmentPool* pool, size_t capacity);
    static std::shared_ptr<Chunk> duplicate(const Segment& segment) {
        auto copy = std::make_shared<Chunk>(segment.chunk->capacity);
        std::memcpy(copy->data.get(), segment.chunk->data.get(), segment.size);
        return copy;
    }
    // the segment's chunk for writing: a copy of its bytes when another holder refers to it
    static void own(Segment& segment) {
        if (segment.chunk.use_count() == 1) {
            std::atomic_thread_fence(std::memory_order_acquire);   // after another thread's last read of it
            return;
        }
        segment.chunk = duplicate(segment);
    }
    void grow_or_shrink(size_t n, const uint8_t* value, ConversationSegmentPool* pool = nullptr, bool compact_growth = false) {
        if (n > size_) {
            const bool growing = size_ != 0;
            const size_t spare = segments_.empty() ? 0 : segments_.back().chunk->capacity - segments_.back().size;
            const size_t extend = std::min(n - size_, spare);
            const size_t extra = n - size_ - extend;
            segments_.reserve(segments_.size() + extra / segment_bytes + (extra % segment_bytes != 0));
            if (extend) {
                Segment& last = segments_.back();
                own(last);
                if (value) std::memset(last.chunk->data.get() + last.size, *value, extend);
                last.size += extend;
                size_ += extend;
            }
            while (size_ < n) {
                const size_t count = std::min(segment_bytes, n - size_);
                const size_t previous = segments_.empty() ? 0 : segments_.back().capacity();
                const size_t capacity = segment_capacity(count, previous, growing, compact_growth);
                Segment segment = take_segment(pool, capacity);
                if (!segment.chunk) segment.chunk = std::make_shared<Chunk>(capacity);
                segment.size = count;
                if (value) std::memset(segment.chunk->data.get(), *value, count);
                segments_.push_back(std::move(segment));
                size_ += count;
            }
        } else {   // the chunks are not touched: only this buffer's view of them shrinks
            while (!segments_.empty() && size_ - segments_.back().size >= n) {
                size_ -= segments_.back().size;
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().size -= size_ - n;
            size_ = n;
        }
    }
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by segment_bytes. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, bool compact_growth = false) {
        if (!growing) return count;
        const size_t grown =
            std::max(count, std::min(segment_bytes, std::max<size_t>(65536, std::min(previous, segment_bytes/2)*2)));
        // Retained media-sized tails must not fund another media-sized reserve for a short append (with 256 KiB
        // segments the geometric reserve is below this bound already).
        if (compact_growth) return std::min(grown, std::max(count, std::min<size_t>(segment_bytes, 256 * 1024)));
        return grown;
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size;
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment, offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
};

// Only completed full segments are interchangeable without changing the image's allocation or copy layout.  A chunk
// another buffer still refers to (a parked conversation sharing it) is never taken: only this buffer's own ones are.
class ConversationSegmentPool {
public:
    ConversationSegmentPool() = default;
    ConversationSegmentPool(ConversationSegmentPool&&) noexcept = default;
    ConversationSegmentPool& operator=(ConversationSegmentPool&&) noexcept = default;
    size_t bytes() const {
        size_t n = 0;
        for (const auto& segment : free_) n += segment.capacity();
        return n;
    }
    size_t reusable_bytes(const std::vector<size_t>& sizes) const {
        std::vector<bool> used(free_.size());
        size_t bytes = 0;
        for (size_t n : sizes) {
            for (size_t i = free_.size(); i-- > 0;) {
                const size_t cap = free_[i].capacity();
                if (used[i] || !compatible(cap, n)) continue;
                used[i] = true;
                bytes += n;
                break;
            }
        }
        return bytes;
    }
    // Keep compatible ready allocations for a replacement plan; discard only
    // unmatched allocations so obsolete tails cannot occupy the shared cap.
    std::vector<size_t> retain_for(const std::vector<size_t>& sizes) {
        std::vector<bool> used(free_.size());
        std::vector<size_t> missing;
        for (size_t n : sizes) {
            bool found = false;
            for (size_t i = free_.size(); i-- > 0;) {
                if (used[i] || !compatible(free_[i].capacity(), n)) continue;
                used[i] = true;
                found = true;
                break;
            }
            if (!found) missing.push_back(n);
        }
        for (size_t i = free_.size(); i-- > 0;)
            if (!used[i]) free_.erase(free_.begin() + (std::ptrdiff_t) i);
        return missing;
    }
    void clear(bool reclaim_heap = true) {
        const bool freed = !free_.empty();
        std::vector<ConversationBuffer::Segment>().swap(free_);
        if (freed && reclaim_heap) basalt::platform::release_free_heap();
    }
    void trim(size_t segments, bool reclaim_heap = true) {
        if (segments == 0) clear(reclaim_heap);
        else if (free_.size() > segments) {
            free_.resize(segments);
            if (reclaim_heap) basalt::platform::release_free_heap();
        }
    }

    // Consumes a buffer that is no longer eligible for restore.
    void recycle(ConversationBuffer& buffer, size_t limit_bytes, bool tails = false) {
        size_t held = bytes();
        for (auto& segment : buffer.segments_) {
            if (held > limit_bytes || segment.capacity() > limit_bytes - held) continue;
            if (!segment.chunk || segment.size != segment.capacity() ||
                (!tails && segment.capacity() != ConversationBuffer::segment_bytes)) continue;
            if (segment.chunk.use_count() != 1) continue;   // shared: another holder still reads it
            std::atomic_thread_fence(std::memory_order_acquire);   // after another thread's last read of it
            try {
                held += segment.capacity();
                free_.push_back(std::move(segment));
            } catch (const std::bad_alloc&) {
                break;  // recycling is optional
            }
        }
        buffer = ConversationBuffer{};
    }

private:
    friend class ConversationBuffer;
    static bool compatible(size_t capacity, size_t need) {
        return capacity >= need && capacity - need <= std::max<size_t>(65536, need / 8);
    }
    std::vector<ConversationBuffer::Segment> free_;
};

inline ConversationBuffer::Segment ConversationBuffer::take_segment(ConversationSegmentPool* pool, size_t capacity) {
    if (!pool) return {};
    for (size_t i = pool->free_.size(); i-- > 0;) {
        if (!ConversationSegmentPool::compatible(pool->free_[i].capacity(), capacity)) continue;
        Segment segment = std::move(pool->free_[i]);
        pool->free_.erase(pool->free_.begin() + (std::ptrdiff_t) i);
        return segment;
    }
    return {};
}

} // namespace basalt::core
