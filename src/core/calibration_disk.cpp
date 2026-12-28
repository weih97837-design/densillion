// src/core/calibration_disk.cpp - the disk tier's read probe: a bounded file of incompressible bytes in the cache
// directory's own folder, read as the disk tier's own reads read an image, then removed.
#include "basalt/core/calibration.hpp"

#include "calibration_internal.hpp"

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core::calibration {

namespace {

namespace pf = basalt::platform;
using detail::hex16;
using detail::splitmix64;

// A multiple of `align` at or above `want`.
uint64_t aligned_up(uint64_t want, uint32_t align) {
    const uint64_t v = std::max<uint64_t>(want, align);
    return v % align ? v + align - v % align : v;
}

// The probe file and its aligned buffers. The file closes first: its close waits for the reads still in flight, and
// they write into the buffers.
struct ProbeFile {
    pf::DirectFile file;
    uint8_t* piece = nullptr;
    uint8_t* small = nullptr;
    std::vector<uint8_t*> readers;
    ~ProbeFile() {
        file.close();
        for (uint8_t* p : readers) pf::DirectFile::free_aligned(p);
        pf::DirectFile::free_aligned(small);
        pf::DirectFile::free_aligned(piece);
    }
    bool allocate(uint64_t piece_bytes, uint64_t small_bytes, int readers_n) {
        piece = static_cast<uint8_t*>(pf::DirectFile::alloc_aligned(piece_bytes));
        small = static_cast<uint8_t*>(pf::DirectFile::alloc_aligned(small_bytes));
        for (int i = 0; piece && small && i < readers_n; ++i)
            readers.push_back(static_cast<uint8_t*>(pf::DirectFile::alloc_aligned(piece_bytes)));
        if (piece && small && (int) readers.size() == readers_n) return true;
        for (uint8_t* p : readers) pf::DirectFile::free_aligned(p);
        readers.clear();
        return false;
    }
};

// The probe's bytes: a xorshift64* stream per piece, so a volume that stores repeated patterns more cheaply (a
// compressed folder) finds none, as it finds none in parked cells.
void fill_piece(uint8_t* buf, size_t bytes, uint64_t seed) {
    uint64_t x = seed | 1;
    auto* w = reinterpret_cast<uint64_t*>(buf);
    for (size_t i = 0; i < bytes / sizeof(uint64_t); ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        w[i] = x * 0x2545F4914F6CDD1Dull;
    }
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

// One pass over the file's pieces with `fd`, as the disk tier's own reader works: `readers` threads taking whole
// pieces in file order, each a positional read of the whole piece. Every piece's microseconds is kept, in file order.
// 0: every piece read; 1: a read failed (`err` names it); 2: the bound passed first, the pieces not read are not timed.
int read_pass(int fd, uint64_t pieces, uint64_t piece, const std::vector<uint8_t*>& buffers, std::vector<uint32_t>& piece_us,
              int64_t deadline_us, std::string& err) {
    std::atomic<size_t> next{0};
    std::atomic<int> state{0};
    std::mutex emu;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> mine(buffers.size());   // (piece, microseconds) per thread
    auto work = [&](size_t t) {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (state.load(std::memory_order_relaxed) != 0 || i >= (size_t) pieces) break;
            const double t_start = pf::now_us();
            if ((int64_t) t_start > deadline_us) {
                state.store(2, std::memory_order_relaxed);
                return;
            }
            if (!pf::pread_all(fd, buffers[t], piece, (uint64_t) i * piece)) {
                state.store(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(emu);
                err = "a probe read of piece " + std::to_string(i) + " failed";
                return;
            }
            mine[t].emplace_back((uint32_t) i, (uint32_t) (pf::now_us() - t_start));
        }
    };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < buffers.size(); ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();
    const int end = state.load(std::memory_order_relaxed);
    if (end != 0) return end;
    std::vector<std::pair<uint32_t, uint32_t>> all;
    for (const auto& m : mine) all.insert(all.end(), m.begin(), m.end());
    std::sort(all.begin(), all.end());
    piece_us.clear();
    for (const auto& [i, us] : all) piece_us.push_back(us);
    return 0;
}

double median(std::vector<uint32_t> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? (double) v[n / 2] : 0.5 * ((double) v[n / 2 - 1] + (double) v[n / 2]);
}

}  // namespace

std::string record_dir(const std::string& cache_dir) { return cache_dir + "/calibration"; }
std::string record_path(const std::string& cache_dir, uint64_t key) { return record_dir(cache_dir) + "/" + hex16(key) + ".cal"; }
std::string lock_path(const std::string& cache_dir, uint64_t key) { return record_dir(cache_dir) + "/" + hex16(key) + ".lock"; }

ProbeResult probe_disk(const std::string& cache_dir, uint64_t key, const ProbeBounds& b, DiskProbe& out, std::string& err) {
    out = DiskProbe{};
    if (cache_dir.empty()) { err = "no cache directory"; return ProbeResult::Failed; }
    const std::string dir = record_dir(cache_dir);
    if (!pf::make_dirs(dir)) { err = "cannot create " + dir; return ProbeResult::Failed; }
    const uint32_t align = pf::DirectFile::alignment();
    const uint64_t piece = aligned_up(b.piece_bytes, align);
    const uint64_t small = std::min(piece, aligned_up(b.small_bytes, align));
    const int readers = std::clamp(b.readers, 1, 16), small_reads = std::clamp(b.small_reads, 1, 1024);
    const int passes = std::clamp(b.passes, 1, 4);
    uint64_t bytes = aligned_up(b.max_bytes, align);
    bytes -= bytes % piece;   // whole pieces
    const uint64_t least = std::max(piece, std::min(bytes, aligned_up(b.min_bytes, align)));
    // the volume's room first: the probe never takes what the store keeps free
    const uint64_t free = pf::disk_free_bytes(dir);
    if (free && free < b.min_free_bytes + bytes) bytes = std::max<uint64_t>(free, b.min_free_bytes) - b.min_free_bytes;
    bytes -= bytes % piece;
    if (bytes < least) {
        err = "the volume beside " + dir + " has " + mib(bytes) + " to spare, the probe needs " + mib(least);
        return ProbeResult::NoRoom;
    }
    const std::string path = dir + "/probe-" + hex16(key) + ".bin";
    pf::remove_file(path);   // one an ended run left: its handle's close removes it, a power loss may not have
    ProbeFile probe;
    std::string e;
    if (!probe.file.create_rw_exclusive(path, e, readers)) { err = e; return ProbeResult::Failed; }
    if (!probe.file.bypasses_cache()) {
        err = "writes of " + dir + " do not bypass the OS file cache: a hot read from RAM would not price the disk";
        return ProbeResult::NotDeviceRead;
    }
    // the read side, as the disk tier's own: an unbuffered descriptor, or none (a volume that gives none is not priced)
    const int fd = pf::open_unbuffered(path);
    if (fd < 0) {
        err = "reads of " + dir + " cannot bypass the OS file cache: a hot read from RAM would not price the disk";
        return ProbeResult::NotDeviceRead;
    }
    struct Close {
        int fd;
        ~Close() { pf::close_fd(fd); }
    } close_it{fd};
    out.bypassed_cache = true;
    if (!probe.allocate(piece, small, readers)) { err = "out of memory for the probe's buffers"; return ProbeResult::Failed; }
    const int prime = std::clamp(b.prime_passes, 0, 2);
    const double t0 = pf::now_us();
    const int64_t deadline_us = (int64_t) t0 + std::max<int64_t>(1, b.max_ms) * 1000;
    // the write and every read pass after it move the file's bytes: the write's time so far, times the passes to come,
    // is what the whole probe costs on this disk, so a slow disk stops the file early and keeps its place in the bound
    const double phases = 1.0 + (double) prime + (double) passes + (b.page_cache_pass ? 1.0 : 0.0);
    uint64_t written = 0;
    while (written < bytes) {
        fill_piece(probe.piece, piece, key ^ ((written / piece + 1) * 0x9E3779B97F4A7C15ull));
        if (!probe.file.write_all(written, probe.piece, piece, e)) { err = e; return ProbeResult::Failed; }
        written += piece;
        if ((pf::now_us() - t0) * phases > (double) (deadline_us - (int64_t) t0) * 0.8) break;
    }
    bytes = written;
    out.probe_bytes = bytes;
    if (bytes < least) {
        err = "the disk wrote " + mib(bytes) + " in its bound: slower than a probe needs";
        return ProbeResult::TimedOut;
    }
    const uint64_t pieces = bytes / piece;
    // the latency: small positional reads at piece-aligned offsets, the median of them, each one's time kept
    uint64_t rng = key * 0xD6E8FEB86659FD93ull + 1;
    for (int k = 0; k < small_reads; ++k) {
        const uint64_t off = splitmix64(rng) % pieces * piece;
        const double t = pf::now_us();
        if (!pf::pread_all(fd, probe.small, small, off)) { err = "a probe's small read failed"; return ProbeResult::Failed; }
        out.latency_us.push_back((uint32_t) (pf::now_us() - t));
        if (pf::now_us() > deadline_us) break;
    }
    if (out.latency_us.empty()) { err = "the probe's bound passed before one small read"; return ProbeResult::TimedOut; }
    out.latency_s = median(out.latency_us) / 1e6;
    out.latency_samples = (int) out.latency_us.size();
    // the rate: a pass before the timed ones drops its time (the probe's own write is still the disk's business; a
    // restore's read is not), then the timed ones
    std::vector<uint32_t> piece_us;
    for (int pass = 0; pass < prime + passes; ++pass) {
        const double t = pf::now_us();
        const int r = read_pass(fd, pieces, piece, probe.readers, piece_us, deadline_us, e);
        const double us = pf::now_us() - t;
        if (r == 1) { err = e; return ProbeResult::Failed; }
        if (r == 2) break;   // the bound passed: the timed passes that finished stand
        if (pass < prime) continue;
        out.pass_us.emplace_back(bytes, (uint64_t) us);
        out.piece_us.insert(out.piece_us.end(), piece_us.begin(), piece_us.end());
        const double bps = (double) bytes / (us / 1e6);
        out.best_bytes_per_second = std::max(out.best_bytes_per_second, bps);
        out.bytes_per_second = out.passes_done == 0 ? bps : std::min(out.bytes_per_second, bps);
        ++out.passes_done;
    }
    if (out.passes_done == 0) { err = "the probe's bound passed before a throughput pass was timed"; return ProbeResult::TimedOut; }
    // the contrast: the same bytes through the OS file cache, read once to fill it and once hot, its wall time. A
    // buffered read of the file makes its unbuffered reads run one at a time from then on, so this is the probe's last.
    if (b.page_cache_pass) {
        const int cached = pf::open_fd_utf8(path);
        if (cached >= 0) {
            std::vector<uint32_t> ignored;
            if (read_pass(cached, pieces, piece, probe.readers, ignored, deadline_us, e) == 0) {
                const double t = pf::now_us();
                if (read_pass(cached, pieces, piece, probe.readers, ignored, deadline_us, e) == 0) {
                    const double us = pf::now_us() - t;
                    if (us > 0) out.page_cache_bytes_per_second = (double) bytes / (us / 1e6);
                }
            }
            pf::close_fd(cached);
        }
    }
    return ProbeResult::Measured;
}

}  // namespace basalt::core::calibration
