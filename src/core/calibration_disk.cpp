// src/core/calibration_disk.cpp - the disk tier's read probe: a bounded file of incompressible bytes in the cache
// directory's own folder, read past the OS file cache as the disk tier reads an image, then removed.
#include "basalt/core/calibration.hpp"

#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdint>
#include <new>
#include <numeric>
#include <string>
#include <vector>

namespace basalt::core::calibration {

namespace {

namespace pf = basalt::platform;

std::string hex16(uint64_t v) {
    char b[17];
    for (int i = 15; i >= 0; --i, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
    b[16] = 0;
    return b;
}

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

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string mib(uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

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
        err = "reads of " + dir + " do not bypass the OS file cache: a hot read from RAM would not price the disk";
        return ProbeResult::NotDeviceRead;
    }
    out.bypassed_cache = true;
    if (!probe.allocate(piece, small, readers)) { err = "out of memory for the probe's buffers"; return ProbeResult::Failed; }
    const double t0 = pf::now_us();
    const int64_t budget_us = std::max<int64_t>(1, b.max_ms) * 1000;
    const int prime = std::clamp(b.prime_passes, 0, 2);
    // the write and every read pass after it move the file's bytes: the write's time so far, times the passes to come,
    // is what the whole probe costs on this disk, so a slow disk stops the file early and keeps its place in the bound
    const double phases = 1.0 + (double) prime + (double) passes;
    uint64_t written = 0;
    while (written < bytes) {
        fill_piece(probe.piece, piece, key ^ ((written / piece + 1) * 0x9E3779B97F4A7C15ull));
        if (!probe.file.write_all(written, probe.piece, piece, e)) { err = e; return ProbeResult::Failed; }
        written += piece;
        if ((pf::now_us() - t0) * phases > (double) budget_us * 0.8) break;
    }
    bytes = written;
    out.probe_bytes = bytes;
    if (bytes < least) {
        err = "the disk wrote " + mib(bytes) + " in its bound: slower than a probe needs";
        return ProbeResult::TimedOut;
    }
    const uint64_t pieces = bytes / piece;
    // the latency: small reads at piece-aligned offsets, the median of them
    std::vector<double> samples;
    samples.reserve((size_t) small_reads);
    uint64_t rng = key * 0xD6E8FEB86659FD93ull + 1;
    for (int k = 0; k < small_reads; ++k) {
        const uint64_t off = splitmix64(rng) % pieces * piece;
        const double t = pf::now_us();
        if (!probe.file.read_all(off, probe.small, small, e)) { err = e; return ProbeResult::Failed; }
        samples.push_back(pf::now_us() - t);
        if (pf::now_us() - t0 > budget_us) break;
    }
    if (samples.empty()) { err = "the probe's bound passed before one small read"; return ProbeResult::TimedOut; }
    out.latency_s = median(samples) / 1e6;
    out.latency_samples = (int) samples.size();
    out.bytes_per_second = 0;
    out.best_bytes_per_second = 0;
    // the rate: the pieces in a shuffled order, `readers` in flight, as the disk tier's restore reads an image. A pass
    // before the timed ones drops its time: the probe's own write is still the disk's business, a restore's read is not.
    std::vector<uint64_t> order((size_t) pieces);
    std::iota(order.begin(), order.end(), 0ull);
    auto read_pass = [&](int pass, double& bps) -> ProbeResult {
        uint64_t shuf = key ^ ((uint64_t) pass + 1) * 0xA24BAED4963EE407ull;
        for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[splitmix64(shuf) % i]);
        const double t = pf::now_us();
        for (uint64_t first = 0; first < pieces; first += (uint64_t) readers) {
            const size_t n = (size_t) std::min<uint64_t>((uint64_t) readers, pieces - first);
            pf::ReadRequest reqs[16];
            for (size_t j = 0; j < n; ++j)
                reqs[j] = pf::ReadRequest{order[(size_t) first + j] * piece, probe.readers[j], (uint32_t) piece, j};
            if (probe.file.submit_batch(reqs, n, e) != n) { err = e; return ProbeResult::Failed; }
            size_t got = 0;
            while (got < n) {
                pf::Completion c;
                const int64_t left_ms = (budget_us - (int64_t) (pf::now_us() - t0)) / 1000;
                if (left_ms <= 0 || probe.file.wait(&c, 1, (int) std::min<int64_t>(left_ms, 1000)) == 0) return ProbeResult::TimedOut;
                if (c.tag == pf::DirectFile::WAKE_TAG) continue;
                if (!c.ok) { err = "a probe read failed (" + pf::os_error_text(c.os_error) + ")"; return ProbeResult::Failed; }
                ++got;
            }
        }
        bps = (double) bytes / ((pf::now_us() - t) / 1e6);
        return ProbeResult::Measured;
    };
    for (int pass = 0; pass < prime + passes; ++pass) {
        double bps = 0;
        const ProbeResult r = read_pass(pass, bps);
        if (r == ProbeResult::TimedOut) {
            // the bound passed: the timed passes that finished stand, a priming one leaves nothing
            if (out.passes_done == 0) { err = "the probe's bound passed before a throughput pass was timed"; return ProbeResult::TimedOut; }
            return ProbeResult::Measured;
        }
        if (r != ProbeResult::Measured) return r;
        if (pass < prime) continue;
        out.best_bytes_per_second = std::max(out.best_bytes_per_second, bps);
        out.bytes_per_second = out.passes_done == 0 ? bps : std::min(out.bytes_per_second, bps);
        ++out.passes_done;
        if (pf::now_us() - t0 > budget_us) break;
    }
    return ProbeResult::Measured;
}

}  // namespace basalt::core::calibration
