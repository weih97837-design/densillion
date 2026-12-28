// tests/platform/file_reserve_test.cpp - the reserve seam: pinning bytes of the volume to a file, the ranges the
// volume then holds for it (a reserved file's cover the whole span; a plain written file's cover only what was
// written), and what the file answers after a close and a reopen. CPU only.
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("file_reserve %-44s -> %s\n", what, ok ? "ok" : "FAILED");
    failures |= !ok;
}

// The bytes of `ranges`, and whether they cover [0, bytes) with nothing missing.
uint64_t sum_of(const std::vector<basalt::platform::AllocatedRange>& ranges) {
    uint64_t n = 0;
    for (const auto& r : ranges) n += r.bytes;
    return n;
}

bool covers(const std::vector<basalt::platform::AllocatedRange>& ranges, uint64_t bytes) {
    uint64_t at = 0;
    for (const auto& r : ranges) {
        if (r.off != at) return false;
        at += r.bytes;
        if (at >= bytes) return true;
    }
    return at >= bytes;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    const std::string dir = temp_dir() + "/basalt-file-reserve-" + std::to_string((long long) process_id());
    check(make_dirs(dir), "the scratch directory is made");
    const std::string path = dir + "/reserve.bin";

    constexpr uint64_t kBytes = 2ull << 20;   // 2 MiB: small, and well past every allocation granularity
    uint64_t held = 0;
    std::string error;
    check(reserve_file_bytes(path, kBytes, held, error) && held == kBytes, "the pin holds what it was asked");
    if (failures) return 1;

    uint64_t size = 0;
    check(file_size(path, size) && size == kBytes, "the file's size is the pinned span");
    check(file_allocated_bytes(path) >= kBytes, "the volume answers the storage it holds");

    std::vector<AllocatedRange> ranges;
    const bool ranges_ok = file_allocated_ranges(path, ranges, error);
    if (ranges_ok) {
        check(covers(ranges, kBytes) && sum_of(ranges) == kBytes, "the ranges cover the pinned span exactly");
    } else {
        check(file_allocated_bytes(path) >= kBytes, "no ranges here, the allocation still answers");
        std::printf("file_reserve (this file system reports no ranges: %s)\n", error.c_str());
    }
    std::vector<AllocatedRange> verified;
    check(verify_reserved_bytes(path, kBytes, verified, error) && held == kBytes,
          "the reservation verifies where it was made");

    // A plain written file: the volume answers what it holds for it, whatever its size says. (NTFS extends a
    // file by allocating the written chunks and the span up to them in one piece, so no gap claim is made.)
    const std::string plain = dir + "/plain.bin";
    const int fd = open_rw_utf8(plain);
    check(fd >= 0, "a plain file opens");
    std::vector<uint8_t> chunk(1ull << 20, 0xAB);
    check(pwrite_all(fd, chunk.data(), chunk.size(), 0), "the first chunk is written");
    check(pwrite_all(fd, chunk.data(), chunk.size(), 3ull << 20), "a chunk far past it is written");
    check(sync_fd(fd), "the plain file is flushed");
    basalt::platform::close_fd(fd);
    check(file_size(plain, size) && size == (4ull << 20), "the plain file's size spans the gap");
    std::vector<AllocatedRange> plain_ranges;
    const bool plain_ok = file_allocated_ranges(plain, plain_ranges, error);
    check(plain_ok ? sum_of(plain_ranges) >= (2ull << 20) : file_allocated_bytes(plain) >= (2ull << 20),
          "the plain file's storage is answered");

    // The pin stands through a close and a reopen (every call above opened its own handle), and a fresh pin
    // replaces what was there.
    uint64_t held_again = 0;
    check(reserve_file_bytes(path, kBytes / 2, held_again, error) && held_again == kBytes / 2,
          "a fresh pin of a smaller span holds");
    check(file_size(path, size) && size == kBytes / 2, "the replaced file's size follows the pin");
    basalt::platform::remove_file(plain);
    basalt::platform::remove_file(path);

    std::printf(failures ? "file_reserve: FAILED\n" : "file_reserve: ok\n");
    return failures != 0;
}
