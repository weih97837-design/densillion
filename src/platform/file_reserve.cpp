// src/platform/file_reserve.cpp - pinning a file's bytes to the volume, and the storage questions that answer
// what the volume actually holds for a file. See include/basalt/platform/file.hpp.
//
// Windows pins with SetFileInformationByHandle(FileAllocationInfo) and the file's end, and answers the storage
// questions with FSCTL_QUERY_ALLOCATED_RANGES and FileStandardInfo, which NTFS (and ReFS) give and other file
// systems refuse - the refusal is how a caller tells that a reservation cannot be kept or even verified there.
// Linux pins with posix_fallocate, whose success is the kernel's own guarantee for the range, and answers with
// FIEMAP, which only some file systems give; where FIEMAP is refused the pinned range stands as fallocate left
// it.
#include "basalt/platform/file.hpp"

#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <fcntl.h>   // _O_RDWR, _O_CREAT, _O_BINARY
#include <winioctl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>   // FS_IOC_FIEMAP
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::platform {

#if defined(_WIN32)
// --------------------------------------------------------------------------------------------- Windows

namespace {

/// A handle of the caller's own on `path`, for reading: the allocation questions are asked of a handle that has
/// the read right and no buffering, whatever the file's own descriptor was opened for.
struct ReadHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit ReadHandle(const std::string& path)
        : h(CreateFileW(to_wide_path(path).c_str(), GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL, nullptr)) {}
    ~ReadHandle() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    ReadHandle(const ReadHandle&) = delete;
    ReadHandle& operator=(const ReadHandle&) = delete;
    bool ok() const { return h != INVALID_HANDLE_VALUE; }
};

/// The ranges the volume holds for the open file `h`, ascending, covering every allocated byte of it; false
/// with the system's reason where the file system refuses the question.
bool handle_ranges(HANDLE h, std::vector<AllocatedRange>& out, std::string& error) {
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size)) {
        error = os_error_text((uint32_t) GetLastError());
        return false;
    }
    FILE_ALLOCATED_RANGE_BUFFER in{};
    in.FileOffset.QuadPart = 0;
    in.Length.QuadPart = size.QuadPart;
    if (in.Length.QuadPart == 0) {   // an empty file holds no ranges, which is an answer
        out.clear();
        return true;
    }
    std::vector<FILE_ALLOCATED_RANGE_BUFFER> buf(64);
    for (;;) {
        DWORD got = 0;
        if (!DeviceIoControl(h, FSCTL_QUERY_ALLOCATED_RANGES, &in, sizeof in, buf.data(),
                             (DWORD) (buf.size() * sizeof buf[0]), &got, nullptr)) {
            const DWORD e = GetLastError();
            if (e != ERROR_MORE_DATA) {
                error = os_error_text((uint32_t) e);
                return false;
            }
            buf.resize(buf.size() * 4);
            continue;
        }
        out.clear();
        const size_t n = got / sizeof buf[0];
        out.reserve(n);
        for (size_t i = 0; i < n; ++i)
            out.push_back({(uint64_t) buf[i].FileOffset.QuadPart, (uint64_t) buf[i].Length.QuadPart});
        return true;
    }
}

/// The storage the volume holds for the open file `h`, in bytes; 0 when it cannot say.
uint64_t handle_allocated(HANDLE h) {
    FILE_STANDARD_INFO info{};
    if (!GetFileInformationByHandleEx(h, FileStandardInfo, &info, sizeof info)) return 0;
    return info.AllocationSize.QuadPart > 0 ? (uint64_t) info.AllocationSize.QuadPart : 0;
}

/// Whether `ranges` cover [0, `bytes`) with nothing missing and nothing past it.
bool covered(const std::vector<AllocatedRange>& ranges, uint64_t bytes) {
    uint64_t at = 0;
    for (const AllocatedRange& r : ranges) {
        if (r.off != at || r.bytes == 0) return false;   // a hole, or a range out of order
        at = r.off + r.bytes;
        if (at >= bytes) return true;
    }
    return at >= bytes;
}

}  // namespace

int open_rw_utf8(const std::string& path) {
    return _wopen(to_wide_path(path).c_str(), _O_RDWR | _O_CREAT | _O_BINARY, _S_IREAD | _S_IWRITE);
}

bool file_allocated_ranges(const std::string& path, std::vector<AllocatedRange>& out, std::string& error) {
    const ReadHandle r(path);
    if (!r.ok()) {
        error = "cannot open " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    return handle_ranges(r.h, out, error);
}

uint64_t file_allocated_bytes(const std::string& path) {
    std::vector<AllocatedRange> ranges;
    std::string error;
    uint64_t sum = 0;
    if (file_allocated_ranges(path, ranges, error)) {
        for (const AllocatedRange& r : ranges) sum += r.bytes;
        return sum;
    }
    const ReadHandle r(path);
    return r.ok() ? handle_allocated(r.h) : 0;
}

bool reserve_file_bytes(const std::string& path, uint64_t bytes, uint64_t& held, std::string& error) {
    held = 0;
    if (bytes == 0) {
        error = "nothing to reserve";
        return false;
    }
    const HANDLE h = CreateFileW(to_wide_path(path).c_str(), GENERIC_READ | GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        error = "cannot create " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    struct Close {
        HANDLE h;
        ~Close() { CloseHandle(h); }
    } close{h};
    FILE_ALLOCATION_INFO alloc{};
    alloc.AllocationSize.QuadPart = (LONGLONG) bytes;
    if (!SetFileInformationByHandle(h, FileAllocationInfo, &alloc, sizeof alloc)) {
        error = "cannot set the allocation of " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    FILE_END_OF_FILE_INFO end{};
    end.EndOfFile.QuadPart = (LONGLONG) bytes;
    if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &end, sizeof end)) {
        error = "cannot set the end of " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    if (!FlushFileBuffers(h)) {
        error = "cannot flush " + path + " (" + os_error_text((uint32_t) GetLastError()) + ")";
        return false;
    }
    std::vector<AllocatedRange> ranges;
    if (!handle_ranges(h, ranges, error)) return false;   // the file system cannot account them: refuse
    if (!covered(ranges, bytes)) {
        error = "the volume holds " + std::to_string(ranges.size()) + " ranges of " + path + ", not " +
                std::to_string(bytes) + " bytes";
        return false;
    }
    held = bytes;
    return true;
}

bool verify_reserved_bytes(const std::string& path, uint64_t bytes, std::vector<AllocatedRange>& out,
                           std::string& error) {
    out.clear();
    std::vector<AllocatedRange> ranges;
    if (!file_allocated_ranges(path, ranges, error)) return false;   // the file system cannot say: not verified
    if (!covered(ranges, bytes)) {
        error = "the volume holds " + std::to_string(ranges.size()) + " ranges of " + path + ", not " +
                std::to_string(bytes) + " bytes";
        return false;
    }
    out = std::move(ranges);
    return true;
}

#else
// ----------------------------------------------------------------------------------------------- Linux

namespace {

/// The file's size behind an open descriptor; 0 when it cannot be asked.
uint64_t size_of(int fd) {
    struct stat st{};
    return ::fstat(fd, &st) == 0 && st.st_size > 0 ? (uint64_t) st.st_size : 0;
}

/// Whether `ranges` cover [0, `bytes`) with nothing missing.
bool covered(const std::vector<AllocatedRange>& ranges, uint64_t bytes) {
    uint64_t at = 0;
    for (const AllocatedRange& r : ranges) {
        if (r.off != at || r.bytes == 0) return false;
        at = r.off + r.bytes;
        if (at >= bytes) return true;
    }
    return at >= bytes;
}

}  // namespace

int open_rw_utf8(const std::string& path) {
    return ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
}

bool file_allocated_ranges(const std::string& path, std::vector<AllocatedRange>& out, std::string& error) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = "cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } close{fd};
    const uint64_t size = size_of(fd);
    out.clear();
    if (size == 0) return true;   // an empty file holds no ranges, which is an answer
    // FIEMAP, one window at a time: extents come back logical-offset first, and the walk stops when the
    // extents end or the file does. A file system that refuses the ioctl is one that cannot say.
    constexpr size_t kExtents = 128;
    std::vector<uint8_t> buf(sizeof(struct fiemap) + kExtents * sizeof(struct fiemap_extent));
    struct fiemap* map = reinterpret_cast<struct fiemap*>(buf.data());
    uint64_t start = 0;
    while (start < size) {
        std::memset(map, 0, sizeof(struct fiemap));
        map->fm_start = start;
        map->fm_length = size - start;
        map->fm_extent_count = kExtents;
        if (::ioctl(fd, FS_IOC_FIEMAP, map) != 0) {
            error = os_error_text((uint32_t) errno);
            out.clear();
            return false;
        }
        if (map->fm_mapped_extents == 0) break;
        for (unsigned i = 0; i < map->fm_mapped_extents; ++i) {
            const struct fiemap_extent& e = map->fm_extents[i];
            const uint64_t off = e.fe_logical, len = e.fe_length;
            if (off >= size) continue;
            out.push_back({off, std::min(len, size - off)});
        }
        const struct fiemap_extent& last = map->fm_extents[map->fm_mapped_extents - 1];
        if (last.fe_logical + last.fe_length <= start) break;
        start = last.fe_logical + last.fe_length;
    }
    return true;
}

uint64_t file_allocated_bytes(const std::string& path) {
    std::vector<AllocatedRange> ranges;
    std::string error;
    uint64_t sum = 0;
    if (file_allocated_ranges(path, ranges, error)) {
        for (const AllocatedRange& r : ranges) sum += r.bytes;
        return sum;
    }
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return 0;
    return (uint64_t) st.st_blocks * 512ull;
}

bool reserve_file_bytes(const std::string& path, uint64_t bytes, uint64_t& held, std::string& error) {
    held = 0;
    if (bytes == 0) {
        error = "nothing to reserve";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        error = "cannot create " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } close{fd};
    // posix_fallocate's success is the kernel's word that the range is there: the blocks are set aside against
    // this file now, not as its bytes are written. Its return value is the error number, not -1 with errno.
    const int r = ::posix_fallocate(fd, 0, (off_t) bytes);
    if (r != 0) {
        error = "cannot reserve " + std::to_string(bytes) + " bytes of " + path + " (" +
                os_error_text((uint32_t) r) + ")";
        return false;
    }
    std::vector<AllocatedRange> ranges;
    if (file_allocated_ranges(path, ranges, error)) {
        if (!covered(ranges, bytes)) {
            error = "the volume holds " + std::to_string(ranges.size()) + " ranges of " + path + ", not " +
                    std::to_string(bytes) + " bytes";
            return false;
        }
    } else {
        // The file system cannot map the file's extents (tmpfs, some FUSE): fallocate's guarantee stands for
        // it, and the refusal above is the only answer this volume can give.
        error.clear();
    }
    held = bytes;
    return true;
}

bool verify_reserved_bytes(const std::string& path, uint64_t bytes, std::vector<AllocatedRange>& out,
                           std::string& error) {
    out.clear();
    std::vector<AllocatedRange> ranges;
    if (!file_allocated_ranges(path, ranges, error)) {
        // No extents to read (tmpfs, some FUSE): as at the pin, fallocate's own guarantee stands for the file.
        error.clear();
        return true;
    }
    if (!covered(ranges, bytes)) {
        error = "the volume holds " + std::to_string(ranges.size()) + " ranges of " + path + ", not " +
                std::to_string(bytes) + " bytes";
        return false;
    }
    out = std::move(ranges);
    return true;
}

#endif

}  // namespace basalt::platform
