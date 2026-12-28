// tests/core/conversation_reserve_test.cpp - the conversation store's reserved container: the volume's verified
// reservation (the ranges recorded at open), a small conversation image written into an allocated range by the
// store's own format code and read back through its own reader, block hashes included, and the records that
// survive a close and a reopen, with the floor and the too-small asks refused. CPU only, real file I/O.
#include "core/conversation_reserve.hpp"
#include "core/conversation_store_format.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("reserve %-52s -> %s\n", what, ok ? "ok" : "FAILED");
    failures |= !ok;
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

// Reads one section of an image in the container back through the store's own reader (its block hashes verified
// on the way) and compares it with `want`.
bool section_matches(int fd, const std::vector<uint64_t>& hashes, uint64_t base, const Section& s,
                     const void* want) {
    std::vector<conversation_store_format::Source> files{{fd, &hashes, base}};
    std::vector<uint8_t> back((size_t) s.bytes);
    conversation_store_format::Part p{0,
                                      &s,
                                      s.bytes,
                                      [&back](uint64_t o, const uint8_t* d, uint64_t n) {
                                          std::memcpy(back.data() + o, d, n);
                                          return true;
                                      },
                                      0,
                                      0,
                                      0};
    std::vector<std::unique_ptr<Aligned>> bufs;
    uint64_t got = 0;
    std::string error;
    size_t bad = 0;
    if (read_parts(files, {p}, got, error, bad, bufs) != Read::kDone) return false;
    return std::memcmp(back.data(), want, (size_t) s.bytes) == 0;
}

int run() {
    using namespace conversation_store_format;
    const std::string dir = basalt::platform::temp_dir() + "/basalt-conversation-reserve-" +
                            std::to_string((long long) basalt::platform::process_id());
    basalt::platform::make_dirs(dir);
    constexpr uint64_t kContainer = 4ull << 20;   // the small end of the sizes the container is for

    // A small conversation image, built as the write path builds one: 64 live tokens and a 3 KiB running state.
    std::vector<int32_t> tokens(64);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (int32_t) (i * 2654435761u);
    std::vector<uint8_t> state(3 << 10);
    for (size_t i = 0; i < state.size(); ++i) state[i] = (uint8_t) (i * 31 + 7);
    const std::vector<int32_t> tokens_saved = tokens;

    Srcs srcs;
    add(srcs, kIds, 0, tokens.size() * 4, host_bytes(tokens.data(), tokens.size() * 4));
    add(srcs, kGdn, 0, state.size(), host_bytes(state.data(), state.size()));
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kConversationFile;
    h.identity = 7;
    h.key = 5;
    h.prefix_key = 99;
    h.n_ids = (int64_t) tokens.size();
    const uint64_t need = container_bytes_of(srcs);
    Aligned stage(kAlign);
    if (!stage.p) {
        std::printf("reserve no write buffer -> FAILED\n");
        return 1;
    }

    ConversationReserve reserve;
    check(reserve.state() == ReserveState::Off, "a fresh container is off");
    std::string why;
    check(reserve.open(dir, kContainer, why), "the container opens with a verified reservation");
    check(reserve.state() == ReserveState::Reserved && reserve.held_bytes() == kContainer,
          "the container holds what it was asked");
    check(covers(reserve.held_ranges(), kContainer) || reserve.held_ranges().empty(),
          "the recorded ranges cover the container");

    ConversationReserve::Range rg;
    check(reserve.alloc(need, 0x1234, basalt::platform::file_time_now(), rg, why), "the image's range is allocated");
    check(rg.off % kAlign == 0 && rg.bytes >= need, "the range is aligned and covers the image");
    uint64_t file_bytes = 0;
    check(write_container_at(reserve.fd(), rg.off, h, srcs, nullptr, stage, file_bytes, why, "reserve"),
          "the image is written into the range");
    check(file_bytes == need, "the write answers the size the layout promised");
    check(reserve.commit(why), "the record is committed");
    check(reserve.used_bytes() == rg.bytes, "the used bytes follow the record");
    {   // the holder lock covers the container's whole life: a second holder is refused at its open, before
        // any alloc, write or commit of its own, and the first holder's records stand untouched
        ConversationReserve second;
        std::string second_why;
        check(!second.open(dir, kContainer, second_why) &&
                  second.state() == ReserveState::Failed && second_why.find("another process holds") != std::string::npos,
              "a second holder is refused at open, before any write");
        check(second.used_bytes() == 0 && second.fd() == -1, "the refused holder holds no bytes and no descriptor");
        ConversationReserve::Range refused;
        check(!second.alloc(kAlign, 77, basalt::platform::file_time_now(), refused, second_why),
              "the refused holder places nothing");
        // the first holder's records: still exactly the one image, nothing doubled
        check(reserve.used_bytes() == rg.bytes && reserve.state() == ReserveState::Reserved,
              "the first holder's records stand untouched");
    }

    Header h2;
    std::vector<Section> table;
    std::vector<uint64_t> hashes;
    check(read_index(reserve.fd(), file_bytes, h2, table, hashes, why, rg.off), "the image's index reads back");
    check(h2.file_kind == kConversationFile && h2.n_ids == 64 && table.size() == 2,
          "the header and section table match");
    check(section_matches(reserve.fd(), hashes, rg.off, table[0], tokens_saved.data()), "the tokens read back");
    check(section_matches(reserve.fd(), hashes, rg.off, table[1], state.data()), "the running state reads back");

    // A second image, the first range freed, a close and a reopen: the records come back, the free one is
    // handed out first, and the kept one still reads.
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (int32_t) (i * 40503u + 7);
    const std::vector<int32_t> tokens_b = tokens;
    ConversationReserve::Range rg_b;
    check(reserve.alloc(need, 0x5678, basalt::platform::file_time_now(), rg_b, why), "the second image's range is allocated");
    check(rg_b.off > rg.off, "the second range sits past the first");
    check(write_container_at(reserve.fd(), rg_b.off, h, srcs, nullptr, stage, file_bytes, why, "reserve"),
          "the second image is written");
    check(reserve.commit(why), "the second record is committed");
    reserve.free(rg);
    check(reserve.commit(why), "the free is committed");
    const uint64_t freed_off = rg.off;
    reserve.close();

    check(reserve.open(dir, kContainer, why), "the container opens again");
    check(reserve.held_bytes() == kContainer, "the reopened container holds the same span");
    ConversationReserve::Range rg_again;
    check(reserve.alloc(need, 0x9999, basalt::platform::file_time_now(), rg_again, why) && rg_again.off == freed_off,
          "the freed range is handed out first");
    Header h3;
    std::vector<Section> table_b;
    std::vector<uint64_t> hashes_b;
    check(read_index(reserve.fd(), file_bytes, h3, table_b, hashes_b, why, rg_b.off),
          "the kept image's index reads back after the reopen");
    check(section_matches(reserve.fd(), hashes_b, rg_b.off, table_b[0], tokens_b.data()),
          "the kept image's tokens read back after the reopen");

    // The refusals: a container with no payload for its own table, and one that would not keep the floor free.
    const std::string small_dir = dir + "-small";
    basalt::platform::make_dirs(small_dir);
    ConversationReserve small;
    check(!small.open(small_dir, kAlign, why) && small.state() == ReserveState::Failed,
          "a container with no payload is refused");
    const std::string big_dir = dir + "-big";
    basalt::platform::make_dirs(big_dir);
    const uint64_t free_bytes = basalt::platform::disk_free_bytes(big_dir);
    ConversationReserve big;
    check(!big.open(big_dir, free_bytes == 0 ? (8ull << 20) : free_bytes, why) &&
              big.state() == ReserveState::Failed,
          "an ask that would not keep the floor free is refused");
    uint64_t left = 0;
    check(!basalt::platform::file_size(small_dir + "/" + kReserveContainerName, left),
          "the refusals left no container behind");

    reserve.close();
    basalt::platform::remove_file(dir + "/" + kReserveContainerName);
    basalt::platform::remove_file(small_dir + "/" + kReserveContainerName);
    basalt::platform::remove_file(big_dir + "/" + kReserveContainerName);

    std::printf(failures ? "reserve: FAILED\n" : "reserve: ok\n");
    return failures != 0;
}

}  // namespace
}  // namespace basalt::core

int main() { return basalt::core::run(); }
