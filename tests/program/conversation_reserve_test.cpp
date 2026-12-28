// tests/program/conversation_reserve_test.cpp - the RAM tier's reservation as the serve start makes it (CPU only): a tier
// that gets its memory is on with it, one that cannot get it is off and says so; and a capture the reservation holds
// asks the host for nothing beyond what the reservation lacks and the floor it always kept.
#include "state.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
void check_(const char* file, int line, bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s:%d: %s\n", file, line, what); ++g_fail; }
}
#define CHECK(c, ...) check_(__FILE__, __LINE__, (c), #c " " __VA_ARGS__)

constexpr uint64_t kMiB = 1ull << 20;

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

struct Options {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
};

// What the start's reservation said, from the log line it wrote.
std::string reserve_log_line(TestRuntime& rt, const std::string& name) {
    const std::string path = (std::filesystem::current_path() / name).string();
    CHECK(std::freopen(path.c_str(), "w", stderr) != nullptr);
    rt.reserve_conversation_ram();
    std::fflush(stderr);
    const std::string after = path + ".after";   // let go of the file before reading it (Windows)
    CHECK(std::freopen(after.c_str(), "w", stderr) != nullptr);
    std::ifstream in(path);
    const std::string log{std::istreambuf_iterator<char>(in), {}};
    in.close();
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(after, ec);
    return log;
}

// A tier that gets its memory is on with it; one that cannot get it is off, says so, and takes no park.
void tier_on_with_its_memory_off_without() {
    {
        Options o;
        o.opts.conversation_cache_mib = (int64_t) (64 * kMiB >> 20);
        TestRuntime rt(o.opts, o.model_file, o.err_s, o.nv, o.pv);
        rt.conversations.emplace(64 * kMiB, 4);
        CHECK(rt.conversations->enabled());   // before the start's reservation: on by its budget alone
        const std::string log = reserve_log_line(rt, "conversation_reserve_test.on.txt");
        const basalt::core::ArenaFigures f = rt.conversations->backing();
        if (f.capacity == 64 * kMiB) {
            const bool resident = f.backing == basalt::core::ArenaBacking::Locked ||
                                  f.backing == basalt::core::ArenaBacking::LargePages;
            CHECK(rt.conversations->enabled() && rt.conversations->refusal().empty());
            CHECK(resident);   // page-lock on by default: what was reserved is kept
            CHECK(log.find("64 MiB reserved for parked conversations") != std::string::npos);
            std::printf("a 64 MiB reservation at the start: %s\n", resident ? "page-locked" : "pageable");
        } else {
            // the OS refused it here (a locked-memory limit, say): off, and the line says so
            CHECK(f.capacity == 0 && !rt.conversations->enabled() && !rt.conversations->refusal().empty());
            CHECK(log.find("RAM tier off") != std::string::npos && log.find("--conversation-cache-mib") != std::string::npos);
            std::printf("a 64 MiB reservation at the start was refused here: %s\n", rt.conversations->refusal().c_str());
        }
        CHECK(basalt::core::ConversationArena::release(), "released");
    }
    {
        Options o;
        o.opts.conversation_cache_mib = (int64_t) 1 << 20;   // a TiB: more than any host here has to spare
        TestRuntime rt(o.opts, o.model_file, o.err_s, o.nv, o.pv);
        rt.conversations.emplace(1ull << 40, 4);
        const std::string log = reserve_log_line(rt, "conversation_reserve_test.off.txt");
        CHECK(!rt.conversations->enabled(), "a tier whose memory was refused is off");
        CHECK(rt.conversations->refusal().find("to spare") != std::string::npos, "and says what the host had");
        CHECK(log.find("RAM tier off") != std::string::npos, "the start's line says the tier is off");
        CHECK(log.find("not reserved") != std::string::npos, "and that nothing was reserved");
        CHECK(log.find("reserved for parked conversations") == std::string::npos, "never that it reserved anything");
        basalt::core::SavedConversation image;
        image.live.ids = {1, 2, 3};
        CHECK(!rt.conversations->put(std::move(image)), "no park is taken");
        CHECK(!basalt::core::ConversationArena::active(), "nothing is kept");
    }
    {
        Options o;   // 0: off, and nothing is asked of the OS
        TestRuntime rt(o.opts, o.model_file, o.err_s, o.nv, o.pv);
        rt.conversations.emplace(0, 4);
        const std::string log = reserve_log_line(rt, "conversation_reserve_test.zero.txt");
        CHECK(!rt.conversations->enabled() && !basalt::core::ConversationArena::active());
        CHECK(log.find("conversation cache") == std::string::npos, "nothing to say");
    }
}

// A capture the reservation holds asks the host for the part the reservation lacks, and for its floor as ever.
void a_capture_the_reservation_holds() {
    Options o;
    o.opts.conversation_cache_min_free_mib = 0;
    TestRuntime rt(o.opts, o.model_file, o.err_s, o.nv, o.pv);
    rt.conversations.emplace(256 * kMiB, 4);
    const auto before = basalt::core::conversation_memory_reading(basalt::core::ConversationFloor{});
    if (!before || before->available < 2ull << 30) {
        std::printf("a capture the reservation holds: SKIPPED, too little RAM to read a floor here\n");
        return;
    }
    // Without the reservation 128 MiB is more than the host has over a floor 64 MiB under its free RAM.
    const uint64_t floor0 = before->available - 64 * kMiB;
    basalt::core::Admission a;
    CHECK(!rt.capture_admit(128 * kMiB, basalt::core::ConversationFloor::exact(floor0), &a));
    CHECK(a.need == 128 * kMiB && a.check == basalt::core::AdmitCheck::Short);

    CHECK(rt.conversations->reserve_backing(false), "256 MiB committed: the page lock is the OS's to give or not");
    CHECK(rt.conversations->enabled());
    const auto after = basalt::core::conversation_memory_reading(basalt::core::ConversationFloor{});
    if (!after) return;
    const basalt::core::ConversationFloor floor(basalt::core::ConversationFloor::exact(after->available - 64 * kMiB));
    CHECK(rt.capture_admit(128 * kMiB, floor, &a), "the reservation holds all of it");
    CHECK(a.need == 0 && a.check == basalt::core::AdmitCheck::Admitted, "the host is asked for none of it");
    CHECK(rt.capture_admit(256 * kMiB + 128 * kMiB, floor, &a) == false, "beyond the reservation the host is asked");
    CHECK(a.need == 128 * kMiB && a.check == basalt::core::AdmitCheck::Short, "for what it lacks, and no more");
    void* held = basalt::core::ConversationArena::take(200 * kMiB);
    CHECK(held != nullptr, "200 MiB of the reservation out to a segment");
    CHECK(!rt.capture_admit(128 * kMiB, floor, &a) && a.need == 72 * kMiB, "and for what the segments out of it took");
    CHECK(basalt::core::ConversationArena::give(held, 200 * kMiB), "the segment back");
    CHECK(rt.capture_admit(128 * kMiB, floor, &a), "and not once it is back");
    CHECK(!rt.capture_admit(128 * kMiB, basalt::core::ConversationFloor::exact(after->available + kMiB), &a),
          "the floor is kept as ever: a capture is refused under a floor above the free RAM");
    CHECK(basalt::core::ConversationArena::release(), "released");
}

}  // namespace

int main() {
    tier_on_with_its_memory_off_without();
    a_capture_the_reservation_holds();
    if (g_fail) return 1;
    std::printf("conversation_reserve_test: ok\n");
    return 0;
}
