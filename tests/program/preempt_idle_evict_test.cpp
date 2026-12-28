// tests/program/preempt_idle_evict_test.cpp - preemptive idle-slot eviction before cold prefill (CPU only):
// preserves the 15 s warm grace for short turns and decode windows, parks the largest unripe idle slot(s) losslessly
// BEFORE kv_back/prefill when a cold read would degrade chunks or exhaust room, respects park_refused without dropping
// or retrying, and verifies end-to-end BGEN admit_room cold-vs-warm prompt accounting. Then an admission that waits for
// room (kv_admit_waits_for_room): the RAM cache takes a park before the VRAM goes, a second park makes the room the
// first could not, a park the RAM refuses stays and the admission BWAITs, nothing idle preempts nothing, a full RAM
// cache spills its oldest park to the disk tier (FIFO), a full disk tier evicts its least recently used, a park below
// the spill value or with no price for its re-read is dropped without disk budget (each with its own reason), a loan is
// never spilled, a refused disk write leaves all consistent, and a disk tier without a path creates nothing. Last the
// two tiers take what the start reserved as their budgets (reserve_tiers): a tier is enabled only with room obtained.
#include "session_runtime.hpp"

#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

constexpr uint64_t kIdentity = 0x5117ca5e004365ull;   // the disk tier's identity, as session_spill_test's

// A fresh folder under the temp directory for a disk tier; the test removes it once the store is closed.
std::string make_temp_dir(const char* tag) {
    const std::filesystem::path base = std::filesystem::temp_directory_path();
    for (int n = 0; n < 1000; ++n) {
        const std::filesystem::path p = base / ("basalt_preempt_idle_evict_" + std::string(tag) + "_" + std::to_string(n));
        std::error_code ec;
        if (std::filesystem::create_directory(p, ec)) return p.string();
        if (ec) break;
    }
    return {};
}

struct Shared {
    std::vector<std::string> events;
    std::vector<int> parked_slots;
    std::vector<int64_t> preempt_prompt_tokens;
    std::vector<int> preempt_idle_counts;
    int preempt_calls = 0;
    int kv_room_take_calls = 0;
    int kv_back_calls = 0;
    uint64_t total_vram_limit = 0;      // >0: prompt_preempt_wanted fires while live_kv + grow > limit
    uint64_t read_preempt_limit = 0;    // >0: prompt_preempt_wanted(0, tokens) fires while live_kv > limit
    uint64_t ripe_kv_want = 0;          // returned by kv_room_wanted while live_kv > ripe_kv_keep
    uint64_t ripe_kv_keep = 0;
    uint64_t ripe_read_want = 0;        // returned by prompt_room_wanted while live_kv > ripe_read_keep
    uint64_t ripe_read_keep = 0;
    int64_t short_read_threshold = 256; // prompts <= this never trigger preemptive eviction
    std::vector<uint64_t> slot_kv_bytes;
    uint64_t bytes_per_token = 1024;
    bool keep_slot_cells = true;
    bool copies = false;
    bool waits = false;                  // the sessions' kv_admit_waits_for_room
    bool spill_by_value = false;         // the sessions' kv_spill_by_value
    int refuse_until_parks = 0;          // kv_back refuses while fewer parks than this have happened (the pool is short)
    int fits_after = -1;                 // kv_fits_after's answer (-1: unknown)
    int save_cells_calls = 0;            // the snapshots built (save_cells)
    basalt::core::ConversationCache* cache = nullptr;   // the RAM cache, for what it held when a slot gave its VRAM back
    std::vector<size_t> cache_size_at_trim;             // its size at each kv_trim(0)

    uint64_t total_kv() const {
        uint64_t s = 0;
        for (uint64_t b : slot_kv_bytes) s += b;
        return s;
    }
};

struct PreemptSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;
    struct Head { uint64_t hash = 0; int64_t position = 0; } state{};
    std::vector<int32_t> cells;

    PreemptSession(Shared* s, int b) : sh(s), slot(b) {}

    static uint64_t step(uint64_t h, int32_t tok) { return h * 6364136223846793005ULL + uint32_t(tok) + 1; }

    basalt::model::Result feed(const int32_t* tokens, int n, int64_t pos) {
        if (pos == 0) state = {};
        if (pos != state.position || pos < 0 || (size_t) pos > cells.size())
            return {basalt::model::Status::Error, "bad position"};
        cells.resize((size_t) pos);
        for (int i = 0; i < n; ++i) {
            state.hash = step(state.hash, tokens[i]);
            ++state.position;
            cells.push_back(tokens[i]);
        }
        return {};
    }

    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest& r) override {
        sh->events.push_back("prefill:" + std::to_string(slot) + ":" + std::to_string(r.n_tokens));
        auto res = feed(r.tokens, r.n_tokens, r.pos);
        if (res.ok() && r.progress) r.progress(r.n_tokens);
        return res;
    }

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& r) override {
        for (int i = 0; i < r.n_tokens; ++i) {
            auto res = feed(r.tokens + i, 1, r.pos + i);
            if (!res.ok()) return res;
            const int32_t next = (int32_t) (state.hash % 200) + 1;
            if (r.row_tokens) r.row_tokens[i] = next;
            if (r.next_token) *r.next_token = next;
        }
        return {};
    }
    basalt::model::Result set_logit_bias(const float*) override { return {}; }

    size_t running_bytes() const override { return sizeof(Head); }
    basalt::model::Result running_state(int64_t pos, bool save, basalt::core::RunningState& out) override {
        if (save && pos != state.position) return {basalt::model::Status::Error, "bad checkpoint pos"};
        out = {};
        out.head.resize(sizeof(Head));
        if (save) std::memcpy(out.head.data(), &state, sizeof state);
        return {};
    }
    basalt::model::Result running_restored(int64_t pos, const uint8_t* head) override {
        std::memcpy(&state, head, sizeof state);
        if (state.position != pos) return {basalt::model::Status::Error, "bad restored pos"};
        return {};
    }
    size_t cells_bytes(int64_t positions) const override {
        return sh->keep_slot_cells ? (size_t) positions * sizeof(int32_t) + sizeof(basalt::core::ConversationKv) : 0;
    }
    bool copies_cells() const override { return sh->copies; }
    bool can_copy_cells_from(const ModelSession&, int64_t) const override { return false; }
    basalt::model::Result save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        ++sh->save_cells_calls;
        kv.clear();
        kv.resize(1);
        kv[0].cells = positions;
        kv[0].heads = 1;
        kv[0].head_dim = 2;
        kv[0].page_size = 1;
        kv[0].k.resize_for_overwrite((size_t) positions * sizeof(int32_t));
        const size_t nbytes = (size_t) positions * sizeof(int32_t);
        if ((size_t) positions <= cells.size() && nbytes > 0) {
            kv[0].k.visit(0, nbytes, [&](uint8_t* out, size_t n, size_t off) {
                std::memcpy(out, reinterpret_cast<const uint8_t*>(cells.data()) + off, n);
                return true;
            });
        }
        return {};
    }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) override {
        if (kv.size() != 1 || kv[0].cells < positions) return {basalt::model::Status::Error, "bad kv"};
        cells.resize((size_t) positions);
        if (positions > 0 && !kv[0].k.read(cells.data(), 0, cells.size() * sizeof(int32_t)))
            return {basalt::model::Status::Error, "short kv"};
        return {};
    }
    std::vector<CardKv> kv_by_card() const override {
        if ((size_t) slot >= sh->slot_kv_bytes.size() || sh->slot_kv_bytes[(size_t) slot] == 0) return {};
        return {{0, sh->slot_kv_bytes[(size_t) slot]}};
    }
    basalt::model::Result kv_back(int64_t positions) override {
        ++sh->kv_back_calls;
        sh->events.push_back("kv_back:" + std::to_string(slot) + ":" + std::to_string(positions));
        if ((int) sh->parked_slots.size() < sh->refuse_until_parks) {
            sh->events.push_back("kv_back_refused:" + std::to_string(slot));
            return {basalt::model::Status::Refused, "the pool is short"};
        }
        if ((size_t) slot < sh->slot_kv_bytes.size())
            sh->slot_kv_bytes[(size_t) slot] = std::max(sh->slot_kv_bytes[(size_t) slot], (uint64_t) positions * sh->bytes_per_token);
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0 && (size_t) slot < sh->slot_kv_bytes.size() && sh->slot_kv_bytes[(size_t) slot] > 0) {
            sh->parked_slots.push_back(slot);
            sh->events.push_back("park:" + std::to_string(slot));
            sh->cache_size_at_trim.push_back(sh->cache ? sh->cache->size() : 0);
            sh->slot_kv_bytes[(size_t) slot] = 0;
        }
    }
    uint64_t kv_room_wanted(int64_t) override {
        return sh->ripe_kv_want > 0 && sh->total_kv() > sh->ripe_kv_keep ? sh->ripe_kv_want : 0;
    }
    uint64_t prompt_room_wanted(int64_t) override {
        return sh->ripe_read_want > 0 && sh->total_kv() > sh->ripe_read_keep ? sh->ripe_read_want : 0;
    }
    uint64_t prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                   const ModelSession* const* idle, int n_idle) override {
        ++sh->preempt_calls;
        sh->preempt_prompt_tokens.push_back(prompt_tokens);
        sh->preempt_idle_counts.push_back(n_idle);
        if (prompt_tokens <= sh->short_read_threshold) return 0;
        uint64_t idle_kv = 0;
        for (int i = 0; i < n_idle; ++i) {
            const auto* s = dynamic_cast<const PreemptSession*>(idle[i]);
            if (s && (size_t) s->slot < sh->slot_kv_bytes.size()) idle_kv += sh->slot_kv_bytes[(size_t) s->slot];
        }
        if (idle_kv == 0) return 0;
        if (positions == 0) {
            if (sh->read_preempt_limit > 0 && sh->total_kv() > sh->read_preempt_limit)
                return sh->total_kv() - sh->read_preempt_limit;
            return 0;
        }
        const uint64_t need_slot = (uint64_t) positions * sh->bytes_per_token;
        const uint64_t cur_slot = (size_t) slot < sh->slot_kv_bytes.size() ? sh->slot_kv_bytes[(size_t) slot] : 0;
        const uint64_t grow = need_slot > cur_slot ? need_slot - cur_slot : 0;
        if (sh->total_vram_limit > 0 && sh->total_kv() + grow > sh->total_vram_limit)
            return sh->total_kv() + grow - sh->total_vram_limit;
        return 0;
    }
    void kv_room_take() override {
        ++sh->kv_room_take_calls;
        sh->events.push_back("room_take:" + std::to_string(slot));
    }
    bool kv_admit_waits_for_room() const override { return sh->waits; }
    bool kv_spill_by_value() const override { return sh->spill_by_value; }
    int kv_fits_after(int64_t, const ModelSession&) override { return sh->fits_after; }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    FakeModel() { d.arch = "test"; d.n_vocab = 256; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();
    std::vector<PreemptSession*> sessions;
    std::vector<basalt::core::ConversationDrop> drop_causes;   // the RAM cache's drops, with their reasons

    // A disk tier at `disk_dir` within `disk_budget` bytes (0: none), wired as SessionRuntime's start wires it: the RAM
    // cache spills to it and asks the runtime what an eviction is worth. The two reservers stand in for the start's
    // reservation of the tiers (Runtime::set_ram_reserver, set_disk_reserver); each tier takes its bytes as its budget.
    explicit Harness(int slots, size_t ram_budget = 64ull << 20, int64_t min_tokens = 1, size_t ram_slots = 8,
                     const std::string& disk_dir = {}, uint64_t disk_budget = 0, Runtime::RamReserver ram_reserver = nullptr,
                     Runtime::DiskReserver disk_reserver = nullptr) {
        opts.batch = slots;
        opts.max_context = 524288;
        opts.prompt_cache = 6;
        opts.grammar = false;
        opts.suffix_draft = 0;
        opts.conversation_cache_mib = (int64_t) (ram_budget >> 20);
        opts.conversation_cache_slots = (int) ram_slots;
        opts.conversation_cache_min_tokens = min_tokens;
        opts.conversation_cache_min_free_mib = 0;
        opts.conversation_cache_prefault_mib = 0;
        opts.conversation_idle_seconds = 0;
        opts.eos_ids.clear();
        opts.turn_token = -1;
        if (!disk_dir.empty()) opts.conversation_cache_disk_mib = (int64_t) (disk_budget >> 20);
        if (!disk_dir.empty()) opts.conversation_cache_disk_min_tokens = 1;   // these conversations are 64 tokens
        sh->slot_kv_bytes.assign((size_t) slots, 0);
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b) {
            auto s = std::make_unique<PreemptSession>(sh.get(), b);
            sessions.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        if (ram_reserver) rt->set_ram_reserver(std::move(ram_reserver));
        if (disk_reserver) rt->set_disk_reserver(std::move(disk_reserver));
        const Runtime::TiersReserved tiers = rt->reserve_tiers({ram_budget, disk_budget, disk_dir});   // as the start
        rt->bs.resize((size_t) slots);
        rt->slot_sampling.resize((size_t) slots);
        rt->conversations.emplace((size_t) tiers.ram.bytes, ram_slots);
        sh->cache = &*rt->conversations;
        rt->conversations->on_drop([this](const basalt::core::SavedConversation&, basalt::core::ConversationDrop cause) {
            drop_causes.push_back(cause);   // why the RAM cache destroyed a parked conversation, in order
        });
        if (tiers.disk.on()) {
            std::string de;
            if (rt->disk.open(disk_dir, kIdentity, tiers.disk.bytes, de)) {   // as the start wires it: a folder that cannot be used leaves the tier off
                rt->conversations->set_spill(true);
                rt->conversations->set_spill_worth([this](const basalt::core::SavedConversation& image) { return rt->spill_worth(image); });
            }
        }
        rt->check_pool = 64;
        rt->check_bytes = sizeof(PreemptSession::Head);
        rt->policy.emplace(1);
        rt->bpolicy.emplace(1);
        rt->busy_s = 100.0;
    }

    void make_idle(int b, double idle_busy, uint64_t kv_bytes, size_t n_tok = 64) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids.resize(n_tok);
        for (size_t i = 0; i < n_tok; ++i) sl.ids[i] = (int32_t) ((b * 17 + i) % 200) + 1;
        sl.idle_busy = idle_busy;
        sl.idle_wall = Clock::now();
        sessions[(size_t) b]->cells = sl.ids;
        sessions[(size_t) b]->state = {12345ULL + (uint64_t) b, (int64_t) n_tok};
        sh->slot_kv_bytes[(size_t) b] = kv_bytes;
    }
    // The tokens make_idle gave slot `b`
    static std::vector<int32_t> ids_of(int b, size_t n_tok = 64) {
        std::vector<int32_t> ids(n_tok);
        for (size_t i = 0; i < n_tok; ++i) ids[i] = (int32_t) ((b * 17 + i) % 200) + 1;
        return ids;
    }
    // A prompt that starts with slot `b`'s conversation and goes on (a cache matches a strict prefix)
    static std::vector<int32_t> prompt_of(int b) {
        std::vector<int32_t> p = ids_of(b);
        p.push_back(201);
        return p;
    }
    // What the RAM cache and the disk tier hold of slot `b`'s conversation: the tokens a restore would save
    int64_t ram_tokens(int b) const {
        const auto p = prompt_of(b);
        return rt->conversations->best(p, {}, 0).tokens;
    }
    int64_t disk_tokens(int b) const {
        const auto p = prompt_of(b);
        return rt->disk.best(p.data(), p.size(), {}, 0).tokens;
    }
    // Idle slot `idle` leaves VRAM for slot `toward`'s admission, the pool staying short until `parks` parks happened
    void park_via_admission(int toward, int parks) {
        sh->refuse_until_parks = parks;
        CHECK(rt->pool_admit(toward, 4096, 4096).ok());
    }
    // The image of a conversation of `ids` tokens as the runtime parks it (its live turn and cells, no checkpoint):
    // what a park or a disk write carries
    basalt::core::SavedConversation image_of(const std::vector<int32_t>& ids) const {
        PreemptSession source(sh.get(), 0);
        CHECK(source.feed(ids.data(), (int) ids.size(), 0).ok());
        basalt::core::SavedConversation saved;
        saved.live.ids = ids;
        saved.live.state_a.resize(sizeof(PreemptSession::Head));
        std::memcpy(saved.live.state_a.data(), &source.state, sizeof source.state);
        CHECK(source.save_cells(saved.kv, (int64_t) ids.size()).ok());
        return saved;
    }
};

void test_short_warm_turn_preserves_grace() {
    Harness h(4);
    h.sh->total_vram_limit = 1000 * h.sh->bytes_per_token;   // tight VRAM limit
    h.make_idle(2, 98.0, 2000 * h.sh->bytes_per_token);      // unripe (2 s < 15 s)
    // Short warm continuation (128 new tokens <= short_read_threshold 256): grace preserved!
    const auto r = h.rt->pool_admit(3, 512, 128);
    CHECK(r.ok());
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->bs[2].cached);
    CHECK(h.rt->conversations->size() == 0);
}

void test_decode_window_preserves_grace() {
    Harness h(4);
    h.sh->total_vram_limit = 1000 * h.sh->bytes_per_token;
    h.make_idle(2, 98.0, 2000 * h.sh->bytes_per_token);      // unripe (2 s < 15 s)
    // Decode window passes prompt_tokens = 0 (default): never calls prompt_preempt_wanted.
    const auto r = h.rt->pool_back(3, 4096, true);
    CHECK(r.ok());
    CHECK(h.sh->preempt_calls == 0);
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->bs[2].cached);
}

void test_cold_prefill_preempts_largest_before_kv_back() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 12 * 1024;
    h.sh->total_vram_limit = 5000 * M;                       // 5 GiB total headroom before chunk shrink
    h.make_idle(1, 90.0, 64 * M);                            // unripe (10 s), small warm slot
    h.make_idle(2, 99.0, 4354 * M);                          // unripe (1 s), huge 380K slot
    // Cold 380K prompt needs ~4.45 GiB; keeping slot 2 (4.35 GiB) exceeds 5 GiB, parking slot 2 leaves 64 MiB + 4.45 GiB < 5 GiB!
    const auto r = h.rt->pool_admit(3, 380000, 380000);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{2}));      // largest parked, smaller slot 1 left warm!
    CHECK(!h.rt->bs[2].cached);
    CHECK(h.rt->bs[1].cached);
    CHECK(h.rt->conversations->size() == 1);                 // losslessly parked to RAM, not dropped
    CHECK(h.sh->preempt_idle_counts == (std::vector<int>{2, 1}));
    // Verify ordering: park(2) happened BEFORE kv_back(3), followed by room_take(3).
    CHECK(h.sh->events.size() == 3);
    CHECK(h.sh->events[0] == "park:2");
    CHECK(h.sh->events[1] == "kv_back:3:380000");
    CHECK(h.sh->events[2] == "room_take:3");
}

void test_multiple_idle_slots_largest_then_oldest() {
    Harness h(5);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->total_vram_limit = 2100 * M;
    h.make_idle(1, 95.0, 1000 * M);   // 1 GiB, newer
    h.make_idle(2, 90.0, 1000 * M);   // 1 GiB, older tie-break
    h.make_idle(3, 99.0, 3000 * M);   // 3 GiB, largest
    // Slot 4 needs 1024 MiB (1M tokens * 1 KiB); total 6024 MiB -> must park slot 3 (3000 MiB), then slot 2 (1000 MiB, older), leaving slot 1 (1000 + 1024 <= 2100 MiB).
    const auto r = h.rt->pool_admit(4, 1024 * 1024, 1024 * 1024);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{3, 2}));
    CHECK(!h.rt->bs[3].cached && !h.rt->bs[2].cached);
    CHECK(h.rt->bs[1].cached);
    CHECK(h.rt->conversations->size() == 2);
}

void test_ripe_parked_before_unripe_zero_double_park() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->ripe_kv_want = 100 * M;
    h.sh->ripe_kv_keep = 0;
    h.sh->total_vram_limit = 1500 * M;
    h.make_idle(1, 80.0, 1000 * M);   // ripe (20 s >= 15 s)
    h.make_idle(2, 99.0, 1000 * M);   // unripe (1 s < 15 s)
    // Slot 3 needs 1000 MiB: Stage 1 parks ripe slot 1 (1000 MiB), leaving slot 2 (1000 MiB) + 1000 MiB = 2000 > 1500 -> Stage 2 parks slot 2.
    const auto r = h.rt->pool_admit(3, 1024 * 1024, 1024 * 1024);
    CHECK(r.ok());
    CHECK((h.sh->parked_slots == std::vector<int>{1, 2}));   // ripe first, then unripe, zero double-park
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_pool_yield_read_preempt_vs_ripe_own() {
    // Part A: unripe preempt calls kv_room_take() to restore shrunk expert cache / tier before read.
    {
        Harness h(3);
        const uint64_t M = 1ull << 20;
        h.sh->read_preempt_limit = 500 * M;
        h.make_idle(1, 98.0, 2000 * M);   // unripe
        CHECK(h.rt->pool_yield_read(2, 16384));
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(h.sh->kv_room_take_calls == 1);
    }
    // Part B: ripe Stage-1 yield for prompt_room_wanted does NOT call kv_room_take() (keeps freed VRAM for p.own).
    {
        Harness h(3);
        const uint64_t M = 1ull << 20;
        h.sh->ripe_read_want = 500 * M;
        h.sh->ripe_read_keep = 0;
        h.make_idle(1, 70.0, 2000 * M);   // ripe (30 s >= 15 s)
        CHECK(h.rt->pool_yield_read(2, 16384));
        CHECK((h.sh->parked_slots == std::vector<int>{1}));
        CHECK(h.sh->kv_room_take_calls == 0);
    }
}

void test_non_parkable_slot_not_dropped_or_retried() {
    // Enabled RAM tier too small to hold the slot image, disk disabled, min_tokens = 1 => yield=true refuses to drop.
    Harness h(3, /*ram_budget=*/16, /*min_tokens=*/1, /*ram_slots=*/1);
    const uint64_t M = 1ull << 20;
    h.sh->total_vram_limit = 100 * M;
    h.make_idle(1, 98.0, 2000 * M);   // unripe, non-parkable
    CHECK(h.rt->pool_admit(2, 4096, 4096).ok());
    CHECK(h.sh->parked_slots.empty());                       // zero drop!
    CHECK(h.rt->bs[1].cached);                               // still in VRAM
    CHECK(h.rt->park_refused(1));                            // noted for this idle spell
    // Second admission in the same idle spell skips slot 1 immediately (does not retry or call prompt_preempt_wanted).
    const int calls_before = h.sh->preempt_calls;
    CHECK(h.rt->pool_admit(2, 8192, 8192).ok());
    CHECK(h.sh->preempt_calls == calls_before);
    CHECK(h.rt->bs[1].cached);
}

void test_no_idle_slots_no_op() {
    Harness h(3);
    h.sh->total_vram_limit = 1;
    CHECK(h.rt->pool_admit(0, 4096, 4096).ok());
    CHECK(h.sh->preempt_calls == 0);
    CHECK(h.sh->parked_slots.empty());
    CHECK(h.rt->pool_yield_read(0, 4096));
    CHECK(h.sh->preempt_calls == 0);
}

void test_bgen_admit_room_cold_vs_warm() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->bytes_per_token = 1024;
    h.sh->total_vram_limit = 2500 * M;
    h.sh->short_read_threshold = 256;

    // Seed slot 2 as an unripe 2 GiB idle conversation and slot 1 as an idle 500-token conversation.
    h.make_idle(2, 99.0, 2000 * M, 128);
    std::vector<int32_t> conv1(500);
    for (size_t i = 0; i < conv1.size(); ++i) conv1[i] = (int32_t) (i % 150) + 1;
    h.make_idle(1, 99.0, 200 * M, conv1.size());
    h.rt->bs[1].ids = conv1;
    h.sessions[1]->cells = conv1;
    h.sessions[1]->state = {0, 0};
    CHECK(h.sessions[1]->feed(conv1.data(), (int) conv1.size(), 0).ok());

    // Request 1: warm continuation of slot 1 (+32 new tokens -> reused = 500, prompt_tokens = 32 <= 256).
    std::vector<int32_t> warm = conv1;
    for (int i = 0; i < 32; ++i) warm.push_back(200 + (i % 20));
    const uint64_t warm_handle = h.rt->hold_prompt({warm, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 1 2 #" + std::to_string(warm_handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(h.sh->parked_slots.empty());                       // warm turn did NOT evict unripe idle slot 2!
    CHECK(h.rt->bs[2].cached);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.back() == 32);

    // Drain slot 1 so it finishes cleanly.
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());

    // Request 2: cold 1024-token prompt on slot 3 with grow = 1024 MiB pushing total > 2500 MiB.
    h.sh->bytes_per_token = M;   // 1 MiB/token => 1024 tokens = 1 GiB grow
    h.sh->events.clear();
    h.sh->preempt_prompt_tokens.clear();
    std::vector<int32_t> cold(1024);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = (int32_t) ((i * 7 + 50) % 200) + 1;
    const uint64_t cold_handle = h.rt->hold_prompt({cold, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 3 2 #" + std::to_string(cold_handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK((h.sh->parked_slots == std::vector<int>{2}));      // unripe 2 GiB slot 2 preemptively parked!
    CHECK(!h.rt->bs[2].cached);
    CHECK(h.rt->conversations->size() == 1);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.front() == 1024);
    // Verify park:2 happened strictly before kv_back:3 and prefill:3.
    size_t pos_park = SIZE_MAX, pos_back = SIZE_MAX, pos_prefill = SIZE_MAX;
    for (size_t i = 0; i < h.sh->events.size(); ++i) {
        if (pos_park == SIZE_MAX && h.sh->events[i] == "park:2") pos_park = i;
        if (pos_back == SIZE_MAX && h.sh->events[i].rfind("kv_back:3:", 0) == 0) pos_back = i;
        if (pos_prefill == SIZE_MAX && h.sh->events[i].rfind("prefill:3:", 0) == 0) pos_prefill = i;
    }
    CHECK(pos_park < pos_back && pos_back < pos_prefill);
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());
}

void test_deferred_bgen_admit_room_preempts_before_prefill() {
    Harness h(4);
    const uint64_t M = 1ull << 20;
    h.sh->copies = true;   // triggers prepare_prompt() defer_admit -> restore() admit_reused_ -> admit_room()
    h.sh->bytes_per_token = M;
    h.sh->total_vram_limit = 2500 * M;
    h.sh->short_read_threshold = 256;
    h.make_idle(2, 99.0, 2000 * M, 128);
    std::vector<int32_t> cold(1024);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = (int32_t) ((i * 5 + 31) % 200) + 1;
    const uint64_t handle = h.rt->hold_prompt({cold, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 3 2 #" + std::to_string(handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK((h.sh->parked_slots == std::vector<int>{2}));
    CHECK(!h.rt->bs[2].cached);
    CHECK(!h.sh->preempt_prompt_tokens.empty() && h.sh->preempt_prompt_tokens.front() == 1024);
    size_t pos_park = SIZE_MAX, pos_back = SIZE_MAX, pos_prefill = SIZE_MAX;
    for (size_t i = 0; i < h.sh->events.size(); ++i) {
        if (pos_park == SIZE_MAX && h.sh->events[i] == "park:2") pos_park = i;
        if (pos_back == SIZE_MAX && h.sh->events[i].rfind("kv_back:3:", 0) == 0) pos_back = i;
        if (pos_prefill == SIZE_MAX && h.sh->events[i].rfind("prefill:3:", 0) == 0) pos_prefill = i;
    }
    CHECK(pos_park < pos_back && pos_back < pos_prefill);
    for (int round = 0; h.rt->batch_running() && round < 16; ++round) CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->batch_running());
}

// ---- an admission that waits for room (kv_admit_waits_for_room): the tiers in order, then the wait --------------------------------

// What one parked conversation of 64 tokens takes in the RAM cache, measured through a park
size_t one_image_bytes() {
    static const size_t n = [] {
        Harness h(4);
        h.make_idle(1, 80.0, 1024);
        h.park_via_admission(3, 1);
        return h.rt->conversations->bytes();
    }();
    return n;
}

// What one such image's files count against the disk tier's budget
uint64_t disk_counted_per_image(const std::string& dir) {
    basalt::core::ConversationStore store;
    std::string err;
    CHECK(store.open(dir + "/calib", kIdentity, 1ull << 30, err));
    Harness h(2);
    CHECK(store.put(h.image_of(Harness::ids_of(1)), 1ull << 30));
    store.flush();
    return store.stats().counted;
}

void test_admit_waits_ram_takes_before_vram_goes() {
    Harness h(3);
    h.sh->waits = true;
    h.make_idle(1, 99.0, 2000 * 1024);        // unripe: only the short path parks it
    h.sh->refuse_until_parks = 1;             // the pool is short until a park
    CHECK(h.rt->pool_admit(2, 4096, 4096).ok());
    CHECK(h.sh->save_cells_calls == 1);                                           // one snapshot built...
    CHECK((h.sh->cache_size_at_trim == std::vector<size_t>{1}));                  // ...the RAM cache held it when the VRAM went back
    CHECK((h.sh->parked_slots == std::vector<int>{1}));
    CHECK(h.rt->conversations->size() == 1);
    CHECK(!h.rt->bs[1].cached);
}

void test_admit_waits_second_park_makes_the_room() {
    Harness h(4);
    h.sh->waits = true;
    h.make_idle(1, 99.0, 1000 * 1024);
    h.make_idle(2, 98.0, 1000 * 1024);
    h.sh->refuse_until_parks = 2;             // one park is not enough, two are
    CHECK(h.rt->pool_admit(3, 4096, 4096).ok());   // the pool asked again after each park: no wait
    CHECK((h.sh->parked_slots == std::vector<int>{2, 1}));   // the longest idle first
    CHECK(h.rt->conversations->size() == 2);
}

void test_admit_waits_ram_refused_keeps_and_waits() {
    Harness h(3, 16, 1, 1);                   // the RAM tier holds no image
    h.sh->waits = true;
    h.make_idle(1, 99.0, 2000 * 1024);
    h.rt->bs[0].active = true;                // a request runs in slot 0: its end would give room back
    h.sh->refuse_until_parks = 1;
    CHECK(h.rt->pool_admit(2, 4096, 4096).status == basalt::model::Status::Refused);
    CHECK(h.sh->parked_slots.empty() && h.rt->bs[1].cached && h.rt->conversations->size() == 0);   // kept in VRAM, nowhere else
    // through admit_room: the server's BWAIT, the slot not taken, no prompt read
    std::vector<int32_t> cold(1024);
    for (size_t i = 0; i < cold.size(); ++i) cold[i] = (int32_t) ((i * 7 + 50) % 200) + 1;
    const uint64_t handle = h.rt->hold_prompt({cold, false});
    {
        std::lock_guard<std::mutex> lk(h.rt->in_mu);
        h.rt->in_lines.push_back("BGEN 2 2 #" + std::to_string(handle));
    }
    CHECK(h.rt->dispatch() == Flow::next);
    CHECK(h.rt->admit_slot == -1 && !h.rt->bs[2].active);   // BWAIT
    CHECK(h.sh->parked_slots.empty() && h.rt->bs[1].cached);
    // room comes back (the running slot ended): the admission goes on, the idle conversation still cached
    h.rt->bs[0].active = false;
    h.sh->refuse_until_parks = 0;
    CHECK(h.rt->pool_admit(2, 4096, 4096).ok());
    CHECK(h.rt->bs[1].cached && h.sh->parked_slots.empty());
}

void test_admit_waits_nothing_idle_preempts_nothing() {
    Harness h(3);
    h.rt->bs[0].active = true;                // a request runs in slot 0, holding VRAM
    h.rt->bs[0].p = 64;
    h.sh->slot_kv_bytes[0] = 100 * 1024;
    h.sessions[0]->state = {777ULL, 64};
    h.sh->fits_after = 0;                     // no single running slot's end would room the admission
    h.sh->refuse_until_parks = 1;             // the pool is short, and nothing is idle to park
    h.sh->waits = true;
    CHECK(h.rt->pool_admit(1, 4096, 4096).status == basalt::model::Status::Refused);
    CHECK(!h.rt->bs[0].swapped && h.sh->parked_slots.empty());   // the running slot keeps its pages: the admission waits
    h.sh->waits = false;                      // upstream's order, for contrast: the newest running slot gives its pages back
    CHECK(h.rt->pool_admit(1, 4096, 4096).ok());
    CHECK(h.rt->bs[0].swapped);
}

void test_admit_waits_spills_oldest_to_disk() {
    const size_t one = one_image_bytes();
    const std::string dir = make_temp_dir("fifo");
    {
        Harness h(5, 2 * one + one / 8, 1, 8, dir, 1ull << 30);   // RAM: two images; disk: a GiB
        CHECK(h.rt->disk.enabled());
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(4, 1);                                 // A in RAM
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(4, 2);                                 // C in RAM
        CHECK(h.rt->conversations->size() == 2 && h.rt->disk.stats().written == 0);   // RAM first: nothing went to disk
        const auto a = h.rt->conversations->best(Harness::prompt_of(1), {}, 0);
        CHECK(a.tokens == 64);
        h.rt->conversations->note_hit(a.index);                     // A was used since C was parked
        h.make_idle(3, 86.0, 1000 * 1024);
        h.park_via_admission(4, 3);                                 // D: the RAM cache is full
        h.rt->disk.flush();
        CHECK((h.sh->parked_slots == std::vector<int>{1, 2, 3}));
        CHECK(h.rt->conversations->size() == 2);                    // C and D in RAM
        CHECK(h.rt->disk.stats().written == 1);                     // A on disk
        CHECK(h.ram_tokens(1) == 0);   // the oldest park left first...
        CHECK(h.disk_tokens(1) > 0);   // ...not the least recently used one
        CHECK(h.ram_tokens(2) == 64);
        CHECK(h.ram_tokens(3) == 64);
    }
    std::filesystem::remove_all(dir);
}

void test_admit_waits_disk_evicts_least_recently_used() {
    const size_t one = one_image_bytes();
    const std::string dir = make_temp_dir("lru");
    const uint64_t per = disk_counted_per_image(dir);
    {
        Harness h(6, one + one / 8, 1, 8, dir + "/store", 2 * per + per / 8);   // RAM: one image; disk: two
        CHECK(h.rt->disk.enabled());
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(5, 1);                                 // X in RAM
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(5, 2);                                 // Y: X spills to disk
        h.rt->disk.flush();
        h.make_idle(3, 86.0, 1000 * 1024);
        h.park_via_admission(5, 3);                                 // Z: Y spills
        h.rt->disk.flush();
        CHECK(h.rt->disk.stats().written == 2 && h.rt->disk.stats().evicted == 0);
        const auto px = Harness::prompt_of(1);
        const auto x = h.rt->disk.best(px.data(), px.size(), {}, 0);
        CHECK(x.tokens > 0);
        h.rt->disk.touch(x);                                        // X is read after Y was written
        h.make_idle(4, 84.0, 1000 * 1024);
        h.park_via_admission(5, 4);                                 // W: Z spills and the disk tier is over its budget
        h.rt->disk.flush();
        const auto st = h.rt->disk.stats();
        CHECK(st.written == 3 && st.evicted == 1);
        CHECK(h.disk_tokens(2) == 0);   // Y, the least recently used, left
        CHECK(h.disk_tokens(1) > 0);   // X, touched, stays...
        CHECK(h.disk_tokens(3) > 0);   // ...and Z
        CHECK(h.ram_tokens(4) == 64);  // W in RAM
    }
    std::filesystem::remove_all(dir);
}

void test_admit_waits_spill_by_value() {
    const size_t one = one_image_bytes();
    const double tokens = 64.0;
    enum class Ends { Written, DroppedValue, DroppedUnpriced };
    struct Case { const char* what; Runtime::SpillCost cost; bool measured_rate; bool policy; Ends ends; };
    // the read back: one / (one x 1024) = 2^-10 s; the re-read: 64 / (64 x k) = 1/k s
    const Case cases[] = {
        {"a re-read dearer than the read back is written", {(double) one * 1024.0, tokens * 512.0, 0.0}, false, true, Ends::Written},
        {"a re-read as dear as the read back is dropped", {(double) one * 1024.0, tokens * 1024.0, 0.0}, false, true, Ends::DroppedValue},
        {"a re-read cheaper than the read back is dropped", {(double) one * 1024.0, tokens * 4096.0, 0.0}, false, true, Ends::DroppedValue},
        {"no rate to price a re-read: not written, and said apart", {0.0, 0.0, 0.0}, false, true, Ends::DroppedUnpriced},
        {"the measured read rate against the fallback disk rate: written", {0.0, 0.0, 0.0}, true, true, Ends::Written},
        {"without the policy: written whatever its value", {(double) one * 1024.0, tokens * 4096.0, 0.0}, false, false, Ends::Written},
    };
    for (const Case& c : cases) {
        const std::string dir = make_temp_dir("value");
        {
            Harness h(4, one + one / 8, 1, 8, dir, 1ull << 30);   // RAM: one image
        CHECK(h.rt->disk.enabled());
            CHECK(h.rt->disk.enabled());
            h.sh->waits = true;
            h.sh->spill_by_value = c.policy;
            h.rt->set_spill_cost(c.cost);
            if (c.measured_rate) h.rt->note_read_rate(1024, 1000.0);   // a long prompt read at 1024 tokens a second
            h.make_idle(1, 90.0, 1000 * 1024);
            h.park_via_admission(3, 1);                             // A in RAM
            h.make_idle(2, 88.0, 1000 * 1024);
            h.park_via_admission(3, 2);                             // C: RAM full, A leaves the RAM cache
            h.rt->disk.flush();
            const auto st = h.rt->disk.stats();
            const int before = g_fail;
            if (c.ends == Ends::Written) {
                CHECK(st.written == 1 && h.rt->conversations->dropped() == 0 && h.drop_causes.empty());
            } else {
                CHECK(st.written == 0 && st.counted == 0 && st.bytes == 0);   // no disk budget spent
                CHECK(h.rt->conversations->dropped() == 1);
                using Drop = basalt::core::ConversationDrop;
                CHECK((h.drop_causes == std::vector<Drop>{c.ends == Ends::DroppedUnpriced ? Drop::Unpriced : Drop::Value}));   // the reason, observable
            }
            CHECK(h.rt->conversations->size() == 1 && (h.sh->parked_slots == std::vector<int>{1, 2}));
            if (g_fail != before) std::printf("  case: %s\n", c.what);
        }
        std::filesystem::remove_all(dir);
    }
}

void test_admit_waits_disk_without_a_path_creates_nothing() {
    const size_t one = one_image_bytes();
    const std::string dir = make_temp_dir("nopath");
    const std::string blocked = dir + "/file";   // a folder cannot be made under a file
    { std::FILE* f = std::fopen(blocked.c_str(), "wb"); CHECK(f != nullptr); if (f) std::fclose(f); }
    {
        basalt::core::ConversationStore store;
        std::string err;
        CHECK(!store.open(blocked + "/conversations", kIdentity, 1ull << 30, err) && !store.enabled());
        CHECK(std::filesystem::exists(blocked) && !std::filesystem::exists(blocked + "/conversations"));   // nothing was created
    }
    {
        Harness h(4, one + one / 8, 1, 8, blocked + "/conversations", 1ull << 30);   // the disk tier has no path: it stays off
        CHECK(!h.rt->disk.enabled());
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(3, 1);                                 // A parks into RAM as before
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(3, 2);                                 // C parks; RAM full, A leaves the RAM cache with no tier below
        CHECK((h.sh->parked_slots == std::vector<int>{1, 2}) && h.rt->conversations->size() == 1);
        CHECK(h.rt->conversations->dropped() == 1 && (h.drop_causes == std::vector<basalt::core::ConversationDrop>{basalt::core::ConversationDrop::Budget}));
        CHECK(std::filesystem::exists(blocked) && !std::filesystem::exists(blocked + "/conversations"));   // still nothing on disk
    }
    {
        Harness h(3, 16, 1, 1, blocked + "/conversations", 1ull << 30);   // no disk path, and the RAM tier holds no image
        h.sh->waits = true;
        h.rt->bs[0].active = true;
        h.make_idle(1, 99.0, 2000 * 1024);
        h.sh->refuse_until_parks = 1;
        CHECK(h.rt->pool_admit(2, 4096, 4096).status == basalt::model::Status::Refused);   // the admission waits...
        CHECK(h.rt->bs[1].cached && h.sh->parked_slots.empty() && h.drop_causes.empty());   // ...and the only copy, in VRAM, stays
    }
    std::filesystem::remove_all(dir);
}

void test_admit_waits_loan_is_not_spilled() {
    const size_t one = one_image_bytes();
    const std::string dir = make_temp_dir("loan");
    {
        Harness h(4, one + one / 8, 1, 8, dir, 1ull << 30);   // RAM: one image
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(3, 1);                                 // A in RAM
        const size_t a = h.rt->conversations->best(Harness::prompt_of(1), {}, 0).index;
        auto loan = h.rt->conversations->take(a);                   // a restore borrows A: it is nobody's to evict
        CHECK(h.rt->conversations->size() == 0);
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(3, 2);                                 // C parks beside the loan
        h.rt->disk.flush();
        CHECK(h.rt->disk.stats().written == 0);                     // nothing went to disk: the loan was not evicted
        CHECK(h.rt->conversations->put_back(std::move(loan), 6));   // A returns: C, the oldest park now, makes room
        for (auto& sc : h.rt->conversations->take_spilled()) h.rt->disk.put(std::move(sc), h.rt->disk_queue_cap());   // as the runtime hands them over
        h.rt->disk.flush();
        CHECK(h.rt->disk.stats().written == 1);
        CHECK(h.disk_tokens(2) > 0);
        CHECK(h.ram_tokens(1) == 64);
        CHECK(h.ram_tokens(2) == 0);
    }
    std::filesystem::remove_all(dir);
}

void test_admit_waits_disk_write_refused() {
    const size_t one = one_image_bytes();
    const std::string dir = make_temp_dir("refused");
    {
        Harness h(4, 16, 1, 1, dir + "/small", 16);   // the RAM tier holds no image, and the disk tier's budget none
        CHECK(h.rt->disk.enabled());
        h.sh->waits = true;
        h.make_idle(1, 99.0, 2000 * 1024);
        h.sh->refuse_until_parks = 1;
        CHECK(h.rt->pool_admit(2, 4096, 4096).status == basalt::model::Status::Refused);   // neither tier takes it: it stays, the admission waits
        CHECK(h.rt->bs[1].cached && h.sh->parked_slots.empty() && h.rt->conversations->size() == 0);
        h.rt->disk.flush();
        CHECK(h.rt->disk.stats().written == 0 && h.rt->disk.stats().counted == 0);   // nothing written, nothing half-written
    }
    {
        Harness h(4, one + one / 8, 1, 8, dir + "/full", 16);   // RAM: one image; the disk tier refuses an eviction
        CHECK(h.rt->disk.enabled());
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(3, 1);                                 // A in RAM
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(3, 2);                                 // C: A leaves the RAM cache, the disk tier refuses it
        h.rt->disk.flush();
        CHECK(h.rt->conversations->size() == 1 && h.ram_tokens(2) == 64);
        CHECK(h.rt->disk.stats().written == 0 && h.rt->disk.stats().refused_budget == 1);   // A is a miss to read again
        CHECK(h.disk_tokens(1) == 0);
    }
    std::filesystem::remove_all(dir);
}

// ---- the two tiers take what the start reserved (reserve_tiers): a tier is enabled only with room obtained --------------

void test_tiers_take_what_the_start_reserved() {
    using State = Runtime::TierReservation::State;
    const size_t one = one_image_bytes();
    {   // no reserver: each budget is taken as reserved, as before, and is the tier's budget
        Harness h(3);
        const auto& t = h.rt->tiers_reserved();
        CHECK(t.ram.state == State::Reserved && t.ram.bytes == (64ull << 20) && t.disk.state == State::Off);
        CHECK(h.rt->tiers_words() == "ram_cache=reserved disk_cache=off");
    }
    {   // reservers that obtained less than asked: the tiers' budgets are what they obtained, nothing more (no second take)
        const std::string dir = make_temp_dir("reserved");
        Runtime::RamReserver less_ram = [](uint64_t) { return Runtime::TierReservation{State::Reserved, 2 * one_image_bytes(), ""}; };
        Runtime::DiskReserver less_disk = [](uint64_t, const std::string&) { return Runtime::TierReservation{State::Reserved, 1ull << 20, ""}; };
        Harness h(4, 64ull << 20, 1, 8, dir, 1ull << 30, less_ram, less_disk);
        CHECK(h.rt->conversations->can_fit(2 * one) && !h.rt->conversations->can_fit(2 * one + 1));
        CHECK(h.rt->disk.enabled() && h.rt->disk.budget() == (1ull << 20));
        std::filesystem::remove_all(dir);
    }
    {   // the RAM reservation failed: nothing parks into RAM, the admission waits, the only copy stays in VRAM
        Runtime::RamReserver no_ram = [](uint64_t) { return Runtime::TierReservation{State::Failed, 0, "the host would not lock it"}; };
        Harness h(3, 64ull << 20, 1, 8, "", 0, no_ram);
        CHECK(h.rt->tiers_reserved().ram.state == State::Failed && h.rt->tiers_words() == "ram_cache=failed disk_cache=off");
        h.sh->waits = true;
        h.rt->bs[0].active = true;
        h.make_idle(1, 99.0, 2000 * 1024);
        h.sh->refuse_until_parks = 1;
        CHECK(h.rt->pool_admit(2, 4096, 4096).status == basalt::model::Status::Refused);
        CHECK(h.rt->bs[1].cached && h.sh->parked_slots.empty() && h.rt->conversations->size() == 0 && h.drop_causes.empty());
    }
    {   // the disk reservation failed: the tier is off, nothing is created, and RAM evictions follow the RAM policy alone
        const std::string dir = make_temp_dir("nodisk");
        Runtime::DiskReserver no_disk = [](uint64_t, const std::string&) { return Runtime::TierReservation{State::Failed, 0, "the volume has no such room"}; };
        Harness h(4, one + one / 8, 1, 8, dir + "/store", 1ull << 30, nullptr, no_disk);
        CHECK(!h.rt->disk.enabled() && h.rt->tiers_words() == "ram_cache=reserved disk_cache=failed");
        h.sh->waits = true;
        h.make_idle(1, 90.0, 1000 * 1024);
        h.park_via_admission(3, 1);
        h.make_idle(2, 88.0, 1000 * 1024);
        h.park_via_admission(3, 2);                                 // RAM full: A leaves under the RAM policy, no tier below
        CHECK(h.rt->conversations->size() == 1 && h.rt->conversations->dropped() == 1);
        CHECK(!std::filesystem::exists(dir + "/store"));            // nothing was created
        std::filesystem::remove_all(dir);
    }
    {   // a tier asked 0 is off whatever a reserver says; one asked and left unreserved, or reserved with no room, failed
        Runtime::RamReserver odd_ram = [](uint64_t) { return Runtime::TierReservation{State::Reserved, 1ull << 20, ""}; };
        Runtime::DiskReserver odd_disk = [](uint64_t, const std::string&) { return Runtime::TierReservation{}; };
        Harness h(3, 0, 1, 8, "", 1ull << 30, odd_ram, odd_disk);
        CHECK(h.rt->tiers_reserved().ram.state == State::Off);
        CHECK(h.rt->tiers_reserved().disk.state == State::Failed && !h.rt->tiers_reserved().disk.why.empty());
        CHECK(h.rt->tiers_words() == "ram_cache=off disk_cache=failed");
        Runtime::DiskReserver no_room = [](uint64_t, const std::string&) { return Runtime::TierReservation{State::Reserved, 0, ""}; };
        Harness g(3, 0, 1, 8, "", 1ull << 30, nullptr, no_room);
        CHECK(g.rt->tiers_reserved().disk.state == State::Failed && g.rt->tiers_reserved().disk.word() == std::string("failed"));
    }
}

// ---- the start's own disk reserver: the reserve container sits under the configured cache directory, and
// nothing crosses between two small directories; a second holder fails its reservation and says so ------------

void test_default_disk_reserver_wires_the_container() {
    using State = Runtime::TierReservation::State;
    const uint64_t budget = 2ull << 20;   // a small container, the sizes the store tests run at
    const std::string dir_a = make_temp_dir("reserve-a"), dir_b = make_temp_dir("reserve-b");
    const std::string store_a = dir_a + "/store", store_b = dir_b + "/store";
    std::vector<int32_t> ids_a(64), ids_b(64);
    for (size_t i = 0; i < ids_a.size(); ++i) ids_a[i] = (int32_t) (i * 3 + 1), ids_b[i] = (int32_t) (i * 5 + 2);
    {   // the effective directory wins: the reservation is the container there, the store's files land in it
        Harness ha(2, 64ull << 20, 1, 8, "", 0);   // the disk tier wired here, as the start wires it
        ha.rt->set_default_disk_reserver();
        const auto tiers = ha.rt->reserve_tiers({64ull << 20, budget, store_a});
        CHECK(tiers.disk.state == State::Reserved && tiers.disk.bytes == budget);
        ha.rt->adopt_default_disk_reserve();
        std::string de;
        CHECK(ha.rt->disk.open(store_a, kIdentity, tiers.disk.bytes, de));
        CHECK(ha.rt->disk.stats().reserve_on);
        const auto img = ha.image_of(ids_a);
        CHECK(ha.rt->disk.put(basalt::core::SavedConversation(img), 1ull << 20));
        ha.rt->disk.flush();
        CHECK(ha.rt->disk.holds(ids_a, {}, 0) && std::filesystem::exists(store_a + "/.shared"));
        std::vector<int32_t> prompt_a = ids_a;
        prompt_a.push_back(-7);
        const auto m = ha.rt->disk.best(prompt_a.data(), prompt_a.size(), {}, 0);
        basalt::core::SavedConversation got;
        CHECK(m.tokens == (int64_t) ids_a.size());
        CHECK(ha.rt->disk.load(m, got, de));
        {   // a second holder on the same directory fails its reservation, and the start says the tier is off
            Harness hb(2, 64ull << 20, 1, 8, "", 0);
            hb.rt->set_default_disk_reserver();
            const auto tiers_b = hb.rt->reserve_tiers({64ull << 20, budget, store_a});
            CHECK(tiers_b.disk.state == State::Failed && !tiers_b.disk.why.empty());
            CHECK(hb.rt->tiers_words() == "ram_cache=reserved disk_cache=failed");
            CHECK(!hb.rt->disk.enabled());
            CHECK(!std::filesystem::exists(store_b + "/store"));   // nothing was created anywhere else
        }
    }
    {   // another small directory: its own container, none of the first one's images in it
        Harness hb(2, 64ull << 20, 1, 8, "", 0);
        hb.rt->set_default_disk_reserver();
        const auto tiers = hb.rt->reserve_tiers({64ull << 20, budget, store_b});
        CHECK(tiers.disk.state == State::Reserved);
        hb.rt->adopt_default_disk_reserve();
        std::string de;
        CHECK(hb.rt->disk.open(store_b, kIdentity, tiers.disk.bytes, de));
        CHECK(hb.rt->disk.stats().reserve_on);
        CHECK(!hb.rt->disk.holds(ids_a, {}, 0));   // a's images are a's container's
        const auto img = hb.image_of(ids_b);
        CHECK(hb.rt->disk.put(basalt::core::SavedConversation(img), 1ull << 20));
        hb.rt->disk.flush();
        CHECK(hb.rt->disk.holds(ids_b, {}, 0));
        const auto m = hb.rt->disk.best(ids_a.data(), ids_a.size(), {}, 0);
        CHECK(m.tokens == 0);
    }
    std::filesystem::remove_all(dir_a);
    std::filesystem::remove_all(dir_b);
}

}  // namespace

int main() {
    test_short_warm_turn_preserves_grace();
    test_decode_window_preserves_grace();
    test_cold_prefill_preempts_largest_before_kv_back();
    test_multiple_idle_slots_largest_then_oldest();
    test_ripe_parked_before_unripe_zero_double_park();
    test_pool_yield_read_preempt_vs_ripe_own();
    test_non_parkable_slot_not_dropped_or_retried();
    test_no_idle_slots_no_op();
    test_bgen_admit_room_cold_vs_warm();
    test_deferred_bgen_admit_room_preempts_before_prefill();
    test_admit_waits_ram_takes_before_vram_goes();
    test_admit_waits_second_park_makes_the_room();
    test_admit_waits_ram_refused_keeps_and_waits();
    test_admit_waits_nothing_idle_preempts_nothing();
    test_admit_waits_spills_oldest_to_disk();
    test_admit_waits_disk_evicts_least_recently_used();
    test_admit_waits_spill_by_value();
    test_admit_waits_loan_is_not_spilled();
    test_admit_waits_disk_write_refused();
    test_admit_waits_disk_without_a_path_creates_nothing();
    test_tiers_take_what_the_start_reserved();
    test_default_disk_reserver_wires_the_container();
    if (g_fail) return 1;
    std::printf("preempt_idle_evict_test: ok\n");
    return 0;
}
