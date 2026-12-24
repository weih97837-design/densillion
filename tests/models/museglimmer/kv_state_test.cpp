// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4: the drafter still offers its block on the wrapped cache, the
// saved state is running_bytes() long, restored it saves to the same bytes and decodes the same greedy tokens; filled to
// within 12 positions of the context end, fewer than a drafter block, the drafter offers nothing and the last positions
// still decode. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either; the
// drafter's checks need a pack that carries it. The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

core::CheckpointBytes save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    core::CheckpointBytes bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const core::CheckpointBytes& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

bool disk_restore(model::ModelSession& s, const std::vector<core::ConversationKv>& kv,
                  const core::CheckpointBytes& state, const std::vector<int32_t>& prompt,
                  const std::vector<int32_t>& lead) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-glimmer-quark-" + std::to_string((long long) platform::process_id()));
    const auto utf8 = path.u8string();
    const std::string dir(utf8.begin(), utf8.end());
    constexpr uint64_t budget = 1ull << 30, identity = 0x514701;
    core::SavedConversation image;
    image.cvec = false;
    image.live.ids = prompt;
    image.live.ids.insert(image.live.ids.end(), lead.begin(), lead.end() - 1);
    image.live.state_a = state;
    image.kv = kv;
    std::vector<int32_t> next = image.live.ids;
    next.push_back(lead.back());
    std::string err;
    {
        core::ConversationStore disk;
        if (!disk.open(dir, identity, budget, err) || !disk.put(std::move(image), budget)) return false;
        disk.flush();
    }
    core::SavedConversation loaded;
    bool ok = false;
    {
        core::ConversationStore disk;
        if (!disk.open(dir, identity, budget, err)) return false;
        const auto m = disk.best(next.data(), next.size(), {}, false);
        ok = m.tokens == (int64_t) next.size() - 1 && disk.load(m, loaded, err);
        disk.clear();
    }
    if (!ok) {
        std::printf("QuarkKV SSD image: %s\n", err.c_str());
        return false;
    }
    s.kv_trim(0);
    const int64_t pos = (int64_t) loaded.live.ids.size();
    return s.restore_cells(loaded.kv, pos).ok() && restore(s, loaded.live.state_a, pos) &&
           s.set_history(loaded.live.ids.data(), pos).ok();
}

std::vector<int32_t> run(const std::string& pack, const char* kv, bool drafter, int ram_cache = -1) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192, kPrompt = 6600;   // past a window layer's ring of 4128 cells: the prompt wraps it
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.glimmer_quark_ram_cache = ram_cache;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    model::Started started;
    need(a->start(req, started), "start");
    const int vocab = (int) started.model->desc().n_vocab;
    const auto token_at = [vocab](int64_t i) { return (int32_t) ((1000 + i * 7919) % vocab); };
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (--kv ") + kv +
                              (ram_cache >= 0 ? " --kv-ram --kv-ram-cache " + std::to_string(ram_cache) : "") + ")";
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    const bool quark = std::string(kv) == "quark";
    constexpr int rewind_at = 2048;
    core::CheckpointBytes early;
    std::vector<int32_t> early_tokens;
    if (quark) {
        auto prefix = p;
        prefix.n_tokens = rewind_at;
        need(s.prefill_chunk(prefix), "prefill to early checkpoint");
        early = save(s, rewind_at);
        early_tokens = greedy(s, prompt[rewind_at], rewind_at, 4);
        check(restore(s, early, rewind_at), "the early QuarkKV checkpoint mounts before the tail wraps" + at_kv);
        p.pos = rewind_at;
        p.tokens += rewind_at;
        p.n_tokens -= rewind_at;
    }
    need(s.prefill_chunk(p), "prefill");
    const std::vector<int32_t> lead = greedy(s, prompt.back(), kPrompt - 1, 8);
    const int64_t at = kPrompt - 1 + 8;
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        check(nd == 15, "the drafter offers 15 drafts past the ring wrap" + at_kv);
    }
    const core::CheckpointBytes state = save(s, at);
    check(quark ? state.size() <= s.running_bytes() : state.size() == s.running_bytes(),
          "the saved state fits the running-state budget" + at_kv);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    check(restore(s, state, at), "the wrapped state goes back" + at_kv);
    check(save(s, at) == state, "saved again it has the same bytes" + at_kv);
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after restoring the wrapped rings" + at_kv);
    // the 13 global layers' cells parked and put back: their bytes are the format's cells, and the tokens do not change
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, at), "save_cells");
    const std::string name = kv;
    check(!cells.empty(), "global layers are captured" + at_kv);
    if (cells.empty()) return {};
    namespace mg = basalt::models::museglimmer;
    const int heads = (int) cells[0].heads, hd = (int) cells[0].head_dim;
    if (name == "quark") {
        const size_t raw = (size_t) at * mg::kv_cell_bytes(mg::KvType::F16, heads, hd);
        check(cells[0].k.size() > 0 && cells[0].bytes() < 2 * raw, "the parked QuarkKV image is compressed" + at_kv);
        const int fmt = cells[0].format;
        cells[0].format = 3;
        check(!s.restore_cells(cells, at).ok(), "a legacy FP16 image cannot be restored as QuarkKV");
        cells[0].format = fmt;
        for (auto& part : cells) part.cells = at - 1;
        check(s.restore_cells(cells, at - 1).ok(), "a prefix with a retained FP16 tail restores" + at_kv);
        for (auto& part : cells) part.cells = at - 256;
        check(!s.restore_cells(cells, at - 256).ok(), "an earlier prefix asks for a fresh prefill" + at_kv);
        for (auto& part : cells) part.cells = at;
    } else {
        const auto fmt = name == "nvfp4" ? mg::KvType::N4 : name == "int8" ? mg::KvType::I8 : mg::KvType::F16;
        const size_t cell = (size_t) mg::kv_cell_bytes(fmt, heads, hd);
        check(cells[0].k.size() == (size_t) at * cell && cells[0].v.size() == (size_t) at * cell,
              "a parked conversation holds " + std::to_string(cell) + " bytes a position and layer" + at_kv);
    }
    s.kv_trim(0);
    need(s.restore_cells(cells, at), "restore_cells");
    check(restore(s, state, at) && greedy(s, lead.back(), at, 24) == first,
          "the same greedy tokens after parking and restoring the global cells" + at_kv);
    if (name == "quark" && ram_cache < 0) {
        check(disk_restore(s, cells, state, prompt, lead) && greedy(s, lead.back(), at, 24) == first,
              "a reopened SSD store restores the same greedy tokens" + at_kv);
    }
    // within 12 positions of the context end: fewer than a drafter block remain
    const int64_t next = at + 24, end = kContext - 12;
    std::vector<int32_t> more((size_t) (end - next));
    for (size_t i = 0; i < more.size(); ++i) more[i] = token_at(next + (int64_t) i);
    model::PrefillRequest q;
    q.tokens = more.data();
    q.n_tokens = (int) more.size();
    q.pos = next;
    q.total_tokens = (int) more.size();
    need(s.prefill_chunk(q), "prefill to the end");
    if (drafter) {
        nd = -1;
        need(s.draft_begin(prompt[0], end, 15), "draft_begin near the end");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end near the end");
        check(nd == 0, "12 positions from the context end the drafter offers nothing" + at_kv);
    }
    const std::vector<int32_t> last = greedy(s, prompt[0], end, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode" + at_kv);
    if (quark) {
        check(restore(s, early, rewind_at), "the early QuarkKV checkpoint mounts after the FP16 tail wraps" + at_kv);
        check(greedy(s, prompt[rewind_at], rewind_at, 4) == early_tokens,
              "rewinding past the overwritten FP16 tail preserves greedy output" + at_kv);
    }
    std::vector<int32_t> result = lead;
    result.insert(result.end(), first.begin(), first.end());
    result.insert(result.end(), last.begin(), last.end());
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    program::CommonOptions o;
    o.model = pack;
    const bool drafter = models::museglimmer::make_adapter()->planned_spec(o) > 0;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter);
    const auto resident = run(pack, "quark", drafter);
    check(!resident.empty() && resident == run(pack, "quark", drafter, 3), "QuarkKV RAM and VRAM greedy tokens agree");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
