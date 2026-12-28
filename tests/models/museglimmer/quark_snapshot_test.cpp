// tests/models/museglimmer/quark_snapshot_test.cpp
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/model/adapter.hpp"
#include "basalt/core/conversation_cache.hpp"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {
int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
bool readbuf(const core::ConversationBuffer& b, std::vector<uint8_t>& out) {
    out.assign(b.size(), 0);
    if (out.empty()) return true;
    return b.read(out.data(), 0, out.size());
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
    std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    if (!a) { std::fprintf(stderr, "no museglimmer adapter\n"); return 1; }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 2048;
    req.sessions = 1;
    req.kv = "quark";
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions[0];
    if (const model::Result e = s.prepare(); !e.ok()) { std::fprintf(stderr, "prepare: %s\n", e.message.c_str()); return 1; }
    {
        std::vector<int32_t> prompt = {954,955,956,957,958,959,960,961};
        model::PrefillRequest r;
        r.tokens = prompt.data(); r.n_tokens = (int)prompt.size(); r.pos = 0;
        if (const model::Result e = s.prefill_chunk(r); !e.ok()) { std::fprintf(stderr, "prefill: %s\n", e.message.c_str()); return 1; }
    }
    int32_t tok = 961;
    for (int i = 0; i < 360; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok; r.n_tokens = 1; r.pos = 8 + i; r.next_token = &next;
        if (const model::Result e = s.decode_window(r); !e.ok()) { std::fprintf(stderr, "decode: %s\n", e.message.c_str()); return 1; }
        tok = next;
    }
    const int64_t positions = 368;
    std::vector<core::ConversationKv> saved;
    const model::Result se = s.save_cells(saved, positions);
    if (!se.ok() || saved.empty()) {
        std::fprintf(stderr, "save_cells failed: %s\n", se.message.c_str());
        return 1;
    }
    check(se.ok(), "save_cells (QuarkKV) succeeds");
    check(!saved.empty(), "saved image is non-empty");
    check(saved.front().format == 0x514701, "saved payload carries the 0x514701 tag");
    check(saved.front().cells == positions, "saved cells == positions");
    std::vector<uint8_t> hdr;
    bool hok = readbuf(saved.front().k_scale, hdr);
    check(hok && hdr.size() == sizeof(int64_t) * 2, "header read succeeds");
    int64_t sealed = 0;
    if (hdr.size() == sizeof(int64_t) * 2) std::memcpy(&sealed, hdr.data() + sizeof(int64_t), sizeof(int64_t));
    check(sealed == mg::quark_seal_end(positions), "header sealed matches quark_seal_end(positions)");
    check(mg::quark_blocks(sealed) > 0, "sealed records are non-empty for this geometry");
    check(saved.front().k.size() == (size_t)mg::quark_blocks(sealed) * (size_t)saved.front().heads * mg::kQuarkHeadBytes,
          "sealed record bytes match quark_blocks(sealed)");
    check(saved.front().v.size() > 0 && saved.front().v_scale.size() > 0, "dense sink/tail buffers are non-empty");
    check(saved.front().k_scale.size() == sizeof(int64_t) * 2, "image header carries positions and sealed");
    size_t bytes = 0;
    for (const auto& kv : saved) bytes += kv.k.size() + kv.v.size() + kv.k_scale.size() + kv.v_scale.size();
    check(bytes == s.cells_bytes(positions), "saved byte count matches cells_bytes");
    std::vector<core::ConversationKv> bad = saved;
    bad.front().cells = positions + 1;
    const model::Result re = s.restore_cells(bad, positions);
    check(!re.ok(), "restore_cells refuses corrupted geometry");
    s.kv_trim(0);
    const model::Result ro = s.restore_cells(saved, positions);
    check(ro.ok(), "restore_cells accepts the saved image");
    std::vector<core::ConversationKv> reread;
    const model::Result se2 = s.save_cells(reread, positions);
    check(se2.ok() && reread.size() == saved.size(), "re-read after restore succeeds with same layer count");
    bool identical = se2.ok() && reread.size() == saved.size();
    for (size_t i = 0; identical && i < saved.size(); ++i) {
        if (reread[i].format != saved[i].format || reread[i].cells != saved[i].cells ||
            reread[i].heads != saved[i].heads || reread[i].head_dim != saved[i].head_dim ||
            reread[i].k.size() != saved[i].k.size() || reread[i].v.size() != saved[i].v.size() ||
            reread[i].k_scale.size() != saved[i].k_scale.size() || reread[i].v_scale.size() != saved[i].v_scale.size())
            identical = false;
        if (identical) {
            std::vector<uint8_t> ra, rb, rc, rd, re2, rf, rg, rh;
            bool rok = readbuf(reread[i].k, ra) && readbuf(saved[i].k, rb) && readbuf(reread[i].v, rc) && readbuf(saved[i].v, rd) &&
                       readbuf(reread[i].k_scale, re2) && readbuf(saved[i].k_scale, rf) && readbuf(reread[i].v_scale, rg) && readbuf(saved[i].v_scale, rh);
            check(rok, "re-read buffers readable");
            if (rok && (ra != rb || rc != rd || re2 != rf || rg != rh)) identical = false;
        }
    }
    check(identical, "re-read after restore is byte-for-byte identical");
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
