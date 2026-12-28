// tests/models/museglimmer/quark_session_test.cpp - a QuarkKV session end to end on a pack: a read and a decode run
// past the first sealed blocks, two slots kept apart (their stores, cursors and workspaces are their own), a fresh slot
// repeating a run bit for bit, and the refusal of a host KV placement beside it. Needs a Muse Glimmer pack (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The server's flag list keeps --kv quark out until this
// has run on real hardware; the test starts the model directly.
#include "models/museglimmer/adapter.hpp"

#include "basalt/model/adapter.hpp"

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
    if (!a) {
        std::fprintf(stderr, "no museglimmer adapter\n");
        return 1;
    }
    // A host KV placement beside QuarkKV is refused, not silently changed.
    {
        model::LoadRequest bad;
        bad.paths = {pack};
        bad.max_context = 2048;
        bad.sessions = 1;
        bad.kv = "quark";
        bad.kv_host_vmm = true;
        model::Started started;
        const model::Result e = a->start(bad, started);
        check(!e.ok() && e.message.find("host KV placement") != std::string::npos,
              "a QuarkKV load with a host KV placement is refused");
    }
    // Three slots: two runs of different prompts, and a third repeating the first's. Every run reads and writes past
    // the seal boundary (sink 128, lag 208: the first blocks seal at position 336).
    constexpr int kSteps = 380;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 2048;
    req.sessions = 3;
    req.kv = "quark";
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    check(started.sessions.size() == 3, "three QuarkKV slots started");
    const int64_t nv = started.model->desc().n_vocab;
    std::vector<int32_t> base(8, 954);
    for (int i = 0; i < 8; ++i) base[(size_t) i] += i;
    const auto run = [&](model::ModelSession& s, int shift) {
        std::vector<int32_t> prompt = base;
        for (int32_t& t : prompt) t += shift;
        std::vector<int32_t> tokens;
        if (const model::Result e = s.prepare(); !e.ok()) {
            std::fprintf(stderr, "prepare: %s\n", e.message.c_str());
            std::exit(1);
        }
        {
            model::PrefillRequest r;
            r.tokens = prompt.data();
            r.n_tokens = (int) prompt.size();
            r.pos = 0;
            if (const model::Result e = s.prefill_chunk(r); !e.ok()) {
                std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
                std::exit(1);
            }
        }
        int32_t tok = prompt.back();
        bool finite = true;
        for (int i = 0; i < kSteps; ++i) {
            int32_t next = -1;
            model::DecodeRequest r;
            r.tokens = &tok;
            r.n_tokens = 1;
            r.pos = (int64_t) prompt.size() + i;
            r.next_token = &next;
            if (const model::Result e = s.decode_window(r); !e.ok()) {
                std::fprintf(stderr, "decode at %lld: %s\n", (long long) r.pos, e.message.c_str());
                std::exit(1);
            }
            if (next < 0 || next >= nv) finite = false;
            tokens.push_back(next);
            tok = next;
        }
        return std::pair(tokens, finite);
    };
    auto [toks_a, finite_a] = run(*started.sessions[0], 0);
    auto [toks_b, finite_b] = run(*started.sessions[1], 1);
    auto [toks_c, finite_c] = run(*started.sessions[2], 0);
    check(finite_a && finite_b && finite_c, "every slot's picks are valid tokens through the sealed region");
    check(toks_a == toks_c, "a fresh slot repeating a slot's run picks the same tokens (its own store, no mixing)");
    check(toks_a != toks_b, "a different prompt's slot does not follow the first's picks");
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
