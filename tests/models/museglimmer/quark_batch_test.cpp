// tests/models/museglimmer/quark_batch_test.cpp - a batch's QuarkKV slots seal their own written cells: slots of
// different lengths in one window agree with their own solo runs token for token, a short and a long slot crossing the
// seal boundary keep the short slot's reads its own (nothing seals at another slot's head), and, in the long case, a
// slot past the dense tail's length keeps reading its sealed blocks. Needs a Muse Glimmer pack (argument or
// BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either. The long case runs when "long" is the second argument.
#include "models/museglimmer/adapter.hpp"

#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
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

struct Slot {
    std::vector<int32_t> tok, pos, out;
    bool finite = true;
};

// the prompts of a mixed batch: two short slots and two long ones, the long heads 218 past the short ones
std::vector<std::vector<int32_t>> mixed_prompts(int64_t sink, int64_t lag) {
    std::vector<int32_t> base(6, 954);
    for (int i = 0; i < 6; ++i) base[(size_t) i] += i;
    std::vector<int32_t> long_prompt((size_t) (sink + lag + 96), 1200);
    return {base, base, long_prompt, long_prompt};
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    const bool long_case = argc > 2 && std::string(argv[2]) == "long";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    const int64_t steps = long_case ? 8500 : 8;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = long_case ? 16384 : 2048;
    req.sessions = 8;
    req.kv = "quark";
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    auto& slots = started.sessions;
    const std::vector<std::vector<int32_t>> prompts = mixed_prompts(mg::kQuarkSink, mg::kQuarkLag);

    // every slot prefills its own prompt; the batch of four runs the slots together, each sealing its own cells on
    // its own stream before the shared window (batch_reserve); the solo twins run the same prompts alone
    std::vector<Slot> batch(4), solo(4);
    std::vector<model::ModelSession*> peers;
    for (int i = 0; i < 4; ++i) {
        peers.push_back(slots[(size_t) i].get());
        for (auto* group : {&batch, &solo}) {
            Slot& s = (*group)[(size_t) i];
            model::ModelSession& session = group == &batch ? *peers[(size_t) i] : *slots[(size_t) 4 + (size_t) i].get();
            if (const model::Result e = session.prepare(); !e.ok()) {
                std::fprintf(stderr, "prepare: %s\n", e.message.c_str());
                return 1;
            }
            model::PrefillRequest r;
            r.tokens = prompts[(size_t) i].data();
            r.n_tokens = (int) prompts[(size_t) i].size();
            r.pos = 0;
            if (const model::Result e = session.prefill_chunk(r); !e.ok()) {
                std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
                return 1;
            }
            s.tok.push_back(prompts[(size_t) i].back());
            s.pos.push_back((int32_t) prompts[(size_t) i].size());
        }
    }
    for (int64_t step = 0; step < steps; ++step) {
        std::vector<model::DecodeRequest> reqs(4);
        std::vector<int32_t> next(4, -1);
        for (int i = 0; i < 4; ++i) {
            reqs[(size_t) i].tokens = &batch[(size_t) i].tok.back();
            reqs[(size_t) i].n_tokens = 1;
            reqs[(size_t) i].pos = batch[(size_t) i].pos.back();
            reqs[(size_t) i].next_token = &next[(size_t) i];
        }
        model::Result e = static_cast<model::BatchSession&>(*peers[0]).decode_batch(
            peers.data(), reqs.data(), 4);
        if (!e.ok()) {
            std::fprintf(stderr, "batch decode: %s\n", e.message.c_str());
            return 1;
        }
        for (int i = 0; i < 4; ++i) {
            model::DecodeRequest r;
            r.tokens = &solo[(size_t) i].tok.back();
            r.n_tokens = 1;
            r.pos = solo[(size_t) i].pos.back();
            r.next_token = &next[(size_t) i];
            if (const model::Result e2 = slots[(size_t) 4 + (size_t) i]->decode_window(r); !e2.ok()) {
                std::fprintf(stderr, "solo decode: %s\n", e2.message.c_str());
                return 1;
            }
        }
        for (int i = 0; i < 4; ++i) {
            batch[(size_t) i].out.push_back(next[(size_t) i]);
            solo[(size_t) i].out.push_back(next[(size_t) i]);
            for (auto* group : {&batch, &solo}) {
                Slot& s = (*group)[(size_t) i];
                if (next[(size_t) i] < 0 || next[(size_t) i] >= nv) s.finite = false;
                s.tok.push_back(next[(size_t) i]);
                s.pos.push_back(s.pos.back() + 1);
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        check(batch[(size_t) i].finite && solo[(size_t) i].finite, "slot " + std::to_string(i) + " picks valid tokens");
        check(batch[(size_t) i].out == solo[(size_t) i].out,
              "slot " + std::to_string(i) + (i < 2 ? " (short, the other slot's head runs past its seal)" : " (long) ") +
                  " batched picks its own solo tokens");
    }
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
