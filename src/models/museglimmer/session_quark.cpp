// src/models/museglimmer/session_quark.cpp - a test build's measurement, BASALT_GLIMMER_QUARK_SIM=1 with --kv fp16 on one
// card: the global layers' fp16 cells take QuarkKV's numerics in place, before any QuarkKV attention exists, so a run
// measures QuarkKV's accuracy against the same path with the switch off.
//
// Before a call's rows at `pos` (a decode window, a batch window's segment, a prompt piece), every cell from the sink to
// S(pos) = floor16(pos - lag) not yet taken is rotated, trellis-coded (keys 3 bits, values 2, the unbiased token scale),
// decoded, rotated back and written over its fp16 value, once: a row at pos reads what QuarkKV's store would give for
// those cells (up to the fp16 rounding after the rotation back), and fp16 for the sink and the newest cells. The window
// layers are not touched.
//
// - A cell within the lag of a call's first row is never taken: every cell before that row is committed, so a draft's
//   rejected rows (at the row and after it) were never coded and a rollback needs nothing.
// - A rewind below the cells taken (a new prompt, a checkpoint) keeps the cells before it as they are (coded, as their
//   reads were) and takes the later ones once they are written again and fall behind.
// - A cell is never coded twice (coding is not idempotent): a parked or swapped conversation carries how far it was taken,
//   a byte a cell (1: taken) in its first global layer's k_scale, which a store's cut keeps for the cells it keeps; a
//   restore takes up from there.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/seal.hpp"
#include "basalt/kernels/seal_codec.hpp"
#include "basalt/model/kv_formats.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

namespace sc = basalt::kernels::seal128;

constexpr int64_t kSink = 128;   // QuarkKV's cells never coded: the first ones
constexpr int64_t kLag = 208;    // a block is coded once it ends this far behind the head
constexpr int64_t kBlock = sc::BLOCK;
constexpr int kKeyBits = sc::key_bits(sc::QUARK_K3V2), kValueBits = sc::value_bits(sc::QUARK_K3V2);
constexpr int kPassBlocks = 32;  // seal blocks a layer and head in one pass (the scratch)

int64_t up_block(int64_t c) { return (c + kBlock - 1) / kBlock * kBlock; }

// The switch, read once; a release build does not read it.
bool sim_asked() {
    static const bool asked = [] {
        const char* v = model::kv_test_build() ? std::getenv("BASALT_GLIMMER_QUARK_SIM") : nullptr;
        return v != nullptr && std::string(v) == "1";
    }();
    return asked;
}

void tell(bool on) {
    static const bool once = [on] {
        if (on)
            basalt::log::warn("basalt museglimmer", "measurement mode: QuarkKV's numerics on the global layers' fp16 cells (keys %d bits, "
                              "values %d, sink %lld, lag %lld)", kKeyBits, kValueBits, (long long) kSink, (long long) kLag);
        else
            basalt::log::warn("basalt museglimmer", "BASALT_GLIMMER_QUARK_SIM needs --kv fp16 on one card: not simulated");
        return true;
    }();
    (void) once;
}

}  // namespace

bool Session::quark_sim_init(std::string& err) {
    qs_ = QuarkSim{};
    if (!sim_asked()) return true;
    qs_.on = m_.kv_type() == KvType::F16 && !m_.cut().split() && g_.hd == sc::D;
    tell(qs_.on);
    if (!qs_.on) return true;
    qs_.done = kSink;
    qs_.cells.n_kv = g_.n_kv;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if (qs_.cells.n == kTreeLayers) {
            err = "the QuarkKV simulation takes at most " + std::to_string(kTreeLayers) + " global layers";
            return false;
        }
        qs_.cells.c[qs_.cells.n++] = caches_[(size_t) l];
    }
    const size_t blocks = (size_t) qs_.cells.n * g_.n_kv * kPassBlocks;
    bool ok = true;
    qs_.xk = (float*) alloc(blocks * kBlock * sc::D * 4, ok);
    qs_.xv = (float*) alloc(blocks * kBlock * sc::D * 4, ok);
    qs_.ck = (uint8_t*) alloc(blocks * sc::block_bytes(kKeyBits), ok);
    qs_.cv = (uint8_t*) alloc(blocks * sc::block_bytes(kValueBits), ok);
    qs_.cb = (float*) alloc(sc::CODEBOOK * 4, ok);
    qs_.signs = (int8_t*) alloc(sc::D, ok);
    std::vector<float> cb((size_t) sc::CODEBOOK);
    int8_t signs[sc::D];
    sc::build_codebook(cb.data());
    sc::make_signs(signs);
    if (!ok || cudaMemcpy(qs_.cb, cb.data(), cb.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(qs_.signs, signs, sizeof signs, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for the QuarkKV simulation";
        return false;
    }
    return true;
}

bool Session::quark_sim(int64_t pos, cudaStream_t st, std::string& err) {
    if (!qs_.on) return true;
    if (qs_.done > pos) qs_.done = std::max(kSink, up_block(pos));   // a rewind: the cells from pos on are written again
    const int64_t to = std::max(kSink, std::max<int64_t>(0, pos - kLag) / kBlock * kBlock);
    if (to <= qs_.done) return true;
    const KvSim& c = qs_.cells;
    try {
        for (int64_t first = qs_.done; first < to;) {
            const int n = (int) std::min<int64_t>(kPassBlocks, (to - first) / kBlock);
            const int nb = c.n * c.n_kv * n;
            kv_sim_gather(c, first, n, qs_.xk, qs_.xv, st);
            bk::seal128_encode_blocks(qs_.xk, nb, kKeyBits, qs_.cb, qs_.signs, qs_.ck, st, nullptr, 1, true);
            bk::seal128_encode_blocks(qs_.xv, nb, kValueBits, qs_.cb, qs_.signs, qs_.cv, st, nullptr, 1, true);
            bk::seal128_decode_blocks(qs_.ck, nb, kKeyBits, qs_.cb, qs_.signs, qs_.xk, st);
            bk::seal128_decode_blocks(qs_.cv, nb, kValueBits, qs_.cb, qs_.signs, qs_.xv, st);
            kv_sim_scatter(c, first, n, qs_.xk, qs_.xv, st);
            first += n * kBlock;
        }
    } catch (const std::exception& e) {
        err = std::string("the QuarkKV simulation: ") + e.what();
        return false;
    }
    if (!check(err)) return false;
    qs_.done = to;
    return true;
}

void Session::quark_sim_save(std::vector<core::ConversationKv>& kv, int64_t positions) const {
    if (!qs_.on || kv.empty() || positions <= 0) return;
    core::ConversationBuffer& taken = kv[0].k_scale;
    taken.resize((size_t) positions, 0);
    const int64_t to = std::min(qs_.done, positions);
    if (to > kSink)
        taken.visit((size_t) kSink, (size_t) (to - kSink), [](uint8_t* p, size_t n, size_t) {
            std::memset(p, 1, n);
            return true;
        });
}

void Session::quark_sim_restored(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!qs_.on) return;
    int64_t w = kSink;   // an image without the bytes: nothing taken
    if (!kv.empty() && positions > kSink && kv[0].k_scale.size() >= (size_t) positions) {
        std::vector<uint8_t> taken((size_t) positions);
        if (kv[0].k_scale.read(taken.data(), 0, taken.size()))
            while (w < positions && taken[(size_t) w]) ++w;
    }
    // (a run to the end of an image that ends inside a block: that block's later cells are written fresh and never taken)
    qs_.done = std::max(kSink, up_block(w));
}

std::string Session::disk_identity_words() const {
    return qs_.on ? "glimmer_quark_sim k3v2 d128 sink 128 lag 208 unbiased_k unbiased_v" : std::string();
}

}  // namespace basalt::models::museglimmer
