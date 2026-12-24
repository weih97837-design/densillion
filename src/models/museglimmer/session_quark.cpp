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
#include "basalt/platform/memory.hpp"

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

bool Session::quark_init(std::string& err) {
    if (m_.kv_type() != KvType::Quark) return true;
    if (g_.hd != sc::D) {
        err = "QuarkKV requires a head dimension of 128";
        return false;
    }
    int globals = 0;
    for (int l = 0; l < g_.n_layers; ++l) if (!g_.swa[(size_t) l]) ++globals;
    if (globals == 0) {
        err = "QuarkKV requires global attention layers";
        return false;
    }
    auto& pool = pooled_[0];
    const size_t dense_bytes = (size_t) g_.n_kv * sc::D * sizeof(uint16_t);
    std::vector<void*> dense;
    const int64_t cap = std::min<int64_t>(std::max<int64_t>(m_.context(), kQuarkSink + kQuarkBlock), kQuarkDenseCells);
    const int64_t stride = pool.add_cells(std::vector<uint64_t>((size_t) globals * 2, dense_bytes), cap, dense, err);
    if (!stride) return false;
    const int64_t block_bytes = (int64_t) globals * g_.n_kv * kQuarkHeadBytes;
    uint8_t* blocks = nullptr;
    const int64_t count = quark_blocks(m_.context());
    const int64_t ram_cache = m_.flags().glimmer_quark_ram_cache;
    const int64_t resident = ram_cache < 0 ? count : std::min(count, ram_cache);
    if (resident) {
        blocks = static_cast<uint8_t*>(pool.add(block_bytes / kQuarkBlock, resident * kQuarkBlock, err));
        if (!blocks) return false;
    }
    if (ram_cache >= 0) quark_.host_bytes = (uint64_t) count * block_bytes;

    bool ok = true;
    const size_t pass = (size_t) kPassBlocks * g_.n_kv;
    qs_.xk = (float*) alloc(pass * kBlock * sc::D * sizeof(float), ok);
    qs_.xv = (float*) alloc(pass * kBlock * sc::D * sizeof(float), ok);
    qs_.ck = (uint8_t*) alloc(pass * sc::block_bytes(kKeyBits), ok);
    qs_.cv = (uint8_t*) alloc(pass * sc::block_bytes(kValueBits), ok);
    qs_.cb = (float*) alloc(sc::CODEBOOK * sizeof(float), ok);
    qs_.signs = (int8_t*) alloc(sc::D, ok);
    quark_.sealed = (int32_t*) alloc(sizeof(int32_t), ok);
    quark_.device = (QuarkStore*) alloc((size_t) globals * sizeof(QuarkStore), ok);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for QuarkKV workspace";
        return false;
    }
    quark_.layers.resize((size_t) globals);
    for (int l = 0, i = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int64_t offset = (int64_t) i * g_.n_kv * kQuarkHeadBytes;
        uint8_t* layer = blocks ? blocks + offset : nullptr;
        quark_.layers[(size_t) i] = {ram_cache < 0 ? layer : nullptr, block_bytes, qs_.cb, qs_.signs, quark_.sealed,
                                    ram_cache >= 0 ? layer : nullptr, ram_cache >= 0 ? resident : 0};
        caches_[(size_t) l] = {dense[2 * i], dense[2 * i + 1], cap, stride, stride, quark_.device + i};
        ++i;
    }
    float cb[sc::CODEBOOK];
    int8_t signs[sc::D];
    sc::build_codebook(cb);
    sc::make_signs(signs);
    const int32_t start = kQuarkSink;
    if (cudaMemcpy(qs_.cb, cb, sizeof cb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(qs_.signs, signs, sizeof signs, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(quark_.sealed, &start, sizeof start, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(quark_.device, quark_.layers.data(), quark_.layers.size() * sizeof(QuarkStore), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "initializing the QuarkKV workspace failed";
        return false;
    }
    m_.set_least(pool.least_backing());
    return true;
}

bool Session::quark_host_back(std::string& err) {
    if (!quark_.host_bytes || quark_.host) return true;
    // Other slots may grow on the serving and prompt threads at the same time.
    const std::lock_guard lock(m_.kv_pool().mu);
    bool known = false;
    const uint64_t budget = basalt::platform::ram_budget(&known);
    if (known && quark_.host_bytes > budget) {
        err = "insufficient pinned RAM for QuarkKV at this context; lower --max-context or use --no-kv-ram";
        return false;
    }
    uint8_t* mapped = nullptr;
    if (cudaHostAlloc((void**) &quark_.host, quark_.host_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &mapped, quark_.host, 0) != cudaSuccess) {
        quark_host_trim();
        cudaGetLastError();
        err = "allocating mapped pinned RAM for QuarkKV failed";
        return false;
    }
    const size_t bytes = (size_t) g_.n_kv * kQuarkHeadBytes;
    for (size_t i = 0; i < quark_.layers.size(); ++i) quark_.layers[i].blocks = mapped + i * bytes;
    if (cudaMemcpy(quark_.device, quark_.layers.data(), quark_.layers.size() * sizeof(QuarkStore), cudaMemcpyHostToDevice) != cudaSuccess) {
        quark_host_trim();
        err = "initializing the RAM QuarkKV block directory failed";
        return false;
    }
    return true;
}

void Session::quark_host_trim() {
    if (!quark_.host) return;
    cudaFreeHost(quark_.host);
    quark_.host = nullptr;
    for (QuarkStore& layer : quark_.layers) layer.blocks = nullptr;
}

bool Session::quark_warm(int64_t sealed, std::string& err) {
    if (!quark_.host || quark_.layers.front().hot_blocks == 0) return true;
    // Each physical block holds every global layer. The last hot blocks occupy at most two contiguous spans.
    const QuarkStore& q = quark_.layers.front();
    const int64_t count = quark_blocks(sealed);
    const int64_t first = std::max<int64_t>(0, count - q.hot_blocks), slot = first % q.hot_blocks;
    const int64_t initial = std::min(count - first, q.hot_blocks - slot);
    const int64_t wrapped = count - first - initial;
    if ((initial && cudaMemcpy(q.hot + slot * q.stride, quark_.host + first * q.stride,
                               initial * q.stride, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (wrapped && cudaMemcpy(q.hot, quark_.host + (first + initial) * q.stride,
                               wrapped * q.stride, cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "restoring the QuarkKV hot cache failed";
        return false;
    }
    return true;
}

bool Session::quark_advance(int64_t pos, int rows, cudaStream_t st, std::string& err) {
    const int64_t target = quark_seal_end(pos);
    const int64_t dense_cap = std::min<int64_t>(std::max<int64_t>(m_.context(), kQuarkSink + kQuarkBlock), kQuarkDenseCells);
    if (pos == 0) quark_.dense_from = kQuarkSink;
    if (target < quark_.dense_from) {
        err = "the QuarkKV FP16 tail cannot be rewound that far";
        return false;
    }
    const int64_t done = std::min(quark_.done, target);
    if (target < quark_.done && target > kQuarkSink) {
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            err = "synchronizing a QuarkKV rewind failed";
            return false;
        }
        if (!quark_warm(target, err)) return false;
    }
    try {
        for (int l = 0, i = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            const QuarkStore& store = quark_.layers[(size_t) i++];
            if (done >= target) continue;
            KvSim s;
            s.n = 1;
            s.n_kv = g_.n_kv;
            s.c[0] = caches_[(size_t) l];
            for (int64_t first = done; first < target;) {
                const int n = (int) std::min<int64_t>(kPassBlocks, (target - first) / kBlock);
                const int nb = s.n_kv * n;
                kv_sim_gather(s, first, n, qs_.xk, qs_.xv, st);
                bk::seal128_encode_blocks(qs_.xk, nb, kKeyBits, qs_.cb, qs_.signs, qs_.ck, st, nullptr, 1, true);
                bk::seal128_encode_blocks(qs_.xv, nb, kValueBits, qs_.cb, qs_.signs, qs_.cv, st, nullptr, 1, true);
                quark_store(store, (first - kQuarkSink) / kBlock, n, s.n_kv, qs_.ck, qs_.cv, st);
                first += n * kBlock;
            }
        }
        if (target != quark_.done) quark_set_sealed(quark_.sealed, (int32_t) target, st);
        quark_.done = target;
        quark_.dense_from = std::max(quark_.dense_from, pos + rows - (dense_cap - kQuarkSink));
    } catch (const std::exception& e) {
        err = std::string("QuarkKV: ") + e.what();
        return false;
    }
    return true;
}

bool Session::quark_sim_init(std::string& err) {
    if (m_.kv_type() == KvType::Quark) return true;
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

bool Session::prepare_quark(int64_t pos, int rows, cudaStream_t st, std::string& err) {
    if (m_.kv_type() == KvType::Quark) return quark_advance(pos, rows, st, err);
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
    if (m_.kv_type() == KvType::Quark) return "glimmer_quark_v1 k3v2 d128 sink 128 lag 208 unbiased_k unbiased_v";
    return qs_.on ? "glimmer_quark_sim k3v2 d128 sink 128 lag 208 unbiased_k unbiased_v" : std::string();
}

}  // namespace basalt::models::museglimmer
