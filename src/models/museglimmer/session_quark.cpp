// src/models/museglimmer/session_quark.cpp - this session's QuarkKV store: its blocks, sealed cursor and workspace are
// its own, and every call seals the blocks that have fallen a lag behind its head before its rows are written or read.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/seal.hpp"
#include "basalt/kernels/seal_codec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

namespace sc = basalt::kernels::seal128;

constexpr int kKeyBits = sc::key_bits(sc::QUARK_K3V2), kValueBits = sc::value_bits(sc::QUARK_K3V2);
constexpr int kPassBlocks = 32;  // seal blocks every global layer and head hold in one pass (the workspace)

}  // namespace

bool Session::quark_init(std::string& err) {
    if (m_.kv_type() != KvType::Quark) return true;
    if (m_.cut().split()) {
        err = "QuarkKV runs on one GPU";
        return false;
    }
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
    if (globals > kTreeLayers) {   // the layers' caches go through one gather
        err = "QuarkKV requires at most " + std::to_string(kTreeLayers) + " global attention layers";
        return false;
    }
    auto& pool = pooled_[0];
    const size_t dense_bytes = (size_t) g_.n_kv * sc::D * sizeof(uint16_t);
    std::vector<void*> dense;
    const int64_t cap = quark_dense_cap(m_.context());
    const int64_t stride = pool.add_cells(std::vector<uint64_t>((size_t) globals * 2, dense_bytes), cap, dense, err);
    if (!stride) return false;
    // The sealed blocks of every global layer in VRAM: one record per head, a block at a stride.
    const int64_t block_bytes = (int64_t) globals * g_.n_kv * kQuarkHeadBytes;
    const int64_t count = quark_blocks(m_.context());
    uint8_t* blocks = nullptr;
    if (count) {
        blocks = static_cast<uint8_t*>(pool.add(block_bytes / kQuarkBlock, count * kQuarkBlock, err));
        if (!blocks) return false;
    }

    bool ok = true;
    const size_t pass = (size_t) kPassBlocks * g_.n_kv * (size_t) globals;
    quark_.xk = (float*) alloc(pass * kQuarkBlock * sc::D * sizeof(float), ok);
    quark_.xv = (float*) alloc(pass * kQuarkBlock * sc::D * sizeof(float), ok);
    quark_.ck = (uint8_t*) alloc(pass * sc::block_bytes(kKeyBits), ok);
    quark_.cv = (uint8_t*) alloc(pass * sc::block_bytes(kValueBits), ok);
    quark_.cb = (float*) alloc(sc::CODEBOOK * sizeof(float), ok);
    quark_.signs = (int8_t*) alloc(sc::D, ok);
    quark_.sealed = (int32_t*) alloc(sizeof(int32_t), ok);
    quark_.device = (QuarkStore*) alloc((size_t) globals * sizeof(QuarkStore), ok);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for QuarkKV";
        return false;
    }
    quark_.layers.resize((size_t) globals);
    for (int l = 0, i = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int64_t offset = (int64_t) i * g_.n_kv * kQuarkHeadBytes;
        quark_.layers[(size_t) i] = {blocks ? blocks + offset : nullptr, block_bytes, quark_.cb, quark_.signs,
                                    quark_.sealed, nullptr, 0};
        caches_[(size_t) l] = {dense[2 * i], dense[2 * i + 1], cap, stride, stride, quark_.device + i};
        ++i;
    }
    // Resident fp16 shadow planes for the prompt path, one pair per global layer, at the cap the
    // engine-wide budget gives this session count (the cap admission counted); a plane that does not
    // fit stays null and its chunks keep the borrowed staging plane.
    const int64_t shadow_cap = quark_shadow_cap(m_.context(), globals, g_.n_kv, g_.hd, m_.sessions());
    if (shadow_cap > 0) {
        quark_.shadow.resize((size_t) globals);
        const size_t plane_bytes = (size_t) shadow_cap * (size_t) g_.n_kv * (size_t) g_.hd * sizeof(uint16_t);
        for (auto& plane : quark_.shadow) {
            bool ok_k = true, ok_v = true;
            void* k = alloc(plane_bytes, ok_k);
            void* v = alloc(plane_bytes, ok_v);
            if (k && v) plane = {k, v, shadow_cap, 0, 0};
        }
    }
    float cb[sc::CODEBOOK];
    int8_t signs[sc::D];
    sc::build_codebook(cb);
    sc::make_signs(signs);
    const int32_t start = kQuarkSink;
    if (cudaMemcpy(quark_.cb, cb, sizeof cb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(quark_.signs, signs, sizeof signs, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(quark_.sealed, &start, sizeof start, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(quark_.device, quark_.layers.data(), quark_.layers.size() * sizeof(QuarkStore), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "initializing the QuarkKV workspace failed";
        return false;
    }
    m_.set_least(pool.least_backing());
    return true;
}

bool Session::quark_advance(int64_t pos, int rows, cudaStream_t st, std::string& err) {
    const int64_t dense_cap = quark_dense_cap(m_.context());
    if (pos == 0) quark_.dense_from = kQuarkSink;
    // A rewind past the dense ring does not fail: quark_effective_target keeps the evicted prefix sealed
    // (attention reads it from the sealed blocks) and sealing catches up as the rewrite passes the floor.
    // Refusing here used to exit the engine on a cancelled prompt resumed from an old checkpoint.
    const int64_t target = quark_effective_target(pos, quark_.done, quark_.dense_from);
    // A rewind seals less than the plane holds: the prefix past the new sealed extent is stale.
    for (auto& plane : quark_.shadow)
        if (plane.decoded_to > target || plane.valid_end > target) plane.decoded_to = plane.valid_end = 0;
    const int64_t done = std::min(quark_.done, target);
    try {
        // every global layer in one pass over the shared workspace: the gather, each encode and the store go once
        // for all of them, the layers' records in the gather's order
        KvSim s;
        s.n_kv = g_.n_kv;
        for (int l = 0; l < g_.n_layers; ++l)
            if (!g_.swa[(size_t) l]) s.c[s.n++] = caches_[(size_t) l];
        for (int64_t first = done; first < target;) {
            const int n = (int) std::min<int64_t>(kPassBlocks, (target - first) / kQuarkBlock);
            const int nb = s.n * s.n_kv * n;
            kv_sim_gather(s, first, n, quark_.xk, quark_.xv, st);
            bk::seal128_encode_blocks(quark_.xk, nb, kKeyBits, quark_.cb, quark_.signs, quark_.ck, st, nullptr, 1, true);
            bk::seal128_encode_blocks(quark_.xv, nb, kValueBits, quark_.cb, quark_.signs, quark_.cv, st, nullptr, 1, true);
            quark_store(quark_.device, s.n, (first - kQuarkSink) / kQuarkBlock, n, s.n_kv, quark_.ck, quark_.cv, st);
            first += n * kQuarkBlock;
        }
        if (target != quark_.done) quark_set_sealed(quark_.sealed, (int32_t) target, st);
        quark_.done = target;
        quark_.dense_from = quark_dense_from_after(pos, rows, quark_.dense_from, dense_cap);
    } catch (const std::exception& e) {
        err = std::string("QuarkKV: ") + e.what();
        return false;
    }
    return true;
}

bool Session::prepare_quark(int64_t pos, int rows, cudaStream_t st, std::string& err) {
    if (m_.kv_type() != KvType::Quark) return true;
    return quark_advance(pos, rows, st, err);
}

void Session::quark_shadow_reset() {
    for (auto& plane : quark_.shadow) plane.decoded_to = plane.valid_end = 0;
}

void Session::quark_shadow_invalidate_before(int64_t pos) {
    for (auto& plane : quark_.shadow)
        if (plane.decoded_to > pos || plane.valid_end > pos) plane.decoded_to = plane.valid_end = 0;
}

std::vector<PromptPath::QuarkShadowView> Session::quark_shadow_views() {
    std::vector<PromptPath::QuarkShadowView> views((size_t) g_.n_layers);
    for (int l = 0, i = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if ((size_t) i < quark_.shadow.size()) {
            const auto& plane = quark_.shadow[(size_t) i];
            if (plane.k && plane.v) {
                views[(size_t) l] = {plane.k, plane.v, plane.cap_cells, &quark_.shadow[(size_t) i].decoded_to,
                                     &quark_.shadow[(size_t) i].valid_end};
            }
        }
        ++i;
    }
    return views;
}

}  // namespace basalt::models::museglimmer
