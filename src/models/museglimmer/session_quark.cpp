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
constexpr int kPassBlocks = 32;  // seal blocks a layer and head in one pass (the workspace)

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
    auto& pool = pooled_[0];
    const size_t dense_bytes = (size_t) g_.n_kv * sc::D * sizeof(uint16_t);
    std::vector<void*> dense;
    const int64_t cap = std::min<int64_t>(std::max<int64_t>(m_.context(), kQuarkSink + kQuarkBlock), kQuarkDenseCells);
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
    const size_t pass = (size_t) kPassBlocks * g_.n_kv;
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
    const int64_t target = quark_seal_end(pos);
    const int64_t dense_cap = std::min<int64_t>(std::max<int64_t>(m_.context(), kQuarkSink + kQuarkBlock), kQuarkDenseCells);
    if (pos == 0) quark_.dense_from = kQuarkSink;
    if (target < quark_.dense_from) {
        err = "the QuarkKV FP16 tail cannot be rewound that far";
        return false;
    }
    const int64_t done = std::min(quark_.done, target);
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
                const int n = (int) std::min<int64_t>(kPassBlocks, (target - first) / kQuarkBlock);
                const int nb = s.n_kv * n;
                kv_sim_gather(s, first, n, quark_.xk, quark_.xv, st);
                bk::seal128_encode_blocks(quark_.xk, nb, kKeyBits, quark_.cb, quark_.signs, quark_.ck, st, nullptr, 1, true);
                bk::seal128_encode_blocks(quark_.xv, nb, kValueBits, quark_.cb, quark_.signs, quark_.cv, st, nullptr, 1, true);
                quark_store(store, (first - kQuarkSink) / kQuarkBlock, n, s.n_kv, quark_.ck, quark_.cv, st);
                first += n * kQuarkBlock;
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

bool Session::prepare_quark(int64_t pos, int rows, cudaStream_t st, std::string& err) {
    if (m_.kv_type() != KvType::Quark) return true;
    return quark_advance(pos, rows, st, err);
}

}  // namespace basalt::models::museglimmer
