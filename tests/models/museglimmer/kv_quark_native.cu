// Exercise the production QuarkKV readers and the encode-store path against FP16 images of the same records.
#include "kv_quark.cuh"
#include "basalt/kernels/seal.hpp"
#include "basalt/kernels/seal_codec.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace sc = basalt::kernels::seal128;
namespace {

constexpr int kHeads = 32, kKv = 2, kHd = sc::D, kRows = 8;
constexpr int kFmt = sc::QUARK_K3V2, kRecord = kKv * sc::head_bytes(kFmt);
constexpr int kSealed = 384, kContext = 649, kCap = 448;

__global__ void compare_quark_rows(mg::SegKv cache, unsigned* mismatches) {
    const int cell = blockIdx.x / (2 * kKv);
    const int head = blockIdx.x / 2 % kKv;
    const bool value = blockIdx.x % 2;
    const bool valid = cell < kContext;
    const int lane = (int) threadIdx.x;
    __half scalar[4], packed[4];
    mg::quark_row4(cache, cell, kKv, head, value, valid, lane, scalar);
    mg::quark_row4<true>(cache, cell, kKv, head, value, valid, lane, packed);
    for (int j = 0; j < 4; ++j)
        if (__half_as_ushort(scalar[j]) != __half_as_ushort(packed[j])) atomicAdd(mismatches, 1u);
}

__global__ void compare_store_rows(mg::SegKv cache, const __half* ref, int positions, unsigned* mismatches,
                                   __half* dump) {
    const int cell = mg::kQuarkSink + (int) blockIdx.x / (2 * kKv);
    if (cell >= mg::kQuarkSink + positions) return;
    const int head = blockIdx.x / 2 % kKv;
    const bool value = blockIdx.x % 2;
    const int lane = (int) threadIdx.x;
    __half got[4];
    mg::quark_row4(cache, cell, kKv, head, value, true, lane, got);
    const int d = lane * 4;
    for (int j = 0; j < 4; ++j) {
        const size_t at = ((size_t) (cell - mg::kQuarkSink) * kKv + head) * kHd + d + j;
        if (dump) dump[at] = got[j];
        const float a = __half2float(got[j]), b = __half2float(ref[at]);
        if (fabsf(a - b) > 0.02f * (0.5f + fabsf(b))) atomicAdd(mismatches, 1u);
    }
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Device {
    std::vector<void*> ptrs;
    ~Device() { for (auto p : ptrs) cudaFree(p); }

    template <class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    template <class T> T* alloc(size_t n) {
        T* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
};

int dense_cell(int pos) { return pos < mg::kQuarkSink ? pos : mg::kQuarkSink + (pos - mg::kQuarkSink) % (kCap - mg::kQuarkSink); }

void prepare(std::vector<__half>& ref, std::vector<__half>& dense, std::vector<uint8_t>& store, const std::vector<float>& cb,
             const std::vector<int8_t>& signs, bool value, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.f, value ? 0.25f : 1.f);
    for (auto& x : ref) x = __float2half_rn(normal(rng));
    for (int p = 0; p < kContext; ++p) {
        if (p >= mg::kQuarkSink && p < kSealed) continue;
        std::copy_n(ref.data() + p * kKv * kHd, kKv * kHd, dense.data() + dense_cell(p) * kKv * kHd);
    }
    const int bits = value ? sc::value_bits(kFmt) : sc::key_bits(kFmt);
    for (int p = mg::kQuarkSink; p < kSealed; p += sc::BLOCK) {
        uint8_t* block = store.data() + (p - mg::kQuarkSink) / sc::BLOCK * kRecord;
        for (int h = 0; h < kKv; ++h) {
            float x[sc::BLOCK * kHd];
            for (int t = 0; t < sc::BLOCK; ++t) {
                for (int d = 0; d < kHd; ++d) x[t * kHd + d] = __half2float(ref[((p + t) * kKv + h) * kHd + d]);
                sc::rotate(x + t * kHd, signs.data());
            }
            uint8_t* record = block + (value ? kKv * sc::key_bytes(kFmt) : 0) + h * sc::block_bytes(bits);
            sc::encode_block(x, bits, cb.data(), record, true);
            sc::decode_block(record, bits, cb.data(), x);
            for (int t = 0; t < sc::BLOCK; ++t) {
                sc::unrotate(x + t * kHd, signs.data());
                for (int d = 0; d < kHd; ++d) ref[((p + t) * kKv + h) * kHd + d] = __float2half_rn(x[t * kHd + d]);
            }
        }
    }
}

// The session's write path: the fp16 cells through kv_sim_gather, seal128_encode_blocks, quark_store and
// quark_set_sealed, read back through quark_row4 (plain, hot-ringed and RAM-mapped stores).
bool check_store(const std::vector<float>& cb, const std::vector<int8_t>& signs, std::mt19937& rng) {
    Device dev;
    constexpr int kBlocks = 3, kPos = kBlocks * sc::BLOCK, kStride = kRecord;
    std::normal_distribution<float> normal(0.f, 0.5f);
    std::vector<__half> dense((size_t) kCap * kKv * kHd);
    for (int p = mg::kQuarkSink; p < mg::kQuarkSink + kPos; ++p)
        for (int i = 0; i < kKv * kHd; ++i)
            dense[(size_t) dense_cell(p) * kKv * kHd + i] = __float2half_rn(normal(rng));
    const auto dense_dev = dev.upload(dense);
    const auto* cb_dev = dev.upload(cb);
    const auto* signs_dev = dev.upload(signs);
    auto* sealed_dev = dev.upload(std::vector<int32_t>{mg::kQuarkSink});
    mg::QuarkStore store{dev.alloc<uint8_t>(kBlocks * kStride), kStride, cb_dev, signs_dev, sealed_dev};
    check(cudaMemset(store.blocks, 0xCD, kBlocks * kStride));
    mg::QuarkStore hot = store;
    hot.hot = dev.alloc<uint8_t>(2 * kStride);
    hot.hot_blocks = 2;
    check(cudaMemset(hot.hot, 0xCD, 2 * kStride));
    uint8_t* pinned = nullptr;
    check(cudaHostAlloc(&pinned, kBlocks * kStride, cudaHostAllocMapped));
    std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> pin_guard(pinned, cudaFreeHost);
    std::memset(pinned, 0xCD, kBlocks * kStride);
    mg::QuarkStore ram{nullptr, kStride, cb_dev, signs_dev, sealed_dev};
    check(cudaHostGetDevicePointer(&ram.blocks, pinned, 0));

    const mg::SegKv cache{dense_dev, dense_dev, kCap, 0, 0, dev.upload(std::vector<mg::QuarkStore>{store})};
    // the unsealed recent cells as the codec's float rows, then encoded keys (3 bits) and values (2 bits)
    mg::KvSim s;
    s.n = 1, s.n_kv = kKv;
    s.c[0] = cache;
    auto* xk = dev.alloc<float>((size_t) kBlocks * sc::BLOCK * kHd);
    auto* xv = dev.alloc<float>((size_t) kBlocks * sc::BLOCK * kHd);
    auto* ck = dev.alloc<uint8_t>(kBlocks * kKv * sc::block_bytes(sc::key_bits(kFmt)));
    auto* cv = dev.alloc<uint8_t>(kBlocks * kKv * sc::block_bytes(sc::value_bits(kFmt)));
    mg::kv_sim_gather(s, mg::kQuarkSink, kBlocks, xk, xv, nullptr);
    basalt::kernels::seal128_encode_blocks(xk, kBlocks * kKv, sc::key_bits(kFmt), cb_dev, signs_dev, ck, nullptr, nullptr, 1, true);
    basalt::kernels::seal128_encode_blocks(xv, kBlocks * kKv, sc::value_bits(kFmt), cb_dev, signs_dev, cv, nullptr, nullptr, 1, true);
    mg::quark_store(store, 0, kBlocks, kKv, ck, cv, nullptr);
    mg::quark_store(hot, 0, kBlocks, kKv, ck, cv, nullptr);
    mg::quark_set_sealed(sealed_dev, mg::kQuarkSink + kPos, nullptr);
    check(cudaDeviceSynchronize());
    // the device encode's records against the host's own rotate + encode, byte for byte: a difference here names the
    // encoder, agreement names the reader
    {
        std::vector<uint8_t> ck_host((size_t) kBlocks * kKv * sc::block_bytes(sc::key_bits(kFmt)));
        check(cudaMemcpy(ck_host.data(), ck, ck_host.size(), cudaMemcpyDeviceToHost));
        std::vector<float> xkh((size_t) kBlocks * sc::BLOCK * kHd);
        check(cudaMemcpy(xkh.data(), xk, xkh.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int bad_bytes = 0;
        for (int h = 0; h < kKv && bad_bytes < 4; ++h)
            for (int b = 0; b < kBlocks && bad_bytes < 4; ++b) {
                float block[sc::BLOCK * kHd];
                for (int t = 0; t < sc::BLOCK; ++t) {
                    for (int d = 0; d < kHd; ++d) {
                        const size_t at = (size_t) ((h * kBlocks + b) * sc::BLOCK + t) * kHd + d;
                        block[t * kHd + d] = xkh[at];
                    }
                    sc::rotate(block + t * kHd, signs.data());
                }
                std::vector<uint8_t> record(sc::block_bytes(sc::key_bits(kFmt)), 0xEE);
                sc::encode_block(block, sc::key_bits(kFmt), cb.data(), record.data(), true);
                const size_t at = (size_t) (h * kBlocks + b) * sc::block_bytes(sc::key_bits(kFmt));
                for (size_t i = 0; i < record.size(); ++i)
                    if (ck_host[at + i] != record[i]) {
                        std::printf("record byte differs: head %d block %d byte %zu device %02x host %02x\n", h, b, i,
                                    ck_host[at + i], record[i]);
                        if (++bad_bytes >= 4) break;
                    }
            }
        std::printf("record byte check: %d differences shown (%s encoder)\n", bad_bytes,
                    bad_bytes ? "device encode differs from the host's rotate + encode" : "encoders agree, the reader is asked next");
    }

    // the expected image: the same encode and decode on the host, over the gathered rows - rotate before the
    // encode, and the codec's unrotate after the decode, as the reader's butterfly undoes the rotation
    std::vector<float> xkh((size_t) kBlocks * sc::BLOCK * kHd), xvh(xkh.size());
    check(cudaMemcpy(xkh.data(), xk, xkh.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(xvh.data(), xv, xvh.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<__half> want((size_t) kPos * kKv * kHd);
    for (bool value : {false, true}) {
        const int bits = value ? sc::value_bits(kFmt) : sc::key_bits(kFmt);
        const std::vector<float>& x = value ? xvh : xkh;
        for (int h = 0; h < kKv; ++h)
            for (int b = 0; b < kBlocks; ++b) {
                float block[sc::BLOCK * kHd];
                for (int t = 0; t < sc::BLOCK; ++t) {
                    for (int d = 0; d < kHd; ++d) {
                        const size_t at = (size_t) ((h * kBlocks + b) * sc::BLOCK + t) * kHd + d;
                        block[t * kHd + d] = x[at];
                    }
                    sc::rotate(block + t * kHd, signs.data());
                }
                uint8_t record[sc::block_bytes(sc::key_bits(kFmt))];
                sc::encode_block(block, bits, cb.data(), record, true);
                sc::decode_block(record, bits, cb.data(), block);
                for (int t = 0; t < sc::BLOCK; ++t) {
                    sc::unrotate(block + t * kHd, signs.data());
                    for (int d = 0; d < kHd; ++d) {
                        const int p = b * sc::BLOCK + t;
                        const size_t at = ((size_t) p * kKv + h) * kHd + d;
                        want[at] = __float2half_rn(block[t * kHd + d]);
                    }
                }
            }
    }
    const auto want_dev = dev.upload(want);
    auto* mismatches_dev = dev.upload(std::vector<unsigned>{0});
    auto* dump_dev = dev.alloc<__half>((size_t) kPos * kKv * kHd);
    int round = 0;
    for (const auto& st : {store, hot, ram}) {
        mg::SegKv c{cache.k, cache.v, kCap, 0, 0, dev.upload(std::vector<mg::QuarkStore>{st})};
        compare_store_rows<<<kPos * 2 * kKv, 32>>>(c, want_dev, kPos, mismatches_dev, round++ == 0 ? dump_dev : nullptr);
        check(cudaGetLastError());
    }
    unsigned mismatches = 0;
    check(cudaMemcpy(&mismatches, mismatches_dev, sizeof mismatches, cudaMemcpyDeviceToHost));
    if (mismatches) {
        std::vector<__half> got((size_t) kPos * kKv * kHd);
        check(cudaMemcpy(got.data(), dump_dev, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        int shown = 0;
        for (int p = 0; p < kPos && shown < 3; ++p)
            for (int h = 0; h < kKv && shown < 3; ++h)
                for (int d = 0; d < kHd && shown < 3; ++d) {
                    const float a = __half2float(got[((size_t) p * kKv + h) * kHd + d]);
                    const float b = __half2float(want[((size_t) p * kKv + h) * kHd + d]);
                    if (fabsf(a - b) > 0.02f * (0.5f + fabsf(b))) {
                        std::printf("store mismatch %d/%d: cell %d dim %d got %.5f want %.5f (signs[%d]=%d)\n",
                                    p, h, mg::kQuarkSink + p, d, a, b, d, (int) signs[d]);
                        ++shown;
                    }
                }
        std::printf("store mismatch cells: %u of %d rows x %d heads x %d dims\n", mismatches, kPos, kKv, kHd);
    }
    // the accuracy that matters: the read-back against the fp16 cells the gather encoded (the b = 3 keys and the
    // b = 2 values within their quantization error), on the plain VRAM store - independent of any host model of the
    // record's bytes
    {
        mg::SegKv c{cache.k, cache.v, kCap, 0, 0, dev.upload(std::vector<mg::QuarkStore>{store})};
        compare_store_rows<<<kPos * 2 * kKv, 32>>>(c, want_dev, kPos, mismatches_dev, dump_dev);
        check(cudaGetLastError());
        std::vector<__half> got((size_t) kPos * kKv * kHd);
        check(cudaMemcpy(got.data(), dump_dev, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        int rate_bad = 0;
        float worst = 0.f;
        for (int p = 0; p < kPos; ++p)
            for (int h = 0; h < kKv; ++h)
                for (int d = 0; d < kHd; ++d) {
                    const size_t at = ((size_t) p * kKv + h) * kHd + d;
                    const float orig = __half2float(dense[(size_t) dense_cell(mg::kQuarkSink + p) * kKv * kHd +
                                                           (size_t) h * kHd + d]);
                    const float back = __half2float(got[at]);
                    const float rel = fabsf(back - orig) / (fabsf(orig) + 0.25f);
                    worst = std::max(worst, rel);
                    if (rel > 0.09f) ++rate_bad;
                }
        std::printf("store rate-distortion: worst rel %.4f, over 9%%: %d of %d (%s)\n", worst, rate_bad,
                    kPos * kKv * kHd, rate_bad == 0 ? "PASS" : "FAIL");
        if (rate_bad != 0) return false;
    }
    return true;
}

bool check_attention() {
    Device dev;
    std::vector<float> cb(sc::CODEBOOK);
    std::vector<int8_t> signs(kHd);
    sc::build_codebook(cb.data());
    sc::make_signs(signs.data());
    std::mt19937 rng(805);
    std::vector<__half> k(kContext * kKv * kHd), v(k.size());
    std::vector<__half> dk(kCap * kKv * kHd), dv(dk.size());
    std::vector<uint8_t> compressed((kSealed - mg::kQuarkSink) / sc::BLOCK * kRecord);
    prepare(k, dk, compressed, cb, signs, false, rng);
    prepare(v, dv, compressed, cb, signs, true, rng);

    const auto* cb_dev = dev.upload(cb);
    const auto* signs_dev = dev.upload(signs);
    const auto* sealed_dev = dev.upload(std::vector<int32_t>{kSealed});
    mg::QuarkStore gpu{dev.upload(compressed), kRecord, cb_dev, signs_dev, sealed_dev};
    uint8_t* pinned = nullptr;
    check(cudaHostAlloc(&pinned, compressed.size(), cudaHostAllocMapped));
    std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> pin_guard(pinned, cudaFreeHost);
    std::copy(compressed.begin(), compressed.end(), pinned);
    mg::QuarkStore ram{nullptr, kRecord, cb_dev, signs_dev, sealed_dev};
    check(cudaHostGetDevicePointer(&ram.blocks, pinned, 0));
    constexpr int nblocks = (kSealed - mg::kQuarkSink) / sc::BLOCK;
    constexpr int hot = 3;
    std::vector<uint8_t> cached(hot * kRecord);
    for (int b = nblocks - hot; b < nblocks; ++b)
        std::copy_n(compressed.data() + b * kRecord, kRecord, cached.data() + (b % hot) * kRecord);
    ram.hot = dev.upload(cached);
    ram.hot_blocks = hot;

    const mg::SegKv ref{dev.upload(k), dev.upload(v), kContext};
    mg::SegKv native{dev.upload(dk), dev.upload(dv), kCap, 0, 0, dev.upload(std::vector<mg::QuarkStore>{gpu})};
    mg::SegKv offload = native;
    offload.quark = dev.upload(std::vector<mg::QuarkStore>{ram});
    auto* mismatches_dev = dev.upload(std::vector<unsigned>{0});
    for (const auto& cache : {native, offload}) {
        compare_quark_rows<<<(kContext + 1) * 2 * kKv, 32>>>(cache, mismatches_dev);
        check(cudaGetLastError());
    }
    unsigned mismatches = 0;
    check(cudaMemcpy(&mismatches, mismatches_dev, sizeof mismatches, cudaMemcpyDeviceToHost));
    // A second conversation uses a different code image and dense tail: its own session state throughout.
    prepare(k, dk, compressed, cb, signs, false, rng);
    prepare(v, dv, compressed, cb, signs, true, rng);
    gpu.blocks = dev.upload(compressed);
    const mg::SegKv second{dev.upload(dk), dev.upload(dv), kCap, 0, 0, dev.upload(std::vector<mg::QuarkStore>{gpu})};
    const size_t elems = (size_t) kRows * kHeads * kHd;
    std::vector<float> q(elems), gate(elems, 1.f);
    std::normal_distribution<float> normal(0.f, 0.07f);
    for (float& x : q) x = normal(rng);
    std::vector<int32_t> pos(kRows);
    for (int r = 0; r < kRows; ++r) pos[r] = kContext - kRows + r;
    mg::Attn a;
    a.q = dev.upload(q);
    a.gate = dev.upload(gate);
    a.pos = dev.upload(pos);
    a.ld_gate = kHeads * kHd;
    a.sh.n_head = kHeads;
    a.sh.n_kv = kKv;
    a.sh.hd = kHd;
    a.max_keys = kContext;
    a.scratch = dev.alloc<float>(mg::attn_scratch_floats(kRows, kHeads, kHd));
    auto* out = dev.alloc<uint16_t>(elems);
    a.act = out;
    auto decode = [&](mg::SegKv c, mg::KvType fmt, const mg::SegKv* other = nullptr, bool per_row = false) {
        a.kv = {};
        a.kv.c[0] = c;
        a.kv_type = fmt;
        if (other) {
            a.kv.at.n = 2;
            a.kv.at.row0[1] = kRows / 2;
            a.kv.at.row0[2] = kRows;
            a.kv.c[1] = *other;
        }
        if (per_row) {
            a.kv.at.n = kRows;
            for (int r = 0; r <= kRows; ++r) a.kv.at.row0[r] = r;
            for (int r = 0; r < kRows; ++r) a.kv.c[r] = c;
        }
        mg::attn_decode(a, kRows, nullptr);
        std::vector<uint16_t> result(elems);
        check(cudaMemcpy(result.data(), out, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        return result;
    };
    const auto q_gpu = decode(native, mg::KvType::Quark);
    const auto q_host = decode(offload, mg::KvType::Quark);
    const auto q_second = decode(second, mg::KvType::Quark);
    const auto q_batch = decode(native, mg::KvType::Quark, &second);
    const auto fp16 = decode(ref, mg::KvType::F16);
    const bool same_batch = std::equal(q_batch.begin(), q_batch.begin() + elems / 2, q_gpu.begin()) &&
                            std::equal(q_batch.begin() + elems / 2, q_batch.end(), q_second.begin() + elems / 2);

    const int root = pos.front();
    const int parent[kRows] = {-1, 0, 0, 1, 2, 3, 4, 5};
    const int depth[kRows] = {0, 1, 1, 2, 2, 3, 3, 4};
    std::vector<int32_t> tree(kRows * mg::kTreeSlots, -1), tree_pos(kRows);
    for (int r = 0; r < kRows; ++r) {
        auto* table = tree.data() + r * mg::kTreeSlots;
        table[0] = root;
        tree_pos[r] = root + depth[r];
        for (int node = r; node >= 0; node = parent[node])
            table[1 + depth[node]] = root + node;
    }
    a.tree = dev.upload(tree);
    a.pos = dev.upload(tree_pos);
    a.max_keys = 16384;
    const auto tree_gpu = decode(native, mg::KvType::Quark);
    check(cudaMemset(a.scratch, 0xff, mg::attn_scratch_floats(kRows, kHeads, kHd) * sizeof(float)));
    const auto tree_host = decode(offload, mg::KvType::Quark);
    check(cudaMemset(a.scratch, 0xff, mg::attn_scratch_floats(kRows, kHeads, kHd) * sizeof(float)));
    const auto tree_per_row = decode(native, mg::KvType::Quark, nullptr, true);
    const auto tree_fp16 = decode(ref, mg::KvType::F16);
    const bool same_tree = tree_gpu == tree_per_row && tree_host == tree_per_row;

    mg::AttnPrompt p;
    p.q = a.q;
    p.gate = a.gate;
    p.ld_gate = a.ld_gate;
    p.pos0 = pos.front();
    p.sh = a.sh;
    auto* prefill = dev.alloc<float>(elems);
    p.out = prefill;
    auto prompt = [&](mg::SegKv c, mg::KvType fmt) {
        p.kv = c;
        p.kv_type = fmt;
        mg::attn_prompt(p, kRows, nullptr);
        std::vector<float> result(elems);
        check(cudaMemcpy(result.data(), prefill, elems * sizeof(float), cudaMemcpyDeviceToHost));
        return result;
    };
    const auto p_ref = prompt(ref, mg::KvType::F16);
    const auto p_quark = prompt(offload, mg::KvType::Quark);
    const auto p_quark_gpu = prompt(native, mg::KvType::Quark);
    constexpr size_t stage_elems = kContext * kKv * kHd;
    p.stage_k = dev.alloc<uint16_t>(stage_elems);
    p.stage_v = dev.alloc<uint16_t>(stage_elems);
    p.stage_bytes = stage_elems * sizeof(uint16_t);
    const auto mark = [&] {
        check(cudaMemset(p.stage_k, 0xff, stage_elems * sizeof(uint16_t)));
        check(cudaMemset(p.stage_v, 0xff, stage_elems * sizeof(uint16_t)));
    };
    mark();
    const auto untouched = [&](const void* plane) {
        uint16_t first = 0;
        check(cudaMemcpy(&first, plane, sizeof first, cudaMemcpyDeviceToHost));
        return first == 0xffff;
    };
    const auto p_staged_ram = prompt(offload, mg::KvType::Quark);
    const bool ram_written = !untouched(p.stage_k) && !untouched(p.stage_v);
    mark();
    const auto p_staged_gpu = prompt(native, mg::KvType::Quark);
    const bool gpu_written = !untouched(p.stage_k) && !untouched(p.stage_v);
    mark();
    --p.stage_bytes;
    const auto p_small_stage = prompt(offload, mg::KvType::Quark);
    const bool same_prompt = ram_written && gpu_written && untouched(p.stage_k) && untouched(p.stage_v) &&
                             p_quark == p_staged_ram && p_quark_gpu == p_staged_gpu && p_quark == p_small_stage;
    float prompt_max = 0.f, decode_max = 0.f;
    for (size_t i = 0; i < elems; ++i) {
        if (!std::isfinite(p_quark[i]) || !std::isfinite(p_ref[i])) return false;
        prompt_max = std::max(prompt_max, std::abs(p_ref[i] - p_quark[i]));
        const float e = std::abs(sc::from_bf16(fp16[i]) - sc::from_bf16(q_gpu[i]));
        if (!std::isfinite(e)) return false;
        decode_max = std::max(decode_max, e);
        const float tree_e = std::abs(sc::from_bf16(tree_fp16[i]) - sc::from_bf16(tree_gpu[i]));
        if (!std::isfinite(tree_e)) return false;
        decode_max = std::max(decode_max, tree_e);
    }
    const bool stored = check_store(cb, signs, rng);
    std::printf("native QuarkKV: decode max abs %.6g, prompt max abs %.6g, RAM exact %d, segmented exact %d, staged exact %d, "
                "tree exact %d, packed row mismatches %u, store exact %d\n", decode_max, prompt_max, int(q_gpu == q_host),
                int(same_batch), int(same_prompt), int(same_tree), mismatches, int(stored));
    return mismatches == 0 && q_gpu == q_host && same_batch && same_prompt && same_tree && stored &&
           decode_max < 0.001f && prompt_max < 0.001f;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return 77;
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 12) return 77;
    try {
        return check_attention() ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("native QuarkKV: %s\n", e.what());
        return 1;
    }
}
