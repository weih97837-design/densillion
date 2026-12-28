// src/models/museglimmer/kernels/kv_sim.cu - the global layers' fp16 cells into the seal codec's float rows and back
// (basalt/models/museglimmer/kernels.hpp, KvSim), and the QuarkKV block store: fresh records into place, then sealed.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/kernels/seal_codec.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr int kSealRows = 16;   // cells of a seal block

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// A block per row block: its 16 cells' kHeadDim values of one head, keys and values. `back`: the rows into the cells.
template <bool BACK>
__global__ void __launch_bounds__(256) kv_sim_kernel(KvSim s, int64_t first, int blocks, float* xk, float* xv) {
    const int i = (int) blockIdx.x;
    const int b = i % blocks, lh = i / blocks, h = lh % s.n_kv, l = lh / s.n_kv;
    const SegKv& c = s.c[l];
    const int64_t own = (int64_t) s.n_kv * kHeadDim * 2;   // a cell's bytes when the caches are alone
    const int64_t ks = c.cs ? c.cs : own, vs = c.vcs ? c.vcs : own;
    for (int e = (int) threadIdx.x; e < kSealRows * kHeadDim; e += (int) blockDim.x) {
        const int t = e / kHeadDim, d = e % kHeadDim;
        const int64_t cell = kv_cell(c, first + (int64_t) b * kSealRows + t);
        __half* k = reinterpret_cast<__half*>(static_cast<uint8_t*>(c.k) + cell * ks) + h * kHeadDim + d;
        __half* v = reinterpret_cast<__half*>(static_cast<uint8_t*>(c.v) + cell * vs) + h * kHeadDim + d;
        const size_t at = (size_t) i * kSealRows * kHeadDim + (size_t) e;
        if constexpr (BACK) {
            *k = __float2half_rn(xk[at]);
            *v = __float2half_rn(xv[at]);
        } else {
            xk[at] = __half2float(*k);
            xv[at] = __half2float(*v);
        }
    }
}

template <bool BACK>
void launch(const KvSim& s, int64_t first, int blocks, float* xk, float* xv, void* stream, const char* what) {
    if (blocks <= 0 || s.n <= 0) return;
    if (s.n > kTreeLayers || s.n_kv < 1 || first < 0) throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported caches");
    const unsigned grid = (unsigned) (s.n * s.n_kv * blocks);
    kv_sim_kernel<BACK><<<grid, 256, 0, (cudaStream_t) stream>>>(s, first, blocks, xk, xv);
    check(what);
}

namespace sc = basalt::kernels::seal128;
constexpr int kK = sc::key_bytes(sc::QUARK_K3V2), kV = sc::value_bytes(sc::QUARK_K3V2);
static_assert(kSealRows == kQuarkBlock && kSealRows == sc::BLOCK && kHeadDim == sc::D);

__global__ void store_blocks(QuarkStore dst, int64_t first, int blocks, int heads, const uint8_t* keys, const uint8_t* values, int offset) {
    const int b = blockIdx.x, h = blockIdx.y;
    uint8_t* block = dst.blocks + (first + b) * dst.stride;
    const int64_t src = (int64_t) h * blocks + offset + b;
    auto* k = reinterpret_cast<uint4*>(block + h * kK);
    auto* v = reinterpret_cast<uint4*>(block + heads * kK + h * kV);
    for (int i = threadIdx.x; i < kK / 16; i += blockDim.x) k[i] = reinterpret_cast<const uint4*>(keys + src * kK)[i];
    for (int i = threadIdx.x; i < kV / 16; i += blockDim.x) v[i] = reinterpret_cast<const uint4*>(values + src * kV)[i];
    if (dst.hot_blocks > 0) {
        uint8_t* hot = dst.hot + ((first + b) % dst.hot_blocks) * dst.stride;
        auto* hk = reinterpret_cast<uint4*>(hot + h * kK);
        auto* hv = reinterpret_cast<uint4*>(hot + heads * kK + h * kV);
        for (int i = threadIdx.x; i < kK / 16; i += blockDim.x) hk[i] = reinterpret_cast<const uint4*>(keys + src * kK)[i];
        for (int i = threadIdx.x; i < kV / 16; i += blockDim.x) hv[i] = reinterpret_cast<const uint4*>(values + src * kV)[i];
    }
}

__global__ void set_sealed(int32_t* sealed, int32_t pos) { *sealed = pos; }

}  // namespace

void quark_store(const QuarkStore& dst, int64_t first_block, int blocks, int heads, const uint8_t* keys,
                 const uint8_t* values, void* stream) {
    // A pass can wrap the entire hot ring. Split it so two blocks never write the same hot slot concurrently.
    int offset = 0;
    while (offset < blocks) {
        const int count = dst.hot_blocks > 0 ? (int) std::min<int64_t>(blocks - offset, dst.hot_blocks) : blocks;
        store_blocks<<<dim3((unsigned) count, (unsigned) heads), 32, 0, (cudaStream_t) stream>>>(
            dst, first_block + offset, blocks, heads, keys, values, offset);
        offset += count;
    }
    check("quark_store");
}

void quark_set_sealed(int32_t* sealed, int32_t pos, void* stream) {
    set_sealed<<<1, 1, 0, (cudaStream_t) stream>>>(sealed, pos);
    check("quark_set_sealed");
}

void kv_sim_gather(const KvSim& s, int64_t first, int blocks, float* xk, float* xv, void* stream) {
    launch<false>(s, first, blocks, xk, xv, stream, "kv_sim_gather");
}

void kv_sim_scatter(const KvSim& s, int64_t first, int blocks, const float* xk, const float* xv, void* stream) {
    launch<true>(s, first, blocks, const_cast<float*>(xk), const_cast<float*>(xv), stream, "kv_sim_scatter");
}

}  // namespace basalt::models::museglimmer
