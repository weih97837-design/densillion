// src/models/museglimmer/kernels/kv_sim.cu - a test build's QuarkKV simulation (basalt/models/museglimmer/kernels.hpp,
// KvSim): the global layers' fp16 cells into the seal codec's float rows and back.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
        const int64_t cell = (first + (int64_t) b * kSealRows + t) % c.cap;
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

}  // namespace

void kv_sim_gather(const KvSim& s, int64_t first, int blocks, float* xk, float* xv, void* stream) {
    launch<false>(s, first, blocks, xk, xv, stream, "kv_sim_gather");
}

void kv_sim_scatter(const KvSim& s, int64_t first, int blocks, const float* xk, const float* xv, void* stream) {
    launch<true>(s, first, blocks, const_cast<float*>(xk), const_cast<float*>(xv), stream, "kv_sim_scatter");
}

}  // namespace basalt::models::museglimmer
