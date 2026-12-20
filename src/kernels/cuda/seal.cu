// src/kernels/cuda/seal.cu
//
// Device implementation of the SEAL block codec.  The output of
// seal_encode_blocks() is byte identical to
//
//     for each block of 16 rows:
//         rotate every row with seal::rotate(signs)
//         seal::encode_block(rotated, b, cb, out + blk*block_bytes(b))
//
// and seal_decode_blocks() is the inverse (decode_block + seal::unrotate).

#include "basalt/kernels/seal.hpp"
#include "basalt/kernels/seal_codec.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::kernels {

namespace {

int g_tries = seal::SCALE_TRIES;   // seal_set_encoder
bool g_patches = seal::PATCHING;

constexpr int SEAL_D = 256;
constexpr int SEAL_BLOCK = 16;
constexpr int SEAL_L = 10;
constexpr int SEAL_CODEBOOK = 1024;
constexpr int SEAL_RECORD_BYTES = 144;

// dynamic shared memory of the Viterbi kernel:
//   cost0[256] + cost1[256] + work[256] + residual[256] floats, codebook[1024] floats,
//   backpointers 256*256 uint8, code scratch 128 uint8
constexpr size_t SEAL_VITERBI_SMEM =
    4 * 256 * sizeof(float) + SEAL_CODEBOOK * sizeof(float) +
    SEAL_D * 256 * sizeof(uint8_t) + 128 * sizeof(uint8_t);

inline void seal_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("basalt seal: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

inline void seal_check_last(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("basalt seal: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

// ---------------------------------------------------------------------------
// shared memory FWHT (one element per thread, 256 threads)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void seal_fwht256(float* x) {
    const int t = static_cast<int>(threadIdx.x);
#pragma unroll
    for (int len = 1; len < SEAL_D; len <<= 1) {
        const int grp = t & (2 * len - 1);
        if (grp < len) {
            const int base = t - grp;
            const float u = x[base + grp];
            const float v = x[base + grp + len];
            x[base + grp] = u + v;
            x[base + grp + len] = u - v;
        }
        __syncthreads();
    }
    x[t] *= (1.0f / 16.0f);
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Encoder kernel 1: per code block mean record (u[] + msc)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
seal_mean_kernel(const float* __restrict__ x,
                 const int8_t* __restrict__ signs,
                 uint8_t* __restrict__ out, int b, const int32_t* gates, int blocks_per_gate) {
    if (gates != nullptr && gates[blockIdx.x / blocks_per_gate] == 0) return;
    extern __shared__ float sh[];
    float* rows = sh;  // 16 * 256 floats

    const int tid = static_cast<int>(threadIdx.x);
    const size_t bb = static_cast<size_t>(blockIdx.x) *
                      static_cast<size_t>(seal::block_bytes(b));
    const float* xb = x + static_cast<size_t>(blockIdx.x) *
                              (SEAL_BLOCK * SEAL_D);

#pragma unroll
    for (int t = 0; t < SEAL_BLOCK; ++t)
        rows[t * SEAL_D + tid] = xb[static_cast<size_t>(t) * SEAL_D + tid];
    __syncthreads();

#pragma unroll
    for (int t = 0; t < SEAL_BLOCK; ++t)
        if (signs != nullptr) rows[t * SEAL_D + tid] *= static_cast<float>(signs[tid]);
    __syncthreads();

    // FWHT of all 16 rows at once (rows are independent); rows given without signs are rotated already
#pragma unroll
    for (int len = 1; len < (signs != nullptr ? SEAL_D : 1); len <<= 1) {
        const int grp = tid & (2 * len - 1);
        if (grp < len) {
            const int base = tid - grp;
#pragma unroll
            for (int t = 0; t < SEAL_BLOCK; ++t) {
                float* r = rows + t * SEAL_D;
                const float u = r[base + grp];
                const float v = r[base + grp + len];
                r[base + grp] = u + v;
                r[base + grp + len] = u - v;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < SEAL_BLOCK; ++t)
        if (signs != nullptr) rows[t * SEAL_D + tid] *= (1.0f / 16.0f);
    __syncthreads();

    // pairwise mean over the 16 rotated rows (same order as the reference)
    float p[8], q[4], r[2];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        p[k] = rows[(2 * k) * SEAL_D + tid] + rows[(2 * k + 1) * SEAL_D + tid];
#pragma unroll
    for (int k = 0; k < 4; ++k) q[k] = p[2 * k] + p[2 * k + 1];
    r[0] = q[0] + q[1];
    r[1] = q[2] + q[3];
    const float mu = (r[0] + r[1]) * (1.0f / 16.0f);
    __syncthreads();

    // block wide max |mu| (max is order independent)
    float* red = rows;
    red[tid] = fabsf(mu);
    __syncthreads();
    for (int s = SEAL_D / 2; s > 0; s >>= 1) {
        if (tid < s) {
            const float o = red[tid + s];
            red[tid] = (o > red[tid]) ? o : red[tid];
        }
        __syncthreads();
    }
    const float maxabs = red[0];

    const uint16_t msc = seal::to_bf16(maxabs / 7.0f);
    const float m = seal::from_bf16(msc);

    int u;
    if (m == 0.0f) {
        u = 8;
    } else {
        long v = static_cast<long>(rintf(mu / m)) + 8;
        if (v < 0) v = 0;
        if (v > 15) v = 15;
        u = static_cast<int>(v);
    }

    uint8_t* rec = out + bb + static_cast<size_t>(SEAL_BLOCK) *
                                  static_cast<size_t>(seal::code_bytes(b)) +
                              SEAL_BLOCK * 2u;

    const int un = __shfl_sync(0xFFFFFFFFu, u, (tid & 31) ^ 1);
    // byte i holds dimensions 2i (low nibble) and 2i+1 (high nibble)
    if ((tid & 1) == 0) rec[tid >> 1] = static_cast<uint8_t>((u & 0xF) | ((un & 0xF) << 4));
    if (tid == 0) {
        rec[SEAL_D / 2] = static_cast<uint8_t>(msc & 0xFFu);
        rec[SEAL_D / 2 + 1] = static_cast<uint8_t>(msc >> 8);
    } else if (tid < SEAL_RECORD_BYTES - SEAL_D / 2 - 1) {
        rec[SEAL_D / 2 + 1 + tid] = 0;
    }
}

// ---------------------------------------------------------------------------
// Encoder kernel 2: one thread block per row, Viterbi over the trellis
// ---------------------------------------------------------------------------

template <int B>
__global__ void __launch_bounds__(256)
seal_viterbi_kernel(const float* __restrict__ x,
                    const int8_t* __restrict__ signs,
                    const uint8_t* __restrict__ in,
                    const float* __restrict__ cb,
                    uint8_t* __restrict__ out, const int32_t* gates, int blocks_per_gate, int tries, int unbiased) {
    if (gates != nullptr && gates[(blockIdx.x >> 4) / blocks_per_gate] == 0) return;
    constexpr int b = B;
    constexpr int SH = SEAL_L - b;
    constexpr int S = 1 << SH;
    constexpr int NA = 1 << b;
    constexpr int CB = SEAL_L - 2 * b;
    constexpr int CBN = seal::code_bytes(b);
    constexpr int NBITS = SEAL_D * b;
    constexpr int PAD = seal::PAD;

    extern __shared__ unsigned char smem[];
    float* cost0 = reinterpret_cast<float*>(smem);
    float* cost1 = cost0 + SEAL_D;
    float* work = cost1 + SEAL_D;
    float* res = work + SEAL_D;   // the residual: every scale try divides it again
    float* cbs = res + SEAL_D;
    unsigned char* bp = reinterpret_cast<unsigned char*>(cbs + SEAL_CODEBOOK);
    unsigned char* codebuf = bp + SEAL_D * 256;

    const int tid = static_cast<int>(threadIdx.x);
    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t bb = (row >> 4) * static_cast<size_t>(seal::block_bytes(b));
    const int trow = static_cast<int>(row & 15u);

    for (int i = tid; i < SEAL_CODEBOOK; i += 256) cbs[i] = cb[i];

    const uint8_t* rec = in + bb + static_cast<size_t>(SEAL_BLOCK) *
                                       static_cast<size_t>(CBN) +
                               SEAL_BLOCK * 2u;
    uint16_t msc;
    memcpy(&msc, rec + (SEAL_D / 2), 2);
    const float m = seal::from_bf16(msc);
    const uint8_t by = rec[tid >> 1];
    const int u = (tid & 1) ? (by >> 4) : (by & 0xF);
    const float muhat = m * static_cast<float>(u - 8);

    // rotate the row
    work[tid] = x[row * SEAL_D + tid];
    __syncthreads();
    if (signs != nullptr) {
        work[tid] *= static_cast<float>(signs[tid]);
        __syncthreads();
        seal_fwht256(work);
    }

    // residual
    work[tid] -= muhat;
    __syncthreads();

    // sequential statistics (identical order to the reference)
    float mean_e = 0.0f;
#pragma unroll 4
    for (int d = 0; d < SEAL_D; ++d) mean_e += work[d];
    mean_e *= (1.0f / static_cast<float>(SEAL_D));

    float var = 0.0f;
#pragma unroll 4
    for (int d = 0; d < SEAL_D; ++d) {
        const float dd = work[d] - mean_e;
        var = __fadd_rn(var, __fmul_rn(dd, dd));   // never contracted: the host codec rounds twice
    }
    var *= (1.0f / static_cast<float>(SEAL_D));

    float rho = sqrtf(var);
    if (!(rho > 1e-12f)) rho = 1e-12f;

    uint8_t* code = out + bb + static_cast<size_t>(trow) *
                                   static_cast<size_t>(CBN);

    res[tid] = work[tid];

    // as seal::encode_block: every scale try codes the row; the one with the smallest error stays in codebuf
    uint16_t best_sc = 0;
    float best_err = 0.0f;
    for (int k = 0; k < tries; ++k) {
        const uint16_t sc = seal::to_bf16(rho * (seal::scale_gain(b) * 0.5f * seal::scale_try(k)));
        const float a = seal::from_bf16(sc);
        if (a == 0.0f) break;

        __syncthreads();   // every thread read the whole row before: no write before all have
        work[tid] = res[tid] / a;
        __syncthreads();

        // two passes, as seal::encode_row: the seam state first, then the closed search from and to it
        float* cur = cost0;
        float* nxt = cost1;

        auto step = [&](int i, float zd) {
            if (tid < S) {
                const int base = (tid << b) & (S - 1);
                const int hi = (tid >> CB) << SH;
                float best = 1e30f;
                int bestps = 0;
#pragma unroll
                for (int low = 0; low < NA; ++low) {
                    const int ps = base | low;
                    const float diff = zd - cbs[ps | hi];
                    const float nc = __fadd_rn(cur[ps], __fmul_rn(diff, diff));
                    if (nc < best) {
                        best = nc;
                        bestps = ps;
                    }
                }
                nxt[tid] = best;
                bp[i * 256 + tid] = static_cast<unsigned char>(bestps);
            }
            __syncthreads();
            float* tmp = cur;
            cur = nxt;
            nxt = tmp;
        };

        if (tid < S) cur[tid] = 0.0f;
        __syncthreads();
        for (int i = 0; i < 2 * PAD; ++i) step(i, work[(i - PAD + SEAL_D) % SEAL_D]);

        // lowest index among the minima, then back to the seam (every thread computes the same walk)
        int st = 0;
        for (int s = 1; s < S; ++s) {
            if (cur[s] < cur[st]) st = s;
        }
        for (int i = 2 * PAD - 1; i >= PAD; --i) st = bp[i * 256 + st];
        const int seam = st;
        __syncthreads();   // pass 2 overwrites the backpointers just read

        if (tid < S) cur[tid] = (tid == seam) ? 0.0f : 1e30f;
        __syncthreads();
        for (int t = 0; t < SEAL_D; ++t) step(t, work[t]);

        const float err = __fmul_rn(__fmul_rn(a, a), cur[seam]);
        if (k == 0 || err < best_err) {
            best_err = err;
            best_sc = sc;
            if (tid == 0) {
                for (int i = 0; i < CBN; ++i) codebuf[i] = 0;
                for (int t = SEAL_D - 1; t >= 0; --t) {
                    const int ach = st >> CB;
                    const int base = b * t + SH;
                    for (int j = 0; j < b; ++j) {
                        if ((ach >> j) & 1) {
                            const int p = (base + j) % NBITS;
                            codebuf[p >> 3] = static_cast<unsigned char>(codebuf[p >> 3] | (1u << (p & 7)));
                        }
                    }
                    st = bp[t * 256 + st];
                }
            }
        }
        __syncthreads();   // the next try overwrites the backpointers the walk read
    }

    // as seal::unbiased_scale (res is the row's residual, codebuf its codes): a product of each sum a thread, added in
    // adjacent pairs level by level - five shuffles in a warp, then the eight warps' sums on thread 0.  On one thread the
    // whole row cost 8% of a prompt's speed and 3% of the decode's (v0.8.3).
    static_assert(SEAL_D == 256, "eight warps a row");
    float ee = 0.0f, ec = 0.0f;
    const bool fit = unbiased != 0 && best_sc != 0;
    if (fit) {
        ee = __fmul_rn(res[tid], res[tid]);
        ec = __fmul_rn(res[tid], cbs[seal::window(codebuf, tid, b)]);
        for (int s = 1; s < 32; s <<= 1) {
            ee = __fadd_rn(ee, __shfl_down_sync(0xffffffffu, ee, s));
            ec = __fadd_rn(ec, __shfl_down_sync(0xffffffffu, ec, s));
        }
        if ((tid & 31) == 0) {   // work is free after the search
            work[tid >> 5] = ee;
            work[8 + (tid >> 5)] = ec;
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint16_t stored = best_sc;
        if (fit) {
            for (int s = 1; s < 8; s <<= 1)
                for (int w = 0; w < 8; w += 2 * s) {
                    work[w] = __fadd_rn(work[w], work[w + s]);
                    work[8 + w] = __fadd_rn(work[8 + w], work[8 + w + s]);
                }
            const uint16_t fair = work[8] > 0.0f ? seal::to_bf16(work[0] / work[8]) : (uint16_t) 0;
            if (fair != 0) stored = fair;
        }
        memcpy(out + bb + static_cast<size_t>(SEAL_BLOCK) *
                                   static_cast<size_t>(CBN) +
                        static_cast<size_t>(trow) * 2u,
                    &stored, 2);
    }

    if (best_sc == 0) {
        for (int i = tid; i < CBN; i += 256) code[i] = 0;
        return;
    }
    __syncthreads();

    for (int i = tid; i < CBN; i += 256) code[i] = codebuf[i];
}

// ---------------------------------------------------------------------------
// Decoder: one thread block per code block, FWHT unrotation per row
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
seal_decode_kernel(const uint8_t* __restrict__ in,
                   const int8_t* __restrict__ signs,
                   const float* __restrict__ cb,
                   float* __restrict__ out, int b) {
    extern __shared__ float sh[];
    float* work = sh;
    float* muhat = sh + SEAL_D;

    const int tid = static_cast<int>(threadIdx.x);
    const size_t bb = static_cast<size_t>(blockIdx.x) *
                      static_cast<size_t>(seal::block_bytes(b));
    const int cbn = seal::code_bytes(b);

    const uint8_t* rec = in + bb + static_cast<size_t>(SEAL_BLOCK) *
                                       static_cast<size_t>(cbn) +
                               SEAL_BLOCK * 2u;
    uint16_t msc;
    memcpy(&msc, rec + (SEAL_D / 2), 2);
    const float m = seal::from_bf16(msc);
    const uint8_t by = rec[tid >> 1];
    const int u = (tid & 1) ? (by >> 4) : (by & 0xF);
    muhat[tid] = m * static_cast<float>(u - 8);
    __syncthreads();

    for (int t = 0; t < SEAL_BLOCK; ++t) {
        const uint8_t* code = in + bb + static_cast<size_t>(t) *
                                        static_cast<size_t>(cbn);
        uint16_t sc;
        memcpy(&sc, in + bb + static_cast<size_t>(SEAL_BLOCK) *
                                       static_cast<size_t>(cbn) +
                             static_cast<size_t>(t) * 2u, 2);
        const float a = seal::from_bf16(sc);

        work[tid] = a * cb[seal::window(code, tid, b)] + muhat[tid];
        const uint16_t* patches = reinterpret_cast<const uint16_t*>(
            in + bb + static_cast<size_t>(SEAL_BLOCK) * static_cast<size_t>(cbn) + SEAL_BLOCK * 2u + seal::PATCH_AT);
        for (int j = 0; j < seal::PATCHES; ++j)
            if (seal::patch_index(patches[j]) == t * SEAL_D + tid) work[tid] += seal::patch_value(patches[j], a);
        __syncthreads();
        seal_fwht256(work);
        work[tid] *= static_cast<float>(signs[tid]);
        out[(static_cast<size_t>(blockIdx.x) * SEAL_BLOCK +
             static_cast<size_t>(t)) * SEAL_D + tid] = work[tid];
        __syncthreads();
    }
}

// As the end of seal::encode_block: the block's seal::PATCHES values whose patch removes the most error.  One thread per
// dimension walks the 16 tokens and keeps its own best; thread 0 takes the block's from those, largest first, equal ones
// in index order.
__global__ void __launch_bounds__(256)
seal_patch_kernel(const float* __restrict__ x, const int8_t* __restrict__ signs, const float* __restrict__ cb,
                  uint8_t* out, int b, const int32_t* gates, int blocks_per_gate) {
    if (gates != nullptr && gates[blockIdx.x / blocks_per_gate] == 0) return;
    extern __shared__ unsigned char smem[];
    float* work = reinterpret_cast<float*>(smem);
    float* gains = work + SEAL_D;
    uint16_t* words = reinterpret_cast<uint16_t*>(gains + SEAL_D * seal::PATCHES);

    const int tid = static_cast<int>(threadIdx.x);
    const int cbn = seal::code_bytes(b);
    const size_t bb = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(seal::block_bytes(b));
    uint8_t* rec = out + bb + static_cast<size_t>(SEAL_BLOCK) * static_cast<size_t>(cbn) + SEAL_BLOCK * 2u;

    uint16_t msc;
    memcpy(&msc, rec + (SEAL_D / 2), 2);
    const uint8_t by = rec[tid >> 1];
    const int u = (tid & 1) ? (by >> 4) : (by & 0xF);
    const float muhat = seal::from_bf16(msc) * static_cast<float>(u - 8);

    float best_gain[seal::PATCHES];
    uint16_t best_word[seal::PATCHES];
    for (int j = 0; j < seal::PATCHES; ++j) {
        best_gain[j] = 0.0f;
        best_word[j] = 0;
    }

    for (int t = 0; t < SEAL_BLOCK; ++t) {
        const uint8_t* code = out + bb + static_cast<size_t>(t) * static_cast<size_t>(cbn);
        uint16_t sc;
        memcpy(&sc, out + bb + static_cast<size_t>(SEAL_BLOCK) * static_cast<size_t>(cbn) + static_cast<size_t>(t) * 2u, 2);
        const float a = seal::from_bf16(sc);

        __syncthreads();
        work[tid] = x[(static_cast<size_t>(blockIdx.x) * SEAL_BLOCK + static_cast<size_t>(t)) * SEAL_D + tid];
        __syncthreads();
        if (signs != nullptr) {
            work[tid] *= static_cast<float>(signs[tid]);
            __syncthreads();
            seal_fwht256(work);
        }
        if (a == 0.0f) continue;

        const float e = work[tid] - muhat;
        const float diff = seal::sub_rn(e, seal::mul_rn(a, cb[seal::window(code, tid, b)]));
        float gain = 0.0f;
        const int q = seal::patch_delta(diff, seal::mul_rn(a, seal::PATCH_STEP), gain);
        int at = seal::PATCHES;
        while (at > 0 && gain > best_gain[at - 1]) --at;
        if (at == seal::PATCHES) continue;
        for (int j = seal::PATCHES - 1; j > at; --j) {
            best_gain[j] = best_gain[j - 1];
            best_word[j] = best_word[j - 1];
        }
        best_gain[at] = gain;
        best_word[at] = static_cast<uint16_t>((t * SEAL_D + tid) | ((q & 15) << 12));
    }

    for (int j = 0; j < seal::PATCHES; ++j) {
        gains[tid * seal::PATCHES + j] = best_gain[j];
        words[tid * seal::PATCHES + j] = best_word[j];
    }
    __syncthreads();
    if (tid != 0) return;
    uint16_t* dst = reinterpret_cast<uint16_t*>(rec + seal::PATCH_AT);
    for (int n = 0; n < seal::PATCHES; ++n) {
        int pick = -1;
        float top = 0.0f;
        int index = 0;
        for (int i = 0; i < SEAL_D * seal::PATCHES; ++i) {
            const float gain = gains[i];
            const int at = seal::patch_index(words[i]);
            if (gain > top || (gain == top && pick >= 0 && at < index)) {
                pick = i;
                top = gain;
                index = at;
            }
        }
        dst[n] = pick >= 0 ? words[pick] : static_cast<uint16_t>(0);
        if (pick >= 0) gains[pick] = -1.0f;
    }
}

void seal_set_viterbi_attr() {
    static bool done = false;
    if (done) return;
    seal_check(cudaFuncSetAttribute(seal_viterbi_kernel<2>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(SEAL_VITERBI_SMEM)),
               "cudaFuncSetAttribute seal_viterbi_kernel<2>");
    seal_check(cudaFuncSetAttribute(seal_viterbi_kernel<3>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(SEAL_VITERBI_SMEM)),
               "cudaFuncSetAttribute seal_viterbi_kernel<3>");
    seal_check(cudaFuncSetAttribute(seal_viterbi_kernel<4>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(SEAL_VITERBI_SMEM)),
               "cudaFuncSetAttribute seal_viterbi_kernel<4>");
    done = true;
}

}  // namespace

// ---------------------------------------------------------------------------
// public entry points
// ---------------------------------------------------------------------------

void seal_encode_blocks(const float* x, int n_blocks, int b, const float* cb,
                        const int8_t* signs, uint8_t* out, void* stream, const int32_t* gates, int blocks_per_gate,
                        bool unbiased) {
    if (n_blocks <= 0) return;
    if (b < 2 || b > 4)
        throw std::runtime_error("basalt seal: unsupported bit width");

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t mean_smem =
        static_cast<size_t>(SEAL_BLOCK) * SEAL_D * sizeof(float);

    seal_mean_kernel<<<n_blocks, SEAL_D, mean_smem, st>>>(x, signs, out, b, gates, blocks_per_gate);
    seal_check_last("seal_mean_kernel launch");

    seal_set_viterbi_attr();

    const size_t vit_smem = SEAL_VITERBI_SMEM;
    const dim3 grid(static_cast<unsigned>(n_blocks) * SEAL_BLOCK);

    switch (b) {
        case 2:
            seal_viterbi_kernel<2><<<grid, SEAL_D, vit_smem, st>>>(
                x, signs, out, cb, out, gates, blocks_per_gate, g_tries, unbiased ? 1 : 0);
            break;
        case 3:
            seal_viterbi_kernel<3><<<grid, SEAL_D, vit_smem, st>>>(
                x, signs, out, cb, out, gates, blocks_per_gate, g_tries, unbiased ? 1 : 0);
            break;
        default:
            seal_viterbi_kernel<4><<<grid, SEAL_D, vit_smem, st>>>(
                x, signs, out, cb, out, gates, blocks_per_gate, g_tries, unbiased ? 1 : 0);
            break;
    }
    seal_check_last("seal_viterbi_kernel launch");

    if (!g_patches) return;   // the record's patch bytes stay as the mean kernel cleared them
    const size_t patch_smem = SEAL_D * sizeof(float) + SEAL_D * seal::PATCHES * (sizeof(float) + sizeof(uint16_t));
    seal_patch_kernel<<<n_blocks, SEAL_D, patch_smem, st>>>(x, signs, cb, out, b, gates, blocks_per_gate);
    seal_check_last("seal_patch_kernel launch");
}

void seal_set_encoder(int tries, bool patches) {
    g_tries = tries < 1 ? 1 : tries > seal::SCALE_TRIES ? seal::SCALE_TRIES : tries;
    g_patches = patches && seal::PATCHING;
}

void seal_decode_blocks(const uint8_t* in, int n_blocks, int b, const float* cb,
                        const int8_t* signs, float* out, void* stream) {
    if (n_blocks <= 0) return;
    if (b < 2 || b > 4)
        throw std::runtime_error("basalt seal: unsupported bit width");

    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t smem = 2 * SEAL_D * sizeof(float);

    seal_decode_kernel<<<n_blocks, SEAL_D, smem, st>>>(in, signs, cb, out, b);
    seal_check_last("seal_decode_kernel launch");
}

}  // namespace basalt::kernels
