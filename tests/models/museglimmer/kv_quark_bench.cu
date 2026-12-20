// tests/models/museglimmer/kv_quark_bench.cu - is decoding trellis-coded keys and values inside the decode attention's
// tile loop fast enough? A prototype of that kernel against attn_decode over the fp16, int8 and NVFP4 caches at the same
// shapes: a batch window's rows, one global layer after another, each layer and segment with its own cache.
//
// The coded cache: a position's keys and values are fp16 in a dense array (the first kSink cells, then a ring of the
// recent ones) or, from kSink up to the row's sealed end (a multiple of 16 that trails the row's position by kLag), in
// seal blocks of 16 cells. A block is the seal codec's (include/basalt/models/qwen4exp/kernels/seal_codec.hpp) at a row
// width of 128: per key/value head 16 rows of codes (3 bits a key's value, 2 a value's), 16 bf16 row scales, then 64 bytes
// of 4-bit block means, their bf16 scale and 14 patch bytes (not read, as kv_seal_read.cuh's readers skip them). A value
// is scale * codebook[10-bit window of the row's code bits] + mean scale * (mean - 8), the arithmetic of seal_load
// (kv_seal_read.cuh). The decode takes any bytes, so the blocks here are random; the codebook is a table of the real one's
// level and grid, not the real one (the decode does not depend on its values).
//
// The prototype is attn_mma.cu's fp16 tile loop (helpers, fragments, online softmax and merge copied from attn_mma.cu and
// attn.cu), a tile either dense (as there) or sealed, in two variants:
//   T  a sealed tile's blocks are staged raw two steps ahead and decoded into the fp16 tile a step ahead;
//   F  the raw blocks are staged a step ahead and each fragment is decoded as it is read; a dense tile's fragments are
//      read from the cache directly (they are few).
// Each with one row a block (RG 1) or up to four rows of one segment sharing a block's tiles (RG 4): where the rows'
// sealed ends differ, that one tile is run twice, sealed for the rows past it and dense for the others.
//
// First a check: the prototype's output against attn_decode over an fp16 cache holding the values a host decoder gives.
// Then the table (median of the timed passes, a pass being every layer). `--check` stops after the check; `--runs N`
// and `--keys N` change the passes and the keys. Exits 77 without a GPU.
#include "attn_split.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
constexpr int kSegs = 12, kLayers = 13;
constexpr int kKeys = 16;                       // keys a tile (attn_mma.cu kDecKeys)
constexpr float kLog2e = 1.4426950408889634f;

// ---- the coded cache's layout
constexpr int kSink = 128, kLag = 208, kRing = 2304;
constexpr int kBlock = 16, kCodebook = 1024, kWindow = 10;   // cells a block; the codebook; a window's bits
constexpr int kKeyBits = 3, kValBits = 2;
constexpr int kRecord = HD / 2 + 16;                         // the means, their scale and the patches
__host__ __device__ constexpr int code_bytes(int b) { return HD * b / 8; }
__host__ __device__ constexpr int block_bytes(int b) { return kBlock * code_bytes(b) + kBlock * 2 + kRecord; }
constexpr int kKeyBlock = block_bytes(kKeyBits), kValBlock = block_bytes(kValBits);
constexpr int kRaw = kKeyBlock + kValBlock;                  // one head's key block and value block
constexpr int kStoreBlock = KV * kRaw;                       // a seal block: every head's key block, then every head's value block
static_assert(kKeyBlock % 16 == 0 && kValBlock % 16 == 0, "a block is copied in 16-byte pieces");
static_assert(code_bytes(kKeyBits) % 4 == 0 && code_bytes(kValBits) % 4 == 0, "a row's code is whole words");
static_assert(kSink % kKeys == 0 && kBlock == kKeys, "a seal block is a tile");

// Where the sealed cells of a row at position p end.
__host__ __device__ inline int sealed_end(int p, int sink, int lag) { return p - lag > sink ? (p - lag) / kBlock * kBlock : sink; }
// The dense cell of position c.
__host__ __device__ inline int64_t dense_cell(int64_t c, int sink, int ring) { return c < sink ? c : sink + (c - sink) % ring; }

// ---- shared memory: (T) two stages of fp16 tiles as attn_mma.cu lays them out, then two raw stages and the codebook
constexpr int kLd = HD + 8;                       // a tile row in halves, padded
constexpr int kTile = 2 * kKeys * kLd * 2;        // bytes of a stage of fp16 key and value tiles
constexpr int kCbBytes = kCodebook * 4;
constexpr int quark_smem(bool frag) { return (frag ? 0 : 2 * kTile) + 2 * kRaw + kCbBytes; }
// what attn_mma.cu's one-row blocks take (its Cfg::smem), for the table; its four-row blocks over an int8 cache take kSmemN4
constexpr int kRawScales = 2 * kKeys * (HD / mg::kKvGroup) * 2;
constexpr int kSmemF16 = 2 * kTile, kSmemI8 = 2 * (2 * kKeys * (HD + 16) + kRawScales);
constexpr int kSmemN4 = 2 * kTile + 2 * (2 * kKeys * HD + kRawScales);

// ---- device helpers (attn_mma.cu)
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// ---- the decode's pieces: one rounded product and one fused multiply-add a value, as the host reference computes them
__device__ __forceinline__ float bf16_at(const uint8_t* p) {
    return __uint_as_float((uint32_t) *reinterpret_cast<const uint16_t*>(p) << 16);
}
__device__ __forceinline__ float mean_term(float m, uint32_t u) { return __fmul_rn(m, (float) ((int) (u & 15u) - 8)); }
// (F) values d and d + 1 (d even) of row r of a key block, as two fp16 values
__device__ __forceinline__ unsigned key2(const uint8_t* blk, const uint8_t* mean, const float* cb, float a, float m, int r, int d) {
    constexpr int words = code_bytes(kKeyBits) / 4;
    const uint32_t* code = reinterpret_cast<const uint32_t*>(blk) + r * words;
    const int bit = kKeyBits * d, i = bit >> 5;
    const uint32_t w = __funnelshift_r(code[i], code[i + 1 == words ? 0 : i + 1], bit & 31);
    const uint32_t u = mean[d >> 1];
    return pack_h2(__fmaf_rn(a, cb[w & (kCodebook - 1)], mean_term(m, u)),
                   __fmaf_rn(a, cb[(w >> kKeyBits) & (kCodebook - 1)], mean_term(m, u >> 4)));
}
// (F) value d of rows r and r + 1 of a value block (their scales a0, a1), as two fp16 values
__device__ __forceinline__ unsigned val2(const uint8_t* blk, const uint8_t* mean, const float* cb, float a0, float a1, float m, int r,
                                         int d) {
    constexpr int words = code_bytes(kValBits) / 4;
    const uint32_t* code = reinterpret_cast<const uint32_t*>(blk) + r * words;
    const int bit = kValBits * d, i = bit >> 5, i1 = i + 1 == words ? 0 : i + 1, sh = bit & 31;
    const uint32_t w0 = __funnelshift_r(code[i], code[i1], sh) & (kCodebook - 1);
    const uint32_t w1 = __funnelshift_r(code[words + i], code[words + i1], sh) & (kCodebook - 1);
    const float mu = mean_term(m, (uint32_t) mean[d >> 1] >> ((d & 1) * 4));
    return pack_h2(__fmaf_rn(a0, cb[w0], mu), __fmaf_rn(a1, cb[w1], mu));
}

// One segment's coded cache of a layer: the dense arrays [sink + ring][n_kv][hd] fp16 and the seal blocks.
struct QSeg {
    const __half* k = nullptr;
    const __half* v = nullptr;
    const uint8_t* store = nullptr;
};
// A launch: `rows` rows, `rps` consecutive positions a segment; `out` the chunks' scratch as attn_split.cuh lays it out.
struct QArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    float* out = nullptr;
    const float* codebook = nullptr;
    int n_head = H, n_kv = KV, rows = 0, rps = 1;
    int sink = kSink, ring = kRing, lag = kLag;
    QSeg seg[kSegs];
};

// grid (chunk, row group * n_kv): a block takes one chunk of the keys of up to RG rows of one segment (a warp a row) for
// the query heads of one key/value head, as attn_mma.cu's does.
template <int RG, bool FRAG>
__global__ void __launch_bounds__(RG * 32, 1) quark_kernel(QArgs a) {
    constexpr int kThreads = RG * 32, KS = HD / 16, NT = HD / 8;
    constexpr int kRawOff = FRAG ? 0 : 2 * kTile;
    extern __shared__ __align__(16) uint8_t sm[];
    const float* cb = reinterpret_cast<const float*>(sm + kRawOff + 2 * kRaw);
    const int G = a.n_head / a.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int gps = (a.rps + RG - 1) / RG;   // row groups a segment
    const int grp = blockIdx.y / a.n_kv, h = blockIdx.y % a.n_kv, ch = blockIdx.x;
    const int seg = grp / gps, j0 = (grp % gps) * RG, r0 = seg * a.rps + j0, nrow = min(RG, a.rps - j0);
    // the rows' keys of this chunk [kmin, kmax] and their sealed ends [smin, smax]; this warp's: [wlo, whi] and ws
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1, smin = INT_MAX, smax = 0, ws = 0;
    for (int j = 0; j < nrow; ++j) {
        const int p = a.pos[r0 + j];
        const mg::Split sp = mg::split_of(p, 0);
        if (ch >= sp.chunks) continue;
        const int lo = (int) (sp.lo + ch * sp.len), hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        const int sj = sealed_end(p, a.sink, a.lag);
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        smin = min(smin, sj), smax = max(smax, sj);
        if (j == rg) wlo = lo, whi = hi, ws = sj;
    }
    if (kmax < 0) return;
    const int r = rg < nrow ? r0 + rg : r0;
    const bool wact = rg < nrow && whi >= 0;   // this warp's row has this chunk
    const int wt0 = wlo / kKeys, wt1 = whi / kKeys;
    const QSeg sg = a.seg[seg];
    // this thread's rows g and g + 8 of the group: query heads h * G + g and + 8 (a padding row reads a real one)
    bool rok[2];
    int rhead[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        rok[e] = g + 8 * e < G;
        rhead[e] = h * G + (rok[e] ? g + 8 * e : 0);
    }
    // the steps: the tiles t0 .. t1 in order, the tile where the rows' sealed ends differ (tb) twice, sealed then dense
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int tb = smin < smax ? smin / kKeys : -1;
    const bool hasb = tb >= t0 && tb <= t1;
    const int nsteps = t1 - t0 + 1 + (hasb ? 1 : 0);
    const auto step_tile = [&](int s) { return hasb && t0 + s > tb ? t0 + s - 1 : t0 + s; };
    const auto step_sealed = [&](int s) {
        const int tile = step_tile(s);
        return tile * kKeys >= a.sink && tile * kKeys < smax && !(hasb && t0 + s == tb + 1);
    };
    // the queries as A fragments, as two fp16 terms (attn_mma.cu)
    unsigned qf[KS][4], ql[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = i & 1, d = ks * 16 + 2 * t + (i >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) r * a.n_head + rhead[e]) * HD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][i] = rok[e] ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            const float2 hv = __half22float2(hi);
            ql[ks][i] = rok[e] ? pack_h2(v.x - hv.x, v.y - hv.y) : 0u;
        }

    // a dense tile's rows into tile stage `buf` (rows outside the keys are zero)
    [[maybe_unused]] const auto stage_tiles = [&](int tile, int buf) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm + buf * kTile);
        for (int i = tid; i < n; i += kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = (isv ? sg.v : sg.k) + ((size_t) (ok ? dense_cell(key, a.sink, a.ring) : 0) * a.n_kv + h) * HD + 8 * c;
            cp16(kt + (isv ? kKeys * kLd : 0) + j * kLd + 8 * c, src, ok);
        }
    };
    // a sealed tile's block of head h, its keys then its values, into raw stage `buf`
    const auto stage_raw = [&](int tile, int buf) {
        constexpr int nk = kKeyBlock / 16, n = kRaw / 16;
        const uint8_t* blk = sg.store + (size_t) (tile - a.sink / kKeys) * ((size_t) a.n_kv * kRaw);
        const uint8_t* kb = blk + (size_t) h * kKeyBlock;
        const uint8_t* vb = blk + (size_t) a.n_kv * kKeyBlock + (size_t) h * kValBlock;
        uint8_t* raw = sm + kRawOff + buf * kRaw;
        for (int i = tid; i < n; i += kThreads) cp16(raw + 16 * i, i < nk ? kb + 16 * i : vb + 16 * (i - nk), true);
    };
    // (T) raw stage `from` decoded into tile stage `to`. A thread decodes eight values at a time, always the same eight
    // dims: their mean terms once a block; a row's scale and two code words once a row.
    [[maybe_unused]] const auto convert = [&](int from, int to) {
        const uint8_t* raw = sm + kRawOff + from * kRaw;
        __half* kt = reinterpret_cast<__half*>(sm + to * kTile);
        const int c = tid & 15;
#pragma unroll
        for (int isv = 0; isv < 2; ++isv) {
            const int b = isv ? kValBits : kKeyBits, cbn = code_bytes(b), words = cbn / 4;
            const uint8_t* blk = raw + (isv ? kKeyBlock : 0);
            const uint8_t* scales = blk + kBlock * cbn;
            const uint8_t* mean = scales + kBlock * 2;
            const float m = bf16_at(mean + HD / 2);
            const uint32_t means = *reinterpret_cast<const uint32_t*>(mean + 4 * c);
            float mu[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) mu[k] = mean_term(m, means >> (4 * k));
            // the eight windows start at bit b * 8c of the row and span at most 31 bits: two words, the last row word's
            // neighbour being the first (the code is cyclic)
            const int bit = b * 8 * c, i0 = bit >> 5, i1 = i0 + 1 == words ? 0 : i0 + 1;
            for (int row = tid >> 4; row < kBlock; row += kThreads / 16) {
                const uint32_t* code = reinterpret_cast<const uint32_t*>(blk + row * cbn);
                const float sc = bf16_at(scales + 2 * row);
                const unsigned long long bits = ((unsigned long long) code[i0] | ((unsigned long long) code[i1] << 32)) >> (bit & 31);
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = __fmaf_rn(sc, cb[(uint32_t) (bits >> (b * k)) & (uint32_t) (kCodebook - 1)], mu[k]);
                *reinterpret_cast<uint4*>(kt + (isv * kKeys + row) * kLd + 8 * c) =
                    make_uint4(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]), pack_h2(v[4], v[5]), pack_h2(v[6], v[7]));
            }
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    // the tile's scores into s, then (soft_pv) the online softmax and its values into o (attn_mma.cu); `frag` gives a
    // step's four B fragments as ldmatrix would
    const auto qk = [&](const auto& frag, float (&s)[2][4]) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            frag(ks, b0, b1, b2, b3);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
            mma16816(s[0], ql[ks], b0, b1);
            mma16816(s[1], ql[ks], b2, b3);
        }
    };
    const auto soft_pv = [&](int tile, const float (&s)[2][4], const auto& frag) {
        float p[2][2][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= wlo && key <= whi;
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
        const unsigned pa[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]), pack_h2(p[0][1][0], p[0][1][1]),
                                pack_h2(p[1][1][0], p[1][1][1])};
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            frag(dt, b0, b1, b2, b3);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    };

    // the codebook, then the first steps
    for (int i = tid; i < kCodebook / 4; i += kThreads) cp16(sm + kRawOff + 2 * kRaw + 16 * i, a.codebook + 4 * i, true);
    if constexpr (FRAG) {
        if (step_sealed(0)) stage_raw(step_tile(0), 0);
    } else {   // step 0's tile, and step 1's raw rows
        if (step_sealed(0)) {
            stage_raw(step_tile(0), 0);
            cp_commit();
            cp_wait_all();
            __syncthreads();
            convert(0, 0);
        } else {
            stage_tiles(step_tile(0), 0);
        }
        if (nsteps > 1 && step_sealed(1)) stage_raw(step_tile(1), 1);
    }
    cp_commit();
    for (int s = 0; s < nsteps; ++s) {
        const int buf = s & 1;
        const int tile = step_tile(s);
        const bool sealed = step_sealed(s);
        cp_wait_all();
        __syncthreads();   // this step's tile (F: its raw rows) is in, and every warp is done with the last step
        if constexpr (FRAG) {
            if (s + 1 < nsteps && step_sealed(s + 1)) stage_raw(step_tile(s + 1), buf ^ 1);
        } else {
            if (s + 1 < nsteps) {
                if (step_sealed(s + 1)) convert(buf ^ 1, buf ^ 1);
                else stage_tiles(step_tile(s + 1), buf ^ 1);
            }
            if (s + 2 < nsteps && step_sealed(s + 2)) stage_raw(step_tile(s + 2), buf);
        }
        cp_commit();
        // another row's tile, or the other version of the tile at this row's sealed end
        if (!wact || tile < wt0 || tile > wt1 || (hasb && tile == tb && sealed != (tile * kKeys < ws))) continue;
        float sc[2][4] = {};
        if constexpr (!FRAG) {
            const __half* Kt = reinterpret_cast<const __half*>(sm + buf * kTile);
            const __half* Vt = Kt + kKeys * kLd;
            qk([&](int ks, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                   ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * kLd + ks * 16 + ((lane >> 3) & 1) * 8);
               },
               sc);
            soft_pv(tile, sc, [&](int dt, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * kLd + dt * 8 + (lane >> 4) * 8);
            });
        } else if (sealed) {
            // ldmatrix's fragments decoded from the raw rows: key g (and g + 8), dims 2t, 2t + 1 (and 8 more); then the
            // transposed ones: keys 2t, 2t + 1 (and 8 more), dim g of tiles dt, dt + 1
            const uint8_t* kraw = sm + buf * kRaw;
            const uint8_t* kscale = kraw + kBlock * code_bytes(kKeyBits);
            const uint8_t* kmean = kscale + kBlock * 2;
            const float km = bf16_at(kmean + HD / 2), ka0 = bf16_at(kscale + 2 * g), ka1 = bf16_at(kscale + 2 * (g + 8));
            qk([&](int ks, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                   const int d = ks * 16 + 2 * t;
                   b0 = key2(kraw, kmean, cb, ka0, km, g, d), b1 = key2(kraw, kmean, cb, ka0, km, g, d + 8);
                   b2 = key2(kraw, kmean, cb, ka1, km, g + 8, d), b3 = key2(kraw, kmean, cb, ka1, km, g + 8, d + 8);
               },
               sc);
            const uint8_t* vraw = kraw + kKeyBlock;
            const uint8_t* vscale = vraw + kBlock * code_bytes(kValBits);
            const uint8_t* vmean = vscale + kBlock * 2;
            const float vm = bf16_at(vmean + HD / 2);
            const float va0 = bf16_at(vscale + 4 * t), va1 = bf16_at(vscale + 4 * t + 2);
            const float va2 = bf16_at(vscale + 4 * t + 16), va3 = bf16_at(vscale + 4 * t + 18);
            soft_pv(tile, sc, [&](int dt, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                const int d = dt * 8 + g;
                b0 = val2(vraw, vmean, cb, va0, va1, vm, 2 * t, d), b1 = val2(vraw, vmean, cb, va2, va3, vm, 2 * t + 8, d);
                b2 = val2(vraw, vmean, cb, va0, va1, vm, 2 * t, d + 8), b3 = val2(vraw, vmean, cb, va2, va3, vm, 2 * t + 8, d + 8);
            });
        } else {
            // a dense tile's fragments from the cache itself (a key outside the block's keys is zero, as a staged tile's)
            const auto row_of = [&](const __half* base, int j) -> const uint16_t* {
                const int key = tile * kKeys + j;
                if (key < kmin || key > kmax) return nullptr;
                return reinterpret_cast<const uint16_t*>(base + ((size_t) dense_cell(key, a.sink, a.ring) * a.n_kv + h) * HD);
            };
            const uint16_t* k0 = row_of(sg.k, g);
            const uint16_t* k1 = row_of(sg.k, g + 8);
            const uint16_t* v0 = row_of(sg.v, 2 * t);
            const uint16_t* v1 = row_of(sg.v, 2 * t + 1);
            const uint16_t* v2 = row_of(sg.v, 2 * t + 8);
            const uint16_t* v3 = row_of(sg.v, 2 * t + 9);
            const auto kd = [](const uint16_t* p, int d) { return p ? *reinterpret_cast<const unsigned*>(p + d) : 0u; };
            const auto vd = [](const uint16_t* p0, const uint16_t* p1, int d) {
                return (p0 ? (unsigned) p0[d] : 0u) | ((p1 ? (unsigned) p1[d] : 0u) << 16);
            };
            qk([&](int ks, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                   const int d = ks * 16 + 2 * t;
                   b0 = kd(k0, d), b1 = kd(k0, d + 8), b2 = kd(k1, d), b3 = kd(k1, d + 8);
               },
               sc);
            soft_pv(tile, sc, [&](int dt, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
                const int d = dt * 8 + g;
                b0 = vd(v0, v1, d), b1 = vd(v2, v3, d), b2 = vd(v0, v1, d + 8), b3 = vd(v2, v3, d + 8);
            });
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e] || !wact) continue;
        // the chunk's unnormalized output, its max (natural log units) and sum (attn_split.cuh)
        const size_t at = ((size_t) r * a.n_head + rhead[e]) * mg::kMaxChunks + ch;
        float* out = a.out + at * HD + 2 * t;
        if (t == 0)
            *reinterpret_cast<float2*>(a.out + mg::part_ml(a.rows, a.n_head) + 2 * at) = make_float2(m[e] * 0.6931471805599453f, L);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
    }
}

// The chunks' merge (attn.cu's attn_merge_kernel): grid (row * n_head), a thread a dim; the output times sigmoid(gate) as
// bf16.
struct MergeArgs {
    const int32_t* pos = nullptr;
    const float* gate = nullptr;   // [rows][n_head][hd]
    const float* scratch = nullptr;
    uint16_t* act = nullptr;
    int rows = 0, n_head = H;
};
__global__ void __launch_bounds__(HD) merge_kernel(MergeArgs a) {
    __shared__ float wt[mg::kMaxChunks], ls[mg::kMaxChunks], wmax[HD / 32];
    __shared__ float inv_l;
    const int r = blockIdx.x / a.n_head, head = blockIdx.x % a.n_head, d = threadIdx.x, lane = d & 31;
    const mg::Split sp = mg::split_of(a.pos[r], 0);
    const size_t at = ((size_t) r * a.n_head + head) * mg::kMaxChunks;
    const float* part = a.scratch + at * HD;
    const float* ml = a.scratch + mg::part_ml(a.rows, a.n_head) + 2 * at;
    const float gt = a.gate[((size_t) r * a.n_head + head) * HD + d];
    float pv[mg::kMaxChunks];
#pragma unroll
    for (int c = 0; c < mg::kMaxChunks; ++c) pv[c] = c < sp.chunks ? part[(size_t) c * HD + d] : 0.f;
    float m = -INFINITY;
    if (d < mg::kMaxChunks && d < sp.chunks) {
        const float2 v = *reinterpret_cast<const float2*>(ml + 2 * d);
        m = v.x;
        ls[d] = v.y;
    }
    float M = m;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    if (lane == 0) wmax[d >> 5] = M;
    __syncthreads();
    M = wmax[0];
#pragma unroll
    for (int w = 1; w < HD / 32; ++w) M = fmaxf(M, wmax[w]);
    if (d < mg::kMaxChunks && d < sp.chunks) wt[d] = expf(m - M);
    __syncthreads();
    if (d == 0) {
        float L = 0.f;
        for (int c = 0; c < sp.chunks; ++c) L += ls[c] * wt[c];
        inv_l = 1.0f / L;
    }
    __syncthreads();
    float A = 0.f;
#pragma unroll
    for (int c = 0; c < mg::kMaxChunks; ++c)
        if (c < sp.chunks) A += pv[c] * wt[c];
    const float o = A * inv_l * (1.0f / (1.0f + expf(-gt)));
    a.act[((size_t) r * a.n_head + head) * HD + d] = bk::bf16_from_f32(o);
}

// dst[i] = pat[(i + shift) % pn]: a buffer filled with a pattern's words
__global__ void fill_kernel(uint32_t* dst, size_t n, const uint32_t* pat, uint32_t pn, uint32_t shift) {
    const size_t step = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) dst[i] = pat[(i + shift) % pn];
}

// ---- host
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(v.size() * sizeof(T), 16)));
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
T* dev(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(n * sizeof(T), 16)));
    return d;
}

// The prototype's variants in the table's order.
constexpr int kVariants = 4;
const char* const kVariantName[kVariants] = {"quark T, RG 1", "quark T, RG 4", "quark F, RG 1", "quark F, RG 4"};
constexpr int kVariantRg[kVariants] = {1, 4, 1, 4};
constexpr bool kVariantFrag[kVariants] = {false, false, true, true};

template <int RG, bool FRAG>
void launch_quark(const QArgs& a, int64_t keys) {
    const auto kernel = quark_kernel<RG, FRAG>;
    const int smem = quark_smem(FRAG);
    ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    const int gps = (a.rps + RG - 1) / RG;
    const dim3 grid((unsigned) mg::chunk_bound(keys), (unsigned) (a.rows / a.rps * gps * a.n_kv));
    kernel<<<grid, RG * 32, smem>>>(a);
}
// The prototype's attention: the chunks, then their merge into `act`.
void quark_attn(int variant, const QArgs& a, int64_t keys, const float* gate, uint16_t* act) {
    if (variant == 0) launch_quark<1, false>(a, keys);
    else if (variant == 1) launch_quark<4, false>(a, keys);
    else if (variant == 2) launch_quark<1, true>(a, keys);
    else launch_quark<4, true>(a, keys);
    MergeArgs m;
    m.pos = a.pos, m.gate = gate, m.scratch = a.out, m.act = act, m.rows = a.rows, m.n_head = a.n_head;
    merge_kernel<<<(unsigned) (a.rows * a.n_head), HD>>>(m);
}

// ---- the format on the host: a block's value from its definition (seal_codec.hpp's window and decode_value at this row
// width), with the device's two roundings
uint32_t window(const uint8_t* code, int d, int b) {
    const int nbits = HD * b, start = b * d;
    uint32_t w = 0;
    for (int k = 0; k < kWindow; ++k) {
        const int p = (start + k) % nbits;
        w |= ((uint32_t) (code[p >> 3] >> (p & 7)) & 1u) << k;
    }
    return w;
}
float decode_value(const uint8_t* block, int b, const float* cb, int row, int d) {
    const int cbn = code_bytes(b);
    const uint8_t* rec = block + kBlock * cbn + kBlock * 2;
    uint16_t msc, sc;
    std::memcpy(&msc, rec + HD / 2, 2);
    std::memcpy(&sc, block + kBlock * cbn + row * 2, 2);
    const int u = (d & 1) ? rec[d >> 1] >> 4 : rec[d >> 1] & 15;
    const float mu = bk::f32_from_bf16(msc) * (float) (u - 8);
    return std::fma(bk::f32_from_bf16(sc), cb[window(block + row * cbn, d, b)], mu);
}
uint16_t half_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// A table of the codebook's level (a standard deviation of 2) and grid (steps of 1/32).
std::vector<float> make_codebook() {
    std::mt19937 g(1024);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> cb(kCodebook);
    for (float& x : cb) x = std::round(std::max(-8.f, std::min(8.f, nd(g))) * 32.f) / 32.f;
    return cb;
}
// One head's block of `b` bits: any code and mean bits, scales in range, no patches.
void random_block(uint8_t* blk, int b, std::mt19937& g) {
    const int cbn = code_bytes(b);
    for (int i = 0; i < kBlock * cbn; ++i) blk[i] = (uint8_t) g();
    uint8_t* sc = blk + kBlock * cbn;
    for (int t = 0; t < kBlock; ++t) {
        const uint16_t v = bk::bf16_from_f32(0.3f + 0.4f * (float) (g() % 1024) / 1024.f);
        std::memcpy(sc + 2 * t, &v, 2);
    }
    uint8_t* rec = sc + kBlock * 2;
    for (int i = 0; i < HD / 2; ++i) rec[i] = (uint8_t) g();
    const uint16_t m = bk::bf16_from_f32(0.02f);
    std::memcpy(rec + HD / 2, &m, 2);
    std::memset(rec + HD / 2 + 2, 0, kRecord - HD / 2 - 2);
}
std::vector<uint8_t> random_store(int blocks, std::mt19937& g) {
    std::vector<uint8_t> s((size_t) blocks * kStoreBlock);
    for (int i = 0; i < blocks; ++i)
        for (int h = 0; h < KV; ++h) {
            random_block(&s[(size_t) i * kStoreBlock + (size_t) h * kKeyBlock], kKeyBits, g);
            random_block(&s[(size_t) i * kStoreBlock + (size_t) KV * kKeyBlock + (size_t) h * kValBlock], kValBits, g);
        }
    return s;
}
// `cells` fp16 cells [n_kv][hd] of normal values, as bytes.
std::vector<uint8_t> random_f16(int cells, float scale, std::mt19937& g) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<uint8_t> o((size_t) cells * KV * HD * 2);
    for (size_t i = 0; i < o.size(); i += 2) {
        const uint16_t u = half_bits(nd(g));
        std::memcpy(&o[i], &u, 2);
    }
    return o;
}

// ---- the check: the prototype against attn_decode over the fp16 cache each row sees (the decoded values in it)
bool check(const std::vector<float>& cb, const float* dcb) {
    constexpr int segs = 4, rps = 5, rows = segs * rps;
    // a segment inside the sink; one whose rows' sealed ends differ at the first block; a plain one; one whose rows'
    // sealed ends differ and whose ring has wrapped
    const int p0[segs] = {100, 350, 3000, 4878};
    constexpr int64_t bound = 8192;
    std::mt19937 g(20261220);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t on = (size_t) rows * H * HD;
    std::vector<float> q(on), gate(on);
    for (float& x : q) x = nd(g) * 0.25f;
    for (float& x : gate) x = nd(g);
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = p0[r / rps] + r % rps;
    float *dq = up(q), *dg = up(gate), *scr = dev<float>(mg::attn_scratch_floats(rows, H, HD));
    int32_t* dp = up(pos);
    uint16_t *ref = dev<uint16_t>(on), *act = dev<uint16_t>(on);
    std::vector<void*> held = {dq, dg, scr, dp, ref, act};

    QArgs a;
    a.q = dq, a.pos = dp, a.out = scr, a.codebook = dcb, a.rows = rows, a.rps = rps;
    mg::Attn b;
    b.ld_gate = (int64_t) H * HD;
    b.sh.n_head = H, b.sh.n_kv = KV, b.sh.rot = 0, b.sh.window = 0;
    b.kv_type = mg::KvType::F16;
    b.max_keys = bound;
    b.scratch = scr;
    for (int s = 0; s < segs; ++s) {
        const int cap = p0[s] + rps;
        const int blocks = std::max(1, (sealed_end(cap - 1, kSink, kLag) - kSink) / kBlock);
        const std::vector<uint8_t> store = random_store(blocks, g);
        const std::vector<uint8_t> dk = random_f16(kSink + kRing, 0.5f, g), dv = random_f16(kSink + kRing, 0.5f, g);
        uint8_t *ddk = up(dk), *ddv = up(dv), *dst = up(store);
        held.insert(held.end(), {(void*) ddk, (void*) ddv, (void*) dst});
        a.seg[s].k = reinterpret_cast<const __half*>(ddk), a.seg[s].v = reinterpret_cast<const __half*>(ddv), a.seg[s].store = dst;
        uint16_t *vk = nullptr, *vv = nullptr;
        for (int j = 0; j < rps; ++j) {
            const int r = s * rps + j, S = sealed_end(pos[r], kSink, kLag);
            if (j == 0 || S != sealed_end(pos[r - 1], kSink, kLag)) {   // the cache as a row whose sealed end is S reads it
                std::vector<uint16_t> hk((size_t) cap * KV * HD), hv(hk.size());
                for (int c = 0; c < cap; ++c)
                    for (int h = 0; h < KV; ++h)
                        for (int d = 0; d < HD; ++d) {
                            const size_t at = ((size_t) c * KV + h) * HD + d;
                            if (c < kSink || c >= S) {
                                const size_t from = (((size_t) dense_cell(c, kSink, kRing) * KV + h) * HD + d) * 2;
                                std::memcpy(&hk[at], &dk[from], 2);
                                std::memcpy(&hv[at], &dv[from], 2);
                            } else {
                                const uint8_t* blk = &store[(size_t) ((c - kSink) / kBlock) * kStoreBlock];
                                const int row = (c - kSink) % kBlock;
                                hk[at] = half_bits(decode_value(blk + (size_t) h * kKeyBlock, kKeyBits, cb.data(), row, d));
                                hv[at] = half_bits(decode_value(blk + (size_t) KV * kKeyBlock + (size_t) h * kValBlock, kValBits, cb.data(), row, d));
                            }
                        }
                vk = up(hk), vv = up(hv);
                held.insert(held.end(), {(void*) vk, (void*) vv});
            }
            mg::Attn o = b;
            o.q = dq + (size_t) r * H * HD, o.pos = dp + r, o.gate = dg + (size_t) r * H * HD;
            o.act = ref + (size_t) r * H * HD;
            o.kv.c[0].k = vk, o.kv.c[0].v = vv, o.kv.c[0].cap = cap;
            mg::attn_decode(o, 1, nullptr);
        }
    }
    ck(cudaDeviceSynchronize());
    std::vector<uint16_t> want(on), got(on);
    ck(cudaMemcpy(want.data(), ref, on * 2, cudaMemcpyDeviceToHost));
    bool all = true;
    std::printf("check: %d rows of %d segments at positions %d, %d, %d, %d (+0..%d), against attn_decode over the decoded fp16 values\n",
                rows, segs, p0[0], p0[1], p0[2], p0[3], rps - 1);
    for (int v = 0; v < kVariants; ++v) {
        ck(cudaMemset(act, 0xFF, on * 2));
        quark_attn(v, a, bound, dg, act);
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(got.data(), act, on * 2, cudaMemcpyDeviceToHost));
        double worst = 0, top = 0;
        size_t differ = 0;
        for (size_t i = 0; i < on; ++i) {
            const double w = bk::f32_from_bf16(want[i]), e = std::fabs((double) bk::f32_from_bf16(got[i]) - w);
            differ += want[i] != got[i];
            top = std::max(top, std::fabs(w));
            if (!(e <= worst)) worst = e;   // a NaN is kept
        }
        const bool ok = worst <= 2e-3;
        all &= ok;
        std::printf("%s %-14s max abs error %.3g (largest output %.3g), %zu of %zu values differ in bits\n", ok ? "ok  " : "FAIL",
                    kVariantName[v], worst, top, differ, on);
    }
    for (void* p : held) cudaFree(p);
    return all;
}

// ---- the table
// Buffers of `bytes` each, as many of `want` as the free memory holds (index i then takes buffer i % size), each filled
// with the pattern (whole `unit`-byte cells) at its own shift.
struct Pool {
    std::vector<uint8_t*> p;
    int want = 0;
    size_t bytes = 0;
    uint8_t* at(int i) const { return p[(size_t) i % p.size()]; }
    void release() {
        for (uint8_t* x : p) cudaFree(x);
        p.clear();
    }
};
Pool make_pool(int want, size_t bytes, const std::vector<uint8_t>& pat, size_t unit, int multiple = 1) {
    Pool o;
    o.want = want, o.bytes = bytes;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b));
    const size_t keep = (size_t) 3 << 29;   // left free
    size_t n = free_b > keep ? (free_b - keep) / bytes : 0;
    n = std::min<size_t>(n, (size_t) want) / multiple * multiple;
    uint32_t* dpat = reinterpret_cast<uint32_t*>(up(pat));
    const uint32_t pn = (uint32_t) (pat.size() / 4), cells = (uint32_t) (pat.size() / unit);
    for (size_t i = 0; i < n; ++i) {
        uint8_t* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) break;
        o.p.push_back(d);
        fill_kernel<<<1024, 256>>>(reinterpret_cast<uint32_t*>(d), bytes / 4, dpat, pn, (uint32_t) ((i * 37 % cells) * (unit / 4)));
    }
    (void) cudaGetLastError();   // a refused buffer ends the pool, it is not an error
    while (o.p.size() % multiple) {
        cudaFree(o.p.back());
        o.p.pop_back();
    }
    ck(cudaDeviceSynchronize());
    cudaFree(dpat);
    return o;
}

struct Stat {
    double med = 0, lo = 0, hi = 0;
};
template <class F>
Stat time_passes(int runs, F&& pass) {
    for (int i = 0; i < 3; ++i) pass();
    ck(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        pass();
        ck(cudaDeviceSynchronize());
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    ck(cudaGetLastError());
    std::sort(ms.begin(), ms.end());
    Stat s;
    s.lo = ms.front(), s.hi = ms.back();
    s.med = ms.size() % 2 ? ms[ms.size() / 2] : 0.5 * (ms[ms.size() / 2 - 1] + ms[ms.size() / 2]);
    return s;
}

struct Device {
    int sms = 0;
    size_t smem_sm = 0;
    int threads_sm = 0;
};
// A line of the table. `blocks`: the blocks an SM holds at most by shared memory and threads (registers not counted).
void line(const Device& dv, int64_t keys, int rows, const char* name, const Stat& s, int smem, int threads, const Pool& kv, int per) {
    const int by_smem = (int) (dv.smem_sm / (size_t) smem), by_threads = dv.threads_sm / threads;
    std::printf("%7lld %4d  %-22s %9.3f %9.3f %9.3f  %6d %7d %9d  %8.2f  %3zu/%d\n", (long long) keys, rows, name, s.med, s.lo, s.hi, smem,
                threads, std::min(by_smem, by_threads), (double) kv.bytes * per * kLayers * kSegs / (double) (1ull << 30),
                kv.p.size() / per, kv.want / per);
    std::fflush(stdout);
}
void missing(int64_t keys, int rows, const char* name) {
    std::printf("%7lld %4d  %-22s not run: no memory for its cache\n", (long long) keys, rows, name);
    std::fflush(stdout);
}

void bench(const Device& dv, int64_t keys, int rps, int runs, const float* dcb) {
    const int rows = kSegs * rps;
    const size_t on = (size_t) rows * H * HD;
    std::mt19937 g((unsigned) (keys + rps));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q(on), gate(on);
    for (float& x : q) x = nd(g) * 0.25f;
    for (float& x : gate) x = nd(g);
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = (int32_t) (keys - rps + r % rps);   // a segment's rows end at the last key
    float *dq = up(q), *dg = up(gate), *scr = dev<float>(mg::attn_scratch_floats(rows, H, HD));
    int32_t* dp = up(pos);
    uint16_t* act = dev<uint16_t>(on);
    const int want = kLayers * kSegs;
    double best = 0, base_i8 = 0, base_n4 = 0;

    // attn_decode over a batch window's segments, each layer's caches its own; with several rows a segment, its rows
    // sharing their key tiles (four a block, `smem4` each) and then, for the A/B, every row reading its own
    const auto baseline = [&](mg::KvType type, const char* name, const std::vector<uint8_t>& pat, int smem, int smem4) -> double {
        const int64_t cell = mg::kv_cell_bytes(type, KV, HD);
        Pool kv = make_pool(2 * want, (size_t) keys * (size_t) cell, pat, (size_t) cell, 2);
        if (kv.p.empty()) {
            missing(keys, rows, name);
            return 0;
        }
        std::vector<mg::Attn> layers(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            mg::Attn& a = layers[l];
            a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = (int64_t) H * HD;
            a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = 0;
            a.kv_type = type;
            a.max_keys = keys;
            a.scratch = scr;
            a.act = act;
            a.kv.at.n = kSegs;
            for (int s = 0; s <= kSegs; ++s) a.kv.at.row0[s] = s * rps;
            for (int s = 0; s < kSegs; ++s) {
                mg::SegKv& c = a.kv.c[s];
                c.k = kv.at(2 * (l * kSegs + s)), c.v = kv.at(2 * (l * kSegs + s) + 1), c.cap = keys;
                c.cs = c.vcs = type == mg::KvType::F16 ? 0 : cell;
            }
        }
        const auto pass = [&] {
            for (int l = 0; l < kLayers; ++l) mg::attn_decode(layers[l], rows, nullptr);
        };
        const Stat st = time_passes(runs, pass);
        line(dv, keys, rows, name, st, rps > 1 ? smem4 : smem, rps > 1 ? 128 : 32, kv, 2);
        if (rps > 1) {
            for (mg::Attn& a : layers) a.per_row = true;
            const std::string own = std::string(name) + " RG1";
            line(dv, keys, rows, own.c_str(), time_passes(runs, pass), smem, 32, kv, 2);
        }
        kv.release();
        return st.med;
    };
    // the prototype's layers over `dense` (keys and values a (layer, segment)) and `store`
    const auto proto = [&](int variant, const char* name, const Pool& dense, const Pool* store, int ring, int lag) -> double {
        std::vector<QArgs> layers(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            QArgs& a = layers[l];
            a.q = dq, a.pos = dp, a.out = scr, a.codebook = dcb, a.rows = rows, a.rps = rps, a.ring = ring, a.lag = lag;
            for (int s = 0; s < kSegs; ++s) {
                a.seg[s].k = reinterpret_cast<const __half*>(dense.at(2 * (l * kSegs + s)));
                a.seg[s].v = reinterpret_cast<const __half*>(dense.at(2 * (l * kSegs + s) + 1));
                a.seg[s].store = store ? store->at(l * kSegs + s) : nullptr;
            }
        }
        const Stat st = time_passes(runs, [&] {
            for (int l = 0; l < kLayers; ++l) quark_attn(variant, layers[l], keys, dg, act);
        });
        line(dv, keys, rows, name, st, quark_smem(kVariantFrag[variant]), kVariantRg[variant] * 32, store ? *store : dense, store ? 1 : 2);
        return st.med;
    };

    std::mt19937 pg(7);
    const std::vector<uint8_t> f16 = random_f16(257, 0.5f, pg);
    baseline(mg::KvType::F16, "attn_decode fp16", f16, kSmemF16, kSmemF16);
    {   // the prototype with nothing sealed, over the same fp16 caches: what the copied tile loop itself costs
        Pool kv = make_pool(2 * want, (size_t) keys * KV * HD * 2, f16, (size_t) KV * HD * 2, 2);
        if (kv.p.empty()) missing(keys, rows, "prototype fp16, RG 1");
        else proto(0, "prototype fp16, RG 1", kv, nullptr, (int) keys - kSink, 1 << 30);
        kv.release();
    }
    {
        const int64_t cell = mg::kv_cell_bytes(mg::KvType::I8, KV, HD);
        std::vector<uint8_t> pat((size_t) 257 * cell, 0);
        const uint16_t sc = half_bits(0.01f);
        for (int c = 0; c < 257; ++c) {
            uint8_t* x = &pat[(size_t) c * cell];
            for (int i = 0; i < KV * HD; ++i) x[i] = (uint8_t) pg();
            for (int i = 0; i < KV * (HD / mg::kKvGroup); ++i) std::memcpy(x + KV * HD + 2 * i, &sc, 2);
        }
        base_i8 = baseline(mg::KvType::I8, "attn_decode int8", pat, kSmemI8, kSmemN4);
    }
    {
        const int64_t cell = mg::kv_cell_bytes(mg::KvType::N4, KV, HD);
        std::vector<uint8_t> pat((size_t) 257 * cell, 0);
        for (int c = 0; c < 257; ++c) {
            uint8_t* x = &pat[(size_t) c * cell];
            for (int i = 0; i < KV * HD / 2; ++i) x[i] = (uint8_t) pg();
            for (int i = 0; i < KV * (HD / mg::kKvGroup4); ++i) x[KV * HD / 2 + i] = (uint8_t) (0x28u | (pg() & 7u));   // E4M3 in [0.25, 0.5)
        }
        base_n4 = baseline(mg::KvType::N4, "attn_decode nvfp4", pat, kSmemN4, kSmemN4);
    }
    {
        const size_t blocks = (size_t) (keys - kSink) / kBlock + 1;
        Pool store = make_pool(want, blocks * kStoreBlock, random_store(64, pg), kStoreBlock);
        Pool dense = make_pool(2 * want, (size_t) (kSink + kRing) * KV * HD * 2, f16, (size_t) KV * HD * 2, 2);
        for (int v = 0; v < kVariants; ++v) {
            if (store.p.empty() || dense.p.empty()) {
                missing(keys, rows, kVariantName[v]);
                continue;
            }
            const double ms = proto(v, kVariantName[v], dense, &store, kRing, kLag);
            if (best == 0 || ms < best) best = ms;
        }
        store.release(), dense.release();
    }
    if (best > 0 && base_n4 > 0 && base_i8 > 0)
        std::printf("%7lld %4d  best quark / nvfp4 = %.3f, best quark / int8 = %.3f\n\n", (long long) keys, rows, best / base_n4, best / base_i8);
    for (void* p : {(void*) dq, (void*) dg, (void*) scr, (void*) dp, (void*) act}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    bool only_check = false;
    int runs = 20;
    std::vector<int64_t> keys = {100000, 180000, 262144};   // 262144: the 12 x 256K target
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--check") only_check = true;
        else if (arg == "--runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
        else if (arg == "--keys" && i + 1 < argc) keys = {std::max<int64_t>(kSink + kRing, std::atoll(argv[++i]) / kBlock * kBlock)};
        else {
            std::printf("usage: museglimmer_kv_quark_bench [--check] [--runs N] [--keys N]\n");
            return 2;
        }
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    int device = 0, sms = 0;
    ck(cudaGetDevice(&device));
    ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, device));
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b));
    Device dv;
    dv.sms = sms, dv.smem_sm = prop.sharedMemPerMultiprocessor, dv.threads_sm = prop.maxThreadsPerMultiProcessor;
    std::printf("device: %s\n", prop.name);
    std::printf("cudaDevAttrMultiProcessorCount: %d\n", sms);
    std::printf("shared memory per SM: %zu B, threads per SM: %d, L2: %d B, memory free / total: %.2f / %.2f GiB\n", dv.smem_sm, dv.threads_sm,
                prop.l2CacheSize, (double) free_b / (double) (1ull << 30), (double) total_b / (double) (1ull << 30));
    std::printf("shared memory per block: attn_decode fp16 %d B, int8 %d B, nvfp4 %d B; quark T %d B, quark F %d B\n", kSmemF16, kSmemI8,
                kSmemN4, quark_smem(false), quark_smem(true));
    std::printf("coded cache: %d B a position a layer (fp16 %d, int8 %lld, nvfp4 %lld), sink %d, ring %d, lag %d\n\n", kStoreBlock / kBlock,
                2 * KV * HD * 2, (long long) (2 * mg::kv_cell_bytes(mg::KvType::I8, KV, HD)),
                (long long) (2 * mg::kv_cell_bytes(mg::KvType::N4, KV, HD)), kSink, kRing, kLag);

    const std::vector<float> cb = make_codebook();
    float* dcb = up(cb);
    const bool ok = check(cb, dcb);
    std::printf("museglimmer kv quark check: %s\n\n", ok ? "ok" : "FAILED");
    if (!only_check) {
        std::printf("%d heads, %d key/value heads, head width %d, %d segments, %d layers a pass; ms a pass, %d passes after 3\n", H, KV, HD, kSegs,
                    kLayers, runs);
        std::printf("   keys rows  kernel                    median       min       max  smem B threads blocks/SM  KV GiB  distinct caches\n");
        for (int64_t k : keys)
            for (int rps : {1, 5}) bench(dv, k, rps, runs, dcb);
    }
    cudaFree(dcb);
    return ok ? 0 : 1;
}
