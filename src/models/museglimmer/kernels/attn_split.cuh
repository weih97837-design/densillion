// src/models/museglimmer/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu): in
// chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each chunk's
// unnormalized output per query head goes to the scratch [row][head][chunk][hd], its (max, sum) after those of every row of
// the call ([row][head][chunk][2] at part_ml), merged by attn.cu. A warp's stores fill whole 32-byte sectors.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kMaxChunks = 64;     // chunks a row's keys split into at most
constexpr int kMinChunk = 16;      // keys a chunk holds at least

// Where a call of `rows` rows keeps its chunks' (max, sum) pairs in the scratch, in floats.
__host__ __device__ __forceinline__ size_t part_ml(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * kHeadDim; }

// A row's split: its first key and key count, its chunk length and count, from its own position only.
struct Split {
    int64_t lo, n;
    int64_t len;
    int chunks;
};
__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n) {
    const int64_t len = (n + kMaxChunks - 1) / kMaxChunks;
    return len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
}
// The most chunks any row of at most n keys splits into (a launch's grid; chunk_len is not monotonic in n).
inline int64_t chunk_bound(int64_t n) {
    const int64_t b = (n + kMinChunk - 1) / kMinChunk;
    return b < kMaxChunks ? b : kMaxChunks;
}
__device__ __forceinline__ Split split_of(int pos, int window) {
    Split s;
    s.lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    s.n = pos - s.lo + 1;
    s.len = chunk_len(s.n);
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

// A launch's row groups (attn_mma.cu): the rows of each segment in order, from its first, in groups of `rg` (its last
// group shorter), the segments in order; at.n = 0: the call's rows are one segment. A group's rows are consecutive
// positions of one conversation, so its blocks stage a key tile once for all of them.
struct RowGroup {
    int r0 = 0, n = 0, seg = 0;   // its first row, its rows (0: past the last group), its segment
};
__host__ __device__ __forceinline__ RowGroup row_group(const basalt::kernels::WindowSegs& at, int rows, int rg, int gi) {
    RowGroup o;
    const int segs = at.n > 0 ? at.n : 1;
    for (int s = 0; s < segs; ++s) {
        const int b = at.n > 0 ? at.row0[s] : 0, e = at.n > 0 ? at.row0[s + 1] : rows;
        const int ng = e > b ? (e - b + rg - 1) / rg : 0;
        if (gi < ng) {
            o.r0 = b + gi * rg;
            o.n = e - o.r0 < rg ? e - o.r0 : rg;
            o.seg = s;
            return o;
        }
        gi -= ng;
    }
    return o;
}
// The groups of a launch (its grid's rows), and the most rows one segment of it holds.
inline int row_groups(const basalt::kernels::WindowSegs& at, int rows, int rg) {
    if (at.n == 0) return (rows + rg - 1) / rg;
    int n = 0;
    for (int s = 0; s < at.n; ++s)
        if (at.row0[s + 1] > at.row0[s]) n += (at.row0[s + 1] - at.row0[s] + rg - 1) / rg;
    return n;
}
inline int seg_rows_max(const basalt::kernels::WindowSegs& at, int rows) {
    if (at.n == 0) return rows;
    int m = 0;
    for (int s = 0; s < at.n; ++s) m = at.row0[s + 1] - at.row0[s] > m ? at.row0[s + 1] - at.row0[s] : m;
    return m;
}

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch, on the tensor cores (attn_mma.cu).
void attn_chunks(const Attn& a, int rows, cudaStream_t st);

}  // namespace basalt::models::museglimmer
