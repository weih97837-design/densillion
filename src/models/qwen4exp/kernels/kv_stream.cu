// src/models/qwen4exp/kernels/kv_stream.cu - see include/basalt/models/qwen4exp/kernels/kv_stream.hpp.
#include "basalt/core/capture_gate.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/seal_codec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_stream: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block
// The sealed cache counts uses up to this: a block used again and again outlasts one a single call touched.  The
// streamed pools keep one reference bit (a plain second chance).
constexpr int SEALED_MAX_REF = 3;

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

// The INT8 pools' runs: codes, then the fp16 scales (host and device callers).
__host__ __device__ Runs runs_int8(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
    r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
    r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
    r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
    r.n = 4;
    return r;
}

// The K8V5 pools' runs: Q8_0 K blocks, then Q5_1 V blocks (host and device callers).
__host__ __device__ Runs runs_k8v5(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q80; r.dst[0] = (uint8_t*) slots.k_q80; r.len[0] = rows * (int) kv8_key_bytes((uint64_t) s.head_dim);
    r.src[1] = (const uint8_t*) host.v_q51; r.dst[1] = (uint8_t*) slots.v_q51; r.len[1] = rows * (int) kv8_value_bytes((uint64_t) s.head_dim);
    r.n = 2;
    return r;
}

// NVFP4 pool runs: packed K blocks, then packed V blocks (host and device callers).
__host__ __device__ Runs runs_q4(const QsaAttnPools& slots, const KvHostPools& host, const QsaShapes& s) {
    // (kv_q4_bytes_per_head is host-only; the same size from the block layout)
    const int bytes = (int) (s.n_head_kv * s.page_size) * (int) (s.head_dim / QK4_0) * (int) sizeof(block_q4_0);
    Runs r{};
    r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
    r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
    r.n = 2;
    return r;
}

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvK8V5) {
        r = runs_k8v5(slots, host, s);
    } else if (fmt == kKvQ4) {
        r = runs_q4(slots, host, s);
    } else if (fmt == kKvInt8) {
        r = runs_int8(slots, host, s);
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// One block's part of a map's resolve (RT threads): phase 1 over the ids `chunk`, `chunk + n_chunks`, ... (RT each) of
// the rows [0, n_q) of `ids`; the last of the map's `n_blocks` blocks to finish runs phases 2 and 3 on the lists the
// others filled. The miss list's order follows the order the threads find the misses, as it always has.
// A sealed cache: only the cells [first, limit) have blocks (block b holds cells first + b * page_size on), a slot
// counts up to `max_ref` uses, and the sweep covers the `n_live` slots in use (-1: all of them).
__device__ void resolve_part(const KvStreamMap& m, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                             int n_q, int cap, int page_size, int chunk, int n_chunks, int n_blocks, int first = 0,
                             int limit = 0x7fffffff, int max_ref = 1, int n_live = -1) {
    __shared__ int s_lookups, s_cut, s_last;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;   // read before this block arrives: only the last block moves it
    if (threadIdx.x == 0) s_lookups = 0;
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = chunk * RT + (int) threadIdx.x; i < width; i += n_chunks * RT) {
            const int cell = qi[i];
            if (cell < first || cell >= limit) continue;   // (a sealed cache: only the coded cells have blocks)
            const int b = (cell - first) / page_size;
            // ids are ascending: one lookup per block
            if (i > 0 && qi[i - 1] >= first && (qi[i - 1] - first) / page_size == b) continue;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                // one use a call (queries that share a block may race here: it only blurs the count)
                if (m.slot_stamp[sl] != epoch && m.slot_ref[sl] < max_ref) m.slot_ref[sl] += 1;
                m.slot_stamp[sl] = epoch;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&m.ctl[10], 1);
                if (idx < (int) m.n_slots) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // most threads see none: skip the shared atomic
    __threadfence();                                   // this thread's stamps and claims, before the block arrives
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_lookups > 0) atomicAdd(reinterpret_cast<unsigned long long*>(m.ctl + 4) + 1, (unsigned long long) s_lookups);
        s_last = atomicAdd(&m.ctl[12], 1) == n_blocks - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();   // the other blocks' stores are visible below; they are read past L1 (__ldcg)
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses a count as the hand passes it and is taken once it has none.
    const int raw_need = __ldcg(&m.ctl[10]), n = n_live >= 0 ? n_live : (int) m.n_slots;
    const int need = raw_need < n ? raw_need : n;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < (max_ref + 2) * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || __ldcg(&m.slot_ref[j]) == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            const int r = __ldcg(&m.slot_ref[j]);
            if (r > 0) m.slot_ref[j] = r - 1;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = __ldcg(&m.miss_block[k]);
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0 && m.page_table[old] == sl) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[2] += 1ull;
        m.ctl[10] = 0;   // ready for the next call
        m.ctl[12] = 0;
    }
}

// Grid (chunks, queries): block (c, q) walks chunk c of query q's ids.
__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    resolve_part(m, ids + (long long) blockIdx.y * cap, steps + (long long) blockIdx.y * kStepCount, 1, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) (gridDim.x * gridDim.y));
}

// Blocks blk, blk + nblk, ... of a copy: each copies one missed block's runs from the host copy into its slot, 16 B
// per thread.
__device__ void copy_misses(const KvStreamMap& m, const Runs& r, int blk, int nblk) {
    const int need = m.ctl[2];
    for (int k = blk; k < need; k += nblk) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void copy_kernel(KvStreamMap m, Runs r) {
    pdl_launch_dependents();
    pdl_wait();
    copy_misses(m, r, blockIdx.x, gridDim.x);
}

// The sealed cache's resolve: the blocks of the selected cells in [sink, *sealed), one block over all the rows.
__global__ void __launch_bounds__(RT) resolve_sealed_kernel(KvHostPools host, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int n_q, int cap,
                                                            int sink_cells) {
    pdl_launch_dependents();   // its copy starts early and waits
    pdl_wait();
    resolve_part(host.cache, ids, steps, n_q, cap, seal::BLOCK, 0, 1, 1, sink_cells, *host.sealed, SEALED_MAX_REF,
                 host.cache_live());
}

// The sealed cache's copy: block blk, blk + nblk, ... of the misses from the host store into their slots.
__device__ void copy_sealed(const KvHostPools& host, int blk, int nblk) {
    const KvStreamMap& m = host.cache;
    const int need = m.ctl[2];
    const int len = (int) host.store_stride;
    for (int k = blk; k < need; k += nblk) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        const uint4* src = reinterpret_cast<const uint4*>(host.store + b * len);
        uint8_t* at = host.cache_ext != nullptr && sl >= host.cache_floor
                          ? host.cache_ext + (sl - host.cache_floor) * len
                          : host.cache_pool + sl * len;
        uint4* dst = reinterpret_cast<uint4*>(at);
        for (int i = threadIdx.x; i < len / 16; i += blockDim.x) dst[i] = src[i];
    }
}

__global__ void copy_sealed_kernel(KvHostPools host) {
    pdl_wait();
    copy_sealed(host, blockIdx.x, gridDim.x);
}

// Grid (chunks, segments): block (c, j) walks chunk c of segment j's rows, which resolve into its slot's map. A segment
// without a slot or rows, or a resident slot (null map), does nothing. The segments name distinct slots, so no two
// segments touch one map.
__global__ void __launch_bounds__(RT) resolve_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ steps, int cap, int page_size) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const KvStreamMap m = t.slots[sg.slot].map;
    if (m.ctl == nullptr) return;
    resolve_part(m, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount, sg.len, cap, page_size,
                 (int) blockIdx.x, (int) gridDim.x, (int) gridDim.x);
}

// Grid (copy blocks, segments): segment blockIdx.y's misses into its slot's pool.
__global__ void copy_seg_kernel(QsaSegTable t, QsaShapes s) {
    pdl_launch_dependents();
    pdl_wait();
    const QsaSeg sg = t.segs[blockIdx.y];
    if (sg.slot < 0 || sg.len <= 0) return;
    const QsaSegSlot& sl = t.slots[sg.slot];
    if (sl.map.ctl == nullptr) return;
    const Runs r = sl.k_q80 != nullptr ? runs_k8v5(sl.pools(), sl.host, s)
                   : sl.k_q4 != nullptr ? runs_q4(sl.pools(), sl.host, s)
                                        : runs_int8(sl.pools(), sl.host, s);
    copy_misses(sl.map, r, blockIdx.x, gridDim.x);
}

// The sealed caches of a batch window: block j resolves segment j's selections in its slot's map; the copy kernel
// (grid (copy blocks, segments)) then fills the slots.  Both skip the same segments, so a copy never replays an
// earlier window's miss list.
__device__ bool sealed_seg(const QsaSegTable& t, int j, QsaSeg& sg) {
    sg = t.segs[j];
    return sg.slot >= 0 && sg.len > 0 && t.slots[sg.slot].host.quark != 0 &&
           t.slots[sg.slot].host.cache.page_table != nullptr;
}

__global__ void __launch_bounds__(RT) resolve_sealed_seg_kernel(QsaSegTable t, const int32_t* __restrict__ ids,
                                                                const int32_t* __restrict__ steps, int cap,
                                                                int page_size) {
    pdl_launch_dependents();   // its copy starts early and waits
    pdl_wait();
    QsaSeg sg;
    if (!sealed_seg(t, blockIdx.x, sg)) return;
    const KvHostPools& host = t.slots[sg.slot].host;
    resolve_part(host.cache, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount, sg.len, cap,
                 seal::BLOCK, 0, 1, 1, host.sink_blocks * page_size, *host.sealed, SEALED_MAX_REF, host.cache_live());
}

__global__ void copy_sealed_seg_kernel(QsaSegTable t) {
    pdl_wait();
    QsaSeg sg;
    if (!sealed_seg(t, blockIdx.y, sg)) return;
    copy_sealed(t.slots[sg.slot].host, blockIdx.x, gridDim.x);
}

// The selection trace (kv_trace_start): one record per resolve, its place taken from a device counter of int32 words.
struct KvTrace {
    int32_t* buf = nullptr;               ///< pinned host memory, device-mapped
    unsigned long long* used = nullptr;   ///< (1,) device
    unsigned long long cap = 0;           ///< words of `buf`
};

__device__ void trace_block(const KvTrace& t, const int32_t* page_table, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_q, int cap, int sealed, int sink_cells) {
    __shared__ unsigned long long s_at;
    const int n = n_q * cap;
    if (threadIdx.x == 0) s_at = atomicAdd(t.used, (unsigned long long) (4 + n));
    __syncthreads();
    if (s_at + 4 + n > t.cap) return;   // full: the dump ends at the last whole record
    int32_t* out = t.buf + s_at;
    if (threadIdx.x == 0) {
        out[0] = (int32_t) ((reinterpret_cast<unsigned long long>(page_table) >> 4) & 0x7fffffffull);
        out[1] = n;
        out[2] = sealed;
        out[3] = sink_cells;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int q = i / cap, k = i % cap;
        out[4 + i] = k < steps[q * kStepCount + kStepWidth] ? ids[(long long) q * cap + k] : -1;
    }
}

__global__ void trace_kernel(KvTrace t, KvHostPools host, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    trace_block(t, host.cache.page_table, ids, steps, n_q, cap, *host.sealed, host.sink_blocks * page_size);
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

__global__ void trace_seg_kernel(KvTrace t, QsaSegTable segs, const int32_t* __restrict__ ids,
                                 const int32_t* __restrict__ steps, int cap, int page_size) {
    QsaSeg sg;
    if (!sealed_seg(segs, blockIdx.x, sg)) return;
    const KvHostPools& host = segs.slots[sg.slot].host;
    trace_block(t, host.cache.page_table, ids + (long long) sg.first * cap, steps + (long long) sg.first * kStepCount,
                sg.len, cap, *host.sealed, host.sink_blocks * page_size);
}

KvTrace g_trace;
std::string g_trace_path;
unsigned long long g_trace_flushed = 0;   // words already in the file

}  // namespace

bool kv_trace_start(const char* path, int64_t mib) {
    if (g_trace.buf != nullptr || path == nullptr || *path == 0 || mib <= 0) return false;
    void* buf = nullptr;
    unsigned long long* used = nullptr;
    const size_t bytes = (size_t) mib << 20;
    if (cudaHostAlloc(&buf, bytes, cudaHostAllocMapped) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (cudaMalloc(&used, sizeof(*used)) != cudaSuccess || cudaMemset(used, 0, sizeof(*used)) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(buf);
        return false;
    }
    std::memset(buf, 0, bytes);
    g_trace_path = path;
    g_trace = {static_cast<int32_t*>(buf), used, (unsigned long long) (bytes / sizeof(int32_t))};
    return true;
}

void kv_trace_flush() {
    if (g_trace.buf == nullptr || basalt::core::device_sync() != cudaSuccess) return;
    unsigned long long used = 0;
    if (basalt::core::device_copy(&used, g_trace.used, sizeof(used), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    // whole records only: a record that found the buffer full left zeros (n = 0)
    unsigned long long end = g_trace_flushed;
    while (end + 4 <= g_trace.cap && end + 4 <= used) {
        const long long n = g_trace.buf[end + 1];
        if (n <= 0 || end + 4 + (unsigned long long) n > g_trace.cap) break;
        end += 4 + (unsigned long long) n;
    }
    if (end == g_trace_flushed) return;
    std::FILE* f = std::fopen(g_trace_path.c_str(), g_trace_flushed == 0 ? "wb" : "ab");
    if (f == nullptr) return;
    const size_t words = (size_t) (end - g_trace_flushed);
    if (std::fwrite(g_trace.buf + g_trace_flushed, sizeof(int32_t), words, f) == words) g_trace_flushed = end;
    std::fclose(f);
}

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvK8V5) return rows * kv_k8v5_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < kKvStreamMinSlots) {
        basalt::log::error("basalt", "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice", (long long) m.n_slots, RT);
        std::exit(1);
    }
    launch_pdl(resolve_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) n_q), dim3(RT), 0, (cudaStream_t) stream,
               m, ids, steps, (int) cap, (int) s.page_size);
    check("resolve");
    launch_pdl(copy_kernel, dim3(96), dim3(128), 0, (cudaStream_t) stream, m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream) {
    static_assert(kKvStreamMinSlots == RT, "a streamed slot's pool holds at least one sweep step");
    if (t.n_seg <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        basalt::log::error("basalt", "kv_stream: a block's scale run must be a multiple of 16 bytes");
        std::exit(1);
    }
    // the slots' pool sizes live in the device table: the caller holds every streamed slot to kKvStreamMinSlots
    launch_pdl(resolve_seg_kernel, dim3((unsigned) ((cap + RT - 1) / RT), (unsigned) t.n_seg), dim3(RT), 0,
               (cudaStream_t) stream, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve seg");
    launch_pdl(copy_seg_kernel, dim3(96, (unsigned) t.n_seg), dim3(128), 0, (cudaStream_t) stream, t, s);
    check("copy seg");
}

void kv_seal_cache_resolve(const KvHostPools& host, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                           const QsaShapes& s, void* stream) {
    if (n_q <= 0 || host.cache.page_table == nullptr) return;
    PdlScope pz(true);   // each resolve after the selection, its copy linked to it
    launch_pdl(resolve_sealed_kernel, dim3(1), dim3(RT), 0, (cudaStream_t) stream, host, ids, steps, (int) n_q, (int) cap,
               host.sink_blocks * (int) s.page_size);
    check("resolve sealed");
    if (g_trace.buf != nullptr) {
        trace_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(g_trace, host, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
        check("trace");
    }
    launch_pdl(copy_sealed_kernel, dim3(96), dim3(128), 0, (cudaStream_t) stream, host);   // (a host store's blocks lie end to end)
    check("copy sealed");
}

void kv_seal_cache_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                               const QsaShapes& s, void* stream) {
    if (t.n_seg <= 0) return;
    PdlScope pz(true);   // each resolve after the selection, its copy linked to it
    launch_pdl(resolve_sealed_seg_kernel, dim3(t.n_seg), dim3(RT), 0, (cudaStream_t) stream, t, ids, steps, (int) cap, (int) s.page_size);
    check("resolve sealed seg");
    if (g_trace.buf != nullptr) {
        trace_seg_kernel<<<t.n_seg, RT, 0, (cudaStream_t) stream>>>(g_trace, t, ids, steps, (int) cap, (int) s.page_size);
        check("trace seg");
    }
    launch_pdl(copy_sealed_seg_kernel, dim3(96, (unsigned) t.n_seg), dim3(128), 0, (cudaStream_t) stream, t);
    check("copy sealed seg");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);   // src: the host copy, dst: the ring
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync((void*) (r.src[a] + b * r.len[a]), r.dst[a] + sl * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring save");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || basalt::core::device_copy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace basalt::kernels
