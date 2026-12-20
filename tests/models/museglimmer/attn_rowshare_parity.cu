// tests/models/museglimmer/attn_rowshare_parity.cu - the decode attention's row sharing (attn_mma.cu: the rows of one
// segment staging each key tile once, attn_split.cuh row_group) against every row reading its own keys (Attn::per_row, the
// kernel's schedule before the sharing) and against every row alone in its own call: the same bits, for every cache
// format (fp16, E4M3, int8, NVFP4), over a window layer and a global layer, in batch windows of mixed segments and row
// counts (a call of a 12 x 5 batch split at 16 rows, single rows, one segment, a whole 12 x 5 batch) and in one
// conversation's windows. Exits 77 without a GPU.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim;
constexpr int64_t kCap = 8192;    // cells of a segment's caches: a window layer's ring, a global layer's context
constexpr int kPool = 16;         // distinct caches a format, segment s of a case taking cache s
constexpr int kMaxRows = 64;
int fails = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}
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
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// A cache of format t, every cell random and finite within the format (int8 and NVFP4 scales in a normal range).
std::vector<uint8_t> random_cache(mg::KvType t, std::mt19937& g) {
    const int64_t cb = mg::kv_cell_bytes(t, KV, HD);
    std::vector<uint8_t> c((size_t) (kCap * cb), 0);
    const auto unit = [&] { return (float) ((int) (g() % 2001) - 1000) / 400.f; };   // in [-2.5, 2.5]
    for (int64_t i = 0; i < kCap; ++i) {
        uint8_t* x = &c[(size_t) (i * cb)];
        if (t == mg::KvType::F16) {
            for (int j = 0; j < KV * HD; ++j) {
                const __half v = __float2half(unit());
                std::memcpy(x + 2 * j, &v, 2);
            }
        } else if (t == mg::KvType::F8) {
            for (int j = 0; j < KV * HD; ++j) x[j] = (uint8_t) __nv_cvt_float_to_fp8(unit() * 4.f, __NV_SATFINITE, __NV_E4M3);
        } else if (t == mg::KvType::I8) {
            for (int j = 0; j < KV * HD; ++j) x[j] = (uint8_t) g();
            for (int j = 0; j < KV * (HD / mg::kKvGroup); ++j) {
                const __half s = __float2half(0.004f + 0.00002f * (float) (g() % 1000));
                std::memcpy(x + KV * HD + 2 * j, &s, 2);
            }
        } else {
            for (int j = 0; j < KV * HD / 2; ++j) x[j] = (uint8_t) g();
            for (int j = 0; j < KV * (HD / mg::kKvGroup4); ++j) x[KV * HD / 2 + j] = (uint8_t) (0x28u | (g() & 7u));   // E4M3 in [0.25, 0.5)
        }
    }
    return c;
}

// A window: its segments' row counts and first positions; `solo`: one conversation's rows (one segment, at.n = 0).
struct Case {
    std::vector<int> rows, pos0;
    bool solo = false;
};

struct Pool {
    std::vector<mg::SegKv> c;
    std::vector<void*> held;
};
Pool make_pool(mg::KvType t, unsigned seed) {
    std::mt19937 g(seed);
    Pool p;
    const int64_t cb = mg::kv_cell_bytes(t, KV, HD);
    for (int s = 0; s < kPool; ++s) {
        mg::SegKv c;
        uint8_t* k = up(random_cache(t, g));
        uint8_t* v = up(random_cache(t, g));
        c.k = k, c.v = v, c.cap = kCap, c.cs = c.vcs = cb;
        p.c.push_back(c);
        p.held.push_back(k), p.held.push_back(v);
    }
    return p;
}

bool any_nan(const std::vector<uint16_t>& v) {
    for (uint16_t x : v)
        if ((x & 0x7fffu) > 0x7f80u) return true;
    return false;
}

void run(mg::KvType t, int window, const Pool& pool, const Case& cs, float* scr) {
    const int segs = (int) cs.rows.size();
    int rows = 0;
    for (int n : cs.rows) rows += n;
    if (rows > kMaxRows || segs > kPool || (cs.solo && segs != 1)) {
        check(false, "a case past the test's bounds");
        return;
    }
    std::mt19937 g((unsigned) (rows * 131 + segs * 7 + window + (int) t));
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t on = (size_t) rows * H * HD;
    std::vector<float> q(on), gate(on);
    for (float& x : q) x = nd(g) * 0.25f;
    for (float& x : gate) x = nd(g) * 2.f;
    std::vector<int32_t> pos(rows), seg_of(rows);
    std::string shape;
    for (int s = 0, r = 0; s < segs; ++s) {
        // a global layer's rows within its context; a window layer's odd segments past the ring's first lap
        int64_t p0 = window > 0 && (s & 1) ? cs.pos0[(size_t) s] + 3 * kCap + 5 : cs.pos0[(size_t) s];
        if (window == 0) p0 = std::min<int64_t>(p0, kCap - cs.rows[(size_t) s]);
        for (int j = 0; j < cs.rows[(size_t) s]; ++j, ++r) pos[(size_t) r] = (int32_t) (p0 + j), seg_of[(size_t) r] = s;
        shape += (s ? "," : "") + std::to_string(cs.rows[(size_t) s]) + "@" + std::to_string(p0);
    }
    float *dq = up(q), *dg = up(gate);
    int32_t* dp = up(pos);
    uint16_t *shared = nullptr, *per_row = nullptr, *alone = nullptr;
    ck(cudaMalloc(&shared, on * 2)), ck(cudaMalloc(&per_row, on * 2)), ck(cudaMalloc(&alone, on * 2));
    for (uint16_t* x : {shared, per_row, alone}) ck(cudaMemset(x, 0xFF, on * 2));   // a value not written stays NaN

    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = window > 0 ? 64 : 0, a.sh.window = window;
    a.kv_type = t;
    a.max_keys = window > 0 ? window : kCap;
    a.scratch = scr;
    if (!cs.solo) {
        a.kv.at.n = segs;
        a.kv.at.row0[0] = 0;
        for (int s = 0; s < segs; ++s) a.kv.at.row0[s + 1] = a.kv.at.row0[s] + cs.rows[(size_t) s];
    }
    for (int s = 0; s < segs; ++s) a.kv.c[s] = pool.c[(size_t) s];
    a.act = shared;
    mg::attn_decode(a, rows, nullptr);
    a.per_row = true;
    a.act = per_row;
    mg::attn_decode(a, rows, nullptr);
    for (int r = 0; r < rows; ++r) {   // each row alone, over its segment's caches
        mg::Attn o = a;
        o.per_row = false;
        o.q = dq + (size_t) r * H * HD, o.pos = dp + r, o.gate = dg + (size_t) r * H * HD, o.act = alone + (size_t) r * H * HD;
        o.kv = mg::KvSegs{};
        o.kv.c[0] = pool.c[(size_t) seg_of[(size_t) r]];
        mg::attn_decode(o, 1, nullptr);
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    const auto hs = down(shared, on), hp = down(per_row, on), h1 = down(alone, on);
    char what[256];
    std::snprintf(what, sizeof what, "%s window %d %s [%s]: shared == per row == alone", mg::kv_name(t), window,
                  cs.solo ? "solo" : "batch", shape.c_str());
    check(!any_nan(hs) && hs == hp && hs == h1, what);
    for (void* x : {(void*) dq, (void*) dg, (void*) dp, (void*) shared, (void*) per_row, (void*) alone}) cudaFree(x);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    // first positions near the split's edges: one key, a chunk's 16, 1024 keys (the chunk length grows past it), a window
    // (2048), a context's end
    const std::vector<int> P = {0, 13, 100, 1021, 2045, 3000, 4093, 5000, 6141, 7000, 8100, 50, 1500, 2040, 4500, 7777};
    const auto first = [&](int segs, int from) {
        std::vector<int> p;
        for (int s = 0; s < segs; ++s) p.push_back(P[(size_t) ((from + 5 * s) % (int) P.size())]);
        return p;
    };
    std::vector<Case> cases;
    // the calls of a 12 x 5 batch window split at 16 rows (session_forward.cpp attn_rows)
    const std::vector<std::vector<int>> calls = {{5, 5, 5, 1}, {4, 5, 5, 2}, {3, 5, 5, 3}, {2, 5, 5}};
    for (const std::vector<int>& r : calls) cases.push_back({r, first((int) r.size(), (int) cases.size()), false});
    cases.push_back({std::vector<int>(16, 1), first(16, 3), false});                  // single rows: a block a row
    cases.push_back({{16}, {4090}, false});                                           // one segment of a batch table
    cases.push_back({{7, 1, 8}, first(3, 1), false});
    cases.push_back({{1, 2, 3, 4, 6}, first(5, 2), false});
    cases.push_back({std::vector<int>(12, 5), first(12, 0), false});                  // a 12 x 5 batch in one call
    cases.push_back({{5}, {3000}, true});                                             // one conversation's windows
    cases.push_back({{16}, {0}, true});
    cases.push_back({{3}, {1021}, true});

    float* scr = nullptr;
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(kMaxRows, H, HD) * 4));
    unsigned seed = 1;
    for (mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        const Pool pool = make_pool(t, seed++);
        for (int window : {2048, 0})
            for (const Case& c : cases) run(t, window, pool, c, scr);
        for (void* x : pool.held) cudaFree(x);
    }
    cudaFree(scr);
    std::printf(fails ? "museglimmer attn row sharing parity: %d FAILED\n" : "museglimmer attn row sharing parity: ok\n", fails);
    return fails ? 1 : 0;
}
