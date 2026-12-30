// tests/models/museglimmer/glue_parity.cu - Muse Glimmer's glue kernels (add_norm, add_norm_pack, ffn_end), the decode
// attention's merge against plain references (a thread per value walking the row in a loop, thread 0 walking the chunks),
// and the head's product with its softcap epilogue against the stored product under the cap kernel and the double
// reference: the same bits, at window widths and at a prompt chunk's rows.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kRef = 256, kRefEnd = 1024;

template <int T>
__device__ float ref_block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}
template <int T>
__device__ float ref_inv_rms(const float* x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(ref_block_sum<T>(ss) / (float) width + eps);
}
__global__ void ref_add_norm(float* x, const float* y, const float* w, float eps, int width) {
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    const float inv = ref_inv_rms<kRef>(yr, width, eps);
    for (int i = threadIdx.x; i < width; i += kRef) x[(size_t) r * width + i] += yr[i] * inv * w[i];
}
__global__ void ref_ffn_end(mg::FfnEnd f, int width) {
    extern __shared__ float b[];
    const int r = blockIdx.x;
    const float* mlp = f.mlp + (size_t) r * width;
    const float ip = ref_inv_rms<kRefEnd>(mlp, width, f.eps_post);
    float* x = f.x + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = x[i] + mlp[i] * ip * f.n_post[i];
        x[i] = v;
        b[i] = v;
        ss += v * v;
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(ref_block_sum<kRefEnd>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kRefEnd) {
        const float v = b[i] * in * f.next_w[i];
        if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + i] = basalt::kernels::bf16_from_f32(v);
        if (f.xn) f.xn[(size_t) r * width + i] = v;
    }
}
// the merge as thread 0 walking the chunks (kMaxChunks 64, chunk_len as attn_split.cuh)
constexpr int kChunks = 64;
__global__ void ref_merge(const float* scratch, const int32_t* pos, const float* gate, int64_t ld_gate, int n_head, int window,
                          uint16_t* act) {
    __shared__ float wt[kChunks];
    __shared__ float inv_l;
    constexpr int hd = mg::kHeadDim;
    const int r = blockIdx.x / n_head, head = blockIdx.x % n_head;
    const int p = pos[r];
    const int64_t lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0, n = p - lo + 1;
    int64_t len = (n + kChunks - 1) / kChunks;
    len = len < 16 ? 16 : (len + 31) / 32 * 32;
    const int chunks = (int) ((n + len - 1) / len);
    // a chunk's output at [row][head][chunk][hd], its (max, sum) after every row's ([row][head][chunk][2])
    const int rows = (int) gridDim.x / n_head;
    const float* part = scratch + ((size_t) r * n_head + head) * kChunks * hd;
    const float* ml = scratch + (size_t) rows * n_head * kChunks * hd + ((size_t) r * n_head + head) * kChunks * 2;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < chunks; ++c) M = fmaxf(M, ml[2 * c]);
        float L = 0.f;
        for (int c = 0; c < chunks; ++c) {
            wt[c] = expf(ml[2 * c] - M);
            L += ml[2 * c + 1] * wt[c];
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int c = 0; c < chunks; ++c) A += part[(size_t) c * hd + d] * wt[c];
        const float gt = gate[(size_t) r * ld_gate + (size_t) head * hd + d];
        act[((size_t) r * n_head + head) * hd + d] = basalt::kernels::bf16_from_f32(A * inv_l * (1.0f / (1.0f + expf(-gt))));
    }
}

int fails = 0;
void ok(const char* what, int rows, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    if (std::memcmp(x.data(), y.data(), bytes) != 0) {
        size_t i = 0;
        while (x[i] == y[i]) ++i;
        std::printf("FAIL %s rows %d: byte %zu differs\n", what, rows, i);
        ++fails;
    }
}
template <class T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T>
T* zeros(size_t n) {
    T* d = nullptr;
    cudaMalloc(&d, n * sizeof(T));
    cudaMemset(d, 0, n * sizeof(T));
    return d;
}
std::vector<float> rnd(size_t n, std::mt19937& g, float sd, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (float& f : v) f = nd(g);
    return v;
}

void glue(int rows, std::mt19937& g) {
    constexpr int E = 6656;
    const size_t n = (size_t) rows * E;
    const std::vector<float> x0 = rnd(n, g, 3.f), y = rnd(n, g, 0.7f), mlp = rnd(n, g, 5.f), w = rnd(E, g, 0.3f, 1.f),
                             w2 = rnd(E, g, 0.2f, 1.f), w3 = rnd(E, g, 0.2f, 0.9f);
    float *dy = up(y), *dm = up(mlp), *dw = up(w), *dw2 = up(w2), *dw3 = up(w3);
    float *xa = up(x0), *xb = up(x0);
    // add_norm
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    mg::add_norm(xb, dy, dw, 1e-8f, rows, E, nullptr);
    ok("add_norm", rows, xa, xb, n * 4);
    // add_norm_pack = add_norm, then norm_pack
    uint16_t *aa = zeros<uint16_t>(n), *ab = zeros<uint16_t>(n);
    cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
    ref_add_norm<<<rows, kRef>>>(xa, dy, dw, 1e-8f, E);
    basalt::kernels::wgemm::norm_pack(xa, dw2, 1e-5f, E, rows, aa, nullptr, nullptr);
    mg::add_norm_pack(xb, dy, dw, 1e-8f, dw2, 1e-5f, ab, rows, E, nullptr);
    ok("add_norm_pack x", rows, xa, xb, n * 4);
    ok("add_norm_pack act", rows, aa, ab, n * 2);
    // ffn_end: bf16 rows out, fp32 rows out, no next norm
    float *na = zeros<float>(n), *nb = zeros<float>(n);
    for (int mode = 0; mode < 3; ++mode) {
        cudaMemcpy(xa, x0.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(xb, x0.data(), n * 4, cudaMemcpyHostToDevice);
        mg::FfnEnd fa, fb;
        fa.x = xa, fb.x = xb;
        fa.mlp = fb.mlp = dm;
        fa.n_post = fb.n_post = dw;
        fa.eps_post = fb.eps_post = 1e-8f;
        fa.eps = fb.eps = 1e-5f;
        if (mode < 2) fa.next_w = fb.next_w = dw3;
        if (mode == 0) fa.act = aa, fb.act = ab;
        if (mode == 1) fa.xn = na, fb.xn = nb;
        ref_ffn_end<<<rows, kRefEnd, E * 4>>>(fa, E);
        mg::ffn_end(fb, rows, E, nullptr);
        ok("ffn_end x", rows, xa, xb, n * 4);
        if (mode == 0) ok("ffn_end act", rows, aa, ab, n * 2);
        if (mode == 1) ok("ffn_end xn", rows, na, nb, n * 4);
    }
    for (void* p : {(void*) dy, (void*) dm, (void*) dw, (void*) dw2, (void*) dw3, (void*) xa, (void*) xb, (void*) aa, (void*) ab,
                    (void*) na, (void*) nb})
        cudaFree(p);
}

// attn_decode on random queries and an fp16 cache, its merge against ref_merge over the chunks' scratch
void merge(int rows, int window, int pos0, mg::KvType kt, std::mt19937& g) {
    constexpr int H = 32, KV = 2, hd = mg::kHeadDim, cap = 8192;
    mg::LayerShape sh;
    sh.n_head = H, sh.n_kv = KV, sh.rot = window > 0 ? 64 : 0, sh.window = window;
    const std::vector<float> q = rnd((size_t) rows * H * hd, g, 1.f), gate = rnd((size_t) rows * H * hd, g, 2.f);
    // fp16 values, or int8 cells (codes, then a scale per 64 channels) side by side
    const int64_t cb = mg::kv_cell_bytes(kt, KV, hd);
    std::vector<uint8_t> kv((size_t) cap * cb);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    for (int64_t c = 0; c < cap; ++c) {
        uint8_t* cell = kv.data() + c * cb;
        if (kt == mg::KvType::F16) {
            for (int i = 0; i < KV * hd; ++i) reinterpret_cast<__half*>(cell)[i] = __float2half(nd(g));
            continue;
        }
        for (int i = 0; i < KV * hd; ++i) cell[i] = (uint8_t) (int8_t) code(g);
        for (int i = 0; i < KV * (hd / mg::kKvGroup); ++i)
            reinterpret_cast<__half*>(cell + KV * hd)[i] = __float2half(0.005f + 0.01f * (float) (i + c % 7));
    }
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = pos0 + r;
    float *dq = up(q), *dg = up(gate);
    uint8_t *dk = up(kv), *dv = up(kv);
    int32_t* dp = up(pos);
    float* scr = zeros<float>(mg::attn_scratch_floats(rows, H, hd));
    uint16_t *aa = zeros<uint16_t>((size_t) rows * H * hd), *ab = zeros<uint16_t>((size_t) rows * H * hd);
    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = H * hd, a.sh = sh, a.kv_type = kt;
    a.kv.c[0].k = dk, a.kv.c[0].v = dv, a.kv.c[0].cap = cap;
    if (kt != mg::KvType::F16) a.kv.c[0].cs = a.kv.c[0].vcs = cb;
    a.max_keys = window > 0 ? window : cap;
    a.scratch = scr, a.act = ab;
    mg::attn_decode(a, rows, nullptr);
    ref_merge<<<rows * H, 128>>>(scr, dp, dg, H * hd, H, window, aa);
    char what[64];
    std::snprintf(what, sizeof what, "merge kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    // each row alone (a block of one row) against the call's (rows sharing a block's tiles)
    for (int r = 0; r < rows; ++r) {
        mg::Attn one = a;
        one.q = dq + (size_t) r * H * hd, one.pos = dp + r, one.gate = dg + (size_t) r * H * hd;
        one.act = aa + (size_t) r * H * hd;
        mg::attn_decode(one, 1, nullptr);
    }
    std::snprintf(what, sizeof what, "rows alone kv %d window %d pos %d", (int) kt, window, pos0);
    ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
    if (window > 0 && pos0 >= window - 1) {
        // Shift one turn of the ring and store the new keys in reverse order. A tree path through
        // those cells must see exactly the original keys, including tiles shared with the prefix.
        std::vector<int32_t> path((size_t) rows * mg::kTreeSlots);
        for (int r = 0; r < rows; ++r) {
            pos[r] += cap;
            int32_t* t = path.data() + r * mg::kTreeSlots;
            t[0] = pos0 + cap;
            for (int j = 0; j <= r; ++j) t[1 + j] = t[0] + rows - 1 - j;
        }
        for (int j = 0; j < rows / 2; ++j) {
            uint8_t* first = kv.data() + ((pos0 + j) % cap) * cb;
            uint8_t* last = kv.data() + ((pos0 + rows - 1 - j) % cap) * cb;
            std::swap_ranges(first, first + cb, last);
        }
        cudaMemcpy(dk, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, kv.data(), kv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        int32_t* tree = up(path);
        a.tree = tree, a.act = aa;
        cudaMemset(aa, 0xff, (size_t) rows * H * hd * 2);
        mg::attn_decode(a, rows, nullptr);
        std::snprintf(what, sizeof what, "wrapped path kv %d pos %d", (int) kt, pos0);
        ok(what, rows, aa, ab, (size_t) rows * H * hd * 2);
        cudaFree(tree);
    }
    for (void* p : {(void*) dq, (void*) dg, (void*) dk, (void*) dv, (void*) dp, (void*) scr, (void*) aa, (void*) ab}) cudaFree(p);
}

__global__ void ref_softcap(const float* x, int ld, int n, float mult, float cap, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[blockIdx.y * n + i] = cap * tanhf(x[blockIdx.y * ld + i] * mult * (1.0f / cap));
}

void softcap(int rows, int n, int ld, int offset, std::mt19937& g) {
    std::normal_distribution<float> dist(0.f, 32.f);
    std::vector<float> x((size_t) rows * ld + offset);
    for (auto& v : x) v = dist(g);
    float *dx = up(x), *ref = up(x), *dst = up(x);
    constexpr float mult = 0.673f, cap = 30.f;
    ref_softcap<<<dim3((n + 255) / 256, rows), 256>>>(dx + offset, ld, n, mult, cap, ref);
    mg::softcap_rows(dx + offset, ld, rows, n, mult, cap, dst + offset, nullptr);
    ok("softcap", rows, ref, dst + offset, (size_t) rows * n * sizeof(float));
    for (int t = 0; t < rows; ++t)
        mg::softcap_rows(dx + offset + t * ld, ld, 1, n, mult, cap, dst + offset + t * n, nullptr);
    ok("softcap single rows", rows, ref, dst + offset, (size_t) rows * n * sizeof(float));
    cudaFree(dx);
    cudaFree(ref);
    cudaFree(dst);
}

float e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float e2m1(unsigned n) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The head over T rows of an NVFP4 matrix [rows][K] through the Softcap epilogue: the logits are the bits the stored
// product gives under the cap kernel (what the separate pass wrote), the matrix's rows past the vocabulary stay as they
// were, a row is the same whatever the window's width, and the whole is against the double reference.
void head_softcap(int T, int64_t rows, int64_t n, int64_t K, std::mt19937& g) {
    namespace np = basalt::kernels::nvfp4p;
    constexpr float mult = 0.673f, cap = 30.f;
    std::normal_distribution<float> nd;
    std::vector<uint8_t> w((size_t) np::bytes(rows, K));
    const size_t so = np::scale_offset(rows, K);
    for (size_t i = 0; i < so; ++i) w[i] = (uint8_t) g();
    for (size_t i = so; i < w.size(); ++i) w[i] = (uint8_t) (g() % 0x7f);   // positive, finite scales
    std::vector<float> x((size_t) T * K);
    for (auto& v : x) v = nd(g);
    uint8_t* d_w = up(w);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    wg::pack(d_x, K, K, T, act, nullptr);
    float* d_raw = zeros<float>((size_t) T * rows);
    float* d_ref = zeros<float>((size_t) T * n);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4, c.K = K, c.n = 1;
    c.m[0] = {d_w, rows, nullptr, d_raw, rows};
    size_t p, t;
    wg::workspace_need(c, p, t);
    wg::Workspace ws;
    ws.partial_floats = p, ws.tickets_n = t;
    cudaMalloc(&ws.partial, p * 4);
    cudaMalloc(&ws.tickets, t * 4);
    cudaMemset(ws.tickets, 0, t * 4);
    wg::gemm(c, act, T, ws, nullptr);   // the product as Store leaves it
    ref_softcap<<<dim3((unsigned) ((n + 255) / 256), T), 256>>>(d_raw, (int) rows, (int) n, mult, cap, d_ref);
    const std::vector<float> raw = down(d_raw, (size_t) T * rows);
    const std::vector<float> ref = down(d_ref, (size_t) T * n);
    std::vector<float> fill((size_t) T * rows, -12345.f);
    float* d_out = up(fill);
    c.epi = wg::Epilogue::Softcap, c.softcap_mult = mult, c.softcap_cap = cap;
    c.m[0].y = d_out, c.m[0].ld_y = n;
    wg::gemm(c, act, T, ws, nullptr);
    char what[96];
    std::snprintf(what, sizeof what, "head softcap epilogue == store then the cap kernel, %d rows", T);
    ok(what, T, ref.data(), d_out, (size_t) T * n * 4);
    const std::vector<float> out = down(d_out, (size_t) T * rows);
    int touched = 0;
    for (int r = 0; r < T; ++r)
        for (int64_t i = n; i < rows; ++i) touched += out[(size_t) r * rows + i] != -12345.f;
    std::printf("%s head softcap leaves the matrix's rows past the vocabulary untouched\n", touched ? "FAIL" : "ok  ");
    fails += touched != 0;
    // the double reference: the planes' values times the packed (bf16) activations, the cap in double
    const auto hb = down((const uint16_t*) act, (size_t) T * K);
    const int64_t step = rows > 4096 ? 503 : 1;
    double worst_abs = 0, worst_rel = 0;
    for (int r = 0; r < T; ++r)
        for (int64_t i = 0; i < n; i += step) {
            const uint8_t* code = w.data() + (size_t) i * (K / 2);
            double s = 0;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t sc = w[so + (size_t) np::scale_index(i, k / 16, K)];
                const double v = (double) e2m1((k & 1) ? code[k / 2] >> 4 : code[k / 2] & 15) * (double) e4m3(sc);
                union { uint32_t u; float f; } bf;
                bf.u = (uint32_t) hb[(size_t) r * K + k] << 16;
                s += v * (double) bf.f;
            }
            const double want = (double) cap * std::tanh(s * (double) mult / (double) cap);
            const double got = out[(size_t) r * rows + i], store = raw[(size_t) r * rows + i];
            worst_abs = std::max(worst_abs, std::fabs(got - want));
            worst_rel = std::max(worst_rel, std::fabs(got - want) / std::max(std::fabs(store), 1e-30));
        }
    const bool close = worst_rel < 1e-4;
    std::printf("%s head softcap vs double: max abs %.3g, rel %.3g%s\n", close ? "ok  " : "FAIL", worst_abs, worst_rel, close ? "" : "  FAIL");
    fails += !close;
    // a row's bits do not depend on the window's width: the first rows of the wide window are a narrow window's
    int differ = 0;
    for (int t : {1, 2, 3, 5, 8, 16})
        if (t < T) {
            std::vector<float> x2(x.begin(), x.begin() + (size_t) t * K);
            float* d_x2 = up(x2);
            wg::pack(d_x2, K, K, t, act, nullptr);
            cudaMemset(d_out, 0xFF, (size_t) t * rows * 4);
            wg::gemm(c, act, t, ws, nullptr);
            const std::vector<float> narrow = down(d_out, (size_t) t * n);
            differ += std::memcmp(narrow.data(), out.data(), (size_t) t * n * 4) != 0;
            cudaFree(d_x2);
        }
    std::printf("%s head softcap rows bitwise across window widths\n", differ ? "FAIL" : "ok  ");
    fails += differ != 0;
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(act);
    cudaFree(d_raw);
    cudaFree(d_ref);
    cudaFree(d_out);
    cudaFree(ws.partial);
    cudaFree(ws.tickets);
}

// Proposal 6's restricted one-sync accept: the kernel's accepted counts, next anchors and new positions are the CPU
// reference's, slot for slot, at the shapes a batch round runs (each slot its rows of picks, its drafts in its own
// buffer, its own base position, dn at most the window's picks); and the drafting pass's position tables are an iota
// of each block's accepted start, [B][3] with every axis the same, as a staged pass's are.
void one_sync(std::mt19937& g) {
    std::uniform_int_distribution<int32_t> tok(0, 9999);
    for (int nslots : {1, 2, 3, 8, 16}) {
        std::vector<int32_t> picks;
        std::vector<int> row0((size_t) nslots), dn((size_t) nslots);
        std::vector<int64_t> base((size_t) nslots);
        std::vector<int32_t> acc_ref((size_t) nslots), anchor_ref((size_t) nslots);
        std::vector<int64_t> pos_ref((size_t) nslots);
        std::vector<std::vector<int32_t>> draft_h((size_t) nslots);
        std::vector<int32_t*> draft_d((size_t) nslots, nullptr);
        for (int i = 0; i < nslots; ++i) {
            row0[(size_t) i] = (int) picks.size();
            const int T = 1 + (int) (g() % 6);   // the window's rows
            for (int t = 0; t < T; ++t) picks.push_back(tok(g));
            dn[(size_t) i] = (int) (g() % (size_t) T);   // the drafts the window verified
            base[(size_t) i] = (int64_t) (g() % 100000);
            draft_h[(size_t) i].resize((size_t) std::max(dn[(size_t) i], 1));
            for (int a = 0; a < dn[(size_t) i]; ++a) draft_h[(size_t) i][(size_t) a] = tok(g);
            int a = 0;
            while (a < dn[(size_t) i] && draft_h[(size_t) i][(size_t) a] == picks[(size_t) (row0[(size_t) i] + a)]) ++a;
            acc_ref[(size_t) i] = a;
            anchor_ref[(size_t) i] = picks[(size_t) (row0[(size_t) i] + a)];
            pos_ref[(size_t) i] = base[(size_t) i] + a + 1;
        }
        std::vector<int32_t> acc((size_t) nslots, -1), anchor((size_t) nslots, -1);
        std::vector<int64_t> pos((size_t) nslots, -1);
        int32_t* d_picks = up(picks);
        int* d_row0 = up(row0);
        int* d_dn = up(dn);
        int64_t* d_base = up(base);
        int32_t* d_acc = up(acc);
        int32_t* d_anchor = up(anchor);
        int64_t* d_pos = up(pos);
        for (int i = 0; i < nslots; ++i) draft_d[(size_t) i] = up(draft_h[(size_t) i]);
        const int32_t** d_drafts = (const int32_t**) up(draft_d);
        mg::one_sync_accept_launch(nslots, d_picks, d_row0, d_dn, d_drafts, d_base, d_acc, d_anchor, d_pos, nullptr);
        char what[96];
        std::snprintf(what, sizeof what, "one-sync accept against the reference, %d slots", nslots);
        ok(what, nslots, d_acc, acc_ref.data(), (size_t) nslots * 4);
        ok(what, nslots, d_anchor, anchor_ref.data(), (size_t) nslots * 4);
        ok(what, nslots, d_pos, pos_ref.data(), (size_t) nslots * 8);
        // the drafting pass's positions: each block's [B][3] table an iota of its accepted start
        const int B = 2 + (int) (g() % 8);
        std::vector<int32_t> starts((size_t) nslots), start_h((size_t) nslots);
        std::vector<int32_t> want((size_t) nslots * B * 3, -1);
        std::vector<int32_t*> start_d((size_t) nslots, nullptr);
        for (int i = 0; i < nslots; ++i) {
            starts[(size_t) i] = (int32_t) (g() % 100000);
            start_h[(size_t) i] = starts[(size_t) i];
            for (int t = 0; t < B; ++t)
                for (int ax = 0; ax < 3; ++ax) want[(size_t) ((size_t) i * B * 3 + t * 3 + ax)] = starts[(size_t) i] + t;
        }
        for (int i = 0; i < nslots; ++i) start_d[(size_t) i] = up(std::vector<int32_t>{starts[(size_t) i]});
        const int32_t** d_starts = (const int32_t**) up(start_d);
        std::vector<int32_t> fill(want.size(), -1);
        int32_t* d_bpos = up(fill);   // the kernel overwrites every row it fills
        mg::one_sync_positions_launch(nslots, d_starts, B, d_bpos, nullptr);
        std::snprintf(what, sizeof what, "one-sync pass positions, %d blocks of %d rows", nslots, B);
        ok(what, nslots, d_bpos, want.data(), want.size() * 4);
        cudaFree(d_picks), cudaFree(d_row0), cudaFree(d_dn), cudaFree(d_base);
        cudaFree(d_acc), cudaFree(d_anchor), cudaFree(d_pos), cudaFree((void*) d_drafts);
        for (int i = 0; i < nslots; ++i) {
            cudaFree(draft_d[(size_t) i]);
            cudaFree(start_d[(size_t) i]);
        }
        cudaFree((void*) d_starts), cudaFree(d_bpos);
    }
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    for (int rows : {1, 2, 3, 5, 8, 15, 16, 17, 64, 2048}) glue(rows, g);
    for (int rows : {1, 3, 4, 6, 16})
        for (int window : {2048, 0})
            for (int pos0 : {0, 40, 700, 2047, 5000})
                for (mg::KvType kt : {mg::KvType::F16, mg::KvType::I8}) merge(rows, window, pos0, kt, g);
    softcap(16, 202048, 202240, 0, g);
    softcap(3, 777, 789, 0, g);
    softcap(5, 1024, 1025, 0, g);
    softcap(2, 1024, 1024, 1, g);
    head_softcap(64, 202112, 202048, 6656, g);   // the head at a full batch window, at one row
    head_softcap(1, 202112, 202048, 6656, g);
    head_softcap(16, 1024, 1000, 2048, g);
    merge(16, 2048, 8184, mg::KvType::I8, g);   // the path straddles the end of the ring
    one_sync(g);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf(fails ? "museglimmer glue parity: %d FAILED\n" : "museglimmer glue parity: ok\n", fails);
    return fails ? 1 : 0;
}
