// tests/kernels/seal_gpu_parity.cpp
//
// Standalone GPU parity test for the SEAL block codec.
//
//   * reference : basalt/kernels/seal_codec.hpp  (scalar codec)
//   * under test: basalt::kernels::seal_encode_blocks / seal_decode_blocks, and the seal128 pair
//
// For each head dimension (256, then 128) and b = 2, 3, 4 the test builds 64 blocks of synthetic rows (per-block
// common offset + noise, plus one all-zero block), runs the scalar reference path
// (rotate -> encode_block -> decode_block -> unrotate) and the CUDA path
// (encode blocks -> decode blocks), then checks that
//   * the encoded byte streams are bit-identical,
//   * x after the encode is the rotated input, bit for bit (the encoder rotates the rows once, in place),
//   * the reconstructed values agree to within 1e-4 absolute,
// and reports the relative squared error plus the encode time for 4096 blocks, and at the end the time of a
// QuarkKV head (keys at 3 bits and values at 2, the unbiased scale) at each dimension.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "basalt/kernels/seal_codec.hpp"
#include "basalt/kernels/seal.hpp"

namespace {

namespace bk = basalt::kernels;

// A head dimension's codec: the host reference and the device entry points.
struct Dim256 {
    static constexpr int D = bk::seal::D;
    static int code_bytes(int b) { return bk::seal::code_bytes(b); }
    static int block_bytes(int b) { return bk::seal::block_bytes(b); }
    static void make_signs(int8_t* s) { bk::seal::make_signs(s); }
    static void rotate(float* x, const int8_t* s) { bk::seal::rotate(x, s); }
    static void unrotate(float* x, const int8_t* s) { bk::seal::unrotate(x, s); }
    static void encode_block(const float* x, int b, const float* cb, uint8_t* out, bool unbiased) {
        bk::seal::encode_block(x, b, cb, out, unbiased);
    }
    static void decode_block(const uint8_t* in, int b, const float* cb, float* out) { bk::seal::decode_block(in, b, cb, out); }
    static void encode(float* x, int n, int b, const float* cb, const int8_t* signs, uint8_t* out, void* stream,
                       bool unbiased) {
        bk::seal_encode_blocks(x, n, b, cb, signs, out, stream, nullptr, 1, unbiased);
    }
    static void decode(const uint8_t* in, int n, int b, const float* cb, const int8_t* signs, float* out, void* stream) {
        bk::seal_decode_blocks(in, n, b, cb, signs, out, stream);
    }
};
struct Dim128 {
    static constexpr int D = bk::seal128::D;
    static int code_bytes(int b) { return bk::seal128::code_bytes(b); }
    static int block_bytes(int b) { return bk::seal128::block_bytes(b); }
    static void make_signs(int8_t* s) { bk::seal128::make_signs(s); }
    static void rotate(float* x, const int8_t* s) { bk::seal128::rotate(x, s); }
    static void unrotate(float* x, const int8_t* s) { bk::seal128::unrotate(x, s); }
    static void encode_block(const float* x, int b, const float* cb, uint8_t* out, bool unbiased) {
        bk::seal128::encode_block(x, b, cb, out, unbiased);
    }
    static void decode_block(const uint8_t* in, int b, const float* cb, float* out) { bk::seal128::decode_block(in, b, cb, out); }
    static void encode(float* x, int n, int b, const float* cb, const int8_t* signs, uint8_t* out, void* stream,
                       bool unbiased) {
        bk::seal128_encode_blocks(x, n, b, cb, signs, out, stream, nullptr, 1, unbiased);
    }
    static void decode(const uint8_t* in, int n, int b, const float* cb, const int8_t* signs, float* out, void* stream) {
        bk::seal128_decode_blocks(in, n, b, cb, signs, out, stream);
    }
};

constexpr int kRows = bk::seal::BLOCK;         // 16 rows per block
constexpr int kTestBlocks = 64;
constexpr int kTimeBlocks = 4096;
constexpr int kZeroBlock = 32;                 // one all-zero block in the test set
constexpr float kTol = 1e-4f;
constexpr int kTimedReps = 3;

#define SEAL_CUDA_CHECK(call)                                                     \
    do {                                                                           \
        cudaError_t err_ = (call);                                                 \
        if (err_ != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error at %s:%d in %s: %s\n", __FILE__,      \
                         __LINE__, #call, cudaGetErrorString(err_));               \
            return 1;                                                             \
        }                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// deterministic RNG (splitmix64-ish, no library dependency on <random> state)
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s_;
    explicit Rng(uint64_t seed)
        : s_(seed * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull) {}

    uint32_t next32() {
        s_ += 0x9E3779B97F4A7C15ull;
        uint64_t z = s_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }
    float uniform() {
        return (static_cast<float>(next32()) + 0.5f) * (1.0f / 4294967296.0f);
    }
    float normal() {  // Box-Muller
        float u1 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) *
               std::cos(6.28318530717958647692f * u2);
    }
};

// ---------------------------------------------------------------------------
// synthetic input: every block gets a common offset, every element noise
// ---------------------------------------------------------------------------
void fill_blocks(float* x, int n_blocks, int kD, uint64_t seed) {
    Rng rng(seed);
    const size_t block_floats = static_cast<size_t>(kRows) * static_cast<size_t>(kD);
    for (int t = 0; t < n_blocks; ++t) {
        float* blk = x + static_cast<size_t>(t) * block_floats;
        if (t == kZeroBlock) {
            std::memset(blk, 0, sizeof(float) * block_floats);
            continue;
        }
        const float base = 0.4f * static_cast<float>((t % 5) - 2);  // -0.8 .. +0.8
        for (int r = 0; r < kRows; ++r) {
            float* row = blk + static_cast<size_t>(r) * static_cast<size_t>(kD);
            for (int d = 0; d < kD; ++d) row[d] = base + 0.6f * rng.normal();
        }
    }
}

// ---------------------------------------------------------------------------
// reporting helpers
// ---------------------------------------------------------------------------
const char* block_part_name(int off, int cbn, int kD) {
    const int codes_n = kRows * cbn;
    if (off < codes_n) return "codes";
    const int scales_n = codes_n + kRows * 2;
    if (off < scales_n) return "scales";
    const int r = off - scales_n;
    if (r < kD / 2) return "record.mu_nibbles";
    if (r < kD / 2 + 2) return "record.msc";
    return "record.padding";
}

bool compare_encoded(const std::vector<uint8_t>& host, const std::vector<uint8_t>& gpu,
                     int n_blocks, int block_bytes, int cbn, int kD) {
    bool ok = true;
    for (int t = 0; t < n_blocks; ++t) {
        const uint8_t* ph = host.data() + static_cast<size_t>(t) * block_bytes;
        const uint8_t* pg = gpu.data() + static_cast<size_t>(t) * block_bytes;
        if (std::memcmp(ph, pg, static_cast<size_t>(block_bytes)) == 0) continue;
        int off = 0;
        while (off < block_bytes && ph[off] == pg[off]) ++off;
        std::printf("  FAIL bytes: block %d, byte offset %d (global %d), part '%s': "
                    "host=0x%02X gpu=0x%02X\n",
                    t, off, t * block_bytes + off, block_part_name(off, cbn, kD),
                    static_cast<unsigned>(ph[off]), static_cast<unsigned>(pg[off]));
        ok = false;
    }
    if (ok) std::printf("  bytes: identical for all %d blocks\n", n_blocks);
    return ok;
}

struct ValueStats {
    double max_abs = 0.0;
    size_t bad = 0;
    size_t first_bad = 0;
    double rse = 0.0;
};

ValueStats compare_values(const float* host, const float* gpu, size_t n) {
    ValueStats st;
    double se = 0.0, ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(gpu[i]) - static_cast<double>(host[i]);
        se += d * d;
        ref += static_cast<double>(host[i]) * static_cast<double>(host[i]);
        const double ad = std::fabs(d);
        if (ad > st.max_abs) st.max_abs = ad;
        if (ad > static_cast<double>(kTol)) {
            if (st.bad == 0) st.first_bad = i;
            ++st.bad;
        }
    }
    st.rse = (ref > 0.0) ? (se / ref) : 0.0;
    return st;
}

// One head dimension's parity and timing. Returns 0 when the device matches the host; *quark_ms: the time to encode
// kTimeBlocks blocks of keys at 3 bits plus as many of values at 2, with the unbiased scale.
template <class C>
int run(const float* cb, const float* d_cb, cudaStream_t stream, cudaEvent_t ev0, cudaEvent_t ev1, float* quark_ms) {
    constexpr int kD = C::D;
    int8_t signs[C::D];
    C::make_signs(signs);

    // ---- synthetic input (unrotated rows) ---------------------------------
    const size_t block_floats = static_cast<size_t>(kRows) * static_cast<size_t>(kD);
    const size_t test_floats = static_cast<size_t>(kTestBlocks) * block_floats;
    std::vector<float> x(static_cast<size_t>(kTimeBlocks) * block_floats);
    fill_blocks(x.data(), kTimeBlocks, kD, 0x5EED1234ull);

    int8_t* d_signs = nullptr;
    SEAL_CUDA_CHECK(cudaMalloc(&d_signs, sizeof(int8_t) * kD));
    SEAL_CUDA_CHECK(cudaMemcpy(d_signs, signs, sizeof(int8_t) * kD,
                               cudaMemcpyHostToDevice));

    bool ok = true;
    const int bs[3] = {2, 3, 4};
    *quark_ms = 0.0f;

    for (int bi = 0; bi < 6; ++bi) {   // each width with the encoder's scale, then with the unbiased one
        const int b = bs[bi % 3];
        const bool unbiased = bi >= 3;
        const int cbn = C::code_bytes(b);
        const int bb = C::block_bytes(b);
        std::printf("\n=== D = %d, b = %d  (code_bytes=%d, block_bytes=%d)%s ===\n", kD, b, cbn, bb,
                    unbiased ? ", unbiased" : "");

        // ---- host reference path -----------------------------------------
        std::vector<uint8_t> h_enc(static_cast<size_t>(kTestBlocks) * bb);
        std::vector<float> h_dec(test_floats);
        std::vector<float> h_rot(test_floats);   // the rotated rows the device leaves in x
        std::vector<float> rot(block_floats);
        std::vector<float> dec(block_floats);

        for (int t = 0; t < kTestBlocks; ++t) {
            const float* src = x.data() + static_cast<size_t>(t) * block_floats;
            for (int r = 0; r < kRows; ++r) {
                float* dst = rot.data() + static_cast<size_t>(r) * kD;
                std::memcpy(dst, src + static_cast<size_t>(r) * kD,
                            sizeof(float) * kD);
                C::rotate(dst, signs);
            }
            std::memcpy(h_rot.data() + static_cast<size_t>(t) * block_floats, rot.data(),
                        sizeof(float) * block_floats);
            C::encode_block(rot.data(), b, cb,
                            h_enc.data() + static_cast<size_t>(t) * bb, unbiased);
            C::decode_block(h_enc.data() + static_cast<size_t>(t) * bb, b, cb,
                            dec.data());
            for (int r = 0; r < kRows; ++r)
                C::unrotate(dec.data() + static_cast<size_t>(r) * kD, signs);
            std::memcpy(h_dec.data() + static_cast<size_t>(t) * block_floats, dec.data(),
                        sizeof(float) * block_floats);
        }

        // ---- GPU path -----------------------------------------------------
        float* d_x = nullptr;
        uint8_t* d_enc = nullptr;
        float* d_dec = nullptr;
        SEAL_CUDA_CHECK(cudaMalloc(&d_x, sizeof(float) * test_floats));
        SEAL_CUDA_CHECK(cudaMalloc(&d_enc, static_cast<size_t>(kTestBlocks) * bb));
        SEAL_CUDA_CHECK(cudaMalloc(&d_dec, sizeof(float) * test_floats));

        SEAL_CUDA_CHECK(cudaMemcpyAsync(d_x, x.data(), sizeof(float) * test_floats,
                                        cudaMemcpyHostToDevice, stream));
        C::encode(d_x, kTestBlocks, b, d_cb, d_signs, d_enc,
                  reinterpret_cast<void*>(stream), unbiased);
        SEAL_CUDA_CHECK(cudaGetLastError());
        C::decode(d_enc, kTestBlocks, b, d_cb, d_signs, d_dec,
                  reinterpret_cast<void*>(stream));
        SEAL_CUDA_CHECK(cudaGetLastError());
        SEAL_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint8_t> g_enc(static_cast<size_t>(kTestBlocks) * bb);
        std::vector<float> g_dec(test_floats);
        std::vector<float> g_rot(test_floats);
        SEAL_CUDA_CHECK(cudaMemcpyAsync(g_enc.data(), d_enc,
                                        static_cast<size_t>(kTestBlocks) * bb,
                                        cudaMemcpyDeviceToHost, stream));
        SEAL_CUDA_CHECK(cudaMemcpyAsync(g_dec.data(), d_dec, sizeof(float) * test_floats,
                                        cudaMemcpyDeviceToHost, stream));
        SEAL_CUDA_CHECK(cudaMemcpyAsync(g_rot.data(), d_x, sizeof(float) * test_floats,
                                        cudaMemcpyDeviceToHost, stream));
        SEAL_CUDA_CHECK(cudaStreamSynchronize(stream));

        // ---- checks -------------------------------------------------------
        const bool bytes_ok = compare_encoded(h_enc, g_enc, kTestBlocks, bb, cbn, kD);
        const bool rows_ok = std::memcmp(h_rot.data(), g_rot.data(), sizeof(float) * test_floats) == 0;
        std::printf("  rows: x after the encode is the rotated input: %s\n",
                    rows_ok ? "bit for bit" : "DIFFERS");
        const ValueStats vs = compare_values(h_dec.data(), g_dec.data(), test_floats);
        if (vs.bad != 0) {
            std::printf("  FAIL values: %zu/%zu samples exceed %.1e absolute "
                        "(first at element %zu)\n",
                        vs.bad, test_floats, static_cast<double>(kTol), vs.first_bad);
        }
        std::printf("  values: max|delta|=%.3e, relative squared error=%.6e\n",
                    vs.max_abs, vs.rse);

        ok = ok && bytes_ok && rows_ok && (vs.bad == 0);

        cudaFree(d_x);
        cudaFree(d_enc);
        cudaFree(d_dec);

        // ---- timing: encode kTimeBlocks blocks ----------------------------
        float* d_tx = nullptr;
        uint8_t* d_tenc = nullptr;
        SEAL_CUDA_CHECK(cudaMalloc(&d_tx, sizeof(float) * x.size()));
        SEAL_CUDA_CHECK(cudaMalloc(&d_tenc, static_cast<size_t>(kTimeBlocks) * bb));
        SEAL_CUDA_CHECK(cudaMemcpy(d_tx, x.data(), sizeof(float) * x.size(),
                                   cudaMemcpyHostToDevice));

        // warm-up
        C::encode(d_tx, kTimeBlocks, b, d_cb, d_signs, d_tenc,
                  reinterpret_cast<void*>(stream), unbiased);
        SEAL_CUDA_CHECK(cudaGetLastError());
        SEAL_CUDA_CHECK(cudaStreamSynchronize(stream));

        float best_ms = 1e30f;
        for (int rep = 0; rep < kTimedReps; ++rep) {
            // the encode rotates x in place: every timed run starts from the rows
            SEAL_CUDA_CHECK(cudaMemcpy(d_tx, x.data(), sizeof(float) * x.size(),
                                       cudaMemcpyHostToDevice));
            SEAL_CUDA_CHECK(cudaEventRecord(ev0, stream));
            C::encode(d_tx, kTimeBlocks, b, d_cb, d_signs, d_tenc,
                      reinterpret_cast<void*>(stream), unbiased);
            SEAL_CUDA_CHECK(cudaEventRecord(ev1, stream));
            SEAL_CUDA_CHECK(cudaStreamSynchronize(stream));
            float ms = 0.0f;
            SEAL_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            best_ms = std::min(best_ms, ms);
        }

        const double seconds = static_cast<double>(best_ms) * 1e-3;
        const double rows = static_cast<double>(kTimeBlocks) * static_cast<double>(kRows);
        const double in_bytes =
            static_cast<double>(kTimeBlocks) * block_floats * sizeof(float);
        std::printf("  timing: encode %d blocks of D = %d in %.3f ms "
                    "(%.1f krows/s, %.1f MB/s input)\n",
                    kTimeBlocks, kD, best_ms, rows / seconds / 1e3,
                    in_bytes / seconds / 1e6);
        if (unbiased && (b == 2 || b == 3)) *quark_ms += best_ms;

        cudaFree(d_tx);
        cudaFree(d_tenc);
    }

    cudaFree(d_signs);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int device_count = 0;
    cudaError_t derr = cudaGetDeviceCount(&device_count);
    if (derr != cudaSuccess || device_count <= 0) {
        std::printf("SKIP: no CUDA device available (%s)\n", cudaGetErrorString(derr));
        return 77;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        std::printf("device 0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    }

    // ---- reference codec table (one for both dimensions) -------------------
    float cb[bk::seal::CODEBOOK];
    bk::seal::build_codebook(cb);

    cudaStream_t stream = nullptr;
    SEAL_CUDA_CHECK(cudaStreamCreate(&stream));

    float* d_cb = nullptr;
    SEAL_CUDA_CHECK(cudaMalloc(&d_cb, sizeof(float) * bk::seal::CODEBOOK));
    SEAL_CUDA_CHECK(cudaMemcpy(d_cb, cb, sizeof(float) * bk::seal::CODEBOOK,
                               cudaMemcpyHostToDevice));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    SEAL_CUDA_CHECK(cudaEventCreate(&ev0));
    SEAL_CUDA_CHECK(cudaEventCreate(&ev1));

    float ms256 = 0.0f, ms128 = 0.0f;
    const int fail256 = run<Dim256>(cb, d_cb, stream, ev0, ev1, &ms256);
    const int fail128 = run<Dim128>(cb, d_cb, stream, ev0, ev1, &ms128);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_cb);
    cudaStreamDestroy(stream);

    if (fail256 != 0 || fail128 != 0) {
        std::printf("\nFAIL\n");
        return 1;
    }
    std::printf("\nQuarkKV head (K 3 bits + V 2 bits, unbiased), %d blocks each: D = 256 %.3f ms, D = 128 %.3f ms "
                "(%.3f of D = 256)\n",
                kTimeBlocks, ms256, ms128, ms256 > 0.0f ? ms128 / ms256 : 0.0f);
    std::printf("\nPASS\n");
    return 0;
}
