// tests/kernels/seal_read_parity.cu - a kernel's read of a seal block (basalt/kernels/seal_read.cuh) against the host
// codec's decode_block, at both head dimensions and every width: blocks the host encoder wrote, every value read eight
// at a time and four at a time. The device may fuse the product and the sum that the host rounds apart, so values are
// compared within a rounding of their terms, not bit for bit. Exit 77 without a GPU.
#include "basalt/kernels/seal_read.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kBlocks = 4;
constexpr int kRows = bk::seal::BLOCK;

// out8, out4: [blocks][16][HD], the values read eight and four at a time
template <int HD>
__global__ void read_kernel(const uint8_t* blocks, int block_bytes, int b, const float* cb, float* out8, float* out4) {
    const uint8_t* blk = blocks + (size_t) blockIdx.x * block_bytes;
    for (int i = threadIdx.x; i < kRows * (HD / 8); i += blockDim.x) {
        const int t = i / (HD / 8), d0 = i % (HD / 8) * 8;
        const size_t at = ((size_t) blockIdx.x * kRows + t) * HD + d0;
        float v[8];
        bk::seal_block_load<HD, 8>(blk, b, t, d0, cb, v);
        for (int k = 0; k < 8; ++k) out8[at + k] = v[k];
        bk::seal_block_load<HD, 4>(blk, b, t, d0, cb, v);
        bk::seal_block_load<HD, 4>(blk, b, t, d0 + 4, cb, v + 4);
        for (int k = 0; k < 8; ++k) out4[at + k] = v[k];
    }
}

struct Dim256 {
    static constexpr int D = bk::seal::D;
    static int block_bytes(int b) { return bk::seal::block_bytes(b); }
    static void encode(const float* x, int b, const float* cb, uint8_t* out) { bk::seal::encode_block(x, b, cb, out, true); }
    static void decode(const uint8_t* in, int b, const float* cb, float* out) { bk::seal::decode_block(in, b, cb, out); }
};
struct Dim128 {
    static constexpr int D = bk::seal128::D;
    static int block_bytes(int b) { return bk::seal128::block_bytes(b); }
    static void encode(const float* x, int b, const float* cb, uint8_t* out) { bk::seal128::encode_block(x, b, cb, out, true); }
    static void decode(const uint8_t* in, int b, const float* cb, float* out) { bk::seal128::decode_block(in, b, cb, out); }
};

// a value in [-1, 1) from a counter: the same rows on every host
float noise(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (float) (int32_t) (z >> 40) * (1.0f / 8388608.0f) - 1.0f;
}

#define CUDA_OK(call)                                                                                    \
    do {                                                                                                 \
        const cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                         \
            std::fprintf(stderr, "CUDA error at line %d in %s: %s\n", __LINE__, #call, cudaGetErrorString(e_)); \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

template <class C>
bool run(const float* cb, const float* d_cb) {
    constexpr int D = C::D;
    const size_t n = (size_t) kBlocks * kRows * D;
    bool ok = true;
    for (int b = 2; b <= 4; ++b) {
        const int bb = C::block_bytes(b);
        uint64_t seed = 1000u * (unsigned) D + (unsigned) b;
        std::vector<float> x(n), ref(n), got8(n), got4(n);
        for (int blk = 0; blk < kBlocks; ++blk)
            for (int d = 0; d < D; ++d) {
                const float off = 0.5f * (float) blk * noise(seed);   // a block mean: none in block 0
                for (int t = 0; t < kRows; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < 4; ++k) v += noise(seed);
                    x[((size_t) blk * kRows + t) * D + d] = off + v;
                }
            }
        std::vector<uint8_t> enc((size_t) kBlocks * bb);
        for (int blk = 0; blk < kBlocks; ++blk) {
            C::encode(x.data() + (size_t) blk * kRows * D, b, cb, enc.data() + (size_t) blk * bb);
            C::decode(enc.data() + (size_t) blk * bb, b, cb, ref.data() + (size_t) blk * kRows * D);
        }

        uint8_t* d_enc = nullptr;
        float *d8 = nullptr, *d4 = nullptr;
        CUDA_OK(cudaMalloc(&d_enc, enc.size()));
        CUDA_OK(cudaMalloc(&d8, n * sizeof(float)));
        CUDA_OK(cudaMalloc(&d4, n * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_enc, enc.data(), enc.size(), cudaMemcpyHostToDevice));
        read_kernel<D><<<kBlocks, 128>>>(d_enc, bb, b, d_cb, d8, d4);
        CUDA_OK(cudaGetLastError());
        CUDA_OK(cudaMemcpy(got8.data(), d8, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(got4.data(), d4, n * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(d_enc));
        CUDA_OK(cudaFree(d8));
        CUDA_OK(cudaFree(d4));

        double worst = 0.0, err = 0.0, norm = 0.0;
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            const double tol = 1e-5 * (1.0 + std::fabs((double) ref[i]));
            const double e8 = std::fabs((double) got8[i] - ref[i]), e4 = std::fabs((double) got4[i] - ref[i]);
            if (!(e8 <= tol) || !(e4 <= tol)) ++bad;
            worst = std::fmax(worst, std::fmax(e8, e4));
            err += ((double) x[i] - ref[i]) * ((double) x[i] - ref[i]);
            norm += (double) x[i] * x[i];
        }
        std::printf("D=%d b=%d: %zu values, max |device - host| %.3e, %zu out of tolerance (codec relative error %.4f)\n",
                    D, b, n, worst, bad, err / norm);
        ok = ok && bad == 0;
    }
    return ok;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    float cb[bk::seal::CODEBOOK];
    bk::seal::build_codebook(cb);
    float* d_cb = nullptr;
    if (cudaMalloc(&d_cb, sizeof(cb)) != cudaSuccess || cudaMemcpy(d_cb, cb, sizeof(cb), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: the codebook\n");
        return 1;
    }
    const bool a = run<Dim256>(cb, d_cb);
    const bool b = run<Dim128>(cb, d_cb);
    cudaFree(d_cb);
    if (!a || !b) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
