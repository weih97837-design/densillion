// include/basalt/kernels/seal_read.cuh - a kernel's read of a QuarkKV seal block (seal_codec.hpp). Device inlines only.
//
// A reader that knows where a block is (a model's store layout is its own) gets the block's values here, as the codec's
// decode_block gives them: in the rotated domain, scale * codebook[window] + mean.
#pragma once

#include "basalt/kernels/seal_codec.hpp"

#include <cstdint>

namespace basalt::kernels {

// The codec's code_bytes at a head dimension of HD.
template <int HD>
SEAL_HD constexpr int seal_code_bytes(int b) {
    static_assert(HD == seal::D || HD == seal128::D, "a head dimension with a codec");
    return HD == seal::D ? seal::code_bytes(b) : seal128::code_bytes(b);
}

// Values [d0, d0 + N) of token t (0 .. 15) of the b-bit block at `blk`, whose head dimension is HD. N = 8: d0 is a
// multiple of 8. `blk` is 16-byte aligned, as block_bytes keeps the blocks of a 16-byte aligned store.
template <int HD, int N>
__device__ __forceinline__ void seal_block_load(const uint8_t* blk, int b, int t, int d0, const float* codebook,
                                                float* out) {
    const int cbn = seal_code_bytes<HD>(b), words = cbn / 4;
    const uint32_t* code = reinterpret_cast<const uint32_t*>(blk + (size_t) t * cbn);
    const uint8_t* scales = blk + (size_t) seal::BLOCK * cbn;
    const uint8_t* mean = scales + seal::BLOCK * 2;
    const float a = seal::from_bf16(__ldg(reinterpret_cast<const uint16_t*>(scales) + t));
    // one 16-byte load: the means' scale, then the block's seal::PATCHES patches (a record is 16-byte aligned)
    const uint4 tail = __ldg(reinterpret_cast<const uint4*>(mean + HD / 2));
    [[maybe_unused]] const uint32_t tw[4] = {tail.x, tail.y, tail.z, tail.w};
    const float m = seal::from_bf16(static_cast<uint16_t>(tail.x & 0xFFFFu));
    if constexpr (N == 8) {
        // The eight windows span at most 7 * 4 + 10 = 38 bits from an offset of at most 24: two code words, read once.
        // The eight means are one word. (The windows past the row's end wrap to its first word.)
        const int bit = b * d0, i = bit >> 5;
        const unsigned long long two =
            (unsigned long long) __ldg(code + i) | ((unsigned long long) __ldg(code + (i + 1 == words ? 0 : i + 1)) << 32);
        const unsigned long long bits = two >> (bit & 31);
        const uint32_t means = __ldg(reinterpret_cast<const uint32_t*>(mean) + (d0 >> 3));
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = (uint32_t) (bits >> (b * k)) & (uint32_t) (seal::CODEBOOK - 1);
            const int u = (means >> (4 * k)) & 15;
            out[k] = a * __ldg(codebook + w) + m * (float) (u - 8);
        }
        const int group = (t * HD + d0) >> 3;
        if constexpr (seal::PATCHING) {
#pragma unroll
            for (int j = 1; j <= seal::PATCHES; ++j) {
                const uint32_t h = (tw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
                if ((seal::patch_index(h) >> 3) == group) out[h & 7u] += seal::patch_value(h, a);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const int d = d0 + k, bit = b * d, i = bit >> 5;
            const uint32_t w = __funnelshift_r(__ldg(code + i), __ldg(code + (i + 1 == words ? 0 : i + 1)), bit & 31) &
                               (uint32_t) (seal::CODEBOOK - 1);
            const int u = (__ldg(mean + (d >> 1)) >> ((d & 1) * 4)) & 15;
            out[k] = a * __ldg(codebook + w) + m * (float) (u - 8);
        }
        const int first = t * HD + d0;
        if constexpr (seal::PATCHING) {
#pragma unroll
            for (int j = 1; j <= seal::PATCHES; ++j) {
                const uint32_t h = (tw[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu;
                const int k = seal::patch_index(h) - first;
                if (k >= 0 && k < N) out[k] += seal::patch_value(h, a);
            }
        }
    }
}

}  // namespace basalt::kernels
