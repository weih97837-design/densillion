// Read a row from a Glimmer QuarkKV tile into one warp's registers.
#pragma once

#include "basalt/kernels/seal_codec.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>

namespace basalt::models::museglimmer {

namespace quark_codec = basalt::kernels::seal128;

// The four adjacent trellis windows share bytes in the circular code row.
template <int Bits>
__device__ __forceinline__ uint32_t quark_code4(const uint8_t* code, int lane) {
    constexpr int bytes = quark_codec::code_bytes(Bits);
    const int start = 4 * lane * Bits;
    const int byte = start / 8;
    uint32_t word = code[byte] | (uint32_t(code[byte + 1 == bytes ? 0 : byte + 1]) << 8);
    if constexpr (Bits == 3)
        word |= uint32_t(code[byte + 2 >= bytes ? byte + 2 - bytes : byte + 2]) << 16;
    return word >> (start % 8);
}

// Every lane of a warp reads four consecutive dimensions of the same K or V row. `cell` is the row's logical position:
// before kQuarkSink or from *store.sealed on, the FP16 cell at kv_cell; otherwise the sealed record.
template <bool GatherCode = false>
__device__ __forceinline__ void quark_row4(const SegKv& cache, int cell, int heads, int head, bool value,
                                           bool valid, int lane, __half (&out)[4]) {
    namespace sc = quark_codec;
    constexpr int fmt = sc::QUARK_K3V2;
    static_assert(sc::D == kHeadDim && sc::BLOCK == kQuarkBlock && !sc::PATCHING);
    const int d = lane * 4;
    if (!valid) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = __float2half_rn(0.f);
        return;
    }
    const QuarkStore& store = *cache.quark;
    if (cell < kQuarkSink || cell >= *store.sealed) {
        const __half* base = static_cast<const __half*>(value ? cache.v : cache.k);
        const int64_t at = kv_elem(value ? cache.vcs : cache.cs, kv_cell(cache, cell), heads, head, kHeadDim, 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = base[at + d + j];
        return;
    }
    const int rel = cell - kQuarkSink, row = rel % kQuarkBlock;
    const int block_id = rel / kQuarkBlock;
    const int sealed = (*store.sealed - kQuarkSink) / kQuarkBlock;
    const uint8_t* block = store.hot_blocks > 0 && block_id >= sealed - store.hot_blocks
                               ? store.hot + (block_id % store.hot_blocks) * store.stride
                               : store.blocks + block_id * store.stride;
    const int bits = value ? sc::value_bits(fmt) : sc::key_bits(fmt);
    const uint8_t* record = block + (value ? heads * sc::key_bytes(fmt) + head * sc::value_bytes(fmt) : head * sc::key_bytes(fmt));
    const int row_bytes = sc::code_bytes(bits);
    const uint8_t* code = record + row * row_bytes;
    const auto* scale = reinterpret_cast<const uint16_t*>(record + kQuarkBlock * row_bytes);
    const auto* mean = reinterpret_cast<const uint8_t*>(scale + kQuarkBlock);
    const float a = sc::from_bf16(scale[row]);
    const float m = sc::from_bf16(*reinterpret_cast<const uint16_t*>(mean + kHeadDim / 2));
    float x[4];
    if constexpr (GatherCode) {
        static_assert(sc::value_bits(fmt) == 2 && sc::key_bits(fmt) == 3 && sc::L == 10);
        const uint32_t words = value ? quark_code4<2>(code, lane) : quark_code4<3>(code, lane);
        const uint32_t means = mean[2 * lane] | (uint32_t(mean[2 * lane + 1]) << 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = (means >> (4 * j)) & 15;
            const unsigned w = (words >> (j * bits)) & (sc::CODEBOOK - 1);
            x[j] = a * store.codebook[w] + m * (float) (u - 8);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = (mean[(d + j) >> 1] >> ((j & 1) * 4)) & 15;
            x[j] = a * store.codebook[sc::window(code, d + j, bits)] + m * (float) (u - 8);
        }
    }
    const float a0 = x[0] + x[1], a1 = x[0] - x[1];
    const float a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2, x[1] = a1 + a3, x[2] = a0 - a2, x[3] = a1 - a3;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, x[j], step);
            x[j] = lane & step ? other - x[j] : x[j] + other;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = __float2half_rn(x[j] * sc::UNROTATE_SCALE * (float) store.signs[d + j]);
}

}  // namespace basalt::models::museglimmer
