#pragma once
// The sealed K/V's block codec on the device (seal_codec.hpp is the format and the host reference).
#include <cstdint>

namespace basalt::kernels {

// x: n_blocks * 16 rows of 256 floats; `signs` rotates them first, and x then holds the rotated rows (a gated-off
// block's stay as they are); null: they are rotated already. out: n_blocks * seal::block_bytes(b).
// `gates` (optional, device): block i is encoded only while gates[i / blocks_per_gate] != 0, so a captured graph
// can carry the launch and pay for it only when there is a block to seal.
void seal_encode_blocks(float* x, int n_blocks, int b, const float* cb, const int8_t* signs, uint8_t* out,
                        void* stream, const int32_t* gates = nullptr, int blocks_per_gate = 1, bool unbiased = false);
// The encoder's work, for measuring: `tries` scales a token (1 to seal::SCALE_TRIES) and whether blocks are patched.
// Set before the first encode (and before a graph is captured).
void seal_set_encoder(int tries, bool patches);

// out: n_blocks * 16 rows of 256 floats, rotated back.
void seal_decode_blocks(const uint8_t* in, int n_blocks, int b, const float* cb, const int8_t* signs, float* out,
                        void* stream);

// The encoder and the decoder at a head dimension of 128 (the seal128 codec): rows of 128 floats, blocks of
// seal128::block_bytes(b); x holds the rotated rows after an encode.
void seal128_encode_blocks(float* x, int n_blocks, int b, const float* cb, const int8_t* signs, uint8_t* out,
                           void* stream, const int32_t* gates = nullptr, int blocks_per_gate = 1, bool unbiased = false);
void seal128_decode_blocks(const uint8_t* in, int n_blocks, int b, const float* cb, const int8_t* signs, float* out,
                           void* stream);

}  // namespace basalt::kernels
