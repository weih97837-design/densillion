// src/kernels/cuda/seal.cu - the device QuarkKV block codec at a head dimension of 256: seal_body.inc over
// basalt::kernels::seal (seal_codec.hpp).

#include "basalt/kernels/seal.hpp"
#include "basalt/kernels/seal_codec.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::kernels {

namespace {
namespace codec = seal;
}  // namespace

#include "seal_body.inc"

void seal_encode_blocks(const float* x, int n_blocks, int b, const float* cb, const int8_t* signs, uint8_t* out,
                        void* stream, const int32_t* gates, int blocks_per_gate, bool unbiased) {
    encode_blocks(x, n_blocks, b, cb, signs, out, stream, gates, blocks_per_gate, unbiased);
}

void seal_set_encoder(int tries, bool patches) { set_encoder(tries, patches); }

void seal_decode_blocks(const uint8_t* in, int n_blocks, int b, const float* cb, const int8_t* signs, float* out,
                        void* stream) {
    decode_blocks(in, n_blocks, b, cb, signs, out, stream);
}

}  // namespace basalt::kernels
