#pragma once
// The QuarkKV block codec, the format and its host reference (header only): basalt::kernels::seal for a head dimension
// of 256 and basalt::kernels::seal128 for 128. Both are seal_codec_body.inc, which differs only in the dimension: a
// block is 16 tokens of one KV head, D * b / 8 code bytes a token, a BF16 scale a token and a record of D / 2 + 16 bytes.

#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#define SEAL_HD __host__ __device__ inline
#else
#define SEAL_HD inline
#endif

#define BASALT_SEAL_NS seal
#define BASALT_SEAL_D 256
#include "basalt/kernels/seal_codec_body.inc"
#undef BASALT_SEAL_NS
#undef BASALT_SEAL_D

#define BASALT_SEAL_NS seal128
#define BASALT_SEAL_D 128
#include "basalt/kernels/seal_codec_body.inc"
#undef BASALT_SEAL_NS
#undef BASALT_SEAL_D
