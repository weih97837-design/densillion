// tests/kernels/seal_codec_test.cpp - the QuarkKV host codec: the format and the encoder at a head dimension of 256
// (bit for bit what seal_codec_frozen256.hpp holds), then the same codec at 128.
#include "basalt/kernels/seal_codec.hpp"

#include "seal_codec_frozen256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels::seal;

static int g_fail = 0;

#define CHECK(cond, msg)                                                              \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      std::printf("FAIL: %s (line %d)\n", (msg), __LINE__);                           \
      ++g_fail;                                                                       \
    }                                                                                 \
  } while (0)

static void test_codebook() {
  float cb[CODEBOOK];
  build_codebook(cb);
  std::vector<float> sorted(cb, cb + CODEBOOK);
  std::sort(sorted.begin(), sorted.end());
  int distinct = 1;
  for (int i = 1; i < CODEBOOK; ++i)
    if (sorted[i] != sorted[i - 1]) ++distinct;
  CHECK(distinct == 127, "codebook has 127 distinct values");
  double mean = 0.0;
  for (int i = 0; i < CODEBOOK; ++i) mean += cb[i];
  mean /= CODEBOOK;
  CHECK(std::fabs(mean) < 1e-9, "codebook mean is zero");
  double var = 0.0;
  for (int i = 0; i < CODEBOOK; ++i) { double d = cb[i] - mean; var += d * d; }
  var /= CODEBOOK;
  CHECK(std::fabs(std::sqrt(var) - 2.000764) < 1e-4, "codebook std is 2.000764");
  CHECK(*std::max_element(cb, cb + CODEBOOK) == 6.75f, "codebook max is 6.75");
  CHECK(*std::min_element(cb, cb + CODEBOOK) == -6.75f, "codebook min is -6.75");
}

static void test_rotation() {
  int8_t s[D];
  make_signs(s);
  int np = 0, nn = 0;
  for (int i = 0; i < D; ++i) { if (s[i] > 0) ++np; else if (s[i] < 0) ++nn; }
  CHECK(np == D / 2 && nn == D / 2, "signs are half +1 and half -1");
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int t = 0; t < 8; ++t) {
    float x[D], keep[D];
    for (int d = 0; d < D; ++d) x[d] = nd(rng);
    std::memcpy(keep, x, sizeof(keep));
    double n0 = 0.0, n1 = 0.0;
    for (int d = 0; d < D; ++d) n0 += double(x[d]) * x[d];
    rotate(x, s);
    for (int d = 0; d < D; ++d) n1 += double(x[d]) * x[d];
    CHECK(std::fabs(n1 - n0) <= 1e-5 * (n0 + 1.0), "rotate preserves the L2 norm");
    unrotate(x, s);
    double err = 0.0;
    for (int d = 0; d < D; ++d) err = std::max(err, static_cast<double>(std::fabs(x[d] - keep[d])));
    CHECK(err < 1e-4, "unrotate(rotate(x)) returns x");
  }
}

static void test_bf16() {
  const float vals[4] = {0.0f, 1.0f, -2.5f, 6.75f};
  for (int i = 0; i < 4; ++i)
    CHECK(from_bf16(to_bf16(vals[i])) == vals[i], "bf16 round trip is exact");
}

static void test_window() {
  for (int b : {2, 3, 4}) {
    const int N = D * b;
    const int ps[5] = {0, 1, N / 2, N - 2, N - 1};
    for (int k = 0; k < 5; ++k) {
      const int p = ps[k];
      uint8_t code[128];
      std::memset(code, 0, sizeof(code));
      code[p / 8] |= static_cast<uint8_t>(1u << (p % 8));
      int count = 0;
      bool bad = false;
      for (int d = 0; d < D && !bad; ++d) {
        uint32_t expect = 0;
        for (int j = 0; j < L; ++j)
          if ((b * d + j) % N == p) expect |= (1u << j);
        uint32_t got = window(code, d, b);
        if (got != expect) bad = true;
        if (expect != 0) ++count;
      }
      CHECK(!bad, "window places a single set bit correctly");
      CHECK(count >= 1 && count <= L, "set bit is seen by at most L windows");
    }
  }
}

static void test_encoder() {
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(20240517u);
  std::normal_distribution<double> nd(0.0, 2.0);
  const int bs[3] = {2, 3, 4};
  double mse[3];
  for (int k = 0; k < 3; ++k) {
    const int b = bs[k];
    std::vector<uint8_t> code(code_bytes(b));
    double acc = 0.0;
    for (int t = 0; t < 200; ++t) {
      float z[D];
      for (int d = 0; d < D; ++d) z[d] = static_cast<float>(nd(rng));
      encode_row(z, b, cb, code.data());
      for (int d = 0; d < D; ++d) {
        double e = double(z[d]) - cb[window(code.data(), d, b)];
        acc += e * e;
      }
    }
    mse[k] = acc / (200.0 * D) / 4.0;
    std::printf("encoder b=%d: mse/4 = %.6f\n", b, mse[k]);
  }
  CHECK(mse[0] < 0.078, "b=2 mse/4 below 0.078");
  CHECK(mse[1] < 0.024, "b=3 mse/4 below 0.024");
  CHECK(mse[2] < 0.0058, "b=4 mse/4 below 0.0058 (CPTC L = 10: 3.79 effective bits)");
  CHECK(mse[0] > mse[1] && mse[1] > mse[2], "mse decreases as b grows");
}

static void test_block() {
  CHECK(block_bytes(2) == 1200, "block_bytes(2) == 1200");
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int b : {2, 4}) {
    std::vector<float> off(D);
    for (int d = 0; d < D; ++d) off[d] = nd(rng);
    std::vector<float> x(BLOCK * D);
    for (int t = 0; t < BLOCK; ++t)
      for (int d = 0; d < D; ++d) x[t * D + d] = off[d] + 3.0f * nd(rng);
    const int nb = block_bytes(b);
    std::vector<uint8_t> buf(nb + 64, 0xA5);
    encode_block(x.data(), b, cb, buf.data());
    bool overrun = false;
    for (int i = nb; i < nb + 64; ++i)
      if (buf[i] != 0xA5) overrun = true;
    CHECK(!overrun, "encode_block writes nothing past block_bytes(b)");
    std::vector<float> y(BLOCK * D, 0.0f);
    decode_block(buf.data(), b, cb, y.data());
    double num = 0.0, den = 0.0;
    for (int i = 0; i < BLOCK * D; ++i) {
      double e = double(x[i]) - y[i];
      num += e * e;
      den += double(x[i]) * x[i];
    }
    std::printf("block b=%d: rel err = %.6f\n", b, num / den);
    CHECK(num / den < (b == 2 ? 0.12 : 0.01), "block round trip relative error");
    int mism = 0;
    for (int t = 0; t < BLOCK; ++t)
      for (int d = 0; d < D; ++d) {
        float v = decode_value(buf.data(), b, cb, t, d);
        uint32_t a = 0, c = 0;
        std::memcpy(&a, &v, 4);
        std::memcpy(&c, &y[t * D + d], 4);
        if (a != c) ++mism;
      }
    CHECK(mism == 0, "decode_value matches decode_block bit for bit");
  }
}

// The whole block codec (means, scales and trellis) on zero-mean Gaussian tokens: at 4 bits it must keep at least the
// paper's 3.79 effective bits (CPTC, L = 10), relative MSE 2^-7.58.
static void test_block_mse() {
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(4242u);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  const double limit[3] = {0.075, 0.022, 0.0052};
  for (int k = 0; k < 3; ++k) {
    const int b = 2 + k;
    std::vector<float> x(BLOCK * D), y(BLOCK * D);
    std::vector<uint8_t> buf(block_bytes(b));
    double num = 0.0, den = 0.0;
    for (int n = 0; n < 24; ++n) {
      for (auto& v : x) v = nd(rng);
      encode_block(x.data(), b, cb, buf.data());
      decode_block(buf.data(), b, cb, y.data());
      for (int i = 0; i < BLOCK * D; ++i) {
        const double e = double(x[i]) - y[i];
        num += e * e;
        den += double(x[i]) * x[i];
      }
    }
    std::printf("block b=%d: rel mse = %.6f (%.3f effective bits)\n", b, num / den, -0.5 * std::log2(num / den));
    CHECK(num / den < limit[k], "block codec relative MSE within its limit");
  }
}

// The scale tries are compared by what encode_row returns: the squared error of the codes it wrote.
static void test_encode_cost() {
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(77u);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  for (int b = 2; b <= 4; ++b) {
    float z[D];
    for (float& v : z) v = nd(rng);
    std::vector<uint8_t> code(code_bytes(b));
    const double cost = encode_row(z, b, cb, code.data());
    double err = 0.0;
    for (int d = 0; d < D; ++d) {
      const double e = double(z[d]) - cb[window(code.data(), d, b)];
      err += e * e;
    }
    CHECK(std::fabs(cost - err) < 1e-3 * err, "encode_row returns the squared error of its path");
  }
}

// The record's patches: they change PATCHES values at most, they lower the error, and a block with the bytes zero
// (an earlier version's) decodes without them.
static void test_patches() {
  if (!PATCHING) {
    std::printf("patches: off in this version (the encoder writes none)\n");
    return;
  }
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(91u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int b = 2; b <= 4; ++b) {
    std::vector<float> x(BLOCK * D), with(BLOCK * D), without(BLOCK * D);
    for (auto& v : x) v = nd(rng);
    for (int j = 0; j < PATCHES; ++j) x[(j * 2) * D + 5 + 31 * j] += 7.0f;   // values the codebook cannot reach
    std::vector<uint8_t> buf(block_bytes(b));
    encode_block(x.data(), b, cb, buf.data());
    decode_block(buf.data(), b, cb, with.data());
    std::vector<uint8_t> zeroed = buf;
    std::memset(zeroed.data() + BLOCK * code_bytes(b) + BLOCK * 2 + PATCH_AT, 0, 2 * PATCHES);
    decode_block(zeroed.data(), b, cb, without.data());
    double e_with = 0.0, e_without = 0.0;
    int changed = 0;
    for (int i = 0; i < BLOCK * D; ++i) {
      e_with += double(x[i] - with[i]) * (x[i] - with[i]);
      e_without += double(x[i] - without[i]) * (x[i] - without[i]);
      changed += with[i] != without[i];
    }
    std::printf("patches b=%d: %d values changed, squared error %.3f -> %.3f\n", b, changed, e_without, e_with);
    CHECK(changed >= 1 && changed <= PATCHES, "the patches change PATCHES values at most");
    CHECK(e_with < e_without, "the patches lower the error");
  }
}

// <x, y> / <x, x> of a block's reconstruction y: 1 when it is not shrunk.  The encoder's own scale shrinks it, most at 2
// bits; the unbiased one does not, and the decoder is the same.
static void test_unbiased() {
  float cb[CODEBOOK];
  build_codebook(cb);
  std::mt19937 rng(131u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int b = 2; b <= 4; ++b) {
    double ratio[2];
    for (int unbiased = 0; unbiased < 2; ++unbiased) {
      std::mt19937 same(rng);
      double xy = 0.0, xx = 0.0;
      for (int n = 0; n < 8; ++n) {
        std::vector<float> x(BLOCK * D), y(BLOCK * D);
        for (auto& v : x) v = nd(same);
        std::vector<uint8_t> buf(block_bytes(b));
        encode_block(x.data(), b, cb, buf.data(), unbiased != 0);
        decode_block(buf.data(), b, cb, y.data());
        for (int i = 0; i < BLOCK * D; ++i) {
          xy += double(x[i]) * y[i];
          xx += double(x[i]) * x[i];
        }
      }
      ratio[unbiased] = xy / xx;
    }
    std::printf("unbiased b=%d: <x,y>/<x,x> %.4f -> %.4f\n", b, ratio[0], ratio[1]);
    CHECK(std::fabs(ratio[1] - 1.0) < 0.006, "the unbiased scale leaves no shrinkage");
    if (b == 2) CHECK(ratio[0] < 0.97, "the encoder's own scale shrinks 2-bit blocks");
  }
}

static void test_key_signs() {
  int8_t s[D];
  key_signs(s, 64);
  int sum = 0, pair_sum = 0;
  bool unit = true, paired = true;
  for (int d = 0; d < D; ++d) {
    unit = unit && (s[d] == 1 || s[d] == -1);
    sum += s[d];
  }
  for (int d = 0; d < 32; ++d) {
    paired = paired && s[d] == s[d + 32];
    pair_sum += s[d];
  }
  CHECK(unit, "key signs are +1 or -1");
  CHECK(paired, "the two dimensions of a rotary pair share their sign");
  CHECK(sum == 0 && pair_sum == 0, "key signs are balanced");
}

static void test_quark_format() {
  CHECK(key_bits(QUARK_K3V2) == 3 && value_bits(QUARK_K3V2) == 2, "QuarkKV is K3V2");
  CHECK(head_bytes(QUARK_K3V2) == 1712 + 1200, "a head's seal block: 1712 B of keys, 1200 B of values");
  for (int b : {2, 3, 4}) CHECK(block_bytes(b) % 16 == 0, "the encoder's two outputs stay 16-byte aligned");
}

// A value in [-1, 1) from a counter: the same inputs on every host, with no library distribution in the way.
static float counter_noise(uint64_t& s) {
  s += 0x9E3779B97F4A7C15ull;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return static_cast<float>(static_cast<int32_t>(z >> 40)) * (1.0f / 8388608.0f) - 1.0f;
}

// Block `kind` of the fixed inputs: zero-mean rows, rows 40 times larger around a per-dimension offset, all zero, one row
// sixteen times.
static void fixed_block(int kind, int dim, uint64_t& seed, float* x) {
  std::vector<float> off(static_cast<size_t>(dim));
  for (int d = 0; d < dim; ++d) off[d] = kind == 1 ? 25.0f * counter_noise(seed) : 0.0f;
  for (int t = 0; t < BLOCK; ++t)
    for (int d = 0; d < dim; ++d) {
      float v = 0.0f;
      for (int k = 0; k < 4; ++k) v += counter_noise(seed);
      if (kind == 1) v = off[d] + 40.0f * v;
      if (kind == 2) v = 0.0f;
      x[t * dim + d] = kind == 3 && t > 0 ? x[d] : v;
    }
}

// The codec at D = 256 against the copy frozen before it took its dimension as a parameter: the tables, the rotation,
// the encoded bytes (the encoder's own scale and the unbiased one, every width) and the decoded values, bit for bit.
// The bytes' hash is printed for the record; the comparison needs no constant, so it holds on every compiler.
static void test_frozen256() {
  namespace frozen = basalt::kernels::seal_frozen256;
  CHECK(D == frozen::D && RECORD_BYTES == frozen::RECORD_BYTES && PATCH_AT == frozen::PATCH_AT && PAD == frozen::PAD,
        "D = 256: the format's constants");
  float cb[CODEBOOK], cb0[frozen::CODEBOOK];
  build_codebook(cb);
  frozen::build_codebook(cb0);
  CHECK(std::memcmp(cb, cb0, sizeof(cb)) == 0, "D = 256: the codebook");
  int8_t s[D], s0[D], ks[D], ks0[D];
  make_signs(s);
  frozen::make_signs(s0);
  key_signs(ks, 64);
  frozen::key_signs(ks0, 64);
  CHECK(std::memcmp(s, s0, sizeof(s)) == 0 && std::memcmp(ks, ks0, sizeof(ks)) == 0, "D = 256: the signs");

  uint64_t seed = 256, hash = 0xCBF29CE484222325ull;
  size_t total = 0;
  bool rot_ok = true, bytes_ok = true, values_ok = true, back_ok = true;
  std::vector<float> x(BLOCK * D), x0(BLOCK * D), y(BLOCK * D), y0(BLOCK * D);
  for (int b = 2; b <= 4; ++b) {
    CHECK(block_bytes(b) == frozen::block_bytes(b) && code_bytes(b) == frozen::code_bytes(b), "D = 256: a block's bytes");
    const size_t nb = static_cast<size_t>(block_bytes(b));
    std::vector<uint8_t> buf(nb), buf0(nb);
    for (int kind = 0; kind < 4; ++kind) {
      fixed_block(kind, D, seed, x.data());
      x0 = x;
      for (int t = 0; t < BLOCK; ++t) {
        rotate(x.data() + t * D, s);
        frozen::rotate(x0.data() + t * D, s0);
      }
      rot_ok = rot_ok && std::memcmp(x.data(), x0.data(), sizeof(float) * x.size()) == 0;
      for (int unbiased = 0; unbiased < 2; ++unbiased) {
        encode_block(x.data(), b, cb, buf.data(), unbiased != 0);
        frozen::encode_block(x0.data(), b, cb0, buf0.data(), unbiased != 0);
        bytes_ok = bytes_ok && std::memcmp(buf.data(), buf0.data(), nb) == 0;
        for (size_t i = 0; i < nb; ++i) hash = (hash ^ buf[i]) * 0x100000001B3ull;
        total += nb;
        decode_block(buf.data(), b, cb, y.data());
        frozen::decode_block(buf0.data(), b, cb0, y0.data());
        values_ok = values_ok && std::memcmp(y.data(), y0.data(), sizeof(float) * y.size()) == 0;
        for (int t = 0; t < BLOCK; ++t) {
          unrotate(y.data() + t * D, s);
          frozen::unrotate(y0.data() + t * D, s0);
        }
        back_ok = back_ok && std::memcmp(y.data(), y0.data(), sizeof(float) * y.size()) == 0;
      }
    }
  }
  std::printf("frozen256: %zu encoded bytes, FNV-1a %016llx\n", total, static_cast<unsigned long long>(hash));
  CHECK(rot_ok, "D = 256: rotate is the frozen codec's, bit for bit");
  CHECK(bytes_ok, "D = 256: encode_block writes the frozen codec's bytes");
  CHECK(values_ok, "D = 256: decode_block gives the frozen codec's values, bit for bit");
  CHECK(back_ok, "D = 256: unrotate is the frozen codec's, bit for bit");
}

// ---------------------------------------------------------------------------
// The codec at a head dimension of 128 (basalt::kernels::seal128)
// ---------------------------------------------------------------------------

namespace s128 = basalt::kernels::seal128;

static void test_format128() {
  CHECK(s128::D == 128 && s128::BLOCK == 16 && s128::RECORD_BYTES == 80, "D = 128: 16 tokens a block, an 80-byte record");
  CHECK(s128::code_bytes(3) == 48 && s128::code_bytes(2) == 32, "D = 128: 48 code bytes a key, 32 a value");
  CHECK(s128::key_bytes(s128::QUARK_K3V2) == 880 && s128::value_bytes(s128::QUARK_K3V2) == 624 &&
            s128::head_bytes(s128::QUARK_K3V2) == 1504,
        "D = 128: a head's seal block is 880 B of keys and 624 B of values");
  for (int b : {2, 3, 4}) {
    CHECK(s128::block_bytes(b) % 16 == 0, "D = 128: the encoder's two outputs stay 16-byte aligned");
    CHECK(s128::code_bytes(b) % 4 == 0, "D = 128: a token's codes are whole 32-bit words");
  }
  CHECK(s128::BLOCK * s128::D <= 4096, "D = 128: a patch's 12-bit index reaches every value of a block");
  float cb[CODEBOOK], cb128[s128::CODEBOOK];
  build_codebook(cb);
  s128::build_codebook(cb128);
  CHECK(std::memcmp(cb, cb128, sizeof(cb)) == 0, "D = 128: the codebook is the one of D = 256");
}

// rotate stores H diag(s) x / 8: twice the squared norm; unrotate returns x; a query rotated with unrotate's scale keeps
// its dot product with a rotated key.
static void test_rotation128() {
  const int n = s128::D;
  int8_t s[s128::D];
  s128::make_signs(s);
  int sum = 0;
  for (int i = 0; i < n; ++i) sum += s[i];
  CHECK(sum == 0, "D = 128: signs are half +1 and half -1");
  uint64_t seed = 128;
  for (int t = 0; t < 8; ++t) {
    float k[s128::D], q[s128::D], keep[s128::D];
    double n0 = 0.0, n1 = 0.0, dot0 = 0.0, dot1 = 0.0, err = 0.0;
    for (int d = 0; d < n; ++d) {
      k[d] = keep[d] = counter_noise(seed);
      q[d] = counter_noise(seed);
      n0 += double(k[d]) * k[d];
      dot0 += double(q[d]) * k[d];
    }
    s128::rotate(k, s);
    for (int d = 0; d < n; ++d) q[d] *= static_cast<float>(s[d]);
    s128::fwht(q, s128::UNROTATE_SCALE);
    for (int d = 0; d < n; ++d) {
      n1 += double(k[d]) * k[d];
      dot1 += double(q[d]) * k[d];
    }
    CHECK(std::fabs(n1 - 2.0 * n0) <= 1e-5 * (n0 + 1.0), "D = 128: rotate doubles the squared norm");
    CHECK(std::fabs(dot1 - dot0) <= 1e-4 * (std::fabs(dot0) + 1.0), "D = 128: a rotated query keeps its dot product");
    s128::unrotate(k, s);
    for (int d = 0; d < n; ++d) err = std::max(err, static_cast<double>(std::fabs(k[d] - keep[d])));
    CHECK(err < 1e-4, "D = 128: unrotate(rotate(x)) returns x");
  }
}

static void test_window128() {
  for (int b : {2, 3, 4}) {
    const int N = s128::D * b;
    const int ps[5] = {0, 1, N / 2, N - 2, N - 1};
    for (int k = 0; k < 5; ++k) {
      const int p = ps[k];
      uint8_t code[64];
      std::memset(code, 0, sizeof(code));
      code[p / 8] |= static_cast<uint8_t>(1u << (p % 8));
      bool bad = false;
      for (int d = 0; d < s128::D && !bad; ++d) {
        uint32_t expect = 0;
        for (int j = 0; j < s128::L; ++j)
          if ((b * d + j) % N == p) expect |= (1u << j);
        if (s128::window(code, d, b) != expect) bad = true;
      }
      CHECK(!bad, "D = 128: window places a single set bit correctly");
    }
  }
}

// The round trip: blocks with a per-dimension mean, every width, the encoder's own scale and the unbiased one. The
// limits are the relative errors of D = 256 with room for a row half as long.
static void test_block128() {
  const int n = s128::BLOCK * s128::D;
  float cb[s128::CODEBOOK];
  s128::build_codebook(cb);
  const double limit[3] = {0.12, 0.04, 0.012};
  uint64_t seed = 1280;
  for (int b = 2; b <= 4; ++b) {
    const int nb = s128::block_bytes(b);
    double num[2] = {0.0, 0.0}, den = 0.0, xy = 0.0;
    bool overrun = false;
    int mism = 0;
    for (int blk = 0; blk < 8; ++blk) {
      std::vector<float> x(n), y(n);
      std::vector<float> off(s128::D);
      for (int d = 0; d < s128::D; ++d) off[d] = blk % 2 ? counter_noise(seed) : 0.0f;
      for (int i = 0; i < n; ++i) {
        float v = 0.0f;
        for (int k = 0; k < 4; ++k) v += counter_noise(seed);
        x[i] = off[i % s128::D] + 3.0f * v;
        den += double(x[i]) * x[i];
      }
      for (int unbiased = 0; unbiased < 2; ++unbiased) {
        std::vector<uint8_t> buf(nb + 64, 0xA5);
        s128::encode_block(x.data(), b, cb, buf.data(), unbiased != 0);
        for (int i = nb; i < nb + 64; ++i) overrun = overrun || buf[i] != 0xA5;
        s128::decode_block(buf.data(), b, cb, y.data());
        for (int i = 0; i < n; ++i) {
          num[unbiased] += (double(x[i]) - y[i]) * (double(x[i]) - y[i]);
          if (unbiased) xy += double(x[i]) * y[i];
          const float v = s128::decode_value(buf.data(), b, cb, i / s128::D, i % s128::D);
          mism += std::memcmp(&v, &y[i], 4) != 0;
        }
      }
    }
    std::printf("D=128 block b=%d: rel err %.6f, unbiased %.6f, <x,y>/<x,x> %.4f\n", b, num[0] / den, num[1] / den, xy / den);
    CHECK(!overrun, "D = 128: encode_block writes nothing past block_bytes(b)");
    CHECK(num[0] / den < limit[b - 2] && num[1] / den < limit[b - 2], "D = 128: block round trip relative error");
    CHECK(std::fabs(xy / den - 1.0) < 0.01, "D = 128: the unbiased scale leaves no shrinkage");
    CHECK(mism == 0, "D = 128: decode_value matches decode_block bit for bit");
  }
}

// The device encoder rotates a block's rows once (its mean kernel, in place) and the Viterbi search codes them as
// they lie. The two butterflies a kernel runs, a row at a time and the block's 16 rows together (each a thread a
// dimension, a stage a barrier), are rotate() bit for bit, and a record coded from the rows rotated either way is the
// reference's own: the QuarkKV widths at D = 128 with the unbiased scale.
static void test_rotate_once() {
  const int n = s128::D;
  float cb[s128::CODEBOOK];
  s128::build_codebook(cb);
  int8_t signs[n];
  s128::make_signs(signs);
  // one stage of the butterfly over `rows` rows of `n`, as the kernels index it: thread t pairs base + grp with
  // base + grp + len
  auto stage = [n](float* rows, int count, int len) {
    std::vector<float> from(rows, rows + static_cast<size_t>(count) * n);
    for (int r = 0; r < count; ++r)
      for (int t = 0; t < n; ++t) {
        const int grp = t & (2 * len - 1);
        if (grp >= len) continue;
        const int base = t - grp;
        const float u = from[static_cast<size_t>(r) * n + base + grp], v = from[static_cast<size_t>(r) * n + base + grp + len];
        rows[static_cast<size_t>(r) * n + base + grp] = u + v;
        rows[static_cast<size_t>(r) * n + base + grp + len] = u - v;
      }
  };
  uint64_t seed = 12800;
  bool rows_ok = true, bytes_ok = true;
  for (int b : {s128::key_bits(s128::QUARK_K3V2), s128::value_bits(s128::QUARK_K3V2)}) {
    const size_t nb = static_cast<size_t>(s128::block_bytes(b));
    std::vector<uint8_t> got(nb), ref_bytes(nb);
    for (int blk = 0; blk < 8; ++blk) {
      std::vector<float> x(s128::BLOCK * n), one, many, ref;
      for (int t = 0; t < s128::BLOCK; ++t)
        for (int d = 0; d < n; ++d) {
          float v = 0.0f;
          for (int k = 0; k < 4; ++k) v += counter_noise(seed);
          x[static_cast<size_t>(t) * n + d] = (blk % 2 ? 4.0f * counter_noise(seed) : 0.0f) + 3.0f * v;
        }
      one = many = ref = x;
      for (int t = 0; t < s128::BLOCK; ++t) {   // a row at a time, as the search kernel's butterfly
        float* r = one.data() + static_cast<size_t>(t) * n;
        for (int d = 0; d < n; ++d) r[d] *= static_cast<float>(signs[d]);
        for (int len = 1; len < n; len <<= 1) stage(r, 1, len);
        for (int d = 0; d < n; ++d) r[d] *= s128::ROTATE_SCALE;
      }
      for (int t = 0; t < s128::BLOCK; ++t)   // the block's rows together, as the mean kernel's
        for (int d = 0; d < n; ++d) many[static_cast<size_t>(t) * n + d] *= static_cast<float>(signs[d]);
      for (int len = 1; len < n; len <<= 1) stage(many.data(), s128::BLOCK, len);
      for (auto& v : many) v *= s128::ROTATE_SCALE;
      for (int t = 0; t < s128::BLOCK; ++t) s128::rotate(ref.data() + static_cast<size_t>(t) * n, signs);
      rows_ok = rows_ok && std::memcmp(one.data(), ref.data(), sizeof(float) * ref.size()) == 0 &&
                std::memcmp(many.data(), ref.data(), sizeof(float) * ref.size()) == 0;
      s128::encode_block(many.data(), b, cb, got.data(), true);
      s128::encode_block(ref.data(), b, cb, ref_bytes.data(), true);
      bytes_ok = bytes_ok && std::memcmp(got.data(), ref_bytes.data(), nb) == 0;
    }
  }
  CHECK(rows_ok, "D = 128: the kernels' two butterflies are rotate(), bit for bit");
  CHECK(bytes_ok, "D = 128: a record coded from rows rotated once is the reference's");
  std::printf("rotate once: D = 128, K3 and V2 with the unbiased scale, 8 blocks each: both butterflies are rotate() and "
              "the records the reference's (%s, %s)\n",
              rows_ok ? "yes" : "NO", bytes_ok ? "yes" : "NO");
}

int main() {
  test_frozen256();
  test_format128();
  test_rotation128();
  test_window128();
  test_block128();
  test_rotate_once();
  test_quark_format();
  test_encode_cost();
  test_patches();
  test_unbiased();
  test_key_signs();
  test_codebook();
  test_rotation();
  test_bf16();
  test_window();
  test_encoder();
  test_block();
  test_block_mse();
  if (g_fail != 0) {
    std::printf("%d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
