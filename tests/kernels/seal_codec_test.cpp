// tests/kernels/seal_codec_test.cpp
#include "basalt/kernels/seal_codec.hpp"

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

int main() {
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
