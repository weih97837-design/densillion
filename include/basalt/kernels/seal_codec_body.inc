// include/basalt/kernels/seal_codec_body.inc - the QuarkKV block codec (the format and its host reference) for one head
// dimension. seal_codec.hpp includes it once per dimension, with BASALT_SEAL_NS the namespace and BASALT_SEAL_D the
// dimension (a power of two, 64 at least: a row's code bytes are whole 32-bit words, a block's parts 16-byte aligned).

namespace basalt::kernels::BASALT_SEAL_NS {

constexpr int D = BASALT_SEAL_D;
constexpr int BLOCK = 16;
constexpr int L = 10;
constexpr int CODEBOOK = 1024;
constexpr int RECORD_BYTES = D / 2 + 16;

SEAL_HD constexpr int code_bytes(int b) { return D * b / 8; }

// The 14 record bytes after the block mean (D / 2 bytes of 4-bit means, then their BF16 scale) patch the block's worst
// values: PATCHES halfwords, each a value's index in the block (token * D + dimension, the low 12 bits) and above it a
// signed 4-bit delta in steps of PATCH_STEP times that token's scale.  A delta of 0 changes nothing, so a block with the
// bytes zero (an earlier version's) decodes as it did.  On real K/V: about 2.5% less error for keys and values.
constexpr int PATCHES = 7;
constexpr int PATCH_AT = D / 2 + 2;   // in the record
constexpr float PATCH_STEP = 0.25f;
// v0.8.4 writes no patches (they changed nothing a run could measure and cost the decoder a loop): the bytes stay zero as
// they were in v0.8.2, and the readers skip them.  The code and the format stay for a later version.
constexpr bool PATCHING = false;

// A rounded product and difference: the device compiler must not fuse them, the host codec rounds twice.
SEAL_HD float mul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
SEAL_HD float sub_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, -b);
#else
    return a - b;
#endif
}

SEAL_HD float add_rn(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

// The delta that corrects a value whose error is `diff`, with steps of `step`, and the squared error it removes.
SEAL_HD int patch_delta(float diff, float step, float& gain) {
    float r = rintf(diff / step);
    r = r < -8.0f ? -8.0f : r > 7.0f ? 7.0f : r;
    const float rest = sub_rn(diff, mul_rn(r, step));
    gain = sub_rn(mul_rn(diff, diff), mul_rn(rest, rest));
    return static_cast<int>(r);
}
SEAL_HD int patch_index(uint32_t word) { return static_cast<int>(word & 0xFFFu); }
SEAL_HD float patch_value(uint32_t word, float scale) {
    int q = static_cast<int>((word >> 12) & 15u);
    if (q >= 8) q -= 16;
    return scale * PATCH_STEP * static_cast<float>(q);
}

// A token's stored scale is scale_gain(b) * rho / 2, where rho is the row's RMS: coding the row a little below the
// codebook's own level (std 2) trades some overload error for less granular error. On Gaussian rows this lowers the
// MSE by about 6% at 4 bits (3.79 -> 3.84 effective bits) and 5% at 3; 2 bits is flat. The decoder reads only the
// stored scale, so blocks sealed with any gain decode alike.
SEAL_HD constexpr float scale_gain(int b) { return b == 2 ? 1.04f : 1.12f; }

// The encoder codes a token once with each of these on top of scale_gain and keeps the scale with the smallest coding
// error: on real K/V that is 2% less error for keys and 1% for values than the first alone (the best factor varies
// by token, so no single constant gets it).  It costs the encoder SCALE_TRIES searches.  The first is 1: a tie keeps it.
constexpr int SCALE_TRIES = 1;
SEAL_HD constexpr float scale_try(int i) { return i == 0 ? 1.0f : i == 1 ? 0.95f : 1.05f; }

SEAL_HD constexpr int block_bytes(int b) {
    return BLOCK * code_bytes(b) + BLOCK * 2 + RECORD_BYTES;
}

// A K/V format: the keys' bits a value << 4 | the values'.  QuarkKV (--kv quark) is K3V2 - attention suffers more
// from a coarse key than from a coarse value; the other widths are for measurements only (BASALT_QUARK_BITS).  A seal
// block in the store is every KV head's key block, then every head's value block.
constexpr int QUARK_K3V2 = 0x32;
SEAL_HD constexpr int key_bits(int f) { return f >> 4; }
SEAL_HD constexpr int value_bits(int f) { return f & 15; }
SEAL_HD constexpr int key_bytes(int f) { return block_bytes(key_bits(f)); }
SEAL_HD constexpr int value_bytes(int f) { return block_bytes(value_bits(f)); }
SEAL_HD constexpr int head_bytes(int f) { return key_bytes(f) + value_bytes(f); }

// ---------------------------------------------------------------------------
// bfloat16 helpers
// ---------------------------------------------------------------------------

SEAL_HD uint16_t to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

SEAL_HD float from_bf16(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Codebook
// ---------------------------------------------------------------------------

inline int seal_hash(int w) {
    uint32_t u = static_cast<uint32_t>(w);
    uint32_t hi = ((0x39C0u * u) & 0xFFFFu) >> 10;
    uint32_t lo = ((0x4E00u * u) & 0xFFFFu) >> 10;
    return static_cast<int>(hi + lo);
}

// Acklam rational approximation + one Halley refinement step (std::erfc).
inline double seal_invcdf(double p) {
    static const double a[6] = {
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00};
    static const double b[5] = {
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[4] = {
         7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00};
    const double plo = 0.02425;
    const double phi = 1.0 - 0.02425;

    double x;
    if (p < plo) {
        double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= phi) {
        double q = p - 0.5;
        double r = q * q;
        x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    double e = 0.5 * std::erfc(-x * 0.70710678118654752440) - p;
    double u = e * 2.50662827463100024161 * std::exp(0.5 * x * x);
    x = x - u / (1.0 + 0.5 * x * u);
    return x;
}

// pdf(invcdf(p)); 0 for p <= 0 or p >= 1
inline double seal_pdfq(double p) {
    if (!(p > 0.0) || !(p < 1.0)) return 0.0;
    double x = seal_invcdf(p);
    return 0.398942280401432677935274465474919 * std::exp(-0.5 * x * x);
}

inline void build_codebook(float out[CODEBOOK]) {
    int cnt[127];
    for (int i = 0; i < 127; ++i) cnt[i] = 0;
    for (int w = 0; w < CODEBOOK; ++w) ++cnt[seal_hash(w)];

    double cum[128];
    cum[0] = 0.0;
    for (int i = 0; i < 127; ++i) cum[i + 1] = cum[i] + static_cast<double>(cnt[i]);

    double bnd[128];
    for (int i = 0; i < 128; ++i)
        bnd[i] = (cum[i] + 1024.0 - cum[127 - i]) / 2048.0;

    double tab[64];
    for (int i = 0; i < 64; ++i) tab[i] = 0.0;
    for (int i = 0; i < 64; ++i) {
        double lo = bnd[i];
        double hi = bnd[i + 1];
        if (hi <= lo) { tab[i] = 0.0; continue; }
        double t = (seal_pdfq(lo) - seal_pdfq(hi)) / (hi - lo);
        double v = 2.0 * t;
        double av = std::fabs(v);
        double q = (av < 2.0) ? (1.0 / 32.0) : ((av < 4.0) ? (1.0 / 16.0) : (1.0 / 8.0));
        v = std::round(v / q) * q;
        tab[i] = v;
    }

    for (int w = 0; w < CODEBOOK; ++w) {
        int hv = seal_hash(w);
        out[w] = (hv < 64) ? static_cast<float>(tab[hv])
                           : static_cast<float>(-tab[126 - hv]);
    }
}

// ---------------------------------------------------------------------------
// Rotation  R = H diag(s)
// ---------------------------------------------------------------------------

inline void make_signs(int8_t s[D]) {
    for (int i = 0; i < D / 2; ++i) s[i] = 1;
    for (int i = D / 2; i < D; ++i) s[i] = -1;

    uint64_t st = 0;
    auto next = [&st]() -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };

    for (int i = D - 1; i >= 1; --i) {
        int j = static_cast<int>(next() % static_cast<uint64_t>(i + 1));
        int8_t tmp = s[i];
        s[i] = s[j];
        s[j] = tmp;
    }
}

// The engine's key signs: balanced, and equal within each rotary pair (d, d + n_rot / 2), so that they commute with
// RoPE and can be applied once, to the weights of the Q and K norms (load/weights.cpp).  A key is then H diag(s) k,
// as SealKV rotates it, and q . k is the same bits.  Fisher-Yates over SplitMix64: seed 1 the pairs, 2 the rest.
inline void key_signs(int8_t s[D], int n_rot) {
    auto shuffled = [](int8_t* v, int n, uint64_t st) {
        for (int i = 0; i < n; ++i) v[i] = i < n / 2 ? 1 : -1;
        for (int i = n - 1; i >= 1; --i) {
            st += 0x9E3779B97F4A7C15ull;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z ^= z >> 31;
            const int j = static_cast<int>(z % static_cast<uint64_t>(i + 1));
            const int8_t t = v[i];
            v[i] = v[j];
            v[j] = t;
        }
    };
    const int half = n_rot / 2;
    int8_t pair[D], rest[D];
    shuffled(pair, half, 1);
    shuffled(rest, D - n_rot, 2);
    for (int d = 0; d < D; ++d) s[d] = d < n_rot ? pair[d % half] : rest[d - n_rot];
}

// x = scale * H x, H the Walsh-Hadamard matrix of order D (H H = D I).
SEAL_HD void fwht(float x[D], float scale) {
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < D; ++i) x[i] *= scale;
}

// The two scales are powers of two with the product 1 / D, so unrotate undoes rotate and neither rounds. At D = 256
// they are equal and the rotation is orthonormal; at D = 128 the stored vector is H diag(s) x / 8 (its norm is the
// row's times sqrt(2)) and a query rotated with UNROTATE_SCALE keeps its dot product with it.
constexpr float ROTATE_SCALE = 16.0f / D;
constexpr float UNROTATE_SCALE = 1.0f / 16.0f;

SEAL_HD void rotate(float x[D], const int8_t* s) {
    for (int d = 0; d < D; ++d) x[d] *= static_cast<float>(s[d]);
    fwht(x, ROTATE_SCALE);
}

SEAL_HD void unrotate(float x[D], const int8_t* s) {
    fwht(x, UNROTATE_SCALE);
    for (int d = 0; d < D; ++d) x[d] *= static_cast<float>(s[d]);
}

// ---------------------------------------------------------------------------
// Trellis
// ---------------------------------------------------------------------------

SEAL_HD uint32_t window(const uint8_t* code, int d, int b) {
    const int nbits = D * b;
    const int start = b * d;
    uint32_t w = 0;
    for (int k = 0; k < L; ++k) {
        int p = (start + k) % nbits;
        uint32_t bit = (static_cast<uint32_t>(code[p >> 3]) >> (p & 7)) & 1u;
        w |= (bit << k);
    }
    return w;
}

// The scale that leaves a token's residual `e` unbiased under its codewords c: <e, e> / <e, c>.  The scale the search
// codes with is near the least-error one, whose reconstruction is shrunk (<e, a c> < <e, e>: about 1% for keys and 4%
// for values on real K/V), while the cells that are never coded are not.  0 when the codewords carry nothing of e.
//
// Both sums add adjacent pairs level by level (D is a power of two): the order a thread block reduces in parallel
// (seal_body.inc), so the encoder kernel does not walk the D values on one thread and stays bit for bit with this.
SEAL_HD float unbiased_scale(const float* e, const uint8_t* code, const float* cb, int b) {
    float ee[D], ec[D];
    for (int d = 0; d < D; ++d) {
        ee[d] = mul_rn(e[d], e[d]);
        ec[d] = mul_rn(e[d], cb[window(code, d, b)]);
    }
    for (int s = 1; s < D; s *= 2)
        for (int d = 0; d < D; d += 2 * s) {
            ee[d] = add_rn(ee[d], ee[d + s]);
            ec[d] = add_rn(ec[d], ec[d + s]);
        }
    return ec[0] > 0.0f ? ee[0] / ec[0] : 0.0f;
}

// ---------------------------------------------------------------------------
// Encoder (host only)
// ---------------------------------------------------------------------------

// Tail-biting search in two passes: a free Viterbi over the last and first PAD values picks the state at the seam,
// then a second one over the D values starts and ends in that state, so every window decodes as it was costed.
constexpr int PAD = 16;

inline float encode_row(const float z[D], int b, const float cb[CODEBOOK], uint8_t* code) {
    const int SH = L - b;
    const int S = 1 << SH;
    const int NA = 1 << b;
    const int nbits = D * b;

    std::memset(code, 0, static_cast<size_t>(code_bytes(b)));

    std::vector<float> cur(static_cast<size_t>(S), 0.0f), nxt(static_cast<size_t>(S));
    std::vector<int> bp(static_cast<size_t>(D) * static_cast<size_t>(S), 0);   // predecessor state, [step][state]

    auto step = [&](int i, float zd) {
        for (int ns = 0; ns < S; ++ns) nxt[ns] = 1e30f;
        for (int ps = 0; ps < S; ++ps) {
            for (int a = 0; a < NA; ++a) {
                const int w = ps | (a << SH);
                const float diff = zd - cb[w];
                const float nc = cur[ps] + diff * diff;
                const int ns = w >> b;
                if (nc < nxt[ns]) { nxt[ns] = nc; bp[static_cast<size_t>(i) * S + ns] = ps; }
            }
        }
        cur.swap(nxt);
    };

    // pass 1: values -PAD .. PAD-1 (circular)
    for (int i = 0; i < 2 * PAD; ++i) step(i, z[(i - PAD + D) % D]);
    int st = 0;
    for (int s = 1; s < S; ++s) {
        if (cur[s] < cur[st]) st = s;
    }
    for (int i = 2 * PAD - 1; i >= PAD; --i) st = bp[static_cast<size_t>(i) * S + st];
    const int seam = st;

    // pass 2: values 0 .. D-1, from the seam state back to it
    for (int s = 0; s < S; ++s) cur[s] = (s == seam) ? 0.0f : 1e30f;
    for (int t = 0; t < D; ++t) step(t, z[t]);
    for (int t = D - 1; t >= 0; --t) {
        const int a = st >> (L - 2 * b);
        const int base = b * t + SH;
        for (int j = 0; j < b; ++j) {
            if ((a >> j) & 1) {
                const int p = (base + j) % nbits;
                code[p >> 3] = static_cast<uint8_t>(code[p >> 3] | static_cast<uint8_t>(1u << (p & 7)));
            }
        }
        st = bp[static_cast<size_t>(t) * S + st];
    }
    return cur[static_cast<size_t>(seam)];   // the squared error of the path taken, in z's units
}

// ---------------------------------------------------------------------------
// Block codec (host only)
// ---------------------------------------------------------------------------

inline void encode_block(const float* x, int b, const float cb[CODEBOOK], uint8_t* out, bool unbiased = false) {
    const int cbn = code_bytes(b);

    float mu[D];
    for (int d = 0; d < D; ++d) {
        float p[8];
        for (int k = 0; k < 8; ++k)
            p[k] = x[static_cast<size_t>(2 * k) * D + d] + x[static_cast<size_t>(2 * k + 1) * D + d];
        float q[4];
        for (int k = 0; k < 4; ++k) q[k] = p[2 * k] + p[2 * k + 1];
        float r[2];
        for (int k = 0; k < 2; ++k) r[k] = q[2 * k] + q[2 * k + 1];
        mu[d] = (r[0] + r[1]) * (1.0f / 16.0f);
    }

    float maxabs = 0.0f;
    for (int d = 0; d < D; ++d) {
        float v = std::fabs(mu[d]);
        if (v > maxabs) maxabs = v;
    }

    const uint16_t msc = to_bf16(maxabs / 7.0f);
    const float m = from_bf16(msc);

    int u[D];
    float muhat[D];
    if (m == 0.0f) {
        for (int d = 0; d < D; ++d) { u[d] = 8; muhat[d] = 0.0f; }
    } else {
        for (int d = 0; d < D; ++d) {
            long v = std::lrintf(mu[d] / m) + 8;
            if (v < 0) v = 0;
            if (v > 15) v = 15;
            u[d] = static_cast<int>(v);
            muhat[d] = m * static_cast<float>(u[d] - 8);
        }
    }

    uint8_t* codes = out;
    uint8_t* scales = out + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn);
    uint8_t* rec = scales + static_cast<size_t>(BLOCK) * 2u;

    // the PATCHES values whose patch removes the most error, largest first, equal ones in index order
    [[maybe_unused]] float patch_gain[PATCHES] = {};
    uint16_t patch_word[PATCHES] = {};

    for (int t = 0; t < BLOCK; ++t) {
        const float* xr = x + static_cast<size_t>(t) * static_cast<size_t>(D);
        float e[D];
        for (int d = 0; d < D; ++d) e[d] = xr[d] - muhat[d];

        float mean_e = 0.0f;
        for (int d = 0; d < D; ++d) mean_e += e[d];
        mean_e *= (1.0f / static_cast<float>(D));

        float var = 0.0f;
        for (int d = 0; d < D; ++d) {
            float dd = e[d] - mean_e;
            var += dd * dd;
        }
        var *= (1.0f / static_cast<float>(D));

        float rho = std::sqrt(var);
        if (!(rho > 1e-12f)) rho = 1e-12f;

        uint8_t* code = codes + static_cast<size_t>(t) * static_cast<size_t>(cbn);
        std::vector<uint8_t> trial(static_cast<size_t>(cbn));
        uint16_t sc = 0;
        float best = 0.0f;
        for (int k = 0; k < SCALE_TRIES; ++k) {
            const uint16_t s = to_bf16(rho * (scale_gain(b) * 0.5f * scale_try(k)));
            const float a = from_bf16(s);
            if (a == 0.0f) break;
            float z[D];
            for (int d = 0; d < D; ++d) z[d] = e[d] / a;
            const float err = (a * a) * encode_row(z, b, cb, trial.data());
            if (k == 0 || err < best) {
                best = err;
                sc = s;
                std::memcpy(code, trial.data(), static_cast<size_t>(cbn));
            }
        }
        if (sc == 0) std::memset(code, 0, static_cast<size_t>(cbn));
        else if (unbiased) {   // measurements: the codes stay, the scale they are read back with changes
            const uint16_t fair = to_bf16(unbiased_scale(e, code, cb, b));
            if (fair != 0) sc = fair;
        }
        std::memcpy(scales + static_cast<size_t>(t) * 2u, &sc, 2);

        if constexpr (PATCHING) {
            const float a = from_bf16(sc);
            if (a == 0.0f) continue;
            const float step = a * PATCH_STEP;
            for (int d = 0; d < D; ++d) {
                const float diff = sub_rn(e[d], mul_rn(a, cb[window(code, d, b)]));
                float gain = 0.0f;
                const int q = patch_delta(diff, step, gain);
                int at = PATCHES;
                while (at > 0 && gain > patch_gain[at - 1]) --at;
                if (at == PATCHES) continue;
                for (int j = PATCHES - 1; j > at; --j) {
                    patch_gain[j] = patch_gain[j - 1];
                    patch_word[j] = patch_word[j - 1];
                }
                patch_gain[at] = gain;
                patch_word[at] = static_cast<uint16_t>((t * D + d) | ((q & 15) << 12));
            }
        }
    }

    std::memset(rec, 0, RECORD_BYTES);
    for (int d = 0; d < D; d += 2)
        rec[d >> 1] = static_cast<uint8_t>((static_cast<uint8_t>(u[d]) & 0xFu) |
                                           ((static_cast<uint8_t>(u[d + 1]) & 0xFu) << 4));
    std::memcpy(rec + (D / 2), &msc, 2);
    std::memcpy(rec + PATCH_AT, patch_word, sizeof(patch_word));
}

inline void decode_block(const uint8_t* in, int b, const float cb[CODEBOOK], float* out) {
    const int cbn = code_bytes(b);
    const uint8_t* rec = in + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                             static_cast<size_t>(BLOCK) * 2u;

    uint16_t msc;
    std::memcpy(&msc, rec + (D / 2), 2);
    const float m = from_bf16(msc);

    float muhat[D];
    for (int d = 0; d < D; ++d) {
        const uint8_t by = rec[d >> 1];
        const int u = (d & 1) ? (by >> 4) : (by & 0xF);
        muhat[d] = m * static_cast<float>(u - 8);
    }

    for (int t = 0; t < BLOCK; ++t) {
        const uint8_t* code = in + static_cast<size_t>(t) * static_cast<size_t>(cbn);
        uint16_t sc;
        std::memcpy(&sc, in + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                                  static_cast<size_t>(t) * 2u, 2);
        const float a = from_bf16(sc);
        float* orow = out + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int d = 0; d < D; ++d)
            orow[d] = a * cb[window(code, d, b)] + muhat[d];
    }

    for (int j = 0; j < PATCHES; ++j) {
        uint16_t word, sc;
        std::memcpy(&word, rec + PATCH_AT + 2 * j, 2);
        const int i = patch_index(word);
        std::memcpy(&sc, in + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                                  static_cast<size_t>(i / D) * 2u, 2);
        out[i] += patch_value(word, from_bf16(sc));
    }
}

SEAL_HD float decode_value(const uint8_t* block, int b, const float* cb, int row, int d) {
    const int cbn = code_bytes(b);
    const uint8_t* code = block + static_cast<size_t>(row) * static_cast<size_t>(cbn);
    const uint8_t* rec = block + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                             static_cast<size_t>(BLOCK) * 2u;

    uint16_t msc;
    memcpy(&msc, rec + (D / 2), 2);
    const float m = from_bf16(msc);

    const uint8_t by = rec[d >> 1];
    const int u = (d & 1) ? (by >> 4) : (by & 0xF);
    const float muhat = m * static_cast<float>(u - 8);

    uint16_t sc;
    memcpy(&sc, block + static_cast<size_t>(BLOCK) * static_cast<size_t>(cbn) +
                                 static_cast<size_t>(row) * 2u, 2);
    const float a = from_bf16(sc);

    float v = a * cb[window(code, d, b)] + muhat;
    for (int j = 0; j < PATCHES; ++j) {
        uint16_t word;
        memcpy(&word, rec + PATCH_AT + 2 * j, 2);
        if (patch_index(word) == row * D + d) v += patch_value(word, a);
    }
    return v;
}

}  // namespace basalt::kernels::BASALT_SEAL_NS
