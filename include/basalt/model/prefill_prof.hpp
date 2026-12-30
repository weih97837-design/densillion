// include/basalt/model/prefill_prof.hpp - Proposal 9 prefill profiling: the CPU-side contract for the
// opt-in `BASALT_PREFILL_PROF=1` breakdown of one Glimmer prompt chunk's GPU time by work kind.
//
// The CUDA side (PromptPath::forward) brackets each work kind with its own dedicated timed events - never
// `pace_`, which is DisableTiming by default - and hands finished sections here. This header is header-only
// and CUDA-free so the parsing, the per-rows buckets and the "categories do not exceed the total" invariant
// are CPU-tested (tests/model/prefill_prof_test.cpp). Off (the default), the prompt path records no event
// and never touches the accumulator: zero excess cost. On, sections are flushed every 16 timed sections
// (a stream sync), so profiling mode measures GPU-stream elapsed time, not production throughput.
//
// Categories are disjoint GPU-stream spans inside one forward() call, so their sum must not exceed the
// forward's total; the remainder is reported as `gap` (host gaps, untimed work such as taps and prefetch).
// A fused launch that mixes kinds (the NVFP4 gate/up + SwiGLU + down-quantize launch, a STQ fused MLP,
// an MXFP8 gate/up with SwiGLU) is counted whole in `gate_up_fused`, never split by guesswork.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::model {

enum class PrefillProfCat : int {
    kQgkv = 0,          ///< the Q/K/V/gate projection
    kAttnQuarkStage,    ///< attention over a staged Quark decode (stage to fp16, then fp16 attention)
    kAttnQuarkInline,   ///< attention with inline Quark decoding (no staging plane)
    kAttnStagedF16,     ///< attention staged to fp16, then the fp16 attention (non-Quark KV)
    kAttnF16,           ///< attention launched direct (fp16, or inline non-Quark decode)
    kO,                 ///< the attention output projection (including its input quantize)
    kGateUp,            ///< gate and up products (non-fused paths)
    kDown,              ///< the down product
    kNormQuant,         ///< RMSNorm, quantization, SwiGLU and residual+norm launches
    kGateUpFused,       ///< one fused launch mixing gate/up with SwiGLU (and, for NVFP4/STQ, down quantize)
    kOther,             ///< attn_prep, adapter steps, prefetch tail copies
    kCount,
};

inline const char* prefill_prof_cat_name(PrefillProfCat cat) {
    switch (cat) {
        case PrefillProfCat::kQgkv: return "qgkv";
        case PrefillProfCat::kAttnQuarkStage: return "attn_quark_stage";
        case PrefillProfCat::kAttnQuarkInline: return "attn_quark_inline";
        case PrefillProfCat::kAttnStagedF16: return "attn_staged_f16";
        case PrefillProfCat::kAttnF16: return "attn_f16";
        case PrefillProfCat::kO: return "o_proj";
        case PrefillProfCat::kGateUp: return "gate_up";
        case PrefillProfCat::kDown: return "down";
        case PrefillProfCat::kNormQuant: return "norm_quant";
        case PrefillProfCat::kGateUpFused: return "gate_up_fused";
        case PrefillProfCat::kOther: return "other";
        case PrefillProfCat::kCount: break;
    }
    return "?";
}

constexpr int prefill_prof_cat_count() { return (int) PrefillProfCat::kCount; }

/// Only exactly "1" enables, like the other opt-in diagnostics.
inline bool prefill_prof_parse(const char* v) { return v != nullptr && std::strcmp(v, "1") == 0; }

/// How often (in forward() calls) a cumulative snapshot is printed. Invalid or out-of-range values fall
/// back to 1: profiling is meant to be seen, and the default prints after every chunk.
inline int prefill_prof_every_from(const char* v) {
    if (v == nullptr || *v == '\0') return 1;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 1 || n > 1000000) return 1;
    return (int) n;
}

inline bool prefill_prof_enabled() {
    static const bool on = [] { return prefill_prof_parse(std::getenv("BASALT_PREFILL_PROF")); }();
    return on;
}

inline int prefill_prof_every() {
    static const int every = prefill_prof_every_from(std::getenv("BASALT_PREFILL_PROF_EVERY"));
    return every;
}

/// One rows value's share of the accumulation: the 2048/3072/4096 scan compares these buckets, which stay
/// separate even when several chunk sizes run in one process.
struct PrefillProfRowBucket {
    uint64_t calls = 0;
    uint64_t layers = 0;
    uint64_t total_us = 0;
    uint64_t cat_us[(int) PrefillProfCat::kCount]{};
    uint64_t cat_calls[(int) PrefillProfCat::kCount]{};

    void record_section(PrefillProfCat cat, uint64_t us) {
        if (us == 0) return;
        const int i = (int) cat;
        if (i < 0 || i >= (int) PrefillProfCat::kCount) return;
        cat_us[i] += us;
        ++cat_calls[i];
    }
    uint64_t record_total(uint64_t us, uint64_t layers) {
        if (us == 0) return calls;
        total_us += us;
        this->layers += layers;
        return ++calls;
    }
    uint64_t cat_sum() const {
        uint64_t sum = 0;
        for (uint64_t v : cat_us) sum += v;
        return sum;
    }
    uint64_t per_layer_us() const { return layers > 0 ? total_us / layers : 0; }
};

struct PrefillProf {
    uint64_t calls = 0;    ///< forward() calls recorded
    uint64_t layers = 0;   ///< layers covered by those calls
    uint64_t total_us = 0; ///< GPU-stream elapsed time of those calls
    uint64_t cat_us[(int) PrefillProfCat::kCount]{};
    uint64_t cat_calls[(int) PrefillProfCat::kCount]{};
    std::map<int, PrefillProfRowBucket> by_rows;

    void record_section(PrefillProfCat cat, uint64_t us, int rows) {
        if (us == 0) return;
        const int i = (int) cat;
        if (i < 0 || i >= (int) PrefillProfCat::kCount) return;
        std::lock_guard<std::mutex> lock(mu_);
        cat_us[i] += us;
        ++cat_calls[i];
        if (rows > 0) by_rows[rows].record_section(cat, us);
    }

    /// Returns the new call count (the prompt path prints on a multiple of prefill_prof_every()).
    uint64_t record_total(uint64_t us, int rows, uint64_t layers) {
        if (us == 0) return calls;
        std::lock_guard<std::mutex> lock(mu_);
        total_us += us;
        this->layers += layers;
        if (rows > 0) by_rows[rows].record_total(us, layers);
        return ++calls;
    }

    uint64_t cat_sum() const {
        std::lock_guard<std::mutex> lock(mu_);
        uint64_t sum = 0;
        for (uint64_t v : cat_us) sum += v;
        return sum;
    }
    uint64_t gap_us() const {
        std::lock_guard<std::mutex> lock(mu_);
        return total_us > cat_sum_locked() ? total_us - cat_sum_locked() : 0;
    }
    uint64_t per_layer_us() const {
        std::lock_guard<std::mutex> lock(mu_);
        return layers > 0 ? total_us / layers : 0;
    }
    uint64_t cat_per_layer_us(PrefillProfCat cat) const {
        std::lock_guard<std::mutex> lock(mu_);
        const int i = (int) cat;
        return layers > 0 && i >= 0 && i < (int) PrefillProfCat::kCount ? cat_us[i] / layers : 0;
    }
    /// Disjoint spans inside one total: the categories must never exceed it. A caller that has not
    /// recorded any total yet is trivially within.
    bool categories_within_total() const {
        std::lock_guard<std::mutex> lock(mu_);
        return calls == 0 || cat_sum_locked() <= total_us;
    }
    uint64_t call_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return calls;
    }

    /// One line per item (total, one per category, the unattributed gap, one per rows bucket), each
    /// starting "prefill-prof ". The prompt path logs them one by one; tools parse them from stderr.
    std::vector<std::string> describe(bool final) const {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<std::string> out;
        char buf[1024];
        std::snprintf(buf, sizeof buf,
                      "prefill-prof total flush=%s calls=%llu layers=%llu total_us=%llu per_layer_us=%llu",
                      final ? "final" : "periodic", (unsigned long long) calls, (unsigned long long) layers,
                      (unsigned long long) total_us, (unsigned long long) (layers > 0 ? total_us / layers : 0));
        out.emplace_back(buf);
        const uint64_t sum = cat_sum_locked();
        for (int i = 0; i < (int) PrefillProfCat::kCount; ++i) {
            const double pct = total_us > 0 ? 100.0 * (double) cat_us[i] / (double) total_us : 0.0;
            std::snprintf(buf, sizeof buf, "prefill-prof %s us=%llu calls=%llu per_layer_us=%llu pct=%.1f",
                          prefill_prof_cat_name((PrefillProfCat) i), (unsigned long long) cat_us[i],
                          (unsigned long long) cat_calls[i],
                          (unsigned long long) (layers > 0 ? cat_us[i] / layers : 0), pct);
            out.emplace_back(buf);
        }
        const uint64_t gap = total_us > sum ? total_us - sum : 0;
        std::snprintf(buf, sizeof buf, "prefill-prof gap us=%llu per_layer_us=%llu pct=%.1f", (unsigned long long) gap,
                      (unsigned long long) (layers > 0 ? gap / layers : 0),
                      total_us > 0 ? 100.0 * (double) gap / (double) total_us : 0.0);
        out.emplace_back(buf);
        for (const auto& [rows, b] : by_rows) {
            std::string line = "prefill-prof rows rows=" + std::to_string(rows) +
                               " calls=" + std::to_string(b.calls) + " layers=" + std::to_string(b.layers) +
                               " total_us=" + std::to_string(b.total_us) +
                               " per_layer_us=" + std::to_string(b.per_layer_us()) + " cat_us=";
            bool first = true;
            for (int i = 0; i < (int) PrefillProfCat::kCount; ++i) {
                if (!first) line += ',';
                first = false;
                line += prefill_prof_cat_name((PrefillProfCat) i);
                line += ':';
                line += std::to_string(b.cat_us[i]);
            }
            out.push_back(line);
        }
        return out;
    }

private:
    mutable std::mutex mu_;
    uint64_t cat_sum_locked() const {
        uint64_t sum = 0;
        for (uint64_t v : cat_us) sum += v;
        return sum;
    }
};

inline PrefillProf& prefill_prof() {
    static PrefillProf prof;
    return prof;
}

}  // namespace basalt::model
