// include/basalt/model/round_diag.hpp - Proposal 0 counters: the four numbers a batch A/B needs before any
// core change (graph-cache outcomes, beside wait/exec, draft row distribution and acceptance, per-slice
// prefill GPU time). Opt-in only: `BASALT_ROUND_DIAG=1`. Off, the recorders are never called and nothing is
// logged; the counters themselves are plain atomics so a prefill worker thread and the serving thread can
// both record. Flushes print a cumulative snapshot every 256 units of the flushing site's own cadence.
#pragma once

#include "basalt/log.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::model {

inline bool round_diag_parse(const char* v) { return v != nullptr && std::strcmp(v, "1") == 0; }

inline bool round_diag_enabled() {
    static const bool on = [] { return round_diag_parse(std::getenv("BASALT_ROUND_DIAG")); }();
    return on;
}

/// A flush is due on the 256th, 512th, ... unit of a cadence; 0 never flushes.
inline bool round_diag_due(uint64_t count) { return count > 0 && count % 256 == 0; }

enum class GraphOutcome : int {
    kHit,             ///< a captured graph was found and launched
    kFirst,           ///< first window of a composition: ran direct, marked seen-once
    kSecondCapture,   ///< second window: ran direct, then captured for the next ones
    kHeld,            ///< second window while a prompt reads beside: ran direct, not captured
    kGraphless,       ///< the composition's graph found no device memory: ran direct
    kDirect,          ///< the model does not capture (batch_captured false): ran direct
};

enum class BesideWaitEnd : int {
    kNeed,        ///< the chunk was waiting on credit (need > credit)
    kLowCredit,   ///< credit had fallen to a quarter of the share
    kBudget,      ///< the active wait reached the wait budget
    kOther,       ///< ran without any of the above (should not happen: the guard above decides)
};

inline const char* beside_wait_end_name(BesideWaitEnd end) {
    switch (end) {
        case BesideWaitEnd::kNeed: return "need";
        case BesideWaitEnd::kLowCredit: return "low_credit";
        case BesideWaitEnd::kBudget: return "budget";
        case BesideWaitEnd::kOther: return "other";
    }
    return "other";
}

struct RoundDiag {
    static constexpr int kDraftRowsCap = 64;  ///< histogram bucket: rows >= 64 all land here

    // batch_driver graph outcomes
    std::atomic<uint64_t> graph_windows{0};
    std::atomic<uint64_t> graph_hit{0};
    std::atomic<uint64_t> graph_first{0};
    std::atomic<uint64_t> graph_second_capture{0};
    std::atomic<uint64_t> graph_held{0};
    std::atomic<uint64_t> graph_graphless{0};
    std::atomic<uint64_t> graph_direct{0};
    // session_request_read beside rounds
    std::atomic<uint64_t> beside_rounds{0};
    std::atomic<uint64_t> beside_wait_us{0};
    std::atomic<uint64_t> beside_exec_us{0};
    std::atomic<uint64_t> beside_wait_need{0};
    std::atomic<uint64_t> beside_wait_low_credit{0};
    std::atomic<uint64_t> beside_wait_budget{0};
    std::atomic<uint64_t> beside_wait_other{0};
    // batch_round drafts: rows per slot (histogram) and accepted tokens per round
    std::atomic<uint64_t> draft_rounds{0};
    std::atomic<uint64_t> draft_slots{0};
    std::atomic<uint64_t> draft_accepted{0};
    std::atomic<uint64_t> draft_hist[kDraftRowsCap + 1]{};  ///< index = rows, capped at kDraftRowsCap
    // prompt.cpp prefill slices (dedicated timed events, never pace_)
    std::atomic<uint64_t> prefill_slices{0};
    std::atomic<uint64_t> prefill_us_total{0};
    std::atomic<uint64_t> prefill_us_max{0};

    void record_graph(GraphOutcome outcome) {
        graph_windows.fetch_add(1, std::memory_order_relaxed);
        switch (outcome) {
            case GraphOutcome::kHit: graph_hit.fetch_add(1, std::memory_order_relaxed); break;
            case GraphOutcome::kFirst: graph_first.fetch_add(1, std::memory_order_relaxed); break;
            case GraphOutcome::kSecondCapture: graph_second_capture.fetch_add(1, std::memory_order_relaxed); break;
            case GraphOutcome::kHeld: graph_held.fetch_add(1, std::memory_order_relaxed); break;
            case GraphOutcome::kGraphless: graph_graphless.fetch_add(1, std::memory_order_relaxed); break;
            case GraphOutcome::kDirect: graph_direct.fetch_add(1, std::memory_order_relaxed); break;
        }
    }

    uint64_t record_beside_round(int64_t wait_us, int64_t exec_us, BesideWaitEnd end) {
        if (wait_us > 0) beside_wait_us.fetch_add((uint64_t) wait_us, std::memory_order_relaxed);
        if (exec_us > 0) beside_exec_us.fetch_add((uint64_t) exec_us, std::memory_order_relaxed);
        switch (end) {
            case BesideWaitEnd::kNeed: beside_wait_need.fetch_add(1, std::memory_order_relaxed); break;
            case BesideWaitEnd::kLowCredit: beside_wait_low_credit.fetch_add(1, std::memory_order_relaxed); break;
            case BesideWaitEnd::kBudget: beside_wait_budget.fetch_add(1, std::memory_order_relaxed); break;
            case BesideWaitEnd::kOther: beside_wait_other.fetch_add(1, std::memory_order_relaxed); break;
        }
        return beside_rounds.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    /// One batched round: `rows[i]` draft rows asked of slot i, `kept[i]` tokens it accepted.
    /// Returns the new draft_rounds count. Slots are counted once each, however many rounds.
    uint64_t record_draft_round(const std::vector<int>& rows, const std::vector<int>& kept) {
        const size_t n = std::min(rows.size(), kept.size());
        for (size_t i = 0; i < n; ++i) {
            if (rows[i] > 0) {
                draft_hist[rows[i] > kDraftRowsCap ? kDraftRowsCap : rows[i]].fetch_add(1, std::memory_order_relaxed);
                draft_slots.fetch_add(1, std::memory_order_relaxed);
            }
            if (kept[i] > 0) draft_accepted.fetch_add((uint64_t) kept[i], std::memory_order_relaxed);
        }
        return draft_rounds.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    void record_prefill_slice_us(int64_t us) {
        if (us <= 0) return;
        prefill_slices.fetch_add(1, std::memory_order_relaxed);
        prefill_us_total.fetch_add((uint64_t) us, std::memory_order_relaxed);
        uint64_t cur = prefill_us_max.load(std::memory_order_relaxed);
        while ((uint64_t) us > cur && !prefill_us_max.compare_exchange_weak(cur, (uint64_t) us, std::memory_order_relaxed)) {
        }
    }

    uint64_t load(const std::atomic<uint64_t>& v) const { return v.load(std::memory_order_relaxed); }

    /// One cumulative snapshot line's payload (no tag, no newline). Histograms list only non-zero buckets.
    std::string describe() const {
        std::string out = "round-diag graph_windows=" + std::to_string(load(graph_windows)) +
                          " hit=" + std::to_string(load(graph_hit)) + " first=" + std::to_string(load(graph_first)) +
                          " capture2=" + std::to_string(load(graph_second_capture)) +
                          " held=" + std::to_string(load(graph_held)) +
                          " graphless=" + std::to_string(load(graph_graphless)) +
                          " direct=" + std::to_string(load(graph_direct)) + " beside_rounds=" +
                          std::to_string(load(beside_rounds)) + " beside_wait_us=" + std::to_string(load(beside_wait_us)) +
                          " beside_exec_us=" + std::to_string(load(beside_exec_us)) +
                          " wait_need=" + std::to_string(load(beside_wait_need)) +
                          " wait_low_credit=" + std::to_string(load(beside_wait_low_credit)) +
                          " wait_budget=" + std::to_string(load(beside_wait_budget)) +
                          " wait_other=" + std::to_string(load(beside_wait_other)) +
                          " draft_rounds=" + std::to_string(load(draft_rounds)) +
                          " draft_slots=" + std::to_string(load(draft_slots)) +
                          " draft_accepted=" + std::to_string(load(draft_accepted)) + " draft_hist";
        for (int r = 0; r <= kDraftRowsCap; ++r) {
            const uint64_t n = draft_hist[r].load(std::memory_order_relaxed);
            if (n > 0) out += " " + std::to_string(r) + ":" + std::to_string(n);
        }
        out += " prefill_slices=" + std::to_string(load(prefill_slices)) +
               " prefill_us_total=" + std::to_string(load(prefill_us_total)) +
               " prefill_us_max=" + std::to_string(load(prefill_us_max));
        return out;
    }
};

inline RoundDiag& round_diag() {
    static RoundDiag counters;
    return counters;
}

/// Log a cumulative snapshot when `count` (a cadence unit already counted) hits a multiple of 256.
inline void round_diag_flush_if_due(uint64_t count) {
    if (round_diag_enabled() && round_diag_due(count))
        basalt::log::info("basalt round-diag", "%s", round_diag().describe().c_str());
}

}  // namespace basalt::model
