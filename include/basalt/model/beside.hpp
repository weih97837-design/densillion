// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_request_read.cpp read_beside, a model's paced prefill_chunk).
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::model {

/// Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk
/// reading beside (on another thread) launches no further layers until it clears, so those small launches find the card
/// free instead of queueing behind the chunk's long blocks. The chunk's bits do not change: the same launches, later.
inline std::atomic<bool>& beside_yield() {
    static std::atomic<bool> yield{false};
    return yield;
}

/// The step budget of a prompt read beside decode windows, in prompt tokens: each step serves every running request's
/// decode rows first, drafts included, then prompt tokens up to the model's step (`ModelSession::beside_step_tokens`,
/// by default kStepTokens). A positive floor keeps concurrent reads making bounded progress even when a wide decode
/// batch equals or exceeds `step`.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows, int64_t step) {
    if (step <= 0) return 0;
    const int64_t used = rows > 0 ? (int64_t) rows : 0;
    const int64_t floor = std::max<int64_t>(1, step / 4);
    return step - used > floor ? step - used : floor;
}

/// Prefix depth at which global attention KV scans add 1x the base layer-projection cost to a paced slice, and the
/// maximum depth multiplier applied to extreme contexts.
constexpr int64_t kDepthCostScale = 65536;
constexpr int64_t kMaxDepthMultiplier = 16;

/// Effective prompt-token cost of a paced slice covering `slice_layers` of `total_layers` for `rows` chunk tokens
/// starting at KV position `pos`. Scales linearly with `pos` above 0 so deep-context KV scans spend more of the step
/// budget per slice and yield to concurrent decode windows more frequently.
inline int64_t beside_slice_cost(int rows, int slice_layers, int total_layers, int64_t pos = 0) {
    if (rows <= 0 || slice_layers <= 0 || total_layers <= 0) return 0;
    const int64_t n = std::min<int64_t>(slice_layers, total_layers);
    const int64_t base = ((int64_t) rows * n + total_layers - 1) / total_layers;
    if (pos <= 0) return base;
    const int64_t max_pos = kDepthCostScale * (kMaxDepthMultiplier - 1);
    const int64_t depth = std::min<int64_t>(pos, max_pos);
    return (base * (kDepthCostScale + depth) + kDepthCostScale - 1) / kDepthCostScale;
}

/// Bounds on the serving thread's wait between decode rounds while a prompt chunk runs beside them: decode waits at
/// most 2x its baseline round duration, clamped to [kMinWaitUs, kMaxWaitUs], even while token credit remains.
constexpr int64_t kMinWaitUs = 20000;
constexpr int64_t kMaxWaitUs = 80000;

inline int64_t beside_initial_credit(int64_t share, bool window_ready) { return window_ready ? 0 : share; }

inline int64_t beside_credit_cap(int64_t share, int64_t need) {
    const int64_t s = share > 0 ? share : 0;
    const int64_t carry = std::max<int64_t>(need > 0 ? need : 0, s / 4);
    return s + carry;
}

inline int64_t beside_refill(int64_t cur, int64_t share, int64_t need) {
    if (share <= 0) return cur;
    const int64_t cap = beside_credit_cap(share, need);
    if (cur >= cap) return cap;
    return cur > cap - share ? cap : cur + share;
}

inline int64_t beside_wait_budget_us(int64_t baseline_round_us) {
    if (baseline_round_us <= 0) return kMaxWaitUs;
    const int64_t target = baseline_round_us > kMaxWaitUs / 2 ? kMaxWaitUs : baseline_round_us * 2;
    return std::clamp(target, kMinWaitUs, kMaxWaitUs);
}

inline int64_t beside_update_round_us(int64_t baseline_us, int64_t sample_us) {
    if (sample_us <= 0) return baseline_us;
    if (baseline_us <= 0) return sample_us;
    if (sample_us < baseline_us) return (baseline_us + sample_us) / 2;
    return baseline_us + (sample_us - baseline_us) / 8;
}

inline bool beside_should_run_round(int64_t credit, int64_t share, int64_t need, int64_t waited_us,
                                    int64_t wait_budget_us) {
    if (need > 0 && credit < need) return true;
    if (credit <= share / 4) return true;
    return wait_budget_us > 0 && waited_us >= wait_budget_us;
}

inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Non-zero while the concurrent prompt chunk is blocked waiting for at least this many tokens of credit.
inline std::atomic<int64_t>& beside_need() {
    static std::atomic<int64_t> need{0};
    return need;
}
/// Set while no decode window can run beside the chunk (all slots done, stopped, or failed): the chunk drains unpaced.
inline std::atomic<bool>& beside_unpaced() {
    static std::atomic<bool> unpaced{false};
    return unpaced;
}

/// --- 100 ms time budget (opt-in, E1/P1) ---------------------------------------------------------------
/// The token-equivalent credit above cannot see GPU time: a faster prefill spends the same credit in less wall
/// time and still saturates the card beside decode windows (optimize.md D.3). The budget below learns the
/// measured cost of a paced slice from the GPU itself and caps the next slice so one slice's predicted GPU
/// time stays within `kChunkShareUs`. It never replaces the credit gate: `beside_take` still runs, and a
/// slice is at least one layer / one 128-token step, so a heavy slice still advances, just not in one block.
/// Off unless `BASALT_BESIDE_TIME_BUDGET=1` (or the diagnostic-only `BASALT_BESIDE_DIAG=1`).
constexpr int64_t kChunkShareUs = 100000;   ///< 0.1 s per prefill chunk share (Outshine CHUNK_SHARE)
constexpr int kBudgetStepTokens = 128;      ///< chunk-size step the learner rounds down to, at least one step
constexpr int kBudgetGuaranteeEvery = 4;    ///< every 4th pick guarantees the oldest waiting prefill

inline bool beside_time_budget_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_BESIDE_TIME_BUDGET");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool beside_diag_enabled() {
    static const bool on = [] {
        if (beside_time_budget_enabled()) return true;
        const char* v = std::getenv("BASALT_BESIDE_DIAG");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

/// Learns GPU microseconds per unit of paced work (a layer of a slice, or a prompt token) from measured
/// slice durations and turns the 100 ms share into a next-slice cap. Pure: no CUDA, no globals, CPU-tested.
struct BesideTimeBudget {
    int64_t us_per_layer = 0;    ///< EWMA of measured slice_us / layers; 0: no sample yet
    int64_t us_per_token = 0;    ///< EWMA of measured slice_us / rows; 0: no sample yet
    int64_t samples = 0;

    static int64_t ewma(int64_t cur, int64_t sample) {
        if (cur <= 0) return sample;
        return cur + (sample - cur) / 4;   // quarter-weight: one contention spike moves the rate by at most 25%
    }

    void observe_slice(int64_t slice_us, int layers, int64_t rows) {
        if (slice_us <= 0 || layers <= 0) return;
        us_per_layer = ewma(us_per_layer, slice_us / layers);
        if (rows > 0) us_per_token = ewma(us_per_token, slice_us / rows);
        ++samples;
    }

    /// Predicted GPU time of `layers` layers at the learned rate (0: unknown, callers fall back to the cap).
    int64_t predicted_us(int layers) const { return us_per_layer > 0 && layers > 0 ? us_per_layer * layers : 0; }

    /// Largest slice of at most `max_layers` layers predicted to fit the share; at least 1 layer.
    int max_slice_layers(int max_layers) const {
        if (max_layers <= 1 || us_per_layer <= 0) return std::max(1, max_layers);
        return predicted_us(max_layers) <= kChunkShareUs ? max_layers : 1;
    }

    /// Largest chunk of at most `available` tokens predicted to fit the share, rounded down to a 128-token
    /// step and at least one step (never more than `available`).
    int64_t max_tokens(int64_t available) const {
        if (available <= 0) return 0;
        if (us_per_token <= 0) return available;
        const int64_t steps = (kChunkShareUs / us_per_token) / kBudgetStepTokens;
        if (steps < 1) return std::min<int64_t>(available, kBudgetStepTokens);
        return std::min(available, steps * kBudgetStepTokens);
    }
};

/// A paced chunk's slice bookkeeping: which slice is in flight, the slot its pace events live on (two in
/// flight, slot = order % 2), and the layer the next slice starts at. Pure so the CPU tests pin the
/// invariants the CUDA loop in PromptPath::forward relies on (beside_pace_test.cpp): a slice is at least
/// one layer, the next boundary always moves past the slice's first layer, and a slot's wait (slice index
/// >= 2) always follows that same slot's record earlier in the chunk.
struct BesideSlicePlan {
    static constexpr int kSlice = 2;   ///< the default slice: two layers, as before the learner
    int index = -1;                    ///< slices taken in order; -1 before the first boundary
    int next_boundary;                 ///< the next layer a slice starts at

    static int first_boundary(int l0) { return ((l0 + kSlice - 1) / kSlice) * kSlice; }   ///< first even layer >= l0
    explicit BesideSlicePlan(int l0) : next_boundary(first_boundary(l0)) {}

    bool at_boundary(int l) const { return l == next_boundary; }

    /// Begins the slice at boundary `l` with `layers` layers (at least one): returns the slot its events live on.
    int begin(int l, int layers) {
        ++index;
        next_boundary = l + (layers > 0 ? layers : 1);
        return index % 2;
    }

    int slot() const { return index % 2; }
    /// The slice in flight ends after layer `l`: at its boundary, or at the chunk's last layer.
    bool end_of_slice(int l, int l1) const { return l + 1 == next_boundary || l + 1 == l1; }
};

/// A waiting prefill for the admission pick. `age_chunks` grows with every pick made past it (older =
/// larger); `seq` breaks ties toward the earlier arrival.
struct BesideCandidate {
    int64_t remaining_tokens = 0;
    int64_t age_chunks = 0;
    int64_t seq = 0;
};

/// Shortest-remaining-first pick, with the oldest candidate guaranteed a slot every
/// `kBudgetGuaranteeEvery` picks so a short job cannot starve it. Pure policy, CPU-tested; the serving
/// loop stays FIFO today (one beside worker at a time), so this is wired only where a queue is chosen.
struct BesidePickState {
    int since_guarantee = 0;   ///< non-guaranteed picks made since the last oldest guarantee

    int pick(const std::vector<BesideCandidate>& cands) {
        if (cands.empty()) return -1;
        const bool guarantee = since_guarantee >= kBudgetGuaranteeEvery - 1;
        int best = 0;
        for (int i = 1; i < (int) cands.size(); ++i) {
            const bool better = guarantee
                                    ? (cands[i].age_chunks > cands[best].age_chunks ||
                                       (cands[i].age_chunks == cands[best].age_chunks && cands[i].seq < cands[best].seq))
                                    : (cands[i].remaining_tokens < cands[best].remaining_tokens ||
                                       (cands[i].remaining_tokens == cands[best].remaining_tokens &&
                                        cands[i].seq < cands[best].seq));
            if (better) best = i;
        }
        since_guarantee = guarantee ? 0 : since_guarantee + 1;
        return best;
    }
};

/// Refills the step credit after a decode round, capped so unused budget never accumulates across rounds while still
/// allowing heavy slices (`need > share`) to accumulate enough credit to advance.
inline int64_t beside_grant(int64_t share) {
    auto& credit = beside_credit();
    const int64_t need = beside_need().load(std::memory_order_acquire);
    int64_t cur = credit.load(std::memory_order_acquire);
    int64_t next = 0;
    do {
        next = beside_refill(cur, share, need);
    } while (!credit.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
    return next;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_need set to `cost` meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    if (cost <= 0) return;
    auto& yield = beside_yield();
    auto& unpaced = beside_unpaced();
    auto& credit = beside_credit();
    auto& need = beside_need();
    for (;;) {
        if (unpaced.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            return;
        }
        if (yield.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        int64_t cur = credit.load(std::memory_order_acquire);
        if (cur >= cost) {
            if (credit.compare_exchange_weak(cur, cur - cost, std::memory_order_acq_rel, std::memory_order_acquire)) {
                need.store(0, std::memory_order_release);
                return;
            }
            continue;
        }
        need.store(cost, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

}  // namespace basalt::model
