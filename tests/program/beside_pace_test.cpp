// tests/program/beside_pace_test.cpp - concurrent prompt read pacing: step budget floor, depth-scaled slice cost,
// capped credit refills, wait-budget scheduling, yield isolation, unpaced stop/drain behavior, the time budget's
// learner, and the paced slice plan's bookkeeping (CPU only).
#include "basalt/model/beside.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}

void reset_beside_state() {
    basalt::model::beside_yield().store(false, std::memory_order_release);
    basalt::model::beside_unpaced().store(false, std::memory_order_release);
    basalt::model::beside_need().store(0, std::memory_order_release);
    basalt::model::beside_credit().store(0, std::memory_order_release);
}

void test_step_tokens() {
    using basalt::model::kStepTokens;
    using basalt::model::step_tokens;

    check(step_tokens(0, kStepTokens) == 2048, "zero decode rows grant the full default step");
    check(step_tokens(64, kStepTokens) == 1984, "normal decode rows subtract from default step");
    check(step_tokens(320, kStepTokens) == 1728, "wide batch within 3/4 of step subtracts cleanly");
    check(step_tokens(16, 256) == 240, "small STQ step subtracts one-slot decode rows");
    check(step_tokens(64, 256) == 192, "small STQ step subtracts four-slot decode rows");
    check(step_tokens(192, 256) == 64, "decode rows at 3/4 of step land on the 1/4 floor");
    check(step_tokens(256, 256) == 64, "decode rows equal to step keep a positive floor instead of livelocking");
    check(step_tokens(512, 256) == 64, "decode rows exceeding step keep the positive floor");
    check(step_tokens(10, 1) == 1, "unit step keeps a floor of at least one token");
    check(step_tokens(-16, 256) == 256, "negative decode rows clamp to zero used");
    check(step_tokens(0, 0) == 0 && step_tokens(16, -8) == 0, "non-positive step returns zero");
}

void test_slice_cost() {
    using basalt::model::beside_slice_cost;
    using basalt::model::kDepthCostScale;
    using basalt::model::kMaxDepthMultiplier;

    check(beside_slice_cost(0, 2, 52, 0) == 0, "zero rows cost nothing");
    check(beside_slice_cost(2048, 0, 52, 0) == 0, "zero slice layers cost nothing");
    check(beside_slice_cost(2048, 2, 0, 0) == 0, "zero total layers cost nothing");

    // Shallow context: exact ceiling division matching the base formula.
    const int64_t base = beside_slice_cost(2048, 2, 52, 0);
    check(base == 79, "2048 rows across 2 of 52 layers at pos 0 cost 79 tokens");
    check(beside_slice_cost(2048, 2, 52, -100) == base, "negative pos falls back to base cost");
    check(beside_slice_cost(2048, 100, 52, 0) == 2048, "slice layers clamp to total layers");

    // Deep context: linear growth with prefix position, capped cleanly without overflow.
    const int64_t at_8k = beside_slice_cost(2048, 2, 52, 8192);
    const int64_t at_32k = beside_slice_cost(2048, 2, 52, 32768);
    const int64_t at_64k = beside_slice_cost(2048, 2, 52, kDepthCostScale);
    const int64_t at_128k = beside_slice_cost(2048, 2, 52, 2 * kDepthCostScale);
    const int64_t at_max = beside_slice_cost(2048, 2, 52, INT64_MAX);
    check(at_8k > base && at_32k > at_8k, "slice cost grows monotonically with prefix depth");
    check(at_64k == base * 2, "at kDepthCostScale the depth multiplier is exactly 2x");
    check(at_128k == base * 3, "at 2*kDepthCostScale the depth multiplier is exactly 3x");
    check(at_max == base * kMaxDepthMultiplier, "extreme positions saturate at kMaxDepthMultiplier without overflow");
}

void test_credit_refill_and_cap() {
    using basalt::model::beside_credit_cap;
    using basalt::model::beside_initial_credit;
    using basalt::model::beside_refill;

    check(beside_initial_credit(1984, true) == 0, "ready decoders run their first round before prefill starts");
    check(beside_initial_credit(1984, false) == 1984, "absent decoders leave the initial share available");

    // Fractional carry below need is preserved without rounding drift.
    check(beside_credit_cap(224, 79) == 303, "cap accommodates one share plus the pending slice need");
    check(beside_refill(66, 224, 79) == 290, "fractional remainder below slice cost carries into the next step");

    // Slices heavier than one round's share accumulate across multiple rounds without deadlocking.
    int64_t c = 0;
    const int64_t share = 192;
    const int64_t heavy_cost = 711;   // e.g. 512K-context STQ slice
    int rounds = 0;
    while (c < heavy_cost && rounds < 16) {
        c = beside_refill(c, share, heavy_cost);
        ++rounds;
    }
    check(rounds == 4 && c == 768 && c >= heavy_cost, "heavy slice accumulates across rounds until affordable");
    c -= heavy_cost;
    check(c == 57, "remainder after paying a heavy slice is preserved");

    // Idle or over-fed rounds cannot accumulate unbounded credit.
    int64_t banked = 0;
    for (int i = 0; i < 20; ++i) banked = beside_refill(banked, 2000, 0);
    check(banked == 2500, "repeated refills with no pending need stay capped at 1.25x share");
    check(beside_refill(INT64_MAX / 2, 2000, 0) == 2500, "oversized stale credit clamps down to cap on refill");
    check(beside_refill(100, 0, 79) == 100, "non-positive share leaves credit unchanged");
}

void test_wait_budget_and_round_trigger() {
    using basalt::model::beside_should_run_round;
    using basalt::model::beside_update_round_us;
    using basalt::model::beside_wait_budget_us;
    using basalt::model::kMaxWaitUs;
    using basalt::model::kMinWaitUs;

    check(beside_wait_budget_us(0) == kMaxWaitUs, "unmeasured baseline uses the bounded maximum wait");
    check(beside_wait_budget_us(5000) == kMinWaitUs, "very fast rounds clamp wait budget at kMinWaitUs");
    check(beside_wait_budget_us(24000) == 48000, "24 ms round gives a 48 ms wait budget");
    check(beside_wait_budget_us(60000) == kMaxWaitUs, "slow rounds clamp wait budget at kMaxWaitUs");
    check(beside_wait_budget_us(INT64_MAX) == kMaxWaitUs, "huge round times clamp without overflow");

    // Asymmetric baseline tracking: fast recovery down, slow damping against upward contention spikes.
    int64_t base = beside_update_round_us(0, 24000);
    check(base == 24000, "first round initializes baseline directly");
    const int64_t spiked = beside_update_round_us(base, 104000);
    check(spiked == 34000, "single +80 ms contention spike raises baseline by only 1/8");
    const int64_t recovered = beside_update_round_us(spiked, 24000);
    check(recovered == 29000, "faster uncontended round pulls baseline halfway back immediately");
    check(beside_update_round_us(recovered, 0) == recovered, "zero sample leaves baseline unchanged");

    // Round trigger conditions.
    check(beside_should_run_round(150, 2000, 395, 0, 48000), "unsatisfied slice need triggers next decode round immediately");
    check(!beside_should_run_round(576, 192, 395, 0, 48000),
          "stale need already covered by credit waits for worker wakeup instead of spinning rounds");
    check(beside_should_run_round(500, 2000, 0, 0, 48000), "credit at or below share/4 triggers overlap decode round");
    check(!beside_should_run_round(501, 2000, 0, 10000, 48000), "ample credit within wait budget lets prefill continue");
    check(beside_should_run_round(1800, 2000, 0, 48000, 48000), "elapsed wait budget triggers decode despite remaining credit");
}

void test_concurrent_pacing_and_yield_isolation() {
    using namespace basalt::model;
    reset_beside_state();

    // 1. beside_yield pauses the worker WITHOUT setting beside_need, so draft pauses cannot trigger runaway credit refills.
    beside_credit().store(500, std::memory_order_release);
    beside_yield().store(true, std::memory_order_release);
    std::atomic<bool> started{false}, took{false};
    std::thread yield_worker([&] {
        started.store(true, std::memory_order_release);
        beside_take(100);
        took.store(true, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    check(!took.load(std::memory_order_acquire), "worker blocks while beside_yield is asserted");
    check(beside_need().load(std::memory_order_acquire) == 0, "beside_yield does not signal credit starvation via beside_need");
    beside_yield().store(false, std::memory_order_release);
    yield_worker.join();
    check(took.load(std::memory_order_acquire) && beside_credit().load(std::memory_order_acquire) == 400,
          "worker spends exact slice cost once beside_yield clears");

    // 2. Heavy deep-context slices (cost > share) advance across multiple rounds with exact credit accounting.
    reset_beside_state();
    constexpr int kSlices = 6;
    const int64_t cost = beside_slice_cost(2048, 2, 52, 262144);   // 79 * 5 = 395
    const int64_t share = step_tokens(64, 256);                    // 192
    check(cost == 395 && share == 192, "deep-context slice exceeds one STQ step share");
    std::atomic<int> completed{0};
    std::atomic<bool> done{false};
    std::thread heavy_worker([&] {
        for (int i = 0; i < kSlices; ++i) {
            beside_take(cost);
            completed.fetch_add(1, std::memory_order_release);
        }
        done.store(true, std::memory_order_release);
    });
    int rounds = 0;
    while (!done.load(std::memory_order_acquire)) {
        if (beside_should_run_round(beside_credit().load(std::memory_order_acquire), share,
                                    beside_need().load(std::memory_order_acquire), 0, 0)) {
            ++rounds;
            beside_grant(share);
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        check(rounds < 100, "heavy deep-context slices make bounded progress without deadlock");
    }
    heavy_worker.join();
    check(completed.load() == kSlices && rounds >= (int) ((kSlices * cost + share - 1) / share),
          "heavy slices complete all work and pay their full depth-weighted cost across rounds");
    check(beside_need().load(std::memory_order_acquire) == 0, "beside_need clears after slices finish");

    // 3. Unpaced stop/drain immediately unblocks a waiting worker without corrupting credit for subsequent paced work.
    reset_beside_state();
    std::atomic<bool> drained{false};
    std::thread drain_worker([&] {
        beside_take(500);
        drained.store(true, std::memory_order_release);
    });
    while (beside_need().load(std::memory_order_acquire) != 500) std::this_thread::sleep_for(std::chrono::microseconds(50));
    beside_unpaced().store(true, std::memory_order_release);
    drain_worker.join();
    check(drained.load(std::memory_order_acquire), "beside_unpaced immediately wakes and drains a blocked worker");
    check(beside_credit().load(std::memory_order_acquire) == 0 && beside_need().load(std::memory_order_acquire) == 0,
          "unpaced drain leaves credit clean rather than polluting it with a huge sentinel");

    // 4. Legacy unpaced sentinel used by batch_check remains compatible.
    reset_beside_state();
    beside_credit().store(INT64_MAX / 2, std::memory_order_release);
    beside_take(1024);
    check(beside_credit().load(std::memory_order_acquire) == INT64_MAX / 2 - 1024,
          "high-credit unpaced batch_check path deducts normally without blocking");
    reset_beside_state();
}

void test_time_budget() {
    using basalt::model::BesideTimeBudget;
    using basalt::model::kBudgetStepTokens;
    using basalt::model::kChunkShareUs;

    // No sample yet: fall back to the caller's cap (the pre-learner behaviour).
    BesideTimeBudget fresh;
    check(fresh.max_slice_layers(2) == 2, "unlearned budget keeps the default 2-layer slice");
    check(fresh.max_tokens(4096) == 4096, "unlearned budget keeps the caller's token cap");
    check(fresh.predicted_us(2) == 0, "unlearned budget predicts nothing");

    // A 40 ms/layer slice: two layers predict 80 ms and fit the 100 ms share.
    BesideTimeBudget fast;
    fast.observe_slice(80000, 2, 2048);
    check(fast.us_per_layer == 40000 && fast.us_per_token == 39, "first sample sets the learned rates directly");
    check(fast.max_slice_layers(2) == 2, "80 ms predicted slice fits the 100 ms share");
    check(fast.max_tokens(4096) == 2560, "token cap rounds down to a 128 step inside the share");
    check(fast.max_tokens(100) == 100, "token cap never exceeds what remains");

    // A 60 ms/layer slice: two layers predict 120 ms, so the learner drops to one layer (the minimum).
    BesideTimeBudget slow;
    slow.observe_slice(120000, 2, 2048);
    check(slow.max_slice_layers(2) == 1, "120 ms predicted slice drops to the one-layer minimum");
    check(slow.max_tokens(4096) == 1664, "slow token rate caps at 13 steps inside the share");
    check(slow.max_tokens(64) == 64, "a remainder below one step is taken as-is");
    // A rate slower than one token per 128 steps still keeps exactly one step.
    BesideTimeBudget glacial;
    glacial.observe_slice(200000, 1, 128);   // 1562 us/token: 100 ms buys 64 tokens, below one step
    check(glacial.max_tokens(4096) == 128, "very slow rate keeps at least one 128-token step");

    // EWMA: one contention spike moves the rate by at most a quarter.
    BesideTimeBudget damped;
    damped.observe_slice(40000, 1, 1024);
    damped.observe_slice(120000, 1, 1024);
    check(damped.us_per_layer == 60000, "spike raises the rate by one quarter, not to the spike");
    // A faster sample pulls the rate back toward it.
    damped.observe_slice(20000, 1, 1024);
    check(damped.us_per_layer == 50000, "faster sample pulls the rate back by one quarter");
    // Degenerate observations are ignored.
    const int64_t before = damped.us_per_layer;
    damped.observe_slice(0, 2, 2048);
    damped.observe_slice(50000, 0, 2048);
    check(damped.us_per_layer == before && damped.samples == 3, "zero-time or zero-layer observations are ignored");
    check(kChunkShareUs == 100000 && kBudgetStepTokens == 128, "share is 100 ms in 128-token steps");
}

void test_pick_policy() {
    using basalt::model::BesideCandidate;
    using basalt::model::BesidePickState;
    using basalt::model::kBudgetGuaranteeEvery;

    check(kBudgetGuaranteeEvery == 4, "oldest guarantee lands every 4th pick");

    BesidePickState st;
    check(st.pick({}) == -1, "empty queue has no pick");
    // Shortest remaining first, ties toward the earlier arrival.
    check(st.pick({{100, 0, 0}, {50, 0, 1}, {50, 0, 2}}) == 1, "shortest remaining wins, earliest seq breaks the tie");
    check(st.pick({{100, 5, 0}, {50, 0, 1}}) == 1, "second pick is still shortest-first");
    check(st.pick({{100, 6, 0}, {50, 0, 1}}) == 1, "third pick is still shortest-first");
    // The 4th pick guarantees the oldest even though it is the longest.
    check(st.pick({{100, 7, 0}, {50, 0, 1}}) == 0, "every 4th pick guarantees the oldest");
    check(st.pick({{100, 8, 0}, {50, 0, 1}}) == 1, "guarantee resets and shortest-first resumes");
    // Oldest tie: earliest arrival wins the guarantee.
    BesidePickState st2;
    (void) st2.pick({{10, 0, 0}, {20, 0, 1}});
    (void) st2.pick({{10, 0, 0}, {20, 0, 1}});
    (void) st2.pick({{10, 0, 0}, {20, 0, 1}});
    check(st2.pick({{30, 9, 2}, {30, 9, 1}}) == 1, "oldest guarantee breaks age ties by arrival order");
}

// Replays PromptPath::forward's paced loop against the pure plan: the slices it would take (event slot, first
// layer, layers), with the invariants the CUDA loop relies on checked on the way. The waits and records live in
// the loop exactly as in forward: a wait at slice n targets the same slot's record from slice n - 2.
struct PlannedSlice {
    int slot;
    int first;
    int layers;
};

std::vector<PlannedSlice> run_paced_chunk(int l0, int l1, int (*layers_of)(int, int)) {
    using basalt::model::BesideSlicePlan;
    BesideSlicePlan slices(l0);
    std::vector<PlannedSlice> taken;
    std::vector<int> end_records[2];   // per slot: the layers whose slice end was recorded, in order
    for (int l = l0; l < l1; ++l) {
        if (slices.at_boundary(l)) {
            const int layers = layers_of(l, l1 - l);
            const int slot = slices.begin(l, layers);
            taken.push_back({slot, l, layers});
            check(layers >= 1, "a slice is at least one layer");
            check(slices.next_boundary > l, "a slice's next boundary moves past its first layer");
            if (slices.index >= 2)
                check(!end_records[slot].empty(), "a wait at slice n follows the same slot's record from slice n - 2");
        }
        if (slices.index >= 0 && slices.end_of_slice(l, l1)) end_records[slices.slot()].push_back(l);
    }
    return taken;
}

int layers_fixed2(int, int left) { return std::min(2, left); }
int layers_one(int, int) { return 1; }
int layers_alternating(int l, int left) { return (l / 4) % 2 == 0 ? std::min(2, left) : 1; }

void test_slice_plan() {
    using basalt::model::BesideSlicePlan;

    check(BesideSlicePlan::kSlice == 2, "the default slice is two layers, as before the learner");
    check(BesideSlicePlan::first_boundary(0) == 0 && BesideSlicePlan::first_boundary(1) == 2 &&
              BesideSlicePlan::first_boundary(49) == 50,
          "the first boundary is the first even layer at or after the chunk's start");

    // A plain 52-layer chunk at the default two layers: 26 slices, slots alternate, boundaries advance by two.
    {
        const std::vector<PlannedSlice> taken = run_paced_chunk(0, 52, layers_fixed2);
        check((int) taken.size() == 26, "a 52-layer chunk takes 26 two-layer slices");
        for (size_t i = 0; i < taken.size(); ++i) {
            check(taken[i].slot == (int) (i % 2), "two slices stay in flight, slot = order % 2");
            check(taken[i].first == (int) (2 * i), "a two-layer chunk's boundaries are the even layers");
            check(taken[i].layers == 2, "an interior slice takes both its layers");
        }
        check(taken.back().first + taken.back().layers == 52, "the last slice ends at the chunk's last layer");
    }
    // An odd chunk: the last slice takes the one layer that is left.
    {
        const std::vector<PlannedSlice> taken = run_paced_chunk(0, 51, layers_fixed2);
        check((int) taken.size() == 26, "a 51-layer chunk still takes 26 slices");
        check(taken.back().layers == 1, "the tail slice takes the one layer left");
        check(taken.back().first == 50, "the tail slice starts at the chunk's last boundary");
    }
    // A learned-slow chunk caps every slice at one layer: 52 slices, boundaries advance by one.
    {
        const std::vector<PlannedSlice> taken = run_paced_chunk(0, 52, layers_one);
        check((int) taken.size() == 52, "one-layer slices take one slice a layer");
        for (size_t i = 0; i < taken.size(); ++i) {
            check(taken[i].slot == (int) (i % 2), "one-layer slices still alternate the two slots");
            check(taken[i].first == (int) i, "one-layer slices take every layer");
        }
    }
    // A learner flipping between two and one layers: boundaries follow the returned layers, slots alternate.
    {
        const std::vector<PlannedSlice> taken = run_paced_chunk(0, 52, layers_alternating);
        int expect = 0;
        for (const PlannedSlice& s : taken) {
            check(s.first == expect, "mixed slice sizes start each slice where the last ended");
            expect = s.first + s.layers;
        }
        check(expect == 52, "mixed slice sizes cover the chunk exactly");
    }
    // The chunk's first boundary past an odd start: the layers before it run inside the first slice's wait
    // window (no take, no record of their own), and the slices still cover the rest.
    {
        const std::vector<PlannedSlice> taken = run_paced_chunk(49, 52, layers_fixed2);
        check(taken.size() == 1 && taken[0].first == 50 && taken[0].layers == 2,
              "an odd start takes its first slice at the next even layer and covers the rest");
    }
    // A one-layer chunk that starts odd takes no boundary: the plan stays before its first slice, and the
    // chunk's end record keeps the original layer-divided slot.
    {
        BesideSlicePlan slices(1);
        check(!slices.at_boundary(1), "an odd-start one-layer chunk takes no boundary");
        check(slices.index == -1, "a chunk with no boundary stays before its first slice");
        const int slot = slices.index >= 0 ? slices.slot() : (1 / BesideSlicePlan::kSlice) % 2;
        check(slot == 0, "the unbounded chunk's end record keeps the layer-divided slot, as before the learner");
    }
    // A non-positive slice size cannot stall the loop: the plan moves at least one layer.
    {
        BesideSlicePlan slices(0);
        const int slot = slices.begin(0, 0);
        check(slot == 0 && slices.next_boundary == 1, "a degenerate size still advances one layer");
    }
}

void test_budget_thread_isolation() {
    // One BesideTimeBudget per prompt path and one beside worker at a time: a budget only ever sees its own
    // session's slices. Threads with separate budgets must converge to the solo run's exact rates, which pins
    // both the learner's determinism and that no state is shared between instances.
    constexpr int kThreads = 4, kIters = 2000;
    basalt::model::BesideTimeBudget solo;
    for (int i = 0; i < kIters; ++i) {
        solo.observe_slice(120000, 2, 2048);
        (void) solo.max_slice_layers(2);
        solo.observe_slice(40000, 1, 1024);
        (void) solo.predicted_us(2);
    }

    std::vector<basalt::model::BesideTimeBudget> budgets((size_t) kThreads);
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t)
        workers.emplace_back([&budgets, t] {
            basalt::model::BesideTimeBudget& b = budgets[(size_t) t];
            for (int i = 0; i < kIters; ++i) {
                b.observe_slice(120000, 2, 2048);
                (void) b.max_slice_layers(2);
                b.observe_slice(40000, 1, 1024);
                (void) b.predicted_us(2);
            }
        });
    for (std::thread& t : workers) t.join();
    for (const basalt::model::BesideTimeBudget& b : budgets) {
        check(b.samples == 2 * kIters, "a worker's budget sees exactly its own session's slices");
        check(b.us_per_layer == solo.us_per_layer, "a worker's rate matches the solo run's exactly");
        check(b.us_per_token == solo.us_per_token, "a worker's token rate matches the solo run's exactly");
        check(&budgets[0] != &budgets[1] && budgets[0].samples == budgets[1].samples,
              "each prompt path's budget stands alone");
    }
}

}  // namespace

int main() {
    test_step_tokens();
    test_slice_cost();
    test_credit_refill_and_cap();
    test_wait_budget_and_round_trigger();
    test_time_budget();
    test_pick_policy();
    test_slice_plan();
    test_budget_thread_isolation();
    test_concurrent_pacing_and_yield_isolation();
    std::printf("beside_pace_test: %d checks passed\n", checks);
    return 0;
}
