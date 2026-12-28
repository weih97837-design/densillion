// tests/models/museglimmer/quark_seal_target_test.cpp - the sealing a batch window asks of each slot, as the numbers
// the batch path computes them: a slot's head seals a lag behind what that conversation itself has written, so a
// window never seals a cell its slot has not written, however far another slot's head runs ahead. CPU only.
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/model.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

constexpr int64_t kSink = mg::kQuarkSink, kLag = mg::kQuarkLag, kBlock = mg::kQuarkBlock;

}  // namespace

int main() {
    // a slot's seal target is its own head a lag behind, on a block boundary: quark_seal_end(head) is what
    // batch_reserve asks of that slot alone, from that slot's own request's head
    check(mg::quark_seal_end(mg::kQuarkSink) == kSink && mg::quark_seal_end(0) == kSink,
          "at or below the sink nothing seals (the seal stays at the sink)");
    check(mg::quark_seal_end(kSink + kLag) == kSink, "a head at sink + lag still seals nothing (the first block ends past it)");
    check(mg::quark_seal_end(kSink + kLag + 1) == kSink, "a head one past that seals nothing new either (its block is not whole)");
    check(mg::quark_seal_end(kSink + kLag + kBlock) == kSink + kBlock, "a head a block past sink + lag seals exactly the first block");
    // heads of several slots of different lengths: each target is its own, none reaches the head that asked it
    const int64_t heads[] = {340, 352, 560, 1000, 2048, 5000, 9000};
    for (const int64_t h : heads) {
        const int64_t t = mg::quark_seal_end(h);
        check(t <= h - kLag && t % kBlock == 0, "a target sits a lag behind its own head, whole blocks");
        check(t <= mg::quark_blocks(h) * kBlock + kSink, "the target covers no block past what the position range has");
    }
    // two slots whose heads differ by more than the lag, as a batch of a short and a long conversation: the short
    // slot's own target seals only its own written blocks, never up to the long slot's head
    const int64_t short_head = 400, long_head = short_head + kLag + 64;
    check(mg::quark_seal_end(short_head) + kLag <= short_head + kBlock &&
              mg::quark_seal_end(long_head) > mg::quark_seal_end(short_head) + 4 * kBlock,
          "the long slot's target runs ahead of the short slot's, and the short slot's own target stays behind its head");
    // what the batch must never do: a slot sealing at another slot's head would cover cells it has not written
    const int64_t borrowed = mg::quark_seal_end(long_head);
    check(borrowed > short_head - kLag, "the borrowed head's seal crosses cells the short slot has not written (the bug)");
    check(mg::quark_seal_end(short_head) <= short_head - kLag, "the slot's own seal never does");
    // the dense ring's cell of a position: the sink stays put, the tail rings over cap - sink cells (kv_cell)
    mg::SegKv dense;
    dense.cap = 448;
    static mg::QuarkStore ring_store;   // kv_cell reads the pointer's nullness only
    dense.quark = &ring_store;
    check(mg::kv_cell(dense, 5) == 5, "a sink position stays at itself");
    check(mg::kv_cell(dense, kSink) == kSink && mg::kv_cell(dense, kSink + 319) == kSink + 319,
          "the tail's first pass sits in order (448 - 128 = 320 tail cells)");
    check(mg::kv_cell(dense, kSink + 320) == kSink, "one past the tail's length wraps to the tail's first cell");
    check(mg::kv_cell(dense, 5000) == kSink + (5000 - kSink) % (448 - kSink), "a far position rings by the tail's length");
    // the unsealed tail must hold every position past the sealed extent: the candidate's dense cap carries the lag,
    // two prompt chunks and a block beyond the sink, so a slot that seals in step never has a live cell overwritten
    check(mg::kQuarkDenseCells - kSink >= kLag + kBlock, "the dense tail is longer than the lag plus a block");
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
