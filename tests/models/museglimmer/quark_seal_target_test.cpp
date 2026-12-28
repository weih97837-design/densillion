// tests/models/museglimmer/quark_seal_target_test.cpp - the sealing a batch window asks of each slot, as the numbers
// the batch path computes them: a slot's head seals a lag behind what that conversation itself has written, so a
// window never seals a cell its slot has not written, however far another slot's head runs ahead; the dense ring's cells
// at its cap, and the cache lines a decode window warms per cell. CPU only.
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
void check(bool ok, const std::string& what) { check(ok, what.c_str()); }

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
    // a Quark layer's dense ring ends at its cap: a position there rings into the tail's first cell, where a plain
    // key % cap would name the sink's first cell (a decode window warms none of a Quark layer's cells for that)
    mg::SegKv dense_full;
    dense_full.cap = mg::kQuarkDenseCells, dense_full.quark = &ring_store;
    check(mg::kv_cell(dense_full, mg::kQuarkDenseCells) == kSink && mg::kv_cell(dense_full, mg::kQuarkDenseCells + 7) == kSink + 7,
          "past the dense cap a position's cell is the tail's first ones, not key % cap");
    // the lines a decode window warms per cell: a cache on the lines gives a cell its own lines, none twice; one whose
    // bases or strides fall inside a line keeps the extra line for the cell across two
    alignas(128) static float lined[4096];
    constexpr int64_t f16 = mg::kv_cell_bytes(mg::KvType::F16, 2, mg::kHeadDim), n4 = mg::kv_cell_bytes(mg::KvType::N4, 2, mg::kHeadDim);
    check(f16 == 512 && mg::kv_cell_lines(f16, 2 * f16, 2 * f16, lined, lined + f16 / 4) == 4,
          "an fp16 cell of two heads on the lines is four lines, each once");
    check(mg::kv_cell_lines(f16, 2 * f16, 2 * f16, lined, lined + 1) == 5, "a value cache off the line leaves a cell across two");
    check(n4 == 144 && mg::kv_cell_lines(n4, 256, 256, lined, lined) == 2 && mg::kv_cell_lines(n4, 2 * n4, 2 * n4, lined, lined) == 3,
          "an NVFP4 cell of two heads is two lines on the lines, three at the stride two such caches leave");
    // a batch window's per-slot seal runs at the request's own pos + n_tokens before that window is written: the seal
    // stays behind the written head for every window the engine supports, because a target crosses into unwritten
    // cells only at a window of 224 rows (pos + n - lag reaching pos + 16), and the widest batch window is 64 rows
    // (kBatchRows, spec lookup included), refused past the model's verify rows.
    for (const int64_t pos : {int64_t{kSink}, int64_t{400}, int64_t{3000}, int64_t{8000}}) {
        for (const int64_t n : {int64_t{1}, int64_t{8}, int64_t{16}, int64_t{32}, int64_t{64}}) {
            check(mg::quark_seal_end(pos + n) <= pos,
                  "a window of " + std::to_string(n) + " rows at " + std::to_string(pos) +
                      " seals nothing past its own written head");
        }
    }
    constexpr int64_t kCrossingRows = mg::kQuarkLag + mg::kQuarkBlock;   // 224: the window width a crossing would need
    check(mg::kBatchRows < kCrossingRows, "the widest batch window (64 rows) is below the crossing window (224)");
    check(mg::quark_seal_end(400 + kCrossingRows) > 400, "a 224-row window would cross (and none is supported)");
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
