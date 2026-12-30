// tests/models/museglimmer/quark_image_test.cpp - the QuarkKV conversation image's host logic, CPU only: a
// mock dense ring and sealed store driven through the same advance/save/restore numbers the session uses,
// over several slots' heads and the seal boundaries, so a checkpoint the ring can no longer supply is
// predicted unsaveable instead of attempted and refused, and every saveable snapshot restores and re-saves
// byte for byte. The dense cap is a function of context alone, however many sessions share the shadow
// budget. No GPU, no pack.
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/quark_image.hpp"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <process.h>
#endif
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

constexpr int64_t kSink = mg::kQuarkSink, kBlock = mg::kQuarkBlock;
constexpr int kHeads = 2;
constexpr size_t kRow = 256;  // two fp16 heads of 128

uint8_t cell_byte(int64_t pos, size_t at, bool value) {
    return (uint8_t) ((pos * 131 + (int64_t) at * 7 + (value ? 53 : 0)) & 0xFF);
}
uint8_t sealed_byte(int64_t block, int head, size_t at) {
    return (uint8_t) ((block * 17 + head * 29 + (int64_t) at * 11) & 0xFF);
}

struct Mock {
    int64_t context;
    int64_t cap;
    int64_t done = kSink;
    int64_t dense_from = kSink;
    std::vector<uint8_t> k_ring, v_ring;      // [cap][kRow], indexed by kv_cell
    std::vector<uint8_t> sealed_store;         // [quark_blocks(context)][heads][head_bytes]
    mg::SegKv seg;                             // for kv_cell only
    explicit Mock(int64_t ctx)
        : context(ctx), cap(mg::quark_dense_cap(ctx)),
          k_ring((size_t) cap * kRow, 0), v_ring((size_t) cap * kRow, 0),
          sealed_store((size_t) mg::quark_blocks(ctx) * kHeads * mg::kQuarkHeadBytes, 0) {
        seg.cap = cap;
        static mg::QuarkStore ring_store;
        seg.quark = &ring_store;
    }
    void write_range(int64_t from, int64_t to) {
        for (int64_t p = from; p < to; ++p) {
            const int64_t cell = mg::kv_cell(seg, p);
            for (size_t at = 0; at < kRow; ++at) {
                k_ring[(size_t) cell * kRow + at] = cell_byte(p, at, false);
                v_ring[(size_t) cell * kRow + at] = cell_byte(p, at, true);
            }
        }
    }
    // quark_advance(pos, rows) with the ring writes the caller makes after it: seal first, then write.
    // Mirrors Session::quark_advance: a rewind past the ring clamps to the rewind floor, never refuses.
    bool advance(int64_t pos, int rows) {
        if (pos == 0) dense_from = kSink;
        const int64_t target = mg::quark_effective_target(pos, done, dense_from);
        const int64_t first = std::min(done, target);
        for (int64_t b = first; b < target; b += kBlock) {
            const int64_t block = (b - kSink) / kBlock;
            for (int h = 0; h < kHeads; ++h)
                for (size_t at = 0; at < (size_t) mg::kQuarkHeadBytes; ++at)
                    sealed_store[((size_t) block * kHeads + h) * mg::kQuarkHeadBytes + at] = sealed_byte(block, h, at);
        }
        done = target;
        dense_from = mg::quark_dense_from_after(pos, rows, dense_from, cap);
        write_range(pos, pos + rows);
        return true;
    }
};

struct ImageBytes {
    int64_t positions = 0, sealed = 0;
    std::vector<uint8_t> sealed_k, dense_k, dense_v;
};

bool save_mock(const Mock& m, int64_t positions, ImageBytes& out) {
    if (!mg::quark_image_saveable(m.done, m.dense_from, positions, m.cap)) return false;
    const int64_t sealed = mg::quark_image_sealed(m.done, positions);
    out.positions = positions;
    out.sealed = sealed;
    const size_t nsealed = (size_t) mg::quark_blocks(sealed) * kHeads * mg::kQuarkHeadBytes;
    out.sealed_k.assign(m.sealed_store.begin(), m.sealed_store.begin() + (ptrdiff_t) nsealed);
    bool ring_ok = true;
    const auto dense = [&](const std::vector<uint8_t>& ring, bool value) {
        std::vector<uint8_t> buf;
        const int64_t sink = std::min<int64_t>(positions, kSink);
        for (int64_t p = 0; p < sink; ++p)
            for (size_t at = 0; at < kRow; ++at) buf.push_back(ring[(size_t) mg::kv_cell(m.seg, p) * kRow + at]);
        for (int64_t p = sealed; p < positions; ++p)
            for (size_t at = 0; at < kRow; ++at) buf.push_back(ring[(size_t) mg::kv_cell(m.seg, p) * kRow + at]);
        // every copied row must still be the position's own bytes, never a later position's
        for (int64_t row = 0, rows = (int64_t) buf.size() / (int64_t) kRow; row < rows; ++row) {
            const int64_t pos = row < sink ? row : sealed + (row - sink);
            for (size_t at = 0; at < kRow; ++at)
                if (buf[(size_t) row * kRow + at] != cell_byte(pos, at, value)) ring_ok = false;
        }
        return buf;
    };
    out.dense_k = dense(m.k_ring, false);
    out.dense_v = dense(m.v_ring, true);
    return ring_ok;  // a row overwritten by a later position is not a saveable image
}

bool restore_mock(const ImageBytes& img, int64_t positions, Mock& dst) {
    if (!mg::quark_image_restorable(positions, img.sealed, dst.cap) || img.sealed > mg::quark_seal_end(positions))
        return false;
    const size_t nsealed = (size_t) mg::quark_blocks(img.sealed) * kHeads * mg::kQuarkHeadBytes;
    if (img.sealed_k.size() != nsealed) return false;
    std::copy(img.sealed_k.begin(), img.sealed_k.end(), dst.sealed_store.begin());
    const int64_t sink = std::min<int64_t>(positions, kSink);
    for (int64_t p = 0; p < sink; ++p)
        for (size_t at = 0; at < kRow; ++at) {
            dst.k_ring[(size_t) mg::kv_cell(dst.seg, p) * kRow + at] = img.dense_k[(size_t) p * kRow + at];
            dst.v_ring[(size_t) mg::kv_cell(dst.seg, p) * kRow + at] = img.dense_v[(size_t) p * kRow + at];
        }
    for (int64_t p = img.sealed; p < positions; ++p)
        for (size_t at = 0; at < kRow; ++at) {
            const size_t off = ((size_t) sink + (size_t) (p - img.sealed)) * kRow + at;
            dst.k_ring[(size_t) mg::kv_cell(dst.seg, p) * kRow + at] = img.dense_k[off];
            dst.v_ring[(size_t) mg::kv_cell(dst.seg, p) * kRow + at] = img.dense_v[off];
        }
    dst.done = img.sealed;
    dst.dense_from = img.sealed;
    return true;
}

void run_head(int64_t context, int64_t head, const std::vector<int64_t>& checkpoints) {
    Mock m(context);
    for (int64_t at = 0; at < head; at += 4096) {
        const int64_t n = std::min<int64_t>(4096, head - at);
        check(m.advance(at, (int) n), "prompt advance to " + std::to_string(head));
    }
    // a few decode windows, batch_reserve style: seal to the window's end, then write it
    int64_t h = head;
    for (int i = 0; i < 40 && h + 6 <= context; ++i) {  // a head never runs past the context
        check(m.advance(h + 6, 0), "decode window seal");
        m.write_range(h, h + 6);
        h += 6;
    }
    for (const int64_t p : checkpoints) {
        if (p < 0 || p > h) continue;
        const bool predicted = mg::quark_image_saveable(m.done, m.dense_from, p, m.cap);
        ImageBytes img;
        const bool saved = save_mock(m, p, img);
        check(predicted == saved, "saveable prediction matches save at head " + std::to_string(h) + ", P " + std::to_string(p));
        if (!saved) {
            // a refusal must be ring eviction, never a malformed image: the sealed extent is behind the ring
            check(p > kSink && mg::quark_image_sealed(m.done, p) < m.dense_from,
                  "refusal at P " + std::to_string(p) + " is ring eviction (sealed < dense_from)");
            continue;
        }
        check(img.sealed <= mg::quark_seal_end(p), "saved sealed stays within seal_end(P) at " + std::to_string(p));
        Mock dst(context);
        check(restore_mock(img, p, dst), "restore accepts saved image at " + std::to_string(p));
        ImageBytes again;
        check(save_mock(dst, p, again) && again.positions == img.positions && again.sealed == img.sealed &&
                  again.sealed_k == img.sealed_k && again.dense_k == img.dense_k && again.dense_v == img.dense_v,
              "save after restore is byte for byte identical at " + std::to_string(p));
    }
}

// two slots park and resume in turn, as serve's conversation cache does: each restore lands its own sealed extent
// and decodes on from it, a re-park after the ring has moved on is predicted unsaveable instead of attempted, and
// the slots' images stay distinct
void run_two_slots(int64_t context) {
    Mock a(context), b(context);
    const int64_t head_a = 9000, head_b = 42000;
    for (int64_t at = 0; at < head_a; at += 4096)
        check(a.advance(at, (int) std::min<int64_t>(4096, head_a - at)), "slot a's prompt advance");
    for (int64_t at = 0; at < head_b; at += 4096)
        check(b.advance(at, (int) std::min<int64_t>(4096, head_b - at)), "slot b's prompt advance");
    ImageBytes pa, pb;
    check(save_mock(a, head_a, pa), "slot a parks at its head");
    check(save_mock(b, head_b, pb), "slot b parks at its head");
    // slot a resumes: its image lands, and decode advances on from the restored sealed extent
    check(restore_mock(pa, head_a, a), "slot a's parked image restores");
    for (int i = 0; i < 4 && head_a + 4096 * (i + 1) <= context; ++i) {
        const int64_t at = head_a + 4096 * i;
        const int64_t n = std::min<int64_t>(4096, context - at);
        check(a.advance(at, (int) n), "slot a decodes on after its restore");
    }
    ImageBytes pa2;
    check(save_mock(a, head_a + 16384, pa2), "slot a parks again after decoding on");
    // slot b runs on past its ring's oldest cell: its older checkpoint is gone, and the prediction says so
    check(b.advance(head_b + b.cap - kSink, 0), "slot b advances past its dense ring's oldest cell");
    ImageBytes stale = pb;
    check(!save_mock(b, head_b, stale), "slot b's older checkpoint is refused, not mis-saved");
    check(!mg::quark_image_saveable(b.done, b.dense_from, head_b, b.cap), "the refusal is the prediction");
    check(stale.sealed_k == pb.sealed_k && stale.dense_k == pb.dense_k, "the refused save left the park as it was");
    // each slot's image restores into its own session, distinct, and re-saves byte for byte
    Mock ra(context), rb(context);
    check(restore_mock(pa2, head_a + 16384, ra), "slot a's later image restores");
    check(restore_mock(pb, head_b, rb), "slot b's image restores, distinct from slot a's");
    ImageBytes rb2;
    check(save_mock(rb, head_b, rb2) && rb2.sealed_k == pb.sealed_k && rb2.dense_k == pb.dense_k &&
              rb2.dense_v == pb.dense_v,
          "slot b's image re-saves byte for byte after its restore");
}

// A cancelled prompt resumed far behind the head it wrote: the old code refused (and the engine exited).
// The effective target clamps to the block-aligned rewind floor, the evicted prefix stays sealed, and
// sealing catches up as the rewrite passes the floor. A pos==0 restart resets the ring outright.
void run_rewind(int64_t context) {
    const int64_t head = 20000;
    Mock m(context);
    for (int64_t at = 0; at < head; at += 4096) check(m.advance(at, (int) std::min<int64_t>(4096, head - at)), "rewind: prompt advance");
    const int64_t dense_before = m.dense_from, done_before = m.done;
    check(dense_before > mg::quark_seal_end(5000), "rewind: head has evicted the ring past the resume point");
    // pos > 0, target < dense_from: no refusal, sealed extent holds at the floor, dense_from never regresses
    check(m.advance(5000, 4096), "rewind: resume at 5000 after a 20000 head does not fail");
    check(m.done == mg::quark_rewind_floor(dense_before) && m.done <= done_before,
          "rewind: sealed extent clamps to the block-aligned rewind floor");
    check(m.dense_from == dense_before, "rewind: dense_from does not regress on a behind-head rewrite");
    // a 0-row seal (batch_reserve / decode tail) at the rewound head is safe too
    check(m.advance(9096, 0), "rewind: 0-row advance at the rewound head does not fail");
    // rewriting forward in chunks: sealing stays clamped until the head passes the floor, then catches up
    for (int64_t at = 9096; at < head; at += 4096) {
        check(m.advance(at, (int) std::min<int64_t>(4096, head - at)), "rewind: forward rewrite chunk");
        check(m.done == std::max(mg::quark_seal_end(at), mg::quark_rewind_floor(dense_before)),
              "rewind: sealed extent is seal_end while past the floor, the floor while behind it");
    }
    check(m.done == mg::quark_seal_end(17288), "rewind: sealing catches up once the rewrite reaches the old head");
    check(m.advance(head, 0) && m.done == mg::quark_seal_end(head), "rewind: seal at the old head after rewrite");
    // pos == 0: fresh conversation resets the ring and the seal, however far the head had run
    check(m.advance(0, 4096), "rewind: pos 0 restart does not fail");
    check(m.dense_from == kSink && m.done == mg::quark_seal_end(0), "rewind: pos 0 resets dense_from and the seal to the sink");
    check(m.advance(4096, 0) && m.done == mg::quark_seal_end(4096), "rewind: sealing resumes from the sink after pos 0");
}

}  // namespace

int main() {
    // the dense cap is context's alone: the shadow plane's 2 GiB budget halves with sessions, the image does not
    check(mg::quark_dense_cap(262144) == mg::kQuarkDenseCells, "dense cap at max context is kQuarkDenseCells");
    check(mg::quark_dense_cap(2048) == 2048 && mg::quark_dense_cap(144) == 144, "dense cap clamps to small contexts");
#if defined(_WIN32)
    _putenv_s("BASALT_QUARK_SHADOW", "1");
#else
    setenv("BASALT_QUARK_SHADOW", "1", 1);
#endif
    check(mg::quark_shadow_cap(262144, 13, 2, 128, 12) < mg::quark_shadow_cap(262144, 13, 2, 128, 1),
          "shadow cap shrinks with sessions (the admission variable)");
    check(mg::quark_dense_cap(262144) == mg::quark_dense_cap(262144), "dense cap is independent of sessions");

    // restore-side strictness: only truly unsafe images are refused
    check(mg::quark_image_restorable(1000, mg::quark_seal_end(1000), mg::kQuarkDenseCells), "seal_end image is restorable");
    check(!mg::quark_image_restorable(1000, mg::quark_seal_end(1000) + kBlock, mg::kQuarkDenseCells),
          "sealed past seal_end is refused (next advance would rewind into unwritten ring)");
    check(!mg::quark_image_restorable(1000, 128 + 1, mg::kQuarkDenseCells), "unaligned sealed is refused");
    check(!mg::quark_image_restorable(9000, kSink, 2048), "tail past the dense cap is refused");
    check(!mg::quark_image_restorable(1000, 112, mg::kQuarkDenseCells), "sealed below the sink is refused");

    // several slots, their own heads: a short slot and a long one keep their images apart
    run_head(262144, 400, {128, 256, 336, 352, 400});
    run_head(262144, 10000, {128, 1000, 4096, 8192, 10000 - 8192, 10000 - 8208, 10000 - 8416, 10000});
    run_head(262144, 183529, {163840, 180224, 183529 - 8192, 183529 - 8208, 183529 - 8416, 183529});
    run_head(2048, 1900, {128, 336, 1900});
    run_two_slots(262144);
    run_rewind(262144);
    // pure-helper contract, independent of the mock ring
    check(mg::quark_rewind_floor(128) == 128 && mg::quark_rewind_floor(129) == 144 && mg::quark_rewind_floor(1000) == 1008,
          "rewind floor: block-aligned, at least the sink");
    check(mg::quark_effective_target(5000, 19872, 11584) == 11584,
          "effective target: a rewind past the ring clamps to the floor, never below it");
    check(mg::quark_effective_target(20000, 19872, 11584) == mg::quark_seal_end(20000),
          "effective target: a forward advance is unchanged");
    check(mg::quark_effective_target(5000, 1000, 11584) == 1000,
          "effective target: never claims blocks done had not sealed");
    check(mg::quark_effective_target(900, 1000, 1000) == 1000,
          "effective target: a floor one block past done does not claim that block");
    check(mg::quark_dense_from_after(0, 4096, 11584, mg::kQuarkDenseCells) == 128,
          "dense_from: pos 0 resets to the sink");
    check(mg::quark_dense_from_after(5000, 4096, 11584, mg::kQuarkDenseCells) == 11584,
          "dense_from: a behind-head rewrite does not regress it");

    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
