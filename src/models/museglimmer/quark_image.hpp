// src/models/museglimmer/quark_image.hpp - the QuarkKV conversation image's host logic, shared by the save, the
// restore and the size prediction so the three can never disagree about what a snapshot is: the sealed extent a
// save takes, the dense cap every global layer's ring was allocated at, and whether the ring still holds the
// tail a snapshot at `positions` would read.
//
// The image keeps `sealed` at or below quark_seal_end(positions): a restore lands `done` there, so the next
// advance never rewinds into ring cells the image did not write. A save whose sealed extent has fallen behind
// the oldest ring cell still held (dense_from) cannot read the tail honestly; it refuses instead of copying
// cells that now belong to later positions. That refusal is permanent for the checkpoint once the head has
// moved on, so the prediction (cells_bytes, through which a slot copy is offered) must say 0 there too, or
// every request re-attempts a save that cannot succeed.
#pragma once

#include "models/museglimmer/model.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::museglimmer {

// The dense ring's capacity for a session of this context: the allocation quark_init hands every global
// layer, the cap quark_advance charges dense_from against, and the cap a restore validates against.
inline int64_t quark_dense_cap(int64_t context) {
    return std::min<int64_t>(std::max<int64_t>(context, kQuarkSink + kQuarkBlock), kQuarkDenseCells);
}

// The sealed extent a save at `positions` takes from a session that has sealed through `done`.
inline int64_t quark_image_sealed(int64_t done, int64_t positions) {
    return std::min(done, quark_seal_end(positions));
}

inline bool quark_image_valid(int64_t positions, int64_t sealed, int64_t cap) {
    return sealed >= kQuarkSink && sealed % kQuarkBlock == 0 && sealed <= std::max<int64_t>(kQuarkSink, positions) &&
           positions - sealed <= cap - kQuarkSink;
}

// Whether a save at `positions` from a session at (`done`, `dense_from`) can read every cell it would copy:
// the tail from the sealed extent must still be in the ring, and the image must fit the dense cap.
inline bool quark_image_saveable(int64_t done, int64_t dense_from, int64_t positions, int64_t cap) {
    if (positions < 0) return false;
    const int64_t sealed = quark_image_sealed(done, positions);
    if (positions > kQuarkSink && sealed < dense_from) return false;
    return quark_image_valid(positions, sealed, cap);
}

// Whether an image at `positions` with this sealed extent may be restored: valid, and no sealed extent past
// the seal_end invariant (a restore lands `done` at `sealed`; past seal_end the next advance would rewind
// into ring cells the image never wrote).
inline bool quark_image_restorable(int64_t positions, int64_t sealed, int64_t cap) {
    return quark_image_valid(positions, sealed, cap) && sealed <= quark_seal_end(positions);
}

// The smallest block-aligned sealed extent that still covers every FP16 ring cell that has been evicted:
// positions below `dense_from` have been overwritten by positions a tail length on, so unsealing below
// this floor would make readers fall back to FP16 cells that now hold later positions. Positions from the
// floor on are still in the ring, and every block below the floor was sealed before the head moved on.
inline int64_t quark_rewind_floor(int64_t dense_from) {
    const int64_t floor = std::max<int64_t>(dense_from, kQuarkSink);
    return (floor + kQuarkBlock - 1) / kQuarkBlock * kQuarkBlock;
}

// The sealed extent an advance at `pos` may land on, from a session that has sealed through `done` with
// oldest ring cell `dense_from`. Normally quark_seal_end(pos): a rewind inside the ring unseals back to it
// and the caller rewrites the rows, so sealing re-reads cells it has just written. A rewind past the ring
// (a cancelled prompt resumed from an old checkpoint, a preempted slot) must not unseal below the rewind
// floor: the evicted prefix stays sealed and attention reads it from the sealed blocks, while the caller
// rewrites from `pos` and sealing catches up block by block as the head passes the floor again. This never
// refuses: refusing here surfaced as an engine exit, and the clamped extent is always safe - it never
// claims a block as sealed that `done` had not sealed, and it never unseals into an evicted cell.
inline int64_t quark_effective_target(int64_t pos, int64_t done, int64_t dense_from) {
    // Unreachable in live state (dense_from trails done by the tail length minus the lag), but never
    // move the sealed cursor at all rather than seal forward into evicted cells.
    if (dense_from > done) return done;
    // The floor can sit one block past done when dense_from trails it by less than a block: never
    // claim that block as sealed without sealing it.
    const int64_t floor = std::min(quark_rewind_floor(dense_from), done);
    return std::max(quark_seal_end(pos), floor);
}

// The oldest ring cell still held after a call writes `rows` rows at `pos`: the head a tail length back,
// never older than the previous value (a rewind rewrites from behind, it does not bring evicted cells
// back). `pos == 0` is a fresh conversation: the sink is all that is held.
inline int64_t quark_dense_from_after(int64_t pos, int64_t rows, int64_t dense_from, int64_t cap) {
    if (pos == 0) dense_from = kQuarkSink;
    return std::max(dense_from, pos + rows - (cap - kQuarkSink));
}

}  // namespace basalt::models::museglimmer
