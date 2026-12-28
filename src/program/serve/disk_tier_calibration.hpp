// src/program/serve/disk_tier_calibration.hpp - the conversation cache's disk tier priced at the start: the cache
// directory's disk before READY, the model's own prefill once after it, and what real restores pay while the engine
// serves (core/calibration.hpp).
#pragma once

#include "basalt/core/calibration.hpp"

#include <cstdint>

namespace basalt::program::serve {

class Runtime;

/// Before READY, with the disk tier on: the cache directory's read speed measured once per model, parked-cell format,
/// directory (its path and its volume), settings and build (kept in the directory and reused at the next start), and
/// the cost model over the model's image. Bounded, and nothing here can stop the start: a calibration that cannot
/// measure says so and leaves the fallback. The CALIB line waits for the model's figure, or follows at once when
/// the disk itself could not be measured.
void calibrate_disk_tier(Runtime& runtime);
/// After READY and before the first request, when this scope has no prefill figure yet: `--conversation-cache-prefill-probe`
/// synthetic tokens read at position 0 through the session's own prefill entry, timed, and undone (the read's
/// workspaces, the cells, the rings, the graphs and the history go back to a fresh session's), so the figure comes
/// from the model and from no request. Nothing of it is checkpointed or parked. A disk that was not measured is not
/// completed. Then the CALIB line.
void probe_prefill_at_start(Runtime& runtime);
/// A restore from disk: an image of `image_bytes` whose file read took `read_ms` through the disk tier's own reader,
/// and `restore_ms` for the whole of it. The read is the observed read-back (reported beside the probe's figure); what
/// the restore paid beyond its file is the calibration's restore overhead, measured. The record is written back and a
/// CALIB line follows when the crossover moved.
void calibration_note_restore(uint64_t image_bytes, double read_ms, double restore_ms);
/// The figures in force for the RAM cache's value spill, zero for what nobody measured (SpillFigures). The same
/// figures the CALIB line carries.
basalt::core::calibration::SpillFigures disk_tier_figures();

}  // namespace basalt::program::serve
