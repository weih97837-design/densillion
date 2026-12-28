// src/program/serve/disk_tier_calibration.hpp - the conversation cache's disk tier priced at the start, and completed
// by the first long prompt read and the first restore from disk (core/calibration.hpp).
#pragma once

#include "basalt/core/calibration.hpp"

#include <cstdint>

namespace basalt::program::serve {

class Runtime;

/// At the start, before READY, with the disk tier on: the cache directory's read speed measured once per model,
/// parked-cell format, directory and build (kept in the directory and reused at the next start), the cost model over
/// the model's image, and one CALIB line. Bounded, and nothing here can stop the start: a calibration that cannot
/// measure says so on its line and leaves the fallback.
void calibrate_disk_tier(Runtime& runtime);
/// A request's prompt read of `tokens` tokens in `ms` (its net read). A long one moves the prefill figure the
/// calibration prices a re-read at; the quickest long read names it, so a read under load never lowers it. The record
/// is written back, and a CALIB line follows, when the crossover moved.
void calibration_note_read(int64_t tokens, double ms);
/// A restore from disk: `read_ms` to read its image and `restore_ms` for the whole of it. What it paid beyond its
/// file is the calibration's restore overhead, measured; the record and a CALIB line follow when the crossover moved.
void calibration_note_restore(double read_ms, double restore_ms);
/// The figures in force for the RAM cache's value spill, zero for what nobody measured (SpillFigures). The same
/// figures the CALIB line carries.
basalt::core::calibration::SpillFigures disk_tier_figures();

}  // namespace basalt::program::serve
