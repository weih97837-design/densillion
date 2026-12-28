#pragma once

namespace basalt::program::cli {

/// `basalt calibrate --dir DIR [--probe-mib N] [--prefill-tok-s X --bytes-per-token B [--fixed-bytes F]] [--max-context N]`:
/// the conversation cache's disk tier calibrated on DIR as a start would, for a machine's acceptance with no model
/// and no GPU: the same probe, cost model, lock and record. One CALIB line on standard output (the figures of a
/// measurement or of a fallback and its reason); the exit code is 0 when the disk was measured, 3 for a fallback,
/// 2 for a usage error. A second run on the same DIR reuses the record and says so.
int calibrate_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
