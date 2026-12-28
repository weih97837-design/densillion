// include/basalt/core/calibration.hpp - the conversation cache's disk tier priced: what a parked conversation's image
// costs to read back against what its tokens cost to read again. The figures are measured once per model, parked-cell
// format and cache volume, kept in the cache directory and read back at the next start; a figure nobody measured is a
// zero the cost model names (Crossover::insufficient), never a guess that passes for one.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::calibration {

/// What the cost model prices a read back and a re-read at. A zero is a figure nobody measured.
struct Rates {
    /// Where the prefill figure came from: a start's own probe, or a figure the caller handed in.
    enum class Prefill : uint8_t { None, Probe, Given };
    double disk_latency_s = 0;             ///< one small read's time: the fixed part of every read back
    double disk_bytes_per_second = 0;      ///< the pieces past the first, read as the disk tier reads them
    double prefill_tokens_per_second = 0;  ///< a prompt's net read, tokens a second
    double restore_overhead_s = 0;         ///< what a restore paid beyond reading its file (0: none measured)
    bool disk_measured = false;
    bool prefill_measured = false;
    bool restore_overhead_measured = false;
    bool fallback = false;                 ///< the figures are the fallback's, not a measurement
    Prefill prefill_source = Prefill::None;
};

/// The fallback with nothing measured: the disk at a plain SSD's read speed, the rest unknown.
Rates fallback_rates();

/// The figures the RAM cache's value spill prices a parked conversation at (the serving runtime's SpillCost): every
/// figure nobody measured is a zero, so the consumer's own fallback applies and nothing passes for a measurement.
/// `restore_overhead_s` is the disk's fixed read (the probe's small read) and the restore's own work (a measured
/// restore's time beyond its file read; 0 when none was measured) added together: the consumer has the one field for
/// what a read back pays beyond its bytes.
struct SpillFigures {
    double disk_bytes_per_second = 0;
    double prefill_tokens_per_second = 0;
    double restore_overhead_s = 0;
};
SpillFigures spill_figures(const Rates& rates);

/// What a calibration is good for: one model, one parked-cell format, one cache directory's volume and one set of the
/// settings that move a speed. The record of another scope is not reused.
struct Scope {
    std::string model;    ///< the model's identity words
    std::string format;   ///< the parked cells' format
    std::string device;   ///< the cache directory's absolute path and its volume's identity (platform::volume_identity)
    std::string config;   ///< the build and setting words that move a speed
    uint64_t key() const;
    bool operator==(const Scope&) const = default;
};

enum class Outcome : uint8_t { Calibrated, Reused, DiskOnly, Fallback };
enum class Reason : uint8_t {
    None, Disabled, Locked, NoRoom, NotDeviceRead, ProbeFailed, TimedOut, Corrupt, ScopeMismatch,
    PrefillDisabled, PrefillNoRoom, PrefillRefused, PrefillFailed   ///< why a measured disk has no prefill figure: the start's prefill probe
};
const char* outcome_text(Outcome outcome);
const char* reason_text(Reason reason);

/// Where reading an image back stops being slower than reading its tokens again.
struct Crossover {
    bool found = false;         ///< a length from which every longer image reads back quicker than it re-reads
    bool insufficient = false;  ///< a rate the model needed was not measured
    int64_t tokens = 0;         ///< that length in tokens (0 when none was found)
};

struct Calibration {
    Scope scope;
    Rates rates;
    Crossover crossover;
    int64_t max_context = 0;      ///< the length the crossover was searched to
    Outcome outcome = Outcome::Fallback;
    Reason reason = Reason::None;
    std::string detail;           ///< the sentence a log line carries (empty: nothing to add)
    uint64_t probe_bytes = 0;     ///< the probe file's size (0: none was written)
    bool bypassed_cache = false;  ///< the probe's reads went past the OS file cache
    int latency_samples = 0;
    int throughput_passes = 0;
    int64_t measured_at = 0;      ///< platform::file_time_now() at the disk's measurement (0: nothing measured)
    int64_t prefill_probe_tokens = 0;   ///< the start's prefill probe: the tokens it read (0: none)
    double prefill_probe_ms = 0;        ///< and its time
    double page_cache_bytes_per_second = 0;   ///< the probe's bytes read hot through the OS file cache: the contrast, priced by nothing
    double observed_read_bytes_per_second = 0; ///< real restores' file reads through the disk tier's own reader, their running mean
    uint64_t observed_reads = 0;                ///< how many
    // the probe's reads as they were measured, for a log line: not kept in the record
    std::vector<std::pair<uint64_t, uint64_t>> pass_us;   ///< (bytes, microseconds) of each timed pass
    std::vector<uint32_t> piece_us;                        ///< each piece's read
    std::vector<uint32_t> latency_us;                      ///< each small read
};

// ---- the cost model ----
/// The seconds a restore of an image of `bytes` spends: its fixed read, its bytes at the disk's rate and the
/// restore's own work. -1 while the disk's rate is not measured.
double read_back_s(const Rates& rates, double bytes);
/// The seconds a prompt of `tokens` tokens spends reading them again. -1 while the prefill rate is not measured.
double recompute_s(const Rates& rates, int64_t tokens);
/// The smallest length from which every longer image is worth the disk tier: reading it back is quicker than reading
/// its tokens again, equal not worth it. `image_bytes` gives an image's bytes at a length; a step is priced at the
/// larger of its two ends, so a step's bytes are never priced under what its ends show. Searched to `max_tokens` in
/// steps of `step` tokens. Nothing found when no length up to `max_tokens` is worth it, or (insufficient) while the
/// disk's or the prefill's rate is not a measured one.
Crossover crossover(const Rates& rates, const std::function<double(int64_t)>& image_bytes, int64_t max_tokens, int64_t step);

// ---- the record ----
/// `<cache_dir>/calibration`: the records, their locks and the probes live beside the conversations, in a folder the
/// store's listing never meets.
std::string record_dir(const std::string& cache_dir);
std::string record_path(const std::string& cache_dir, uint64_t key);
std::string lock_path(const std::string& cache_dir, uint64_t key);
/// The record as its file holds it (tests and the acceptance entry read it back).
std::string record_text(const Calibration& calib);
/// The record's text; false with `err` (Corrupt) when a figure is not a number, or (ScopeMismatch) when the text's
/// words do not hash to the key the caller asked for.
bool parse_record(const std::string& text, uint64_t key, Calibration& out, std::string& err);
/// Writes the record whole: a temporary file renamed over the old one, so a reader finds the one or the other.
bool save(const std::string& cache_dir, const Calibration& calib, std::string& err);
/// The record of `key`, when one is there and whole.
bool load(const std::string& cache_dir, uint64_t key, Calibration& out, std::string& err);

// ---- the disk probe ----
struct ProbeBounds {
    uint64_t max_bytes = 256ull << 20;     ///< the probe file's size
    uint64_t min_bytes = 32ull << 20;      ///< what a slow disk may shrink the probe to
    uint64_t min_free_bytes = 8ull << 30;  ///< what the volume keeps free beside the probe
    int64_t max_ms = 3000;                 ///< the whole probe's bound; past it what was measured is kept
    uint32_t piece_bytes = 4u << 20;       ///< a read of a throughput pass (the disk tier's piece)
    uint32_t small_bytes = 64u << 10;      ///< a read of a latency sample
    int small_reads = 32;
    int readers = 8;                       ///< pieces in flight (the disk tier's readers)
    int prime_passes = 1;                  ///< reads before the timed ones, their time dropped: a disk still busy with the probe's own write
    int passes = 2;
    bool page_cache_pass = true;           ///< a last read of the same bytes hot through the OS file cache, for contrast
};
/// The probe's figures, and the reads they came from: every timed pass's bytes and microseconds, every piece's
/// microseconds, every small read's.
struct DiskProbe {
    double latency_s = 0;             ///< the median small read
    double bytes_per_second = 0;      ///< the lower timed pass, read past the OS file cache
    double best_bytes_per_second = 0; ///< the higher timed pass
    double page_cache_bytes_per_second = 0;   ///< the same bytes read hot through the OS file cache: what a buffered re-read would claim
    uint64_t probe_bytes = 0;
    bool bypassed_cache = false;
    int latency_samples = 0;
    int passes_done = 0;
    std::vector<std::pair<uint64_t, uint64_t>> pass_us;   ///< (bytes, microseconds) of each timed pass, in order
    std::vector<uint32_t> piece_us;                        ///< each piece's read, the timed passes' pieces in order
    std::vector<uint32_t> latency_us;                      ///< each small read
};
enum class ProbeResult : uint8_t { Measured, NoRoom, NotDeviceRead, Failed, TimedOut };
/// Writes a probe file of incompressible bytes in the cache directory's own folder, reads it as the disk tier reads
/// an image (the store's own reads: unbuffered positional reads, its piece size, its readers in flight), and removes
/// it. The reads bypass the OS file cache or the probe says NotDeviceRead: a hot read from RAM is not a disk's. A
/// last read of the same bytes through the cache is kept apart as the figure a buffered re-read would claim. A disk
/// too slow for the whole file within its bound gets a smaller one, never a longer wait.
ProbeResult probe_disk(const std::string& cache_dir, uint64_t key, const ProbeBounds& bounds, DiskProbe& out, std::string& err);
/// The probe a calibration runs; a test hands in one that answers with scripted figures.
using Probe = ProbeResult (*)(const std::string& cache_dir, uint64_t key, const ProbeBounds& bounds, DiskProbe& out, std::string& err);

// ---- the prefill probe ----
/// What a start's prefill probe drives: one session's own entries, as the serving layer hands them over a model
/// session, called on the serving thread. `room` first; once it said Ok, `prefill`, then `end_prompt`, `release` and
/// `clear_history` on every path, a read that threw included: nothing of the probe stays in the session.
struct PrefillTarget {
    enum class Status : uint8_t { Ok, Refused, Failed };
    std::function<Status(int64_t positions)> room;     ///< ModelSession::kv_back: the cells of `positions` positions
    std::function<Status(const int32_t* tokens, int n, int64_t pos, int64_t total)> prefill;   ///< ModelSession::prefill_chunk, no more
    std::function<void()> end_prompt;                  ///< ModelSession::end_prompt: the read's workspaces go
    std::function<void()> release;                     ///< ModelSession::kv_trim(0): the cells, the rings and the graphs go
    std::function<void()> clear_history;               ///< ModelSession::set_history of no tokens: the probe's leave the history
};
struct PrefillProbe {
    enum class Outcome : uint8_t { Measured, Disabled, NoRoom, Refused, Failed };
    Outcome outcome = Outcome::Disabled;
    int64_t tokens = 0;          ///< the tokens read
    double ms = 0;               ///< the read's time
    double tokens_per_second = 0;
    std::string detail;
};
/// A first start's prefill figure: `tokens` synthetic ids (from `seed`, each below `n_vocab`, none of them a
/// request's) read at position 0 through `target`, timed, and undone. `tokens` of 0, or a context that holds none of
/// them: Disabled. The read's own refusal or failure is kept apart from the room's: nothing stays measured that was not.
PrefillProbe probe_prefill(const PrefillTarget& target, int64_t tokens, int64_t n_vocab, int64_t max_tokens, uint64_t seed);

// ---- the whole calibration ----
struct Request {
    Scope scope;
    int64_t max_context = 0;                        ///< the lengths the crossover is searched to
    int64_t step = 16;                              ///< the length step the image's bytes are sampled at
    std::function<double(int64_t)> image_bytes;     ///< an image's bytes at a length
    double prefill_tokens_per_second = 0;           ///< a prefill figure the caller hands in (0: none)
    ProbeBounds bounds;
    int64_t lock_wait_ms = 2000;                    ///< how long a second start waits for the first one's record
    int64_t max_record_age_s = 7 * 86400;           ///< a record older than this is measured again (0: a record never ages)
    Probe probe = probe_disk;
};
/// The calibration of one scope: the record when the same scope has one (Reused), else the disk probe under the
/// scope's lock, so one start measures at a time, and the cost model; the result is written back. Nothing here can
/// fail the caller: a Calibration of Outcome::Fallback says why, and its rates are the fallback's.
Calibration calibrate(const std::string& cache_dir, const Request& req);
/// The cost model over again with a prefill figure that arrived later (a first long read, or a figure the caller
/// hands in): the same record with that figure, its crossover and its outcome (a disk-only calibration becomes a
/// calibrated one). Writes nothing.
Calibration with_prefill(const Calibration& calib, const Request& req, double prefill_tokens_per_second, Rates::Prefill source);
/// The cost model over again with what a restore paid beyond reading its file (the caller's running figure over the
/// restores so far): the record's restore overhead, measured.
Calibration with_restore_overhead(const Calibration& calib, const Request& req, double restore_overhead_s);
/// A real restore's file read through the disk tier's own reader (an image of `bytes` read in `ms`): the observed
/// read-back, the running mean over the restores. Reported beside the probe's figure; it prices nothing.
Calibration with_observed_read(const Calibration& calib, uint64_t bytes, double ms);

/// The figures as one line of key=value words: `CALIB outcome=... reason=... ...`, what the start and the
/// acceptance entry print and the server reads (serve/engine/process_lines.py: calibration_facts).
std::string line_text(const Calibration& calib);

}  // namespace basalt::core::calibration
