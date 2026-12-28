// tests/core/calibration_test.cpp - the disk tier's calibration on the host: the cost model, the record, and the
// calibration over a probe that answers with scripted figures (a test double; the real probe runs on a scratch folder
// at the end). What the doubles prove is the arithmetic and the flow; a model's real figures come from the engine.
#include "basalt/core/calibration.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace calibration_test {
using namespace basalt::core::calibration;
namespace pf = basalt::platform;

inline int checks = 0;
inline void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

// ---- the probe's double ----
struct Script {
    ProbeResult result = ProbeResult::Measured;
    double latency_s = 0.001, bytes_per_second = 3e9;
    int calls = 0;
};
inline Script script;

ProbeResult scripted_probe(const std::string&, uint64_t, const ProbeBounds&, DiskProbe& out, std::string& err) {
    ++script.calls;
    if (script.result != ProbeResult::Measured) {
        err = "the scripted probe refused";
        return script.result;
    }
    out.latency_s = script.latency_s;
    out.bytes_per_second = out.best_bytes_per_second = script.bytes_per_second;
    out.probe_bytes = 1u << 20;
    out.bypassed_cache = true;
    out.latency_samples = 4;
    out.passes_done = 2;
    return ProbeResult::Measured;
}

// A scratch folder under the temp directory, one a run.
struct Scratch {
    std::string dir;
    Scratch() {
        static int n = 0;
        dir = pf::temp_dir() + "/basalt-calibration-test-" + std::to_string(pf::file_time_now()) + "-" + std::to_string(pf::now_us()) +
              "-" + std::to_string(++n);
        std::filesystem::remove_all(dir);
        check(pf::make_dirs(dir), "the scratch folder is created");
    }
    ~Scratch() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    bool exists(const std::string& path) const {
        uint64_t size = 0;
        return pf::file_size(path, size);
    }
};

// An image of 100 KiB a token.
double linear_image(int64_t tokens) { return 100000.0 * (double) tokens; }

Rates measured_rates(double latency_s, double bps, double prefill_tps) {
    Rates r;
    r.disk_latency_s = latency_s;
    r.disk_bytes_per_second = bps;
    r.prefill_tokens_per_second = prefill_tps;
    r.disk_measured = true;
    r.prefill_measured = prefill_tps > 0;
    r.prefill_source = prefill_tps > 0 ? Rates::Prefill::Given : Rates::Prefill::None;
    return r;
}

Scope scope(const char* format = "fp16") {
    Scope s;
    s.model = "museglimmer file=abc";
    s.format = format;
    s.device = "D:/cache/conversations";
    s.config = "kv=default spec=4 engine=0.11.0";
    return s;
}

Request request(const Scope& s, int64_t step = 16, double prefill_tps = 0) {
    Request r;
    r.scope = s;
    r.max_context = 8192;
    r.step = step;
    r.image_bytes = linear_image;
    r.prefill_tokens_per_second = prefill_tps;
    r.probe = scripted_probe;
    r.lock_wait_ms = 0;
    return r;
}

void cost_model() {
    const Rates r = measured_rates(0.001, 3e9, 2e4);
    // the two costs: 100 KiB a token at 3 GB/s against 20 000 tokens a second, a millisecond to open
    check(std::fabs(read_back_s(r, 3e9) - 1.001) < 1e-9, "a read back is its latency and its bytes at the disk's rate");
    check(std::fabs(recompute_s(r, 20000) - 1.0) < 1e-12, "a re-read is its tokens at the prefill's rate");
    Rates blind = fallback_rates();
    check(read_back_s(blind, 1e6) < 0 && recompute_s(blind, 1e6) < 0, "a rate nobody measured prices nothing");
    check(blind.fallback && blind.disk_bytes_per_second == 1.5e9 && !blind.disk_measured, "the fallback names itself and holds the one rate");

    // reading T tokens again costs T / 20000; reading the image back costs 0.001 + 100000 T / 3e9: they meet at 60
    const Crossover exact = crossover(r, linear_image, 8192, 1);
    check(exact.found && exact.tokens == 61 && !exact.insufficient, "at a one-token step the crossover is the first length past the meeting point");
    const Crossover stepped = crossover(r, linear_image, 8192, 16);
    check(stepped.found && stepped.tokens == 84, "a 16-token step prices each step at its larger end: the crossover moves up, never down");
    for (int64_t t = exact.tokens; t < 8192; t += 7)
        check(recompute_s(r, t) > read_back_s(r, linear_image(t)), "every length from the crossover on is worth the disk tier");
    check(recompute_s(r, exact.tokens - 1) <= read_back_s(r, linear_image(exact.tokens - 1)), "the length before it is not");

    // a sawtooth the step's ends see: the larger end prices the step
    auto tooth = [](int64_t t) { return 100000.0 * (double) t + (t % 16 == 15 ? 4e8 : 0.0); };
    const Crossover saw = crossover(r, tooth, 8192, 16);
    check(saw.found && saw.tokens > stepped.tokens, "a tooth inside a step moves the crossover up");

    // no crossing: a prefill so quick that reading back never beats it
    const Crossover none = crossover(measured_rates(0.001, 3e9, 1e6), linear_image, 8192, 16);
    check(!none.found && !none.insufficient && none.tokens == 0, "a model whose re-reads are always quicker has no crossover, and says so");
    // not enough within the context either
    const Crossover short_ctx = crossover(measured_rates(0.001, 3e9, 2e4), linear_image, 50, 1);
    check(!short_ctx.found && !short_ctx.insufficient, "a context shorter than the crossover holds no crossover");
    // insufficient: a rate missing
    const Crossover blind_cross = crossover(fallback_rates(), linear_image, 8192, 16);
    check(!blind_cross.found && blind_cross.insufficient, "without a prefill figure the crossover is insufficient, never a number");
    const Crossover no_disk = crossover(measured_rates(0, 0, 2e4), linear_image, 8192, 16);
    check(!no_disk.found && no_disk.insufficient, "without a disk figure likewise");
    const Crossover no_image = crossover(r, nullptr, 8192, 16);
    check(!no_image.found && no_image.insufficient, "and without the image's bytes");

    // fast and slow disks with the same model: the slower one's crossover is further out, a slow one's none
    const Crossover slow = crossover(measured_rates(0.008, 1e8, 2e4), linear_image, 8192, 16);
    check(!slow.found && !slow.insufficient, "a slow disk never pays for this image: none, not a guess");
    const Crossover medium = crossover(measured_rates(0.002, 2.5e9, 2e4), linear_image, 8192, 16);
    check(medium.found && medium.tokens > stepped.tokens, "a slower disk and a longer fixed read price a longer crossover");
    const Crossover at_fallback = crossover(measured_rates(0.002, 1.5e9, 2e4), linear_image, 8192, 16);
    check(!at_fallback.found, "at the fallback's rate this image never pays for itself: the figure is the disk's, not a default's");

    // what the consumer gets: zeros for what nobody measured, the fixed read in the one overhead field
    const SpillFigures f = spill_figures(r);
    check(f.disk_bytes_per_second == 3e9 && f.prefill_tokens_per_second == 2e4 && std::fabs(f.restore_overhead_s - 0.001) < 1e-12,
          "the spill figures carry the measured rates and the disk's fixed read as the overhead");
    const SpillFigures blind_f = spill_figures(blind);
    check(blind_f.disk_bytes_per_second == 0 && blind_f.prefill_tokens_per_second == 0 && blind_f.restore_overhead_s == 0,
          "the fallback's figures hand the consumer zeros, so its own fallback applies: nothing passes for a measurement");
    Rates restore = r;
    restore.restore_overhead_s = 0.005;
    restore.restore_overhead_measured = true;
    check(std::fabs(spill_figures(restore).restore_overhead_s - 0.006) < 1e-12, "a measured restore overhead adds to the disk's fixed read");
    Rates half = r;
    half.prefill_measured = false;
    check(spill_figures(half).prefill_tokens_per_second == 0, "a prefill figure that is not measured is not handed over");
}

void record_roundtrip() {
    Scratch s;
    Calibration c;
    c.scope = scope();
    c.rates = measured_rates(0.0007, 2.5e9, 18000);
    c.crossover = crossover(c.rates, linear_image, 8192, 16);
    c.max_context = 8192;
    c.outcome = Outcome::Calibrated;
    c.probe_bytes = 256u << 20;
    c.bypassed_cache = true;
    c.latency_samples = 32;
    c.throughput_passes = 2;
    c.measured_at = 1234567;
    std::string err;
    check(save(s.dir, c, err), ("the record saves: " + err).c_str());
    check(!s.exists(record_path(s.dir, c.scope.key()) + ".tmp"), "the record's temporary file is gone once it is renamed over");
    Calibration back;
    check(load(s.dir, c.scope.key(), back, err), ("the record loads: " + err).c_str());
    check(back.scope == c.scope && back.rates.disk_latency_s == c.rates.disk_latency_s &&
              back.rates.disk_bytes_per_second == c.rates.disk_bytes_per_second && back.rates.prefill_tokens_per_second == c.rates.prefill_tokens_per_second &&
              back.rates.prefill_measured && back.rates.prefill_source == Rates::Prefill::Given && back.crossover.tokens == c.crossover.tokens &&
              back.max_context == 8192 && back.outcome == Outcome::Calibrated && back.probe_bytes == (256u << 20) && back.bypassed_cache &&
              back.latency_samples == 32 && back.throughput_passes == 2 && back.measured_at == 1234567,
          "the record comes back as it went in");
    // another scope's key does not read this record
    check(!load(s.dir, scope("quark").key(), back, err) && err == "no record", "another scope finds no record");
    // a record whose words were changed under its name
    std::string text = record_text(c);
    std::string tampered = text;
    tampered.replace(tampered.find("format=fp16"), std::string("format=fp16").size(), "format=quark");
    check(!parse_record(tampered, c.scope.key(), back, err), "a record whose words hash to another key is refused");
    check(!parse_record("BASALTCAL 2\n", c.scope.key(), back, err), "another version's record is refused");
    check(!parse_record("", c.scope.key(), back, err), "an empty record is refused");
    std::string broken = text;
    const size_t at = broken.find("disk_bytes_per_second=") + std::string("disk_bytes_per_second=").size();
    broken.replace(at, 1, "x");
    check(!parse_record(broken, c.scope.key(), back, err), "a rate that is not a number is refused");
    std::string negative = text;
    const size_t lat = negative.find("disk_latency_s=") + std::string("disk_latency_s=").size();
    negative.replace(lat, 1, "-");
    check(!parse_record(negative, c.scope.key(), back, err), "a negative figure is refused");
    std::string fallback_text = text;
    fallback_text.replace(fallback_text.find("fallback=0"), std::string("fallback=0").size(), "fallback=1");
    check(!parse_record(fallback_text, c.scope.key(), back, err), "a fallback kept as a record is not a measurement");
    // the line the start prints
    const std::string line = line_text(c);
    check(line.rfind("CALIB outcome=calibrated reason=none disk_measured=1 prefill_measured=1", 0) == 0 &&
              line.find("prefill_source=given") != std::string::npos && line.find("crossover=") != std::string::npos &&
              line.find("key=") != std::string::npos && line.find('\n') == std::string::npos,
          "the CALIB line carries the outcome, the provenance and the crossover on one line");
}

void calibrate_with_a_double() {
    Scratch s;
    script = Script{};
    const Scope sc = scope();
    // the first start: the disk measured, nothing known of the prefill yet
    Calibration c = calibrate(s.dir, request(sc));
    check(script.calls == 1 && c.outcome == Outcome::DiskOnly && c.rates.disk_measured && !c.rates.prefill_measured &&
              c.crossover.insufficient && !c.crossover.found && c.reason == Reason::None,
          "a first start measures the disk and says the crossover is insufficient until a prefill figure comes");
    check(c.rates.disk_bytes_per_second == 3e9 && c.rates.disk_latency_s == 0.001 && c.bypassed_cache && c.measured_at > 0,
          "the measured figures are the probe's");
    check(line_text(c).find("outcome=disk_only") != std::string::npos && line_text(c).find("crossover=insufficient") != std::string::npos,
          "the first start's line says disk_only and insufficient");
    // the second start: the same scope finds the record and does not measure again
    c = calibrate(s.dir, request(sc));
    check(script.calls == 1 && c.outcome == Outcome::Reused && c.rates.disk_measured && c.detail.empty(),
          "a restart reuses the record of its scope without probing");
    // the third: with a prefill figure handed in, the record completes and keeps the figure
    c = calibrate(s.dir, request(sc, 16, 2e4));
    check(script.calls == 1 && c.outcome == Outcome::Reused && c.rates.prefill_measured && c.rates.prefill_source == Rates::Prefill::Given &&
              c.crossover.found && c.crossover.tokens == 84,
          "a handed-in prefill figure completes a reused record");
    Calibration back;
    std::string err;
    check(load(s.dir, sc.key(), back, err) && back.rates.prefill_measured && back.outcome == Outcome::Calibrated,
          "the completed record is written back as calibrated");
    c = calibrate(s.dir, request(sc));
    check(c.outcome == Outcome::Reused && c.rates.prefill_measured && c.crossover.found, "the next start reuses the completed record");
    // a read that arrived later: the record over again with it
    Calibration d = with_prefill(calibrate(s.dir, request(sc)), request(sc), 19000, Rates::Prefill::Read);
    check(d.rates.prefill_tokens_per_second == 19000 && d.rates.prefill_source == Rates::Prefill::Read && d.crossover.found,
          "a later read figure replaces the record's and names its source");
    // a restore measured: its overhead beyond the file read moves the crossover out
    const Calibration e = with_restore_overhead(d, request(sc), 0.004);
    check(e.rates.restore_overhead_measured && e.rates.restore_overhead_s == 0.004 && e.crossover.tokens > d.crossover.tokens,
          "a measured restore overhead is priced into the crossover");
    check(with_restore_overhead(d, request(sc), -1).rates.restore_overhead_s == d.rates.restore_overhead_s, "a negative overhead is ignored");
    // another scope (another format) measures again: its figures are not this one's
    const Scope quark = scope("quark");
    script.bytes_per_second = 2e9;
    const Calibration q = calibrate(s.dir, request(quark));
    check(script.calls == 2 && q.outcome == Outcome::DiskOnly && q.rates.disk_bytes_per_second == 2e9 && q.scope.key() != sc.key(),
          "a scope of another format has its own record and measures for itself");
    // a scope of another cache directory is another scope
    Scope elsewhere = sc;
    elsewhere.device = "E:/cache/conversations";
    check(elsewhere.key() != sc.key(), "the cache directory's path is part of the scope");
    // a probe that cannot read the device: a fallback that names itself, and no record to pass for a measurement
    script = Script{};
    script.result = ProbeResult::NotDeviceRead;
    const Scope tmpfs = scope("i8");
    const Calibration f = calibrate(s.dir, request(tmpfs));
    check(f.outcome == Outcome::Fallback && f.reason == Reason::NotDeviceRead && f.rates.fallback && !f.rates.disk_measured &&
              f.rates.disk_bytes_per_second == 1.5e9 && !f.detail.empty(),
          "a probe that cannot bypass the file cache falls back and says why");
    const SpillFigures none = spill_figures(f.rates);
    check(none.disk_bytes_per_second == 0 && none.prefill_tokens_per_second == 0 && none.restore_overhead_s == 0,
          "a fallback hands the consumer no figure at all");
    check(!load(s.dir, tmpfs.key(), back, err), "a fallback leaves no record behind");
    check(line_text(f).find("outcome=fallback reason=not_device_read") != std::string::npos &&
              line_text(f).find("disk_measured=0") != std::string::npos && line_text(f).find("fallback=1") != std::string::npos &&
              line_text(f).find("crossover=insufficient") != std::string::npos,
          "the fallback's line says fallback, the reason, and that nothing was measured");
    // every refusal has its reason
    for (const auto& [result, reason] : std::vector<std::pair<ProbeResult, Reason>>{{ProbeResult::NoRoom, Reason::NoRoom},
                                                                                  {ProbeResult::TimedOut, Reason::TimedOut},
                                                                                  {ProbeResult::Failed, Reason::ProbeFailed}}) {
        script.result = result;
        const Calibration r = calibrate(s.dir, request(scope("x")));
        check(r.outcome == Outcome::Fallback && r.reason == reason && r.rates.fallback, "each probe refusal is its own fallback reason");
    }
    // a second start while the first holds the scope's lock: it probes nothing and has no record to reuse
    script = Script{};
    pf::FileLock held;
    check(pf::lock_file(lock_path(s.dir, scope("locked").key()), held), "the test takes the scope's lock");
    const Calibration locked = calibrate(s.dir, request(scope("locked")));
    check(locked.outcome == Outcome::Fallback && locked.reason == Reason::Locked && script.calls == 0 && locked.rates.fallback,
          "a start that finds the scope's lock held by another does not probe and says locked");
    pf::unlock_file(held);
    // locked out of a scope that has a record, a start reuses the record without the lock
    check(pf::lock_file(lock_path(s.dir, sc.key()), held), "the test takes a calibrated scope's lock");
    const Calibration reused = calibrate(s.dir, request(sc));
    check(reused.outcome == Outcome::Reused && reused.rates.disk_measured, "locked out of a scope with a record, a start reuses it");
    pf::unlock_file(held);
}

void real_probe() {
    Scratch s;
    ProbeBounds b;
    b.max_bytes = 8u << 20;
    b.min_bytes = 4u << 20;
    b.min_free_bytes = 64u << 20;
    b.piece_bytes = 1u << 20;
    b.small_bytes = 64u << 10;
    b.small_reads = 8;
    b.readers = 4;
    b.passes = 2;
    b.max_ms = 20000;
    DiskProbe out;
    std::string err;
    const ProbeResult r = probe_disk(s.dir, 0x1234, b, out, err);
    check(r == ProbeResult::Measured || r == ProbeResult::NotDeviceRead || r == ProbeResult::NoRoom,
          ("the real probe measures the temp folder's volume, or says why it cannot: " + err).c_str());
    if (r == ProbeResult::Measured) {
        // this is the machine's own disk: the figures are checked for sanity, not for a value
        check(out.bypassed_cache && out.latency_samples == 8 && out.passes_done == 2 && out.probe_bytes == (8u << 20) &&
                  out.bytes_per_second > 1e7 && out.bytes_per_second < 1e11 && out.latency_s > 0 && out.latency_s < 0.5 &&
                  out.bytes_per_second <= out.best_bytes_per_second,
              "a measured probe read past the cache with every sample, at a rate a disk can do");
        std::printf("   probe: %.1f GB/s (best %.1f), small read %.3f ms over %u MiB\n", out.bytes_per_second / 1e9,
                    out.best_bytes_per_second / 1e9, out.latency_s * 1e3, (unsigned) (out.probe_bytes >> 20));
    } else {
        check(!err.empty() && !out.bypassed_cache, "a probe that cannot read the device says why and claims no bypass");
        std::printf("   probe: not on this volume (%s)\n", err.c_str());
    }
    // whatever came of it, the probe file is gone: nothing of it stays in the cache directory
    std::vector<pf::DirFile> files;
    check(pf::list_files(record_dir(s.dir), files), "the calibration folder lists");
    for (const auto& f : files) check(f.name.rfind("probe-", 0) != 0, "no probe file is left behind");
    // the room check refuses before it writes (a volume's free bytes the OS does not name skip this: 0 means unknown)
    ProbeBounds huge = b;
    huge.max_bytes = 1ull << 50;
    huge.min_bytes = 1ull << 50;
    DiskProbe refused;
    if (pf::disk_free_bytes(s.dir) > 0)
        check(probe_disk(s.dir, 7, huge, refused, err) == ProbeResult::NoRoom && refused.probe_bytes == 0,
              "a probe larger than the volume's spare room is refused before a byte is written");
}

}  // namespace calibration_test

int run_calibration_test() {
    calibration_test::cost_model();
    calibration_test::record_roundtrip();
    calibration_test::calibrate_with_a_double();
    calibration_test::real_probe();
    return 0;
}
