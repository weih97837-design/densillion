// tests/core/calibration_test.cpp - the disk tier's calibration on the host: the cost model, the record, and the
// calibration over a probe that answers with scripted figures (a test double; the real probe runs on a scratch folder
// at the end). What the doubles prove is the arithmetic, the order of a probe's calls and its undo; a model's real
// figures come from the engine.
#include "basalt/core/calibration.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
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

// ---- the disk probe's double ----
struct Script {
    ProbeResult result = ProbeResult::Measured;
    double latency_s = 0.001, bytes_per_second = 3e9, page_cache_bytes_per_second = 4e9;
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
    out.page_cache_bytes_per_second = script.page_cache_bytes_per_second;
    out.probe_bytes = 1u << 20;
    out.bypassed_cache = true;
    out.latency_samples = 4;
    out.passes_done = 2;
    return ProbeResult::Measured;
}

// ---- the prefill probe's double: a session's entries, in the order the probe drives them ----
struct FakeSession {
    std::vector<std::string> calls;
    int64_t room_asked = 0;
    std::vector<int32_t> ids;
    int64_t pos = -1, total = -1;
    PrefillTarget::Status room_status = PrefillTarget::Status::Ok, read_status = PrefillTarget::Status::Ok;
    bool throws = false;
    PrefillTarget target() {
        PrefillTarget t;
        t.room = [this](int64_t positions) {
            calls.push_back("room");
            room_asked = positions;
            return room_status;
        };
        t.prefill = [this](const int32_t* tokens, int n, int64_t at, int64_t whole) {
            calls.push_back("prefill");
            ids.assign(tokens, tokens + n);
            pos = at;
            total = whole;
            if (throws) throw std::runtime_error("a model's prefill threw");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));   // the read takes the double's time
            return read_status;
        };
        t.end_prompt = [this] { calls.push_back("end_prompt"); };
        t.release = [this] { calls.push_back("release"); };
        t.clear_history = [this] { calls.push_back("clear_history"); };
        return t;
    }
};

// A scratch folder under the temp directory, one a run.
struct Scratch {
    std::string dir;
    Scratch() {
        static int n = 0;
        dir = pf::temp_dir() + "/basalt-calibration-test-" + std::to_string(pf::file_time_now()) + "-" + std::to_string(pf::now_us()) +
              "-" + std::to_string(++n);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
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
    s.device = "D:/cache/conversations volume=0123456789abcdef";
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
    check(!blind_cross.found && blind_cross.insufficient, "the fallback's rates price no crossover: insufficient, never a number");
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
    // a measured restore overhead counts in the read back; an unmeasured one does not
    Rates restore = r;
    restore.restore_overhead_s = 0.004;
    check(std::fabs(read_back_s(restore, 3e9) - 1.001) < 1e-9, "an overhead nobody measured is not priced");
    restore.restore_overhead_measured = true;
    check(std::fabs(read_back_s(restore, 3e9) - 1.005) < 1e-9, "a measured one is");

    // what the consumer gets: zeros for what nobody measured, the fixed read in the one overhead field
    const SpillFigures f = spill_figures(r);
    check(f.disk_bytes_per_second == 3e9 && f.prefill_tokens_per_second == 2e4 && std::fabs(f.restore_overhead_s - 0.001) < 1e-12,
          "the spill figures carry the measured rates and the disk's fixed read as the overhead");
    const SpillFigures blind_f = spill_figures(blind);
    check(blind_f.disk_bytes_per_second == 0 && blind_f.prefill_tokens_per_second == 0 && blind_f.restore_overhead_s == 0,
          "the fallback's figures hand the consumer zeros, so its own fallback applies: nothing passes for a measurement");
    restore = r;
    restore.restore_overhead_s = 0.005;
    restore.restore_overhead_measured = true;
    check(std::fabs(spill_figures(restore).restore_overhead_s - 0.006) < 1e-12, "a measured restore overhead adds to the disk's fixed read");
    Rates half = r;
    half.prefill_measured = false;
    check(spill_figures(half).prefill_tokens_per_second == 0, "a prefill figure that is not measured is not handed over");
}

void prefill_probe() {
    using Outcome = PrefillProbe::Outcome;
    using Status = PrefillTarget::Status;
    const std::vector<std::string> undo{"prefill", "end_prompt", "release", "clear_history"};
    {
        FakeSession s;
        const PrefillProbe p = probe_prefill(s.target(), 2048, 50000, 8192, 7);
        check(p.outcome == Outcome::Measured && p.tokens == 2048 && p.ms > 0 && p.tokens_per_second > 0, "a probe over a session that reads measures");
        check(s.calls == std::vector<std::string>{"room", "prefill", "end_prompt", "release", "clear_history"},
              "the probe asks for room, reads, then undoes: end_prompt, release, clear_history, in that order");
        check(s.room_asked == 2048 && s.pos == 0 && s.total == 2048 && (int64_t) s.ids.size() == 2048,
              "the read is the probe's tokens at position 0, the whole of them, and the room is for the same tokens");
        bool in_range = true;
        for (int32_t id : s.ids) in_range = in_range && id >= 0 && id < 50000;
        check(in_range, "every synthetic id is below the vocabulary");
        FakeSession again, other;
        probe_prefill(again.target(), 2048, 50000, 8192, 7);
        probe_prefill(other.target(), 2048, 50000, 8192, 8);
        check(again.ids == s.ids && other.ids != s.ids, "one seed reads one probe: a scope's probe is the same read at every start");
    }
    {   // bounded by the context, and off
        FakeSession s;
        const PrefillProbe p = probe_prefill(s.target(), 2048, 50000, 1000, 1);
        check(p.outcome == Outcome::Measured && p.tokens == 1000 && s.room_asked == 1000, "a probe never reads past the context");
        FakeSession off, no_context, no_vocab;
        check(probe_prefill(off.target(), 0, 50000, 8192, 1).outcome == Outcome::Disabled && off.calls.empty(), "a probe of no tokens calls nothing");
        check(probe_prefill(no_context.target(), 2048, 50000, 0, 1).outcome == Outcome::Disabled && no_context.calls.empty(), "nor one a context holds none of");
        check(probe_prefill(no_vocab.target(), 2048, 0, 8192, 1).outcome == Outcome::Disabled && no_vocab.calls.empty(), "nor one without a vocabulary");
        PrefillTarget partial;
        partial.room = [](int64_t) { return Status::Ok; };
        check(probe_prefill(partial, 2048, 50000, 8192, 1).outcome == Outcome::Disabled, "a target without every entry is not driven");
    }
    {   // the room: refused or failed, nothing was taken and nothing is undone
        FakeSession refused, failed;
        refused.room_status = Status::Refused;
        failed.room_status = Status::Failed;
        check(probe_prefill(refused.target(), 2048, 50000, 8192, 1).outcome == Outcome::NoRoom && refused.calls == std::vector<std::string>{"room"},
              "a refused room is no room: nothing else is called");
        check(probe_prefill(failed.target(), 2048, 50000, 8192, 1).outcome == Outcome::Failed && failed.calls == std::vector<std::string>{"room"},
              "a failed one is a failure, and nothing else is called");
    }
    {   // the read refused or failed: the undo runs all the same
        FakeSession refused, failed;
        refused.read_status = Status::Refused;
        failed.read_status = Status::Failed;
        std::vector<std::string> all{"room"};
        all.insert(all.end(), undo.begin(), undo.end());
        check(probe_prefill(refused.target(), 2048, 50000, 8192, 1).outcome == Outcome::Refused && refused.calls == all,
              "a refused read is undone like a measured one");
        check(probe_prefill(failed.target(), 2048, 50000, 8192, 1).outcome == Outcome::Failed && failed.calls == all,
              "a failed read is undone like a measured one");
    }
    {   // the read threw: the undo runs first, then the throw goes on to the engine
        FakeSession s;
        s.throws = true;
        bool threw = false;
        std::vector<std::string> all{"room"};
        all.insert(all.end(), undo.begin(), undo.end());
        try {
            probe_prefill(s.target(), 2048, 50000, 8192, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw && s.calls == all, "a read that threw is undone before its throw goes on");
    }
}

void record_roundtrip() {
    Scratch s;
    Calibration c;
    c.scope = scope();
    c.rates = measured_rates(0.0007, 2.5e9, 18000);
    c.rates.prefill_source = Rates::Prefill::Probe;
    c.crossover = crossover(c.rates, linear_image, 8192, 16);
    c.max_context = 8192;
    c.outcome = Outcome::Calibrated;
    c.probe_bytes = 256u << 20;
    c.bypassed_cache = true;
    c.latency_samples = 32;
    c.throughput_passes = 2;
    c.measured_at = 1234567;
    c.prefill_probe_tokens = 2048;
    c.prefill_probe_ms = 110.5;
    c.page_cache_bytes_per_second = 5e9;
    c.observed_read_bytes_per_second = 2.2e9;
    c.observed_reads = 3;
    std::string err;
    check(save(s.dir, c, err), ("the record saves: " + err).c_str());
    check(!s.exists(record_path(s.dir, c.scope.key()) + ".tmp"), "the record's temporary file is gone once it is renamed over");
    Calibration back;
    check(load(s.dir, c.scope.key(), back, err), ("the record loads: " + err).c_str());
    check(back.scope == c.scope && back.rates.disk_latency_s == c.rates.disk_latency_s &&
              back.rates.disk_bytes_per_second == c.rates.disk_bytes_per_second && back.rates.prefill_tokens_per_second == c.rates.prefill_tokens_per_second &&
              back.rates.prefill_measured && back.rates.prefill_source == Rates::Prefill::Probe && back.crossover.tokens == c.crossover.tokens &&
              back.max_context == 8192 && back.outcome == Outcome::Calibrated && back.probe_bytes == (256u << 20) && back.bypassed_cache &&
              back.latency_samples == 32 && back.throughput_passes == 2 && back.measured_at == 1234567 && back.prefill_probe_tokens == 2048 &&
              back.prefill_probe_ms == 110.5 && back.page_cache_bytes_per_second == 5e9 && back.observed_read_bytes_per_second == 2.2e9 &&
              back.observed_reads == 3,
          "the record comes back as it went in");
    // another scope's key does not read this record
    check(!load(s.dir, scope("quark").key(), back, err) && err == "no record", "another scope finds no record");
    // a record whose words were changed under its name
    const std::string text = record_text(c);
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
              line.find("prefill_source=probe") != std::string::npos && line.find("crossover=") != std::string::npos &&
              line.find("page_cache_gbps=5.000") != std::string::npos && line.find("observed_read_gbps=2.200 observed_reads=3") != std::string::npos &&
              line.find("key=") != std::string::npos && line.find('\n') == std::string::npos,
          "the CALIB line carries the outcome, the provenance, the crossover, the contrast and the observed reads on one line");
}

void calibrate_with_a_double() {
    Scratch s;
    script = Script{};
    const Scope sc = scope();
    // the first start: the disk measured, nothing known of the prefill yet
    Calibration c = calibrate(s.dir, request(sc));
    check(script.calls == 1 && c.outcome == Outcome::DiskOnly && c.rates.disk_measured && !c.rates.prefill_measured &&
              c.crossover.insufficient && !c.crossover.found && c.reason == Reason::None,
          "a first start measures the disk and says the crossover is insufficient until the model's figure comes");
    check(c.rates.disk_bytes_per_second == 3e9 && c.rates.disk_latency_s == 0.001 && c.bypassed_cache && c.measured_at > 0 &&
              c.page_cache_bytes_per_second == 4e9,
          "the measured figures are the probe's, the page cache's contrast apart");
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
    // the start's probe completes it the same way, named as the probe's
    Calibration d = with_prefill(calibrate(s.dir, request(sc)), request(sc), 19000, Rates::Prefill::Probe);
    d.prefill_probe_tokens = 2048;
    d.prefill_probe_ms = 107.9;
    check(d.rates.prefill_tokens_per_second == 19000 && d.rates.prefill_source == Rates::Prefill::Probe && d.crossover.found,
          "the start's probe names itself as the source of the figure");
    // a restore measured: its overhead beyond the file read moves the crossover out
    const Calibration e = with_restore_overhead(d, request(sc), 0.004);
    check(e.rates.restore_overhead_measured && e.rates.restore_overhead_s == 0.004 && e.crossover.tokens > d.crossover.tokens,
          "a measured restore overhead is priced into the crossover");
    check(with_restore_overhead(d, request(sc), -1).rates.restore_overhead_s == d.rates.restore_overhead_s, "a negative overhead is ignored");
    // a real restore's file read: observed, averaged, priced by nothing
    Calibration o = with_observed_read(d, 1u << 30, 500);
    check(o.observed_reads == 1 && std::fabs(o.observed_read_bytes_per_second - (1u << 30) / 0.5) < 1e-6 && o.crossover.tokens == d.crossover.tokens,
          "an observed read is reported and moves nothing");
    o = with_observed_read(o, 1u << 30, 1000);
    check(o.observed_reads == 2 && std::fabs(o.observed_read_bytes_per_second - 0.5 * ((1u << 30) / 0.5 + (1u << 30) / 1.0)) < 1e-3,
          "the observed reads average");
    check(with_observed_read(o, 0, 10).observed_reads == 2 && with_observed_read(o, 1, 0).observed_reads == 2, "a read of nothing, or of no time, is no observation");
    // another scope (another format) measures again: its figures are not this one's
    const Scope quark = scope("quark");
    script.bytes_per_second = 2e9;
    const Calibration q = calibrate(s.dir, request(quark));
    check(script.calls == 2 && q.outcome == Outcome::DiskOnly && q.rates.disk_bytes_per_second == 2e9 && q.scope.key() != sc.key(),
          "a scope of another format has its own record and measures for itself");
    // a scope of another cache directory, or another volume behind the same path, is another scope
    Scope elsewhere = sc;
    elsewhere.device = "E:/cache/conversations volume=0123456789abcdef";
    Scope other_volume = sc;
    other_volume.device = "D:/cache/conversations volume=fedcba9876543210";
    Scope no_volume = sc;
    no_volume.device = "D:/cache/conversations volume=unknown";
    check(elsewhere.key() != sc.key() && other_volume.key() != sc.key() && no_volume.key() != sc.key(),
          "the directory's path and its volume's name are both part of the scope");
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
    // no directory named: nothing is probed and nothing is made, not even a folder at the root of a drive
    script = Script{};
    const bool root_folder_before = std::filesystem::exists(std::filesystem::path("/calibration"));
    const Calibration nowhere = calibrate("", request(scope("nowhere")));
    check(script.calls == 0 && nowhere.outcome == Outcome::Fallback && nowhere.reason == Reason::ProbeFailed &&
              nowhere.detail.find("no cache directory") != std::string::npos && !nowhere.rates.disk_measured,
          "without a cache directory the calibration falls back and no disk is measured");
    check(std::filesystem::exists(std::filesystem::path("/calibration")) == root_folder_before, "and nothing was made for it anywhere");
}

void record_age() {
    Scratch s;
    script = Script{};
    const Scope sc = scope();
    Calibration c = calibrate(s.dir, request(sc));
    check(c.outcome == Outcome::DiskOnly && script.calls == 1, "a first start measures");
    // within its age the record stands
    Request r = request(sc);
    r.max_record_age_s = 3600;
    c = calibrate(s.dir, r);
    check(c.outcome == Outcome::Reused && script.calls == 1 && c.detail.empty(), "a record within its age is reused");
    // a completed record with observed reads, aged: the disk is measured again, the model's figures and the observations carry over
    c = with_prefill(c, r, 2e4, Rates::Prefill::Given);
    c.outcome = Outcome::Calibrated;
    c = with_observed_read(c, 1u << 30, 500);
    c.measured_at -= 7200;
    std::string err;
    check(save(s.dir, c, err), ("the aged record saves: " + err).c_str());
    script.bytes_per_second = 2e9;
    c = calibrate(s.dir, r);
    check(script.calls == 2 && c.outcome == Outcome::Calibrated && c.rates.disk_measured && c.rates.disk_bytes_per_second == 2e9 && c.measured_at > 0,
          "a record past its age has its disk measured again");
    check(c.rates.prefill_measured && c.rates.prefill_tokens_per_second == 2e4 && c.rates.prefill_source == Rates::Prefill::Given &&
              c.observed_reads == 1 && c.observed_read_bytes_per_second == (1u << 30) / 0.5,
          "the model's figure and the observed reads carry over to the new record");
    check(c.detail.find("past its age") != std::string::npos, "the line's detail says the record was aged");
    Calibration back;
    check(load(s.dir, sc.key(), back, err) && back.rates.disk_bytes_per_second == 2e9 && back.rates.prefill_measured, "the new record is the one kept");
    // a record that never ages, when asked so
    Request forever = request(sc);
    forever.max_record_age_s = 0;
    back.measured_at = 1;
    check(save(s.dir, back, err), "a record from long ago saves");
    c = calibrate(s.dir, forever);
    check(c.outcome == Outcome::Reused && script.calls == 2, "with no age asked, a record never ages");
    c = calibrate(s.dir, r);
    check(script.calls == 3 && c.outcome == Outcome::Calibrated, "with an age asked, the same record is measured again");
}

void volume_and_directories() {
    // the platform names the volume behind a directory, and the one volume has the one name
    Scratch s;
    std::string id, same;
    check(pf::volume_identity(s.dir, id) && !id.empty(), "the platform names the volume behind a directory");
    check(pf::volume_identity(pf::temp_dir(), same) && same == id, "a directory and its subfolder sit on the one volume");
    // the directory the caller names is the one the probe touches: a name with spaces in it, read and left as it was
    const std::string spaced = s.dir + "/a cache dir with spaces";
    ProbeBounds b;
    b.max_bytes = 8u << 20;
    b.min_bytes = 4u << 20;
    b.min_free_bytes = 64u << 20;
    b.piece_bytes = 1u << 20;
    b.small_bytes = 64u << 10;
    b.small_reads = 8;
    b.readers = 4;
    b.max_ms = 20000;
    DiskProbe out;
    std::string err;
    const ProbeResult r = probe_disk(spaced, 0x1234, b, out, err);
    check(r == ProbeResult::Measured || r == ProbeResult::NotDeviceRead || r == ProbeResult::NoRoom,
          ("the real probe measures the named directory, or says why it cannot: " + err).c_str());
    std::vector<pf::DirFile> files;
    check(pf::list_files(record_dir(spaced), files), "the named directory's calibration folder lists, whatever came of the probe");
    for (const auto& f : files) check(f.name.rfind("probe-", 0) != 0, "no probe file is left behind in the named directory");
    // another directory is another scope: its own record, its own measurement
    const std::string other = s.dir + "/another";
    script = Script{};
    const Scope a = scope();
    Scope c = scope();
    c.device = "E:/another cache volume=0123456789abcdef";
    Calibration first = calibrate(spaced, request(a));
    check(script.calls == 1 && first.outcome == Outcome::DiskOnly, "a calibration over the first directory measures");
    Calibration second = calibrate(other, request(c));
    check(script.calls == 2 && second.outcome == Outcome::DiskOnly, "a calibration over another directory measures for itself: nothing is reused across directories");
    first = calibrate(spaced, request(a));
    check(script.calls == 2 && first.outcome == Outcome::Reused, "and the first directory's record is still the first directory's");
    // a directory of no name is not probed, and nothing is made for it
    DiskProbe nowhere;
    check(probe_disk("", 1, b, nowhere, err) == ProbeResult::Failed && nowhere.probe_bytes == 0 && err.find("no cache directory") != std::string::npos,
          "a probe of no directory writes nothing");
}

void real_probe() {
    Scratch s;
    ProbeBounds b;
    b.max_bytes = 32u << 20;
    b.min_bytes = 4u << 20;
    b.min_free_bytes = 64u << 20;
    b.piece_bytes = 2u << 20;
    b.small_bytes = 64u << 10;
    b.small_reads = 16;
    b.readers = 4;
    b.max_ms = 20000;
    DiskProbe out;
    std::string err;
    const ProbeResult r = probe_disk(s.dir, 0x1234, b, out, err);
    check(r == ProbeResult::Measured || r == ProbeResult::NotDeviceRead || r == ProbeResult::NoRoom,
          ("the real probe measures the temp folder's volume, or says why it cannot: " + err).c_str());
    if (r == ProbeResult::Measured) {
        // this is the machine's own disk: the figures are checked for sanity, not for a value
        const uint64_t pieces = out.probe_bytes / (2u << 20);
        check(out.bypassed_cache && out.latency_samples == 16 && out.passes_done == 2 && out.pass_us.size() == 2 &&
                  out.piece_us.size() == pieces * 2 && out.latency_us.size() == 16 && out.bytes_per_second > 1e7 && out.bytes_per_second < 1e11 &&
                  out.latency_s > 0 && out.latency_s < 0.5 && out.bytes_per_second <= out.best_bytes_per_second,
              "a measured probe read past the cache with every piece and small read kept, at a rate a disk can do");
        check(out.page_cache_bytes_per_second > 0, "the same bytes were read hot through the OS cache: the contrast, kept apart from the disk's rate");
        // the raw reads, as they were measured
        std::vector<uint32_t> piece = out.piece_us, small = out.latency_us;
        std::sort(piece.begin(), piece.end());
        std::sort(small.begin(), small.end());
        std::printf("   probe at %lld: %llu B in %llu us, %llu B in %llu us (%.2f GB/s, best %.2f); pieces %u/%u/%u us; small reads %u/%u/%u us; "
                    "hot through the OS cache %.2f GB/s\n",
                    (long long) pf::file_time_now(), (unsigned long long) out.pass_us[0].first, (unsigned long long) out.pass_us[0].second,
                    (unsigned long long) out.pass_us[1].first, (unsigned long long) out.pass_us[1].second, out.bytes_per_second / 1e9,
                    out.best_bytes_per_second / 1e9, piece.front(), piece[piece.size() / 2], piece.back(), small.front(), small[small.size() / 2],
                    small.back(), out.page_cache_bytes_per_second / 1e9);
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
    calibration_test::prefill_probe();
    calibration_test::record_roundtrip();
    calibration_test::calibrate_with_a_double();
    calibration_test::record_age();
    calibration_test::volume_and_directories();
    calibration_test::real_probe();
    return 0;
}
