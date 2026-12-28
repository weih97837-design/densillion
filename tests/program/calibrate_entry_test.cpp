// tests/program/calibrate_entry_test.cpp - `basalt calibrate` on the host: its exit codes, the record it keeps and the
// second run's reuse, on a scratch folder. Run with arguments, it is the subcommand itself (`calibrate_entry_test calibrate
// --dir DIR ...`): the one CALIB line goes to standard output as the engine's would.
#include "calibrate.hpp"
#include "basalt/core/calibration.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

namespace cal = basalt::core::calibration;
namespace pf = basalt::platform;

int checks = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

int self_test() {
    // a usage error names the missing directory and exits 2
    char prog[] = "basalt", sub[] = "calibrate";
    char* usage_argv[] = {prog, sub, nullptr};
    check(basalt::program::cli::calibrate_subcommand(2, usage_argv) == 2, "without --dir the entry is a usage error");
    char probe[] = "--probe-mib", bad[] = "zero";
    char* bad_argv[] = {prog, sub, probe, bad, nullptr};
    check(basalt::program::cli::calibrate_subcommand(4, bad_argv) == 2, "a probe size that is not a number is a usage error");
    // a scratch cache directory: the entry measures the volume behind it or says why, and keeps its record; its name
    // has spaces in it, as a user's directory may
    const std::string dir = pf::temp_dir() + "/basalt calibrate entry " + std::to_string(pf::now_us());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    check(pf::make_dirs(dir), "the scratch cache directory is created");
    char dir_flag[] = "--dir", mib[] = "--probe-mib", eight[] = "8";
    std::string path = dir;
    char* dir_arg = path.data();
    char* run_argv[] = {prog, sub, dir_flag, dir_arg, mib, eight, nullptr};
    const int rc = basalt::program::cli::calibrate_subcommand(6, run_argv);
    check(rc == 0 || rc == 3, "the entry exits 0 for a measurement or 3 for a fallback, nothing else");
    // the record is there for a measurement (a fallback keeps none), and a second run reuses it
    cal::Calibration record;
    std::string err;
    cal::Request shape;
    shape.scope.model = "acceptance entry";
    shape.scope.format = "probe";
    std::string absolute, volume;
    shape.scope.device = (pf::absolute_path(dir, absolute) ? absolute : dir) +
                         ((pf::volume_identity(dir, volume) && !volume.empty()) ? " volume=" + volume : " volume=unknown");
    shape.scope.config = "probe entry";
    const uint64_t key = shape.scope.key();
    if (rc == 0) {
        check(cal::load(dir, key, record, err), ("a measurement keeps its record: " + err).c_str());
        check(record.rates.disk_measured && record.probe_bytes <= (8u << 20) && record.bypassed_cache,
              "the record holds the probe's figures, bounded by the size asked for");
        std::printf("   entry: disk %.2f GB/s, small read %.3f ms over %llu MiB\n", record.rates.disk_bytes_per_second / 1e9,
                    record.rates.disk_latency_s * 1e3, (unsigned long long) (record.probe_bytes >> 20));
        const int again = basalt::program::cli::calibrate_subcommand(6, run_argv);
        cal::Calibration second;
        check(again == 0 && cal::load(dir, key, second, err) && second.measured_at == record.measured_at,
              "a second run measures nothing: the record's timestamp stands");
    } else {
        check(!cal::load(dir, key, record, err), "a fallback keeps no record that could pass for a measurement");
        std::printf("   entry: a fallback on this volume\n");
    }
    // with a prefill figure and an image's bytes a token, the record completes: the crossover is the same arithmetic the
    // core test checks (100 KiB a token at the measured rate)
    char pre[] = "--prefill-tok-s", tps[] = "20000", per[] = "--bytes-per-token", bpt[] = "100000";
    char* complete_argv[] = {prog, sub, dir_flag, dir_arg, pre, tps, per, bpt, nullptr};
    const int rc2 = basalt::program::cli::calibrate_subcommand(8, complete_argv);
    check(rc2 == rc, "a prefill figure changes no exit code");
    if (rc == 0) {
        cal::Calibration complete;
        check(cal::load(dir, key, complete, err) && complete.rates.prefill_measured && complete.rates.prefill_source == cal::Rates::Prefill::Given,
              "the completed record keeps the handed-in figure and names its source");
        check(complete.crossover.found || !complete.crossover.insufficient, "the completed record's crossover is a length or an explicit none, never insufficient");
        std::printf("   entry: with 20000 tok/s and 100 KiB a token, an image is worth the disk from %lld tokens (%s)\n",
                    (long long) complete.crossover.tokens, complete.crossover.found ? "found" : "none up to the context");
    }
    std::filesystem::remove_all(dir, ec);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) return basalt::program::cli::calibrate_subcommand(argc, argv);   // the subcommand, as the engine runs it
    return self_test();
}
