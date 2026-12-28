// src/program/cli/calibrate.cpp - `basalt calibrate`: the conversation cache's disk tier calibrated on its own, on a
// cache directory, for a machine's acceptance (core/calibration.hpp). Before anything touches CUDA, like doctor.
#include "calibrate.hpp"

#include "basalt/core/calibration.hpp"
#include "basalt/log.hpp"
#include "basalt/log_text.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace {

namespace cal = basalt::core::calibration;

constexpr const char* kTag = "basalt calibrate";

void usage() {
    basalt::log::raw_text("basalt calibrate --dir DIR [--probe-mib N] [--prefill-tok-s X --bytes-per-token B [--fixed-bytes F]] [--max-context N]\n"
                  "    prices the conversation cache's disk tier on DIR as a start does, with no model and no GPU: the\n"
                  "    directory's read speed read past the OS file cache, and with a prefill figure and an image's bytes\n"
                  "    a token, the length from which an image is worth the disk. One CALIB line on standard output;\n"
                  "    the exit code is 0 when the disk was measured, 3 for a fallback (the line says why), 2 for a\n"
                  "    usage error. The record stays under DIR/calibration and a second run reuses it.\n");
}

// A non-negative finite number.
bool number(const char* text, double& out) {
    char* end = nullptr;
    const double v = std::strtod(text, &end);
    if (end == text || *end != 0 || !std::isfinite(v) || v < 0) return false;
    out = v;
    return true;
}

}  // namespace

int calibrate_subcommand(int argc, char** argv) {
    std::string dir;
    cal::Request req;
    double bytes_per_token = 0, fixed_bytes = 0, max_context = 131072;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                basalt::log::error(kTag, "%s needs a value", a.c_str());
                return nullptr;
            }
            return argv[++i];
        };
        double v = 0;
        if (a == "--dir") {
            if (const char* p = value()) dir = p;
            else return 2;
        } else if (a == "--probe-mib" || a == "--prefill-tok-s" || a == "--bytes-per-token" || a == "--fixed-bytes" || a == "--max-context") {
            const char* p = value();
            if (!p) return 2;
            if (!number(p, v) || v <= 0) {
                basalt::log::error(kTag, "%s needs a positive number, not '%s'", a.c_str(), p);
                return 2;
            }
            if (a == "--probe-mib") req.bounds.max_bytes = (uint64_t) (v * 1048576.0);
            else if (a == "--prefill-tok-s") req.prefill_tokens_per_second = v;
            else if (a == "--bytes-per-token") bytes_per_token = v;
            else if (a == "--fixed-bytes") fixed_bytes = v;
            else max_context = v;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            basalt::log::error(kTag, "unknown argument %s", a.c_str());
            usage();
            return 2;
        }
    }
    if (dir.empty()) {
        basalt::log::error(kTag, "--dir DIR names the conversation cache directory to price");
        usage();
        return 2;
    }
    std::string absolute;
    if (basalt::platform::absolute_path(dir, absolute)) dir = absolute;   // the scope names the directory as the OS does
    req.scope.model = "acceptance entry";
    req.scope.format = "probe";
    std::string volume;
    req.scope.device = dir + ((basalt::platform::volume_identity(dir, volume) && !volume.empty()) ? " volume=" + volume : " volume=unknown");
    req.scope.config = "probe entry";
    req.max_context = (int64_t) max_context;
    req.step = 1;   // a linear image has no step to sample around
    req.lock_wait_ms = 0;
    if (bytes_per_token > 0 || fixed_bytes > 0)
        req.image_bytes = [bytes_per_token, fixed_bytes](int64_t tokens) { return fixed_bytes + bytes_per_token * (double) tokens; };
    const cal::Calibration c = cal::calibrate(dir, req);
    std::printf("%s\n", cal::line_text(c).c_str());
    std::fflush(stdout);
    if (!c.pass_us.empty()) {
        // the reads as they were measured: every timed pass's bytes and time, the spread of the pieces and of the small reads
        std::string passes;
        for (const auto& [bytes, us] : c.pass_us) passes += (passes.empty() ? "" : " / ") + std::to_string(bytes) + " B in " + std::to_string(us) + " us";
        std::vector<uint32_t> pieces = c.piece_us, small = c.latency_us;
        std::sort(pieces.begin(), pieces.end());
        std::sort(small.begin(), small.end());
        char raw[512];
        std::snprintf(raw, sizeof raw, "measured at %lld: %s; pieces %u/%u/%u us (min/median/max); small reads %u/%u/%u us over %d; "
                                       "the same bytes hot through the OS cache %.2f GB/s",
                      (long long) c.measured_at, passes.c_str(), pieces.front(), pieces[pieces.size() / 2], pieces.back(), small.front(),
                      small[small.size() / 2], small.back(), c.latency_samples, c.page_cache_bytes_per_second / 1e9);
        basalt::log::info(kTag, "%s", raw);
    }
    if (!c.detail.empty()) basalt::log::info(kTag, "%s", c.detail.c_str());
    return c.rates.disk_measured ? 0 : 3;
}

}  // namespace basalt::program::cli
