// src/program/serve/disk_tier_calibration.cpp - see disk_tier_calibration.hpp. The start prices the disk tier under the
// scope the store's own identity words name (the model, its cell format, the cache directory and the settings that
// move a speed); a long read and a restore complete the figures while the engine serves.
#include "disk_tier_calibration.hpp"

#include "basalt_git.h"
#include "basalt_version.h"
#include "state.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

namespace basalt::program::serve {

namespace {

namespace cal = basalt::core::calibration;
namespace pf = basalt::platform;

// What the store adds to an image on disk: its files' headers and tables, and the alignment of every section.
constexpr double kStoreOverheadBytes = 512.0 * 1024.0;
// A prompt read of at least this many tokens says something of a long prompt's rate; a shorter one's does not.
constexpr int64_t kLongReadTokens = 256;
// The length step the image's bytes are sampled at up to this context: a seal block's tokens, where the bytes of an
// image step. Past it the steps widen, to at most a few thousand samples.
constexpr int64_t kFineStep = 16, kFineContext = 65536, kCoarseSamples = 4096;

// One engine process serves one model over one cache directory: its calibration is one. The start, a request's end
// and a restore all run on the serving thread.
struct Held {
    cal::Calibration current;   ///< the figures in force (a default until the start calibrated)
    cal::Request request;       ///< the scope's request, kept for the re-pricings a read or a restore makes
    bool on = false;            ///< the disk tier is on and the start priced it
    std::string cache_dir;
};

Held& held() {
    static Held h;
    return h;
}

int64_t sample_step(int64_t max_context) {
    if (max_context <= kFineContext) return kFineStep;
    return ((max_context / kCoarseSamples + kFineStep) / kFineStep) * kFineStep;
}

std::string hex16(uint64_t v) {
    char b[17];
    for (int i = 15; i >= 0; --i, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
    b[16] = 0;
    return b;
}

// The model's words: what the store's identity is made of, and the model file's own hash.
std::string model_words(const CommonOptions& o, const basalt::model::ModelSession& session) {
    std::string text = "arch=" + o.arch + " vision_in_engine=" + (o.vision_in_engine ? "1" : "0");
    if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
    std::string extra;
    if (session.disk_identity_extra(extra) && !extra.empty()) text += " " + extra;
    return text + " file=" + hex16(basalt::core::conversation_store_hash_file(o.model, 1));
}

// The CALIB line on the protocol, and the same facts in the log.
void announce(const cal::Calibration& c) {
    const std::string line = cal::line_text(c);
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
    std::string text = "conversation cache on disk: ";
    switch (c.outcome) {
        case cal::Outcome::Fallback: text += std::string("not calibrated (") + cal::reason_text(c.reason) + ")"; break;
        case cal::Outcome::Reused: text += "reused this scope's record"; break;
        default: text += "calibrated"; break;
    }
    char buf[512];
    if (c.rates.disk_measured) {
        std::snprintf(buf, sizeof buf, "; disk %.2f GB/s, a small read %.2f ms", c.rates.disk_bytes_per_second / 1e9, c.rates.disk_latency_s * 1e3);
        text += buf;
    }
    if (c.rates.prefill_measured) {
        std::snprintf(buf, sizeof buf, "; prefill %.0f tok/s from a %s", c.rates.prefill_tokens_per_second,
                      c.rates.prefill_source == cal::Rates::Prefill::Read ? "read" : "handed-in figure");
        text += buf;
    } else {
        text += "; prefill not measured yet";
    }
    if (c.crossover.found) {
        std::snprintf(buf, sizeof buf, "; an image is worth the disk from %lld tokens (to a context of %lld)", (long long) c.crossover.tokens,
                      (long long) c.max_context);
        text += buf;
    } else if (!c.crossover.insufficient) {
        std::snprintf(buf, sizeof buf, "; no image up to the context of %lld is worth the disk", (long long) c.max_context);
        text += buf;
    }
    if (!c.detail.empty()) text += "; " + c.detail;
    if (c.outcome == cal::Outcome::Fallback) basalt::log::warn("basalt serve", "%s", text.c_str());
    else basalt::log::info("basalt serve", "%s", text.c_str());
}

// The record written back and the line printed when a re-pricing moved the crossover (or measured the restore).
void keep_if_moved(const cal::Calibration& before) {
    Held& h = held();
    if (h.current.crossover.found == before.crossover.found && h.current.crossover.tokens == before.crossover.tokens &&
        h.current.rates.restore_overhead_measured == before.rates.restore_overhead_measured)
        return;
    if (h.current.rates.disk_measured) {
        cal::Calibration record = h.current;
        record.outcome = cal::Outcome::Calibrated;
        std::string err;
        if (!cal::save(h.cache_dir, record, err))
            basalt::log::warn("basalt serve", "conversation cache on disk: the calibration's record was not written: %s", err.c_str());
    }
    announce(h.current);
}

}  // namespace

void calibrate_disk_tier(Runtime& runtime) {
    Held& h = held();
    h.on = false;
    h.current = cal::Calibration{};
    const CommonOptions& o = runtime.o;
    if (o.conversation_cache_disk_mib <= 0 || o.conversation_cache_dir.empty() || !runtime.disk.enabled()) return;   // nothing on disk to price
    if (!pf::absolute_path(o.conversation_cache_dir, h.cache_dir)) h.cache_dir = o.conversation_cache_dir;
    const basalt::model::ModelSession& session = runtime.slot_session(0);
    cal::Request& r = h.request = cal::Request{};
    r.scope.model = model_words(o, session);
    r.scope.format = o.kv.empty() ? "default" : o.kv;
    r.scope.device = h.cache_dir;
    r.scope.config = "spec=" + std::to_string(o.spec) + " batch=" + std::to_string(o.batch) + " cards=" +
                     std::to_string(o.gpus.cards.size()) + " context=" + std::to_string(o.max_context) + " prompt_cache=" +
                     std::to_string(o.prompt_cache) + " engine=" + BASALT_VERSION + " commit=" + BASALT_BENCH_GIT +
                     (BASALT_BENCH_DIRTY ? "-dirty" : "");
    r.max_context = std::max<int64_t>(o.max_context, 1);
    r.step = sample_step(r.max_context);
    // an image of `tokens` tokens: the model's cells, the rings of its live state and one checkpoint, its ids, and the store's own bytes
    const double rings = 2.0 * (double) session.running_bytes();
    r.image_bytes = [&session, rings](int64_t tokens) {
        return (double) session.cells_bytes(tokens) + rings + 4.0 * (double) tokens + kStoreOverheadBytes;
    };
    // the probe never writes more than the tier's own budget
    r.bounds.max_bytes = std::min<uint64_t>(r.bounds.max_bytes, (uint64_t) std::max<int64_t>(o.conversation_cache_disk_mib, 0) << 20);
    h.current = cal::calibrate(h.cache_dir, r);
    h.on = true;
    announce(h.current);
}

void calibration_note_read(int64_t tokens, double ms) {
    Held& h = held();
    if (!h.on || tokens < kLongReadTokens || !(ms > 0)) return;
    const double rate = 1000.0 * (double) tokens / ms;
    if (h.current.rates.prefill_measured && !(rate > h.current.rates.prefill_tokens_per_second)) return;   // the quickest long read stands
    const cal::Calibration before = h.current;
    h.current = cal::with_prefill(h.current, h.request, rate, cal::Rates::Prefill::Read);
    if (h.current.rates.disk_measured) h.current.outcome = cal::Outcome::Calibrated;
    keep_if_moved(before);
}

void calibration_note_restore(double read_ms, double restore_ms) {
    Held& h = held();
    if (!h.on || !(read_ms > 0) || !(restore_ms >= read_ms)) return;
    // the running mean of what the restores paid beyond their file
    const double one = (restore_ms - read_ms) / 1000.0;
    const double mean = h.current.rates.restore_overhead_measured ? 0.5 * (h.current.rates.restore_overhead_s + one) : one;
    const cal::Calibration before = h.current;
    h.current = cal::with_restore_overhead(h.current, h.request, mean);
    keep_if_moved(before);
}

cal::SpillFigures disk_tier_figures() { return cal::spill_figures(held().current.rates); }

}  // namespace basalt::program::serve
