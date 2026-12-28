// src/program/serve/disk_tier_calibration.cpp - see disk_tier_calibration.hpp. The start prices the disk under the
// scope the store's own identity words name (the model, its cell format, the cache directory with its volume, and the
// settings that move a speed); after READY the model's own prefill gives the model's figure; real restores report
// what the disk tier's own reader does while the engine serves.
#include "disk_tier_calibration.hpp"

#include "basalt_git.h"
#include "basalt_version.h"
#include "state.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace basalt::program::serve {

namespace {

namespace cal = basalt::core::calibration;
namespace model = basalt::model;
namespace pf = basalt::platform;

// What the store adds to an image on disk: its files' headers and tables, and the alignment of every section.
constexpr double kStoreOverheadBytes = 512.0 * 1024.0;
// The length step the image's bytes are sampled at up to this context: a seal block's tokens, where the bytes of an
// image step. Past it the steps widen, to at most a few thousand samples.
constexpr int64_t kFineStep = 16, kFineContext = 65536, kCoarseSamples = 4096;
// A history of no tokens, as a range of two equal pointers the model's set_history takes.
constexpr int32_t kNoTokens = 0;

// One engine process serves one model over one cache directory: its calibration is one. The start, a request's end
// and a restore all run on the serving thread.
struct Held {
    cal::Calibration current;   ///< the figures in force (a default until the start calibrated)
    cal::Request request;       ///< the scope's request, kept for the re-pricings a restore makes
    bool on = false;            ///< the disk tier is on and the start priced it
    bool awaiting = false;      ///< the disk is measured and the CALIB line waits for the model's figure
    std::string cache_dir;
    Runtime* runtime = nullptr; ///< the runtime whose RAM cache's value spill takes the figures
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
std::string model_words(const CommonOptions& o, const model::ModelSession& session) {
    std::string text = "arch=" + o.arch + " vision_in_engine=" + (o.vision_in_engine ? "1" : "0");
    if (const std::string rope = model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
    std::string extra;
    if (session.disk_identity_extra(extra) && !extra.empty()) text += " " + extra;
    return text + " file=" + hex16(basalt::core::conversation_store_hash_file(o.model, 1));
}

// The directory's words: its absolute path, and the volume behind it where the platform names it, so a volume
// replaced behind one path is another scope (a platform that names none leaves the path alone, and says unknown).
std::string device_words(const std::string& dir) {
    std::string id;
    const bool named = pf::volume_identity(dir, id) && !id.empty();
    return dir + (named ? " volume=" + id : " volume=unknown");
}

cal::PrefillTarget::Status status(const model::Result& r) {
    return r.ok() ? cal::PrefillTarget::Status::Ok
         : r.status == model::Status::Refused ? cal::PrefillTarget::Status::Refused : cal::PrefillTarget::Status::Failed;
}

// The shortest, the median and the longest of a probe's reads, in microseconds.
std::string spread(std::vector<uint32_t> us) {
    if (us.empty()) return "none";
    std::sort(us.begin(), us.end());
    char b[96];
    std::snprintf(b, sizeof b, "%u/%u/%u", us.front(), us[us.size() / 2], us.back());
    return b;
}

// The CALIB line on the protocol, and the facts in the log with the probe's reads as they were measured.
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
    char buf[640];
    if (c.rates.disk_measured) {
        std::snprintf(buf, sizeof buf, "; disk %.2f GB/s, a small read %.2f ms", c.rates.disk_bytes_per_second / 1e9, c.rates.disk_latency_s * 1e3);
        text += buf;
        if (!c.pass_us.empty()) {
            std::string passes;
            for (const auto& [bytes, us] : c.pass_us) passes += (passes.empty() ? "" : "/") + std::to_string(bytes) + " B in " + std::to_string(us) + " us";
            std::snprintf(buf, sizeof buf, " (probe %s; pieces min/med/max %s us; small reads %s us over %d; at %lld)",
                          passes.c_str(), spread(c.piece_us).c_str(), spread(c.latency_us).c_str(), c.latency_samples, (long long) c.measured_at);
            text += buf;
        }
        if (c.page_cache_bytes_per_second > 0) {
            std::snprintf(buf, sizeof buf, "; the same bytes hot through the OS cache %.2f GB/s, which prices nothing",
                          c.page_cache_bytes_per_second / 1e9);
            text += buf;
        }
    }
    if (c.rates.prefill_measured) {
        std::snprintf(buf, sizeof buf, "; prefill %.0f tok/s", c.rates.prefill_tokens_per_second);
        text += buf;
        if (c.rates.prefill_source == cal::Rates::Prefill::Probe)
            std::snprintf(buf, sizeof buf, " (the start's probe: %lld synthetic tokens in %.1f ms, undone)", (long long) c.prefill_probe_tokens,
                          c.prefill_probe_ms);
        else std::snprintf(buf, sizeof buf, " (a handed-in figure)");
        text += buf;
    } else {
        text += "; prefill not measured";
    }
    if (c.crossover.found) {
        std::snprintf(buf, sizeof buf, "; an image is worth the disk from %lld tokens (to a context of %lld)", (long long) c.crossover.tokens,
                      (long long) c.max_context);
        text += buf;
    } else if (!c.crossover.insufficient) {
        std::snprintf(buf, sizeof buf, "; no image up to the context of %lld is worth the disk", (long long) c.max_context);
        text += buf;
    }
    if (c.observed_reads > 0) {
        std::snprintf(buf, sizeof buf, "; %llu real restore reads averaged %.2f GB/s through the disk tier's reader", (unsigned long long) c.observed_reads,
                      c.observed_read_bytes_per_second / 1e9);
        text += buf;
    }
    if (!c.detail.empty()) text += "; " + c.detail;
    if (c.outcome == cal::Outcome::Fallback || (c.outcome == cal::Outcome::DiskOnly && c.reason != cal::Reason::None))
        basalt::log::warn("basalt serve", "%s", text.c_str());
    else basalt::log::info("basalt serve", "%s", text.c_str());
}

// The record written back.
void keep() {
    Held& h = held();
    if (!h.current.rates.disk_measured) return;
    cal::Calibration record = h.current;
    record.outcome = cal::Outcome::Calibrated;
    std::string err;
    if (!cal::save(h.cache_dir, record, err))
        basalt::log::warn("basalt serve", "conversation cache on disk: the calibration's record was not written: %s", err.c_str());
}

// The figures in force reach the RAM cache's value spill: a zero for what nobody measured, so its own fallback applies.
void apply(Runtime& runtime) {
    const cal::SpillFigures f = cal::spill_figures(held().current.rates);
    runtime.spill_cost = {f.disk_bytes_per_second, f.prefill_tokens_per_second, f.restore_overhead_s};
}

bool moved(const cal::Calibration& a, const cal::Calibration& b) {
    return a.crossover.found != b.crossover.found || a.crossover.tokens != b.crossover.tokens;
}

}  // namespace

void calibrate_disk_tier(Runtime& runtime) {
    Held& h = held();
    h.runtime = &runtime;
    h.on = h.awaiting = false;
    h.current = cal::Calibration{};
    const CommonOptions& o = runtime.o;
    // nothing on disk to price: no tier, or no directory the store could open. No other disk is measured.
    if (o.conversation_cache_disk_mib <= 0 || o.conversation_cache_dir.empty() || !runtime.disk.enabled()) return;
    // the directory the store opened, as the OS names it: the one directory the probe reads
    if (!pf::absolute_path(o.conversation_cache_dir, h.cache_dir)) h.cache_dir = o.conversation_cache_dir;
    const model::ModelSession& session = runtime.slot_session(0);
    cal::Request& r = h.request = cal::Request{};
    r.scope.model = model_words(o, session);
    r.scope.format = o.kv.empty() ? "default" : o.kv;
    r.scope.device = device_words(h.cache_dir);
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
    apply(runtime);
    // the model's figure comes after READY; the line waits for it when the disk was measured
    h.awaiting = h.current.rates.disk_measured && !h.current.rates.prefill_measured;
    if (!h.awaiting) announce(h.current);
}

void probe_prefill_at_start(Runtime& runtime) {
    Held& h = held();
    if (!h.on) return;
    if (!h.awaiting) return;
    h.awaiting = false;
    const int64_t asked = runtime.o.conversation_cache_prefill_probe;
    if (asked <= 0) {
        h.current.reason = cal::Reason::PrefillDisabled;
        h.current.detail = "the prefill probe is off (--conversation-cache-prefill-probe 0): no figure of the model";
    } else {
        // the session's own entries, in the probe's order: room, the read, then the undo
        model::ModelSession& s = runtime.slot_session(0);
        cal::PrefillTarget target;
        target.room = [&s](int64_t positions) { return status(s.kv_back(positions)); };
        target.prefill = [&s](const int32_t* tokens, int n, int64_t pos, int64_t total) {
            model::PrefillRequest req;
            req.tokens = tokens;
            req.n_tokens = n;
            req.pos = pos;
            req.total_tokens = (int) total;
            req.more = false;
            return status(s.prefill_chunk(req));
        };
        target.end_prompt = [&s] { s.end_prompt(); };
        target.release = [&s] { s.kv_trim(0); };
        target.clear_history = [&s] { s.set_history(&kNoTokens, 0); };
        cal::PrefillProbe p;
        try {
            p = cal::probe_prefill(target, asked, runtime.n_vocab, h.request.max_context, h.current.scope.key());
        } catch (const std::exception& e) {
            p.outcome = cal::PrefillProbe::Outcome::Failed;
            p.detail = std::string("the probe's read threw: ") + e.what();
        } catch (...) {
            p.outcome = cal::PrefillProbe::Outcome::Failed;
            p.detail = "the probe's read threw";
        }
        switch (p.outcome) {
            case cal::PrefillProbe::Outcome::Measured:
                h.current = cal::with_prefill(h.current, h.request, p.tokens_per_second, cal::Rates::Prefill::Probe);
                h.current.outcome = cal::Outcome::Calibrated;
                h.current.reason = cal::Reason::None;
                h.current.detail.clear();
                h.current.prefill_probe_tokens = p.tokens;
                h.current.prefill_probe_ms = p.ms;
                keep();
                break;
            case cal::PrefillProbe::Outcome::NoRoom: h.current.reason = cal::Reason::PrefillNoRoom; break;
            case cal::PrefillProbe::Outcome::Refused: h.current.reason = cal::Reason::PrefillRefused; break;
            case cal::PrefillProbe::Outcome::Failed: h.current.reason = cal::Reason::PrefillFailed; break;
            case cal::PrefillProbe::Outcome::Disabled: h.current.reason = cal::Reason::PrefillDisabled; break;
        }
        if (p.outcome != cal::PrefillProbe::Outcome::Measured) h.current.detail = p.detail;
        apply(runtime);
    }
    announce(h.current);
}

void calibration_note_restore(uint64_t image_bytes, double read_ms, double restore_ms) {
    Held& h = held();
    if (!h.on || !(read_ms > 0) || !(restore_ms >= read_ms)) return;
    const cal::Calibration before = h.current;
    h.current = cal::with_observed_read(h.current, image_bytes, read_ms);
    // the running mean of what the restores paid beyond their file
    const double one = (restore_ms - read_ms) / 1000.0;
    const double mean = h.current.rates.restore_overhead_measured ? 0.5 * (h.current.rates.restore_overhead_s + one) : one;
    h.current = cal::with_restore_overhead(h.current, h.request, mean);
    keep();
    if (h.runtime) apply(*h.runtime);
    if (moved(before, h.current) || !before.rates.restore_overhead_measured) announce(h.current);
}

cal::SpillFigures disk_tier_figures() { return cal::spill_figures(held().current.rates); }

}  // namespace basalt::program::serve
