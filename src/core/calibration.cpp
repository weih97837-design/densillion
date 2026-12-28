// src/core/calibration.cpp - see include/basalt/core/calibration.hpp: the cost model, the record a start keeps, and
// the calibration that measures the disk once under the scope's lock.
#include "basalt/core/calibration.hpp"

#include "calibration_internal.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::calibration {

namespace {

namespace pf = basalt::platform;
using detail::hex16;

constexpr double kFallbackDiskBytesPerSecond = 1.5e9;
constexpr int kRecordVersion = 1;
constexpr size_t kRecordMaxBytes = 64u << 10;
constexpr const char* const kOutcomes[] = {"calibrated", "reused", "disk_only", "fallback"};
constexpr const char* const kReasons[] = {"none", "disabled", "locked", "no_room", "not_device_read", "probe_failed", "timed_out", "corrupt",
                                          "scope_mismatch", "prefill_disabled", "prefill_no_room", "prefill_refused", "prefill_failed"};
constexpr const char* const kSources[] = {"none", "probe", "given"};

const char* prefill_source_text(Rates::Prefill s) {
    const int i = (int) s;
    return i >= 0 && i < 3 ? kSources[i] : kSources[0];
}

// FNV-1a over the scope's words, each ended by a byte a word holds nowhere (the line break the record cannot carry),
// so two scopes whose words run together hash apart.
uint64_t fnv1a(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    h ^= '\n';
    return h * 1099511628211ull;
}

std::string one_line(const std::string& s) {
    std::string out;
    for (char c : s) out += c == '\n' || c == '\r' ? ' ' : c;
    return out;
}

bool positive(double v) { return std::isfinite(v) && v > 0; }
bool nonnegative(double v) { return std::isfinite(v) && v >= 0; }

int index_of(const std::string& word, const char* const* names, int n) {
    for (int i = 0; i < n; ++i)
        if (word == names[i]) return i;
    return -1;
}

// A lock let go by every path out of the calibration.
struct Lock {
    pf::FileLock handle;
    ~Lock() { pf::unlock_file(handle); }
};

// ---- the record's text: a version line, then one key=value a line ----
struct Words {
    std::vector<std::pair<std::string, std::string>> kv;
    void put(const char* k, const std::string& v) { kv.emplace_back(k, v); }
    void put(const char* k, const char* v) { kv.emplace_back(k, v); }
    void put(const char* k, double v) {
        char b[64];
        std::snprintf(b, sizeof b, "%.17g", v);
        put(k, std::string(b));
    }
    void put(const char* k, bool v) { put(k, std::string(v ? "1" : "0")); }
    void put(const char* k, int64_t v) { put(k, std::to_string(v)); }
    void put(const char* k, uint64_t v) { put(k, std::to_string(v)); }
    void put(const char* k, int v) { put(k, std::to_string(v)); }
    const std::string* get(const char* k) const {
        for (const auto& [key, v] : kv)
            if (key == k) return &v;
        return nullptr;
    }
    bool number(const char* k, double& out) const {
        const std::string* v = get(k);
        if (!v) return false;
        char* end = nullptr;
        const double d = std::strtod(v->c_str(), &end);
        if (end == v->c_str() || *end || !std::isfinite(d)) return false;
        out = d;
        return true;
    }
    bool integer(const char* k, int64_t& out) const {
        const std::string* v = get(k);
        if (!v) return false;
        char* end = nullptr;
        const long long n = std::strtoll(v->c_str(), &end, 10);
        if (end == v->c_str() || *end) return false;
        out = (int64_t) n;
        return true;
    }
    bool flag(const char* k, bool& out) const {
        const std::string* v = get(k);
        if (!v || (*v != "0" && *v != "1")) return false;
        out = *v == "1";
        return true;
    }
    bool one_of(const char* k, const char* const* names, int n, int& out) const {
        const std::string* v = get(k);
        if (!v) return false;
        out = index_of(*v, names, n);
        return out >= 0;
    }
};

Words parse_words(const std::string& text, std::string& err) {
    Words w;
    size_t at = 0;
    bool first = true;
    while (at < text.size()) {
        const size_t end = text.find('\n', at);
        std::string line = text.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? text.size() : end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (first) {
            first = false;
            if (line != "BASALTCAL " + std::to_string(kRecordVersion)) {
                err = "not a calibration record of this version";
                return Words{};
            }
            continue;
        }
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            err = "a line without a value: " + line;
            return Words{};
        }
        w.kv.emplace_back(line.substr(0, eq), line.substr(eq + 1));
    }
    if (first) {
        err = "an empty record";
        return Words{};
    }
    return w;
}

Words words_of(const Calibration& c) {
    Words w;
    w.put("model", one_line(c.scope.model));
    w.put("format", one_line(c.scope.format));
    w.put("device", one_line(c.scope.device));
    w.put("config", one_line(c.scope.config));
    w.put("max_context", c.max_context);
    w.put("disk_latency_s", c.rates.disk_latency_s);
    w.put("disk_bytes_per_second", c.rates.disk_bytes_per_second);
    w.put("prefill_tokens_per_second", c.rates.prefill_tokens_per_second);
    w.put("restore_overhead_s", c.rates.restore_overhead_s);
    w.put("disk_measured", c.rates.disk_measured);
    w.put("prefill_measured", c.rates.prefill_measured);
    w.put("restore_overhead_measured", c.rates.restore_overhead_measured);
    w.put("fallback", c.rates.fallback);
    w.put("prefill_source", std::string(prefill_source_text(c.rates.prefill_source)));
    w.put("crossover_found", c.crossover.found);
    w.put("crossover_insufficient", c.crossover.insufficient);
    w.put("crossover_tokens", c.crossover.tokens);
    w.put("outcome", std::string(outcome_text(c.outcome)));
    w.put("reason", std::string(reason_text(c.reason)));
    w.put("probe_bytes", c.probe_bytes);
    w.put("bypassed_cache", c.bypassed_cache);
    w.put("latency_samples", c.latency_samples);
    w.put("throughput_passes", c.throughput_passes);
    w.put("measured_at", c.measured_at);
    w.put("prefill_probe_tokens", c.prefill_probe_tokens);
    w.put("prefill_probe_ms", c.prefill_probe_ms);
    w.put("page_cache_bytes_per_second", c.page_cache_bytes_per_second);
    w.put("observed_read_bytes_per_second", c.observed_read_bytes_per_second);
    w.put("observed_reads", c.observed_reads);
    return w;
}

bool file_read_all(const std::string& path, std::string& out, std::string& err) {
    std::FILE* f = pf::open_file_utf8(path, "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        out.append(buf, n);
        if (out.size() > kRecordMaxBytes) {
            std::fclose(f);
            err = path + " is larger than a record";
            return false;
        }
    }
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) err = "cannot read " + path;
    return !bad;
}

Calibration fresh(const Request& req) {
    Calibration c;
    c.scope = req.scope;
    c.max_context = req.max_context;
    return c;
}

}  // namespace

// ---- the figures ----
Rates fallback_rates() {
    Rates r;
    r.disk_bytes_per_second = kFallbackDiskBytesPerSecond;
    r.fallback = true;
    return r;
}

uint64_t Scope::key() const {
    uint64_t h = 1469598103934665603ull;
    h = fnv1a(h, model);
    h = fnv1a(h, format);
    h = fnv1a(h, device);
    return fnv1a(h, config);
}

const char* outcome_text(Outcome o) {
    const int i = (int) o;
    return i >= 0 && i < 4 ? kOutcomes[i] : kOutcomes[3];
}

const char* reason_text(Reason r) {
    const int i = (int) r;
    return i >= 0 && i < 13 ? kReasons[i] : kReasons[0];
}

// ---- the cost model ----
// Only measured rates price anything: the fallback's rate is the consumer's to fall back on, not a figure to compute with.
double read_back_s(const Rates& r, double bytes) {
    if (!r.disk_measured || !positive(r.disk_bytes_per_second)) return -1.0;
    return std::max(0.0, r.disk_latency_s) + std::max(0.0, bytes) / r.disk_bytes_per_second +
           (r.restore_overhead_measured ? std::max(0.0, r.restore_overhead_s) : 0.0);
}

double recompute_s(const Rates& r, int64_t tokens) {
    if (!r.prefill_measured || !positive(r.prefill_tokens_per_second)) return -1.0;
    return (double) std::max<int64_t>(tokens, 0) / r.prefill_tokens_per_second;
}

Crossover crossover(const Rates& r, const std::function<double(int64_t)>& image_bytes, int64_t max_tokens, int64_t step) {
    Crossover out;
    if (!r.disk_measured || !r.prefill_measured || !positive(r.disk_bytes_per_second) || !positive(r.prefill_tokens_per_second) ||
        !image_bytes || max_tokens <= 0) {
        out.insufficient = true;
        return out;
    }
    step = std::max<int64_t>(1, std::min(step, max_tokens));
    const int64_t n = (max_tokens + step - 1) / step;   // the last step may be the shorter one
    const double lat = std::max(0.0, r.disk_latency_s), ov = r.restore_overhead_measured ? std::max(0.0, r.restore_overhead_s) : 0.0;
    // a step is priced at the larger of its two ends, so an image's bytes are never priced under what a step's ends
    // show (a caller samples at the lengths its format's steps fall on)
    auto envelope = [&](int64_t i) {
        const int64_t from = std::min(i * step, max_tokens), to = std::min(from + step - 1, max_tokens);
        return std::max(std::max(0.0, image_bytes(from)), std::max(0.0, image_bytes(to)));
    };
    // reading `tokens` again less reading an image of `bytes` back: above zero the disk tier is worth it
    auto gap = [&](int64_t tokens, double bytes) {
        return (double) tokens / r.prefill_tokens_per_second - (lat + bytes / r.disk_bytes_per_second + ov);
    };
    int64_t last_unworthy = -1;   // within a step the gap only grows, so its start is its worst point
    for (int64_t i = 0; i < n; ++i)
        if (gap(i * step, envelope(i)) <= 0) last_unworthy = i;
    if (last_unworthy < 0) {
        out.found = true;
        out.tokens = 1;
        return out;
    }
    const double bytes = envelope(last_unworthy);
    // the length at which the two costs meet, over the unworthy step's envelope
    const double at = (lat + bytes / r.disk_bytes_per_second + ov) * r.prefill_tokens_per_second;
    int64_t root = at >= (double) (std::numeric_limits<int64_t>::max() - 1) ? std::numeric_limits<int64_t>::max() - 1
                                                                            : (int64_t) std::ceil(at);
    if (gap(root, bytes) <= 0) ++root;   // equal is not worth the disk tier
    if (root > max_tokens) return out;   // no length up to the context is worth it
    // every length from the next step's start on is worth it; before that, from the root over this step's envelope
    out.found = true;
    out.tokens = std::clamp(root, last_unworthy * step + 1, (last_unworthy + 1) * step);
    return out;
}

// ---- the record ----
std::string record_text(const Calibration& c) {
    std::string out = "BASALTCAL " + std::to_string(kRecordVersion) + "\n";
    for (const auto& [k, v] : words_of(c).kv) out += k + "=" + v + "\n";
    return out;
}

bool parse_record(const std::string& text, uint64_t key, Calibration& out, std::string& err) {
    std::string perr;
    const Words w = parse_words(text, perr);
    if (!perr.empty()) { err = perr; return false; }
    auto need = [&](bool ok, const char* what) {
        if (!ok) err = std::string("the record's ") + what + " is missing or not a number";
        return ok;
    };
    Calibration c;
    int64_t probe_bytes = 0, measured_at = 0, latency_samples = 0, throughput_passes = 0, max_context = 0, crossover_tokens = 0,
            observed_reads = 0;
    int outcome = -1, reason = -1, source = -1;
    const std::string *model = w.get("model"), *format = w.get("format"), *device = w.get("device"), *config = w.get("config");
    if (!model || !format || !device || !config) { err = "the record's scope is missing"; return false; }
    if (!need(w.number("disk_latency_s", c.rates.disk_latency_s), "disk latency") ||
        !need(w.number("disk_bytes_per_second", c.rates.disk_bytes_per_second), "disk rate") ||
        !need(w.number("prefill_tokens_per_second", c.rates.prefill_tokens_per_second), "prefill rate") ||
        !need(w.number("restore_overhead_s", c.rates.restore_overhead_s), "restore overhead") ||
        !need(w.number("prefill_probe_ms", c.prefill_probe_ms), "prefill probe time") ||
        !need(w.number("page_cache_bytes_per_second", c.page_cache_bytes_per_second), "page cache rate") ||
        !need(w.number("observed_read_bytes_per_second", c.observed_read_bytes_per_second), "observed read rate") ||
        !need(w.flag("disk_measured", c.rates.disk_measured), "disk_measured") ||
        !need(w.flag("prefill_measured", c.rates.prefill_measured), "prefill_measured") ||
        !need(w.flag("restore_overhead_measured", c.rates.restore_overhead_measured), "restore_overhead_measured") ||
        !need(w.flag("fallback", c.rates.fallback), "fallback") ||
        !need(w.one_of("prefill_source", kSources, 3, source), "prefill_source") ||
        !need(w.flag("crossover_found", c.crossover.found), "crossover_found") ||
        !need(w.flag("crossover_insufficient", c.crossover.insufficient), "crossover_insufficient") ||
        !need(w.integer("crossover_tokens", crossover_tokens), "crossover_tokens") ||
        !need(w.integer("max_context", max_context), "max_context") ||
        !need(w.integer("probe_bytes", probe_bytes), "probe_bytes") ||
        !need(w.integer("measured_at", measured_at), "measured_at") ||
        !need(w.integer("observed_reads", observed_reads) && observed_reads >= 0, "observed_reads") ||
        !need(w.integer("prefill_probe_tokens", c.prefill_probe_tokens) && c.prefill_probe_tokens >= 0, "prefill_probe_tokens") ||
        !need(w.flag("bypassed_cache", c.bypassed_cache), "bypassed_cache") ||
        !need(w.integer("latency_samples", latency_samples), "latency_samples") ||
        !need(w.integer("throughput_passes", throughput_passes), "throughput_passes") ||
        !need(w.one_of("outcome", kOutcomes, 4, outcome), "outcome") ||
        !need(w.one_of("reason", kReasons, 13, reason), "reason") ||
        !need(nonnegative(c.rates.disk_latency_s) && nonnegative(c.rates.disk_bytes_per_second) &&
                  nonnegative(c.rates.prefill_tokens_per_second) && nonnegative(c.rates.restore_overhead_s) &&
                  nonnegative(c.page_cache_bytes_per_second) && nonnegative(c.observed_read_bytes_per_second) && nonnegative(c.prefill_probe_ms),
              "rates (negative or not finite)") ||
        !need(probe_bytes >= 0 && measured_at >= 0 && latency_samples >= 0 && latency_samples <= 1024 && throughput_passes >= 0 &&
                  throughput_passes <= 4 && max_context >= 0 && crossover_tokens >= 0,
              "counts (negative or out of range)"))
        return false;
    c.scope = Scope{*model, *format, *device, *config};
    if (c.scope.key() != key) { err = "the record's words are another scope's"; return false; }
    c.outcome = (Outcome) outcome;
    c.reason = (Reason) reason;
    c.rates.prefill_source = (Rates::Prefill) source;
    c.max_context = max_context;
    c.crossover.tokens = crossover_tokens;
    c.probe_bytes = (uint64_t) probe_bytes;
    c.measured_at = measured_at;
    c.latency_samples = (int) latency_samples;
    c.throughput_passes = (int) throughput_passes;
    c.observed_reads = (uint64_t) observed_reads;
    // a fallback kept as a record would pass for a measurement at the next start: it is not one
    if (c.rates.fallback || !c.rates.disk_measured) { err = "the record holds no measurement"; return false; }
    if (c.rates.disk_bytes_per_second <= 0 || (c.rates.prefill_measured && c.rates.prefill_tokens_per_second <= 0)) {
        err = "the record's measured rates are zero";
        return false;
    }
    out = c;
    return true;
}

bool save(const std::string& cache_dir, const Calibration& calib, std::string& err) {
    const std::string dir = record_dir(cache_dir), path = record_path(cache_dir, calib.scope.key());
    if (!pf::make_dirs(dir)) { err = "cannot create " + dir; return false; }
    const std::string tmp = path + ".tmp";
    std::FILE* f = pf::open_file_utf8(tmp, "wb");
    if (!f) { err = "cannot create " + tmp; return false; }
    const std::string text = record_text(calib);
    const bool written = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    const bool closed = std::fclose(f) == 0;
    if (!written || !closed) {
        pf::remove_file(tmp);
        err = "cannot write " + tmp;
        return false;
    }
    if (!pf::rename_replace(tmp, path)) {
        pf::remove_file(tmp);
        err = "cannot move " + tmp + " over " + path;
        return false;
    }
    return true;
}

bool load(const std::string& cache_dir, uint64_t key, Calibration& out, std::string& err) {
    const std::string path = record_path(cache_dir, key);
    uint64_t size = 0;
    if (!pf::file_size(path, size)) { err = "no record"; return false; }
    std::string text;
    if (!file_read_all(path, text, err)) return false;
    return parse_record(text, key, out, err);
}

Calibration with_prefill(const Calibration& in, const Request& req, double prefill_tokens_per_second, Rates::Prefill source) {
    Calibration c = in;
    c.max_context = req.max_context;
    if (positive(prefill_tokens_per_second) && source != Rates::Prefill::None) {
        c.rates.prefill_tokens_per_second = prefill_tokens_per_second;
        c.rates.prefill_measured = true;
        c.rates.prefill_source = source;
    }
    c.crossover = crossover(c.rates, req.image_bytes, req.max_context, req.step);
    if (c.rates.disk_measured && (c.outcome == Outcome::DiskOnly || c.outcome == Outcome::Fallback))
        c.outcome = c.rates.prefill_measured ? Outcome::Calibrated : Outcome::DiskOnly;
    return c;
}

Calibration with_restore_overhead(const Calibration& in, const Request& req, double restore_overhead_s) {
    Calibration c = in;
    if (!nonnegative(restore_overhead_s)) return c;
    c.rates.restore_overhead_s = restore_overhead_s;
    c.rates.restore_overhead_measured = true;
    c.crossover = crossover(c.rates, req.image_bytes, req.max_context, req.step);
    return c;
}

Calibration with_observed_read(const Calibration& in, uint64_t bytes, double ms) {
    Calibration c = in;
    if (bytes == 0 || !(ms > 0) || !std::isfinite(ms)) return c;
    const double bps = (double) bytes / (ms / 1e3);
    c.observed_read_bytes_per_second = c.observed_reads == 0 ? bps : 0.5 * (c.observed_read_bytes_per_second + bps);
    ++c.observed_reads;
    return c;
}

SpillFigures spill_figures(const Rates& r) {
    SpillFigures f;
    if (r.disk_measured && positive(r.disk_bytes_per_second)) {
        f.disk_bytes_per_second = r.disk_bytes_per_second;
        f.restore_overhead_s = nonnegative(r.disk_latency_s) ? r.disk_latency_s : 0.0;
    }
    if (r.prefill_measured && positive(r.prefill_tokens_per_second)) f.prefill_tokens_per_second = r.prefill_tokens_per_second;
    if (r.restore_overhead_measured && nonnegative(r.restore_overhead_s)) f.restore_overhead_s += r.restore_overhead_s;
    return f;
}

Calibration calibrate(const std::string& cache_dir, const Request& req) {
    // a calibration that measured nothing of the disk: the fallback's rates, the crossover insufficient, and why
    auto fallback = [&](Reason reason, std::string detail) {
        Calibration c = fresh(req);
        c.outcome = Outcome::Fallback;
        c.reason = reason;
        c.rates = fallback_rates();
        c.crossover = crossover(c.rates, req.image_bytes, req.max_context, req.step);
        c.detail = std::move(detail);
        return c;
    };
    Calibration c = fresh(req);
    const uint64_t key = req.scope.key();
    std::string err;
    const Rates::Prefill source = Rates::Prefill::Given;
    // no directory named: nothing is read, nothing is made, nowhere (the folder of a nameless path would be the root of one)
    if (cache_dir.empty()) return fallback(Reason::ProbeFailed, "no cache directory: nothing to price");
    if (load(cache_dir, key, c, err)) {
        // the record's figures stand for this scope, until it ages out: a disk replaced behind the same path and
        // volume is not told by the scope's words, so the disk's figures are measured again now and then. The model's
        // figures (the prefill, the restore overhead) do not age with the disk: they carry over.
        const int64_t age_s = pf::file_time_now() - c.measured_at;
        const bool stale = req.max_record_age_s > 0 && (age_s < 0 || age_s > req.max_record_age_s);
        if (!stale) {
            // a prefill figure the caller hands in completes it
            const bool completes = !c.rates.prefill_measured && positive(req.prefill_tokens_per_second);
            c = with_prefill(c, req, req.prefill_tokens_per_second, source);
            c.outcome = Outcome::Reused;
            c.detail.clear();
            if (completes) {
                Calibration record = c;
                record.outcome = Outcome::Calibrated;
                if (!save(cache_dir, record, err)) c.detail = "completed with the handed-in prefill figure, but the record was not written: " + err;
            }
            return c;
        }
    }
    // the model's figures of a record that ages out, or none: what the disk's measurement comes back into
    Rates kept;
    std::string note;
    if (c.rates.disk_measured) {
        kept.prefill_tokens_per_second = c.rates.prefill_tokens_per_second;
        kept.prefill_measured = c.rates.prefill_measured;
        kept.prefill_source = c.rates.prefill_source;
        kept.restore_overhead_s = c.rates.restore_overhead_s;
        kept.restore_overhead_measured = c.rates.restore_overhead_measured;
        note = "the record was past its age; the disk measured again";
    } else {
        c = fresh(req);
        if (err != "no record") note = "the record was not used (" + err + "); measuring again";
    }
    const uint64_t observed = c.observed_reads;
    const double observed_bps = c.observed_read_bytes_per_second;
    c.detail = note;
    // no record of this scope, or one past its age: measure under the scope's lock, so two starts of one scope do not
    // measure at once (the folder of records and locks comes first: a lock file is created, its folder is not)
    if (!pf::make_dirs(record_dir(cache_dir))) return fallback(Reason::ProbeFailed, "cannot create " + record_dir(cache_dir));
    Lock lock;
    if (!pf::lock_file_within(lock_path(cache_dir, key), std::max<int64_t>(0, req.lock_wait_ms), lock.handle)) {
        if (pf::lock_failed_on_contention()) {
            // another start is measuring this scope: its record is the answer once it has written one
            if (load(cache_dir, key, c, err)) {
                c = with_prefill(c, req, req.prefill_tokens_per_second, source);
                c.outcome = Outcome::Reused;
                return c;
            }
            return fallback(Reason::Locked, std::string());
        }
        c.detail = "the scope's lock could not be taken; measuring unlocked";
    }
    DiskProbe probe;
    std::string perr;
    const ProbeResult result = req.probe ? req.probe(cache_dir, key, req.bounds, probe, perr) : ProbeResult::Failed;
    if (!req.probe) perr = "no probe";
    if (result != ProbeResult::Measured) {
        if (!c.detail.empty()) perr += " (" + c.detail + ")";
        c = fallback(result == ProbeResult::NoRoom ? Reason::NoRoom
                        : result == ProbeResult::NotDeviceRead ? Reason::NotDeviceRead
                        : result == ProbeResult::TimedOut ? Reason::TimedOut : Reason::ProbeFailed,
                     perr);
        c.probe_bytes = probe.probe_bytes;
        c.bypassed_cache = probe.bypassed_cache;
        c.latency_samples = probe.latency_samples;
        c.throughput_passes = probe.passes_done;
        return c;
    }
    c.rates = Rates{};
    c.rates.disk_latency_s = probe.latency_s;
    c.rates.disk_bytes_per_second = probe.bytes_per_second;
    c.rates.disk_measured = true;
    c.measured_at = pf::file_time_now();
    c.probe_bytes = probe.probe_bytes;
    c.bypassed_cache = probe.bypassed_cache;
    c.latency_samples = probe.latency_samples;
    c.throughput_passes = probe.passes_done;
    c.page_cache_bytes_per_second = probe.page_cache_bytes_per_second;
    c.pass_us = probe.pass_us;
    c.piece_us = probe.piece_us;
    c.latency_us = probe.latency_us;
    c.observed_reads = observed;
    c.observed_read_bytes_per_second = observed_bps;
    // the model's figures carry over from the record that aged out, else a handed-in one
    if (kept.prefill_measured) {
        c.rates.prefill_tokens_per_second = kept.prefill_tokens_per_second;
        c.rates.prefill_measured = true;
        c.rates.prefill_source = kept.prefill_source;
    }
    c.rates.restore_overhead_s = kept.restore_overhead_s;
    c.rates.restore_overhead_measured = kept.restore_overhead_measured;
    c = with_prefill(c, req, req.prefill_tokens_per_second, source);
    c.outcome = c.rates.prefill_measured ? Outcome::Calibrated : Outcome::DiskOnly;
    const std::string before = c.detail;
    if (!save(cache_dir, c, err)) c.detail = before.empty() ? "measured, but the record was not written: " + err
                                                           : before + "; the record was not written: " + err;
    return c;
}

std::string line_text(const Calibration& c) {
    char cross[32];
    if (c.crossover.found) std::snprintf(cross, sizeof cross, "%lld", (long long) c.crossover.tokens);
    else std::snprintf(cross, sizeof cross, "%s", c.crossover.insufficient ? "insufficient" : "none");
    char buf[896];
    std::snprintf(buf, sizeof buf,
                  "CALIB outcome=%s reason=%s disk_measured=%d prefill_measured=%d restore_overhead_measured=%d fallback=%d "
                  "bypassed_cache=%d disk_latency_ms=%.3f disk_gbps=%.3f prefill_tok_s=%.0f prefill_source=%s "
                  "restore_overhead_ms=%.3f crossover=%s max_context=%lld probe_bytes=%llu latency_samples=%d passes=%d "
                  "page_cache_gbps=%.3f observed_read_gbps=%.3f observed_reads=%llu key=%s",
                  outcome_text(c.outcome), reason_text(c.reason), c.rates.disk_measured ? 1 : 0, c.rates.prefill_measured ? 1 : 0,
                  c.rates.restore_overhead_measured ? 1 : 0, c.rates.fallback ? 1 : 0, c.bypassed_cache ? 1 : 0,
                  c.rates.disk_latency_s * 1e3, c.rates.disk_bytes_per_second / 1e9, c.rates.prefill_tokens_per_second,
                  prefill_source_text(c.rates.prefill_source),
                  c.rates.restore_overhead_s * 1e3, cross, (long long) c.max_context, (unsigned long long) c.probe_bytes,
                  c.latency_samples, c.throughput_passes, c.page_cache_bytes_per_second / 1e9,
                  c.observed_read_bytes_per_second / 1e9, (unsigned long long) c.observed_reads, hex16(c.scope.key()).c_str());
    return buf;
}

}  // namespace basalt::core::calibration
