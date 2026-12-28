// src/core/calibration_prefill.cpp - a start's prefill probe: synthetic tokens through one session's own prefill, timed,
// then undone, so the first figure of what a re-read costs comes from the model itself and from no request.
#include "basalt/core/calibration.hpp"

#include "calibration_internal.hpp"

#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <exception>
#include <vector>

namespace basalt::core::calibration {

namespace {

namespace pf = basalt::platform;
using Status = PrefillTarget::Status;

}  // namespace

PrefillProbe probe_prefill(const PrefillTarget& target, int64_t tokens, int64_t n_vocab, int64_t max_tokens, uint64_t seed) {
    PrefillProbe p;
    const bool bound = tokens > 0 && n_vocab > 0 && max_tokens > 0;
    const bool whole = target.room && target.prefill && target.end_prompt && target.release && target.clear_history;
    if (!bound || !whole) {
        p.detail = !bound ? "the prefill probe is off or the context holds none of its tokens" : "the prefill probe has no session to read";
        return p;
    }
    tokens = std::min(tokens, max_tokens);
    // the probe's ids: a fixed stream below the vocabulary, so a scope's probe is the same read at every start
    std::vector<int32_t> ids((size_t) tokens);
    uint64_t x = seed | 1;
    for (int32_t& id : ids) id = (int32_t) (detail::splitmix64(x) % (uint64_t) n_vocab);
    // the room first: refused, nothing was taken and nothing is there to undo
    const Status room = target.room(tokens);
    if (room != Status::Ok) {
        p.outcome = room == Status::Refused ? PrefillProbe::Outcome::NoRoom : PrefillProbe::Outcome::Failed;
        p.detail = room == Status::Refused ? "the KV pool would not back the probe's tokens" : "asking the KV pool for the probe's room failed";
        return p;
    }
    // the read, timed around the session's own entry alone; then the undo on every path, a read that threw included,
    // and only then what it threw goes on to the engine
    const double t0 = pf::now_us();
    Status read = Status::Failed;
    std::exception_ptr pending;
    try {
        read = target.prefill(ids.data(), (int) tokens, 0, tokens);
    } catch (...) {
        pending = std::current_exception();
    }
    p.ms = (pf::now_us() - t0) / 1e3;
    target.end_prompt();
    target.release();
    target.clear_history();
    if (pending) std::rethrow_exception(pending);
    if (read != Status::Ok) {
        p.outcome = read == Status::Refused ? PrefillProbe::Outcome::Refused : PrefillProbe::Outcome::Failed;
        p.detail = read == Status::Refused ? "the model refused the probe's read" : "the probe's read failed";
        return p;
    }
    if (!(p.ms > 0)) {
        p.outcome = PrefillProbe::Outcome::Failed;
        p.detail = "the probe's read took no time";
        return p;
    }
    p.outcome = PrefillProbe::Outcome::Measured;
    p.tokens = tokens;
    p.tokens_per_second = 1000.0 * (double) tokens / p.ms;
    return p;
}

}  // namespace basalt::core::calibration
