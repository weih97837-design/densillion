// tests/models/museglimmer/quark_shadow_plane_test.cpp - the prefill shadow plane's incremental range and
// invalidation rules: a staged decode reuses only a sealed prefix the plane already holds, and any doubt
// re-decodes from 0. CPU only.
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#endif

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void set_shadow_env(const char* value) {
#if defined(_WIN32)
    _putenv_s("BASALT_QUARK_SHADOW", value == nullptr ? "" : value);
#else
    if (value == nullptr)
        unsetenv("BASALT_QUARK_SHADOW");
    else
        setenv("BASALT_QUARK_SHADOW", value, 1);
#endif
}

}  // namespace

int main() {
    set_shadow_env("1");  // the cap checks below pin the enabled behaviour (opt-in)
    int64_t first = -1;
    // first chunk: nothing decoded yet, decode the whole prefix
    check(mg::quark_shadow_range(0, 0, mg::kQuarkSink, 4096, 32768, &first) && first == 0,
          "a fresh plane decodes [0, end)");
    // next chunk: only the sealed extent decoded last time is reusable
    check(mg::quark_shadow_range(mg::kQuarkSink, mg::kQuarkSink, mg::kQuarkSink + mg::kQuarkBlock, 8192, 32768, &first) &&
              first == mg::kQuarkSink,
          "a second chunk decodes only [decoded_to, end)");
    check(mg::quark_shadow_range(4096, 4096, 4096, 8192, 32768, &first) && first == 4096,
          "decoded_to at the sealed extent decodes the tail only");
    // invalidation: state past the sealed extent, or valid_end disagreeing with decoded_to, re-decodes whole
    check(!mg::quark_shadow_range(8192, 8192, 4096, 8192, 32768, &first) && first == 0,
          "decoded_to past the sealed extent (rewind) re-decodes from 0");
    check(!mg::quark_shadow_range(128, 256, 4096, 8192, 32768, &first) && first == 0,
          "valid_end != decoded_to re-decodes from 0");
    check(!mg::quark_shadow_range(128, 128, 64, 8192, 32768, &first) && first == 0,
          "valid_end past the sealed extent re-decodes from 0");
    check(!mg::quark_shadow_range(-1, -1, 4096, 8192, 32768, &first) && first == 0, "a negative cursor re-decodes from 0");
    // cap / sealed bounds: no reuse past the plane, and a sealed extent past the chunk never advances
    check(!mg::quark_shadow_range(128, 128, 4096, 40000, 32768, &first) && first == 0,
          "a chunk past the plane cap re-decodes from 0");
    check(!mg::quark_shadow_range(128, 128, 9000, 8192, 32768, &first) && first == 0,
          "a sealed extent past end is invalid");
    check(!mg::quark_shadow_range(128, 128, 4096, 8192, 0, &first) && first == 0, "a zero cap disables the plane");
    // cap / budget arithmetic: 32768 cells for a 28-layer, 2-head model fits 2 GiB (32 MiB a layer)
    check(mg::quark_shadow_plane_bytes(32768, 2, 128) == uint64_t(16) << 20, "a 32768-cell plane is 16 MiB a head-pair");
    check(mg::quark_shadow_cap(131072, 28, 2, 128) == 32768, "a long context still caps at 32768 cells");
    check(mg::quark_shadow_cap(8192, 28, 2, 128) == 8192, "a short context caps at the context");
    check(mg::quark_shadow_cap(32768, 64, 4, 128) == 16384, "the budget halves the cap until the planes fit 2 GiB");
    check(mg::quark_shadow_cap(32768, 256, 8, 128) == 0, "a cap below 4096 disables the shadow plane");
    check(mg::quark_shadow_cap(32768, 0, 2, 128) == 0, "no global layers means no shadow plane");
    // multi-session: the 2 GiB budget is engine-wide, shared across sessions, never per session
    check(mg::quark_shadow_session_bytes(32768, 28, 2, 128) == uint64_t(896) << 20,
          "a solo 28-layer session at 32768 cells takes 896 MiB");
    check(mg::quark_shadow_cap(131072, 28, 2, 128, 12) == 4096, "12 sessions shrink the cap to 4096 cells");
    check(12 * mg::quark_shadow_session_bytes(mg::quark_shadow_cap(131072, 28, 2, 128, 12), 28, 2, 128) <=
              mg::kQuarkShadowBudgetBytes,
          "12 sessions together stay inside the engine-wide 2 GiB budget");
    check(mg::quark_shadow_cap(131072, 28, 2, 128, 12) <= mg::quark_shadow_cap(131072, 28, 2, 128, 4) &&
              mg::quark_shadow_cap(131072, 28, 2, 128, 4) <= mg::quark_shadow_cap(131072, 28, 2, 128, 1),
          "the cap never grows with the session count");
    check(mg::quark_shadow_cap(131072, 48, 4, 128, 12) == 0,
          "48 four-head layers at 12 sessions do not fit even 4096 cells: shadow off, borrowed plane");
    check(mg::quark_shadow_session_bytes(0, 28, 2, 128) == 0, "a zero cap takes no shadow bytes");
    // admission counts it: conv_bytes (one conversation) carries the session-count cap's planes
    mg::Geometry g;
    g.n_layers = 32, g.n_kv = 2, g.hd = 128, g.n_vocab = 1024;
    g.swa.assign(32, false);
    const uint64_t solo = mg::conv_bytes(g, 131072, mg::KvType::Quark, false, mg::kRows, false, 1);
    const uint64_t twelve = mg::conv_bytes(g, 131072, mg::KvType::Quark, false, mg::kRows, false, 12);
    check(solo - twelve == mg::quark_shadow_session_bytes(32768, 32, 2, 128) -
                               mg::quark_shadow_session_bytes(4096, 32, 2, 128),
          "conv_bytes differs by exactly the shadow planes between one and twelve sessions");
    // Proposal 1 (pre6 prop4): shadow planes are OFF by default; only BASALT_QUARK_SHADOW=1 enables them.
    // The switch flows through quark_shadow_cap into both the allocation and the capacity planning
    // (conv_bytes).
    check(mg::quark_shadow_disabled_from(nullptr) && mg::quark_shadow_disabled_from("") &&
              mg::quark_shadow_disabled_from("0") && !mg::quark_shadow_disabled_from("1"),
          "only \"1\" enables the shadow planes");
    set_shadow_env(nullptr);
    check(mg::quark_shadow_cap(131072, 13, 2, 128, 12) == 0, "shadow cap is zero with the switch unset (default off)");
    set_shadow_env("0");
    check(mg::quark_shadow_cap(131072, 13, 2, 128, 12) == 0, "BASALT_QUARK_SHADOW=0 returns a zero cap");
    set_shadow_env("1");
    check(mg::quark_shadow_cap(131072, 13, 2, 128, 12) == 8192, "shadow cap is unchanged with the switch on");
    set_shadow_env("0");
    const uint64_t disabled = mg::conv_bytes(g, 131072, mg::KvType::Quark, false, mg::kRows, false, 12);
    check(twelve - disabled == mg::quark_shadow_session_bytes(4096, 32, 2, 128),
          "conv_bytes drops exactly the 12-session shadow planes when disabled");
    check(mg::quark_shadow_session_bytes(mg::quark_shadow_cap(131072, 13, 2, 128, 12), 13, 2, 128) == 0,
          "a disabled cap plans no shadow bytes");
    set_shadow_env(nullptr);
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
