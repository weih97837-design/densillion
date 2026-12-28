// tests/models/museglimmer/quark_flags_test.cpp - the flag path the CLI takes: the test build's --kv quark passes the
// adapter's flag checks (and reaches the model's own refusals at load), an unknown value is refused, the default and
// the advertised values keep their answers. CPU only.
#include "models/museglimmer/adapter.hpp"

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <memory>
#include <optional>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

}  // namespace

int main() {
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    if (!a) {
        std::printf("FAIL no museglimmer adapter\n");
        return 1;
    }
    // The advertised values are untouched, and the server's list carries no QuarkKV.
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 4, "the advertised --kv list stays fp16, fp8, int8, nvfp4");
    for (const char* v : {"fp16", "fp8", "int8", "nvfp4"}) {
        program::CommonOptions o;
        o.kv = v;
        check(a->finish_flags(o) == std::nullopt, std::string("--kv ") + v + " passes the flag checks");
    }
    {
        program::CommonOptions o;
        o.kv = "bogus";
        check(a->finish_flags(o).has_value(), "an unknown --kv value is refused");
    }
    {
        program::CommonOptions o;
        o.kv = "quark";
        const std::optional<int> code = a->finish_flags(o);
#if defined(BASALT_KV_TEST)
        check(code == std::nullopt, "the test build's --kv quark passes the flag checks (the model refuses what it cannot run)");
#else
        check(code.has_value(), "a release build refuses --kv quark like any unknown value");
#endif
    }
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
