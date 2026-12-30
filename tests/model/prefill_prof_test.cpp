// tests/model/prefill_prof_test.cpp - Proposal 9 prefill profiling contract (CPU only): the opt-in
// parse, the snapshot cadence, per-rows buckets, category totals and the invariant that disjoint
// category spans never exceed the forward total.
#include "basalt/model/prefill_prof.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::model;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

bool has_line(const std::vector<std::string>& lines, const std::string& needle) {
    for (const auto& line : lines)
        if (line.find(needle) != std::string::npos) return true;
    return false;
}

}  // namespace

int main() {
    check(prefill_prof_parse("1"), "BASALT_PREFILL_PROF=1 enables");
    check(!prefill_prof_parse("0") && !prefill_prof_parse("") && !prefill_prof_parse(nullptr) &&
              !prefill_prof_parse("yes") && !prefill_prof_parse("2"),
          "anything but exactly \"1\" keeps profiling off");
    check(prefill_prof_every_from(nullptr) == 1 && prefill_prof_every_from("") == 1 &&
              prefill_prof_every_from("0") == 1 && prefill_prof_every_from("-3") == 1 &&
              prefill_prof_every_from("abc") == 1 && prefill_prof_every_from("2x") == 1,
          "bad cadence values fall back to 1");
    check(prefill_prof_every_from("3") == 3 && prefill_prof_every_from("1000000") == 1000000 &&
              prefill_prof_every_from("1000001") == 1,
          "cadence is used when a positive integer in range");
    check(prefill_prof_cat_count() == 11 && std::string(prefill_prof_cat_name(PrefillProfCat::kAttnQuarkStage)) ==
                                              "attn_quark_stage" &&
              std::string(prefill_prof_cat_name(PrefillProfCat::kGateUpFused)) == "gate_up_fused",
          "category names are the stable report spellings");

    PrefillProf p;
    check(p.categories_within_total() && p.call_count() == 0, "an empty accumulator is trivially within total");
    p.record_section(PrefillProfCat::kQgkv, 100, 4096);
    p.record_section(PrefillProfCat::kDown, 50, 4096);
    p.record_section(PrefillProfCat::kQgkv, 0, 4096);
    p.record_section(PrefillProfCat::kDown, 25, 2048);
    check(p.cat_sum() == 175, "zero-length sections are ignored, positive ones accumulate");
    check(p.record_total(200, 4096, 52) == 1 && p.record_total(100, 2048, 52) == 2, "totals count calls in order");
    check(p.total_us == 300 && p.layers == 104 && p.per_layer_us() == 2 &&
              p.cat_per_layer_us(PrefillProfCat::kQgkv) == 0 && p.gap_us() == 125,
          "per-layer averages divide by the covered layers, gap is total minus categories");
    check(p.categories_within_total(), "categories within the total are accepted");
    p.record_section(PrefillProfCat::kO, 200, 4096);
    check(!p.categories_within_total(), "categories exceeding the total are flagged");

    check(p.by_rows.count(2048) == 1 && p.by_rows.count(3072) == 0 && p.by_rows.count(4096) == 1,
          "rows buckets stay separate");
    check(p.by_rows[4096].total_us == 200 && p.by_rows[4096].cat_us[(int) PrefillProfCat::kQgkv] == 100 &&
              p.by_rows[2048].cat_us[(int) PrefillProfCat::kDown] == 25,
          "sections land in the bucket of their forward's rows");
    PrefillProfRowBucket bucket;
    bucket.record_total(0, 52);
    check(bucket.calls == 0, "a zero total is not a call");

    const auto lines = p.describe(false);
    check(!lines.empty() && lines[0].find("prefill-prof total flush=periodic calls=2") == 0,
          "describe starts with the total line");
    for (int i = 0; i < prefill_prof_cat_count(); ++i)
        check(has_line(lines, std::string("prefill-prof ") + prefill_prof_cat_name((PrefillProfCat) i) + " us="),
              "describe has one line per category");
    check(has_line(lines, "prefill-prof gap us=") && has_line(lines, "prefill-prof rows rows=4096") &&
              has_line(lines, "prefill-prof rows rows=2048") && !has_line(lines, "rows=3072"),
          "describe has the gap and one line per seen rows bucket");
    check(p.describe(true)[0].find("flush=final") != std::string::npos, "final snapshots are marked");

    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
