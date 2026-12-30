// tests/model/round_diag_test.cpp - Proposal 0 counters: parse, graph outcomes, beside wait/exec and
// wait-end reasons, draft row histogram and acceptance, prefill slice times, flush cadence. CPU only.
#include "basalt/model/round_diag.hpp"

#include <cstdio>
#include <string>

using namespace basalt::model;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

}  // namespace

int main() {
    check(round_diag_parse("1"), "BASALT_ROUND_DIAG=1 enables");
    check(!round_diag_parse("0") && !round_diag_parse("") && !round_diag_parse(nullptr) && !round_diag_parse("yes"),
          "anything but exactly \"1\" keeps the counters off");
    check(!round_diag_due(0) && !round_diag_due(255) && round_diag_due(256) && round_diag_due(512),
          "flush is due every 256 units, never at 0");
    check(std::string(beside_wait_end_name(BesideWaitEnd::kNeed)) == "need" &&
              std::string(beside_wait_end_name(BesideWaitEnd::kLowCredit)) == "low_credit" &&
              std::string(beside_wait_end_name(BesideWaitEnd::kBudget)) == "budget" &&
              std::string(beside_wait_end_name(BesideWaitEnd::kOther)) == "other",
          "wait-end reasons have stable names");

    RoundDiag d;
    d.record_graph(GraphOutcome::kHit);
    d.record_graph(GraphOutcome::kHit);
    d.record_graph(GraphOutcome::kFirst);
    d.record_graph(GraphOutcome::kSecondCapture);
    d.record_graph(GraphOutcome::kHeld);
    d.record_graph(GraphOutcome::kGraphless);
    d.record_graph(GraphOutcome::kDirect);
    check(d.load(d.graph_windows) == 7 && d.load(d.graph_hit) == 2 && d.load(d.graph_first) == 1 &&
              d.load(d.graph_second_capture) == 1 && d.load(d.graph_held) == 1 && d.load(d.graph_graphless) == 1 &&
              d.load(d.graph_direct) == 1,
          "all six graph outcomes count separately");

    check(d.record_beside_round(12000, 30000, BesideWaitEnd::kBudget) == 1, "first beside round is counted");
    d.record_beside_round(0, 20000, BesideWaitEnd::kNeed);
    d.record_beside_round(-5, 0, BesideWaitEnd::kLowCredit);
    check(d.load(d.beside_rounds) == 3 && d.load(d.beside_wait_us) == 12000 && d.load(d.beside_exec_us) == 50000 &&
              d.load(d.beside_wait_budget) == 1 && d.load(d.beside_wait_need) == 1 &&
              d.load(d.beside_wait_low_credit) == 1,
          "beside wait/exec accumulate only positive times, by wait-end reason");

    check(d.record_draft_round({1, 3, 5, 3}, {1, 2, 1, 3}) == 1, "first draft round is counted");
    check(d.load(d.draft_slots) == 4 && d.load(d.draft_accepted) == 7 && d.draft_hist[1].load() == 1 &&
              d.draft_hist[3].load() == 2 && d.draft_hist[5].load() == 1,
          "draft rows histogram and accepted tokens from one round");
    d.record_draft_round({0, 128, -1}, {0, 1, 4});
    check(d.load(d.draft_slots) == 5 && d.load(d.draft_accepted) == 12 && d.draft_hist[RoundDiag::kDraftRowsCap].load() == 1 &&
              d.draft_hist[0].load() == 0,
          "rows above the cap bucket at 64, non-positive rows are not slots, accepted still counts");

    d.record_prefill_slice_us(100);
    d.record_prefill_slice_us(300);
    d.record_prefill_slice_us(0);
    d.record_prefill_slice_us(-1);
    check(d.load(d.prefill_slices) == 2 && d.load(d.prefill_us_total) == 400 && d.load(d.prefill_us_max) == 300,
          "prefill slices count positive GPU times only, with total and max");

    const std::string text = d.describe();
    check(text.find("graph_windows=7") != std::string::npos && text.find("hit=2") != std::string::npos &&
              text.find("wait_budget=1") != std::string::npos && text.find("draft_hist") != std::string::npos &&
              text.find(" 3:2") != std::string::npos && text.find("prefill_us_max=300") != std::string::npos,
          "describe() carries every domain in one snapshot");
    std::printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
