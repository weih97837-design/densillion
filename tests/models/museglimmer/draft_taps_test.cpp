// tests/models/museglimmer/draft_taps_test.cpp - the DFlash 2 drafter's taps as the loader admits them and the gather reads
// them, on synthetic packs of both shapes, with no external pack or device.
//
// A formal build (the default) opens the release's taps 1, 13, 25, 37, 49 alone, every one a layer of the pack, and
// refuses the local 32-layer scheduling fixture by name. A build with BASALT_MUSEGLIMMER_TEST_FIXTURE=1 opens the fixture
// too, and only whole: its taps 1, 9, 17, 25, 29 with its 32 layers, their window pattern, the text model's width and
// heads, the vocabulary and the drafter's shape; a pack that carries those taps without the rest is refused like any
// other. In both builds the geometry hands the gather (DraftGeometry::tap, tap_after) exactly the taps open_pack
// checked, so that what is gathered is what was admitted. A real pack given as argument or in BASALT_MUSEGLIMMER_PACK
// is opened on top of that and its taps reported.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {
int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-mg-draft-taps-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Sec {
    std::string name;
    std::string data;
};

/// Writes a model file with the given sections, each at a multiple of kSectionAlign (as tests/core/model_file_test.cpp).
std::string write_model(const fs::path& path, const std::vector<Sec>& secs) {
    std::vector<char> file((size_t) core::kHeaderBytes, 0);
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, 8);
    h.version = core::kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        core::SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// A Muse Glimmer pack's meta with a DFlash 2 drafter: the release's text geometry over `layers` layers, `swa` as their
/// window pattern (empty: every fourth a global layer, the release's), and the drafter `d` (a release-shaped drafter with
/// the given taps when its fields are left at 0). An NVFP4 pack's tensor table (one dummy matrix), so open_pack reads a
/// pack's and not a bare meta.
std::string build_meta(int layers, std::vector<bool> swa, int n_embd, int n_vocab, mg::DraftGeometry d) {
    if (swa.empty())
        for (int l = 0; l < layers; ++l) swa.push_back(l % 4 != 3);
    if (!d.layers) d.layers = 5;
    if (!d.block) d.block = 16;
    if (!d.mask_id) d.mask_id = 1;   // below every vocabulary here
    if (!d.conv_kernel) d.conv_kernel = 2;
    if (!d.conv_group) d.conv_group = 16;
    if (!d.rank) d.rank = 256;
    if (!d.top_k) d.top_k = 16;
    if (!d.window) d.window = 2048;
    if (!d.n_head) d.n_head = 32;
    if (!d.n_kv) d.n_kv = 8;
    if (!d.hd) d.hd = 128;
    if (!d.n_ff) d.n_ff = 19968;
    if (!d.rope_base) d.rope_base = 500000.f;
    if (d.eps <= 0.f) d.eps = 1e-5f;
    std::string s = R"({"format":"basalt","arch":"museglimmer","gguf_kv":{)";
    s += "\"museglimmer.block_count\":" + std::to_string(layers) + ",\"museglimmer.embedding_length\":" + std::to_string(n_embd) +
         ",\"museglimmer.feed_forward_length\":19968,\"museglimmer.attention.head_count\":32,\"museglimmer.attention.head_count_kv\":2,"
         "\"museglimmer.attention.key_length\":128,\"museglimmer.attention.sliding_window\":2048,"
         "\"museglimmer.attention.sliding_window_pattern\":[";
    for (size_t i = 0; i < swa.size(); ++i) s += (i ? "," : "") + std::string(swa[i] ? "true" : "false");
    s += "],\"museglimmer.attention.layer_norm_rms_epsilon\":1e-05,\"museglimmer.attention.post_norm_epsilon\":1e-08,"
         "\"museglimmer.attention.q_scale\":3.87,\"museglimmer.rope.freq_base\":500000.0,\"museglimmer.output_multiplier\":0.196,"
         "\"museglimmer.final_logit_softcapping\":20.0,\"museglimmer.image_token_id\":200092,\"museglimmer.context_length\":1048576,"
         "\"tokenizer.ggml.tokens\":[";
    for (int i = 0; i < n_vocab; ++i) {
        if (i) s += ",";
        s += "\"t" + std::to_string(i) + "\"";
    }
    s += "],";
    const char* df = "\"museglimmer.dflash.";
    s += std::string(df) + "block_count\":" + std::to_string(d.layers) + "," + df + "block_size\":" + std::to_string(d.block) + "," +
         df + "mask_token_id\":" + std::to_string(d.mask_id) + "," + df + "target_layers\":[";
    for (size_t j = 0; j < d.targets.size(); ++j) s += (j ? "," : "") + std::to_string(d.targets[j]);
    s += "]," + std::string(df) + "conv_kernel\":" + std::to_string(d.conv_kernel) + "," + df + "conv_group\":" +
         std::to_string(d.conv_group) + "," + df + "selector_rank\":" + std::to_string(d.rank) + "," + df +
         "selector_top_k\":" + std::to_string(d.top_k) + "," + df + "sliding_window\":" + std::to_string(d.window) + "," + df +
         "attention.head_count\":" + std::to_string(d.n_head) + "," + df + "attention.head_count_kv\":" + std::to_string(d.n_kv) +
         "," + df + "attention.key_length\":" + std::to_string(d.hd) + "," + df + "feed_forward_length\":" +
         std::to_string(d.n_ff) + "," + df + "rope.freq_base\":" + std::to_string(d.rope_base) + "," + df +
         "attention.layer_norm_rms_epsilon\":1e-05},\"tensors\":{\"blk.0.attn_output.weight\":{\"type_id\":45,\"shape\":[6656,4096],"
         "\"bytes\":17825792,\"offset\":0}}}";
    return s;
}

/// A drafter with the given taps; the rest the release's shape.
mg::DraftGeometry drafter(std::vector<int> taps) {
    mg::DraftGeometry d;
    d.targets = std::move(taps);
    return d;
}

const std::vector<int> kRelease{1, 13, 25, 37, 49}, kFixture{1, 9, 17, 25, 29};
constexpr int kFixtureVocab = 202048, kFixtureMask = 201818;   // the fixture's vocabulary and mask token

struct Scenario {
    const char* what;
    int layers, n_embd, n_vocab;
    std::vector<bool> swa;        // empty: every fourth a global layer
    mg::DraftGeometry d;
    bool release_ok;              // a formal build opens it
    bool fixture_ok;              // a build with BASALT_MUSEGLIMMER_TEST_FIXTURE opens it
    std::vector<int> taps;        // the taps the geometry hands the gather (either build that opens it)
    const char* refused_because;  // what a refusal's error says (null: not checked)
};
}  // namespace

int main(int argc, char** argv) {
    // the gather's view of a drafter: tap j is targets[j], tap_after asks the same table
    {
        mg::DraftGeometry d = drafter(kFixture);
        check(d.targets.size() == mg::kTaps && d.tap(0) == 1 && d.tap(1) == 9 && d.tap(4) == 29, "tap j reads targets[j]");
        check(d.tap_after(9) && d.tap_after(29) && !d.tap_after(13) && !d.tap_after(37), "tap_after asks the admitted taps");
        d = drafter(kRelease);
        check(d.tap_after(13) && d.tap_after(49) && !d.tap_after(9), "the release's tap_after");
        d.targets.clear();
        check(!d.tap_after(0) && !d.tap_after(49), "no drafter: no tap follows any layer");
    }

    TempDir tmp;
    // a 40-layer pack that names the release's taps: layer 49 is not one of its layers, so tap 4 would never fire
    std::vector<bool> all_window(32, true);
    mg::DraftGeometry small_d = drafter(kFixture);
    small_d.n_head = 16;
    mg::DraftGeometry short_block = drafter(kFixture);
    short_block.block = 8;
    mg::DraftGeometry hd64 = drafter(kFixture);
    hd64.hd = 64;
    mg::DraftGeometry conv3 = drafter(kFixture);
    conv3.conv_kernel = 3;
    mg::DraftGeometry mask_oob = drafter(kFixture);
    mask_oob.mask_id = kFixtureVocab;
    mg::DraftGeometry release_hd64 = drafter(kRelease);
    release_hd64.hd = 64;
    mg::DraftGeometry fixture_its = drafter(kFixture);   // the fixture's every field, its mask token included
    fixture_its.mask_id = kFixtureMask;
    const char* const kNotFixture = "nor the 32-layer test fixture";   // both builds, of every pack whose taps are not the release's
    const Scenario scenarios[] = {
        // opened by both builds: the release's pack
        {"the release: 52 layers, taps 1, 13, 25, 37, 49", 52, 6656, 256, {}, drafter(kRelease), true, true, kRelease, nullptr},
        // the fixture: a formal build refuses it by name, a test-fixture build opens it and hands its taps to the gather
        {"the 32-layer fixture: taps 1, 9, 17, 25, 29, mask token 201818", 32, 6656, kFixtureVocab, {}, fixture_its, false, true,
         kFixture, "nor the 32-layer test fixture: this build does not run it"},
        // refused by both: the taps of one on the layers of the other, or no layer's
        {"the fixture's taps on 52 layers", 52, 6656, kFixtureVocab, {}, drafter(kFixture), false, false, {}, kNotFixture},
        {"the release's taps on 32 layers (37 and 49 are not its layers)", 32, 6656, kFixtureVocab, {}, drafter(kRelease), false, false, {},
         "is not one of this pack's 32 layers"},
        {"the release's taps on 40 layers (49 is not its layers)", 40, 6656, 256, {}, drafter(kRelease), false, false, {},
         "is not one of this pack's 40 layers"},
        {"the fixture's taps on 30 layers (in range, not the fixture)", 30, 6656, kFixtureVocab, {}, drafter(kFixture), false, false, {}, kNotFixture},
        // refused by both: the fixture's taps without the fixture
        {"the fixture's profile with mask token 1", 32, 6656, kFixtureVocab, {}, drafter(kFixture), false, false, {}, kNotFixture},
        {"one tap off: 1, 9, 17, 25, 28", 32, 6656, kFixtureVocab, {}, drafter({1, 9, 17, 25, 28}), false, false, {}, kNotFixture},
        {"the taps falling: 1, 9, 25, 17, 29", 32, 6656, kFixtureVocab, {}, drafter({1, 9, 25, 17, 29}), false, false, {}, kNotFixture},
        {"four taps", 32, 6656, kFixtureVocab, {}, drafter({1, 9, 17, 25}), false, false, {}, kNotFixture},
        {"six taps", 32, 6656, kFixtureVocab, {}, drafter({1, 9, 17, 25, 29, 31}), false, false, {}, kNotFixture},
        {"a tap below zero", 32, 6656, kFixtureVocab, {}, drafter({-1, 9, 17, 25, 29}), false, false, {}, kNotFixture},
        {"a 6400-wide text model", 32, 6400, kFixtureVocab, {}, drafter(kFixture), false, false, {}, kNotFixture},
        {"a vocabulary of 202047", 32, 6656, kFixtureVocab - 1, {}, drafter(kFixture), false, false, {}, kNotFixture},
        {"every layer a window layer", 32, 6656, kFixtureVocab, all_window, drafter(kFixture), false, false, {}, kNotFixture},
        {"a drafter of 16 query heads", 32, 6656, kFixtureVocab, {}, small_d, false, false, {}, kNotFixture},
        {"a drafter of blocks of 8", 32, 6656, kFixtureVocab, {}, short_block, false, false, {}, kNotFixture},
        {"a drafter of heads of 64", 32, 6656, kFixtureVocab, {}, hd64, false, false, {}, kNotFixture},
        {"a drafter of three-tap convolutions", 32, 6656, kFixtureVocab, {}, conv3, false, false, {}, kNotFixture},
        {"a drafter whose mask token is the vocabulary's size", 32, 6656, kFixtureVocab, {}, mask_oob, false, false, {}, kNotFixture},
        // refused by both on the drafter's shape, the release's taps notwithstanding
        {"the release's taps with a drafter of heads of 64", 52, 6656, 256, {}, release_hd64, false, false, {}, "heads of 128"},
    };
    for (size_t si = 0; si < sizeof scenarios / sizeof scenarios[0]; ++si) {
        const Scenario& sc = scenarios[si];
        const std::string path = write_model(tmp.path / ("taps_" + std::to_string(si) + ".basalt"),
                                             {{"meta", build_meta(sc.layers, sc.swa, sc.n_embd, sc.n_vocab, sc.d)},
                                              {"gguf", std::string(256, '\0')}});
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(path, p, err);
#if defined(BASALT_MUSEGLIMMER_TEST_FIXTURE)
        const bool want = sc.fixture_ok;
#else
        const bool want = sc.release_ok;
#endif
        check(ok == want, sc.what);
        if (ok) {
            check(p.geo.n_layers == sc.layers && p.geo.draft.targets == sc.taps, sc.what);
            for (int j = 0; j < mg::kTaps; ++j)
                check(p.geo.draft.tap(j) == sc.taps[(size_t) j] && p.geo.draft.tap(j) >= 0 && p.geo.draft.tap(j) < p.geo.n_layers,
                      "every admitted tap a layer of its pack, as the gather reads it");
            check(p.geo.draft.tap_after(sc.taps.front()) && p.geo.draft.tap_after(sc.taps.back()) &&
                      !p.geo.draft.tap_after(sc.taps.front() + 1),
                  "tap_after over the admitted taps");
            std::printf("  opened: %s; taps %d, %d, %d, %d, %d\n", sc.what, p.geo.draft.tap(0), p.geo.draft.tap(1),
                        p.geo.draft.tap(2), p.geo.draft.tap(3), p.geo.draft.tap(4));
        } else {
            check(!err.empty(), "the refusal carries an error");
            if (sc.refused_because) check(err.find(sc.refused_because) != std::string::npos, sc.what);
            if (!err.empty()) std::printf("  refused: %s\n    %s\n", sc.what, err.c_str());
        }
    }
    // the formal build's constant is the release's, and nothing else is compiled in as a tap set
    check(std::vector<int>(mg::kTapLayers, mg::kTapLayers + mg::kTaps) == kRelease, "kTapLayers is the release's 1, 13, 25, 37, 49");

    // the prompt path's products' bf16 rows, counted where every fit sees them (drafter_card_bytes): the five
    // feature-projection blocks and every draft layer's k and v as bf16 rows, one cudaMalloc each
    {
        const std::string path = write_model(tmp.path / "products_bf.basalt",
                                             {{"meta", build_meta(52, {}, 6656, 256, drafter(kRelease))},
                                              {"gguf", std::string(256, '\0')}});
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(path, p, err);
        check(ok, "the release-shaped pack opens for the products' bf16 count");
        if (ok) {
            const int64_t E = p.geo.n_embd, kd = (int64_t) p.geo.draft.n_kv * p.geo.draft.hd;
            uint64_t want = 0;
            for (int j = 0; j < mg::kTaps; ++j) want += basalt::core::cuda_malloc_bytes((uint64_t) E * E * 2);
            want += (uint64_t) p.geo.draft.layers * 2 * basalt::core::cuda_malloc_bytes((uint64_t) kd * E * 2);
            check(mg::drafter_card_bytes(p) == want,
                  "drafter_card_bytes counts the products' bf16 rows (none of the drafter's planes are stored here)");
            check(mg::drafter_bf16_bytes(p) == want, "drafter_bf16_bytes is the products' bf16 rows alone");
        }
    }

    // a real pack, when one is given (argument or BASALT_MUSEGLIMMER_PACK): opened or refused as above, its taps reported
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(pack, p, err);
        if (ok) {
            std::printf("real pack: %d layers, drafter %d layers of blocks of %d, taps", p.geo.n_layers, p.geo.draft.layers,
                        p.geo.draft.block);
            for (int t : p.geo.draft.targets) std::printf(" %d", t);
            std::printf("\n");
        } else {
            std::printf("real pack refused: %s\n", err.c_str());
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
