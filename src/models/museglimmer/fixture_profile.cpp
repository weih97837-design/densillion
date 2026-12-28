// src/models/museglimmer/fixture_profile.cpp - the local 32-layer Muse Glimmer scheduling fixture's profile, whole.
//
// The fixture is the release's 52-layer Muse Glimmer with eight groups of four layers kept (0, 1, 3, 5, 6, 8, 9, 12:
// layers 0-3, 4-7, 12-15, 20-23, 24-27, 32-35, 36-39, 48-51), their weights renumbered 0..31, and the release's DFlash 2
// drafter as it is: its tensors copied byte for byte, its target layers taken through the same table, so 1, 13, 25, 37, 49
// become 1, 9, 17, 25, 29 (densillion-mixed-local-bench/make-pack.py, densillion-dflash-real-mixed/restore_fixture_meta.py;
// the pack glimmer32-dflash-local.basalt, sha256 f1402c27...). The drafter reads the residual after the layers that hold
// the release's tap layers' weights. On 2026-12-23 that pack, with those taps compiled into a test executable, drafted
// and had 81-93% of its drafts accepted by this same target; the release's drafter was trained on the release, so that
// is a local measurement of one build, not the drafter's quality on this target.
//
// Only a build with BASALT_MUSEGLIMMER_TEST_FIXTURE=1 opens the fixture (open_pack), and only when every field the loader
// and the gather read of it is this profile's: a pack that shares its taps but not its layers, width, heads, vocabulary or
// drafter is not it, and is refused by name. A formal build does not open it at all. The gather reads DraftGeometry::tap,
// the admitted targets, so what it gathers is what this function checked.
#include "models/museglimmer/pack.hpp"

#include <vector>

namespace basalt::models::museglimmer {
namespace {

template <class T>
bool is(std::string& why, const char* field, const T& got, const T& want) {
    if (got == want) return true;
    why = std::string("its ") + field + " is not the fixture's";
    return false;
}

}  // namespace

bool fixture_profile(const Geometry& g, std::string& why) {
#if defined(BASALT_MUSEGLIMMER_TEST_FIXTURE)
    const DraftGeometry& d = g.draft;
    // the fixture's pattern as packed: every fourth layer (3, 7, 11, ...) a global layer, the rest window layers
    std::vector<bool> swa;
    for (int l = 0; l < 32; ++l) swa.push_back(l % 4 != 3);
    const std::vector<int> taps = {1, 9, 17, 25, 29};
    // the text model: as the release's, 32 layers of it
    if (!is(why, "block_count", g.n_layers, 32)) return false;
    if (!is(why, "attention.sliding_window_pattern", g.swa, swa)) return false;
    if (!is(why, "embedding_length", g.n_embd, 6656) || !is(why, "feed_forward_length", g.n_ff, 19968)) return false;
    if (!is(why, "attention.head_count", g.n_head, 32) || !is(why, "attention.head_count_kv", g.n_kv, 2) ||
        !is(why, "attention.key_length", g.hd, 128) || !is(why, "attention.sliding_window", g.window, 2048))
        return false;
    if (!is(why, "tokenizer.ggml.tokens", g.n_vocab, 202048)) return false;
    // the drafter: the release's shape, the fixture's taps
    if (!is(why, "dflash.target_layers", d.targets, taps)) return false;
    if (!is(why, "dflash.block_count", d.layers, 5) || !is(why, "dflash.block_size", d.block, 16) ||
        !is(why, "dflash.mask_token_id", d.mask_id, 201818))
        return false;
    if (!is(why, "dflash.conv_kernel", d.conv_kernel, 2) || !is(why, "dflash.conv_group", d.conv_group, 16) ||
        !is(why, "dflash.selector_rank", d.rank, 256) || !is(why, "dflash.selector_top_k", d.top_k, 16) ||
        !is(why, "dflash.sliding_window", d.window, 2048))
        return false;
    if (!is(why, "dflash.attention.head_count", d.n_head, 32) || !is(why, "dflash.attention.head_count_kv", d.n_kv, 8) ||
        !is(why, "dflash.attention.key_length", d.hd, 128) || !is(why, "dflash.feed_forward_length", d.n_ff, 19968))
        return false;
    return true;
#else
    (void) g;
    why = "this build does not run it (BASALT_MUSEGLIMMER_TEST_FIXTURE is off)";
    return false;
#endif
}

}  // namespace basalt::models::museglimmer
