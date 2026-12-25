// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section.
#include "models/museglimmer/pack.hpp"

#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/pack_json.hpp"

#include <cstring>
#include <fstream>
#include <memory>

namespace basalt::models::museglimmer {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

// A GGUF tensor table as the loader's map: offsets become absolute file offsets, bytes from the ggml block geometry.
bool gguf_tensors(const GgufFile& gf, const std::string& path, std::map<std::string, TensorRef>& out, std::string& err) {
    for (const TensorInfo& t : gf.tensors()) {
        int elems = 0, block = 0;
        if (!block_geometry(t.type, elems, block)) {
            err = path + ": tensor " + t.name + " has a type this build does not know (" + std::to_string(t.type) + ")";
            return false;
        }
        const uint64_t n = t.elements();
        if (n % (uint64_t) elems) {
            err = path + ": tensor " + t.name + " is not a whole number of blocks";
            return false;
        }
        TensorRef r;
        r.name = t.name;
        r.type = (int) t.type;
        r.shape = t.shape;
        r.offset = gf.data_start() + t.offset;
        r.bytes = n / (uint64_t) elems * (uint64_t) block;
        out.emplace(t.name, std::move(r));
    }
    return true;
}

const MetaValue* gmeta(const GgufFile& gf, const char* key) { return gf.get(key); }

bool gnum(const GgufFile& gf, const char* key, double& out) {
    const MetaValue* v = gmeta(gf, key);
    if (!v || !v->is_num()) return false;
    out = v->num();
    return true;
}

bool open_gguf_pack(const std::string& path, Pack& p, std::string& err) {
    std::unique_ptr<GgufFile> gf;
    try {
        gf = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    const MetaValue* arch = gmeta(*gf, "general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "muse-glimmer") {
        err = path + ": not a Muse Glimmer GGUF";
        return false;
    }
    Geometry& g = p.geo;
    double v = 0;
    auto need = [&](const char* key, double& out) {
        if (gnum(*gf, key, out)) return true;
        err = path + ": GGUF lacks " + key;
        return false;
    };
    if (!need("muse-glimmer.block_count", v)) return false;
    g.n_layers = (int) v;
    if (!need("muse-glimmer.embedding_length", v)) return false;
    g.n_embd = (int) v;
    if (!need("muse-glimmer.feed_forward_length", v)) return false;
    g.n_ff = (int) v;
    if (!need("muse-glimmer.attention.head_count", v)) return false;
    g.n_head = (int) v;
    if (!need("muse-glimmer.attention.head_count_kv", v)) return false;
    g.n_kv = (int) v;
    if (!need("muse-glimmer.attention.key_length", v)) return false;
    g.hd = (int) v;
    if (!need("muse-glimmer.attention.sliding_window", v)) return false;
    g.window = (int) v;
    if (!need("muse-glimmer.attention.layer_norm_rms_epsilon", v)) return false;
    g.rms_eps = (float) v;
    g.post_eps = 1e-8f;   // the config's post_attention_layernorm eps; the GGUF writer does not store it
    if (!need("muse-glimmer.rope.freq_base", v)) return false;
    g.rope_base = (float) v;
    if (!need("muse-glimmer.final_logit_softcapping", v)) return false;
    g.softcap = (float) v;
    if (!need("muse-glimmer.logit_scale", v)) return false;
    g.out_mult = (float) v;
    if (!need("muse-glimmer.context_length", v)) return false;
    g.context_length = (int64_t) v;
    g.image_token = -1;
    const MetaValue* pat = gmeta(*gf, "muse-glimmer.attention.sliding_window_pattern");
    if (!pat || pat->type != MetaType::ARRAY || (int) pat->count != g.n_layers) {
        err = path + ": GGUF lacks the sliding-window pattern";
        return false;
    }
    g.swa.clear();
    for (uint64_t i = 0; i < pat->count; ++i) g.swa.push_back(i < pat->items.size() ? pat->items[(size_t) i].u != 0 : false);
    const MetaValue* tok = gmeta(*gf, "tokenizer.ggml.tokens");
    if (!tok || tok->type != MetaType::ARRAY || tok->count == 0) {
        err = path + ": GGUF lacks tokenizer.ggml.tokens";
        return false;
    }
    g.n_vocab = (int) tok->count;
    // the query norm is a learned per-channel constant (3.87); the engine folds it into q_scale as the native pack does
    const TensorInfo* qn = gf->find("blk.0.attn_q_norm.weight");
    if (!qn || qn->type != 0 || qn->elements() != (uint64_t) g.hd) {
        err = path + ": GGUF lacks blk.0.attn_q_norm.weight";
        return false;
    }
    const float* qnf = reinterpret_cast<const float*>(gf->tensor_data(*qn));
    for (int64_t i = 1; i < g.hd; ++i)
        if (qnf[i] != qnf[0]) {
            err = path + ": GGUF attn_q_norm is not a constant; this build folds only a constant query norm";
            return false;
        }
    g.q_scale = qnf[0];
    if (g.n_layers <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 || g.softcap <= 0.f || g.rms_eps <= 0.f ||
        g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads ||
        g.n_head / g.n_kv > kMaxGroup || (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256 ||
        g.softcap <= 0.f) {
        err = path + ": a Muse Glimmer GGUF geometry this engine does not run";
        return false;
    }
    g.draft = DraftGeometry{};
    p.tensors.clear();
    if (!gguf_tensors(*gf, path, p.tensors, err)) return false;
    for (const char* name : {"token_embd.weight", "output.weight", "output_norm.weight"})
        if (!p.find(name)) {
            err = path + ": GGUF lacks " + name;
            return false;
        }
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight",
                              "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_norm.weight", "post_attention_norm.weight",
                              "ffn_norm.weight", "post_ffw_norm.weight"})
            if (!p.find(b + s)) {
                err = path + ": GGUF lacks " + b + s;
                return false;
            }
    }
    p.gguf = true;
    return true;
}

}  // namespace

bool open_drafter_gguf(const std::string& path, DraftGeometry& d, std::map<std::string, TensorRef>& tensors, std::string& err) {
    std::unique_ptr<GgufFile> gf;
    try {
        gf = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    const MetaValue* arch = gmeta(*gf, "general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "dflash") {
        err = path + ": not a DFlash 2 drafter GGUF";
        return false;
    }
    double v = 0;
    auto need = [&](const char* key, double& out) {
        if (gnum(*gf, key, out)) return true;
        err = path + ": GGUF lacks " + key;
        return false;
    };
    if (!need("dflash.block_count", v)) return false;
    d.layers = (int) v;
    if (!need("dflash.block_size", v)) return false;
    d.block = (int) v;
    if (!need("dflash.feed_forward_length", v)) return false;
    d.n_ff = (int) v;
    if (!need("dflash.attention.head_count", v)) return false;
    d.n_head = (int) v;
    if (!need("dflash.attention.head_count_kv", v)) return false;
    d.n_kv = (int) v;
    if (!need("dflash.attention.key_length", v)) return false;
    d.hd = (int) v;
    if (!need("dflash.attention.sliding_window", v)) return false;
    d.window = (int) v;
    if (!need("dflash.conv_kernel_size", v)) return false;
    d.conv_kernel = (int) v;
    if (!need("dflash.conv_group_size", v)) return false;
    d.conv_group = (int) v;
    if (!need("dflash.selector_rank", v)) return false;
    d.rank = (int) v;
    if (!need("dflash.selector_top_k", v)) return false;
    d.top_k = (int) v;
    if (!need("dflash.attention.layer_norm_rms_epsilon", v)) return false;
    d.eps = (float) v;
    if (!need("dflash.rope.freq_base", v)) return false;
    d.rope_base = (float) v;
    const MetaValue* mask = gmeta(*gf, "tokenizer.ggml.mask_token_id");
    if (!mask || !mask->is_num()) {
        err = path + ": GGUF lacks tokenizer.ggml.mask_token_id";
        return false;
    }
    d.mask_id = (int) mask->num();
    const MetaValue* tl = gmeta(*gf, "dflash.target_layers");
    if (!tl || tl->type != MetaType::ARRAY || tl->count != (uint64_t) kTaps) {
        err = path + ": GGUF lacks dflash.target_layers";
        return false;
    }
    d.targets.clear();
    for (uint64_t i = 0; i < tl->count; ++i) d.targets.push_back((int) tl->items[(size_t) i].num() - 1);   // GGUF stores 1-based
    if (d.layers < 1 || d.block < 2 || d.block > 64 || d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv || d.rank % 32 ||
        d.rank < 32 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f || d.conv_kernel != 2 ||
        d.conv_group < 1)
        err = path + ": a DFlash 2 drafter GGUF this engine does not run";
    if (!err.empty()) return false;
    tensors.clear();
    return gguf_tensors(*gf, path, tensors, err);
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    {
        std::ifstream magic(path, std::ios::binary);
        char m[4] = {};
        if (magic.read(m, 4) && std::memcmp(m, "GGUF", 4) == 0) return open_gguf_pack(path, p, err);
    }
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "museglimmer") {
        err = path + ": not a museglimmer pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("museglimmer." + s);
        if (!j && missing.empty()) missing = "museglimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.swa = bools(k("attention.sliding_window_pattern"));
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = (float) num("attention.post_norm_epsilon");
    g.q_scale = (float) num("attention.q_scale");
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("output_multiplier");
    g.softcap = (float) num("final_logit_softcapping");
    g.image_token = (int) num("image_token_id");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 || g.window <= 0 ||
        g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = path + ": meta.gguf_kv's museglimmer geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads || g.n_head / g.n_kv > kMaxGroup ||
        (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) || (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run (heads of 128, at most " +
              std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) + " per key head)";
        return false;
    }
    if (kv->get("museglimmer.dflash.block_count")) {   // the drafter (tools/convert/checkpoint_museglimmer_drafter.py)
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count");
        d.block = (int) num("dflash.block_size");
        d.mask_id = (int) num("dflash.mask_token_id");
        d.targets = ints(k("dflash.target_layers"));
        d.conv_kernel = (int) num("dflash.conv_kernel");
        d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank");
        d.top_k = (int) num("dflash.selector_top_k");
        d.window = (int) num("dflash.sliding_window");
        d.n_head = (int) num("dflash.attention.head_count");
        d.n_kv = (int) num("dflash.attention.head_count_kv");
        d.hd = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length");
        d.rope_base = (float) num("dflash.rope.freq_base");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon");
        if (!missing.empty()) {
            err = path + ": meta.gguf_kv lacks " + missing;
            return false;
        }
        bool targets_ok = (int) d.targets.size() == kTaps;
        for (int j = 0; targets_ok && j < kTaps; ++j)
            targets_ok = d.targets[(size_t) j] >= 0 && d.targets[(size_t) j] < g.n_layers &&
                         (j == 0 || d.targets[(size_t) j] > d.targets[(size_t) j - 1]);
        if (d.layers < 1 || d.block < 2 || d.block > kRows || d.mask_id < 0 || d.mask_id >= g.n_vocab || !targets_ok ||
            d.conv_kernel != 2 || d.conv_group < 1 || g.n_embd % d.conv_group || d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv ||
            d.rank % 32 || d.rank < 32 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f) {
            err = path + ": a Muse Glimmer drafter this engine does not run (5 rising target layers, heads of 128, two-tap "
                  "convolutions, blocks of at most " + std::to_string(kRows) + " rows)";
            return false;
        }
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace basalt::models::museglimmer
