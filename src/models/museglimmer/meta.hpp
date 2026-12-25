// src/models/museglimmer/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::museglimmer {

inline constexpr const char* kArch = "museglimmer";
inline constexpr const char* kGgufArch = "muse-glimmer";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline bool gguf_arch(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    return arch && arch->type == MetaType::STRING && arch->s == kGgufArch;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->type == MetaType::STRING && arch->s == kGgufArch) {
        // a Muse Glimmer GGUF (llama.cpp's keys)
        for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.sliding_window",
                              "feed_forward_length"}) {
            const MetaValue* v = g.get(std::string(kGgufArch) + "." + k);
            if (!v || !v->is_num() || v->num() <= 0) return std::string("missing or zero ") + kGgufArch + "." + k;
        }
        return {};
    }
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    for (const char* k : {"block_count", "embedding_length", "attention.head_count", "attention.sliding_window",
                          "feed_forward_length"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    auto num = [&](const char* suffix) -> int64_t {
        const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);
        return v && v->is_num() ? (int64_t) v->num() : 0;
    };
    if (gguf_arch(g)) {
        d.n_layers = num("block_count");
        d.n_embd = num("embedding_length");
        d.context_length = num("context_length");
    } else {
        d.n_layers = (int64_t) key_u(g, "block_count");
        d.n_embd = (int64_t) key_u(g, "embedding_length");
        d.context_length = (int64_t) key_u(g, "context_length");
    }
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

}  // namespace basalt::models::museglimmer
