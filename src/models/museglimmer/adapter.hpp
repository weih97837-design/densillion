// src/models/museglimmer/adapter.hpp - the Muse Glimmer adapter contract: the factory the engine's model registry calls,
// and the --spec a start takes by its slots. adapter.cpp holds what the model says about its tokenizer, tool grammar,
// caches and drafter.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::museglimmer {

/// The verify window a start of two or more slots takes when the command line gives no --spec: a round verifies every
/// slot's rows side by side, and a slot's whole 16-row block (with the lookup rows a lone window admits) would split the
/// slots into groups, where a lone slot's whole block pays for itself.
constexpr int kSharedSpec = 6;

/// The --spec a start of `slots` slots takes when the command line gives none: the drafter's block (its widest window)
/// alone, at most kSharedSpec beside other slots; 0 for a pack without a drafter. A --spec N is kept on any start.
constexpr int default_spec(int block, int slots) {
    return block > 0 && slots >= 2 ? (block < kSharedSpec ? block : kSharedSpec) : block;
}

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::museglimmer
