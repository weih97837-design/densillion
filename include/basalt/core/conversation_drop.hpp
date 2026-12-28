// include/basalt/core/conversation_drop.hpp - why the RAM tier destroyed a parked conversation.
#pragma once

namespace basalt::core {

enum class ConversationDrop { Count, Budget, HostRam, Replaced, Value, Unpriced };

/// The end of "dropped ... conversation of N tokens (M MiB): ".
inline const char* conversation_drop_text(ConversationDrop cause) {
    switch (cause) {
        case ConversationDrop::Count: return "the tier is at its conversation count";
        case ConversationDrop::Budget: return "the tier is at its --conversation-cache-mib budget";
        case ConversationDrop::HostRam: return "the host is short of free RAM";
        case ConversationDrop::Replaced: return "no tier is on, and a newer one replaces it";
        case ConversationDrop::Value: return "the disk tier would take no quicker to read back than its tokens";
        case ConversationDrop::Unpriced: return "the cost of reading its tokens again is not known, so the disk tier was not asked";
    }
    return "unknown";
}

}  // namespace basalt::core
