#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// --kv quark: QuarkKV, the trellis-coded K/V (kv_seal.hpp).
inline bool kv_is_quark(const std::string& kv) { return kv == "quark"; }

// The --kv a build takes: a release has QuarkKV alone; a test build (DENSILLION_KV_TEST, the pre-releases) also takes
// the formats it is measured against.
inline bool kv_accepted(const std::string& kv, bool test_build) {
    if (kv_is_quark(kv)) return true;
    return test_build && (kv == "fp16" || kv == "int8" || kv == "nvfp4" || kv == "k8v4" || kv == "k8v5");
}

// Measurements only (a test build): BASALT_QUARK_BITS=kKvV (K and V from 2 to 4) codes --kv quark at other widths.  The format
// (seal_codec.hpp: key bits << 4 | value bits), 0x32 when `text` is null or empty, -1 for anything else.
inline int kv_quark_format(const char* text) {
    if (text == nullptr || *text == '\0') return 0x32;
    const std::string t = text;
    if (t.size() != 4 || t[0] != 'k' || t[2] != 'v' || t[1] < '2' || t[1] > '4' || t[3] < '2' || t[3] > '4') return -1;
    return (t[1] - '0') << 4 | (t[3] - '0');
}

// Batch windows (several slots' rows in one window) run on INT8, K8V5 and NVFP4 K/V (resident or streamed;
// NVFP4 uses segment attention mode 6, the rotated batch tail), on resident FP16 with the FP16 segment K/V
// append, and on QuarkKV (the fused FP16 append, rotated, and the mode-8 chunks, kQsaKvModeSeal). The other formats (K8V4, streamed
// FP16) have no segment kernels: their slots take turns on the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || kv == "nvfp4" || kv_is_quark(kv) || (kv == "fp16" && kv_resident == 0);
}

// Why requested batch slots cannot run and fall back to solo (one request at a time), or nullptr when slots stay on.
// A layer split does not enter per-slot solo windows (Engine::solo_enter), so a KV format without batch kernels
// cannot take turns across allocated slot sessions and falls back to solo (o.batch = 0) instead of failing at the
// first window.
inline const char* batch_slots_off_reason(bool serve, int batch, bool split_same, bool multi_gpu,
                                          const std::string& kv, int kv_resident) {
    if (!serve) return "it needs --serve";
    if (batch < 1) return "it needs 1 or more slots";
    if (split_same) return "it needs each stage of a layer split on its own GPU";
    if (multi_gpu && !kv_has_batch_kernels(kv, kv_resident))
        return "a layer split needs a K/V format with batch kernels (running one request at a time)";
    return nullptr;
}

}  // namespace basalt::models::qwen4exp::cli
