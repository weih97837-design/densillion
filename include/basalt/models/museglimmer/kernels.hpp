// include/basalt/models/museglimmer/kernels.hpp - the Muse Glimmer kernels: the token embedding (an NVFP4 row and its
// weightless norm), the attention's per-head norms, rotary embedding and cache writes, attention over a sliding window's
// ring or a global layer's cells with the output gate, and the glue between the products (the post-sublayer norms and
// residuals, the SwiGLU of the prompt's MLP, the logits' multiplier and softcap).
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "basalt/model/batch_rows.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's or a batch's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows).
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kRows, kBatchRows); }
constexpr int kHeadDim = 128;      ///< every layer's head width
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

/// One attention layer's shape as the kernels see it.
struct LayerShape {
    int n_head = 0, n_kv = 0, hd = kHeadDim;
    int rot = 0;                        ///< rotated pairs: dims i and i + hd/2 for i < rot (0: a global layer, no rotation)
    int window = 0;                     ///< a sliding-window layer's window (a position sees the last `window`); 0: global
};

/// A layer kind's rotary angles as two tables of (cos, sin) float pairs, [256][hd / 2] for the position's low 8 bits and
/// [positions / 256][hd / 2] for the rest: the angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i, so its
/// cos and sin are one product of the two entries (rope_tables).
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for head width hd, base `base`, the first `rot` pairs rotated (f_i =
/// base^(-2i / hd), computed in double): host arrays to upload, lo then hi.
void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi);
inline size_t rope_lo_floats(int hd) { return (size_t) 256 * hd; }
inline size_t rope_hi_floats(int hd, int64_t positions) { return (size_t) ((positions + 255) / 256) * hd; }

/// The cache format. F16: fp16 values. F8: E4M3 values, unit scale (saturating). I8: signed 8-bit codes with an fp16
/// scale per 64 channels (the group's largest |value| / 127, the codes rounded to nearest even against it). N4: NVFP4 as
/// Meta publishes the KV cache: E2M1 codes, an E4M3 scale per 16 channels (the group's largest |value| / 6 rounded to
/// E4M3), no tensor scale; used by the global layers only (layer_kv), the window layers' rings stay fp16.
enum class KvType : int { F16 = 0, F8 = 1, I8 = 2, N4 = 3, Quark = 4 };
/// --kv's word for the format.
constexpr const char* kv_name(KvType t) {
    return t == KvType::F8 ? "fp8" : t == KvType::I8 ? "int8" : t == KvType::N4 ? "nvfp4" : t == KvType::Quark ? "quark" : "fp16";
}
/// The format a layer's cells take under --kv `t`: N4 is a hybrid (the sliding-window layers keep fp16), the others apply to
/// every layer.
constexpr KvType layer_kv(KvType t, bool window) { return window && (t == KvType::N4 || t == KvType::Quark) ? KvType::F16 : t; }
/// Bytes of one code (I8, F8) or value (F16).
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int kv_elem_bytes(KvType t) { return t == KvType::F16 || t == KvType::Quark ? 2 : 1; }
constexpr int kKvGroup = 64;   ///< I8: channels a scale
constexpr int kKvGroup4 = 16;  ///< N4: channels an E4M3 scale
/// Bytes of a cell (one position's keys, or values, of n_kv heads of hd): the codes [n_kv][hd], then for I8 the scales
/// [n_kv][hd / kKvGroup] (fp16), padded to 16 bytes. N4: the packed codes [n_kv][hd / 2] (channel 2i in byte i's low
/// nibble), then the scales [n_kv][hd / 16] (E4M3 bytes), padded to 16 bytes.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t kv_cell_bytes(KvType t, int n_kv, int hd) {
    return t == KvType::I8   ? ((int64_t) n_kv * hd + (int64_t) n_kv * (hd / kKvGroup) * 2 + 15) / 16 * 16
           : t == KvType::N4 ? ((int64_t) n_kv * (hd / 2 + hd / kKvGroup4) + 15) / 16 * 16
                             : (int64_t) n_kv * hd * kv_elem_bytes(t);
}

/// One conversation's caches of a layer: [cap][n_kv][hd] each, position p in cell p % cap (a window layer's ring; a global
/// layer's cap is its context, so the cell is the position).
inline constexpr int kQuarkBlock = 16;
inline constexpr int kQuarkSink = 128;
inline constexpr int kQuarkLag = 208;

/// A global layer's QuarkKV blocks: every head's key records, then its value records, a block of kQuarkBlock tokens at a
/// stride of `stride` bytes from `blocks` (null: the records live in pinned host RAM, mapped at the same addresses); with
/// `hot_blocks`, the newest blocks also sit in VRAM at `hot`, a ring of that many. `codebook` and `signs` are the seal
/// codec's tables; `sealed` holds the exclusive logical position of the last sealed block, so a reader of cells past it
/// (or before kQuarkSink) takes the FP16 cell at kv_cell.
struct QuarkStore {
    uint8_t* blocks = nullptr;       // the layer's first block
    int64_t stride = 0;               // bytes between this layer's blocks
    const float* codebook = nullptr;
    const int8_t* signs = nullptr;
    const int32_t* sealed = nullptr;  // exclusive logical position of the last sealed block
    uint8_t* hot = nullptr;
    int64_t hot_blocks = 0;
};

struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    /// Bytes from one cell to the next in `k` and in `v`: a conversation's caches in one range, a position's cells side by
    /// side (core::PooledKv::add_cells). 0: [cap][n_kv][hd] alone.
    int64_t cs = 0, vcs = 0;
    const QuarkStore* quark = nullptr;
};

/// A global layer's resident fp16 shadow plane for the prompt path: [cap_cells][n_kv][hd] keys and values decoded
/// once from the sealed prefix, read directly by the prompt attention. The session owns it; `decoded_to` and
/// `valid_end` are the exclusive sealed extent the plane holds, and advance only to the sealed extent a staged
/// decode used. A plane whose cap, state or sealed extent does not cover a chunk is re-decoded whole or the
/// chunk falls back to the borrowed staging plane / inline Quark read.
struct QuarkShadowPlane {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap_cells = 0;
    int64_t decoded_to = 0;
    int64_t valid_end = 0;
};

/// The shadow planes' cap: at most 32768 cells a layer, halved until every session's global layers' pairs
/// fit in an engine-wide 2 GiB budget shared across `sessions` (so `sessions` planes never take more than
/// that in total), and 0 (no shadow plane) below 4096 cells. Planning (kv_floor_shape / conv_bytes) and
/// Session::quark_init call this with the same session count, so admission counts what runtime allocates.
inline constexpr int64_t kQuarkShadowMaxCells = 32768;
inline constexpr int64_t kQuarkShadowMinCells = 4096;
inline constexpr uint64_t kQuarkShadowBudgetBytes = uint64_t(2) << 30;

inline uint64_t quark_shadow_plane_bytes(int64_t cap_cells, int n_kv, int hd) {
    return uint64_t(cap_cells > 0 ? cap_cells : 0) * uint64_t(n_kv > 0 ? n_kv : 0) * uint64_t(hd > 0 ? hd : 0) *
           uint64_t(2);  // fp16 bytes per element
}

/// One session's shadow planes in total (both planes of every global layer) at `cap_cells`.
inline uint64_t quark_shadow_session_bytes(int64_t cap_cells, int globals, int n_kv, int hd) {
    return uint64_t(globals > 0 ? globals : 0) * 2 * quark_shadow_plane_bytes(cap_cells, n_kv, hd);
}

/// Proposal 1 (pre6 prop4): shadow planes are OFF by default. `BASALT_QUARK_SHADOW=1` opts into the old
/// resident shadow planes; unset, "0", or any other value leaves them disabled. Read on every call, not
/// cached, so a session start and the capacity planning that precedes it always agree; both go through
/// quark_shadow_cap, so disabling here also drops the planes from conv_bytes and kv_floor_shape and the
/// freed VRAM becomes KV room. The planes themselves are untouched: with cap 0 no plane is allocated
/// and prompt chunks use the existing borrowed staging plane.
inline bool quark_shadow_disabled_from(const char* v) { return !(v != nullptr && std::strcmp(v, "1") == 0); }
inline bool quark_shadow_disabled() { return quark_shadow_disabled_from(std::getenv("BASALT_QUARK_SHADOW")); }

inline int64_t quark_shadow_cap(int64_t context, int globals, int n_kv, int hd, int sessions = 1) {
    if (quark_shadow_disabled()) return 0;
    int64_t cap = std::min(context, kQuarkShadowMaxCells);
    if (globals <= 0 || n_kv <= 0 || hd <= 0) return 0;
    const uint64_t per_session = kQuarkShadowBudgetBytes / uint64_t(sessions > 0 ? sessions : 1);
    while (cap >= kQuarkShadowMinCells && quark_shadow_session_bytes(cap, globals, n_kv, hd) > per_session)
        cap /= 2;
    return cap >= kQuarkShadowMinCells ? cap : 0;
}

/// The first cell a staged Quark decode must write: `decoded_to` when the plane's [0, decoded_to) was decoded
/// from sealed records at or below the current sealed extent and the chunk fits the plane, else 0 (decode the
/// whole prefix again). Returns false when the full decode is required, so the caller advances the state only
/// from a staged decode, never from a fallback read.
inline bool quark_shadow_range(int64_t decoded_to, int64_t valid_end, int64_t sealed, int64_t end, int64_t cap_cells,
                               int64_t* first_out) {
    if (first_out) *first_out = 0;
    if (!first_out || cap_cells <= 0 || end <= 0 || end > cap_cells || sealed < 0 || sealed > end) return false;
    if (decoded_to < 0 || decoded_to > sealed || valid_end != decoded_to || valid_end > sealed) return false;
    *first_out = decoded_to;
    return true;
}
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_cell(const SegKv& c, int64_t pos) {
    if (!c.quark) return pos % c.cap;
    return pos < kQuarkSink ? pos : kQuarkSink + (pos - kQuarkSink) % (c.cap - kQuarkSink);
}
/// Head `h`'s first element (of `eb` bytes) in cell `cell` of a cache of n_kv heads of `hd` elements, cells `cs` bytes apart
/// (0: end to end).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_elem(int64_t cs, int64_t cell, int n_kv, int h, int hd, int eb) {
    return cs ? cell * (cs / eb) + (int64_t) h * hd : (cell * n_kv + h) * hd;
}
/// The 128-byte lines a cache cell of `cell_bytes` spans in the caches `k` and `v`, their cells `ks` and `vs` bytes apart
/// (the lines attn_prep's warm_keys brings into L2): a cache laid on the lines gives the cell its own, none twice; one
/// whose bases or strides fall inside a line leaves a cell across two, so one more.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int kv_cell_lines(int64_t cell_bytes, int64_t ks, int64_t vs, const void* k, const void* v) {
    const int64_t off = ks | vs | (int64_t) (uintptr_t) k | (int64_t) (uintptr_t) v;
    return (int) ((cell_bytes + 127) / 128) + (off % 128 == 0 ? 0 : 1);
}
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// A tree window's key table (decode only): row r's kTreeSlots entries at tree + r * kTreeSlots are [0] w0, the window's
/// first position, then [1 + j] the cell position holding the row's ancestor at position w0 + j (its own at its own
/// position). A row's keys before w0 sit at their positions as always; with the table a row writes its k and v at the cell
/// position of its own entry and reads the window's keys from its ancestors' cells, at the same positions in the same
/// tiles as a plain window whose rows are its path: a tree's row gets the bits of that window's row. Null: a row's keys
/// sit at their own positions.
constexpr int kTreeSlots = 1 + 64;
/// The cell position of key `key` of a row whose table is `t` (null: the key's own position).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t tree_cell(const int32_t* t, int64_t key) {
    return t && key >= t[0] ? (int64_t) t[1 + (key - t[0])] : key;
}

/// The attention's preparation: per row and head, q and k normed without a weight (q then times q_scale), both rotated
/// at the row's position, v as projected; k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs: row r's heads at q + r * ldq (likewise k, v)
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t ldq = 0, ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    float q_scale = 1.f;                 ///< the queries' factor after their norm (the model's and the softmax's scale)
    RopeTab rope;
    float eps = 1e-5f;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    float* q_out = nullptr;              ///< out: [rows][n_head][hd]
    KvSegs kv;
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
    /// decode: the keys a segment's last row reads before its own position (its window's, at most this many, the
    /// latest) are prefetched into L2 before the wait, so the attention after the prep finds them there (0: none; a
    /// Quark layer's are sealed records outside its cells, so its calls pass none)
    int64_t warm_keys = 0;
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Attention of each row over its conversation's cells: a window layer's positions (pos - window, pos], a global
/// layer's [0, pos]; scores q . k (the scale is in q), softmax in fp32; the output times sigmoid(gate). The keys are
/// split in chunks by the row's own key count (so a row's bits do not depend on the other rows), each chunk a block, the
/// chunks merged by a second kernel. `max_keys` bounds every row's key count (the launch's grid; a captured window passes
/// a bound that holds for every replay).
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    const int32_t* pos = nullptr;
    const float* gate = nullptr;         ///< the gate projection: row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;            ///< attn_scratch_floats
    void* act = nullptr;                 ///< the gated output as the next product's bf16 rows (window_gemm.hpp)
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
    const uint16_t* stq_suh = nullptr;   ///< optional fused STQ attn_o input Hadamard+scale (head_dim == 128)
    uint16_t* stq_hi = nullptr;          ///< StqDecodeScratch::act_hi (tile-major, stride stq_T rows)
    float* stq_inv = nullptr;            ///< StqDecodeScratch::act_inv (stride stq_T rows)
    int stq_r0 = 0;                      ///< first row index inside stq_T (for attn_rows chunking)
    int stq_T = 0;                       ///< total rows T of the enclosing decode window
    bool first_group = false;            ///< split attention: just KV head zero, keeping the full row strides
};
/// A tree window's kept path into place: in every layer's caches (`n` layers, k and v), the cell of position w0 + path[k]
/// copied to the cell of w0 + k for k = 1 .. len - 1 in order (path[k] >= k and rising, so no source is overwritten
/// before it is read).
constexpr int kTreeLayers = 64;
struct TreeCompact {
    SegKv c[kTreeLayers];
    int n = 0;
    int32_t cell_bytes[kTreeLayers] = {};   ///< each layer's kv_cell_bytes
    int64_t w0 = 0;
    int32_t path[64];
    int len = 0;
};
void tree_compact(const TreeCompact& t, void* stream);
/// Stages contiguous global KV cells from host NUMA VMM into device VRAM staging buffers before `attn_decode` or
/// `attn_prompt`, reading `[first, last]` on-device from `pos` (or `tree[0] + rows - 1`) when `pos` / `tree` are set,
/// or `[0..max_cells-1]` when both are null.
enum class StageHostMode : int { Full = 0, Prefix = 1, Tail = 2 };
struct StageHostKv {
    const void* k_src = nullptr;
    const void* v_src = nullptr;
    void* k_dst = nullptr;
    void* v_dst = nullptr;
    int64_t cell_bytes = 0;   ///< multiple of 16
    const int32_t* pos = nullptr;
    int rows = 0;
    const int32_t* tree = nullptr;
    int64_t max_cells = 0;
    StageHostMode mode = StageHostMode::Full;
    int sm_blocks = 0;        ///< 0 = default grid width
    int64_t from_cell = -1;   ///< Tail: explicit starting cell when >= 0
};
void stage_host_kv(const StageHostKv& s, void* stream);
size_t attn_scratch_floats(int rows, int n_head, int hd);
void attn_decode(const Attn& a, int rows, void* stream);
// A two-card split: pass the second of two INT8 KV heads (128 codes and 2 scales), its queries and gates.
constexpr int kPeerHeads = 16, kPeerWidth = kPeerHeads * kHeadDim;
constexpr int kPeerCellWords = 2 * (kHeadDim / 4 + 1);  ///< K and V together
constexpr int kPeerPacketWords = 2 * kPeerWidth + (kPeerCellWords + 31) / 32 * 32;
void seed_peer_heads(bool send, SegKv pool, int64_t first, int rows, unsigned* packet, void* stream);
void hand_off_heads(const Attn& a, int rows, unsigned* packet, void* stream);
void take_heads(SegKv pool, int rows, const int32_t* pos, float* q, float* gate, unsigned* packet, void* stream);


/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first: a window layer's ring holds the window and the
/// rows), flash style on the fp16 tensor cores (q, k, v and the probabilities rounded to fp16; fp32 products and
/// softmax), the output times sigmoid(gate). The key tiles sit on a fixed grid of positions, so a row's result does not
/// depend on the call's other rows.
struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    int64_t pos0 = 0;
    const float* gate = nullptr;         ///< row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][hd]
    void* stage_k = nullptr;
    void* stage_v = nullptr;
    size_t stage_bytes = 0;             ///< capacity of each stream-local staging plane
    void* stage_state = nullptr;        ///< global KV across stages, four (max, sum) float pairs per row and head
    size_t stage_state_bytes = 0;
    bool host_vmm = false;              ///< global KV backed in host NUMA VMM (gates raw staging)
    bool prefetched = false;            ///< the host prefix and tail are together in a packed device cache
    /// A resident Quark shadow plane for this layer (session-owned): decode only [decoded_to, end) into it and
    /// read it directly; on a staged decode the out-pointers advance to `shadow_sealed`. Absent or invalid
    /// state falls back to the borrowed staging plane, then the inline Quark read.
    void* shadow_k = nullptr;
    void* shadow_v = nullptr;
    size_t shadow_bytes = 0;            ///< capacity of each shadow plane
    int64_t shadow_cap_cells = 0;
    int64_t shadow_decoded_to = 0;
    int64_t shadow_valid_end = 0;
    int64_t shadow_sealed = 0;          ///< the sealed extent the current chunk was prepared to
    bool shadow_use = false;
    int64_t* shadow_decoded_to_out = nullptr;
    int64_t* shadow_valid_end_out = nullptr;
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);

/// Move freshly encoded records into the layers' stable block addresses: block (l * heads + h) * blocks + b of `keys`
/// and `values` (a KvSim's order) is layer l's head h at block first_block + b; `layers` is the device's `n` stores.
void quark_store(const QuarkStore* layers, int n, int64_t first_block, int blocks, int heads, const uint8_t* keys,
                 const uint8_t* values, void* stream);
void quark_set_sealed(int32_t* sealed, int32_t pos, void* stream);

/// The fp16 cells of `n` global layers' caches (at most kTreeLayers) as float rows and back. Row block i =
/// (l * n_kv + h) * blocks + b holds the 16 cells first + 16 b .. of layer l's head h, [16][kHeadDim], keys in `xk` and
/// values in `xv`: the seal codec's blocks.
struct KvSim {
    SegKv c[kTreeLayers];
    int n = 0, n_kv = 0;
};
void kv_sim_gather(const KvSim& s, int64_t first, int blocks, float* xk, float* xv, void* stream);
/// The rows written back over the same cells, rounded to fp16.
void kv_sim_scatter(const KvSim& s, int64_t first, int blocks, const float* xk, const float* xv, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// out[r] = rms(row tokens[r] of an NVFP4_PLANES table [n_rows][width]) (no weight): the code times its UE4M3 group scale
/// times *scale (the table's FP32 tensor scale), then the weightless RMS norm (eps).
/// `norm` false: the rows as the table holds them, without the norm (the drafter's anchor and mask rows).
void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm = true);
/// embed_rows over an MXFP8 table [n_rows][width] (132 bytes per 128 values, width a multiple of 128): the E4M3 code
/// times the UE8M0 scale of its 32 values.
void embed_rows_mx8(const uint8_t* table, const int32_t* tokens, int rows, int width, float eps, float* out, void* stream,
                    bool norm = true);
/// x[r] += rms(y[r]) * w (the post-sublayer norm and the residual).
void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream);
/// add_norm, then rms(x[r]) * w_next (eps_next) as bf16 rows of window_gemm.hpp into `act`: the bits of add_norm followed
/// by wgemm::norm_pack, in one kernel.
void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream);
/// The feed-forward's end: x = x + rms(mlp) * n_post (eps_post); with `next_w`, then the next step's input
/// rms(x) * next_w (eps): as bf16 rows of window_gemm.hpp into `act`, or as fp32 rows into `xn`.
struct FfnEnd {
    float* x = nullptr;
    const float* mlp = nullptr;
    const float* n_post = nullptr;
    float eps_post = 1e-8f, eps = 1e-5f;
    const float* next_w = nullptr;
    void* act = nullptr;
    float* xn = nullptr;
    void* tap = nullptr;   ///< bf16 rows of the raw residual `x` (before the next norm), for a drafter tap
};
void ffn_end(const FfnEnd& f, int rows, int width, void* stream);
/// out[r][i] = cap * tanh(in[r][i] * mult / cap) for i < n: the head's rows (`ld_in` apart, its padding rows left out)
/// into the logits (`n` apart).
void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream);

/// Proposal 6 (restricted): device-side accept computation. One block (one thread) per slot: walks the slot's
/// drafted tokens against the window's sampled picks and writes accepted count, the next anchor and the new
/// position. `picks` is the window's greedy pick device buffer, `row0[i]` its first row for slot i, `dn[i]`
/// the number of drafts slot i proposed, `drafts[i]` that slot's draft device buffer, `base_pos[i]` the slot's
/// position before this window. Results are written to `accepted`, `anchor` and `pos` (device arrays).
void one_sync_accept_launch(int nslots, const int32_t* picks, const int* row0, const int* dn,
                            const int32_t* const* drafts, const int64_t* base_pos, int* accepted,
                            int32_t* anchor, int64_t* pos, void* stream);

/// Proposal 6 (restricted): a drafting pass's positions. `pos[k]` points at block k's accepted first position (a
/// session's DraftState::pos_dev); block k's B rows at `bpos + k * B * 3` take the [B][3] table pos, pos + 1, ...,
/// each axis the same, as a staged pass's would. One block a slot of the pass.
void one_sync_positions_launch(int nblocks, const int32_t* const* pos, int B, int32_t* bpos, void* stream);

/// Proposal 6 (restricted): the accept's new positions as int32 (the per-session pos_dev scatters take them from
/// this mirror; the accept itself writes int64).
void one_sync_pos32_launch(const int64_t* pos, int32_t* out, int n, void* stream);

}  // namespace basalt::models::museglimmer
