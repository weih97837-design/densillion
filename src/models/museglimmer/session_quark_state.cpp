// The native QuarkKV conversation image: sealed records, then the FP16 sink and recent rows.
#include "models/museglimmer/session_internal.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr int kNativeQuarkV1 = 0x514701;

struct Image {
    int64_t positions;
    int64_t sealed;
};

int64_t sink_rows(int64_t positions) { return std::min<int64_t>(positions, kQuarkSink); }

size_t blocks_bytes(const Image& h, int heads) {
    return (size_t) quark_blocks(h.sealed) * heads * kQuarkHeadBytes;
}

size_t dense_bytes(const Image& h, size_t row) {
    return (sink_rows(h.positions) + std::max<int64_t>(0, h.positions - h.sealed)) * row;
}

bool valid(const Image& h, int64_t pos, int64_t cap) {
    return h.positions == pos && quark_image_valid(pos, h.sealed, cap);
}

// A conversation buffer holds the requested cells laid end to end. Its boundaries need not match the device's stride.
template <bool Down, typename Buffer>
bool transfer(Buffer& buf, size_t offset, void* base, int64_t cell, int64_t count,
              size_t row, int64_t stride, bool pageable_copy = false) {
    if (!count) return true;
    auto* mem = static_cast<uint8_t*>(base) + cell * stride;
    return buf.visit(offset, count * row, [&](auto* p, size_t n, size_t at) {
        if (!pageable_copy) return core::cells_copy(const_cast<uint8_t*>(p), mem, at - offset, n, row, stride, Down);
        size_t rel = at - offset;
        while (n) {
            uint8_t* r = mem + (rel / row) * stride + rel % row;
            const size_t run = std::min(n, row - rel % row);
            if constexpr (Down) std::memcpy(p, r, run);
            else std::memcpy(r, p, run);
            n -= run;
            rel += run;
            p += run;
        }
        return true;
    });
}

template <bool Down, typename Buffer>
bool dense(Buffer& buf, const SegKv& c, bool value, const Image& h, size_t row) {
    void* base = value ? c.v : c.k;
    const int64_t stride = value ? c.vcs : c.cs;
    const int64_t sink = sink_rows(h.positions);
    if (!transfer<Down>(buf, 0, base, 0, sink, row, stride)) return false;
    if (h.positions <= h.sealed) return true;
    const int64_t first = kv_cell(c, h.sealed);
    const int64_t count = std::min(h.positions - h.sealed, c.cap - first);
    return transfer<Down>(buf, sink * row, base, first, count, row, stride) &&
           transfer<Down>(buf, (sink + count) * row, base, kQuarkSink, h.positions - h.sealed - count, row, stride);
}

model::Result bad_image() { return {model::Status::Error, "museglimmer: incompatible QuarkKV conversation image"}; }

}  // namespace

size_t Session::quark_cells_bytes(int64_t positions) const {
    if (positions < 0 || positions > m_.context() ||
        !quark_image_saveable(quark_.done, quark_.dense_from, positions, quark_dense_cap(m_.context())))
        return 0;   // a snapshot the ring can no longer supply: not offered as a slot copy, not sized as a park
    const Image h{positions, quark_image_sealed(quark_.done, positions)};
    return quark_.layers.size() * (sizeof(Image) + blocks_bytes(h, g_.n_kv) + 2 * dense_bytes(h, cell_bytes()));
}

model::Result Session::save_quark_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: synchronizing QuarkKV for a save failed"};
    if (positions < 0 || positions > m_.context()) return bad_image();
    const Image h{positions, quark_image_sealed(quark_.done, positions)};
    // The tail has left the dense ring: the sealed blocks and sink are still sound, but the FP16 tail is not
    // recoverable from this session, so the snapshot is expired rather than incompatible. Callers that offer
    // checkpoints by cells_bytes never reach this; a direct save (a park at the live end, a swap) reports it.
    if (positions > kQuarkSink && h.sealed < quark_.dense_from)
        return {model::Status::Refused, "museglimmer: the QuarkKV tail has left the dense ring; the checkpoint can no longer be saved from this session"};
    const size_t row = cell_bytes(), record = (size_t) g_.n_kv * kQuarkHeadBytes;
    std::vector<core::ConversationKv> saved;
    for (int l = 0, i = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const SegKv& c = caches_[(size_t) l];
        const QuarkStore& q = quark_.layers[(size_t) i];
        uint8_t* host = quark_.host ? quark_.host + (size_t) i * record : nullptr;
        ++i;
        if (!valid(h, positions, c.cap)) return bad_image();
        core::ConversationKv part;
        part.format = kNativeQuarkV1;
        part.cells = positions;
        part.page_size = 1;
        part.heads = g_.n_kv;
        part.head_dim = g_.hd;
        part.k.resize_for_overwrite(blocks_bytes(h, g_.n_kv));
        part.v.resize_for_overwrite(dense_bytes(h, row));
        part.v_scale.resize_for_overwrite(dense_bytes(h, row));
        part.k_scale.resize_for_overwrite(sizeof h);
        part.k_scale.visit(0, sizeof h, [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, reinterpret_cast<const uint8_t*>(&h) + at, n);
            return true;
        });
        if (!transfer<true>(part.k, 0, host ? host : q.blocks, 0, quark_blocks(h.sealed), record, q.stride, host != nullptr) ||
            !dense<true>(part.v, c, false, h, row) || !dense<true>(part.v_scale, c, true, h, row))
            return {model::Status::Error, "museglimmer: reading QuarkKV cells failed"};
        saved.push_back(std::move(part));
    }
    kv = std::move(saved);
    return {};
}

model::Result Session::restore_quark_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (kv.size() != quark_.layers.size()) return bad_image();
    const size_t row = cell_bytes(), record = (size_t) g_.n_kv * kQuarkHeadBytes;
    Image h{};
    const int64_t cap = quark_dense_cap(m_.context());
    for (const auto& part : kv) {
        Image got{};
        if (part.format != kNativeQuarkV1 || part.cells != positions || part.page_size != 1 ||
            part.heads != g_.n_kv || part.head_dim != g_.hd || part.k_scale.size() != sizeof got ||
            !part.k_scale.read(&got, 0, sizeof got) || got.positions < positions || got.positions > m_.context() ||
            !quark_image_restorable(got.positions, got.sealed, cap) || got.sealed > quark_seal_end(positions) ||
            part.k.size() != blocks_bytes(got, g_.n_kv) || part.v.size() != dense_bytes(got, row) ||
            part.v_scale.size() != dense_bytes(got, row) || (!part.pooled.empty()) ||
            (&part != &kv.front() && (got.sealed != h.sealed || got.positions != h.positions)))
            return bad_image();
        h = got;
    }
    h.positions = positions;
    if (auto b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: synchronizing QuarkKV for a restore failed"};
    stale_ = true;
    for (int l = 0, i = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const SegKv& c = caches_[(size_t) l];
        const QuarkStore& q = quark_.layers[(size_t) i];
        uint8_t* host = quark_.host ? quark_.host + (size_t) i * record : nullptr;
        const auto& part = kv[(size_t) i++];
        const int64_t count = quark_blocks(h.sealed);
        if (!transfer<false>(part.k, 0, host ? host : q.blocks, 0, count, record, q.stride, host != nullptr) ||
            !dense<false>(part.v, c, false, h, row) || !dense<false>(part.v_scale, c, true, h, row))
            return {model::Status::Error, "museglimmer: writing QuarkKV cells failed"};
    }
    std::string err;
    if (!quark_warm(h.sealed, err)) return {model::Status::Error, "museglimmer: " + err};
    const int32_t sealed = (int32_t) h.sealed;
    if (cudaMemcpy(quark_.sealed, &sealed, sizeof sealed, cudaMemcpyHostToDevice) != cudaSuccess)
        return {model::Status::Error, "museglimmer: restoring the QuarkKV sealed extent failed"};
    quark_.done = sealed;
    quark_.dense_from = sealed;
    quark_shadow_reset();   // the restored image replaces the plane's sealed prefix
    draft_reset(positions);
    stale_ = false;
    return {};
}


bool Session::quark_warm(int64_t sealed, std::string& err) {
    if (!quark_.host || quark_.layers.empty() || quark_.layers.front().hot_blocks == 0) return true;
    const QuarkStore& q = quark_.layers.front();
    const int64_t count = quark_blocks(sealed);
    const int64_t first = std::max<int64_t>(0, count - q.hot_blocks), slot = first % q.hot_blocks;
    const int64_t initial = std::min(count - first, q.hot_blocks - slot);
    const int64_t wrapped = count - first - initial;
    if ((initial && cudaMemcpy(q.hot + slot * q.stride, quark_.host + first * q.stride,
                               initial * q.stride, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (wrapped && cudaMemcpy(q.hot, quark_.host + (first + initial) * q.stride,
                               wrapped * q.stride, cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "restoring the QuarkKV hot cache failed";
        return false;
    }
    return true;
}

bool Session::quark_host_back(std::string& err) { (void)err; return true; }
void Session::quark_host_trim() {}
}  // namespace basalt::models::museglimmer
