// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' kernel projections and the selector BF16 as stored, the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <vector>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
            !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
            !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
            !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err))
            return false;
        if (!(L.conv_a = bf16_as_stored(b + "attn_conv.weight", dyn, E, reads, file, err)) ||
            !(L.conv_f = bf16_as_stored(b + "ffn_conv.weight", dyn, E, reads, file, err)) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                      d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

// The DFlash 2 drafter from its GGUF (a community release's Q4_0 copy of Meta's assistant): every Q4_0 projection becomes
// NVFP4 planes (dequantized to fp32, rounded to Q8_0, then from_q8, the same encoding a pack's drafter planes carry), the
// convolutions' kernel projections and the selector's tables BF16, the norms and conv base kernels fp32 as stored.
bool MuseGlimmerModel::load_drafter_gguf(const std::string& path, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    struct Closer {
        int fd;
        ~Closer() { platform::close_fd(fd); }
    } closer{fd};
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    const int64_t V = g.n_vocab;
    auto T = [&](const std::string& n) -> const TensorRef* {
        auto it = draft_gguf_.find(n);
        // a community DFlash GGUF names its tensors without the pack's "dflash." prefix
        if (it == draft_gguf_.end() && n.compare(0, 7, "dflash.") == 0) it = draft_gguf_.find(n.substr(7));
        if (it == draft_gguf_.end()) {
            if (err.empty()) err = path + ": the drafter GGUF lacks " + n;
            return nullptr;
        }
        return &it->second;
    };
    auto read = [&](const TensorRef* t, std::vector<uint8_t>& raw) {
        raw.resize((size_t) t->bytes);
        if (!platform::pread_all(fd, raw.data(), t->bytes, t->offset)) {
            err = path + ": cannot read " + t->name;
            return false;
        }
        return true;
    };
    auto tmp = [&](size_t n) -> void* {
        void* p = nullptr;
        if (n && cudaMalloc(&p, n) != cudaSuccess) {
            p = nullptr;
            err = "out of device memory converting the drafter";
        }
        return p;
    };
    // Q4_0 rows (rows x K, contiguous Q4_0 blocks) -> NVFP4 planes + the fp32 tensor scale
    auto planes = [&](const uint8_t* host, int64_t rows, int64_t K, Mat& out) -> bool {
        if ((rows % 128) || (K % 64)) {
            err = "drafter: a Q4_0 matrix [" + std::to_string(rows) + "][" + std::to_string(K) + "] is not whole NVFP4 tiles";
            return false;
        }
        const uint64_t sb = (uint64_t) rows * (uint64_t) (K / 32) * 18, qb = (uint64_t) rows * (uint64_t) (K / 32) * 34;
        const uint64_t pb = nvfp4p::bytes(rows, K);
        void* dsrc = tmp((size_t) sb);
        void* dq8 = tmp((size_t) qb);
        void* dplanes = device_buf(pb);
        auto* dscale = (float*) device_buf(4);
        if (!dsrc || !dq8 || !dplanes || !dscale) {
            if (dsrc) cudaFree(dsrc);
            if (dq8) cudaFree(dq8);
            if (err.empty()) err = "out of device memory loading the drafter";
            return false;
        }
        cudaMemcpy(dsrc, host, (size_t) sb, cudaMemcpyHostToDevice);
        const int64_t chunk = std::max<int64_t>(1, (16 << 20) / (K * 4));
        void* df32 = tmp((size_t) chunk * (size_t) K * 4);
        if (!df32) {
            cudaFree(dsrc);
            cudaFree(dq8);
            return false;
        }
        for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
            const int64_t n = std::min(chunk, rows - r0);
            kernels::dequant_f32(2, dsrc, r0, n, K, (float*) df32, 0);
            kernels::quantize_q8_0((const float*) df32, (uint8_t*) dq8 + (size_t) r0 * (size_t) (K / 32) * 34, n * K, 0);
        }
        nvfp4p::from_q8(dq8, rows, K, dplanes, dscale, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "converting a drafter matrix failed";
            cudaGetLastError();
            cudaFree(dsrc);
            cudaFree(dq8);
            cudaFree(df32);
            return false;
        }
        cudaFree(dsrc);
        cudaFree(dq8);
        cudaFree(df32);
        out.w = (const uint8_t*) dplanes;
        out.scale = dscale;
        out.rows = rows;
        out.K = K;
        out.gguf_type = -1;
        weight_bytes_ += pb;
        return true;
    };
    auto load_planes = [&](const std::string& name, int64_t rows, int64_t K, Mat& out) -> bool {
        const TensorRef* t = T(name);
        if (!t) return false;
        if (t->type != 2 || t->shape.size() < 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != (uint64_t) rows * (uint64_t) (K / 32) * 18) {
            err = path + ": " + name + " is not Q4_0 [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
            return false;
        }
        std::vector<uint8_t> raw;
        return read(t, raw) && planes(raw.data(), rows, K, out);
    };
    // Q4_0 rows -> BF16 on the card
    auto load_bf16 = [&](const std::string& name, int64_t rows, int64_t K) -> const uint16_t* {
        const TensorRef* t = T(name);
        if (!t) return nullptr;
        if (t->type != 2 || t->shape.size() < 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != (uint64_t) rows * (uint64_t) (K / 32) * 18) {
            err = path + ": " + name + " is not Q4_0 [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
            return nullptr;
        }
        std::vector<uint8_t> raw;
        if (!read(t, raw)) return nullptr;
        void* dsrc = tmp((size_t) t->bytes);
        auto* out = (uint16_t*) device_buf((uint64_t) rows * (uint64_t) K * 2);
        if (!dsrc || !out) {
            if (dsrc) cudaFree(dsrc);
            if (err.empty()) err = "out of device memory loading " + name;
            return nullptr;
        }
        cudaMemcpy(dsrc, raw.data(), (size_t) t->bytes, cudaMemcpyHostToDevice);
        kernels::dequant_bf16(2, dsrc, 0, rows, K, out, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "converting " + name + " to BF16 failed";
            cudaGetLastError();
            cudaFree(dsrc);
            return nullptr;
        }
        cudaFree(dsrc);
        weight_bytes_ += (uint64_t) rows * (uint64_t) K * 2;
        return out;
    };
    // a stored fp32 vector or table [n]
    auto load_f32 = [&](const std::string& name, int64_t n, bool is_vec) -> float* {
        const TensorRef* t = T(name);
        if (!t) return nullptr;
        if (t->type != 0 || t->bytes != (uint64_t) n * 4 || (is_vec && t->shape.size() >= 2 && (int64_t) t->shape[1] != 1)) {
            err = path + ": " + name + " is not F32 [" + std::to_string(n) + "]";
            return nullptr;
        }
        std::vector<uint8_t> raw;
        if (!read(t, raw)) return nullptr;
        auto* p = (float*) device_buf((uint64_t) n * 4);
        if (!p || cudaMemcpy(p, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return nullptr;
        }
        weight_bytes_ += (uint64_t) n * 4;
        return p;
    };
    for (int j = 0; j < kTaps; ++j) {
        const std::string nm = "dflash.fc." + std::to_string(j);
        if (j == 0) {
            // fc.weight is one [E][5E] Q4_0 matrix: column slice j (in-dimension blocks j*E/32 .. ) is tap j's [E][E]
            const TensorRef* t = T("fc.weight");
            if (!t) return false;
            if (t->type != 2 || t->shape.size() < 2 || (int64_t) t->shape[0] != kTaps * E || (int64_t) t->shape[1] != E) {
                err = path + ": fc.weight is not Q4_0 [" + std::to_string(E) + "][" + std::to_string(kTaps * E) + "]";
                return false;
            }
            std::vector<uint8_t> raw;
            if (!read(t, raw)) return false;
            const size_t src_row = (size_t) (kTaps * E / 32) * 18, sl_row = (size_t) (E / 32) * 18, sl_off = (size_t) (E / 32) * 18;
            std::vector<uint8_t> slice((size_t) E * sl_row);
            for (int jj = 0; jj < kTaps; ++jj) {
                for (int64_t r = 0; r < E; ++r)
                    std::memcpy(slice.data() + (size_t) r * sl_row, raw.data() + (size_t) r * src_row + (size_t) jj * sl_off, sl_row);
                if (!planes(slice.data(), E, E, w->fc[jj])) return false;
            }
        }
    }
    if (!(w->hidden_norm = load_f32("enc.output_norm.weight", E, true)) || !(w->norm = load_f32("output_norm.weight", E, true)) ||
        !(w->sel_h = load_bf16("selector_hidden.weight", d.rank, E)) ||
        !(w->pred = load_bf16("selector_predecessor.weight", V, d.rank)) ||
        !(w->succ = load_bf16("selector_successor.weight", V, d.rank)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!load_planes(b + "attn_q.weight", qd, E, L.q) || !load_planes(b + "attn_k.weight", kd, E, L.k) ||
            !load_planes(b + "attn_v.weight", kd, E, L.v) || !load_planes(b + "attn_output.weight", E, qd, L.o) ||
            !load_planes(b + "ffn_gate.weight", d.n_ff, E, L.gate) || !load_planes(b + "ffn_up.weight", d.n_ff, E, L.up) ||
            !load_planes(b + "ffn_down.weight", E, d.n_ff, L.down))
            return false;
        if (!(L.conv_a = load_bf16(b + "attn_conv_proj.weight", dyn, E)) || !(L.conv_f = load_bf16(b + "ffn_conv_proj.weight", dyn, E)) ||
            !(L.attn_norm = load_f32(b + "attn_norm.weight", E, true)) || !(L.ffn_norm = load_f32(b + "ffn_norm.weight", E, true)) ||
            !(L.q_norm = load_f32(b + "attn_q_norm.weight", d.hd, true)) || !(L.k_norm = load_f32(b + "attn_k_norm.weight", d.hd, true)) ||
            !(L.base_a = load_f32(b + "attn_conv_base", 4 * E, false)) || !(L.base_f = load_f32(b + "ffn_conv_base", 4 * E, false)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2 from GGUF, %d layers, blocks of %d, %.2f GiB on the card (Q4_0 rounded to "
                      "NVFP4 planes; predictions verified by the model)", d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
