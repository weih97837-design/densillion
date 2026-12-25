// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
constexpr int64_t kStandardStageCells = 128 * 1024;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

int64_t PromptPath::stage_cells(KvType kv, int64_t context) {
    return kv == KvType::F16 ? 0 : std::min(context, kStandardStageCells);
}

void PromptPath::layout(Carve& c, const Geometry& g, int64_t stage_cells) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    // Attention can borrow the adjacent projection output planes until their next write.
    const size_t plane = std::max(C * E, ((size_t) stage_cells * kd + 1) / 2);
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E);
    tmp_ = c.take<float>(2 * plane);
    mlp_ = tmp_ ? tmp_ + plane : nullptr;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
    gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    wb_ = c.take<uint16_t>(g.draft.layers > 0 ? E * E : 0);   // the drafter's matrices (its fc blocks [E][E] the largest)
    gguf_act_ = c.take<uint16_t>(g.draft.layers > 0 ? (size_t) 64 * E : 0);   // GGUF chunk draft taps' BF16 rows
    blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
    zero_ = c.take<float>(1);
    if (g.draft.layers > 0) dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
}

uint64_t PromptPath::bytes(const Geometry& g, int64_t stage_cells) {
    PromptPath p;
    Carve c;
    p.layout(c, g, stage_cells);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (m.geo().draft.layers > 0 && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int least = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, nullptr) != cudaSuccess ||
        cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, least) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    int dev = 0;
    cudaGetDevice(&dev);
    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
        main_bits_ = std::make_unique<MainCardBlas>();
        if (!main_bits_->init(m.device(), err)) return false;
        if (m.has_drafter()) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const int64_t cells = m_->cut().split() ? 0 : stage_cells(m_->kv_type(), m_->context());
    Carve c;
    layout(c, m_->geo(), cells);
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), cells);
    cudaMemset(zero_, 0, sizeof(float));
    return true;
}

void PromptPath::stage_tokens(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1, int draft_r0) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced, draft_r0);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, int draft_r0) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // Stage a VRAM-backed QuarkKV prefix once even for a short prompt suffix.
    const bool stage_short_quark = m.kv_type() == KvType::Quark && m.flags().glimmer_quark_ram_cache < 0 &&
                                   pos0 >= 4096 && rows > kRows;
    const bool stage = !m.cut().split() && (rows >= 128 || stage_short_quark) && pos0 + rows >= 4096;
    const size_t prefix_bytes = (size_t) (pos0 + rows) * kd * sizeof(uint16_t);
    void* extra = nullptr;
    if (stage && m.kv_type() == KvType::Quark && prefix_bytes > stage_bytes_ && prefix_bytes <= 2 * stage_bytes_) {
        // Borrow both adjacent planes for K. Lease V on the prompt stream so a
        // longer prompt does not reserve memory from the KV pool at startup.
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && free_bytes >= m.card_spare() + prefix_bytes) {
            if (cudaMallocAsync(&extra, prefix_bytes, st) != cudaSuccess) {
                cudaGetLastError();
                extra = nullptr;
            }
        }
    }
    const auto release_stage = [st](void* p) { cudaFreeAsync(p, st); };
    const std::unique_ptr<void, decltype(release_stage)> extended_stage(extra, release_stage);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) { fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st); };
    if (l0 == 0) attn_input(0);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the attention's products W4A4: their inputs (the normed residual, from the layer before; the gated attention)
        // rounded to NVFP4 with per-token scales
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        if (s.window == 0 && stage) {
            a.stage_k = tmp_;
            a.stage_v = extended_stage ? extended_stage.get() : mlp_;
            a.stage_bytes = extended_stage ? prefix_bytes : stage_bytes_;
        }
        attn_prompt(a, rows, st);
        fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
        fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP W4A4 as the release's recipe runs it: its input and the SwiGLU rounded to NVFP4 with the release's
        // static activation scales, gate and up in one product, their SwiGLU in fp32 rounded once
        fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
        fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (m_->tap_layer(j) == l) drafter_tap(j, x_, rows, st, draft_r0);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer


