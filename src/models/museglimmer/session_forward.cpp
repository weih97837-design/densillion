// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// The global layers' launch bound: a power of two at least the keys of the call's last position.
int64_t Session::full_keys_of(int64_t last) {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`); returns the global layers'
// launch bound.
int64_t Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[R + i]);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    if (m_.gguf()) {   // the MMQ product's active rows (the bounds its tile reads at run time, also in a captured window)
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(x_->g_bounds, bounds, 2 * 4, cudaMemcpyHostToDevice, stream_);
    }
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
    return full_keys_of(last);
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree) {
    const int64_t keys = stage(tokens, rows, pos0, positions);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const uint64_t key = ((uint64_t) tree << 62) | ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return split_window(rows, head, keys, logits_, key, err) && check(err);
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second) {   // a shape's first window runs direct
        body(rows, head, keys, logits_, tree);
        return check(err);
    }
    core::CapturedGraph gr;
    if (!gr.begin(stream_, err)) return false;
    body(rows, head, keys, logits_, tree);
    if (!gr.end(stream_, err)) return false;
    if (!gr.launch(stream_, err)) return false;
    graphs_.emplace(key, std::move(gr));
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.act32) g.act32 = a.act32 + (size_t) r0 * qd;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

void Session::product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, act, rows, x.ws, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). Every product is the release's NVFP4
// weights against bf16 activations (A16).
void Session::body(int rows, int head, int64_t full_keys, float* logits, bool tree) {
    if (m_.gguf()) {
        body_gguf(rows, head, full_keys, logits, tree);
        return;
    }
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    bk::PdlScope pdl(true, true);
    const Mat& em = m_.embedding();
    embed_rows(em.w, em.scale, em.rows, tok, rows, E, g_.rms_eps, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, full_keys, stream_, tree);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// the keys a decode row's attention finds in L2 (attn_prep's warm_keys): every window layer's, the latest of a global
// layer's
constexpr int64_t kWarmKeys = 8192;

namespace {

// One GGUF weight matrix on MMQ: the fp32 rows of `x` (tile rows quantized for the weight's type into the one q8 slot,
// `rows` of them active through the device bounds) times the matrix into `dst` (row r at dst + r * ld_dst).
void gguf_prod(Shared& s, prefill::mmq::Context& ctx, const Mat& m, const float* x, int64_t ld_x, int rows, int tile, float* dst,
               int64_t ld_dst, cudaStream_t st) {
    prefill::mmq::quantize(x, nullptr, s.g_x8, m.gguf_type, m.K, ld_x, tile, st);
    prefill::mmq::Product p;
    p.w = m.w;
    p.type = m.gguf_type;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = prefill::mmq::matrix_bytes(m.gguf_type, m.rows, m.K);
    p.n = 1;
    p.xq = s.g_x8;
    p.bounds = s.g_bounds;
    p.ids = s.g_iota;
    p.total_rows = tile;
    p.max_rows = tile;
    p.opt_rows = tile;
    p.dst = dst;
    p.ld_dst = ld_dst;
    ctx.run(p, st);
}

// The same for activations already quantized for `m`'s type in `xq` (SwiGLU's output feeding the down product).
void gguf_prod_q(Shared& s, prefill::mmq::Context& ctx, const Mat& m, const void* xq, int tile, float* dst, int64_t ld_dst,
                 cudaStream_t st) {
    prefill::mmq::Product p;
    p.w = m.w;
    p.type = m.gguf_type;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = prefill::mmq::matrix_bytes(m.gguf_type, m.rows, m.K);
    p.n = 1;
    p.xq = xq;
    p.bounds = s.g_bounds;
    p.ids = s.g_iota;
    p.total_rows = tile;
    p.max_rows = tile;
    p.opt_rows = tile;
    p.dst = dst;
    p.ld_dst = ld_dst;
    ctx.run(p, st);
}

}  // namespace

// A GGUF target's window: the same rows as body() through MMQ's int8 products against the weights' ggml blocks (the
// embedding through iq_embed_rows). The post-norms are the same kernels the NVFP4 stack's add_norm_pack fuses; the
// attention keeps its Quark/fp16 caches and reads the fused [rows][QG] projections and writes fp32 gated rows (g_act).
void Session::body_gguf(int rows, int head, int64_t full_keys, float* logits, bool tree) {
    (void) tree;   // a GGUF target runs path windows only (the drafter's tree is off for it)
    Shared& x = *x_;
    const int E = g_.n_embd, n_ff = g_.n_ff;
    const int qd = g_.n_head * g_.hd, kd = g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int tile = rows <= 8 ? 8 : kRows;   // dense's mmq_tile: the narrow tile up to 8 rows, else the window's
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    prefill::mmq::Context& ctx = *x.g_mmq;
    bk::PdlScope pdl(true, true);
    const Mat& em = m_.embedding();
    kernels::iq_embed_rows(em.gguf_type, em.w, kernels::iq_row_bytes(em.gguf_type, E), tok, rows, E, x.tmp, stream_);
    kernels::rms_norm_rows(x.tmp, x.g_ones, x.x, rows, E, g_.rms_eps, stream_);
    kernels::rms_norm_rows(x.x, m_.layer(0).attn_norm, x.xn, rows, E, g_.rms_eps, stream_);
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape& shp = w.sh;
        // q, gate, k, v into the NVFP4 stack's [rows][QG] row layout (attention reads it as one buffer)
        gguf_prod(x, ctx, w.q, x.xn, E, rows, tile, x.qg, QG, stream_);
        gguf_prod(x, ctx, w.g, x.xn, E, rows, tile, x.qg + qd, QG, stream_);
        gguf_prod(x, ctx, w.k, x.xn, E, rows, tile, x.qg + 2 * qd, QG, stream_);
        gguf_prod(x, ctx, w.v, x.xn, E, rows, tile, x.qg + 2 * qd + kd, QG, stream_);
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = shp;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.warm_keys = kWarmKeys;
        attn_prep(p, rows, stream_);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = shp, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = shp.window > 0 ? shp.window : full_keys;
        a.scratch = x.attn_scr;
        a.act32 = x.g_act;
        attn_rows(a, qd, rows, stream_);
        gguf_prod(x, ctx, w.o, x.g_act, qd, rows, tile, x.tmp, E, stream_);
        add_norm(x.x, x.tmp, w.post_attn, g_.post_eps, rows, E, stream_);
        kernels::rms_norm_rows(x.x, w.ffn_norm, x.xn, rows, E, g_.rms_eps, stream_);
        gguf_prod(x, ctx, w.gate, x.xn, E, rows, tile, x.g_gate, n_ff, stream_);
        gguf_prod(x, ctx, w.up, x.xn, E, rows, tile, x.g_up, n_ff, stream_);
        prefill::mmq::swiglu_clamped_quantize(x.g_gate, x.g_up, x.g_x8, w.down.gguf_type, tile, n_ff, 0.0f, stream_, nullptr, true);
        gguf_prod_q(x, ctx, w.down, x.g_x8, tile, x.mlp, E, stream_);
        add_norm(x.x, x.mlp, w.post_ffw, g_.post_eps, rows, E, stream_);
        if (l + 1 < g_.n_layers)
            kernels::rms_norm_rows(x.x, m_.layer(l + 1).attn_norm, x.xn, rows, E, g_.rms_eps, stream_);
        else
            kernels::rms_norm_rows(x.x, m_.output_norm(), x.xn, rows, E, g_.rms_eps, stream_);
        if (m_.has_drafter())
            for (int j = 0; j < kTaps; ++j)
                if (m_.tap_layer(j) == l) drafter_tap(j, x.x, rows);
    }
    if (head <= 0) return;
    const Mat& hm = m_.head();
    gguf_prod(x, ctx, hm, x.xn, E, rows, tile, x.hraw, hm.rows, stream_);
    softcap_rows(x.hraw + (size_t) (rows - head) * (size_t) hm.rows, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits,
                 stream_);
}

// A GGUF target's prompt chunk (up to kChunk rows): instead of cutting it into kRows windows and rerunning all 52 layers
// for every 16 tokens, run one 52-layer forward over the whole chunk with 64-row MMQ tiles for the projections and MLP,
// and one QuarkKV attention call per layer. The residual, staged K/V, projections and draft taps reuse PromptPath's planes.
void Session::body_gguf_chunk(int rows, int64_t pos0, const int32_t* tokens, const std::vector<SegKv>& caches,
                              int draft_r0, cudaStream_t st) {
    PromptPath& pp = sh_->prompt;
    Shared& x = *x_;
    const int E = g_.n_embd, n_ff = g_.n_ff;
    const int qd = g_.n_head * g_.hd, kd = g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    constexpr int tile = 64;
    pp.stage_tokens(tokens, rows, pos0, st);
    const int32_t* tok = pp.gguf_io();
    const int32_t* pos = pp.gguf_io() + kChunk;
    float* xres = pp.x_rows();
    float* norm = pp.gguf_tmp();
    float* qg = pp.gguf_qg();
    float* qp = pp.gguf_qp();
    float* att = pp.gguf_att();
    float* mlp = pp.gguf_mlp();
    float* dacc = pp.gguf_dacc();
    prefill::mmq::Context& ctx = *x.g_mmq;
    const Mat& em = m_.embedding();
    kernels::iq_embed_rows(em.gguf_type, em.w, kernels::iq_row_bytes(em.gguf_type, E), tok, rows, E, xres, st);
    kernels::rms_norm_rows(xres, x.g_ones, norm, rows, E, g_.rms_eps, st);
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape shp = w.sh;
        if (l > 0) kernels::rms_norm_rows(xres, w.attn_norm, norm, rows, E, g_.rms_eps, st);
        for (int r0 = 0; r0 < rows; r0 += tile) {
            const int n = std::min(tile, rows - r0);
            const int32_t bnd[2] = {0, n};
            cudaMemcpyAsync(x.g_bounds, bnd, 8, cudaMemcpyHostToDevice, st);
            const float* xn = norm + (size_t) r0 * E;
            float* q = qg + (size_t) r0 * QG;
            gguf_prod(x, ctx, w.q, xn, E, n, tile, q, QG, st);
            gguf_prod(x, ctx, w.g, xn, E, n, tile, q + qd, QG, st);
            gguf_prod(x, ctx, w.k, xn, E, n, tile, q + 2 * qd, QG, st);
            gguf_prod(x, ctx, w.v, xn, E, n, tile, q + 2 * qd + kd, QG, st);
        }
        Prep p;
        p.q = qg, p.k = qg + 2 * qd, p.v = qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = shp, p.kv_type = m_.layer_kv_type(l), p.q_out = qp;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp, a.pos0 = pos0, a.gate = qg + qd, a.ld_gate = QG, a.sh = shp, a.kv_type = m_.layer_kv_type(l);
        a.kv = caches[(size_t) l];
        a.stage_k = norm, a.stage_v = mlp, a.stage_bytes = pp.gguf_stage_bytes();
        a.out = att;
        attn_prompt(a, rows, st);
        for (int r0 = 0; r0 < rows; r0 += tile) {
            const int n = std::min(tile, rows - r0);
            const int32_t bnd[2] = {0, n};
            cudaMemcpyAsync(x.g_bounds, bnd, 8, cudaMemcpyHostToDevice, st);
            float* xr = xres + (size_t) r0 * E;
            float* on = norm + (size_t) r0 * E;
            gguf_prod(x, ctx, w.o, att + (size_t) r0 * qd, qd, n, tile, on, E, st);
            add_norm(xr, on, w.post_attn, g_.post_eps, n, E, st);
            kernels::rms_norm_rows(xr, w.ffn_norm, on, n, E, g_.rms_eps, st);
            gguf_prod(x, ctx, w.gate, on, E, n, tile, x.g_gate, n_ff, st);
            gguf_prod(x, ctx, w.up, on, E, n, tile, x.g_up, n_ff, st);
            prefill::mmq::swiglu_clamped_quantize(x.g_gate, x.g_up, x.g_x8, w.down.gguf_type, tile, n_ff, 0.0f, st, nullptr,
                                                  true);
            gguf_prod_q(x, ctx, w.down, x.g_x8, tile, mlp + (size_t) r0 * E, E, st);
            add_norm(xr, mlp + (size_t) r0 * E, w.post_ffw, g_.post_eps, n, E, st);
        }
        if (m_.has_drafter() && draft_r0 < rows)
            for (int j = 0; j < kTaps; ++j)
                if (m_.tap_layer(j) == l)
                    for (int t0 = draft_r0; t0 < rows; t0 += tile) {
                        const int n = std::min(tile, rows - t0);
                        wg::pack(xres + (size_t) t0 * E, E, E, n, pp.gguf_act(), st);
                        wg::Call c;
                        c.fmt = wg::Format::Nvfp4;
                        c.K = E;
                        c.m[0] = {m_.drafter().fc[j].w, m_.drafter().fc[j].rows, m_.drafter().fc[j].scale,
                                  j == 0 ? dacc + (size_t) t0 * E : norm, E};
                        wg::gemm(c, pp.gguf_act(), n, x.ws, st);
                        if (j > 0)
                            bk::add_scaled(dacc + (size_t) t0 * E, norm, nullptr, (int64_t) n * E, st);
                    }
    }
}


void Session::layers(Shared& x, int l0, int l1, int rows, int64_t full_keys, cudaStream_t st, bool tree) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        product(x, w.qgkv, x.qg, QG, rows, x.act, st);
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree ? x.tree : nullptr;
        p.warm_keys = kWarmKeys;
        attn_prep(p, rows, st);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        attn_rows(a, qd, rows, st);
        product(x, w.o, x.tmp, E, rows, x.act, st);
        // the post-attention norm and residual, then the MLP's input
        add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // the MLP: gate and up in one call, their SwiGLU out as the down product's bf16 rows
        {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, g_.n_ff};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, g_.n_ff};
            c.n = 2;
            c.epi = wg::Epilogue::SwiGLU;
            c.act_out = x.act_h;
            wg::gemm(c, x.act, rows, x.ws, st);
        }
        product(x, w.down, x.mlp, E, rows, x.act_h, st);
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j) {
            if (m_.tap_layer(j) != l) continue;
            if (m_.card_of(l) == 0) drafter_tap(j, x.x, rows);
            else if (sh_->split->tap[(size_t) j]) bk::copy_from_mapped(sh_->split->tap[(size_t) j], x.x, (int64_t) rows * E, st);   // [split]
        }
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                             const int32_t* offsets) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    sp.row_offsets = offsets;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::museglimmer

