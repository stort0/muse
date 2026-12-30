#include "session.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "mmvq_iq_mma.hpp"
#include "fused_ops.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/spec/dflash2_block.hpp"
#include "program/tokenizer/pretok_cased.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>
#include <tuple>

namespace muse {

namespace fp4d = basalt::prefill::fp4_dense;
namespace mmq = basalt::prefill::mmq;
namespace dflash2 = basalt::spec::dflash2;

static void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

void Engine::cleanup() {
    if (stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); stream = nullptr; }
    for (RingCheckpoint& c : checkpoints_) {
        if (c.data) cudaFreeHost(c.data);
        c = RingCheckpoint{};
    }
    vision.reset();
    m.destroy();
}

bool Engine::encode_image(const std::string& path, int max_image_tokens, std::vector<float>& rows, int& n_rows,
                          std::string& err) {
    if (!vision) vision = std::make_unique<VisionCpu>();
    if (!vision->loaded() && !vision->load(m.man, max_image_tokens, err)) return false;
    return vision->encode_file(path, rows, n_rows, err);
}

bool Engine::init(const std::string& manifest_path, int64_t ctx, int spec_drafts, int prompt_chunk, std::string& err) {
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) { err = "cannot create CUDA stream"; return false; }
    if (!m.load(manifest_path, ctx, spec_drafts > 0, prompt_chunk, err)) return false;

    basalt::kernels::iq_set_mmvq_mma(true);

    std::string vj, mj, tj;
    if (!read_blob(m.man, "vocab", vj, err) || !read_blob(m.man, "merges", mj, err) ||
        !read_blob(m.man, "token_types", tj, err)) return false;
    tokenizer.set_pretokenize(pretok_museglimmer);
    tokenizer.set_ignore_merges(true);
    if (!tokenizer.load(vj, mj, tj, tokenizer_error)) {
        err = "tokenizer: " + tokenizer_error;
        return false;
    }

    // initialize MMQ identity map
    std::vector<int32_t> iota((size_t) m.S.max_rows);
    for (int i = 0; i < m.S.max_rows; ++i) iota[(size_t) i] = i;
    cudaMemcpyAsync(m.S.iota_dev, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice, stream);
    int32_t b[2] = {0, 0};
    cudaMemcpyAsync(m.S.bounds_dev, b, sizeof b, cudaMemcpyHostToDevice, stream);

    // All working arenas are allocated above.  Basalt still has two lazy paths: its MMQ
    // stream-k scratch pool (sized by the chosen tile width, which depends on the row count)
    // and CUDA module loading for kernels first launched during inference.  Exercise every
    // path now so nothing is allocated or loaded after the reported free-VRAM line.
    {
        std::vector<int> rowset;
        rowset.push_back(m.prompt_chunk);
        for (int r = 121; r >= 1; r -= 8) {
            if (r < m.prompt_chunk) rowset.push_back(r);
        }
        std::sort(rowset.begin(), rowset.end(), std::greater<int>());
        rowset.erase(std::unique(rowset.begin(), rowset.end()), rowset.end());

        std::set<std::tuple<int, int64_t, int64_t>> seen;
        std::vector<const Linear*> unique;
        for (int l = 0; l < m.cfg.n_layers; ++l) {
            const Layer& L = m.layers[(size_t) l];
            for (const Linear* x : {&L.gate, &L.up, &L.down}) {
                if (x->kind == LinKind::Ggml && seen.insert({x->type, x->rows, x->cols}).second)
                    unique.push_back(x);
            }
        }
        for (int rows : rowset) {
            int32_t bounds[2] = {0, rows};
            cudaMemcpyAsync(m.S.bounds_dev, bounds, sizeof bounds, cudaMemcpyHostToDevice, stream);
            for (const Linear* x : unique) {
                float* dst = x->rows == m.cfg.n_ff ? m.S.gate : m.S.tmp;
                mmq_run(*x, m.S.xq, dst, rows);
            }
        }
        int32_t bounds[2] = {0, 0};
        cudaMemcpyAsync(m.S.bounds_dev, bounds, sizeof bounds, cudaMemcpyHostToDevice, stream);

        int32_t toks[16] = {};
        if (!forward_prompt_chunk(toks, 1, 0, err)) return false;
        if (m.has_drafter && !drafter_commit(m.S.dacc, 1, 0, err)) return false;
        if (!forward_decode(toks, 16, 0, err)) return false;
        if (m.has_drafter) {
            if (!drafter_commit(m.S.dacc, 16, 0, err)) return false;
            // The drafter's stated chances run high; softer scores (x 0.6) spend more nodes on alternatives near the root.
            float scale[16];
            std::fill(scale, scale + 16, 0.6f);
            cudaMemcpy(m.S.dtree_scale, scale, sizeof scale, cudaMemcpyHostToDevice);
            basalt::kernels::DraftTree tree;
            if (!drafter_draft(0, 16, 15, tree, err)) return false;
            // the tree window's kernels, on a two-branch tree
            tree.n_nodes = 3;
            for (int k = 0; k < 3; ++k) { tree.tokens[k] = 0; tree.parent[k] = k ? 0 : -1; tree.depth[k] = k ? 1 : 0; }
            const int path[2] = {0, 2};
            if (!forward_decode(toks, 3, 0, err, &tree) || !keep_tree_path(path, 2, 0, err)) return false;
            draft_from = 0;
            draft_end = 0;
        }
        SampleOptions gopt;
        gopt.greedy = true;
        std::vector<int32_t> picks;
        if (!sample_rows(m.S.logits, 1, gopt, 0, picks, err)) return false;
        SampleOptions sopt;
        sopt.greedy = false;
        sopt.temperature = 0.8f;
        sopt.top_p = 0.95f;
        sopt.top_k = 20.0f;
        sopt.seed = 0;
        if (!sample_rows(m.S.logits, 1, sopt, 0, picks, err)) return false;
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) { err = std::string("CUDA warmup: ") + cudaGetErrorString(ce); return false; }
    }

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("CUDA init: ") + cudaGetErrorString(e); return false; }
    m.print_memory("loaded");
    return true;
}

mm::SegKv Engine::seg_of(int l) const {
    const KvLayer& c = m.kv[(size_t) l];
    mm::SegKv s;
    s.k = c.k; s.v = c.v; s.cap = c.cap; s.cs = c.cs; s.vcs = c.vcs;
    return s;
}

int64_t Engine::full_keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return k;
}

basalt::kernels::RopeSpec Engine::draft_rope() const {
    basalt::kernels::RopeSpec r;
    r.rot = m.draftw.hd;
    r.theta = m.draftw.rope_base;
    return r;
}

void Engine::mmq_run(const Linear& l, const void* xq, float* dst, int rows) {
    mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = nullptr;
    p.ids = nullptr;
    p.total_rows = rows;
    p.max_rows = rows;
    p.opt_rows = 0;
    p.dst = dst;
    p.ld_dst = l.rows;
    p.tiled = l.tiled;
    static_cast<mmq::Context*>(m.mmq_ctx)->run(p, stream);
}

bool Engine::stage_tokens_positions(const int32_t* tokens, int rows, int64_t pos0,
                                    const basalt::kernels::DraftTree* tree) {
    std::vector<int32_t> pos((size_t) rows);
    for (int i = 0; i < rows; ++i) pos[(size_t) i] = (int32_t) (pos0 + (tree ? tree->depth[i] : i));
    cudaMemcpyAsync(m.S.tok_dev, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(m.S.pos_dev, pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice, stream);
    return true;
}

bool Engine::forward_prompt_chunk(const int32_t* tokens, int rows, int64_t pos0, std::string& err,
                                  const std::vector<ImageEmbedding>* images, bool last_chunk, bool taps) {
    const Config& g = m.cfg;
    if (rows > 0 && pos0 + rows - 1 > kv_write_max_) kv_write_max_ = pos0 + rows - 1;
    Scratch& S = m.S;
    const int E = g.n_embd, F = g.n_ff;
    const int64_t qd = S.qd, kd = S.kd, QG = S.QG;
    const float qscale = g.q_scale / std::sqrt((float) g.hd);

    if (!stage_tokens_positions(tokens, rows, pos0)) return false;
    basalt::kernels::PdlScope pdl(true, true);
    int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(S.bounds_dev, bounds, sizeof bounds, cudaMemcpyHostToDevice, stream);

    mm::embed_rows(m.embed.w, m.embed.scale, m.embed.rows, S.tok_dev, rows, E, g.eps, S.x, stream, true);
    if (images) {
        for (const ImageEmbedding& im : *images) {
            const int64_t b = std::max<int64_t>(im.start, pos0);
            const int64_t e = std::min<int64_t>(im.start + im.n_rows, pos0 + rows);
            if (e <= b) continue;
            const cudaError_t ce = cudaMemcpyAsync(S.x + (size_t) (b - pos0) * E,
                                                   im.rows.data() + (size_t) (b - im.start) * E,
                                                   (size_t) (e - b) * E * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("image embedding upload: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }

    for (int l = 0; l < g.n_layers; ++l) {
        const Layer& L = m.layers[(size_t) l];

        // attention: W4A4 NVFP4 products + tensor-core flash attention
        fp4d::rms_norm_quantize(S.x, L.attn_norm, g.eps, rows, E, S.a4, S.gs, nullptr, stream);
        fp4d::product(L.qgkv.w, L.qgkv.scale, QG, E, S.a4, S.gs, rows, S.qg, QG, false, stream);

        mm::Prep p;
        p.q = S.qg;
        p.k = S.qg + 2 * qd;
        p.v = S.qg + 2 * qd + kd;
        p.ldq = p.ldk = p.ldv = QG;
        p.pos = S.pos_dev;
        p.q_scale = qscale;
        p.rope = L.rope;
        p.eps = g.eps;
        p.sh = L.sh;
        p.kv_type = L.kv_type;
        p.q_out = S.qp;
        p.kv.at.n = 0;
        p.kv.c[0] = seg_of(l);
        p.tree = nullptr;
        p.warm_keys = 0;
        mm::attn_prep(p, rows, stream);

        const bool last_layer = (l + 1 == g.n_layers);
        // A non-final prompt chunk only feeds the KV cache of its last layer; its
        // residual is never read.  A final chunk only needs the final row's
        // residual from the last layer for the LM head.
        if (last_layer && !last_chunk) break;
        const bool tail_row = last_layer && rows > 1;

        mm::AttnPrompt a;
        a.q = tail_row ? S.qp + (size_t) (rows - 1) * qd : S.qp;
        a.pos0 = tail_row ? pos0 + rows - 1 : pos0;
        a.gate = tail_row ? S.qg + (size_t) (rows - 1) * QG + qd : S.qg + qd;
        a.ld_gate = QG;
        a.sh = L.sh;
        a.kv_type = L.kv_type;
        a.kv = seg_of(l);
        a.out = S.att;
        const int ar = tail_row ? 1 : rows;
        mm::attn_prompt(a, ar, stream);

        fp4d::quantize(S.att, ar, qd, qd, S.a4, S.gs, stream);
        fp4d::product(L.o.w, L.o.scale, E, qd, S.a4, S.gs, ar, S.tmp, E, false, stream);
        float* xrow = tail_row ? S.x + (size_t) (rows - 1) * E : S.x;
        const bool ggml_gate = L.gate.kind == LinKind::Ggml;
        const bool same_type = ggml_gate && L.gate.type == L.up.type;
        bool fused_q = false;
        if (ggml_gate)
            fused_q = fused_post_attn_norm_mmq(xrow, S.tmp, same_type ? nullptr : S.tmp,
                                               L.post_attn, g.post_eps, L.ffn_norm, g.eps,
                                               ar, E, S.xq, L.gate.type, stream);
        if (!fused_q && !fused_post_attn_norm(xrow, S.tmp, L.post_attn, g.post_eps, L.ffn_norm, g.eps,
                                              ar, E, stream)) {
            mm::add_norm(xrow, S.tmp, L.post_attn, g.post_eps, ar, E, stream);
            basalt::kernels::rms_norm_rows(xrow, L.ffn_norm, S.tmp, ar, E, g.eps, stream);
        }

        // MLP: IQ3_S / IQ3_XXS / Q4_K through MMQ, fused SwiGLU + q8_1 requant
        if (ggml_gate) {
            if (!fused_q) mmq::quantize(S.tmp, nullptr, S.xq, L.gate.type, E, E, ar, stream);
            mmq_run(L.gate, S.xq, S.gate, ar);
            if (L.up.type != L.gate.type) mmq::quantize(S.tmp, nullptr, S.xq, L.up.type, E, E, ar, stream);
            mmq_run(L.up, S.xq, S.up, ar);
            // unclamped SwiGLU + quantization for the down matrix
            mmq::swiglu_clamped_quantize(S.gate, S.up, S.xq, L.down.type, ar, F, 0.0f, stream, nullptr, true);
            mmq_run(L.down, S.xq, S.tmp, ar);
        } else {
            // NVFP4 MLP fallback (W4A16 through wgemm): useful for validation against basalt
            basalt::kernels::wgemm::pack(S.tmp, E, E, ar, S.act, stream);
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.epi = wg::Epilogue::SwiGLU;
            c.n = 2;
            c.m[0] = {L.gate.w, L.gate.rows, L.gate.scale, S.gate, L.gate.rows};
            c.m[1] = {L.up.w, L.up.rows, L.up.scale, nullptr, L.up.rows};
            c.act_out = S.up;   // bf16 rows
            wg::gemm(c, S.act, ar, S.ws, stream);
            wg::Call d;
            d.fmt = wg::Format::Nvfp4;
            d.K = F;
            d.n = 1;
            d.m[0] = {L.down.w, L.down.rows, L.down.scale, S.tmp, L.down.rows};
            wg::gemm(d, S.up, ar, S.ws, stream);
        }
        mm::add_norm(xrow, S.tmp, L.post_ffw, g.post_eps, ar, E, stream);
        // drafter context taps
        if (m.has_drafter && taps) {
            bool has_tap = false;
            for (int tap : g.d_taps) if (tap == l) { has_tap = true; break; }
            if (has_tap) fp4d::quantize(S.x, rows, E, E, S.a4, S.gs, stream);
            for (size_t j = 0; j < g.d_taps.size(); ++j) {
                if (g.d_taps[j] != l) continue;
                if (tail_row) {
                    // (not used by the current tap layers; keep full rows if it happens)
                    return false;
                }
                const Linear& fc = m.draftw.fc[j];
                fp4d::product(fc.w, fc.scale, fc.rows, E, S.a4, S.gs, rows, S.dacc, fc.rows, j > 0, stream);
            }
        }
    }
    return true;
}

bool Engine::forward_decode(const int32_t* tokens, int rows, int64_t pos0, std::string& err,
                            const basalt::kernels::DraftTree* tree) {
    const Config& g = m.cfg;
    Scratch& S = m.S;
    const int E = g.n_embd, F = g.n_ff;
    const int64_t qd = S.qd, kd = S.kd, QG = S.QG;
    const float qscale = g.q_scale / std::sqrt((float) g.hd);

    if (tree && (rows > 16 || rows > tree->n_nodes || !S.tree_tab)) { err = "bad draft tree window"; return false; }
    if (rows > 0 && pos0 + rows - 1 > kv_write_max_) kv_write_max_ = pos0 + rows - 1;
    if (!stage_tokens_positions(tokens, rows, pos0, tree)) return false;
    if (tree) {
        int32_t tab[16 * mm::kTreeSlots] = {};
        for (int r = 0; r < rows; ++r) {
            int32_t* row = tab + (size_t) r * mm::kTreeSlots;
            row[0] = (int32_t) pos0;
            for (int u = r; u >= 0; u = tree->parent[u]) row[1 + tree->depth[u]] = (int32_t) (pos0 + u);
        }
        cudaMemcpyAsync(S.tree_tab, tab, (size_t) rows * mm::kTreeSlots * 4, cudaMemcpyHostToDevice, stream);
    }
    basalt::kernels::PdlScope pdl(true, true);
    mm::embed_rows(m.embed.w, m.embed.scale, m.embed.rows, S.tok_dev, rows, E, g.eps, S.x, stream, true);
    const int64_t full_keys = full_keys_of(pos0 + rows - 1);
    bool act_is_attn_norm = false;

    for (int l = 0; l < g.n_layers; ++l) {
        const Layer& L = m.layers[(size_t) l];

        if (!act_is_attn_norm)
            wg::norm_pack(S.x, L.attn_norm, g.eps, E, rows, S.act, nullptr, stream);
        act_is_attn_norm = false;
        {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.n = 1;
            c.m[0] = {L.qgkv.w, L.qgkv.rows, L.qgkv.scale, S.qg, QG};
            wg::gemm(c, S.act, rows, S.ws, stream);
        }

        mm::Prep p;
        p.q = S.qg;
        p.k = S.qg + 2 * qd;
        p.v = S.qg + 2 * qd + kd;
        p.ldq = p.ldk = p.ldv = QG;
        p.pos = S.pos_dev;
        p.q_scale = qscale;
        p.rope = L.rope;
        p.eps = g.eps;
        p.sh = L.sh;
        p.kv_type = L.kv_type;
        p.q_out = S.qp;
        p.kv.at.n = 0;
        p.kv.c[0] = seg_of(l);
        p.tree = tree ? S.tree_tab : nullptr;
        p.warm_keys = 8192;
        mm::attn_prep(p, rows, stream);

        mm::Attn a;
        a.q = S.qp;
        a.pos = S.pos_dev;
        a.gate = S.qg + qd;
        a.ld_gate = QG;
        a.sh = L.sh;
        a.kv_type = L.kv_type;
        mm::KvSegs kvs;
        kvs.at.n = 0;
        kvs.c[0] = seg_of(l);
        a.kv = kvs;
        const int64_t last_pos1 = pos0 + rows;
        a.max_keys = L.sh.window > 0 ? std::min<int64_t>(L.sh.window, last_pos1) : last_pos1;
        a.scratch = S.attn_scratch;
        a.act = S.act;
        a.tree = tree ? S.tree_tab : nullptr;
        mm::attn_decode(a, rows, stream);
        {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = qd;
            c.n = 1;
            c.m[0] = {L.o.w, L.o.rows, L.o.scale, S.tmp, E};
            wg::gemm(c, S.act, rows, S.ws, stream);
        }
        if (L.gate.kind == LinKind::Ggml) {
            if (!fused_post_attn_norm(S.x, S.tmp, L.post_attn, g.post_eps, L.ffn_norm, g.eps,
                                      rows, E, stream)) {
                mm::add_norm(S.x, S.tmp, L.post_attn, g.post_eps, rows, E, stream);
                basalt::kernels::rms_norm_rows(S.x, L.ffn_norm, S.tmp, rows, E, g.eps, stream);
            }
            basalt::kernels::quantize_q8_1_rows(S.tmp, rows, E, S.xq_dec_e, stream);
            auto mmvq_one = [&](const Linear& L, const void* xq, float* dst, int nc) -> bool {
                if (!L.tiled || nc < 1) return false;
                if (L.type == 23) return mmvq_iq4xs_mma(L.w, xq, dst, (int) L.cols, (int) L.rows, nc, stream);
                if (L.type == 21) return mmvq_iq3s_mma(L.w, xq, dst, (int) L.cols, (int) L.rows, nc, stream);
                if (L.type == 18) return mmvq_iq3xxs_mma(L.w, xq, dst, (int) L.cols, (int) L.rows, nc, stream);
                return false;
            };
            auto mmvq_two = [&](int type, const void* w0, const void* w1, const void* xq, float* d0, float* d1,
                                int cols, int nout, int nc) -> bool {
                if (type == 23) return mmvq_iq4xs_mma_dual(w0, w1, xq, d0, d1, cols, nout, nc, stream);
                if (type == 21) return mmvq_iq3s_mma_dual(w0, w1, xq, d0, d1, cols, nout, nc, stream);
                if (type == 18) return mmvq_iq3xxs_mma_dual(w0, w1, xq, d0, d1, cols, nout, nc, stream);
                return false;
            };
            auto mlp_mmvq = [&](const Linear& L, const void* xq, float* dst) {
                if (L.tiled) {
                    const size_t xrow = (size_t) (L.cols / 32) * 36;
                    if (rows > 8 && mmvq_one(L, xq, dst, rows)) return;
                    for (int c0 = 0; c0 < rows; c0 += 8) {
                        const int nc = std::min(8, rows - c0);
                        mmvq_one(L, (const uint8_t*) xq + (size_t) c0 * xrow, dst + (size_t) c0 * L.rows, nc);
                    }
                    return;
                }
                if (L.type == 12 && mmvq_q4k_mma(L.w, xq, dst, (int) L.cols, (int) L.rows, rows, stream)) return;
                basalt::kernels::iq_mmvq(L.type, L.w, xq, dst, (int) L.cols, (int) L.rows, rows, stream);
            };
            bool paired = false;
            const bool can_dual = rows > 1 && L.gate.tiled && L.up.tiled && L.gate.type == L.up.type &&
                                  L.gate.rows == L.up.rows &&
                                  (L.gate.type == 23 || L.gate.type == 21 || L.gate.type == 18);
            if (can_dual && rows > 8) {
                paired = mmvq_two(L.gate.type, L.gate.w, L.up.w, S.xq_dec_e, S.gate, S.up,
                                  (int) L.gate.cols, (int) L.gate.rows, rows);
            }
            if (can_dual && !paired) {
                paired = true;
                const size_t xrow = (size_t) (L.gate.cols / 32) * 36;
                for (int c0 = 0; c0 < rows; c0 += 8) {
                    const int nc = std::min(8, rows - c0);
                    const void* x = (const uint8_t*) S.xq_dec_e + (size_t) c0 * xrow;
                    float* dg = S.gate + (size_t) c0 * L.gate.rows;
                    float* du = S.up + (size_t) c0 * L.up.rows;
                    if (nc >= 2 && mmvq_two(L.gate.type, L.gate.w, L.up.w, x, dg, du, (int) L.gate.cols,
                                            (int) L.gate.rows, nc))
                        continue;
                    mmvq_one(L.gate, x, dg, nc);
                    mmvq_one(L.up, x, du, nc);
                }
            }
            if (!paired) {
                mlp_mmvq(L.gate, S.xq_dec_e, S.gate);
                mlp_mmvq(L.up, S.xq_dec_e, S.up);
            }
            basalt::kernels::native_swiglu_quantize_q8_1(S.gate, S.up, S.xq_dec_h, F, rows, stream);
            mlp_mmvq(L.down, S.xq_dec_h, S.tmp);
        } else {
            mm::add_norm(S.x, S.tmp, L.post_attn, g.post_eps, rows, E, stream);
            basalt::kernels::rms_norm_rows(S.x, L.ffn_norm, S.tmp, rows, E, g.eps, stream);
            wg::pack(S.tmp, E, E, rows, S.act, stream);
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.epi = wg::Epilogue::SwiGLU;
            c.n = 2;
            c.m[0] = {L.gate.w, L.gate.rows, L.gate.scale, S.gate, L.gate.rows};
            c.m[1] = {L.up.w, L.up.rows, L.up.scale, nullptr, L.up.rows};
            c.act_out = S.up;
            wg::gemm(c, S.act, rows, S.ws, stream);
            wg::Call d;
            d.fmt = wg::Format::Nvfp4;
            d.K = F;
            d.n = 1;
            d.m[0] = {L.down.w, L.down.rows, L.down.scale, S.tmp, L.down.rows};
            wg::gemm(d, S.up, rows, S.ws, stream);
        }
        bool has_tap = false;
        if (m.has_drafter) {
            for (int tap : g.d_taps)
                if (tap == l) { has_tap = true; break; }
        }
        if (!has_tap && l + 1 < g.n_layers) {
            // add_norm + next layer's attn rms/norm_pack in one launch (same bits).
            const Layer& next = m.layers[(size_t) l + 1];
            mm::add_norm_pack(S.x, S.tmp, L.post_ffw, g.post_eps, next.attn_norm, g.eps, S.act, rows, E, stream);
            act_is_attn_norm = true;
        } else {
            mm::add_norm(S.x, S.tmp, L.post_ffw, g.post_eps, rows, E, stream);
            if (has_tap) {
                for (size_t j = 0; j < g.d_taps.size(); ++j) {
                    if (g.d_taps[j] != l) continue;
                    wg::pack(S.x, E, E, rows, S.act, stream);
                    wg::Call c;
                    c.fmt = wg::Format::Nvfp4;
                    c.K = E;
                    c.n = 1;
                    const bool fuse_add = j > 0 && rows <= 8;
                    if (fuse_add) c.epi = wg::Epilogue::Add;
                    c.m[0] = {m.draftw.fc[j].w, m.draftw.fc[j].rows, m.draftw.fc[j].scale,
                              (j == 0 || fuse_add) ? S.dacc : S.tmp, E};
                    wg::gemm(c, S.act, rows, S.ws, stream);
                    if (j > 0 && !fuse_add)
                        basalt::kernels::add_scaled(S.dacc, S.tmp, nullptr, (int64_t) rows * E, stream);
                }
            }
        }
    }
    head_from_x(S.x, rows, true);
    return true;
}

bool Engine::keep_tree_path(const int* path, int len, int64_t pos0, std::string& err) {
    if (len <= 1 || path[len - 1] == len - 1) return true;   // already in place (nodes on a path only rise)
    if (len > 16 || m.cfg.n_layers > mm::kTreeLayers) { err = "bad draft tree path"; return false; }
    mm::TreeCompact tc;
    tc.n = m.cfg.n_layers;
    for (int l = 0; l < tc.n; ++l) {
        tc.c[l] = seg_of(l);
        tc.cell_bytes[l] = (int32_t) mm::kv_cell_bytes(m.layers[(size_t) l].kv_type, m.cfg.n_kv, m.cfg.hd);
    }
    tc.w0 = pos0;
    tc.len = len;
    for (int k = 0; k < len; ++k) tc.path[k] = path[k];
    mm::tree_compact(tc, stream);
    const size_t E = (size_t) m.cfg.n_embd;
    for (int k = 1; k < len; ++k)   // rising, so no source is overwritten before it is read
        if (path[k] != k)
            cudaMemcpyAsync(m.S.dacc + (size_t) k * E, m.S.dacc + (size_t) path[k] * E, E * 4, cudaMemcpyDeviceToDevice, stream);
    return true;
}

bool Engine::head_from_x(const float* x_rows, int rows, bool softcap) {
    const Config& g = m.cfg;
    Scratch& S = m.S;
    const int E = g.n_embd;
    basalt::kernels::rms_norm_rows(x_rows, m.output_norm, S.tmp, rows, E, g.eps, stream);
    wg::pack(S.tmp, E, E, rows, S.act, stream);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = E;
    c.n = 1;
    c.m[0] = {m.head.w, m.head.rows, m.head.scale, S.hraw, m.head.rows};
    wg::gemm(c, S.act, rows, S.ws, stream);
    if (softcap) mm::softcap_rows(S.hraw, m.head.rows, rows, g.n_vocab, g.out_mult, g.softcap, S.logits, stream);
    return true;
}

void Engine::clear_prompt_cache() {
    prompt_cache_valid_ = false;
    prompt_cache_tokens_.clear();
    prompt_cache_swa_from_ = 0;
    for (RingCheckpoint& c : checkpoints_) c.pos = 0;
}

// The copies are ordered on `stream` with the forwards around them, and the host side is pinned, so nothing waits here.
bool Engine::copy_rings(uint8_t* host, bool save, std::string& err) {
    size_t off = 0;
    cudaError_t ce = cudaSuccess;
    auto copy = [&](void* dev, size_t bytes) {
        if (ce == cudaSuccess && host)
            ce = save ? cudaMemcpyAsync(host + off, dev, bytes, cudaMemcpyDeviceToHost, stream)
                      : cudaMemcpyAsync(dev, host + off, bytes, cudaMemcpyHostToDevice, stream);
        off += bytes;
    };
    for (int l = 0; l < m.cfg.n_layers; ++l) {
        if (!m.cfg.swa[(size_t) l]) continue;
        const KvLayer& c = m.kv[(size_t) l];
        copy(c.k, (size_t) (c.cs * c.cap));
        copy(c.v, (size_t) (c.vcs * c.cap));
    }
    if (m.has_drafter) copy(m.draft_ring_buf, m.draft_ring_bytes);
    checkpoint_bytes_ = off;
    if (ce != cudaSuccess) { err = std::string("prompt cache checkpoint: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool Engine::save_checkpoint(int64_t pos, std::string& err) {
    if (!checkpoints_on_) return true;
    RingCheckpoint& c = checkpoints_[0].pos <= checkpoints_[1].pos ? checkpoints_[0] : checkpoints_[1];
    c.pos = 0;
    if (!c.data) {
        if (!checkpoint_bytes_ && !copy_rings(nullptr, true, err)) return false;
        if (checkpoint_bytes_ && cudaMallocHost((void**) &c.data, checkpoint_bytes_) != cudaSuccess) c.data = nullptr;
        if (!c.data) {   // the cache then only lasts while the rings still hold the window
            cudaGetLastError();
            checkpoints_on_ = false;
            return true;
        }
    }
    if (!copy_rings(c.data, true, err)) return false;
    c.pos = pos;
    c.draft_from = draft_from;
    c.draft_end = draft_end;
    return true;
}

bool Engine::restore_checkpoint(const RingCheckpoint& c, std::string& err) {
    if (!copy_rings(c.data, false, err)) return false;
    draft_from = c.draft_from;
    draft_end = c.draft_end;
    return true;
}

bool Engine::prefill(const int32_t* tokens, int64_t n, std::string& err, const std::vector<ImageEmbedding>* images,
                     int64_t start) {
    if (n <= 0) { err = "empty prompt"; return false; }
    if (start < 0 || start >= n) { err = "empty prompt prefill range"; return false; }
    int64_t off = start;
    int last_rows = 0;
    while (off < n) {
        const int rows = (int) std::min<int64_t>(m.prompt_chunk, n - off);
        // A prompt chunk that ends a drafter ring's cells or more before the end cannot be reached by any future
        // draft block; its taps and drafter K/V are never read. Target attention still writes its KV cache.
        const bool taps = !m.has_drafter || off + rows + m.draft_ring_cap > n;
        if (!forward_prompt_chunk(tokens + off, rows, off, err, images, off + rows >= n, taps)) return false;
        if (m.has_drafter) {
            if (taps) {
                if (!drafter_commit(m.S.dacc, rows, off, err)) return false;
            } else {
                draft_from = draft_end = off + rows;
            }
        }
        last_rows = rows;
        off += rows;
        if (prefill_checkpoints_ && off % m.prompt_chunk == 0 && off + 2 * (int64_t) m.prompt_chunk > n &&
            !save_checkpoint(off, err)) return false;
    }
    // logits of the last prompt token from the last chunk's residual
    const int E = m.cfg.n_embd;
    head_from_x(m.S.x + (size_t) (last_rows - 1) * E, 1, true);
    return true;
}

bool Engine::drafter_commit(const float* dacc, int n, int64_t pos, std::string& err) {
    if (!m.has_drafter || n <= 0) return true;
    const DraftWeights& D = m.draftw;
    Scratch& S = m.S;
    const int E = m.cfg.n_embd;
    const int kd = D.n_kv * D.hd;

    const bool fp4_commit = n >= 64 && D.layers[0].k.rows % 128 == 0 && E % 256 == 0;
    if (fp4_commit) fp4d::rms_norm_quantize(dacc, D.hidden_norm, D.eps, n, E, S.a4, S.gs, nullptr, stream);
    else wg::norm_pack(dacc, D.hidden_norm, D.eps, E, n, S.act, nullptr, stream);
    std::vector<int32_t> p3((size_t) n * 3);
    for (int t = 0; t < n; ++t) p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(S.dcpos, p3.data(), p3.size() * 4, cudaMemcpyHostToDevice, stream);
    basalt::kernels::PdlScope pdl(true, true);

    const basalt::kernels::RopeSpec rope = draft_rope();
    for (int l = 0; l < D.n_layers; ++l) {
        const DraftLayer& L = D.layers[(size_t) l];
        if (fp4_commit) {
            fp4d::product(L.k.w, L.k.scale, L.k.rows, E, S.a4, S.gs, n, S.dck, kd, false, stream);
            fp4d::product(L.v.w, L.v.scale, L.v.rows, E, S.a4, S.gs, n, S.dcv, kd, false, stream);
        } else {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.n = 2;
            c.m[0] = {L.k.w, L.k.rows, L.k.scale, S.dck, kd};
            c.m[1] = {L.v.w, L.v.rows, L.v.scale, S.dcv, kd};
            wg::gemm(c, S.act, n, S.ws, stream);
        }
        basalt::kernels::attn_qk_prepare(nullptr, S.dck, S.dcv, nullptr, L.k_norm, D.eps, rope, S.dcpos, n, 0, D.n_kv,
                                         nullptr, m.draft_ring_k[(size_t) l], m.draft_ring_v[(size_t) l], pos, stream,
                                         D.hd, false, m.draft_ring_cap, nullptr);
    }
    if (pos == 0 || pos > draft_end || pos < draft_from) draft_from = pos;
    draft_end = pos + n;
    (void) err;
    return true;
}

namespace {

struct DraftOps {
    const Model& m;
    const DraftWeights& w;
    void* abuf;
    float* xn;
    const wg::Workspace& ws;
    cudaStream_t stream;

    dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return w.n_ff; }
    const void* norm(dflash2::Kind, int, const float* x, const float* nw, int R) {
        wg::norm_pack(x, nw, w.eps, m.cfg.n_embd, R, abuf, xn, stream);
        return abuf;
    }
    const void* act(dflash2::Kind, int, const float* x, int cols, int R) {
        wg::pack(x, cols, cols, R, abuf, stream);
        return abuf;
    }
    void prod(dflash2::Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        if (k == dflash2::Kind::ConvA || k == dflash2::Kind::ConvF) {
            const int64_t dyn = 4 * (int64_t) m.cfg.n_embd / w.conv_group;
            c.fmt = wg::Format::Bf16;
            c.K = m.cfg.n_embd;
            c.n = 1;
            c.m[0] = {reinterpret_cast<const uint8_t*>(k == dflash2::Kind::ConvA ? L.conv_a : L.conv_f), dyn, nullptr, y, dyn};
        } else {
            const Linear& M = k == dflash2::Kind::O ? L.o : L.down;
            c.fmt = wg::Format::Nvfp4;
            c.K = M.cols;
            c.n = 1;
            c.m[0] = {M.w, M.rows, M.scale, y, M.rows};
        }
        wg::gemm(c, a, R, ws, stream);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.cfg.n_embd;
        c.n = 3;
        c.m[0] = {L.q.w, L.q.rows, L.q.scale, q, L.q.rows};
        c.m[1] = {L.k.w, L.k.rows, L.k.scale, k, L.k.rows};
        c.m[2] = {L.v.w, L.v.rows, L.v.scale, v, L.v.rows};
        wg::gemm(c, a, R, ws, stream);
    }
    void swiglu(int l, const float*, const void* a, float* h, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.cfg.n_embd;
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        c.m[0] = {L.gate.w, L.gate.rows, L.gate.scale, h, L.gate.rows};
        c.m[1] = {L.up.w, L.up.rows, L.up.scale, nullptr, L.up.rows};
        wg::gemm(c, a, R, ws, stream);
    }
    void swiglu_bf16(int l, const void* a, void* out16, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.cfg.n_embd;
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        c.m[0] = {L.gate.w, L.gate.rows, L.gate.scale, nullptr, L.gate.rows};
        c.m[1] = {L.up.w, L.up.rows, L.up.scale, nullptr, L.up.rows};
        c.act_out = out16;
        wg::gemm(c, a, R, ws, stream);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.cfg.n_embd;
        c.n = 2;
        c.m[0] = {L.k.w, L.k.rows, L.k.scale, k, L.k.rows};
        c.m[1] = {L.v.w, L.v.rows, L.v.scale, v, L.v.rows};
        wg::gemm(c, a, n, ws, stream);
    }
};

}  // namespace

bool Engine::drafter_draft(int32_t anchor, int64_t pos, int max_drafts, basalt::kernels::DraftTree& tree, std::string& err) {
    tree.n_nodes = 0;
    if (!m.has_drafter) return true;
    const DraftWeights& D = m.draftw;
    Scratch& S = m.S;
    const int B = D.block;
    const int E = m.cfg.n_embd;
    if (B < 2 || B > S.draft_rows) { err = "bad drafter block"; return false; }
    max_drafts = std::clamp(max_drafts, 1, B - 1);

    int32_t ht[16];
    int32_t hp[16 * 3];
    ht[0] = anchor;
    for (int i = 1; i < B; ++i) ht[i] = D.mask;
    for (int i = 0; i < B; ++i) {
        hp[i * 3] = hp[i * 3 + 1] = hp[i * 3 + 2] = (int32_t) (pos + i);
    }
    cudaMemcpyAsync(S.dtok, ht, (size_t) B * 4, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(S.dbpos, hp, sizeof hp, cudaMemcpyHostToDevice, stream);
    basalt::kernels::PdlScope pdl(true, true);

    // block input embeddings: the anchor and mask rows, without the model's embedding norm;
    // rows 1..B-1 are the same mask row, so embed it once and copy it.
    mm::embed_rows(m.embed.w, m.embed.scale, m.embed.rows, S.dtok, 2, E, m.cfg.eps, S.dx, stream, false);
    if (B > 2 && !broadcast_row_f32(S.dx, S.dx + E, E, 2, B - 2, stream)) {
        err = "drafter embed broadcast failed";
        return false;
    }

    dflash2::Shape sh;
    sh.H = E;
    sh.n_head = D.n_head; sh.n_kv = D.n_kv; sh.head_dim = D.hd;
    sh.conv_group = D.conv_group;
    sh.ld_dyn = 4 * (int64_t) E / D.conv_group;
    sh.window = D.window;
    sh.eps = D.eps;
    sh.rope = draft_rope();

    dflash2::Scratch<float> sc;
    sc.x = S.dx; sc.xn = S.dxn; sc.dyn = S.ddyn; sc.bh = S.dbh;
    sc.bq = S.dbq; sc.bk = S.dck; sc.bv = S.dcv;
    sc.bqo = S.dbqo; sc.battn = S.attn_scratch; sc.bao = S.dbao;
    sc.tmp = S.dtmp; sc.h = S.dh; sc.bpos = S.dbpos;
    sc.act16 = S.dact;
    sc.act16_out = reinterpret_cast<uint16_t*>(S.dh);

    dflash2::Seg sg;
    sg.dk = m.draft_ring_k.data();
    sg.dv = m.draft_ring_v.data();
    sg.pos = pos;
    sg.B = B;
    sg.cap = m.draft_ring_cap;
    sg.min_pos = std::clamp<int64_t>(draft_from, 0, pos);
    sg.pos_dev = nullptr;

    DraftOps ops{m, D, S.dact, S.dxn, S.ws, stream};
    int r0[2] = {0, B};
    dflash2::block_layers(ops, D.n_layers, sh, sc, &sg, 1, r0, B, m.draft_ring_cap, stream);

    const int Rh = max_drafts;
    wg::norm_pack(S.dx + E, D.norm, D.eps, E, Rh, S.dact, nullptr, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = E;
        c.n = 1;
        c.m[0] = {m.head.w, m.head.rows, m.head.scale, S.hraw, m.head.rows};
        wg::gemm(c, S.dact, Rh, S.ws, stream);
    }
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = E;
        c.n = 1;
        c.m[0] = {reinterpret_cast<const uint8_t*>(D.sel_h), D.rank, nullptr, S.dsel, D.rank};
        wg::gemm(c, S.dact, Rh, S.ws, stream);
    }
    basalt::kernels::row_logprobs(S.hraw, Rh, m.cfg.n_vocab, S.dtok + 1, D.top_k, S.dlp, S.dlp_scratch, stream, m.head.rows);
    auto* dtree = static_cast<basalt::kernels::DraftTree*>(S.dtree);
    basalt::kernels::candidate_tree(S.dlp, basalt::kernels::kLogprobStride, D.top_k, S.dsel, D.pred, D.succ, D.rank, S.dtok,
                                    Rh, Rh + 1, dtree, stream, S.dtree_scale, S.dtree_scale, S.dpairs);
    cudaMemcpyAsync(&tree, dtree, sizeof tree, cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) { err = std::string("drafter: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool Engine::sample_rows(const float* logits, int rows, const SampleOptions& opt, uint64_t counter,
                         std::vector<int32_t>& picks, std::string& err) {
    basalt::kernels::SamplerParams sp;
    if (opt.greedy || opt.temperature <= 0.0f) {
        sp.greedy = true;
        sp.temperature = 0.0f;
    } else {
        sp.greedy = false;
        sp.temperature = opt.temperature;
        sp.top_p = opt.top_p;
        sp.top_k = (int) opt.top_k;
        sp.seed = opt.seed;
        sp.counter = counter;
    }
    basalt::kernels::sample_tokens(logits, rows, m.cfg.n_vocab, nullptr, 0, sp, m.S.pick_dev, stream);
    picks.resize((size_t) rows);
    cudaMemcpyAsync(picks.data(), m.S.pick_dev, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) { err = std::string("sample: ") + cudaGetErrorString(ce); return false; }
    return true;
}

bool Engine::score_tokens(const int32_t* tokens, int64_t n, double& nll, int64_t& scored, std::string& err) {
    prompt_cache_valid_ = false;
    nll = 0.0;
    scored = 0;
    if (n < 2) { err = "score needs at least two tokens"; return false; }
    if (n > m.context) { err = "score input does not fit in context"; return false; }
    const int V = m.cfg.n_vocab;
    std::vector<float> row((size_t) 16 * V);
    for (int64_t t0 = 0; t0 < n; t0 += 16) {
        const int T = (int) std::min<int64_t>(16, n - t0);
        if (!forward_decode(tokens + t0, T, t0, err)) return false;
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) { err = std::string("score sync: ") + cudaGetErrorString(ce); return false; }
        ce = cudaMemcpy(row.data(), m.S.logits, (size_t) T * V * 4, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) { err = std::string("score copy: ") + cudaGetErrorString(ce); return false; }
        for (int r = 0; r < T; ++r) {
            const int64_t idx = t0 + r + 1;
            if (idx >= n) break;
            const float* lg = row.data() + (size_t) r * V;
            float mx = -1e30f;
            for (int i = 0; i < V; ++i) if (lg[i] > mx) mx = lg[i];
            double sum = 0.0;
            for (int i = 0; i < V; ++i) sum += std::exp((double) (lg[i] - mx));
            const int tok = tokens[idx];
            const double lp = (double) lg[tok] - (double) mx - std::log(sum);
            nll += -lp;
            ++scored;
        }
    }
    return true;
}

bool Engine::generate(const std::vector<int32_t>& prompt, int max_new, int spec_drafts, const SampleOptions& opt,
                      bool stop_eos, std::vector<int32_t>& out_tokens, GenStats& stats, std::string& err,
                      const std::vector<ImageEmbedding>* images, const std::vector<int32_t>* stop_tokens,
                      const std::function<void(int32_t)>& on_token) {
    out_tokens.clear();
    stats = GenStats{};
    stats.prompt_tokens = (int64_t) prompt.size();
    if (prompt.empty()) { err = "empty prompt"; return false; }
    if ((int64_t) prompt.size() + 1 > m.context) { err = "prompt does not fit in context"; return false; }
    if (max_new < 0) max_new = 0;  // <= 0 means uncapped (bounded only by stop/context)

    int64_t cache_start = 0;
    int64_t old_swa_from = prompt_cache_swa_from_;
    const RingCheckpoint* restore = nullptr;
    const bool has_images = images && !images->empty();
    if (!has_images && prompt_cache_valid_ && !prompt_cache_tokens_.empty() && prompt.size() > 1) {
        const size_t limit = std::min(prompt_cache_tokens_.size(), prompt.size() - 1);
        size_t common = 0;
        while (common < limit && prompt_cache_tokens_[common] == prompt[common]) ++common;
        // Prompt chunks are processed in fixed `prompt_chunk` slices from position 0. Reuse only whole slices:
        // prefix chunks then have the exact same row counts as a full prefill, while a partial slice would be
        // recomputed with a different row tile (some prompt GEMM/attention paths reduce in row-tile-dependent order).
        const int64_t aligned = ((int64_t) common / m.prompt_chunk) * m.prompt_chunk;
        if (aligned > 0) {
            bool has_swa = false;
            for (char c : m.cfg.swa) if (c) { has_swa = true; break; }
            bool swa_ok = true;
            if (has_swa) {
                const int64_t need_lo = std::max<int64_t>(0, aligned - (int64_t) m.cfg.window + 1);
                swa_ok = old_swa_from <= need_lo;
            }
            if (swa_ok) {
                cache_start = aligned;
            } else {
                for (const RingCheckpoint& c : checkpoints_) {
                    if (c.pos <= cache_start || c.pos > aligned) continue;
                    cache_start = c.pos;
                    restore = &c;
                }
            }
        }
    }
    // Checkpoints past the reused prefix belong to other tokens (the rest stay valid: this prompt shares them).
    for (RingCheckpoint& c : checkpoints_) if (c.pos > cache_start) c.pos = 0;
    prefill_checkpoints_ = !has_images;
    if (restore) {
        prompt_cache_valid_ = false;
        if (!restore_checkpoint(*restore, err)) return false;
        old_swa_from = std::max<int64_t>(0, cache_start - (int64_t) m.cfg.window + 1);
    } else if (m.has_drafter && cache_start > 0) {
        const int64_t old_res_from = std::max<int64_t>(draft_from, draft_end - m.draft_ring_cap);
        if (old_res_from < cache_start && draft_end >= cache_start) {
            draft_from = old_res_from;
        } else {
            draft_from = draft_end = cache_start;
        }
    }
    prompt_cache_valid_ = false;
    kv_write_max_ = -1;

    auto t0 = std::chrono::steady_clock::now();
    if (!prefill(prompt.data(), (int64_t) prompt.size(), err, images, cache_start)) return false;
    stats.cached_tokens = cache_start;

    uint64_t sample_counter = 0;
    std::vector<int32_t> picks;
    if (!sample_rows(m.S.logits, 1, opt, sample_counter++, picks, err)) return false;
    int32_t cur = picks[0];
    out_tokens.push_back(cur);
    if (on_token) on_token(cur);
    stats.generated = 1;
    auto t1 = std::chrono::steady_clock::now();
    stats.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const bool greedy = opt.greedy || opt.temperature <= 0.0f;
    int spec = greedy ? spec_drafts : 0;
    if (!m.has_drafter) spec = 0;
    // The drafter's candidates are verified as a best-first tree: up to 16 rows cost only ~11% more than 8, and spending
    // them on alternatives near the root pays more than a deeper chain unless the drafter is sure (the tree is then deep).
    const int spec_cap = std::min(spec, 15);
    // Nodes come best first, so the first 8 are a tree too: keep to those when the rest should add under half a token.
    constexpr float kWideGain = 0.5f;
    auto verify_rows = [&](const basalt::kernels::DraftTree& t) {
        if (t.n_nodes <= 8) return t.n_nodes;
        float p[32] = {1.0f}, gain = 0.0f;
        for (int k = 1; k < t.n_nodes; ++k) { p[k] = p[t.parent[k]] * t.edge_p[k]; if (k >= 8) gain += p[k]; }
        return gain > kWideGain ? t.n_nodes : 8;
    };
    int64_t pos = (int64_t) prompt.size();
    auto t2 = std::chrono::steady_clock::now();

    auto is_stop_tok = [&](int32_t t) {
        if (stop_tokens) return std::find(stop_tokens->begin(), stop_tokens->end(), t) != stop_tokens->end();
        return stop_eos && t == m.cfg.eos_id;
    };
    bool stop = is_stop_tok(cur);
    auto at_limit = [&]() { return max_new > 0 && (int64_t) out_tokens.size() >= (int64_t) max_new; };

    while (!stop && !at_limit() && pos < m.context) {
        bool can_draft = spec_cap > 0 && m.has_drafter && pos >= 1 && (pos - 1) >= draft_from && pos <= draft_end &&
                         m.context - pos >= m.draftw.block;
        if (can_draft) {
            int max_d = (int) std::min<int64_t>(spec_cap, m.context - pos - 1);
            // the target adds one token itself, so more drafts than that cannot be used
            if (max_new > 0) max_d = (int) std::min<int64_t>(max_d, (int64_t) max_new - (int64_t) out_tokens.size() - 1);
            if (max_d <= 0) can_draft = false;
            if (can_draft) {
                basalt::kernels::DraftTree tree;
                if (!drafter_draft(cur, pos, max_d, tree, err)) return false;
                const int T = verify_rows(tree);
                if (T <= 1) can_draft = false;
                if (can_draft) {
                    bool chain = true;   // a tree without branches is a plain window, whose rows share their key reads
                    for (int k = 1; k < T; ++k) chain = chain && tree.parent[k] == k - 1;
                    if (!forward_decode(tree.tokens, T, pos, err, chain ? nullptr : &tree)) return false;
                    if (!sample_rows(m.S.logits, T, opt, sample_counter++, picks, err)) return false;
                    // the kept path: from the root, the child holding its parent's pick
                    int path[16] = {0}, drafts[16], L = 1;
                    for (int c = 1; c < T; ++c)
                        if (tree.parent[c] == path[L - 1] && tree.tokens[c] == picks[(size_t) path[L - 1]]) {
                            drafts[L - 1] = tree.tokens[c];
                            path[L++] = c;
                        }
                    const int acc = L - 1;
                    const int32_t next_token = picks[(size_t) path[acc]];
                    bool cont = true;
                    for (int j = 0; j < acc && cont; ++j) {
                        out_tokens.push_back(drafts[j]);
                        if (on_token) on_token(drafts[j]);
                        ++stats.generated;
                        if (is_stop_tok(drafts[j])) stop = true;
                        if (at_limit()) cont = false;
                    }
                    if (cont && !stop) {
                        out_tokens.push_back(next_token);
                        if (on_token) on_token(next_token);
                        ++stats.generated;
                        if (is_stop_tok(next_token)) stop = true;
                        if (at_limit()) cont = false;
                    }
                    ++stats.rounds;
                    stats.drafted += T - 1;
                    stats.accepted += acc;
                    stats.decoded_rows += T;
                    if (!cont || stop) break;
                    if (!chain && !keep_tree_path(path, L, pos, err)) return false;
                    if (!drafter_commit(m.S.dacc, L, pos, err)) return false;
                    pos += L;
                    cur = next_token;
                    continue;
                }
            }
        }
        // plain one-token step
        if (!forward_decode(&cur, 1, pos, err)) return false;
        if (!sample_rows(m.S.logits, 1, opt, sample_counter++, picks, err)) return false;
        int32_t next_token = picks[0];
        if (m.has_drafter) {
            if (!drafter_commit(m.S.dacc, 1, pos, err)) return false;
        }
        pos += 1;
        cur = next_token;
        out_tokens.push_back(cur);
        if (on_token) on_token(cur);
        ++stats.generated;
        ++stats.rounds;
        stats.decoded_rows += 1;
        if (is_stop_tok(cur)) stop = true;
    }
    auto t3 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) { err = std::string("CUDA sync: ") + cudaGetErrorString(ce); return false; }
    if (!has_images) {
        // Only cache the prompt prefix: its KV was produced by the prompt path, so reusing it gives bit-identical
        // results to a full prefill. Generated-token KV comes from the decode path (different arithmetic) and is
        // intentionally not reused as a prompt prefix.
        int64_t swa_from = 0;
        bool has_swa = false;
        for (char c : m.cfg.swa) if (c) { has_swa = true; break; }
        if (has_swa) {
            const int64_t cap = m.ring_cells();
            const int64_t lower = kv_write_max_ >= 0 ? kv_write_max_ - cap + 1 : 0;
            swa_from = std::max<int64_t>(0, lower);
            if (cache_start > 0) swa_from = std::max<int64_t>(swa_from, old_swa_from);
        }
        prompt_cache_tokens_ = prompt;
        prompt_cache_swa_from_ = swa_from;
        prompt_cache_valid_ = true;
    }
    return true;
}

}  // namespace muse
