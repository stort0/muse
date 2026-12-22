#pragma once

#include "forward.hpp"

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <algorithm>
#include <string>
#include <vector>

namespace muse {

namespace wg = basalt::kernels::wgemm;
namespace mm = basalt::models::museglimmer;
namespace bk = basalt::kernels;

enum class LinKind { Nvfp4, Ggml };

struct Linear {
    LinKind kind = LinKind::Nvfp4;
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, cols = 0;
    int type = -1;   // ggml type for Ggml
    bool tiled = false;  // Ggml weights repacked as 16-row x 512-value tiles
};

struct Layer {
    mm::LayerShape sh;
    mm::RopeTab rope;
    mm::KvType kv_type = mm::KvType::F16;
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Linear qgkv, o, gate, up, down;
};

struct DraftLayer {
    Linear q, k, v, o, gate, up, down;
    const uint16_t *conv_a = nullptr, *conv_f = nullptr;
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;
};

struct DraftWeights {
    int n_layers = 0, block = 0, mask = 0, conv_group = 0, rank = 0, top_k = 0;
    int window = 0, n_head = 0, n_kv = 0, hd = 0, n_ff = 0;
    float eps = 1e-5f, rope_base = 5e5f;
    std::vector<Linear> fc;
    const float *hidden_norm = nullptr, *norm = nullptr;
    const uint16_t *sel_h = nullptr, *pred = nullptr, *succ = nullptr;
    std::vector<DraftLayer> layers;
};

struct Scratch {
    int max_rows = 0;       // max(prompt_chunk, 16)
    int draft_rows = 16;
    int64_t qd = 0, kd = 0, QG = 0;

    float *x = nullptr, *tmp = nullptr, *qg = nullptr, *qp = nullptr, *att = nullptr;
    float *gate = nullptr, *up = nullptr, *dacc = nullptr;
    uint16_t* act = nullptr;        // bf16 rows [max_rows][max(E, qd, F)]
    uint8_t *a4 = nullptr, *a4d = nullptr;
    float *gs = nullptr, *gsd = nullptr;
    uint8_t* xq = nullptr;          // MMQ quantized activation buffer
    uint8_t* xq_dec_e = nullptr;    // q8_1 for decode E cols, 16 rows
    uint8_t* xq_dec_h = nullptr;    // q8_1 for decode F cols, 16 rows
    float* attn_scratch = nullptr;  // target attn_decode scratch, shared by drafter block attention
    float* hraw = nullptr;          // [16][vocab_rows]
    float* logits = nullptr;        // [16][n_vocab]

    // drafter block scratch
    float *dx = nullptr, *dxn = nullptr, *ddyn = nullptr, *dbh = nullptr;
    float *dbq = nullptr, *dbk = nullptr, *dbv = nullptr, *dbqo = nullptr, *dbao = nullptr;
    float *dtmp = nullptr, *dh = nullptr;
    uint16_t* dact = nullptr;
    float *dck = nullptr, *dcv = nullptr;   // context keys/values [max_rows][d_kv*hd], also block bk/bv
    float *dsel = nullptr, *dlp = nullptr, *dlp_scratch = nullptr, *dpairs = nullptr;
    int32_t *dtok = nullptr, *dbpos = nullptr, *dcpos = nullptr, *dids = nullptr;
    float *dconf = nullptr;
    // draft tree: the drafter's best-first tree, its score scale by depth, and the window rows' key tables
    void *dtree = nullptr;          // basalt::kernels::DraftTree
    float *dtree_scale = nullptr;   // [16]
    int32_t *tree_tab = nullptr;    // [16][museglimmer::kTreeSlots]
    int32_t *bounds_dev = nullptr, *iota_dev = nullptr;
    int32_t *pick_dev = nullptr, *tok_dev = nullptr, *pos_dev = nullptr;

    // wgemm split-K workspace
    float* ws_partial = nullptr;
    int32_t* ws_tickets = nullptr;
    wg::Workspace ws;
};

struct KvLayer {
    void *k = nullptr, *v = nullptr;
    int64_t cap = 0, cs = 0, vcs = 0;
    mm::KvType type = mm::KvType::F16;
};

class Model {
public:
    Manifest man;
    Config cfg;

    uint8_t* weights_arena = nullptr;
    size_t weights_bytes = 0;
    void* embed_host = nullptr;      // mapped page-locked host copy of the token embedding
    void* embed_dev = nullptr;       // device pointer to embed_host (UVA) for kernels
    size_t embed_host_bytes = 0;
    float* scales_dev = nullptr;
    float* norms_dev = nullptr;
    size_t scale_count = 0, norm_count = 0;

    Linear embed, head;
    const float* output_norm = nullptr;
    std::vector<Layer> layers;

    bool has_drafter = false;
    DraftWeights draftw;

    float *rope_lo = nullptr, *rope_hi = nullptr;

    int64_t context = 0;
    int prompt_chunk = 256;
    uint8_t* kv_buf = nullptr;
    size_t kv_bytes = 0;
    std::vector<KvLayer> kv;
    // contiguous slices of kv_buf for each layer's K and V

    uint8_t* draft_ring_buf = nullptr;
    size_t draft_ring_bytes = 0;
    int64_t draft_ring_cap = 0;
    std::vector<uint16_t*> draft_ring_k, draft_ring_v;

    uint8_t* scratch_buf = nullptr;
    size_t scratch_bytes = 0;
    Scratch S;
    void* mmq_ctx = nullptr;   // basalt::prefill::mmq::Context*

    ~Model() { destroy(); }
    void destroy();

    bool load(const std::string& manifest_path, int64_t ctx, bool load_drafter, int prompt_chunk, std::string& err);
    void print_memory(const char* what) const;

    const Linear& blk_lin(int l, const char* name) const;
    mm::RopeTab layer_rope(int l) const;

    // A window ring holds one window plus the largest prompt chunk written in one call.  Prompt
    // attention tiles require whole 96-cell tiles; using prompt_chunk instead of basalt's fixed
    // 2048-row chunk saves ~70 MiB of KV at the default 256-row chunk.
    int64_t ring_cells() const { return ((int64_t) cfg.window + std::max(16, prompt_chunk) + 95) / 96 * 96; }
};

}  // namespace muse
