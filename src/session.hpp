#pragma once

#include "model.hpp"

#include "basalt/program/tokenizer.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "vision.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace muse {

struct ImageEmbedding {
    int64_t start = 0;
    int n_rows = 0;
    std::vector<float> rows;
};

struct SampleOptions {
    bool greedy = true;
    float temperature = 0.f;
    float top_p = 0.95f;
    float top_k = 20.f;
    uint64_t seed = 0;
};

struct GenStats {
    int64_t prompt_tokens = 0;
    int64_t generated = 0;
    int64_t rounds = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t decoded_rows = 0;
    int64_t cached_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
};

class Engine {
public:
    Model m;
    basalt::program::Tokenizer tokenizer;
    std::string tokenizer_error;
    cudaStream_t stream = nullptr;

    int64_t draft_from = 0, draft_end = 0;
    std::unique_ptr<VisionCpu> vision;

    ~Engine() { cleanup(); }
    void cleanup();
    bool init(const std::string& manifest_path, int64_t ctx, int spec_drafts, int prompt_chunk, std::string& err);
    bool encode_image(const std::string& path, int max_image_tokens, std::vector<float>& rows, int& n_rows, std::string& err);

    bool prefill(const int32_t* tokens, int64_t n, std::string& err, const std::vector<ImageEmbedding>* images = nullptr,
                 int64_t start = 0);
    // Drop the in-memory KV prompt prefix cache (the next generate fully prefills its prompt).
    void clear_prompt_cache();
    bool forward_prompt_chunk(const int32_t* tokens, int rows, int64_t pos0, std::string& err,
                              const std::vector<ImageEmbedding>* images = nullptr, bool last_chunk = true,
                              bool taps = true);
    // tree (optional): the rows are its first `rows` nodes, node t at position pos0 + depth(t) with its k/v in the cell
    // of pos0 + t; each row sees only its ancestors, so it gets the bits of a plain window over its own path.
    bool forward_decode(const int32_t* tokens, int rows, int64_t pos0, std::string& err,
                        const basalt::kernels::DraftTree* tree = nullptr);
    // Move a verified tree path (node path[k] at depth k) to rows 0 .. len - 1: KV cells and drafter taps.
    bool keep_tree_path(const int* path, int len, int64_t pos0, std::string& err);
    bool head_from_x(const float* x_rows, int rows, bool softcap);

    bool drafter_commit(const float* dacc, int n, int64_t pos, std::string& err);
    // Best-first draft tree of up to max_drafts + 1 nodes (node 0 = anchor), at most max_drafts deep.
    bool drafter_draft(int32_t anchor, int64_t pos, int max_drafts, basalt::kernels::DraftTree& tree, std::string& err);

    bool sample_rows(const float* logits, int rows, const SampleOptions& opt, uint64_t counter,
                     std::vector<int32_t>& picks, std::string& err);
    bool score_tokens(const int32_t* tokens, int64_t n, double& nll, int64_t& scored, std::string& err);

    bool generate(const std::vector<int32_t>& prompt, int max_new, int spec_drafts, const SampleOptions& opt,
                  bool stop_eos, std::vector<int32_t>& out_tokens, GenStats& stats, std::string& err,
                  const std::vector<ImageEmbedding>* images = nullptr,
                  const std::vector<int32_t>* stop_tokens = nullptr,
                  const std::function<void(int32_t)>& on_token = {});

private:
    mm::SegKv seg_of(int l) const;
    void mmq_run(const Linear& l, const void* xq, float* dst, int rows);
    int64_t full_keys_of(int64_t last) const;
    basalt::kernels::RopeSpec draft_rope() const;
    bool stage_tokens_positions(const int32_t* tokens, int rows, int64_t pos0,
                                const basalt::kernels::DraftTree* tree = nullptr);

    // Copy of the window rings (target and drafter) in pinned host memory, as they were after the prompt's first `pos`
    // tokens. A long reply overwrites the ring cells that the next prompt's reused prefix needs; the global layers' cells
    // are addressed by position and stay in place.
    struct RingCheckpoint {
        int64_t pos = 0;   // 0: empty
        int64_t draft_from = 0, draft_end = 0;
        uint8_t* data = nullptr;
    };
    bool copy_rings(uint8_t* host, bool save, std::string& err);
    bool save_checkpoint(int64_t pos, std::string& err);
    bool restore_checkpoint(const RingCheckpoint& c, std::string& err);
    // Checkpoints at the last two chunk boundaries of the cached prompt: the end of a prompt can be rendered differently
    // in the next one, which then still shares the boundary before it.
    RingCheckpoint checkpoints_[2];
    size_t checkpoint_bytes_ = 0;
    bool checkpoints_on_ = true;       // off when the pinned memory could not be allocated
    bool prefill_checkpoints_ = false; // the running prefill saves checkpoints

    // Prefix cache state for the single live KV cache. `prompt_cache_tokens_` is the last prompt token sequence
    // (prompt-path KV only; generated decode tokens are not cached). `prompt_cache_swa_from_` is the lowest cached
    // position still present in the sliding-window rings.
    bool prompt_cache_valid_ = false;
    std::vector<int32_t> prompt_cache_tokens_;
    int64_t prompt_cache_swa_from_ = 0;
    int64_t kv_write_max_ = -1;
};

}  // namespace muse
