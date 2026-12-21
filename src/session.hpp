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

    bool prefill(const int32_t* tokens, int64_t n, std::string& err, const std::vector<ImageEmbedding>* images = nullptr);
    bool forward_prompt_chunk(const int32_t* tokens, int rows, int64_t pos0, std::string& err,
                              const std::vector<ImageEmbedding>* images = nullptr, bool last_chunk = true,
                              bool taps = true);
    bool forward_decode(const int32_t* tokens, int rows, int64_t pos0, std::string& err);
    bool head_from_x(const float* x_rows, int rows, bool softcap);

    bool drafter_commit(const float* dacc, int n, int64_t pos, std::string& err);
    bool drafter_draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, int& n_ids, std::string& err);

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
    bool stage_tokens_positions(const int32_t* tokens, int rows, int64_t pos0);
};

}  // namespace muse
