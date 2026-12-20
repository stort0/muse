#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace muse {

struct Config {
    int n_layers = 0, n_embd = 0, n_ff = 0, n_head = 0, n_kv = 0, hd = 0, window = 0;
    int n_vocab = 0, vocab_rows = 0;
    float eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.f, rope_base = 5e5f, out_mult = 1.f, softcap = 20.f;
    std::vector<char> swa;
    int eos_id = 0, bos_id = 0;

    int d_layers = 0, d_block = 0, d_mask = 0, d_conv_group = 0, d_rank = 0, d_top_k = 0;
    int d_window = 0, d_n_head = 0, d_n_kv = 0, d_hd = 0, d_n_ff = 0;
    float d_rope_base = 5e5f, d_eps = 1e-5f;
    std::vector<int> d_taps;

    // Vision encoder (mmproj) geometry, run on the CPU from compressed weights in the pack.
    int image_token = 200092;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 14, v_merge = 2, v_temporal = 2;
    int v_grid = 32, v_proj_hidden = 0, v_max_image_tokens = 4096;
    float v_eps = 1e-5f, v_theta = 1e4f;
    std::vector<char> v_full;
};

enum class TensorKind { Nvfp4, Ggml, Bf16Raw, NormF32 };

struct TensorDesc {
    std::string key;
    TensorKind kind = TensorKind::Bf16Raw;
    int file = -1;
    uint64_t offset = 0, bytes = 0;
    int64_t rows = 0, cols = 0;
    int type_id = 0;
    int64_t aux_offset = -1;
    int flag = 0;   // centered norm
};

struct BlobDesc {
    int file = -1;
    uint64_t offset = 0, bytes = 0;
};

// A CPU-only weight (the mmproj / vision tower).  Kept out of Model's GPU arenas.
struct CpuTensorDesc {
    int type_id = 0;
    int file = -1;
    uint64_t offset = 0, bytes = 0;
};

struct Manifest {
    Config cfg;
    std::vector<std::string> files;
    std::unordered_map<std::string, BlobDesc> blobs;
    std::vector<TensorDesc> tensors;
    std::unordered_map<std::string, size_t> tensor_index;
    std::unordered_map<std::string, CpuTensorDesc> cpu_tensors;

    const TensorDesc& at(const std::string& key) const;
    bool has(const std::string& key) const { return tensor_index.count(key) != 0; }
};

bool load_manifest(const std::string& path, Manifest& out, std::string& err);
bool read_blob(const Manifest& man, const std::string& name, std::string& out, std::string& err);

}  // namespace muse
