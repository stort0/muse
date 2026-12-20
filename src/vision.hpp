// CPU-only Muse Glimmer vision encoder (mmproj): image preprocessing, 50-layer ViT, adapter and projection.
// Weights stay compressed in model.muse (MXFP8 / NVFP4_PLANES / BF16) and are expanded once to host BF16
// weights for AVX-512 BF16 GEMM; no VRAM is used.
#pragma once

#include "forward.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace muse {

class VisionCpu {
public:
    VisionCpu();
    ~VisionCpu();
    VisionCpu(const VisionCpu&) = delete;
    VisionCpu& operator=(const VisionCpu&) = delete;

    bool load(const Manifest& man, int max_image_tokens, std::string& err);
    bool loaded() const { return loaded_; }

    bool encode_file(const std::string& path, std::vector<float>& rows, int& n_rows, std::string& err);
    bool encode_bytes(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
};

}  // namespace muse
