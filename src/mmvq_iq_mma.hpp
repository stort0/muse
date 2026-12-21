#pragma once

#include <cstdint>

namespace muse {

// Tensor-core (mma.sync m16n8k32 s8) multi-column MMVQ for IQ4_XS / IQ3_XXS weights.
// Every output element is BITWISE equal to basalt::kernels::iq_mmvq's multi-column path
// (same Split<T>::apply arithmetic and the same lane/warp reduction tree).
// Returns false when the shape is outside the fast path so the caller can fall back.
bool mmvq_iq4xs_mma(const void* weights, const void* x_q8_1, float* y,
                    int n_in, int n_out, int ncols, void* stream);
bool mmvq_iq3xxs_mma(const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream);
bool mmvq_iq3s_mma(const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int ncols, void* stream);

// Dual-matrix variants: two same-format matrices (gate and up) with equal shapes
// in one launch, filling the grid tail and removing one kernel launch.
bool mmvq_iq4xs_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                         int n_in, int n_out, int ncols, void* stream);
bool mmvq_iq3xxs_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                          int n_in, int n_out, int ncols, void* stream);
bool mmvq_iq3s_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                        int n_in, int n_out, int ncols, void* stream);

// Exact Q4_K decode MMVQ (one weight pass over up to 16 columns), bitwise equal to iq_mmvq's
// multi-column Q4_K path: same per-lane k order, per-call float dot expression, and warp sum.
bool mmvq_q4k_mma(const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream);

// Repack a GGML IQ4_XS/IQ3_S/IQ3_XXS matrix into the tiled decode layout using tmp as scratch.
bool repack_iq_tiled(void* weights, void* tmp, int nblocks, int nb, int blk);

}  // namespace muse
