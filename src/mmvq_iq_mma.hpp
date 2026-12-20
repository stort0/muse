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

}  // namespace muse
