#pragma once

namespace muse {

// One launch replacing Basalt's post-attention add_norm followed by rms_norm_rows
// for the GGML MLP path.  Writes the updated residual to x and the normalized row
// to y (overwriting the attention product after it is consumed).
bool fused_post_attn_norm(float* x, float* y, const float* w_post, float eps_post,
                          const float* w_ffn, float eps_ffn, int rows, int width, void* stream);

// Copy one fp32 row to `rows` consecutive rows starting at row `first`.
bool broadcast_row_f32(float* dst, const float* src, int width, int first, int rows, void* stream);

}  // namespace muse
