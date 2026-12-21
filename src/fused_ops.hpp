#pragma once

namespace muse {

// One launch replacing Basalt's post-attention add_norm followed by rms_norm_rows
// for the GGML MLP path.  Writes the updated residual to x and the normalized row
// to y (overwriting the attention product after it is consumed).
bool fused_post_attn_norm(float* x, float* y, const float* w_post, float eps_post,
                          const float* w_ffn, float eps_ffn, int rows, int width, void* stream);

// Copy one fp32 row to `rows` consecutive rows starting at row `first`.
bool broadcast_row_f32(float* dst, const float* src, int width, int first, int rows, void* stream);

// Fused post-attention add_norm + FFN rms_norm and MMQ activation quantization: updates the
// residual x, optionally writes the normalized row to y_out, and quantizes xq in MMQ's
// block_q8_1_mmq layout for weights of `quant_type` (GGML type ids: IQ4_XS/IQ3_S/IQ3_XXS D4, Q4_K DS4).
bool fused_post_attn_norm_mmq(float* x, const float* attn_out, float* y_out, const float* w_post, float eps_post,
                              const float* w_ffn, float eps_ffn, int rows, int width,
                              void* xq, int quant_type, void* stream);

}  // namespace muse
