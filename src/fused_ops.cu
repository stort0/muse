#include "fused_ops.hpp"
#include "basalt/kernels/pdl.hpp"

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace muse {
namespace {

constexpr int kThreads = 512;
constexpr int kAddThreads = 256;
constexpr int kAddHeld = 32;   // 256-thread add_norm's sum order
constexpr int kHeld = 16;      // 512-thread residual / rms_norm_rows order

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(kThreads)
post_attn_norm_kernel(float* __restrict__ x, float* __restrict__ y,
                      const float* __restrict__ w_post, float eps_post,
                      const float* __restrict__ w_ffn, float eps_ffn, int width) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    __shared__ float ys[kAddHeld * kAddThreads];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n = (width - tid + kThreads - 1) / kThreads;
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    const float* yr_in = y + (size_t) r * width;
    float* yr = y + (size_t) r * width;
    float wv[kHeld], nv[kHeld], xv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int idx = tid + j * kThreads;
        wv[j] = j < n ? w_post[idx] : 0.f;
        nv[j] = j < n ? w_ffn[idx] : 0.f;
        xv[j] = j < n ? xr[idx] : 0.f;   // residual already produced before the previous product
    }
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();

    // add_norm's sum of squares: first 256 threads, thread t holds t, t+256, ...; keep y in shared for phase B
    const int n1 = tid < kAddThreads ? (width - tid + kAddThreads - 1) / kAddThreads : 0;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kAddHeld; ++j) {
        if (j < n1) {
            const int idx = tid + j * kAddThreads;
            const float yv = yr_in[idx];
            ys[idx] = yv;
            ss = __fmaf_rn(yv, yv, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0 && warp < kAddThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kAddThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps_post);
    __syncthreads();   // part is reused

    // Updated residual in 512-thread order, then rms_norm_rows' sum in that order.
    float yv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int idx = tid + j * kThreads;
        yv[j] = j < n ? ys[idx] : 0.f;
    }
    float rs = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) {
            const int idx = tid + j * kThreads;
            xv[j] = __fmaf_rn(__fmul_rn(yv[j], inv), wv[j], xv[j]);
            xr[idx] = xv[j];
            rs = fmaf(xv[j], xv[j], rs);
        }
    rs = warp_sum(rs);
    __syncthreads();
    if (lane == 0) part[warp] = rs;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += part[i];
    const float scale = rsqrtf(t / (float) width + eps_ffn);
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) yr[tid + j * kThreads] = xv[j] * scale * nv[j];
}

enum FusedQMode : int { kQMMQD4 = 1, kQMMQDS4 = 2 };

struct alignas(4) fused_q8_mmq_block {
    union {
        float d4[4];
        __half2 ds4[4];
    };
    int8_t qs[128];
};
static_assert(sizeof(fused_q8_mmq_block) == 144, "mmq q8 block layout");

// The prompt MMQ quantizer is compiled with --use_fast_math; these reproduce its exact
// arithmetic (approximate reciprocal, FTZ multiply and the fast roundf sequence).
__device__ __forceinline__ float fused_rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float fused_mul_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float fused_add_rz_ftz(float a, float b) {
    float r;
    asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ signed char fused_mmq_q8_clamp(const float v) {
    const float r = truncf(fused_add_rz_ftz(v, copysignf(0.5f, v)));
    return (signed char) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}

template <int Mode, bool WriteY>
__global__ void __launch_bounds__(kThreads)
post_attn_norm_q8_kernel(float* __restrict__ x, const float* __restrict__ y_in, float* __restrict__ y_out,
                         const float* __restrict__ w_post, float eps_post,
                         const float* __restrict__ w_ffn, float eps_ffn, int width,
                         void* __restrict__ xq) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = blockIdx.x;
    const int rows = (int) gridDim.x;
    float* xr = x + (size_t) r * width;
    const float* yr_in = y_in + (size_t) r * width;
    float* yr = y_out ? y_out + (size_t) r * width : nullptr;

    const int n1 = tid < kAddThreads ? (width - tid + kAddThreads - 1) / kAddThreads : 0;
    float y1[kAddHeld];
#pragma unroll
    for (int j = 0; j < kAddHeld; ++j) y1[j] = j < n1 ? yr_in[tid + j * kAddThreads] : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kAddHeld; ++j)
        if (j < n1) ss = __fmaf_rn(y1[j], y1[j], ss);
    ss = warp_sum(ss);
    if (lane == 0 && warp < kAddThreads / 32) part[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
        for (int i = 0; i < kAddThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(total / (float) width + eps_post);
    __syncthreads();

    const int n = (width - tid + kThreads - 1) / kThreads;
    float xv[kHeld], yv_in[kHeld], wv[kHeld], nv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int idx = tid + j * kThreads;
        yv_in[j] = j < n ? yr_in[idx] : 0.f;
        xv[j] = j < n ? xr[idx] : 0.f;
        wv[j] = j < n ? w_post[idx] : 0.f;
        nv[j] = j < n ? w_ffn[idx] : 0.f;
    }
    float rs = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld; ++j)
        if (j < n) {
            const int idx = tid + j * kThreads;
            xv[j] = __fmaf_rn(__fmul_rn(yv_in[j], inv), wv[j], xv[j]);
            xr[idx] = xv[j];
            rs = fmaf(xv[j], xv[j], rs);
        }
    rs = warp_sum(rs);
    __syncthreads();
    if (lane == 0) part[warp] = rs;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += part[i];
    const float scale = rsqrtf(t / (float) width + eps_ffn);
    fused_q8_mmq_block* qm = reinterpret_cast<fused_q8_mmq_block*>(xq);
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        if (j < n) {
            const int idx = tid + j * kThreads;
            const float val = __fmul_rn(__fmul_rn(xv[j], scale), nv[j]);
            if constexpr (WriteY) yr[idx] = val;
            float amax = fabsf(val);
#pragma unroll
            for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float d = 0.0f;
            signed char q = 0;
            if (amax > 0.0f) {
                float d_inv = fused_mul_ftz(fused_rcp_approx(amax), 127.0f);
                d = fused_rcp_approx(d_inv);
                if constexpr (Mode == kQMMQDS4) {
                    if (d > basalt::kernels::kHalfMax) {
                        d = basalt::kernels::kHalfMax;
                        d_inv = fused_rcp_approx(d);
                    }
                }
                q = fused_mmq_q8_clamp(fused_mul_ftz(val, d_inv));
            }
            float sum = 0.0f;
            if constexpr (Mode == kQMMQDS4) {
                int isum = (int) q;
#pragma unroll
                for (int o = 16; o; o >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, o);
                sum = fused_mul_ftz(d, (float) isum);
            }
            const int k_block = idx / 128;
            const int iqs = idx & 127;
            const int ib = k_block * rows + r;
            const int grp = iqs >> 5;
            qm[ib].qs[iqs] = q;
            if ((iqs & 31) == 0) {
                if constexpr (Mode == kQMMQDS4) qm[ib].ds4[grp] = basalt::kernels::q8_1_ds(d, sum);
                else qm[ib].d4[grp] = d;
            }
        }
    }
}


__global__ void broadcast_row_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int width,
                                         int first, int rows) {
    basalt::kernels::pdl_wait();
    basalt::kernels::pdl_launch_dependents();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const float v = src[c];
    for (int r = blockIdx.y; r < rows; r += gridDim.y)
        dst[(size_t) (first + r) * width + c] = v;
}

}  // namespace

bool broadcast_row_f32(float* dst, const float* src, int width, int first, int rows, void* stream) {
    if (!dst || !src || width <= 0 || rows <= 0) return true;
    const dim3 grid((unsigned) ((width + 255) / 256), (unsigned) rows);
    basalt::kernels::launch_pdl(broadcast_row_f32_kernel, grid, dim3(256), 0, static_cast<cudaStream_t>(stream),
                                dst, src, width, first, rows);
    return cudaGetLastError() == cudaSuccess;
}

bool fused_post_attn_norm(float* x, float* y, const float* w_post, float eps_post,
                          const float* w_ffn, float eps_ffn, int rows, int width, void* stream) {
    if (!x || !y || !w_post || !w_ffn || rows <= 0) return false;
    if (width <= 0 || width > kAddHeld * kAddThreads || width > kHeld * kThreads) return false;
    basalt::kernels::launch_pdl(post_attn_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0,
                                static_cast<cudaStream_t>(stream), x, y, w_post, eps_post, w_ffn, eps_ffn, width);
    return cudaGetLastError() == cudaSuccess;
}

bool fused_post_attn_norm_mmq(float* x, const float* attn_out, float* y_out, const float* w_post, float eps_post,
                              const float* w_ffn, float eps_ffn, int rows, int width,
                              void* xq, int quant_type, void* stream) {
    if (!x || !attn_out || !w_post || !w_ffn || !xq || rows <= 0) return false;
    if (width <= 0 || width % kThreads != 0 || width > kAddHeld * kAddThreads || width > kHeld * kThreads) return false;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (quant_type == 12) {   // Q4_K: DS4 layout
        if (y_out) basalt::kernels::launch_pdl(post_attn_norm_q8_kernel<kQMMQDS4, true>, dim3((unsigned) rows), dim3(kThreads), 0,
                                               st, x, attn_out, y_out, w_post, eps_post, w_ffn, eps_ffn, width, xq);
        else basalt::kernels::launch_pdl(post_attn_norm_q8_kernel<kQMMQDS4, false>, dim3((unsigned) rows), dim3(kThreads), 0,
                                         st, x, attn_out, y_out, w_post, eps_post, w_ffn, eps_ffn, width, xq);
    } else if (quant_type == 23 || quant_type == 21 || quant_type == 18) {   // IQ4_XS / IQ3_S / IQ3_XXS: D4 layout
        if (y_out) basalt::kernels::launch_pdl(post_attn_norm_q8_kernel<kQMMQD4, true>, dim3((unsigned) rows), dim3(kThreads), 0,
                                               st, x, attn_out, y_out, w_post, eps_post, w_ffn, eps_ffn, width, xq);
        else basalt::kernels::launch_pdl(post_attn_norm_q8_kernel<kQMMQD4, false>, dim3((unsigned) rows), dim3(kThreads), 0,
                                         st, x, attn_out, y_out, w_post, eps_post, w_ffn, eps_ffn, width, xq);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace muse
