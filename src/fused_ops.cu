#include "fused_ops.hpp"
#include "basalt/kernels/pdl.hpp"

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
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    const float* yr_in = y + (size_t) r * width;
    float* yr = y + (size_t) r * width;

    // add_norm's sum of squares: first 256 threads, thread t holds t, t+256, ...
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
    __syncthreads();   // part is reused

    // Updated residual in 512-thread order, then rms_norm_rows' sum in that order.
    const int n = (width - tid + kThreads - 1) / kThreads;
    float xv[kHeld], yv[kHeld], wv[kHeld], nv[kHeld];
#pragma unroll
    for (int j = 0; j < kHeld; ++j) {
        const int idx = tid + j * kThreads;
        yv[j] = j < n ? yr_in[idx] : 0.f;
        xv[j] = j < n ? xr[idx] : 0.f;
        wv[j] = j < n ? w_post[idx] : 0.f;
        nv[j] = j < n ? w_ffn[idx] : 0.f;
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

}  // namespace muse
