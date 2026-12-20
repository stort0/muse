// Exact tensor-core MMVQ kernels for the target model's dense MLP formats.
//
// The reference path is basalt::kernels::iq_mmvq: its multi-column kernel gives each
// lane L of a warp one fixed 32-value sub-block w = L % 8 and the 256-value blocks
// kbx = L / 8 (mod 4) in ascending order; it accumulates `d * scale * dot` in float
// per lane and reduces with the warp butterfly (16, 8, 4, 2, 1).  Here each warp w
// owns sub-block w, an mma.sync m16n8k32 s8 computes the exact int32 dots for 16 rows
// x 8 columns at once, each chain kbx % 4 keeps its own accumulator in the same order,
// and the same butterfly tree is done first within the warp and then across warps.
// This makes every output bit identical to iq_mmvq while moving the dot products to
// the int8 tensor cores.

#include "mmvq_iq_mma.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/pdl.hpp"

namespace muse {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxCols = 8;
constexpr int kColWords = 148;  // 16 q8_1 blocks (144 words) padded to avoid bank conflicts

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __align__(4) const int8_t kIq4Table[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Same CUDA two-stage byte lookup as get_int_from_table_16(kvalues_iq4nl).
__device__ __forceinline__ int2 iq4_lookup(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t low0 = __byte_perm(t0, t1, q4);
    const uint32_t high0 = __byte_perm(t2, t3, q4);
    const uint32_t r0 = __byte_perm(low0, high0, sel);
    const uint32_t low1 = __byte_perm(t0, t1, q4 >> 16);
    const uint32_t high1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t r1 = __byte_perm(low1, high1, sel >> 16);
    return make_int2(__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531));
}

// IQ4_XS layout: one slot holds two 136-byte blocks per row; 16 rows x MT rows per block.
template<int MT>
struct Iq4Cfg {
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = MT == 1 ? 5 : 2;
    static constexpr int BLK = 136;
    static constexpr int SEG = 2 * BLK;               // 272 bytes per row per slot
    static constexpr int WBYTES = R * SEG;
    static constexpr int SLOT = WBYTES + kMaxCols * kColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING;
};
static_assert(Iq4Cfg<1>::SMEM <= 48 * 1024 && Iq4Cfg<2>::SMEM <= 48 * 1024);
static_assert(kMaxCols * Iq4Cfg<1>::R * 9 * 4 <= Iq4Cfg<1>::RING);
static_assert(kMaxCols * Iq4Cfg<2>::R * 9 * 4 <= Iq4Cfg<2>::RING);

// IQ3_XXS layout: one slot holds two 98-byte blocks per row.
template<int MT>
struct XxsCfg {
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = MT == 1 ? 2 : 2;
    static constexpr int BLK = 98;
    static constexpr int SEG = 2 * BLK;               // 196 bytes per row per slot
    static constexpr int WBYTES = R * SEG;
    static constexpr int SLOT = WBYTES + kMaxCols * kColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 256 * 4;       // IQ3_XXS 256-entry grid
};
static_assert(XxsCfg<1>::SMEM <= 48 * 1024 && XxsCfg<2>::SMEM <= 48 * 1024);
static_assert(kMaxCols * XxsCfg<1>::R * 9 * 4 <= XxsCfg<1>::RING);
static_assert(kMaxCols * XxsCfg<2>::R * 9 * 4 <= XxsCfg<2>::RING);

template<int MT>
__device__ __forceinline__ void issue_w_iq4(uint8_t* ring, const uint8_t* W, size_t rb, int c, int row0, int n_out,
                                             bool w16, int tid) {
    using C = Iq4Cfg<MT>;
    uint8_t* d = ring + (c % C::STAGES) * C::SLOT;
    const uint8_t* src = W + (size_t) c * C::SEG;
    constexpr int V16 = C::SEG / 16;
    constexpr int V4 = C::SEG / 4;
    if (w16) {
        for (int q = tid; q < C::R * V16; q += kThreads) {
            const int rr = q / V16, wq = q - rr * V16;
            const int row = min(row0 + rr, n_out - 1);
            cp16(d + rr * C::SEG + 16 * wq, src + (size_t) row * rb + 16 * wq);
        }
    } else {
        for (int q = tid; q < C::R * V4; q += kThreads) {
            const int rr = q / V4, wq = q - rr * V4;
            const int row = min(row0 + rr, n_out - 1);
            cp4(d + rr * C::SEG + 4 * wq, src + (size_t) row * rb + 4 * wq);
        }
    }
}

template<int MT>
__device__ __forceinline__ void issue_w_xxs(uint8_t* ring, const uint8_t* W, size_t rb, int c, int row0, int n_out,
                                             bool w4, int tid) {
    using C = XxsCfg<MT>;
    uint8_t* d = ring + (c % C::STAGES) * C::SLOT;
    const uint8_t* src = W + (size_t) c * C::SEG;
    constexpr int V4 = C::SEG / 4;
    if (w4) {
        for (int q = tid; q < C::R * V4; q += kThreads) {
            const int rr = q / V4, wq = q - rr * V4;
            const int row = min(row0 + rr, n_out - 1);
            cp4(d + rr * C::SEG + 4 * wq, src + (size_t) row * rb + 4 * wq);
        }
    } else {
        for (int q = tid; q < C::R * (C::SEG / 2); q += kThreads) {
            const int rr = q / (C::SEG / 2), wq = q - rr * (C::SEG / 2);
            const int row = min(row0 + rr, n_out - 1);
            *reinterpret_cast<uint16_t*>(d + rr * C::SEG + 2 * wq) =
                *reinterpret_cast<const uint16_t*>(src + (size_t) row * rb + 2 * wq);
        }
    }
}

template<int MT, int TYPE>  // TYPE 0 = IQ4_XS, 1 = IQ3_XXS
__device__ __forceinline__ void issue_x(uint8_t* ring, const uint8_t* X, size_t col_bytes, int c, int ncols, bool x16,
                                         int tid) {
    constexpr int WBYTES = TYPE == 0 ? Iq4Cfg<MT>::WBYTES : XxsCfg<MT>::WBYTES;
    constexpr int STAGES = TYPE == 0 ? Iq4Cfg<MT>::STAGES : XxsCfg<MT>::STAGES;
    constexpr int SLOT = TYPE == 0 ? Iq4Cfg<MT>::SLOT : XxsCfg<MT>::SLOT;
    uint8_t* d = ring + (c % STAGES) * SLOT + WBYTES;
    const uint8_t* src = X + (size_t) c * 16 * 36;
    constexpr int WORDS = 16 * 36 / 16;  // 36 vector chunks of 16 bytes per column
    if (x16) {
        for (int q = tid; q < ncols * WORDS; q += kThreads) {
            const int cc = q / WORDS, wq = q - cc * WORDS;
            cp16(d + cc * kColWords * 4 + 16 * wq, src + (size_t) cc * col_bytes + 16 * wq);
        }
    } else {
        constexpr int W4 = 16 * 36 / 4;
        for (int q = tid; q < ncols * W4; q += kThreads) {
            const int cc = q / W4, wq = q - cc * W4;
            cp4(d + cc * kColWords * 4 + 4 * wq, src + (size_t) cc * col_bytes + 4 * wq);
        }
    }
}

// IQ4_XS A-fragment decode for one row and sub-block w.
__device__ __forceinline__ void decode_iq4(const uint8_t* bp, int w, int t, uint32_t t0, uint32_t t1, uint32_t t2,
                                            uint32_t t3, uint32_t& lo, uint32_t& hi, int& ls, float& dw) {
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(bp);
    const uint32_t h0 = wr[0];
    const uint32_t h1 = wr[1];
    const int2 v = iq4_lookup(wr[2 + 4 * w + t], t0, t1, t2, t3);
    lo = (uint32_t) v.x;
    hi = (uint32_t) v.y;
    const int raw = (int) (((h1 >> (4 * w)) & 0x0fu) | (((h0 >> (16 + 2 * w)) & 0x03u) << 4));
    ls = raw - 32;
    dw = __half2float(__ushort_as_half((unsigned short) (h0 & 0xffffu)));
}

// IQ3_XXS A-fragment decode for one row and sub-block w.
__device__ __forceinline__ int sign_nib(uint32_t aux, int q) {
    const uint32_t v = (aux >> (7 * (q >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (int) ((s >> (4 * (q & 1))) & 15u);
}
__device__ __forceinline__ uint32_t signed_grid(uint32_t g, int nib) {
    const uint32_t b = ((uint32_t) nib * 0x204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}
__device__ __forceinline__ void decode_xxs(const uint8_t* bp, int w, int t, const uint32_t* grid, uint32_t& lo,
                                            uint32_t& hi, int& ls, float& dw) {
    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(bp + 66 + 4 * w);
    const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
    lo = signed_grid(grid[bp[2 + 8 * w + t]], sign_nib(aux, t));
    hi = signed_grid(grid[bp[6 + 8 * w + t]], sign_nib(aux, 4 + t));
    ls = (int) (aux >> 28);
    dw = __half2float(*reinterpret_cast<const __half*>(bp));
}

template<int MT, int TYPE, int IIB>
__device__ __forceinline__ void mma_slot(float (&acc)[MT][4][4], const uint8_t* slot_w, const uint8_t* slot_x,
                                         const uint32_t* s_grid, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                         int ncols, int w, int g, int t) {
    constexpr int SEG = TYPE == 0 ? Iq4Cfg<MT>::SEG : XxsCfg<MT>::SEG;
    constexpr int BLK = TYPE == 0 ? Iq4Cfg<MT>::BLK : XxsCfg<MT>::BLK;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int ib = 8 * s + w;
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(slot_x + g * kColWords * 4 + ib * 36);
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = (2 * t < ncols)
                              ? __low2float(*reinterpret_cast<const half2*>(slot_x + (2 * t) * kColWords * 4 + ib * 36))
                              : 0.0f;
        const float d8b = (2 * t + 1 < ncols)
                              ? __low2float(*reinterpret_cast<const half2*>(slot_x + (2 * t + 1) * kColWords * 4 + ib * 36))
                              : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* bp = slot_w + (16 * mt + 8 * h + g) * SEG + s * BLK;
                if (TYPE == 0) decode_iq4(bp, w, t, t0, t1, t2, t3, a[h], a[2 + h], ls[h], dw[h]);
                else decode_xxs(bp, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            }
            int si[4];
            mma_s8(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int sumi = si[q];
                if (TYPE == 0) sumi *= ls[q >> 1];
                else sumi = (ls[q >> 1] * sumi + sumi / 2) / 2;
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}

template<int MT, int TYPE>
__global__ void __launch_bounds__(kThreads, MT == 2 ? 3 : (TYPE == 1 ? 4 : 2))
mmvq_iq_mma_kernel(const uint8_t* __restrict__ W, size_t rb, const uint8_t* __restrict__ X, float* __restrict__ Y,
                   int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int R = 16 * MT;
    constexpr int STAGES = TYPE == 0 ? Iq4Cfg<MT>::STAGES : XxsCfg<MT>::STAGES;
    constexpr int BLK = TYPE == 0 ? Iq4Cfg<MT>::BLK : XxsCfg<MT>::BLK;
    constexpr int SEG = 2 * BLK;
    constexpr int WBYTES = R * SEG;
    constexpr int SLOT = WBYTES + kMaxCols * kColWords * 4;
    constexpr int RING = STAGES * SLOT;
    constexpr int SMEM = RING + (TYPE == 1 ? 256 * 4 : 0);

    __shared__ __align__(16) uint8_t s_buf[SMEM];
    uint32_t* s_grid = TYPE == 1 ? reinterpret_cast<uint32_t*>(s_buf + RING) : nullptr;
    if (TYPE == 1) {
        const int tid = threadIdx.x;
        if (tid < 256) s_grid[tid] = iq3xxs_grid[tid];
    }

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * R;
    const int nb = n_in / 256;
    const int nch = nb / 2;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const size_t row_bytes = (size_t) nb * BLK;
    const bool w16 = TYPE == 0 && ((reinterpret_cast<std::uintptr_t>(W) & 15) == 0) && ((row_bytes & 15) == 0);
    const bool w4 = (reinterpret_cast<std::uintptr_t>(W) & 3) == 0 && ((row_bytes & 3) == 0);
    const bool x16 = ((reinterpret_cast<std::uintptr_t>(X) & 15) == 0) && ((col_bytes & 15) == 0);

    auto issue_w = [&](int c) {
        if (TYPE == 0) issue_w_iq4<MT>(s_buf, W, row_bytes, c, row0, n_out, w16, tid);
        else issue_w_xxs<MT>(s_buf, W, row_bytes, c, row0, n_out, w4, tid);
    };
    auto issue_xs = [&](int c) { issue_x<MT, TYPE>(s_buf, X, col_bytes, c, ncols, x16, tid); };

#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p)
        if (p < nch) issue_w(p);
#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) {
        if (p < nch) issue_xs(p);
        cp_commit();
    }

    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(kIq4Table);
    const uint32_t t0 = tbl[0], t1 = tbl[1], t2 = tbl[2], t3 = tbl[3];

    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;

    for (int c = 0; c < nch; ++c) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (c + STAGES - 1 < nch) {
            issue_w(c + STAGES - 1);
            issue_xs(c + STAGES - 1);
        }
        cp_commit();
        const uint8_t* slot_w = s_buf + (c % STAGES) * SLOT;
        const uint8_t* slot_x = slot_w + WBYTES;
        if (c & 1)
            mma_slot<MT, TYPE, 2>(acc, slot_w, slot_x, s_grid, t0, t1, t2, t3, ncols, w, g, t);
        else
            mma_slot<MT, TYPE, 0>(acc, slot_w, slot_x, s_grid, t0, t1, t2, t3, ncols, w, g, t);
    }
    cp_wait_all();
    __syncthreads();

    float* s_part = reinterpret_cast<float*>(s_buf);  // [col][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = 16 * mt + 8 * (q >> 1) + g;
            const int col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {
        const int row = tid % R, col = tid / R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            Y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}


// ---------------------------------------------------------------- IQ3_S exact int8 tensor-core kernel
// Same arithmetic and reduction tree as Basalt's mmvq_iq3s_mma_kernel, with two ring stages and three
// resident blocks per SM (80 regs/thread, 26 KiB shared) instead of three stages / two blocks.
constexpr int kS3Seg = 2 * 110;
constexpr int kS3ColWords = 148;
template<int MT>
struct S3Cfg {
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = MT == 1 ? 3 : 2;
    static constexpr int WBYTES = R * kS3Seg;
    static constexpr int SLOT = WBYTES + kMaxCols * kS3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 512 * 4;
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36);
static_assert(S3Cfg<1>::SMEM <= 48 * 1024 && S3Cfg<2>::SMEM <= 48 * 1024);
static_assert(S3Cfg<1>::SLOT % 16 == 0 && S3Cfg<2>::SLOT % 16 == 0 && S3Cfg<1>::WBYTES % 16 == 0 &&
              S3Cfg<2>::WBYTES % 16 == 0);
static_assert(kMaxCols * S3Cfg<1>::R * 9 * 4 <= S3Cfg<1>::RING &&
              kMaxCols * S3Cfg<2>::R * 9 * 4 <= S3Cfg<2>::RING);

__device__ __forceinline__ void m3_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint32_t qh = bp[66 + ib];
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(bp + 74 + 4 * ib);
    const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
    lo = signed_grid(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = signed_grid(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*reinterpret_cast<const __half*>(bp));
}

template<int MT, int IIB>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][4][4], const uint8_t* slot, const uint32_t* s_grid,
                                        int ncols, int w, int g, int t) {
    const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + S3Cfg<MT>::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kS3ColWords + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ncols ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t) * kS3ColWords + 9 * k)) : 0.0f;
        const float d8b = 2 * t + 1 < ncols ? __low2float(*reinterpret_cast<const half2*>(sx + (2 * t + 1) * kS3ColWords + 9 * k)) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                m3_decode(slot + (16 * mt + 8 * h + g) * kS3Seg + 110 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            mma_s8(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int sumi = si[q] * ls[q >> 1];
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}

template<int MT>
__global__ void __launch_bounds__(256, 3)
mmvq_iq3s_mma_kernel(const uint8_t* __restrict__ W, size_t rb, const block_q8_1* __restrict__ X, float* __restrict__ y,
                     int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = S3Cfg<MT>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    uint32_t* s_grid = reinterpret_cast<uint32_t*>(s_m3 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(X);
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;
    const bool x16 = ((size_t) xb & 15) == 0;
    auto issue_w = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * kS3Seg;
        if (w4) {
            for (int q = tid; q < C::R * (kS3Seg / 4); q += 256) {
                const int rr = q / (kS3Seg / 4), wq = q - rr * (kS3Seg / 4);
                cp4(d + rr * kS3Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (kS3Seg / 2); q += 256) {
                const int rr = q / (kS3Seg / 2), wq = q - rr * (kS3Seg / 2);
                *reinterpret_cast<uint16_t*>(d + rr * kS3Seg + 2 * wq) =
                    *reinterpret_cast<const uint16_t*>(src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                cp16(d + cc * (kS3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                cp4(d + cc * (kS3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    basalt::kernels::pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        cp_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        cp_wait<C::STAGES - 2>();
        __syncthreads();
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        cp_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m3_slot<MT, 2>(acc, slot, s_grid, ncols, w, g, t);
        else m3_slot<MT, 0>(acc, slot, s_grid, ncols, w, g, t);
    }
    cp_wait_all();
    __syncthreads();
    float* s_part = reinterpret_cast<float*>(s_m3);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * C::R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template<int MT>
bool launch_s3(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!w || !x || !y || n_out <= 0 || ncols < 2 || ncols > kMaxCols) return false;
    if (n_in <= 0 || (n_in & 511) != 0) return false;
    const size_t rb = (size_t) (n_in / 256) * 110;
    const dim3 grid((unsigned) ((n_out + 16 * MT - 1) / (16 * MT)));
    mmvq_iq3s_mma_kernel<MT><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(w), rb, static_cast<const block_q8_1*>(x), y, n_in, n_out, ncols);
    return cudaGetLastError() == cudaSuccess;
}

int sm_count() {
    static int cached[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return 0;
    if (!cached[dev]) cudaDeviceGetAttribute(&cached[dev], cudaDevAttrMultiProcessorCount, dev);
    return cached[dev];
}

template<int TYPE>
bool launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!w || !x || !y || n_out <= 0 || ncols < 2 || ncols > kMaxCols) return false;
    if (n_in <= 0 || (n_in & 255) != 0) return false;
    const int nb = n_in / 256;
    if ((nb & 1) != 0) return false;
    const int blk = TYPE == 0 ? Iq4Cfg<2>::BLK : XxsCfg<2>::BLK;
    const size_t rb = (size_t) nb * blk;
    const int sms = sm_count();
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int grid2 = (n_out + 31) / 32;
    const bool use2 = sms > 0 && (TYPE == 0 ? grid2 >= sms : grid2 > 3 * sms);
    if (use2) {
        const dim3 grid((unsigned) ((n_out + 31) / 32));
        mmvq_iq_mma_kernel<2, TYPE><<<grid, kThreads, 0, s>>>(
            static_cast<const uint8_t*>(w), rb, static_cast<const uint8_t*>(x), y, n_in, n_out, ncols);
    } else {
        const dim3 grid((unsigned) ((n_out + 15) / 16));
        mmvq_iq_mma_kernel<1, TYPE><<<grid, kThreads, 0, s>>>(
            static_cast<const uint8_t*>(w), rb, static_cast<const uint8_t*>(x), y, n_in, n_out, ncols);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

}  // namespace

bool mmvq_iq4xs_mma(const void* weights, const void* x_q8_1, float* y,
                    int n_in, int n_out, int ncols, void* stream) {
    return launch<0>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool mmvq_iq3xxs_mma(const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    return launch<1>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool mmvq_iq3s_mma(const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int ncols, void* stream) {
    return launch_s3<2>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace muse
