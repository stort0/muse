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
#include <type_traits>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/pdl.hpp"

namespace muse {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxCols = 8;
constexpr int kMaxCols16 = 16;
constexpr int kColWords = 148;  // 16 q8_1 blocks (144 words) padded to avoid bank conflicts

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
__device__ __forceinline__ void cp16w(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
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
template<int MT, int NC8 = 1>
struct Iq4Cfg {
    static constexpr int COLS = 8 * NC8;
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = MT == 1 ? (NC8 == 1 ? 5 : 3) : 2;
    static constexpr int BLK = 136;
    static constexpr int SEG = 2 * BLK;               // 272 bytes per row per slot
    static constexpr int WBYTES = R * SEG;
    static constexpr int SLOT = WBYTES + COLS * kColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING;
};
static_assert(Iq4Cfg<1>::SMEM <= 48 * 1024 && Iq4Cfg<2>::SMEM <= 48 * 1024);
static_assert(Iq4Cfg<1, 2>::SMEM <= 48 * 1024 && Iq4Cfg<2, 2>::SMEM <= 48 * 1024 && Iq4Cfg<3, 2>::SMEM <= 48 * 1024);
static_assert(kMaxCols * Iq4Cfg<1>::R * 9 * 4 <= Iq4Cfg<1>::RING);
static_assert(kMaxCols * Iq4Cfg<2>::R * 9 * 4 <= Iq4Cfg<2>::RING);
static_assert(kMaxCols16 * Iq4Cfg<1, 2>::R * 9 * 4 <= Iq4Cfg<1, 2>::RING);
static_assert(kMaxCols16 * Iq4Cfg<2, 2>::R * 9 * 4 <= Iq4Cfg<2, 2>::RING);

// IQ3_XXS layout: one slot holds two 98-byte blocks per row.
template<int MT, int NC8 = 1>
struct XxsCfg {
    static constexpr int COLS = 8 * NC8;
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = (MT == 1 && NC8 == 1) ? 3 : ((MT == 2 && NC8 == 2) ? 3 : 2);
    static constexpr int BLK = 98;
    static constexpr int SEG = 2 * BLK;               // 196 bytes per row per slot
    static constexpr int WBYTES = R * SEG;
    static constexpr int SLOT = WBYTES + COLS * kColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 256 * 4;       // IQ3_XXS grid
};
static_assert(XxsCfg<1>::SMEM <= 48 * 1024 && XxsCfg<2>::SMEM <= 48 * 1024);
static_assert(XxsCfg<1, 2>::SMEM <= 48 * 1024 && XxsCfg<2, 2>::SMEM <= 48 * 1024 && XxsCfg<4, 2>::SMEM <= 48 * 1024 && XxsCfg<3, 2>::SMEM <= 48 * 1024);
static_assert(kMaxCols * XxsCfg<1>::R * 9 * 4 <= XxsCfg<1>::RING);
static_assert(kMaxCols * XxsCfg<2>::R * 9 * 4 <= XxsCfg<2>::RING);
static_assert(kMaxCols16 * XxsCfg<1, 2>::R * 9 * 4 <= XxsCfg<1, 2>::RING);
static_assert(kMaxCols16 * XxsCfg<2, 2>::R * 9 * 4 <= XxsCfg<2, 2>::RING);

template<int MT, int NC8 = 1>
__device__ __forceinline__ void issue_w_iq4(uint8_t* ring, const uint8_t* W, size_t rb, int c, int row0, int n_out,
                                             bool w16, int tid) {
    // Weights are tiled in 16-row x 512-value chunks: [tile][chunk][row][2 blocks].
    // rb is still the row byte size of the row-major matrix, so a tile's stride is 16 * rb.
    using C = Iq4Cfg<MT, NC8>;
    constexpr int SEG = C::SEG;
    constexpr int W16 = 16 * SEG;
    uint8_t* d = ring + (c % C::STAGES) * C::SLOT;
    const int tile0 = row0 >> 4;
#pragma unroll
    for (int k = tid; k < MT * SEG; k += 256) {
        int t = 0, q = k;
        if constexpr (MT > 1) { if (k >= SEG) { t = k / SEG; q = k - t * SEG; } }
        cp16w(d + t * W16 + q * 16, W + (size_t) (tile0 + t) * (rb * 16) + (size_t) c * W16 + q * 16);
    }
}

template<int MT, int NC8 = 1>
__device__ __forceinline__ void issue_w_xxs(uint8_t* ring, const uint8_t* W, size_t rb, int c, int row0, int n_out,
                                             bool w4, int tid) {
    using C = XxsCfg<MT, NC8>;
    constexpr int SEG = C::SEG;
    constexpr int W16 = 16 * SEG;
    uint8_t* d = ring + (c % C::STAGES) * C::SLOT;
    const int tile0 = row0 >> 4;
#pragma unroll
    for (int k = tid; k < MT * SEG; k += 256) {
        int t = 0, q = k;
        if constexpr (MT > 1) { if (k >= SEG) { t = k / SEG; q = k - t * SEG; } }
        cp16w(d + t * W16 + q * 16, W + (size_t) (tile0 + t) * (rb * 16) + (size_t) c * W16 + q * 16);
    }
}

template<int MT, int TYPE, int NC8 = 1>  // TYPE 0 = IQ4_XS, 1 = IQ3_XXS
__device__ __forceinline__ void issue_x(uint8_t* ring, const uint8_t* X, size_t col_bytes, int c, int ncols, bool x16,
                                         int tid) {
    constexpr int WBYTES = TYPE == 0 ? Iq4Cfg<MT, NC8>::WBYTES : XxsCfg<MT, NC8>::WBYTES;
    constexpr int STAGES = TYPE == 0 ? Iq4Cfg<MT, NC8>::STAGES : XxsCfg<MT, NC8>::STAGES;
    constexpr int SLOT = TYPE == 0 ? Iq4Cfg<MT, NC8>::SLOT : XxsCfg<MT, NC8>::SLOT;
    uint8_t* d = ring + (c % STAGES) * SLOT + WBYTES;
    const uint8_t* src = X + (size_t) c * 16 * 36;
    const int w = tid >> 5, lane = tid & 31;
    for (int cc = w; cc < ncols; cc += 8) {
        uint8_t* dc = d + cc * kColWords * 4;
        const uint8_t* sc = src + (size_t) cc * col_bytes;
        if (x16) {
            cp16(dc + 16 * lane, sc + 16 * lane);
            if (lane < 4) cp16(dc + 16 * (lane + 32), sc + 16 * (lane + 32));
        } else {
            constexpr int W4 = 16 * 36 / 4;
#pragma unroll
            for (int k = 0; k < W4; k += 32) {
                const int ch = lane + k;
                if (ch < W4) cp4(dc + 4 * ch, sc + 4 * ch);
            }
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
__device__ __forceinline__ void decode_xxs(const uint8_t* cr, int s, int w, int t, const uint32_t* grid,
                                            uint32_t& lo, uint32_t& hi, int& ls, float& dw) {
    // Tiled chunk-row layout: d[2] | aux[2][8] | idx[2][64].
    const uint32_t aux = *reinterpret_cast<const uint32_t*>(cr + 4 + 32 * s + 4 * w);
    const uint32_t pair = *reinterpret_cast<const uint16_t*>(cr + 68 + 64 * s + 8 * w + 2 * t);
    const int sh = 7 * (t >> 1);
    const uint32_t v0 = (aux >> sh) & 127u, v1 = (aux >> (sh + 14)) & 127u;
    const int nl = (t & 1) ? (int) ((v0 >> 4) | ((__popc(v0) & 1u) << 3)) : (int) (v0 & 15u);
    const int nh = (t & 1) ? (int) ((v1 >> 4) | ((__popc(v1) & 1u) << 3)) : (int) (v1 & 15u);
    lo = signed_grid(grid[pair & 0xffu], nl);
    hi = signed_grid(grid[pair >> 8], nh);
    ls = (int) (aux >> 28);
    dw = __half2float(*reinterpret_cast<const __half*>(cr + 2 * s));
}

template<int MT, int TYPE, int IIB, int NC8 = 1>
__device__ __forceinline__ void mma_slot(float (&acc)[MT][NC8][4][4], const uint8_t* slot_w, const uint8_t* slot_x,
                                         const uint32_t* s_grid, uint32_t t0, uint32_t t1,
                                         uint32_t t2, uint32_t t3, int ncols, int w, int g, int t) {
    constexpr int SEG = TYPE == 0 ? Iq4Cfg<MT, NC8>::SEG : XxsCfg<MT, NC8>::SEG;
    constexpr int BLK = TYPE == 0 ? Iq4Cfg<MT, NC8>::BLK : XxsCfg<MT, NC8>::BLK;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int ib = 8 * s + w;
        (void)ncols;
        if constexpr (NC8 == 1) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(slot_x + g * kColWords * 4 + ib * 36);
            const uint32_t b0 = xp[1 + t], b1 = xp[5 + t];
            const float d8a = __low2float(*reinterpret_cast<const half2*>(slot_x + (2 * t) * kColWords * 4 + ib * 36));
            const float d8b = __low2float(*reinterpret_cast<const half2*>(slot_x + (2 * t + 1) * kColWords * 4 + ib * 36));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                int ls[2];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* cr = slot_w + (16 * mt + 8 * h + g) * SEG;
                    if (TYPE == 0) decode_iq4(cr + s * BLK, w, t, t0, t1, t2, t3, a[h], a[2 + h], ls[h], dw[h]);
                    else decode_xxs(cr, s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
                }
                int si[4];
                mma_s8(si, a, b0, b1);
                const int lf0 = 2 * ls[0] + 1, lf1 = 2 * ls[1] + 1;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int sumi = si[q];
                    if (TYPE == 0) sumi *= ls[q >> 1];
                    else sumi = ((q < 2 ? lf0 : lf1) * sumi) / 4;
                    const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                    acc[mt][0][IIB + s][q] += d * sumi;
                }
            }
        } else {
            uint32_t b0v[NC8], b1v[NC8];
            float d8av[NC8], d8bv[NC8];
#pragma unroll
            for (int cg = 0; cg < NC8; ++cg) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                    slot_x + (g + 8 * cg) * kColWords * 4 + ib * 36);
                b0v[cg] = xp[1 + t];
                b1v[cg] = xp[5 + t];
                d8av[cg] = __low2float(*reinterpret_cast<const half2*>(
                    slot_x + (2 * t + 8 * cg) * kColWords * 4 + ib * 36));
                d8bv[cg] = __low2float(*reinterpret_cast<const half2*>(
                    slot_x + (2 * t + 1 + 8 * cg) * kColWords * 4 + ib * 36));
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                int ls[2];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* cr = slot_w + (16 * mt + 8 * h + g) * SEG;
                    if (TYPE == 0) decode_iq4(cr + s * BLK, w, t, t0, t1, t2, t3, a[h], a[2 + h], ls[h], dw[h]);
                    else decode_xxs(cr, s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
                }
#pragma unroll
                for (int cg = 0; cg < NC8; ++cg) {
                    int si[4];
                    mma_s8(si, a, b0v[cg], b1v[cg]);
                    const int lf0 = 2 * ls[0] + 1, lf1 = 2 * ls[1] + 1;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int sumi = si[q];
                        if (TYPE == 0) sumi *= ls[q >> 1];
                        else sumi = ((q < 2 ? lf0 : lf1) * sumi) / 4;
                        const float d = dw[q >> 1] * ((q & 1) ? d8bv[cg] : d8av[cg]);
                        acc[mt][cg][IIB + s][q] += d * sumi;
                    }
                }
            }
        }
    }
}

template<int MT, int TYPE, bool DUAL = false, int NC8 = 1>
__global__ void __launch_bounds__(kThreads, MT >= 3 ? 1 : (NC8 == 2 ? (MT == 2 ? 2 : (TYPE == 1 ? 3 : 2))
                                                       : (MT == 2 ? 3 : (TYPE == 1 ? 4 : 2))))
mmvq_iq_mma_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ W1, size_t rb,
                   const uint8_t* __restrict__ X, float* __restrict__ Y, float* __restrict__ Y1,
                   int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int COLS = 8 * NC8;
    constexpr int R = 16 * MT;
    constexpr int STAGES = TYPE == 0 ? Iq4Cfg<MT, NC8>::STAGES : XxsCfg<MT, NC8>::STAGES;
    constexpr int BLK = TYPE == 0 ? Iq4Cfg<MT, NC8>::BLK : XxsCfg<MT, NC8>::BLK;
    constexpr int SEG = 2 * BLK;
    constexpr int WBYTES = R * SEG;
    constexpr int SLOT = WBYTES + COLS * kColWords * 4;
    constexpr int RING = STAGES * SLOT;
    constexpr int SMEM = RING + (TYPE == 1 ? 256 * 4 : 0);

    __shared__ __align__(16) uint8_t s_buf[SMEM];
    uint32_t* s_grid = TYPE == 1 ? reinterpret_cast<uint32_t*>(s_buf + RING) : nullptr;
    if (TYPE == 1) {
        const int tid = threadIdx.x;
        if (tid < 256) s_grid[tid] = iq3xxs_grid[tid];
    }

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb_per = (n_out + R - 1) / R;
    const int mi = DUAL && (int) blockIdx.x >= nb_per ? 1 : 0;
    const int lb = (int) blockIdx.x - mi * nb_per;
    const uint8_t* Wk = DUAL && mi ? W1 : W;
    float* Yk = DUAL && mi ? Y1 : Y;
    const int row0 = lb * R;
    const int nb = n_in / 256;
    const int nch = nb / 2;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const size_t row_bytes = (size_t) nb * BLK;
    const bool w16 = TYPE == 0 && ((reinterpret_cast<std::uintptr_t>(Wk) & 15) == 0) && ((row_bytes & 15) == 0);
    const bool w4 = (reinterpret_cast<std::uintptr_t>(Wk) & 3) == 0 && ((row_bytes & 3) == 0);
    const bool x16 = ((reinterpret_cast<std::uintptr_t>(X) & 15) == 0) && ((col_bytes & 15) == 0);

    auto issue_w = [&](int c) {
        if (TYPE == 0) issue_w_iq4<MT, NC8>(s_buf, Wk, row_bytes, c, row0, n_out, w16, tid);
        else issue_w_xxs<MT, NC8>(s_buf, Wk, row_bytes, c, row0, n_out, w4, tid);
    };
    auto issue_xs = [&](int c) { issue_x<MT, TYPE, NC8>(s_buf, X, col_bytes, c, ncols, x16, tid); };

#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p)
        if (p < nch) issue_w(p);
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) {
        if (p < nch) issue_xs(p);
        cp_commit();
    }

    const uint32_t* tbl = reinterpret_cast<const uint32_t*>(kIq4Table);
    const uint32_t t0 = tbl[0], t1 = tbl[1], t2 = tbl[2], t3 = tbl[3];

    float acc[MT][NC8][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int cg = 0; cg < NC8; ++cg)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mt][cg][i][q] = 0.0f;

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
            mma_slot<MT, TYPE, 2, NC8>(acc, slot_w, slot_x, s_grid, t0, t1, t2, t3, ncols, w, g, t);
        else
            mma_slot<MT, TYPE, 0, NC8>(acc, slot_w, slot_x, s_grid, t0, t1, t2, t3, ncols, w, g, t);
    }
    cp_wait_all();
    __syncthreads();

    float* s_part = reinterpret_cast<float*>(s_buf);  // [col][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int cg = 0; cg < NC8; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = 16 * mt + 8 * (q >> 1) + g;
                const int col = 2 * t + (q & 1) + 8 * cg;
                const float lo = acc[mt][cg][0][q] + acc[mt][cg][2][q];
                const float hi = acc[mt][cg][1][q] + acc[mt][cg][3][q];
                s_part[(col * R + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    for (int out = tid; out < COLS * R; out += kThreads) {
        const int row = out % R, col = out / R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            Yk[(size_t) col * n_out + row0 + row] = d0 + d1;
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
template<int MT, int NC8 = 1>
struct S3Cfg {
    static constexpr int COLS = 8 * NC8;
    static constexpr int R = 16 * MT;
    static constexpr int STAGES = MT == 1 ? 3 : 2;
    static constexpr int WBYTES = R * kS3Seg;
    static constexpr int SLOT = WBYTES + COLS * kS3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = (RING + 512 * 4) > (COLS * R * 9 * 4) ? (RING + 512 * 4) : (COLS * R * 9 * 4);
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36);
static_assert(S3Cfg<1>::SMEM <= 48 * 1024 && S3Cfg<2>::SMEM <= 48 * 1024);
static_assert(S3Cfg<1, 2>::SMEM <= 48 * 1024 && S3Cfg<2, 2>::SMEM <= 48 * 1024 && S3Cfg<4, 2>::SMEM <= 48 * 1024 && S3Cfg<3, 2>::SMEM <= 48 * 1024);
static_assert(S3Cfg<1>::SLOT % 16 == 0 && S3Cfg<2>::SLOT % 16 == 0 && S3Cfg<1>::WBYTES % 16 == 0 &&
              S3Cfg<2>::WBYTES % 16 == 0);
static_assert(S3Cfg<1, 2>::SLOT % 16 == 0 && S3Cfg<2, 2>::SLOT % 16 == 0 && S3Cfg<1, 2>::WBYTES % 16 == 0 &&
              S3Cfg<2, 2>::WBYTES % 16 == 0);
static_assert(kMaxCols * S3Cfg<1>::R * 9 * 4 <= S3Cfg<1>::RING &&
              kMaxCols * S3Cfg<2>::R * 9 * 4 <= S3Cfg<2>::RING);
static_assert(kMaxCols16 * S3Cfg<1, 2>::R * 9 * 4 <= S3Cfg<1, 2>::RING &&
              kMaxCols16 * S3Cfg<2, 2>::R * 9 * 4 <= S3Cfg<2, 2>::RING);

__device__ __forceinline__ void m3_decode(const uint8_t* cr, int s, int ib, int t, const uint32_t* grid,
                                          uint32_t& lo, uint32_t& hi, int& ls, float& dw) {
    // Tiled chunk-row layout: d[2] | scales[2][4] | qh[2][8] | signs[2][8][4] | idx[2][64].
    const uint32_t qh = cr[12 + 8 * s + ib];
    const uint32_t sg = *reinterpret_cast<const uint32_t*>(cr + 28 + 32 * s + 4 * ib);
    const uint32_t pair = *reinterpret_cast<const uint16_t*>(cr + 92 + 64 * s + 8 * ib + 2 * t);
    lo = signed_grid(grid[(pair & 0xffu) | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = signed_grid(grid[(pair >> 8) | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((cr[4 + 4 * s + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*reinterpret_cast<const __half*>(cr + 2 * s));
}

template<int MT, int IIB, int NC8 = 1>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][NC8][4][4], const uint8_t* slot, const uint32_t* s_grid,
                                        int ncols, int w, int g, int t) {
    const uint32_t* sx = reinterpret_cast<const uint32_t*>(slot + S3Cfg<MT, NC8>::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;
        (void)ncols;
        if constexpr (NC8 == 1) {
            const uint32_t* xp = sx + g * kS3ColWords + 9 * k;
            const uint32_t b0 = xp[1 + t], b1 = xp[5 + t];
            const float d8a = __low2float(*reinterpret_cast<const half2*>(sx + (2 * t) * kS3ColWords + 9 * k));
            const float d8b = __low2float(*reinterpret_cast<const half2*>(sx + (2 * t + 1) * kS3ColWords + 9 * k));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                int ls[2];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    m3_decode(slot + (16 * mt + 8 * h + g) * kS3Seg, s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
                int si[4];
                mma_s8(si, a, b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int sumi = si[q] * ls[q >> 1];
                    const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                    acc[mt][0][IIB + s][q] += d * sumi;
                }
            }
        } else {
            uint32_t b0v[NC8], b1v[NC8];
            float d8av[NC8], d8bv[NC8];
#pragma unroll
            for (int cg = 0; cg < NC8; ++cg) {
                const uint32_t* xp = sx + (g + 8 * cg) * kS3ColWords + 9 * k;
                b0v[cg] = xp[1 + t];
                b1v[cg] = xp[5 + t];
                d8av[cg] = __low2float(*reinterpret_cast<const half2*>(
                    sx + (2 * t + 8 * cg) * kS3ColWords + 9 * k));
                d8bv[cg] = __low2float(*reinterpret_cast<const half2*>(
                    sx + (2 * t + 1 + 8 * cg) * kS3ColWords + 9 * k));
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                int ls[2];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    m3_decode(slot + (16 * mt + 8 * h + g) * kS3Seg, s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
#pragma unroll
                for (int cg = 0; cg < NC8; ++cg) {
                    int si[4];
                    mma_s8(si, a, b0v[cg], b1v[cg]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int sumi = si[q] * ls[q >> 1];
                        const float d = dw[q >> 1] * ((q & 1) ? d8bv[cg] : d8av[cg]);
                        acc[mt][cg][IIB + s][q] += d * sumi;
                    }
                }
            }
        }
    }
}

template<int MT, bool DUAL = false, int NC8 = 1>
__global__ void __launch_bounds__(256, MT >= 3 ? 1 : (MT == 1 ? 4 : (NC8 == 1 ? 3 : 2)))
mmvq_iq3s_mma_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ W1, size_t rb,
                     const block_q8_1* __restrict__ X, float* __restrict__ y, float* __restrict__ y1,
                     int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = S3Cfg<MT, NC8>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    uint32_t* s_grid = reinterpret_cast<uint32_t*>(s_m3 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    const int nb_per = (n_out + C::R - 1) / C::R;
    const int mi = DUAL && (int) blockIdx.x >= nb_per ? 1 : 0;
    const int lb = (int) blockIdx.x - mi * nb_per;
    const uint8_t* Wk = DUAL && mi ? W1 : W;
    float* yk = DUAL && mi ? y1 : y;
    const int row0 = lb * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(X);
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) Wk | rb) & 3) == 0;
    const bool x16 = ((size_t) xb & 15) == 0;
    auto issue_w = [&](int c) {
        constexpr int SEG = kS3Seg;
        constexpr int W16 = 16 * SEG;
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const int tile0 = row0 >> 4;
#pragma unroll
        for (int k = tid; k < MT * SEG; k += 256) {
            int t = 0, q = k;
            if constexpr (MT > 1) { if (k >= SEG) { t = k / SEG; q = k - t * SEG; } }
            cp16w(d + t * W16 + q * 16, Wk + (size_t) (tile0 + t) * (rb * 16) + (size_t) c * W16 + q * 16);
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        const int w = tid >> 5, lane = tid & 31;
        for (int cc = w; cc < ncols; cc += 8) {
            uint8_t* dc = d + cc * (kS3ColWords * 4);
            const uint8_t* sc = src + (size_t) cc * col_bytes;
            if (x16) {
                cp16(dc + 16 * lane, sc + 16 * lane);
                if (lane < 4) cp16(dc + 16 * (lane + 32), sc + 16 * (lane + 32));
            } else {
                constexpr int W4 = 144;
#pragma unroll
                for (int k = 0; k < W4; k += 32) {
                    const int ch = lane + k;
                    if (ch < W4) cp4(dc + 4 * ch, sc + 4 * ch);
                }
            }
        }
    };
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        cp_commit();
    }
    float acc[MT][NC8][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int cg = 0; cg < NC8; ++cg)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mt][cg][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        cp_wait<C::STAGES - 2>();
        __syncthreads();
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        cp_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m3_slot<MT, 2, NC8>(acc, slot, s_grid, ncols, w, g, t);
        else m3_slot<MT, 0, NC8>(acc, slot, s_grid, ncols, w, g, t);
    }
    cp_wait_all();
    __syncthreads();
    float* s_part = reinterpret_cast<float*>(s_m3);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int cg = 0; cg < NC8; ++cg)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1) + 8 * cg;
                const float lo = acc[mt][cg][0][q] + acc[mt][cg][2][q];
                const float hi = acc[mt][cg][1][q] + acc[mt][cg][3][q];
                s_part[(col * C::R + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    for (int out = tid; out < C::COLS * C::R; out += 256) {
        const int row = out % C::R, col = out / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            yk[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

int sm_count();

template<int MT, bool DUAL = false, int NC8 = 1>
bool launch_s3(const void* w, const void* w1, const void* x, float* y, float* y1, int n_in, int n_out, int ncols,
               void* stream) {
    if (!w || !x || !y || n_out <= 0 || ncols < 1 || ncols > 8 * NC8) return false;
    if (DUAL && (!w1 || !y1)) return false;
    if (n_in <= 0 || (n_in & 511) != 0) return false;
    const size_t rb = (size_t) (n_in / 256) * 110;
    const int sms = sm_count();
    const unsigned mul = DUAL ? 2u : 1u;
    if (NC8 == 2 && (int) (((n_out + 63) / 64) * mul) >= 3 * sms) {
        const dim3 grid((unsigned) ((n_out + 63) / 64) * mul);
        basalt::kernels::launch_pdl(mmvq_iq3s_mma_kernel<4, DUAL, NC8>, grid, dim3(256), 0,
                                    static_cast<cudaStream_t>(stream),
                                    static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(DUAL ? w1 : w), rb,
                                    static_cast<const block_q8_1*>(x), y, DUAL ? y1 : y, n_in, n_out, ncols);
        return cudaGetLastError() == cudaSuccess;
    }
    if (NC8 == 2 && !DUAL) {
        const dim3 grid((unsigned) ((n_out + 47) / 48));
        basalt::kernels::launch_pdl(mmvq_iq3s_mma_kernel<3, DUAL, NC8>, grid, dim3(256), 0,
                                    static_cast<cudaStream_t>(stream),
                                    static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(DUAL ? w1 : w), rb,
                                    static_cast<const block_q8_1*>(x), y, DUAL ? y1 : y, n_in, n_out, ncols);
        return cudaGetLastError() == cudaSuccess;
    }
    const unsigned nb = (unsigned) ((n_out + 16 * MT - 1) / (16 * MT));
    const dim3 grid(DUAL ? 2 * nb : nb);
    basalt::kernels::launch_pdl(mmvq_iq3s_mma_kernel<MT, DUAL, NC8>, grid, dim3(256), 0,
                                static_cast<cudaStream_t>(stream),
                                static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(DUAL ? w1 : w), rb,
                                static_cast<const block_q8_1*>(x), y, DUAL ? y1 : y, n_in, n_out, ncols);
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

template<int TYPE, bool DUAL = false, int NC8 = 1>
bool launch(const void* w, const void* w1, const void* x, float* y, float* y1, int n_in, int n_out, int ncols,
            void* stream) {
    if (!w || !x || !y || n_out <= 0 || ncols < 1 || ncols > 8 * NC8) return false;
    if (DUAL && (!w1 || !y1)) return false;
    if (n_in <= 0 || (n_in & 255) != 0) return false;
    const int nb = n_in / 256;
    if ((nb & 1) != 0) return false;
    const int blk = TYPE == 0 ? Iq4Cfg<2>::BLK : XxsCfg<2>::BLK;
    const size_t rb = (size_t) nb * blk;
    const int sms = sm_count();
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int grid2 = (n_out + 31) / 32;
    const bool use2 = sms > 0 && (TYPE == 0 || NC8 == 2 ? grid2 >= sms : grid2 > 3 * sms);
    const unsigned mul = DUAL ? 2u : 1u;
    const uint8_t* w1p = static_cast<const uint8_t*>(DUAL ? w1 : w);
    float* y1p = DUAL ? y1 : y;
    if (NC8 == 2 && TYPE == 1 && (int) (((n_out + 63) / 64) * mul) >= 3 * sms) {
        const dim3 grid((unsigned) ((n_out + 63) / 64) * mul);
        basalt::kernels::launch_pdl(mmvq_iq_mma_kernel<4, TYPE, DUAL, NC8>, grid, dim3(kThreads), 0, s,
                                    static_cast<const uint8_t*>(w), w1p, rb, static_cast<const uint8_t*>(x), y, y1p,
                                    n_in, n_out, ncols);
    } else if (NC8 == 2 && TYPE == 1 && !DUAL) {
        const dim3 grid((unsigned) ((n_out + 47) / 48) * mul);
        basalt::kernels::launch_pdl(mmvq_iq_mma_kernel<3, TYPE, DUAL, NC8>, grid, dim3(kThreads), 0, s,
                                    static_cast<const uint8_t*>(w), w1p, rb, static_cast<const uint8_t*>(x), y, y1p,
                                    n_in, n_out, ncols);
    } else if (use2) {
        const dim3 grid((unsigned) ((n_out + 31) / 32) * mul);
        basalt::kernels::launch_pdl(mmvq_iq_mma_kernel<2, TYPE, DUAL, NC8>, grid, dim3(kThreads), 0, s,
                                    static_cast<const uint8_t*>(w), w1p, rb, static_cast<const uint8_t*>(x), y, y1p,
                                    n_in, n_out, ncols);
    } else {
        const dim3 grid((unsigned) ((n_out + 15) / 16) * mul);
        basalt::kernels::launch_pdl(mmvq_iq_mma_kernel<1, TYPE, DUAL, NC8>, grid, dim3(kThreads), 0, s,
                                    static_cast<const uint8_t*>(w), w1p, rb, static_cast<const uint8_t*>(x), y, y1p,
                                    n_in, n_out, ncols);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

__global__ void repack_tiled_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nblocks, int nb,
                                     int blk) {
    const int warps = (int) gridDim.x * 8;
    const int warp = (int) (blockIdx.x * 8 + (threadIdx.x >> 5));
    const int lane = threadIdx.x & 31;
    const int nch = nb >> 1;
    for (int new_b = warp; new_b < nblocks; new_b += warps) {
        const int s = new_b & 1;
        const int x = new_b >> 1;
        const int rr = x & 15;
        const int y = x >> 4;
        const int chunk = y % nch;
        const int tile = y / nch;
        const int old_b = (tile * 16 + rr) * nb + 2 * chunk + s;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(src + (size_t) old_b * blk);
        uint16_t* dp = reinterpret_cast<uint16_t*>(dst + (size_t) new_b * blk);
        for (int w = lane; w < blk / 2; w += 32) dp[w] = sp[w];
    }
}

}  // namespace

bool mmvq_iq4xs_mma(const void* weights, const void* x_q8_1, float* y,
                    int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch<0, false, 2>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
    return launch<0>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
}

bool mmvq_iq3xxs_mma(const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch<1, false, 2>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
    return launch<1>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
}

bool mmvq_iq3s_mma(const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch_s3<2, false, 2>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
    return launch_s3<1>(weights, nullptr, x_q8_1, y, nullptr, n_in, n_out, ncols, stream);
}

bool mmvq_iq4xs_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                         int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch<0, true, 2>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
    return launch<0, true>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

bool mmvq_iq3xxs_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                          int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch<1, true, 2>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
    return launch<1, true>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

bool mmvq_iq3s_mma_dual(const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                        int n_in, int n_out, int ncols, void* stream) {
    if (ncols > 8) return launch_s3<2, true, 2>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
    return launch_s3<2, true>(w0, w1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}


// ---------------------------------------------------------------- Q4_K exact decode kernel
// Matches iq_mmvq's multi-column Q4_K path bitwise: lane-strided k calls in ascending order, the same
// per-call float expression, and the same warp butterfly.  One pass covers up to 16 columns and hoists
// the weight unpack (nibbles, scale bytes, scales/mins) out of the column loop.
__device__ __forceinline__ void q4k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}

template<int NC>
__global__ void __launch_bounds__(128, 6)
mmvq_q4k_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
                int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 4 + warp;
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
    if (row >= n_out) return;
    constexpr int BLK = 144;
    const int nb = n_in / 256;
    const int xb = n_in / 32;
    const int calls = nb * 16;
    const uint8_t* wr = W + (size_t) row * (size_t) nb * BLK;
    for (int c0 = 0; c0 < ncols; c0 += NC) {
        const int n = min(NC, ncols - c0);
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        for (int k = lane; k < calls; k += 32) {
            const int kbx = k >> 4, r = k & 15;
            const uint8_t* bp = wr + (size_t) kbx * BLK;
            const int bq8_offset = 2 * (r >> 2);
            const int* q4 = reinterpret_cast<const int*>(bp + 16 + 16 * bq8_offset + 4 * (r & 3));
            const int v0 = q4[0], v1 = q4[4];
            uint16_t aux[2];
            q4k_scale_min(bp + 4, bq8_offset, aux);
            const uint32_t scm = (uint32_t) aux[0] | ((uint32_t) aux[1] << 16);
            const half2 dm = *reinterpret_cast<const half2*>(bp);
            const float2 dmf = __half22float2(dm);
            int v0i[2], v1i[2];
            int sdi[2], smi[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                v0i[i] = (v0 >> (4 * i)) & 0x0F0F0F0F;
                v1i[i] = (v1 >> (4 * i)) & 0x0F0F0F0F;
                sdi[i] = (int) ((scm >> (8 * i)) & 0xffu);
                smi[i] = (int) ((scm >> (8 * (2 + i))) & 0xffu);
            }
            const int q8off = r & 3;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < n) {
                    const uint8_t* xc = X + ((size_t) (c0 + c) * xb + (size_t) kbx * 8 + bq8_offset) * 36;
                    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint8_t* bq8 = xc + 36 * i;
                        const float d8 = __low2float(*reinterpret_cast<const half2*>(bq8));
                        const int* q8 = reinterpret_cast<const int*>(bq8 + 4) + q8off;
                        const int u0 = q8[0], u1 = q8[4];
                        const int dot1 = __dp4a(v1i[i], u1, __dp4a(v0i[i], u0, 0));
                        const int dot2 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
                        sumf_d += d8 * (dot1 * sdi[i]);
                        sumf_m += d8 * (dot2 * smi[i]);
                    }
                    s[c] += dmf.x * sumf_d - dmf.y * sumf_m;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < n) {
                float v = s[c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == c) Y[(size_t) (c0 + c) * n_out + row] = v;
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}


// Shared-activation Q4_K kernel: eight rows per block (two rows per warp) share each iteration's
// q8_1 activation chunk; the weight unpack is hoisted out of the column loop and the activation
// words (and dot2) are reused across the warp's two rows.  Same per-lane k order and float
// dot expression as iq_mmvq's Q4_K multi-column path.
template<int NC>
__global__ void __launch_bounds__(256, 3)
mmvq_q4k_sh_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X, float* __restrict__ Y,
                   int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BLK = 144;
    __shared__ __align__(16) uint8_t s_act[NC * 16 * 40];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (int) blockIdx.x * 16 + warp * 2;
    const int row1 = row0 + 1;
    basalt::kernels::pdl_launch_dependents();
    basalt::kernels::pdl_wait();
    if (row0 >= n_out) return;
    const int nb = n_in / 256;
    const int xb = n_in / 32;
    const size_t xrow = (size_t) xb * 36;
    const int calls = nb * 16;
    const int niter = calls / 32;
    const uint8_t* wr0 = W + (size_t) row0 * (size_t) nb * BLK;
    const uint8_t* wr1 = W + (size_t) row1 * (size_t) nb * BLK;
    for (int c0 = 0; c0 < ncols; c0 += NC) {
        const int n = min(NC, ncols - c0);
        auto stage = [&](int it) {
            for (int col = warp; col < n; col += 8) {
                const uint8_t* src = X + (size_t) (c0 + col) * xrow + (size_t) it * 576;
                uint32_t* dst = reinterpret_cast<uint32_t*>(s_act + col * 640);
                auto put = [&](int g) {
                    const uint4 v = *reinterpret_cast<const uint4*>(src + g * 16);
                    const int rem = g * 4, blk = rem / 9, wd = rem - blk * 9;
                    const int base = rem + blk;
                    dst[base + 0 + (wd + 0 >= 9)] = v.x;
                    dst[base + 1 + (wd + 1 >= 9)] = v.y;
                    dst[base + 2 + (wd + 2 >= 9)] = v.z;
                    dst[base + 3 + (wd + 3 >= 9)] = v.w;
                };
                put(lane);
                if (lane < 4) put(32 + lane);
            }
        };
        float s0[NC], s1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { s0[c] = 0.0f; s1[c] = 0.0f; }
        for (int it = 0; it < niter; ++it) {
            stage(it);
            __syncthreads();
            const int k = it * 32 + lane;
            const int kbx = k >> 4, r = k & 15;
            const int bq8_offset = 2 * (r >> 2);
            const uint8_t* bp0 = wr0 + (size_t) kbx * BLK;
            const uint8_t* bp1 = wr1 + (size_t) kbx * BLK;
            const int* q40 = reinterpret_cast<const int*>(bp0 + 16 + 16 * bq8_offset + 4 * (r & 3));
            const int* q41 = reinterpret_cast<const int*>(bp1 + 16 + 16 * bq8_offset + 4 * (r & 3));
            const int v00 = q40[0], v10 = q40[4];
            const int v01 = q41[0], v11 = q41[4];
            uint16_t aux0[2], aux1[2];
            q4k_scale_min(bp0 + 4, bq8_offset, aux0);
            q4k_scale_min(bp1 + 4, bq8_offset, aux1);
            const uint32_t scm0 = (uint32_t) aux0[0] | ((uint32_t) aux0[1] << 16);
            const uint32_t scm1 = (uint32_t) aux1[0] | ((uint32_t) aux1[1] << 16);
            const float2 dmf0 = __half22float2(*reinterpret_cast<const half2*>(bp0));
            const float2 dmf1 = __half22float2(*reinterpret_cast<const half2*>(bp1));
            int v00i[2], v10i[2], sd0s[2], sm0s[2], v01i[2], v11i[2], sd1s[2], sm1s[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                v00i[i] = (v00 >> (4 * i)) & 0x0F0F0F0F;
                v10i[i] = (v10 >> (4 * i)) & 0x0F0F0F0F;
                sd0s[i] = (int) ((scm0 >> (8 * i)) & 0xffu);
                sm0s[i] = (int) ((scm0 >> (8 * (2 + i))) & 0xffu);
                v01i[i] = (v01 >> (4 * i)) & 0x0F0F0F0F;
                v11i[i] = (v11 >> (4 * i)) & 0x0F0F0F0F;
                sd1s[i] = (int) ((scm1 >> (8 * i)) & 0xffu);
                sm1s[i] = (int) ((scm1 >> (8 * (2 + i))) & 0xffu);
            }
            const int lbbase = (lane >> 4) * 8 + bq8_offset;
            const int q8off = r & 3;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < n) {
                    const uint8_t* xc = s_act + c * 640 + lbbase * 40;
                    float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint8_t* bq8 = xc + 40 * i;
                        const float d8 = __low2float(*reinterpret_cast<const half2*>(bq8));
                        const int* q8 = reinterpret_cast<const int*>(bq8 + 4) + q8off;
                        const int u0 = q8[0], u1 = q8[4];
                        const int dot2 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
                        const int dt0 = __dp4a(v10i[i], u1, __dp4a(v00i[i], u0, 0));
                        const int dt1 = __dp4a(v11i[i], u1, __dp4a(v01i[i], u0, 0));
                        d0 += d8 * (dt0 * sd0s[i]);
                        m0 += d8 * (dot2 * sm0s[i]);
                        d1 += d8 * (dt1 * sd1s[i]);
                        m1 += d8 * (dot2 * sm1s[i]);
                    }
                    s0[c] += dmf0.x * d0 - dmf0.y * m0;
                    s1[c] += dmf1.x * d1 - dmf1.y * m1;
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < n) {
                float v0 = s0[c], v1 = s1[c];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                }
                if (lane == c) {
                    Y[(size_t) (c0 + c) * n_out + row0] = v0;
                    Y[(size_t) (c0 + c) * n_out + row1] = v1;
                }
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

__global__ void repack_iq3_tiled_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nchunks,
                                        int nb, int blk) {
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= nchunks) return;
    const int nch = nb >> 1;
    const int tc = d >> 4, rr = d & 15;
    const int chunk = tc % nch, tile = tc / nch;
    const int row = tile * 16 + rr;
    const uint8_t* sp = src + (size_t) (row * nb + 2 * chunk) * blk;
    uint8_t* dp = dst + (size_t) d * (2 * blk);
    if (blk == 98) {   // IQ3_XXS: d[2] | aux[2][8][4] | idx[2][64]
        dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[98]; dp[3] = sp[99];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint8_t* a0 = sp + 66 + 4 * w;
            const uint8_t* a1 = sp + 164 + 4 * w;
            uint8_t* d0 = dp + 4 + 4 * w;
            uint8_t* d1 = dp + 36 + 4 * w;
            *reinterpret_cast<uint16_t*>(d0) = *reinterpret_cast<const uint16_t*>(a0);
            *reinterpret_cast<uint16_t*>(d0 + 2) = *reinterpret_cast<const uint16_t*>(a0 + 2);
            *reinterpret_cast<uint16_t*>(d1) = *reinterpret_cast<const uint16_t*>(a1);
            *reinterpret_cast<uint16_t*>(d1 + 2) = *reinterpret_cast<const uint16_t*>(a1 + 2);
        }
#pragma unroll
        for (int w = 0; w < 8; ++w)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                dp[68 + 8 * w + 2 * t] = sp[2 + 8 * w + t];
                dp[68 + 8 * w + 2 * t + 1] = sp[2 + 8 * w + 4 + t];
                dp[132 + 8 * w + 2 * t] = sp[100 + 8 * w + t];
                dp[132 + 8 * w + 2 * t + 1] = sp[100 + 8 * w + 4 + t];
            }
    } else {           // IQ3_S: d[2] | scales[2][4] | qh[2][8] | signs[2][8][4] | idx[2][64]
        dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[110]; dp[3] = sp[111];
        *reinterpret_cast<uint16_t*>(dp + 4) = *reinterpret_cast<const uint16_t*>(sp + 106);
        *reinterpret_cast<uint16_t*>(dp + 6) = *reinterpret_cast<const uint16_t*>(sp + 108);
        *reinterpret_cast<uint32_t*>(dp + 8) = *reinterpret_cast<const uint32_t*>(sp + 216);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            *reinterpret_cast<uint16_t*>(dp + 12 + 2 * k) = *reinterpret_cast<const uint16_t*>(sp + 66 + 2 * k);
#pragma unroll
        for (int k = 0; k < 2; ++k)
            *reinterpret_cast<uint32_t*>(dp + 20 + 4 * k) = *reinterpret_cast<const uint32_t*>(sp + 176 + 4 * k);
#pragma unroll
        for (int k = 0; k < 16; ++k)
            *reinterpret_cast<uint16_t*>(dp + 28 + 2 * k) = *reinterpret_cast<const uint16_t*>(sp + 74 + 2 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            *reinterpret_cast<uint32_t*>(dp + 60 + 4 * k) = *reinterpret_cast<const uint32_t*>(sp + 184 + 4 * k);
#pragma unroll
        for (int w = 0; w < 8; ++w)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                dp[92 + 8 * w + 2 * t] = sp[2 + 8 * w + t];
                dp[92 + 8 * w + 2 * t + 1] = sp[2 + 8 * w + 4 + t];
                dp[156 + 8 * w + 2 * t] = sp[112 + 8 * w + t];
                dp[156 + 8 * w + 2 * t + 1] = sp[112 + 8 * w + 4 + t];
            }
    }
}

bool repack_iq_tiled(void* weights, void* tmp, int nblocks, int nb, int blk) {
    if (blk == 136) {
        const int grid = std::min((nblocks + 7) / 8, 4096);
        repack_tiled_kernel<<<grid, 256>>>(static_cast<const uint8_t*>(weights), static_cast<uint8_t*>(tmp),
                                           nblocks, nb, blk);
    } else {
        const int nchunks = nblocks >> 1;
        const int grid = std::min((nchunks + 255) / 256, 4096);
        repack_iq3_tiled_kernel<<<grid, 256>>>(static_cast<const uint8_t*>(weights), static_cast<uint8_t*>(tmp),
                                                nchunks, nb, blk);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(weights, tmp, (size_t) nblocks * blk, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}


bool mmvq_q4k_mma(const void* weights, const void* x_q8_1, float* y,
                  int n_in, int n_out, int ncols, void* stream) {
    if (!weights || !x_q8_1 || !y || n_in <= 0 || n_out <= 0 || ncols < 1) return false;
    if ((n_in & 255) != 0) return false;
    const int nb = n_in / 256;
    const bool sh = (nb % 2 == 0) && (n_out % 16 == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(x_q8_1) & 15) == 0);
    if (sh) {
        const unsigned grid = (unsigned) ((n_out + 15) / 16);
        auto go = [&](auto tag) {
            constexpr int NC = decltype(tag)::value;
            basalt::kernels::launch_pdl(mmvq_q4k_sh_kernel<NC>, dim3(grid), dim3(256), 0,
                                        static_cast<cudaStream_t>(stream),
                                        static_cast<const uint8_t*>(weights), static_cast<const uint8_t*>(x_q8_1), y,
                                        n_in, n_out, ncols);
        };
        if (ncols <= 4) go(std::integral_constant<int, 4>{});
        else if (ncols <= 8) go(std::integral_constant<int, 8>{});
        else go(std::integral_constant<int, 16>{});
    } else {
        const unsigned grid = (unsigned) ((n_out + 3) / 4);
        basalt::kernels::launch_pdl(mmvq_q4k_kernel<8>, dim3(grid), dim3(128), 0,
                                    static_cast<cudaStream_t>(stream),
                                    static_cast<const uint8_t*>(weights), static_cast<const uint8_t*>(x_q8_1), y,
                                    n_in, n_out, ncols);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace muse
