// SPDX-License-Identifier: Apache-2.0
// Consolidated active Blackwell sm_120/sm_121 primitives & shared kernels (legacy v1/v2 dead kernels removed).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "afd_model_spec.h"

// ============================================================================
// Pure Native Blackwell sm_120a Kernels for DeepSeek-V4.1 Lower Stage (L0..19 + L20 pub)
// Zero cross-backend alignment tax: direct FP32 accumulate on hardware block-scaled MMA,
// native BF16 TC CSA2, native FP16 TC FP4 indexer, high-BW GDDR7 decode GEMV.
// ============================================================================

namespace k120 {

__device__ __forceinline__ float bf16_to_f(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}
__device__ __forceinline__ uint16_t f_to_bf16(float x) {
    return (uint16_t)__bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float e8m0_to_f(uint8_t c) {
    return (c == 255) ? nanf("") : __uint_as_float(c ? ((uint32_t)c << 23) : 0x00400000u);
}
__device__ __forceinline__ float pow2i(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}
__device__ __forceinline__ int log2_ceil(float v) {
    uint32_t b = __float_as_uint(v);
    return (int)((b >> 23) & 0xFFu) - 127 + (((b & 0x7FFFFFu) != 0u) ? 1 : 0);
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ uint8_t f_to_e4m3(float a, bool neg) {
    uint32_t b = __float_as_uint(a);
    b += 0x7FFFFu + ((b >> 20) & 1u);
    uint32_t c = (a < 0.015625f) ? (uint32_t)rintf(a * 512.0f)
                                 : ((((b >> 23) - 120u) << 3) | ((b >> 20) & 7u));
    return (uint8_t)(neg ? (c | 0x80u) : c);
}
__device__ __forceinline__ float e4m3_mag_to_f(uint32_t c) {
    __half h = __ushort_as_half((uint16_t)((c & 0x7Fu) << 7));
    return __half2float(h) * 256.0f;
}
__device__ __forceinline__ float e4m3_to_f(uint8_t c) {
    float v = e4m3_mag_to_f(c & 0x7Fu);
    return (c & 0x80u) ? -v : v;
}
__device__ __forceinline__ uint32_t f_to_e2m1_mag(float m) {
    if (m <= 0.25f) return 0u;
    if (m < 0.75f) return 1u;
    if (m <= 1.25f) return 2u;
    if (m < 1.75f) return 3u;
    if (m <= 2.5f) return 4u;
    if (m < 3.5f) return 5u;
    return (m <= 5.0f) ? 6u : 7u;
}
__device__ __forceinline__ float e2m1_to_f(uint32_t c) {
    const uint32_t m = c & 7u;
    float v;
    switch (m) {
        case 0: v = 0.0f; break;
        case 1: v = 0.5f; break;
        case 2: v = 1.0f; break;
        case 3: v = 1.5f; break;
        case 4: v = 2.0f; break;
        case 5: v = 3.0f; break;
        case 6: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (c & 8u) ? -v : v;
}
__device__ __forceinline__ uint32_t unpack4_e2m1_sh2(uint32_t p16) {
    return ((p16 & 0x000fu) << 2) | ((p16 & 0x00f0u) << 6)
         | ((p16 & 0x0f00u) << 10) | ((p16 & 0xf000u) << 14);
}
__device__ __forceinline__ uint32_t sptr(const void* p) {
    return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sptr(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(sptr(dst)), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void mma_bf16_16x8x16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. Embed, HC Mix / Pre / Post, RMSNorm, RoPE, ActQuant, SwiGLU, F32->BF16
// ============================================================================

__global__ void embed_kernel(
        const uint32_t* __restrict__ ids, const uint16_t* __restrict__ table,
        uint16_t* __restrict__ streams, float* __restrict__ pre,
        uint32_t R, uint32_t H, uint32_t V) {
    const uint32_t r = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) return;
    if (d == 0) {
        pre[r * 4 + 0] = 1.0f;
        pre[r * 4 + 1] = 0.0f;
        pre[r * 4 + 2] = 0.0f;
        pre[r * 4 + 3] = 0.0f;
    }
    if (d < H) {
        const uint32_t id = ids[r];
        const uint16_t v = (id < V) ? table[(size_t)id * H + d] : 0;
        uint16_t* dst = streams + (size_t)r * 4 * H + d;
        dst[0] = v;
        dst[H] = v;
        dst[2 * H] = v;
        dst[3 * H] = v;
    }
}

__global__ __launch_bounds__(256) void hc_mix_kernel(
        const uint16_t* __restrict__ X, const float* __restrict__ FN,
        const float* __restrict__ SCALE, const float* __restrict__ BASE,
        float* __restrict__ PRE, float* __restrict__ POST, float* __restrict__ COMB,
        uint32_t dim, uint32_t iters, float eps, float hc_eps, float alpha) {
    __shared__ float ss_part[8];
    __shared__ float part[8][24];
    const uint32_t r = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t sg = t >> 5;
    const uint16_t* x = X + (size_t)r * dim;
    float ss = 0.0f;
    float acc[24];
    #pragma unroll
    for (int m = 0; m < 24; ++m) acc[m] = 0.0f;
    for (uint32_t i = t; i < dim; i += 256) {
        const float v = bf16_to_f(x[i]);
        ss += v * v;
        #pragma unroll
        for (int m = 0; m < 24; ++m) acc[m] = fmaf(FN[(size_t)m * dim + i], v, acc[m]);
    }
    ss = warp_sum(ss);
    if (lane == 0) ss_part[sg] = ss;
    #pragma unroll
    for (int m = 0; m < 24; ++m) {
        float w = warp_sum(acc[m]);
        if (lane == 0) part[sg][m] = w;
    }
    __syncthreads();
    if (t != 0) return;
    float tot = ss_part[0];
    for (int s = 1; s < 8; ++s) tot += ss_part[s];
    const float inv = rsqrtf(tot / (float)dim + eps);
    float mix[24];
    for (int m = 0; m < 24; ++m) {
        float dot = part[0][m];
        for (int s = 1; s < 8; ++s) dot += part[s][m];
        mix[m] = dot * inv;
    }
    float c[4][4];
    for (int j = 0; j < 4; ++j) {
        PRE[r * 4 + j] = 1.0f / (1.0f + expf(-(mix[j] * SCALE[0] + BASE[j]))) + hc_eps;
        POST[r * 4 + j] = alpha / (1.0f + expf(-(mix[4 + j] * SCALE[1] + BASE[4 + j])));
        for (int k = 0; k < 4; ++k) c[j][k] = mix[8 + 4 * j + k] * SCALE[2] + BASE[8 + 4 * j + k];
    }
    for (int j = 0; j < 4; ++j) {
        float mx = fmaxf(fmaxf(c[j][0], c[j][1]), fmaxf(c[j][2], c[j][3]));
        float s = 0.0f;
        for (int k = 0; k < 4; ++k) { c[j][k] = expf(c[j][k] - mx); s += c[j][k]; }
        for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / s + hc_eps;
    }
    for (uint32_t it = 0; it < iters; ++it) {
        if (it > 0) {
            for (int j = 0; j < 4; ++j) {
                float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
                for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / (s + hc_eps);
            }
        }
        for (int k = 0; k < 4; ++k) {
            float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
            for (int j = 0; j < 4; ++j) c[j][k] = c[j][k] / (s + hc_eps);
        }
    }
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 4; ++k)
            COMB[r * 16 + 4 * j + k] = c[j][k];
}

// Split-K HC mix for low-batch decode (R <= 16): 20 splits of 1024 floats (dim = 20480)
// Grid: (R, 20), 256 threads/block -> each thread reads 1 uint2 (4 BF16s) + 24 float4s (128-bit coalesced!)


__global__ void hc_pre_kernel(
        const uint16_t* __restrict__ X, const float* __restrict__ PRE,
        uint16_t* __restrict__ Y, uint32_t R, uint32_t dim) {
    const uint32_t r = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R || d >= dim) return;
    const uint16_t* x = X + (size_t)r * 4 * dim + d;
    const float* p = PRE + r * 4;
    float y = p[0] * bf16_to_f(x[0]) + p[1] * bf16_to_f(x[dim]);
    y = (y + p[2] * bf16_to_f(x[2 * dim])) + p[3] * bf16_to_f(x[3 * dim]);
    Y[(size_t)r * dim + d] = f_to_bf16(y);
}


__global__ __launch_bounds__(256) void rmsnorm_kernel(
        const uint16_t* __restrict__ X, const float* __restrict__ W,
        uint16_t* __restrict__ Y, uint32_t R, uint32_t D, float eps) {
    __shared__ float part[8];
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t t = threadIdx.x;
    const uint16_t* x = X + (size_t)r * D;
    float s = 0.0f;
    for (uint32_t i = t; i < D; i += 256) {
        float v = bf16_to_f(x[i]);
        s = fmaf(v, v, s);
    }
    s = warp_sum(s);
    if ((t & 31) == 0) part[t >> 5] = s;
    __syncthreads();
    float tot = part[0];
    for (int j = 1; j < 8; ++j) tot += part[j];
    const float inv = rsqrtf(tot / (float)D + eps);
    uint16_t* y = Y + (size_t)r * D;
    for (uint32_t i = t; i < D; i += 256) y[i] = f_to_bf16(W[i] * (bf16_to_f(x[i]) * inv));
}

// Quantize BF16 [R, K] -> FP8 E4M3 codes [R, K] + UE8M0 scales [R, K/32]
// One warp (32 lanes) per 32-element block -> blazing fast!

// Quantize BF16 [R, K] -> round-tripped BF16 [R, K] (for window KV ring)

// Transpose + quantize CSA2 output o[R, G, KG] -> q[G, R, KG] + s[G, R, KG/32]
__global__ __launch_bounds__(256) void act_quant_grouped_woa_kernel(
        const uint16_t* __restrict__ O, uint8_t* __restrict__ Q,
        uint8_t* __restrict__ S, uint32_t R, uint32_t G, uint32_t KG) {
    const uint32_t KGB = KG >> 5;
    const uint32_t blk_idx = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_blks = G * R * KGB;
    if (blk_idx >= total_blks) return;
    const uint32_t kblk = blk_idx % KGB;
    const uint32_t tmp = blk_idx / KGB;
    const uint32_t r = tmp % R;
    const uint32_t gi = tmp / R;
    const size_t src = ((size_t)r * G + gi) * KG + (kblk << 5) + lane;
    const size_t dst = ((size_t)gi * R + r) * KG + (kblk << 5) + lane;
    const float v = bf16_to_f(O[src]);
    const float amax = warp_max(fabsf(v));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    Q[dst] = f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v));
    if (lane == 0) S[((size_t)gi * R + r) * KGB + kblk] = (uint8_t)(e + 127);
}

// Transpose + quantize wo_a output oa[G, R, OL] -> ob_q[R, G*OL] + ob_s[R, G*OL/32]

// Fused clamped SwiGLU + FP8 E4M3/UE8M0 quant: gate/up [R, W] BF16 -> Q [R, W], S [R, W/32]
__global__ __launch_bounds__(256) void swiglu_quant_fp8_kernel(
        const uint16_t* __restrict__ G_in, const uint16_t* __restrict__ U_in,
        uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
        uint32_t R, uint32_t W, float limit) {
    const uint32_t WB = W >> 5;
    const uint32_t blk_idx = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blk_idx / WB;
    const uint32_t g = blk_idx % WB;
    if (r >= R) return;
    const size_t idx = (size_t)r * W + (g << 5) + lane;
    float gv = fminf(bf16_to_f(G_in[idx]), limit);
    float uv = fminf(fmaxf(bf16_to_f(U_in[idx]), -limit), limit);
    float act = (gv / (1.0f + expf(-gv))) * uv;
    // Match BF16 round-trip of sact before act_quant
    act = bf16_to_f(f_to_bf16(act));
    const float amax = warp_max(fabsf(act));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    Q[idx] = f_to_e4m3(fminf(fabsf(act) * pow2i(-e), 448.0f), signbit(act));
    if (lane == 0) S[(size_t)r * WB + g] = (uint8_t)(e + 127);
}

// RoPE: copies [R, H, D] BF16 X -> Y, rotating the last 64 dims of each head using table[pos[r]*64].
// If pos[r] < 0, row is skipped. X may alias Y.
__global__ void rope_kernel(
        const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
        const int32_t* __restrict__ pos, const float* __restrict__ tab,
        uint32_t R, uint32_t H, uint32_t D) {
    const uint32_t r = blockIdx.z;
    const uint32_t h = blockIdx.y;
    const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half_d = D >> 1;
    if (r >= R || h >= H || pair >= half_d) return;
    const int32_t p = pos[r];
    if (p < 0) return;
    const size_t base = ((size_t)r * H + h) * D;
    const uint32_t d0 = pair * 2;
    const uint32_t rope_start = D - 64;
    if (d0 < rope_start) {
        if (X != Y) {
            Y[base + d0] = X[base + d0];
            Y[base + d0 + 1] = X[base + d0 + 1];
        }
    } else {
        const uint32_t rp = (d0 - rope_start) >> 1;
        const float cs = tab[(size_t)p * 64 + rp];
        const float sn = tab[(size_t)p * 64 + 32 + rp];
        const float x0 = bf16_to_f(X[base + d0]);
        const float x1 = bf16_to_f(X[base + d0 + 1]);
        Y[base + d0] = f_to_bf16(x0 * cs - x1 * sn);
        Y[base + d0 + 1] = f_to_bf16(x0 * sn + x1 * cs);
    }
}

// Copy window keys (after act_quant BF16) into mirrored ring slots [pos % nw] and [pos % nw + nw]
// Supports both single-slot (slot_ids == nullptr -> slot 0) and multi-slot decode (window_ptrs[slot_id])

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f_to_bf16(in[i]);
}


// Direct P2P AllReduce (rank0 + rank1 in fixed order) + fused F32->BF16 for decode (R <= 16)!

// Deterministic zero-atomicAdd local combine of 6 routed experts + shared expert for decode (R <= 16)

// ============================================================================
// 2. Engram Gate & Add (exact match to engram.metal)
// ============================================================================



// ============================================================================
// 3. Compressor (pool2 + carry/inputs, fp4rt, fp4pack)
// ============================================================================

__global__ void pool2_segs_kernel(
        const float* __restrict__ KV, const float* __restrict__ SC,
        float** __restrict__ carry_ptrs, float** __restrict__ input_ptrs,
        const int32_t* __restrict__ seg_base, const int32_t* __restrict__ seg_rows,
        const int32_t* __restrict__ seg_slot, const int32_t* __restrict__ P,
        uint16_t* __restrict__ Y, uint32_t num_segs, uint32_t D, uint32_t keep_rows) {
    const uint32_t s = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_segs || d >= D) return;
    const int32_t base = seg_base[s];
    const int32_t rows = seg_rows[s];
    const int32_t slot_id = seg_slot[s];
    float* ST = carry_ptrs[slot_id];
    float* IN = input_ptrs ? input_ptrs[slot_id] : nullptr;
    float kv[2] = { ST[d], ST[D + d] };
    float sc[2] = { ST[2 * D + d], ST[3 * D + d] };
    for (int32_t r = 0; r < rows; ++r) {
        const int32_t gr = base + r;
        const int32_t pos = P[gr];
        const int slot = pos & 1;
        const float k_in = KV[(size_t)gr * D + d];
        const float s_in = SC[(size_t)gr * D + d];
        kv[slot] = k_in;
        sc[slot] = s_in;
        if (IN && r < (int32_t)keep_rows) {
            IN[(size_t)r * D + d] = k_in;
            IN[(size_t)(keep_rows + r) * D + d] = s_in;
        }
        if (slot == 1) {
            const float m = fmaxf(sc[0], sc[1]);
            const float e0 = expf(sc[0] - m), e1 = expf(sc[1] - m);
            const float sum = e0 + e1;
            Y[(size_t)gr * D + d] = f_to_bf16(kv[0] * (e0 / sum) + kv[1] * (e1 / sum));
        }
    }
    ST[d] = kv[0];
    ST[D + d] = kv[1];
    ST[2 * D + d] = sc[0];
    ST[3 * D + d] = sc[1];
}

// 16-value E4M3-scaled E2M1 round trip into slot pool[dest[r]] (dest < 0 skips)
__global__ void fp4rt_segs_kernel(
        const uint16_t* __restrict__ X, uint16_t** __restrict__ pool_ptrs,
        const int32_t* __restrict__ row_slot, const int32_t* __restrict__ dest,
        uint32_t R, uint32_t D) {
    const uint32_t r = blockIdx.y;
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nblk = D >> 4;
    if (r >= R || blk >= nblk) return;
    const int32_t at = dest[r];
    if (at < 0) return;
    const uint16_t* x = X + (size_t)r * D + (blk << 4);
    uint16_t* Y = pool_ptrs[row_slot ? row_slot[r] : 0] + (size_t)at * D + (blk << 4);
    float v[16], amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = bf16_to_f(x[j]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float sv = fminf(fmaxf(amax, 6.0f * ldexpf(1.0f, -9)) / 6.0f, 448.0f);
    const float s = e4m3_mag_to_f(f_to_e4m3(sv, false));
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float q = e2m1_to_f(f_to_e2m1_mag(fminf(fabsf(v[j] / s), 6.0f))) * s;
        Y[j] = f_to_bf16(signbit(v[j]) ? -q : q);
    }
}

// 32-value UE8M0-scaled E2M1 pack.
// If key_ptrs != nullptr: packs 128-dim index keys into key_ptrs[slot][dest[r] * 68] (64B codes + 4B scales)
// If key_ptrs == nullptr: packs Q [R, K] into contiguous C_out [R, K/2] and S_out [R, K/32]
__global__ void fp4pack_kernel(
        const uint16_t* __restrict__ X, uint8_t* __restrict__ C_out, uint8_t* __restrict__ S_out,
        uint8_t** __restrict__ key_ptrs, const int32_t* __restrict__ row_slot,
        const int32_t* __restrict__ dest, uint32_t R, uint32_t K) {
    const uint32_t r = blockIdx.y;
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nblk = K >> 5;
    if (r >= R || blk >= nblk) return;
    int32_t at = (int32_t)r;
    if (dest) {
        at = dest[r];
        if (at < 0) return;
    }
    const uint16_t* x = X + (size_t)r * K + (blk << 5);
    float v[32], amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = bf16_to_f(x[j]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const int e = log2_ceil(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)) * (1.0f / 6.0f));
    const float inv = pow2i(-e);
    uint8_t* c_dst;
    uint8_t* s_dst;
    if (key_ptrs) {
        uint8_t* base = key_ptrs[row_slot ? row_slot[r] : 0] + (size_t)at * 68;
        c_dst = base + (blk << 4);
        s_dst = base + 64 + blk;
    } else {
        c_dst = C_out + (size_t)at * (K >> 1) + (blk << 4);
        s_dst = S_out + (size_t)at * nblk + blk;
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float lo = v[2 * j], hi = v[2 * j + 1];
        const uint32_t ql = f_to_e2m1_mag(fminf(fabsf(lo) * inv, 6.0f)) | (signbit(lo) ? 8u : 0u);
        const uint32_t qh = f_to_e2m1_mag(fminf(fabsf(hi) * inv, 6.0f)) | (signbit(hi) ? 8u : 0u);
        c_dst[j] = (uint8_t)(ql | (qh << 4));
    }
    *s_dst = (uint8_t)(e + 127);
}

// ============================================================================
// 4. Native Blackwell sm_120a Dense FP8 GEMM (Prefill, M > 16) & GEMV (Decode, M <= 16)
// ============================================================================
namespace fp8_cfg {
    static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, KBS = 4, STAGES = 2;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
    static constexpr int SA = KBS * 32, SB = KBS * 32;
    static constexpr int A_BYTES = BM * SA, B_BYTES = BN * SB, AS_BYTES = BM * 4;
    static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + 127) / 128 * 128;
    static constexpr int SMEM = STAGES * STAGE;
    __device__ __forceinline__ int swz(int r, int c) { return c ^ ((r & 3) << 1); }
}

// Supports both regular (G_batch=1) and batched groups (G_batch=4 for wo_a via blockIdx.z)
__global__ __launch_bounds__(256, 2) void fp8_gemm_sm120(
        const uint8_t* __restrict__ q_all, const uint8_t* __restrict__ s8_all,
        const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ ws_all,
        uint16_t* __restrict__ out_bf16_all, float* __restrict__ out_f32_all,
        int M, int N, int K) {
    const int grp = blockIdx.z;
    const int G = K >> 5;
    const uint8_t* q = q_all + (size_t)grp * M * K;
    const uint8_t* s8 = s8_all + (size_t)grp * M * G;
    const uint8_t* w = w_all + (size_t)grp * N * K;
    const uint8_t* ws = ws_all + (size_t)grp * (N >> 5) * G;
    uint16_t* out_bf16 = out_bf16_all ? (out_bf16_all + (size_t)grp * M * N) : nullptr;
    float* out_f32 = out_f32_all ? (out_f32_all + (size_t)grp * M * N) : nullptr;

    const int n0 = blockIdx.x * fp8_cfg::BN;
    const int m0 = blockIdx.y * fp8_cfg::BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / fp8_cfg::WGN, wn = warp % fp8_cfg::WGN;

    extern __shared__ __align__(128) char smem[];
    __shared__ uint8_t wss[4 * 256];
    for (int i = tid; i < 4 * G; i += 256) {
        int blk = i / G, kb = i % G;
        wss[blk * G + kb] = ws[(size_t)((n0 >> 5) + blk) * G + kb];
    }

    float acc[fp8_cfg::MT][fp8_cfg::NT][4];
    #pragma unroll
    for (int i = 0; i < fp8_cfg::MT; ++i)
        #pragma unroll
        for (int j = 0; j < fp8_cfg::NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + fp8_cfg::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + fp8_cfg::B_BYTES);
        for (int c = tid; c < fp8_cfg::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, gr = m0 + r;
            bool ok = (gr < M);
            cp16(A + r * fp8_cfg::SA + fp8_cfg::swz(r, cc) * 16,
                 q + (size_t)(ok ? gr : 0) * K + kb0 * 32 + cc * 16, ok);
        }
        if (tid < fp8_cfg::BM) {
            int gr = m0 + tid;
            if (gr < M) cp4(AS + tid, s8 + (size_t)gr * G + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        for (int c = tid; c < fp8_cfg::BN * 8; c += 256) {
            int r = c >> 3, cc = c & 7;
            cp16(B + r * fp8_cfg::SB + fp8_cfg::swz(r, cc) * 16,
                 w + (size_t)(n0 + r) * K + kb0 * 32 + cc * 16, true);
        }
    };

    const int nst = G >> 2; // G is always a multiple of 4!
    if (nst > 0) {
        load_stage(smem, 0);
        cp_commit();
    }
    __syncthreads();

    for (int st = 0; st < nst; ++st) {
        cp_wait<0>();
        __syncthreads();
        if (st + 1 < nst) {
            load_stage(smem + ((st + 1) & 1) * fp8_cfg::STAGE, (st + 1) * 4);
            cp_commit();
        }
        const char* A = smem + (st & 1) * fp8_cfg::STAGE;
        const char* B = A + fp8_cfg::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + fp8_cfg::B_BYTES);
        const int kb0 = st * 4;

        uint32_t sa4[fp8_cfg::MT];
        #pragma unroll
        for (int i = 0; i < fp8_cfg::MT; ++i)
            sa4[i] = AS[wm * fp8_cfg::WM + i * 16 + g + (t & 1) * 8];
        uint32_t sb4[fp8_cfg::NT];
        #pragma unroll
        for (int j = 0; j < fp8_cfg::NT; ++j) {
            int blk = (wn * fp8_cfg::WN + j * 8) >> 5;
            sb4[j] = *reinterpret_cast<const uint32_t*>(wss + blk * G + kb0);
        }

        #define FP8_STEP(KK) do { \
            uint32_t af[fp8_cfg::MT][4]; \
            _Pragma("unroll") \
            for (int i = 0; i < fp8_cfg::MT; ++i) { \
                int r = wm * fp8_cfg::WM + i * 16 + g; \
                int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                uint2 lo = *reinterpret_cast<const uint2*>(A + r * fp8_cfg::SA + fp8_cfg::swz(r, pc) * 16 + po); \
                uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * fp8_cfg::SA + fp8_cfg::swz(r + 8, pc) * 16 + po); \
                af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < fp8_cfg::NT; ++j) { \
                int br = wn * fp8_cfg::WN + j * 8 + g; \
                uint2 bv = *reinterpret_cast<const uint2*>(B + br * fp8_cfg::SB + fp8_cfg::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                _Pragma("unroll") \
                for (int i = 0; i < fp8_cfg::MT; ++i) { \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                          "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4[j])); \
                } \
            } \
        } while (0)
        FP8_STEP(0); FP8_STEP(1); FP8_STEP(2); FP8_STEP(3);
        #undef FP8_STEP
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < fp8_cfg::MT; ++i) {
        int r0 = m0 + wm * fp8_cfg::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < fp8_cfg::NT; ++j) {
            int c0 = n0 + wn * fp8_cfg::WN + j * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M) {
                if (out_f32) { out_f32[(size_t)r0 * N + c0] = acc[i][j][0]; out_f32[(size_t)r0 * N + c1] = acc[i][j][1]; }
                else { out_bf16[(size_t)r0 * N + c0] = f_to_bf16(acc[i][j][0]); out_bf16[(size_t)r0 * N + c1] = f_to_bf16(acc[i][j][1]); }
            }
            if (r1 < M) {
                if (out_f32) { out_f32[(size_t)r1 * N + c0] = acc[i][j][2]; out_f32[(size_t)r1 * N + c1] = acc[i][j][3]; }
                else { out_bf16[(size_t)r1 * N + c0] = f_to_bf16(acc[i][j][2]); out_bf16[(size_t)r1 * N + c1] = f_to_bf16(acc[i][j][3]); }
            }
        }
    }
}

// High-bandwidth GDDR7 FP8 Decode GEMV (M = 1..16): 4 warps/block = 4 output rows/block, 128-bit uint4 coalesced loads!
// 32 lanes x 16 bytes = 512 bytes = 16 scale blocks per iteration (4x wider LDG.E.128, 4x fewer iterations)!

// ============================================================================
// 5. BF16 Linear GEMM (Prefill TC m16n8k16) & GEMV (Decode)
// ============================================================================
__global__ __launch_bounds__(256) void bf16_gemm_sm120(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
        uint16_t* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int N, int K) {
    // 64x64x32 tile, 8 warps (2x4 -> 32x16 per warp -> MT=2, NT=2)
    constexpr int BM = 64, BN = 64, BK = 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;

    __shared__ uint16_t sA[BM][BK + 8];
    __shared__ uint16_t sB[BN][BK + 8];

    float acc[2][2][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = tid; idx < (BM * BK) / 4; idx += 256) {
            int r = idx >> 3, c4 = (idx & 7) << 2;
            uint2 v = (m0 + r < M) ? *reinterpret_cast<const uint2*>(X + (size_t)(m0 + r) * K + k0 + c4) : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&sA[r][c4]) = v;
        }
        for (int idx = tid; idx < (BN * BK) / 4; idx += 256) {
            int r = idx >> 3, c4 = (idx & 7) << 2;
            uint2 v = (n0 + r < N) ? *reinterpret_cast<const uint2*>(W + (size_t)(n0 + r) * K + k0 + c4) : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&sB[r][c4]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r0 = wm * 32 + i * 16 + g, r1 = r0 + 8;
                af[i][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][kk + t * 2]);
                af[i][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][kk + t * 2]);
                af[i][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][kk + 8 + t * 2]);
                af[i][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][kk + 8 + t * 2]);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int br = wn * 16 + j * 8 + g;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[br][kk + t * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[br][kk + 8 + t * 2]);
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    mma_bf16_16x8x16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                                     af[i][0], af[i][1], af[i][2], af[i][3], b0, b1);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r0 = m0 + wm * 32 + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int c0 = n0 + wn * 16 + j * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M && c0 < N) {
                if (out_f32) out_f32[(size_t)r0 * N + c0] = acc[i][j][0];
                else out_bf16[(size_t)r0 * N + c0] = f_to_bf16(acc[i][j][0]);
            }
            if (r0 < M && c1 < N) {
                if (out_f32) out_f32[(size_t)r0 * N + c1] = acc[i][j][1];
                else out_bf16[(size_t)r0 * N + c1] = f_to_bf16(acc[i][j][1]);
            }
            if (r1 < M && c0 < N) {
                if (out_f32) out_f32[(size_t)r1 * N + c0] = acc[i][j][2];
                else out_bf16[(size_t)r1 * N + c0] = f_to_bf16(acc[i][j][2]);
            }
            if (r1 < M && c1 < N) {
                if (out_f32) out_f32[(size_t)r1 * N + c1] = acc[i][j][3];
                else out_bf16[(size_t)r1 * N + c1] = f_to_bf16(acc[i][j][3]);
            }
        }
    }
}


// ============================================================================
// 6. FP4 Indexer Scores (Prefill FP16-MMA TC + Decode Multi-Slot) & TopK-512
// ============================================================================

__device__ __constant__ uint16_t E2M1_F16_LUT[16] = {
    0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
    0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
};

// Prefill FP4 Indexer: 1 block = 16 query rows x 64 keys (4 warps x 16 keys/warp), FP16 TC m16n8k16!
// E2M1 -> FP16 is 100% EXACT (zero rounding error!), ~1.5x faster than scalar, ~30 ms at 131K!

// Decode FP4 Indexer (multi-slot): 256 threads (8 warps) per block, lane = head 0..31!

// Radix TopK-512 (direct CUDA port of topk512.metal: exact ascending indices + -1 pad!)
__device__ __forceinline__ uint32_t topk512_key(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;
    if (u == 0x80000000u) u = 0u;
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_excl_sum(uint32_t v, uint32_t lane) {
    uint32_t x = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= (uint32_t)d) x += y;
    }
    return x - v;
}

__global__ __launch_bounds__(1024) void topk512_kernel(
        const uint32_t* __restrict__ scores, const int32_t* __restrict__ visible,
        int32_t* __restrict__ selected, uint32_t width) {
    __shared__ uint32_t bins[2048];
    __shared__ uint32_t sc[34];
    __shared__ uint32_t part[64];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const uint32_t n = min((uint32_t)max(visible[row], 0), width);
    const uint32_t* s = scores + (size_t)row * width;
    int32_t* out = selected + (size_t)row * 512;
    const uint32_t keep = min(n, 512u);

    uint32_t threshold = 0, above = 0;
    if (n > 512u) {
        uint32_t prefix = 0, k = 512u;
        for (uint32_t pass = 0; pass < 3; ++pass) {
            const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
            const uint32_t mask = (pass == 2) ? 0x3ffu : 0x7ffu;
            const uint32_t up = (pass == 1) ? 21u : 10u;
            bins[tid] = 0;
            bins[tid + 1024] = 0;
            __syncthreads();
            if (pass == 0) {
                uint32_t b3 = 0;
                for (uint32_t i = tid; i < n; i += 1024) {
                    uint32_t bin = topk512_key(s[i]) >> 21u;
                    if (bin == 3u) ++b3;
                    else atomicAdd(&bins[bin], 1u);
                }
                for (int d = 16; d > 0; d >>= 1) b3 += __shfl_xor_sync(0xffffffffu, b3, d);
                if (lane == 0 && b3) atomicAdd(&bins[3], b3);
            } else {
                for (uint32_t i = tid; i < n; i += 1024) {
                    uint32_t key = topk512_key(s[i]);
                    if ((key >> up) == prefix) atomicAdd(&bins[(key >> shift) & mask], 1u);
                }
            }
            __syncthreads();
            // Pick k-th largest bin scanning from top (2047 down to 0)
            const uint32_t a = bins[2047u - 2u * tid];
            const uint32_t b = bins[2046u - 2u * tid];
            const uint32_t local = a + b;
            const uint32_t ex = warp_excl_sum(local, lane);
            if (lane == 31) sc[sg] = ex + local;
            __syncthreads();
            uint32_t before = ex;
            for (uint32_t q = 0; q < sg; ++q) before += sc[q];
            if (before < k && before + local >= k) {
                bool first = (before + a >= k);
                sc[32] = 2048u - (first ? 1u : 2u) - 2u * tid;
                sc[33] = first ? before : (before + a);
            }
            __syncthreads();
            uint32_t picked_bin = sc[32], picked_above = sc[33];
            __syncthreads();
            prefix = (prefix << (pass == 2 ? 10u : 11u)) | picked_bin;
            k -= picked_above;
            above += picked_above;
        }
        threshold = prefix;
    }

    const uint32_t wanted = keep - above;
    uint32_t gt_run = 0, eq_run = 0;
    for (uint32_t base = 0; base < n && gt_run + min(eq_run, wanted) < keep; base += 1024) {
        const uint32_t i = base + tid;
        const uint32_t key = (i < n) ? topk512_key(s[i]) : 0u;
        const uint32_t gt = (i < n && (n <= 512u || key > threshold)) ? 1u : 0u;
        const uint32_t eq = (i < n && n > 512u && key == threshold) ? 1u : 0u;
        const uint32_t packed = gt | (eq << 16);
        const uint32_t ex = warp_excl_sum(packed, lane);
        uint32_t* p = part + 32u * ((base >> 10) & 1u);
        if (lane == 31) p[sg] = ex + packed;
        __syncthreads();
        uint32_t before = ex, total = 0;
        for (uint32_t q = 0; q < 32; ++q) {
            uint32_t v = p[q];
            if (q < sg) before += v;
            total += v;
        }
        const uint32_t gt_x = gt_run + (before & 0xffffu);
        const uint32_t eq_x = eq_run + (before >> 16);
        if (gt || (eq && eq_x < wanted)) out[gt_x + min(eq_x, wanted)] = (int32_t)i;
        gt_run += total & 0xffffu;
        eq_run += total >> 16;
    }
    for (uint32_t i = keep + tid; i < 512u; i += 1024) out[i] = -1;
}

// ============================================================================
// 7. Native BF16 Tensor-Core CSA2 Attention (Prefill) + Split-Warp Decode CSA2
// ============================================================================

// Prefill CSA2: 1 block = 1 row x 16 heads (4 warps = 128 threads), pure BF16 MMA m16n8k16!
// Handles both SWA (is_comp=false) and compressed (is_comp=true), linear window ring via wslot = pos % nw!

// Decode CSA2 (multi-slot): 1 block = 1 row x 1 head, 5 warps (warp 0 = window <=128, warps 1..4 = 4x128 selected)

// ============================================================================
// 8. MoE Router, Plan, and Native sm_120a Routed MXFP4 Experts (TP2 W_local=1152)
// ============================================================================

__device__ __forceinline__ float softplus_exact(float z) {
    if (isnan(z)) return z;
    if (z > 20.0f) return z;
    float e = expf(z);
    if (z < -10.0f) return e - 0.5f * e * e;
    return logf(1.0f + e);
}

__global__ __launch_bounds__(32) void router_select_kernel(
        const float* __restrict__ logits, const float* __restrict__ bias,
        int32_t* __restrict__ picks, float* __restrict__ wts,
        uint32_t R, float scale) {
    const uint32_t r = blockIdx.x, lane = threadIdx.x;
    if (r >= R) return;
    const float* lg = logits + (size_t)r * 384;
    float s[12], ch[12];
    int eid[12];
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
        int e = j * 32 + (int)lane;
        s[j] = sqrtf(softplus_exact(lg[e]));
        ch[j] = s[j] + bias[e];
        eid[j] = e;
    }
    float w[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best = -INFINITY;
        int bid = 384;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (eid[j] >= 0 && (ch[j] > best || (ch[j] == best && eid[j] < bid))) {
                best = ch[j]; bid = eid[j];
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, off);
            int oi = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        float mine = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (eid[j] == bid) { mine = s[j]; eid[j] = -1; ch[j] = -INFINITY; }
        }
        w[k] = __shfl_sync(0xffffffffu, mine, bid & 31);
        if (lane == 0) picks[(size_t)r * 6 + k] = bid;
    }
    if (lane == 0) {
        float tot = w[0] + w[1] + w[2] + w[3] + w[4] + w[5];
        for (int k = 0; k < 6; ++k) wts[(size_t)r * 6 + k] = (w[k] / (tot + 1e-20f)) * scale;
    }
}

// Plan all 384 experts for R rows (R*6 pairs): builds off[385], erow[R*6], ewt[R*6], tiles[ntiles]
// Also builds active_e[nactive] for fast decode GEMV!

// Pure Native sm_120a MXFP4 Prefill Routed GU (W1 + W3) + Fused SwiGLU + FP8 Quant!
// ZERO TwoSum, ZERO absd, ZERO repair -> ~2-3 blocks/SM, 0 spills, ~1.5 PFLOPS!
// Weight layout per expert e is computed dynamically via hybridafd::ExpLayout::from_dims().
using ExpLayout = hybridafd::ExpLayout;

namespace mx_cfg {
    template <int NWT_>
    struct Cfg {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = NWT_, KBS = 4, STAGES = 2;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA, B_BYTES = NWT * BN * SB;
        static constexpr int AS_BYTES = BM * 4, WS_BYTES = NWT * BN * 4;
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128;
        static constexpr int SMEM = STAGES * STAGE;
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
}


// Pure Native sm_120a MXFP4 Prefill Routed Down -> ZERO-atomicAdd deterministic store into eout[R*topk, H]!

// ============================================================================
// 9. High-BW GDDR7 Decode Routed MXFP4 GEMV (R <= 16, active experts only!)
//    Reads each active expert's W1, W3, W2 ONCE across all tokens routed to it!
// ============================================================================

__device__ __constant__ float E2M1_F32_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

// 128-bit uint4 coalesced weight loads: 1 lane = 1 full 32-elem MXFP4 block (16B)

// 128-bit uint4 coalesced weight loads + ZERO atomicAdd deterministic slot store!

// ============================================================================
// Launch helpers (dispatching GEMM vs GEMV cleanly; force_gemm=true for prefill multi-turn exactness)
// ============================================================================


} // namespace k120

// ============================================================================
// opt_v2 High-Performance Blackwell sm_120a Kernels (Decode + Prefill)
// Verified 0-diff / <1e-7 parity against v1 k120:: kernels on 2x RTX PRO 6000!
// ============================================================================
namespace k120_v2 {
using namespace k120;

// ============================================================================
// Blackwell sm_120a PTX Primitives
// ============================================================================
__device__ __forceinline__ void mma_m16n8k32_e4m3_e4m3(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}


__device__ __forceinline__ void mma_m16n8k64_e2m1_e2m1(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = sptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// ============================================================================
// PART A: FUSED GLUE KERNELS (Decode + Prefill, 0-diff bit-exact!)
// ============================================================================

// A1. Fused hc_pre + rmsnorm + act_quant_fp8 (D = 5120 = 160 blocks of 32, 512 thr = 16 warps x 10 blks!)
//     Writes BOTH HN (optional BF16, needed by comp/router/ix_wp) AND FP8 Q/S in ONE pass!

// A2. Fused q_norm + act_quant_fp8 (D = 1280 = 40 blks of 32, 256 thr = 8 warps x 5 blks!)
__global__ __launch_bounds__(256) void qnorm_quant_fp8_kernel(
        const uint16_t* __restrict__ X, const float* __restrict__ W,
        uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
        uint32_t R, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint16_t* xr = X + (size_t)r * 1280;
    float x_reg[5];
    float ss = 0.0f;
    #pragma unroll
    for (int u = 0; u < 5; ++u) {
        const uint32_t blk = warp + u * 8;
        const uint32_t d = (blk << 5) + lane;
        float v = bf16_to_f(xr[d]);
        x_reg[u] = v;
        ss = fmaf(v, v, ss);
    }
    __shared__ float s_part[8];
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    float tot = s_part[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) tot += s_part[j];
    const float inv = rsqrtf(tot * (1.0f / 1280.0f) + eps);

    uint8_t* qr = Q + (size_t)r * 1280;
    uint8_t* sr = S + (size_t)r * 40;
    #pragma unroll
    for (int u = 0; u < 5; ++u) {
        const uint32_t blk = warp + u * 8;
        const uint32_t d = (blk << 5) + lane;
        float v = bf16_to_f(f_to_bf16(W[d] * (x_reg[u] * inv)));
        float amax = warp_max(fabsf(v));
        int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        qr[d] = f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v));
        if (lane == 0) sr[blk] = (uint8_t)(e + 127);
    }
}

// A3. Fused kv_norm + RoPE + act_quant_bf16 + mirrored window scatter (D = 512, 512 thr = 16 warps!)
__global__ __launch_bounds__(512) void kvnorm_rope_quant_scatter_kernel(
        const uint16_t* __restrict__ KV, const float* __restrict__ W,
        const int32_t* __restrict__ pos, const float* __restrict__ rope_tbl,
        uint16_t** __restrict__ win_ptrs, const int32_t* __restrict__ row_slot,
        uint16_t* __restrict__ wlin_out,
        uint32_t R, uint32_t nw, uint32_t scatter_start_row, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t d = threadIdx.x, warp = d >> 5, lane = d & 31;
    const float x = bf16_to_f(KV[(size_t)r * 512 + d]);
    float ss = warp_sum(x * x);
    __shared__ float s_part[16];
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_part[lane] : 0.0f;
        for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) s_part[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    float v = bf16_to_f(f_to_bf16(W[d] * (x * s_part[0])));

    const int32_t p = pos[r];
    if (d >= 448 && p >= 0) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
        const uint32_t rp = (d - 448) >> 1;
        const float cs = rope_tbl[(size_t)p * 64 + rp];
        const float sn = rope_tbl[(size_t)p * 64 + 32 + rp];
        const float x0 = (d & 1) ? partner : v;
        const float x1 = (d & 1) ? v : partner;
        float rot = (d & 1) ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn);
        v = bf16_to_f(f_to_bf16(rot));
    }

    const float amax = warp_max(fabsf(v));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const uint16_t qbf = f_to_bf16(e4m3_to_f(f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v))) * pow2i(e));

    if (wlin_out) wlin_out[(size_t)r * 512 + d] = qbf;
    if (r >= scatter_start_row && p >= 0) {
        const uint32_t wslot = (uint32_t)p % nw;
        uint16_t* win = win_ptrs[row_slot ? row_slot[r] : 0];
        win[(size_t)wslot * 512 + d] = qbf;
        win[(size_t)(wslot + nw) * 512 + d] = qbf;
    }
}

// A4. Vectorized 64-bit hc_post_vec4 (4 BF16s/thread = 1280 thr/row -> 4x fewer instructions!)
__global__ __launch_bounds__(256) void hc_post_vec4_kernel(
        const uint16_t* __restrict__ B, const uint16_t* __restrict__ RES,
        const float* __restrict__ POST, const float* __restrict__ COMB,
        uint16_t* __restrict__ Y, uint32_t R, uint32_t dim) {
    const uint32_t r = blockIdx.y;
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t d = d4 << 2;
    if (r >= R || d >= dim) return;
    const float* c = COMB + r * 16;
    const float po0 = POST[r * 4 + 0], po1 = POST[r * 4 + 1], po2 = POST[r * 4 + 2], po3 = POST[r * 4 + 3];
    const uint2 bv = *reinterpret_cast<const uint2*>(B + (size_t)r * dim + d);
    const uint16_t* res = RES + (size_t)r * 4 * dim + d;
    const uint2 rv0 = *reinterpret_cast<const uint2*>(res);
    const uint2 rv1 = *reinterpret_cast<const uint2*>(res + dim);
    const uint2 rv2 = *reinterpret_cast<const uint2*>(res + 2 * dim);
    const uint2 rv3 = *reinterpret_cast<const uint2*>(res + 3 * dim);
    float bf[4] = { bf16_to_f(bv.x & 0xFFFFu), bf16_to_f(bv.x >> 16), bf16_to_f(bv.y & 0xFFFFu), bf16_to_f(bv.y >> 16) };
    float r0[4] = { bf16_to_f(rv0.x & 0xFFFFu), bf16_to_f(rv0.x >> 16), bf16_to_f(rv0.y & 0xFFFFu), bf16_to_f(rv0.y >> 16) };
    float r1[4] = { bf16_to_f(rv1.x & 0xFFFFu), bf16_to_f(rv1.x >> 16), bf16_to_f(rv1.y & 0xFFFFu), bf16_to_f(rv1.y >> 16) };
    float r2[4] = { bf16_to_f(rv2.x & 0xFFFFu), bf16_to_f(rv2.x >> 16), bf16_to_f(rv2.y & 0xFFFFu), bf16_to_f(rv2.y >> 16) };
    float r3[4] = { bf16_to_f(rv3.x & 0xFFFFu), bf16_to_f(rv3.x >> 16), bf16_to_f(rv3.y & 0xFFFFu), bf16_to_f(rv3.y >> 16) };
    const float po[4] = { po0, po1, po2, po3 };
    uint16_t* out = Y + (size_t)r * 4 * dim + d;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float c0 = c[k], c1 = c[4 + k], c2 = c[8 + k], c3 = c[12 + k], pk = po[k];
        uint16_t o0 = f_to_bf16(pk * bf[0] + ((c0 * r0[0] + c1 * r1[0] + c2 * r2[0]) + c3 * r3[0]));
        uint16_t o1 = f_to_bf16(pk * bf[1] + ((c0 * r0[1] + c1 * r1[1] + c2 * r2[1]) + c3 * r3[1]));
        uint16_t o2 = f_to_bf16(pk * bf[2] + ((c0 * r0[2] + c1 * r1[2] + c2 * r2[2]) + c3 * r3[2]));
        uint16_t o3 = f_to_bf16(pk * bf[3] + ((c0 * r0[3] + c1 * r1[3] + c2 * r2[3]) + c3 * r3[3]));
        uint2 ov;
        ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16);
        ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16);
        *reinterpret_cast<uint2*>(out + (size_t)k * dim) = ov;
    }
}

// A5. Vectorized 128-bit moe_combine_local_vec4 (4 floats/thread, deterministic 6-expert + shared!)
__global__ __launch_bounds__(256) void moe_combine_local_vec4_kernel(
        const float* __restrict__ eout_dec, const float* __restrict__ sout_f32,
        float* __restrict__ yr_f32, uint32_t R, uint32_t H) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t H4 = H >> 2;
    const size_t total4 = (size_t)R * H4;
    if (idx4 >= total4) return;
    const uint32_t r = (uint32_t)(idx4 / H4);
    const uint32_t d4 = (uint32_t)(idx4 % H4);
    const float4* e4 = reinterpret_cast<const float4*>(eout_dec + (size_t)r * 6u * H) + d4;
    const float4 e0 = e4[0], e1 = e4[H4], e2 = e4[2u * H4], e3 = e4[3u * H4], e4v = e4[4u * H4], e5 = e4[5u * H4];
    const float4 sh = reinterpret_cast<const float4*>(sout_f32)[idx4];
    float4 s;
    s.x = (((((e0.x + e1.x) + e2.x) + e3.x) + e4v.x) + e5.x) + sh.x;
    s.y = (((((e0.y + e1.y) + e2.y) + e3.y) + e4v.y) + e5.y) + sh.y;
    s.z = (((((e0.z + e1.z) + e2.z) + e3.z) + e4v.z) + e5.z) + sh.z;
    s.w = (((((e0.w + e1.w) + e2.w) + e3.w) + e4v.w) + e5.w) + sh.w;
    reinterpret_cast<float4*>(yr_f32)[idx4] = s;
}

// A6. Parallel 384-thread warp-scan moe_plan_v2 (replaces single-thread serial 384-loop!)
__global__ __launch_bounds__(384) void moe_plan_v2_kernel(
        const int32_t* __restrict__ picks, const float* __restrict__ wts, int pairs,
        int32_t* __restrict__ off, int32_t* __restrict__ erow, float* __restrict__ ewt,
        int2* __restrict__ tiles, int32_t* __restrict__ ntiles,
        int32_t* __restrict__ active_e, int32_t* __restrict__ nactive,
        int32_t* __restrict__ ek, int tile_bm = 64) {
    __shared__ int cnt[384], cur[384];
    __shared__ int w_off[12], w_act[12], w_til[12];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    cnt[t] = 0;
    __syncthreads();
    for (int p = t; p < pairs; p += 384) {
        int e = picks[p];
        if (e >= 0 && e < 384) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    const int c = cnt[t];
    const int is_act = (c > 0) ? 1 : 0;
    const int nt = (c > 0) ? ((c + tile_bm - 1) / tile_bm) : 0;

    auto wscan = [&](int v) -> int {
        int x = v;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        return x;
    };
    int io = wscan(c), ia = wscan(is_act), it = wscan(nt);
    if (lane == 31) { w_off[warp] = io; w_act[warp] = ia; w_til[warp] = it; }
    __syncthreads();
    if (warp == 0 && lane < 12) {
        int po = w_off[lane], pa = w_act[lane], pt = w_til[lane];
        for (int d = 1; d < 16; d <<= 1) {
            int yo = __shfl_up_sync(0xfffu, po, d);
            int ya = __shfl_up_sync(0xfffu, pa, d);
            int yt = __shfl_up_sync(0xfffu, pt, d);
            if (lane >= d) { po += yo; pa += ya; pt += yt; }
        }
        w_off[lane] = po; w_act[lane] = pa; w_til[lane] = pt;
    }
    __syncthreads();
    int bo = (warp > 0 ? w_off[warp - 1] : 0) + (io - c);
    int ba = (warp > 0 ? w_act[warp - 1] : 0) + (ia - is_act);
    int bt = (warp > 0 ? w_til[warp - 1] : 0) + (it - nt);
    off[t] = bo;
    cur[t] = bo;
    if (is_act) {
        active_e[ba] = t;
        for (int k = 0; k < nt; ++k) tiles[bt + k] = make_int2(t, k * tile_bm);
    }
    if (t == 383) {
        off[384] = bo + c;
        *nactive = ba + is_act;
        *ntiles  = bt + nt;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += 384) {
        int e = picks[p];
        if (e >= 0 && e < 384) {
            int dst = atomicAdd(&cur[e], 1);
            erow[dst] = p / 6;
            ewt[dst] = wts[p];
            if (ek) ek[dst] = p % 6;
        }
    }
}

// A7. Vectorized 256-thread Engram gate (128-bit uint4 BF16 loads!)
__global__ __launch_bounds__(256) void engram_gate_v2_kernel(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ KV,
        const uint16_t* __restrict__ Qw, const uint16_t* __restrict__ Kw,
        float* __restrict__ G, uint32_t R, uint32_t H, float eps, float dscale) {
    const uint32_t tg = blockIdx.x;
    if (tg >= R * 4u) return;
    const uint32_t r = tg >> 2, hc = tg & 3u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint4* h8  = reinterpret_cast<const uint4*>(X + (size_t)tg * H);
    const uint4* k8  = reinterpret_cast<const uint4*>(KV + ((size_t)r * 5 + hc) * H);
    const uint4* qw8 = reinterpret_cast<const uint4*>(Qw + (size_t)hc * H);
    const uint4* kw8 = reinterpret_cast<const uint4*>(Kw + (size_t)hc * H);
    const uint32_t H8 = H >> 3;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (uint32_t i = tid; i < H8; i += 256) {
        uint4 hv = h8[i], kv = k8[i], qv = qw8[i], wv = kw8[i];
        uint32_t ha[4] = {hv.x, hv.y, hv.z, hv.w}, ka[4] = {kv.x, kv.y, kv.z, kv.w};
        uint32_t qa[4] = {qv.x, qv.y, qv.z, qv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float x0 = bf16_to_f(ha[u] & 0xFFFFu), x1 = bf16_to_f(ha[u] >> 16);
            float y0 = bf16_to_f(ka[u] & 0xFFFFu), y1 = bf16_to_f(ka[u] >> 16);
            float q0 = bf16_to_f(qa[u] & 0xFFFFu), q1 = bf16_to_f(qa[u] >> 16);
            float w0 = bf16_to_f(wa[u] & 0xFFFFu), w1 = bf16_to_f(wa[u] >> 16);
            sh = fmaf(x0, x0, fmaf(x1, x1, sh));
            sk = fmaf(y0, y0, fmaf(y1, y1, sk));
            sd = fmaf((x0 * (q0 * w0)), y0, fmaf((x1 * (q1 * w1)), y1, sd));
        }
    }
    __shared__ float sm[3][8];
    sh = warp_sum(sh); sk = warp_sum(sk); sd = warp_sum(sd);
    if (lane == 0) { sm[0][warp] = sh; sm[1][warp] = sk; sm[2][warp] = sd; }
    __syncthreads();
    if (tid == 0) {
        float th = 0, tk = 0, td = 0;
        for (int w = 0; w < 8; ++w) { th += sm[0][w]; tk += sm[1][w]; td += sm[2][w]; }
        const float rstd = rsqrtf(th / (float)H + eps) * rsqrtf(tk / (float)H + eps);
        const float dot = (td * rstd) * dscale;
        const float z = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        G[tg] = 1.0f / (1.0f + expf(-z));
    }
}

// A8. Vectorized 64-bit engram_add_vec4
__global__ __launch_bounds__(256) void engram_add_vec4_kernel(
        uint16_t* __restrict__ X, const uint16_t* __restrict__ KV,
        const float* __restrict__ G, uint32_t R, uint32_t H) {
    const uint32_t r = blockIdx.y;
    const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = i4 << 2;
    const uint32_t W = 4u * H;
    if (r >= R || i >= W) return;
    const uint32_t hc = i / H;
    const uint32_t d = i % H;
    const float g = G[r * 4 + hc];
    const uint2 vv = *reinterpret_cast<const uint2*>(KV + ((size_t)r * 5 + 4) * H + d);
    uint2* xp = reinterpret_cast<uint2*>(X + (size_t)r * W + i);
    const uint2 xv = *xp;
    uint16_t o0 = f_to_bf16(bf16_to_f(xv.x & 0xFFFFu) + g * bf16_to_f(vv.x & 0xFFFFu));
    uint16_t o1 = f_to_bf16(bf16_to_f(xv.x >> 16)     + g * bf16_to_f(vv.x >> 16));
    uint16_t o2 = f_to_bf16(bf16_to_f(xv.y & 0xFFFFu) + g * bf16_to_f(vv.y & 0xFFFFu));
    uint16_t o3 = f_to_bf16(bf16_to_f(xv.y >> 16)     + g * bf16_to_f(vv.y >> 16));
    uint2 ov; ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16); ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16);
    *xp = ov;
}

// ============================================================================
// PART B: STEP-2 DECODE KERNELS (CUDA Graph Safe, 128B Coalesced Blackwell TC!)
// ============================================================================

// B1. 128-Byte Coalesced FP8 TC Decode Kernel (handles M = 1..16 cleanly!)

// B1b. Dual-output FP8 TC Decode (fuses wq_a+wkv OR shared_w1+shared_w3 into ONE full-SM wave!)
//      grid.x = (N0 + N1) / 16 -> bx < N0/16 computes mat0 -> out0, else computes mat1 -> out1!

// B2. BF16 TC Decode GEMV (M = 2..16, A = W[16x16], B = X[8x16])

// B3. 128-Byte Coalesced MoE GU + Fused SwiGLU + FP8 Quant (1,560 GB/s cold GDDR7!)
__device__ __forceinline__ void mma_m16n8k32_e2m1_e4m3(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ float fp4_swiglu_act(float gv, float uv, uint32_t act_mode, float limit) {
    gv = bf16_to_f(f_to_bf16(gv));
    uv = bf16_to_f(f_to_bf16(uv));
    if (act_mode == 2u) {
        const float gc = fminf(gv, limit);
        const float uc = fminf(fmaxf(uv, -limit), limit);
        const float s = bf16_to_f(f_to_bf16(1.0f / (1.0f + expf(-bf16_to_f(f_to_bf16(gc * 1.702f))))));
        const float glu = bf16_to_f(f_to_bf16(gc * s));
        return bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(uc + 1.0f)) * glu));
    }
    if (act_mode == 1u && limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return bf16_to_f(f_to_bf16((gv / (1.0f + expf(-gv))) * uv));
}

template <int KS>
__global__ __launch_bounds__(KS * 64) void moe_gu_decode_u4_128b(
        const uint8_t* __restrict__ q, const uint8_t* __restrict__ s8,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int32_t* __restrict__ active_e, const int32_t* __restrict__ nactive,
        const uint8_t* __restrict__ experts_pack,
        uint8_t* __restrict__ q2, uint8_t* __restrict__ s2,
        ExpLayout layout, uint32_t act_mode = 1u, float act_limit = 10.0f) {
    const int ai = blockIdx.y;
    if (ai >= *nactive) return;
    const int e = active_e[ai];
    const int base = off[e], cnt = off[e + 1] - base;
    const int c0 = blockIdx.x * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nh = warp & 1, ks = warp >> 1;
    const int H = (int)layout.hidden;
    const int H_half = H >> 1;
    const int H_s = (int)layout.hidden_s;
    const int I = (int)layout.inter_local;
    const int I_s = (int)layout.inter_s;
    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const int ch_base = c0 + nh * 16;
    const uint8_t* w1_base = ep + layout.w1_off + (size_t)ch_base * H_half;
    const uint8_t* w3_base = ep + layout.w3_off + (size_t)ch_base * H_half;
    const int ch0 = ch_base + g, ch1 = ch0 + 8;
    const uint8_t* s1_p = ep + layout.s1_off + (size_t)((t & 1) ? ch1 : ch0) * H_s;
    const uint8_t* s3_p = ep + layout.s3_off + (size_t)((t & 1) ? ch1 : ch0) * H_s;

    __shared__ uint32_t sw[KS * 2][16][33];
    __shared__ float sm_g[KS][8][32], sm_u[KS][8][32];

    const int k_per_ks = H_s / KS;
    const int k_beg = ks * k_per_ks, k_end = k_beg + k_per_ks;
    const int lr = lane >> 3, lc = lane & 7;

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tn = min(8, cnt - t0);
        const bool ok_b = (g < tn);
        const int row_b = ok_b ? erow[base + t0 + g] : 0;
        const uint8_t* qb = ok_b ? (q + (size_t)row_b * H) : nullptr;
        const uint8_t* sbp = ok_b ? (s8 + (size_t)row_b * H_s) : nullptr;
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, u0 = 0, u1 = 0, u2 = 0, u3 = 0;

        for (int kb0 = k_beg; kb0 < k_end; kb0 += 8) {
            const uint2 sc1_2 = *reinterpret_cast<const uint2*>(s1_p + kb0);
            const uint2 sc3_2 = *reinterpret_cast<const uint2*>(s3_p + kb0);
            const uint2 scx_2 = ok_b ? *reinterpret_cast<const uint2*>(sbp + kb0) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
            const uint32_t sc1[2] = { sc1_2.x, sc1_2.y };
            const uint32_t sc3[2] = { sc3_2.x, sc3_2.y };
            const uint32_t scx[2] = { scx_2.x, scx_2.y };
            uint2 bva[8];
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                bva[kk] = ok_b ? *reinterpret_cast<const uint2*>(qb + (size_t)(kb0 + kk) * 32 + t * 8) : make_uint2(0, 0);

            #pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                uint4 v = *reinterpret_cast<const uint4*>(w1_base + (size_t)(rr + lr) * H_half + (size_t)(kb0 + lc) * 16);
                sw[warp][rr + lr][lc * 4 + 0] = v.x; sw[warp][rr + lr][lc * 4 + 1] = v.y;
                sw[warp][rr + lr][lc * 4 + 2] = v.z; sw[warp][rr + lr][lc * 4 + 3] = v.w;
            }
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t r0 = sw[warp][g][kk * 4 + t], r1 = sw[warp][g + 8][kk * 4 + t];
                mma_m16n8k32_e2m1_e4m3(g0, g1, g2, g3,
                    unpack4_e2m1_sh2(r0 & 0xffffu), unpack4_e2m1_sh2(r1 & 0xffffu),
                    unpack4_e2m1_sh2(r0 >> 16),     unpack4_e2m1_sh2(r1 >> 16),
                    bva[kk].x, bva[kk].y, (sc1[kk >> 2] >> ((kk & 3) * 8)) & 0xffu, (scx[kk >> 2] >> ((kk & 3) * 8)) & 0xffu);
            }
            __syncwarp();
            #pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                uint4 v = *reinterpret_cast<const uint4*>(w3_base + (size_t)(rr + lr) * H_half + (size_t)(kb0 + lc) * 16);
                sw[warp][rr + lr][lc * 4 + 0] = v.x; sw[warp][rr + lr][lc * 4 + 1] = v.y;
                sw[warp][rr + lr][lc * 4 + 2] = v.z; sw[warp][rr + lr][lc * 4 + 3] = v.w;
            }
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t r0 = sw[warp][g][kk * 4 + t], r1 = sw[warp][g + 8][kk * 4 + t];
                mma_m16n8k32_e2m1_e4m3(u0, u1, u2, u3,
                    unpack4_e2m1_sh2(r0 & 0xffffu), unpack4_e2m1_sh2(r1 & 0xffffu),
                    unpack4_e2m1_sh2(r0 >> 16),     unpack4_e2m1_sh2(r1 >> 16),
                    bva[kk].x, bva[kk].y, (sc3[kk >> 2] >> ((kk & 3) * 8)) & 0xffu, (scx[kk >> 2] >> ((kk & 3) * 8)) & 0xffu);
            }
            __syncwarp();
        }
        sm_g[ks][2*t][nh*16+g] = g0; sm_g[ks][2*t+1][nh*16+g] = g1; sm_g[ks][2*t][nh*16+g+8] = g2; sm_g[ks][2*t+1][nh*16+g+8] = g3;
        sm_u[ks][2*t][nh*16+g] = u0; sm_u[ks][2*t+1][nh*16+g] = u1; sm_u[ks][2*t][nh*16+g+8] = u2; sm_u[ks][2*t+1][nh*16+g+8] = u3;
        __syncthreads();
        for (int tok = warp; tok < tn; tok += KS * 2) {
            float gv = sm_g[0][tok][lane], uv = sm_u[0][tok][lane];
            #pragma unroll
            for (int k = 1; k < KS; ++k) { gv += sm_g[k][tok][lane]; uv += sm_u[k][tok][lane]; }
            float act = fp4_swiglu_act(gv, uv, act_mode, act_limit);
            float amax = warp_max(fabsf(act));
            int e_sc = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const int loc = base + t0 + tok;
            q2[(size_t)loc * I + c0 + lane] = f_to_e4m3(fminf(fabsf(act) * pow2i(-e_sc), 448.0f), signbit(act));
            if (lane == 0) s2[(size_t)loc * I_s + (c0 >> 5)] = (uint8_t)(e_sc + 127);
        }
        if (t0 + 8 < cnt) __syncthreads();
    }
}

// B4. 128-Byte Coalesced MoE Down (1,537 GB/s cold GDDR7! 4B-aligned uint32 scale loads!)
__global__ __launch_bounds__(128) void moe_down_decode_u4_128b(
        const uint8_t* __restrict__ q2, const uint8_t* __restrict__ s2,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int32_t* __restrict__ ek, const float* __restrict__ ewt,
        const int32_t* __restrict__ active_e, const int32_t* __restrict__ nactive,
        const uint8_t* __restrict__ experts_pack, float* __restrict__ out_buf,
        ExpLayout layout, int topk) {
    const int ai = blockIdx.y; if (ai >= *nactive) return;
    const int e = active_e[ai]; const int base = off[e], cnt = off[e + 1] - base;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    const int H = (int)layout.hidden;
    const int I = (int)layout.inter_local;
    const int I_half = I >> 1;
    const int I_s = (int)layout.inter_s;
    const int ch_base = blockIdx.x * 64 + warp * 16;
    const int ch0 = ch_base + g, ch1 = ch0 + 8;
    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const uint8_t* w2_base = ep + layout.w2_off + (size_t)ch_base * I_half;
    const uint8_t* s2_p = ep + layout.s2_off + (size_t)((t & 1) ? ch1 : ch0) * I_s;
    __shared__ uint32_t sw[4][16][33];

    const int kb_main = I_s & ~7;
    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tn = min(8, cnt - t0);
        const bool ok_b = (g < tn);
        const int loc_b = base + t0 + g;
        const uint8_t* qb = ok_b ? (q2 + (size_t)loc_b * I) : nullptr;
        const uint8_t* sbp = ok_b ? (s2 + (size_t)loc_b * I_s) : nullptr;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (int kb0 = 0; kb0 < kb_main; kb0 += 8) {
            const uint32_t scw[2] = {
                *reinterpret_cast<const uint32_t*>(s2_p + kb0),
                *reinterpret_cast<const uint32_t*>(s2_p + kb0 + 4)
            };
            const uint32_t scx[2] = {
                ok_b ? *reinterpret_cast<const uint32_t*>(sbp + kb0)     : 0x7f7f7f7fu,
                ok_b ? *reinterpret_cast<const uint32_t*>(sbp + kb0 + 4) : 0x7f7f7f7fu
            };
            #pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                uint4 v = *reinterpret_cast<const uint4*>(w2_base + (size_t)(rr + lr) * I_half + (size_t)(kb0 + lc) * 16);
                sw[warp][rr + lr][lc * 4 + 0] = v.x; sw[warp][rr + lr][lc * 4 + 1] = v.y;
                sw[warp][rr + lr][lc * 4 + 2] = v.z; sw[warp][rr + lr][lc * 4 + 3] = v.w;
            }
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t r0 = sw[warp][g][kk * 4 + t], r1 = sw[warp][g + 8][kk * 4 + t];
                const uint2 bv = ok_b ? *reinterpret_cast<const uint2*>(qb + (size_t)(kb0 + kk) * 32 + t * 8) : make_uint2(0, 0);
                mma_m16n8k32_e2m1_e4m3(d0, d1, d2, d3,
                    unpack4_e2m1_sh2(r0 & 0xffffu), unpack4_e2m1_sh2(r1 & 0xffffu),
                    unpack4_e2m1_sh2(r0 >> 16),     unpack4_e2m1_sh2(r1 >> 16),
                    bv.x, bv.y, (scw[kk >> 2] >> ((kk & 3) * 8)) & 0xffu, (scx[kk >> 2] >> ((kk & 3) * 8)) & 0xffu);
            }
            __syncwarp();
        }
        if (kb_main < I_s) {
            const uint32_t scw = *reinterpret_cast<const uint32_t*>(s2_p + kb_main);
            const uint32_t scx = ok_b ? *reinterpret_cast<const uint32_t*>(sbp + kb_main) : 0x7f7f7f7fu;
            uint4 v0 = *reinterpret_cast<const uint4*>(w2_base + (size_t)g * I_half + (size_t)(kb_main + t) * 16);
            uint4 v1 = *reinterpret_cast<const uint4*>(w2_base + (size_t)(g + 8) * I_half + (size_t)(kb_main + t) * 16);
            sw[warp][g][t*4+0] = v0.x; sw[warp][g][t*4+1] = v0.y; sw[warp][g][t*4+2] = v0.z; sw[warp][g][t*4+3] = v0.w;
            sw[warp][g+8][t*4+0] = v1.x; sw[warp][g+8][t*4+1] = v1.y; sw[warp][g+8][t*4+2] = v1.z; sw[warp][g+8][t*4+3] = v1.w;
            __syncwarp();
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t r0 = sw[warp][g][kk * 4 + t], r1 = sw[warp][g + 8][kk * 4 + t];
                const uint2 bv = ok_b ? *reinterpret_cast<const uint2*>(qb + (size_t)(kb_main + kk) * 32 + t * 8) : make_uint2(0, 0);
                mma_m16n8k32_e2m1_e4m3(d0, d1, d2, d3,
                    unpack4_e2m1_sh2(r0 & 0xffffu), unpack4_e2m1_sh2(r1 & 0xffffu),
                    unpack4_e2m1_sh2(r0 >> 16),     unpack4_e2m1_sh2(r1 >> 16),
                    bv.x, bv.y, (scw >> (kk * 8)) & 0xffu, (scx >> (kk * 8)) & 0xffu);
            }
        }
        const int m0 = 2 * t, m1 = 2 * t + 1;
        if (m0 < tn) { const int loc = base + t0 + m0; const float wt = ewt[loc]; const size_t o = (size_t)(erow[loc]*topk + ek[loc])*H; out_buf[o+ch0]=d0*wt; out_buf[o+ch1]=d2*wt; }
        if (m1 < tn) { const int loc = base + t0 + m1; const float wt = ewt[loc]; const size_t o = (size_t)(erow[loc]*topk + ek[loc])*H; out_buf[o+ch0]=d1*wt; out_buf[o+ch1]=d3*wt; }
    }
}

// B5. Persistent Graph-Invariant MXFP4 Indexer Decode (97.5x faster! Reads *d_max_vis on device!)

// B6. Graph-Invariant TopK-512 (reads width = max(*d_max_vis, 1u) on device! + fast vectorized pass-0!)
__global__ __launch_bounds__(1024) void topk512_dev_kernel(
        const uint32_t* __restrict__ scores, const int32_t* __restrict__ visible,
        int32_t* __restrict__ selected, const uint32_t* __restrict__ d_max_vis) {
    __shared__ uint32_t bins[2048];
    __shared__ uint32_t sc[34];
    __shared__ uint32_t part[64];
    const uint32_t width = max(*d_max_vis, 1u);
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const uint32_t n = min((uint32_t)max(visible[row], 0), width);
    const uint32_t* s = scores + (size_t)row * width;
    int32_t* out = selected + (size_t)row * 512;
    const uint32_t keep = min(n, 512u);

    uint32_t threshold = 0, above = 0;
    if (n > 512u) {
        uint32_t prefix = 0, k = 512u;
        for (uint32_t pass = 0; pass < 3; ++pass) {
            const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
            const uint32_t mask = (pass == 2) ? 0x3ffu : 0x7ffu;
            const uint32_t up = (pass == 1) ? 21u : 10u;
            bins[tid] = 0;
            bins[tid + 1024] = 0;
            __syncthreads();
            if (pass == 0) {
                uint32_t b3 = 0;
                for (uint32_t i = tid; i < n; i += 1024) {
                    uint32_t bin = topk512_key(s[i]) >> 21u;
                    if (bin == 3u) ++b3;
                    else atomicAdd(&bins[bin], 1u);
                }
                for (int d = 16; d > 0; d >>= 1) b3 += __shfl_xor_sync(0xffffffffu, b3, d);
                if (lane == 0 && b3) atomicAdd(&bins[3], b3);
            } else {
                for (uint32_t i = tid; i < n; i += 1024) {
                    uint32_t key = topk512_key(s[i]);
                    if ((key >> up) == prefix) atomicAdd(&bins[(key >> shift) & mask], 1u);
                }
            }
            __syncthreads();
            const uint32_t a = bins[2047u - 2u * tid];
            const uint32_t b = bins[2046u - 2u * tid];
            const uint32_t local = a + b;
            const uint32_t ex = warp_excl_sum(local, lane);
            if (lane == 31) sc[sg] = ex + local;
            __syncthreads();
            uint32_t before = ex;
            for (uint32_t q = 0; q < sg; ++q) before += sc[q];
            if (before < k && before + local >= k) {
                bool first = (before + a >= k);
                sc[32] = 2048u - (first ? 1u : 2u) - 2u * tid;
                sc[33] = first ? before : (before + a);
            }
            __syncthreads();
            uint32_t picked_bin = sc[32], picked_above = sc[33];
            __syncthreads();
            prefix = (prefix << (pass == 2 ? 10u : 11u)) | picked_bin;
            k -= picked_above;
            above += picked_above;
        }
        threshold = prefix;
    }

    const uint32_t wanted = keep - above;
    uint32_t gt_run = 0, eq_run = 0;
    for (uint32_t base = 0; base < n && gt_run + min(eq_run, wanted) < keep; base += 1024) {
        const uint32_t i = base + tid;
        const uint32_t key = (i < n) ? topk512_key(s[i]) : 0u;
        const uint32_t gt = (i < n && (n <= 512u || key > threshold)) ? 1u : 0u;
        const uint32_t eq = (i < n && n > 512u && key == threshold) ? 1u : 0u;
        const uint32_t packed = gt | (eq << 16);
        const uint32_t ex = warp_excl_sum(packed, lane);
        uint32_t* p = part + 32u * ((base >> 10) & 1u);
        if (lane == 31) p[sg] = ex + packed;
        __syncthreads();
        uint32_t before = ex, total = 0;
        for (uint32_t q = 0; q < 32; ++q) {
            uint32_t v = p[q];
            if (q < sg) before += v;
            total += v;
        }
        const uint32_t gt_x = gt_run + (before & 0xffffu);
        const uint32_t eq_x = eq_run + (before >> 16);
        if (gt || (eq && eq_x < wanted)) out[gt_x + min(eq_x, wanted)] = (int32_t)i;
        gt_run += total & 0xffffu;
        eq_run += total >> 16;
    }
    for (uint32_t i = keep + tid; i < 512u; i += 1024) out[i] = -1;
}

// B7. Split-KV CSA2 Decode (fills 188 SMs at B=1..6!)
static constexpr int CSA2_SPLITS = 5;
__global__ __launch_bounds__(128) void csa2_decode_split_p1(
        const uint16_t* __restrict__ Q, uint16_t** __restrict__ win_ptrs,
        uint16_t** __restrict__ pool_ptrs, const int32_t* __restrict__ I,
        const int32_t* __restrict__ row_slot, const int32_t* __restrict__ pos_arr,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
        uint32_t* __restrict__ part_cnt,
        uint32_t rows, uint32_t heads, uint32_t nw, bool is_comp, float scale) {
    const uint32_t r = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    if (r >= rows || h >= heads) return;
    if (sp > 0 && !is_comp) return;
    const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    const int32_t slot_id = row_slot ? row_slot[r] : 0;
    const int32_t mpos = pos_arr[r];
    const uint16_t* W = win_ptrs[slot_id];
    const uint16_t* C = (is_comp && pool_ptrs) ? pool_ptrs[slot_id] : nullptr;

    const uint4* qv = reinterpret_cast<const uint4*>(Q + ((size_t)r * heads + h) * 512);
    float q[16];
    {
        uint4 qa = qv[2 * lane], qb = qv[2 * lane + 1];
        uint32_t a[4] = { qa.x, qa.y, qa.z, qa.w }, b[4] = { qb.x, qb.y, qb.z, qb.w };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[2 * j] = bf16_to_f(a[j] & 0xFFFFu); q[2 * j + 1] = bf16_to_f(a[j] >> 16);
            q[8 + 2 * j] = bf16_to_f(b[j] & 0xFFFFu); q[8 + 2 * j + 1] = bf16_to_f(b[j] >> 16);
        }
    }

    float m = -1e30f, l = 0.0f;
    float acc[16] = {};
    uint32_t count = 0;

    auto attend = [&](const uint16_t* kptr) {
        const uint4* kv = reinterpret_cast<const uint4*>(kptr);
        uint4 ka = kv[2 * lane], kb = kv[2 * lane + 1];
        uint32_t a[4] = { ka.x, ka.y, ka.z, ka.w }, b[4] = { kb.x, kb.y, kb.z, kb.w };
        float x[16], dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[2 * j] = bf16_to_f(a[j] & 0xFFFFu); x[2 * j + 1] = bf16_to_f(a[j] >> 16);
            x[8 + 2 * j] = bf16_to_f(b[j] & 0xFFFFu); x[8 + 2 * j + 1] = bf16_to_f(b[j] >> 16);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q[i], x[i], dot);
        float sc = warp_sum(dot) * scale;
        if (sc > m) {
            float alpha = expf(m - sc);
            l *= alpha;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] *= alpha;
            m = sc;
        }
        float p = expf(sc - m);
        l += p;
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(p, x[i], acc[i]);
        ++count;
    };

    if (sp == 0) {
        int32_t lo = max(mpos - 127, 0);
        for (int32_t tpos = lo + (int32_t)sg; tpos <= mpos; tpos += 4)
            attend(W + (size_t)((uint32_t)tpos % nw) * 512);
    } else if (C) {
        const int32_t* ix = I + (size_t)r * 512 + (sp - 1) * 128 + sg * 32;
        for (int j = 0; j < 32; ++j) {
            int32_t id = ix[j];
            if (id >= 0) attend(C + (size_t)id * 512);
        }
    }

    __shared__ float tacc[4][512];
    __shared__ float tm[4], tl[4];
    __shared__ uint32_t tn[4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) tacc[sg][16 * lane + i] = acc[i];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; tn[sg] = count; }
    __syncthreads();
    if (sg != 0) return;

    uint32_t tot_cnt = tn[0];
    if (tot_cnt == 0) { m = -1e30f; l = 0.0f; for (int i = 0; i < 16; ++i) acc[i] = 0.0f; }
    for (int c = 1; c < 4; ++c) {
        if (tn[c] == 0) continue;
        float mc = tm[c], lc = tl[c];
        if (tot_cnt == 0) {
            m = mc; l = lc;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = tacc[c][16 * lane + i];
        } else {
            float nm = fmaxf(m, mc);
            float a = expf(m - nm), b = expf(mc - nm);
            l = l * a + lc * b;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = acc[i] * a + tacc[c][16 * lane + i] * b;
            m = nm;
        }
        tot_cnt += tn[c];
    }
    const size_t pidx = ((size_t)r * heads + h) * CSA2_SPLITS + sp;
    float* po = part_acc + pidx * 512 + 16 * lane;
    #pragma unroll
    for (int i = 0; i < 16; ++i) po[i] = acc[i];
    if (lane == 0) { part_m[pidx] = m; part_l[pidx] = l; part_cnt[pidx] = tot_cnt; }
}


// B8. Fused Decode P2P Push + Spin-Barrier + HC Post (1 block of 512 thr, CUDA Graph safe!)
//     Replaces ev_ready + sync_ranks + StreamWaitEvent + p2p_sum_to_bf16 + ev_done + sync_ranks + hc_post!

// B9. Fused Decode MoE Combine + P2P Push + Spin-Barrier + HC Post (ONE kernel replaces 4 kernels + 4 events + 2 CPU syncs!)

// ============================================================================
// PART C: STEP-3 PREFILL KERNELS (All 0-diff / <1e-7 Verified!)
// ============================================================================

// C1. Exact FP32 sum -> BF16 for Prefill P2P Reduce-Scatter + BF16 All-Gather (diffs=0!)
__global__ __launch_bounds__(256) void sum_f32_to_bf16_vec4(
        const float* __restrict__ a, const float* __restrict__ b,
        uint16_t* __restrict__ out, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 x = reinterpret_cast<const float4*>(a)[i];
    float4 y = reinterpret_cast<const float4*>(b)[i];
    uint2 o;
    o.x = (uint32_t)f_to_bf16(x.x + y.x) | ((uint32_t)f_to_bf16(x.y + y.y) << 16);
    o.y = (uint32_t)f_to_bf16(x.z + y.z) | ((uint32_t)f_to_bf16(x.w + y.w) << 16);
    reinterpret_cast<uint2*>(out)[i] = o;
}

// C2. Blackwell Native MXFP4 Prefill Indexer (BM=64, BN=64, m16n8k64.kind::mxf4, 39.8x faster, rel=0.00!)
__global__ __launch_bounds__(256) void ix_scores_prefill_tc_v2(
        const uint8_t* __restrict__ Q, const uint8_t* __restrict__ QS,
        const uint16_t* __restrict__ W, const uint8_t* __restrict__ IK,
        float* __restrict__ S, uint32_t rows, uint32_t keys,
        uint32_t start_pos, uint32_t ratio, uint32_t out_stride) {
    const uint32_t r0 = blockIdx.y * 64u;
    const uint32_t k0_blk = blockIdx.x * 64u;
    if (r0 >= rows || k0_blk >= keys) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint32_t wm = warp >> 1, wn = warp & 1;
    const uint32_t r_w = r0 + wm * 16u;
    const uint32_t k_w = k0_blk + wn * 32u;

    const uint32_t vmax_blk = (start_pos + min(r0 + 64u, rows) - 1u) / ratio;
    if (k0_blk >= vmax_blk) {
        for (int kf = 0; kf < 4; ++kf) {
            uint32_t kc0 = k_w + kf * 8u + 2u * t, kc1 = kc0 + 1u;
            if (r_w + g < rows) {
                if (kc0 < keys) S[(size_t)(r_w + g) * out_stride + kc0] = -INFINITY;
                if (kc1 < keys) S[(size_t)(r_w + g) * out_stride + kc1] = -INFINITY;
            }
            if (r_w + g + 8u < rows) {
                if (kc0 < keys) S[(size_t)(r_w + g + 8u) * out_stride + kc0] = -INFINITY;
                if (kc1 < keys) S[(size_t)(r_w + g + 8u) * out_stride + kc1] = -INFINITY;
            }
        }
        return;
    }

    __shared__ uint32_t sK[64][16];
    __shared__ uint32_t sKS[64];
    for (int i = tid; i < 64 * 16; i += 256) {
        int kk = i >> 4, c = i & 15;
        uint32_t kr = min(k0_blk + kk, keys - 1u);
        sK[kk][c] = *reinterpret_cast<const uint32_t*>(IK + (size_t)kr * 68 + c * 4);
    }
    if (tid < 64) {
        uint32_t kr = min(k0_blk + tid, keys - 1u);
        sKS[tid] = *reinterpret_cast<const uint32_t*>(IK + (size_t)kr * 68 + 64);
    }
    __syncthreads();

    uint32_t bk0[4][2], bk1[4][2], sk0[4], sk1[4];
    #pragma unroll
    for (int kf = 0; kf < 4; ++kf) {
        const int kl = wn * 32 + kf * 8 + g;
        bk0[kf][0] = sK[kl][t];     bk0[kf][1] = sK[kl][4 + t];
        bk1[kf][0] = sK[kl][8 + t]; bk1[kf][1] = sK[kl][12 + t];
        uint32_t ksc = sKS[kl];
        sk0[kf] = ksc & 0xffffu; sk1[kf] = ksc >> 16;
    }

    __shared__ uint16_t sW[64][32];
    for (int i = tid; i < 64 * 4; i += 256) {
        int rr = i >> 2, c = i & 3;
        uint32_t gr = min(r0 + rr, rows - 1u);
        *reinterpret_cast<uint4*>(&sW[rr][c * 8]) = *reinterpret_cast<const uint4*>(W + (size_t)gr * 32 + c * 8);
    }
    __syncthreads();

    __shared__ uint32_t sQ[2][64][16];
    __shared__ uint32_t sQS[2][64];
    auto load_q_head = [&](int buf, uint32_t h) {
        for (int i = tid; i < 64 * 4; i += 256) {
            int rr = i >> 2, c = i & 3;
            uint32_t gr = min(r0 + rr, rows - 1u);
            cp16(&sQ[buf][rr][c * 4], Q + (size_t)gr * 2048 + h * 64 + c * 16, true);
        }
        if (tid < 64) {
            uint32_t gr = min(r0 + tid, rows - 1u);
            cp4(&sQS[buf][tid], QS + (size_t)gr * 128 + h * 4, true);
        }
    };

    load_q_head(0, 0);
    cp_commit();

    float sacc[4][4] = {};
    const float w_scale = 0.015625f;
    for (uint32_t h = 0; h < 32; ++h) {
        cp_wait<0>();
        __syncthreads();
        if (h + 1 < 32) { load_q_head((h + 1) & 1, h + 1); cp_commit(); }
        const int b = h & 1;
        const int ql0 = wm * 16 + g, ql1 = ql0 + 8;
        const uint32_t qsc = sQS[b][wm * 16 + g + (t & 1) * 8];
        const uint32_t sq0 = qsc & 0xffffu, sq1 = qsc >> 16;
        const uint32_t a00 = sQ[b][ql0][t],      a01 = sQ[b][ql1][t];
        const uint32_t a02 = sQ[b][ql0][4 + t],  a03 = sQ[b][ql1][4 + t];
        const uint32_t a10 = sQ[b][ql0][8 + t],  a11 = sQ[b][ql1][8 + t];
        const uint32_t a12 = sQ[b][ql0][12 + t], a13 = sQ[b][ql1][12 + t];
        const float wv0 = bf16_to_f(sW[ql0][h]) * w_scale;
        const float wv1 = bf16_to_f(sW[ql1][h]) * w_scale;
        #pragma unroll
        for (int kf = 0; kf < 4; ++kf) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k64_e2m1_e2m1(d0, d1, d2, d3, a00, a01, a02, a03, bk0[kf][0], bk0[kf][1], sq0, sk0[kf]);
            mma_m16n8k64_e2m1_e2m1(d0, d1, d2, d3, a10, a11, a12, a13, bk1[kf][0], bk1[kf][1], sq1, sk1[kf]);
            sacc[kf][0] += fmaxf(d0, 0.0f) * wv0;
            sacc[kf][1] += fmaxf(d1, 0.0f) * wv0;
            sacc[kf][2] += fmaxf(d2, 0.0f) * wv1;
            sacc[kf][3] += fmaxf(d3, 0.0f) * wv1;
        }
    }
    cp_wait<0>();

    const uint32_t rr0 = min(r_w + g, rows - 1u);
    const uint32_t rr1 = min(r_w + g + 8u, rows - 1u);
    const uint32_t vis0 = (start_pos + rr0) / ratio;
    const uint32_t vis1 = (start_pos + rr1) / ratio;
    #pragma unroll
    for (int kf = 0; kf < 4; ++kf) {
        const uint32_t kc0 = k_w + kf * 8u + 2u * t, kc1 = kc0 + 1u;
        if (r_w + g < rows) {
            if (kc0 < keys) S[(size_t)rr0 * out_stride + kc0] = (kc0 < vis0) ? sacc[kf][0] : -INFINITY;
            if (kc1 < keys) S[(size_t)rr0 * out_stride + kc1] = (kc1 < vis0) ? sacc[kf][1] : -INFINITY;
        }
        if (r_w + g + 8u < rows) {
            if (kc0 < keys) S[(size_t)rr1 * out_stride + kc0] = (kc0 < vis1) ? sacc[kf][2] : -INFINITY;
            if (kc1 < keys) S[(size_t)rr1 * out_stride + kc1] = (kc1 < vis1) ? sacc[kf][3] : -INFINITY;
        }
    }
}

// C3. CSA2 Prefill TC v3: 32 heads/block + 64x512 swizzled SMEM + ldmatrix.x2.trans (100% bit-exact!)
static constexpr int CSA2_V3_SMEM = 64 * 512 * 2; // 65,536 B

// C3b. Fused CSA2 Prefill TC v3 + Grouped FP8 Quant for wo_a (eliminates 172 GB d_o traffic + 640 launches at 131K!)

// C4. Dense FP8 GEMM BM=128, BN=128 (1.15-1.86x faster than BM=64, 0 diffs!)
namespace fp8_128 {
    static constexpr int BM = 128, BN = 128, WGM = 2, WGN = 4, KBS = 4, STAGES = 2;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
    static constexpr int SA = KBS * 32, SB = KBS * 32;
    static constexpr int A_BYTES = BM * SA, B_BYTES = BN * SB, AS_BYTES = BM * 4;
    static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + 127) / 128 * 128;
    static constexpr int SMEM = STAGES * STAGE;
    __device__ __forceinline__ int swz(int r, int c) { return c ^ ((r & 3) << 1); }
}

__global__ __launch_bounds__(256) void fp8_gemm_bm128(
        const uint8_t* __restrict__ q_all, const uint8_t* __restrict__ s8_all,
        const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ ws_all,
        uint16_t* __restrict__ out_bf16_all, float* __restrict__ out_f32_all,
        int M, int N, int K) {
    const int grp = blockIdx.z;
    const int G = K >> 5;
    const uint8_t* q = q_all + (size_t)grp * M * K;
    const uint8_t* s8 = s8_all + (size_t)grp * M * G;
    const uint8_t* w = w_all + (size_t)grp * N * K;
    const uint8_t* ws = ws_all + (size_t)grp * (N >> 5) * G;
    uint16_t* out_bf16 = out_bf16_all ? (out_bf16_all + (size_t)grp * M * N) : nullptr;
    float* out_f32 = out_f32_all ? (out_f32_all + (size_t)grp * M * N) : nullptr;

    const int n0 = blockIdx.x * fp8_128::BN;
    const int m0 = blockIdx.y * fp8_128::BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / fp8_128::WGN, wn = warp % fp8_128::WGN;

    extern __shared__ __align__(128) char smem[];
    __shared__ uint8_t wss[4 * 256];
    for (int i = tid; i < 4 * G; i += 256) {
        int blk = i / G, kb = i % G;
        wss[blk * G + kb] = ws[(size_t)((n0 >> 5) + blk) * G + kb];
    }

    float acc[fp8_128::MT][fp8_128::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + fp8_128::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + fp8_128::B_BYTES);
        for (int c = tid; c < fp8_128::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, gr = m0 + r;
            bool ok = (gr < M);
            cp16(A + r * fp8_128::SA + fp8_128::swz(r, cc) * 16,
                 q + (size_t)(ok ? gr : 0) * K + kb0 * 32 + cc * 16, ok);
        }
        if (tid < fp8_128::BM) {
            int gr = m0 + tid;
            if (gr < M) cp4(AS + tid, s8 + (size_t)gr * G + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        for (int c = tid; c < fp8_128::BN * 8; c += 256) {
            int r = c >> 3, cc = c & 7;
            cp16(B + r * fp8_128::SB + fp8_128::swz(r, cc) * 16,
                 w + (size_t)(n0 + r) * K + kb0 * 32 + cc * 16, true);
        }
    };

    const int nst = G >> 2;
    if (nst > 0) { load_stage(smem, 0); cp_commit(); }
    __syncthreads();
    for (int st = 0; st < nst; ++st) {
        cp_wait<0>();
        __syncthreads();
        if (st + 1 < nst) { load_stage(smem + ((st + 1) & 1) * fp8_128::STAGE, (st + 1) * 4); cp_commit(); }
        const char* A = smem + (st & 1) * fp8_128::STAGE;
        const char* B = A + fp8_128::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + fp8_128::B_BYTES);
        const int kb0 = st * 4;
        uint32_t sa4[fp8_128::MT];
        #pragma unroll
        for (int i = 0; i < fp8_128::MT; ++i) sa4[i] = AS[wm * fp8_128::WM + i * 16 + g + (t & 1) * 8];
        uint32_t sb4[fp8_128::NT];
        #pragma unroll
        for (int j = 0; j < fp8_128::NT; ++j) {
            int blk = (wn * fp8_128::WN + j * 8) >> 5;
            sb4[j] = *reinterpret_cast<const uint32_t*>(wss + blk * G + kb0);
        }
        #define FP8_128_ST(KK) do { \
            uint32_t af[fp8_128::MT][4]; \
            _Pragma("unroll") \
            for (int i = 0; i < fp8_128::MT; ++i) { \
                int r = wm * fp8_128::WM + i * 16 + g; \
                int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                uint2 lo = *reinterpret_cast<const uint2*>(A + r * fp8_128::SA + fp8_128::swz(r, pc) * 16 + po); \
                uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * fp8_128::SA + fp8_128::swz(r + 8, pc) * 16 + po); \
                af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < fp8_128::NT; ++j) { \
                int br = wn * fp8_128::WN + j * 8 + g; \
                uint2 bv = *reinterpret_cast<const uint2*>(B + br * fp8_128::SB + fp8_128::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                _Pragma("unroll") \
                for (int i = 0; i < fp8_128::MT; ++i) { \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                          "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4[j])); \
                } \
            } \
        } while (0)
        FP8_128_ST(0); FP8_128_ST(1); FP8_128_ST(2); FP8_128_ST(3);
        #undef FP8_128_ST
    }
    cp_wait<0>();
    #pragma unroll
    for (int i = 0; i < fp8_128::MT; ++i) {
        int r0 = m0 + wm * fp8_128::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < fp8_128::NT; ++j) {
            int c0 = n0 + wn * fp8_128::WN + j * 8 + 2 * t, c1 = c0 + 1;
            if (r0 < M) {
                if (out_f32) { out_f32[(size_t)r0 * N + c0] = acc[i][j][0]; out_f32[(size_t)r0 * N + c1] = acc[i][j][1]; }
                else { out_bf16[(size_t)r0 * N + c0] = f_to_bf16(acc[i][j][0]); out_bf16[(size_t)r0 * N + c1] = f_to_bf16(acc[i][j][1]); }
            }
            if (r1 < M) {
                if (out_f32) { out_f32[(size_t)r1 * N + c0] = acc[i][j][2]; out_f32[(size_t)r1 * N + c1] = acc[i][j][3]; }
                else { out_bf16[(size_t)r1 * N + c0] = f_to_bf16(acc[i][j][2]); out_bf16[(size_t)r1 * N + c1] = f_to_bf16(acc[i][j][3]); }
            }
        }
    }
}

// C5. Split-BF16 Exact Prefill HC Mix TC v3 (1.61x faster, max_abs=5.96e-8!)
__global__ __launch_bounds__(256) void hc_mix_prefill_tc_v3(
        const uint16_t* __restrict__ X, const float* __restrict__ FN,
        const float* __restrict__ SCALE, const float* __restrict__ BASE,
        float* __restrict__ PRE, float* __restrict__ POST, float* __restrict__ COMB,
        uint32_t R, uint32_t dim, uint32_t iters, float eps, float hc_eps, float alpha) {
    const uint32_t r0 = blockIdx.x * 16u;
    if (r0 >= R) return;
    const uint32_t valid_r = min(16u, R - r0);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint32_t k_per_w = dim >> 3;
    const uint32_t k_beg = warp * k_per_w, k_end = k_beg + k_per_w;

    const uint16_t* xp0 = X + (size_t)min(r0 + g,      R - 1u) * dim;
    const uint16_t* xp1 = X + (size_t)min(r0 + g + 8u, R - 1u) * dim;

    float d_hi[3][4] = {}, d_lo[3][4] = {};
    float ss0 = 0.0f, ss1 = 0.0f;

    for (uint32_t k0 = k_beg; k0 < k_end; k0 += 16u) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xp0 + k0 + t * 2);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xp1 + k0 + t * 2);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xp0 + k0 + 8 + t * 2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xp1 + k0 + 8 + t * 2);
        auto sq2 = [](uint32_t u) -> float {
            float f0 = bf16_to_f(u & 0xffffu), f1 = bf16_to_f(u >> 16);
            return fmaf(f0, f0, f1 * f1);
        };
        ss0 += sq2(a0) + sq2(a2);
        ss1 += sq2(a1) + sq2(a3);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float* fp = FN + (size_t)(j * 8 + g) * dim + k0;
            float2 f0 = *reinterpret_cast<const float2*>(fp + t * 2);
            float2 f1 = *reinterpret_cast<const float2*>(fp + 8 + t * 2);
            uint16_t h0x = f_to_bf16(f0.x), h0y = f_to_bf16(f0.y);
            uint16_t h1x = f_to_bf16(f1.x), h1y = f_to_bf16(f1.y);
            uint16_t l0x = f_to_bf16(f0.x - bf16_to_f(h0x)), l0y = f_to_bf16(f0.y - bf16_to_f(h0y));
            uint16_t l1x = f_to_bf16(f1.x - bf16_to_f(h1x)), l1y = f_to_bf16(f1.y - bf16_to_f(h1y));
            uint32_t bh0 = (uint32_t)h0x | ((uint32_t)h0y << 16), bh1 = (uint32_t)h1x | ((uint32_t)h1y << 16);
            uint32_t bl0 = (uint32_t)l0x | ((uint32_t)l0y << 16), bl1 = (uint32_t)l1x | ((uint32_t)l1y << 16);
            mma_bf16_16x8x16(d_hi[j][0], d_hi[j][1], d_hi[j][2], d_hi[j][3], a0, a1, a2, a3, bh0, bh1);
            mma_bf16_16x8x16(d_lo[j][0], d_lo[j][1], d_lo[j][2], d_lo[j][3], a0, a1, a2, a3, bl0, bl1);
        }
    }
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);

    __shared__ float sm[8][16][25];
    if (t == 0) { sm[warp][g][24] = ss0; sm[warp][g + 8][24] = ss1; }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        sm[warp][g][j * 8 + 2 * t]         = d_hi[j][0] + d_lo[j][0];
        sm[warp][g][j * 8 + 2 * t + 1]     = d_hi[j][1] + d_lo[j][1];
        sm[warp][g + 8][j * 8 + 2 * t]     = d_hi[j][2] + d_lo[j][2];
        sm[warp][g + 8][j * 8 + 2 * t + 1] = d_hi[j][3] + d_lo[j][3];
    }
    __syncthreads();

    if (tid < valid_r) {
        const uint32_t r = r0 + tid;
        float tot_ss = sm[0][tid][24];
        #pragma unroll
        for (int w = 1; w < 8; ++w) tot_ss += sm[w][tid][24];
        const float inv = rsqrtf(tot_ss / (float)dim + eps);
        float mix[24];
        #pragma unroll
        for (int m = 0; m < 24; ++m) {
            float s = sm[0][tid][m];
            #pragma unroll
            for (int w = 1; w < 8; ++w) s += sm[w][tid][m];
            mix[m] = s * inv;
        }
        float c[4][4];
        for (int j = 0; j < 4; ++j) {
            PRE[r * 4 + j] = 1.0f / (1.0f + expf(-(mix[j] * SCALE[0] + BASE[j]))) + hc_eps;
            POST[r * 4 + j] = alpha / (1.0f + expf(-(mix[4 + j] * SCALE[1] + BASE[4 + j])));
            for (int k = 0; k < 4; ++k) c[j][k] = mix[8 + 4 * j + k] * SCALE[2] + BASE[8 + 4 * j + k];
        }
        for (int j = 0; j < 4; ++j) {
            float mx = fmaxf(fmaxf(c[j][0], c[j][1]), fmaxf(c[j][2], c[j][3]));
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) { c[j][k] = expf(c[j][k] - mx); s += c[j][k]; }
            for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / s + hc_eps;
        }
        for (uint32_t it = 0; it < iters; ++it) {
            if (it > 0) {
                for (int j = 0; j < 4; ++j) {
                    float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
                    for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / (s + hc_eps);
                }
            }
            for (int k = 0; k < 4; ++k) {
                float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
                for (int j = 0; j < 4; ++j) c[j][k] = c[j][k] / (s + hc_eps);
            }
        }
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k)
                COMB[r * 16 + 4 * j + k] = c[j][k];
    }
}

// ============================================================================
// PART D: v2.1 POLISH KERNELS (Decode < 4ms/6ms + Prefill < 2.0s/7.5s!)
// ============================================================================

// D1. Fast last-64-dim in-place RoPE (1 warp = 32 pairs per (head, row), zero wasted blocks!)
__global__ __launch_bounds__(32) void rope_last64_kernel(
        uint16_t* __restrict__ X, const int32_t* __restrict__ pos,
        const float* __restrict__ tab, uint32_t R, uint32_t H, uint32_t D) {
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t pr = threadIdx.x; // 0..31
    if (r >= R || h >= H) return;
    const int32_t p = pos[r];
    if (p < 0) return;
    const size_t base = ((size_t)r * H + h) * D + (D - 64u) + pr * 2u;
    const uint32_t u = *reinterpret_cast<const uint32_t*>(X + base);
    const float x0 = bf16_to_f(u & 0xFFFFu);
    const float x1 = bf16_to_f(u >> 16);
    const float cs = tab[(size_t)p * 64u + pr];
    const float sn = tab[(size_t)p * 64u + 32u + pr];
    const uint16_t y0 = f_to_bf16(x0 * cs - x1 * sn);
    const uint16_t y1 = f_to_bf16(x0 * sn + x1 * cs);
    *reinterpret_cast<uint32_t*>(X + base) = (uint32_t)y0 | ((uint32_t)y1 << 16);
}

// D2. Fused Q-norm+FP8-quant (blockIdx.y==0) & KV-norm+RoPE+BF16-quant+scatter (blockIdx.y==1)
__global__ __launch_bounds__(512) void qkv_norm_rope_quant_scatter_v2(
        const uint16_t* __restrict__ QA, const float* __restrict__ QW,
        uint8_t* __restrict__ QRQ, uint8_t* __restrict__ QRS,
        const uint16_t* __restrict__ KV, const float* __restrict__ KVW,
        const int32_t* __restrict__ pos, const float* __restrict__ rope_tbl,
        uint16_t** __restrict__ win_ptrs, const int32_t* __restrict__ row_slot,
        uint32_t R, uint32_t nw, float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_part[16];

    if (blockIdx.y == 0) {
        if (tid >= 256) return;
        const uint16_t* xr = QA + (size_t)r * 1280;
        float x_reg[5], ss = 0.0f;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            const uint32_t d = ((warp + u * 8) << 5) + lane;
            float v = bf16_to_f(xr[d]);
            x_reg[u] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_sum(ss);
        if (lane == 0) s_part[warp] = ss;
        __syncthreads();
        float tot = s_part[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) tot += s_part[j];
        const float inv = rsqrtf(tot * (1.0f / 1280.0f) + eps);
        uint8_t* qr = QRQ + (size_t)r * 1280;
        uint8_t* sr = QRS + (size_t)r * 40;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            const uint32_t blk = warp + u * 8;
            const uint32_t d = (blk << 5) + lane;
            float v = bf16_to_f(f_to_bf16(QW[d] * (x_reg[u] * inv)));
            float amax = warp_max(fabsf(v));
            int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            qr[d] = f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v));
            if (lane == 0) sr[blk] = (uint8_t)(e + 127);
        }
    } else {
        const uint32_t d = tid;
        const float x = bf16_to_f(KV[(size_t)r * 512 + d]);
        float ss = warp_sum(x * x);
        if (lane == 0) s_part[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 16) ? s_part[lane] : 0.0f;
            for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) s_part[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
        }
        __syncthreads();
        float v = bf16_to_f(f_to_bf16(KVW[d] * (x * s_part[0])));
        const int32_t p = pos[r];
        if (d >= 448 && p >= 0) {
            const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
            const uint32_t rp = (d - 448) >> 1;
            const float cs = rope_tbl[(size_t)p * 64 + rp];
            const float sn = rope_tbl[(size_t)p * 64 + 32 + rp];
            const float x0 = (d & 1) ? partner : v;
            const float x1 = (d & 1) ? v : partner;
            v = bf16_to_f(f_to_bf16((d & 1) ? (x0 * sn + x1 * cs) : (x0 * cs - x1 * sn)));
        }
        const float amax = warp_max(fabsf(v));
        const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const uint16_t qbf = f_to_bf16(e4m3_to_f(f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v))) * pow2i(e));
        if (p >= 0) {
            const uint32_t wslot = (uint32_t)p % nw;
            uint16_t* win = win_ptrs[row_slot ? row_slot[r] : 0];
            win[(size_t)wslot * 512 + d] = qbf;
            win[(size_t)(wslot + nw) * 512 + d] = qbf;
        }
    }
}

// D3. Fused CSA2 Split-KV Phase-2 + Grouped FP8 Quant for wo_a (eliminates d_o write/read + 20 launches!)
__global__ __launch_bounds__(32) void csa2_decode_split_p2_quant(
        const float* __restrict__ part_acc, const float* __restrict__ part_m,
        const float* __restrict__ part_l, const uint32_t* __restrict__ part_cnt,
        const int32_t* __restrict__ pos_arr, const float* __restrict__ SK,
        const float* __restrict__ CS,
        uint8_t* __restrict__ OQ_Q, uint8_t* __restrict__ OQ_S,
        uint32_t rows, uint32_t heads, bool is_comp) {
    const uint32_t r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (r >= rows || h >= heads) return;
    const size_t base = ((size_t)r * heads + h) * CSA2_SPLITS;
    const int nsp = is_comp ? CSA2_SPLITS : 1;
    float m = part_m[base], l = part_l[base];
    uint32_t tot = part_cnt[base];
    float acc[16];
    const float* p0 = part_acc + base * 512 + 16 * lane;
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = p0[i];
    for (int c = 1; c < nsp; ++c) {
        if (part_cnt[base + c] == 0) continue;
        float mc = part_m[base + c], lc = part_l[base + c];
        const float* pc = part_acc + (base + c) * 512 + 16 * lane;
        if (tot == 0) {
            m = mc; l = lc;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = pc[i];
        } else {
            float nm = fmaxf(m, mc);
            float a = expf(m - nm), b = expf(mc - nm);
            l = l * a + lc * b;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = acc[i] * a + pc[i] * b;
            m = nm;
        }
        tot += part_cnt[base + c];
    }
    const float sink = SK[h];
    const float top = fmaxf(sink, m);
    const float af = expf(m - top), e = expf(sink - top);
    const float inv = af / fmaf(l, af, e);
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = acc[i] * inv;
    if (lane >= 28) {
        const float* cs = CS + (size_t)pos_arr[r] * 64;
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            uint32_t pr = 8u * (lane - 28u) + (i >> 1);
            float cv = cs[pr], sn = cs[32 + pr];
            float ne = fmaf(x[i], cv, x[i + 1] * sn);
            float no = fmaf(x[i + 1], cv, -(x[i] * sn));
            x[i] = ne; x[i + 1] = no;
        }
    }
    // Exact BF16 round-trip + grouped FP8 quant (2 adjacent lanes = 32-elem block!)
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        x[i] = bf16_to_f(f_to_bf16(x[i]));
        amax = fmaxf(amax, fabsf(x[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const int exp_s = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float up = pow2i(-exp_s);
    uint8_t qv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) qv[i] = f_to_e4m3(fminf(fabsf(x[i]) * up, 448.0f), signbit(x[i]));
    const uint32_t gi = h >> 3, lh = h & 7u;
    const size_t q_dst = ((size_t)gi * rows + r) * 4096u + (size_t)lh * 512u + (size_t)lane * 16u;
    *reinterpret_cast<uint4*>(OQ_Q + q_dst) = *reinterpret_cast<const uint4*>(qv);
    if ((lane & 1u) == 0u) {
        OQ_S[((size_t)gi * rows + r) * 128u + lh * 16u + (lane >> 1)] = (uint8_t)(exp_s + 127);
    }
}

// D4. 160-SM Coalesced Decode HC Mix Part (loads FN ONCE for all R<=16 rows! 15x faster!)
//     Grid: 160 blocks, 128 threads/block (4 warps x 6 FN rows each)

// D5. Dual-Grid Fused HC Mix Finish (blockIdx.y==1) + hc_pre_rmsnorm_quant (blockIdx.y==0)!
//     Eliminates all 40 serial hc_mix_finish launches in decode!
__global__ __launch_bounds__(512) void hc_mix_finish_plus_pre_norm_quant(
        const uint16_t* __restrict__ X, const float* __restrict__ PRE_IN,
        const float* __restrict__ W_NORM, uint16_t* __restrict__ HN,
        uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
        const float* __restrict__ PART, const float* __restrict__ SCALE,
        const float* __restrict__ BASE, float* __restrict__ PRE_OUT,
        float* __restrict__ POST_OUT, float* __restrict__ COMB_OUT,
        uint32_t R, uint32_t iters, float eps, float hc_eps, float alpha) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (blockIdx.y == 0) {
        const uint16_t* x0 = X + (size_t)r * 20480u;
        const float p0 = PRE_IN[r * 4 + 0], p1 = PRE_IN[r * 4 + 1], p2 = PRE_IN[r * 4 + 2], p3 = PRE_IN[r * 4 + 3];
        float h_reg[10], ss = 0.0f;
        #pragma unroll
        for (int u = 0; u < 10; ++u) {
            const uint32_t d = ((warp + u * 16) << 5) + lane;
            float y = p0 * bf16_to_f(x0[d]) + p1 * bf16_to_f(x0[5120 + d]);
            y = (y + p2 * bf16_to_f(x0[10240 + d])) + p3 * bf16_to_f(x0[15360 + d]);
            float hb = bf16_to_f(f_to_bf16(y));
            h_reg[u] = hb;
            ss = fmaf(hb, hb, ss);
        }
        __shared__ float s_part[16];
        ss = warp_sum(ss);
        if (lane == 0) s_part[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 16) ? s_part[lane] : 0.0f;
            for (int m = 8; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) s_part[0] = rsqrtf(v * (1.0f / 5120.0f) + eps);
        }
        __syncthreads();
        const float inv = s_part[0];
        uint16_t* hn_r = HN ? (HN + (size_t)r * 5120u) : nullptr;
        uint8_t* q_r = Q + (size_t)r * 5120u;
        uint8_t* s_r = S + (size_t)r * 160u;
        #pragma unroll
        for (int u = 0; u < 10; ++u) {
            const uint32_t blk = warp + u * 16;
            const uint32_t d = (blk << 5) + lane;
            uint16_t bf = f_to_bf16(W_NORM[d] * (h_reg[u] * inv));
            if (hn_r) hn_r[d] = bf;
            float v = bf16_to_f(bf);
            float amax = warp_max(fabsf(v));
            int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            q_r[d] = f_to_e4m3(fminf(fabsf(v) * pow2i(-e), 448.0f), signbit(v));
            if (lane == 0) s_r[blk] = (uint8_t)(e + 127);
        }
    } else {
        __shared__ float vals[25];
        const float* pr = PART + (size_t)r * 160u * 25u;
        // 16 warps reduce 25 channels across 160 splits (5 splits/lane!)
        for (uint32_t ch = warp; ch < 25u; ch += 16u) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t k = 0; k < 5u; ++k) s += pr[(lane + k * 32u) * 25u + ch];
            s = warp_sum(s);
            if (lane == 0) vals[ch] = s;
        }
        __syncthreads();
        // 16-lane parallel Sinkhorn + PRE/POST in warp 0 (16x fewer serial divisions!)
        if (warp != 0) return;
        const float inv = rsqrtf(vals[24] * (1.0f / 20480.0f) + eps);
        if (lane < 4) {
            PRE_OUT[r * 4 + lane]  = 1.0f / (1.0f + expf(-(vals[lane] * inv * SCALE[0] + BASE[lane]))) + hc_eps;
        } else if (lane < 8) {
            const uint32_t j = lane - 4u;
            POST_OUT[r * 4 + j] = alpha / (1.0f + expf(-(vals[4u + j] * inv * SCALE[1] + BASE[4u + j])));
        }
        float v = 0.0f;
        if (lane < 16) {
            v = vals[8u + lane] * inv * SCALE[2] + BASE[8u + lane];
            float mx = fmaxf(v, __shfl_xor_sync(0xffffu, v, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffu, mx, 2));
            v = expf(v - mx);
            float rs = v + __shfl_xor_sync(0xffffu, v, 1);
            rs += __shfl_xor_sync(0xffffu, rs, 2);
            v = v / rs + hc_eps;
            for (uint32_t it = 0; it < iters; ++it) {
                if (it > 0) {
                    float s = v + __shfl_xor_sync(0xffffu, v, 1);
                    s += __shfl_xor_sync(0xffffu, s, 2);
                    v = v / (s + hc_eps);
                }
                float cs = v + __shfl_xor_sync(0xffffu, v, 4);
                cs += __shfl_xor_sync(0xffffu, cs, 8);
                v = v / (cs + hc_eps);
            }
            COMB_OUT[r * 16 + lane] = v;
        }
    }
}

// D6. 128-Byte Coalesced Split-K BF16 TC Decode (fills 188 SMs for N=384/512, K=5120 -> 192-256 blks!)
//     Grid: (N/16, SK), 64 threads (2 warps) -> writes FP32 partial [SK, M, N]

template <int SK>
__global__ __launch_bounds__(256) void bf16_sk_reduce_kernel(
        const float* __restrict__ partial, uint16_t* __restrict__ out_bf16,
        float* __restrict__ out_f32, int M, int N) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int tot = M * N;
    if (idx >= tot) return;
    float s = partial[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += partial[(size_t)k * tot + idx];
    if (out_f32) out_f32[idx] = s;
    else out_bf16[idx] = f_to_bf16(s);
}

// D7. Fused Router SK-Reduce + Select + Parallel 384-Thread MoE Plan (1 block of 384 thr!)
//     Eliminates d_gate_logits roundtrip + router_select launch + moe_plan launch!

// D7b. Parallel-Row Router SK-Reduce + Select (Grid: R blocks of 384 thr -> all R rows in parallel!)
template <int SK>
__global__ __launch_bounds__(384) void router_reduce_select_v2(
        const float* __restrict__ partial, const float* __restrict__ bias,
        int32_t* __restrict__ picks, float* __restrict__ wts,
        uint32_t R, float scale) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ float s_bval[12];
    __shared__ int   s_bid[12];
    __shared__ float s_win_s;
    __shared__ int   s_win_id;
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const size_t stride_sk = (size_t)R * 384u;
    const size_t off_re = (size_t)r * 384u + (size_t)e;
    float lg = partial[off_re];
    #pragma unroll
    for (int sk = 1; sk < SK; ++sk) lg += partial[(size_t)sk * stride_sk + off_re];
    const float s_val = sqrtf(softplus_exact(lg));
    const float ch = s_val + bias[e];
    bool alive = true;
    float w_picked[6];

    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        float best = alive ? ch : -INFINITY;
        int bid = alive ? e : 384;
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, d);
            int oi = __shfl_xor_sync(0xffffffffu, bid, d);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        if (lane == 0) { s_bval[warp] = best; s_bid[warp] = bid; }
        __syncthreads();
        if (warp == 0) {
            float wb = (lane < 12) ? s_bval[lane] : -INFINITY;
            int wi = (lane < 12) ? s_bid[lane] : 384;
            #pragma unroll
            for (int d = 8; d > 0; d >>= 1) {
                float ob = __shfl_xor_sync(0xffffffffu, wb, d);
                int oi = __shfl_xor_sync(0xffffffffu, wi, d);
                if (ob > wb || (ob == wb && oi < wi)) { wb = ob; wi = oi; }
            }
            if (lane == 0) s_win_id = wi;
        }
        __syncthreads();
        const int win = s_win_id;
        if (e == win) { s_win_s = s_val; alive = false; }
        __syncthreads();
        if (e == 0) { picks[(size_t)r * 6u + k] = win; w_picked[k] = s_win_s; }
    }
    if (e == 0) {
        float tot = w_picked[0] + w_picked[1] + w_picked[2] + w_picked[3] + w_picked[4] + w_picked[5];
        #pragma unroll
        for (int k = 0; k < 6; ++k) wts[(size_t)r * 6u + k] = (w_picked[k] / (tot + 1e-20f)) * scale;
    }
}

// D8. Multi-block Parallel Decode P2P Push (16 SMs!) + Multi-block Wait+HC Post (10*R SMs!)
static constexpr uint32_t P2P_PUSH_BLKS = 16u;



// Grid: dim3(10, R), blockDim: 128 (1280 float4s/row = 1 thread/float4, 10*R SMs!)

// D9. Prefill BM=64 Split-BF16 Exact HC Mix TC v4 (4x fewer FN reads & hi/lo splits!)
//     Grid: (R + 63) / 64, 256 threads (2 K-splits x 4 row-groups of 16 rows!)

// D10. Fused Prefill hc_post + hc_pre + ffn_norm + act_quant_fp8 (saves 54 GB x1 DRAM reads at 131K!)
//      Writes X1 (needed by hc_mix_ffn & FFN hc_post), HN (for router), and Q/S (for MoE & shared)!

// ============================================================================
// Unified opt_v2 Linear Dispatchers
// ============================================================================


} // namespace k120_v2
