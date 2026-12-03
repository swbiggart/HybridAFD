// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// opt_v3_exact High-Performance Blackwell sm_120a Kernels (Strictly Exact Only)
// Clean-room implementation built purely from TensorFold sm_120a primitives:
//   - Pillar 1: Batch-invariant B=1..32 single-weight-read decode TC kernels
//   - Pillar 4: Exact 3-stage cp.async prefill kernels (MoE BM=128, BF16 GEMM v3,
//               FP8 BM=128 v3 + Fused Shared GU+SwiGLU+Quant, CSA2 v4 cp.async+ldmatrix,
//               Pre-split BF16 HC Mix v5, Vectorized Norm/Quant, 2-Pass SMEM TopK-512)
// ============================================================================
#include <type_traits>
#include "kernels_sm120_common.cuh"
#include "tuning_table.cuh"

namespace k120_v3 {
using namespace k120;
using namespace k120_v2;

// ============================================================================
// Additional Blackwell sm_120a PTX Primitives
// ============================================================================
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = sptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(
        uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = sptr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// Fast 4-instruction E2M1 nibble unpack via __byte_perm (100% bit-identical to unpack4_e2m1_sh2!)
__device__ __forceinline__ uint32_t unpack4_e2m1_sh2_fast(uint32_t p16) {
    uint32_t x = __byte_perm(p16, 0u, 0x1100u);
    return ((x & 0x000f000fu) << 2) | ((x & 0xf000f000u) >> 2);
}

// ============================================================================
// PART 1: PILLAR 1 — Batch-Invariant B=1..32 Decode Kernels (Single Weight Read!)
// Strictly bit-identical to B=1 across all M in [1..32]!
// ============================================================================

template <int NW, int MT>
__global__ __launch_bounds__(NW * 32) void fp8_decode_tc_u4_128b_v3(
        const uint8_t* __restrict__ q_all, const uint8_t* __restrict__ s8_all,
        const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ ws_all,
        uint16_t* __restrict__ out_bf16_all, float* __restrict__ out_f32_all,
        int M, int N, int K) {
    const int grp = blockIdx.z;
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;
    const int G = K >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;

    const uint8_t* q  = q_all  + (size_t)grp * M * K;
    const uint8_t* s8 = s8_all + (size_t)grp * M * G;
    const uint8_t* w_base = w_all + ((size_t)grp * N + n0) * K;
    const uint8_t* ws = ws_all + ((size_t)grp * (N >> 5) + (n0 >> 5)) * G;

    __shared__ uint32_t sw[NW][16][33];
    __shared__ float sm[NW][16][8];

    const int n128 = G >> 2;
    const int c_beg = (warp * n128) / NW;
    const int c_end = ((warp + 1) * n128) / NW;

    const uint8_t* qb[MT];
    const uint8_t* sbp[MT];
    bool ok_b[MT];
    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        int row = tm * 8 + g;
        ok_b[tm] = (row < M);
        qb[tm]  = ok_b[tm] ? (q  + (size_t)row * K) : nullptr;
        sbp[tm] = ok_b[tm] ? (s8 + (size_t)row * G) : nullptr;
        d0[tm] = 0.0f; d1[tm] = 0.0f; d2[tm] = 0.0f; d3[tm] = 0.0f;
    }

    for (int ch = c_beg; ch < c_end; ++ch) {
        const int kb0 = ch * 4;
        const uint32_t scw = *reinterpret_cast<const uint32_t*>(ws + kb0);
        uint32_t scx[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            scx[tm] = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(sbp[tm] + kb0) : 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            uint4 v = *reinterpret_cast<const uint4*>(w_base + (size_t)(rr + lr) * K + (size_t)kb0 * 32 + lc * 16);
            sw[warp][rr + lr][lc * 4 + 0] = v.x;
            sw[warp][rr + lr][lc * 4 + 1] = v.y;
            sw[warp][rr + lr][lc * 4 + 2] = v.z;
            sw[warp][rr + lr][lc * 4 + 3] = v.w;
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a0 = sw[warp][g][kk * 8 + t * 2];
            const uint32_t a2 = sw[warp][g][kk * 8 + t * 2 + 1];
            const uint32_t a1 = sw[warp][g + 8][kk * 8 + t * 2];
            const uint32_t a3 = sw[warp][g + 8][kk * 8 + t * 2 + 1];
            const uint32_t sw_k = (scw >> (kk * 8)) & 0xffu;
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                const uint2 bv = ok_b[tm] ? *reinterpret_cast<const uint2*>(qb[tm] + (size_t)(kb0 + kk) * 32 + t * 8) : make_uint2(0u, 0u);
                mma_m16n8k32_e4m3_e4m3(d0[tm], d1[tm], d2[tm], d3[tm], a0, a1, a2, a3, bv.x, bv.y,
                                       sw_k, (scx[tm] >> (kk * 8)) & 0xffu);
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        const int m0 = tm * 8;
        if (m0 >= M) break;
        const int tn = min(8, M - m0);
        sm[warp][g][2 * t]         = d0[tm];
        sm[warp][g][2 * t + 1]     = d1[tm];
        sm[warp][g + 8][2 * t]     = d2[tm];
        sm[warp][g + 8][2 * t + 1] = d3[tm];
        __syncthreads();
        for (int idx = tid; idx < 16 * tn; idx += NW * 32) {
            int r = idx / tn, m = idx % tn;
            float tot = sm[0][r][m];
            #pragma unroll
            for (int w = 1; w < NW; ++w) tot += sm[w][r][m];
            size_t oidx = ((size_t)grp * M + (m0 + m)) * N + (n0 + r);
            if (out_f32_all) out_f32_all[oidx] = tot;
            else out_bf16_all[oidx] = f_to_bf16(tot);
        }
        if (tm + 1 < MT && m0 + 8 < M) __syncthreads();
    }
}

template <int NW, int MT>
__global__ __launch_bounds__(NW * 32) void fp8_decode_dual_u4_128b_v3(
        const uint8_t* __restrict__ q, const uint8_t* __restrict__ s8,
        const uint8_t* __restrict__ w0, const uint8_t* __restrict__ ws0, uint16_t* __restrict__ out0, int N0,
        const uint8_t* __restrict__ w1, const uint8_t* __restrict__ ws1, uint16_t* __restrict__ out1, int N1,
        int M, int K) {
    const int b0 = N0 >> 4;
    const bool is1 = ((int)blockIdx.x >= b0);
    const int n0 = (is1 ? ((int)blockIdx.x - b0) : (int)blockIdx.x) * 16;
    const int N = is1 ? N1 : N0;
    if (n0 >= N) return;
    const uint8_t* w_base = (is1 ? w1 : w0) + (size_t)n0 * K;
    const uint8_t* ws     = (is1 ? ws1 : ws0) + (size_t)(n0 >> 5) * (K >> 5);
    uint16_t* out_bf16    = is1 ? out1 : out0;

    const int G = K >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    __shared__ uint32_t sw[NW][16][33];
    __shared__ float sm[NW][16][8];
    const int n128 = G >> 2;
    const int c_beg = (warp * n128) / NW, c_end = ((warp + 1) * n128) / NW;

    const uint8_t* qb[MT];
    const uint8_t* sbp[MT];
    bool ok_b[MT];
    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        int row = tm * 8 + g;
        ok_b[tm] = (row < M);
        qb[tm]  = ok_b[tm] ? (q  + (size_t)row * K) : nullptr;
        sbp[tm] = ok_b[tm] ? (s8 + (size_t)row * G) : nullptr;
        d0[tm] = 0.0f; d1[tm] = 0.0f; d2[tm] = 0.0f; d3[tm] = 0.0f;
    }

    for (int ch = c_beg; ch < c_end; ++ch) {
        const int kb0 = ch * 4;
        const uint32_t scw = *reinterpret_cast<const uint32_t*>(ws + kb0);
        uint32_t scx[MT];
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            scx[tm] = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(sbp[tm] + kb0) : 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            uint4 v = *reinterpret_cast<const uint4*>(w_base + (size_t)(rr + lr) * K + (size_t)kb0 * 32 + lc * 16);
            sw[warp][rr + lr][lc * 4 + 0] = v.x; sw[warp][rr + lr][lc * 4 + 1] = v.y;
            sw[warp][rr + lr][lc * 4 + 2] = v.z; sw[warp][rr + lr][lc * 4 + 3] = v.w;
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a0 = sw[warp][g][kk * 8 + t * 2];
            const uint32_t a2 = sw[warp][g][kk * 8 + t * 2 + 1];
            const uint32_t a1 = sw[warp][g + 8][kk * 8 + t * 2];
            const uint32_t a3 = sw[warp][g + 8][kk * 8 + t * 2 + 1];
            const uint32_t sw_k = (scw >> (kk * 8)) & 0xffu;
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                const uint2 bv = ok_b[tm] ? *reinterpret_cast<const uint2*>(qb[tm] + (size_t)(kb0 + kk) * 32 + t * 8) : make_uint2(0u, 0u);
                mma_m16n8k32_e4m3_e4m3(d0[tm], d1[tm], d2[tm], d3[tm], a0, a1, a2, a3, bv.x, bv.y,
                                       sw_k, (scx[tm] >> (kk * 8)) & 0xffu);
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        const int m0 = tm * 8;
        if (m0 >= M) break;
        const int tn = min(8, M - m0);
        sm[warp][g][2 * t] = d0[tm]; sm[warp][g][2 * t + 1] = d1[tm];
        sm[warp][g + 8][2 * t] = d2[tm]; sm[warp][g + 8][2 * t + 1] = d3[tm];
        __syncthreads();
        for (int idx = tid; idx < 16 * tn; idx += NW * 32) {
            int r = idx / tn, m = idx % tn;
            float tot = sm[0][r][m];
            #pragma unroll
            for (int w = 1; w < NW; ++w) tot += sm[w][r][m];
            out_bf16[(size_t)(m0 + m) * N + n0 + r] = f_to_bf16(tot);
        }
        if (tm + 1 < MT && m0 + 8 < M) __syncthreads();
    }
}

template <int NW, int MT>
__global__ __launch_bounds__(NW * 32) void bf16_decode_tc_v3(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
        uint16_t* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int N, int K) {
    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint16_t* w0 = W + (size_t)(n0 + g) * K;
    const uint16_t* w1 = W + (size_t)(n0 + g + 8) * K;
    __shared__ float sm[NW][16][8];

    const uint16_t* xb[MT];
    bool ok_b[MT];
    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        int row = tm * 8 + g;
        ok_b[tm] = (row < M);
        xb[tm] = ok_b[tm] ? (X + (size_t)row * K) : nullptr;
        d0[tm] = 0; d1[tm] = 0; d2[tm] = 0; d3[tm] = 0;
    }

    for (int k0 = warp * 16; k0 < K; k0 += NW * 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(w0 + k0 + t * 2);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(w1 + k0 + t * 2);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(w0 + k0 + 8 + t * 2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(w1 + k0 + 8 + t * 2);
        #pragma unroll
        for (int tm = 0; tm < MT; ++tm) {
            const uint32_t b0 = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(xb[tm] + k0 + t * 2) : 0u;
            const uint32_t b1 = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(xb[tm] + k0 + 8 + t * 2) : 0u;
            mma_bf16_16x8x16(d0[tm], d1[tm], d2[tm], d3[tm], a0, a1, a2, a3, b0, b1);
        }
    }

    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        const int m0 = tm * 8;
        if (m0 >= M) break;
        const int tn = min(8, M - m0);
        sm[warp][g][2 * t] = d0[tm]; sm[warp][g][2 * t + 1] = d1[tm];
        sm[warp][g + 8][2 * t] = d2[tm]; sm[warp][g + 8][2 * t + 1] = d3[tm];
        __syncthreads();
        for (int idx = tid; idx < 16 * tn; idx += NW * 32) {
            int r = idx / tn, m = idx % tn;
            float tot = sm[0][r][m];
            #pragma unroll
            for (int w = 1; w < NW; ++w) tot += sm[w][r][m];
            if (out_f32) out_f32[(size_t)(m0 + m) * N + n0 + r] = tot;
            else out_bf16[(size_t)(m0 + m) * N + n0 + r] = f_to_bf16(tot);
        }
        if (tm + 1 < MT && m0 + 8 < M) __syncthreads();
    }
}

template <int SK, int MT>
__global__ __launch_bounds__(64) void bf16_decode_tc_128b_sk_v3(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
        float* __restrict__ partial, int M, int N, int K) {
    const int n0 = blockIdx.x * 16;
    const int sk = blockIdx.y;
    if (n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int lr = lane >> 3, lc = lane & 7;
    const uint16_t* w_base = W + (size_t)n0 * K;

    const int n64 = K >> 6;
    const int c_sk0 = (sk * n64) / SK, c_sk1 = ((sk + 1) * n64) / SK;
    const int c_mid = (c_sk0 + c_sk1) >> 1;
    const int c_beg = (warp == 0) ? c_sk0 : c_mid;
    const int c_end = (warp == 0) ? c_mid : c_sk1;

    __shared__ uint32_t sw[2][16][33];
    __shared__ float sm[2][16][8];

    const uint16_t* xb[MT];
    bool ok_b[MT];
    float d0[MT], d1[MT], d2[MT], d3[MT];
    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        int row = tm * 8 + g;
        ok_b[tm] = (row < M);
        xb[tm] = ok_b[tm] ? (X + (size_t)row * K) : nullptr;
        d0[tm] = 0; d1[tm] = 0; d2[tm] = 0; d3[tm] = 0;
    }

    for (int ch = c_beg; ch < c_end; ++ch) {
        const int k0 = ch * 64;
        #pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            uint4 v = *reinterpret_cast<const uint4*>(w_base + (size_t)(rr + lr) * K + k0 + lc * 8);
            sw[warp][rr + lr][lc * 4 + 0] = v.x; sw[warp][rr + lr][lc * 4 + 1] = v.y;
            sw[warp][rr + lr][lc * 4 + 2] = v.z; sw[warp][rr + lr][lc * 4 + 3] = v.w;
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a0 = sw[warp][g][kk * 8 + t];
            const uint32_t a1 = sw[warp][g + 8][kk * 8 + t];
            const uint32_t a2 = sw[warp][g][kk * 8 + 4 + t];
            const uint32_t a3 = sw[warp][g + 8][kk * 8 + 4 + t];
            #pragma unroll
            for (int tm = 0; tm < MT; ++tm) {
                const uint32_t b0 = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(xb[tm] + k0 + kk * 16 + t * 2) : 0u;
                const uint32_t b1 = ok_b[tm] ? *reinterpret_cast<const uint32_t*>(xb[tm] + k0 + kk * 16 + 8 + t * 2) : 0u;
                mma_bf16_16x8x16(d0[tm], d1[tm], d2[tm], d3[tm], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int tm = 0; tm < MT; ++tm) {
        const int m0 = tm * 8;
        if (m0 >= M) break;
        const int tn = min(8, M - m0);
        sm[warp][g][2 * t] = d0[tm]; sm[warp][g][2 * t + 1] = d1[tm];
        sm[warp][g + 8][2 * t] = d2[tm]; sm[warp][g + 8][2 * t + 1] = d3[tm];
        __syncthreads();
        for (int idx = tid; idx < 16 * tn; idx += 64) {
            int r = idx / tn, m = idx % tn;
            partial[((size_t)sk * M + (m0 + m)) * N + (n0 + r)] = sm[0][r][m] + sm[1][r][m];
        }
        if (tm + 1 < MT && m0 + 8 < M) __syncthreads();
    }
}

// B=1..32 Coalesced Decode HC Mix Part (160 SMs, single __syncthreads() across all R rows!)
__global__ __launch_bounds__(128) void hc_mix_decode_v3_part(
        const uint16_t* __restrict__ X, const float* __restrict__ FN,
        float* __restrict__ PART, uint32_t R) {
    const uint32_t b = blockIdx.x;
    const uint32_t k0 = b * 128u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sX[32][128];
    __shared__ float s_ss[32][4];

    for (uint32_t r = 0; r < R; ++r) {
        float v = bf16_to_f(X[(size_t)r * 20480u + k0 + tid]);
        sX[r][tid] = v;
        float ss = warp_sum(v * v);
        if (lane == 0) s_ss[r][warp] = ss;
    }
    __syncthreads();
    if (tid < R) {
        PART[((size_t)tid * 160u + b) * 25u + 24u] = (s_ss[tid][0] + s_ss[tid][1]) + (s_ss[tid][2] + s_ss[tid][3]);
    }

    const uint32_t l4 = lane * 4u;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const uint32_t m = warp * 6u + (uint32_t)j;
        const float4 f4 = *reinterpret_cast<const float4*>(FN + (size_t)m * 20480u + k0 + l4);
        for (uint32_t r = 0; r < R; ++r) {
            const float4 x4 = *reinterpret_cast<const float4*>(&sX[r][l4]);
            float acc = fmaf(f4.w, x4.w, fmaf(f4.z, x4.z, fmaf(f4.y, x4.y, f4.x * x4.x)));
            acc = warp_sum(acc);
            if (lane == 0) PART[((size_t)r * 160u + b) * 25u + m] = acc;
        }
    }
}

// ============================================================================
// PART 2: PILLAR 4 — Exact Prefill MoE MXFP4 BM=128, 3-Stage cp.async Pipeline
// ============================================================================

namespace mx_v3 {
    // Routed GU: BM=128, BN=64, WGM=4, WGN=2 -> WM=32, WN=32, MT=2, NT=4 (64 acc regs, 0 spills!)
    struct GuCfg {
        static constexpr int BM = 128, BN = 64, WGM = 4, WGN = 2, NWT = 2, KBS = 4, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16; // 128B, 64B
        static constexpr int A_BYTES = BM * SA;            // 16384B
        static constexpr int B_BYTES = NWT * BN * SB;      // 8192B
        static constexpr int AS_BYTES = BM * 4;            // 512B
        static constexpr int WS_BYTES = NWT * BN * 4;      // 512B
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 25600B
        static constexpr int SMEM = STAGES * STAGE;        // 76800B
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    // Routed GU v3b: BM=128, BN=128, 512 threads (WGM=4, WGN=4 -> WM=32, WN=32, MT=2, NT=4, 64 acc regs, 0 spills!)
    // Same 9 N-tiles as v1 (0 extra A traffic) + 40% fewer M-tiles (40% less W1+W3 GDDR7 bandwidth!)
    struct Gu128Cfg {
        static constexpr int BM = 128, BN = 128, WGM = 4, WGN = 4, NWT = 2, KBS = 4, STAGES = 2;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16; // 128B, 64B
        static constexpr int A_BYTES = BM * SA;            // 16384B
        static constexpr int B_BYTES = NWT * BN * SB;      // 16384B
        static constexpr int AS_BYTES = BM * 4;            // 512B
        static constexpr int WS_BYTES = NWT * BN * 4;      // 1024B
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 34304B
        static constexpr int SMEM = STAGES * STAGE;        // 68608B (67 KiB)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    // Routed GU v3c: BM=64, BN=128, 256 thr, KBS=2, STAGES=3 -> 39.2 KiB -> 2 BLOCKS/SM + 3-stage cp_wait<1>!
    struct Gu64S3Cfg {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = 2, KBS = 2, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16; // 64B, 32B
        static constexpr int A_BYTES = BM * SA;            // 4096B
        static constexpr int B_BYTES = NWT * BN * SB;      // 8192B
        static constexpr int AS_BYTES = BM * 4;            // 256B (store 2B scale in low half)
        static constexpr int WS_BYTES = NWT * BN * 4;      // 1024B
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 13568B
        static constexpr int SMEM = STAGES * STAGE;        // 40704B (39.75 KiB -> 2 blocks/SM!)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ (r & 3); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 1); }
    };
    // Routed Down: BM=128, BN=128, WGM=2, WGN=4 -> WM=64, WN=32, MT=4, NT=4 (64 acc regs, 0 spills!)
    template <int STAGES_>
    struct DnCfgT {
        static constexpr int BM = 128, BN = 128, WGM = 2, WGN = 4, NWT = 1, KBS = 4, STAGES = STAGES_;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16; // 128B, 64B
        static constexpr int A_BYTES = BM * SA;            // 16384B
        static constexpr int B_BYTES = BN * SB;            // 8192B
        static constexpr int AS_BYTES = BM * 4;            // 512B
        static constexpr int WS_BYTES = BN * 4;            // 512B
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 25600B
        static constexpr int SMEM = STAGES * STAGE;        // 51200B (S=2) or 76800B (S=3)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    using DnCfg = DnCfgT<3>;
    struct Dn64S3Cfg {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = 1, KBS = 2, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA, B_BYTES = BN * SB, AS_BYTES = BM * 4, WS_BYTES = BN * 4;
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128;
        static constexpr int SMEM = STAGES * STAGE;
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ (r & 3); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 1); }
    };
    // Routed GU v3d: BM=64, BN=128, WGM=1, WGN=8 (MT=4, NT=2 -> 2x fewer B unpacks!),
    //   NO AS/WS in SMEM (L1-loaded!) -> 24 KiB/stage x 2 = 48 KiB SMEM -> 2 BLOCKS/SM OCCUPANCY!
    struct Gu64FastCfg {
        static constexpr int BM = 64, BN = 128, WGM = 1, WGN = 8, NWT = 2, KBS = 4, STAGES = 2;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8; // 64, 16 -> MT=4, NT=2
        static constexpr int SA = KBS * 32, SB = KBS * 16; // 128B, 64B
        static constexpr int A_BYTES = BM * SA;            // 8192B
        static constexpr int B_BYTES = NWT * BN * SB;      // 16384B
        static constexpr int STAGE = A_BYTES + B_BYTES;    // 24576B (24 KiB!)
        static constexpr int SMEM = STAGES * STAGE;        // 49152B (48 KiB -> 2 BLOCKS/SM!)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    // Routed Down v3d: BM=64, BN=128, WGM=1, WGN=8 (MT=4, NT=2 -> 32 acc regs, STAGES=3 -> 48 KiB -> 2 BLOCKS/SM!)
    struct Dn64FastCfg {
        static constexpr int BM = 64, BN = 128, WGM = 1, WGN = 8, NWT = 1, KBS = 4, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA;            // 8192B
        static constexpr int B_BYTES = BN * SB;            // 8192B
        static constexpr int STAGE = A_BYTES + B_BYTES;    // 16384B (16 KiB!)
        static constexpr int SMEM = STAGES * STAGE;        // 49152B (48 KiB -> 2 BLOCKS/SM + 3-stage cp_wait<1>!)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    // Routed GU v3e: exact v1 BM=64, BN=128, WGM=2, WGN=4, KBS=4 upgraded to STAGES=3 (75.75 KiB) + cp_wait<1>() + __byte_perm!
    struct Gu64S3FastCfg {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = 2, KBS = 4, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA, B_BYTES = NWT * BN * SB, AS_BYTES = BM * 4, WS_BYTES = NWT * BN * 4;
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 25856B
        static constexpr int SMEM = STAGES * STAGE; // 77568B
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    // Routed GU v3f: exact v1 WGM=2, WGN=4, STAGES in {2, 3}, AS in SMEM, WS from L1
    template <int STAGES_>
    struct Gu64Occ2CfgT {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = 2, KBS = 4, STAGES = STAGES_;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA, B_BYTES = NWT * BN * SB, AS_BYTES = BM * 4;
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + 127) / 128 * 128; // 24832B
        static constexpr int SMEM = STAGES * STAGE; // 49664B (S=2, 2 blocks/SM) or 74496B (S=3)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
    using Gu64Occ2Cfg = Gu64Occ2CfgT<2>;
    // Routed Down v3e: exact v1 BM=64, BN=128, WGM=2, WGN=4, KBS=4 upgraded to STAGES=3 (50.25 KiB) + cp_wait<1>() + __byte_perm + float2!
    struct Dn64S3FastCfg {
        static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, NWT = 1, KBS = 4, STAGES = 3;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = KBS * 32, SB = KBS * 16;
        static constexpr int A_BYTES = BM * SA, B_BYTES = BN * SB, AS_BYTES = BM * 4, WS_BYTES = BN * 4;
        static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 17152B
        static constexpr int SMEM = STAGES * STAGE; // 51456B
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
        __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
    };
}

// Routed GU v3f: BM=64, BN=128, WGM=2, WGN=4, STAGES in {2, 3} (default 2 = 49.6 KiB, 2 BLOCKS/SM)
// Parameterized by runtime ExpLayout + activation mode (zero hardcoded model dims).
template <int STAGES = 2>
__global__ __launch_bounds__(256, STAGES == 2 ? 2 : 1) void moe_gu_prefill_v3f(
        const uint8_t* __restrict__ q, const uint8_t* __restrict__ s8,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ experts_pack,
        uint8_t* __restrict__ q2, uint8_t* __restrict__ s2,
        ExpLayout layout, uint32_t act_mode = 1u, float act_limit = 10.0f) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = mx_v3::Gu64Occ2CfgT<STAGES>;
    const int2 tile = tiles[blockIdx.y];
    const int e = tile.x, m0 = tile.y, base = off[e], cnt = off[e + 1] - base;
    const int mvalid = min(C::BM, cnt - m0), c0 = blockIdx.x * C::BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int H = (int)layout.hidden;
    const int H_blk = (int)layout.h_s32;
    const int H_fp4 = (int)layout.h_fp4;
    const int I = (int)layout.inter;
    const int I_blk = (int)layout.i_s32;

    extern __shared__ __align__(128) char dyn_smem[];
    __shared__ int srow[C::BM];
    if (tid < C::BM) srow[tid] = (tid < mvalid) ? erow[base + m0 + tid] : -1;
    __syncthreads();

    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const uint8_t* w0 = ep + layout.w1_off;
    const uint8_t* ws0 = ep + layout.s1_off;
    const uint8_t* w1 = ep + layout.w3_off;
    const uint8_t* ws1 = ep + layout.s3_off;

    float acc[2][C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, row = srow[r];
            bool ok = (row >= 0) && (kb0 * 32 + cc * 16 < H);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 q + (size_t)(ok ? row : 0) * H + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int row = srow[tid];
            if (row >= 0 && kb0 + 3 < H_blk) cp4(AS + tid, s8 + (size_t)row * H_blk + kb0, true);
            else if (row >= 0) {
                uint32_t v = 0x7f7f7f7fu;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kb0 + b < H_blk) vp[b] = s8[(size_t)row * H_blk + kb0 + b];
                AS[tid] = v;
            } else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < 2 * C::BN * 4; c += 256) {
            int r = c >> 2, cc = c & 3;
            int wi = r >> 7, col = c0 + (r & 127);
            bool ok = (col < I) && (kb0 * 16 + cc * 16 < H_fp4);
            cp16(B + r * C::SB + C::pb(r, cc) * 16,
                 (wi ? w1 : w0) + (size_t)(ok ? col : 0) * H_fp4 + kb0 * 16 + cc * 16, ok);
        }
    };

    const int nst = (H_blk + 3) / 4;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, 4); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * 4); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4); cp_commit(); }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const char* B = A + C::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
        const int kb0 = st * 4;

        uint32_t sa4[C::MT];
        #pragma unroll
        for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];
        uint32_t sb4[2][C::NT];
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col = c0 + wn * C::WN + j * 8 + g;
            if (col < I && kb0 + 3 < H_blk) {
                sb4[0][j] = *reinterpret_cast<const uint32_t*>(ws0 + (size_t)col * H_blk + kb0);
                sb4[1][j] = *reinterpret_cast<const uint32_t*>(ws1 + (size_t)col * H_blk + kb0);
            } else if (col < I) {
                uint32_t v0 = 0x7f7f7f7fu, v1 = 0x7f7f7f7fu;
                uint8_t* p0 = reinterpret_cast<uint8_t*>(&v0);
                uint8_t* p1 = reinterpret_cast<uint8_t*>(&v1);
                for (int b = 0; b < 4; ++b) if (kb0 + b < H_blk) {
                    p0[b] = ws0[(size_t)col * H_blk + kb0 + b];
                    p1[b] = ws1[(size_t)col * H_blk + kb0 + b];
                }
                sb4[0][j] = v0; sb4[1][j] = v1;
            } else {
                sb4[0][j] = 0x7f7f7f7fu; sb4[1][j] = 0x7f7f7f7fu;
            }
        }

        #define MX3F_GU(KK) do { \
            uint32_t af[C::MT][4]; \
            _Pragma("unroll") \
            for (int i = 0; i < C::MT; ++i) { \
                int r = wm * C::WM + i * 16 + g; \
                int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::pa(r, pc) * 16 + po); \
                uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::pa(r + 8, pc) * 16 + po); \
                af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
            } \
            _Pragma("unroll") \
            for (int wi = 0; wi < 2; ++wi) \
                _Pragma("unroll") \
                for (int j = 0; j < C::NT; ++j) { \
                    int br = wi * C::BN + wn * C::WN + j * 8 + g; \
                    uint32_t v = *reinterpret_cast<const uint32_t*>(B + br * C::SB + C::pb(br, (KK)) * 16 + t * 4); \
                    uint32_t b0 = unpack4_e2m1_sh2_fast(v & 0xffffu), b1 = unpack4_e2m1_sh2_fast(v >> 16); \
                    _Pragma("unroll") \
                    for (int i = 0; i < C::MT; ++i) { \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 " \
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                            : "+f"(acc[wi][i][j][0]), "+f"(acc[wi][i][j][1]), "+f"(acc[wi][i][j][2]), "+f"(acc[wi][i][j][3]) \
                            : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                              "r"(b0), "r"(b1), "r"(sa4[i]), "r"(sb4[wi][j])); \
                    } \
                } \
        } while (0)
        MX3F_GU(0); MX3F_GU(1); MX3F_GU(2); MX3F_GU(3);
        #undef MX3F_GU
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();
    __syncthreads();

    uint16_t* hsm = reinterpret_cast<uint16_t*>(dyn_smem);
    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = wn * C::WN + j * 8 + 2 * t;
            auto do_act = [&](float gv, float uv) -> uint16_t {
                return f_to_bf16(fp4_swiglu_act(gv, uv, act_mode, act_limit));
            };
            if (r0 < mvalid) {
                *reinterpret_cast<uint32_t*>(&hsm[r0 * 128 + col0]) =
                    (uint32_t)do_act(acc[0][i][j][0], acc[1][i][j][0]) | ((uint32_t)do_act(acc[0][i][j][1], acc[1][i][j][1]) << 16);
            }
            if (r1 < mvalid) {
                *reinterpret_cast<uint32_t*>(&hsm[r1 * 128 + col0]) =
                    (uint32_t)do_act(acc[0][i][j][2], acc[1][i][j][2]) | ((uint32_t)do_act(acc[0][i][j][3], acc[1][i][j][3]) << 16);
            }
        }
    }
    __syncthreads();

    for (int blk = warp; blk < mvalid * 4; blk += 8) {
        const int r = blk >> 2, bg = blk & 3;
        const int out_col = c0 + bg * 32 + lane;
        if (out_col >= I) continue;
        const int loc = base + m0 + r;
        const float v = bf16_to_f(hsm[r * 128 + bg * 32 + lane]);
        const float amax = warp_max(fabsf(v));
        const int e_sc = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        q2[(size_t)loc * I + out_col] =
            f_to_e4m3(fminf(fabsf(v) * pow2i(-e_sc), 448.0f), signbit(v));
        if (lane == 0) s2[(size_t)loc * I_blk + (c0 >> 5) + bg] = (uint8_t)(e_sc + 127);
    }
}

template <int STAGES = 3>
__global__ __launch_bounds__(256) void moe_down_prefill_v3(
        const uint8_t* __restrict__ q2, const uint8_t* __restrict__ s2,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int32_t* __restrict__ ek, const float* __restrict__ ewt,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ experts_pack,
        float* __restrict__ eout,
        ExpLayout layout, int topk) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = mx_v3::DnCfgT<STAGES>;
    const int2 tile = tiles[blockIdx.y];
    const int e = tile.x, m0 = tile.y, base = off[e], cnt = off[e + 1] - base;
    const int mvalid = min(C::BM, cnt - m0), c0 = blockIdx.x * C::BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int H = (int)layout.hidden;
    const int I = (int)layout.inter;
    const int I_blk = (int)layout.i_s32;
    const int I_fp4 = (int)layout.i_fp4;

    extern __shared__ __align__(128) char dyn_smem[];
    __shared__ int srow[C::BM], sloc[C::BM], sek[C::BM];
    __shared__ float swt[C::BM];
    if (tid < C::BM) {
        bool ok = (tid < mvalid);
        sloc[tid] = ok ? (base + m0 + tid) : -1;
        srow[tid] = ok ? erow[base + m0 + tid] : -1;
        sek[tid]  = ok ? ek[base + m0 + tid]   : -1;
        swt[tid]  = ok ? ewt[base + m0 + tid]  : 0.0f;
    }
    __syncthreads();

    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const uint8_t* w2 = ep + layout.w2_off;
    const uint8_t* ws2 = ep + layout.s2_off;

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        uint32_t* WS = AS + C::BM;
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, loc = sloc[r];
            bool ok = (loc >= 0) && (kb0 * 32 + cc * 16 < I);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 q2 + (size_t)(ok ? loc : 0) * I + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int loc = sloc[tid];
            if (loc >= 0 && kb0 + 3 < I_blk) cp4(AS + tid, s2 + (size_t)loc * I_blk + kb0, true);
            else if (loc >= 0) {
                uint32_t v = 0x7f7f7f7fu;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kb0 + b < I_blk) vp[b] = s2[(size_t)loc * I_blk + kb0 + b];
                AS[tid] = v;
            } else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < C::BN * 4; c += 256) {
            int r = c >> 2, cc = c & 3, col = c0 + r;
            bool ok = (col < H) && (kb0 * 16 + cc * 16 < I_fp4);
            cp16(B + r * C::SB + C::pb(r, cc) * 16,
                 w2 + (size_t)(ok ? col : 0) * I_fp4 + kb0 * 16 + cc * 16, ok);
        }
        if (tid < C::BN) {
            int col = c0 + tid;
            if (col < H && kb0 + 3 < I_blk) cp4(WS + tid, ws2 + (size_t)col * I_blk + kb0, true);
            else if (col < H) {
                uint32_t v = 0x7f7f7f7fu;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kb0 + b < I_blk) vp[b] = ws2[(size_t)col * I_blk + kb0 + b];
                WS[tid] = v;
            } else WS[tid] = 0x7f7f7f7fu;
        }
    };

    const int nst = (I_blk + 3) / 4;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, 4); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) {
                load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * 4);
                cp_commit();
            }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) {
                load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4);
                cp_commit();
            }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const char* B = A + C::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
        const uint32_t* WS = AS + C::BM;

        uint32_t sa4[C::MT];
        #pragma unroll
        for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];

        #define MX3_DN_STEP(KK) do { \
            uint32_t af[C::MT][4]; \
            _Pragma("unroll") \
            for (int i = 0; i < C::MT; ++i) { \
                int r = wm * C::WM + i * 16 + g; \
                int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::pa(r, pc) * 16 + po); \
                uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::pa(r + 8, pc) * 16 + po); \
                af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < C::NT; ++j) { \
                int br = wn * C::WN + j * 8 + g; \
                uint32_t sb = WS[br]; \
                uint32_t v = *reinterpret_cast<const uint32_t*>(B + br * C::SB + C::pb(br, (KK)) * 16 + t * 4); \
                uint32_t b0 = unpack4_e2m1_sh2_fast(v & 0xffffu), b1 = unpack4_e2m1_sh2_fast(v >> 16); \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 " \
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                          "r"(b0), "r"(b1), "r"(sa4[i]), "r"(sb)); \
                } \
            } \
        } while (0)
        MX3_DN_STEP(0); MX3_DN_STEP(1); MX3_DN_STEP(2); MX3_DN_STEP(3);
        #undef MX3_DN_STEP
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        int gr0 = (r0 < mvalid) ? srow[r0] : -1, gr1 = (r1 < mvalid) ? srow[r1] : -1;
        int gk0 = (r0 < mvalid) ? sek[r0]  : -1, gk1 = (r1 < mvalid) ? sek[r1]  : -1;
        float w_0 = (r0 < mvalid) ? swt[r0] : 0.0f, w_1 = (r1 < mvalid) ? swt[r1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= H) continue;
            if (gr0 >= 0) {
                size_t d0 = ((size_t)gr0 * (size_t)topk + (size_t)gk0) * (size_t)H + (size_t)col0;
                *reinterpret_cast<float2*>(&eout[d0]) = make_float2(acc[i][j][0] * w_0, acc[i][j][1] * w_0);
            }
            if (gr1 >= 0) {
                size_t d1 = ((size_t)gr1 * (size_t)topk + (size_t)gk1) * (size_t)H + (size_t)col0;
                *reinterpret_cast<float2*>(&eout[d1]) = make_float2(acc[i][j][2] * w_1, acc[i][j][3] * w_1);
            }
        }
    }
}

// Dual-Tile Parallel MoE Plan (up to 512 experts, arbitrary topk): emits BOTH BM=64 and BM=128 tiles in 1 launch!
__global__ __launch_bounds__(512) void moe_plan_dual_v3_kernel(
        const int32_t* __restrict__ picks, const float* __restrict__ wts, int pairs,
        int32_t* __restrict__ off, int32_t* __restrict__ erow, float* __restrict__ ewt,
        int2* __restrict__ tiles64, int32_t* __restrict__ ntiles64,
        int2* __restrict__ tiles128, int32_t* __restrict__ ntiles128,
        int32_t* __restrict__ active_e, int32_t* __restrict__ nactive,
        int32_t* __restrict__ ek, int n_experts, int topk) {
    __shared__ int cnt[512], cur[512];
    __shared__ int w_off[16], w_act[16], w_t64[16], w_t128[16];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    cnt[t] = 0;
    __syncthreads();
    for (int p = t; p < pairs; p += 512) {
        int e = picks[p];
        if (e >= 0 && e < n_experts) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    const int c = (t < n_experts) ? cnt[t] : 0;
    const int is_act = (c > 0) ? 1 : 0;
    const int nt64  = (c > 0) ? ((c + 63) >> 6) : 0;
    const int nt128 = (c > 0) ? ((c + 127) >> 7) : 0;

    auto wscan = [&](int v) -> int {
        int x = v;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        return x;
    };
    int io = wscan(c), ia = wscan(is_act), i64 = wscan(nt64), i128 = wscan(nt128);
    if (lane == 31) { w_off[warp] = io; w_act[warp] = ia; w_t64[warp] = i64; w_t128[warp] = i128; }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int po = w_off[lane], pa = w_act[lane], p64 = w_t64[lane], p128 = w_t128[lane];
        for (int d = 1; d < 16; d <<= 1) {
            int yo = __shfl_up_sync(0xffffu, po, d);
            int ya = __shfl_up_sync(0xffffu, pa, d);
            int y64 = __shfl_up_sync(0xffffu, p64, d);
            int y128 = __shfl_up_sync(0xffffu, p128, d);
            if (lane >= d) { po += yo; pa += ya; p64 += y64; p128 += y128; }
        }
        w_off[lane] = po; w_act[lane] = pa; w_t64[lane] = p64; w_t128[lane] = p128;
    }
    __syncthreads();
    int bo = (warp > 0 ? w_off[warp - 1] : 0) + (io - c);
    int ba = (warp > 0 ? w_act[warp - 1] : 0) + (ia - is_act);
    int b64  = (warp > 0 ? w_t64[warp - 1]  : 0) + (i64 - nt64);
    int b128 = (warp > 0 ? w_t128[warp - 1] : 0) + (i128 - nt128);
    if (t < n_experts) {
        off[t] = bo;
        cur[t] = bo;
        if (is_act) {
            active_e[ba] = t;
            for (int k = 0; k < nt64;  ++k) tiles64[b64 + k]   = make_int2(t, k * 64);
            for (int k = 0; k < nt128; ++k) tiles128[b128 + k] = make_int2(t, k * 128);
        }
    }
    if (t == n_experts - 1) {
        off[n_experts] = bo + c;
        *nactive       = ba + is_act;
        *ntiles64      = b64 + nt64;
        *ntiles128     = b128 + nt128;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += 512) {
        int e = picks[p];
        if (e >= 0 && e < n_experts) {
            int dst = atomicAdd(&cur[e], 1);
            erow[dst] = p / topk;
            ewt[dst] = wts[p];
            if (ek) ek[dst] = p % topk;
        }
    }
}

// ============================================================================
// PART 3: Dense FP8 BM=128 v3 (3-Stage + Vectorized Stores) & Fused Shared GU+SwiGLU+Quant
// ============================================================================

template <int STAGES>
struct Fp8V3Cfg {
    static constexpr int BM = 128, BN = 128, WGM = 2, WGN = 4, KBS = 4;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
    static constexpr int SA = KBS * 32, SB = KBS * 32;
    static constexpr int A_BYTES = BM * SA, B_BYTES = BN * SB, AS_BYTES = BM * 4;
    static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + 127) / 128 * 128; // 33280B
    static constexpr int SMEM = STAGES * STAGE; // 66560B (S=2) or 99840B (S=3)
    __device__ static __forceinline__ int swz(int r, int c) { return c ^ ((r & 3) << 1); }
};

template <int STAGES>
__global__ __launch_bounds__(256) void fp8_gemm_bm128_v3(
        const uint8_t* __restrict__ q_all, const uint8_t* __restrict__ s8_all,
        const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ ws_all,
        uint16_t* __restrict__ out_bf16_all, float* __restrict__ out_f32_all,
        int M, int N, int K) {
    using C = Fp8V3Cfg<STAGES>;
    const int grp = blockIdx.z;
    const int G = K >> 5;
    const uint8_t* q = q_all + (size_t)grp * M * K;
    const uint8_t* s8 = s8_all + (size_t)grp * M * G;
    const uint8_t* w = w_all + (size_t)grp * N * K;
    const uint8_t* ws = ws_all + (size_t)grp * (N >> 5) * G;
    uint16_t* out_bf16 = out_bf16_all ? (out_bf16_all + (size_t)grp * M * N) : nullptr;
    float* out_f32 = out_f32_all ? (out_f32_all + (size_t)grp * M * N) : nullptr;

    const int n0 = blockIdx.x * C::BN;
    const int m0 = blockIdx.y * C::BM;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;

    extern __shared__ __align__(128) char smem[];
    __shared__ uint8_t wss[4 * 256];
    for (int i = tid; i < 4 * G; i += 256) {
        int blk = i / G, kb = i % G;
        wss[blk * G + kb] = ws[(size_t)((n0 >> 5) + blk) * G + kb];
    }

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, gr = m0 + r;
            bool ok = (gr < M);
            cp16(A + r * C::SA + C::swz(r, cc) * 16,
                 q + (size_t)(ok ? gr : 0) * K + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int gr = m0 + tid;
            if (gr < M) cp4(AS + tid, s8 + (size_t)gr * G + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < C::BN * 8; c += 256) {
            int r = c >> 3, cc = c & 7;
            cp16(B + r * C::SB + C::swz(r, cc) * 16,
                 w + (size_t)(n0 + r) * K + kb0 * 32 + cc * 16, true);
        }
    };

    const int nst = G >> 2;
    if (STAGES == 3 && nst >= 2) {
        load_stage(smem + 0 * C::STAGE, 0); cp_commit();
        load_stage(smem + 1 * C::STAGE, 4); cp_commit();
        __syncthreads();
        int cur_buf = 0, nxt_buf = 2;
        for (int st = 0; st < nst; ++st) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(smem + nxt_buf * C::STAGE, (st + 2) * 4); cp_commit(); }
            const char* A = smem + cur_buf * C::STAGE;
            const char* B = A + C::A_BYTES;
            const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
            const int kb0 = st * 4;
            uint32_t sa4[C::MT];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];
            const uint32_t sb4 = *reinterpret_cast<const uint32_t*>(wss + wn * G + kb0);
            #define FP8_V3_ST(KK) do { \
                uint32_t af[C::MT][4]; \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    int r = wm * C::WM + i * 16 + g; \
                    int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                    uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::swz(r, pc) * 16 + po); \
                    uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::swz(r + 8, pc) * 16 + po); \
                    af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
                } \
                _Pragma("unroll") \
                for (int j = 0; j < C::NT; ++j) { \
                    int br = wn * C::WN + j * 8 + g; \
                    uint2 bv = *reinterpret_cast<const uint2*>(B + br * C::SB + C::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                    _Pragma("unroll") \
                    for (int i = 0; i < C::MT; ++i) { \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                            : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                            : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                              "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4)); \
                    } \
                } \
            } while (0)
            FP8_V3_ST(0); FP8_V3_ST(1); FP8_V3_ST(2); FP8_V3_ST(3);
            #undef FP8_V3_ST
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
        cp_wait<0>();
    } else {
        if (nst > 0) { load_stage(smem, 0); cp_commit(); }
        __syncthreads();
        for (int st = 0; st < nst; ++st) {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4); cp_commit(); }
            const char* A = smem + (st & 1) * C::STAGE;
            const char* B = A + C::A_BYTES;
            const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
            const int kb0 = st * 4;
            uint32_t sa4[C::MT];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];
            const uint32_t sb4 = *reinterpret_cast<const uint32_t*>(wss + wn * G + kb0);
            #define FP8_V3_S2(KK) do { \
                uint32_t af[C::MT][4]; \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    int r = wm * C::WM + i * 16 + g; \
                    int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                    uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::swz(r, pc) * 16 + po); \
                    uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::swz(r + 8, pc) * 16 + po); \
                    af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
                } \
                _Pragma("unroll") \
                for (int j = 0; j < C::NT; ++j) { \
                    int br = wn * C::WN + j * 8 + g; \
                    uint2 bv = *reinterpret_cast<const uint2*>(B + br * C::SB + C::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                    _Pragma("unroll") \
                    for (int i = 0; i < C::MT; ++i) { \
                        asm volatile( \
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                            : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                            : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                              "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4)); \
                    } \
                } \
            } while (0)
            FP8_V3_S2(0); FP8_V3_S2(1); FP8_V3_S2(2); FP8_V3_S2(3);
            #undef FP8_V3_S2
        }
        cp_wait<0>();
    }

    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = m0 + wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int c0 = n0 + wn * C::WN + j * 8 + 2 * t;
            if (r0 < M) {
                if (out_f32) *reinterpret_cast<float2*>(&out_f32[(size_t)r0 * N + c0]) = make_float2(acc[i][j][0], acc[i][j][1]);
                else *reinterpret_cast<uint32_t*>(&out_bf16[(size_t)r0 * N + c0]) =
                    (uint32_t)f_to_bf16(acc[i][j][0]) | ((uint32_t)f_to_bf16(acc[i][j][1]) << 16);
            }
            if (r1 < M) {
                if (out_f32) *reinterpret_cast<float2*>(&out_f32[(size_t)r1 * N + c0]) = make_float2(acc[i][j][2], acc[i][j][3]);
                else *reinterpret_cast<uint32_t*>(&out_bf16[(size_t)r1 * N + c0]) =
                    (uint32_t)f_to_bf16(acc[i][j][2]) | ((uint32_t)f_to_bf16(acc[i][j][3]) << 16);
            }
        }
    }
}

// Fused Shared Expert GU (W1 + W3) + Clamped SwiGLU + FP8 Quant!
// Eliminates duplicate q_in reads, eliminates d_sg & d_su DRAM round-trip, fixes N=1152 BM=128!
template <int STAGES>
struct SharedGuCfg {
    static constexpr int BM = 128, BN = 64, WGM = 4, WGN = 2, KBS = 4;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
    static constexpr int SA = KBS * 32, SB = KBS * 32;
    static constexpr int A_BYTES = BM * SA;            // 16384B
    static constexpr int B_BYTES = 2 * BN * SB;        // 16384B
    static constexpr int AS_BYTES = BM * 4;            // 512B
    static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + 127) / 128 * 128; // 33280B
    static constexpr int SMEM = STAGES * STAGE;        // 66560B (S=2) or 99840B (S=3)
    __device__ static __forceinline__ int swz(int r, int c) { return c ^ ((r & 3) << 1); }
};

template <int STAGES>
__global__ __launch_bounds__(256) void fp8_shared_gu_swiglu_quant_v3(
        const uint8_t* __restrict__ q, const uint8_t* __restrict__ s8,
        const uint8_t* __restrict__ w1, const uint8_t* __restrict__ ws1,
        const uint8_t* __restrict__ w3, const uint8_t* __restrict__ ws3,
        uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
        int M, int N, int K) {
    using C = SharedGuCfg<STAGES>;
    const int G = K >> 5;
    const int n0 = blockIdx.x * C::BN;
    const int m0 = blockIdx.y * C::BM;
    if (m0 >= M || n0 >= N) return;
    const int mvalid = min(C::BM, M - m0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;

    extern __shared__ __align__(128) char smem[];
    __shared__ uint8_t wss[4 * 256]; // [0..1] for w1, [2..3] for w3
    for (int i = tid; i < 4 * G; i += 256) {
        int row = i / G, kb = i % G;
        int wi = row >> 1, blk = row & 1;
        wss[row * G + kb] = (wi ? ws3 : ws1)[(size_t)((n0 >> 5) + blk) * G + kb];
    }

    float acc[2][C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, gr = m0 + r;
            bool ok = (gr < M);
            cp16(A + r * C::SA + C::swz(r, cc) * 16,
                 q + (size_t)(ok ? gr : 0) * K + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int gr = m0 + tid;
            if (gr < M) cp4(AS + tid, s8 + (size_t)gr * G + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < 2 * C::BN * 8; c += 256) {
            int r = c >> 3, cc = c & 7;
            int wi = r >> 6, col = n0 + (r & 63);
            cp16(B + r * C::SB + C::swz(r, cc) * 16,
                 (wi ? w3 : w1) + (size_t)col * K + kb0 * 32 + cc * 16, true);
        }
    };

    const int nst = G >> 2;
    if (STAGES == 3 && nst >= 2) {
        load_stage(smem + 0 * C::STAGE, 0); cp_commit();
        load_stage(smem + 1 * C::STAGE, 4); cp_commit();
        __syncthreads();
        int cur_buf = 0, nxt_buf = 2;
        for (int st = 0; st < nst; ++st) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(smem + nxt_buf * C::STAGE, (st + 2) * 4); cp_commit(); }
            const char* A = smem + cur_buf * C::STAGE;
            const char* B = A + C::A_BYTES;
            const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
            const int kb0 = st * 4;
            uint32_t sa4[C::MT];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];
            const uint32_t sb4[2] = {
                *reinterpret_cast<const uint32_t*>(wss + wn * G + kb0),
                *reinterpret_cast<const uint32_t*>(wss + (2 + wn) * G + kb0)
            };
            #define SH_V3_ST(KK) do { \
                uint32_t af[C::MT][4]; \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    int r = wm * C::WM + i * 16 + g; \
                    int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                    uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::swz(r, pc) * 16 + po); \
                    uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::swz(r + 8, pc) * 16 + po); \
                    af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
                } \
                _Pragma("unroll") \
                for (int wi = 0; wi < 2; ++wi) \
                    _Pragma("unroll") \
                    for (int j = 0; j < C::NT; ++j) { \
                        int br = wi * C::BN + wn * C::WN + j * 8 + g; \
                        uint2 bv = *reinterpret_cast<const uint2*>(B + br * C::SB + C::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                        _Pragma("unroll") \
                        for (int i = 0; i < C::MT; ++i) { \
                            asm volatile( \
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                                : "+f"(acc[wi][i][j][0]), "+f"(acc[wi][i][j][1]), "+f"(acc[wi][i][j][2]), "+f"(acc[wi][i][j][3]) \
                                : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                                  "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4[wi])); \
                        } \
                    } \
            } while (0)
            SH_V3_ST(0); SH_V3_ST(1); SH_V3_ST(2); SH_V3_ST(3);
            #undef SH_V3_ST
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
        cp_wait<0>();
    } else {
        if (nst > 0) { load_stage(smem, 0); cp_commit(); }
        __syncthreads();
        for (int st = 0; st < nst; ++st) {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4); cp_commit(); }
            const char* A = smem + (st & 1) * C::STAGE;
            const char* B = A + C::A_BYTES;
            const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
            const int kb0 = st * 4;
            uint32_t sa4[C::MT];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];
            const uint32_t sb4[2] = {
                *reinterpret_cast<const uint32_t*>(wss + wn * G + kb0),
                *reinterpret_cast<const uint32_t*>(wss + (2 + wn) * G + kb0)
            };
            #define SH_V3_S2(KK) do { \
                uint32_t af[C::MT][4]; \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    int r = wm * C::WM + i * 16 + g; \
                    int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                    uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::swz(r, pc) * 16 + po); \
                    uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::swz(r + 8, pc) * 16 + po); \
                    af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
                } \
                _Pragma("unroll") \
                for (int wi = 0; wi < 2; ++wi) \
                    _Pragma("unroll") \
                    for (int j = 0; j < C::NT; ++j) { \
                        int br = wi * C::BN + wn * C::WN + j * 8 + g; \
                        uint2 bv = *reinterpret_cast<const uint2*>(B + br * C::SB + C::swz(br, (KK) * 2 + (t >> 1)) * 16 + (t & 1) * 8); \
                        _Pragma("unroll") \
                        for (int i = 0; i < C::MT; ++i) { \
                            asm volatile( \
                                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 " \
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                                : "+f"(acc[wi][i][j][0]), "+f"(acc[wi][i][j][1]), "+f"(acc[wi][i][j][2]), "+f"(acc[wi][i][j][3]) \
                                : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                                  "r"(bv.x), "r"(bv.y), "r"(sa4[i]), "r"(sb4[wi])); \
                        } \
                    } \
            } while (0)
            SH_V3_S2(0); SH_V3_S2(1); SH_V3_S2(2); SH_V3_S2(3);
            #undef SH_V3_S2
        }
        cp_wait<0>();
    }
    __syncthreads();

    // Exact clamped SwiGLU -> SMEM [128][64] -> FP8 E4M3 + UE8M0 quant directly to q_out/s_out!
    float* hsm = reinterpret_cast<float*>(smem);
    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = wn * C::WN + j * 8 + 2 * t;
            auto do_act = [](float gv, float uv) -> float {
                gv = fminf(bf16_to_f(f_to_bf16(gv)), 10.0f);
                uv = fminf(fmaxf(bf16_to_f(f_to_bf16(uv)), -10.0f), 10.0f);
                return bf16_to_f(f_to_bf16((gv / (1.0f + expf(-gv))) * uv));
            };
            if (r0 < mvalid) {
                hsm[r0 * 64 + col0]     = do_act(acc[0][i][j][0], acc[1][i][j][0]);
                hsm[r0 * 64 + col0 + 1] = do_act(acc[0][i][j][1], acc[1][i][j][1]);
            }
            if (r1 < mvalid) {
                hsm[r1 * 64 + col0]     = do_act(acc[0][i][j][2], acc[1][i][j][2]);
                hsm[r1 * 64 + col0 + 1] = do_act(acc[0][i][j][3], acc[1][i][j][3]);
            }
        }
    }
    __syncthreads();

    const int NB = N >> 5;
    for (int blk = warp; blk < mvalid * 2; blk += 8) {
        const int r = blk >> 1, bg = blk & 1;
        const int gr = m0 + r;
        const float v = hsm[r * 64 + bg * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const int e_sc = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        q_out[(size_t)gr * N + n0 + bg * 32 + lane] =
            f_to_e4m3(fminf(fabsf(v) * pow2i(-e_sc), 448.0f), signbit(v));
        if (lane == 0) s_out[(size_t)gr * NB + (n0 >> 5) + bg] = (uint8_t)(e_sc + 127);
    }
}

// ============================================================================
// PART 4: Fast BF16 Prefill GEMM v3 (BM=128, BN=64, BK=64, 3-stage cp.async + ldmatrix!)
// Replaces v1 bf16_gemm_sm120 for moe_router, comp_wkv, comp_wgate, ix_wk, ix_wp, l20_pub!
// ============================================================================

namespace bf16_v3 {
    template <int STAGES_>
    struct Bf16V3Cfg {
        static constexpr int BM = 128, BN = 64, BK = 64, WGM = 4, WGN = 2, STAGES = STAGES_;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int A_BYTES = BM * BK * 2;     // 16384B
        static constexpr int B_BYTES = BN * BK * 2;     // 8192B
        static constexpr int STAGE = A_BYTES + B_BYTES; // 24576B
        static constexpr int SMEM = STAGES * STAGE;     // 49152B (S=2) or 73728B (S=3)
    };
    static constexpr int BM = 128, BN = 64, BK = 64, WGM = 4, WGN = 2, STAGES = 3;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8; // 32, 32 -> MT=2, NT=4
    static constexpr int A_BYTES = BM * BK * 2; // 16384B
    static constexpr int B_BYTES = BN * BK * 2; // 8192B
    static constexpr int STAGE = A_BYTES + B_BYTES; // 24576B
    static constexpr int SMEM = STAGES * STAGE;     // 73728B (72 KiB)
    __device__ __forceinline__ int swz8(int r, int c8) { return c8 ^ (r & 7); }
}

template <int STAGES = 3>
__global__ __launch_bounds__(256) void bf16_gemm_v3(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
        uint16_t* __restrict__ out_bf16, float* __restrict__ out_f32,
        int M, int N, int K) {
    using namespace bf16_v3;
    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / WGN, wn = warp % WGN;

    extern __shared__ __align__(128) char smem[];
    float acc[MT][NT][4] = {};

    auto load_stage = [&](char* st, int k0) {
        uint16_t* sA = reinterpret_cast<uint16_t*>(st);
        uint16_t* sB = reinterpret_cast<uint16_t*>(st + A_BYTES);
        #pragma unroll
        for (int idx = tid; idx < BM * (BK / 8); idx += 256) {
            int r = idx >> 3, c8 = idx & 7, gr = m0 + r;
            bool ok = (gr < M);
            cp16(sA + r * BK + swz8(r, c8) * 8,
                 X + (size_t)(ok ? gr : 0) * K + k0 + c8 * 8, ok);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * (BK / 8); idx += 256) {
            int r = idx >> 3, c8 = idx & 7, gn = n0 + r;
            bool ok = (gn < N);
            cp16(sB + r * BK + swz8(r, c8) * 8,
                 W + (size_t)(ok ? gn : 0) * K + k0 + c8 * 8, ok);
        }
    };

    const int nst = K / BK; // always >= 8 (K=512 or 5120)
    if constexpr (STAGES == 3) {
        load_stage(smem + 0 * STAGE, 0); cp_commit();
        load_stage(smem + 1 * STAGE, BK); cp_commit();
    } else {
        load_stage(smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;

    const int lm_a_r = lane & 15;
    const int lm_a_c = (lane >> 4);
    const int lm_b_r = ((lane >> 4) << 3) + (lane & 7);
    const int lm_b_c = (lane >> 3) & 1;

    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(smem + nxt_buf * STAGE, (st + 2) * BK); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(smem + ((st + 1) & 1) * STAGE, (st + 1) * BK); cp_commit(); }
        }

        const int buf_idx = (STAGES == 3) ? cur_buf : (st & 1);
        const uint16_t* sA = reinterpret_cast<const uint16_t*>(smem + buf_idx * STAGE);
        const uint16_t* sB = reinterpret_cast<const uint16_t*>(smem + buf_idx * STAGE + A_BYTES);

        #pragma unroll
        for (int kk8 = 0; kk8 < 8; kk8 += 2) {
            uint32_t af[MT][4];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                int ar = wm * WM + i * 16 + lm_a_r;
                int ac = swz8(ar, kk8 + lm_a_c);
                ldmatrix_x4(af[i][0], af[i][1], af[i][2], af[i][3], sA + ar * BK + ac * 8);
            }
            #pragma unroll
            for (int jp = 0; jp < NT; jp += 2) {
                int br = wn * WN + jp * 8 + lm_b_r;
                int bc = swz8(br, kk8 + lm_b_c);
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, sB + br * BK + bc * 8);
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    mma_bf16_16x8x16(acc[i][jp][0], acc[i][jp][1], acc[i][jp][2], acc[i][jp][3],
                                     af[i][0], af[i][1], af[i][2], af[i][3], b00, b01);
                    mma_bf16_16x8x16(acc[i][jp + 1][0], acc[i][jp + 1][1], acc[i][jp + 1][2], acc[i][jp + 1][3],
                                     af[i][0], af[i][1], af[i][2], af[i][3], b10, b11);
                }
            }
        }
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        int r0 = m0 + wm * WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            int c0 = n0 + wn * WN + j * 8 + 2 * t;
            if (c0 + 1 < N) {
                if (r0 < M) {
                    if (out_f32) *reinterpret_cast<float2*>(&out_f32[(size_t)r0 * N + c0]) = make_float2(acc[i][j][0], acc[i][j][1]);
                    else *reinterpret_cast<uint32_t*>(&out_bf16[(size_t)r0 * N + c0]) =
                        (uint32_t)f_to_bf16(acc[i][j][0]) | ((uint32_t)f_to_bf16(acc[i][j][1]) << 16);
                }
                if (r1 < M) {
                    if (out_f32) *reinterpret_cast<float2*>(&out_f32[(size_t)r1 * N + c0]) = make_float2(acc[i][j][2], acc[i][j][3]);
                    else *reinterpret_cast<uint32_t*>(&out_bf16[(size_t)r1 * N + c0]) =
                        (uint32_t)f_to_bf16(acc[i][j][2]) | ((uint32_t)f_to_bf16(acc[i][j][3]) << 16);
                }
            }
        }
    }
}

// ============================================================================
// PART 5: CSA2 Prefill v4 Candidates (cp.async + ldmatrix_x2 K + ldmatrix_x2_trans V!)
//   v4a: BK=32, 1-stage cp.async (38.5 KiB -> 2 blocks/SM occupancy!)
//   v4b: BK=32, 2-stage cp.async double-buffering (70.5 KiB -> overlaps KV gather!)
//   v4c: BK=64, 1-stage cp.async + ldmatrix_x4 K (0-diff bit-exact to v3!)
// ============================================================================

static constexpr int CSA2_V4A_SMEM = 32 * 512 * 2; // 32768 B (allows 2 blocks/SM!)
static constexpr int CSA2_V4B_SMEM = 2 * 32 * 512 * 2; // 65536 B (2-stage double-buffered!)
static constexpr int CSA2_V4C_SMEM = 64 * 512 * 2; // 65536 B

// Helper for fused CSA2 epilogue (exact BF16 round-trip + grouped FP8 quant)
__device__ __forceinline__ void csa2_epilogue_quant(
        const float acc[16][4], const float* head_af, const float* head_den,
        const float* CS, int32_t mpos,
        uint8_t* OQ_Q, uint8_t* OQ_S,
        uint32_t row, uint32_t rows, uint32_t headbase, uint32_t sg, uint32_t g, uint32_t t4,
        uint32_t h_blk = 0u) {
    const float* cs = CS + (size_t)mpos * 64;
    const uint32_t d_warp = sg * 128u;
    #pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
        const uint32_t local_h = headbase + g + r * 8u;
        const uint32_t global_h = h_blk + local_h;
        const float inv = head_af[local_h] / head_den[local_h];
        const uint32_t gi = global_h >> 3, lh = global_h & 7u;
        uint8_t* q_h = OQ_Q + ((size_t)gi * rows + row) * 4096u + (size_t)lh * 512u;
        uint8_t* s_h = OQ_S + ((size_t)gi * rows + row) * 128u  + (size_t)lh * 16u;
        #pragma unroll
        for (uint32_t fb = 0; fb < 4; ++fb) {
            float vx[4], vy[4];
            float amax = 0.0f;
            #pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t j = fb * 4u + u;
                const uint32_t d = d_warp + j * 8u + t4 * 2u;
                float a = acc[j][r * 2] * inv;
                float b = acc[j][r * 2 + 1] * inv;
                if (d >= 448) {
                    const uint32_t pr = (d - 448) >> 1;
                    const float c = cs[pr], sn = cs[32 + pr];
                    float nx = fmaf(a, c, b * sn);
                    float ny = fmaf(b, c, -(a * sn));
                    a = nx; b = ny;
                }
                vx[u] = bf16_to_f(f_to_bf16(a));
                vy[u] = bf16_to_f(f_to_bf16(b));
                amax = fmaxf(amax, fmaxf(fabsf(vx[u]), fabsf(vy[u])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const int exp_s = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float up = pow2i(-exp_s);
            #pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const uint32_t d = d_warp + (fb * 4u + u) * 8u + t4 * 2u;
                uint8_t q0 = f_to_e4m3(fminf(fabsf(vx[u]) * up, 448.0f), signbit(vx[u]));
                uint8_t q1 = f_to_e4m3(fminf(fabsf(vy[u]) * up, 448.0f), signbit(vy[u]));
                *reinterpret_cast<uint16_t*>(q_h + d) = (uint16_t)q0 | ((uint16_t)q1 << 8);
            }
            if (t4 == 0) s_h[sg * 4u + fb] = (uint8_t)(exp_s + 127);
        }
    }
}

// v4a: BK=32, 1-stage cp.async, 2 blocks/SM!
__global__ __launch_bounds__(256, 2) void csa2_prefill_tc_v4a_quant(
        const uint16_t* __restrict__ Q, const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ C, const int32_t* __restrict__ I,
        const int32_t* __restrict__ pos_arr, const float* __restrict__ SK,
        const float* __restrict__ CS, uint8_t* __restrict__ OQ_Q, uint8_t* __restrict__ OQ_S,
        uint32_t rows, uint32_t heads, uint32_t nw, int32_t chunk_start, bool is_comp, float scale) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, t4 = lane & 3;
    const uint32_t hg = warp >> 2, sg = warp & 3;
    const uint32_t headbase = hg * 16u;
    const int32_t mpos = pos_arr[row];

    extern __shared__ __align__(128) uint16_t sKV[]; // [32][512] = 32 KiB
    __shared__ float partial[32][32];
    __shared__ uint16_t P_tile[32][32];
    __shared__ float maxima[32], denom[32], factor[32], head_af[32], head_den[32];
    __shared__ int32_t keys_tile[32];

    if (tid < 32) { maxima[tid] = -INFINITY; denom[tid] = 0.0f; }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int32_t w_lo = max(mpos - 127, 0);
    const int32_t w_cnt = mpos - w_lo + 1;
    const uint32_t total_steps = is_comp ? ((uint32_t)w_cnt + 512u) : (uint32_t)w_cnt;
    const uint32_t ntiles = (total_steps + 31u) >> 5;
    const uint16_t* Qrow = Q + (size_t)row * heads * 512;
    const int32_t* Irow = is_comp ? (I + (size_t)row * 512) : nullptr;
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g) * 512);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g + 8) * 512);

    const uint32_t lm_k_r = sg * 8u + (lane & 7u);
    const uint32_t lm_k_c = (lane >> 3) & 1u;
    const uint32_t d8_warp = sg * 16u;
    const uint32_t lm_v_r = lane & 15u;

    for (uint32_t tile = 0; tile < ntiles; ++tile) {
        const uint32_t k0_base = tile * 32u;
        if (tid < 32) {
            uint32_t st = k0_base + tid;
            int32_t kind = -1;
            if (st < (uint32_t)w_cnt) kind = (int32_t)st;
            else if (is_comp) {
                uint32_t ci = st - (uint32_t)w_cnt;
                if (ci < 512u) { int32_t id = Irow[ci]; if (id >= 0) kind = 1000000 + id; }
            }
            keys_tile[tid] = kind;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t idx = tid; idx < 32u * 64u; idx += 256u) {
            const uint32_t kr = idx >> 6, c8 = idx & 63u;
            const int32_t kind = keys_tile[kr];
            const bool ok = (kind >= 0);
            const uint16_t* src = ok
                ? ((kind < 1000000) ? (W + (size_t)(127 + (w_lo + kind) - chunk_start) * 512)
                                    : (C + (size_t)(kind - 1000000) * 512))
                : W;
            const uint32_t sc8 = c8 ^ (kr & 7u);
            cp16(sKV + kr * 512 + sc8 * 8u, src + c8 * 8u, ok);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // QK: each sg computes 8 keys using ldmatrix_x2!
        {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll 8
            for (uint32_t d = 0; d < 512; d += 16) {
                const uint32_t d2 = d >> 1, d8 = d >> 3;
                uint32_t a0 = qp0[d2 + t4], a1 = qp1[d2 + t4];
                uint32_t a2 = qp0[d2 + t4 + 4], a3 = qp1[d2 + t4 + 4];
                uint32_t b0, b1;
                const uint32_t sc8 = (d8 + lm_k_c) ^ (lm_k_r & 7u);
                ldmatrix_x2(b0, b1, sKV + lm_k_r * 512 + sc8 * 8u);
                mma_bf16_16x8x16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t kbase = sg * 8u;
            partial[headbase + g][kbase + t4 * 2]         = s0;
            partial[headbase + g][kbase + t4 * 2 + 1]     = s1;
            partial[headbase + g + 8][kbase + t4 * 2]     = s2;
            partial[headbase + g + 8][kbase + t4 * 2 + 1] = s3;
        }
        __syncthreads();

        for (uint32_t hh = warp; hh < 32; hh += 8) {
            const float v = (keys_tile[lane] != -1) ? (partial[hh][lane] * scale) : -INFINITY;
            float tmax = warp_max(v);
            float old_m = maxima[hh];
            float new_m = fmaxf(old_m, tmax);
            float f_old = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float p = (keys_tile[lane] != -1) ? expf(v - new_m) : 0.0f;
            P_tile[hh][lane] = f_to_bf16(p);
            float psum = warp_sum(p);
            if (lane == 0) {
                maxima[hh] = new_m;
                denom[hh] = denom[hh] * f_old + psum;
                factor[hh] = f_old;
            }
        }
        __syncthreads();

        {
            const float f_lo = factor[headbase + g], f_hi = factor[headbase + g + 8];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= f_lo; acc[j][1] *= f_lo;
                acc[j][2] *= f_hi; acc[j][3] *= f_hi;
            }
            #pragma unroll
            for (uint32_t kk = 0; kk < 32; kk += 16) {
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g][kk]);
                const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g + 8][kk]);
                const uint32_t a0 = pr0[t4], a1 = pr1[t4], a2 = pr0[t4 + 4], a3 = pr1[t4 + 4];
                const uint32_t kr = kk + lm_v_r;
                const uint32_t swz_mask = kr & 7u;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t c8 = (d8_warp + j) ^ swz_mask;
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, sKV + kr * 512 + c8 * 8u);
                    mma_bf16_16x8x16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        const float mh = maxima[tid], sk = SK[tid];
        const float top = fmaxf(sk, mh);
        const float af = expf(mh - top), se = expf(sk - top);
        head_af[tid] = af;
        head_den[tid] = fmaf(denom[tid], af, se);
    }
    __syncthreads();
    csa2_epilogue_quant(acc, head_af, head_den, CS, mpos, OQ_Q, OQ_S, row, rows, headbase, sg, g, t4);
}

// v4b: BK=32, 2-stage cp.async double-buffering (overlaps KV gather behind QK+Softmax+PV!)
__global__ __launch_bounds__(256) void csa2_prefill_tc_v4b_quant(
        const uint16_t* __restrict__ Q, const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ C, const int32_t* __restrict__ I,
        const int32_t* __restrict__ pos_arr, const float* __restrict__ SK,
        const float* __restrict__ CS, uint8_t* __restrict__ OQ_Q, uint8_t* __restrict__ OQ_S,
        uint32_t rows, uint32_t heads, uint32_t nw, int32_t chunk_start, bool is_comp, float scale) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, t4 = lane & 3;
    const uint32_t hg = warp >> 2, sg = warp & 3;
    const uint32_t headbase = hg * 16u;
    const int32_t mpos = pos_arr[row];

    extern __shared__ __align__(128) uint16_t sKV_all[]; // [2][32][512] = 64 KiB
    __shared__ float partial[32][32];
    __shared__ uint16_t P_tile[32][32];
    __shared__ float maxima[32], denom[32], factor[32], head_af[32], head_den[32];
    __shared__ int32_t keys_tile[2][32];

    if (tid < 32) { maxima[tid] = -INFINITY; denom[tid] = 0.0f; }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int32_t w_lo = max(mpos - 127, 0);
    const int32_t w_cnt = mpos - w_lo + 1;
    const uint32_t total_steps = is_comp ? ((uint32_t)w_cnt + 512u) : (uint32_t)w_cnt;
    const uint32_t ntiles = (total_steps + 31u) >> 5;
    const uint16_t* Qrow = Q + (size_t)row * heads * 512;
    const int32_t* Irow = is_comp ? (I + (size_t)row * 512) : nullptr;
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g) * 512);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g + 8) * 512);

    const uint32_t lm_k_r = sg * 8u + (lane & 7u);
    const uint32_t lm_k_c = (lane >> 3) & 1u;
    const uint32_t d8_warp = sg * 16u;
    const uint32_t lm_v_r = lane & 15u;

    auto issue_tile = [&](uint32_t tile, int buf) {
        const uint32_t k0_base = tile * 32u;
        if (tid < 32) {
            uint32_t st = k0_base + tid;
            int32_t kind = -1;
            if (st < (uint32_t)w_cnt) kind = (int32_t)st;
            else if (is_comp) {
                uint32_t ci = st - (uint32_t)w_cnt;
                if (ci < 512u) { int32_t id = Irow[ci]; if (id >= 0) kind = 1000000 + id; }
            }
            keys_tile[buf][tid] = kind;
        }
        __syncthreads();
        uint16_t* sKV = sKV_all + (size_t)buf * (32u * 512u);
        #pragma unroll
        for (uint32_t idx = tid; idx < 32u * 64u; idx += 256u) {
            const uint32_t kr = idx >> 6, c8 = idx & 63u;
            const int32_t kind = keys_tile[buf][kr];
            const bool ok = (kind >= 0);
            const uint16_t* src = ok
                ? ((kind < 1000000) ? (W + (size_t)(127 + (w_lo + kind) - chunk_start) * 512)
                                    : (C + (size_t)(kind - 1000000) * 512))
                : W;
            const uint32_t sc8 = c8 ^ (kr & 7u);
            cp16(sKV + kr * 512 + sc8 * 8u, src + c8 * 8u, ok);
        }
        cp_commit();
    };

    if (ntiles > 0) issue_tile(0, 0);
    for (uint32_t tile = 0; tile < ntiles; ++tile) {
        const int cur = tile & 1;
        cp_wait<0>();
        __syncthreads();
        if (tile + 1 < ntiles) issue_tile(tile + 1, cur ^ 1);
        const uint16_t* sKV = sKV_all + (size_t)cur * (32u * 512u);

        {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll 8
            for (uint32_t d = 0; d < 512; d += 16) {
                const uint32_t d2 = d >> 1, d8 = d >> 3;
                uint32_t a0 = qp0[d2 + t4], a1 = qp1[d2 + t4];
                uint32_t a2 = qp0[d2 + t4 + 4], a3 = qp1[d2 + t4 + 4];
                uint32_t b0, b1;
                const uint32_t sc8 = (d8 + lm_k_c) ^ (lm_k_r & 7u);
                ldmatrix_x2(b0, b1, sKV + lm_k_r * 512 + sc8 * 8u);
                mma_bf16_16x8x16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t kbase = sg * 8u;
            partial[headbase + g][kbase + t4 * 2]         = s0;
            partial[headbase + g][kbase + t4 * 2 + 1]     = s1;
            partial[headbase + g + 8][kbase + t4 * 2]     = s2;
            partial[headbase + g + 8][kbase + t4 * 2 + 1] = s3;
        }
        __syncthreads();

        for (uint32_t hh = warp; hh < 32; hh += 8) {
            const int32_t kd = keys_tile[cur][lane];
            const float v = (kd != -1) ? (partial[hh][lane] * scale) : -INFINITY;
            float tmax = warp_max(v);
            float old_m = maxima[hh];
            float new_m = fmaxf(old_m, tmax);
            float f_old = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float p = (kd != -1) ? expf(v - new_m) : 0.0f;
            P_tile[hh][lane] = f_to_bf16(p);
            float psum = warp_sum(p);
            if (lane == 0) {
                maxima[hh] = new_m;
                denom[hh] = denom[hh] * f_old + psum;
                factor[hh] = f_old;
            }
        }
        __syncthreads();

        {
            const float f_lo = factor[headbase + g], f_hi = factor[headbase + g + 8];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= f_lo; acc[j][1] *= f_lo;
                acc[j][2] *= f_hi; acc[j][3] *= f_hi;
            }
            #pragma unroll
            for (uint32_t kk = 0; kk < 32; kk += 16) {
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g][kk]);
                const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g + 8][kk]);
                const uint32_t a0 = pr0[t4], a1 = pr1[t4], a2 = pr0[t4 + 4], a3 = pr1[t4 + 4];
                const uint32_t kr = kk + lm_v_r;
                const uint32_t swz_mask = kr & 7u;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t c8 = (d8_warp + j) ^ swz_mask;
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, sKV + kr * 512 + c8 * 8u);
                    mma_bf16_16x8x16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (tid < 32) {
        const float mh = maxima[tid], sk = SK[tid];
        const float top = fmaxf(sk, mh);
        const float af = expf(mh - top), se = expf(sk - top);
        head_af[tid] = af;
        head_den[tid] = fmaf(denom[tid], af, se);
    }
    __syncthreads();
    csa2_epilogue_quant(acc, head_af, head_den, CS, mpos, OQ_Q, OQ_S, row, rows, headbase, sg, g, t4);
}

// v4c: BK=64, 1-stage cp.async + ldmatrix_x4 K (0-diff bit-exact to v3!)
__global__ __launch_bounds__(256) void csa2_prefill_tc_v4c_quant(
        const uint16_t* __restrict__ Q, const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ C, const int32_t* __restrict__ I,
        const int32_t* __restrict__ pos_arr, const float* __restrict__ SK,
        const float* __restrict__ CS, uint8_t* __restrict__ OQ_Q, uint8_t* __restrict__ OQ_S,
        uint32_t rows, uint32_t heads, uint32_t nw, int32_t chunk_start, bool is_comp, float scale) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, t4 = lane & 3;
    const uint32_t hg = warp >> 2, sg = warp & 3;
    const uint32_t headbase = hg * 16u;
    const int32_t mpos = pos_arr[row];

    extern __shared__ __align__(128) uint16_t sKV[];
    __shared__ float partial[32][64];
    __shared__ uint16_t P_tile[32][64];
    __shared__ float maxima[32], denom[32], factor[32], head_af[32], head_den[32];
    __shared__ int32_t keys_tile[64];

    if (tid < 32) { maxima[tid] = -INFINITY; denom[tid] = 0.0f; }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int32_t w_lo = max(mpos - 127, 0);
    const int32_t w_cnt = mpos - w_lo + 1;
    const uint32_t total_steps = is_comp ? ((uint32_t)w_cnt + 512u) : (uint32_t)w_cnt;
    const uint32_t ntiles = (total_steps + 63u) >> 6;
    const uint16_t* Qrow = Q + (size_t)row * heads * 512;
    const int32_t* Irow = is_comp ? (I + (size_t)row * 512) : nullptr;
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g) * 512);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(headbase + g + 8) * 512);

    const uint32_t lm_k_r = sg * 16u + ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t lm_k_c = (lane >> 3) & 1u;
    const uint32_t d8_warp = sg * 16u;
    const uint32_t lm_v_r = lane & 15u;

    for (uint32_t tile = 0; tile < ntiles; ++tile) {
        const uint32_t k0_base = tile * 64u;
        if (tid < 64) {
            uint32_t st = k0_base + tid;
            int32_t kind = -1;
            if (st < (uint32_t)w_cnt) kind = (int32_t)st;
            else if (is_comp) {
                uint32_t ci = st - (uint32_t)w_cnt;
                if (ci < 512u) { int32_t id = Irow[ci]; if (id >= 0) kind = 1000000 + id; }
            }
            keys_tile[tid] = kind;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
            const uint32_t kr = idx >> 6, c8 = idx & 63u;
            const int32_t kind = keys_tile[kr];
            const bool ok = (kind >= 0);
            const uint16_t* src = ok
                ? ((kind < 1000000) ? (W + (size_t)(127 + (w_lo + kind) - chunk_start) * 512)
                                    : (C + (size_t)(kind - 1000000) * 512))
                : W;
            const uint32_t sc8 = c8 ^ (kr & 7u);
            cp16(sKV + kr * 512 + sc8 * 8u, src + c8 * 8u, ok);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        {
            float s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
            #pragma unroll 8
            for (uint32_t d = 0; d < 512; d += 16) {
                const uint32_t d2 = d >> 1, d8 = d >> 3;
                uint32_t a0 = qp0[d2 + t4], a1 = qp1[d2 + t4];
                uint32_t a2 = qp0[d2 + t4 + 4], a3 = qp1[d2 + t4 + 4];
                uint32_t b00, b01, b10, b11;
                const uint32_t sc8 = (d8 + lm_k_c) ^ (lm_k_r & 7u);
                ldmatrix_x4(b00, b01, b10, b11, sKV + lm_k_r * 512 + sc8 * 8u);
                mma_bf16_16x8x16(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
                mma_bf16_16x8x16(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
            }
            const uint32_t kbase = sg * 16u;
            partial[headbase + g][kbase + t4 * 2]             = s00;
            partial[headbase + g][kbase + t4 * 2 + 1]         = s01;
            partial[headbase + g + 8][kbase + t4 * 2]         = s02;
            partial[headbase + g + 8][kbase + t4 * 2 + 1]     = s03;
            partial[headbase + g][kbase + 8 + t4 * 2]         = s10;
            partial[headbase + g][kbase + 8 + t4 * 2 + 1]     = s11;
            partial[headbase + g + 8][kbase + 8 + t4 * 2]     = s12;
            partial[headbase + g + 8][kbase + 8 + t4 * 2 + 1] = s13;
        }
        __syncthreads();

        for (uint32_t hh = warp; hh < 32; hh += 8) {
            const uint32_t k0 = lane * 2, k1 = lane * 2 + 1;
            const float v0 = (keys_tile[k0] != -1) ? (partial[hh][k0] * scale) : -INFINITY;
            const float v1 = (keys_tile[k1] != -1) ? (partial[hh][k1] * scale) : -INFINITY;
            float tmax = warp_max(fmaxf(v0, v1));
            float old_m = maxima[hh];
            float new_m = fmaxf(old_m, tmax);
            float f_old = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float p0 = (keys_tile[k0] != -1) ? expf(v0 - new_m) : 0.0f;
            float p1 = (keys_tile[k1] != -1) ? expf(v1 - new_m) : 0.0f;
            P_tile[hh][k0] = f_to_bf16(p0);
            P_tile[hh][k1] = f_to_bf16(p1);
            float psum = warp_sum(p0 + p1);
            if (lane == 0) {
                maxima[hh] = new_m;
                denom[hh] = denom[hh] * f_old + psum;
                factor[hh] = f_old;
            }
        }
        __syncthreads();

        {
            const float f_lo = factor[headbase + g], f_hi = factor[headbase + g + 8];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= f_lo; acc[j][1] *= f_lo;
                acc[j][2] *= f_hi; acc[j][3] *= f_hi;
            }
            #pragma unroll
            for (uint32_t kk = 0; kk < 64; kk += 16) {
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g][kk]);
                const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g + 8][kk]);
                const uint32_t a0 = pr0[t4], a1 = pr1[t4], a2 = pr0[t4 + 4], a3 = pr1[t4 + 4];
                const uint32_t kr = kk + lm_v_r;
                const uint32_t swz_mask = kr & 7u;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t c8 = (d8_warp + j) ^ swz_mask;
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, sKV + kr * 512 + c8 * 8u);
                    mma_bf16_16x8x16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        const float mh = maxima[tid], sk = SK[tid];
        const float top = fmaxf(sk, mh);
        const float af = expf(mh - top), se = expf(sk - top);
        head_af[tid] = af;
        head_den[tid] = fmaf(denom[tid], af, se);
    }
    __syncthreads();
    csa2_epilogue_quant(acc, head_af, head_den, CS, mpos, OQ_Q, OQ_S, row, rows, headbase, sg, g, t4);
}

// v5_qreg: BK=64, Q HELD 100% IN REGISTERS across sg=0..3 (10x fewer Q reads, C stays hot in L2!)
// Each sg owns d = sg*128..sg*128+127 (only 32 uint32_t regs/thread for 16 heads x 128 dims!).
// Uses ldmatrix_x4 for K and ldmatrix_x2_trans for V!
static constexpr int CSA2_V5_SMEM = 64 * 512 * 2; // 65536 B
__global__ __launch_bounds__(256) void csa2_prefill_tc_v5_qreg_quant(
        const uint16_t* __restrict__ Q, const uint16_t* __restrict__ W,
        const uint16_t* __restrict__ C, const int32_t* __restrict__ I,
        const int32_t* __restrict__ pos_arr, const float* __restrict__ SK,
        const float* __restrict__ CS, uint8_t* __restrict__ OQ_Q, uint8_t* __restrict__ OQ_S,
        uint32_t rows, uint32_t heads, uint32_t nw, int32_t chunk_start, bool is_comp, float scale) {
    const uint32_t row = blockIdx.x;
    const uint32_t h_blk = blockIdx.y * 32u;
    if (row >= rows || h_blk >= heads) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t g = lane >> 2, t4 = lane & 3;
    const uint32_t hg = warp >> 2, sg = warp & 3;
    const uint32_t headbase = hg * 16u;
    const int32_t mpos = pos_arr[row];

    extern __shared__ __align__(128) uint16_t sKV[]; // [64][512] = 64 KiB
    __shared__ float partial[4][32][32]; // [sg][head][32-key half] = 16 KiB!
    __shared__ uint16_t P_tile[32][64];  // 4 KiB
    __shared__ float maxima[32], denom[32], factor[32], head_af[32], head_den[32];
    __shared__ int32_t keys_tile[64];

    if (tid < 32) { maxima[tid] = -INFINITY; denom[tid] = 0.0f; }

    // Preload Q slice [16 heads x 128 dims] into 32 uint32_t registers ONCE for the entire row!
    const uint16_t* Qrow = Q + (size_t)row * heads * 512;
    const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(h_blk + headbase + g) * 512 + sg * 128u);
    const uint32_t* qp1 = reinterpret_cast<const uint32_t*>(Qrow + (size_t)(h_blk + headbase + g + 8) * 512 + sg * 128u);
    uint32_t qreg[8][4];
    #pragma unroll
    for (uint32_t di = 0; di < 8; ++di) {
        const uint32_t d2 = di * 8u;
        qreg[di][0] = qp0[d2 + t4];
        qreg[di][1] = qp1[d2 + t4];
        qreg[di][2] = qp0[d2 + t4 + 4];
        qreg[di][3] = qp1[d2 + t4 + 4];
    }

    float acc[16][4];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const int32_t w_lo = max(mpos - 127, 0);
    const int32_t w_cnt = mpos - w_lo + 1;
    const uint32_t total_steps = is_comp ? ((uint32_t)w_cnt + 512u) : (uint32_t)w_cnt;
    const uint32_t ntiles = (total_steps + 63u) >> 6;
    const int32_t* Irow = is_comp ? (I + (size_t)row * 512) : nullptr;

    const uint32_t d8_warp = sg * 16u;
    const uint32_t lm_k_sub = ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t lm_k_c = (lane >> 3) & 1u;
    const uint32_t lm_v_r = lane & 15u;

    for (uint32_t tile = 0; tile < ntiles; ++tile) {
        const uint32_t k0_base = tile * 64u;
        if (tid < 64) {
            uint32_t st = k0_base + tid;
            int32_t kind = -1;
            if (st < (uint32_t)w_cnt) kind = (int32_t)st;
            else if (is_comp) {
                uint32_t ci = st - (uint32_t)w_cnt;
                if (ci < 512u) { int32_t id = Irow[ci]; if (id >= 0) kind = 1000000 + id; }
            }
            keys_tile[tid] = kind;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t idx = tid; idx < 64u * 64u; idx += 256u) {
            const uint32_t kr = idx >> 6, c8 = idx & 63u;
            const int32_t kind = keys_tile[kr];
            const bool ok = (kind >= 0);
            const uint16_t* src = ok
                ? ((kind < 1000000) ? (W + (size_t)(127 + (w_lo + kind) - chunk_start) * 512)
                                    : (C + (size_t)(kind - 1000000) * 512))
                : W;
            const uint32_t sc8 = c8 ^ (kr & 7u);
            cp16(sKV + kr * 512 + sc8 * 8u, src + c8 * 8u, ok);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // QK in two 32-key halves (reuses 16 KiB partial[4][32][32], ZERO Q memory reads!)
        float p_lo[4][4] = {}, p_hi[4][4] = {};
        #pragma unroll
        for (uint32_t di = 0; di < 8; ++di) {
            const uint32_t d8 = d8_warp + di * 2u;
            const uint32_t a0 = qreg[di][0], a1 = qreg[di][1], a2 = qreg[di][2], a3 = qreg[di][3];
            #pragma unroll
            for (uint32_t kp = 0; kp < 2; ++kp) {
                uint32_t kr = kp * 16u + lm_k_sub;
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, sKV + kr * 512 + ((d8 + lm_k_c) ^ (kr & 7u)) * 8u);
                mma_bf16_16x8x16(p_lo[kp * 2][0],     p_lo[kp * 2][1],     p_lo[kp * 2][2],     p_lo[kp * 2][3],     a0, a1, a2, a3, b00, b01);
                mma_bf16_16x8x16(p_lo[kp * 2 + 1][0], p_lo[kp * 2 + 1][1], p_lo[kp * 2 + 1][2], p_lo[kp * 2 + 1][3], a0, a1, a2, a3, b10, b11);
            }
            #pragma unroll
            for (uint32_t kp = 0; kp < 2; ++kp) {
                uint32_t kr = 32u + kp * 16u + lm_k_sub;
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, sKV + kr * 512 + ((d8 + lm_k_c) ^ (kr & 7u)) * 8u);
                mma_bf16_16x8x16(p_hi[kp * 2][0],     p_hi[kp * 2][1],     p_hi[kp * 2][2],     p_hi[kp * 2][3],     a0, a1, a2, a3, b00, b01);
                mma_bf16_16x8x16(p_hi[kp * 2 + 1][0], p_hi[kp * 2 + 1][1], p_hi[kp * 2 + 1][2], p_hi[kp * 2 + 1][3], a0, a1, a2, a3, b10, b11);
            }
        }
        // Reduce first 32 keys into partial[0..3]
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            partial[sg][headbase + g][kt * 8 + t4 * 2]         = p_lo[kt][0];
            partial[sg][headbase + g][kt * 8 + t4 * 2 + 1]     = p_lo[kt][1];
            partial[sg][headbase + g + 8][kt * 8 + t4 * 2]     = p_lo[kt][2];
            partial[sg][headbase + g + 8][kt * 8 + t4 * 2 + 1] = p_lo[kt][3];
        }
        __syncthreads();
        float v_lo_w[4];
        #pragma unroll
        for (uint32_t hi_w = 0; hi_w < 4; ++hi_w) {
            const uint32_t hh = warp + hi_w * 8u;
            const float sum0 = (partial[0][hh][lane] + partial[1][hh][lane]) + (partial[2][hh][lane] + partial[3][hh][lane]);
            v_lo_w[hi_w] = (keys_tile[lane] != -1) ? (sum0 * scale) : -INFINITY;
        }
        __syncthreads();
        // Reduce second 32 keys
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            partial[sg][headbase + g][kt * 8 + t4 * 2]         = p_hi[kt][0];
            partial[sg][headbase + g][kt * 8 + t4 * 2 + 1]     = p_hi[kt][1];
            partial[sg][headbase + g + 8][kt * 8 + t4 * 2]     = p_hi[kt][2];
            partial[sg][headbase + g + 8][kt * 8 + t4 * 2 + 1] = p_hi[kt][3];
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t hi_w = 0; hi_w < 4; ++hi_w) {
            const uint32_t hh = warp + hi_w * 8u;
            const float sum1 = (partial[0][hh][lane] + partial[1][hh][lane]) + (partial[2][hh][lane] + partial[3][hh][lane]);
            const float v0 = v_lo_w[hi_w];
            const float v1 = (keys_tile[32u + lane] != -1) ? (sum1 * scale) : -INFINITY;
            float tmax = warp_max(fmaxf(v0, v1));
            float old_m = maxima[hh];
            float new_m = fmaxf(old_m, tmax);
            float f_old = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float p0 = (keys_tile[lane] != -1) ? expf(v0 - new_m) : 0.0f;
            float p1 = (keys_tile[32u + lane] != -1) ? expf(v1 - new_m) : 0.0f;
            P_tile[hh][lane] = f_to_bf16(p0);
            P_tile[hh][32u + lane] = f_to_bf16(p1);
            float psum = warp_sum(p0 + p1);
            if (lane == 0) {
                maxima[hh] = new_m;
                denom[hh] = denom[hh] * f_old + psum;
                factor[hh] = f_old;
            }
        }
        __syncthreads();

        {
            const float f_lo = factor[headbase + g], f_hi = factor[headbase + g + 8];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= f_lo; acc[j][1] *= f_lo;
                acc[j][2] *= f_hi; acc[j][3] *= f_hi;
            }
            #pragma unroll
            for (uint32_t kk = 0; kk < 64; kk += 16) {
                const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g][kk]);
                const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(&P_tile[headbase + g + 8][kk]);
                const uint32_t a0 = pr0[t4], a1 = pr1[t4], a2 = pr0[t4 + 4], a3 = pr1[t4 + 4];
                const uint32_t kr = kk + lm_v_r;
                const uint32_t swz_mask = kr & 7u;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t c8 = (d8_warp + j) ^ swz_mask;
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, sKV + kr * 512 + c8 * 8u);
                    mma_bf16_16x8x16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        const float mh = maxima[tid], sk = SK[h_blk + tid];
        const float top = fmaxf(sk, mh);
        const float af = expf(mh - top), se = expf(sk - top);
        head_af[tid] = af;
        head_den[tid] = fmaf(denom[tid], af, se);
    }
    __syncthreads();
    csa2_epilogue_quant(acc, head_af, head_den, CS, mpos, OQ_Q, OQ_S, row, rows, headbase, sg, g, t4, h_blk);
}

// ============================================================================
// PART 6: Pre-Split BF16 Exact HC Mix v5 (BM=64, K_CHUNK=128, 2-stage cp.async, 2 blks/SM!)
//   + Vectorized hc_post_pre_rmsnorm_quant_v3, hc_pre_rmsnorm_quant_v3, act_quant_*_v3
// ============================================================================

static constexpr int HC_V5_SMEM = 2 * 2 * 2 * 24 * 128 * 2; // 49152 B (48 KiB -> 2 blocks/SM!)

__global__ __launch_bounds__(256, 2) void hc_mix_prefill_tc_v5(
        const uint16_t* __restrict__ X,
        const uint16_t* __restrict__ FN_HI, const uint16_t* __restrict__ FN_LO,
        const float* __restrict__ SCALE, const float* __restrict__ BASE,
        float* __restrict__ PRE, float* __restrict__ POST, float* __restrict__ COMB,
        uint32_t R, uint32_t dim, uint32_t iters, float eps, float hc_eps, float alpha) {
    const uint32_t blk_r0 = blockIdx.x * 64u;
    if (blk_r0 >= R) return;
    const uint32_t valid_r = min(64u, R - blk_r0);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint32_t ks = warp >> 2; // 0 or 1
    const uint32_t rg = warp & 3;  // 0..3 (16 rows each -> 64 rows/block!)
    const uint32_t lt = tid & 127u;
    const uint32_t k_half = dim >> 1; // 10240
    const uint32_t k_base = ks * k_half;

    const uint32_t r0 = blk_r0 + rg * 16u;
    const uint16_t* xp0 = X + (size_t)min(r0 + g,      R - 1u) * dim;
    const uint16_t* xp1 = X + (size_t)min(r0 + g + 8u, R - 1u) * dim;

    // 48 KiB dynamic SMEM: [2 stages][2 ksplits][2 hi/lo][24 rows][128 bf16]
    extern __shared__ __align__(128) uint16_t sFN[];
    auto sfn_ptr = [&](int stage, uint32_t ksplit, int hilo, uint32_t m) -> uint16_t* {
        return sFN + ((((size_t)stage * 2u + ksplit) * 2u + (size_t)hilo) * 24u + m) * 128u;
    };

    auto load_fn = [&](int stage, uint32_t k0) {
        const uint32_t gk = k_base + k0;
        // 128 threads load 24 * 16 = 384 chunks of 8 BF16s (3 cp16/thread for hi + 3 for lo!)
        #pragma unroll
        for (uint32_t idx = lt; idx < 24u * 16u; idx += 128u) {
            const uint32_t m = idx >> 4, c8 = idx & 15u;
            const uint32_t sc8 = c8 ^ (m & 7u);
            cp16(sfn_ptr(stage, ks, 0, m) + sc8 * 8u, FN_HI + (size_t)m * dim + gk + c8 * 8u, true);
            cp16(sfn_ptr(stage, ks, 1, m) + sc8 * 8u, FN_LO + (size_t)m * dim + gk + c8 * 8u, true);
        }
    };

    const uint32_t nst = k_half >> 7; // 10240 / 128 = 80 stages
    load_fn(0, 0);
    cp_commit();

    float d_hi[3][4] = {}, d_lo[3][4] = {};
    float ss0 = 0.0f, ss1 = 0.0f;
    const uint32_t lm_r = lane & 7u;
    const uint32_t lm_c = (lane >> 3) & 1u;

    for (uint32_t st = 0; st < nst; ++st) {
        cp_wait<0>();
        __syncthreads();
        if (st + 1 < nst) { load_fn((st + 1) & 1, (st + 1) << 7); cp_commit(); }
        const int cur = st & 1;
        const uint32_t gk = k_base + (st << 7);

        #pragma unroll
        for (uint32_t kk = 0; kk < 128u; kk += 16u) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(xp0 + gk + kk + t * 2);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(xp1 + gk + kk + t * 2);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(xp0 + gk + kk + 8 + t * 2);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(xp1 + gk + kk + 8 + t * 2);
            auto sq2 = [](uint32_t u) -> float {
                float f0 = bf16_to_f(u & 0xffffu), f1 = bf16_to_f(u >> 16);
                return fmaf(f0, f0, f1 * f1);
            };
            ss0 += sq2(a0) + sq2(a2);
            ss1 += sq2(a1) + sq2(a3);

            const uint32_t c8_base = kk >> 3;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const uint32_t m = (uint32_t)j * 8u + lm_r;
                const uint32_t sc8 = (c8_base + lm_c) ^ (m & 7u);
                uint32_t bh0, bh1, bl0, bl1;
                ldmatrix_x2(bh0, bh1, sfn_ptr(cur, ks, 0, m) + sc8 * 8u);
                ldmatrix_x2(bl0, bl1, sfn_ptr(cur, ks, 1, m) + sc8 * 8u);
                mma_bf16_16x8x16(d_hi[j][0], d_hi[j][1], d_hi[j][2], d_hi[j][3], a0, a1, a2, a3, bh0, bh1);
                mma_bf16_16x8x16(d_lo[j][0], d_lo[j][1], d_lo[j][2], d_lo[j][3], a0, a1, a2, a3, bl0, bl1);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 1);
    ss0 += __shfl_xor_sync(0xffffffffu, ss0, 2);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 1);
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, 2);

    // Reuse sFN (48 KiB) for sm[2][64][25] (12.8 KiB) -> ZERO extra SMEM!
    float* sm = reinterpret_cast<float*>(sFN);
    auto sm_at = [&](uint32_t k, uint32_t r, uint32_t m) -> float& { return sm[(k * 64u + r) * 25u + m]; };
    if (t == 0) { sm_at(ks, rg * 16 + g, 24) = ss0; sm_at(ks, rg * 16 + g + 8, 24) = ss1; }
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        sm_at(ks, rg * 16 + g,     j * 8 + 2 * t)     = d_hi[j][0] + d_lo[j][0];
        sm_at(ks, rg * 16 + g,     j * 8 + 2 * t + 1) = d_hi[j][1] + d_lo[j][1];
        sm_at(ks, rg * 16 + g + 8, j * 8 + 2 * t)     = d_hi[j][2] + d_lo[j][2];
        sm_at(ks, rg * 16 + g + 8, j * 8 + 2 * t + 1) = d_hi[j][3] + d_lo[j][3];
    }
    __syncthreads();

    if (tid < valid_r) {
        const uint32_t r = blk_r0 + tid;
        const float tot_ss = sm_at(0, tid, 24) + sm_at(1, tid, 24);
        const float inv = rsqrtf(tot_ss / (float)dim + eps);
        float mix[24];
        #pragma unroll
        for (int m = 0; m < 24; ++m) mix[m] = (sm_at(0, tid, m) + sm_at(1, tid, m)) * inv;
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

// HC Mix v5b: BM=16 (128 blocks at R=2048 -> fills all 188 SMs!), ZERO barriers in K-loop,
// reads pre-split FN_HI & FN_LO BF16 directly (0 runtime FP32->BF16 splits, half the FN traffic!)
__global__ __launch_bounds__(256) void hc_mix_prefill_tc_v5b(
        const uint16_t* __restrict__ X,
        const uint16_t* __restrict__ FN_HI, const uint16_t* __restrict__ FN_LO,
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
            const size_t foff = (size_t)(j * 8 + g) * dim + k0;
            const uint32_t bh0 = *reinterpret_cast<const uint32_t*>(FN_HI + foff + t * 2);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t*>(FN_HI + foff + 8 + t * 2);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t*>(FN_LO + foff + t * 2);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t*>(FN_LO + foff + 8 + t * 2);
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

// Vectorized 64-bit Fused Prefill hc_post + hc_pre + ffn_norm + act_quant_fp8!
// 256 threads = 32 groups of 8 threads; each 8-thread group owns 1 full 32-elem FP8 block (4 elems/thread via uint2!)
// Parameterized by runtime hidden dim H (supports any H multiple of 32 up to 8192).
__global__ __launch_bounds__(256) void hc_post_pre_rmsnorm_quant_v3(
        const uint16_t* __restrict__ B, const uint16_t* __restrict__ RES,
        const float* __restrict__ POST, const float* __restrict__ COMB,
        const float* __restrict__ PRE_FFN, const float* __restrict__ W_NORM,
        uint16_t* __restrict__ X1, uint16_t* __restrict__ HN,
        uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
        uint32_t R, float eps, uint32_t H) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t grp = tid >> 3;  // 0..31 (32 groups of 8 threads)
    const uint32_t sub = tid & 7u;  // 0..7 (each handles 4 elems = 32 elems/group!)
    const uint32_t H_blk = H >> 5;
    const uint32_t H4 = H << 2;
    const uint32_t n_pass = (H_blk + 31u) >> 5; // up to 8 passes (H <= 8192)
    const float* c = COMB + r * 16;
    const float po0 = POST[r * 4 + 0], po1 = POST[r * 4 + 1], po2 = POST[r * 4 + 2], po3 = POST[r * 4 + 3];
    const float pr0 = PRE_FFN[r * 4 + 0], pr1 = PRE_FFN[r * 4 + 1], pr2 = PRE_FFN[r * 4 + 2], pr3 = PRE_FFN[r * 4 + 3];
    const uint16_t* br  = B   + (size_t)r * H;
    const uint16_t* res = RES + (size_t)r * H4;
    uint16_t* x1r       = X1  + (size_t)r * H4;

    float h_reg[8][4];
    float ss = 0.0f;
    for (uint32_t u = 0; u < n_pass; ++u) {
        const uint32_t blk = grp + u * 32u;
        if (blk >= H_blk) break;
        const uint32_t d = (blk << 5) + (sub << 2);
        const uint2 bv  = *reinterpret_cast<const uint2*>(br + d);
        const uint2 rv0 = *reinterpret_cast<const uint2*>(res + d);
        const uint2 rv1 = *reinterpret_cast<const uint2*>(res + H + d);
        const uint2 rv2 = *reinterpret_cast<const uint2*>(res + 2u * H + d);
        const uint2 rv3 = *reinterpret_cast<const uint2*>(res + 3u * H + d);
        const float bf[4] = { bf16_to_f(bv.x & 0xFFFFu), bf16_to_f(bv.x >> 16), bf16_to_f(bv.y & 0xFFFFu), bf16_to_f(bv.y >> 16) };
        const float r0[4] = { bf16_to_f(rv0.x & 0xFFFFu), bf16_to_f(rv0.x >> 16), bf16_to_f(rv0.y & 0xFFFFu), bf16_to_f(rv0.y >> 16) };
        const float r1[4] = { bf16_to_f(rv1.x & 0xFFFFu), bf16_to_f(rv1.x >> 16), bf16_to_f(rv1.y & 0xFFFFu), bf16_to_f(rv1.y >> 16) };
        const float r2[4] = { bf16_to_f(rv2.x & 0xFFFFu), bf16_to_f(rv2.x >> 16), bf16_to_f(rv2.y & 0xFFFFu), bf16_to_f(rv2.y >> 16) };
        const float r3[4] = { bf16_to_f(rv3.x & 0xFFFFu), bf16_to_f(rv3.x >> 16), bf16_to_f(rv3.y & 0xFFFFu), bf16_to_f(rv3.y >> 16) };
        uint16_t o0[4], o1[4], o2[4], o3[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o0[k] = f_to_bf16(po0 * bf[k] + ((c[0] * r0[k] + c[4] * r1[k] + c[8]  * r2[k]) + c[12] * r3[k]));
            o1[k] = f_to_bf16(po1 * bf[k] + ((c[1] * r0[k] + c[5] * r1[k] + c[9]  * r2[k]) + c[13] * r3[k]));
            o2[k] = f_to_bf16(po2 * bf[k] + ((c[2] * r0[k] + c[6] * r1[k] + c[10] * r2[k]) + c[14] * r3[k]));
            o3[k] = f_to_bf16(po3 * bf[k] + ((c[3] * r0[k] + c[7] * r1[k] + c[11] * r2[k]) + c[15] * r3[k]));
            float y = pr0 * bf16_to_f(o0[k]) + pr1 * bf16_to_f(o1[k]);
            y = (y + pr2 * bf16_to_f(o2[k])) + pr3 * bf16_to_f(o3[k]);
            float hb = bf16_to_f(f_to_bf16(y));
            h_reg[u][k] = hb;
            ss = fmaf(hb, hb, ss);
        }
        *reinterpret_cast<uint2*>(x1r + d)          = make_uint2((uint32_t)o0[0] | ((uint32_t)o0[1] << 16), (uint32_t)o0[2] | ((uint32_t)o0[3] << 16));
        *reinterpret_cast<uint2*>(x1r + H + d)      = make_uint2((uint32_t)o1[0] | ((uint32_t)o1[1] << 16), (uint32_t)o1[2] | ((uint32_t)o1[3] << 16));
        *reinterpret_cast<uint2*>(x1r + 2u * H + d) = make_uint2((uint32_t)o2[0] | ((uint32_t)o2[1] << 16), (uint32_t)o2[2] | ((uint32_t)o2[3] << 16));
        *reinterpret_cast<uint2*>(x1r + 3u * H + d) = make_uint2((uint32_t)o3[0] | ((uint32_t)o3[1] << 16), (uint32_t)o3[2] | ((uint32_t)o3[3] << 16));
    }
    __shared__ float s_part[8];
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_part[0];
    uint16_t* hn_r = HN + (size_t)r * H;
    uint8_t* q_r = Q + (size_t)r * H;
    uint8_t* s_r = S + (size_t)r * H_blk;
    for (uint32_t u = 0; u < n_pass; ++u) {
        const uint32_t blk = grp + u * 32u;
        if (blk >= H_blk) break;
        const uint32_t d = (blk << 5) + (sub << 2);
        const float4 wn = *reinterpret_cast<const float4*>(W_NORM + d);
        const float wv[4] = { wn.x, wn.y, wn.z, wn.w };
        uint16_t bf[4];
        float v[4];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bf[k] = f_to_bf16(wv[k] * (h_reg[u][k] * inv));
            v[k] = bf16_to_f(bf[k]);
            amax = fmaxf(amax, fabsf(v[k]));
        }
        *reinterpret_cast<uint2*>(hn_r + d) = make_uint2((uint32_t)bf[0] | ((uint32_t)bf[1] << 16), (uint32_t)bf[2] | ((uint32_t)bf[3] << 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float up = pow2i(-e);
        uint32_t q4 = (uint32_t)f_to_e4m3(fminf(fabsf(v[0]) * up, 448.0f), signbit(v[0]))
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[1]) * up, 448.0f), signbit(v[1])) << 8)
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[2]) * up, 448.0f), signbit(v[2])) << 16)
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[3]) * up, 448.0f), signbit(v[3])) << 24);
        *reinterpret_cast<uint32_t*>(q_r + d) = q4;
        if (sub == 0) s_r[blk] = (uint8_t)(e + 127);
    }
}

// Vectorized 64-bit Fused Prefill hc_pre + rmsnorm + act_quant_fp8!
__global__ __launch_bounds__(256) void hc_pre_rmsnorm_quant_v3(
        const uint16_t* __restrict__ X, const float* __restrict__ PRE,
        const float* __restrict__ W_NORM, uint16_t* __restrict__ HN,
        uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
        uint32_t R, float eps, uint32_t H) {
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t grp = tid >> 3, sub = tid & 7u;
    const uint32_t H_blk = H >> 5;
    const uint32_t H4 = H << 2;
    const uint32_t n_pass = (H_blk + 31u) >> 5;
    const uint16_t* x0 = X + (size_t)r * H4;
    const float p0 = PRE[r * 4 + 0], p1 = PRE[r * 4 + 1], p2 = PRE[r * 4 + 2], p3 = PRE[r * 4 + 3];

    float h_reg[8][4];
    float ss = 0.0f;
    for (uint32_t u = 0; u < n_pass; ++u) {
        const uint32_t blk = grp + u * 32u;
        if (blk >= H_blk) break;
        const uint32_t d = (blk << 5) + (sub << 2);
        const uint2 v0 = *reinterpret_cast<const uint2*>(x0 + d);
        const uint2 v1 = *reinterpret_cast<const uint2*>(x0 + H + d);
        const uint2 v2 = *reinterpret_cast<const uint2*>(x0 + 2u * H + d);
        const uint2 v3 = *reinterpret_cast<const uint2*>(x0 + 3u * H + d);
        const float r0[4] = { bf16_to_f(v0.x & 0xFFFFu), bf16_to_f(v0.x >> 16), bf16_to_f(v0.y & 0xFFFFu), bf16_to_f(v0.y >> 16) };
        const float r1[4] = { bf16_to_f(v1.x & 0xFFFFu), bf16_to_f(v1.x >> 16), bf16_to_f(v1.y & 0xFFFFu), bf16_to_f(v1.y >> 16) };
        const float r2[4] = { bf16_to_f(v2.x & 0xFFFFu), bf16_to_f(v2.x >> 16), bf16_to_f(v2.y & 0xFFFFu), bf16_to_f(v2.y >> 16) };
        const float r3[4] = { bf16_to_f(v3.x & 0xFFFFu), bf16_to_f(v3.x >> 16), bf16_to_f(v3.y & 0xFFFFu), bf16_to_f(v3.y >> 16) };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float y = p0 * r0[k] + p1 * r1[k];
            y = (y + p2 * r2[k]) + p3 * r3[k];
            float hb = bf16_to_f(f_to_bf16(y));
            h_reg[u][k] = hb;
            ss = fmaf(hb, hb, ss);
        }
    }
    __shared__ float s_part[8];
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_part[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) s_part[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_part[0];
    uint16_t* hn_r = HN ? (HN + (size_t)r * H) : nullptr;
    uint8_t* q_r = Q + (size_t)r * H;
    uint8_t* s_r = S + (size_t)r * H_blk;
    for (uint32_t u = 0; u < n_pass; ++u) {
        const uint32_t blk = grp + u * 32u;
        if (blk >= H_blk) break;
        const uint32_t d = (blk << 5) + (sub << 2);
        const float4 wn = *reinterpret_cast<const float4*>(W_NORM + d);
        const float wv[4] = { wn.x, wn.y, wn.z, wn.w };
        uint16_t bf[4];
        float v[4];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            bf[k] = f_to_bf16(wv[k] * (h_reg[u][k] * inv));
            v[k] = bf16_to_f(bf[k]);
            amax = fmaxf(amax, fabsf(v[k]));
        }
        if (hn_r) *reinterpret_cast<uint2*>(hn_r + d) = make_uint2((uint32_t)bf[0] | ((uint32_t)bf[1] << 16), (uint32_t)bf[2] | ((uint32_t)bf[3] << 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float up = pow2i(-e);
        uint32_t q4 = (uint32_t)f_to_e4m3(fminf(fabsf(v[0]) * up, 448.0f), signbit(v[0]))
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[1]) * up, 448.0f), signbit(v[1])) << 8)
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[2]) * up, 448.0f), signbit(v[2])) << 16)
                    | ((uint32_t)f_to_e4m3(fminf(fabsf(v[3]) * up, 448.0f), signbit(v[3])) << 24);
        *reinterpret_cast<uint32_t*>(q_r + d) = q4;
        if (sub == 0) s_r[blk] = (uint8_t)(e + 127);
    }
}

// Vectorized 128-bit act_quant_ungroup_wob_v3 (4 threads per 32-elem block = 8 BF16s via uint4 -> uint2 FP8!)
// Grid: (total_blks + 63) / 64, block: 256 threads (64 blocks of 32 per CTA!)
__global__ __launch_bounds__(256) void act_quant_ungroup_wob_v3(
        const uint16_t* __restrict__ OA, uint8_t* __restrict__ Q,
        uint8_t* __restrict__ S, uint32_t R, uint32_t G, uint32_t OL) {
    const uint32_t OLB = OL >> 5;
    const uint32_t blk_idx = blockIdx.x * 64u + (threadIdx.x >> 2);
    const uint32_t sub = threadIdx.x & 3u; // 0..3 (8 elems each!)
    const uint32_t total_blks = R * G * OLB;
    if (blk_idx >= total_blks) return;
    const uint32_t oblk = blk_idx % OLB;
    const uint32_t tmp = blk_idx / OLB;
    const uint32_t gi = tmp % G;
    const uint32_t r = tmp / G;
    const size_t src = ((size_t)gi * R + r) * OL + (oblk << 5) + (sub << 3);
    const size_t dst = (size_t)r * (G * OL) + (size_t)gi * OL + (oblk << 5) + (sub << 3);
    const uint4 xv = *reinterpret_cast<const uint4*>(OA + src);
    const uint32_t xu[4] = { xv.x, xv.y, xv.z, xv.w };
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[2 * k]     = bf16_to_f(xu[k] & 0xFFFFu);
        v[2 * k + 1] = bf16_to_f(xu[k] >> 16);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float up = pow2i(-e);
    uint2 q8;
    q8.x = (uint32_t)f_to_e4m3(fminf(fabsf(v[0]) * up, 448.0f), signbit(v[0]))
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[1]) * up, 448.0f), signbit(v[1])) << 8)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[2]) * up, 448.0f), signbit(v[2])) << 16)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[3]) * up, 448.0f), signbit(v[3])) << 24);
    q8.y = (uint32_t)f_to_e4m3(fminf(fabsf(v[4]) * up, 448.0f), signbit(v[4]))
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[5]) * up, 448.0f), signbit(v[5])) << 8)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[6]) * up, 448.0f), signbit(v[6])) << 16)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[7]) * up, 448.0f), signbit(v[7])) << 24);
    *reinterpret_cast<uint2*>(Q + dst) = q8;
    if (sub == 0) S[(size_t)r * (G * OLB) + gi * OLB + oblk] = (uint8_t)(e + 127);
}

// Vectorized 128-bit act_quant_fp8_v3 (4 threads per 32-elem block = 8 BF16s via uint4 -> uint2 FP8!)
__global__ __launch_bounds__(256) void act_quant_fp8_v3(
        const uint16_t* __restrict__ X, uint8_t* __restrict__ Q,
        uint8_t* __restrict__ S, uint32_t R, uint32_t K) {
    const uint32_t G = K >> 5;
    const uint32_t blk_idx = blockIdx.x * 64u + (threadIdx.x >> 2);
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t r = blk_idx / G;
    const uint32_t g = blk_idx % G;
    if (r >= R) return;
    const size_t idx = (size_t)r * K + (g << 5) + (sub << 3);
    const uint4 xv = *reinterpret_cast<const uint4*>(X + idx);
    const uint32_t xu[4] = { xv.x, xv.y, xv.z, xv.w };
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[2 * k]     = bf16_to_f(xu[k] & 0xFFFFu);
        v[2 * k + 1] = bf16_to_f(xu[k] >> 16);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * k]), fabsf(v[2 * k + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float up = pow2i(-e);
    uint2 q8;
    q8.x = (uint32_t)f_to_e4m3(fminf(fabsf(v[0]) * up, 448.0f), signbit(v[0]))
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[1]) * up, 448.0f), signbit(v[1])) << 8)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[2]) * up, 448.0f), signbit(v[2])) << 16)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[3]) * up, 448.0f), signbit(v[3])) << 24);
    q8.y = (uint32_t)f_to_e4m3(fminf(fabsf(v[4]) * up, 448.0f), signbit(v[4]))
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[5]) * up, 448.0f), signbit(v[5])) << 8)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[6]) * up, 448.0f), signbit(v[6])) << 16)
         | ((uint32_t)f_to_e4m3(fminf(fabsf(v[7]) * up, 448.0f), signbit(v[7])) << 24);
    *reinterpret_cast<uint2*>(Q + idx) = q8;
    if (sub == 0) S[(size_t)r * G + g] = (uint8_t)(e + 127);
}

// ============================================================================
// PART 7: 2-Pass SMEM-Compacted Exact TopK-512 v3 (0 Bit Diffs vs topk512_kernel!)
//   - n <= 512 instant fast path
//   - uint4 vectorized pass-0 with BOTH bin==3 (-inf) and bin==1024 (0.0f) warp reduction
//   - When bins0[p0] <= 4096 (common case!): Pass-1 compacts ascending (idx, key) into SMEM,
//     running Pass-2 + Pass-3 + final collect 100% in SMEM -> 2x less global memory traffic!
// ============================================================================
static constexpr uint32_t TOPK_SMEM_CAP = 4096u;
__global__ __launch_bounds__(1024) void topk512_v3_kernel(
        const uint32_t* __restrict__ scores, const int32_t* __restrict__ visible,
        int32_t* __restrict__ selected, uint32_t width) {
    __shared__ uint32_t bins[2048];
    __shared__ uint32_t sc[35];
    __shared__ uint32_t part[64];
    __shared__ uint32_t s_cand_idx[TOPK_SMEM_CAP];
    __shared__ uint32_t s_cand_key[TOPK_SMEM_CAP];
    __shared__ uint32_t s_gt_idx[512];

    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31, sg = tid >> 5;
    const uint32_t n = min((uint32_t)max(visible[row], 0), width);
    const uint32_t* s = scores + (size_t)row * width;
    int32_t* out = selected + (size_t)row * 512;
    const uint32_t keep = min(n, 512u);

    if (n <= 512u) {
        if (tid < 512u) out[tid] = (tid < n) ? (int32_t)tid : -1;
        return;
    }

    // Pass 0: top 11 bits histogram with uint4 loads + warp-reduced hot bins (3 = -inf, 1024 = 0.0f)
    bins[tid] = 0;
    bins[tid + 1024] = 0;
    __syncthreads();
    {
        uint32_t b3 = 0, b1024 = 0;
        const uint32_t n4 = n >> 2;
        const bool aligned16 = ((((uintptr_t)s) & 15u) == 0u);
        if (aligned16) {
            const uint4* s4 = reinterpret_cast<const uint4*>(s);
            for (uint32_t i4 = tid; i4 < n4; i4 += 1024u) {
                uint4 v = s4[i4];
                uint32_t b[4] = {
                    topk512_key(v.x) >> 21u, topk512_key(v.y) >> 21u,
                    topk512_key(v.z) >> 21u, topk512_key(v.w) >> 21u
                };
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (b[u] == 3u) ++b3;
                    else if (b[u] == 1024u) ++b1024;
                    else atomicAdd(&bins[b[u]], 1u);
                }
            }
            for (uint32_t i = (n4 << 2) + tid; i < n; i += 1024u) {
                uint32_t bn = topk512_key(s[i]) >> 21u;
                if (bn == 3u) ++b3;
                else if (bn == 1024u) ++b1024;
                else atomicAdd(&bins[bn], 1u);
            }
        } else {
            for (uint32_t i = tid; i < n; i += 1024u) {
                uint32_t bn = topk512_key(s[i]) >> 21u;
                if (bn == 3u) ++b3;
                else if (bn == 1024u) ++b1024;
                else atomicAdd(&bins[bn], 1u);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            b3 += __shfl_xor_sync(0xffffffffu, b3, d);
            b1024 += __shfl_xor_sync(0xffffffffu, b1024, d);
        }
        if (lane == 0) {
            if (b3) atomicAdd(&bins[3], b3);
            if (b1024) atomicAdd(&bins[1024], b1024);
        }
    }
    __syncthreads();

    auto pick_bin = [&](uint32_t k_rem, uint32_t& out_bin, uint32_t& out_above, uint32_t& out_cnt) {
        const uint32_t a = bins[2047u - 2u * tid];
        const uint32_t b = bins[2046u - 2u * tid];
        const uint32_t local = a + b;
        const uint32_t ex = warp_excl_sum(local, lane);
        if (lane == 31) sc[sg] = ex + local;
        __syncthreads();
        uint32_t before = ex;
        for (uint32_t q = 0; q < sg; ++q) before += sc[q];
        if (before < k_rem && before + local >= k_rem) {
            bool first = (before + a >= k_rem);
            uint32_t pb = 2048u - (first ? 1u : 2u) - 2u * tid;
            sc[32] = pb;
            sc[33] = first ? before : (before + a);
            sc[34] = first ? a : b;
        }
        __syncthreads();
        out_bin = sc[32];
        out_above = sc[33];
        out_cnt = sc[34];
        __syncthreads();
    };

    uint32_t p0 = 0, above0 = 0, cnt0 = 0;
    pick_bin(512u, p0, above0, cnt0);

    // Fast 2-pass SMEM path when boundary bin fits in TOPK_SMEM_CAP (4096)!
    if (cnt0 <= TOPK_SMEM_CAP) {
        bins[tid] = 0;
        bins[tid + 1024] = 0;
        __syncthreads();

        uint32_t gt_run = 0, cand_run = 0;
        for (uint32_t base = 0; base < n; base += 1024u) {
            const uint32_t i = base + tid;
            const uint32_t key = (i < n) ? topk512_key(s[i]) : 0u;
            const uint32_t top11 = key >> 21u;
            const uint32_t is_gt = (i < n && top11 > p0) ? 1u : 0u;
            const uint32_t is_eq = (i < n && top11 == p0) ? 1u : 0u;
            if (is_eq) atomicAdd(&bins[(key >> 10u) & 0x7ffu], 1u);
            const uint32_t packed = is_gt | (is_eq << 16);
            const uint32_t ex = warp_excl_sum(packed, lane);
            uint32_t* p = part + 32u * ((base >> 10) & 1u);
            if (lane == 31) p[sg] = ex + packed;
            __syncthreads();
            uint32_t before = ex, total = 0;
            #pragma unroll
            for (uint32_t q = 0; q < 32; ++q) {
                uint32_t v = p[q];
                if (q < sg) before += v;
                total += v;
            }
            if (is_gt) s_gt_idx[gt_run + (before & 0xffffu)] = i;
            if (is_eq) {
                uint32_t ci = cand_run + (before >> 16);
                s_cand_idx[ci] = i;
                s_cand_key[ci] = key;
            }
            gt_run += total & 0xffffu;
            cand_run += total >> 16;
        }
        __syncthreads();

        // Pass 1 bin selection (already built in bins during the single scan above!)
        uint32_t p1 = 0, above1 = 0, cnt1 = 0;
        pick_bin(512u - above0, p1, above1, cnt1);
        uint32_t prefix1 = (p0 << 11u) | p1;

        // Pass 2 purely in SMEM over s_cand_key[0..cand_run-1]!
        bins[tid] = 0;
        bins[tid + 1024] = 0;
        __syncthreads();
        for (uint32_t j = tid; j < cand_run; j += 1024u) {
            uint32_t key = s_cand_key[j];
            if ((key >> 10u) == prefix1) atomicAdd(&bins[key & 0x3ffu], 1u);
        }
        __syncthreads();
        uint32_t p2 = 0, above2 = 0, cnt2 = 0;
        pick_bin(512u - above0 - above1, p2, above2, cnt2);
        const uint32_t threshold = (prefix1 << 10u) | p2;
        const uint32_t above_tot = above0 + above1 + above2;
        const uint32_t wanted = 512u - above_tot;

        // Collect selected boundary elements into s_gt_idx[gt_run .. 511] in SMEM!
        uint32_t c_gt_run = 0, c_eq_run = 0;
        for (uint32_t base = 0; base < cand_run; base += 1024u) {
            const uint32_t j = base + tid;
            const uint32_t key = (j < cand_run) ? s_cand_key[j] : 0u;
            const uint32_t is_gt = (j < cand_run && key > threshold) ? 1u : 0u;
            const uint32_t is_eq = (j < cand_run && key == threshold) ? 1u : 0u;
            const uint32_t packed = is_gt | (is_eq << 16);
            const uint32_t ex = warp_excl_sum(packed, lane);
            uint32_t* p = part + 32u * ((base >> 10) & 1u);
            if (lane == 31) p[sg] = ex + packed;
            __syncthreads();
            uint32_t before = ex, total = 0;
            #pragma unroll
            for (uint32_t q = 0; q < 32; ++q) {
                uint32_t v = p[q];
                if (q < sg) before += v;
                total += v;
            }
            const uint32_t gx = c_gt_run + (before & 0xffffu);
            const uint32_t eqx = c_eq_run + (before >> 16);
            if (is_gt || (is_eq && eqx < wanted)) {
                s_gt_idx[gt_run + gx + min(eqx, wanted)] = s_cand_idx[j];
            }
            c_gt_run += total & 0xffffu;
            c_eq_run += total >> 16;
        }
        __syncthreads();

        // Exact ascending index sort of 512 indices via 512-thread Bitonic Sort in SMEM (~0.4 us!) -> 0 BIT DIFFS!
        for (uint32_t k = 2u; k <= 512u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                if (tid < 512u) {
                    uint32_t ixj = tid ^ j;
                    if (ixj > tid) {
                        uint32_t a = s_gt_idx[tid], b = s_gt_idx[ixj];
                        bool up = ((tid & k) == 0u);
                        if ((up && a > b) || (!up && a < b)) {
                            s_gt_idx[tid] = b;
                            s_gt_idx[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tid < 512u) out[tid] = (int32_t)s_gt_idx[tid];
        return;
    }

    // Fallback when cnt0 > 4096 (e.g. >4096 ties in top11): standard 3-pass exact path!
    uint32_t prefix = p0, k = 512u - above0, above = above0;
    for (uint32_t pass = 1; pass < 3; ++pass) {
        const uint32_t shift = (pass == 1) ? 10u : 0u;
        const uint32_t mask = (pass == 2) ? 0x3ffu : 0x7ffu;
        const uint32_t up = (pass == 1) ? 21u : 10u;
        bins[tid] = 0;
        bins[tid + 1024] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 1024u) {
            uint32_t key = topk512_key(s[i]);
            if ((key >> up) == prefix) atomicAdd(&bins[(key >> shift) & mask], 1u);
        }
        __syncthreads();
        uint32_t pb = 0, pa = 0, pc = 0;
        pick_bin(k, pb, pa, pc);
        prefix = (prefix << (pass == 2 ? 10u : 11u)) | pb;
        k -= pa;
        above += pa;
    }
    const uint32_t threshold = prefix;
    const uint32_t wanted = keep - above;
    uint32_t gt_run = 0, eq_run = 0;
    for (uint32_t base = 0; base < n && gt_run + min(eq_run, wanted) < keep; base += 1024u) {
        const uint32_t i = base + tid;
        const uint32_t key = (i < n) ? topk512_key(s[i]) : 0u;
        const uint32_t gt = (i < n && key > threshold) ? 1u : 0u;
        const uint32_t eq = (i < n && key == threshold) ? 1u : 0u;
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
}

// TopK-512 v3b: uint4 vectorized Pass 0/1/2 + bin==3 & bin==1024 warp reduction + n<=512 fast-path!
// ZERO extra barriers, 0 bit diffs vs topk512_kernel!
__global__ __launch_bounds__(1024) void topk512_v3b_kernel(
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

    if (n <= 512u) {
        if (tid < 512u) out[tid] = (tid < n) ? (int32_t)tid : -1;
        return;
    }

    const uint32_t n4 = n >> 2;
    const bool aligned16 = ((((uintptr_t)s) & 15u) == 0u);
    const uint4* s4 = reinterpret_cast<const uint4*>(s);

    uint32_t prefix = 0, k = 512u, above = 0;
    for (uint32_t pass = 0; pass < 3; ++pass) {
        const uint32_t shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
        const uint32_t mask = (pass == 2) ? 0x3ffu : 0x7ffu;
        const uint32_t up = (pass == 1) ? 21u : 10u;
        bins[tid] = 0;
        bins[tid + 1024] = 0;
        __syncthreads();
        if (pass == 0) {
            uint32_t b3 = 0, b1024 = 0;
            if (aligned16) {
                for (uint32_t i4 = tid; i4 < n4; i4 += 1024u) {
                    uint4 v = s4[i4];
                    uint32_t b[4] = {
                        topk512_key(v.x) >> 21u, topk512_key(v.y) >> 21u,
                        topk512_key(v.z) >> 21u, topk512_key(v.w) >> 21u
                    };
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (b[u] == 3u) ++b3;
                        else if (b[u] == 1024u) ++b1024;
                        else atomicAdd(&bins[b[u]], 1u);
                    }
                }
                for (uint32_t i = (n4 << 2) + tid; i < n; i += 1024u) {
                    uint32_t bn = topk512_key(s[i]) >> 21u;
                    if (bn == 3u) ++b3;
                    else if (bn == 1024u) ++b1024;
                    else atomicAdd(&bins[bn], 1u);
                }
            } else {
                for (uint32_t i = tid; i < n; i += 1024u) {
                    uint32_t bn = topk512_key(s[i]) >> 21u;
                    if (bn == 3u) ++b3;
                    else if (bn == 1024u) ++b1024;
                    else atomicAdd(&bins[bn], 1u);
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                b3 += __shfl_xor_sync(0xffffffffu, b3, d);
                b1024 += __shfl_xor_sync(0xffffffffu, b1024, d);
            }
            if (lane == 0) {
                if (b3) atomicAdd(&bins[3], b3);
                if (b1024) atomicAdd(&bins[1024], b1024);
            }
        } else {
            if (aligned16) {
                for (uint32_t i4 = tid; i4 < n4; i4 += 1024u) {
                    uint4 v = s4[i4];
                    uint32_t keys[4] = { topk512_key(v.x), topk512_key(v.y), topk512_key(v.z), topk512_key(v.w) };
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if ((keys[u] >> up) == prefix) atomicAdd(&bins[(keys[u] >> shift) & mask], 1u);
                    }
                }
                for (uint32_t i = (n4 << 2) + tid; i < n; i += 1024u) {
                    uint32_t key = topk512_key(s[i]);
                    if ((key >> up) == prefix) atomicAdd(&bins[(key >> shift) & mask], 1u);
                }
            } else {
                for (uint32_t i = tid; i < n; i += 1024u) {
                    uint32_t key = topk512_key(s[i]);
                    if ((key >> up) == prefix) atomicAdd(&bins[(key >> shift) & mask], 1u);
                }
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

    const uint32_t threshold = prefix;
    const uint32_t wanted = keep - above;
    uint32_t gt_run = 0, eq_run = 0;
    for (uint32_t base = 0; base < n && gt_run + min(eq_run, wanted) < keep; base += 1024u) {
        const uint32_t i = base + tid;
        const uint32_t key = (i < n) ? topk512_key(s[i]) : 0u;
        const uint32_t gt = (i < n && key > threshold) ? 1u : 0u;
        const uint32_t eq = (i < n && key == threshold) ? 1u : 0u;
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
}

// ============================================================================
// NVFP4 (E2M1 nibbles + FP8 E4M3 block-16 scales + per-tensor FP32 scale)
// Autotuned Batch-Invariant Decode Kernel (NW in {2,4,8}, MT in {1,2,4})
// ============================================================================
__device__ __forceinline__ float nvfp4_dot8_bf16(uint4 x_u4, uint32_t w8) {
    const float x0 = bf16_to_f(x_u4.x & 0xFFFFu), x1 = bf16_to_f(x_u4.x >> 16);
    const float x2 = bf16_to_f(x_u4.y & 0xFFFFu), x3 = bf16_to_f(x_u4.y >> 16);
    const float x4 = bf16_to_f(x_u4.z & 0xFFFFu), x5 = bf16_to_f(x_u4.z >> 16);
    const float x6 = bf16_to_f(x_u4.w & 0xFFFFu), x7 = bf16_to_f(x_u4.w >> 16);
    const float s0 = fmaf(x0, e2m1_to_f(w8 & 0xFu),
                     fmaf(x1, e2m1_to_f((w8 >> 4) & 0xFu),
                     fmaf(x2, e2m1_to_f((w8 >> 8) & 0xFu),
                          x3 * e2m1_to_f((w8 >> 12) & 0xFu))));
    const float s1 = fmaf(x4, e2m1_to_f((w8 >> 16) & 0xFu),
                     fmaf(x5, e2m1_to_f((w8 >> 20) & 0xFu),
                     fmaf(x6, e2m1_to_f((w8 >> 24) & 0xFu),
                          x7 * e2m1_to_f((w8 >> 28) & 0xFu))));
    return s0 + s1;
}

template <int NW, int MT>
__global__ __launch_bounds__(NW * 32) void nvfp4_decode_v3(
        const uint16_t* __restrict__ X_all,
        const uint32_t* __restrict__ W_all,
        const uint8_t* __restrict__ S_all,
        float tensor_scale,
        uint16_t* __restrict__ out_bf16_all,
        float* __restrict__ out_f32_all,
        int M, int N, int K) {
    constexpr int MAX_M = MT * 8;
    const int grp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * NW + warp;
    if (n >= N) return;

    const int K16 = K >> 4;
    const int K8 = K >> 3;
    const uint16_t* X = X_all + (size_t)grp * M * K;
    const uint32_t* W_row = W_all + ((size_t)grp * N + n) * K8;
    const uint8_t* S_row = S_all + ((size_t)grp * N + n) * K16;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < K16; g += 32) {
        const uint32_t w0 = W_row[g * 2 + 0];
        const uint32_t w1 = W_row[g * 2 + 1];
        const float sc = e4m3_to_f(S_row[g]);
        const int k_off = g * 16;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)m * K + k_off);
                const float d16 = nvfp4_dot8_bf16(xp[0], w0) + nvfp4_dot8_bf16(xp[1], w1);
                acc[m] = fmaf(d16, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                const float scaled = v * tensor_scale;
                const size_t oidx = ((size_t)grp * M + m) * N + n;
                if (out_f32_all) out_f32_all[oidx] = scaled;
                else out_bf16_all[oidx] = f_to_bf16(scaled);
            }
        }
    }
}

// ============================================================================
// Autotuning Template Dispatch Helpers (ZERO runtime branches inside __global__!)
// Switches on host over compiled (NW, MT) / (SK, MT) template instantiations
// resolved via cuda/tuning_table.cuh with exact fallback to hardcoded defaults.
// ============================================================================
inline void dispatch_nvfp4_decode_v3(
        cudaStream_t st,
        const uint16_t* X, const uint32_t* W, const uint8_t* S, float tensor_scale,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("nvfp4_decode_v3", M, N, K);
    auto disp = [&](auto nw_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        const dim3 grid((N + NW - 1) / NW, 1, G_batch);
        if (cfg.mt == 1)      nvfp4_decode_v3<NW, 1><<<grid, NW * 32, 0, st>>>(X, W, S, tensor_scale, out_bf16, out_f32, M, N, K);
        else if (cfg.mt == 2) nvfp4_decode_v3<NW, 2><<<grid, NW * 32, 0, st>>>(X, W, S, tensor_scale, out_bf16, out_f32, M, N, K);
        else                  nvfp4_decode_v3<NW, 4><<<grid, NW * 32, 0, st>>>(X, W, S, tensor_scale, out_bf16, out_f32, M, N, K);
    };
    if (cfg.nw == 8)      disp(std::integral_constant<int, 8>{});
    else if (cfg.nw == 4) disp(std::integral_constant<int, 4>{});
    else                  disp(std::integral_constant<int, 2>{});
}

inline void dispatch_fp8_decode_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8, const uint8_t* w, const uint8_t* ws,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("fp8_decode_v3", M, N, K);
    const dim3 grid(N / 16, 1, G_batch);
    auto disp = [&](auto nw_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        if (cfg.mt == 1)      fp8_decode_tc_u4_128b_v3<NW, 1><<<grid, NW * 32, 0, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
        else if (cfg.mt == 2) fp8_decode_tc_u4_128b_v3<NW, 2><<<grid, NW * 32, 0, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
        else                  fp8_decode_tc_u4_128b_v3<NW, 4><<<grid, NW * 32, 0, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    };
    if (cfg.nw == 8)      disp(std::integral_constant<int, 8>{});
    else if (cfg.nw == 4) disp(std::integral_constant<int, 4>{});
    else                  disp(std::integral_constant<int, 2>{});
}

inline void dispatch_fp8_decode_dual_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8,
        const uint8_t* w0, const uint8_t* ws0, uint16_t* out0, int N0,
        const uint8_t* w1, const uint8_t* ws1, uint16_t* out1, int N1,
        int M, int K) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("fp8_decode_dual_v3", M, N0 + N1, K);
    const int nblks = (N0 + N1) / 16;
    auto disp = [&](auto nw_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        if (cfg.mt == 1)      fp8_decode_dual_u4_128b_v3<NW, 1><<<nblks, NW * 32, 0, st>>>(q, s8, w0, ws0, out0, N0, w1, ws1, out1, N1, M, K);
        else if (cfg.mt == 2) fp8_decode_dual_u4_128b_v3<NW, 2><<<nblks, NW * 32, 0, st>>>(q, s8, w0, ws0, out0, N0, w1, ws1, out1, N1, M, K);
        else                  fp8_decode_dual_u4_128b_v3<NW, 4><<<nblks, NW * 32, 0, st>>>(q, s8, w0, ws0, out0, N0, w1, ws1, out1, N1, M, K);
    };
    if (cfg.nw == 8)      disp(std::integral_constant<int, 8>{});
    else if (cfg.nw == 4) disp(std::integral_constant<int, 4>{});
    else                  disp(std::integral_constant<int, 2>{});
}

inline void dispatch_bf16_decode_v3(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("bf16_decode_v3", M, N, K);
    const int nblks = N / 16;
    if (cfg.nw == 8) {
        if (cfg.mt == 1)      bf16_decode_tc_v3<8, 1><<<nblks, 256, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
        else if (cfg.mt == 2) bf16_decode_tc_v3<8, 2><<<nblks, 256, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
        else                  bf16_decode_tc_v3<8, 4><<<nblks, 256, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
    } else {
        if (cfg.mt == 1)      bf16_decode_tc_v3<4, 1><<<nblks, 128, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
        else if (cfg.mt == 2) bf16_decode_tc_v3<4, 2><<<nblks, 128, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
        else                  bf16_decode_tc_v3<4, 4><<<nblks, 128, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
    }
}

inline int dispatch_bf16_decode_sk_partial_v3(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W,
        float* d_sk_scratch, int M, int N, int K) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("bf16_decode_sk_v3", M, N, K);
    auto disp = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        if (cfg.mt == 1)      bf16_decode_tc_128b_sk_v3<SK, 1><<<dim3(N / 16, SK), 64, 0, st>>>(X, W, d_sk_scratch, M, N, K);
        else if (cfg.mt == 2) bf16_decode_tc_128b_sk_v3<SK, 2><<<dim3(N / 16, SK), 64, 0, st>>>(X, W, d_sk_scratch, M, N, K);
        else                  bf16_decode_tc_128b_sk_v3<SK, 4><<<dim3(N / 16, SK), 64, 0, st>>>(X, W, d_sk_scratch, M, N, K);
    };
    if (cfg.sk == 2)      { disp(std::integral_constant<int, 2>{}); return 2; }
    else if (cfg.sk == 4) { disp(std::integral_constant<int, 4>{}); return 4; }
    else                  { disp(std::integral_constant<int, 8>{}); return 8; }
}

inline void dispatch_bf16_decode_sk_v3(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W,
        float* d_sk_scratch, uint16_t* out_bf16, float* out_f32, int M, int N, int K) {
    const int sk = dispatch_bf16_decode_sk_partial_v3(st, X, W, d_sk_scratch, M, N, K);
    const int rblks = (M * N + 255) / 256;
    if (sk == 2)      bf16_sk_reduce_kernel<2><<<rblks, 256, 0, st>>>(d_sk_scratch, out_bf16, out_f32, M, N);
    else if (sk == 4) bf16_sk_reduce_kernel<4><<<rblks, 256, 0, st>>>(d_sk_scratch, out_bf16, out_f32, M, N);
    else              bf16_sk_reduce_kernel<8><<<rblks, 256, 0, st>>>(d_sk_scratch, out_bf16, out_f32, M, N);
}

inline void dispatch_fp8_gemm_bm128_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8, const uint8_t* w, const uint8_t* ws,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("fp8_gemm_bm128_v3", M, N, K);
    if (cfg.stages == 2) {
        dim3 grid(N / Fp8V3Cfg<2>::BN, (M + Fp8V3Cfg<2>::BM - 1) / Fp8V3Cfg<2>::BM, G_batch);
        fp8_gemm_bm128_v3<2><<<grid, 256, Fp8V3Cfg<2>::SMEM, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    } else {
        dim3 grid(N / Fp8V3Cfg<3>::BN, (M + Fp8V3Cfg<3>::BM - 1) / Fp8V3Cfg<3>::BM, G_batch);
        fp8_gemm_bm128_v3<3><<<grid, 256, Fp8V3Cfg<3>::SMEM, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    }
}

inline void dispatch_bf16_gemm_v3(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("bf16_gemm_v3", M, N, K);
    dim3 grid((N + bf16_v3::BN - 1) / bf16_v3::BN, (M + bf16_v3::BM - 1) / bf16_v3::BM, 1);
    if (cfg.stages == 2) {
        bf16_gemm_v3<2><<<grid, 256, bf16_v3::Bf16V3Cfg<2>::SMEM, st>>>(X, W, out_bf16, out_f32, M, N, K);
    } else {
        bf16_gemm_v3<3><<<grid, 256, bf16_v3::Bf16V3Cfg<3>::SMEM, st>>>(X, W, out_bf16, out_f32, M, N, K);
    }
}

inline void dispatch_moe_gu_prefill_v3f(
        cudaStream_t st, int n_rows, int exp_w_local, int max_tiles,
        const uint8_t* q, const uint8_t* s8,
        const int32_t* off, const int32_t* erow,
        const int2* tiles, const int32_t* ntiles,
        const uint8_t* experts_pack,
        uint8_t* q2, uint8_t* s2,
        ExpLayout layout, uint32_t act_mode = 1u, float act_limit = 10.0f) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup(
        "moe_gu_prefill_v3f", n_rows, exp_w_local, (int)layout.hidden);
    const dim3 grid((exp_w_local + 127) / 128, max_tiles);
    if (cfg.stages == 3) {
        moe_gu_prefill_v3f<3><<<grid, 256, mx_v3::Gu64Occ2CfgT<3>::SMEM, st>>>(
            q, s8, off, erow, tiles, ntiles, experts_pack, q2, s2, layout, act_mode, act_limit);
    } else {
        moe_gu_prefill_v3f<2><<<grid, 256, mx_v3::Gu64Occ2CfgT<2>::SMEM, st>>>(
            q, s8, off, erow, tiles, ntiles, experts_pack, q2, s2, layout, act_mode, act_limit);
    }
}

inline void dispatch_moe_down_prefill_v3(
        cudaStream_t st, int n_rows, int h_dim, int max_tiles128,
        const uint8_t* q2, const uint8_t* s2,
        const int32_t* off, const int32_t* erow,
        const int32_t* ek, const float* ewt,
        const int2* tiles, const int32_t* ntiles,
        const uint8_t* experts_pack,
        float* eout,
        ExpLayout layout, int topk) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup(
        "moe_down_prefill_v3", n_rows, h_dim, (int)layout.inter);
    const dim3 grid((h_dim + 127) / 128, max_tiles128);
    if (cfg.stages == 2) {
        moe_down_prefill_v3<2><<<grid, 256, mx_v3::DnCfgT<2>::SMEM, st>>>(
            q2, s2, off, erow, ek, ewt, tiles, ntiles, experts_pack, eout, layout, topk);
    } else {
        moe_down_prefill_v3<3><<<grid, 256, mx_v3::DnCfgT<3>::SMEM, st>>>(
            q2, s2, off, erow, ek, ewt, tiles, ntiles, experts_pack, eout, layout, topk);
    }
}

// ============================================================================
// PART 5: Unified Blackwell sm_120a/sm_121a MXFP4 + NVFP4 TC GEMM & Decode Suite
//   - Native MXFP4 (ue8m0 g32) warp-vectorized decode (M=1..32, bit-exact)
//   - Native MXFP4 (ue8m0 g32) Blackwell m16n8k32 mxf8f6f4 TC GEMM (M > 32)
//   - Native NVFP4 (e4m3 g16 + tensor_scale) Blackwell m16n8k64 mxf4nvf4 PTX
//     primitive + exact W4A16 m16n8k16 BF16 TC GEMM & Grouped MoE Prefill
//     (zero activation quantization error -> 100% cold == warm greedy parity!)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k64_nvfp4_e2m1(
        float (&d)[4],
        const uint32_t (&a)[4], const uint32_t (&b)[2],
        uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint32_t pack_e2m1_pair_scaled_bf16(uint8_t byte_val, float sc) {
    const uint16_t lo = f_to_bf16(e2m1_to_f(byte_val & 0xFu) * sc);
    const uint16_t hi = f_to_bf16(e2m1_to_f(byte_val >> 4) * sc);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Generic per-32-element BF16 -> MXFP8 (e4m3 + ue8m0) quantizer for arbitrary (M, K), K % 32 == 0.
__global__ __launch_bounds__(256) void act_quant_fp8_g32_v3(
        const uint16_t* __restrict__ X,
        uint8_t* __restrict__ Q,
        uint8_t* __restrict__ S,
        int M, int K) {
    const int K32 = K >> 5;
    const int total_blks = M * K32;
    const int tid = threadIdx.x;
    const int grp = tid >> 3;   // 0..31 (32 groups of 8 threads per CTA)
    const int sub = tid & 7;    // 0..7  (4 elems per thread = 32 elems/group)
    const int gblk = blockIdx.x * 32 + grp;
    if (gblk >= total_blks) return;
    const int row = gblk / K32;
    const int kb = gblk - row * K32;
    const int d = (kb << 5) + (sub << 2);
    const uint2 xv = *reinterpret_cast<const uint2*>(X + (size_t)row * K + d);
    const float v[4] = {
        bf16_to_f(xv.x & 0xFFFFu), bf16_to_f(xv.x >> 16),
        bf16_to_f(xv.y & 0xFFFFu), bf16_to_f(xv.y >> 16)
    };
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const int e = log2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float up = pow2i(-e);
    const uint32_t q4 = (uint32_t)f_to_e4m3(fminf(fabsf(v[0]) * up, 448.0f), signbit(v[0]))
                      | ((uint32_t)f_to_e4m3(fminf(fabsf(v[1]) * up, 448.0f), signbit(v[1])) << 8)
                      | ((uint32_t)f_to_e4m3(fminf(fabsf(v[2]) * up, 448.0f), signbit(v[2])) << 16)
                      | ((uint32_t)f_to_e4m3(fminf(fabsf(v[3]) * up, 448.0f), signbit(v[3])) << 24);
    *reinterpret_cast<uint32_t*>(Q + (size_t)row * K + d) = q4;
    if (sub == 0) S[(size_t)row * K32 + kb] = (uint8_t)(e + 127);
}

// Warp-vectorized MXFP4 (ue8m0 g32) exact decode for M=1..32 (100% batch-invariant B=1..32).
template <int NW, int MT>
__global__ __launch_bounds__(NW * 32) void mxfp4_decode_v3(
        const uint16_t* __restrict__ X_all,
        const uint32_t* __restrict__ W_all,
        const uint8_t* __restrict__ S_all,
        uint16_t* __restrict__ out_bf16_all,
        float* __restrict__ out_f32_all,
        int M, int N, int K) {
    constexpr int MAX_M = MT * 8;
    const int grp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * NW + warp;
    if (n >= N) return;

    const int K32 = K >> 5;
    const int K8 = K >> 3;
    const uint16_t* X = X_all + (size_t)grp * M * K;
    const uint32_t* W_row = W_all + ((size_t)grp * N + n) * K8;
    const uint8_t* S_row = S_all + ((size_t)grp * N + n) * K32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < K32; g += 32) {
        const uint4 wv = reinterpret_cast<const uint4*>(W_row)[g];
        const float sc = pow2i((int)S_row[g] - 127);
        const int k_off = g * 32;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)m * K + k_off);
                const float d0 = nvfp4_dot8_bf16(xp[0], wv.x) + nvfp4_dot8_bf16(xp[1], wv.y);
                const float d1 = nvfp4_dot8_bf16(xp[2], wv.z) + nvfp4_dot8_bf16(xp[3], wv.w);
                acc[m] = fmaf(d0 + d1, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            }
            if (lane == 0) {
                const size_t oidx = ((size_t)grp * M + m) * N + n;
                if (out_f32_all) out_f32_all[oidx] = v;
                else out_bf16_all[oidx] = f_to_bf16(v);
            }
        }
    }
}

inline void dispatch_mxfp4_decode_v3(
        cudaStream_t st,
        const uint16_t* X, const uint32_t* W, const uint8_t* S,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("nvfp4_decode_v3", M, N, K);
    auto disp = [&](auto nw_tag) {
        constexpr int NW = decltype(nw_tag)::value;
        const dim3 grid((N + NW - 1) / NW, 1, G_batch);
        if (cfg.mt == 1)      mxfp4_decode_v3<NW, 1><<<grid, NW * 32, 0, st>>>(X, W, S, out_bf16, out_f32, M, N, K);
        else if (cfg.mt == 2) mxfp4_decode_v3<NW, 2><<<grid, NW * 32, 0, st>>>(X, W, S, out_bf16, out_f32, M, N, K);
        else                  mxfp4_decode_v3<NW, 4><<<grid, NW * 32, 0, st>>>(X, W, S, out_bf16, out_f32, M, N, K);
    };
    if (cfg.nw == 8)      disp(std::integral_constant<int, 8>{});
    else if (cfg.nw == 4) disp(std::integral_constant<int, 4>{});
    else                  disp(std::integral_constant<int, 2>{});
}

// Dense Blackwell Native MXFP4 TC GEMM (mma.sync.aligned.m16n8k32 mxf8f6f4 ue8m0)
// Supports arbitrary (M, N, K) with K % 32 == 0.
template <int STAGES = 3>
__global__ __launch_bounds__(256) void mxfp4_gemm_tc_v3(
        const uint8_t* __restrict__ q_all, const uint8_t* __restrict__ s8_all,
        const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ ws_all,
        uint16_t* __restrict__ out_bf16_all, float* __restrict__ out_f32_all,
        int M, int N, int K) {
    using C = mx_v3::DnCfgT<STAGES>;
    const int grp = blockIdx.z;
    const int c0 = blockIdx.x * C::BN;
    const int m0 = blockIdx.y * C::BM;
    const int mvalid = min(C::BM, M - m0);
    if (mvalid <= 0 || c0 >= N) return;

    const int K32 = K >> 5;
    const int K_fp4 = K >> 1;
    const uint8_t* q  = q_all  + (size_t)grp * M * K;
    const uint8_t* s8 = s8_all + (size_t)grp * M * K32;
    const uint8_t* w  = w_all  + (size_t)grp * N * K_fp4;
    const uint8_t* ws = ws_all + (size_t)grp * N * K32;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    extern __shared__ __align__(128) char dyn_smem[];

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        uint32_t* WS = AS + C::BM;
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, row = m0 + r;
            bool ok = (row < M) && (kb0 * 32 + cc * 16 < K);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 q + (size_t)(ok ? row : 0) * K + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int row = m0 + tid;
            if (row < M && kb0 + 3 < K32) cp4(AS + tid, s8 + (size_t)row * K32 + kb0, true);
            else if (row < M) {
                uint32_t v = 0x7f7f7f7fu;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kb0 + b < K32) vp[b] = s8[(size_t)row * K32 + kb0 + b];
                AS[tid] = v;
            } else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < C::BN * 4; c += 256) {
            int r = c >> 2, cc = c & 3, col = c0 + r;
            bool ok = (col < N) && (kb0 * 16 + cc * 16 < K_fp4);
            cp16(B + r * C::SB + C::pb(r, cc) * 16,
                 w + (size_t)(ok ? col : 0) * K_fp4 + kb0 * 16 + cc * 16, ok);
        }
        if (tid < C::BN) {
            int col = c0 + tid;
            if (col < N && kb0 + 3 < K32) cp4(WS + tid, ws + (size_t)col * K32 + kb0, true);
            else if (col < N) {
                uint32_t v = 0x7f7f7f7fu;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kb0 + b < K32) vp[b] = ws[(size_t)col * K32 + kb0 + b];
                WS[tid] = v;
            } else WS[tid] = 0x7f7f7f7fu;
        }
    };

    const int nst = (K32 + 3) / 4;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, 4); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * 4); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4); cp_commit(); }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const char* B = A + C::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
        const uint32_t* WS = AS + C::BM;

        uint32_t sa4[C::MT];
        #pragma unroll
        for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];

        #define MX_DENSE_STEP(KK) do { \
            uint32_t af[C::MT][4]; \
            _Pragma("unroll") \
            for (int i = 0; i < C::MT; ++i) { \
                int r = wm * C::WM + i * 16 + g; \
                int pc = (KK) * 2 + (t >> 1), po = (t & 1) * 8; \
                uint2 lo = *reinterpret_cast<const uint2*>(A + r * C::SA + C::pa(r, pc) * 16 + po); \
                uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * C::SA + C::pa(r + 8, pc) * 16 + po); \
                af[i][0] = lo.x; af[i][1] = hi.x; af[i][2] = lo.y; af[i][3] = hi.y; \
            } \
            _Pragma("unroll") \
            for (int j = 0; j < C::NT; ++j) { \
                int br = wn * C::WN + j * 8 + g; \
                uint32_t sb = WS[br]; \
                uint32_t v = *reinterpret_cast<const uint32_t*>(B + br * C::SB + C::pb(br, (KK)) * 16 + t * 4); \
                uint32_t b0 = unpack4_e2m1_sh2_fast(v & 0xffffu), b1 = unpack4_e2m1_sh2_fast(v >> 16); \
                _Pragma("unroll") \
                for (int i = 0; i < C::MT; ++i) { \
                    asm volatile( \
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 " \
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {" #KK ",0}, %11, {" #KK ",0};\n" \
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3]) \
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), \
                          "r"(b0), "r"(b1), "r"(sa4[i]), "r"(sb)); \
                } \
            } \
        } while (0)
        MX_DENSE_STEP(0); MX_DENSE_STEP(1); MX_DENSE_STEP(2); MX_DENSE_STEP(3);
        #undef MX_DENSE_STEP
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    const size_t obase = (size_t)grp * M * N;
    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = m0 + wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= N) continue;
            if (r0 < M) {
                size_t idx = obase + (size_t)r0 * N + col0;
                if (out_f32_all) {
                    out_f32_all[idx] = acc[i][j][0];
                    if (col0 + 1 < N) out_f32_all[idx + 1] = acc[i][j][1];
                } else if (col0 + 1 < N) {
                    *reinterpret_cast<uint32_t*>(&out_bf16_all[idx]) =
                        (uint32_t)f_to_bf16(acc[i][j][0]) | ((uint32_t)f_to_bf16(acc[i][j][1]) << 16);
                } else {
                    out_bf16_all[idx] = f_to_bf16(acc[i][j][0]);
                }
            }
            if (r1 < M) {
                size_t idx = obase + (size_t)r1 * N + col0;
                if (out_f32_all) {
                    out_f32_all[idx] = acc[i][j][2];
                    if (col0 + 1 < N) out_f32_all[idx + 1] = acc[i][j][3];
                } else if (col0 + 1 < N) {
                    *reinterpret_cast<uint32_t*>(&out_bf16_all[idx]) =
                        (uint32_t)f_to_bf16(acc[i][j][2]) | ((uint32_t)f_to_bf16(acc[i][j][3]) << 16);
                } else {
                    out_bf16_all[idx] = f_to_bf16(acc[i][j][2]);
                }
            }
        }
    }
}

// NVFP4 (e2m1 + e4m3 g16 + tensor_scale) Exact W4A16 BF16 Tensor Core Config
// Each m16n8k16 MMA step aligns 1:1 with one NVFP4 g16 scale group -> zero activation quantization error!
namespace nvfp4_tc {
    template <int STAGES_, int NWT_>
    struct CfgT {
        static constexpr int BM = 64, BN = 128, BK = 64, WGM = 2, WGN = 4, NWT = NWT_, STAGES = STAGES_;
        static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
        static constexpr int SA = BK * 2;          // 128B per BF16 row
        static constexpr int SB = BK / 2;          // 32B per FP4 row
        static constexpr int A_BYTES  = BM * SA;            // 8192B
        static constexpr int B_BYTES  = NWT * BN * SB;      // 4096B (NWT=1) or 8192B (NWT=2)
        static constexpr int WS_BYTES = NWT * BN * 4;       // 512B (NWT=1) or 1024B (NWT=2)
        static constexpr int STAGE = (A_BYTES + B_BYTES + WS_BYTES + 127) / 128 * 128;
        static constexpr int SMEM  = STAGES * STAGE;        // 38.4 KiB (NWT=1,S=3) / 34.8 KiB (NWT=2,S=2)
        __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
    };
}

// Dense NVFP4 Exact W4A16 Blackwell BF16 Tensor Core GEMM (m16n8k16.row.col.f32.bf16.bf16.f32)
// Supports arbitrary (M, N, K) with K % 16 == 0, zero activation quant error (exact parity with nvfp4_decode_v3).
template <int STAGES = 3>
__global__ __launch_bounds__(256, 2) void nvfp4_bf16_gemm_tc_v3(
        const uint16_t* __restrict__ X_all,
        const uint8_t* __restrict__ W_all,
        const uint8_t* __restrict__ S_all,
        float tensor_scale,
        uint16_t* __restrict__ out_bf16_all,
        float* __restrict__ out_f32_all,
        int M, int N, int K) {
    using C = nvfp4_tc::CfgT<STAGES, 1>;
    const int grp = blockIdx.z;
    const int c0 = blockIdx.x * C::BN;
    const int m0 = blockIdx.y * C::BM;
    if (m0 >= M || c0 >= N) return;

    const int K16 = K >> 4;
    const int K_fp4 = K >> 1;
    const uint16_t* X = X_all + (size_t)grp * M * K;
    const uint8_t* W  = W_all + (size_t)grp * N * K_fp4;
    const uint8_t* S  = S_all + (size_t)grp * N * K16;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    extern __shared__ __align__(128) char dyn_smem[];

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int k0) {
        char* A = st;
        uint8_t* B = reinterpret_cast<uint8_t*>(A + C::A_BYTES);
        uint32_t* WS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        // A: 64 rows x 64 BF16 = 64 x 8 chunks of 16B = 512 chunks (2 per thread)
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, row = m0 + r;
            bool ok = (row < M) && (k0 + cc * 8 < K);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 X + (size_t)(ok ? row : 0) * K + k0 + cc * 8, ok);
        }
        // B: 128 rows x 32B = 128 x 2 chunks of 16B = 256 chunks (1 per thread)
        {
            int r = tid >> 1, cc = tid & 1, col = c0 + r;
            bool ok = (col < N) && ((k0 >> 1) + cc * 16 < K_fp4);
            cp16(B + r * C::SB + cc * 16,
                 W + (size_t)(ok ? col : 0) * K_fp4 + (k0 >> 1) + cc * 16, ok);
        }
        // WS: 128 rows x 4 e4m3 scales (one per g16 group in BK=64)
        if (tid < C::BN) {
            int col = c0 + tid;
            int kg0 = k0 >> 4;
            if (col < N && kg0 + 3 < K16) cp4(WS + tid, S + (size_t)col * K16 + kg0, true);
            else if (col < N) {
                uint32_t v = 0u;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kg0 + b < K16) vp[b] = S[(size_t)col * K16 + kg0 + b];
                WS[tid] = v;
            } else WS[tid] = 0u;
        }
    };

    const int nst = (K + C::BK - 1) / C::BK;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, C::BK); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * C::BK); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * C::BK); cp_commit(); }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const uint8_t* B = reinterpret_cast<const uint8_t*>(A + C::A_BYTES);
        const uint32_t* WS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[C::MT][4];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                const int r = wm * C::WM + i * 16 + g;
                const int c_lo = ks * 2, c_hi = ks * 2 + 1;
                af[i][0] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_lo) * 16 + t * 4);
                af[i][1] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_lo) * 16 + t * 4);
                af[i][2] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_hi) * 16 + t * 4);
                af[i][3] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_hi) * 16 + t * 4);
            }
            #pragma unroll
            for (int j = 0; j < C::NT; ++j) {
                const int br = wn * C::WN + j * 8 + g;
                const uint8_t sb_byte = (uint8_t)((WS[br] >> (ks * 8)) & 0xFFu);
                const float sc = e4m3_to_f(sb_byte);
                const uint8_t* brow = B + br * C::SB + ks * 8;
                const uint32_t b0 = pack_e2m1_pair_scaled_bf16(brow[t], sc);
                const uint32_t b1 = pack_e2m1_pair_scaled_bf16(brow[4 + t], sc);
                #pragma unroll
                for (int i = 0; i < C::MT; ++i) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    const size_t obase = (size_t)grp * M * N;
    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = m0 + wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= N) continue;
            if (r0 < M) {
                const float v0 = acc[i][j][0] * tensor_scale, v1 = acc[i][j][1] * tensor_scale;
                size_t idx = obase + (size_t)r0 * N + col0;
                if (out_f32_all) {
                    out_f32_all[idx] = v0;
                    if (col0 + 1 < N) out_f32_all[idx + 1] = v1;
                } else if (col0 + 1 < N) {
                    *reinterpret_cast<uint32_t*>(&out_bf16_all[idx]) =
                        (uint32_t)f_to_bf16(v0) | ((uint32_t)f_to_bf16(v1) << 16);
                } else {
                    out_bf16_all[idx] = f_to_bf16(v0);
                }
            }
            if (r1 < M) {
                const float v2 = acc[i][j][2] * tensor_scale, v3 = acc[i][j][3] * tensor_scale;
                size_t idx = obase + (size_t)r1 * N + col0;
                if (out_f32_all) {
                    out_f32_all[idx] = v2;
                    if (col0 + 1 < N) out_f32_all[idx + 1] = v3;
                } else if (col0 + 1 < N) {
                    *reinterpret_cast<uint32_t*>(&out_bf16_all[idx]) =
                        (uint32_t)f_to_bf16(v2) | ((uint32_t)f_to_bf16(v3) << 16);
                } else {
                    out_bf16_all[idx] = f_to_bf16(v2);
                }
            }
        }
    }
}

// Grouped NVFP4 MoE Gate+Up+Activation Prefill (Exact W4A16 BF16 TC m16n8k16)
template <int STAGES = 2>
__global__ __launch_bounds__(256, 2) void nvfp4_moe_gu_prefill_v3(
        const uint16_t* __restrict__ X_bf16,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ experts_pack,
        const float* __restrict__ exp_ts1, const float* __restrict__ exp_ts3,
        uint16_t* __restrict__ mid_bf16,
        ExpLayout layout, uint32_t act_mode = 0u, float act_limit = 0.0f) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = nvfp4_tc::CfgT<STAGES, 2>;
    const int2 tile = tiles[blockIdx.y];
    const int e = tile.x, m0 = tile.y, base = off[e], cnt = off[e + 1] - base;
    const int mvalid = min(C::BM, cnt - m0), c0 = blockIdx.x * C::BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int H = (int)layout.hidden;
    const int H16 = (int)layout.h_s16;
    const int H_fp4 = (int)layout.h_fp4;
    const int I = (int)layout.inter;
    const float ts1 = exp_ts1 ? exp_ts1[e] : 1.0f;
    const float ts3 = exp_ts3 ? exp_ts3[e] : 1.0f;

    extern __shared__ __align__(128) char dyn_smem[];
    __shared__ int srow[C::BM];
    if (tid < C::BM) srow[tid] = (tid < mvalid) ? erow[base + m0 + tid] : -1;
    __syncthreads();

    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const uint8_t* w0 = ep + layout.w1_off;
    const uint8_t* ws0 = ep + layout.s1_off;
    const uint8_t* w1 = ep + layout.w3_off;
    const uint8_t* ws1 = ep + layout.s3_off;

    float acc[2][C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int k0) {
        char* A = st;
        uint8_t* B = reinterpret_cast<uint8_t*>(A + C::A_BYTES);
        uint32_t* WS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, row = srow[r];
            bool ok = (row >= 0) && (k0 + cc * 8 < H);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 X_bf16 + (size_t)(ok ? row : 0) * H + k0 + cc * 8, ok);
        }
        #pragma unroll
        for (int c = tid; c < 2 * C::BN * 2; c += 256) {
            int r = c >> 1, cc = c & 1;
            int wi = r >> 7, col = c0 + (r & 127);
            bool ok = (col < I) && ((k0 >> 1) + cc * 16 < H_fp4);
            cp16(B + r * C::SB + cc * 16,
                 (wi ? w1 : w0) + (size_t)(ok ? col : 0) * H_fp4 + (k0 >> 1) + cc * 16, ok);
        }
        {
            int wi = tid >> 7, col = c0 + (tid & 127);
            int kg0 = k0 >> 4;
            const uint8_t* wsp = wi ? ws1 : ws0;
            if (col < I && kg0 + 3 < H16) cp4(WS + tid, wsp + (size_t)col * H16 + kg0, true);
            else if (col < I) {
                uint32_t v = 0u;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kg0 + b < H16) vp[b] = wsp[(size_t)col * H16 + kg0 + b];
                WS[tid] = v;
            } else WS[tid] = 0u;
        }
    };

    const int nst = (H + C::BK - 1) / C::BK;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, C::BK); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * C::BK); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * C::BK); cp_commit(); }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const uint8_t* B = reinterpret_cast<const uint8_t*>(A + C::A_BYTES);
        const uint32_t* WS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[C::MT][4];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                const int r = wm * C::WM + i * 16 + g;
                const int c_lo = ks * 2, c_hi = ks * 2 + 1;
                af[i][0] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_lo) * 16 + t * 4);
                af[i][1] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_lo) * 16 + t * 4);
                af[i][2] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_hi) * 16 + t * 4);
                af[i][3] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_hi) * 16 + t * 4);
            }
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                #pragma unroll
                for (int j = 0; j < C::NT; ++j) {
                    const int br = wi * C::BN + wn * C::WN + j * 8 + g;
                    const float sc = e4m3_to_f((uint8_t)((WS[br] >> (ks * 8)) & 0xFFu));
                    const uint8_t* brow = B + br * C::SB + ks * 8;
                    const uint32_t b0 = pack_e2m1_pair_scaled_bf16(brow[t], sc);
                    const uint32_t b1 = pack_e2m1_pair_scaled_bf16(brow[4 + t], sc);
                    #pragma unroll
                    for (int i = 0; i < C::MT; ++i) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[wi][i][j][0]), "+f"(acc[wi][i][j][1]), "+f"(acc[wi][i][j][2]), "+f"(acc[wi][i][j][3])
                            : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
        }
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        const int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            const int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= I) continue;
            if (r0 < mvalid) {
                const int loc0 = base + m0 + r0;
                const uint16_t y0 = f_to_bf16(fp4_swiglu_act(acc[0][i][j][0] * ts1, acc[1][i][j][0] * ts3, act_mode, act_limit));
                const uint16_t y1 = f_to_bf16(fp4_swiglu_act(acc[0][i][j][1] * ts1, acc[1][i][j][1] * ts3, act_mode, act_limit));
                if (col0 + 1 < I)
                    *reinterpret_cast<uint32_t*>(&mid_bf16[(size_t)loc0 * I + col0]) = (uint32_t)y0 | ((uint32_t)y1 << 16);
                else
                    mid_bf16[(size_t)loc0 * I + col0] = y0;
            }
            if (r1 < mvalid) {
                const int loc1 = base + m0 + r1;
                const uint16_t y2 = f_to_bf16(fp4_swiglu_act(acc[0][i][j][2] * ts1, acc[1][i][j][2] * ts3, act_mode, act_limit));
                const uint16_t y3 = f_to_bf16(fp4_swiglu_act(acc[0][i][j][3] * ts1, acc[1][i][j][3] * ts3, act_mode, act_limit));
                if (col0 + 1 < I)
                    *reinterpret_cast<uint32_t*>(&mid_bf16[(size_t)loc1 * I + col0]) = (uint32_t)y2 | ((uint32_t)y3 << 16);
                else
                    mid_bf16[(size_t)loc1 * I + col0] = y2;
            }
        }
    }
}

// Grouped NVFP4 MoE Down Projection Prefill (Exact W4A16 BF16 TC m16n8k16)
template <int STAGES = 3>
__global__ __launch_bounds__(256, 2) void nvfp4_moe_down_prefill_v3(
        const uint16_t* __restrict__ mid_bf16,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int32_t* __restrict__ ek, const float* __restrict__ ewt,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ experts_pack,
        const float* __restrict__ exp_ts2,
        float* __restrict__ eout,
        ExpLayout layout, int topk) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = nvfp4_tc::CfgT<STAGES, 1>;
    const int2 tile = tiles[blockIdx.y];
    const int e = tile.x, m0 = tile.y, base = off[e], cnt = off[e + 1] - base;
    const int mvalid = min(C::BM, cnt - m0), c0 = blockIdx.x * C::BN;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int H = (int)layout.hidden;
    const int I = (int)layout.inter;
    const int I16 = (int)layout.i_s16;
    const int I_fp4 = (int)layout.i_fp4;
    const float ts2 = exp_ts2 ? exp_ts2[e] : 1.0f;

    extern __shared__ __align__(128) char dyn_smem[];
    __shared__ int srow[C::BM], sloc[C::BM], sek[C::BM];
    __shared__ float swt[C::BM];
    if (tid < C::BM) {
        bool ok = (tid < mvalid);
        sloc[tid] = ok ? (base + m0 + tid) : -1;
        srow[tid] = ok ? erow[base + m0 + tid] : -1;
        sek[tid]  = ok ? ek[base + m0 + tid]   : -1;
        swt[tid]  = ok ? (ewt[base + m0 + tid] * ts2) : 0.0f;
    }
    __syncthreads();

    const uint8_t* ep = experts_pack + (size_t)e * layout.stride;
    const uint8_t* w2 = ep + layout.w2_off;
    const uint8_t* ws2 = ep + layout.s2_off;

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int k0) {
        char* A = st;
        uint8_t* B = reinterpret_cast<uint8_t*>(A + C::A_BYTES);
        uint32_t* WS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, loc = sloc[r];
            bool ok = (loc >= 0) && (k0 + cc * 8 < I);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 mid_bf16 + (size_t)(ok ? loc : 0) * I + k0 + cc * 8, ok);
        }
        {
            int r = tid >> 1, cc = tid & 1, col = c0 + r;
            bool ok = (col < H) && ((k0 >> 1) + cc * 16 < I_fp4);
            cp16(B + r * C::SB + cc * 16,
                 w2 + (size_t)(ok ? col : 0) * I_fp4 + (k0 >> 1) + cc * 16, ok);
        }
        if (tid < C::BN) {
            int col = c0 + tid;
            int kg0 = k0 >> 4;
            if (col < H && kg0 + 3 < I16) cp4(WS + tid, ws2 + (size_t)col * I16 + kg0, true);
            else if (col < H) {
                uint32_t v = 0u;
                uint8_t* vp = reinterpret_cast<uint8_t*>(&v);
                for (int b = 0; b < 4; ++b) if (kg0 + b < I16) vp[b] = ws2[(size_t)col * I16 + kg0 + b];
                WS[tid] = v;
            } else WS[tid] = 0u;
        }
    };

    const int nst = (I + C::BK - 1) / C::BK;
    if constexpr (STAGES == 3) {
        load_stage(dyn_smem + 0 * C::STAGE, 0); cp_commit();
        if (nst > 1) { load_stage(dyn_smem + 1 * C::STAGE, C::BK); cp_commit(); }
    } else {
        load_stage(dyn_smem, 0); cp_commit();
    }
    int cur_buf = 0, nxt_buf = (STAGES == 3) ? 2 : 1;
    for (int st = 0; st < nst; ++st) {
        if constexpr (STAGES == 3) {
            if (st + 2 < nst) cp_wait<1>();
            else              cp_wait<0>();
            __syncthreads();
            if (st + 2 < nst) { load_stage(dyn_smem + nxt_buf * C::STAGE, (st + 2) * C::BK); cp_commit(); }
        } else {
            cp_wait<0>();
            __syncthreads();
            if (st + 1 < nst) { load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * C::BK); cp_commit(); }
        }
        const char* A = dyn_smem + (STAGES == 3 ? cur_buf : (st & 1)) * C::STAGE;
        const uint8_t* B = reinterpret_cast<const uint8_t*>(A + C::A_BYTES);
        const uint32_t* WS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[C::MT][4];
            #pragma unroll
            for (int i = 0; i < C::MT; ++i) {
                const int r = wm * C::WM + i * 16 + g;
                const int c_lo = ks * 2, c_hi = ks * 2 + 1;
                af[i][0] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_lo) * 16 + t * 4);
                af[i][1] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_lo) * 16 + t * 4);
                af[i][2] = *reinterpret_cast<const uint32_t*>(A + r * C::SA + C::pa(r, c_hi) * 16 + t * 4);
                af[i][3] = *reinterpret_cast<const uint32_t*>(A + (r + 8) * C::SA + C::pa(r + 8, c_hi) * 16 + t * 4);
            }
            #pragma unroll
            for (int j = 0; j < C::NT; ++j) {
                const int br = wn * C::WN + j * 8 + g;
                const float sc = e4m3_to_f((uint8_t)((WS[br] >> (ks * 8)) & 0xFFu));
                const uint8_t* brow = B + br * C::SB + ks * 8;
                const uint32_t b0 = pack_e2m1_pair_scaled_bf16(brow[t], sc);
                const uint32_t b1 = pack_e2m1_pair_scaled_bf16(brow[4 + t], sc);
                #pragma unroll
                for (int i = 0; i < C::MT; ++i) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
        if constexpr (STAGES == 3) {
            cur_buf = (cur_buf == 2) ? 0 : (cur_buf + 1);
            nxt_buf = (nxt_buf == 2) ? 0 : (nxt_buf + 1);
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        int gr0 = (r0 < mvalid) ? srow[r0] : -1, gr1 = (r1 < mvalid) ? srow[r1] : -1;
        int gk0 = (r0 < mvalid) ? sek[r0]  : -1, gk1 = (r1 < mvalid) ? sek[r1]  : -1;
        float w_0 = (r0 < mvalid) ? swt[r0] : 0.0f, w_1 = (r1 < mvalid) ? swt[r1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= H) continue;
            if (gr0 >= 0) {
                size_t d0 = ((size_t)gr0 * (size_t)topk + (size_t)gk0) * (size_t)H + (size_t)col0;
                *reinterpret_cast<float2*>(&eout[d0]) = make_float2(acc[i][j][0] * w_0, acc[i][j][1] * w_0);
            }
            if (gr1 >= 0) {
                size_t d1 = ((size_t)gr1 * (size_t)topk + (size_t)gk1) * (size_t)H + (size_t)col0;
                *reinterpret_cast<float2*>(&eout[d1]) = make_float2(acc[i][j][2] * w_1, acc[i][j][3] * w_1);
            }
        }
    }
}

inline void dispatch_mxfp4_gemm_tc_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8,
        const uint8_t* w, const uint8_t* ws,
        uint16_t* out_bf16, float* out_f32,
        int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("moe_down_prefill_v3", M, N, K);
    const dim3 grid((N + 127) / 128, (M + 127) / 128, G_batch);
    if (cfg.stages == 2) {
        mxfp4_gemm_tc_v3<2><<<grid, 256, mx_v3::DnCfgT<2>::SMEM, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    } else {
        mxfp4_gemm_tc_v3<3><<<grid, 256, mx_v3::DnCfgT<3>::SMEM, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    }
}

inline void dispatch_nvfp4_gemm_tc_v3(
        cudaStream_t st,
        const uint16_t* X, const uint8_t* W, const uint8_t* S, float tensor_scale,
        uint16_t* out_bf16, float* out_f32,
        int M, int N, int K, int G_batch = 1) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("moe_down_prefill_v3", M, N, K);
    const dim3 grid((N + 127) / 128, (M + 63) / 64, G_batch);
    if (cfg.stages == 2) {
        nvfp4_bf16_gemm_tc_v3<2><<<grid, 256, nvfp4_tc::CfgT<2, 1>::SMEM, st>>>(
            X, W, S, tensor_scale, out_bf16, out_f32, M, N, K);
    } else {
        nvfp4_bf16_gemm_tc_v3<3><<<grid, 256, nvfp4_tc::CfgT<3, 1>::SMEM, st>>>(
            X, W, S, tensor_scale, out_bf16, out_f32, M, N, K);
    }
}

inline void launch_mxfp4_linear_v3(
        cudaStream_t st,
        const uint16_t* X_bf16, uint8_t* scratch_q, uint8_t* scratch_s8,
        const uint8_t* W, const uint8_t* WS,
        uint16_t* out_bf16, float* out_f32,
        int M, int N, int K, int G_batch = 1, bool force_gemm = false) {
    if (!force_gemm && M <= 32) {
        dispatch_mxfp4_decode_v3(
            st, X_bf16, reinterpret_cast<const uint32_t*>(W), WS,
            out_bf16, out_f32, M, N, K, G_batch);
    } else {
        const int total_blks = G_batch * M * (K >> 5);
        act_quant_fp8_g32_v3<<<(total_blks + 31) / 32, 256, 0, st>>>(
            X_bf16, scratch_q, scratch_s8, G_batch * M, K);
        dispatch_mxfp4_gemm_tc_v3(
            st, scratch_q, scratch_s8, W, WS, out_bf16, out_f32, M, N, K, G_batch);
    }
}

inline void launch_nvfp4_linear_v3(
        cudaStream_t st,
        const uint16_t* X_bf16,
        const uint8_t* W, const uint8_t* S, float tensor_scale,
        uint16_t* out_bf16, float* out_f32,
        int M, int N, int K, int G_batch = 1, bool force_gemm = false) {
    if (!force_gemm && M <= 32) {
        dispatch_nvfp4_decode_v3(
            st, X_bf16, reinterpret_cast<const uint32_t*>(W), S, tensor_scale,
            out_bf16, out_f32, M, N, K, G_batch);
    } else {
        dispatch_nvfp4_gemm_tc_v3(
            st, X_bf16, W, S, tensor_scale, out_bf16, out_f32, M, N, K, G_batch);
    }
}

inline void dispatch_nvfp4_moe_gu_prefill_v3(
        cudaStream_t st, int n_rows, int exp_w_local, int max_tiles64,
        const uint16_t* X_bf16,
        const int32_t* off, const int32_t* erow,
        const int2* tiles64, const int32_t* ntiles64,
        const uint8_t* experts_pack,
        const float* exp_ts1, const float* exp_ts3,
        uint16_t* mid_bf16,
        ExpLayout layout, uint32_t act_mode = 0u, float act_limit = 0.0f) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup(
        "moe_gu_prefill_v3f", n_rows, exp_w_local, (int)layout.hidden);
    const dim3 grid((exp_w_local + 127) / 128, max_tiles64);
    if (cfg.stages == 3) {
        nvfp4_moe_gu_prefill_v3<3><<<grid, 256, nvfp4_tc::CfgT<3, 2>::SMEM, st>>>(
            X_bf16, off, erow, tiles64, ntiles64, experts_pack, exp_ts1, exp_ts3, mid_bf16,
            layout, act_mode, act_limit);
    } else {
        nvfp4_moe_gu_prefill_v3<2><<<grid, 256, nvfp4_tc::CfgT<2, 2>::SMEM, st>>>(
            X_bf16, off, erow, tiles64, ntiles64, experts_pack, exp_ts1, exp_ts3, mid_bf16,
            layout, act_mode, act_limit);
    }
}

inline void dispatch_nvfp4_moe_down_prefill_v3(
        cudaStream_t st, int n_rows, int h_dim, int max_tiles64,
        const uint16_t* mid_bf16,
        const int32_t* off, const int32_t* erow,
        const int32_t* ek, const float* ewt,
        const int2* tiles64, const int32_t* ntiles64,
        const uint8_t* experts_pack,
        const float* exp_ts2,
        float* eout,
        ExpLayout layout, int topk) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup(
        "moe_down_prefill_v3", n_rows, h_dim, (int)layout.inter);
    const dim3 grid((h_dim + 127) / 128, max_tiles64);
    if (cfg.stages == 2) {
        nvfp4_moe_down_prefill_v3<2><<<grid, 256, nvfp4_tc::CfgT<2, 1>::SMEM, st>>>(
            mid_bf16, off, erow, ek, ewt, tiles64, ntiles64, experts_pack, exp_ts2, eout, layout, topk);
    } else {
        nvfp4_moe_down_prefill_v3<3><<<grid, 256, nvfp4_tc::CfgT<3, 1>::SMEM, st>>>(
            mid_bf16, off, erow, ek, ewt, tiles64, ntiles64, experts_pack, exp_ts2, eout, layout, topk);
    }
}

// ============================================================================
// Unified opt_v3 Linear Dispatchers (B=1..32 Batch-Invariant Decode + Fast Prefill)
// ============================================================================
inline void launch_fp8_linear_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8, const uint8_t* w, const uint8_t* ws,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, int G_batch = 1, bool force_gemm = false) {
    if (!force_gemm && M <= 32) {
        // Strict batch invariance across M=1..32 with single weight read!
        dispatch_fp8_decode_v3(st, q, s8, w, ws, out_bf16, out_f32, M, N, K, G_batch);
    } else if (M >= 128 && (N % 128 == 0)) {
        dispatch_fp8_gemm_bm128_v3(st, q, s8, w, ws, out_bf16, out_f32, M, N, K, G_batch);
    } else {
        dim3 grid(N / fp8_cfg::BN, (M + fp8_cfg::BM - 1) / fp8_cfg::BM, G_batch);
        fp8_gemm_sm120<<<grid, 256, fp8_cfg::SMEM, st>>>(q, s8, w, ws, out_bf16, out_f32, M, N, K);
    }
}

inline void launch_fp8_dual_decode_v3(
        cudaStream_t st,
        const uint8_t* q, const uint8_t* s8,
        const uint8_t* w0, const uint8_t* ws0, uint16_t* out0, int N0,
        const uint8_t* w1, const uint8_t* ws1, uint16_t* out1, int N1,
        int M, int K) {
    dispatch_fp8_decode_dual_v3(st, q, s8, w0, ws0, out0, N0, w1, ws1, out1, N1, M, K);
}

inline void launch_bf16_linear_v3(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W,
        uint16_t* out_bf16, float* out_f32, int M, int N, int K, bool force_gemm = false,
        float* d_sk_scratch = nullptr) {
    if (!force_gemm && M <= 32) {
        if (d_sk_scratch && K >= 1024 && ((K & 63) == 0) && (N % 16 == 0) && N <= 512) {
            dispatch_bf16_decode_sk_v3(st, X, W, d_sk_scratch, out_bf16, out_f32, M, N, K);
        } else {
            dispatch_bf16_decode_v3(st, X, W, out_bf16, out_f32, M, N, K);
        }
    } else if (M >= 64 && (K % 64 == 0)) {
        dispatch_bf16_gemm_v3(st, X, W, out_bf16, out_f32, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
        bf16_gemm_sm120<<<grid, 256, 0, st>>>(X, W, out_bf16, out_f32, M, N, K);
    }
}

} // namespace k120_v3
