// SPDX-License-Identifier: Apache-2.0
#pragma once
// ============================================================================
// Amazon Ergo (1.1T / 55B Active MXFP4) & Ergo-DSpark (5-layer Qwen3-GQA)
// Native NVIDIA Blackwell (sm_120a / sm_121a) CUDA Kernels
//
// Authoritative math parity with Amazon-FMR/Ergo & vLLM/SGLang reference:
//   - FP32 residual stream + numerically stable ErgoResidual gated residual
//   - 3:1 Hybrid Local SWA-512 (interleaved GPT-J RoPE, theta=1e6) + Global NoPE
//   - Per-head QK RMSNorm (eps=1e-12, BF16 round) on all 64 layers
//   - Non-gated ReLU^2 MXFP4 routed experts + per-expert output RMSNorm
//   - Sigmoid + router_bias top-8 routing with unbiased renorm & sqrt(8) scaling
//   - Ergo-dspark 5-layer Qwen3-GQA (NeoX RoPE, SWA-32768) + Markov rank-256 + bias conf
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "kernels_afd_dspark.cuh"
#include "kernels_sm120_common.cuh"
#include "kernels_sm120_tc.cuh"

namespace k_ergo {

using sm120::bf16_to_f;
using sm120::cp16;
using sm120::cp4;
using sm120::cp_commit;
using sm120::cp_wait;
using sm120::f_to_bf16;
using sm120::f_to_e4m3;
using sm120::log2_ceil;
using sm120::mma_bf16_16x8x16;
using sm120::pow2i;
using sm120::warp_max;
using sm120::warp_sum;
using sm120::nvfp4_dot8_bf16;
using sm120::unpack4_e2m1_sh2_fast;

static constexpr uint32_t SWA_RING       = 1024u;
static constexpr uint32_t MAX_KV_SPLITS  = 64u;
static constexpr uint32_t KV_PAGE_SHIFT  = 8u;
static constexpr uint32_t KV_PAGE_SIZE   = 1u << KV_PAGE_SHIFT; // 256 tokens/page

__device__ __forceinline__ uint32_t kv_phys_pos(
        const int32_t* __restrict__ page_table,
        uint32_t max_pages,
        uint32_t slot,
        uint32_t logical_pos) {
    if (!page_table) return logical_pos;
    const uint32_t pg = (uint32_t)page_table[(size_t)slot * max_pages + (logical_pos >> KV_PAGE_SHIFT)];
    return (pg << KV_PAGE_SHIFT) | (logical_pos & (KV_PAGE_SIZE - 1u));
}
static constexpr uint32_t ERGO_HEAD_DIM  = 128u;
static constexpr uint32_t ERGO_TOPK      = 8u;
static constexpr uint32_t ERGO_EXPERTS   = 256u;

__device__ __forceinline__ float block_sum_256(float v, float* smem_w8) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0u) smem_w8[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float x = (lane < 8u) ? smem_w8[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
        if (lane == 0u) smem_w8[0] = x;
    }
    __syncthreads();
    return smem_w8[0];
}

__device__ __forceinline__ float block_sum_128(float v, float* smem_w4) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0u) smem_w4[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float x = (lane < 4u) ? smem_w4[lane] : 0.0f;
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        if (lane == 0u) smem_w4[0] = x;
    }
    __syncthreads();
    return smem_w4[0];
}

// ============================================================================
// 1. FP32 Residual RMSNorm -> BF16 (initial L0 entry & final norm helper)
// ============================================================================
__global__ __launch_bounds__(256) void ergo_rmsnorm_f32_to_bf16_kernel(
        const float* __restrict__ X,
        const float* __restrict__ W,
        uint16_t* __restrict__ Y,
        uint32_t R, uint32_t H, float eps) {
    __shared__ float sm[8];
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x;
    const float* x = X + (size_t)r * H;
    uint16_t* y = Y + (size_t)r * H;

    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    const float tot = block_sum_256(ss, sm);
    const float inv = rsqrtf(tot / (float)H + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        y[i] = f_to_bf16(x[i] * inv * W[i]);
    }
}

// ============================================================================
// 2. Fused Ergo Sublayer Boundary (`vllm_ops_norm.py` bit-exact match)
//    Optional shared RMSNorm (BF16 round) + add (BF16 round)
//    -> post_*_norm (FP32)
//    -> residual = branch_coef * branch + residual_coef * residual (FP32)
//    -> next_input = bf16(rmsnorm(residual, next_weight, eps))
// ============================================================================
template <bool HAS_SHARED, bool BRANCH_IS_F32, bool ROUND_BRANCH_BF16>
__global__ __launch_bounds__(256) void ergo_residual_norm_kernel(
        const float* __restrict__ branch_f32,
        const uint16_t* __restrict__ branch_bf16,
        const float* __restrict__ shared_f32,
        const float* __restrict__ shared_scale,
        const float* __restrict__ post_weight,
        const float* __restrict__ branch_coef,
        const float* __restrict__ residual_coef,
        const float* __restrict__ residual_in,
        const float* __restrict__ next_weight,
        float* __restrict__ residual_out,
        uint16_t* __restrict__ next_input,
        uint32_t R, uint32_t H, float eps) {
    __shared__ float sm[8];
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x;
    const size_t row_off = (size_t)r * H;

    // Fast register-resident path for H <= 8192 and H % 4 == 0 (Ergo H=8192 -> 8 float4s/thread!)
    if (H <= 8192u && (H & 3u) == 0u) {
        const uint32_t n_blks = (H + 1023u) >> 10;
        float4 b_reg[8];

        if constexpr (HAS_SHARED) {
            float4 sh_reg[8];
            float sh_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 raw = *reinterpret_cast<const float4*>(shared_f32 + row_off + c0);
                        // Round raw TP-reduced shared output to BF16 to match vllm_ops_norm.py & naive ref
                        const float4 s4 = make_float4(
                            bf16_to_f(f_to_bf16(raw.x)), bf16_to_f(f_to_bf16(raw.y)),
                            bf16_to_f(f_to_bf16(raw.z)), bf16_to_f(f_to_bf16(raw.w)));
                        sh_reg[bi] = s4;
                        sh_sq = fmaf(s4.x, s4.x, fmaf(s4.y, s4.y, fmaf(s4.z, s4.z, fmaf(s4.w, s4.w, sh_sq))));
                    } else {
                        sh_reg[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            const float sh_tot = block_sum_256(sh_sq, sm);
            const float sh_rstd = rsqrtf(sh_tot / (float)H + eps);

            float b_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        float4 bv;
                        if constexpr (BRANCH_IS_F32) {
                            bv = *reinterpret_cast<const float4*>(branch_f32 + row_off + c0);
                            if constexpr (ROUND_BRANCH_BF16) {
                                bv.x = bf16_to_f(f_to_bf16(bv.x));
                                bv.y = bf16_to_f(f_to_bf16(bv.y));
                                bv.z = bf16_to_f(f_to_bf16(bv.z));
                                bv.w = bf16_to_f(f_to_bf16(bv.w));
                            }
                        } else {
                            const uint2 u2 = *reinterpret_cast<const uint2*>(branch_bf16 + row_off + c0);
                            bv = make_float4(
                                bf16_to_f(u2.x & 0xFFFFu), bf16_to_f(u2.x >> 16),
                                bf16_to_f(u2.y & 0xFFFFu), bf16_to_f(u2.y >> 16));
                        }
                        const float4 sc = *reinterpret_cast<const float4*>(shared_scale + c0);
                        const float4 sh_n = make_float4(
                            bf16_to_f(f_to_bf16(sh_reg[bi].x * sh_rstd * sc.x)),
                            bf16_to_f(f_to_bf16(sh_reg[bi].y * sh_rstd * sc.y)),
                            bf16_to_f(f_to_bf16(sh_reg[bi].z * sh_rstd * sc.z)),
                            bf16_to_f(f_to_bf16(sh_reg[bi].w * sh_rstd * sc.w)));
                        const float4 sum_b = make_float4(
                            bf16_to_f(f_to_bf16(bv.x + sh_n.x)),
                            bf16_to_f(f_to_bf16(bv.y + sh_n.y)),
                            bf16_to_f(f_to_bf16(bv.z + sh_n.z)),
                            bf16_to_f(f_to_bf16(bv.w + sh_n.w)));
                        b_reg[bi] = sum_b;
                        b_sq = fmaf(sum_b.x, sum_b.x, fmaf(sum_b.y, sum_b.y, fmaf(sum_b.z, sum_b.z, fmaf(sum_b.w, sum_b.w, b_sq))));
                    } else {
                        b_reg[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            const float b_tot = block_sum_256(b_sq, sm);
            const float b_rstd = rsqrtf(b_tot / (float)H + eps);

            float r_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 pw = *reinterpret_cast<const float4*>(post_weight + c0);
                        const float4 bc = *reinterpret_cast<const float4*>(branch_coef + c0);
                        const float4 rc = *reinterpret_cast<const float4*>(residual_coef + c0);
                        const float4 ri = *reinterpret_cast<const float4*>(residual_in + row_off + c0);
                        const float4 bn = make_float4(
                            b_reg[bi].x * b_rstd * pw.x,
                            b_reg[bi].y * b_rstd * pw.y,
                            b_reg[bi].z * b_rstd * pw.z,
                            b_reg[bi].w * b_rstd * pw.w);
                        const float4 ro = make_float4(
                            fmaf(bc.x, bn.x, rc.x * ri.x),
                            fmaf(bc.y, bn.y, rc.y * ri.y),
                            fmaf(bc.z, bn.z, rc.z * ri.z),
                            fmaf(bc.w, bn.w, rc.w * ri.w));
                        *reinterpret_cast<float4*>(residual_out + row_off + c0) = ro;
                        b_reg[bi] = ro;
                        r_sq = fmaf(ro.x, ro.x, fmaf(ro.y, ro.y, fmaf(ro.z, ro.z, fmaf(ro.w, ro.w, r_sq))));
                    }
                }
            }
            const float r_tot = block_sum_256(r_sq, sm);
            const float r_rstd = rsqrtf(r_tot / (float)H + eps);
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 nw = *reinterpret_cast<const float4*>(next_weight + c0);
                        uint16_t o0 = f_to_bf16(b_reg[bi].x * r_rstd * nw.x);
                        uint16_t o1 = f_to_bf16(b_reg[bi].y * r_rstd * nw.y);
                        uint16_t o2 = f_to_bf16(b_reg[bi].z * r_rstd * nw.z);
                        uint16_t o3 = f_to_bf16(b_reg[bi].w * r_rstd * nw.w);
                        *reinterpret_cast<uint2*>(next_input + row_off + c0) =
                            make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16), (uint32_t)o2 | ((uint32_t)o3 << 16));
                    }
                }
            }
            return;
        } else {
            float b_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        float4 bv;
                        if constexpr (BRANCH_IS_F32) {
                            bv = *reinterpret_cast<const float4*>(branch_f32 + row_off + c0);
                            if constexpr (ROUND_BRANCH_BF16) {
                                bv.x = bf16_to_f(f_to_bf16(bv.x));
                                bv.y = bf16_to_f(f_to_bf16(bv.y));
                                bv.z = bf16_to_f(f_to_bf16(bv.z));
                                bv.w = bf16_to_f(f_to_bf16(bv.w));
                            }
                        } else {
                            const uint2 u2 = *reinterpret_cast<const uint2*>(branch_bf16 + row_off + c0);
                            bv = make_float4(
                                bf16_to_f(u2.x & 0xFFFFu), bf16_to_f(u2.x >> 16),
                                bf16_to_f(u2.y & 0xFFFFu), bf16_to_f(u2.y >> 16));
                        }
                        b_reg[bi] = bv;
                        b_sq = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, b_sq))));
                    } else {
                        b_reg[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            const float b_tot = block_sum_256(b_sq, sm);
            const float b_rstd = rsqrtf(b_tot / (float)H + eps);

            float r_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 pw = *reinterpret_cast<const float4*>(post_weight + c0);
                        const float4 bc = *reinterpret_cast<const float4*>(branch_coef + c0);
                        const float4 rc = *reinterpret_cast<const float4*>(residual_coef + c0);
                        const float4 ri = *reinterpret_cast<const float4*>(residual_in + row_off + c0);
                        const float4 bn = make_float4(
                            b_reg[bi].x * b_rstd * pw.x,
                            b_reg[bi].y * b_rstd * pw.y,
                            b_reg[bi].z * b_rstd * pw.z,
                            b_reg[bi].w * b_rstd * pw.w);
                        const float4 ro = make_float4(
                            fmaf(bc.x, bn.x, rc.x * ri.x),
                            fmaf(bc.y, bn.y, rc.y * ri.y),
                            fmaf(bc.z, bn.z, rc.z * ri.z),
                            fmaf(bc.w, bn.w, rc.w * ri.w));
                        *reinterpret_cast<float4*>(residual_out + row_off + c0) = ro;
                        b_reg[bi] = ro;
                        r_sq = fmaf(ro.x, ro.x, fmaf(ro.y, ro.y, fmaf(ro.z, ro.z, fmaf(ro.w, ro.w, r_sq))));
                    }
                }
            }
            const float r_tot = block_sum_256(r_sq, sm);
            const float r_rstd = rsqrtf(r_tot / (float)H + eps);
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 nw = *reinterpret_cast<const float4*>(next_weight + c0);
                        uint16_t o0 = f_to_bf16(b_reg[bi].x * r_rstd * nw.x);
                        uint16_t o1 = f_to_bf16(b_reg[bi].y * r_rstd * nw.y);
                        uint16_t o2 = f_to_bf16(b_reg[bi].z * r_rstd * nw.z);
                        uint16_t o3 = f_to_bf16(b_reg[bi].w * r_rstd * nw.w);
                        *reinterpret_cast<uint2*>(next_input + row_off + c0) =
                            make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16), (uint32_t)o2 | ((uint32_t)o3 << 16));
                    }
                }
            }
            return;
        }
    }

    // Generic fallback for arbitrary H
    float sh_rstd = 0.0f;
    if constexpr (HAS_SHARED) {
        float sh_sq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float s = bf16_to_f(f_to_bf16(shared_f32[row_off + i]));
            sh_sq = fmaf(s, s, sh_sq);
        }
        sh_rstd = rsqrtf(block_sum_256(sh_sq, sm) / (float)H + eps);
    }
    float b_sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float b = BRANCH_IS_F32 ? branch_f32[row_off + i] : bf16_to_f(branch_bf16[row_off + i]);
        if constexpr (BRANCH_IS_F32 && ROUND_BRANCH_BF16) b = bf16_to_f(f_to_bf16(b));
        if constexpr (HAS_SHARED) {
            float s = bf16_to_f(f_to_bf16(shared_f32[row_off + i]));
            float sn = bf16_to_f(f_to_bf16(s * sh_rstd * shared_scale[i]));
            b = bf16_to_f(f_to_bf16(b + sn));
        }
        b_sq = fmaf(b, b, b_sq);
    }
    const float b_rstd = rsqrtf(block_sum_256(b_sq, sm) / (float)H + eps);

    float r_sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float b = BRANCH_IS_F32 ? branch_f32[row_off + i] : bf16_to_f(branch_bf16[row_off + i]);
        if constexpr (BRANCH_IS_F32 && ROUND_BRANCH_BF16) b = bf16_to_f(f_to_bf16(b));
        if constexpr (HAS_SHARED) {
            float s = bf16_to_f(f_to_bf16(shared_f32[row_off + i]));
            float sn = bf16_to_f(f_to_bf16(s * sh_rstd * shared_scale[i]));
            b = bf16_to_f(f_to_bf16(b + sn));
        }
        float bn = b * b_rstd * post_weight[i];
        float ro = fmaf(branch_coef[i], bn, residual_coef[i] * residual_in[row_off + i]);
        residual_out[row_off + i] = ro;
        r_sq = fmaf(ro, ro, r_sq);
    }
    const float r_rstd = rsqrtf(block_sum_256(r_sq, sm) / (float)H + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        next_input[row_off + i] = f_to_bf16(residual_out[row_off + i] * r_rstd * next_weight[i]);
    }
}

// ============================================================================
// 3. DSpark Residual Tap Capture (`residual.to(bf16)` at layer entry) & ReLU^2
// ============================================================================
__global__ __launch_bounds__(256) void ergo_tap_residual_bf16_kernel(
        const float* __restrict__ residual,
        uint16_t* __restrict__ taps,
        uint32_t R, uint32_t H, uint32_t tap_idx, uint32_t n_taps) {
    const uint32_t r = blockIdx.y;
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    if (r >= R || d >= H) return;
    taps[((size_t)r * n_taps + tap_idx) * H + d] = f_to_bf16(residual[(size_t)r * H + d]);
}

__global__ __launch_bounds__(256) void ergo_relu2_bf16_kernel(
        uint16_t* __restrict__ X, size_t n) {
    const size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (idx >= n) return;
    float v = bf16_to_f(X[idx]);
    v = (v > 0.0f) ? (v * v) : 0.0f;
    X[idx] = f_to_bf16(v);
}

// ============================================================================
// 4. Fused QK RMSNorm (eps=1e-12) + Optional Interleaved GPT-J RoPE + KV Scatter
//    qkv_in: [R, (Hq + 2*Hkv) * 128] BF16
//    q_out:  [R, Hq, 128] BF16
//    k_ptrs / v_ptrs: per-slot pointers to [cache_cap, Hkv, 128] BF16
// ============================================================================
template <bool IS_LOCAL>
__global__ __launch_bounds__(128) void ergo_qk_norm_rope_kv_scatter_kernel(
        const uint16_t* __restrict__ qkv_in,
        const float* __restrict__ q_norm_w,
        const float* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,   // [64] FP32
        const int32_t* __restrict__ pos_arr,  // nullptr => start_pos + r
        const int32_t* __restrict__ row_slot, // nullptr => single_slot
        uint32_t start_pos,
        uint32_t single_slot,
        uint16_t* __restrict__ q_out,
        uint16_t** __restrict__ k_ptrs,
        uint16_t** __restrict__ v_ptrs,
        uint32_t R, uint32_t Hq, uint32_t Hkv, float eps,
        const int32_t* __restrict__ page_table = nullptr,
        uint32_t max_pages = 0u) {
    __shared__ float sm[4];
    const uint32_t r = blockIdx.y;
    const uint32_t h_blk = blockIdx.x;
    const uint32_t d = threadIdx.x; // 0..127
    if (r >= R || h_blk >= Hq + Hkv) return;

    const int32_t p = pos_arr ? pos_arr[r] : (int32_t)(start_pos + r);
    const uint32_t qkv_stride = (Hq + 2u * Hkv) * 128u;
    const uint16_t* qkv_row = qkv_in + (size_t)r * qkv_stride;

    if (h_blk < Hq) {
        const float raw = bf16_to_f(qkv_row[h_blk * 128u + d]);
        const float tot = block_sum_128(raw * raw, sm);
        const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        float qv = bf16_to_f(f_to_bf16(raw * inv * q_norm_w[d]));
        if constexpr (IS_LOCAL) {
            const float other = __shfl_xor_sync(0xffffffffu, qv, 1);
            const uint32_t pair = d >> 1;
            const float ang = (float)p * inv_freq[pair];
            const float c = cosf(ang);
            const float s = sinf(ang);
            qv = ((d & 1u) == 0u) ? (qv * c - other * s) : (other * s + qv * c);
        }
        q_out[((size_t)r * Hq + h_blk) * 128u + d] = f_to_bf16(qv);
    } else {
        const uint32_t kh = h_blk - Hq;
        const float raw_k = bf16_to_f(qkv_row[(Hq + kh) * 128u + d]);
        const float tot = block_sum_128(raw_k * raw_k, sm);
        const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        float kv = bf16_to_f(f_to_bf16(raw_k * inv * k_norm_w[d]));
        if constexpr (IS_LOCAL) {
            const float other = __shfl_xor_sync(0xffffffffu, kv, 1);
            const uint32_t pair = d >> 1;
            const float ang = (float)p * inv_freq[pair];
            const float c = cosf(ang);
            const float s = sinf(ang);
            kv = ((d & 1u) == 0u) ? (kv * c - other * s) : (other * s + kv * c);
        }
        if (p >= 0) {
            const uint32_t slot = row_slot ? (uint32_t)row_slot[r] : single_slot;
            const uint32_t dst_pos = IS_LOCAL
                ? ((uint32_t)p & (SWA_RING - 1u))
                : kv_phys_pos(page_table, max_pages, slot, (uint32_t)p);
            const uint32_t ptr_idx = (!IS_LOCAL && page_table) ? 0u : slot;
            const size_t kv_off = ((size_t)dst_pos * Hkv + kh) * 128u + d;
            k_ptrs[ptr_idx][kv_off] = f_to_bf16(kv);
            v_ptrs[ptr_idx][kv_off] = qkv_row[(Hq + Hkv + kh) * 128u + d];
        }
    }
}

// ============================================================================
// 5. Decode / Verify Attention Kernels (Local SWA-512 & Global Split-KV 1M)
// ============================================================================

// Local SWA-512 decode/verify: 4 warps (128 thr) per (head, row), 4 dims/lane
__global__ __launch_bounds__(128) void ergo_attn_decode_swa_kernel(
        const uint16_t* __restrict__ Q,
        uint16_t** __restrict__ k_ptrs,
        uint16_t** __restrict__ v_ptrs,
        const int32_t* __restrict__ pos_arr,
        const int32_t* __restrict__ row_slot,
        uint16_t* __restrict__ O,
        uint32_t R, uint32_t Hq, uint32_t Hkv, uint32_t local_window, float scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (h >= Hq || r >= R) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kh = h / (Hq / Hkv);

    const int32_t qpos = pos_arr[r];
    if (qpos < 0) return;
    const uint32_t slot = row_slot ? (uint32_t)row_slot[r] : 0u;
    const uint16_t* K_base = k_ptrs[slot];
    const uint16_t* V_base = v_ptrs[slot];

    const uint32_t k_end = (uint32_t)qpos + 1u;
    const uint32_t k_beg = (k_end > local_window) ? (k_end - local_window) : 0u;

    const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + ((size_t)r * Hq + h) * 128u + lane * 4u);
    const float q0 = bf16_to_f(q_u2.x & 0xFFFFu);
    const float q1 = bf16_to_f(q_u2.x >> 16);
    const float q2 = bf16_to_f(q_u2.y & 0xFFFFu);
    const float q3 = bf16_to_f(q_u2.y >> 16);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t kp = k_beg + warp; kp < k_end; kp += 4u) {
        const uint32_t rpos = kp & (SWA_RING - 1u);
        const size_t off = ((size_t)rpos * Hkv + kh) * 128u + lane * 4u;
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(K_base + off);
        float dot = q0 * bf16_to_f(k_u2.x & 0xFFFFu)
                  + q1 * bf16_to_f(k_u2.x >> 16)
                  + q2 * bf16_to_f(k_u2.y & 0xFFFFu)
                  + q3 * bf16_to_f(k_u2.y >> 16);
        dot = warp_sum(dot) * scale;

        const uint2 v_u2 = *reinterpret_cast<const uint2*>(V_base + off);
        const float v0 = bf16_to_f(v_u2.x & 0xFFFFu);
        const float v1 = bf16_to_f(v_u2.x >> 16);
        const float v2 = bf16_to_f(v_u2.y & 0xFFFFu);
        const float v3 = bf16_to_f(v_u2.y >> 16);

        if (dot > m) {
            const float e_old = (m == -INFINITY) ? 0.0f : expf(m - dot);
            l = l * e_old + 1.0f;
            a0 = fmaf(a0, e_old, v0);
            a1 = fmaf(a1, e_old, v1);
            a2 = fmaf(a2, e_old, v2);
            a3 = fmaf(a3, e_old, v3);
            m = dot;
        } else {
            const float p = expf(dot - m);
            l += p;
            a0 = fmaf(p, v0, a0);
            a1 = fmaf(p, v1, a1);
            a2 = fmaf(p, v2, a2);
            a3 = fmaf(p, v3, a3);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0u) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    sm_o[warp][lane * 4u + 0u] = a0;
    sm_o[warp][lane * 4u + 1u] = a1;
    sm_o[warp][lane * 4u + 2u] = a2;
    sm_o[warp][lane * 4u + 3u] = a3;
    __syncthreads();

    // All 128 threads compute 1 output dim each
    float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_all = 0.0f;
    float o_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            float fac = expf(sm_m[w] - m_all);
            l_all += sm_l[w] * fac;
            o_val = fmaf(sm_o[w][tid], fac, o_val);
        }
    }
    O[((size_t)r * Hq + h) * 128u + tid] = f_to_bf16((l_all > 0.0f) ? (o_val / l_all) : 0.0f);
}

// Global NoPE Split-KV FlashDecoding Stage 1 (GQA-grouped per KV head: 8x less GDDR7 K/V traffic at 1M ctx!)
// Match each token's single-request partition, independent of other slots.
// The longest position only determines the launch grid and scratch stride.
__host__ __device__ constexpr uint32_t kv_splits_at(uint32_t pos) {
    if (pos < 1024u) return 1u;
    const uint32_t count = 1u + (pos - 1u) / 512u;
    return count < MAX_KV_SPLITS ? count : MAX_KV_SPLITS;
}

// Grid: dim3(num_splits, Hkv, R), Block: 128 threads (4 warps).
// Each block loads K and V once per KV head `kh` and updates all `gqa = Hq / Hkv` (<= 8) query heads in registers.
__global__ __launch_bounds__(128) void ergo_attn_decode_global_split_kernel(
        const uint16_t* __restrict__ Q,
        uint16_t** __restrict__ k_ptrs,
        uint16_t** __restrict__ v_ptrs,
        const int32_t* __restrict__ pos_arr,
        const int32_t* __restrict__ row_slot,
        float* __restrict__ part_o,  // [R, Hq, num_splits, 128]
        float* __restrict__ part_m,  // [R, Hq, num_splits]
        float* __restrict__ part_l,  // [R, Hq, num_splits]
        uint16_t* __restrict__ O_direct, // used directly for every row with one split
        uint32_t R, uint32_t Hq, uint32_t Hkv, uint32_t num_splits, float scale,
        const int32_t* __restrict__ page_table = nullptr,
        uint32_t max_pages = 0u) {
    constexpr uint32_t MAX_GQA = 8u;
    const uint32_t sp = blockIdx.x;
    const uint32_t kh = blockIdx.y;
    const uint32_t r  = blockIdx.z;
    if (sp >= num_splits || kh >= Hkv || r >= R || Hkv == 0u) return;

    const uint32_t gqa = Hq / Hkv;
    if (gqa == 0u || gqa > MAX_GQA) return;
    const uint32_t h_base = kh * gqa;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t qpos = pos_arr[r];
    if (qpos < 0) return;
    const uint32_t k_total = (uint32_t)qpos + 1u;
    const uint32_t row_splits = kv_splits_at((uint32_t)qpos);
    if (sp >= row_splits) return;
    const uint32_t chunk = (k_total + row_splits - 1u) / row_splits;
    const uint32_t k_beg = min(sp * chunk, k_total);
    const uint32_t k_end = min(k_beg + chunk, k_total);

    if (k_beg >= k_end) {
        if (row_splits > 1u) {
            for (uint32_t gi = 0u; gi < gqa; ++gi) {
                const uint32_t h = h_base + gi;
                const size_t sp_idx = ((size_t)r * Hq + h) * num_splits + sp;
                if (tid == 0u) {
                    part_m[sp_idx] = -INFINITY;
                    part_l[sp_idx] = 0.0f;
                }
                part_o[sp_idx * 128u + tid] = 0.0f;
            }
        }
        return;
    }

    const uint32_t slot = row_slot ? (uint32_t)row_slot[r] : 0u;
    const uint32_t ptr_idx = page_table ? 0u : slot;
    const uint16_t* K_base = k_ptrs[ptr_idx];
    const uint16_t* V_base = v_ptrs[ptr_idx];

    float q0[MAX_GQA], q1[MAX_GQA], q2[MAX_GQA], q3[MAX_GQA];
    float m[MAX_GQA], l[MAX_GQA];
    float a0[MAX_GQA], a1[MAX_GQA], a2[MAX_GQA], a3[MAX_GQA];
    #pragma unroll
    for (uint32_t gi = 0u; gi < MAX_GQA; ++gi) {
        if (gi < gqa) {
            const uint32_t h = h_base + gi;
            const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + ((size_t)r * Hq + h) * 128u + lane * 4u);
            q0[gi] = bf16_to_f(q_u2.x & 0xFFFFu);
            q1[gi] = bf16_to_f(q_u2.x >> 16);
            q2[gi] = bf16_to_f(q_u2.y & 0xFFFFu);
            q3[gi] = bf16_to_f(q_u2.y >> 16);
        } else {
            q0[gi] = q1[gi] = q2[gi] = q3[gi] = 0.0f;
        }
        m[gi] = -INFINITY;
        l[gi] = 0.0f;
        a0[gi] = a1[gi] = a2[gi] = a3[gi] = 0.0f;
    }

    for (uint32_t kp = k_beg + warp; kp < k_end; kp += 4u) {
        const uint32_t phys_kp = kv_phys_pos(page_table, max_pages, slot, kp);
        const size_t off = ((size_t)phys_kp * Hkv + kh) * 128u + lane * 4u;
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(K_base + off);
        const float k0 = bf16_to_f(k_u2.x & 0xFFFFu);
        const float k1 = bf16_to_f(k_u2.x >> 16);
        const float k2 = bf16_to_f(k_u2.y & 0xFFFFu);
        const float k3 = bf16_to_f(k_u2.y >> 16);

        const uint2 v_u2 = *reinterpret_cast<const uint2*>(V_base + off);
        const float v0 = bf16_to_f(v_u2.x & 0xFFFFu);
        const float v1 = bf16_to_f(v_u2.x >> 16);
        const float v2 = bf16_to_f(v_u2.y & 0xFFFFu);
        const float v3 = bf16_to_f(v_u2.y >> 16);

        #pragma unroll
        for (uint32_t gi = 0u; gi < MAX_GQA; ++gi) {
            if (gi >= gqa) break;
            float dot = q0[gi] * k0 + q1[gi] * k1 + q2[gi] * k2 + q3[gi] * k3;
            dot = warp_sum(dot) * scale;
            if (dot > m[gi]) {
                const float e_old = (m[gi] == -INFINITY) ? 0.0f : expf(m[gi] - dot);
                l[gi] = l[gi] * e_old + 1.0f;
                a0[gi] = fmaf(a0[gi], e_old, v0);
                a1[gi] = fmaf(a1[gi], e_old, v1);
                a2[gi] = fmaf(a2[gi], e_old, v2);
                a3[gi] = fmaf(a3[gi], e_old, v3);
                m[gi] = dot;
            } else {
                const float p = expf(dot - m[gi]);
                l[gi] += p;
                a0[gi] = fmaf(p, v0, a0[gi]);
                a1[gi] = fmaf(p, v1, a1[gi]);
                a2[gi] = fmaf(p, v2, a2[gi]);
                a3[gi] = fmaf(p, v3, a3[gi]);
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    for (uint32_t gi = 0u; gi < gqa; ++gi) {
        if (gi > 0u) __syncthreads();
        if (lane == 0u) {
            sm_m[warp] = m[gi];
            sm_l[warp] = l[gi];
        }
        sm_o[warp][lane * 4u + 0u] = a0[gi];
        sm_o[warp][lane * 4u + 1u] = a1[gi];
        sm_o[warp][lane * 4u + 2u] = a2[gi];
        sm_o[warp][lane * 4u + 3u] = a3[gi];
        __syncthreads();

        const float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float l_all = 0.0f;
        float o_val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                const float fac = expf(sm_m[w] - m_all);
                l_all += sm_l[w] * fac;
                o_val = fmaf(sm_o[w][tid], fac, o_val);
            }
        }

        const uint32_t h = h_base + gi;
        if (row_splits == 1u) {
            O_direct[((size_t)r * Hq + h) * 128u + tid] = f_to_bf16((l_all > 0.0f) ? (o_val / l_all) : 0.0f);
        } else {
            const size_t sp_idx = ((size_t)r * Hq + h) * num_splits + sp;
            if (tid == 0u) {
                part_m[sp_idx] = m_all;
                part_l[sp_idx] = l_all;
            }
            part_o[sp_idx * 128u + tid] = o_val;
        }
    }
}

__global__ __launch_bounds__(128) void ergo_attn_decode_global_reduce_kernel(
        const float* __restrict__ part_o,
        const float* __restrict__ part_m,
        const float* __restrict__ part_l,
        uint16_t* __restrict__ O,
        uint32_t R, uint32_t Hq, uint32_t num_splits,
        const int32_t* __restrict__ pos_arr) {
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..127
    if (h >= Hq || r >= R) return;

    if (pos_arr[r] < 0) return;
    const uint32_t row_splits = kv_splits_at((uint32_t)pos_arr[r]);
    if (row_splits == 1u) return;  // Written directly by the split kernel.
    const size_t base = ((size_t)r * Hq + h) * num_splits;
    float m_all = -INFINITY;
    for (uint32_t sp = 0u; sp < row_splits; ++sp) {
        if (part_l[base + sp] > 0.0f) {
            m_all = fmaxf(m_all, part_m[base + sp]);
        }
    }
    float l_all = 0.0f;
    float o_val = 0.0f;
    for (uint32_t sp = 0u; sp < row_splits; ++sp) {
        const float lp = part_l[base + sp];
        if (lp > 0.0f) {
            const float fac = expf(part_m[base + sp] - m_all);
            l_all += lp * fac;
            o_val = fmaf(part_o[(base + sp) * 128u + d], fac, o_val);
        }
    }
    O[((size_t)r * Hq + h) * 128u + d] = f_to_bf16((l_all > 0.0f) ? (o_val / l_all) : 0.0f);
}

// ============================================================================
// 6. Tiled Blackwell BF16 Tensor-Core FlashAttention Prefill (SWA-512 & Global)
//    BQ=64 (4 warps x 16 rows), BK=64, D=128, P stays 100% in registers!
// ============================================================================
template <bool IS_LOCAL>
__global__ __launch_bounds__(128) void ergo_flash_attn_prefill_kernel(
        const uint16_t* __restrict__ Q,       // [T, Hq, 128]
        const uint16_t* __restrict__ K_cache, // [cache_cap, Hkv, 128]
        const uint16_t* __restrict__ V_cache, // [cache_cap, Hkv, 128]
        uint16_t* __restrict__ O,             // [T, Hq, 128]
        uint32_t T, uint32_t start_pos, uint32_t Hq, uint32_t Hkv,
        uint32_t local_window, float scale,
        const int32_t* __restrict__ slot_page_table = nullptr) {
    constexpr int BQ = 64, BK = 64, D = 128;
    const uint32_t q_blk = blockIdx.x * BQ;
    const uint32_t h = blockIdx.y;
    if (q_blk >= T || h >= Hq) return;

    const uint32_t kh = h / (Hq / Hkv);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2; // 0..7
    const uint32_t t = lane & 3u; // 0..3

    // Load this warp's 16 query rows into registers as 8 chunks of 16 dims (4 uint32s each = 32 regs)
    const uint32_t qr0 = q_blk + warp * 16u + g;
    const uint32_t qr1 = qr0 + 8u;
    const bool q0_ok = (qr0 < T);
    const bool q1_ok = (qr1 < T);
    const uint32_t qpos0 = start_pos + qr0;
    const uint32_t qpos1 = start_pos + qr1;

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        const uint32_t d0 = dk * 16u + t * 2u;
        const uint32_t d1 = d0 + 8u;
        if (q0_ok) {
            const uint16_t* qp = Q + ((size_t)qr0 * Hq + h) * D;
            q_reg[dk][0] = *reinterpret_cast<const uint32_t*>(qp + d0);
            q_reg[dk][2] = *reinterpret_cast<const uint32_t*>(qp + d1);
        } else {
            q_reg[dk][0] = 0u;
            q_reg[dk][2] = 0u;
        }
        if (q1_ok) {
            const uint16_t* qp = Q + ((size_t)qr1 * Hq + h) * D;
            q_reg[dk][1] = *reinterpret_cast<const uint32_t*>(qp + d0);
            q_reg[dk][3] = *reinterpret_cast<const uint32_t*>(qp + d1);
        } else {
            q_reg[dk][1] = 0u;
            q_reg[dk][3] = 0u;
        }
    }

    // Shared memory tiles for K and V: [64][136] BF16 each = 34 KiB total (2 blocks/SM!)
    __shared__ uint16_t sK[BK][D + 8];
    __shared__ uint16_t sV[BK][D + 8];

    // Output accumulator: 16 tiles of 16x8 = 64 floats/thread
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const uint32_t blk_q_first = start_pos + q_blk;
    const uint32_t blk_q_last  = start_pos + min(q_blk + BQ, T) - 1u;
    const uint32_t k_start_all = (IS_LOCAL && blk_q_first + 1u > local_window)
                                 ? (blk_q_first + 1u - local_window) : 0u;
    const uint32_t k_end_all   = blk_q_last + 1u;

    for (uint32_t k0 = k_start_all; k0 < k_end_all; k0 += BK) {
        const uint32_t kn = min((uint32_t)BK, k_end_all - k0);
        // Load K[k0..k0+kn) and V[k0..k0+kn) cooperatively (128 threads x 8 uint4s/row = 1024 uint4s -> 8 iters)
        for (uint32_t idx = tid; idx < BK * 16u; idx += 128u) {
            const uint32_t r_loc = idx >> 4;        // 0..63
            const uint32_t c8    = (idx & 15u) * 8u; // 0..120
            if (r_loc < kn) {
                const uint32_t kp = k0 + r_loc;
                const uint32_t slot_pos = IS_LOCAL
                    ? (kp & (SWA_RING - 1u))
                    : (slot_page_table
                        ? (((uint32_t)slot_page_table[kp >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (kp & (KV_PAGE_SIZE - 1u)))
                        : kp);
                const size_t kv_off = ((size_t)slot_pos * Hkv + kh) * D + c8;
                *reinterpret_cast<uint4*>(&sK[r_loc][c8]) = *reinterpret_cast<const uint4*>(K_cache + kv_off);
                *reinterpret_cast<uint4*>(&sV[r_loc][c8]) = *reinterpret_cast<const uint4*>(V_cache + kv_off);
            } else {
                *reinterpret_cast<uint4*>(&sK[r_loc][c8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sV[r_loc][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Compute S[16, 64] = Q[16, 128] @ K[64, 128]^T via 8 x 8 m16n8k16 MMAs
        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const uint32_t d0 = dk * 16u + t * 2u;
            const uint32_t d1 = d0 + 8u;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t kr = nt * 8u + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[kr][d0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[kr][d1]);
                mma_bf16_16x8x16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                 q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3], b0, b1);
            }
        }

        // Apply scale + causal (+ SWA) mask and compute tile max across 4 lanes (t=0..3)
        float m0_tile = -INFINITY, m1_tile = -INFINITY;
        const uint32_t min_k0 = (IS_LOCAL && qpos0 + 1u > local_window) ? (qpos0 + 1u - local_window) : 0u;
        const uint32_t min_k1 = (IS_LOCAL && qpos1 + 1u > local_window) ? (qpos1 + 1u - local_window) : 0u;

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t kc0 = k0 + nt * 8u + 2u * t;
            const uint32_t kc1 = kc0 + 1u;
            const bool v00 = q0_ok && (nt * 8u + 2u * t < kn) && (kc0 <= qpos0) && (!IS_LOCAL || kc0 >= min_k0);
            const bool v01 = q0_ok && (nt * 8u + 2u * t + 1u < kn) && (kc1 <= qpos0) && (!IS_LOCAL || kc1 >= min_k0);
            const bool v10 = q1_ok && (nt * 8u + 2u * t < kn) && (kc0 <= qpos1) && (!IS_LOCAL || kc0 >= min_k1);
            const bool v11 = q1_ok && (nt * 8u + 2u * t + 1u < kn) && (kc1 <= qpos1) && (!IS_LOCAL || kc1 >= min_k1);

            s_acc[nt][0] = v00 ? (s_acc[nt][0] * scale) : -INFINITY;
            s_acc[nt][1] = v01 ? (s_acc[nt][1] * scale) : -INFINITY;
            s_acc[nt][2] = v10 ? (s_acc[nt][2] * scale) : -INFINITY;
            s_acc[nt][3] = v11 ? (s_acc[nt][3] * scale) : -INFINITY;

            m0_tile = fmaxf(m0_tile, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffffu, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffffu, m1_tile, 2));

        // Online softmax rescale
        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float fac0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - m0_new);
        const float fac1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - m1_new);
        l0 *= fac0;
        l1 *= fac1;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= fac0;
            o_acc[dt][1] *= fac0;
            o_acc[dt][2] *= fac1;
            o_acc[dt][3] *= fac1;
        }
        m0 = m0_new;
        m1 = m1_new;

        // Compute P = exp(S - m_new) and pack directly into BF16 MMA A-fragments!
        uint32_t p_reg[4][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int n0 = kc * 2;
            const int n1 = n0 + 1;
            const float p00 = (s_acc[n0][0] == -INFINITY) ? 0.0f : expf(s_acc[n0][0] - m0);
            const float p01 = (s_acc[n0][1] == -INFINITY) ? 0.0f : expf(s_acc[n0][1] - m0);
            const float p02 = (s_acc[n1][0] == -INFINITY) ? 0.0f : expf(s_acc[n1][0] - m0);
            const float p03 = (s_acc[n1][1] == -INFINITY) ? 0.0f : expf(s_acc[n1][1] - m0);
            const float p10 = (s_acc[n0][2] == -INFINITY) ? 0.0f : expf(s_acc[n0][2] - m1);
            const float p11 = (s_acc[n0][3] == -INFINITY) ? 0.0f : expf(s_acc[n0][3] - m1);
            const float p12 = (s_acc[n1][2] == -INFINITY) ? 0.0f : expf(s_acc[n1][2] - m1);
            const float p13 = (s_acc[n1][3] == -INFINITY) ? 0.0f : expf(s_acc[n1][3] - m1);
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_reg[kc][0] = (uint32_t)f_to_bf16(p00) | ((uint32_t)f_to_bf16(p01) << 16);
            p_reg[kc][1] = (uint32_t)f_to_bf16(p10) | ((uint32_t)f_to_bf16(p11) << 16);
            p_reg[kc][2] = (uint32_t)f_to_bf16(p02) | ((uint32_t)f_to_bf16(p03) << 16);
            p_reg[kc][3] = (uint32_t)f_to_bf16(p12) | ((uint32_t)f_to_bf16(p13) << 16);
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        l0 += l0_tile;
        l1 += l1_tile;

        // O[16, 128] += P[16, 64] @ V[64, 128] via 4 x 16 m16n8k16 MMAs
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const uint32_t k_lo = kc * 16u + t * 2u;
            const uint32_t k_hi = k_lo + 8u;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const uint32_t dc = dt * 8u + g;
                const uint32_t b0 = (uint32_t)sV[k_lo][dc] | ((uint32_t)sV[k_lo + 1u][dc] << 16);
                const uint32_t b1 = (uint32_t)sV[k_hi][dc] | ((uint32_t)sV[k_hi + 1u][dc] << 16);
                mma_bf16_16x8x16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                                 p_reg[kc][0], p_reg[kc][1], p_reg[kc][2], p_reg[kc][3], b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const uint32_t c0 = dt * 8u + 2u * t;
        if (q0_ok) {
            uint16_t* op0 = O + ((size_t)qr0 * Hq + h) * D + c0;
            *reinterpret_cast<uint32_t*>(op0) =
                (uint32_t)f_to_bf16(o_acc[dt][0] * inv_l0) |
                ((uint32_t)f_to_bf16(o_acc[dt][1] * inv_l0) << 16);
        }
        if (q1_ok) {
            uint16_t* op1 = O + ((size_t)qr1 * Hq + h) * D + c0;
            *reinterpret_cast<uint32_t*>(op1) =
                (uint32_t)f_to_bf16(o_acc[dt][2] * inv_l1) |
                ((uint32_t)f_to_bf16(o_acc[dt][3] * inv_l1) << 16);
        }
    }
}

// ============================================================================
// 7. Ergo Sigmoid + Router Bias Top-8 Router
//    logits: [R, 256] FP32, router_bias: [256] FP32
//    scale_out: sqrt(8) for local MoE layers, 1.0f for remote Mac layers
//               (since Mac worker applies routed_scale when WTS_PRESCALED=0)
// ============================================================================
__global__ __launch_bounds__(256) void ergo_router_top8_kernel(
        const float* __restrict__ logits,
        const float* __restrict__ router_bias,
        uint32_t* __restrict__ picks,
        float* __restrict__ wts,
        uint32_t R, uint32_t E, uint32_t topk, float scale_out) {
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (r >= R) return;

    __shared__ float s_sc[256];
    __shared__ float s_biased[256];
    if (tid < E) {
        const float lg = logits[(size_t)r * E + tid];
        const float sc = 1.0f / (1.0f + expf(-lg));
        s_sc[tid] = sc;
        s_biased[tid] = sc + (router_bias ? router_bias[tid] : 0.0f);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t top_e[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        float top_b[8] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY,
                           -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        for (uint32_t i = 0u; i < E; ++i) {
            const float bv = s_biased[i];
            if (bv > top_b[topk - 1u]) {
                uint32_t p = topk - 1u;
                while (p > 0u && bv > top_b[p - 1u]) {
                    top_b[p] = top_b[p - 1u];
                    top_e[p] = top_e[p - 1u];
                    --p;
                }
                top_b[p] = bv;
                top_e[p] = i;
            }
        }
        float sum = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) sum += s_sc[top_e[k]];
        const float inv = (sum > 0.0f) ? (scale_out / sum) : 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) {
            picks[(size_t)r * topk + k] = top_e[k];
            wts[(size_t)r * topk + k]   = s_sc[top_e[k]] * inv;
        }
    }
}

// ============================================================================
// 8. Local EP=2 MoE Planner (groups local experts [e_start..e_start+e_count))
// ============================================================================
__global__ __launch_bounds__(256) void ergo_moe_plan_kernel(
        const uint32_t* __restrict__ picks,
        uint32_t R, uint32_t topk, uint32_t e_start, uint32_t e_count,
        int32_t* __restrict__ off,           // [e_count + 1]
        int32_t* __restrict__ erow,          // [R * topk]
        int32_t* __restrict__ row_k_to_loc,  // [R * topk] (-1 if non-local)
        int32_t* __restrict__ active_e,      // [e_count]
        int32_t* __restrict__ nactive,       // [1]
        int2* __restrict__ tiles64,          // [max_tiles] (local_e, m0)
        int32_t* __restrict__ ntiles64) {    // [1]
    __shared__ int32_t cnt[256];
    __shared__ int32_t start[256];
    __shared__ int32_t cur[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t pairs = R * topk;
    if (tid < e_count) {
        cnt[tid] = 0;
        cur[tid] = 0;
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t e = picks[p];
        if (e >= e_start && e < e_start + e_count) {
            atomicAdd(&cnt[e - e_start], 1);
        } else {
            row_k_to_loc[p] = -1;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t s = 0, na = 0, nt = 0;
        for (uint32_t le = 0u; le < e_count; ++le) {
            const int32_t c = cnt[le];
            start[le] = s;
            off[le] = s;
            if (c > 0) {
                active_e[na++] = (int32_t)le;
                if (tiles64) {
                    for (int32_t m0 = 0; m0 < c; m0 += 64) {
                        tiles64[nt++] = make_int2((int32_t)le, m0);
                    }
                }
            }
            s += c;
        }
        off[e_count] = s;
        nactive[0] = na;
        if (ntiles64) ntiles64[0] = nt;
    }
    __syncthreads();

    for (uint32_t p = tid; p < pairs; p += 256u) {
        const uint32_t e = picks[p];
        if (e >= e_start && e < e_start + e_count) {
            const uint32_t le = e - e_start;
            const int32_t loc = start[le] + atomicAdd(&cur[le], 1);
            erow[loc] = (int32_t)(p / topk);
            row_k_to_loc[p] = loc;
        }
    }
}

// ============================================================================
// 9. Local MoE MXFP4 Decode Kernels (Exact BF16 activations, non-gated ReLU^2)
//    up_proj: [E_local, inter, H/2], up_scale: [E_local, inter, H/32]
//    down_proj: [E_local, H, inter/2], down_scale: [E_local, H, inter/32]
//
//    Branchless bit-exact E2M1 -> half2*2^-14 unpack (identical to Metal 4):
//    Unpacks 32 weights ONCE per K-block outside the multi-row loop and uses a
//    register-lean cnt==1 fast path -> hits GDDR7 bandwidth roofline!
// ============================================================================
__device__ __forceinline__ void ergo_unpack8_e2m1_x2m14(uint32_t u, float out[8]) {
    const __half2 a = __halves2half2(
        __ushort_as_half((uint16_t)((((u << 9) & 0x0E00u) | ((u << 12) & 0x8000u)))),
        __ushort_as_half((uint16_t)((((u >> 7) & 0x0E00u) | ((u >> 4)  & 0x8000u)))));
    const __half2 b = __halves2half2(
        __ushort_as_half((uint16_t)((((u << 5) & 0x0E00u) | ((u << 8)  & 0x8000u)))),
        __ushort_as_half((uint16_t)((((u >> 11)& 0x0E00u) | ((u >> 8)  & 0x8000u)))));
    const __half2 c = __halves2half2(
        __ushort_as_half((uint16_t)((((u << 1) & 0x0E00u) | ((u << 4)  & 0x8000u)))),
        __ushort_as_half((uint16_t)((((u >> 15)& 0x0E00u) | ((u >> 12) & 0x8000u)))));
    const __half2 d = __halves2half2(
        __ushort_as_half((uint16_t)((((u >> 3) & 0x0E00u) | (u         & 0x8000u)))),
        __ushort_as_half((uint16_t)((((u >> 19)& 0x0E00u) | ((u >> 16) & 0x8000u)))));
    const float2 fa = __half22float2(a);
    const float2 fb = __half22float2(b);
    const float2 fc = __half22float2(c);
    const float2 fd = __half22float2(d);
    out[0] = fa.x; out[1] = fb.x; out[2] = fc.x; out[3] = fd.x;
    out[4] = fa.y; out[5] = fb.y; out[6] = fc.y; out[7] = fd.y;
}

__device__ __forceinline__ float ergo_dot8_bf16_unpacked(uint4 x_u4, const float w[8]) {
    const float x0 = bf16_to_f(x_u4.x & 0xFFFFu), x1 = bf16_to_f(x_u4.x >> 16);
    const float x2 = bf16_to_f(x_u4.y & 0xFFFFu), x3 = bf16_to_f(x_u4.y >> 16);
    const float x4 = bf16_to_f(x_u4.z & 0xFFFFu), x5 = bf16_to_f(x_u4.z >> 16);
    const float x6 = bf16_to_f(x_u4.w & 0xFFFFu), x7 = bf16_to_f(x_u4.w >> 16);
    const float s0 = fmaf(x0, w[0], fmaf(x1, w[1], fmaf(x2, w[2], x3 * w[3])));
    const float s1 = fmaf(x4, w[4], fmaf(x5, w[5], fmaf(x6, w[6], x7 * w[7])));
    return s0 + s1;
}

__device__ __forceinline__ float ergo_mxfp4_scaled_fma(float p, uint8_t e, float acc) {
    if ((uint32_t)e - 1u < 240u) {
        return fmaf(p, __uint_as_float(((uint32_t)e + 14u) << 23), acc);
    }
    if (e == 255u) return nanf("");
    const int d = (int)e - 127;
    const int d1 = d / 2;
    return fmaf(p * 16384.0f * pow2i(d1), pow2i(d - d1), acc);
}

template <int NW>
__global__ __launch_bounds__(NW * 32) void ergo_moe_up_relu2_decode_kernel(
        const uint16_t* __restrict__ X_bf16,
        const int32_t* __restrict__ off,
        const int32_t* __restrict__ erow,
        const int32_t* __restrict__ active_e,
        const int32_t* __restrict__ nactive,
        const uint8_t* __restrict__ up_w,
        const uint8_t* __restrict__ up_s,
        uint16_t* __restrict__ mid_bf16,
        uint32_t H, uint32_t inter) {
    const int32_t a = (int32_t)blockIdx.y;
    if (a >= *nactive) return;

    const int32_t le = active_e[a];
    const int32_t beg = off[le];
    const int32_t cnt = off[le + 1] - beg;
    if (cnt <= 0) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * (uint32_t)NW + warp;
    if (n >= inter) return;

    const uint32_t K32 = H >> 5;
    const uint32_t K_fp4 = H >> 1;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(up_w + ((size_t)le * inter + n) * K_fp4);
    const uint8_t* s_row = up_s + ((size_t)le * inter + n) * K32;

    if (cnt == 1) {
        const uint4* x_base = reinterpret_cast<const uint4*>(X_bf16 + (size_t)erow[beg] * H);
        float acc = 0.0f;
        for (uint32_t g = lane; g < K32; g += 32u) {
            const uint4 wv = w_row4[g];
            const uint8_t se = s_row[g];
            const uint4* xp = x_base + (size_t)g * 4u;
            float w8[8];
            ergo_unpack8_e2m1_x2m14(wv.x, w8); float d0 = ergo_dot8_bf16_unpacked(xp[0], w8);
            ergo_unpack8_e2m1_x2m14(wv.y, w8); d0 += ergo_dot8_bf16_unpacked(xp[1], w8);
            ergo_unpack8_e2m1_x2m14(wv.z, w8); float d1 = ergo_dot8_bf16_unpacked(xp[2], w8);
            ergo_unpack8_e2m1_x2m14(wv.w, w8); d1 += ergo_dot8_bf16_unpacked(xp[3], w8);
            acc = ergo_mxfp4_scaled_fma(d0 + d1, se, acc);
        }
        float v = warp_sum(acc);
        if (lane == 0u) {
            v = (v > 0.0f) ? (v * v) : 0.0f;
            mid_bf16[(size_t)beg * inter + n] = f_to_bf16(v);
        }
        return;
    }

    for (int32_t m0 = 0; m0 < cnt; m0 += 4) {
        const int32_t mn = min(4, cnt - m0);
        const uint4* xb[4];
        float acc[4] = {};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            xb[m] = (m < mn) ? reinterpret_cast<const uint4*>(X_bf16 + (size_t)erow[beg + m0 + m] * H) : nullptr;
        }

        for (uint32_t g = lane; g < K32; g += 32u) {
            const uint4 wv = w_row4[g];
            const uint8_t se = s_row[g];
            const size_t goff = (size_t)g * 4u;
            float d0[4] = {}, d1[4] = {};
            float w8[8];
            ergo_unpack8_e2m1_x2m14(wv.x, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d0[m] = ergo_dot8_bf16_unpacked(xb[m][goff + 0u], w8);
            ergo_unpack8_e2m1_x2m14(wv.y, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d0[m] += ergo_dot8_bf16_unpacked(xb[m][goff + 1u], w8);
            ergo_unpack8_e2m1_x2m14(wv.z, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d1[m] = ergo_dot8_bf16_unpacked(xb[m][goff + 2u], w8);
            ergo_unpack8_e2m1_x2m14(wv.w, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) {
                d1[m] += ergo_dot8_bf16_unpacked(xb[m][goff + 3u], w8);
                acc[m] = ergo_mxfp4_scaled_fma(d0[m] + d1[m], se, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mn) {
                float v = warp_sum(acc[m]);
                if (lane == 0u) {
                    v = (v > 0.0f) ? (v * v) : 0.0f;
                    mid_bf16[(size_t)(beg + m0 + m) * inter + n] = f_to_bf16(v);
                }
            }
        }
    }
}

template <int NW>
__global__ __launch_bounds__(NW * 32) void ergo_moe_down_decode_kernel(
        const uint16_t* __restrict__ mid_bf16,
        const int32_t* __restrict__ off,
        const int32_t* __restrict__ active_e,
        const int32_t* __restrict__ nactive,
        const uint8_t* __restrict__ down_w,
        const uint8_t* __restrict__ down_s,
        uint16_t* __restrict__ eout_bf16,
        uint32_t H, uint32_t inter) {
    const int32_t a = (int32_t)blockIdx.y;
    if (a >= *nactive) return;

    const int32_t le = active_e[a];
    const int32_t beg = off[le];
    const int32_t cnt = off[le + 1] - beg;
    if (cnt <= 0) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * (uint32_t)NW + warp;
    if (h >= H) return;

    const uint32_t K32 = inter >> 5;
    const uint32_t K_fp4 = inter >> 1;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(down_w + ((size_t)le * H + h) * K_fp4);
    const uint8_t* s_row = down_s + ((size_t)le * H + h) * K32;

    if (cnt == 1) {
        const uint4* m_base = reinterpret_cast<const uint4*>(mid_bf16 + (size_t)beg * inter);
        float acc = 0.0f;
        for (uint32_t g = lane; g < K32; g += 32u) {
            const uint4 wv = w_row4[g];
            const uint8_t se = s_row[g];
            const uint4* xp = m_base + (size_t)g * 4u;
            float w8[8];
            ergo_unpack8_e2m1_x2m14(wv.x, w8); float d0 = ergo_dot8_bf16_unpacked(xp[0], w8);
            ergo_unpack8_e2m1_x2m14(wv.y, w8); d0 += ergo_dot8_bf16_unpacked(xp[1], w8);
            ergo_unpack8_e2m1_x2m14(wv.z, w8); float d1 = ergo_dot8_bf16_unpacked(xp[2], w8);
            ergo_unpack8_e2m1_x2m14(wv.w, w8); d1 += ergo_dot8_bf16_unpacked(xp[3], w8);
            acc = ergo_mxfp4_scaled_fma(d0 + d1, se, acc);
        }
        float v = warp_sum(acc);
        if (lane == 0u) {
            eout_bf16[(size_t)beg * H + h] = f_to_bf16(v);
        }
        return;
    }

    for (int32_t m0 = 0; m0 < cnt; m0 += 4) {
        const int32_t mn = min(4, cnt - m0);
        const uint4* mb[4];
        float acc[4] = {};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            mb[m] = (m < mn) ? reinterpret_cast<const uint4*>(mid_bf16 + (size_t)(beg + m0 + m) * inter) : nullptr;
        }

        for (uint32_t g = lane; g < K32; g += 32u) {
            const uint4 wv = w_row4[g];
            const uint8_t se = s_row[g];
            const size_t goff = (size_t)g * 4u;
            float d0[4] = {}, d1[4] = {};
            float w8[8];
            ergo_unpack8_e2m1_x2m14(wv.x, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d0[m] = ergo_dot8_bf16_unpacked(mb[m][goff + 0u], w8);
            ergo_unpack8_e2m1_x2m14(wv.y, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d0[m] += ergo_dot8_bf16_unpacked(mb[m][goff + 1u], w8);
            ergo_unpack8_e2m1_x2m14(wv.z, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) d1[m] = ergo_dot8_bf16_unpacked(mb[m][goff + 2u], w8);
            ergo_unpack8_e2m1_x2m14(wv.w, w8);
            #pragma unroll
            for (int m = 0; m < 4; ++m) if (m < mn) {
                d1[m] += ergo_dot8_bf16_unpacked(mb[m][goff + 3u], w8);
                acc[m] = ergo_mxfp4_scaled_fma(d0[m] + d1[m], se, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < mn) {
                float v = warp_sum(acc[m]);
                if (lane == 0u) {
                    eout_bf16[(size_t)(beg + m0 + m) * H + h] = f_to_bf16(v);
                }
            }
        }
    }
}

inline void dispatch_ergo_moe_up_decode(
        cudaStream_t st, uint32_t R, uint32_t max_act,
        const uint16_t* X_bf16, const int32_t* off, const int32_t* erow,
        const int32_t* active_e, const int32_t* nactive,
        const uint8_t* up_w, const uint8_t* up_s, uint16_t* mid_bf16,
        uint32_t H, uint32_t inter) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("ergo_moe_up_decode", (int)R, (int)inter, (int)H);
    const int nw = hybridafd::cuda_tuning::sanitize_fp8_nw(cfg.nw, 4);
    if (nw == 2) {
        ergo_moe_up_relu2_decode_kernel<2><<<dim3((inter + 1u) / 2u, max_act), 64, 0, st>>>(
            X_bf16, off, erow, active_e, nactive, up_w, up_s, mid_bf16, H, inter);
    } else if (nw == 8) {
        ergo_moe_up_relu2_decode_kernel<8><<<dim3((inter + 7u) / 8u, max_act), 256, 0, st>>>(
            X_bf16, off, erow, active_e, nactive, up_w, up_s, mid_bf16, H, inter);
    } else {
        ergo_moe_up_relu2_decode_kernel<4><<<dim3((inter + 3u) / 4u, max_act), 128, 0, st>>>(
            X_bf16, off, erow, active_e, nactive, up_w, up_s, mid_bf16, H, inter);
    }
}

inline void dispatch_ergo_moe_down_decode(
        cudaStream_t st, uint32_t R, uint32_t max_act,
        const uint16_t* mid_bf16, const int32_t* off,
        const int32_t* active_e, const int32_t* nactive,
        const uint8_t* down_w, const uint8_t* down_s, uint16_t* eout_bf16,
        uint32_t H, uint32_t inter) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("ergo_moe_down_decode", (int)R, (int)H, (int)inter);
    const int nw = hybridafd::cuda_tuning::sanitize_fp8_nw(cfg.nw, 4);
    if (nw == 2) {
        ergo_moe_down_decode_kernel<2><<<dim3((H + 1u) / 2u, max_act), 64, 0, st>>>(
            mid_bf16, off, active_e, nactive, down_w, down_s, eout_bf16, H, inter);
    } else if (nw == 8) {
        ergo_moe_down_decode_kernel<8><<<dim3((H + 7u) / 8u, max_act), 256, 0, st>>>(
            mid_bf16, off, active_e, nactive, down_w, down_s, eout_bf16, H, inter);
    } else {
        ergo_moe_down_decode_kernel<4><<<dim3((H + 3u) / 4u, max_act), 128, 0, st>>>(
            mid_bf16, off, active_e, nactive, down_w, down_s, eout_bf16, H, inter);
    }
}

// ============================================================================
// 10. Local MoE Blackwell MXFP4 Tensor-Core Prefill Kernels (Non-Gated ReLU^2)
//     BM=64, BN=128, WGM=2, WGN=4, KBS=4, STAGES=2 -> 34.3 KiB SMEM (2 blocks/SM!)
// ============================================================================
struct ErgoMxCfg {
    static constexpr int BM = 64, BN = 128, WGM = 2, WGN = 4, KBS = 4, STAGES = 2;
    static constexpr int WM = BM / WGM, WN = BN / WGN, MT = WM / 16, NT = WN / 8;
    static constexpr int SA = KBS * 32, SB = KBS * 16; // 128B, 64B
    static constexpr int A_BYTES = BM * SA;            // 8192B
    static constexpr int B_BYTES = BN * SB;            // 8192B
    static constexpr int AS_BYTES = BM * 4;            // 256B
    static constexpr int WS_BYTES = BN * 4;            // 512B
    static constexpr int STAGE = (A_BYTES + B_BYTES + AS_BYTES + WS_BYTES + 127) / 128 * 128; // 17152B
    static constexpr int SMEM = STAGES * STAGE;        // 34304B (< 48 KiB!)
    __device__ static __forceinline__ int pa(int r, int c) { return c ^ ((r & 3) << 1); }
    __device__ static __forceinline__ int pb(int r, int c) { return c ^ ((r >> 1) & 3); }
};

__global__ __launch_bounds__(256, 2) void ergo_moe_up_relu2_quant_prefill_kernel(
        const uint8_t* __restrict__ q, const uint8_t* __restrict__ s8,
        const int32_t* __restrict__ off, const int32_t* __restrict__ erow,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ up_w, const uint8_t* __restrict__ up_s,
        uint8_t* __restrict__ q2, uint8_t* __restrict__ s2,
        uint32_t H, uint32_t inter) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = ErgoMxCfg;
    const int2 tile = tiles[blockIdx.y];
    const int le = tile.x, m0 = tile.y, base = off[le], cnt = off[le + 1] - base;
    const int mvalid = min(C::BM, cnt - m0);
    const int c0 = blockIdx.x * C::BN;
    if (mvalid <= 0 || c0 >= (int)inter) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int H_blk = (int)(H >> 5), H_fp4 = (int)(H >> 1);
    const int I = (int)inter, I_blk = (int)(inter >> 5);

    __shared__ __align__(128) char dyn_smem[C::SMEM];
    __shared__ int srow[C::BM];
    if (tid < C::BM) srow[tid] = (tid < mvalid) ? erow[base + m0 + tid] : -1;
    __syncthreads();

    const uint8_t* w0 = up_w + (size_t)le * I * H_fp4;
    const uint8_t* ws0 = up_s + (size_t)le * I * H_blk;

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        uint32_t* WS = AS + C::BM;
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7, row = srow[r];
            bool ok = (row >= 0) && (kb0 * 32 + cc * 16 < (int)H);
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 q + (size_t)(ok ? row : 0) * H + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            int row = srow[tid];
            if (row >= 0 && kb0 + 3 < H_blk) cp4(AS + tid, s8 + (size_t)row * H_blk + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < C::BN * 4; c += 256) {
            int r = c >> 2, cc = c & 3, col = c0 + r;
            bool ok = (col < I) && (kb0 * 16 + cc * 16 < H_fp4);
            cp16(B + r * C::SB + C::pb(r, cc) * 16,
                 w0 + (size_t)(ok ? col : 0) * H_fp4 + kb0 * 16 + cc * 16, ok);
        }
        if (tid < C::BN) {
            int col = c0 + tid;
            if (col < I && kb0 + 3 < H_blk) cp4(WS + tid, ws0 + (size_t)col * H_blk + kb0, true);
            else WS[tid] = 0x7f7f7f7fu;
        }
    };

    const int nst = (H_blk + 3) / 4;
    load_stage(dyn_smem, 0);
    cp_commit();
    for (int st = 0; st < nst; ++st) {
        cp_wait<0>();
        __syncthreads();
        if (st + 1 < nst) {
            load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4);
            cp_commit();
        }
        const char* A = dyn_smem + (st & 1) * C::STAGE;
        const char* B = A + C::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
        const uint32_t* WS = AS + C::BM;

        uint32_t sa4[C::MT];
        #pragma unroll
        for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];

        #define ERGO_UP_STEP(KK) do { \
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
        ERGO_UP_STEP(0); ERGO_UP_STEP(1); ERGO_UP_STEP(2); ERGO_UP_STEP(3);
        #undef ERGO_UP_STEP
    }
    cp_wait<0>();
    __syncthreads();

    uint16_t* hsm = reinterpret_cast<uint16_t*>(dyn_smem);
    auto relu2_bf16 = [](float x) -> uint16_t {
        float r = (x > 0.0f) ? (x * x) : 0.0f;
        return f_to_bf16(r);
    };
    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = wn * C::WN + j * 8 + 2 * t;
            if (r0 < mvalid) {
                *reinterpret_cast<uint32_t*>(&hsm[r0 * 128 + col0]) =
                    (uint32_t)relu2_bf16(acc[i][j][0]) | ((uint32_t)relu2_bf16(acc[i][j][1]) << 16);
            }
            if (r1 < mvalid) {
                *reinterpret_cast<uint32_t*>(&hsm[r1 * 128 + col0]) =
                    (uint32_t)relu2_bf16(acc[i][j][2]) | ((uint32_t)relu2_bf16(acc[i][j][3]) << 16);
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

__global__ __launch_bounds__(256, 2) void ergo_moe_down_prefill_kernel(
        const uint8_t* __restrict__ q2, const uint8_t* __restrict__ s2,
        const int32_t* __restrict__ off,
        const int2* __restrict__ tiles, const int32_t* __restrict__ ntiles,
        const uint8_t* __restrict__ down_w, const uint8_t* __restrict__ down_s,
        uint16_t* __restrict__ eout_bf16,
        uint32_t H, uint32_t inter) {
    const int nt = *ntiles;
    if ((int)blockIdx.y >= nt) return;
    using C = ErgoMxCfg;
    const int2 tile = tiles[blockIdx.y];
    const int le = tile.x, m0 = tile.y, base = off[le], cnt = off[le + 1] - base;
    const int mvalid = min(C::BM, cnt - m0);
    const int c0 = blockIdx.x * C::BN;
    if (mvalid <= 0 || c0 >= (int)H) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp / C::WGN, wn = warp % C::WGN;
    const int I = (int)inter, I_blk = (int)(inter >> 5), I_fp4 = (int)(inter >> 1);

    __shared__ __align__(128) char dyn_smem[C::SMEM];

    const uint8_t* w2 = down_w + (size_t)le * H * I_fp4;
    const uint8_t* ws2 = down_s + (size_t)le * H * I_blk;

    float acc[C::MT][C::NT][4] = {};
    auto load_stage = [&](char* st, int kb0) {
        char* A = st;
        char* B = A + C::A_BYTES;
        uint32_t* AS = reinterpret_cast<uint32_t*>(B + C::B_BYTES);
        uint32_t* WS = AS + C::BM;
        #pragma unroll
        for (int c = tid; c < C::BM * 8; c += 256) {
            int r = c >> 3, cc = c & 7;
            bool ok = (r < mvalid) && (kb0 * 32 + cc * 16 < I);
            int loc = base + m0 + r;
            cp16(A + r * C::SA + C::pa(r, cc) * 16,
                 q2 + (size_t)(ok ? loc : 0) * I + kb0 * 32 + cc * 16, ok);
        }
        if (tid < C::BM) {
            if (tid < mvalid && kb0 + 3 < I_blk) cp4(AS + tid, s2 + (size_t)(base + m0 + tid) * I_blk + kb0, true);
            else AS[tid] = 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int c = tid; c < C::BN * 4; c += 256) {
            int r = c >> 2, cc = c & 3, col = c0 + r;
            bool ok = (col < (int)H) && (kb0 * 16 + cc * 16 < I_fp4);
            cp16(B + r * C::SB + C::pb(r, cc) * 16,
                 w2 + (size_t)(ok ? col : 0) * I_fp4 + kb0 * 16 + cc * 16, ok);
        }
        if (tid < C::BN) {
            int col = c0 + tid;
            if (col < (int)H && kb0 + 3 < I_blk) cp4(WS + tid, ws2 + (size_t)col * I_blk + kb0, true);
            else WS[tid] = 0x7f7f7f7fu;
        }
    };

    const int nst = (I_blk + 3) / 4;
    load_stage(dyn_smem, 0);
    cp_commit();
    for (int st = 0; st < nst; ++st) {
        cp_wait<0>();
        __syncthreads();
        if (st + 1 < nst) {
            load_stage(dyn_smem + ((st + 1) & 1) * C::STAGE, (st + 1) * 4);
            cp_commit();
        }
        const char* A = dyn_smem + (st & 1) * C::STAGE;
        const char* B = A + C::A_BYTES;
        const uint32_t* AS = reinterpret_cast<const uint32_t*>(B + C::B_BYTES);
        const uint32_t* WS = AS + C::BM;

        uint32_t sa4[C::MT];
        #pragma unroll
        for (int i = 0; i < C::MT; ++i) sa4[i] = AS[wm * C::WM + i * 16 + g + (t & 1) * 8];

        #define ERGO_DN_STEP(KK) do { \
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
        ERGO_DN_STEP(0); ERGO_DN_STEP(1); ERGO_DN_STEP(2); ERGO_DN_STEP(3);
        #undef ERGO_DN_STEP
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < C::MT; ++i) {
        int r0 = wm * C::WM + i * 16 + g, r1 = r0 + 8;
        #pragma unroll
        for (int j = 0; j < C::NT; ++j) {
            int col0 = c0 + wn * C::WN + j * 8 + 2 * t;
            if (col0 >= (int)H) continue;
            if (r0 < mvalid) {
                const size_t idx = (size_t)(base + m0 + r0) * H + col0;
                *reinterpret_cast<uint32_t*>(&eout_bf16[idx]) =
                    (uint32_t)f_to_bf16(acc[i][j][0]) | ((uint32_t)f_to_bf16(acc[i][j][1]) << 16);
            }
            if (r1 < mvalid) {
                const size_t idx = (size_t)(base + m0 + r1) * H + col0;
                *reinterpret_cast<uint32_t*>(&eout_bf16[idx]) =
                    (uint32_t)f_to_bf16(acc[i][j][2]) | ((uint32_t)f_to_bf16(acc[i][j][3]) << 16);
            }
        }
    }
}

// ============================================================================
// 11. Per-Expert Output RMSNorm + FP32 Weighted Sum (`vllm_ops_moe.py` exact)
//     Accumulates local routes into routed_partial_f32[R, H] in FP32.
// ============================================================================
__global__ __launch_bounds__(256) void ergo_moe_rmsnorm_combine_kernel(
        const uint16_t* __restrict__ eout_bf16,
        const float* __restrict__ expert_norm,
        const uint32_t* __restrict__ picks,
        const float* __restrict__ wts,
        const int32_t* __restrict__ row_k_to_loc,
        float* __restrict__ routed_partial_f32,
        uint32_t R, uint32_t H, uint32_t topk, uint32_t e_start, float eps) {
    __shared__ float sm[8];
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_blks = (H + 1023u) >> 10;

    if (H <= 8192u && (H & 3u) == 0u) {
        float4 acc[8];
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) acc[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (uint32_t k = 0u; k < topk; ++k) {
            const int32_t loc = row_k_to_loc[(size_t)r * topk + k];
            if (loc < 0) continue;
            const uint32_t le = picks[(size_t)r * topk + k] - e_start;
            const float wt = wts[(size_t)r * topk + k];
            const uint16_t* e_row = eout_bf16 + (size_t)loc * H;
            const float* s_row = expert_norm + (size_t)le * H;

            float4 vx[8];
            float lsq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const uint2 u2 = *reinterpret_cast<const uint2*>(e_row + c0);
                        const float4 fv = make_float4(
                            bf16_to_f(u2.x & 0xFFFFu), bf16_to_f(u2.x >> 16),
                            bf16_to_f(u2.y & 0xFFFFu), bf16_to_f(u2.y >> 16));
                        vx[bi] = fv;
                        lsq = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, fmaf(fv.z, fv.z, fmaf(fv.w, fv.w, lsq))));
                    } else {
                        vx[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                }
            }
            const float tot = block_sum_256(lsq, sm);
            const float rstd = rsqrtf(tot / (float)H + eps);
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_blks) {
                    const uint32_t c0 = bi * 1024u + tid * 4u;
                    if (c0 + 4u <= H) {
                        const float4 sc = *reinterpret_cast<const float4*>(s_row + c0);
                        const float n0 = bf16_to_f(f_to_bf16(vx[bi].x * rstd * sc.x));
                        const float n1 = bf16_to_f(f_to_bf16(vx[bi].y * rstd * sc.y));
                        const float n2 = bf16_to_f(f_to_bf16(vx[bi].z * rstd * sc.z));
                        const float n3 = bf16_to_f(f_to_bf16(vx[bi].w * rstd * sc.w));
                        acc[bi].x = fmaf(wt, n0, acc[bi].x);
                        acc[bi].y = fmaf(wt, n1, acc[bi].y);
                        acc[bi].z = fmaf(wt, n2, acc[bi].z);
                        acc[bi].w = fmaf(wt, n3, acc[bi].w);
                    }
                }
            }
        }

        float* out_row = routed_partial_f32 + (size_t)r * H;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            if (bi < n_blks) {
                const uint32_t c0 = bi * 1024u + tid * 4u;
                if (c0 + 4u <= H) {
                    *reinterpret_cast<float4*>(out_row + c0) = acc[bi];
                }
            }
        }
        return;
    }

    // Generic fallback
    float* out_row = routed_partial_f32 + (size_t)r * H;
    for (uint32_t i = tid; i < H; i += 256u) out_row[i] = 0.0f;
    __syncthreads();
    for (uint32_t k = 0u; k < topk; ++k) {
        const int32_t loc = row_k_to_loc[(size_t)r * topk + k];
        if (loc < 0) continue;
        const uint32_t le = picks[(size_t)r * topk + k] - e_start;
        const float wt = wts[(size_t)r * topk + k];
        const uint16_t* e_row = eout_bf16 + (size_t)loc * H;
        const float* s_row = expert_norm + (size_t)le * H;
        float lsq = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float v = bf16_to_f(e_row[i]);
            lsq = fmaf(v, v, lsq);
        }
        const float rstd = rsqrtf(block_sum_256(lsq, sm) / (float)H + eps);
        for (uint32_t i = tid; i < H; i += 256u) {
            float n = bf16_to_f(f_to_bf16(bf16_to_f(e_row[i]) * rstd * s_row[i]));
            out_row[i] = fmaf(wt, n, out_row[i]);
        }
    }
}

// ============================================================================
// 12. Ergo-DSpark (5-Layer Qwen3-GQA SWA-32768 + NeoX RoPE + Markov + Bias Conf)
// ============================================================================
__global__ __launch_bounds__(256) void dspark_rmsnorm_bf16w_kernel(
        const uint16_t* __restrict__ X,
        const uint16_t* __restrict__ W_bf16,
        uint16_t* __restrict__ Y,
        uint32_t R, uint32_t H, float eps) {
    __shared__ float sm[8];
    const uint32_t r = blockIdx.x;
    if (r >= R) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* x = X + (size_t)r * H;
    uint16_t* y = Y + (size_t)r * H;
    float ss = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float v = bf16_to_f(x[i]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum_256(ss, sm) / (float)H + eps);
    for (uint32_t i = tid; i < H; i += 256u) {
        y[i] = f_to_bf16(bf16_to_f(x[i]) * inv * bf16_to_f(W_bf16[i]));
    }
}

__global__ __launch_bounds__(256) void dspark_swiglu_bf16_kernel(
        const uint16_t* __restrict__ G,
        const uint16_t* __restrict__ U,
        uint16_t* __restrict__ Y,
        size_t n) {
    const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const float gv = bf16_to_f(G[i]);
    const float uv = bf16_to_f(U[i]);
    const float silu = gv / (1.0f + expf(-gv));
    Y[i] = f_to_bf16(silu * uv);
}

__global__ __launch_bounds__(256) void dspark_add_f32_to_bf16_kernel(
        uint16_t* __restrict__ X,
        const float* __restrict__ branch_f32,
        size_t n) {
    const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const float b = bf16_to_f(f_to_bf16(branch_f32[i]));
    X[i] = f_to_bf16(bf16_to_f(X[i]) + b);
}

// Per-head Q/K RMSNorm (BF16 weights, eps=1e-12) + NeoX RoPE ((d, d+64)) in-place
__global__ __launch_bounds__(128) void dspark_head_norm_neox_rope_kernel(
        uint16_t* __restrict__ X,         // [R, H, 128]
        const uint16_t* __restrict__ W,   // [128] BF16
        const float* __restrict__ inv_freq, // [64] FP32
        const int32_t* __restrict__ pos_arr,
        uint32_t R, uint32_t H, float eps) {
    __shared__ float sm[4];
    __shared__ float s_buf[128];
    const uint32_t h = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t d = threadIdx.x; // 0..127
    if (h >= H || r >= R) return;

    uint16_t* row = X + ((size_t)r * H + h) * 128u;
    const float raw = bf16_to_f(row[d]);
    const float tot = block_sum_128(raw * raw, sm);
    const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
    s_buf[d] = bf16_to_f(f_to_bf16(raw * inv * bf16_to_f(W[d])));
    __syncthreads();

    const int32_t p = pos_arr[r];
    const uint32_t half = d & 63u;
    const float ang = (float)p * inv_freq[half];
    const float c = cosf(ang);
    const float s = sinf(ang);
    const float x_lo = s_buf[half];
    const float x_hi = s_buf[half + 64u];
    const float out_v = (d < 64u) ? (x_lo * c - x_hi * s) : (x_hi * c + x_lo * s);
    row[d] = f_to_bf16(out_v);
}

// Scatter DSpark context K (after k_norm + NeoX RoPE) & V into slot ring [slot, ring_pos, Hkv, 128]
__global__ __launch_bounds__(128) void dspark_kv_scatter_kernel(
        const uint16_t* __restrict__ K_in,
        const uint16_t* __restrict__ V_in,
        const uint16_t* __restrict__ k_norm_w,
        const float* __restrict__ inv_freq,
        const int32_t* __restrict__ pos_arr,
        uint16_t* __restrict__ K_ring,
        uint16_t* __restrict__ V_ring,
        uint32_t slot_ring_base,
        uint32_t ring_win,
        uint32_t R, uint32_t Hkv, float eps) {
    __shared__ float sm[4];
    __shared__ float s_buf[128];
    const uint32_t kh = blockIdx.x;
    const uint32_t r  = blockIdx.y;
    const uint32_t d  = threadIdx.x;
    if (kh >= Hkv || r >= R) return;

    const int32_t p = pos_arr[r];
    if (p < 0) return;

    const uint16_t* ksrc = K_in + ((size_t)r * Hkv + kh) * 128u;
    const uint16_t* vsrc = V_in + ((size_t)r * Hkv + kh) * 128u;
    const float raw = bf16_to_f(ksrc[d]);
    const float tot = block_sum_128(raw * raw, sm);
    const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
    s_buf[d] = bf16_to_f(f_to_bf16(raw * inv * bf16_to_f(k_norm_w[d])));
    __syncthreads();

    const uint32_t half = d & 63u;
    const float ang = (float)p * inv_freq[half];
    const float c = cosf(ang);
    const float s = sinf(ang);
    const float x_lo = s_buf[half];
    const float x_hi = s_buf[half + 64u];
    const float k_rot = (d < 64u) ? (x_lo * c - x_hi * s) : (x_hi * c + x_lo * s);

    const uint32_t dst_row = slot_ring_base + ((uint32_t)p % ring_win);
    const size_t dst_off = ((size_t)dst_row * Hkv + kh) * 128u + d;
    K_ring[dst_off] = f_to_bf16(k_rot);
    V_ring[dst_off] = vsrc[d];
}

struct ErgoDsparkAttnAsk {
    uint32_t slot_ring_base; // slot_id * ring_win
    uint32_t first_mod;      // lo % ring_win
    uint32_t ctx_count;      // number of context tokens in ring
    uint32_t start_pos;      // absolute position of block token 0
};

// DSpark Qwen3-GQA Bidirectional Block Attention:
//   Each block token attends to [ctx_count context tokens in ring] U [all block_n tokens in K_blk/V_blk].
//   Grid: (Hq, n_asks * block_n), Block: 128 threads (4 warps x 32 lanes, 4 dims/lane)
__global__ __launch_bounds__(128) void dspark_gqa_bidir_attn_kernel(
        const uint16_t* __restrict__ Q_blk,  // [n_asks * block_n, Hq, 128]
        const uint16_t* __restrict__ K_blk,  // [n_asks * block_n, Hkv, 128]
        const uint16_t* __restrict__ V_blk,  // [n_asks * block_n, Hkv, 128]
        const uint16_t* __restrict__ K_ring, // [max_slots * ring_win, Hkv, 128]
        const uint16_t* __restrict__ V_ring, // [max_slots * ring_win, Hkv, 128]
        const ErgoDsparkAttnAsk* __restrict__ asks,
        uint16_t* __restrict__ O_blk,        // [n_asks * block_n, Hq, 128]
        uint32_t n_asks, uint32_t block_n, uint32_t Hq, uint32_t Hkv,
        uint32_t ring_win, float scale) {
    const uint32_t h = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t total_rows = n_asks * block_n;
    if (h >= Hq || row >= total_rows) return;

    const uint32_t j = row / block_n;
    const ErgoDsparkAttnAsk ask = asks[j];
    const uint32_t kh = h / (Hq / Hkv);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint2 q_u2 = *reinterpret_cast<const uint2*>(Q_blk + ((size_t)row * Hq + h) * 128u + lane * 4u);
    const float q0 = bf16_to_f(q_u2.x & 0xFFFFu);
    const float q1 = bf16_to_f(q_u2.x >> 16);
    const float q2 = bf16_to_f(q_u2.y & 0xFFFFu);
    const float q3 = bf16_to_f(q_u2.y >> 16);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const uint32_t total_keys = ask.ctx_count + block_n;
    for (uint32_t kt = warp; kt < total_keys; kt += 4u) {
        const uint16_t* kp_ptr;
        const uint16_t* vp_ptr;
        if (kt < ask.ctx_count) {
            const uint32_t rrow = ask.slot_ring_base + ((ask.first_mod + kt) % ring_win);
            const size_t off = ((size_t)rrow * Hkv + kh) * 128u + lane * 4u;
            kp_ptr = K_ring + off;
            vp_ptr = V_ring + off;
        } else {
            const uint32_t brow = j * block_n + (kt - ask.ctx_count);
            const size_t off = ((size_t)brow * Hkv + kh) * 128u + lane * 4u;
            kp_ptr = K_blk + off;
            vp_ptr = V_blk + off;
        }
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(kp_ptr);
        float dot = q0 * bf16_to_f(k_u2.x & 0xFFFFu)
                  + q1 * bf16_to_f(k_u2.x >> 16)
                  + q2 * bf16_to_f(k_u2.y & 0xFFFFu)
                  + q3 * bf16_to_f(k_u2.y >> 16);
        dot = warp_sum(dot) * scale;

        const uint2 v_u2 = *reinterpret_cast<const uint2*>(vp_ptr);
        const float v0 = bf16_to_f(v_u2.x & 0xFFFFu);
        const float v1 = bf16_to_f(v_u2.x >> 16);
        const float v2 = bf16_to_f(v_u2.y & 0xFFFFu);
        const float v3 = bf16_to_f(v_u2.y >> 16);

        if (dot > m) {
            const float e_old = (m == -INFINITY) ? 0.0f : expf(m - dot);
            l = l * e_old + 1.0f;
            a0 = fmaf(a0, e_old, v0);
            a1 = fmaf(a1, e_old, v1);
            a2 = fmaf(a2, e_old, v2);
            a3 = fmaf(a3, e_old, v3);
            m = dot;
        } else {
            const float p = expf(dot - m);
            l += p;
            a0 = fmaf(p, v0, a0);
            a1 = fmaf(p, v1, a1);
            a2 = fmaf(p, v2, a2);
            a3 = fmaf(p, v3, a3);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0u) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    sm_o[warp][lane * 4u + 0u] = a0;
    sm_o[warp][lane * 4u + 1u] = a1;
    sm_o[warp][lane * 4u + 2u] = a2;
    sm_o[warp][lane * 4u + 3u] = a3;
    __syncthreads();

    float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_all = 0.0f;
    float o_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            float fac = expf(sm_m[w] - m_all);
            l_all += sm_l[w] * fac;
            o_val = fmaf(sm_o[w][tid], fac, o_val);
        }
    }
    O_blk[((size_t)row * Hq + h) * 128u + tid] = f_to_bf16((l_all > 0.0f) ? (o_val / l_all) : 0.0f);
}

// Markov pick with confidence_head.proj.bias (Ergo-dspark has bias=True!)
__global__ __launch_bounds__(32) void dspark_markov_pick_r256_bias_kernel(
        const float* __restrict__ part_s, const float* __restrict__ part_z,
        const uint32_t* __restrict__ part_id, const uint16_t* __restrict__ w1,
        const float* __restrict__ cw, const float* __restrict__ hid, float conf_bias,
        const uint32_t* __restrict__ ids, uint32_t* __restrict__ drafts, float* __restrict__ conf,
        uint32_t dim, uint32_t block_n, uint32_t step, uint32_t parts) {
    const uint32_t j = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    float bs = -INFINITY, bz = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (uint32_t p = lane; p < parts; p += 32u) {
        uint32_t at = j * parts + p;
        k_afd::tf_key_beats(bs, bz, bi, part_s[at], part_z[at], part_id[at]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_afd::tf_key_beats(bs, bz, bi,
                            __shfl_down_sync(0xffffffffu, bs, off),
                            __shfl_down_sync(0xffffffffu, bz, off),
                            __shfl_down_sync(0xffffffffu, bi, off));
    }
    const uint32_t prev = (step == 0u) ? ids[j * block_n] : drafts[j * block_n + step - 1u];
    const uint16_t* ep = w1 + (size_t)prev * 256u + lane * 8u;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s = fmaf(bf16_to_f(ep[i]), cw[dim + lane * 8u + i], s);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0u) {
        drafts[j * block_n + step] = (bi == 0xffffffffu) ? prev : bi;
        conf[j * block_n + step] = 1.0f / (1.0f + expf(-(hid[j * block_n + step] + s + conf_bias)));
    }
}

} // namespace k_ergo
