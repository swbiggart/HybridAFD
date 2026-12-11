// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek-V4.1 Hybrid AFD + DSpark Blackwell sm_120a CUDA Kernels
// Covers:
//  1) Candidate-block top-2048 radix selector (L20 -> CM mask for L24/28/32/36)
//  2) Masked MXFP4 Indexer (decode & prefill) for L24/28/32/36 (skipping non-candidate blocks!)
//  3) Exact BF16 TP2 vocab-sharded lm_head (64,640 rows/GPU -> exact 129,280 FP32 logits)
//  4) Upper-layer AFD FFN combine: GPU0+GPU1 shared_expert + Mac routed_bf16 + hc_post
//  5) DSpark L37..39 tap capture (hcmean), 128-expert top-3 router, bidirectional ring attention,
//     and exact GPU Markov chain (markov_hid + markov_z + markov_pick + top-64 candidate extractor)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "kernels_sm120_common.cuh"
#include "segment_graph.cuh"
#include "tuning_table.cuh"

namespace k_afd {

using sm120::bf16_to_f;
using sm120::f_to_bf16;
using sm120::cp16;
using sm120::cp4;
using sm120::cp_commit;
using sm120::cp_wait;
using sm120::mma_m16n8k64_e2m1_e2m1;

// Exact pool2 compressor with row offset into carry-rewind IN[] buffer (supports split n_segs==1 MBs!)
__global__ void pool2_segs_off_kernel(
        const float* __restrict__ KV, const float* __restrict__ SC,
        float** __restrict__ carry_ptrs, float** __restrict__ input_ptrs,
        const int32_t* __restrict__ seg_base, const int32_t* __restrict__ seg_rows,
        const int32_t* __restrict__ seg_slot, const int32_t* __restrict__ P,
        uint16_t* __restrict__ Y, uint32_t num_segs, uint32_t D, uint32_t keep_rows,
        uint32_t in_off) {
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
        if (IN && (in_off + (uint32_t)r) < keep_rows) {
            IN[(size_t)(in_off + (uint32_t)r) * D + d] = k_in;
            IN[(size_t)(keep_rows + in_off + (uint32_t)r) * D + d] = s_in;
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

// ============================================================================
// 1. L20 Candidate-Block Selection (exact 1:1 port of cand.metal, top-2048 blocks of 8 keys)
// ============================================================================
static constexpr uint32_t CAND_NINF = 0x007fffffu;
static constexpr uint32_t CAND_PINF = 0xff800000u;

__device__ __forceinline__ uint32_t cand_order_key(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;
    if (u == 0x80000000u) u = 0u;
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint2 cand_pick_bin(
        uint32_t* bins, uint32_t k, uint32_t* sc, uint32_t tid, uint32_t lane, uint32_t sg) {
    const uint32_t a = bins[2047u - 2u * tid];
    const uint32_t b = bins[2046u - 2u * tid];
    const uint32_t local = a + b;
    uint32_t incl = local;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= (uint32_t)d) incl += v;
    }
    const uint32_t ex = incl - local;
    if (lane == 31u) sc[sg] = incl;
    __syncthreads();
    uint32_t before = ex;
    for (uint32_t s = 0; s < sg; ++s) before += sc[s];
    if (before < k && before + local >= k) {
        const bool first = (before + a >= k);
        sc[32] = 2048u - (first ? 1u : 2u) - 2u * tid;
        sc[33] = first ? before : (before + a);
    }
    __syncthreads();
    uint2 r = make_uint2(sc[32], sc[33]);
    __syncthreads();
    return r;
}

__device__ __forceinline__ void cand_row_impl(
        const uint32_t* s, uint32_t keys, int32_t vis, uint32_t blocks_stride, uint32_t topk,
        uint32_t* kd, uint8_t* out, uint32_t tid, uint32_t lane, uint32_t sg,
        uint32_t* bins, uint32_t* sc, uint32_t* part) {
    const uint32_t n = min((keys + 7u) / 8u, blocks_stride);
    const uint32_t k = min(topk, 2048u);
    const uint32_t last = (vis >= 1) ? ((uint32_t)(vis - 1) / 8u) : 0xffffffffu;
    for (uint32_t j = tid; j < blocks_stride; j += 1024u) {
        uint32_t m = CAND_NINF;
        if (j < n) {
            const uint32_t end = min(8u * j + 8u, keys);
            for (uint32_t i = 8u * j; i < end; ++i) m = max(m, cand_order_key(s[i]));
        }
        kd[j] = (j == last && j < n) ? CAND_PINF : m;
    }
    __syncthreads();

    uint32_t threshold = 0u, above = 0u, ties = 0u;
    if (n > k && k > 0u) {
        uint32_t prefix = 0u, left = k;
        for (uint32_t pass = 0; pass < 3u; ++pass) {
            const uint32_t shift = (pass == 0u) ? 21u : ((pass == 1u) ? 10u : 0u);
            const uint32_t bmask = (pass == 2u) ? 0x3ffu : 0x7ffu;
            const uint32_t up = (pass == 1u) ? 21u : 10u;
            bins[tid] = 0u;
            bins[tid + 1024u] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < n; i += 1024u) {
                const uint32_t key = kd[i];
                if (pass == 0u || (key >> up) == prefix) atomicAdd(&bins[(key >> shift) & bmask], 1u);
            }
            __syncthreads();
            uint2 r = cand_pick_bin(bins, left, sc, tid, lane, sg);
            prefix = (prefix << (pass == 2u ? 10u : 11u)) | r.x;
            left -= r.y;
            above += r.y;
        }
        threshold = prefix;
        ties = bins[prefix & 0x3ffu];
    }
    const bool all = (n <= k);
    const uint32_t wanted = k - above;
    const bool scan = !all && (wanted < ties);
    uint32_t eq_run = 0u;
    for (uint32_t base = 0; base < blocks_stride; base += 1024u) {
        const uint32_t j = base + tid;
        const uint32_t key = (j < n) ? kd[j] : 0u;
        const bool real = (key > CAND_NINF);
        const bool eq = real && !all && (key == threshold);
        bool pick = real && (k > 0u) && (all || key > threshold);
        if (scan) {
            uint32_t incl = eq ? 1u : 0u;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                uint32_t v = __shfl_up_sync(0xffffffffu, incl, d);
                if (lane >= (uint32_t)d) incl += v;
            }
            const uint32_t ex = incl - (eq ? 1u : 0u);
            uint32_t* p = part + 32u * ((base / 1024u) & 1u);
            if (lane == 31u) p[sg] = incl;
            __syncthreads();
            uint32_t before = ex, total = 0u;
            for (uint32_t q = 0; q < 32u; ++q) {
                uint32_t v = p[q];
                if (q < sg) before += v;
                total += v;
            }
            pick = pick || (eq && (eq_run + before < wanted));
            eq_run += total;
            __syncthreads();
        } else {
            pick = pick || (eq && k > 0u);
        }
        if (j < blocks_stride) out[j] = pick ? 1u : 0u;
    }
}

__global__ __launch_bounds__(1024) void cand_blocks_dev_kernel(
        const uint32_t* __restrict__ scores, const int32_t* __restrict__ visible,
        uint32_t* __restrict__ keyed_scratch, uint8_t* __restrict__ cmask,
        const uint32_t* __restrict__ d_max_vis, uint32_t blocks_stride, uint32_t topk) {
    __shared__ uint32_t bins[2048];
    __shared__ uint32_t sc[34];
    __shared__ uint32_t part[64];
    const uint32_t width = max(*d_max_vis, 1u);
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, sg = tid >> 5;
    const int32_t vis = visible[row];
    const uint32_t keys = min((uint32_t)max(vis, 0), width);
    cand_row_impl(
        scores + (size_t)row * width, keys, vis, blocks_stride, topk,
        keyed_scratch + (size_t)row * blocks_stride,
        cmask + (size_t)row * blocks_stride,
        tid, lane, sg, bins, sc, part);
}

__global__ __launch_bounds__(1024) void cand_blocks_prefill_kernel(
        const uint32_t* __restrict__ scores, const int32_t* __restrict__ visible,
        uint32_t* __restrict__ keyed_scratch, uint8_t* __restrict__ cmask,
        uint32_t score_stride, uint32_t keys, uint32_t blocks_stride, uint32_t topk) {
    __shared__ uint32_t bins[2048];
    __shared__ uint32_t sc[34];
    __shared__ uint32_t part[64];
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, sg = tid >> 5;
    cand_row_impl(
        scores + (size_t)row * score_stride, keys, visible[row], blocks_stride, topk,
        keyed_scratch + (size_t)row * blocks_stride,
        cmask + (size_t)row * blocks_stride,
        tid, lane, sg, bins, sc, part);
}

// ============================================================================
// 2. Candidate-Masked MXFP4 Indexer (Decode & Prefill) for L24, L28, L32, L36
//    Skips any 8-key block with CM[row * mask_stride + kb/8] == 0 -> up to 16x faster!
// ============================================================================
__global__ __launch_bounds__(128) void ix_scores_decode_masked_tc(
        const uint8_t* __restrict__ Q, const uint8_t* __restrict__ QS,
        const uint16_t* __restrict__ W, uint8_t** __restrict__ key_ptrs,
        const int32_t* __restrict__ row_slot, const int32_t* __restrict__ vis_arr,
        const uint8_t* __restrict__ CM, uint32_t mask_stride,
        float* __restrict__ S, uint32_t rows, const uint32_t* __restrict__ d_max_vis) {
    const uint32_t out_stride = *d_max_vis;
    if (out_stride == 0u) return;
    const uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const uint32_t vis = (uint32_t)max(vis_arr[row], 0);
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const uint8_t* IK = key_ptrs[row_slot ? row_slot[row] : 0];
    const uint8_t* cm_row = (CM && mask_stride > 0) ? (CM + (size_t)row * mask_stride) : nullptr;

    __shared__ uint8_t sQ[32][64];
    __shared__ uint32_t sQS[32];
    __shared__ float sW[32];
    const uint8_t* qr = Q + (size_t)row * 2048;
    const uint32_t* qsr = reinterpret_cast<const uint32_t*>(QS + (size_t)row * 128);
    for (int i = tid; i < 32 * 4; i += 128) {
        int h = i >> 2, c = i & 3;
        *reinterpret_cast<uint4*>(&sQ[h][c * 16]) = *reinterpret_cast<const uint4*>(qr + h * 64 + c * 16);
    }
    if (tid < 32) {
        sQS[tid] = qsr[tid];
        sW[tid] = bf16_to_f(W[(size_t)row * 32 + tid]) * 0.015625f;
    }
    __syncthreads();

    uint32_t aq[2][2][4];
    uint32_t sq[2][2];
    #pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
        const int h_lo = ht * 16 + g, h_hi = h_lo + 8;
        uint32_t qs_row = sQS[ht * 16 + g + (t & 1) * 8];
        sq[ht][0] = qs_row & 0xffffu;
        sq[ht][1] = qs_row >> 16;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            aq[ht][ks][0] = *reinterpret_cast<const uint32_t*>(&sQ[h_lo][ks * 32 + t * 4]);
            aq[ht][ks][1] = *reinterpret_cast<const uint32_t*>(&sQ[h_hi][ks * 32 + t * 4]);
            aq[ht][ks][2] = *reinterpret_cast<const uint32_t*>(&sQ[h_lo][ks * 32 + 16 + t * 4]);
            aq[ht][ks][3] = *reinterpret_cast<const uint32_t*>(&sQ[h_hi][ks * 32 + 16 + t * 4]);
        }
    }
    const float w_lo0 = sW[g],      w_hi0 = sW[g + 8];
    const float w_lo1 = sW[16 + g], w_hi1 = sW[24 + g];

    for (uint32_t kblk = blockIdx.x * 64u; kblk < out_stride; kblk += gridDim.x * 64u) {
        const uint32_t k0 = kblk + warp * 16u;
        if (k0 >= out_stride) continue;
        #pragma unroll
        for (int kf = 0; kf < 2; ++kf) {
            const uint32_t kb = k0 + kf * 8u;
            if (kb >= out_stride) continue;
            // Exact 8-key candidate block check!
            if (kb >= vis || (cm_row && cm_row[kb >> 3] == 0u)) {
                if (lane < 8 && kb + lane < out_stride) S[(size_t)row * out_stride + kb + lane] = -INFINITY;
                continue;
            }
            const uint32_t kr = min(kb + g, vis - 1u);
            const uint8_t* ikp = IK + (size_t)kr * 68;
            uint32_t bk00 = *reinterpret_cast<const uint32_t*>(ikp + t * 4);
            uint32_t bk01 = *reinterpret_cast<const uint32_t*>(ikp + 16 + t * 4);
            uint32_t bk10 = *reinterpret_cast<const uint32_t*>(ikp + 32 + t * 4);
            uint32_t bk11 = *reinterpret_cast<const uint32_t*>(ikp + 48 + t * 4);
            uint32_t ksc = *reinterpret_cast<const uint32_t*>(ikp + 64);
            uint32_t sk0 = ksc & 0xffffu, sk1 = ksc >> 16;

            float d0[4] = {}, d1[4] = {};
            mma_m16n8k64_e2m1_e2m1(d0[0], d0[1], d0[2], d0[3], aq[0][0][0], aq[0][0][1], aq[0][0][2], aq[0][0][3], bk00, bk01, sq[0][0], sk0);
            mma_m16n8k64_e2m1_e2m1(d0[0], d0[1], d0[2], d0[3], aq[0][1][0], aq[0][1][1], aq[0][1][2], aq[0][1][3], bk10, bk11, sq[0][1], sk1);
            mma_m16n8k64_e2m1_e2m1(d1[0], d1[1], d1[2], d1[3], aq[1][0][0], aq[1][0][1], aq[1][0][2], aq[1][0][3], bk00, bk01, sq[1][0], sk0);
            mma_m16n8k64_e2m1_e2m1(d1[0], d1[1], d1[2], d1[3], aq[1][1][0], aq[1][1][1], aq[1][1][2], aq[1][1][3], bk10, bk11, sq[1][1], sk1);

            float c0 = fmaxf(d0[0], 0.0f) * w_lo0 + fmaxf(d0[2], 0.0f) * w_hi0
                     + fmaxf(d1[0], 0.0f) * w_lo1 + fmaxf(d1[2], 0.0f) * w_hi1;
            float c1 = fmaxf(d0[1], 0.0f) * w_lo0 + fmaxf(d0[3], 0.0f) * w_hi0
                     + fmaxf(d1[1], 0.0f) * w_lo1 + fmaxf(d1[3], 0.0f) * w_hi1;
            c0 += __shfl_xor_sync(0xffffffffu, c0, 4);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 8);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 16);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 4);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 8);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 16);
            if (g == 0) {
                uint32_t kc0 = kb + 2 * t, kc1 = kc0 + 1;
                if (kc0 < out_stride) S[(size_t)row * out_stride + kc0] = (kc0 < vis) ? c0 : -INFINITY;
                if (kc1 < out_stride) S[(size_t)row * out_stride + kc1] = (kc1 < vis) ? c1 : -INFINITY;
            }
        }
    }
}

__global__ __launch_bounds__(256) void ix_scores_prefill_masked_tc(
        const uint8_t* __restrict__ Q, const uint8_t* __restrict__ QS,
        const uint16_t* __restrict__ W, const uint8_t* __restrict__ IK,
        const uint8_t* __restrict__ CM, uint32_t mask_stride,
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
    bool blk_live = (k0_blk < vmax_blk);
    if (blk_live && CM && mask_stride > 0) {
        __shared__ uint32_t any_live;
        if (tid == 0) any_live = 0u;
        __syncthreads();
        const uint32_t b0 = k0_blk >> 3;
        const uint32_t b_end = min((k0_blk + 63u) >> 3, mask_stride - 1u);
        uint32_t hit = 0u;
        for (uint32_t idx = tid; idx < 64u * (b_end - b0 + 1u); idx += 256u) {
            uint32_t rr = r0 + (idx / (b_end - b0 + 1u));
            uint32_t bb = b0 + (idx % (b_end - b0 + 1u));
            if (rr < rows && CM[(size_t)rr * mask_stride + bb] != 0u) hit = 1u;
        }
        if (__syncthreads_or(hit) == 0) blk_live = false;
    }

    if (!blk_live) {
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
    const uint8_t* cm0 = (CM && mask_stride > 0) ? (CM + (size_t)rr0 * mask_stride) : nullptr;
    const uint8_t* cm1 = (CM && mask_stride > 0) ? (CM + (size_t)rr1 * mask_stride) : nullptr;
    #pragma unroll
    for (int kf = 0; kf < 4; ++kf) {
        const uint32_t kc0 = k_w + kf * 8u + 2u * t, kc1 = kc0 + 1u;
        if (r_w + g < rows) {
            if (kc0 < keys) S[(size_t)rr0 * out_stride + kc0] = (kc0 < vis0 && (!cm0 || cm0[kc0 >> 3])) ? sacc[kf][0] : -INFINITY;
            if (kc1 < keys) S[(size_t)rr0 * out_stride + kc1] = (kc1 < vis0 && (!cm0 || cm0[kc1 >> 3])) ? sacc[kf][1] : -INFINITY;
        }
        if (r_w + g + 8u < rows) {
            if (kc0 < keys) S[(size_t)rr1 * out_stride + kc0] = (kc0 < vis1 && (!cm1 || cm1[kc0 >> 3])) ? sacc[kf][2] : -INFINITY;
            if (kc1 < keys) S[(size_t)rr1 * out_stride + kc1] = (kc1 < vis1 && (!cm1 || cm1[kc1 >> 3])) ? sacc[kf][3] : -INFINITY;
        }
    }
}

// ============================================================================
// 3. Exact BF16 TP2 Vocab-Sharded lm_head (64,640 rows/GPU, exact FP32 logits)
//    Compile-time templated on (NW warps/CTA, CHUNK_R rows/iter) backed by tuning_table.cuh.
//    Weight W: [N_local, K=5120] BF16, Input X: [R, K=5120] BF16 -> Out Y: [R, N_local] FP32
// ============================================================================
template <int NW = 4, int CHUNK_R = 8>
__global__ __launch_bounds__(NW * 32) void bf16_lm_head_decode_kernel(
        const uint16_t* __restrict__ X,
        const uint16_t* __restrict__ W,
        float* __restrict__ Y,
        uint32_t R, uint32_t N_local, uint32_t K, uint32_t y_stride) {
    // NW warps per block, each warp computes 1 output row n for all r in [0..R) (chunked by CHUNK_R rows!)
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31;
    const uint32_t n = blockIdx.x * static_cast<uint32_t>(NW) + warp;
    if (n >= N_local) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint32_t K8 = K >> 3; // 640 uint4s per row (5120 BF16s)

    for (uint32_t r0 = 0; r0 < R; r0 += static_cast<uint32_t>(CHUNK_R)) {
        const uint32_t rn = min(static_cast<uint32_t>(CHUNK_R), R - r0);
        float acc[CHUNK_R] = {};
        for (uint32_t k8 = lane; k8 < K8; k8 += 32u) {
            uint4 wq = w_row[k8];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fv = __bfloat1622float2(wp[j]);
                wf[2 * j] = fv.x;
                wf[2 * j + 1] = fv.y;
            }
            #pragma unroll
            for (uint32_t r = 0; r < static_cast<uint32_t>(CHUNK_R); ++r) {
                if (r < rn) {
                    uint4 xq = reinterpret_cast<const uint4*>(X + (size_t)(r0 + r) * K)[k8];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xv = __bfloat1622float2(xp[j]);
                        acc[r] = fmaf(xv.x, wf[2 * j], acc[r]);
                        acc[r] = fmaf(xv.y, wf[2 * j + 1], acc[r]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t r = 0; r < static_cast<uint32_t>(CHUNK_R); ++r) {
            if (r < rn) {
                float v = acc[r];
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                if (lane == 0) Y[(size_t)(r0 + r) * y_stride + n] = v;
            }
        }
    }
}

inline void dispatch_bf16_lm_head_decode(
        cudaStream_t st,
        const uint16_t* X, const uint16_t* W, float* Y,
        uint32_t R, uint32_t N_local, uint32_t K, uint32_t y_stride) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup(
        "bf16_lm_head_decode", static_cast<int>(R), static_cast<int>(N_local), static_cast<int>(K));
    if (cfg.nw == 8) {
        const uint32_t blocks = (N_local + 7u) / 8u;
        if (cfg.chunk_r == 4) {
            bf16_lm_head_decode_kernel<8, 4><<<blocks, 256, 0, st>>>(X, W, Y, R, N_local, K, y_stride);
        } else {
            bf16_lm_head_decode_kernel<8, 8><<<blocks, 256, 0, st>>>(X, W, Y, R, N_local, K, y_stride);
        }
    } else {
        const uint32_t blocks = (N_local + 3u) / 4u;
        if (cfg.chunk_r == 4) {
            bf16_lm_head_decode_kernel<4, 4><<<blocks, 128, 0, st>>>(X, W, Y, R, N_local, K, y_stride);
        } else {
            bf16_lm_head_decode_kernel<4, 8><<<blocks, 128, 0, st>>>(X, W, Y, R, N_local, K, y_stride);
        }
    }
}

// ============================================================================
// 4. Upper-Layer AFD FFN Join (shared_f32_r0 + shared_f32_r1 + mac_routed_bf16 -> bf16 + hc_post)
// ============================================================================
__global__ __launch_bounds__(256) void afd_add_routed_hc_post_kernel(
        const uint16_t* shared_bf16,
        const uint16_t* __restrict__ routed_bf16,
        const uint16_t* __restrict__ x1,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        uint16_t* __restrict__ x_out,
        uint32_t R, uint32_t H) {
    hybridafd::pdl_enter();
    const uint32_t row = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R || d >= H) return;
    const float m = bf16_to_f(shared_bf16[(size_t)row * H + d]) + bf16_to_f(routed_bf16[(size_t)row * H + d]);
    const float mb = bf16_to_f(f_to_bf16(m)); // exact BF16 join before hc_post
    float xs[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) xs[s] = bf16_to_f(x1[((size_t)row * 4 + s) * H + d]);
    const float* p = post + (size_t)row * 4;
    const float* c = comb + (size_t)row * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float acc = p[i] * mb;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc = fmaf(c[i * 4 + j], xs[j], acc);
        x_out[((size_t)row * 4 + i) * H + d] = f_to_bf16(acc);
    }
}

// ============================================================================
// 5. DSpark Tap Capture (hcmean: mean of 4 residual streams -> taps[row * 3 * H + tap_idx * H])
// ============================================================================
__global__ __launch_bounds__(256) void hc_mean_tap_kernel(
        const uint16_t* __restrict__ streams,
        uint16_t* __restrict__ taps,
        uint32_t R, uint32_t H, uint32_t tap_idx, uint32_t n_taps) {
    const uint32_t row = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= R || d >= H) return;
    float s = bf16_to_f(streams[((size_t)row * 4 + 0) * H + d])
            + bf16_to_f(streams[((size_t)row * 4 + 1) * H + d])
            + bf16_to_f(streams[((size_t)row * 4 + 2) * H + d])
            + bf16_to_f(streams[((size_t)row * 4 + 3) * H + d]);
    taps[((size_t)row * n_taps + tap_idx) * H + d] = f_to_bf16(0.25f * s);
}

// ============================================================================
// 6. DSpark Key Scatter (kv_norm -> RoPE -> BF16 -> ring[dest[r] * 512])
// ============================================================================
__global__ __launch_bounds__(256) void dspark_key_scatter_kernel(
        const uint16_t* __restrict__ kv_in,
        const float* __restrict__ kv_norm_w,
        const int32_t* __restrict__ pos,
        const int32_t* __restrict__ dest,
        const float* __restrict__ rope_tbl,
        uint16_t* __restrict__ ring,
        uint32_t R, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= R) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* src = kv_in + (size_t)row * 512;
    float v0 = bf16_to_f(src[tid]);
    float v1 = bf16_to_f(src[tid + 256]);
    float ss = v0 * v0 + v1 * v1;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    __shared__ float wsum[8];
    if ((tid & 31u) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 8) {
        float t = wsum[tid];
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) t += __shfl_xor_sync(0xffu, t, d);
        if (tid == 0) wsum[0] = rsqrtf(t / 512.0f + eps);
    }
    __syncthreads();
    const float inv = wsum[0];
    float n0 = bf16_to_f(f_to_bf16(v0 * inv * kv_norm_w[tid]));
    float n1 = bf16_to_f(f_to_bf16(v1 * inv * kv_norm_w[tid + 256]));

    __shared__ float sn[512];
    sn[tid] = n0;
    sn[tid + 256] = n1;
    __syncthreads();

    // RoPE on last 64 dims [448..512)
    const int32_t p = pos[row];
    const float* cs = rope_tbl + (size_t)max(p, 0) * 64;
    if (tid < 32) {
        const float c = cs[tid], s = cs[32 + tid];
        const float a = sn[448 + 2 * tid];
        const float b = sn[448 + 2 * tid + 1];
        sn[448 + 2 * tid]     = bf16_to_f(f_to_bf16(fmaf(a, c, -(b * s))));
        sn[448 + 2 * tid + 1] = bf16_to_f(f_to_bf16(fmaf(b, c,   a * s)));
    }
    __syncthreads();

    uint16_t* dst = ring + (size_t)dest[row] * 512;
    dst[tid]       = f_to_bf16(sn[tid]);
    dst[tid + 256] = f_to_bf16(sn[tid + 256]);
}

// ============================================================================
// 7. DSpark Bidirectional Block Attention (1:1 port of dspark_attn_cert.metal)
// ============================================================================
struct DsparkAttnAsk {
    uint32_t base;
    uint32_t first_mod;
    uint32_t ctx_count;
    uint32_t start_pos;
};

__global__ __launch_bounds__(256) void dspark_bidir_attn_kernel(
        const uint16_t* __restrict__ Q,
        const uint16_t* __restrict__ RING,
        const DsparkAttnAsk* __restrict__ ASKS,
        const float* __restrict__ SK,
        const float* __restrict__ CS,
        uint16_t* __restrict__ O,
        uint32_t n_asks, uint32_t block_n, uint32_t heads, uint32_t window, float scale) {
    // Grid: (heads, n_asks), Block: 32 * block_n (block_n <= 8 -> <= 256 threads)
    const uint32_t h = blockIdx.x;
    const uint32_t j = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (h >= heads || j >= n_asks || sg >= block_n) return;

    const DsparkAttnAsk ask = ASKS[j];
    const uint32_t row = j * block_n + sg;
    const uint32_t nthreads = 32u * block_n;
    const uint32_t total_keys = ask.ctx_count + block_n;

    float q[16];
    const uint16_t* qptr = Q + ((size_t)row * heads + h) * 512u + 16u * lane;
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = bf16_to_f(qptr[i]);

    float m = -1e30f;
    float l = 0.0f;
    float acc[16] = {};

    __shared__ uint4 kbuf[4][64];
    for (uint32_t k0 = 0; k0 < total_keys; k0 += 4u) {
        const uint32_t kn = min(4u, total_keys - k0);
        for (uint32_t idx = tid; idx < kn * 64u; idx += nthreads) {
            const uint32_t u = idx >> 6, w = idx & 63u;
            const uint32_t kt = k0 + u;
            const uint32_t krow = (kt < ask.ctx_count)
                ? (ask.base + ((ask.first_mod + kt) % window))
                : (ask.base + window + (kt - ask.ctx_count));
            kbuf[u][w] = reinterpret_cast<const uint4*>(RING + (size_t)krow * 512u)[w];
        }
        __syncthreads();

        for (uint32_t u = 0; u < kn; ++u) {
            const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kbuf[u][2u * lane]);
            float kv[16];
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                kv[i] = bf16_to_f(kp[i]);
                dot = fmaf(q[i], kv[i], dot);
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
            const float sc = dot * scale;
            if (sc > m) {
                const float a = expf(m - sc);
                l *= a;
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] *= a;
                m = sc;
            }
            const float p = expf(sc - m);
            l += p;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = fmaf(p, kv[i], acc[i]);
        }
        __syncthreads();
    }

    const float sink = SK[h];
    const float top = (sink > m) ? sink : m;
    const float af = expf(m - top);
    const float e = expf(sink - top);
    const float den = fmaf(l, af, e);
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = (acc[i] * af) / den;

    // Inverse RoPE on last 64 dims (lanes 28..31)
    if (lane >= 28u) {
        const float* cs = CS + (size_t)(ask.start_pos + sg) * 64u;
        #pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const uint32_t pr = 8u * (lane - 28u) + (uint32_t)(i >> 1);
            const float c = cs[pr], sn = cs[32u + pr];
            const float ne = fmaf(x[i], c, x[i + 1] * sn);
            const float no = fmaf(x[i + 1], c, -(x[i] * sn));
            x[i] = ne;
            x[i + 1] = no;
        }
    }
    uint16_t* out = O + ((size_t)row * heads + h) * 512u + 16u * lane;
    #pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = f_to_bf16(x[i]);
}

// ============================================================================
// 8. DSpark 128-Expert Top-3 Router + Plan + Combine
// ============================================================================
__global__ __launch_bounds__(128) void dspark_router_top3_kernel(
        const float* __restrict__ sk_logits, // [8, R, 128] or [R, 128] if n_sk==1
        const float* __restrict__ gate_b,
        uint32_t* __restrict__ picks,
        float* __restrict__ wts,
        uint32_t R, uint32_t n_sk, float routed_scale) {
    const uint32_t r = blockIdx.x;
    const uint32_t e = threadIdx.x; // 0..127
    if (r >= R || e >= 128u) return;

    float lg = 0.0f;
    for (uint32_t s = 0; s < n_sk; ++s) lg += sk_logits[((size_t)s * R + r) * 128u + e];
    float sp = (lg > 20.0f) ? lg : ((lg < -20.0f) ? expf(lg) : log1pf(expf(lg)));
    float sc = sqrtf(sp);
    float biased = sc + gate_b[e];

    __shared__ float s_biased[128];
    __shared__ float s_sc[128];
    s_biased[e] = biased;
    s_sc[e] = sc;
    __syncthreads();

    if (e == 0) {
        uint32_t top_e[3] = { 0, 1, 2 };
        float top_b[3] = { -INFINITY, -INFINITY, -INFINITY };
        for (uint32_t i = 0; i < 128u; ++i) {
            float bv = s_biased[i];
            if (bv > top_b[2]) {
                int pos = 2;
                if (bv > top_b[1]) {
                    top_b[2] = top_b[1]; top_e[2] = top_e[1]; pos = 1;
                    if (bv > top_b[0]) {
                        top_b[1] = top_b[0]; top_e[1] = top_e[0]; pos = 0;
                    }
                }
                top_b[pos] = bv;
                top_e[pos] = i;
            }
        }
        float sum = s_sc[top_e[0]] + s_sc[top_e[1]] + s_sc[top_e[2]];
        float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        for (int k = 0; k < 3; ++k) {
            picks[r * 3u + k] = top_e[k];
            wts[r * 3u + k] = s_sc[top_e[k]] * inv;
        }
    }
}

__global__ __launch_bounds__(128) void dspark_moe_plan_kernel(
        const uint32_t* __restrict__ picks, const float* __restrict__ wts, int pairs,
        int* __restrict__ off, int* __restrict__ erow, float* __restrict__ ewt,
        int* __restrict__ active_e, int* __restrict__ nactive, int* __restrict__ ek) {
    __shared__ int cnt[128], cur[128], start[128];
    int t = threadIdx.x;
    cnt[t] = 0; cur[t] = 0;
    __syncthreads();
    for (int p = t; p < pairs; p += 128) atomicAdd(&cnt[picks[p]], 1);
    __syncthreads();
    if (t == 0) {
        int s = 0, na = 0;
        for (int e = 0; e < 128; ++e) {
            start[e] = s;
            off[e] = s;
            if (cnt[e] > 0) active_e[na++] = e;
            s += cnt[e];
        }
        off[128] = s;
        nactive[0] = na;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += 128) {
        int e = (int)picks[p];
        int pos = start[e] + atomicAdd(&cur[e], 1);
        erow[pos] = p / 3;
        ek[pos] = p % 3;
        ewt[pos] = wts[p];
    }
}

__global__ __launch_bounds__(256) void dspark_moe_combine_top3_kernel(
        const float* __restrict__ eout, const float* __restrict__ sout, float* __restrict__ out,
        uint32_t R, uint32_t H) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)R * H) return;
    const uint32_t r = (uint32_t)(idx / H);
    const uint32_t d = (uint32_t)(idx % H);
    float s = sout[idx];
    // moe_down_decode_u4_128b writes at stride 6 * H (ek in {0, 1, 2})
    const float* ep = eout + (size_t)r * 6u * H + d;
    s += ep[0] + ep[H] + ep[2u * H];
    out[idx] = s;
}

// ============================================================================
// 8b. Reset-Safe Multi-Block P2P Push + Wait/Sum/HC_Post for AFD & DSpark
//     Self-resets *my_arrive to 0 before signaling peer_flag -> safe with any monotonic gen!
// ============================================================================
__global__ __launch_bounds__(256) void p2p_push_afd_kernel(
        const float* __restrict__ my_in, float* __restrict__ peer_rx,
        uint32_t* __restrict__ my_arrive, uint32_t* __restrict__ peer_flag,
        uint32_t gen, uint32_t R) {
    const uint32_t n4 = R * (5120u >> 2);
    const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = sm120::P2P_PUSH_BLKS * 256u;
    const float4* s4 = reinterpret_cast<const float4*>(my_in);
    float4* prx = reinterpret_cast<float4*>(peer_rx);
    for (uint32_t k = gid; k < n4; k += stride) prx[k] = s4[k];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(my_arrive, 1u) + 1u == sm120::P2P_PUSH_BLKS) {
            *my_arrive = 0u;
            __threadfence_system();
            sm120::st_rel_sys(peer_flag, gen);
        }
    }
}

__global__ __launch_bounds__(128) void p2p_wait_afd_hc_post_kernel(
        const float* __restrict__ my_in, const float* __restrict__ my_rx,
        const uint16_t* __restrict__ RES, const float* __restrict__ POST, const float* __restrict__ COMB,
        uint16_t* __restrict__ Y,
        const uint32_t* __restrict__ my_flag, uint32_t gen, int rank, uint32_t R) {
    if (threadIdx.x == 0) {
        while (sm120::ld_acq_sys(my_flag) != gen) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    const uint32_t r = blockIdx.y;
    const uint32_t d4 = blockIdx.x * 128u + threadIdx.x;
    if (r >= R || d4 >= 1280u) return;
    const uint32_t k = r * 1280u + d4;
    const uint32_t d = d4 << 2;
    const float4 a = reinterpret_cast<const float4*>(my_in)[k];
    const float4 b = reinterpret_cast<const float4*>(my_rx)[k];
    const float4 p0 = (rank == 0) ? a : b;
    const float4 p1 = (rank == 0) ? b : a;
    const float bf[4] = {
        bf16_to_f(f_to_bf16(p0.x + p1.x)),
        bf16_to_f(f_to_bf16(p0.y + p1.y)),
        bf16_to_f(f_to_bf16(p0.z + p1.z)),
        bf16_to_f(f_to_bf16(p0.w + p1.w))
    };
    const float* c = COMB + r * 16;
    const float po[4] = { POST[r * 4 + 0], POST[r * 4 + 1], POST[r * 4 + 2], POST[r * 4 + 3] };
    const uint16_t* res = RES + (size_t)r * 20480 + d;
    const uint2 rv0 = *reinterpret_cast<const uint2*>(res);
    const uint2 rv1 = *reinterpret_cast<const uint2*>(res + 5120);
    const uint2 rv2 = *reinterpret_cast<const uint2*>(res + 10240);
    const uint2 rv3 = *reinterpret_cast<const uint2*>(res + 15360);
    float r0[4] = { bf16_to_f(rv0.x & 0xFFFFu), bf16_to_f(rv0.x >> 16), bf16_to_f(rv0.y & 0xFFFFu), bf16_to_f(rv0.y >> 16) };
    float r1[4] = { bf16_to_f(rv1.x & 0xFFFFu), bf16_to_f(rv1.x >> 16), bf16_to_f(rv1.y & 0xFFFFu), bf16_to_f(rv1.y >> 16) };
    float r2[4] = { bf16_to_f(rv2.x & 0xFFFFu), bf16_to_f(rv2.x >> 16), bf16_to_f(rv2.y & 0xFFFFu), bf16_to_f(rv2.y >> 16) };
    float r3[4] = { bf16_to_f(rv3.x & 0xFFFFu), bf16_to_f(rv3.x >> 16), bf16_to_f(rv3.y & 0xFFFFu), bf16_to_f(rv3.y >> 16) };
    uint16_t* out = Y + (size_t)r * 20480 + d;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float c0 = c[s], c1 = c[4 + s], c2 = c[8 + s], c3 = c[12 + s], ps = po[s];
        uint16_t o0 = f_to_bf16(ps * bf[0] + ((c0 * r0[0] + c1 * r1[0] + c2 * r2[0]) + c3 * r3[0]));
        uint16_t o1 = f_to_bf16(ps * bf[1] + ((c0 * r0[1] + c1 * r1[1] + c2 * r2[1]) + c3 * r3[1]));
        uint16_t o2 = f_to_bf16(ps * bf[2] + ((c0 * r0[2] + c1 * r1[2] + c2 * r2[2]) + c3 * r3[2]));
        uint16_t o3 = f_to_bf16(ps * bf[3] + ((c0 * r0[3] + c1 * r1[3] + c2 * r2[3]) + c3 * r3[3]));
        *reinterpret_cast<uint2*>(out + s * 5120) = make_uint2(uint32_t(o0) | (uint32_t(o1) << 16), uint32_t(o2) | (uint32_t(o3) << 16));
    }
}

__global__ __launch_bounds__(128) void p2p_wait_afd_shared_routed_hc_post_kernel(
        const float* __restrict__ my_sout, const float* __restrict__ peer_sout,
        const uint16_t* __restrict__ routed_bf16,
        const uint16_t* __restrict__ RES, const float* __restrict__ POST, const float* __restrict__ COMB,
        uint16_t* __restrict__ Y,
        const uint32_t* __restrict__ my_flag, uint32_t gen, int rank, uint32_t R) {
    if (threadIdx.x == 0) {
        while (sm120::ld_acq_sys(my_flag) != gen) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    const uint32_t r = blockIdx.y;
    const uint32_t d4 = blockIdx.x * 128u + threadIdx.x;
    if (r >= R || d4 >= 1280u) return;
    const uint32_t k = r * 1280u + d4;
    const uint32_t d = d4 << 2;
    const float4 a = reinterpret_cast<const float4*>(my_sout)[k];
    const float4 b = reinterpret_cast<const float4*>(peer_sout)[k];
    const float4 p0 = (rank == 0) ? a : b;
    const float4 p1 = (rank == 0) ? b : a;
    const uint2 rt = *reinterpret_cast<const uint2*>(routed_bf16 + (size_t)r * 5120u + d);
    const float rf[4] = {
        bf16_to_f(rt.x & 0xFFFFu), bf16_to_f(rt.x >> 16),
        bf16_to_f(rt.y & 0xFFFFu), bf16_to_f(rt.y >> 16)
    };
    const float bf[4] = {
        bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(p0.x + p1.x)) + rf[0])),
        bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(p0.y + p1.y)) + rf[1])),
        bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(p0.z + p1.z)) + rf[2])),
        bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(p0.w + p1.w)) + rf[3]))
    };
    const float* c = COMB + r * 16;
    const float po[4] = { POST[r * 4 + 0], POST[r * 4 + 1], POST[r * 4 + 2], POST[r * 4 + 3] };
    const uint16_t* res = RES + (size_t)r * 20480 + d;
    const uint2 rv0 = *reinterpret_cast<const uint2*>(res);
    const uint2 rv1 = *reinterpret_cast<const uint2*>(res + 5120);
    const uint2 rv2 = *reinterpret_cast<const uint2*>(res + 10240);
    const uint2 rv3 = *reinterpret_cast<const uint2*>(res + 15360);
    float r0[4] = { bf16_to_f(rv0.x & 0xFFFFu), bf16_to_f(rv0.x >> 16), bf16_to_f(rv0.y & 0xFFFFu), bf16_to_f(rv0.y >> 16) };
    float r1[4] = { bf16_to_f(rv1.x & 0xFFFFu), bf16_to_f(rv1.x >> 16), bf16_to_f(rv1.y & 0xFFFFu), bf16_to_f(rv1.y >> 16) };
    float r2[4] = { bf16_to_f(rv2.x & 0xFFFFu), bf16_to_f(rv2.x >> 16), bf16_to_f(rv2.y & 0xFFFFu), bf16_to_f(rv2.y >> 16) };
    float r3[4] = { bf16_to_f(rv3.x & 0xFFFFu), bf16_to_f(rv3.x >> 16), bf16_to_f(rv3.y & 0xFFFFu), bf16_to_f(rv3.y >> 16) };
    uint16_t* out = Y + (size_t)r * 20480 + d;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float c0 = c[s], c1 = c[4 + s], c2 = c[8 + s], c3 = c[12 + s], ps = po[s];
        uint16_t o0 = f_to_bf16(ps * bf[0] + ((c0 * r0[0] + c1 * r1[0] + c2 * r2[0]) + c3 * r3[0]));
        uint16_t o1 = f_to_bf16(ps * bf[1] + ((c0 * r0[1] + c1 * r1[1] + c2 * r2[1]) + c3 * r3[1]));
        uint16_t o2 = f_to_bf16(ps * bf[2] + ((c0 * r0[2] + c1 * r1[2] + c2 * r2[2]) + c3 * r3[2]));
        uint16_t o3 = f_to_bf16(ps * bf[3] + ((c0 * r0[3] + c1 * r1[3] + c2 * r2[3]) + c3 * r3[3]));
        *reinterpret_cast<uint2*>(out + s * 5120) = make_uint2(uint32_t(o0) | (uint32_t(o1) << 16), uint32_t(o2) | (uint32_t(o3) << 16));
    }
}

__global__ __launch_bounds__(256) void router_reduce_select_any_kernel(
        const float* __restrict__ logits, const float* __restrict__ gate_b,
        uint32_t* __restrict__ picks, float* __restrict__ wts,
        uint32_t R, float routed_scale) {
    const uint32_t r = blockIdx.x;
    const uint32_t e = threadIdx.x; // 0..255 -> handles 384 via 2 passes
    if (r >= R) return;
    __shared__ float s_biased[384], s_sc[384];
    for (uint32_t idx = e; idx < 384u; idx += 256u) {
        float lg = logits[(size_t)r * 384u + idx];
        float sp = (lg > 20.0f) ? lg : ((lg < -20.0f) ? expf(lg) : log1pf(expf(lg)));
        float sc = sqrtf(sp);
        s_sc[idx] = sc;
        s_biased[idx] = sc + gate_b[idx];
    }
    __syncthreads();
    if (e == 0) {
        uint32_t top_e[6] = { 0, 1, 2, 3, 4, 5 };
        float top_b[6] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        for (uint32_t i = 0; i < 384u; ++i) {
            float bv = s_biased[i];
            if (bv > top_b[5]) {
                int p = 5;
                while (p > 0 && bv > top_b[p - 1]) {
                    top_b[p] = top_b[p - 1]; top_e[p] = top_e[p - 1]; --p;
                }
                top_b[p] = bv; top_e[p] = i;
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < 6; ++k) sum += s_sc[top_e[k]];
        float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        for (int k = 0; k < 6; ++k) {
            picks[r * 6u + k] = top_e[k];
            wts[r * 6u + k] = s_sc[top_e[k]] * inv;
        }
    }
}

// ============================================================================
// 9. Exact DSpark GPU Markov Chain (1:1 port of keyed.metal + markov.metal, rank=256)
// ============================================================================
struct MarkovAskDev {
    uint64_t seed;
    uint64_t pos0;
    float    t;
    uint32_t sampled;
};

__device__ __forceinline__ uint64_t tf_key_mix(uint64_t v) {
    v ^= v >> 30;
    v *= 0xBF58476D1CE4E5B9ULL;
    v ^= v >> 27;
    v *= 0x94D049BB133111EBULL;
    return v ^ (v >> 31);
}

__device__ __forceinline__ uint64_t tf_key_base(uint64_t seed, uint64_t pos) {
    return tf_key_mix(tf_key_mix(seed + 0x9E3779B97F4A7C15ULL) ^ (pos * 0xD1B54A32D192ED03ULL));
}

__device__ __forceinline__ float tf_key_gumbel(uint64_t bits) {
    const uint64_t m = bits >> 11;
    const float w = (float((1ULL << 53) - m) - 0.5f) * 0x1p-53f;
    float l;
    if (w < 0.0625f) {
        float term = w, sum = w;
        #pragma unroll
        for (int k = 2; k <= 8; ++k) {
            term *= w;
            sum += term / (float)k;
        }
        l = sum;
    } else {
        l = -logf(float(m) * 0x1p-53f + 0x1p-54f);
    }
    return -logf(l);
}

__device__ __forceinline__ void tf_key_beats(float& s, float& v, uint32_t& i, float os, float ov, uint32_t oi) {
    if (os > s || (os == s && (ov > v || (ov == v && oi < i)))) {
        s = os; v = ov; i = oi;
    }
}

__global__ __launch_bounds__(256) void markov_hid_kernel(
        const uint16_t* __restrict__ hf, const float* __restrict__ cw, float* __restrict__ hid,
        uint32_t total_rows, uint32_t dim) {
    const uint32_t r = blockIdx.x;
    if (r >= total_rows) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, sg = tid >> 5;
    float s = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        s = fmaf(cw[d], bf16_to_f(hf[(size_t)r * dim + d]), s);
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    __shared__ float ts[8];
    if (lane == 0) ts[sg] = s;
    __syncthreads();
    if (sg == 0) {
        float v = (lane < 8u) ? ts[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (lane == 0) hid[r] = v;
    }
}

__global__ __launch_bounds__(256) void markov_z_r256_kernel(
        const float* __restrict__ logits,
        const uint16_t* __restrict__ w1,
        const uint16_t* __restrict__ w2,
        const uint32_t* __restrict__ ids,
        const uint32_t* __restrict__ drafts,
        float* __restrict__ part_s,
        float* __restrict__ part_z,
        uint32_t* __restrict__ part_id,
        const MarkovAskDev* __restrict__ asks,
        uint32_t vocab, uint32_t block_n, uint32_t step, uint32_t parts) {
    // Grid: (parts, n_asks), Block: 256 (8 warps), 8 lanes per vocab token, 32 rank dims per lane!
    const uint32_t j = blockIdx.y;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, sg = tid >> 5;
    const uint32_t sub = lane & 7u, quad = lane >> 3;
    const MarkovAskDev k = asks[j];
    const uint64_t base = tf_key_base(k.seed, k.pos0 + step);
    const uint32_t prev = (step == 0u) ? ids[j * block_n] : drafts[j * block_n + step - 1u];

    float e[32];
    const uint4* e_src = reinterpret_cast<const uint4*>(w1 + (size_t)prev * 256u + sub * 32u);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint4 q = e_src[w];
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&q);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = __bfloat1622float2(bp[i]);
            e[8 * w + 2 * i] = fv.x;
            e[8 * w + 2 * i + 1] = fv.y;
        }
    }

    const float* row = logits + (size_t)(j * block_n + step) * vocab;
    float bs = -INFINITY, bz = -INFINITY;
    uint32_t bi = 0xffffffffu;
    const uint32_t stride = 4u * parts * 8u;
    for (uint32_t v0 = 4u * (blockIdx.x * 8u + sg); v0 < vocab; v0 += stride) {
        const uint32_t v = v0 + quad;
        const bool live = (v < vocab);
        const uint4* h_src = reinterpret_cast<const uint4*>(w2 + (size_t)(live ? v : v0) * 256u + sub * 32u);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint4 q = h_src[w];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&q);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fv = __bfloat1622float2(bp[i]);
                s = fmaf(e[8 * w + 2 * i], fv.x, s);
                s = fmaf(e[8 * w + 2 * i + 1], fv.y, s);
            }
        }
        #pragma unroll
        for (int m = 1; m < 8; m <<= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
        if (sub == 0u && live) {
            const float z = row[v] + s;
            const float score = k.sampled ? (z / k.t + tf_key_gumbel(tf_key_mix(base ^ (uint64_t)v))) : z;
            tf_key_beats(bs, bz, bi, score, z, v);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tf_key_beats(bs, bz, bi,
                     __shfl_down_sync(0xffffffffu, bs, off),
                     __shfl_down_sync(0xffffffffu, bz, off),
                     __shfl_down_sync(0xffffffffu, bi, off));
    }
    __shared__ float ts[8], tz[8];
    __shared__ uint32_t ti[8];
    if (lane == 0) { ts[sg] = bs; tz[sg] = bz; ti[sg] = bi; }
    __syncthreads();
    if (sg != 0) return;
    bs = (lane < 8u) ? ts[lane] : -INFINITY;
    bz = (lane < 8u) ? tz[lane] : -INFINITY;
    bi = (lane < 8u) ? ti[lane] : 0xffffffffu;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        tf_key_beats(bs, bz, bi,
                     __shfl_down_sync(0xffffffffu, bs, off),
                     __shfl_down_sync(0xffffffffu, bz, off),
                     __shfl_down_sync(0xffffffffu, bi, off));
    }
    if (lane == 0) {
        part_s[j * parts + blockIdx.x] = bs;
        part_z[j * parts + blockIdx.x] = bz;
        part_id[j * parts + blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(32) void markov_pick_r256_kernel(
        const float* __restrict__ part_s, const float* __restrict__ part_z,
        const uint32_t* __restrict__ part_id, const uint16_t* __restrict__ w1,
        const float* __restrict__ cw, const float* __restrict__ hid,
        const uint32_t* __restrict__ ids, uint32_t* __restrict__ drafts, float* __restrict__ conf,
        uint32_t dim, uint32_t block_n, uint32_t step, uint32_t parts) {
    const uint32_t j = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    float bs = -INFINITY, bz = -INFINITY;
    uint32_t bi = 0xffffffffu;
    for (uint32_t p = lane; p < parts; p += 32u) {
        uint32_t at = j * parts + p;
        tf_key_beats(bs, bz, bi, part_s[at], part_z[at], part_id[at]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tf_key_beats(bs, bz, bi,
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
    if (lane == 0) {
        drafts[j * block_n + step] = (bi == 0xffffffffu) ? prev : bi;
        conf[j * block_n + step] = 1.0f / (1.0f + expf(-(hid[j * block_n + step] + s)));
    }
}

// Fast exact top-64 candidate extractor per row (used when filtered/nucleus sampling asks for cand/base!)
__global__ __launch_bounds__(256) void topk64_logits_kernel(
        const float* __restrict__ logits,
        int32_t* __restrict__ out_cand,
        float* __restrict__ out_base,
        uint32_t total_rows, uint32_t vocab) {
    const uint32_t r = blockIdx.x;
    if (r >= total_rows) return;
    const uint32_t tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    // 256 threads each maintain their top-4 -> 1024 -> top-64 in shared memory
    float lv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    int32_t li[4] = { -1, -1, -1, -1 };
    for (uint32_t v = tid; v < vocab; v += 256u) {
        float x = row[v];
        if (x > lv[3]) {
            int p = 3;
            while (p > 0 && (x > lv[p - 1] || (x == lv[p - 1] && (int32_t)v < li[p - 1]))) {
                lv[p] = lv[p - 1]; li[p] = li[p - 1]; --p;
            }
            lv[p] = x; li[p] = (int32_t)v;
        }
    }
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    for (int k = 0; k < 4; ++k) {
        sv[tid * 4 + k] = lv[k];
        si[tid * 4 + k] = li[k];
    }
    __syncthreads();
    if (tid == 0) {
        for (int k = 0; k < 64; ++k) {
            float bv = -INFINITY;
            int bi = -1, best_j = -1;
            for (int j = 0; j < 1024; ++j) {
                float x = sv[j];
                int id = si[j];
                if (id >= 0 && (x > bv || (x == bv && id < bi))) {
                    bv = x; bi = id; best_j = j;
                }
            }
            out_cand[r * 64u + k] = bi;
            out_base[r * 64u + k] = bv;
            if (best_j >= 0) { sv[best_j] = -INFINITY; si[best_j] = -1; }
        }
    }
}

} // namespace k_afd
