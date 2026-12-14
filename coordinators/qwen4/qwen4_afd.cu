// SPDX-License-Identifier: Apache-2.0
// Standalone HybridAFD CUDA kernels for Qwen4-35B-A3B (routing, vectorized uint4 BF16 GEMV/Split-K,
// batched Tensor-Core BF16 GEMM, fused HC RMSNorm, GDN prefill, MTP helpers, and remote AFD packing).
// Compiled as its own fatbin (qwen4_afd) with TensorFold's IEEE glue flags — zero patches to qwen4_hc.cu.
#include "common/glue_math.cuh"
#include "common/kv_pages.cuh"
#ifdef __CUDACC__
#include "common/qmm_frag.cuh"
#endif
#include <cuda_fp16.h>

// A token prefix may have been computed by single-token decode, a draft,
// or a bulk prefill. Require byte equality before aliasing two full pages.
// The host submits aligned, 256-byte-padded pages. One byte per CTA is
// written unconditionally, so reusing this output needs no separate clear.
extern "C" __global__ void qwen4_kv_page_mismatch(
    const uint4 *a, const uint4 *b, unsigned long long n, unsigned char *flags) {
    unsigned int diff = 0;
    for (unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += gridDim.x * blockDim.x) {
        const uint4 x = a[i], y = b[i];
        diff |= (x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w);
    }
    const int mismatch = __syncthreads_or(diff != 0);
    if (threadIdx.x == 0) flags[blockIdx.x] = (unsigned char)mismatch;
}

#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
__device__ __forceinline__ float hc_sigmoid(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return x < 0 ? __fdiv_rn(e, __fadd_rn(1.0f,e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f,e));
}

// Qwen4-MoE routing: exact top-K (lower index wins ties) + FP32 softmax over selected top-K rounded to BF16.
// Register-resident for E <= 256 (1 barrier/k instead of 2, zero s_logits smem reload); smem fallback for E > 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_route(
    const unsigned short* __restrict__ logits,
    int* __restrict__ ids,
    float* __restrict__ wts,
    int rows, int E, int K) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wv[2][8];
    __shared__ int s_wi[2][8];
    __shared__ float s_top_v[16];
    __shared__ int s_top_i[16];
    const unsigned short* row_in = logits + (unsigned long long)r * E;
    if (E <= 256) {
        float my_v = (tid < E) ? tf_wo_bf(__ldg(row_in + tid)) : -INFINITY;
        for (int k = 0; k < K; ++k) {
            const int b = k & 1;
            float best = my_v;
            int best_i = (tid < E) ? tid : 0x7fffffff;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best || (ov == best && oi < best_i)) {
                    best = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                s_wv[b][warp] = best;
                s_wi[b][warp] = best_i;
            }
            __syncthreads();
            float gb = s_wv[b][0];
            int gi = s_wi[b][0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float ov = s_wv[b][w];
                const int oi = s_wi[b][w];
                if (ov > gb || (ov == gb && oi < gi)) {
                    gb = ov;
                    gi = oi;
                }
            }
            if (gi == 0x7fffffff) gi = 0;
            if (tid == gi) my_v = -INFINITY;
            if (tid == 0) {
                s_top_v[k] = gb;
                s_top_i[k] = gi;
            }
        }
    } else {
        __shared__ float s_logits[512];
        for (int i = tid; i < E; i += 256) s_logits[i] = tf_wo_bf(row_in[i]);
        __syncthreads();
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY;
            int best_i = 0x7fffffff;
            for (int e = tid; e < E; e += 256) {
                const float v = s_logits[e];
                if (v > best || (v == best && e < best_i)) {
                    best = v;
                    best_i = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
                if (ov > best || (ov == best && oi < best_i)) {
                    best = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                s_wv[0][warp] = best;
                s_wi[0][warp] = best_i;
            }
            __syncthreads();
            if (tid == 0) {
                float gb = s_wv[0][0];
                int gi = s_wi[0][0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    const float ov = s_wv[0][w];
                    const int oi = s_wi[0][w];
                    if (ov > gb || (ov == gb && oi < gi)) {
                        gb = ov;
                        gi = oi;
                    }
                }
                if (gi == 0x7fffffff) gi = 0;
                s_top_v[k] = gb;
                s_top_i[k] = gi;
                s_logits[gi] = -INFINITY;
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const float max_v = s_top_v[0];
        float sum_e = 0.0f;
        float exps[16];
        for (int k = 0; k < K; ++k) {
            exps[k] = expf(s_top_v[k] - max_v);
            sum_e += exps[k];
        }
        int* out_i = ids + (unsigned long long)r * K;
        float* out_w = wts + (unsigned long long)r * K;
        for (int k = 0; k < K; ++k) {
            out_i[k] = s_top_i[k];
            out_w[k] = tf_wo_bf(tf_wo_round(exps[k] / sum_e));
        }
    }
}

// Vectorized uint4 0-ULP HC low-rank activation (exact SiLU(bf16(x / S)), 0.10 ms across 81 calls).
// Grid = ((cols/8 + 127)/128, rows), block = 128, cols % 8 == 0.
extern "C" __global__ void __launch_bounds__(128) qwen4_hc_activate_vec(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ y,
    int rows, int cols, int streams) {
    const int c8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || c8 >= cols) return;
    const size_t off = (size_t)r * cols + c8;
    const uint4 iv = __ldg(reinterpret_cast<const uint4*>(x + off));
    const unsigned short* ip = reinterpret_cast<const unsigned short*>(&iv);
    uint4 ov;
    unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
    const float fs = (float)streams;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float divided = tf_wo_bf(tf_wo_round(__fdiv_rn(tf_wo_bf(ip[i]), fs)));
        const float e = tf_glue::tf_exp(-fabsf(divided));
        const float silu = __fdiv_rn(divided < 0.0f ? __fmul_rn(divided, e) : divided, __fadd_rn(1.0f, e));
        op[i] = tf_wo_round(silu);
    }
    *reinterpret_cast<uint4*>(y + off) = ov;
}

// Vectorized uint4 0-ULP SwiGLU matching qwen4_dense_act (width % 8 == 0).
// Grid = ((width/8 + 127)/128, rows), block = 128.
extern "C" __global__ void __launch_bounds__(128) qwen4_swiglu_vec(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int rows, int width) {
    const int c8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || c8 >= width) return;
    const size_t off = (size_t)r * width + c8;
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + off));
    const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up + off));
    const unsigned short* gp = reinterpret_cast<const unsigned short*>(&gv);
    const unsigned short* up_p = reinterpret_cast<const unsigned short*>(&uv);
    uint4 ov;
    unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = tf_wo_bf(gp[i]);
        const float e = tf_glue::tf_exp(-fabsf(g));
        const float silu = __fdiv_rn(g < 0.0f ? __fmul_rn(g, e) : g, __fadd_rn(1.0f, e));
        op[i] = tf_wo_round(__fmul_rn(tf_wo_bf(tf_wo_round(silu)), tf_wo_bf(up_p[i])));
    }
    *reinterpret_cast<uint4*>(out + off) = ov;
}

// Qwen4-MoE weighted combine matching Metal 4 down_combine FP32 FMA order -> BF16 rounding (0-ULP parity).
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_combine_bf16(
    const unsigned short* __restrict__ eout,
    const float* __restrict__ wts,
    unsigned short* __restrict__ out,
    int rows, int H, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= H || r >= rows) return;
    float acc = 0.0f;
    const unsigned long long base_pair = (unsigned long long)r * K;
    for (int s = 0; s < K; ++s) {
        const float w = wts[base_pair + s];
        const float v = tf_wo_bf(eout[(base_pair + s) * H + c]);
        acc = __fmaf_rn(w, v, acc);
    }
    out[(unsigned long long)r * H + c] = tf_wo_round(acc);
}

// Qwen4-MoE add sigmoid-gated shared expert: out = bf16(y_routed + bf16(bf16(sigmoid(sh_gate)) * y_shared)).
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_add_shared(
    const unsigned short* __restrict__ y_routed,
    const unsigned short* __restrict__ y_shared,
    const unsigned short* __restrict__ sh_gate,
    unsigned short* __restrict__ out,
    int rows, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= H || r >= rows) return;
    const unsigned long long idx = (unsigned long long)r * H + c;
    const float g_bf = tf_wo_bf(tf_wo_round(hc_sigmoid(tf_wo_bf(sh_gate[r]))));
    const float sh = tf_wo_bf(tf_wo_round(g_bf * tf_wo_bf(y_shared[idx])));
    out[idx] = tf_wo_round(tf_wo_bf(y_routed[idx]) + sh);
}

// Fused uint4 0-ULP MoE combine + sigmoid-gated shared expert add (eliminates y_routed round-trip).
// Grid = ((H/8 + 127)/128, rows), block = 128, H % 8 == 0.
extern "C" __global__ void __launch_bounds__(128) qwen4_moe_combine_add_shared_vec(
    const unsigned short* __restrict__ eout,
    const float* __restrict__ wts,
    const unsigned short* __restrict__ y_shared,
    const unsigned short* __restrict__ sh_gate,
    unsigned short* __restrict__ out,
    int rows, int H, int K) {
    const int c8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || c8 >= H) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const size_t base_pair = (size_t)r * K;
    for (int s = 0; s < K; ++s) {
        const float w = wts[base_pair + s];
        const uint4 ev = __ldg(reinterpret_cast<const uint4*>(eout + (base_pair + s) * H + c8));
        const unsigned short* ep = reinterpret_cast<const unsigned short*>(&ev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fmaf_rn(w, tf_wo_bf(ep[i]), acc[i]);
        }
    }
    const float g_bf = tf_wo_bf(tf_wo_round(hc_sigmoid(tf_wo_bf(sh_gate[r]))));
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(y_shared + (size_t)r * H + c8));
    const unsigned short* sp = reinterpret_cast<const unsigned short*>(&sv);
    uint4 ov;
    unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float routed_bf = tf_wo_bf(tf_wo_round(acc[i]));
        const float sh = tf_wo_bf(tf_wo_round(g_bf * tf_wo_bf(sp[i])));
        op[i] = tf_wo_round(routed_bf + sh);
    }
    *reinterpret_cast<uint4*>(out + (size_t)r * H + c8) = ov;
}

// Invert sorted expert permutation: inv_rank[members[i]] = i (pairs threads, ~0.004 ms/layer).
extern "C" __global__ void __launch_bounds__(256) qwen4_invert_members(
    const int* __restrict__ members,
    int* __restrict__ inv_rank,
    int pairs) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < pairs) {
        inv_rank[members[i]] = i;
    }
}

// Fused uint4 0-ULP MoE combine from contiguous sorted eout (indexed by inv_rank) + sigmoid-gated shared expert add.
// Grid = ((H/8 + 127)/128, rows), block = 128, H % 8 == 0.
extern "C" __global__ void __launch_bounds__(128) qwen4_moe_combine_add_shared_ranked(
    const unsigned short* __restrict__ eout_sorted,
    const int* __restrict__ inv_rank,
    const float* __restrict__ wts,
    const unsigned short* __restrict__ y_shared,
    const unsigned short* __restrict__ sh_gate,
    unsigned short* __restrict__ out,
    int rows, int H, int K) {
    const int c8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || c8 >= H) return;
    float acc[8] = {0,0,0,0,0,0,0,0};
    const size_t base_pair = (size_t)r * K;
    for (int s = 0; s < K; ++s) {
        const float w = wts[base_pair + s];
        const int pos = inv_rank[base_pair + s];
        const uint4 ev = __ldg(reinterpret_cast<const uint4*>(eout_sorted + (size_t)pos * H + c8));
        const unsigned short* ep = reinterpret_cast<const unsigned short*>(&ev);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fmaf_rn(w, tf_wo_bf(ep[i]), acc[i]);
        }
    }
    const float g_bf = tf_wo_bf(tf_wo_round(hc_sigmoid(tf_wo_bf(sh_gate[r]))));
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(y_shared + (size_t)r * H + c8));
    const unsigned short* sp = reinterpret_cast<const unsigned short*>(&sv);
    uint4 ov;
    unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float routed_bf = tf_wo_bf(tf_wo_round(acc[i]));
        const float sh = tf_wo_bf(tf_wo_round(g_bf * tf_wo_bf(sp[i])));
        op[i] = tf_wo_round(routed_bf + sh);
    }
    *reinterpret_cast<uint4*>(out + (size_t)r * H + c8) = ov;
}

// Broadcast [rows, D] BF16 -> [rows, S, D] BF16 via coalesced uint4 (0-ULP exact, D % 8 == 0).
// Grid = ((D/8 + 127)/128, rows), block = 128.
extern "C" __global__ void __launch_bounds__(128) qwen4_broadcast_streams(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int rows, int D, int S) {
    const int d8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || d8 >= D) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src + (size_t)r * D + d8));
    for (int s = 0; s < S; ++s) {
        *reinterpret_cast<uint4*>(dst + ((size_t)r * S + s) * D + d8) = v;
    }
}

#ifdef __CUDACC__
// Fast batched Tensor-Core BF16 GEMM for multi-row Qwen4 prefill: Y[M, dst_stride] = bf16(X[M, K] @ W[N, K]^T).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (sm_80+, works on sm_89/sm_120/sm_121).
// Tile: BM=32, BN=64, BK=32, 4 warps (128 threads), ~6.9 KiB shared memory, 0 external deps.
extern "C" __global__ void __launch_bounds__(128) qwen4_gemm_bf16(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    unsigned short* __restrict__ Y,
    int M, int N, int K, int dst_stride, int col_off) {
    const int block_m = (int)blockIdx.y * 32;
    const int block_n = (int)blockIdx.x * 64;
    if (block_m >= M || block_n >= N) return;

    const int tid_all = (int)threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int wm = warp >> 1;      // 0..1 (16 rows per warp)
    const int wn = warp & 1;       // 0..1 (32 cols = 4 x 8 per warp)
    const int m0 = wm * 16;
    const int n0 = wn * 32;
    const int group = lane >> 2;   // 0..7
    const int tid = lane & 3;      // 0..3

    __shared__ __align__(16) unsigned short smX[32][40];
    __shared__ __align__(16) unsigned short smW[64][40];

    float acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const bool vec_k = ((K & 7) == 0);
    const int x_rm = tid_all >> 2;         // 0..31
    const int x_rk8 = (tid_all & 3) << 3;  // 0, 8, 16, 24
    const int w_rn0 = tid_all >> 2;        // 0..31
    const int w_rk8 = (tid_all & 3) << 3;  // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (vec_k && (k0 + 32 <= K)) {
            const int gm = block_m + x_rm;
            *reinterpret_cast<uint4*>(&smX[x_rm][x_rk8]) = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + (unsigned long long)gm * K + k0 + x_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
            const int gn0 = block_n + w_rn0;
            *reinterpret_cast<uint4*>(&smW[w_rn0][w_rk8]) = (gn0 < N)
                ? __ldg(reinterpret_cast<const uint4*>(W + (unsigned long long)gn0 * K + k0 + w_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
            const int gn1 = gn0 + 32;
            *reinterpret_cast<uint4*>(&smW[w_rn0 + 32][w_rk8]) = (gn1 < N)
                ? __ldg(reinterpret_cast<const uint4*>(W + (unsigned long long)gn1 * K + k0 + w_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
            for (int idx = tid_all; idx < 32 * 32; idx += 128) {
                const int rm = idx >> 5;
                const int rk = idx & 31;
                const int gm = block_m + rm;
                const int gk = k0 + rk;
                smX[rm][rk] = (gm < M && gk < K) ? X[(unsigned long long)gm * K + gk] : 0;
            }
#pragma unroll
            for (int idx = tid_all; idx < 64 * 32; idx += 128) {
                const int rn = idx >> 5;
                const int rk = idx & 31;
                const int gn = block_n + rn;
                const int gk = k0 + rk;
                smW[rn][rk] = (gn < N && gk < K) ? W[(unsigned long long)gn * K + gk] : 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int k_lo = kk + tid * 2;
            const int k_hi = k_lo + 8;
            const unsigned int a0 = (unsigned int)smX[m0 + group][k_lo] | ((unsigned int)smX[m0 + group][k_lo + 1] << 16);
            const unsigned int a1 = (unsigned int)smX[m0 + group + 8][k_lo] | ((unsigned int)smX[m0 + group + 8][k_lo + 1] << 16);
            const unsigned int a2 = (unsigned int)smX[m0 + group][k_hi] | ((unsigned int)smX[m0 + group][k_hi + 1] << 16);
            const unsigned int a3 = (unsigned int)smX[m0 + group + 8][k_hi] | ((unsigned int)smX[m0 + group + 8][k_hi + 1] << 16);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = n0 + ni * 8 + group;
                const unsigned int b0 = (unsigned int)smW[nr][k_lo] | ((unsigned int)smW[nr][k_lo + 1] << 16);
                const unsigned int b1 = (unsigned int)smW[nr][k_hi] | ((unsigned int)smW[nr][k_hi + 1] << 16);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int r0 = block_m + m0 + group;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = block_n + n0 + ni * 8 + tid * 2;
        if (r0 < M) {
            if (c0 < N) Y[(unsigned long long)r0 * dst_stride + col_off + c0] = tf_wo_round(acc[ni][0]);
            if (c0 + 1 < N) Y[(unsigned long long)r0 * dst_stride + col_off + c0 + 1] = tf_wo_round(acc[ni][1]);
        }
        if (r1 < M) {
            if (c0 < N) Y[(unsigned long long)r1 * dst_stride + col_off + c0] = tf_wo_round(acc[ni][2]);
            if (c0 + 1 < N) Y[(unsigned long long)r1 * dst_stride + col_off + c0 + 1] = tf_wo_round(acc[ni][3]);
        }
    }
}

// Split-K Tensor-Core BF16 GEMM for narrow-N, large-K prefill projections (hc_down, hc_inject, router, shared).
// split_k is selected strictly from (N, K) (never M) so cold == warm remains 100% chunk-invariant.
extern "C" __global__ void __launch_bounds__(128) qwen4_gemm_bf16_splitk(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    float* __restrict__ PART,
    int M, int N, int K, int split_k) {
    const int block_m = (int)blockIdx.y * 32;
    const int block_n = (int)blockIdx.x * 64;
    const int sp = (int)blockIdx.z;
    if (block_m >= M || block_n >= N || sp >= split_k) return;

    const int k_chunk = ((K / split_k) + 31) & ~31;
    const int k_start = sp * k_chunk;
    const int k_end = (k_start + k_chunk < K) ? (k_start + k_chunk) : K;

    const int tid_all = (int)threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int m0 = wm * 16;
    const int n0 = wn * 32;
    const int group = lane >> 2;
    const int tid = lane & 3;

    __shared__ __align__(16) unsigned short smX[32][40];
    __shared__ __align__(16) unsigned short smW[64][40];

    float acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const bool vec_k = ((K & 7) == 0);
    const int x_rm = tid_all >> 2;
    const int x_rk8 = (tid_all & 3) << 3;
    const int w_rn0 = tid_all >> 2;
    const int w_rk8 = (tid_all & 3) << 3;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        if (vec_k && (k0 + 32 <= k_end)) {
            const int gm = block_m + x_rm;
            *reinterpret_cast<uint4*>(&smX[x_rm][x_rk8]) = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + (unsigned long long)gm * K + k0 + x_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
            const int gn0 = block_n + w_rn0;
            *reinterpret_cast<uint4*>(&smW[w_rn0][w_rk8]) = (gn0 < N)
                ? __ldg(reinterpret_cast<const uint4*>(W + (unsigned long long)gn0 * K + k0 + w_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
            const int gn1 = gn0 + 32;
            *reinterpret_cast<uint4*>(&smW[w_rn0 + 32][w_rk8]) = (gn1 < N)
                ? __ldg(reinterpret_cast<const uint4*>(W + (unsigned long long)gn1 * K + k0 + w_rk8))
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
            for (int idx = tid_all; idx < 32 * 32; idx += 128) {
                const int rm = idx >> 5;
                const int rk = idx & 31;
                const int gm = block_m + rm;
                const int gk = k0 + rk;
                smX[rm][rk] = (gm < M && gk < k_end) ? X[(unsigned long long)gm * K + gk] : 0;
            }
#pragma unroll
            for (int idx = tid_all; idx < 64 * 32; idx += 128) {
                const int rn = idx >> 5;
                const int rk = idx & 31;
                const int gn = block_n + rn;
                const int gk = k0 + rk;
                smW[rn][rk] = (gn < N && gk < k_end) ? W[(unsigned long long)gn * K + gk] : 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int k_lo = kk + tid * 2;
            const int k_hi = k_lo + 8;
            const unsigned int a0 = (unsigned int)smX[m0 + group][k_lo] | ((unsigned int)smX[m0 + group][k_lo + 1] << 16);
            const unsigned int a1 = (unsigned int)smX[m0 + group + 8][k_lo] | ((unsigned int)smX[m0 + group + 8][k_lo + 1] << 16);
            const unsigned int a2 = (unsigned int)smX[m0 + group][k_hi] | ((unsigned int)smX[m0 + group][k_hi + 1] << 16);
            const unsigned int a3 = (unsigned int)smX[m0 + group + 8][k_hi] | ((unsigned int)smX[m0 + group + 8][k_hi + 1] << 16);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nr = n0 + ni * 8 + group;
                const unsigned int b0 = (unsigned int)smW[nr][k_lo] | ((unsigned int)smW[nr][k_lo + 1] << 16);
                const unsigned int b1 = (unsigned int)smW[nr][k_hi] | ((unsigned int)smW[nr][k_hi + 1] << 16);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    float* p_sp = PART + (unsigned long long)sp * M * N;
    const int r0 = block_m + m0 + group;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = block_n + n0 + ni * 8 + tid * 2;
        if (r0 < M) {
            if (c0 < N) p_sp[(unsigned long long)r0 * N + c0] = acc[ni][0];
            if (c0 + 1 < N) p_sp[(unsigned long long)r0 * N + c0 + 1] = acc[ni][1];
        }
        if (r1 < M) {
            if (c0 < N) p_sp[(unsigned long long)r1 * N + c0] = acc[ni][2];
            if (c0 + 1 < N) p_sp[(unsigned long long)r1 * N + c0 + 1] = acc[ni][3];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_splitk_reduce(
    const float* __restrict__ PART,
    unsigned short* __restrict__ Y,
    int M, int N, int split_k, int dst_stride, int col_off) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (c >= N || r >= M) return;
    float acc = 0.0f;
    const unsigned long long stride = (unsigned long long)M * N;
    const unsigned long long off = (unsigned long long)r * N + c;
    for (int sp = 0; sp < split_k; ++sp) {
        acc = __fadd_rn(acc, PART[sp * stride + off]);
    }
    Y[(unsigned long long)r * dst_stride + col_off + c] = tf_wo_round(acc);
}

// 2D strided BF16 slice pack: dst[r, col_off + c] = src[r, c]. Replaces rows x cuMemcpyDtoDAsync.
extern "C" __global__ void __launch_bounds__(256) qwen4_pack_slice(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int rows, int src_w, int dst_w, int col_off) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (c >= src_w || r >= rows) return;
    dst[(unsigned long long)r * dst_w + col_off + c] = src[(unsigned long long)r * src_w + c];
}

// Prefill GDN recurrence: exact qwen4_gdn_chain arithmetic, writing state_out ONLY at the final row (r == rows - 1).
// Eliminates (rows - 1) x 60 MiB wasted HBM writes and enables 128-row prefill chunks with 0 extra per-slot VRAM.
__device__ __forceinline__ float q4_gdn_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
__device__ __forceinline__ float q4_gdn_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
extern "C" __global__ void __launch_bounds__(1024) qwen4_gdn_prefill(
    const unsigned short* __restrict__ P,
    const unsigned short* __restrict__ cs,
    const void* __restrict__ cw,
    const float* __restrict__ state_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    float eps, int rows,
    unsigned short* __restrict__ out,
    float* __restrict__ xs,
    float* __restrict__ state_out,
    int NK, int NV, int gate, int weight_flags) {
    constexpr int DK = 128, DV = 128, TAPS = 4;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = (int)blockIdx.x;
    const int hk = hv / (NV / NK);
    const int t = (int)threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    __shared__ float qs[DK], ks[DK], vs[DV], ys[DV];
    __shared__ float gates[2], rinv;

    int c = -1;
    if (t < DK) c = hk * DK + t;
    else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
    else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);

    float s[4][4];
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];

    const unsigned short* pz = P + C + hv * DV + (t < DV ? t : 0);
    const unsigned short* pb = P + C + NV * DV + hv;
    const unsigned short* pa = pb + NV;

    for (int r = 0; r < rows; ++r) {
        if (c >= 0) {
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = r + tap;
                const float x = at < TAPS - 1 ? tf_wo_bf(cs[at * C + c])
                                              : tf_wo_bf(P[(size_t)(at - (TAPS - 1)) * PW + c]);
                const float wv = (weight_flags & 1)
                    ? static_cast<const float*>(cw)[c * TAPS + tap]
                    : tf_wo_bf(static_cast<const unsigned short*>(cw)[c * TAPS + tap]);
                acc = acc + wv * x;
            }
            const float conv = (weight_flags & 8) ? tf_wo_bf(tf_wo_round(acc)) : acc;
            const float e = expf(-fabsf(conv));
            const float act = tf_wo_bf(tf_wo_round((conv < 0.0f ? conv * e : conv) / (1.0f + e)));
            if (t < DK) qs[t] = act;
            else if (t < 2 * DK) ks[t - DK] = act;
            else vs[t - 2 * DK] = act;
        }
        __syncthreads();
        if (warp < 2) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = q4_gdn_warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
        } else if (warp == 2 && lane == 0) {
            const float b = tf_wo_bf(pb[(size_t)r * PW]);
            const float a = tf_wo_bf(pa[(size_t)r * PW]);
            gates[0] = expf(-expf(a_log[hv]) * q4_gdn_softplus(a + dt_bias[hv]));
            const float eb = expf(-fabsf(b));
            gates[1] = tf_wo_bf(tf_wo_round((b < 0.0f ? eb : 1.0f) / (1.0f + eb)));
        }
        __syncthreads();
        const float g = gates[0], beta = gates[1];
        float kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kk[i] = ks[lane * 4 + i];
            qq[i] = qs[lane * 4 + i];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = q4_gdn_warp_sum(kv);
            const float delta = (vs[warp * 4 + j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o = q4_gdn_warp_sum(o);
            if (lane == 0) ys[warp * 4 + j] = tf_wo_bf(tf_wo_round(o));
        }
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = ys[lane * 4 + i];
                ss = ss + y * y;
            }
            ss = q4_gdn_warp_sum(ss);
            if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();
        if (t < DV) {
            const float nw = (weight_flags & 2)
                ? static_cast<const float*>(norm_w)[t]
                : tf_wo_bf(static_cast<const unsigned short*>(norm_w)[t]);
            const float weighted = tf_wo_bf(tf_wo_round(ys[t] * rinv)) * nw;
            const float yn = (weight_flags & 4) ? weighted : tf_wo_bf(tf_wo_round(weighted));
            const float z = tf_wo_bf(pz[(size_t)r * PW]);
            const float ez = expf(-fabsf(z));
            const float gv = gate ? ((z < 0.0f ? ez : 1.0f) / (1.0f + ez)) : ((z < 0.0f ? z * ez : z) / (1.0f + ez));
            const float o = tf_wo_bf(tf_wo_round(yn * gv));
            out[(size_t)r * NV * DV + hv * DV + t] = tf_wo_round(o);
            const float gs = q4_gdn_warp_sum(o);
            if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
        }
        __syncthreads();
    }
    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
    }
}

// ============================================================================
// Exact All-SM Row/Head-Parallel GDN Prefill (0-ULP bit-exact to qwen4_gdn_prefill):
//   1. qwen4_gdn_prefill_prep: conv + SiLU + L2-norm(q,k) + gates(g,beta) across (rows, 2*NK+NV)
//   2. qwen4_gdn_prefill_recur: 16 blocks/head x 32 heads = 512 blocks across all 188 SMs,
//      8 warps/block (1 warp/value row, 4 floats/lane), 16-token shared-memory staging,
//      zero __syncthreads() in the inner token loop!
//   3. qwen4_gdn_prefill_epilogue: exact RMSNorm + gate(z) + xs across (rows, NV)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_prefill_prep(
    const unsigned short* __restrict__ P,
    const unsigned short* __restrict__ cs,
    const void* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int rows, int NK, int NV, int weight_flags,
    float* __restrict__ qk_out,
    unsigned short* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out) {
    constexpr int DK = 128, DV = 128, TAPS = 4;
    const int r = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int hd = (int)blockIdx.y * 4 + warp;
    const int total_h = 2 * NK + NV;
    if (r >= rows || hd >= total_h) return;

    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int c_base = hd * DK + lane * 4;

    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c_base + i;
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < TAPS; ++tap) {
            const int at = r + tap;
            const float x = at < TAPS - 1 ? tf_wo_bf(cs[(size_t)at * C + c])
                                          : tf_wo_bf(P[(size_t)(at - (TAPS - 1)) * PW + c]);
            const float wv = (weight_flags & 1)
                ? static_cast<const float*>(cw)[(size_t)c * TAPS + tap]
                : tf_wo_bf(static_cast<const unsigned short*>(cw)[(size_t)c * TAPS + tap]);
            acc = acc + wv * x;
        }
        const float conv = (weight_flags & 8) ? tf_wo_bf(tf_wo_round(acc)) : acc;
        const float e = expf(-fabsf(conv));
        v4[i] = tf_wo_bf(tf_wo_round((conv < 0.0f ? conv * e : conv) / (1.0f + e)));
    }

    if (hd < 2 * NK) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + v4[i] * v4[i];
        ss = q4_gdn_warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (hd < NK) inv = inv * (1.0f / sqrtf((float)DK));
        float* dst = qk_out + ((size_t)r * (2 * NK) + hd) * DK + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v4[i] * inv;
    } else {
        const int hv = hd - 2 * NK;
        unsigned short* dst = v_out + ((size_t)r * NV + hv) * DV + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = tf_wo_round(v4[i]);
        if (lane == 0) {
            const float b = tf_wo_bf(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = tf_wo_bf(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            g_out[(size_t)r * NV + hv] = expf(-expf(a_log[hv]) * q4_gdn_softplus(a + dt_bias[hv]));
            const float eb = expf(-fabsf(b));
            beta_out[(size_t)r * NV + hv] = tf_wo_bf(tf_wo_round((b < 0.0f ? eb : 1.0f) / (1.0f + eb)));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_gdn_prefill_recur(
    const float* __restrict__ qk_buf,
    const unsigned short* __restrict__ v_buf,
    const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf,
    const float* __restrict__ state_in,
    unsigned short* __restrict__ y_buf,
    float* __restrict__ state_out,
    int rows, int NK, int NV) {
    constexpr int DK = 128, DV = 128, STEPS = 16, RPB = 8;
    const int hv = (int)blockIdx.x;
    const int v_blk = (int)blockIdx.y;
    const int hk = hv / (NV / NK);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_blk * RPB + warp;

    __shared__ float4 qs[STEPS][32];
    __shared__ float4 ks[STEPS][32];
    __shared__ unsigned short vs[STEPS][RPB];
    __shared__ unsigned short ys_sm[STEPS][RPB];
    __shared__ float gs[STEPS];
    __shared__ float bs[STEPS];

    const size_t s_off = ((size_t)hv * DV + v_row) * DK + lane * 4;
    const float4 s_init = *reinterpret_cast<const float4*>(state_in + s_off);
    float s0 = s_init.x, s1 = s_init.y, s2 = s_init.z, s3 = s_init.w;

    const float4* qk4 = reinterpret_cast<const float4*>(qk_buf);
    const size_t qk_row_stride4 = (size_t)(2 * NK) * 32;
    const size_t q_h_off4 = (size_t)hk * 32;
    const size_t k_h_off4 = (size_t)(NK + hk) * 32;

    for (int t0 = 0; t0 < rows; t0 += STEPS) {
        const int n = (t0 + STEPS <= rows) ? STEPS : (rows - t0);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int st = idx >> 5;
            const int ln = idx & 31;
            if (st < n) {
                const size_t r_base = (size_t)(t0 + st) * qk_row_stride4;
                qs[st][ln] = __ldg(qk4 + r_base + q_h_off4 + ln);
                ks[st][ln] = __ldg(qk4 + r_base + k_h_off4 + ln);
            }
        }
        if (tid < n * RPB) {
            const int st = tid / RPB;
            const int vr = tid % RPB;
            vs[st][vr] = __ldg(v_buf + ((size_t)(t0 + st) * NV + hv) * DV + v_blk * RPB + vr);
        }
        if (tid < n) {
            gs[tid] = __ldg(g_buf + (size_t)(t0 + tid) * NV + hv);
            bs[tid] = __ldg(beta_buf + (size_t)(t0 + tid) * NV + hv);
        }
        __syncthreads();

        for (int tt = 0; tt < n; ++tt) {
            const float g = gs[tt];
            const float beta = bs[tt];
            const float v_val = tf_wo_bf(vs[tt][warp]);
            const float4 kk = ks[tt][lane];
            const float4 qq = qs[tt][lane];

            float kv = 0.0f;
            s0 = s0 * g; kv = kv + s0 * kk.x;
            s1 = s1 * g; kv = kv + s1 * kk.y;
            s2 = s2 * g; kv = kv + s2 * kk.z;
            s3 = s3 * g; kv = kv + s3 * kk.w;
            kv = q4_gdn_warp_sum(kv);
            const float delta = (v_val - kv) * beta;
            s0 = s0 + kk.x * delta;
            s1 = s1 + kk.y * delta;
            s2 = s2 + kk.z * delta;
            s3 = s3 + kk.w * delta;

            float o = 0.0f;
            o = o + s0 * qq.x;
            o = o + s1 * qq.y;
            o = o + s2 * qq.z;
            o = o + s3 * qq.w;
            o = q4_gdn_warp_sum(o);
            if (lane == 0) ys_sm[tt][warp] = tf_wo_round(o);
        }
        __syncthreads();
        if (tid < n * RPB) {
            const int st = tid / RPB;
            const int vr = tid % RPB;
            y_buf[((size_t)(t0 + st) * NV + hv) * DV + v_blk * RPB + vr] = ys_sm[st][vr];
        }
        __syncthreads();
    }
    if (state_out != nullptr) {
        *reinterpret_cast<float4*>(state_out + s_off) = make_float4(s0, s1, s2, s3);
    }
}

// All-188-SM Row/Head-Parallel Exact GDN Decode/Verify Recurrence (512 blocks, float4 coalesced state R/W,
// writes per-row state_out[r * state_stride_f32] for exact speculative rollback, 0-ULP to qwen4_gdn_chain).
extern "C" __global__ void __launch_bounds__(256) qwen4_gdn_decode_recur(
    const float* __restrict__ qk_buf,
    const unsigned short* __restrict__ v_buf,
    const float* __restrict__ g_buf,
    const float* __restrict__ beta_buf,
    const float* __restrict__ state_in,
    unsigned short* __restrict__ y_buf,
    float* __restrict__ state_out,
    int rows, int NK, int NV,
    unsigned long long state_stride_f32) {
    constexpr int DK = 128, DV = 128, STEPS = 16, RPB = 8;
    const int hv = (int)blockIdx.x;
    const int v_blk = (int)blockIdx.y;
    const int hk = hv / (NV / NK);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_blk * RPB + warp;

    __shared__ float4 qs[STEPS][32];
    __shared__ float4 ks[STEPS][32];
    __shared__ unsigned short vs[STEPS][RPB];
    __shared__ unsigned short ys_sm[STEPS][RPB];
    __shared__ float gs[STEPS];
    __shared__ float bs[STEPS];

    const size_t s_off = ((size_t)hv * DV + v_row) * DK + lane * 4;
    const float4 s_init = *reinterpret_cast<const float4*>(state_in + s_off);
    float s0 = s_init.x, s1 = s_init.y, s2 = s_init.z, s3 = s_init.w;

    const float4* qk4 = reinterpret_cast<const float4*>(qk_buf);
    const size_t qk_row_stride4 = (size_t)(2 * NK) * 32;
    const size_t q_h_off4 = (size_t)hk * 32;
    const size_t k_h_off4 = (size_t)(NK + hk) * 32;

    for (int t0 = 0; t0 < rows; t0 += STEPS) {
        const int n = (t0 + STEPS <= rows) ? STEPS : (rows - t0);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int st = idx >> 5;
            const int ln = idx & 31;
            if (st < n) {
                const size_t r_base = (size_t)(t0 + st) * qk_row_stride4;
                qs[st][ln] = __ldg(qk4 + r_base + q_h_off4 + ln);
                ks[st][ln] = __ldg(qk4 + r_base + k_h_off4 + ln);
            }
        }
        if (tid < n * RPB) {
            const int st = tid / RPB;
            const int vr = tid % RPB;
            vs[st][vr] = __ldg(v_buf + ((size_t)(t0 + st) * NV + hv) * DV + v_blk * RPB + vr);
        }
        if (tid < n) {
            gs[tid] = __ldg(g_buf + (size_t)(t0 + tid) * NV + hv);
            bs[tid] = __ldg(beta_buf + (size_t)(t0 + tid) * NV + hv);
        }
        __syncthreads();

        for (int tt = 0; tt < n; ++tt) {
            const float g = gs[tt];
            const float beta = bs[tt];
            const float v_val = tf_wo_bf(vs[tt][warp]);
            const float4 kk = ks[tt][lane];
            const float4 qq = qs[tt][lane];

            float kv = 0.0f;
            s0 = s0 * g; kv = kv + s0 * kk.x;
            s1 = s1 * g; kv = kv + s1 * kk.y;
            s2 = s2 * g; kv = kv + s2 * kk.z;
            s3 = s3 * g; kv = kv + s3 * kk.w;
            kv = q4_gdn_warp_sum(kv);
            const float delta = (v_val - kv) * beta;
            s0 = s0 + kk.x * delta;
            s1 = s1 + kk.y * delta;
            s2 = s2 + kk.z * delta;
            s3 = s3 + kk.w * delta;

            float o = 0.0f;
            o = o + s0 * qq.x;
            o = o + s1 * qq.y;
            o = o + s2 * qq.z;
            o = o + s3 * qq.w;
            o = q4_gdn_warp_sum(o);
            if (lane == 0) ys_sm[tt][warp] = tf_wo_round(o);
            if (state_out != nullptr) {
                *reinterpret_cast<float4*>(state_out + (size_t)(t0 + tt) * state_stride_f32 + s_off) = make_float4(s0, s1, s2, s3);
            }
        }
        __syncthreads();
        if (tid < n * RPB) {
            const int st = tid / RPB;
            const int vr = tid % RPB;
            y_buf[((size_t)(t0 + st) * NV + hv) * DV + v_blk * RPB + vr] = ys_sm[st][vr];
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_prefill_epilogue(
    const unsigned short* __restrict__ P,
    const unsigned short* __restrict__ y_buf,
    const void* __restrict__ norm_w,
    float eps, int rows,
    unsigned short* __restrict__ out,
    float* __restrict__ xs,
    int NK, int NV, int gate, int weight_flags) {
    constexpr int DK = 128, DV = 128;
    const int r = (int)blockIdx.x;
    const int hv = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    if (r >= rows || hv >= NV || t >= DV) return;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;

    __shared__ float ys[DV];
    __shared__ float rinv;

    ys[t] = tf_wo_bf(y_buf[((size_t)r * NV + hv) * DV + t]);
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = q4_gdn_warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();

    const float nw = (weight_flags & 2)
        ? static_cast<const float*>(norm_w)[t]
        : tf_wo_bf(static_cast<const unsigned short*>(norm_w)[t]);
    const float weighted = tf_wo_bf(tf_wo_round(ys[t] * rinv)) * nw;
    const float yn = (weight_flags & 4) ? weighted : tf_wo_bf(tf_wo_round(weighted));
    const float z = tf_wo_bf(P[(size_t)r * PW + C + hv * DV + t]);
    const float ez = expf(-fabsf(z));
    const float gv = gate ? ((z < 0.0f ? ez : 1.0f) / (1.0f + ez)) : ((z < 0.0f ? z * ez : z) / (1.0f + ez));
    const float o = tf_wo_bf(tf_wo_round(yn * gv));
    out[(size_t)r * NV * DV + hv * DV + t] = tf_wo_round(o);
    const float gs = q4_gdn_warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
}

// ============================================================================
// Chunked Parallel WY Tensor-Core GDN Prefill (C = 64, DK = DV = 128):
//   1. qwen4_gdn_chunk_prep: head-major padded [NK/NV, NC*64, 128] BF16 + g_log + beta
//   2. qwen4_gdn_wy_intra: Tensor-Core M=Q@K^T & A=K@K^T + 64x64 unit-tril T=(I+A)^-1
//      + scaled Kt, Vt, Kh, g_cum (grid=(NC, NV), block=128)
//   3. Batched cuBLASLt: W = T @ Kt, U = T @ Vt (batch = NV * NC)
//   4. qwen4_gdn_chunk_state: persistent BV=16 rows/block (NV x 8 = 256 blocks on 188 SMs),
//      4 mma.sync.m16n8k16 ops per 64-token chunk, FP32 state S across all NC chunks!
//   5. Reuses qwen4_gdn_prefill_epilogue for exact RMSNorm + output gate + xs!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_chunk_prep(
    const unsigned short* __restrict__ P,
    const unsigned short* __restrict__ cs,
    const void* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    int rows, int rows_pad, int NK, int NV, int weight_flags,
    unsigned short* __restrict__ q_h,
    unsigned short* __restrict__ k_h,
    unsigned short* __restrict__ v_h,
    float* __restrict__ g_log_h,
    float* __restrict__ beta_h) {
    constexpr int DK = 128, DV = 128, TAPS = 4;
    const int r = (int)blockIdx.x;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int hd = (int)blockIdx.y * 4 + warp;
    const int total_h = 2 * NK + NV;
    if (r >= rows_pad || hd >= total_h) return;

    if (r >= rows) {
        const uint2 z2 = make_uint2(0u, 0u);
        if (hd < NK) {
            *reinterpret_cast<uint2*>(q_h + ((size_t)hd * rows_pad + r) * DK + lane * 4) = z2;
        } else if (hd < 2 * NK) {
            const int hk = hd - NK;
            *reinterpret_cast<uint2*>(k_h + ((size_t)hk * rows_pad + r) * DK + lane * 4) = z2;
        } else {
            const int hv = hd - 2 * NK;
            *reinterpret_cast<uint2*>(v_h + ((size_t)hv * rows_pad + r) * DV + lane * 4) = z2;
            if (lane == 0) {
                g_log_h[(size_t)hv * rows_pad + r] = 0.0f;
                beta_h[(size_t)hv * rows_pad + r] = 0.0f;
            }
        }
        return;
    }

    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int c_base = hd * DK + lane * 4;

    unsigned short x_tap[TAPS][4];
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const unsigned short* src = (at < TAPS - 1)
            ? (cs + (size_t)at * C + c_base)
            : (P + (size_t)(at - (TAPS - 1)) * PW + c_base);
        if ((reinterpret_cast<unsigned long long>(src) & 7ull) == 0ull) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
            x_tap[tap][0] = (unsigned short)(v.x & 0xffffu);
            x_tap[tap][1] = (unsigned short)(v.x >> 16);
            x_tap[tap][2] = (unsigned short)(v.y & 0xffffu);
            x_tap[tap][3] = (unsigned short)(v.y >> 16);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) x_tap[tap][i] = __ldg(src + i);
        }
    }

    float v4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c_base + i;
        float acc = 0.0f;
        if (weight_flags & 1) {
            const float4 wv4 = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(cw) + (size_t)c * TAPS));
            acc = acc + wv4.x * tf_wo_bf(x_tap[0][i]);
            acc = acc + wv4.y * tf_wo_bf(x_tap[1][i]);
            acc = acc + wv4.z * tf_wo_bf(x_tap[2][i]);
            acc = acc + wv4.w * tf_wo_bf(x_tap[3][i]);
        } else {
            const uint2 wv2 = __ldg(reinterpret_cast<const uint2*>(static_cast<const unsigned short*>(cw) + (size_t)c * TAPS));
            acc = acc + tf_wo_bf((unsigned short)(wv2.x & 0xffffu)) * tf_wo_bf(x_tap[0][i]);
            acc = acc + tf_wo_bf((unsigned short)(wv2.x >> 16))      * tf_wo_bf(x_tap[1][i]);
            acc = acc + tf_wo_bf((unsigned short)(wv2.y & 0xffffu)) * tf_wo_bf(x_tap[2][i]);
            acc = acc + tf_wo_bf((unsigned short)(wv2.y >> 16))      * tf_wo_bf(x_tap[3][i]);
        }
        const float conv = (weight_flags & 8) ? tf_wo_bf(tf_wo_round(acc)) : acc;
        const float e = expf(-fabsf(conv));
        v4[i] = tf_wo_bf(tf_wo_round((conv < 0.0f ? conv * e : conv) / (1.0f + e)));
    }

    if (hd < 2 * NK) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = ss + v4[i] * v4[i];
        ss = q4_gdn_warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (hd < NK) inv = inv * (1.0f / sqrtf((float)DK));
        unsigned short* dst = (hd < NK)
            ? (q_h + ((size_t)hd * rows_pad + r) * DK + lane * 4)
            : (k_h + ((size_t)(hd - NK) * rows_pad + r) * DK + lane * 4);
        const uint2 out2 = make_uint2(
            (unsigned int)tf_wo_round(v4[0] * inv) | ((unsigned int)tf_wo_round(v4[1] * inv) << 16),
            (unsigned int)tf_wo_round(v4[2] * inv) | ((unsigned int)tf_wo_round(v4[3] * inv) << 16));
        *reinterpret_cast<uint2*>(dst) = out2;
    } else {
        const int hv = hd - 2 * NK;
        unsigned short* dst = v_h + ((size_t)hv * rows_pad + r) * DV + lane * 4;
        const uint2 out2 = make_uint2(
            (unsigned int)tf_wo_round(v4[0]) | ((unsigned int)tf_wo_round(v4[1]) << 16),
            (unsigned int)tf_wo_round(v4[2]) | ((unsigned int)tf_wo_round(v4[3]) << 16));
        *reinterpret_cast<uint2*>(dst) = out2;
        if (lane == 0) {
            const float b = tf_wo_bf(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = tf_wo_bf(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            g_log_h[(size_t)hv * rows_pad + r] = -expf(a_log[hv]) * q4_gdn_softplus(a + dt_bias[hv]);
            const float eb = expf(-fabsf(b));
            beta_h[(size_t)hv * rows_pad + r] = tf_wo_bf(tf_wo_round((b < 0.0f ? eb : 1.0f) / (1.0f + eb)));
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_wy_intra(
    const unsigned short* __restrict__ q_h,
    const unsigned short* __restrict__ k_h,
    const unsigned short* __restrict__ v_h,
    const float* __restrict__ g_log_h,
    const float* __restrict__ beta_h,
    int rows, int rows_pad, int NC, int NK, int NV,
    unsigned short* __restrict__ M_buf,
    unsigned short* __restrict__ T_buf,
    unsigned short* __restrict__ Kt_buf,
    unsigned short* __restrict__ Vt_buf,
    unsigned short* __restrict__ Kh_buf,
    float* __restrict__ g_cum_buf) {
    constexpr int CH = 64, DK = 128;
    const int c = (int)blockIdx.x;
    const int hv = (int)blockIdx.y;
    const int hk = hv / (NV / NK);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t2 = lane & 3;
    const int t0 = c * CH;
    const int len = (t0 + CH <= rows) ? CH : ((t0 < rows) ? (rows - t0) : 0);
    if (len <= 0) return;

    __shared__ float g_cum[CH];
    __shared__ float beta_s[CH];
    __shared__ __align__(16) unsigned short smK[CH][DK + 8];
    __shared__ union {
        __align__(16) unsigned short smQ[CH][DK + 8];
        float T_sm[CH][CH + 1];
    } u;
    __shared__ float P_sm[32][33];

    if (tid < CH) {
        const size_t idx = (size_t)hv * rows_pad + t0 + tid;
        g_cum[tid] = (tid < len) ? g_log_h[idx] : 0.0f;
        beta_s[tid] = (tid < len) ? beta_h[idx] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < CH; ++i) {
            if (i < len) acc = acc + g_cum[i];
            g_cum[i] = acc;
        }
    }
    // Load Q_c[64, 128] and K_c[64, 128] via coalesced uint4 loads (8 BF16 each)
    const unsigned short* q_src = q_h + ((size_t)hk * rows_pad + t0) * DK;
    const unsigned short* k_src = k_h + ((size_t)hk * rows_pad + t0) * DK;
    for (int idx = tid; idx < CH * (DK / 8); idx += 128) {
        const int r = idx >> 4;
        const int col8 = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&u.smQ[r][col8]) = __ldg(reinterpret_cast<const uint4*>(q_src + (size_t)r * DK + col8));
        *reinterpret_cast<uint4*>(&smK[r][col8]) = __ldg(reinterpret_cast<const uint4*>(k_src + (size_t)r * DK + col8));
    }
    __syncthreads();

    const size_t chunk_id = (size_t)hv * NC + c;
    const int m0 = warp * 16;
    const int r0 = m0 + group;
    const int r1 = r0 + 8;

    // 1. M = causal_decay(Q_c @ K_c^T) [64, 64] -> M_buf (BF16)
    unsigned short* m_dst = M_buf + chunk_id * (CH * CH);
    {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < DK; kk += 16) {
            const int k_lo = kk + t2 * 2;
            const int k_hi = k_lo + 8;
            const unsigned int a0 = (unsigned int)u.smQ[r0][k_lo] | ((unsigned int)u.smQ[r0][k_lo + 1] << 16);
            const unsigned int a1 = (unsigned int)u.smQ[r1][k_lo] | ((unsigned int)u.smQ[r1][k_lo + 1] << 16);
            const unsigned int a2 = (unsigned int)u.smQ[r0][k_hi] | ((unsigned int)u.smQ[r0][k_hi + 1] << 16);
            const unsigned int a3 = (unsigned int)u.smQ[r1][k_hi] | ((unsigned int)u.smQ[r1][k_hi + 1] << 16);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nr = ni * 8 + group;
                const unsigned int b0 = (unsigned int)smK[nr][k_lo] | ((unsigned int)smK[nr][k_lo + 1] << 16);
                const unsigned int b1 = (unsigned int)smK[nr][k_hi] | ((unsigned int)smK[nr][k_hi + 1] << 16);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float gr0 = g_cum[r0], gr1 = g_cum[r1];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t2 * 2;
            const int c1 = c0 + 1;
            m_dst[r0 * CH + c0] = (c0 <= r0 && r0 < len) ? tf_wo_round(acc[ni][0] * expf(gr0 - g_cum[c0])) : 0;
            m_dst[r0 * CH + c1] = (c1 <= r0 && r0 < len) ? tf_wo_round(acc[ni][1] * expf(gr0 - g_cum[c1])) : 0;
            m_dst[r1 * CH + c0] = (c0 <= r1 && r1 < len) ? tf_wo_round(acc[ni][2] * expf(gr1 - g_cum[c0])) : 0;
            m_dst[r1 * CH + c1] = (c1 <= r1 && r1 < len) ? tf_wo_round(acc[ni][3] * expf(gr1 - g_cum[c1])) : 0;
        }
    }
    __syncthreads();

    // 2. A = strict_lower(beta * decay * (K_c @ K_c^T)) [64, 64] -> u.T_sm
    {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < DK; kk += 16) {
            const int k_lo = kk + t2 * 2;
            const int k_hi = k_lo + 8;
            const unsigned int a0 = (unsigned int)smK[r0][k_lo] | ((unsigned int)smK[r0][k_lo + 1] << 16);
            const unsigned int a1 = (unsigned int)smK[r1][k_lo] | ((unsigned int)smK[r1][k_lo + 1] << 16);
            const unsigned int a2 = (unsigned int)smK[r0][k_hi] | ((unsigned int)smK[r0][k_hi + 1] << 16);
            const unsigned int a3 = (unsigned int)smK[r1][k_hi] | ((unsigned int)smK[r1][k_hi + 1] << 16);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int nr = ni * 8 + group;
                const unsigned int b0 = (unsigned int)smK[nr][k_lo] | ((unsigned int)smK[nr][k_lo + 1] << 16);
                const unsigned int b1 = (unsigned int)smK[nr][k_hi] | ((unsigned int)smK[nr][k_hi + 1] << 16);
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float gr0 = g_cum[r0], gr1 = g_cum[r1];
        const float br0 = beta_s[r0], br1 = beta_s[r1];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = ni * 8 + t2 * 2;
            const int c1 = c0 + 1;
            u.T_sm[r0][c0] = (c0 < r0 && r0 < len) ? (br0 * expf(gr0 - g_cum[c0]) * acc[ni][0]) : ((c0 == r0) ? 1.0f : 0.0f);
            u.T_sm[r0][c1] = (c1 < r0 && r0 < len) ? (br0 * expf(gr0 - g_cum[c1]) * acc[ni][1]) : ((c1 == r0) ? 1.0f : 0.0f);
            u.T_sm[r1][c0] = (c0 < r1 && r1 < len) ? (br1 * expf(gr1 - g_cum[c0]) * acc[ni][2]) : ((c0 == r1) ? 1.0f : 0.0f);
            u.T_sm[r1][c1] = (c1 < r1 && r1 < len) ? (br1 * expf(gr1 - g_cum[c1]) * acc[ni][3]) : ((c1 == r1) ? 1.0f : 0.0f);
        }
    }
    __syncthreads();

    // 3. Unit lower-triangular inversion in-place: T = (I + A)^-1 via 4-warp 16x16 + FP32 Schur complement (4 barriers).
    // Step 3a: 4 warps invert the four 16x16 diagonal blocks in parallel (zero block barriers).
    {
        const int b = warp * 16;
        for (int r = 1; r < 16; ++r) {
            float val = 0.0f;
            if (lane < r) {
                val = -u.T_sm[b + r][b + lane];
                for (int j = lane + 1; j < r; ++j) {
                    val = __fmaf_rn(-u.T_sm[b + r][b + j], u.T_sm[b + j][b + lane], val);
                }
            }
            __syncwarp();
            if (lane < r) u.T_sm[b + r][b + lane] = val;
            __syncwarp();
        }
    }
    __syncthreads();
    // Step 3b: Invert both 32x32 diagonal blocks: T10 = -T11 @ A10 @ T00 and T32 = -T33 @ A32 @ T22 in parallel.
    {
        const int half = tid >> 6;       // 0 or 1
        const int ltid = tid & 63;       // 0..63
        const int r_off = half * 32 + 16;
        const int c_off = half * 32;
        for (int idx = ltid; idx < 256; idx += 64) {
            const int r = idx >> 4;
            const int col = idx & 15;
            float s = 0.0f;
            for (int k = col; k < 16; ++k) {
                s = __fmaf_rn(u.T_sm[r_off + r][c_off + k], u.T_sm[c_off + k][c_off + col], s);
            }
            P_sm[half * 16 + r][col] = s;
        }
        __syncthreads();
        for (int idx = ltid; idx < 256; idx += 64) {
            const int r = idx >> 4;
            const int col = idx & 15;
            float s = 0.0f;
            for (int k = 0; k <= r; ++k) {
                s = __fmaf_rn(u.T_sm[r_off + r][r_off + k], P_sm[half * 16 + k][col], s);
            }
            u.T_sm[r_off + r][c_off + col] = -s;
        }
    }
    __syncthreads();
    // Step 3c: Invert full 64x64: T_bot[32,32] = -T_hi[32,32] @ (A_bot[32,32] @ T_lo[32,32]).
    {
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 5;
            const int col = idx & 31;
            float s = 0.0f;
            for (int k = col; k < 32; ++k) {
                s = __fmaf_rn(u.T_sm[32 + r][k], u.T_sm[k][col], s);
            }
            P_sm[r][col] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 5;
            const int col = idx & 31;
            float s = 0.0f;
            for (int k = 0; k <= r; ++k) {
                s = __fmaf_rn(u.T_sm[32 + r][32 + k], P_sm[k][col], s);
            }
            u.T_sm[32 + r][col] = -s;
        }
    }
    __syncthreads();

    // 4. Store T_buf (BF16), g_cum_buf, and scaled Kt_buf, Vt_buf, Kh_buf
    unsigned short* t_dst = T_buf + chunk_id * (CH * CH);
    for (int idx = tid; idx < CH * CH; idx += 128) {
        const int r = idx >> 6;
        const int col = idx & 63;
        t_dst[idx] = tf_wo_round(u.T_sm[r][col]);
    }
    if (tid < CH) {
        g_cum_buf[chunk_id * CH + tid] = g_cum[tid];
    }
    const float g_last = g_cum[len - 1];
    unsigned short* kt_dst = Kt_buf + chunk_id * (CH * DK);
    unsigned short* vt_dst = Vt_buf + chunk_id * (CH * DK);
    unsigned short* kh_dst = Kh_buf + chunk_id * (CH * DK);
    const unsigned short* v_src = v_h + ((size_t)hv * rows_pad + t0) * DK;
    for (int r = 0; r < CH; ++r) {
        const float bt = beta_s[r];
        const float kt_sc = (r < len) ? (bt * expf(g_cum[r])) : 0.0f;
        const float kh_sc = (r < len) ? expf(g_last - g_cum[r]) : 0.0f;
        const float kv = tf_wo_bf(smK[r][tid]);
        const float vv = (r < len) ? tf_wo_bf(v_src[(size_t)r * DK + tid]) : 0.0f;
        kt_dst[r * DK + tid] = tf_wo_round(kv * kt_sc);
        kh_dst[r * DK + tid] = tf_wo_round(kv * kh_sc);
        vt_dst[r * DK + tid] = (r < len) ? tf_wo_round(vv * bt) : 0;
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_chunk_state(
    const unsigned short* __restrict__ q_h,
    const unsigned short* __restrict__ W_buf,
    const unsigned short* __restrict__ U_buf,
    const unsigned short* __restrict__ M_buf,
    const unsigned short* __restrict__ Kh_buf,
    const float* __restrict__ g_cum_buf,
    const float* __restrict__ state_in,
    unsigned short* __restrict__ y_buf,
    float* __restrict__ state_out,
    int rows, int rows_pad, int NC, int NK, int NV) {
    constexpr int CH = 64, DK = 128, DV = 128, BV = 16;
    const int hv = (int)blockIdx.x;
    const int v_blk = (int)blockIdx.y;
    const int v0 = v_blk * BV;
    const int hk = hv / (NV / NK);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t2 = lane & 3;

    __shared__ float S_f32[BV][DK];
    __shared__ __align__(16) unsigned short S_bf[BV][DK + 8];
    __shared__ __align__(16) unsigned short smMat[CH][DK + 8];
    __shared__ __align__(16) unsigned short smU[CH][BV + 8];
    __shared__ __align__(16) unsigned short smM[CH][CH + 8];
    __shared__ float g_c[CH];

    // Load initial FP32 state S[16, 128] into shared memory
    const float* s_in_base = state_in + ((size_t)hv * DV + v0) * DK;
    for (int idx = tid; idx < BV * (DK / 4); idx += 128) {
        const int r = idx >> 5;
        const int c4 = (idx & 31) << 2;
        *reinterpret_cast<float4*>(&S_f32[r][c4]) = *reinterpret_cast<const float4*>(s_in_base + (size_t)r * DK + c4);
    }
    __syncthreads();

    const int m0 = warp * 16;
    const int r0 = m0 + group;
    const int r1 = r0 + 8;

    for (int c = 0; c < NC; ++c) {
        const int t0 = c * CH;
        const int len = (t0 + CH <= rows) ? CH : ((t0 < rows) ? (rows - t0) : 0);
        if (len <= 0) break;
        const size_t chunk_id = (size_t)hv * NC + c;

        if (tid < CH) g_c[tid] = g_cum_buf[chunk_id * CH + tid];
        for (int idx = tid; idx < BV * DK; idx += 128) {
            const int r = idx >> 7;
            const int col = idx & 127;
            S_bf[r][col] = tf_wo_round(S_f32[r][col]);
        }
        const unsigned short* w_src = W_buf + chunk_id * (CH * DK);
        for (int idx = tid; idx < CH * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int col8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&smMat[r][col8]) = __ldg(reinterpret_cast<const uint4*>(w_src + (size_t)r * DK + col8));
        }
        __syncthreads();

        // MMA 1: U_corr[64, 16] = U[64, 16] - W[64, 128] @ S_bf[16, 128]^T
        {
            float acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
#pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                const int k_lo = kk + t2 * 2;
                const int k_hi = k_lo + 8;
                const unsigned int a0 = (unsigned int)smMat[r0][k_lo] | ((unsigned int)smMat[r0][k_lo + 1] << 16);
                const unsigned int a1 = (unsigned int)smMat[r1][k_lo] | ((unsigned int)smMat[r1][k_lo + 1] << 16);
                const unsigned int a2 = (unsigned int)smMat[r0][k_hi] | ((unsigned int)smMat[r0][k_hi + 1] << 16);
                const unsigned int a3 = (unsigned int)smMat[r1][k_hi] | ((unsigned int)smMat[r1][k_hi + 1] << 16);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int nr = ni * 8 + group;
                    const unsigned int b0 = (unsigned int)S_bf[nr][k_lo] | ((unsigned int)S_bf[nr][k_lo + 1] << 16);
                    const unsigned int b1 = (unsigned int)S_bf[nr][k_hi] | ((unsigned int)S_bf[nr][k_hi + 1] << 16);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            const unsigned short* u_src = U_buf + chunk_id * (CH * DV);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = ni * 8 + t2 * 2;
                smU[r0][c0]     = (r0 < len) ? tf_wo_round(tf_wo_bf(u_src[r0 * DV + v0 + c0])     - acc[ni][0]) : 0;
                smU[r0][c0 + 1] = (r0 < len) ? tf_wo_round(tf_wo_bf(u_src[r0 * DV + v0 + c0 + 1]) - acc[ni][1]) : 0;
                smU[r1][c0]     = (r1 < len) ? tf_wo_round(tf_wo_bf(u_src[r1 * DV + v0 + c0])     - acc[ni][2]) : 0;
                smU[r1][c0 + 1] = (r1 < len) ? tf_wo_round(tf_wo_bf(u_src[r1 * DV + v0 + c0 + 1]) - acc[ni][3]) : 0;
            }
        }
        __syncthreads();

        // Load Q_c[64, 128] into smMat and M_c[64, 64] into smM
        const unsigned short* q_src = q_h + ((size_t)hk * rows_pad + t0) * DK;
        for (int idx = tid; idx < CH * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int col8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&smMat[r][col8]) = __ldg(reinterpret_cast<const uint4*>(q_src + (size_t)r * DK + col8));
        }
        const unsigned short* m_src = M_buf + chunk_id * (CH * CH);
        for (int idx = tid; idx < CH * (CH / 8); idx += 128) {
            const int r = idx >> 3;
            const int col8 = (idx & 7) << 3;
            *reinterpret_cast<uint4*>(&smM[r][col8]) = __ldg(reinterpret_cast<const uint4*>(m_src + (size_t)r * CH + col8));
        }
        __syncthreads();

        // MMA 2 + 3: Y_c[64, 16] = exp(g_c) * (Q_c @ S_bf^T) + M_c @ smU
        {
            float acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
#pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                const int k_lo = kk + t2 * 2;
                const int k_hi = k_lo + 8;
                const unsigned int a0 = (unsigned int)smMat[r0][k_lo] | ((unsigned int)smMat[r0][k_lo + 1] << 16);
                const unsigned int a1 = (unsigned int)smMat[r1][k_lo] | ((unsigned int)smMat[r1][k_lo + 1] << 16);
                const unsigned int a2 = (unsigned int)smMat[r0][k_hi] | ((unsigned int)smMat[r0][k_hi + 1] << 16);
                const unsigned int a3 = (unsigned int)smMat[r1][k_hi] | ((unsigned int)smMat[r1][k_hi + 1] << 16);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int nr = ni * 8 + group;
                    const unsigned int b0 = (unsigned int)S_bf[nr][k_lo] | ((unsigned int)S_bf[nr][k_lo + 1] << 16);
                    const unsigned int b1 = (unsigned int)S_bf[nr][k_hi] | ((unsigned int)S_bf[nr][k_hi + 1] << 16);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            const float eg0 = expf(g_c[r0]), eg1 = expf(g_c[r1]);
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc[ni][0] *= eg0; acc[ni][1] *= eg0;
                acc[ni][2] *= eg1; acc[ni][3] *= eg1;
            }
#pragma unroll
            for (int kk = 0; kk < CH; kk += 16) {
                const int k_lo = kk + t2 * 2;
                const int k_hi = k_lo + 8;
                const unsigned int a0 = (unsigned int)smM[r0][k_lo] | ((unsigned int)smM[r0][k_lo + 1] << 16);
                const unsigned int a1 = (unsigned int)smM[r1][k_lo] | ((unsigned int)smM[r1][k_lo + 1] << 16);
                const unsigned int a2 = (unsigned int)smM[r0][k_hi] | ((unsigned int)smM[r0][k_hi + 1] << 16);
                const unsigned int a3 = (unsigned int)smM[r1][k_hi] | ((unsigned int)smM[r1][k_hi + 1] << 16);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int nr = ni * 8 + group;
                    const unsigned int b0 = (unsigned int)smU[k_lo][nr] | ((unsigned int)smU[k_lo + 1][nr] << 16);
                    const unsigned int b1 = (unsigned int)smU[k_hi][nr] | ((unsigned int)smU[k_hi + 1][nr] << 16);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = ni * 8 + t2 * 2;
                if (r0 < len) {
                    const size_t y0 = ((size_t)(t0 + r0) * NV + hv) * DV + v0 + c0;
                    y_buf[y0]     = tf_wo_round(acc[ni][0]);
                    y_buf[y0 + 1] = tf_wo_round(acc[ni][1]);
                }
                if (r1 < len) {
                    const size_t y1 = ((size_t)(t0 + r1) * NV + hv) * DV + v0 + c0;
                    y_buf[y1]     = tf_wo_round(acc[ni][2]);
                    y_buf[y1 + 1] = tf_wo_round(acc[ni][3]);
                }
            }
        }
        __syncthreads();

        // Load Kh_c[64, 128] into smMat
        const unsigned short* kh_src = Kh_buf + chunk_id * (CH * DK);
        for (int idx = tid; idx < CH * (DK / 8); idx += 128) {
            const int r = idx >> 4;
            const int col8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&smMat[r][col8]) = __ldg(reinterpret_cast<const uint4*>(kh_src + (size_t)r * DK + col8));
        }
        __syncthreads();

        // MMA 4: S_f32[16, 128] = exp(g_last) * S_f32 + smU^T[16, 64] @ Kh_c[64, 128]
        {
            const float decay = expf(g_c[len - 1]);
            const int n0 = warp * 32;
            const int sr0 = group;
            const int sr1 = group + 8;
            float acc[4][4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int sc0 = n0 + ni * 8 + t2 * 2;
                acc[ni][0] = S_f32[sr0][sc0]     * decay;
                acc[ni][1] = S_f32[sr0][sc0 + 1] * decay;
                acc[ni][2] = S_f32[sr1][sc0]     * decay;
                acc[ni][3] = S_f32[sr1][sc0 + 1] * decay;
            }
#pragma unroll
            for (int kk = 0; kk < CH; kk += 16) {
                const int k_lo = kk + t2 * 2;
                const int k_hi = k_lo + 8;
                const unsigned int a0 = (unsigned int)smU[k_lo][sr0] | ((unsigned int)smU[k_lo + 1][sr0] << 16);
                const unsigned int a1 = (unsigned int)smU[k_lo][sr1] | ((unsigned int)smU[k_lo + 1][sr1] << 16);
                const unsigned int a2 = (unsigned int)smU[k_hi][sr0] | ((unsigned int)smU[k_hi + 1][sr0] << 16);
                const unsigned int a3 = (unsigned int)smU[k_hi][sr1] | ((unsigned int)smU[k_hi + 1][sr1] << 16);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int nr = n0 + ni * 8 + group;
                    const unsigned int b0 = (unsigned int)smMat[k_lo][nr] | ((unsigned int)smMat[k_lo + 1][nr] << 16);
                    const unsigned int b1 = (unsigned int)smMat[k_hi][nr] | ((unsigned int)smMat[k_hi + 1][nr] << 16);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int sc0 = n0 + ni * 8 + t2 * 2;
                S_f32[sr0][sc0]     = acc[ni][0];
                S_f32[sr0][sc0 + 1] = acc[ni][1];
                S_f32[sr1][sc0]     = acc[ni][2];
                S_f32[sr1][sc0 + 1] = acc[ni][3];
            }
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* s_out_base = state_out + ((size_t)hv * DV + v0) * DK;
        for (int idx = tid; idx < BV * (DK / 4); idx += 128) {
            const int r = idx >> 5;
            const int c4 = (idx & 31) << 2;
            *reinterpret_cast<float4*>(s_out_base + (size_t)r * DK + c4) = *reinterpret_cast<const float4*>(&S_f32[r][c4]);
        }
    }
}

// Fast Fused QSA Attention for prefill (HD=256, TK=32, G<=8, 0-ULP identical to fn_attn_fused):
// - Overlaps K and V cp.async behind Q@K^T + softmax in 43,520 B smem (2 blocks/SM on sm_120!).
// - Packs 2 consecutive dense causal rows (SPR==0) into the 16 MMA rows -> 100% Tensor-Core utilization & 0.5x KV traffic!
extern "C" __global__ void __launch_bounds__(128) qwen4_qsa_attn_fast(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const int* __restrict__ POS0,
    __nv_bfloat16* __restrict__ OUT,
    const int* __restrict__ IDS,
    const int* __restrict__ NKR,
    const int* __restrict__ SPR,
    int rows, int H, int HK, int G, int CH, float SCALE, int IDW) {
    constexpr int HD = 256, TK = 32, QR = 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);       // [16][264]
    Row* kt = qs + QR;                                // [32][264]
    Row* vt = kt + TK;                                // [32][264]
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(vt + TK);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ int key_ids[TK];

    const int r = (int)blockIdx.x;
    const int hk = (int)blockIdx.y;
    if (r >= rows || hk >= HK) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int pos0 = POS0[0];
    const bool sparse = SPR[r] != 0;

    // 2-row packing for consecutive dense rows (G <= 8 fits 2 rows cleanly into QR = 16 MMA rows!)
    if (!sparse && G <= 8 && (r & 1) == 1 && SPR[r - 1] == 0) return;
    const bool paired = (!sparse && G <= 8 && (r & 1) == 0 && (r + 1) < rows && SPR[r + 1] == 0);

    const int n0_lim = pos0 + r + 1;
    const int n = sparse ? NKR[r] : (paired ? (pos0 + r + 2) : n0_lim);
    if (n <= 0) return;
    const int c_end = (n + CH - 1) / CH;

    for (int e = (int)threadIdx.x; e < QR * (HD / 8); e += 128) {
        const int i = e / (HD / 8);
        const int v = e % (HD / 8);
        if (i < G) {
            qmm_frag::cp16z(&qs[i][8 * v], Q + ((long long)r * H + hk * G + i) * HD + 8 * v, true);
        } else if (paired && i >= 8 && (i - 8) < G) {
            qmm_frag::cp16z(&qs[i][8 * v], Q + ((long long)(r + 1) * H + hk * G + (i - 8)) * HD + 8 * v, true);
        } else {
            qmm_frag::cp16z(&qs[i][8 * v], Q, false);
        }
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    float mm[2] = {-INFINITY, -INFINITY};
    float ll[2] = {0.0f, 0.0f};
    float oo[8][4] = {};

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY};
        float l[2] = {0.0f, 0.0f};
        float o[8][4] = {};
        const int tiles = min(n - start, CH);

        for (int t0 = 0; t0 < tiles; t0 += TK) {
            if (threadIdx.x < TK) {
                const int ki = start + t0 + (int)threadIdx.x;
                key_ids[threadIdx.x] = (ki < n) ? (sparse ? IDS[(long long)r * IDW + ki] : ki) : -1;
            }
            __syncthreads();
            // Issue K and V cp.async back-to-back so V transfers in flight during Q@K^T + softmax!
            for (int e = (int)threadIdx.x; e < TK * (HD / 8); e += 128) {
                const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[k];
                qmm_frag::cp16z(&kt[k][8 * v], KC + ((long long)max(key, 0) * HK + hk) * HD + 8 * v, key >= 0);
            }
            qmm_frag::commit();
            for (int e = (int)threadIdx.x; e < TK * (HD / 8); e += 128) {
                const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[k];
                qmm_frag::cp16z(&vt[k][8 * v], VC + ((long long)max(key, 0) * HK + hk) * HD + 8 * v, key >= 0);
            }
            qmm_frag::commit();

            qmm_frag::wait<1>();
            __syncthreads();

            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(b, &kt[warp * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
                qmm_frag::mma(s, a0, b[0], b[1]);
                qmm_frag::mma(s, a1, b[2], b[3]);
            }

            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int key = key_ids[warp * 8 + 2 * t + (e & 1)];
                const bool valid = (key >= 0) && (h == 0 ? (!paired || key < n0_lim) : paired);
                s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
                tile_m[h] = fmaxf(tile_m[h], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();

            float next_m[2], alpha[2], rsum[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rsum[h] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = (s[e] == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[e], next_m[h]));
                rsum[h] = __fadd_rn(rsum[h], p);
                ps[g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 1));
                rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 2));
                if (t == 0) red_l[warp][g + 8 * h] = rsum[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);

            for (int ks = 0; ks < TK / 16; ++ks) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int q = 0; q < 8; q += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, &vt[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                    qmm_frag::mma(o[q], a, b[0], b[1]);
                    qmm_frag::mma(o[q + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? tf_glue::tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e) oo[q][2 * h + e] = __fmaf_rn(o[q][2 * h + e], bb, __fmul_rn(oo[q][2 * h + e], a));
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }

    if (g < G) {
        const long long row0 = ((long long)r * H + hk * G + g) * HD;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                OUT[row0 + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][e], ll[0]));
        if (paired) {
            const long long row1 = ((long long)(r + 1) * H + hk * G + g) * HD;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    OUT[row1 + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][2 + e], ll[1]));
        }
    }
}

// Vectorized 8-BF16 dot helper (uint4 = 16 bytes = 8 BF16 elements, FP32 FMA accumulation).
__device__ __forceinline__ float q4_dot8_u4(uint4 a, uint4 b, float acc) {
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.x & 0xffffu)), tf_wo_bf((unsigned short)(b.x & 0xffffu)), acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.x >> 16)),     tf_wo_bf((unsigned short)(b.x >> 16)),     acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.y & 0xffffu)), tf_wo_bf((unsigned short)(b.y & 0xffffu)), acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.y >> 16)),     tf_wo_bf((unsigned short)(b.y >> 16)),     acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.z & 0xffffu)), tf_wo_bf((unsigned short)(b.z & 0xffffu)), acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.z >> 16)),     tf_wo_bf((unsigned short)(b.z >> 16)),     acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.w & 0xffffu)), tf_wo_bf((unsigned short)(b.w & 0xffffu)), acc);
    acc = __fmaf_rn(tf_wo_bf((unsigned short)(a.w >> 16)),     tf_wo_bf((unsigned short)(b.w >> 16)),     acc);
    return acc;
}

// Fast single-launch narrow-N (N <= 8, K % 8 == 0) prefill BF16 GEMM (hc_inject N=4, shared_gate N=1).
// Grid = (rows), block = 256 (8 warps); reads X[r, :] once with uint4 coalesced loads.
extern "C" __global__ void __launch_bounds__(256) qwen4_gemm_bf16_narrow(
    const unsigned short* __restrict__ X,
    const unsigned short* __restrict__ W,
    unsigned short* __restrict__ Y,
    int M, int N, int K, int dst_stride, int col_off) {
    const int r = (int)blockIdx.x;
    if (r >= M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + (size_t)r * K);
    float acc[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.0f;
    for (int k = tid; k < K8; k += 256) {
        const uint4 xv = __ldg(x4 + k);
        for (int c = 0; c < N; ++c) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)c * K) + k);
            acc[c] = q4_dot8_u4(xv, wv, acc[c]);
        }
    }
    __shared__ float sm[8][8];
    for (int c = 0; c < N; ++c) {
        float v = acc[c];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) sm[c][warp] = v;
    }
    __syncthreads();
    if (tid < N) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, sm[tid][w]);
        Y[(size_t)r * dst_stride + col_off + tid] = tf_wo_round(tot);
    }
}

// Fast vectorized uint4 HC branch writeback (0-ULP match to tf_hc_branch, zero 64-bit divisions).
// Grid = ((D/8 + 127)/128, rows), block = 128, D % 8 == 0, S <= 8.
extern "C" __global__ void __launch_bounds__(128) qwen4_hc_writeback_vec(
    const unsigned short* __restrict__ H,
    const unsigned short* __restrict__ BRANCH,
    const unsigned short* __restrict__ INJ,
    unsigned short* __restrict__ OUT,
    int rows, int D, int S, int round_mid) {
    const int d8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || d8 >= D) return;
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(BRANCH + (size_t)r * D + d8));
    const unsigned short* bp = reinterpret_cast<const unsigned short*>(&bv);
    float bx[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) bx[i] = tf_wo_bf(bp[i]);
    const unsigned short* inj_r = INJ + (size_t)r * S;
    for (int s = 0; s < S; ++s) {
        const float g = tf_wo_bf(inj_r[s]);
        const size_t off = ((size_t)r * S + s) * D + d8;
        const uint4 hv = __ldg(reinterpret_cast<const uint4*>(H + off));
        const unsigned short* hp = reinterpret_cast<const unsigned short*>(&hv);
        uint4 ov;
        unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float res = tf_wo_bf(hp[i]);
            op[i] = tf_wo_round(round_mid ? __fadd_rn(res, tf_wo_bf(tf_wo_round(__fmul_rn(bx[i], g)))) : __fmaf_rn(bx[i], g, res));
        }
        *reinterpret_cast<uint4*>(OUT + off) = ov;
    }
}

// Fast vectorized uint4 HC mix for trace==null (0-ULP match to fn_hc_dense_mix8, skips unused sums).
// Grid = ((D/8 + 127)/128, rows), block = 128, D % 8 == 0, S <= 8.
extern "C" __global__ void __launch_bounds__(128) qwen4_hc_mix_vec(
    const unsigned short* __restrict__ UP,
    const unsigned short* __restrict__ NORMED,
    unsigned short* __restrict__ MIXED,
    int rows, int D, int S) {
    const int d8 = ((int)blockIdx.x * 128 + (int)threadIdx.x) * 8;
    const int r = (int)blockIdx.y;
    if (r >= rows || d8 >= D) return;
    float tot[8] = {0,0,0,0,0,0,0,0};
    for (int s = 0; s < S; ++s) {
        const size_t off = ((size_t)r * S + s) * D + d8;
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(UP + off));
        const uint4 nv = __ldg(reinterpret_cast<const uint4*>(NORMED + off));
        const unsigned short* up = reinterpret_cast<const unsigned short*>(&uv);
        const unsigned short* np = reinterpret_cast<const unsigned short*>(&nv);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float u = tf_wo_bf(up[i]);
            const float sg = tf_wo_bf(tf_wo_round(hc_sigmoid(u)));
            const float v = tf_wo_bf(tf_wo_round(__fmul_rn(sg, tf_wo_bf(np[i]))));
            tot[i] = __fadd_rn(tot[i], v);
        }
    }
    const float fs = (float)S;
    uint4 ov;
    unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = tf_wo_round(__fdiv_rn(tot[i], fs));
    *reinterpret_cast<uint4*>(MIXED + (size_t)r * D + d8) = ov;
}

// QSA Indexer Score epilogue after cuBLASLt BF16->FP32 DOT[rows*HI, n_cur] = IQ @ POOLED^T:
// SC[r, b0 + j] = sum_{h=0..HI-1} relu(DOT[(r*HI + h)*ld + j]) / sqrt(128).
// Grid = ((n_cur + 255)/256, rows), block = 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_relu_sum(
    const float* __restrict__ DOT,
    const int* __restrict__ POS0,
    float* __restrict__ SC,
    int rows, int b0, int n_cur, int nb, int HI, int ratio, int top) {
    const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (j >= n_cur || r >= rows) return;
    const int complete = (POS0[0] + r + 1) / ratio;
    const int b = b0 + j;
    if (complete <= top || b >= complete) return;
    float total = 0.0f;
    const size_t base = (size_t)r * HI * n_cur + j;
    for (int h = 0; h < HI; ++h) {
        total = __fadd_rn(total, fmaxf(DOT[base + (size_t)h * n_cur], 0.0f));
    }
    SC[(size_t)r * nb + b] = __fdiv_rn(total, __fsqrt_rn(128.0f));
}

// MTP-1 helper: RMSNorm over [rows, width] with prepared FP32 weights (1 block of 256 threads per row).
extern "C" __global__ void __launch_bounds__(256) qwen4_rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int width, float eps) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xr = x + (unsigned long long)r * width;
    unsigned short* yr = out + (unsigned long long)r * width;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < width; i += 256) {
        const float v = tf_wo_bf(xr[i]);
        ss += v * v;
    }
    ss = q4_gdn_warp_sum(ss);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    __shared__ float rinv;
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        rinv = rsqrtf(tot / (float)width + eps);
    }
    __syncthreads();
    const float inv = rinv;
    for (int i = (int)threadIdx.x; i < width; i += 256) {
        const float v = tf_wo_bf(xr[i]) * inv;
        yr[i] = tf_wo_round(tf_wo_bf(tf_wo_round(v)) * w[i]);
    }
}

// MTP-1 helper: out[r, s, d] = bf16(e_proj[r, d] + h_proj[r, s, d]).
extern "C" __global__ void __launch_bounds__(256) qwen4_add_streams(
    const unsigned short* __restrict__ e_proj,
    const unsigned short* __restrict__ h_proj,
    unsigned short* __restrict__ out,
    int rows, int hidden, int streams) {
    const int wide = hidden * streams;
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int r = (int)blockIdx.y;
    if (c >= wide || r >= rows) return;
    const int d = c % hidden;
    const unsigned long long idx = (unsigned long long)r * wide + c;
    const float ev = tf_wo_bf(e_proj[(unsigned long long)r * hidden + d]);
    const float hv = tf_wo_bf(h_proj[idx]);
    out[idx] = tf_wo_round(ev + hv);
}

// MTP-1 helper: deterministic argmax over [rows, vocab] BF16 logits (lower index wins ties; grid.x = rows).
extern "C" __global__ void __launch_bounds__(256) qwen4_argmax_bf16(
    const unsigned short* __restrict__ logits,
    unsigned int* __restrict__ out_tok,
    int vocab) {
    const int r = (int)blockIdx.x;
    const unsigned short* row_l = logits + (unsigned long long)r * vocab;
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = (int)threadIdx.x; i < vocab; i += 256) {
        const float v = tf_wo_bf(row_l[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            const float bv = sv[threadIdx.x + stride];
            const int bi = si[threadIdx.x + stride];
            const float av = sv[threadIdx.x];
            const int ai = si[threadIdx.x];
            if (bv > av || (bv == av && bi < ai)) {
                sv[threadIdx.x] = bv;
                si[threadIdx.x] = bi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_tok[r] = (unsigned int)si[0];
}

// Pack [ids (pairs*4B) | wts (pairs*4B) | x (x_elems*2B)] into one contiguous buffer for 1 pinned D2H.
extern "C" __global__ void __launch_bounds__(256) qwen4_pack_remote_req(
    const unsigned int* __restrict__ ids,
    const unsigned int* __restrict__ wts,
    const unsigned short* __restrict__ x,
    unsigned int* __restrict__ dst_u32,
    int pairs, int x_elems) {
    const int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int x_u32 = (x_elems + 1) >> 1;
    const int total = 2 * pairs + x_u32;
    if (tid >= total) return;
    if (tid < pairs) {
        dst_u32[tid] = ids[tid];
    } else if (tid < 2 * pairs) {
        dst_u32[tid] = wts[tid - pairs];
    } else {
        const int xi = (tid - 2 * pairs) * 2;
        const unsigned int lo = (unsigned int)x[xi];
        const unsigned int hi = (xi + 1 < x_elems) ? (unsigned int)x[xi + 1] : 0u;
        dst_u32[tid] = lo | (hi << 16);
    }
}

// Vectorized uint4 strided multi-row BF16 GEMV (16-byte coalesced loads, single final warp shuffle per row).
// Strictly row-independent across R=1..16 (NW=4) and R=1..8 (NW=8) -> 0-ULP bit-exact C=1 == C=4 == C=8 and MTP-1 ON == OFF.
template<int R, int NW = 4>
__device__ __forceinline__ void q4_gemv_bf16_rows(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int N, int K, int group, int dst_stride, int col_off) {
    const int lane = (int)(threadIdx.x & 31);
    const int col = (int)blockIdx.x * NW + (int)(threadIdx.x >> 5);
    if (col >= N) return;
    const unsigned short* wcol = w + (unsigned long long)col * K;
    float total[R];
#pragma unroll
    for (int r = 0; r < R; ++r) total[r] = 0.0f;
    if ((K & 255) == 0) {
        const int K8 = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wcol);
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (int k = lane; k < K8; k += 32) {
            const uint4 wv = __ldg(w4 + k);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const uint4 xv = __ldg(x4 + (unsigned long long)r * K8 + k);
                    total[r] = q4_dot8_u4(xv, wv, total[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                for (int offset = 16; offset; offset >>= 1) {
                    total[r] = __fadd_rn(total[r], __shfl_xor_sync(0xffffffffu, total[r], offset));
                }
            }
        }
    } else {
        for (int first = 0; first < K; first += group) {
            float partial[R];
#pragma unroll
            for (int r = 0; r < R; ++r) partial[r] = 0.0f;
            const int end = first + group < K ? first + group : K;
            for (int k = first + lane; k < end; k += 32) {
                const float wt = tf_wo_bf(__ldg(wcol + k));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < rows) {
                        partial[r] = __fmaf_rn(tf_wo_bf(__ldg(x + (unsigned long long)r * K + k)), wt, partial[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    for (int offset = 16; offset; offset >>= 1) {
                        partial[r] += __shfl_xor_sync(0xffffffffu, partial[r], offset);
                    }
                    total[r] += partial[r];
                }
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                out[(unsigned long long)r * dst_stride + col_off + col] = tf_wo_round(total[r]);
            }
        }
    }
}

#define Q4_GEMV_KERNEL(NAME, R, NW) \
extern "C" __global__ void __launch_bounds__((NW) * 32) NAME( \
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, unsigned short* __restrict__ out, \
    int rows, int N, int K, int group, int dst_stride, int col_off) { \
    q4_gemv_bf16_rows<R, NW>(x, w, out, rows, N, K, group, dst_stride, col_off); \
}
Q4_GEMV_KERNEL(qwen4_gemv_bf16_r1, 1, 4)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_r2, 2, 4)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_r4, 4, 4)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_r8, 8, 4)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_r16, 16, 4)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_nw8_r1, 1, 8)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_nw8_r2, 2, 8)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_nw8_r4, 4, 8)
Q4_GEMV_KERNEL(qwen4_gemv_bf16_nw8_r8, 8, 8)

// Vectorized uint4 Split-K BF16 GEMV for small-N, large-K matrices (hc_down, hc_inject, router, w.b/w.a, shared):
// grid.x = N, block.x = 256 (8 warps per output column -> 8x SM parallelism, 1 final shuffle per warp, 256B smem!).
template<int R>
__device__ __forceinline__ void q4_gemv_bf16_sk_rows(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int N, int K, int dst_stride, int col_off) {
    const int col = (int)blockIdx.x;
    if (col >= N) return;
    const int warp = (int)(threadIdx.x >> 5); // 0..7
    const int lane = (int)(threadIdx.x & 31);
    const int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (unsigned long long)col * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    __shared__ float sm_part[R][8];

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    const int tid_all = (int)threadIdx.x; // 0..255
    for (int k = tid_all; k < K8; k += 256) {
        const uint4 wv = __ldg(w4 + k);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const uint4 xv = __ldg(x4 + (unsigned long long)r * K8 + k);
                acc[r] = q4_dot8_u4(xv, wv, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            for (int offset = 16; offset; offset >>= 1) {
                acc[r] = __fadd_rn(acc[r], __shfl_xor_sync(0xffffffffu, acc[r], offset));
            }
            if (lane == 0) sm_part[r][warp] = acc[r];
        }
    }
    __syncthreads();
    if (tid_all < rows) {
        const int r = tid_all;
        float total = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) {
            total = __fadd_rn(total, sm_part[r][w_i]);
        }
        out[(unsigned long long)r * dst_stride + col_off + col] = tf_wo_round(total);
    }
}

#define Q4_GEMV_SK_KERNEL(NAME, R) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, unsigned short* __restrict__ out, \
    int rows, int N, int K, int dst_stride, int col_off) { \
    q4_gemv_bf16_sk_rows<R>(x, w, out, rows, N, K, dst_stride, col_off); \
}
Q4_GEMV_SK_KERNEL(qwen4_gemv_bf16_sk_r1, 1)
Q4_GEMV_SK_KERNEL(qwen4_gemv_bf16_sk_r2, 2)
Q4_GEMV_SK_KERNEL(qwen4_gemv_bf16_sk_r4, 4)
Q4_GEMV_SK_KERNEL(qwen4_gemv_bf16_sk_r8, 8)
Q4_GEMV_SK_KERNEL(qwen4_gemv_bf16_sk_r16, 16)

// Single-pass 0-ULP fused HC RMSNorm replacing fn_hc_writeback0 + fn_hc_normalize_cols (exact slice order).
// grid = (rows, streams), block = 256, D % 256 == 0, D <= 4096 (nc <= 16).
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_norm_fused(
    const unsigned short* __restrict__ H,
    const float* __restrict__ SCALE,
    unsigned short* __restrict__ OUT,
    float eps, int D, int S) {
    const int r = (int)blockIdx.x;
    const int stream = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nc = D >> 8;

    __shared__ float red[16][8];
    __shared__ float s_rinv;

    float hv[16];
    const unsigned long long row_base = ((unsigned long long)r * S + stream) * D;
    for (int c = 0; c < nc; ++c) {
        const float v = tf_wo_bf(H[row_base + c * 256 + tid]);
        hv[c] = v;
        float ss = __fmul_rn(v, v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
        }
        if (lane == 0) red[c][warp] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float all = 0.0f;
        for (int c = 0; c < nc; ++c) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, red[c][w]);
            all = __fadd_rn(all, tot);
        }
        s_rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(all, (float)D), eps)));
    }
    __syncthreads();
    const float rinv = s_rinv;
    const int s_col_base = stream * D;
    for (int c = 0; c < nc; ++c) {
        const int d = c * 256 + tid;
        OUT[row_base + d] = tf_wo_round(__fmul_rn(__fmul_rn(hv[c], rinv), SCALE[s_col_base + d]));
    }
}

// Replaces 3*rows cuMemcpyDtoDAsync calls in saveConv (or 3 calls when last_only != 0) with 1 launch.
extern "C" __global__ void __launch_bounds__(256) qwen4_save_conv(
    const unsigned int* __restrict__ prior,
    const unsigned int* __restrict__ proj,
    unsigned int* __restrict__ dest,
    int rows, int width_u32, int proj_stride_u32, int dest_stride_u32, int last_only) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int tap = (int)blockIdx.y % 3;
    const int out_r = (int)blockIdx.y / 3;
    const int out_rows = last_only ? 1 : rows;
    if (c >= width_u32 || out_r >= out_rows) return;
    const int r = last_only ? (rows - 1) : out_r;
    const int at = r + tap + 1;
    const unsigned int val = (at < 3)
        ? prior[(unsigned long long)at * width_u32 + c]
        : proj[(unsigned long long)(at - 3) * proj_stride_u32 + c];
    dest[(unsigned long long)out_r * dest_stride_u32 + (unsigned long long)tap * width_u32 + c] = val;
}

// ============================================================================
// Host-side `cuda/tuning_table.cuh` wiring for sm_120 / sm_121 (PR 1.3 Rule 3)
// Compiled when `tuning_table.cuh` is on include path (skipped in device-only fatbin passes
// when `QWEN4_AFD_FATBIN_ONLY` is defined or header is absent).
// ============================================================================
#if !defined(QWEN4_AFD_FATBIN_ONLY)
#if defined(__has_include)
#if __has_include("../../cuda/tuning_table.cuh")
#include "../../cuda/tuning_table.cuh"
#define QWEN4_HAS_TUNING_TABLE 1
#elif __has_include("tuning_table.cuh")
#include "tuning_table.cuh"
#define QWEN4_HAS_TUNING_TABLE 1
#endif
#endif

#if defined(QWEN4_HAS_TUNING_TABLE)
extern "C" int qwen4_afd_tuning_init(const char* explicit_path) {
    return hybridafd::cuda_tuning::init_from_env(explicit_path) ? 1 : 0;
}

extern "C" int qwen4_afd_tuning_loaded(void) {
    return hybridafd::cuda_tuning::get_table().loaded() ? 1 : 0;
}

extern "C" int qwen4_afd_select_bf16_decode_nw(int rows, int N, int K) {
    const auto& tbl = hybridafd::cuda_tuning::get_table();
    const auto cfg = tbl.lookup("q4_gemv_bf16_rows", rows, N, K);
    return (cfg.nw == 8) ? 8 : 4;
}

extern "C" int qwen4_afd_select_bf16_splitk(int rows, int N, int K) {
    const auto cfg = hybridafd::cuda_tuning::get_table().lookup("bf16_decode_splitk_tc", rows, N, K);
    return (cfg.sk == 2 || cfg.sk == 4 || cfg.sk == 8) ? cfg.sk : 8;
}

extern "C" void qwen4_afd_launch_gemv_bf16(
    cudaStream_t stream,
    const unsigned short* x,
    const unsigned short* w,
    unsigned short* out,
    int rows, int N, int K, int group, int dst_stride, int col_off) {
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int chunk = (rows - r0 < 8) ? (rows - r0) : 8;
        const unsigned short* x_c = x + (unsigned long long)r0 * K;
        unsigned short* out_c = out + (unsigned long long)r0 * dst_stride;
        const int nw = qwen4_afd_select_bf16_decode_nw(chunk, N, K);
        const int blocks = (N + nw - 1) / nw;
        const int threads = nw * 32;
        if (nw == 8) {
            if (chunk <= 1)      qwen4_gemv_bf16_nw8_r1<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else if (chunk <= 2) qwen4_gemv_bf16_nw8_r2<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else if (chunk <= 4) qwen4_gemv_bf16_nw8_r4<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else                 qwen4_gemv_bf16_nw8_r8<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
        } else {
            if (chunk <= 1)      qwen4_gemv_bf16_r1<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else if (chunk <= 2) qwen4_gemv_bf16_r2<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else if (chunk <= 4) qwen4_gemv_bf16_r4<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
            else                 qwen4_gemv_bf16_r8<<<blocks, threads, 0, stream>>>(x_c, w, out_c, chunk, N, K, group, dst_stride, col_off);
        }
    }
}
#endif  // QWEN4_HAS_TUNING_TABLE
#endif  // !__CUDA_ARCH__ && !QWEN4_AFD_FATBIN_ONLY
#endif

// ============================================================================
// Qwen4-35B-A3B DFlash2 Parallel Block-Diffusion Drafter Kernels
// (RadixArk/Qwen4-35B-A3B-Dflash2: D=2048, QH=16, KVH=2, HD=128, WIN=2048, BLOCK=8)
// ============================================================================
namespace q4df {
constexpr int D = 2048;
constexpr int HD = 128;
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int GQA = QH / KVH;  // 8
constexpr int KVW = KVH * HD;  // 256
constexpr int QKV = QH * HD + 2 * KVW;  // 2560
constexpr int WIN = 2048;
constexpr int BLOCK = 8;
constexpr int GROUP = 16;
constexpr int GROUPS = D / GROUP;  // 128
constexpr int CH = 16;
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ unsigned short* ringK(unsigned long long base, int layer) {
    return reinterpret_cast<unsigned short*>(base) + (unsigned long long)layer * 2ULL * WIN * KVW;
}
__device__ __forceinline__ unsigned short* ringV(unsigned long long base, int layer) {
    return ringK(base, layer) + (unsigned long long)WIN * KVW;
}

__device__ __forceinline__ void normRope(
    const unsigned short* x, const unsigned short* w, float eps,
    long long pos, float theta, unsigned short* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = tf_wo_bf(x[d]);
    const float b = tf_wo_bf(x[d + 64]);
    float s = a * a + b * b;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / (float)HD + eps);
    __syncthreads();
    const float na = tf_wo_bf(tf_wo_round(tf_wo_bf(w[d]) * tf_wo_bf(tf_wo_round(a * rinv))));
    const float nb = tf_wo_bf(tf_wo_round(tf_wo_bf(w[d + 64]) * tf_wo_bf(tf_wo_round(b * rinv))));
    const float inv = powf(theta, -(float)(2 * d) / (float)HD);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tf_wo_round(na * c - nb * sn);
    out[d + 64] = tf_wo_round(nb * c + na * sn);
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

__device__ void takeBest(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = j; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        const int os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k) {
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        }
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}
}  // namespace q4df

// Tap target layer hidden state -> out[rows, 5 * D] at column block `slot`.
// mode>=3: single-stream [rows, D] (attn_in_next / attn_in), mode=0: 4-stream mean, mode=1: stream 0, mode=2: 4-stream sum.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_tap(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int slot, int mode) {
    const int r = blockIdx.x;
    unsigned short* o = out + (unsigned long long)r * 5ULL * q4df::D + (unsigned long long)slot * q4df::D;
    if (mode >= 3) {
        const unsigned short* xr1 = x + (unsigned long long)r * q4df::D;
        for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
            o[d] = xr1[d];
        }
        return;
    }
    const unsigned short* xr = x + (unsigned long long)r * 4ULL * q4df::D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
        if (mode == 1) {
            o[d] = xr[d];
        } else {
            const float a = ((tf_wo_bf(xr[d]) + tf_wo_bf(xr[q4df::D + d]))
                           + tf_wo_bf(xr[2 * q4df::D + d])) + tf_wo_bf(xr[3 * q4df::D + d]);
            o[d] = tf_wo_round(mode == 2 ? a : (a * 0.25f));
        }
    }
}

// Uncentered RMSNorm on D=2048 BF16 rows: grid=(rows, 1), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_rmsnorm(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const unsigned short* xr = x + (unsigned long long)r * q4df::D;
    unsigned short* yr = out + (unsigned long long)r * q4df::D;
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float v = tf_wo_bf(xr[c * 256 + tid]);
        ss += v * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / (float)q4df::D + eps);
    }
    __syncthreads();
    const float rinv = red[0];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = c * 256 + tid;
        const float v = tf_wo_bf(tf_wo_round(tf_wo_bf(xr[d]) * rinv));
        yr[d] = tf_wo_round(v * tf_wo_bf(w[d]));
    }
}

// Context K|V (2*KVW=512) -> norm+RoPE K, copy V into rings[r] at slot pos[r] % WIN. grid=(N, 2), block=64.
extern "C" __global__ void __launch_bounds__(64) qwen4_df_ctx_kv(
    const unsigned short* __restrict__ kv,
    const unsigned short* __restrict__ kn,
    const long long* __restrict__ pos,
    const unsigned long long* __restrict__ rings,
    int layer, float eps, float theta) {
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    const long long p = pos[r];
    const int slot = (int)(p % q4df::WIN);
    const unsigned short* row = kv + (unsigned long long)r * 2ULL * q4df::KVW;
    q4df::normRope(row + kh * q4df::HD, kn, eps, p, theta,
                   q4df::ringK(rings[r], layer) + (unsigned long long)slot * q4df::KVW + kh * q4df::HD, red);
    unsigned short* vo = q4df::ringV(rings[r], layer) + (unsigned long long)slot * q4df::KVW + kh * q4df::HD;
    vo[threadIdx.x] = row[q4df::KVW + kh * q4df::HD + threadIdx.x];
    vo[threadIdx.x + 64] = row[q4df::KVW + kh * q4df::HD + threadIdx.x + 64];
}

// Block Q|K|V (QKV=2560) -> norm+RoPE Q (QH=16), norm+RoPE K (KVH=2), copy V (KVH=2). grid=(M, 18), block=64.
extern "C" __global__ void __launch_bounds__(64) qwen4_df_block_qkv(
    const unsigned short* __restrict__ qkv,
    const unsigned short* __restrict__ qn,
    const unsigned short* __restrict__ kn,
    const int* __restrict__ pos,
    float eps, float theta,
    unsigned short* __restrict__ q,
    unsigned short* __restrict__ kb,
    unsigned short* __restrict__ vb) {
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    const unsigned short* row = qkv + (unsigned long long)r * q4df::QKV;
    if (h < q4df::QH) {
        q4df::normRope(row + h * q4df::HD, qn, eps, pos[r], theta,
                       q + (unsigned long long)r * q4df::QH * q4df::HD + h * q4df::HD, red);
    } else {
        const int kh = h - q4df::QH;
        q4df::normRope(row + q4df::QH * q4df::HD + kh * q4df::HD, kn, eps, pos[r], theta,
                       kb + (unsigned long long)r * q4df::KVW + kh * q4df::HD, red);
        const unsigned short* v = row + q4df::QH * q4df::HD + q4df::KVW + kh * q4df::HD;
        unsigned short* vo = vb + (unsigned long long)r * q4df::KVW + kh * q4df::HD;
        vo[threadIdx.x] = v[threadIdx.x];
        vo[threadIdx.x + 64] = v[threadIdx.x + 64];
    }
}

// Two-tap dynamic causal conv over BLOCK=8: grid=(M, 2), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_conv(
    const unsigned short* __restrict__ z,
    const unsigned short* __restrict__ dyn,
    int which,
    const unsigned short* __restrict__ base,
    unsigned short* __restrict__ out,
    int add) {
    const int r = blockIdx.x, t = r % q4df::BLOCK;
    const unsigned short* dr = dyn + (unsigned long long)r * 4ULL * q4df::GROUPS + which * 2 * q4df::GROUPS;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const int g = c / q4df::GROUP;
        float y = (tf_wo_bf(base[c]) + tf_wo_bf(dr[g])) * tf_wo_bf(z[(unsigned long long)r * q4df::D + c]);
        if (t > 0) {
            y += (tf_wo_bf(base[q4df::D + c]) + tf_wo_bf(dr[q4df::GROUPS + g])) * tf_wo_bf(z[(unsigned long long)(r - 1) * q4df::D + c]);
        }
        unsigned short* o = out + (unsigned long long)r * q4df::D + c;
        *o = add ? tf_wo_round(tf_wo_bf(*o) + tf_wo_bf(tf_wo_round(y))) : tf_wo_round(y);
    }
}

// Chunked sliding-window + full-block attention (GQA=8, KVH=2, CH=16). grid=(S, 2, 16), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_attn_part(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ kb,
    const unsigned short* __restrict__ vb,
    const unsigned long long* __restrict__ rings,
    const long long* __restrict__ starts,
    const long long* __restrict__ froms,
    int layer, float scale,
    float* __restrict__ pm,
    float* __restrict__ pl,
    float* __restrict__ pacc) {
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * q4df::BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (q4df::WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    const long long n_ctx = start > lo ? start - lo : 0;
    const long long T = n_ctx + q4df::BLOCK;
    const long long L = (T + q4df::CH - 1) / q4df::CH;
    const long long n0 = (long long)c * L;
    const long long n1 = n0 + L < T ? n0 + L : T;

    float qv[q4df::GQA][4], m[q4df::GQA], l[q4df::GQA], acc[q4df::GQA][4];
#pragma unroll
    for (int h = 0; h < q4df::GQA; ++h) {
        const unsigned short* qh = q + (unsigned long long)r * q4df::QH * q4df::HD + (kh * q4df::GQA + h) * q4df::HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[h][i] = tf_wo_bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.0f;
    }
    const unsigned short* K = q4df::ringK(rings[s], layer);
    const unsigned short* V = q4df::ringV(rings[s], layer);
    for (long long n = n0; n < n1; ++n) {
        const unsigned short *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % q4df::WIN);
            kr = K + (unsigned long long)slot * q4df::KVW + kh * q4df::HD + lane * 4;
            vr = V + (unsigned long long)slot * q4df::KVW + kh * q4df::HD + lane * 4;
        } else {
            const unsigned long long rb = (unsigned long long)s * q4df::BLOCK + (unsigned long long)(n - n_ctx);
            kr = kb + rb * q4df::KVW + kh * q4df::HD + lane * 4;
            vr = vb + rb * q4df::KVW + kh * q4df::HD + lane * 4;
        }
        float kf[4], vf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { kf[i] = tf_wo_bf(kr[i]); vf[i] = tf_wo_bf(vr[i]); }
#pragma unroll
        for (int h = 0; h < q4df::GQA; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn);
            const float pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
#pragma unroll
    for (int h = 0; h < q4df::GQA; ++h) {
        const unsigned long long at = ((unsigned long long)r * q4df::QH + kh * q4df::GQA + h) * q4df::CH + c;
        float* pa = pacc + at * q4df::HD + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) { pm[at] = m[h]; pl[at] = l[h]; }
    }
}

// Merge CH=16 attention chunks: grid=(M, 16), block=128.
extern "C" __global__ void __launch_bounds__(128) qwen4_df_attn_merge(
    const float* __restrict__ pm,
    const float* __restrict__ pl,
    const float* __restrict__ pacc,
    unsigned short* __restrict__ o) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const unsigned long long base = ((unsigned long long)r * q4df::QH + h) * q4df::CH;
    float m = -INFINITY;
    for (int c = 0; c < q4df::CH; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.0f, a = 0.0f;
    for (int c = 0; c < q4df::CH; ++c) {
        const float w = __expf(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * q4df::HD + d] * w;
    }
    o[(unsigned long long)r * q4df::QH * q4df::HD + h * q4df::HD + d] = tf_wo_round(a / l);
}

// SwiGLU over stacked [gate | up] (width F each): grid=(M, ceil(F/1024)), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_swiglu(
    const unsigned short* __restrict__ gu,
    unsigned short* __restrict__ out,
    int F) {
    const int r = blockIdx.x;
    const unsigned short* g = gu + (unsigned long long)r * 2ULL * F;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024 && c < F; c += blockDim.x) {
        const float x = tf_wo_bf(g[c]);
        const float s = tf_wo_bf(tf_wo_round(x / (1.0f + expf(-x))));
        out[(unsigned long long)r * F + c] = tf_wo_round(s * tf_wo_bf(g[F + c]));
    }
}

// Fill block embeddings on GPU: row s*8+0 = anchors[s], rows s*8+1..7 = mask_emb. grid=(S*8, 2), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_fill_block_embed(
    const unsigned short* __restrict__ anchors_emb,
    const unsigned short* __restrict__ mask_emb,
    unsigned short* __restrict__ x_out) {
    const int r = blockIdx.x;
    const int s = r / q4df::BLOCK;
    const int t = r % q4df::BLOCK;
    const unsigned short* src = (t == 0) ? (anchors_emb + (unsigned long long)s * q4df::D) : mask_emb;
    unsigned short* dst = x_out + (unsigned long long)r * q4df::D;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// Pack only masked rows (t=1..7) out of [S*8, D] -> [S*7, D] before lm_head & hproj. grid=(S*7, 2), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_extract_masked(
    const unsigned short* __restrict__ hn_all,
    unsigned short* __restrict__ hn_masked) {
    const int mr = blockIdx.x;
    const int s = mr / (q4df::BLOCK - 1);
    const int t = (mr % (q4df::BLOCK - 1)) + 1;
    const unsigned short* src = hn_all + (unsigned long long)(s * q4df::BLOCK + t) * q4df::D;
    unsigned short* dst = hn_masked + (unsigned long long)mr * q4df::D;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// Selector hidden projection: hn[M, 2048] @ w[256, 2048]^T -> f32 out[M, 256]. grid=(M, 64), block=128.
extern "C" __global__ void __launch_bounds__(128) qwen4_df_hproj_f32(
    const unsigned short* __restrict__ hn,
    const unsigned short* __restrict__ w,
    float* __restrict__ out) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.y * 4 + warp;
    if (col >= 256) return;
    const unsigned short* xr = hn + (unsigned long long)r * q4df::D;
    const unsigned short* wr = w + (unsigned long long)col * q4df::D;
    float acc = 0.0f;
    for (int k = lane * 2; k < q4df::D; k += 64) {
        acc = fmaf(tf_wo_bf(xr[k]), tf_wo_bf(wr[k]), acc);
        acc = fmaf(tf_wo_bf(xr[k + 1]), tf_wo_bf(wr[k + 1]), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[(unsigned long long)r * 256ULL + col] = acc;
}

// Exact top-16 logits per row: grid=(M_masked, ceil(cols/4096)), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_top16_part(
    const unsigned short* __restrict__ logits, int cols,
    float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float sv[q4df::CHUNK_COLS];
    __shared__ int si[q4df::CHUNK_COLS];
    __shared__ float rv[8];
    __shared__ int ri[16];
    const int r = blockIdx.x, c0 = blockIdx.y * q4df::CHUNK_COLS;
    const int n = min(q4df::CHUNK_COLS, cols - c0);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = tf_wo_bf(logits[(unsigned long long)r * cols + c0 + j]);
        si[j] = c0 + j;
    }
    __syncthreads();
    const unsigned long long base = ((unsigned long long)r * gridDim.y + blockIdx.y) * q4df::TOP;
    for (int t = 0; t < q4df::TOP; ++t) q4df::takeBest(sv, si, n, rv, ri, pv + base + t, pi + base + t);
}

// Merge top-16 chunks -> out[M_masked, 32] (16 ids, then 16 float bits). grid=(M_masked, 1), block=256.
extern "C" __global__ void __launch_bounds__(256) qwen4_df_top16_merge(
    const float* __restrict__ pv, const int* __restrict__ pi, int chunks,
    int* __restrict__ out) {
    __shared__ float sv[64 * q4df::TOP];
    __shared__ int si[64 * q4df::TOP];
    __shared__ float rv[8];
    __shared__ int ri[16];
    __shared__ float ov[q4df::TOP];
    __shared__ int oi[q4df::TOP];
    const int r = blockIdx.x, n = chunks * q4df::TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(unsigned long long)r * n + j];
        si[j] = pi[(unsigned long long)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < q4df::TOP; ++t) q4df::takeBest(sv, si, n, rv, ri, ov + t, oi + t);
    if (threadIdx.x < q4df::TOP) {
        out[r * 2 * q4df::TOP + threadIdx.x] = oi[threadIdx.x];
        out[r * 2 * q4df::TOP + q4df::TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
    }
}


// ============================================================================
// D26 Shared Growing Paged KV Attention Kernels (`tf_common::Pg`)
// ============================================================================

__device__ __forceinline__ long long q4_pg_row(const tf_common::Pg& pg, int pos, int per, int row_elems) {
    return static_cast<long long>(pg.tab[pos / per]) * pg.page + static_cast<long long>(pos % per) * row_elems;
}

// General HI<=8 paged QSA indexer scores (0-ULP match to fn_qsa_scores, CUDA Graph position-independent).
// Grid = (rows, (NB + 63) / 64, 1), block = 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_scores_paged(
    const __nv_bfloat16* __restrict__ IQ,
    const __nv_bfloat16* __restrict__ POOLED,
    const int* __restrict__ POS0,
    float* __restrict__ SC,
    int NB, int HI, int RATIO, int TOP, tf_common::Pg pg) {
    constexpr int DI = 128;
    __shared__ float qs[8][DI];
    const int r = (int)blockIdx.x;
    const int j = (int)blockIdx.y;
    const int complete = (POS0[0] + r + 1) / RATIO;
    if (complete <= TOP || j * 64 >= complete) return;
    for (int e = (int)threadIdx.x; e < HI * DI; e += 256) {
        qs[e / DI][e % DI] = __bfloat162float(IQ[static_cast<long long>(r) * HI * DI + e]);
    }
    __syncthreads();
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int per = pg.tok / RATIO;
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    uint2 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        raw[i] = (b < complete)
            ? *reinterpret_cast<const uint2*>(POOLED + q4_pg_row(pg, b, per, DI) + 4 * lane)
            : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        if (b >= complete) break;
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(__bfloat162float(kb[e]), qs[h][4 * lane + e], part);
            for (int off = 16; off > 0; off >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, off));
            total = __fadd_rn(total, fmaxf(part, 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

// Fast Fused Paged QSA Attention for prefill (HD=256, TK=32, G<=8, 0-ULP match to qwen4_qsa_attn_fast):
// Reads K/V through `tf_common::Pg` (fixed startup backing pool + per-stream page-table base pointers).
extern "C" __global__ void __launch_bounds__(128) qwen4_qsa_attn_fast_paged(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const int* __restrict__ POS0,
    __nv_bfloat16* __restrict__ OUT,
    const int* __restrict__ IDS,
    const int* __restrict__ NKR,
    const int* __restrict__ SPR,
    int rows, int H, int HK, int G, int CH, float SCALE, int IDW, tf_common::Pg pg) {
    constexpr int HD = 256, TK = 32, QR = 16;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);       // [16][264]
    Row* kt = qs + QR;                                // [32][264]
    Row* vt = kt + TK;                                // [32][264]
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(vt + TK);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ int key_ids[TK];
    __shared__ long long key_at[TK];

    const int r = (int)blockIdx.x;
    const int hk = (int)blockIdx.y;
    if (r >= rows || hk >= HK) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int pos0 = POS0[0];
    const bool sparse = SPR[r] != 0;

    if (!sparse && G <= 8 && (r & 1) == 1 && SPR[r - 1] == 0) return;
    const bool paired = (!sparse && G <= 8 && (r & 1) == 0 && (r + 1) < rows && SPR[r + 1] == 0);

    const int n0_lim = pos0 + r + 1;
    const int n = sparse ? NKR[r] : (paired ? (pos0 + r + 2) : n0_lim);
    if (n <= 0) return;
    const int c_end = (n + CH - 1) / CH;

    for (int e = (int)threadIdx.x; e < QR * (HD / 8); e += 128) {
        const int i = e / (HD / 8);
        const int v = e % (HD / 8);
        if (i < G) {
            qmm_frag::cp16z(&qs[i][8 * v], Q + ((long long)r * H + hk * G + i) * HD + 8 * v, true);
        } else if (paired && i >= 8 && (i - 8) < G) {
            qmm_frag::cp16z(&qs[i][8 * v], Q + ((long long)(r + 1) * H + hk * G + (i - 8)) * HD + 8 * v, true);
        } else {
            qmm_frag::cp16z(&qs[i][8 * v], Q, false);
        }
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    float mm[2] = {-INFINITY, -INFINITY};
    float ll[2] = {0.0f, 0.0f};
    float oo[8][4] = {};

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        float m[2] = {-INFINITY, -INFINITY};
        float l[2] = {0.0f, 0.0f};
        float o[8][4] = {};
        const int tiles = min(n - start, CH);

        for (int t0 = 0; t0 < tiles; t0 += TK) {
            if (threadIdx.x < TK) {
                const int ki = start + t0 + (int)threadIdx.x;
                const int key = (ki < n) ? (sparse ? IDS[(long long)r * IDW + ki] : ki) : -1;
                key_ids[threadIdx.x] = key;
                key_at[threadIdx.x] = (key >= 0) ? (q4_pg_row(pg, key, pg.tok, HK * HD) + (long long)hk * HD) : 0;
            }
            __syncthreads();
            for (int e = (int)threadIdx.x; e < TK * (HD / 8); e += 128) {
                const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[k];
                qmm_frag::cp16z(&kt[k][8 * v], KC + key_at[k] + 8 * v, key >= 0);
            }
            qmm_frag::commit();
            for (int e = (int)threadIdx.x; e < TK * (HD / 8); e += 128) {
                const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[k];
                qmm_frag::cp16z(&vt[k][8 * v], VC + key_at[k] + 8 * v, key >= 0);
            }
            qmm_frag::commit();

            qmm_frag::wait<1>();
            __syncthreads();

            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(b, &kt[warp * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
                qmm_frag::mma(s, a0, b[0], b[1]);
                qmm_frag::mma(s, a1, b[2], b[3]);
            }

            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int key = key_ids[warp * 8 + 2 * t + (e & 1)];
                const bool valid = (key >= 0) && (h == 0 ? (!paired || key < n0_lim) : paired);
                s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
                tile_m[h] = fmaxf(tile_m[h], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();

            float next_m[2], alpha[2], rsum[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                rsum[h] = 0.0f;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = (s[e] == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[e], next_m[h]));
                rsum[h] = __fadd_rn(rsum[h], p);
                ps[g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 1));
                rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 2));
                if (t == 0) red_l[warp][g + 8 * h] = rsum[h];
            }
            qmm_frag::wait<0>();
            __syncthreads();

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);

            for (int ks = 0; ks < TK / 16; ++ks) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int q = 0; q < 8; q += 2) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4t(b, &vt[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                    qmm_frag::mma(o[q], a, b[0], b[1]);
                    qmm_frag::mma(o[q + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? tf_glue::tf_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e) oo[q][2 * h + e] = __fmaf_rn(o[q][2 * h + e], bb, __fmul_rn(oo[q][2 * h + e], a));
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }

    if (g < G) {
        const long long row0 = ((long long)r * H + hk * G + g) * HD;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                OUT[row0 + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][e], ll[0]));
        if (paired) {
            const long long row1 = ((long long)(r + 1) * H + hk * G + g) * HD;
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    OUT[row1 + warp * 64 + q * 8 + 2 * t + e] = __float2bfloat16_rn(__fdiv_rn(oo[q][2 + e], ll[1]));
        }
    }
}
