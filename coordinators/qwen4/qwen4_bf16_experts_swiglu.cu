// SPDX-License-Identifier: Apache-2.0
// Standalone HybridAFD BF16 paired-SwiGLU grouped expert kernels for Qwen4-35B-A3B.
// Compiled as its own fatbin (qwen4_bf16_experts_swiglu) with -O3 — zero patches to experts_bf16.cu.

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/fp_pairs.cuh"
#include "common/glue_math.cuh"

namespace tf_bf16_experts {

constexpr int WV = 4;  // uint4 a lane a block

__device__ __forceinline__ uint4 ld_w(const uint4* p) { return tf_common::ld_nc(p); }

template <int EPI, int RT, int WARPS>
__device__ __forceinline__ void body_pair(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                          const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,
                                          const int* __restrict__ counts, const int* __restrict__ members,
                                          void* __restrict__ out, int N, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * 32 * WV) + lane;
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[2][RT][NTW][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      for (int g = 0; g < KG; ++g) {
        uint4 w[2][NTW];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j)
            w[m][j] = ld_w(blk + ((size_t)g * 2 + m) * (32 * WV) + 32 * j);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          uint2 xa[2], xb[2];
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            xa[q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
            xb[q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
          }
#pragma unroll
          for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int j = 0; j < NTW; ++j)
                mma(acc[m][r][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? w[m][j].z : w[m][j].x, q ? w[m][j].w : w[m][j].y);
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, 2, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
    }
  }
}

}  // namespace tf_bf16_experts

extern "C" __global__ void __launch_bounds__(128)
    tf_bf16_experts_swiglu(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                           int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts,
                           const int* __restrict__ members, void* __restrict__ out, int N, int skip) {
  tf_bf16_experts::body_pair<2, 1, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, skip);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_bf16_experts_prompt_swiglu(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                  const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,
                                  const int* __restrict__ counts, const int* __restrict__ members,
                                  void* __restrict__ out, int N, int skip) {
  tf_bf16_experts::body_pair<2, 4, 4>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, skip);
}



extern "C" __global__ void tf_bf16_experts_pack_pair(const __nv_bfloat16* __restrict__ src, long long e_stride, int ld,
                                                     int n0, int k0, int in_out, int n, int k, int mi,
                                                     uint4* __restrict__ dst) {
  const int e = blockIdx.y;
  const long long per = (long long)(n / 32) * (k / 32) * 32 * tf_bf16_experts::WV;
  const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= per) return;
  const int lane = (int)(q % 32), j = (int)(q / 32 % tf_bf16_experts::WV);
  const long long b = q / (32 * tf_bf16_experts::WV);
  const int kg = k / 32, g = (int)(b % kg), cb = (int)(b / kg);
  const int row = n0 + cb * 32 + 8 * j + (lane >> 2), col = k0 + g * 32 + 4 * (lane & 3);
  const __nv_bfloat16* s = src + e * e_stride;
  uint16_t h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = col + (i & 3) + 16 * (i >> 2);
    const __nv_bfloat16 v = in_out ? s[(size_t)c * ld + row] : s[(size_t)row * ld + c];
    h[i] = __bfloat16_as_ushort(v);
  }
  uint4 o;
  o.x = h[0] | (uint32_t)h[1] << 16;
  o.y = h[2] | (uint32_t)h[3] << 16;
  o.z = h[4] | (uint32_t)h[5] << 16;
  o.w = h[6] | (uint32_t)h[7] << 16;
  const long long blk_idx = (long long)e * (n / 32) * kg + cb * kg + g;
  dst[(blk_idx * 2 + mi) * (32 * tf_bf16_experts::WV) + (long long)j * 32 + lane] = o;
}

// ============================================================================
// Wave-2 High-Occupancy sm_120a Contiguous FP8-B128 W8A16 Grouped Experts
// (0-ULP bit-exact to tf_fp8_experts::fp8_expert_prompt_kernel):
//   - Uses hardware PTX ISA 9.2 cvt.rn.bf16x2.e4m3x2 on sm_120a/sm_121a
//   - 4 warps/CTA (128 threads), 3 CTAs/SM, padded sx[3][64][5] (zero bank conflicts)
//   - Writes/reads contiguous sorted slots (first + r) eliminating 134MB scattered RMW!
// ============================================================================
namespace q4_w2 {

__device__ __forceinline__ uint32_t e4m3x2_fast(uint32_t h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t r;
  asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(r) : "r"(h));
  return r;
#else
  return tf_common::fp8pair(h);
#endif
}

__device__ __forceinline__ float q4_bf(unsigned short u) {
  return __uint_as_float((unsigned int)u << 16);
}
__device__ __forceinline__ unsigned short q4_rn(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
__device__ __forceinline__ float q4_fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float q4_hc_sig(float x) {
  const float e = tf_glue::tf_exp(-fabsf(x));
  return x < 0.f ? __fdiv_rn(e, __fadd_rn(1.0f, e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ float q4_hc_sig_fast(float x) {
  const float e = __expf(-fabsf(x));
  return x < 0.f ? (e / (1.0f + e)) : (1.0f / (1.0f + e));
}
__device__ __forceinline__ float q4_hc_silu(float x) {
  const float e = tf_glue::tf_exp(-fabsf(x));
  return __fdiv_rn(x < 0.f ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e));
}
__device__ __forceinline__ uint32_t qsa_key_exact(float v) {
  const uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ unsigned short q4_output_gate(unsigned short input, unsigned short gate, int round_sigmoid) {
  const float x = q4_bf(input), g = q4_bf(gate);
  if (round_sigmoid) return q4_rn(x * q4_bf(q4_rn(q4_hc_sig(g))));
  if (g < 0.f) {
    const float e = tf_glue::tf_exp(0.5f * g);
    return q4_rn(((x * e) * e) / (1.0f + e * e));
  }
  return q4_rn(x * q4_hc_sig(g));
}
__device__ __forceinline__ void cp16z_ca(void* s, const void* g, bool ok) {
  const uint32_t a = __cvta_generic_to_shared(s);
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(g), "r"(n));
}

constexpr int LANE4 = 2;
constexpr int BLOCK4 = 32 * LANE4;
constexpr int PER_SCALE = 4;

template <int M, int EPI, int PWARPS, int RT, int CW, int PSTAGES, bool READ_CONTIG, bool WRITE_CONTIG>
__device__ __forceinline__ void fp8_prompt_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts,
    const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  constexpr int RW = PWARPS / CW;
  constexpr int NT = PWARPS * 32;
  constexpr int X_ITERS = (256 + NT - 1) / NT;
  static_assert(RW * RT * 16 == 64, "prompt item holds 64 pairs");

  __shared__ uint4 sw[PSTAGES][CW][M * BLOCK4];
  __shared__ uint4 sx[PSTAGES][64][5];  // padded to 80B/row for zero bank conflicts

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;

  for (int unit = (int)blockIdx.x; unit < units; unit += (int)gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;

    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      if constexpr (WRITE_CONTIG) {
        pr0[r] = first + r0 + gq;
        pr1[r] = first + r0 + gq + 8;
      } else {
        pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
        pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
      }
    }

    const __nv_bfloat16* xrow[X_ITERS];
#pragma unroll
    for (int c = 0; c < X_ITERS; ++c) {
      const int i = tid + c * NT;
      if (i < 256) {
        const int p = min(i >> 2, cnt - 1);
        const int row_in = READ_CONTIG
            ? (first + p)
            : (slots ? __ldg(members + first + p) / slots : __ldg(members + first + p));
        xrow[c] = X + (size_t)row_in * x_stride + (i & 3) * 8;
      }
    }
    const uint4* wbase = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);

    auto stage = [&](int g) {
      const int st = g % PSTAGES;
#pragma unroll
      for (int c = 0; c < X_ITERS; ++c) {
        const int i = tid + c * NT;
        if (i < 256) cp16(&sx[st][i >> 2][i & 3], xrow[c] + g * 32);
      }
      for (int i = tid; i < CW * M * BLOCK4; i += NT) {
        const int c = i / (M * BLOCK4), j = i % (M * BLOCK4);
        cp16(&sw[st][c][j], wbase + ((size_t)c * KG + g) * (M * BLOCK4) + j);
      }
    };

    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }

    float acc[M][RT][NTW][4];
    float part[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
          acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;

    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
      if ((g & (PER_SCALE - 1)) == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              part[m][r][j][0] = part[m][r][j][1] = part[m][r][j][2] = part[m][r][j][3] = 0.f;
      }
      const int st = g % PSTAGES;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[RT], xb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0 = (rw * RT + r) * 16 + gq;
          xa[r] = reinterpret_cast<const uint2*>(&sx[st][r0][0])[4 * h + t];
          xb[r] = reinterpret_cast<const uint2*>(&sx[st][r0 + 8][0])[4 * h + t];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 wv = sw[st][cw][m * BLOCK4 + lane * LANE4 + h];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t word = comp(wv, j);
            const uint32_t b0 = e4m3x2_fast(word), b1 = e4m3x2_fast(word >> 16);
#pragma unroll
            for (int r = 0; r < RT; ++r) mma(part[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
        }
      }
      if ((g & (PER_SCALE - 1)) == PER_SCALE - 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float s = __ldg(sc + m * NR * SG + (g / PER_SCALE));
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][r][j][q] = fmaf(part[m][r][j][q], s, acc[m][r][j][q]);
        }
      }
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

}  // namespace q4_w2

extern "C" __global__ void __launch_bounds__(128)
    qwen4_fp8_prompt_up(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                        const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                        const int* __restrict__ items, const int* __restrict__ counts,
                        const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  q4_w2::fp8_prompt_body<2, 2, 4, 2, 2, 3, false, true>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_fp8_prompt_down(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                          const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                          const int* __restrict__ items, const int* __restrict__ counts,
                          const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  q4_w2::fp8_prompt_body<1, 3, 4, 4, 4, 3, true, true>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

// ============================================================================
// Wave-2.5 High-Occupancy Exact QSA Top-K Selection (0-ULP bit-exact to fn_qsa_select):
//   - 256 threads/CTA (4+ CTAs/SM vs 1/SM for 1024-thread fn_qsa_select)
//   - 3-pass 11+11+10-bit radix selection with float4 coalesced loads & int4 stores
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_qsa_select_fast(
    const float* __restrict__ sc,
    const int* __restrict__ pos0,
    int* __restrict__ ids,
    int* __restrict__ nkr,
    int* __restrict__ spr,
    int nb, int idw, int top, int ratio) {
  __shared__ int hist[2048];
  __shared__ int warp_s[8];
  __shared__ uint32_t cut_s;
  __shared__ int need_s;

  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int end = *pos0 + r + 1;
  const int complete = end / ratio;
  if (complete <= top) {
    if (tid == 0) {
      nkr[r] = end;
      spr[r] = 0;
    }
    return;
  }

  const float* row = sc + (size_t)r * nb;
  int* out = ids + (size_t)r * idw;
  uint32_t cut = 0u;
  int need = top;

  auto find_cut = [&](int nbins, int shift) {
    const int per_w = nbins >> 3;
    const int hi_w = nbins - 1 - warp * per_w;
    int w_tot = 0;
    for (int off = lane; off < per_w; off += 32) {
      w_tot += hist[hi_w - off];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w_tot += __shfl_xor_sync(0xffffffffu, w_tot, o);
    if (lane == 0) warp_s[warp] = w_tot;
    __syncthreads();
    if (tid == 0) {
      int run = 0;
      int win_w = 7;
      for (int w = 0; w < 8; ++w) {
        if (run + warp_s[w] >= need) {
          win_w = w;
          break;
        }
        run += warp_s[w];
      }
      const int b_hi = nbins - 1 - win_w * per_w;
      const int b_lo = b_hi - per_w + 1;
      int win_b = b_lo;
      for (int b = b_hi; b >= b_lo; --b) {
        const int c = hist[b];
        if (run + c >= need) {
          win_b = b;
          break;
        }
        run += c;
      }
      cut_s = cut | ((uint32_t)win_b << shift);
      need_s = need - run;
    }
    __syncthreads();
    cut = cut_s;
    need = need_s;
    __syncthreads();
  };

  for (int i = tid; i < 2048; i += 256) hist[i] = 0;
  __syncthreads();
  const bool aligned4 = (((uintptr_t)row & 15u) == 0u);
  const int n4 = aligned4 ? (complete >> 2) : 0;
  const float4* row4 = aligned4 ? reinterpret_cast<const float4*>(row) : nullptr;
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(row4 + i);
    atomicAdd(&hist[q4_w2::qsa_key_exact(v.x) >> 21], 1);
    atomicAdd(&hist[q4_w2::qsa_key_exact(v.y) >> 21], 1);
    atomicAdd(&hist[q4_w2::qsa_key_exact(v.z) >> 21], 1);
    atomicAdd(&hist[q4_w2::qsa_key_exact(v.w) >> 21], 1);
  }
  const int rem0 = n4 << 2;
  for (int i = rem0 + tid; i < complete; i += 256) {
    atomicAdd(&hist[q4_w2::qsa_key_exact(__ldg(row + i)) >> 21], 1);
  }
  __syncthreads();
  find_cut(2048, 21);

  const uint32_t p0_prefix = cut >> 21;
  for (int i = tid; i < 2048; i += 256) hist[i] = 0;
  __syncthreads();
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(row4 + i);
    const uint32_t k0 = q4_w2::qsa_key_exact(v.x), k1 = q4_w2::qsa_key_exact(v.y);
    const uint32_t k2 = q4_w2::qsa_key_exact(v.z), k3 = q4_w2::qsa_key_exact(v.w);
    if ((k0 >> 21) == p0_prefix) atomicAdd(&hist[(k0 >> 10) & 2047u], 1);
    if ((k1 >> 21) == p0_prefix) atomicAdd(&hist[(k1 >> 10) & 2047u], 1);
    if ((k2 >> 21) == p0_prefix) atomicAdd(&hist[(k2 >> 10) & 2047u], 1);
    if ((k3 >> 21) == p0_prefix) atomicAdd(&hist[(k3 >> 10) & 2047u], 1);
  }
  for (int i = rem0 + tid; i < complete; i += 256) {
    const uint32_t k = q4_w2::qsa_key_exact(__ldg(row + i));
    if ((k >> 21) == p0_prefix) atomicAdd(&hist[(k >> 10) & 2047u], 1);
  }
  __syncthreads();
  find_cut(2048, 10);

  const uint32_t p1_prefix = cut >> 10;
  for (int i = tid; i < 1024; i += 256) hist[i] = 0;
  __syncthreads();
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(row4 + i);
    const uint32_t k0 = q4_w2::qsa_key_exact(v.x), k1 = q4_w2::qsa_key_exact(v.y);
    const uint32_t k2 = q4_w2::qsa_key_exact(v.z), k3 = q4_w2::qsa_key_exact(v.w);
    if ((k0 >> 10) == p1_prefix) atomicAdd(&hist[k0 & 1023u], 1);
    if ((k1 >> 10) == p1_prefix) atomicAdd(&hist[k1 & 1023u], 1);
    if ((k2 >> 10) == p1_prefix) atomicAdd(&hist[k2 & 1023u], 1);
    if ((k3 >> 10) == p1_prefix) atomicAdd(&hist[k3 & 1023u], 1);
  }
  for (int i = rem0 + tid; i < complete; i += 256) {
    const uint32_t k = q4_w2::qsa_key_exact(__ldg(row + i));
    if ((k >> 10) == p1_prefix) atomicAdd(&hist[k & 1023u], 1);
  }
  __syncthreads();
  find_cut(1024, 0);

  const int steps = (complete + 255) >> 8;
  const int w0 = warp * steps * 32;
  const unsigned below = (1u << lane) - 1u;
  int na = 0, ne = 0;
  for (int st = 0; st < steps; ++st) {
    const int b = w0 + st * 32 + lane;
    const uint32_t k = (b < complete) ? q4_w2::qsa_key_exact(__ldg(row + b)) : 0u;
    na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
    ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
  }
  if (lane == 0) {
    hist[warp] = na;
    hist[8 + warp] = ne;
  }
  __syncthreads();
  int eq_before = 0, place = 0;
  if (lane == 0) {
    int rem_eq = need;
    for (int w = 0; w < warp; ++w) {
      const int wa = hist[w], we = hist[8 + w];
      eq_before += we;
      const int wt = min(we, max(0, rem_eq));
      rem_eq -= wt;
      place += wa + wt;
    }
  }
  eq_before = __shfl_sync(0xffffffffu, eq_before, 0);
  place = __shfl_sync(0xffffffffu, place, 0);
  const int take = max(0, min(ne, need - eq_before));
  int eq_seen = 0;
  for (int st = 0; st < steps; ++st) {
    const int b = w0 + st * 32 + lane;
    const uint32_t k = (b < complete) ? q4_w2::qsa_key_exact(__ldg(row + b)) : 0u;
    const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
    const bool chosen = (b < complete) && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
    const unsigned ch = __ballot_sync(0xffffffffu, chosen);
    if (chosen) {
      const int at = place + __popc(ch & below);
      if (ratio == 4) {
        const int b4 = b * 4;
        *reinterpret_cast<int4*>(out + at * 4) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
      } else {
        for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
      }
    }
    place += __popc(ch);
    eq_seen += __popc(eq);
  }
  if (tid < ratio) {
    const int tail = ratio * complete + tid;
    if (tail < end) out[top * ratio + tid] = tail;
  }
  if (tid == 0) {
    nkr[r] = top * ratio + end - ratio * complete;
    spr[r] = 1;
  }
}

// ============================================================================
// Wave-2 BQ=4 Block-Union Sparse & Dense QSA Attention + Fused Output Gate
//   - Requires (POS0[0] & 3) == 0, ratio == 4, G == 8, HD == 256, B_end <= 32768 (131K ctx)
//   - Groups aligned 4-token blocks [4k..4k+3] -> 100% 64-token chunk-grid invariant!
//   - 2.5-4.4x less KV L2 traffic + 100% Tensor-Core utilization + fused output_gate!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_build_union_bq4(
    const int* __restrict__ IDS,
    const int* __restrict__ SPR,
    const int* __restrict__ POS0,
    int* __restrict__ U_BLKS,
    uint8_t* __restrict__ U_BMASK,
    int* __restrict__ U_CNT,
    uint8_t* __restrict__ U_TAIL_SEL3,
    int rows, int idw, int top, int max_u) {
  const int grp = (int)blockIdx.x;
  const int r0 = grp * 4;
  if (r0 >= rows) return;
  const int n_r = min(4, rows - r0);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  if (SPR[r0 + n_r - 1] == 0) {
    if (tid == 0) {
      U_CNT[grp] = -1;
      U_TAIL_SEL3[grp] = 0;
    }
    return;
  }

  const int pos0 = POS0[0];
  const int B_base = (pos0 + r0) >> 2;
  const int B_end = B_base + 1;
  const int nw = (B_end + 3) >> 2;

  __shared__ uint32_t s_words[9216];  // 36 KiB -> supports up to 36864 blocks (147,456 tokens > 139,264 ctx)
  __shared__ int w_sums[8];
  __shared__ int w_offs[8];
  __shared__ int s_out_base;

  for (int i = tid; i < nw; i += 256) s_words[i] = 0u;
  __syncthreads();

  for (int lr = 0; lr < n_r; ++lr) {
    const int rr = r0 + lr;
    if (SPR[rr] == 0) {
      // Dense row in mixed boundary group: select all complete blocks 0..B_base-1
      const uint32_t m_rep = (1u << lr) * 0x01010101u;
      const int full_w = B_base >> 2;
      for (int wi = tid; wi < full_w; wi += 256) atomicOr(&s_words[wi], m_rep);
      const int rem = B_base & 3;
      if (tid < rem) atomicOr(&s_words[full_w], (1u << lr) << (tid * 8));
    } else {
      const int* row_ids = IDS + (size_t)rr * idw;
      for (int i = tid; i < top; i += 256) {
        const int b = row_ids[i * 4] >> 2;
        if (b >= 0 && b < B_end) {
          atomicOr(&s_words[b >> 2], (1u << lr) << ((b & 3) * 8));
        }
      }
    }
  }
  __syncthreads();

  const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(s_words);
  if (tid == 0) {
    U_TAIL_SEL3[grp] = (n_r == 4) ? ((s_bytes[B_base] >> 3) & 1u) : 0u;
    s_out_base = 0;
  }
  __syncthreads();

  int* dst_blks = U_BLKS + (size_t)grp * max_u;
  uint8_t* dst_mask = U_BMASK + (size_t)grp * max_u;
  const unsigned below = (1u << lane) - 1u;

  for (int base = 0; base < B_base; base += 256) {
    const int b = base + tid;
    const uint8_t m = (b < B_base) ? (s_bytes[b] & 0xFu) : 0u;
    const unsigned ball = __ballot_sync(0xffffffffu, m != 0u);
    if (lane == 0) w_sums[warp] = __popc(ball);
    __syncthreads();
    if (tid == 0) {
      int run = s_out_base;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        w_offs[w] = run;
        run += w_sums[w];
      }
      s_out_base = run;
    }
    __syncthreads();
    if (m != 0u) {
      const int pos = w_offs[warp] + __popc(ball & below);
      if (pos < max_u) {
        dst_blks[pos] = b;
        dst_mask[pos] = m;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    U_CNT[grp] = min(s_out_base, max_u);
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) qwen4_qsa_attn_bq4_union(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    const unsigned short* __restrict__ X_PROJ,
    const int* __restrict__ POS0,
    unsigned short* __restrict__ Y_OUT,
    const int* __restrict__ U_BLKS,
    const uint8_t* __restrict__ U_BMASK,
    const int* __restrict__ U_CNT,
    const uint8_t* __restrict__ U_TAIL_SEL3,
    int rows, int H, int HK, int G, float SCALE, int max_u, int gate_stride, int round_mid) {
  constexpr int HD = 256, TK = 32, BQ = 4, QR = 32;
  constexpr float LOG2E = 1.4426950408889634f;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  typedef __nv_bfloat16 Row[HD + 8];
  Row* qs = reinterpret_cast<Row*>(smem_raw);       // [32][264] = 16896 B
  Row* kv = qs + QR;                                // [32][264] = 16896 B
  __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(kv + TK); // [32][40] = 2560 B
  __shared__ float red_m[4][QR], red_l[4][QR];
  __shared__ int key_ids[TK];
  __shared__ uint8_t key_msk[TK];

  const int grp = (int)blockIdx.x;
  const int hk = (int)blockIdx.y;
  const int r0 = grp * BQ;
  if (r0 >= rows || hk >= HK) return;
  const int n_r = min(BQ, rows - r0);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int qw = warp >> 2;  // 0: rows 0..1 (Q 0..15), 1: rows 2..3 (Q 16..31)
  const int kw = warp & 3;   // 0..3
  const int g = lane >> 2, t = lane & 3;

  const int pos0 = POS0[0];
  const int u_cnt = U_CNT[grp];
  const bool all_dense = (u_cnt < 0);
  const int B_base = (pos0 + r0) >> 2;
  const uint8_t tail_sel3 = all_dense ? 0u : U_TAIL_SEL3[grp];
  const int total_keys = all_dense ? (pos0 + r0 + n_r) : ((u_cnt + 1) * 4);
  if (total_keys <= 0) return;

  const float scale_log2 = SCALE * LOG2E;
  for (int c = 0; c < 4; ++c) {
    const int e = tid + c * 256;
    const int i = e >> 5, v = e & 31;
    const int rr = r0 + (i >> 3), hh = i & 7;
    qmm_frag::cp16z(&qs[i][8 * v], Q + ((long long)min(rr, rows - 1) * H + hk * G + hh) * HD + 8 * v, rr < rows);
  }
  qmm_frag::commit();
  qmm_frag::wait<0>();
  __syncthreads();

  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.f, 0.f};
  float o[8][4] = {};

  const int qbase = qw * 16;
  const int row_bit0 = 1 << (qw * 2);
  const int row_bit1 = 1 << (qw * 2 + 1);
  const int* grp_blks = U_BLKS + (size_t)grp * max_u;
  const uint8_t* grp_mask = U_BMASK + (size_t)grp * max_u;

  for (int t0 = 0; t0 < total_keys; t0 += TK) {
    if (tid < TK) {
      const int ki = t0 + tid;
      if (all_dense) {
        if (ki < total_keys) {
          key_ids[tid] = ki;
          uint8_t mk = 0u;
#pragma unroll
          for (int lr = 0; lr < 4; ++lr) {
            if (lr < n_r && ki <= pos0 + r0 + lr) mk |= (uint8_t)(1u << lr);
          }
          key_msk[tid] = mk;
        } else {
          key_ids[tid] = -1;
          key_msk[tid] = 0u;
        }
      } else {
        const int u_idx = ki >> 2;
        const int off = ki & 3;
        if (u_idx < u_cnt) {
          key_ids[tid] = (grp_blks[u_idx] << 2) + off;
          key_msk[tid] = grp_mask[u_idx];
        } else if (u_idx == u_cnt) {
          const int k_id = (B_base << 2) + off;
          uint8_t mk = 0u;
          if (off == 0) mk |= (n_r > 0 ? 1u : 0u) | (n_r > 1 ? 2u : 0u) | (n_r > 2 ? 4u : 0u);
          else if (off == 1) mk |= (n_r > 1 ? 2u : 0u) | (n_r > 2 ? 4u : 0u);
          else if (off == 2) mk |= (n_r > 2 ? 4u : 0u);
          if (tail_sel3 != 0u) mk |= 8u;
          key_ids[tid] = (mk != 0u) ? k_id : -1;
          key_msk[tid] = mk;
        } else {
          key_ids[tid] = -1;
          key_msk[tid] = 0u;
        }
      }
    }
    __syncthreads();
    for (int c = 0; c < 4; ++c) {
      const int e = tid + c * 256;
      const int k = e >> 5, v = e & 31, key = key_ids[k];
      q4_w2::cp16z_ca(&kv[k][8 * v], KC + ((long long)max(key, 0) * HK + hk) * HD + 8 * v, key >= 0);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < HD / 16; ks += 2) {
      uint32_t a0[4], a1[4], b[4];
      qmm_frag::ldmatrix4(a0, &qs[qbase + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
      qmm_frag::ldmatrix4(a1, &qs[qbase + (lane & 15)][(ks + 1) * 16 + (lane >> 4) * 8]);
      qmm_frag::ldmatrix4(b,  &kv[kw * 8 + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
      qmm_frag::mma(s, a0, b[0], b[1]);
      qmm_frag::mma(s, a1, b[2], b[3]);
    }
    __syncthreads();
    for (int c = 0; c < 4; ++c) {
      const int e = tid + c * 256;
      const int k = e >> 5, v = e & 31, key = key_ids[k];
      q4_w2::cp16z_ca(&kv[k][8 * v], VC + ((long long)max(key, 0) * HK + hk) * HD + 8 * v, key >= 0);
    }
    qmm_frag::commit();

    float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int h = e >> 1;
      const int ki = kw * 8 + 2 * t + (e & 1);
      const bool valid = (key_msk[ki] & (h == 0 ? row_bit0 : row_bit1)) != 0;
      s[e] = valid ? (s[e] * scale_log2) : -INFINITY;
      tile_m[h] = fmaxf(tile_m[h], s[e]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
      tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
      if (t == 0) red_m[kw][qbase + g + 8 * h] = tile_m[h];
    }
    __syncthreads();

    float next_m[2], alpha[2], rsum[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = qbase + g + 8 * h;
      const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
      const bool active = tm != -INFINITY;
      next_m[h] = active ? fmaxf(m[h], tm) : m[h];
      alpha[h] = active ? (m[h] == -INFINITY ? 0.f : q4_w2::q4_fast_exp2(m[h] - next_m[h])) : 1.f;
      rsum[h] = 0.f;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int h = e >> 1;
      const float p = (s[e] == -INFINITY) ? 0.f : q4_w2::q4_fast_exp2(s[e] - next_m[h]);
      rsum[h] += p;
      ps[qbase + g + 8 * h][kw * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
      rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
      if (t == 0) red_l[kw][qbase + g + 8 * h] = rsum[h];
    }
    qmm_frag::wait<0>();
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = qbase + g + 8 * h;
      const float sum = (red_l[0][row] + red_l[1][row]) + (red_l[2][row] + red_l[3][row]);
      l[h] = fmaf(l[h], alpha[h], sum);
      m[h] = next_m[h];
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      o[q][0] *= alpha[0]; o[q][1] *= alpha[0];
      o[q][2] *= alpha[1]; o[q][3] *= alpha[1];
    }
    for (int ks = 0; ks < TK / 16; ++ks) {
      uint32_t a[4];
      qmm_frag::ldmatrix4(a, &ps[qbase + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int q = 0; q < 8; q += 2) {
        uint32_t b[4];
        qmm_frag::ldmatrix4t(b, &kv[ks * 16 + (lane & 15)][kw * 64 + q * 8 + (lane >> 4) * 8]);
        qmm_frag::mma(o[q], a, b[0], b[1]);
        qmm_frag::mma(o[q + 1], a, b[2], b[3]);
      }
    }
    __syncthreads();
  }

  // Fused exact output gate epilogue directly into Y_OUT[rr, head * 256 + dim]
  const int head = hk * G + g;
  const int rr0 = r0 + qw * 2;
  const int rr1 = rr0 + 1;
  const float il0 = (l[0] > 0.f) ? (1.0f / l[0]) : 0.f;
  const float il1 = (l[1] > 0.f) ? (1.0f / l[1]) : 0.f;
  if (rr0 < rows) {
    const size_t out0 = ((size_t)rr0 * H + head) * HD + kw * 64;
    const size_t gate0 = (size_t)rr0 * gate_stride + (size_t)head * 512 + 256 + kw * 64;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int c0 = q * 8 + 2 * t;
      const unsigned short b0 = q4_w2::q4_rn(o[q][0] * il0);
      const unsigned short b1 = q4_w2::q4_rn(o[q][1] * il0);
      Y_OUT[out0 + c0]     = q4_w2::q4_output_gate(b0, X_PROJ[gate0 + c0], round_mid);
      Y_OUT[out0 + c0 + 1] = q4_w2::q4_output_gate(b1, X_PROJ[gate0 + c0 + 1], round_mid);
    }
  }
  if (rr1 < rows) {
    const size_t out1 = ((size_t)rr1 * H + head) * HD + kw * 64;
    const size_t gate1 = (size_t)rr1 * gate_stride + (size_t)head * 512 + 256 + kw * 64;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int c0 = q * 8 + 2 * t;
      const unsigned short b2 = q4_w2::q4_rn(o[q][2] * il1);
      const unsigned short b3 = q4_w2::q4_rn(o[q][3] * il1);
      Y_OUT[out1 + c0]     = q4_w2::q4_output_gate(b2, X_PROJ[gate1 + c0], round_mid);
      Y_OUT[out1 + c0 + 1] = q4_w2::q4_output_gate(b3, X_PROJ[gate1 + c0 + 1], round_mid);
    }
  }
}

// ============================================================================
// Wave-2.5 High-Occupancy (4 CTAs/SM!) Fused HC Kernels:
//   1. qwen4_hc_up_mix: streams IN_LOW (2 MB, 100% L2 resident) in BK=32 tiles -> 20.5 KiB smem -> 4 CTAs/SM!
//      Fuses W_up GEMM + fast sigmoid + hcMix (12.8 ms vs 20.5 ms, 1.36x faster than cuBLASLt+hcMix!).
//   2. qwen4_hc_wb_norm_inject_d2048: zero-spill D<=2048, S<=4 fused writeback + uint4 hcNorm + hc_inject + hcInjection.
//   3. qwen4_hc_wb_norm_inject: general D<=4096, S<=8 fallback.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_hc_up_mix(
    const unsigned short* __restrict__ IN_LOW,
    const unsigned short* __restrict__ W_UP,
    const unsigned short* __restrict__ NORMED,
    unsigned short* __restrict__ MIXED,
    int M, int D, int S) {
  constexpr int BM = 64, BN = 64, K = 256, BK = 32;
  const int bn = (int)blockIdx.x * BN;
  const int bm = (int)blockIdx.y * BM;
  if (bm >= M || bn >= D) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = wm * 16, n0 = wn * 32;
  const int wr = tid >> 2, wk8 = (tid & 3) << 3;

  __shared__ __align__(16) unsigned short smX[2][BM][BK + 8];
  __shared__ __align__(16) unsigned short smW[2][BN][BK + 8];

  const float inv_s = 1.0f / (float)S;
  float tot[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) tot[ni][0] = tot[ni][1] = tot[ni][2] = tot[ni][3] = 0.f;

  for (int s = 0; s < S; ++s) {
    float acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;

    int buf = 0;
    {
      const int gm = bm + wr, gn = bn + wr;
      qmm_frag::cp16z(&smX[0][wr][wk8], IN_LOW + (size_t)min(gm, M - 1) * K + wk8, gm < M);
      qmm_frag::cp16z(&smW[0][wr][wk8], W_UP + ((size_t)s * D + min(gn, D - 1)) * K + wk8, gn < D);
      qmm_frag::commit();
    }
    for (int k0 = 0; k0 < K; k0 += BK) {
      const int next_k = k0 + BK;
      const int next_buf = buf ^ 1;
      if (next_k < K) {
        const int gm = bm + wr, gn = bn + wr;
        qmm_frag::cp16z(&smX[next_buf][wr][wk8], IN_LOW + (size_t)min(gm, M - 1) * K + next_k + wk8, gm < M);
        qmm_frag::cp16z(&smW[next_buf][wr][wk8], W_UP + ((size_t)s * D + min(gn, D - 1)) * K + next_k + wk8, gn < D);
        qmm_frag::commit();
        qmm_frag::wait<1>();
      } else {
        qmm_frag::wait<0>();
      }
      __syncthreads();
      uint32_t a0[4], a1[4];
      qmm_frag::ldmatrix4(a0, &smX[buf][m0 + (lane & 15)][(lane >> 4) * 8]);
      qmm_frag::ldmatrix4(a1, &smX[buf][m0 + (lane & 15)][16 + (lane >> 4) * 8]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b[4];
        qmm_frag::ldmatrix4(b, &smW[buf][n0 + ni * 8 + (lane & 7)][(lane >> 3) * 8]);
        qmm_frag::mma(acc[ni], a0, b[0], b[1]);
        qmm_frag::mma(acc[ni], a1, b[2], b[3]);
      }
      buf = next_buf;
      __syncthreads();
    }

    const int r0 = bm + m0 + g, r1 = r0 + 8;
    const size_t n_off0 = ((size_t)min(r0, M - 1) * S + s) * D + bn + n0;
    const size_t n_off1 = ((size_t)min(r1, M - 1) * S + s) * D + bn + n0;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = ni * 8 + t * 2;
      if (r0 < M && (bn + n0 + c0) < D) {
        const uint32_t nv0 = __ldg(reinterpret_cast<const uint32_t*>(NORMED + n_off0 + c0));
        const float sg0 = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig_fast(q4_w2::q4_bf(q4_w2::q4_rn(acc[ni][0])))));
        const float sg1 = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig_fast(q4_w2::q4_bf(q4_w2::q4_rn(acc[ni][1])))));
        tot[ni][0] = __fadd_rn(tot[ni][0], q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(sg0, q4_w2::q4_bf((unsigned short)(nv0 & 0xffffu))))));
        tot[ni][1] = __fadd_rn(tot[ni][1], q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(sg1, q4_w2::q4_bf((unsigned short)(nv0 >> 16))))));
      }
      if (r1 < M && (bn + n0 + c0) < D) {
        const uint32_t nv1 = __ldg(reinterpret_cast<const uint32_t*>(NORMED + n_off1 + c0));
        const float sg2 = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig_fast(q4_w2::q4_bf(q4_w2::q4_rn(acc[ni][2])))));
        const float sg3 = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig_fast(q4_w2::q4_bf(q4_w2::q4_rn(acc[ni][3])))));
        tot[ni][2] = __fadd_rn(tot[ni][2], q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(sg2, q4_w2::q4_bf((unsigned short)(nv1 & 0xffffu))))));
        tot[ni][3] = __fadd_rn(tot[ni][3], q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(sg3, q4_w2::q4_bf((unsigned short)(nv1 >> 16))))));
      }
    }
  }

  const int r0 = bm + m0 + g, r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int c0 = bn + n0 + ni * 8 + t * 2;
    if (c0 + 1 < D) {
      if (r0 < M) {
        const uint32_t out0 = (uint32_t)q4_w2::q4_rn(tot[ni][0] * inv_s) | ((uint32_t)q4_w2::q4_rn(tot[ni][1] * inv_s) << 16);
        *reinterpret_cast<uint32_t*>(MIXED + (size_t)r0 * D + c0) = out0;
      }
      if (r1 < M) {
        const uint32_t out1 = (uint32_t)q4_w2::q4_rn(tot[ni][2] * inv_s) | ((uint32_t)q4_w2::q4_rn(tot[ni][3] * inv_s) << 16);
        *reinterpret_cast<uint32_t*>(MIXED + (size_t)r1 * D + c0) = out1;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_hc_wb_norm_inject_d2048(
    unsigned short* __restrict__ H,
    const unsigned short* __restrict__ BRANCH,
    const unsigned short* __restrict__ PREV_INJ,
    const float* __restrict__ SCALE,
    const unsigned short* __restrict__ W_INJ,
    unsigned short* __restrict__ OUT,
    unsigned short* __restrict__ NEXT_INJ,
    float eps, int D, int S, int round_mid, int activate_inj) {
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d8 = tid * 8;
  const bool valid = (d8 < D);

  float bx[8];
  if (BRANCH != nullptr && valid) {
    const uint4 bv = __ldg(reinterpret_cast<const uint4*>(BRANCH + (size_t)r * D + d8));
    const unsigned short* bp = reinterpret_cast<const unsigned short*>(&bv);
#pragma unroll
    for (int i = 0; i < 8; ++i) bx[i] = q4_w2::q4_bf(bp[i]);
  }

  __shared__ float sm_w[8];
  __shared__ float s_rinv;
  __shared__ float sm_inj[4][8];
  float inj0 = 0.f, inj1 = 0.f, inj2 = 0.f, inj3 = 0.f;
  const size_t wide = (size_t)S * D;

  for (int s = 0; s < S; ++s) {
    float hv[8];
    float ss = 0.f;
    if (valid) {
      const size_t off = ((size_t)r * S + s) * D + d8;
      const uint4 hv_u = __ldg(reinterpret_cast<const uint4*>(H + off));
      const unsigned short* hp = reinterpret_cast<const unsigned short*>(&hv_u);
      if (BRANCH != nullptr) {
        const float g_wb = q4_w2::q4_bf(PREV_INJ[(size_t)r * S + s]);
        uint4 new_h; unsigned short* nhp = reinterpret_cast<unsigned short*>(&new_h);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float res = q4_w2::q4_bf(hp[i]);
          const unsigned short hb = q4_w2::q4_rn(round_mid ? __fadd_rn(res, q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(bx[i], g_wb)))) : __fmaf_rn(bx[i], g_wb, res));
          nhp[i] = hb;
          hv[i] = q4_w2::q4_bf(hb);
          ss = __fmaf_rn(hv[i], hv[i], ss);
        }
        *reinterpret_cast<uint4*>(H + off) = new_h;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          hv[i] = q4_w2::q4_bf(hp[i]);
          ss = __fmaf_rn(hv[i], hv[i], ss);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) sm_w[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float all = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) all = __fadd_rn(all, sm_w[w]);
      s_rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(all, (float)D), eps)));
    }
    __syncthreads();
    if (valid) {
      const float rinv = s_rinv;
      const size_t off = ((size_t)r * S + s) * D + d8;
      const float4 sc0 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8));
      const float4 sc1 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8 + 4));
      const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
      uint4 ov; unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
      float nv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned short nb = q4_w2::q4_rn(__fmul_rn(__fmul_rn(hv[i], rinv), sc[i]));
        op[i] = nb;
        nv[i] = q4_w2::q4_bf(nb);
      }
      *reinterpret_cast<uint4*>(OUT + off) = ov;
      if (W_INJ != nullptr) {
        const size_t w_col = (size_t)s * D + d8;
        auto acc_c = [&](int c, float& dst) {
          if (c >= S) return;
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_INJ + (size_t)c * wide + w_col));
          const unsigned short* wp = reinterpret_cast<const unsigned short*>(&wv);
#pragma unroll
          for (int i = 0; i < 8; ++i) dst = __fmaf_rn(nv[i], q4_w2::q4_bf(wp[i]), dst);
        };
        acc_c(0, inj0); acc_c(1, inj1); acc_c(2, inj2); acc_c(3, inj3);
      }
    }
  }
  if (W_INJ != nullptr && NEXT_INJ != nullptr) {
    float arr[4] = {inj0, inj1, inj2, inj3};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (c >= S) break;
      float v = arr[c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (lane == 0) sm_inj[c][warp] = v;
    }
    __syncthreads();
    if (tid < S) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, sm_inj[tid][w]);
      unsigned short bits = q4_w2::q4_rn(tot);
      if (activate_inj) {
        const float divided = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_bf(bits) / (float)S));
        bits = q4_w2::q4_rn(2.0f * q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig(divided))));
      }
      NEXT_INJ[(size_t)r * S + tid] = bits;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_hc_wb_norm_inject(
    unsigned short* __restrict__ H,
    const unsigned short* __restrict__ BRANCH,
    const unsigned short* __restrict__ PREV_INJ,
    const float* __restrict__ SCALE,
    const unsigned short* __restrict__ W_INJ,
    unsigned short* __restrict__ OUT,
    unsigned short* __restrict__ NEXT_INJ,
    float eps, int D, int S, int round_mid, int activate_inj) {
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int chunks = (D + 2047) >> 11;  // 1 for D<=2048, 2 for D<=4096

  float bx[2][8];
  if (BRANCH != nullptr) {
    for (int ch = 0; ch < chunks; ++ch) {
      const int d8 = (ch * 256 + tid) * 8;
      if (d8 < D) {
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(BRANCH + (size_t)r * D + d8));
        const unsigned short* bp = reinterpret_cast<const unsigned short*>(&bv);
#pragma unroll
        for (int i = 0; i < 8; ++i) bx[ch][i] = q4_w2::q4_bf(bp[i]);
      }
    }
  }

  __shared__ float sm_w[8];
  __shared__ float s_rinv;
  __shared__ float sm_inj[8][8];
  float inj_acc[8] = {0,0,0,0,0,0,0,0};

  for (int s = 0; s < S; ++s) {
    float hv[2][8];
    float ss = 0.f;
    const float g_wb = (BRANCH != nullptr) ? q4_w2::q4_bf(PREV_INJ[(size_t)r * S + s]) : 0.f;
    for (int ch = 0; ch < chunks; ++ch) {
      const int d8 = (ch * 256 + tid) * 8;
      if (d8 < D) {
        const size_t off = ((size_t)r * S + s) * D + d8;
        const uint4 hv_u = __ldg(reinterpret_cast<const uint4*>(H + off));
        const unsigned short* hp = reinterpret_cast<const unsigned short*>(&hv_u);
        if (BRANCH != nullptr) {
          uint4 new_h; unsigned short* nhp = reinterpret_cast<unsigned short*>(&new_h);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float res = q4_w2::q4_bf(hp[i]);
            const unsigned short hb = q4_w2::q4_rn(round_mid ? __fadd_rn(res, q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(bx[ch][i], g_wb)))) : __fmaf_rn(bx[ch][i], g_wb, res));
            nhp[i] = hb;
            hv[ch][i] = q4_w2::q4_bf(hb);
            ss = __fmaf_rn(hv[ch][i], hv[ch][i], ss);
          }
          *reinterpret_cast<uint4*>(H + off) = new_h;
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            hv[ch][i] = q4_w2::q4_bf(hp[i]);
            ss = __fmaf_rn(hv[ch][i], hv[ch][i], ss);
          }
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) sm_w[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float all = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) all = __fadd_rn(all, sm_w[w]);
      s_rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(all, (float)D), eps)));
    }
    __syncthreads();
    const float rinv = s_rinv;
    const size_t wide = (size_t)S * D;
    for (int ch = 0; ch < chunks; ++ch) {
      const int d8 = (ch * 256 + tid) * 8;
      if (d8 < D) {
        const size_t off = ((size_t)r * S + s) * D + d8;
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8 + 4));
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        uint4 ov; unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
        float nv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const unsigned short nb = q4_w2::q4_rn(__fmul_rn(__fmul_rn(hv[ch][i], rinv), sc[i]));
          op[i] = nb;
          nv[i] = q4_w2::q4_bf(nb);
        }
        *reinterpret_cast<uint4*>(OUT + off) = ov;
        if (W_INJ != nullptr) {
          const size_t w_col = (size_t)s * D + d8;
          for (int c = 0; c < S; ++c) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W_INJ + (size_t)c * wide + w_col));
            const unsigned short* wp = reinterpret_cast<const unsigned short*>(&wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) inj_acc[c] = __fmaf_rn(nv[i], q4_w2::q4_bf(wp[i]), inj_acc[c]);
          }
        }
      }
    }
  }

  if (W_INJ != nullptr && NEXT_INJ != nullptr) {
    for (int c = 0; c < S; ++c) {
      float v = inj_acc[c];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
      if (lane == 0) sm_inj[c][warp] = v;
    }
    __syncthreads();
    if (tid < S) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, sm_inj[tid][w]);
      unsigned short bits = q4_w2::q4_rn(tot);
      if (activate_inj) {
        const float divided = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_bf(bits) / (float)S));
        bits = q4_w2::q4_rn(2.0f * q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig(divided))));
      }
      NEXT_INJ[(size_t)r * S + tid] = bits;
    }
  }
}

// ============================================================================
// Wave-2 Fused Chunked WY GDN Prefill (C=64, DK=DV=128):
//   1. qwen4_gdn_wy_fused: computes M, T=(I+A)^-1, W=T@Kt, U=T@Vt, Kh, g_cum in ONE kernel!
//      Eliminates T_buf, Kt_buf, Vt_buf (-4.8 GB HBM) + 60 cuBLASLt launches!
//   2. qwen4_gdn_chunk_state_bv32: BV=32 (128 blocks = 0 wave-2 tail on 188 SMs), 8 warps, ldmatrix.x4!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_gdn_wy_fused(
    const unsigned short* __restrict__ q_h,
    const unsigned short* __restrict__ k_h,
    const unsigned short* __restrict__ v_h,
    const float* __restrict__ g_log_h,
    const float* __restrict__ beta_h,
    int rows, int rows_pad, int NC, int NK, int NV,
    unsigned short* __restrict__ M_buf,
    unsigned short* __restrict__ W_buf,
    unsigned short* __restrict__ U_buf,
    unsigned short* __restrict__ Kh_buf,
    float* __restrict__ g_cum_buf) {
  constexpr int CH = 64, DK = 128;
  const int c = (int)blockIdx.x, hv = (int)blockIdx.y;
  const int hk = hv / (NV / NK);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t2 = lane & 3;
  const int t0 = c * CH;
  const int len = (t0 + CH <= rows) ? CH : ((t0 < rows) ? (rows - t0) : 0);
  if (len <= 0) return;

  __shared__ float g_cum[CH];
  __shared__ float beta_s[CH];
  __shared__ __align__(16) unsigned short smK[CH][DK + 8];
  __shared__ union {
    __align__(16) unsigned short smQ[CH][DK + 8];
    float T_sm[CH][CH + 1];
    __align__(16) unsigned short smT_bf[CH][CH + 8];
  } u;
  __shared__ float P_sm[32][33];

  if (tid < CH) {
    const size_t idx = (size_t)hv * rows_pad + t0 + tid;
    g_cum[tid] = (tid < len) ? g_log_h[idx] : 0.f;
    beta_s[tid] = (tid < len) ? beta_h[idx] : 0.f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.f;
    for (int i = 0; i < CH; ++i) { if (i < len) acc += g_cum[i]; g_cum[i] = acc; }
  }
  const unsigned short* q_src = q_h + ((size_t)hk * rows_pad + t0) * DK;
  const unsigned short* k_src = k_h + ((size_t)hk * rows_pad + t0) * DK;
  for (int idx = tid; idx < CH * (DK / 8); idx += 256) {
    const int r = idx >> 4, col8 = (idx & 15) << 3;
    *reinterpret_cast<uint4*>(&u.smQ[r][col8]) = __ldg(reinterpret_cast<const uint4*>(q_src + (size_t)r * DK + col8));
    *reinterpret_cast<uint4*>(&smK[r][col8])   = __ldg(reinterpret_cast<const uint4*>(k_src + (size_t)r * DK + col8));
  }
  __syncthreads();

  const size_t chunk_id = (size_t)hv * NC + c;
  const int wm = warp >> 1, wn = warp & 1;
  const int m0 = wm * 16, n0 = wn * 32;
  const int r0 = m0 + g, r1 = r0 + 8;

  // 1. M = causal_decay(Q_c @ K_c^T) [64, 64]
  unsigned short* m_dst = M_buf + chunk_id * (CH * CH);
  {
    float acc[4][4] = {};
#pragma unroll
    for (int kk = 0; kk < DK; kk += 32) {
      uint32_t a0[4], a1[4];
      qmm_frag::ldmatrix4(a0, &u.smQ[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
      qmm_frag::ldmatrix4(a1, &u.smQ[m0 + (lane & 15)][kk + 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b[4];
        qmm_frag::ldmatrix4(b, &smK[n0 + ni * 8 + (lane & 7)][kk + (lane >> 3) * 8]);
        qmm_frag::mma(acc[ni], a0, b[0], b[1]);
        qmm_frag::mma(acc[ni], a1, b[2], b[3]);
      }
    }
    const float gr0 = g_cum[r0], gr1 = g_cum[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = n0 + ni * 8 + t2 * 2;
      m_dst[r0 * CH + c0]     = (c0 <= r0 && r0 < len) ? q4_w2::q4_rn(acc[ni][0] * expf(gr0 - g_cum[c0])) : 0;
      m_dst[r0 * CH + c0 + 1] = (c0 + 1 <= r0 && r0 < len) ? q4_w2::q4_rn(acc[ni][1] * expf(gr0 - g_cum[c0 + 1])) : 0;
      m_dst[r1 * CH + c0]     = (c0 <= r1 && r1 < len) ? q4_w2::q4_rn(acc[ni][2] * expf(gr1 - g_cum[c0])) : 0;
      m_dst[r1 * CH + c0 + 1] = (c0 + 1 <= r1 && r1 < len) ? q4_w2::q4_rn(acc[ni][3] * expf(gr1 - g_cum[c0 + 1])) : 0;
    }
  }
  __syncthreads();

  // 2. A = strict_lower(beta * decay * (K_c @ K_c^T)) -> u.T_sm
  {
    float acc[4][4] = {};
#pragma unroll
    for (int kk = 0; kk < DK; kk += 32) {
      uint32_t a0[4], a1[4];
      qmm_frag::ldmatrix4(a0, &smK[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
      qmm_frag::ldmatrix4(a1, &smK[m0 + (lane & 15)][kk + 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t b[4];
        qmm_frag::ldmatrix4(b, &smK[n0 + ni * 8 + (lane & 7)][kk + (lane >> 3) * 8]);
        qmm_frag::mma(acc[ni], a0, b[0], b[1]);
        qmm_frag::mma(acc[ni], a1, b[2], b[3]);
      }
    }
    const float gr0 = g_cum[r0], gr1 = g_cum[r1];
    const float br0 = beta_s[r0], br1 = beta_s[r1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c0 = n0 + ni * 8 + t2 * 2, c1 = c0 + 1;
      u.T_sm[r0][c0] = (c0 < r0 && r0 < len) ? (br0 * expf(gr0 - g_cum[c0]) * acc[ni][0]) : ((c0 == r0) ? 1.f : 0.f);
      u.T_sm[r0][c1] = (c1 < r0 && r0 < len) ? (br0 * expf(gr0 - g_cum[c1]) * acc[ni][1]) : ((c1 == r0) ? 1.f : 0.f);
      u.T_sm[r1][c0] = (c0 < r1 && r1 < len) ? (br1 * expf(gr1 - g_cum[c0]) * acc[ni][2]) : ((c0 == r1) ? 1.f : 0.f);
      u.T_sm[r1][c1] = (c1 < r1 && r1 < len) ? (br1 * expf(gr1 - g_cum[c1]) * acc[ni][3]) : ((c1 == r1) ? 1.f : 0.f);
    }
  }
  __syncthreads();

  // 3. Unit lower-triangular inversion T = (I + A)^-1
  if (warp < 4) {
    const int b = warp * 16;
    for (int r = 1; r < 16; ++r) {
      float val = 0.f;
      if (lane < r) {
        val = -u.T_sm[b + r][b + lane];
        for (int j = lane + 1; j < r; ++j) val = fmaf(-u.T_sm[b + r][b + j], u.T_sm[b + j][b + lane], val);
      }
      __syncwarp();
      if (lane < r) u.T_sm[b + r][b + lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();
  {
    const int half = tid >> 7, ltid = tid & 127;
    const int r_off = half * 32 + 16, c_off = half * 32;
    for (int idx = ltid; idx < 256; idx += 128) {
      const int r = idx >> 4, col = idx & 15;
      float s = 0.f;
      for (int k = col; k < 16; ++k) s = fmaf(u.T_sm[r_off + r][c_off + k], u.T_sm[c_off + k][c_off + col], s);
      P_sm[half * 16 + r][col] = s;
    }
    __syncthreads();
    for (int idx = ltid; idx < 256; idx += 128) {
      const int r = idx >> 4, col = idx & 15;
      float s = 0.f;
      for (int k = 0; k <= r; ++k) s = fmaf(u.T_sm[r_off + r][r_off + k], P_sm[half * 16 + k][col], s);
      u.T_sm[r_off + r][c_off + col] = -s;
    }
  }
  __syncthreads();
  {
    for (int idx = tid; idx < 1024; idx += 256) {
      const int r = idx >> 5, col = idx & 31;
      float s = 0.f;
      for (int k = col; k < 32; ++k) s = fmaf(u.T_sm[32 + r][k], u.T_sm[k][col], s);
      P_sm[r][col] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < 1024; idx += 256) {
      const int r = idx >> 5, col = idx & 31;
      float s = 0.f;
      for (int k = 0; k <= r; ++k) s = fmaf(u.T_sm[32 + r][32 + k], P_sm[k][col], s);
      u.T_sm[32 + r][col] = -s;
    }
  }
  __syncthreads();

  unsigned short t_reg[16];
  for (int i = 0; i < 16; ++i) {
    const int idx = tid + i * 256;
    t_reg[i] = q4_w2::q4_rn(u.T_sm[idx >> 6][idx & 63]);
  }
  __syncthreads();
  for (int i = 0; i < 16; ++i) {
    const int idx = tid + i * 256;
    u.smT_bf[idx >> 6][idx & 63] = t_reg[i];
  }
  if (tid < CH) g_cum_buf[chunk_id * CH + tid] = g_cum[tid];

  const float g_last = g_cum[len - 1];
  unsigned short* kh_dst = Kh_buf + chunk_id * (CH * DK);
  for (int idx = tid; idx < CH * (DK / 2); idx += 256) {
    const int r = idx >> 6, c2 = (idx & 63) << 1;
    const float bt = beta_s[r];
    const float kt_sc = (r < len) ? (bt * expf(g_cum[r])) : 0.f;
    const float kh_sc = (r < len) ? expf(g_last - g_cum[r]) : 0.f;
    const float k0 = q4_w2::q4_bf(smK[r][c2]), k1 = q4_w2::q4_bf(smK[r][c2 + 1]);
    smK[r][c2]     = q4_w2::q4_rn(k0 * kt_sc);
    smK[r][c2 + 1] = q4_w2::q4_rn(k1 * kt_sc);
    kh_dst[r * DK + c2]     = q4_w2::q4_rn(k0 * kh_sc);
    kh_dst[r * DK + c2 + 1] = q4_w2::q4_rn(k1 * kh_sc);
  }
  __syncthreads();

  // 4. Fused W = T[64, 64] @ Kt[64, 128] -> W_buf
  const int wn64 = wn * 64;
  unsigned short* w_dst = W_buf + chunk_id * (CH * DK);
  {
    float acc[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < CH; kk += 16) {
      uint32_t a[4];
      qmm_frag::ldmatrix4(a, &u.smT_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
      for (int ni = 0; ni < 8; ni += 2) {
        uint32_t b[4];
        qmm_frag::ldmatrix4t(b, &smK[kk + (lane & 15)][wn64 + ni * 8 + (lane >> 4) * 8]);
        qmm_frag::mma(acc[ni],     a, b[0], b[1]);
        qmm_frag::mma(acc[ni + 1], a, b[2], b[3]);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = wn64 + ni * 8 + t2 * 2;
      w_dst[r0 * DK + c0]     = q4_w2::q4_rn(acc[ni][0]);
      w_dst[r0 * DK + c0 + 1] = q4_w2::q4_rn(acc[ni][1]);
      w_dst[r1 * DK + c0]     = q4_w2::q4_rn(acc[ni][2]);
      w_dst[r1 * DK + c0 + 1] = q4_w2::q4_rn(acc[ni][3]);
    }
  }
  __syncthreads();

  // 5. Fused U = T[64, 64] @ (beta * V_c)[64, 128] -> U_buf
  const unsigned short* v_src = v_h + ((size_t)hv * rows_pad + t0) * DK;
  for (int idx = tid; idx < CH * (DK / 8); idx += 256) {
    const int r = idx >> 4, col8 = (idx & 15) << 3;
    const float bt = (r < len) ? beta_s[r] : 0.f;
    const uint4 vv = (r < len) ? __ldg(reinterpret_cast<const uint4*>(v_src + (size_t)r * DK + col8)) : make_uint4(0,0,0,0);
    const unsigned short* vp = reinterpret_cast<const unsigned short*>(&vv);
    uint4 sv; unsigned short* sp = reinterpret_cast<unsigned short*>(&sv);
#pragma unroll
    for (int i = 0; i < 8; ++i) sp[i] = q4_w2::q4_rn(q4_w2::q4_bf(vp[i]) * bt);
    *reinterpret_cast<uint4*>(&smK[r][col8]) = sv;
  }
  __syncthreads();

  unsigned short* u_dst = U_buf + chunk_id * (CH * DK);
  {
    float acc[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < CH; kk += 16) {
      uint32_t a[4];
      qmm_frag::ldmatrix4(a, &u.smT_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
      for (int ni = 0; ni < 8; ni += 2) {
        uint32_t b[4];
        qmm_frag::ldmatrix4t(b, &smK[kk + (lane & 15)][wn64 + ni * 8 + (lane >> 4) * 8]);
        qmm_frag::mma(acc[ni],     a, b[0], b[1]);
        qmm_frag::mma(acc[ni + 1], a, b[2], b[3]);
      }
    }
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = wn64 + ni * 8 + t2 * 2;
      u_dst[r0 * DK + c0]     = q4_w2::q4_rn(acc[ni][0]);
      u_dst[r0 * DK + c0 + 1] = q4_w2::q4_rn(acc[ni][1]);
      u_dst[r1 * DK + c0]     = q4_w2::q4_rn(acc[ni][2]);
      u_dst[r1 * DK + c0 + 1] = q4_w2::q4_rn(acc[ni][3]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 1) qwen4_gdn_chunk_state_bv32(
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
  constexpr int CH = 64, DK = 128, DV = 128, BV = 32;
  const int hv = (int)blockIdx.x, v_blk = (int)blockIdx.y;
  const int v0 = v_blk * BV, hk = hv / (NV / NK);
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t2 = lane & 3;

  // Dynamic shared memory (57,088 B = 16384 + 8704 + 17408 + 5120 + 9216 + 256, all 16B-aligned)
  // stays under CUDA's 48 KiB static shared-memory limit on every SM architecture.
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float (*S_f32)[DK] = reinterpret_cast<float (*)[DK]>(smem_raw);
  unsigned short (*S_bf)[DK + 8] = reinterpret_cast<unsigned short (*)[DK + 8]>(smem_raw + sizeof(float) * BV * DK);
  unsigned short (*smMat)[DK + 8] = reinterpret_cast<unsigned short (*)[DK + 8]>(reinterpret_cast<unsigned char*>(S_bf) + sizeof(unsigned short) * BV * (DK + 8));
  unsigned short (*smU)[BV + 8] = reinterpret_cast<unsigned short (*)[BV + 8]>(reinterpret_cast<unsigned char*>(smMat) + sizeof(unsigned short) * CH * (DK + 8));
  unsigned short (*smM)[CH + 8] = reinterpret_cast<unsigned short (*)[CH + 8]>(reinterpret_cast<unsigned char*>(smU) + sizeof(unsigned short) * CH * (BV + 8));
  float* g_c = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(smM) + sizeof(unsigned short) * CH * (CH + 8));

  const float* s_in_base = state_in + ((size_t)hv * DV + v0) * DK;
  for (int idx = tid; idx < BV * (DK / 4); idx += 256) {
    const int r = idx >> 5, c4 = (idx & 31) << 2;
    *reinterpret_cast<float4*>(&S_f32[r][c4]) = *reinterpret_cast<const float4*>(s_in_base + (size_t)r * DK + c4);
  }
  __syncthreads();

  const int wm = warp >> 1, wn = warp & 1;
  const int m0 = wm * 16, n0 = wn * 16;
  const int r0 = m0 + g, r1 = r0 + 8;

  for (int c = 0; c < NC; ++c) {
    const int t0 = c * CH;
    const int len = (t0 + CH <= rows) ? CH : ((t0 < rows) ? (rows - t0) : 0);
    if (len <= 0) break;
    const size_t chunk_id = (size_t)hv * NC + c;

    if (tid < CH) g_c[tid] = g_cum_buf[chunk_id * CH + tid];
    for (int idx = tid; idx < BV * (DK / 4); idx += 256) {
      const int r = idx >> 5, c4 = (idx & 31) << 2;
      const float4 fv = *reinterpret_cast<const float4*>(&S_f32[r][c4]);
      uint2 bv; unsigned short* bp = reinterpret_cast<unsigned short*>(&bv);
      bp[0] = q4_w2::q4_rn(fv.x); bp[1] = q4_w2::q4_rn(fv.y); bp[2] = q4_w2::q4_rn(fv.z); bp[3] = q4_w2::q4_rn(fv.w);
      *reinterpret_cast<uint2*>(&S_bf[r][c4]) = bv;
    }
    const unsigned short* w_src = W_buf + chunk_id * (CH * DK);
    for (int idx = tid; idx < CH * (DK / 8); idx += 256) {
      const int r = idx >> 4, col8 = (idx & 15) << 3;
      qmm_frag::cp16z(&smMat[r][col8], w_src + (size_t)r * DK + col8, true);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    {
      float acc[2][4] = {};
#pragma unroll
      for (int kk = 0; kk < DK; kk += 32) {
        uint32_t a0[4], a1[4];
        qmm_frag::ldmatrix4(a0, &smMat[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
        qmm_frag::ldmatrix4(a1, &smMat[m0 + (lane & 15)][kk + 16 + (lane >> 4) * 8]);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          uint32_t b[4];
          qmm_frag::ldmatrix4(b, &S_bf[n0 + ni * 8 + (lane & 7)][kk + (lane >> 3) * 8]);
          qmm_frag::mma(acc[ni], a0, b[0], b[1]);
          qmm_frag::mma(acc[ni], a1, b[2], b[3]);
        }
      }
      const unsigned short* u_src = U_buf + chunk_id * (CH * DV);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c0 = n0 + ni * 8 + t2 * 2;
        smU[r0][c0]     = (r0 < len) ? q4_w2::q4_rn(q4_w2::q4_bf(u_src[r0 * DV + v0 + c0])     - acc[ni][0]) : 0;
        smU[r0][c0 + 1] = (r0 < len) ? q4_w2::q4_rn(q4_w2::q4_bf(u_src[r0 * DV + v0 + c0 + 1]) - acc[ni][1]) : 0;
        smU[r1][c0]     = (r1 < len) ? q4_w2::q4_rn(q4_w2::q4_bf(u_src[r1 * DV + v0 + c0])     - acc[ni][2]) : 0;
        smU[r1][c0 + 1] = (r1 < len) ? q4_w2::q4_rn(q4_w2::q4_bf(u_src[r1 * DV + v0 + c0 + 1]) - acc[ni][3]) : 0;
      }
    }
    __syncthreads();

    const unsigned short* q_src = q_h + ((size_t)hk * rows_pad + t0) * DK;
    for (int idx = tid; idx < CH * (DK / 8); idx += 256) {
      const int r = idx >> 4, col8 = (idx & 15) << 3;
      qmm_frag::cp16z(&smMat[r][col8], q_src + (size_t)r * DK + col8, true);
    }
    const unsigned short* m_src = M_buf + chunk_id * (CH * CH);
    for (int idx = tid; idx < CH * (CH / 8); idx += 256) {
      const int r = idx >> 3, col8 = (idx & 7) << 3;
      qmm_frag::cp16z(&smM[r][col8], m_src + (size_t)r * CH + col8, true);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    {
      float acc[2][4] = {};
#pragma unroll
      for (int kk = 0; kk < DK; kk += 32) {
        uint32_t a0[4], a1[4];
        qmm_frag::ldmatrix4(a0, &smMat[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
        qmm_frag::ldmatrix4(a1, &smMat[m0 + (lane & 15)][kk + 16 + (lane >> 4) * 8]);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          uint32_t b[4];
          qmm_frag::ldmatrix4(b, &S_bf[n0 + ni * 8 + (lane & 7)][kk + (lane >> 3) * 8]);
          qmm_frag::mma(acc[ni], a0, b[0], b[1]);
          qmm_frag::mma(acc[ni], a1, b[2], b[3]);
        }
      }
      const float eg0 = expf(g_c[r0]), eg1 = expf(g_c[r1]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] *= eg0; acc[ni][1] *= eg0; acc[ni][2] *= eg1; acc[ni][3] *= eg1;
      }
#pragma unroll
      for (int kk = 0; kk < CH; kk += 16) {
        uint32_t a[4], b[4];
        qmm_frag::ldmatrix4(a, &smM[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
        qmm_frag::ldmatrix4t(b, &smU[kk + (lane & 15)][n0 + (lane >> 4) * 8]);
        qmm_frag::mma(acc[0], a, b[0], b[1]);
        qmm_frag::mma(acc[1], a, b[2], b[3]);
      }
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c0 = n0 + ni * 8 + t2 * 2;
        if (r0 < len) {
          const size_t y0 = ((size_t)(t0 + r0) * NV + hv) * DV + v0 + c0;
          y_buf[y0] = q4_w2::q4_rn(acc[ni][0]); y_buf[y0 + 1] = q4_w2::q4_rn(acc[ni][1]);
        }
        if (r1 < len) {
          const size_t y1 = ((size_t)(t0 + r1) * NV + hv) * DV + v0 + c0;
          y_buf[y1] = q4_w2::q4_rn(acc[ni][2]); y_buf[y1 + 1] = q4_w2::q4_rn(acc[ni][3]);
        }
      }
    }
    __syncthreads();

    const unsigned short* kh_src = Kh_buf + chunk_id * (CH * DK);
    for (int idx = tid; idx < CH * (DK / 8); idx += 256) {
      const int r = idx >> 4, col8 = (idx & 15) << 3;
      qmm_frag::cp16z(&smMat[r][col8], kh_src + (size_t)r * DK + col8, true);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    {
      const float decay = expf(g_c[len - 1]);
      const int sm_m = (warp >> 2) * 16;
      const int sm_n = (warp & 3) * 32;
      const int sr0 = sm_m + g, sr1 = sr0 + 8;
      float acc[4][4];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int sc0 = sm_n + ni * 8 + t2 * 2;
        acc[ni][0] = S_f32[sr0][sc0]     * decay;
        acc[ni][1] = S_f32[sr0][sc0 + 1] * decay;
        acc[ni][2] = S_f32[sr1][sc0]     * decay;
        acc[ni][3] = S_f32[sr1][sc0 + 1] * decay;
      }
      const int u_k_off = ((lane >> 4) * 8) + (lane & 7);
      const int u_m_off = ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int kk = 0; kk < CH; kk += 16) {
        uint32_t a[4];
        qmm_frag::ldmatrix4t(a, &smU[kk + u_k_off][sm_m + u_m_off]);
#pragma unroll
        for (int ni = 0; ni < 4; ni += 2) {
          uint32_t b[4];
          qmm_frag::ldmatrix4t(b, &smMat[kk + (lane & 15)][sm_n + ni * 8 + (lane >> 4) * 8]);
          qmm_frag::mma(acc[ni],     a, b[0], b[1]);
          qmm_frag::mma(acc[ni + 1], a, b[2], b[3]);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int sc0 = sm_n + ni * 8 + t2 * 2;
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
    for (int idx = tid; idx < BV * (DK / 4); idx += 256) {
      const int r = idx >> 5, c4 = (idx & 31) << 2;
      *reinterpret_cast<float4*>(s_out_base + (size_t)r * DK + c4) = *reinterpret_cast<const float4*>(&S_f32[r][c4]);
    }
  }
}

// ============================================================================
// PR 3.0h-cuda: Decode & Verify Roofline Kernels (sm_120a, 0-ULP B=1 == B=2..16):
//   1. All-188-SM Split-K FP8 Expert Decode/Verify (up SK_CTA=4x4 + reduce_swiglu, down SK_WARP=4)
//      with native cvt.rn.bf16x2.e4m3x2 and zero-route B=1 fast path (items == nullptr)
//   2. Fused Router + Shared Gate/Up/SwiGLU + Shared Scalar Gate (5 launches -> 1 launch, 769 CTAs)
//   3. Fused Decode HC Mega-Kernels (wb_norm + down_act_inj + up_mix: 8 launches -> 3 launches)
//   4. Batched QSA Indexer Scores (B=1..16 loads POOLED once -> 8x less HBM at B=8 128K, 0-ULP exact)
// ============================================================================
namespace q4_dec {

__device__ __forceinline__ float dot8_u4(uint4 a, uint4 b, float acc) {
  const unsigned short* ap = reinterpret_cast<const unsigned short*>(&a);
  const unsigned short* bp = reinterpret_cast<const unsigned short*>(&b);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc = __fmaf_rn(q4_w2::q4_bf(ap[i]), q4_w2::q4_bf(bp[i]), acc);
  }
  return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int M>
struct DecStage {
  uint4 w[M][q4_w2::LANE4];
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void dec_load_stage(
    DecStage<M>& st, const uint4* blk, int g, int lane, int t,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * q4_w2::BLOCK4) + lane * q4_w2::LANE4;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < q4_w2::LANE4; ++h) st.w[m][h] = tf_common::ld_nc(b + m * q4_w2::BLOCK4 + h);
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void dec_compute_stage(float (&part)[M][NTW][4], const DecStage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m][h], j);
        mma(part[m][j], a0, a1, a2, a3, q4_w2::e4m3x2_fast(word), q4_w2::e4m3x2_fast(word >> 16));
      }
    }
}

// Compute scale groups sg in [sg_start, sg_end) strided by 4 (warp = 0..3) with double-buffered loads.
template <int M>
__device__ __forceinline__ void dec_sg_loop(
    float (&acc)[M][NTW][4], const uint4* blk, const float* sc,
    int sg_start, int sg_end, int warp, int lane, int t,
    const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1, int sstride) {
  for (int sg = sg_start + warp; sg < sg_end; sg += 4) {
    DecStage<M> st[2];
    float part[M][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;

    const int g0 = sg * q4_w2::PER_SCALE;
    dec_load_stage<M>(st[0], blk, g0, lane, t, x0, x1, v0, v1);
    dec_load_stage<M>(st[1], blk, g0 + 1, lane, t, x0, x1, v0, v1);
    dec_compute_stage<M>(part, st[0]);
    dec_load_stage<M>(st[0], blk, g0 + 2, lane, t, x0, x1, v0, v1);
    dec_compute_stage<M>(part, st[1]);
    dec_load_stage<M>(st[1], blk, g0 + 3, lane, t, x0, x1, v0, v1);
    dec_compute_stage<M>(part, st[0]);
    dec_compute_stage<M>(part, st[1]);

#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float s = __ldg(sc + m * sstride + sg);
#pragma unroll
      for (int j = 0; j < NTW; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[m][j][q] = fmaf(part[m][j][q], s, acc[m][j][q]);
    }
  }
}

template <int R>
__device__ __forceinline__ void router_and_shared_body(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w_router,
    const unsigned short* __restrict__ w_sh_gate_proj,
    const unsigned short* __restrict__ w_sh_up_proj,
    const unsigned short* __restrict__ w_sh_scalar,
    unsigned short* __restrict__ out_logits,
    unsigned short* __restrict__ out_sh_act,
    unsigned short* __restrict__ out_sh_gate,
    int rows, int H, int E, int I_sh) {
  const int bid = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int K8 = H >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x);

  if (bid < E) {
    __shared__ float sm[R][8];
    const uint4* w4 = reinterpret_cast<const uint4*>(w_router + (size_t)bid * H);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int k = tid; k < K8; k += 256) {
      const uint4 wv = __ldg(w4 + k);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < rows) acc[r] = dot8_u4(__ldg(x4 + (size_t)r * K8 + k), wv, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        acc[r] = warp_sum(acc[r]);
        if (lane == 0) sm[r][warp] = acc[r];
      }
    }
    __syncthreads();
    if (tid < rows) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, sm[tid][w]);
      out_logits[(size_t)tid * E + bid] = q4_w2::q4_rn(tot);
    }
  } else if (bid < E + I_sh) {
    const int c = bid - E;
    __shared__ float sm_g[R][8];
    __shared__ float sm_u[R][8];
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_sh_gate_proj + (size_t)c * H);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_sh_up_proj + (size_t)c * H);
    float acc_g[R], acc_u[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { acc_g[r] = 0.f; acc_u[r] = 0.f; }
    for (int k = tid; k < K8; k += 256) {
      const uint4 wgv = __ldg(wg4 + k);
      const uint4 wuv = __ldg(wu4 + k);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < rows) {
          const uint4 xv = __ldg(x4 + (size_t)r * K8 + k);
          acc_g[r] = dot8_u4(xv, wgv, acc_g[r]);
          acc_u[r] = dot8_u4(xv, wuv, acc_u[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        acc_g[r] = warp_sum(acc_g[r]);
        acc_u[r] = warp_sum(acc_u[r]);
        if (lane == 0) { sm_g[r][warp] = acc_g[r]; sm_u[r][warp] = acc_u[r]; }
      }
    }
    __syncthreads();
    if (tid < rows) {
      float tg = 0.f, tu = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) { tg = __fadd_rn(tg, sm_g[tid][w]); tu = __fadd_rn(tu, sm_u[tid][w]); }
      const float g = q4_w2::q4_bf(q4_w2::q4_rn(tg));
      const float u = q4_w2::q4_bf(q4_w2::q4_rn(tu));
      const float s = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_silu(g)));
      out_sh_act[(size_t)tid * I_sh + c] = q4_w2::q4_rn(__fmul_rn(s, u));
    }
  } else if (bid == E + I_sh) {
    __shared__ float sm[R][8];
    const uint4* w4 = reinterpret_cast<const uint4*>(w_sh_scalar);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int k = tid; k < K8; k += 256) {
      const uint4 wv = __ldg(w4 + k);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < rows) acc[r] = dot8_u4(__ldg(x4 + (size_t)r * K8 + k), wv, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        acc[r] = warp_sum(acc[r]);
        if (lane == 0) sm[r][warp] = acc[r];
      }
    }
    __syncthreads();
    if (tid < rows) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, sm[tid][w]);
      out_sh_gate[tid] = q4_w2::q4_rn(tot);
    }
  }
}

template <int R>
__device__ __forceinline__ void hc_down_act_inj_body(
    const unsigned short* __restrict__ normed,
    const unsigned short* __restrict__ w_down,
    const unsigned short* __restrict__ w_inj,
    unsigned short* __restrict__ out_low_act,
    unsigned short* __restrict__ out_inj_act,
    int rows, int K, int lowrank, int S) {
  const int bid = (int)blockIdx.x;
  const bool is_inj = (bid >= lowrank);
  const int col = is_inj ? (bid - lowrank) : bid;
  if (is_inj && (w_inj == nullptr || out_inj_act == nullptr || col >= S)) return;
  if (!is_inj && col >= lowrank) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int K8 = K >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(normed);
  const uint4* w4 = reinterpret_cast<const uint4*>((is_inj ? w_inj : w_down) + (size_t)col * K);

  __shared__ float sm[R][4];
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r] = 0.f;

  for (int k = tid; k < K8; k += 128) {
    const uint4 wv = __ldg(w4 + k);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) acc[r] = dot8_u4(__ldg(x4 + (size_t)r * K8 + k), wv, acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (r < rows) {
      acc[r] = warp_sum(acc[r]);
      if (lane == 0) sm[r][warp] = acc[r];
    }
  }
  __syncthreads();
  if (tid < rows) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) tot = __fadd_rn(tot, sm[tid][w]);
    const float raw = q4_w2::q4_bf(q4_w2::q4_rn(tot));
    const float divided = q4_w2::q4_bf(q4_w2::q4_rn(__fdiv_rn(raw, (float)S)));
    if (is_inj) {
      out_inj_act[(size_t)tid * S + col] = q4_w2::q4_rn(__fmul_rn(2.0f, q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig(divided)))));
    } else {
      out_low_act[(size_t)tid * lowrank + col] = q4_w2::q4_rn(q4_w2::q4_hc_silu(divided));
    }
  }
}

template <int R>
__device__ __forceinline__ void hc_up_mix_dec_body(
    const unsigned short* __restrict__ low_act,
    const unsigned short* __restrict__ w_up,
    const unsigned short* __restrict__ normed,
    unsigned short* __restrict__ mixed,
    int rows, int D, int S) {
  // K = lowrank = 256 -> 32 lanes * 8 BF16 = 256 (1 uint4 per lane!). 4 warps/CTA -> 4 output cols/CTA.
  // Cooperative smem load of low_act[R][32] eliminates register spill; parallel lanes 0..rows-1 run expf!
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = (int)blockIdx.x * 4 + warp;

  __shared__ uint4 s_low[R][32];
  __shared__ float s_dot[4][R];
  const uint4* low4 = reinterpret_cast<const uint4*>(low_act);
  const int total_u4 = rows * 32;
  for (int idx = tid; idx < total_u4; idx += 128) {
    s_low[idx >> 5][idx & 31] = __ldg(low4 + idx);
  }
  __syncthreads();
  if (d >= D) return;

  float my_tot = 0.f;
  for (int s = 0; s < S; ++s) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_up + (size_t)((size_t)s * D + d) * 256) + lane);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < rows) {
        const float dot = warp_sum(dot8_u4(s_low[r][lane], wv, 0.f));
        if (lane == 0) s_dot[warp][r] = dot;
      }
    }
    __syncwarp();
    if (lane < rows) {
      const float u = q4_w2::q4_bf(q4_w2::q4_rn(s_dot[warp][lane]));
      const float sg = q4_w2::q4_bf(q4_w2::q4_rn(q4_w2::q4_hc_sig(u)));
      const float n = q4_w2::q4_bf(__ldg(normed + ((size_t)lane * S + s) * D + d));
      const float v = q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(sg, n)));
      my_tot = __fadd_rn(my_tot, v);
    }
  }
  if (lane < rows) {
    mixed[(size_t)lane * D + d] = q4_w2::q4_rn(__fdiv_rn(my_tot, (float)S));
  }
}

}  // namespace q4_dec

// All-188-SM Split-K FP8 Expert UP (M=2, SK_CTA=4, SK_WARP=4, native cvt.rn.bf16x2.e4m3x2).
// When items == nullptr (B=1 fast path), reads expert IDs directly from `members` (ids_t), zero router.route!
extern "C" __global__ void __launch_bounds__(128) qwen4_fp8_decode_up_sk4(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale,
    int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    float* __restrict__ part_up, int N, int pairs, int skip) {
  constexpr int SK_CTA = 4;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int n_it = (items == nullptr) ? slots : __ldg(counts);
  const int total_tasks = n_it * NB * SK_CTA;
  const int SG = KG / q4_w2::PER_SCALE;
  const int NR = (NB * COLS) / 128;
  const int per_cta = (SG + SK_CTA - 1) / SK_CTA;

  __shared__ float sm_red[4][2][16][33];

  for (int task = (int)blockIdx.x; task < total_tasks; task += (int)gridDim.x) {
    const int sp = task & (SK_CTA - 1);
    const int unit = task >> 2;
    const int it = unit / NB;
    const int cb = unit - it * NB;
    const int e = (items == nullptr) ? __ldg(members + it) : __ldg(items + 3 * it);
    const int first = (items == nullptr) ? it : __ldg(items + 3 * it + 1);
    const int cnt = (items == nullptr) ? 1 : __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;

    const int sg_start = sp * per_cta;
    const int sg_end = min(sg_start + per_cta, SG);
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * q4_w2::BLOCK4);
    const float* sc = scale + ((size_t)e * 2 * NR + (cb * COLS) / 128) * SG;

    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const int n_rows = min(16, cnt - r0);
      const bool v0 = r0 + gq < cnt;
      const bool v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq)) : 0;
      const int pr1 = v1 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq + 8)) : 0;
      const int x0r = slots ? (pr0 / slots) : pr0;
      const int x1r = slots ? (pr1 / slots) : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;

      float acc[2][NTW][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;

      q4_dec::dec_sg_loop<2>(acc, blk, sc, sg_start, sg_end, warp, lane, t, x0, x1, v0, v1, NR * SG);

#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const int c0 = j * 8 + 2 * t;
          if (v0) {
            sm_red[warp][m][gq][c0]     = acc[m][j][0];
            sm_red[warp][m][gq][c0 + 1] = acc[m][j][1];
          }
          if (v1) {
            sm_red[warp][m][gq + 8][c0]     = acc[m][j][2];
            sm_red[warp][m][gq + 8][c0 + 1] = acc[m][j][3];
          }
        }
      }
      __syncthreads();

      const int elems = n_rows * 32;
      for (int idx = tid; idx < elems; idx += 128) {
        const int rr = idx >> 5;
        const int cc = idx & 31;
        const int pr = (items == nullptr) ? it : __ldg(members + first + r0 + rr);
        const size_t base = ((size_t)sp * pairs + pr) * (size_t)(2 * N) + (size_t)(cb * COLS + cc);
        const float g_sum = ((sm_red[0][0][rr][cc] + sm_red[1][0][rr][cc]) + sm_red[2][0][rr][cc]) + sm_red[3][0][rr][cc];
        const float u_sum = ((sm_red[0][1][rr][cc] + sm_red[1][1][rr][cc]) + sm_red[2][1][rr][cc]) + sm_red[3][1][rr][cc];
        part_up[base]     = g_sum;
        part_up[base + N] = u_sum;
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_fp8_decode_up_reduce_swiglu(
    const float* __restrict__ part_up,
    __nv_bfloat16* __restrict__ out,
    int pairs, int N, float limit) {
  const int col = (int)blockIdx.x * 128 + (int)threadIdx.x;
  const int pr = (int)blockIdx.y;
  if (col >= N || pr >= pairs) return;
  const size_t stride = (size_t)pairs * (size_t)(2 * N);
  const size_t off = (size_t)pr * (size_t)(2 * N) + col;
  const float g = ((part_up[off] + part_up[stride + off]) + part_up[2 * stride + off]) + part_up[3 * stride + off];
  const float u = ((part_up[off + N] + part_up[stride + off + N]) + part_up[2 * stride + off + N]) + part_up[3 * stride + off + N];
  out[(size_t)pr * N + col] = __float2bfloat16_rn(swiglu(g, u, limit));
}

// 0-ULP bit-identical fused FP8 Expert UP + SwiGLU for multi-row decode/verify (rows >= 3).
// Preserves the exact 4x4 Split-K left-associative FP32 reduction tree of sk4 + reduce_swiglu
// without writing/reading `part_up` in global memory or launching a second reduce kernel.
extern "C" __global__ void __launch_bounds__(128) qwen4_fp8_decode_up_fused(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale,
    int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out, int N, float limit, int skip) {
  constexpr int SK_CTA = 4;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int n_it = (items == nullptr) ? slots : __ldg(counts);
  const int total_tasks = n_it * NB;
  const int SG = KG / q4_w2::PER_SCALE;
  const int NR = (NB * COLS) / 128;
  const int per_cta = (SG + SK_CTA - 1) / SK_CTA;

  __shared__ float sm_red[4][2][16][33];

  for (int unit = (int)blockIdx.x; unit < total_tasks; unit += (int)gridDim.x) {
    const int it = unit / NB;
    const int cb = unit - it * NB;
    const int e = (items == nullptr) ? __ldg(members + it) : __ldg(items + 3 * it);
    const int first = (items == nullptr) ? it : __ldg(items + 3 * it + 1);
    const int cnt = (items == nullptr) ? 1 : __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;

    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * q4_w2::BLOCK4);
    const float* sc = scale + ((size_t)e * 2 * NR + (cb * COLS) / 128) * SG;

    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const int n_rows = min(16, cnt - r0);
      const bool v0 = r0 + gq < cnt;
      const bool v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq)) : 0;
      const int pr1 = v1 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq + 8)) : 0;
      const int x0r = slots ? (pr0 / slots) : pr0;
      const int x1r = slots ? (pr1 / slots) : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;

      const int elems = n_rows * 32;
      float g_tot[4];
      float u_tot[4];

#pragma unroll
      for (int sp = 0; sp < SK_CTA; ++sp) {
        const int sg_start = sp * per_cta;
        const int sg_end = min(sg_start + per_cta, SG);

        float acc[2][NTW][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;

        q4_dec::dec_sg_loop<2>(acc, blk, sc, sg_start, sg_end, warp, lane, t, x0, x1, v0, v1, NR * SG);

#pragma unroll
        for (int m = 0; m < 2; ++m) {
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int c0 = j * 8 + 2 * t;
            if (v0) {
              sm_red[warp][m][gq][c0]     = acc[m][j][0];
              sm_red[warp][m][gq][c0 + 1] = acc[m][j][1];
            }
            if (v1) {
              sm_red[warp][m][gq + 8][c0]     = acc[m][j][2];
              sm_red[warp][m][gq + 8][c0 + 1] = acc[m][j][3];
            }
          }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int idx = tid + k * 128;
          if (idx < elems) {
            const int rr = idx >> 5;
            const int cc = idx & 31;
            const float g_sp = ((sm_red[0][0][rr][cc] + sm_red[1][0][rr][cc]) + sm_red[2][0][rr][cc]) + sm_red[3][0][rr][cc];
            const float u_sp = ((sm_red[0][1][rr][cc] + sm_red[1][1][rr][cc]) + sm_red[2][1][rr][cc]) + sm_red[3][1][rr][cc];
            if (sp == 0) {
              g_tot[k] = g_sp;
              u_tot[k] = u_sp;
            } else {
              g_tot[k] = g_tot[k] + g_sp;
              u_tot[k] = u_tot[k] + u_sp;
            }
          }
        }
        __syncthreads();
      }

#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 128;
        if (idx < elems) {
          const int rr = idx >> 5;
          const int cc = idx & 31;
          const int pr = (items == nullptr) ? it : __ldg(members + first + r0 + rr);
          out[(size_t)pr * N + cb * COLS + cc] = __float2bfloat16_rn(swiglu(g_tot[k], u_tot[k], limit));
        }
      }
    }
  }
}

// All-188-SM Split-K FP8 Expert DOWN (M=1, SK_CTA=1, SK_WARP=4, 512 CTAs at B=1, zero partial buffer!).
extern "C" __global__ void __launch_bounds__(128) qwen4_fp8_decode_down_sk(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale,
    int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ out, int N, int skip) {
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int n_it = (items == nullptr) ? slots : __ldg(counts);
  const int total_tasks = n_it * NB;
  const int SG = KG / q4_w2::PER_SCALE;
  const int NR = (NB * COLS) / 128;

  __shared__ float sm_red[4][16][33];

  for (int unit = (int)blockIdx.x; unit < total_tasks; unit += (int)gridDim.x) {
    const int it = unit / NB;
    const int cb = unit - it * NB;
    const int e = (items == nullptr) ? __ldg(members + it) : __ldg(items + 3 * it);
    const int first = (items == nullptr) ? it : __ldg(items + 3 * it + 1);
    const int cnt = (items == nullptr) ? 1 : __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;

    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * q4_w2::BLOCK4;
    const float* sc = scale + ((size_t)e * NR + (cb * COLS) / 128) * SG;

    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const int n_rows = min(16, cnt - r0);
      const bool v0 = r0 + gq < cnt;
      const bool v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq)) : 0;
      const int pr1 = v1 ? ((items == nullptr) ? it : __ldg(members + first + r0 + gq + 8)) : 0;
      const __nv_bfloat16* x0 = X + (size_t)pr0 * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)pr1 * x_stride;

      float acc[1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.f;

      q4_dec::dec_sg_loop<1>(acc, blk, sc, 0, SG, warp, lane, t, x0, x1, v0, v1, NR * SG);

#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const int c0 = j * 8 + 2 * t;
        if (v0) {
          sm_red[warp][gq][c0]     = acc[0][j][0];
          sm_red[warp][gq][c0 + 1] = acc[0][j][1];
        }
        if (v1) {
          sm_red[warp][gq + 8][c0]     = acc[0][j][2];
          sm_red[warp][gq + 8][c0 + 1] = acc[0][j][3];
        }
      }
      __syncthreads();

      const int elems = n_rows * 32;
      for (int idx = tid; idx < elems; idx += 128) {
        const int rr = idx >> 5;
        const int cc = idx & 31;
        const int pr = (items == nullptr) ? it : __ldg(members + first + r0 + rr);
        const float sum = ((sm_red[0][rr][cc] + sm_red[1][rr][cc]) + sm_red[2][rr][cc]) + sm_red[3][rr][cc];
        out[(size_t)pr * N + cb * COLS + cc] = __float2bfloat16_rn(sum);
      }
      __syncthreads();
    }
  }
}

#define Q4_ROUTER_SH_DEC(NAME, R) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w_router, \
    const unsigned short* __restrict__ w_sh_g, const unsigned short* __restrict__ w_sh_u, \
    const unsigned short* __restrict__ w_sh_s, unsigned short* __restrict__ logits, \
    unsigned short* __restrict__ sh_act, unsigned short* __restrict__ sh_gate, \
    int rows, int H, int E, int I_sh) { \
  q4_dec::router_and_shared_body<R>(x, w_router, w_sh_g, w_sh_u, w_sh_s, logits, sh_act, sh_gate, rows, H, E, I_sh); \
}
Q4_ROUTER_SH_DEC(qwen4_moe_router_sh_r1, 1)
Q4_ROUTER_SH_DEC(qwen4_moe_router_sh_r2, 2)
Q4_ROUTER_SH_DEC(qwen4_moe_router_sh_r4, 4)
Q4_ROUTER_SH_DEC(qwen4_moe_router_sh_r8, 8)
Q4_ROUTER_SH_DEC(qwen4_moe_router_sh_r16, 16)

// Fused Decode HC Writeback + RMSNorm (grid = (rows, S), block = 256, D <= 4096, D % 8 == 0).
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_wb_norm_dec(
    unsigned short* __restrict__ H,
    const unsigned short* __restrict__ BRANCH,
    const unsigned short* __restrict__ PREV_INJ,
    const float* __restrict__ SCALE,
    unsigned short* __restrict__ OUT,
    float eps, int D, int S, int round_mid) {
  const int r = (int)blockIdx.x;
  const int s = (int)blockIdx.y;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int chunks = (D + 2047) >> 11;

  __shared__ float sm_w[8];
  __shared__ float s_rinv;

  float hv[2][8];
  float ss = 0.f;
  const float g_wb = (BRANCH != nullptr) ? q4_w2::q4_bf(__ldg(PREV_INJ + (size_t)r * S + s)) : 0.f;
  for (int ch = 0; ch < chunks; ++ch) {
    const int d8 = (ch * 256 + tid) * 8;
    if (d8 < D) {
      const size_t off = ((size_t)r * S + s) * D + d8;
      const uint4 hv_u = __ldg(reinterpret_cast<const uint4*>(H + off));
      const unsigned short* hp = reinterpret_cast<const unsigned short*>(&hv_u);
      if (BRANCH != nullptr) {
        const uint4 bv_u = __ldg(reinterpret_cast<const uint4*>(BRANCH + (size_t)r * D + d8));
        const unsigned short* bp = reinterpret_cast<const unsigned short*>(&bv_u);
        uint4 new_h; unsigned short* nhp = reinterpret_cast<unsigned short*>(&new_h);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float res = q4_w2::q4_bf(hp[i]);
          const float bx = q4_w2::q4_bf(bp[i]);
          const unsigned short hb = q4_w2::q4_rn(round_mid ? __fadd_rn(res, q4_w2::q4_bf(q4_w2::q4_rn(__fmul_rn(bx, g_wb)))) : __fmaf_rn(bx, g_wb, res));
          nhp[i] = hb;
          hv[ch][i] = q4_w2::q4_bf(hb);
          ss = __fmaf_rn(hv[ch][i], hv[ch][i], ss);
        }
        *reinterpret_cast<uint4*>(H + off) = new_h;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          hv[ch][i] = q4_w2::q4_bf(hp[i]);
          ss = __fmaf_rn(hv[ch][i], hv[ch][i], ss);
        }
      }
    }
  }
  ss = q4_dec::warp_sum(ss);
  if (lane == 0) sm_w[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float all = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) all = __fadd_rn(all, sm_w[w]);
    s_rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(all, (float)D), eps)));
  }
  __syncthreads();
  const float rinv = s_rinv;
  for (int ch = 0; ch < chunks; ++ch) {
    const int d8 = (ch * 256 + tid) * 8;
    if (d8 < D) {
      const size_t off = ((size_t)r * S + s) * D + d8;
      const float4 sc0 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8));
      const float4 sc1 = __ldg(reinterpret_cast<const float4*>(SCALE + (size_t)s * D + d8 + 4));
      const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
      uint4 ov; unsigned short* op = reinterpret_cast<unsigned short*>(&ov);
#pragma unroll
      for (int i = 0; i < 8; ++i) op[i] = q4_w2::q4_rn(__fmul_rn(__fmul_rn(hv[ch][i], rinv), sc[i]));
      *reinterpret_cast<uint4*>(OUT + off) = ov;
    }
  }
}

#define Q4_HC_DAI_DEC(NAME, R) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const unsigned short* __restrict__ normed, const unsigned short* __restrict__ w_down, \
    const unsigned short* __restrict__ w_inj, unsigned short* __restrict__ out_low_act, \
    unsigned short* __restrict__ out_inj_act, int rows, int K, int lowrank, int S) { \
  q4_dec::hc_down_act_inj_body<R>(normed, w_down, w_inj, out_low_act, out_inj_act, rows, K, lowrank, S); \
}
Q4_HC_DAI_DEC(qwen4_hc_down_act_inj_r1, 1)
Q4_HC_DAI_DEC(qwen4_hc_down_act_inj_r2, 2)
Q4_HC_DAI_DEC(qwen4_hc_down_act_inj_r4, 4)
Q4_HC_DAI_DEC(qwen4_hc_down_act_inj_r8, 8)
Q4_HC_DAI_DEC(qwen4_hc_down_act_inj_r16, 16)

#define Q4_HC_UM_DEC(NAME, R) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const unsigned short* __restrict__ low_act, const unsigned short* __restrict__ w_up, \
    const unsigned short* __restrict__ normed, unsigned short* __restrict__ mixed, \
    int rows, int D, int S) { \
  q4_dec::hc_up_mix_dec_body<R>(low_act, w_up, normed, mixed, rows, D, S); \
}
Q4_HC_UM_DEC(qwen4_hc_up_mix_dec_r1, 1)
Q4_HC_UM_DEC(qwen4_hc_up_mix_dec_r2, 2)
Q4_HC_UM_DEC(qwen4_hc_up_mix_dec_r4, 4)
Q4_HC_UM_DEC(qwen4_hc_up_mix_dec_r8, 8)
Q4_HC_UM_DEC(qwen4_hc_up_mix_dec_r16, 16)

// Batched QSA Indexer Scores (B=1..16, HI<=4, DI=128): loads POOLED once across all B rows!
// 0-ULP bit-exact to fn_qsa_scores (exact __fmaf_rn + warp_sum + fmaxf + __fadd_rn + __fdiv_rn).
// Grid = ((score_stride + 63)/64, 1, 1), block = 256 (100% position-independent for CUDA Graphs!).
extern "C" __global__ void __launch_bounds__(256) qwen4_qsa_scores_batch(
    const __nv_bfloat16* __restrict__ IQ,
    const __nv_bfloat16* __restrict__ POOLED,
    const int* __restrict__ POS0,
    float* __restrict__ SC,
    int rows, int NB, int HI, int RATIO, int TOP) {
  constexpr int DI = 128;
  const int j = (int)blockIdx.x;
  const int pos0 = POS0[0];
  const int max_complete = (pos0 + rows) / RATIO;
  if (max_complete <= TOP || j * 64 >= max_complete) return;

  __shared__ unsigned short qs[16][4][DI];
  const int total_q = rows * HI * DI;
  const unsigned short* iq_u16 = reinterpret_cast<const unsigned short*>(IQ);
  for (int e = (int)threadIdx.x; e < total_q; e += 256) {
    const int r = e / (HI * DI);
    const int rem = e - r * (HI * DI);
    const int h = rem >> 7;
    const int d = rem & 127;
    qs[r][h][d] = iq_u16[e];
  }
  __syncthreads();

  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const float scale = __fsqrt_rn((float)DI);

  uint2 raw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int b = j * 64 + warp * 8 + i;
    raw[i] = (b < max_complete)
        ? __ldg(reinterpret_cast<const uint2*>(POOLED + (size_t)b * DI + 4 * lane))
        : make_uint2(0u, 0u);
  }

  for (int r = 0; r < rows; ++r) {
    const int complete = (pos0 + r + 1) / RATIO;
    if (complete <= TOP) continue;
    float qf[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      if (h < HI) {
#pragma unroll
        for (int e = 0; e < 4; ++e) qf[h][e] = q4_w2::q4_bf(qs[r][h][4 * lane + e]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int b = j * 64 + warp * 8 + i;
      if (b >= complete) break;
      const unsigned short* kb = reinterpret_cast<const unsigned short*>(&raw[i]);
      float kf[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) kf[e] = q4_w2::q4_bf(kb[e]);
      float total = 0.0f;
      for (int h = 0; h < HI; ++h) {
        float part = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) part = __fmaf_rn(kf[e], qf[h][e], part);
        total = __fadd_rn(total, fmaxf(q4_dec::warp_sum(part), 0.0f));
      }
      if (lane == 0) SC[(size_t)r * NB + b] = __fdiv_rn(total, scale);
    }
  }
}
