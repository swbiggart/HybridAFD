// SPDX-License-Identifier: Apache-2.0
// Standalone HybridAFD CUDA MoE glue + D26 MiniMax-M3 paged KV attention kernels
// (Rule R-B clean: plain typed device pointers & dims only).
#include <cuda_bf16.h>
#include <stdint.h>
#include "minimax_m3.cuh"
#include "common/kv_pages.cuh"
#include "kv_paged_batch.cuh"

namespace {
__device__ __forceinline__ float afd_bf(const __nv_bfloat16 x) { return __bfloat162float(x); }
}

extern "C" __global__ void __launch_bounds__(256) tf_mm3_afd_pack_partial(
    const __nv_bfloat16* __restrict__ Y_ROUTED,
    const float* __restrict__ SY,
    float* __restrict__ OUT,
    int rows,
    int hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= hidden || r >= rows) return;
  OUT[((size_t)r * 2) * hidden + i] = Y_ROUTED ? afd_bf(Y_ROUTED[(size_t)r * hidden + i]) : 0.0f;
  OUT[((size_t)r * 2 + 1) * hidden + i] = SY[(size_t)r * hidden + i];
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_pack_route(
    const int* __restrict__ pi,
    const float* __restrict__ wi,
    uint32_t* __restrict__ io,
    float* __restrict__ wo,
    int rows,
    int topk) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * topk) return;
  const int src = (idx / topk) * (topk + 1) + (idx % topk);
  io[idx] = static_cast<uint32_t>(pi[src]);
  wo[idx] = wi[src];
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_src_rows(
    int* __restrict__ src,
    int rows,
    int topk) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * topk) src[idx] = idx / topk;
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_combine_routed_f32(
    const float* __restrict__ y_f32,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int topk,
    int dims) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  for (int d = blockIdx.y * 256 + threadIdx.x; d < dims; d += gridDim.y * 256) {
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
      acc = __fmaf_rn(wts[r * (topk + 1) + k], y_f32[(r * topk + k) * dims + d], acc);
    }
    out[r * dims + d] = __float2bfloat16_rn(acc);
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_add_shared(
    const __nv_bfloat16* __restrict__ yr,
    const __nv_bfloat16* __restrict__ ys,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int topk,
    int dims) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const float sw = wts[r * (topk + 1) + topk];
  for (int d = blockIdx.y * 256 + threadIdx.x; d < dims; d += gridDim.y * 256) {
    const int64_t idx = r * dims + d;
    out[idx] = __float2bfloat16_rn(__fmaf_rn(sw, afd_bf(ys[idx]), afd_bf(yr[idx])));
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_super_relu2_bf16(
    __nv_bfloat16* __restrict__ X,
    int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float v = afd_bf(X[i]);
    const float r = v > 0.0f ? v : 0.0f;
    X[i] = __float2bfloat16_rn(__fmul_rn(r, r));
  }
}

// =====================================================================
// D26 Shared Growing Paged KV Kernels for MiniMax-M3.1-Flash (tf_common::Pg)
// Fixed backing base pointers (`KC`, `VC`, `IK`) + fixed per-slot page-table
// row (`pg.tab`) allow H4 / CUDA Graph capture without invalidation across steps.
// ============================================================================
namespace tf_mm3 {

struct PagedRows {
  const bf16* x;
  int stride;
  __device__ __forceinline__ const bf16* at(int row, int head) const {
    return x + (size_t)row * stride + (size_t)head * 128;
  }
};

// Exact paged twin of `tf_mm3_prep`: writes rotated K, raw V, and rotated IK
// into physical page `pg.tab[slot / pg.tok]` at intra-page offset `slot % pg.tok`.
extern "C" __global__ void tf_mm3_prep_paged(
    const PagedRows XQ,
    const PagedRows XK,
    const PagedRows XV,
    const PagedRows XI,
    const bf16* __restrict__ qw,
    const bf16* __restrict__ kw,
    const bf16* __restrict__ iqw,
    const bf16* __restrict__ ikw,
    bf16* __restrict__ Q,
    bf16* __restrict__ IQ,
    bf16* __restrict__ KC,
    bf16* __restrict__ VC,
    bf16* __restrict__ IK,
    const tf_common::Pg pg,
    int rows,
    int pos,
    int hq,
    int hk,
    int hi,
    int rotary,
    float eps,
    float theta) {
  constexpr int D = 128;
  const int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.y;
  const int units = hq + hk + hi + (IK != nullptr ? 1 : 0);
  if (unit >= units || row >= rows) return;
  const bf16* src;
  const bf16* w;
  bf16* y;
  const size_t slot = (size_t)pos + row;
  const int pid = pg.tab[slot / (size_t)pg.tok];
  const size_t in_page = slot % (size_t)pg.tok;
  const size_t page_base = (size_t)pid * (size_t)pg.page;
  const bool key = unit >= hq && unit < hq + hk;
  int head;
  if (unit < hq) {
    head = unit;
    src = XQ.at(row, head);
    w = qw;
    y = Q + ((size_t)row * hq + head) * D;
  } else if (key) {
    head = unit - hq;
    src = XK.at(row, head);
    w = kw;
    y = KC + page_base + (in_page * hk + head) * D;
  } else if (unit < hq + hk + hi) {
    head = unit - hq - hk;
    src = XI.at(row, head);
    w = iqw;
    y = IQ + ((size_t)row * hi + head) * D;
  } else {
    head = 0;
    src = XI.at(row, hi);
    w = ikw;
    y = IK + page_base + in_page * D;
  }
  float v[4];
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = ld(src + lane + 32 * j);
    sum = fmaf(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / (float)D + eps);
  __shared__ float nrm_all[8][D];
  float* nrm = nrm_all[threadIdx.x >> 5];
#pragma unroll
  for (int j = 0; j < 4; ++j) nrm[lane + 32 * j] = bf(v[j] * inv * (1.0f + ld(w + lane + 32 * j)));
  __syncwarp();
  const int half_r = rotary / 2;
  const float position = (float)(pos + row);
  float out[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    if (d >= rotary) {
      out[j] = nrm[d];
      continue;
    }
    const int i = d % half_r;
    const float freq = 1.0f / (float)pow((double)theta, (double)((float)(2 * i) / (float)rotary));
    const float angle = position * freq;
    const float c = bf(cosf(angle)), s = bf(sinf(angle));
    const float rot = d < half_r ? -nrm[d + half_r] : nrm[d - half_r];
    out[j] = bf(bf(nrm[d] * c) + bf(rot * s));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) st(y + lane + 32 * j, out[j]);
  if (!key) return;
  const bf16* vs = XV.at(row, head);
  bf16* vd = VC + page_base + (in_page * hk + head) * D;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

// Exact paged twin of `tf_mm3_index_scores_tc`: each 128-token index block `j`
// resides inside one physical page (`pg.tok % 128 == 0`), so `pg.tab` is read once per CTA.
extern "C" __global__ void __launch_bounds__(128) tf_mm3_index_scores_tc_paged(
    const bf16* __restrict__ IQ,
    const bf16* __restrict__ IK,
    float* __restrict__ S,
    const tf_common::Pg pg,
    int rows,
    int pos,
    int heads,
    int blocks) {
  constexpr int D = 128, KB = 128, KP = D + 8;
  __shared__ __align__(16) bf16 Ks[KB][KP];
  const int j = blockIdx.x;
  const int pairs = rows * heads;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int p0 = blockIdx.y * 64 + w * 16;
  const int maxlast = pos + rows - 1;
  const size_t blk_first = (size_t)j * KB;
  const int pid = pg.tab[blk_first / (size_t)pg.tok];
  const size_t in_page_base = blk_first % (size_t)pg.tok;
  const bf16* ik_page = IK + (size_t)pid * (size_t)pg.page;
  for (int i = threadIdx.x; i < KB * (D / 8); i += blockDim.x) {
    const int kk = i / (D / 8), d0 = (i % (D / 8)) * 8;
    const int key = j * KB + kk;
    const uint4 v = key <= maxlast
        ? *reinterpret_cast<const uint4*>(ik_page + (in_page_base + (size_t)kk) * D + d0)
        : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&Ks[kk][d0]) = v;
  }
  __syncthreads();
  if (p0 >= pairs) return;
  const int pa = min(p0 + g, pairs - 1), pb = min(p0 + g + 8, pairs - 1);
  const bf16* q0 = IQ + (size_t)pa * D;
  const bf16* q1 = IQ + (size_t)pb * D;
  uint32_t qa[8][4];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qa[s][0] = *reinterpret_cast<const uint32_t*>(q0 + 16 * s + 2 * t);
    qa[s][1] = *reinterpret_cast<const uint32_t*>(q1 + 16 * s + 2 * t);
    qa[s][2] = *reinterpret_cast<const uint32_t*>(q0 + 16 * s + 8 + 2 * t);
    qa[s][3] = *reinterpret_cast<const uint32_t*>(q1 + 16 * s + 8 + 2 * t);
  }
  const int last0 = pos + pa / heads, last1 = pos + pb / heads;
  float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll 4
  for (int n = 0; n < KB / 8; ++n) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[8 * n + g][16 * s + 2 * t]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[8 * n + g][16 * s + 8 + 2 * t]);
      mma16816(c, qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
    }
    const int key = j * KB + 8 * n + 2 * t;
    if (key <= last0) mx0 = fmaxf(mx0, c[0]);
    if (key + 1 <= last0) mx0 = fmaxf(mx0, c[1]);
    if (key <= last1) mx1 = fmaxf(mx1, c[2]);
    if (key + 1 <= last1) mx1 = fmaxf(mx1, c[3]);
  }
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
  }
  if (t == 0) {
    if (p0 + g < pairs) S[(size_t)(p0 + g) * blocks + j] = mx0;
    if (p0 + g + 8 < pairs) S[(size_t)(p0 + g + 8) * blocks + j] = mx1;
  }
}

// Exact paged twin of `tf_mm3_attn_prompt_tc`: resolves one page ID per 128-token
// block `b` (`pg.tok % 128 == 0`) with identical Tensor-Core MMA schedule.
extern "C" __global__ void __launch_bounds__(256) tf_mm3_attn_prompt_tc_paged(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ KC,
    const bf16* __restrict__ VC,
    const unsigned* __restrict__ BITS,
    bf16* __restrict__ O,
    const tf_common::Pg pg,
    int rows,
    int pos,
    int hq,
    int hk,
    int words,
    float scale,
    int lo,
    int fixed) {
  constexpr int D = 128, KCH = 64, RPB = 8, KP = D + 8, VP = KCH + 8;
  __shared__ __align__(16) bf16 Ks[KCH][KP];
  __shared__ __align__(16) bf16 Vt[D][VP];
  const int kvh = blockIdx.y;
  const int r0 = blockIdx.x * RPB;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int row = r0 + w;
  const bool live = row < rows;
  const int last = fixed >= 0 ? fixed : pos + (live ? row : r0);
  const int maxlast = fixed >= 0 ? fixed : pos + min(rows, r0 + RPB) - 1;
  const float sl2 = scale * 1.4426950408889634f;
  uint32_t qa[8][4];
  {
    const bf16* q0 = Q + ((size_t)(live ? row : r0) * hq + kvh * 16 + g) * D;
    const bf16* q1 = q0 + 8 * D;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      qa[s][0] = *reinterpret_cast<const uint32_t*>(q0 + 16 * s + 2 * t);
      qa[s][1] = *reinterpret_cast<const uint32_t*>(q1 + 16 * s + 2 * t);
      qa[s][2] = *reinterpret_cast<const uint32_t*>(q0 + 16 * s + 8 + 2 * t);
      qa[s][3] = *reinterpret_cast<const uint32_t*>(q1 + 16 * s + 8 + 2 * t);
    }
  }
  float o[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.f, l1 = 0.f;
  const unsigned* bits = (words > 0 && live) ? BITS + ((size_t)row * hk + kvh) * words : nullptr;
  const int nb = maxlast / 128 + 1;
  for (int b = lo / 128; b < nb; ++b) {
    const bool mine = live && b * 128 <= last && (words == 0 || ((bits[b / 32] >> (b % 32)) & 1u));
    if (!__syncthreads_or(mine)) continue;
    const size_t blk_first = (size_t)b * 128;
    const int pid = pg.tab[blk_first / (size_t)pg.tok];
    const size_t in_page_blk = blk_first % (size_t)pg.tok;
    const size_t p_base = (size_t)pid * (size_t)pg.page;
    const bf16* kc_page = KC + p_base;
    const bf16* vc_page = VC + p_base;
    for (int c = 0; c < 2; ++c) {
      const int base = b * 128 + c * KCH;
      if (base > maxlast) break;
      if (base + KCH <= lo) continue;
      {
        const int kk = threadIdx.x >> 2, d0 = (threadIdx.x & 3) * 32;
        const int key = base + kk;
        const bool ok = key <= maxlast;
        const size_t local_k = in_page_blk + (size_t)(c * KCH + kk);
        const uint4* ks = reinterpret_cast<const uint4*>(kc_page + (local_k * hk + kvh) * D + d0);
        const uint4* vs = reinterpret_cast<const uint4*>(vc_page + (local_k * hk + kvh) * D + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 kv = ok ? ks[i] : make_uint4(0, 0, 0, 0);
          *reinterpret_cast<uint4*>(&Ks[kk][d0 + 8 * i]) = kv;
          const uint4 vv = ok ? vs[i] : make_uint4(0, 0, 0, 0);
          const bf16* ve = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
          for (int e = 0; e < 8; ++e) Vt[d0 + 8 * i + e][kk] = ve[e];
        }
      }
      __syncthreads();
      if (mine && base <= last) {
        float sc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[8 * j + g][16 * s + 2 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[8 * j + g][16 * s + 8 + 2 * t]);
            mma16816(sc[j], qa[s][0], qa[s][1], qa[s][2], qa[s][3], b0, b1);
          }
        }
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = base + 8 * j + 2 * t + e;
            const bool ok = key <= last && key >= lo;
            sc[j][e] = ok ? sc[j][e] * sl2 : -CUDART_INF_F;
            sc[j][2 + e] = ok ? sc[j][2 + e] * sl2 : -CUDART_INF_F;
            mx0 = fmaxf(mx0, sc[j][e]);
            mx1 = fmaxf(mx1, sc[j][2 + e]);
          }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        const float f0 = m0 == mx0 ? 1.f : exp2f(m0 - mx0), f1 = m1 == mx1 ? 1.f : exp2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            sc[j][e] = sc[j][e] == -CUDART_INF_F ? 0.f : exp2f(sc[j][e] - mx0);
            sc[j][2 + e] = sc[j][2 + e] == -CUDART_INF_F ? 0.f : exp2f(sc[j][2 + e] - mx1);
            s0 += sc[j][e];
            s1 += sc[j][2 + e];
          }
        l0 = l0 * f0 + s0;
        l1 = l1 * f1 + s1;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          o[n][0] *= f0;
          o[n][1] *= f0;
          o[n][2] *= f1;
          o[n][3] *= f1;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t a0 = pack_bf16(sc[2 * s][0], sc[2 * s][1]);
          const uint32_t a1 = pack_bf16(sc[2 * s][2], sc[2 * s][3]);
          const uint32_t a2 = pack_bf16(sc[2 * s + 1][0], sc[2 * s + 1][1]);
          const uint32_t a3 = pack_bf16(sc[2 * s + 1][2], sc[2 * s + 1][3]);
#pragma unroll
          for (int n = 0; n < 16; ++n) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[8 * n + g][16 * s + 2 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[8 * n + g][16 * s + 8 + 2 * t]);
            mma16816(o[n], a0, a1, a2, a3, b0, b1);
          }
        }
      }
      __syncthreads();
    }
  }
  if (!live) return;
#pragma unroll
  for (int off = 1; off < 4; off <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, off);
    l1 += __shfl_xor_sync(0xffffffffu, l1, off);
  }
  const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
  bf16* out0 = O + ((size_t)row * hq + kvh * 16 + g) * D;
  bf16* out1 = out0 + 8 * D;
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    *reinterpret_cast<uint32_t*>(out0 + 8 * n + 2 * t) = pack_bf16(o[n][0] * i0, o[n][1] * i0);
    *reinterpret_cast<uint32_t*>(out1 + 8 * n + 2 * t) = pack_bf16(o[n][2] * i1, o[n][3] * i1);
  }
}

}  // namespace tf_mm3

extern "C" __global__ void __launch_bounds__(256) tf_afd_add_bf16_f32(
    const __nv_bfloat16* __restrict__ Y_ROUTED,
    const float* __restrict__ SY,
    float* __restrict__ OUT,
    int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    OUT[i] = afd_bf(Y_ROUTED[i]) + SY[i];
  }
}

// General-GQA bidirectional sliding-window attention for MiniMax-M3 Qwen3DSparkModel (D=128).
// Q [rows, hq, 128], KC/VC [cap, hk, 128], O [rows, hq, 128], keys in [lo, hi] inclusive.
// Grid: (hq, rows, 1), Block: (32, 1, 1) — one warp per (row, q_head), 4 elements per lane.
extern "C" __global__ void __launch_bounds__(32) tf_mm3_dspark_attn(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    __nv_bfloat16* __restrict__ O,
    int rows,
    int hq,
    int hk,
    int lo,
    int hi,
    float scale) {
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (qh >= hq || row >= rows || hk <= 0 || hq < hk) return;
  const int gqa = hq / hk;
  const int kvh = qh / gqa;
  const int d0 = lane * 4;

  const __nv_bfloat16* q_ptr = Q + ((size_t)row * hq + qh) * 128 + d0;
  const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr);
  const __nv_bfloat162 q01 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.x);
  const __nv_bfloat162 q23 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.y);
  const float q0 = __bfloat162float(q01.x);
  const float q1 = __bfloat162float(q01.y);
  const float q2 = __bfloat162float(q23.x);
  const float q3 = __bfloat162float(q23.y);

  float m = -1e38f;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  bool has_any = false;

  for (int k = lo; k <= hi; ++k) {
    const size_t kv_off = ((size_t)k * hk + kvh) * 128 + d0;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(KC + kv_off);
    const __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.x);
    const __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.y);
    float dot = q0 * __bfloat162float(k01.x) + q1 * __bfloat162float(k01.y)
              + q2 * __bfloat162float(k23.x) + q3 * __bfloat162float(k23.y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    const float sc = dot * scale;
    const float m_new = has_any ? fmaxf(m, sc) : sc;
    const float alpha = has_any ? expf(m - m_new) : 0.0f;
    const float p = expf(sc - m_new);
    l = l * alpha + p;
    m = m_new;
    has_any = true;

    const uint2 v_raw = *reinterpret_cast<const uint2*>(VC + kv_off);
    const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.x);
    const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.y);
    o0 = o0 * alpha + p * __bfloat162float(v01.x);
    o1 = o1 * alpha + p * __bfloat162float(v01.y);
    o2 = o2 * alpha + p * __bfloat162float(v23.x);
    o3 = o3 * alpha + p * __bfloat162float(v23.y);
  }

  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint2 o_raw;
  __nv_bfloat162 o01 = __halves2bfloat162(__float2bfloat16_rn(o0 * inv), __float2bfloat16_rn(o1 * inv));
  __nv_bfloat162 o23 = __halves2bfloat162(__float2bfloat16_rn(o2 * inv), __float2bfloat16_rn(o3 * inv));
  o_raw.x = *reinterpret_cast<const unsigned int*>(&o01);
  o_raw.y = *reinterpret_cast<const unsigned int*>(&o23);
  *reinterpret_cast<uint2*>(O + ((size_t)row * hq + qh) * 128 + d0) = o_raw;
}
