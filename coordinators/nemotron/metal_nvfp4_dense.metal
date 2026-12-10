// SPDX-License-Identifier: Apache-2.0
// Standalone Apple Silicon Metal 4 dense + router + NAX prefill + GPU tile-builder kernels
// for unmodified HF ModelOpt NVFP4 Nemotron-3-Super-120B checkpoints.
//
// Supports all 3 per-tensor weight formats present across the 88 backbone layers:
//   1. BF16 (embeddings, lm_head, q/k/v_proj, gate, subset of dense projections)
//   2. Per-tensor static OCP FP8 E4M3FN + F32 scalar weight_scale
//   3. Single-matrix NVFP4 (E2M1 + FP8 E4M3FN g16 + F32 weight_scale_2)
// Plus:
//   - Weight-sharing batched decode GEMV (M = 2..16, reads every weight matrix ONCE per 4 rows)
//   - M5 NAX (mpp::tensor_ops::matmul2d 16x32x16) zero-SRAM BF16 & FP8 prefill GEMMs (BM=64, BN=128)
//   - M5 NAX LatentMoE up+ReLU^2 & down_proj prefill kernels (BM=32, BN=64, BK=64, no-gate fast path)
//   - Exact FP32 E=512 / topk=22 sigmoid router (matching CUDA tf_super_topk)
//   - Zero-sync GPU tile builder for indirect NAX/grouped LatentMoE prefill.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "../nax.h"

struct DenseArgs {
  uint M;
  uint N;
  uint K;
  float scale;      // FP8: weight_scale * 256.0f; NVFP4: weight_scale_2; BF16: 1.0f
  uint act_relu2;   // 1 = apply relu(bfloat(v))^2 on store
  uint pad0;
  uint pad1;
  uint pad2;
};

struct RouteArgs {
  uint rows;
  uint experts;
  uint topk;
  uint norm_topk;
  float scaling;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct NvGroupedTile {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct NvGroupedArgs {
  uint hidden, inter, e_start, e_count, topk, n_rows, n_tiles, act_mode;
  float scale_g, scale_u, scale_d, act_limit;
  float act_alpha, pad0, pad1, pad2;
};

struct NvFp4ExpertPtrs {
  ulong wg;
  ulong sg;
  ulong wu;
  ulong su;
  ulong wd;
  ulong sd;
  float s2_g;
  float s2_u;
  float s2_d;
  float pad;
};

struct TileBuildArgs {
  uint hidden;
  uint inter;
  uint experts;
  uint topk;
  uint rows;
  uint tile_bm;     // 32 for NAX prefill (BN=64), 8 for grouped prefill
  uint act_mode;    // 3 = ReLU^2
  uint pad0;
  float scale_d;
  float act_limit;
  float act_alpha;
  float pad1;
};

inline bfloat apply_dense_act(float v, uint act_relu2) {
  bfloat bv = bfloat(v);
  if (act_relu2 != 0u) {
    float r = max(float(bv), 0.0f);
    return bfloat(r * r);
  }
  return bv;
}

// ============================================================================
// 1. Vectorized BF16 Embedding Lookup
// grid = (ceil((hidden/4) / 256), rows, 1) TGs, TG = (256, 1, 1)
// ============================================================================
kernel void nvfp4_embed_bf16(
    const device uint* ids [[buffer(0)]],
    const device bfloat4* embed [[buffer(1)]],
    device bfloat4* out [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // x = hidden, y = rows
    uint2 gid [[thread_position_in_grid]]) {
  const uint hidden4 = dims.x >> 2;
  const uint c4 = gid.x;
  const uint r = gid.y;
  if (r >= dims.y || c4 >= hidden4) return;
  const uint tok = ids[r];
  out[size_t(r) * hidden4 + c4] = embed[size_t(tok) * hidden4 + c4];
}

// ============================================================================
// 2. BF16 Decode GEMV (C=1 r4/r2 + Weight-Sharing M<=4 Batched GEMV)
// ============================================================================
kernel void nvfp4_bf16_gemv_r4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = (tg.x * 4u + sg) * 4u;
  const uint r = tg.y;
  if (r >= a.M || row0 >= a.N) return;

  const uint K = a.K;
  const uint K4 = K >> 2;
  const device bfloat4* x4 = (const device bfloat4*)(X + size_t(r) * K);
  const uint r0 = row0;
  const uint r1 = min(row0 + 1u, a.N - 1u);
  const uint r2 = min(row0 + 2u, a.N - 1u);
  const uint r3 = min(row0 + 3u, a.N - 1u);
  const device bfloat4* w0 = (const device bfloat4*)(W + size_t(r0) * K);
  const device bfloat4* w1 = (const device bfloat4*)(W + size_t(r1) * K);
  const device bfloat4* w2 = (const device bfloat4*)(W + size_t(r2) * K);
  const device bfloat4* w3 = (const device bfloat4*)(W + size_t(r3) * K);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
    const bfloat4 xv0 = x4[k4];
    const bfloat4 xv1 = x4[k4 + 1u];

    const bfloat4 w0a = w0[k4], w0b = w0[k4 + 1u];
    const bfloat4 w1a = w1[k4], w1b = w1[k4 + 1u];
    const bfloat4 w2a = w2[k4], w2b = w2[k4 + 1u];
    const bfloat4 w3a = w3[k4], w3b = w3[k4 + 1u];

    acc0 = fma(float(xv0.x), float(w0a.x), fma(float(xv0.y), float(w0a.y),
           fma(float(xv0.z), float(w0a.z), fma(float(xv0.w), float(w0a.w), acc0))));
    acc0 = fma(float(xv1.x), float(w0b.x), fma(float(xv1.y), float(w0b.y),
           fma(float(xv1.z), float(w0b.z), fma(float(xv1.w), float(w0b.w), acc0))));

    acc1 = fma(float(xv0.x), float(w1a.x), fma(float(xv0.y), float(w1a.y),
           fma(float(xv0.z), float(w1a.z), fma(float(xv0.w), float(w1a.w), acc1))));
    acc1 = fma(float(xv1.x), float(w1b.x), fma(float(xv1.y), float(w1b.y),
           fma(float(xv1.z), float(w1b.z), fma(float(xv1.w), float(w1b.w), acc1))));

    acc2 = fma(float(xv0.x), float(w2a.x), fma(float(xv0.y), float(w2a.y),
           fma(float(xv0.z), float(w2a.z), fma(float(xv0.w), float(w2a.w), acc2))));
    acc2 = fma(float(xv1.x), float(w2b.x), fma(float(xv1.y), float(w2b.y),
           fma(float(xv1.z), float(w2b.z), fma(float(xv1.w), float(w2b.w), acc2))));

    acc3 = fma(float(xv0.x), float(w3a.x), fma(float(xv0.y), float(w3a.y),
           fma(float(xv0.z), float(w3a.z), fma(float(xv0.w), float(w3a.w), acc3))));
    acc3 = fma(float(xv1.x), float(w3b.x), fma(float(xv1.y), float(w3b.y),
           fma(float(xv1.z), float(w3b.z), fma(float(xv1.w), float(w3b.w), acc3))));
  }

  const float s0 = simd_sum(acc0);
  const float s1 = simd_sum(acc1);
  const float s2 = simd_sum(acc2);
  const float s3 = simd_sum(acc3);
  if (lane == 0u) {
    device bfloat* y = Y + size_t(r) * a.N + row0;
    y[0] = apply_dense_act(s0, a.act_relu2);
    if (row0 + 1u < a.N) y[1] = apply_dense_act(s1, a.act_relu2);
    if (row0 + 2u < a.N) y[2] = apply_dense_act(s2, a.act_relu2);
    if (row0 + 3u < a.N) y[3] = apply_dense_act(s3, a.act_relu2);
  }
}

kernel void nvfp4_bf16_gemv_r2(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = (tg.x * 4u + sg) * 2u;
  const uint r = tg.y;
  if (r >= a.M || row0 >= a.N) return;

  const uint K = a.K;
  const uint K4 = K >> 2;
  const device bfloat4* x4 = (const device bfloat4*)(X + size_t(r) * K);
  const uint r1 = min(row0 + 1u, a.N - 1u);
  const device bfloat4* w0 = (const device bfloat4*)(W + size_t(row0) * K);
  const device bfloat4* w1 = (const device bfloat4*)(W + size_t(r1) * K);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
    const bfloat4 xv0 = x4[k4];
    const bfloat4 xv1 = x4[k4 + 1u];
    const bfloat4 w0a = w0[k4], w0b = w0[k4 + 1u];
    const bfloat4 w1a = w1[k4], w1b = w1[k4 + 1u];

    acc0 = fma(float(xv0.x), float(w0a.x), fma(float(xv0.y), float(w0a.y),
           fma(float(xv0.z), float(w0a.z), fma(float(xv0.w), float(w0a.w), acc0))));
    acc0 = fma(float(xv1.x), float(w0b.x), fma(float(xv1.y), float(w0b.y),
           fma(float(xv1.z), float(w0b.z), fma(float(xv1.w), float(w0b.w), acc0))));

    acc1 = fma(float(xv0.x), float(w1a.x), fma(float(xv0.y), float(w1a.y),
           fma(float(xv0.z), float(w1a.z), fma(float(xv0.w), float(w1a.w), acc1))));
    acc1 = fma(float(xv1.x), float(w1b.x), fma(float(xv1.y), float(w1b.y),
           fma(float(xv1.z), float(w1b.z), fma(float(xv1.w), float(w1b.w), acc1))));
  }

  const float s0 = simd_sum(acc0);
  const float s1 = simd_sum(acc1);
  if (lane == 0u) {
    device bfloat* y = Y + size_t(r) * a.N + row0;
    y[0] = apply_dense_act(s0, a.act_relu2);
    if (row0 + 1u < a.N) y[1] = apply_dense_act(s1, a.act_relu2);
  }
}

// Zero-spill batched weight-sharing BF16 GEMV (up to 8 rows per TG, 1 col/SG -> 4 cols/TG)
// Reads W ONCE across all m_cnt <= 8 rows! grid = (ceil(N/4), ceil(M/8), 1), TG = (128, 1, 1)
kernel void nvfp4_bf16_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  const uint m0 = tg.y * 8u;
  if (m0 >= a.M || row >= a.N) return;
  const uint m_cnt = min(8u, a.M - m0);

  const uint K = a.K;
  const uint K4 = K >> 2;
  const device bfloat4* w4 = (const device bfloat4*)(W + size_t(row) * K);
  const device bfloat4* xb = (const device bfloat4*)(X + size_t(m0) * K);

  if (m_cnt <= 4u) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
      const bfloat4 wa = w4[k4], wb = w4[k4 + 1u];
      #pragma unroll
      for (uint m = 0; m < 4u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          const bfloat4 xa = xm[0], xb1 = xm[1];
          float v = acc[m];
          v = fma(float(xa.x), float(wa.x), fma(float(xa.y), float(wa.y),
              fma(float(xa.z), float(wa.z), fma(float(xa.w), float(wa.w), v))));
          v = fma(float(xb1.x), float(wb.x), fma(float(xb1.y), float(wb.y),
              fma(float(xb1.z), float(wb.z), fma(float(xb1.w), float(wb.w), v))));
          acc[m] = v;
        }
      }
    }
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = apply_dense_act(s, a.act_relu2);
      }
    }
  } else {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
      const bfloat4 wa = w4[k4], wb = w4[k4 + 1u];
      #pragma unroll
      for (uint m = 0; m < 8u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          const bfloat4 xa = xm[0], xb1 = xm[1];
          float v = acc[m];
          v = fma(float(xa.x), float(wa.x), fma(float(xa.y), float(wa.y),
              fma(float(xa.z), float(wa.z), fma(float(xa.w), float(wa.w), v))));
          v = fma(float(xb1.x), float(wb.x), fma(float(xb1.y), float(wb.y),
              fma(float(xb1.z), float(wb.z), fma(float(xb1.w), float(wb.w), v))));
          acc[m] = v;
        }
      }
    }
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = apply_dense_act(s, a.act_relu2);
      }
    }
  }
}

// Router GEMV: BF16 [M, K] @ BF16 [N, K]^T -> FP32 [M, N] (4 SGs, 1 row/SG -> 4 rows/TG)
kernel void nvfp4_router_bf16_f32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.M || row >= a.N) return;

  const uint K = a.K;
  const uint K4 = K >> 2;
  const device bfloat4* x4 = (const device bfloat4*)(X + size_t(r) * K);
  const device bfloat4* w4 = (const device bfloat4*)(W + size_t(row) * K);

  float acc = 0.0f;
  for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
    const bfloat4 xv0 = x4[k4], xv1 = x4[k4 + 1u];
    const bfloat4 wv0 = w4[k4], wv1 = w4[k4 + 1u];
    acc = fma(float(xv0.x), float(wv0.x), fma(float(xv0.y), float(wv0.y),
          fma(float(xv0.z), float(wv0.z), fma(float(xv0.w), float(wv0.w), acc))));
    acc = fma(float(xv1.x), float(wv1.x), fma(float(xv1.y), float(wv1.y),
          fma(float(xv1.z), float(wv1.z), fma(float(xv1.w), float(wv1.w), acc))));
  }
  const float s = simd_sum(acc);
  if (lane == 0u) Y[size_t(r) * a.N + row] = s;
}

// Zero-spill batched weight-sharing Router GEMV (up to 8 rows/TG, 4 cols/TG)
kernel void nvfp4_router_bf16_f32_m8(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  const uint m0 = tg.y * 8u;
  if (m0 >= a.M || row >= a.N) return;
  const uint m_cnt = min(8u, a.M - m0);

  const uint K = a.K;
  const uint K4 = K >> 2;
  const device bfloat4* w4 = (const device bfloat4*)(W + size_t(row) * K);
  const device bfloat4* xb = (const device bfloat4*)(X + size_t(m0) * K);

  if (m_cnt <= 4u) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
      const bfloat4 wv0 = w4[k4], wv1 = w4[k4 + 1u];
      #pragma unroll
      for (uint m = 0; m < 4u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          const bfloat4 xa = xm[0], xb1 = xm[1];
          float v = acc[m];
          v = fma(float(xa.x), float(wv0.x), fma(float(xa.y), float(wv0.y),
              fma(float(xa.z), float(wv0.z), fma(float(xa.w), float(wv0.w), v))));
          v = fma(float(xb1.x), float(wv1.x), fma(float(xb1.y), float(wv1.y),
              fma(float(xb1.z), float(wv1.z), fma(float(xb1.w), float(wv1.w), v))));
          acc[m] = v;
        }
      }
    }
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = s;
      }
    }
  } else {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k4 = lane * 2u; k4 < K4; k4 += 64u) {
      const bfloat4 wv0 = w4[k4], wv1 = w4[k4 + 1u];
      #pragma unroll
      for (uint m = 0; m < 8u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          const bfloat4 xa = xm[0], xb1 = xm[1];
          float v = acc[m];
          v = fma(float(xa.x), float(wv0.x), fma(float(xa.y), float(wv0.y),
              fma(float(xa.z), float(wv0.z), fma(float(xa.w), float(wv0.w), v))));
          v = fma(float(xb1.x), float(wv1.x), fma(float(xb1.y), float(wv1.y),
              fma(float(xb1.z), float(wv1.z), fma(float(xb1.w), float(wv1.w), v))));
          acc[m] = v;
        }
      }
    }
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = s;
      }
    }
  }
}

// ============================================================================
// 3. Per-Tensor Static FP8 E4M3FN Helpers & Decode GEMV (C=1 + Batched M<=4)
// Exact OCP E4M3FN decode via half (scaled by 2^-8; a.scale = weight_scale * 256.0f).
// ============================================================================
inline half4 fp8_unpack4_half_x2m8(uint packed4) {
  const uint b0 = (packed4)       & 0xFFu;
  const uint b1 = (packed4 >> 8)  & 0xFFu;
  const uint b2 = (packed4 >> 16) & 0xFFu;
  const uint b3 = (packed4 >> 24) & 0xFFu;
  const ushort h0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : ushort(((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7));
  const ushort h1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : ushort(((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7));
  const ushort h2 = ((b2 & 0x7Fu) == 0x7Fu) ? 0u : ushort(((b2 & 0x80u) << 8) | ((b2 & 0x7Fu) << 7));
  const ushort h3 = ((b3 & 0x7Fu) == 0x7Fu) ? 0u : ushort(((b3 & 0x80u) << 8) | ((b3 & 0x7Fu) << 7));
  return as_type<half4>(ushort4(h0, h1, h2, h3));
}

inline bfloat fp8_unpack1_bf16_x2m8(uchar b) {
  const ushort h = ((b & 0x7Fu) == 0x7Fu) ? 0u : ushort(((uint(b) & 0x80u) << 8) | ((uint(b) & 0x7Fu) << 7));
  return bfloat(as_type<half>(h));
}

inline float fp8_dot8_bf4_x2m8(bfloat4 xv0, bfloat4 xv1, uint2 w2, float acc) {
  const half4 h0 = fp8_unpack4_half_x2m8(w2.x);
  const half4 h1 = fp8_unpack4_half_x2m8(w2.y);
  acc = fma(float(xv0.x), float(h0.x), fma(float(xv0.y), float(h0.y),
        fma(float(xv0.z), float(h0.z), fma(float(xv0.w), float(h0.w), acc))));
  acc = fma(float(xv1.x), float(h1.x), fma(float(xv1.y), float(h1.y),
        fma(float(xv1.z), float(h1.z), fma(float(xv1.w), float(h1.w), acc))));
  return acc;
}

inline float fp8_dot8_unpacked(bfloat4 xv0, bfloat4 xv1, half4 h0, half4 h1, float acc) {
  acc = fma(float(xv0.x), float(h0.x), fma(float(xv0.y), float(h0.y),
        fma(float(xv0.z), float(h0.z), fma(float(xv0.w), float(h0.w), acc))));
  acc = fma(float(xv1.x), float(h1.x), fma(float(xv1.y), float(h1.y),
        fma(float(xv1.z), float(h1.z), fma(float(xv1.w), float(h1.w), acc))));
  return acc;
}

// 4 SGs, 4 rows/SG -> 16 rows/TG; handles any K multiple of 16 (including 5376!).
kernel void nvfp4_fp8_gemv_r4(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = (tg.x * 4u + sg) * 4u;
  const uint r = tg.y;
  if (r >= a.M || row0 >= a.N) return;

  const uint K = a.K;
  const uint K8 = K >> 3;
  const device bfloat4* x4 = (const device bfloat4*)(X + size_t(r) * K);
  const uint r0 = row0;
  const uint r1 = min(row0 + 1u, a.N - 1u);
  const uint r2 = min(row0 + 2u, a.N - 1u);
  const uint r3 = min(row0 + 3u, a.N - 1u);
  const device uint2* w0 = (const device uint2*)(W + size_t(r0) * K);
  const device uint2* w1 = (const device uint2*)(W + size_t(r1) * K);
  const device uint2* w2 = (const device uint2*)(W + size_t(r2) * K);
  const device uint2* w3 = (const device uint2*)(W + size_t(r3) * K);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k8 = lane * 2u; k8 < K8; k8 += 64u) {
    const uint k4 = k8 << 1;
    const bfloat4 xv0 = x4[k4 + 0u];
    const bfloat4 xv1 = x4[k4 + 1u];
    const bfloat4 xv2 = x4[k4 + 2u];
    const bfloat4 xv3 = x4[k4 + 3u];

    acc0 = fp8_dot8_bf4_x2m8(xv0, xv1, w0[k8], acc0);
    acc0 = fp8_dot8_bf4_x2m8(xv2, xv3, w0[k8 + 1u], acc0);

    acc1 = fp8_dot8_bf4_x2m8(xv0, xv1, w1[k8], acc1);
    acc1 = fp8_dot8_bf4_x2m8(xv2, xv3, w1[k8 + 1u], acc1);

    acc2 = fp8_dot8_bf4_x2m8(xv0, xv1, w2[k8], acc2);
    acc2 = fp8_dot8_bf4_x2m8(xv2, xv3, w2[k8 + 1u], acc2);

    acc3 = fp8_dot8_bf4_x2m8(xv0, xv1, w3[k8], acc3);
    acc3 = fp8_dot8_bf4_x2m8(xv2, xv3, w3[k8 + 1u], acc3);
  }

  const float sc = a.scale;
  const float s0 = simd_sum(acc0) * sc;
  const float s1 = simd_sum(acc1) * sc;
  const float s2 = simd_sum(acc2) * sc;
  const float s3 = simd_sum(acc3) * sc;
  if (lane == 0u) {
    device bfloat* y = Y + size_t(r) * a.N + row0;
    y[0] = apply_dense_act(s0, a.act_relu2);
    if (row0 + 1u < a.N) y[1] = apply_dense_act(s1, a.act_relu2);
    if (row0 + 2u < a.N) y[2] = apply_dense_act(s2, a.act_relu2);
    if (row0 + 3u < a.N) y[3] = apply_dense_act(s3, a.act_relu2);
  }
}

// Zero-spill batched weight-sharing FP8 GEMV (up to 8 rows per TG, 1 col/SG -> 4 cols/TG)
// Reads AND unpacks FP8 weights ONCE across all m_cnt <= 8 rows!
kernel void nvfp4_fp8_gemv_m8(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * 4u + sg;
  const uint m0 = tg.y * 8u;
  if (m0 >= a.M || row >= a.N) return;
  const uint m_cnt = min(8u, a.M - m0);

  const uint K = a.K;
  const uint K8 = K >> 3;
  const uint K4 = K >> 2;
  const device uint2* w8 = (const device uint2*)(W + size_t(row) * K);
  const device bfloat4* xb = (const device bfloat4*)(X + size_t(m0) * K);

  if (m_cnt <= 4u) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k8 = lane; k8 < K8; k8 += 32u) {
      const uint k4 = k8 << 1;
      const uint2 u = w8[k8];
      const half4 h0 = fp8_unpack4_half_x2m8(u.x);
      const half4 h1 = fp8_unpack4_half_x2m8(u.y);
      #pragma unroll
      for (uint m = 0; m < 4u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          acc[m] = fp8_dot8_unpacked(xm[0], xm[1], h0, h1, acc[m]);
        }
      }
    }
    const float sc = a.scale;
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]) * sc;
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = apply_dense_act(s, a.act_relu2);
      }
    }
  } else {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k8 = lane; k8 < K8; k8 += 32u) {
      const uint k4 = k8 << 1;
      const uint2 u = w8[k8];
      const half4 h0 = fp8_unpack4_half_x2m8(u.x);
      const half4 h1 = fp8_unpack4_half_x2m8(u.y);
      #pragma unroll
      for (uint m = 0; m < 8u; ++m) {
        if (m < m_cnt) {
          const device bfloat4* xm = xb + size_t(m) * K4 + k4;
          acc[m] = fp8_dot8_unpacked(xm[0], xm[1], h0, h1, acc[m]);
        }
      }
    }
    const float sc = a.scale;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      if (m < m_cnt) {
        const float s = simd_sum(acc[m]) * sc;
        if (lane == 0u) Y[size_t(m0 + m) * a.N + row] = apply_dense_act(s, a.act_relu2);
      }
    }
  }
}

// ============================================================================
// 4. M5 NAX Tensor-Unit Prefill Dense GEMMs (BM=64, BN=128, BK=32, 8 SGs = 256T)
//    Zero threadgroup memory; direct register loads -> mpp::tensor_ops::matmul2d.
//    Grid: gx = ceil(M/64), gy = ceil(N/128) -> all M-tiles share W in L2!
// ============================================================================
inline void nv_frag_get_bf16_fast(thread tfp::frag<bfloat>& f, const device bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  const device bfloat* q0 = p + size_t(r + home.y) * ld + (c + home.x);
  const device bfloat* q1 = q0 + size_t(8) * ld;
  f = tfp::frag<bfloat>(*(const device bfloat4*)q0, *(const device bfloat4*)q1);
#else
  tfp::frag_get(f, p, ld, r, c, home);
#endif
}

inline void nv_frag_get_bf16_t_fast(thread tfp::frag<bfloat>& f, const device bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  const device bfloat* q0 = p + size_t(r + home.y) * ld + (c + home.x);
  const device bfloat* q1 = q0 + size_t(8) * ld;
  f = tfp::frag<bfloat>(*(const device bfloat4*)q0, *(const device bfloat4*)q1);
#else
  tfp::frag_get_t(f, p, ld, r, c, home);
#endif
}

inline void nv_frag_get_fp8_t_fast(thread tfp::frag<bfloat>& f, const device uchar* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  const device uchar* q0 = p + size_t(r + home.y) * ld + (c + home.x);
  const device uchar* q1 = q0 + size_t(8) * ld;
  const half4 h0 = fp8_unpack4_half_x2m8(*(const device uint*)q0);
  const half4 h1 = fp8_unpack4_half_x2m8(*(const device uint*)q1);
  f = tfp::frag<bfloat>(bfloat4(bfloat(h0.x), bfloat(h0.y), bfloat(h0.z), bfloat(h0.w)),
                        bfloat4(bfloat(h1.x), bfloat(h1.y), bfloat(h1.z), bfloat(h1.w)));
#else
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    f[e] = fp8_unpack1_bf16_x2m8(p[size_t(r + home.x + TF_COL(e)) * ld + c + home.y + (e >> 2) * 8]);
  }
#endif
}

inline void nv_frag_get_fp8_t_in(thread tfp::frag<bfloat>& f, const device uchar* p, int ld, int r, int c, short2 home, int nr, int nc) {
#ifndef TF_SIMD_FRAGS
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = r + home.y + (e >> 2) * 8;
    const int cc = c + home.x + (e & 3);
    f[e] = (rr < nr && cc < nc) ? fp8_unpack1_bf16_x2m8(p[size_t(rr) * ld + cc]) : bfloat(0.0f);
  }
#else
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = r + home.x + TF_COL(e);
    const int cc = c + home.y + (e >> 2) * 8;
    f[e] = (rr < nr && cc < nc) ? fp8_unpack1_bf16_x2m8(p[size_t(rr) * ld + cc]) : bfloat(0.0f);
  }
#endif
}

inline void nv_frag_put_bf16_act(thread const tfp::frag<float>& f, device bfloat* p, int ld, int r, int c,
                                 short2 home, float sc, uint act_relu2) {
#ifndef TF_SIMD_FRAGS
  device bfloat* q0 = p + size_t(r + home.y) * ld + (c + home.x);
  device bfloat* q1 = q0 + size_t(8) * ld;
  *(device bfloat4*)q0 = bfloat4(
      apply_dense_act(f[0] * sc, act_relu2), apply_dense_act(f[1] * sc, act_relu2),
      apply_dense_act(f[2] * sc, act_relu2), apply_dense_act(f[3] * sc, act_relu2));
  *(device bfloat4*)q1 = bfloat4(
      apply_dense_act(f[4] * sc, act_relu2), apply_dense_act(f[5] * sc, act_relu2),
      apply_dense_act(f[6] * sc, act_relu2), apply_dense_act(f[7] * sc, act_relu2));
#else
  device bfloat* q = p + size_t(r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    q[(e >> 2) * 8 * ld + TF_COL(e)] = apply_dense_act(f[e] * sc, act_relu2);
  }
#endif
}

inline void nv_frag_put_bf16_act_in(thread const tfp::frag<float>& f, device bfloat* p, int ld, int r, int c,
                                    short2 home, int nr, int nc, float sc, uint act_relu2) {
  TF_UNROLL
  for (short e = 0; e < 8; ++e) {
    const int rr = r + home.y + (e >> 2) * 8;
    const int cc = c + home.x + TF_COL(e);
    if (rr < nr && cc < nc) {
      p[size_t(rr) * ld + cc] = apply_dense_act(f[e] * sc, act_relu2);
    }
  }
}

// BF16 Prefill NAX GEMM: Y[M,N] = X[M,K] @ W[N,K]^T (+ optional ReLU^2)
// grid = (ceil(M/64), ceil(N/128), 1), TG = (256, 1, 1) [WM=2, WN=4, each SG owns 32x32]
kernel void nvfp4_bf16_gemm_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const int m0 = int(tg.x * 64u) + int(sg >> 2) * 32;
  const int n0 = int(tg.y * 128u) + int(sg & 3u) * 32;
  const int M = int(a.M), N = int(a.N), K = int(a.K);
  if (m0 >= M || n0 >= N) return;

  const int rows = M - m0;
  const int cols = N - n0;
  const bool full = (rows >= 32) && (cols >= 32) && ((K & 31) == 0);
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i)
    TF_UNROLL
    for (short j = 0; j < 2; ++j)
      acc[i][j] = tfp::frag<float>(0.0f);

  const device bfloat* A = X + size_t(m0) * K;
  const device bfloat* B = W + size_t(n0) * K;

  if (full) {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          nv_frag_get_bf16_fast(fa[i][j], A, K, 16 * i, kk + 16 * j, home);
          nv_frag_get_bf16_t_fast(fb[i][j], B, K, 16 * j, kk + 16 * i, home);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device bfloat* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        nv_frag_put_bf16_act(acc[i][j], D, N, 16 * i, 16 * j, home, 1.0f, a.act_relu2);
  } else {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          tfp::frag_get_in(fa[i][j], A, K, 16 * i, kk + 16 * j, home, rows, K);
          tfp::frag_get_t_in(fb[i][j], B, K, 16 * j, kk + 16 * i, home, cols, K);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device bfloat* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        nv_frag_put_bf16_act_in(acc[i][j], D, N, 16 * i, 16 * j, home, rows, cols, 1.0f, a.act_relu2);
  }
}

// BF16 Prefill NAX GEMM -> FP32 output (for exact prefill router logits)
kernel void nvfp4_bf16_gemm_f32_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const int m0 = int(tg.x * 64u) + int(sg >> 2) * 32;
  const int n0 = int(tg.y * 128u) + int(sg & 3u) * 32;
  const int M = int(a.M), N = int(a.N), K = int(a.K);
  if (m0 >= M || n0 >= N) return;

  const int rows = M - m0;
  const int cols = N - n0;
  const bool full = (rows >= 32) && (cols >= 32) && ((K & 31) == 0);
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i)
    TF_UNROLL
    for (short j = 0; j < 2; ++j)
      acc[i][j] = tfp::frag<float>(0.0f);

  const device bfloat* A = X + size_t(m0) * K;
  const device bfloat* B = W + size_t(n0) * K;

  if (full) {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          nv_frag_get_bf16_fast(fa[i][j], A, K, 16 * i, kk + 16 * j, home);
          nv_frag_get_bf16_t_fast(fb[i][j], B, K, 16 * j, kk + 16 * i, home);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device float* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        tfp::frag_put(acc[i][j], D, N, 16 * i, 16 * j, home);
  } else {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          tfp::frag_get_in(fa[i][j], A, K, 16 * i, kk + 16 * j, home, rows, K);
          tfp::frag_get_t_in(fb[i][j], B, K, 16 * j, kk + 16 * i, home, cols, K);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device float* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        tfp::frag_put_in(acc[i][j], D, N, 16 * i, 16 * j, home, rows, cols);
  }
}

// Per-Tensor FP8 E4M3FN Prefill NAX GEMM: Y[M,N] = (X[M,K] @ dequant(W[N,K])^T) * scale
// ZERO threadgroup memory; direct uint FP8 -> bfloat4 register unpack -> M5 NAX mma_16x32!
// grid = (ceil(M/64), ceil(N/128), 1), TG = (256, 1, 1)
kernel void nvfp4_fp8_gemm_nax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const int m0 = int(tg.x * 64u) + int(sg >> 2) * 32;
  const int n0 = int(tg.y * 128u) + int(sg & 3u) * 32;
  const int M = int(a.M), N = int(a.N), K = int(a.K);
  if (m0 >= M || n0 >= N) return;

  const int rows = M - m0;
  const int cols = N - n0;
  const bool full = (rows >= 32) && (cols >= 32) && ((K & 31) == 0);
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> acc[2][2];
  TF_UNROLL
  for (short i = 0; i < 2; ++i)
    TF_UNROLL
    for (short j = 0; j < 2; ++j)
      acc[i][j] = tfp::frag<float>(0.0f);

  const device bfloat* A = X + size_t(m0) * K;
  const device uchar* B = W + size_t(n0) * K;

  if (full) {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          nv_frag_get_bf16_fast(fa[i][j], A, K, 16 * i, kk + 16 * j, home);
          nv_frag_get_fp8_t_fast(fb[i][j], B, K, 16 * j, kk + 16 * i, home);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device bfloat* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        nv_frag_put_bf16_act(acc[i][j], D, N, 16 * i, 16 * j, home, a.scale, a.act_relu2);
  } else {
    for (int kk = 0; kk < K; kk += 32) {
      tfp::frag<bfloat> fa[2][2], fb[2][2];
      TF_UNROLL
      for (short i = 0; i < 2; ++i) {
        TF_UNROLL
        for (short j = 0; j < 2; ++j) {
          tfp::frag_get_in(fa[i][j], A, K, 16 * i, kk + 16 * j, home, rows, K);
          nv_frag_get_fp8_t_in(fb[i][j], B, K, 16 * j, kk + 16 * i, home, cols, K);
        }
      }
      TF_UNROLL
      for (short m = 0; m < 2; ++m)
        TF_UNROLL
        for (short k = 0; k < 2; ++k)
          tfp::mma_16x32<false, true>(acc[m][0], acc[m][1], fa[m][k], fb[k][0], fb[k][1]);
    }
    device bfloat* D = Y + size_t(m0) * N + n0;
    TF_UNROLL
    for (short i = 0; i < 2; ++i)
      TF_UNROLL
      for (short j = 0; j < 2; ++j)
        nv_frag_put_bf16_act_in(acc[i][j], D, N, 16 * i, 16 * j, home, rows, cols, a.scale, a.act_relu2);
  }
}

// ============================================================================
// 5. Single-Matrix NVFP4 Dense Fallback (for NVFP4 shared_experts.down_proj)
// Exact E2M1 + FP8 E4M3FN g16 + F32 weight_scale_2 (matches codecs/nvfp4.metal).
// ============================================================================
inline float dense_nvfp4_e4m3_x16384(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits)) * 4194304.0f;
}

inline float dense_e2m1_dot8(bfloat4 v0, bfloat4 v1, uint u) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  float s0 = fma(float(v0.x), float(a.x), fma(float(v0.y), float(b.x),
             fma(float(v0.z), float(c.x), float(v0.w) * float(d.x))));
  float s1 = fma(float(v1.x), float(a.y), fma(float(v1.y), float(b.y),
             fma(float(v1.z), float(c.y), float(v1.w) * float(d.y))));
  return s0 + s1;
}

inline void dense_fp4_unpack8_bf16(uint u, float sc, threadgroup bfloat* dst) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  threadgroup bfloat4* dst4 = (threadgroup bfloat4*)dst;
  dst4[0] = bfloat4(bfloat(float(a.x) * sc), bfloat(float(b.x) * sc), bfloat(float(c.x) * sc), bfloat(float(d.x) * sc));
  dst4[1] = bfloat4(bfloat(float(a.y) * sc), bfloat(float(b.y) * sc), bfloat(float(c.y) * sc), bfloat(float(d.y) * sc));
}

// 4 SGs, 2 rows/SG -> 8 rows/TG; handles K=5376 (any multiple of 32).
kernel void nvfp4_dense_gemv(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = (tg.x * 4u + sg) * 2u;
  const uint r = tg.y;
  if (r >= a.M || row0 >= a.N) return;

  const uint K = a.K;
  const uint K4 = K >> 5;
  const uint r1 = min(row0 + 1u, a.N - 1u);
  const device bfloat4* x4 = (const device bfloat4*)(X + size_t(r) * K);
  const device uint2* w0 = (const device uint2*)(W + size_t(row0) * (K >> 1));
  const device uint2* w1 = (const device uint2*)(W + size_t(r1) * (K >> 1));
  const device uchar2* s0 = (const device uchar2*)(S + size_t(row0) * (K >> 4));
  const device uchar2* s1 = (const device uchar2*)(S + size_t(r1) * (K >> 4));

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint kblk = lane; kblk < K4; kblk += 32u) {
    const uint x_off4 = kblk * 8u;
    bfloat4 xv[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) xv[i] = x4[x_off4 + i];

    const uint4 wv0 = uint4(w0[kblk * 2u], w0[kblk * 2u + 1u]);
    const uchar2 sv0 = s0[kblk];
    const float p0a = dense_e2m1_dot8(xv[0], xv[1], wv0.x) + dense_e2m1_dot8(xv[2], xv[3], wv0.y);
    const float p0b = dense_e2m1_dot8(xv[4], xv[5], wv0.z) + dense_e2m1_dot8(xv[6], xv[7], wv0.w);
    acc0 = fma(p0b, dense_nvfp4_e4m3_x16384(sv0.y), fma(p0a, dense_nvfp4_e4m3_x16384(sv0.x), acc0));

    const uint4 wv1 = uint4(w1[kblk * 2u], w1[kblk * 2u + 1u]);
    const uchar2 sv1 = s1[kblk];
    const float p1a = dense_e2m1_dot8(xv[0], xv[1], wv1.x) + dense_e2m1_dot8(xv[2], xv[3], wv1.y);
    const float p1b = dense_e2m1_dot8(xv[4], xv[5], wv1.z) + dense_e2m1_dot8(xv[6], xv[7], wv1.w);
    acc1 = fma(p1b, dense_nvfp4_e4m3_x16384(sv1.y), fma(p1a, dense_nvfp4_e4m3_x16384(sv1.x), acc1));
  }

  const float v0 = simd_sum(acc0) * a.scale;
  const float v1 = simd_sum(acc1) * a.scale;
  if (lane == 0u) {
    device bfloat* y = Y + size_t(r) * a.N + row0;
    y[0] = apply_dense_act(v0, a.act_relu2);
    if (row0 + 1u < a.N) y[1] = apply_dense_act(v1, a.act_relu2);
  }
}

// Batched weight-sharing NVFP4 dense GEMV (up to 4 rows/TG, 2 cols/SG -> 8 cols/TG)
kernel void nvfp4_dense_gemv_m4(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row0 = (tg.x * 4u + sg) * 2u;
  const uint m0 = tg.y * 4u;
  if (m0 >= a.M || row0 >= a.N) return;
  const uint m_cnt = min(4u, a.M - m0);

  const uint K = a.K;
  const uint K4 = K >> 5;
  const uint r1 = min(row0 + 1u, a.N - 1u);
  const device uint2* w0 = (const device uint2*)(W + size_t(row0) * (K >> 1));
  const device uint2* w1 = (const device uint2*)(W + size_t(r1) * (K >> 1));
  const device uchar2* s0 = (const device uchar2*)(S + size_t(row0) * (K >> 4));
  const device uchar2* s1 = (const device uchar2*)(S + size_t(r1) * (K >> 4));

  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint kblk = lane; kblk < K4; kblk += 32u) {
    const uint x_off4 = kblk * 8u;
    const uint4 wv0 = uint4(w0[kblk * 2u], w0[kblk * 2u + 1u]);
    const uchar2 sv0 = s0[kblk];
    const float sc0a = dense_nvfp4_e4m3_x16384(sv0.x), sc0b = dense_nvfp4_e4m3_x16384(sv0.y);
    const uint4 wv1 = uint4(w1[kblk * 2u], w1[kblk * 2u + 1u]);
    const uchar2 sv1 = s1[kblk];
    const float sc1a = dense_nvfp4_e4m3_x16384(sv1.x), sc1b = dense_nvfp4_e4m3_x16384(sv1.y);

    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
      if (m < m_cnt) {
        const device bfloat4* xm = (const device bfloat4*)(X + size_t(m0 + m) * K) + x_off4;
        bfloat4 xv[8];
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) xv[i] = xm[i];
        const float p0a = dense_e2m1_dot8(xv[0], xv[1], wv0.x) + dense_e2m1_dot8(xv[2], xv[3], wv0.y);
        const float p0b = dense_e2m1_dot8(xv[4], xv[5], wv0.z) + dense_e2m1_dot8(xv[6], xv[7], wv0.w);
        a0[m] = fma(p0b, sc0b, fma(p0a, sc0a, a0[m]));
        const float p1a = dense_e2m1_dot8(xv[0], xv[1], wv1.x) + dense_e2m1_dot8(xv[2], xv[3], wv1.y);
        const float p1b = dense_e2m1_dot8(xv[4], xv[5], wv1.z) + dense_e2m1_dot8(xv[6], xv[7], wv1.w);
        a1[m] = fma(p1b, sc1b, fma(p1a, sc1a, a1[m]));
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < 4u; ++m) {
    if (m < m_cnt) {
      const float v0 = simd_sum(a0[m]) * a.scale;
      const float v1 = simd_sum(a1[m]) * a.scale;
      if (lane == 0u) {
        device bfloat* y = Y + size_t(m0 + m) * a.N + row0;
        y[0] = apply_dense_act(v0, a.act_relu2);
        if (row0 + 1u < a.N) y[1] = apply_dense_act(v1, a.act_relu2);
      }
    }
  }
}

kernel void nvfp4_dense_gemm_mma(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint m0 = tg.y * 32u;
  const uint n0 = tg.x * 32u;
  if (m0 >= a.M || n0 >= a.N) return;
  const uint m_cnt = min(32u, a.M - m0);
  const uint n_cnt = min(32u, a.N - n0);

  threadgroup bfloat tg_x[32][64];
  threadgroup bfloat tg_w[32][64];

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  simdgroup_float8x8 acc[2][2];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi)
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni)
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint xm_row0 = tid >> 4;
  const uint xm_col4 = (tid & 15u) * 4u;
  const uint wr_row0 = tid >> 3;
  const uint q = tid & 7u;
  const uint K = a.K;
  const uint K_u32 = K >> 3;
  const uint K_s16 = K >> 4;
  const device uint* w_u32 = (const device uint*)W;

  for (uint k0 = 0; k0 < K; k0 += 64u) {
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint mr = xm_row0 + pass * 8u;
      threadgroup bfloat4* dx = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
      if (mr < m_cnt && (k0 + xm_col4) < K) {
        *dx = *(const device bfloat4*)(X + size_t(m0 + mr) * K + k0 + xm_col4);
      } else {
        *dx = bfloat4(bfloat(0.0f));
      }
    }

    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint rg = n0 + rs;
      if (rg < a.N && (k0 + q * 8u) < K) {
        const float sc = dense_nvfp4_e4m3_x16384(S[size_t(rg) * K_s16 + s_off]);
        dense_fp4_unpack8_bf16(w_u32[size_t(rg) * K_u32 + w_off], sc, &tg_w[rs][q * 8u]);
      } else {
        threadgroup bfloat4* dw = (threadgroup bfloat4*)(&tg_w[rs][q * 8u]);
        dw[0] = bfloat4(bfloat(0.0f));
        dw[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0; ks < 64u; ks += 8u) {
      simdgroup_bfloat8x8 mx0, mx1;
      simdgroup_load(mx0, &tg_x[sg_m * 16u + 0u][ks], 64);
      simdgroup_load(mx1, &tg_x[sg_m * 16u + 8u][ks], 64);
      #pragma unroll
      for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_bfloat8x8 mw;
        simdgroup_load(mw, &tg_w[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][ni], mx0, mw, acc[0][ni]);
        simdgroup_multiply_accumulate(acc[1][ni], mx1, mw, acc[1][ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_out = (threadgroup float*)&tg_w[0][0];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi)
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni)
      simdgroup_store(acc[mi][ni], tg_out + (sg_m * 16u + mi * 8u) * 32u + (sg_n * 16u + ni * 8u), 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    if (c < n_cnt) {
      Y[size_t(m0 + m) * a.N + (n0 + c)] = apply_dense_act(tg_out[m * 32u + c] * a.scale, a.act_relu2);
    }
  }
}

// ============================================================================
// 6. M5 NAX Dedicated LatentMoE Prefill Kernels (BM=32, BN=128, BK=32, 4 SGs)
//    WM=1, WN=4 -> ALL 4 SGs active even when m_cnt <= 16; 2x W register reuse
//    when m_cnt > 16; half the X traffic; 11.5 KB bank-conflict-free TG SRAM!
// ============================================================================
inline void nv_frag_get_tg(thread tfp::frag<bfloat>& f, const threadgroup bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  tfp::frag_get_tg(f, p, ld, r, c, home);
#else
  tfp::frag_get(f, p, ld, r, c, home);
#endif
}

inline void nv_frag_get_tg_t(thread tfp::frag<bfloat>& f, const threadgroup bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  tfp::frag_get_tg(f, p, ld, r, c, home);
#else
  tfp::frag_get_t(f, p, ld, r, c, home);
#endif
}

// Indirect up_proj + ReLU^2 NAX prefill (no gate_proj):
// grid = (ceil(inter / 128), n_tiles, 1), TG = (128, 1, 1) [1x4 SGs, each SG owns 32x32]
kernel void nvfp4_up_relu2_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device NvFp4ExpertPtrs* EXPS [[buffer(1)]],
    const device NvGroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant NvGroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const NvGroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, 32u);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[32];
  threadgroup uint tg_slot[32];
  threadgroup bfloat tg_x[32][36];
  threadgroup bfloat tg_w[128][36];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 128u;
  const NvFp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.hidden;
  const uint K_u32 = K >> 3;
  const uint K_s16 = K >> 4;
  const device uint* wu_base = (const device uint*)ep.wu;
  const device uchar* su_base = (const device uchar*)ep.su;

  const bool has_hi = (m_cnt > 16u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> acc0_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc1_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc0_hi = tfp::frag<float>(0.0f);
  tfp::frag<float> acc1_hi = tfp::frag<float>(0.0f);

  const uint xm_row0 = tid >> 3;         // 0..15
  const uint xm_col4 = (tid & 7u) * 4u;  // 0..28
  const uint wr_row0 = tid >> 2;         // 0..31
  const uint q = tid & 3u;               // 0..3 (8 weights = 1 u32)

  for (uint k0 = 0; k0 < K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = xm_row0 + pass * 16u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
      if (mr < m_cnt && (k0 + xm_col4) < K) {
        *dst4 = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint rs = wr_row0 + pass * 32u;
      const uint rg = n0 + rs;
      if (rg < a.inter && (k0 + q * 8u) < K) {
        const float sc_u = dense_nvfp4_e4m3_x16384(su_base[size_t(rg) * K_s16 + s_off]);
        dense_fp4_unpack8_bf16(wu_base[size_t(rg) * K_u32 + w_off], sc_u, &tg_w[rs][q * 8u]);
      } else {
        threadgroup bfloat4* du = (threadgroup bfloat4*)(&tg_w[rs][q * 8u]);
        du[0] = bfloat4(bfloat(0.0f));
        du[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TF_UNROLL
    for (short ks = 0; ks < 32; ks += 16) {
      tfp::frag<bfloat> fa_lo, fb0, fb1;
      nv_frag_get_tg_t(fb0, &tg_w[0][0], 36, int(sg * 32u + 0u), ks, home);
      nv_frag_get_tg_t(fb1, &tg_w[0][0], 36, int(sg * 32u + 16u), ks, home);
      nv_frag_get_tg(fa_lo, &tg_x[0][0], 36, 0, ks, home);
      tfp::mma_16x32<false, true>(acc0_lo, acc1_lo, fa_lo, fb0, fb1);
      if (has_hi) {
        tfp::frag<bfloat> fa_hi;
        nv_frag_get_tg(fa_hi, &tg_x[0][0], 36, 16, ks, home);
        tfp::mma_16x32<false, true>(acc0_hi, acc1_hi, fa_hi, fb0, fb1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float s2 = ep.s2_u;
  const uint c_base0 = n0 + sg * 32u + uint(home.x);
  const uint c_base1 = c_base0 + 16u;

  {
    const uint r_lo = uint(home.y);
    const uint r_hi = r_lo + 8u;
    const bool lo_ok = (r_lo < m_cnt);
    const bool hi_ok = (r_hi < m_cnt);
    const uint slot_lo = lo_ok ? tg_slot[r_lo] : 0u;
    const uint slot_hi = hi_ok ? tg_slot[r_hi] : 0u;
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const bool is_hi = ((e >> 2) != 0);
      if (is_hi ? hi_ok : lo_ok) {
        const uint slot = is_hi ? slot_hi : slot_lo;
        const uint col0 = c_base0 + uint(TF_COL(e));
        const uint col1 = c_base1 + uint(TF_COL(e));
        if (col0 < a.inter) {
          const float r0 = max(acc0_lo[e] * s2, 0.0f);
          ACT[size_t(slot) * a.inter + col0] = bfloat(r0 * r0);
        }
        if (col1 < a.inter) {
          const float r1 = max(acc1_lo[e] * s2, 0.0f);
          ACT[size_t(slot) * a.inter + col1] = bfloat(r1 * r1);
        }
      }
    }
  }
  if (has_hi) {
    const uint r_lo = 16u + uint(home.y);
    const uint r_hi = r_lo + 8u;
    const bool lo_ok = (r_lo < m_cnt);
    const bool hi_ok = (r_hi < m_cnt);
    const uint slot_lo = lo_ok ? tg_slot[r_lo] : 0u;
    const uint slot_hi = hi_ok ? tg_slot[r_hi] : 0u;
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const bool is_hi = ((e >> 2) != 0);
      if (is_hi ? hi_ok : lo_ok) {
        const uint slot = is_hi ? slot_hi : slot_lo;
        const uint col0 = c_base0 + uint(TF_COL(e));
        const uint col1 = c_base1 + uint(TF_COL(e));
        if (col0 < a.inter) {
          const float r0 = max(acc0_hi[e] * s2, 0.0f);
          ACT[size_t(slot) * a.inter + col0] = bfloat(r0 * r0);
        }
        if (col1 < a.inter) {
          const float r1 = max(acc1_hi[e] * s2, 0.0f);
          ACT[size_t(slot) * a.inter + col1] = bfloat(r1 * r1);
        }
      }
    }
  }
}

// Indirect down_proj NAX prefill:
// grid = (ceil(hidden / 128), n_tiles, 1), TG = (128, 1, 1) [1x4 SGs, each SG owns 32x32]
kernel void nvfp4_down_proj_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device NvFp4ExpertPtrs* EXPS [[buffer(1)]],
    const device NvGroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* SLOT_OUT [[buffer(4)]],
    constant NvGroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const NvGroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, 32u);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[32];
  threadgroup bfloat tg_a[32][36];
  threadgroup bfloat tg_wd[128][36];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 128u;
  const NvFp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.inter;
  const uint K_u32 = K >> 3;
  const uint K_s16 = K >> 4;
  const device uint* wd_base = (const device uint*)ep.wd;
  const device uchar* sd_base = (const device uchar*)ep.sd;

  const bool has_hi = (m_cnt > 16u);
  const short2 home = tfp::frag_home(ushort(lane));
  tfp::frag<float> acc0_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc1_lo = tfp::frag<float>(0.0f);
  tfp::frag<float> acc0_hi = tfp::frag<float>(0.0f);
  tfp::frag<float> acc1_hi = tfp::frag<float>(0.0f);

  const uint am_row0 = tid >> 3;
  const uint am_col4 = (tid & 7u) * 4u;
  const uint wr_row0 = tid >> 2;
  const uint q = tid & 3u;

  for (uint k0 = 0; k0 < K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = am_row0 + pass * 16u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_a[mr][am_col4]);
      if (mr < m_cnt && (k0 + am_col4) < K) {
        *dst4 = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint rs = wr_row0 + pass * 32u;
      const uint cg = n0 + rs;
      if (cg < a.hidden && (k0 + q * 8u) < K) {
        const float sc_d = dense_nvfp4_e4m3_x16384(sd_base[size_t(cg) * K_s16 + s_off]);
        dense_fp4_unpack8_bf16(wd_base[size_t(cg) * K_u32 + w_off], sc_d, &tg_wd[rs][q * 8u]);
      } else {
        threadgroup bfloat4* dd = (threadgroup bfloat4*)(&tg_wd[rs][q * 8u]);
        dd[0] = bfloat4(bfloat(0.0f));
        dd[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TF_UNROLL
    for (short ks = 0; ks < 32; ks += 16) {
      tfp::frag<bfloat> fa_lo, fb0, fb1;
      nv_frag_get_tg_t(fb0, &tg_wd[0][0], 36, int(sg * 32u + 0u), ks, home);
      nv_frag_get_tg_t(fb1, &tg_wd[0][0], 36, int(sg * 32u + 16u), ks, home);
      nv_frag_get_tg(fa_lo, &tg_a[0][0], 36, 0, ks, home);
      tfp::mma_16x32<false, true>(acc0_lo, acc1_lo, fa_lo, fb0, fb1);
      if (has_hi) {
        tfp::frag<bfloat> fa_hi;
        nv_frag_get_tg(fa_hi, &tg_a[0][0], 36, 16, ks, home);
        tfp::mma_16x32<false, true>(acc0_hi, acc1_hi, fa_hi, fb0, fb1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float s2 = ep.s2_d;
  const uint c_base0 = n0 + sg * 32u + uint(home.x);
  const uint c_base1 = c_base0 + 16u;

  {
    const uint r_lo = uint(home.y);
    const uint r_hi = r_lo + 8u;
    const bool lo_ok = (r_lo < m_cnt);
    const bool hi_ok = (r_hi < m_cnt);
    const uint slot_lo = lo_ok ? tg_slot[r_lo] : 0u;
    const uint slot_hi = hi_ok ? tg_slot[r_hi] : 0u;
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const bool is_hi = ((e >> 2) != 0);
      if (is_hi ? hi_ok : lo_ok) {
        const uint slot = is_hi ? slot_hi : slot_lo;
        const uint col0 = c_base0 + uint(TF_COL(e));
        const uint col1 = c_base1 + uint(TF_COL(e));
        if (col0 < a.hidden) SLOT_OUT[size_t(slot) * a.hidden + col0] = bfloat(acc0_lo[e] * s2);
        if (col1 < a.hidden) SLOT_OUT[size_t(slot) * a.hidden + col1] = bfloat(acc1_lo[e] * s2);
      }
    }
  }
  if (has_hi) {
    const uint r_lo = 16u + uint(home.y);
    const uint r_hi = r_lo + 8u;
    const bool lo_ok = (r_lo < m_cnt);
    const bool hi_ok = (r_hi < m_cnt);
    const uint slot_lo = lo_ok ? tg_slot[r_lo] : 0u;
    const uint slot_hi = hi_ok ? tg_slot[r_hi] : 0u;
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const bool is_hi = ((e >> 2) != 0);
      if (is_hi ? hi_ok : lo_ok) {
        const uint slot = is_hi ? slot_hi : slot_lo;
        const uint col0 = c_base0 + uint(TF_COL(e));
        const uint col1 = c_base1 + uint(TF_COL(e));
        if (col0 < a.hidden) SLOT_OUT[size_t(slot) * a.hidden + col0] = bfloat(acc0_hi[e] * s2);
        if (col1 < a.hidden) SLOT_OUT[size_t(slot) * a.hidden + col1] = bfloat(acc1_hi[e] * s2);
      }
    }
  }
}

// ============================================================================
// 7. Exact Sigmoid + Bias Top-K Router (E <= 1024, topk <= 32)
// Exact port of CUDA nemotron_latent.cu:tf_super_topk!
// grid = (rows, 1, 1) TGs, TG = (32, 1, 1)
// ============================================================================
inline bool route_beats(float v, uint i, float bv, uint bi) {
  return (v > bv) || (v == bv && i < bi);
}

kernel void nvfp4_route_topk_f32(
    const device float* LOGITS [[buffer(0)]],
    const device float* BIAS [[buffer(1)]],
    device uint* IDX [[buffer(2)]],
    device float* WT [[buffer(3)]],
    constant RouteArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint r = tg.x;
  if (r >= a.rows) return;
  const uint E = a.experts;
  const uint TOPK = a.topk;

  float score[32];
  float sel[32];
  const device float* row_l = LOGITS + size_t(r) * E;
  #pragma unroll
  for (uint c = 0; c < 32u; ++c) {
    const uint e = lane + 32u * c;
    score[c] = 0.0f;
    sel[c] = -INFINITY;
    if (e < E) {
      const float logit = row_l[e];
      const float sc = 1.0f / (1.0f + precise::exp(-logit));
      score[c] = sc;
      const float v = sc + BIAS[e];
      sel[c] = isnan(v) ? -INFINITY : v;
    }
  }

  float total = 0.0f;
  float mine = 0.0f;
  uint mine_id = 0u;
  for (uint k = 0; k < TOPK; ++k) {
    float bv = -INFINITY;
    uint bi = 0x7FFFFFFFu;
    #pragma unroll
    for (uint c = 0; c < 32u; ++c) {
      const uint e = lane + 32u * c;
      if (e < E && route_beats(sel[c], e, bv, bi)) {
        bv = sel[c];
        bi = e;
      }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oi = simd_shuffle_xor(bi, off);
      if (route_beats(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    float p = 0.0f;
    #pragma unroll
    for (uint c = 0; c < 32u; ++c) {
      if (bi == lane + 32u * c) {
        p = score[c];
        sel[c] = -INFINITY;
      }
    }
    p = simd_shuffle(p, bi & 31u);
    if (lane == k) {
      mine = p;
      mine_id = bi;
    }
    total += p;
  }

  if (lane >= TOPK) return;
  const float w = (a.norm_topk != 0u) ? ((mine / (total + 1e-20f)) * a.scaling) : (mine * a.scaling);
  IDX[size_t(r) * TOPK + lane] = mine_id;
  WT[size_t(r) * TOPK + lane] = w;
}

// ============================================================================
// 8. 100% GPU-Side Expert Tile Builder for Zero-Sync Indirect Prefill
// Single 256-thread TG -> writes GroupedTile[], SLOTS[], ind_gu, ind_dn, GroupedArgs!
// ============================================================================
kernel void nvfp4_build_tiles_indirect(
    const device uint* IDS [[buffer(0)]],
    device NvGroupedTile* TILES [[buffer(1)]],
    device uint* SLOTS [[buffer(2)]],
    device uint* IND_GU [[buffer(3)]],     // 3 u32: { gx, n_tiles, 1 }
    device uint* IND_DN [[buffer(4)]],     // 3 u32: { gx, n_tiles, 1 }
    device NvGroupedArgs* OUT_ARGS [[buffer(5)]],
    constant TileBuildArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint cnt[512];
  threadgroup atomic_uint cur[512];

  const uint E = a.experts;
  const uint pairs = a.rows * a.topk;
  for (uint e = tid; e < E; e += 256u) {
    atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tid; s < pairs; s += 256u) {
    const uint e = IDS[s];
    if (e < E) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint run = 0u;
    uint nt = 0u;
    const uint bm = a.tile_bm;
    for (uint e = 0; e < E; ++e) {
      atomic_store_explicit(&cur[e], run, memory_order_relaxed);
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      for (uint p = 0; p < c; p += bm) {
        TILES[nt] = NvGroupedTile{ e, run + p, min(bm, c - p), 0u };
        nt += 1u;
      }
      run += c;
    }
    // tile_bm >= 32 -> M5 NAX kernels with BN = 128; tile_bm == 8 -> grouped kernels (BN = 4 / 8)
    const uint gu_gx = (bm >= 32u) ? ((a.inter + 127u) / 128u) : ((a.inter + 3u) / 4u);
    const uint dn_gx = (bm >= 32u) ? ((a.hidden + 127u) / 128u) : ((a.hidden + 7u) / 8u);
    IND_GU[0] = gu_gx;
    IND_GU[1] = nt;
    IND_GU[2] = 1u;
    IND_DN[0] = dn_gx;
    IND_DN[1] = nt;
    IND_DN[2] = 1u;
    OUT_ARGS[0] = NvGroupedArgs{
      a.hidden, a.inter, 0u, E, a.topk, a.rows, nt, a.act_mode,
      1.0f, 1.0f, a.scale_d, a.act_limit, a.act_alpha, 0.0f, 0.0f, 0.0f
    };
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint s = tid; s < pairs; s += 256u) {
    const uint e = IDS[s];
    if (e < E) {
      const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
      SLOTS[pos] = s;
    }
  }
}
