// SPDX-License-Identifier: Apache-2.0
// MiniMax-M3-NVFP4 standalone Metal 4 dense & NAX prefill kernels:
//   - BF16 embed lookup (bf16 -> f32)
//   - Fast BF16 LM-head GEMV (uint4 16B coalesced loads; RT=1 [SG=1,RPS=1], RT=2,4,8 [hoisted W])
//   - Fast MXFP8 g32 (F8_E4M3 + per-row U8 UE8M0) decode GEMV (RT=1 [SG=1,RPS=1 -> 971 GB/s], RT=2,4,8 [hoisted FP8 dequant])
//   - Metal 4 NAX (mpp::tensor_ops 16x32x16) MXFP8 g32 prefill (BM=64, BN=64, BK=32 -> 85 TFLOPS) + simdgroup_matrix fallback
//   - Metal 4 NAX (mpp::tensor_ops 16x32x16) Routed NVFP4 SwiGLU-OAI gate+up & down prefill (BM=32, BN=64, BK=32 -> 3.0x speedup, 0-ULP)
//   - Fused MoE routed+shared residual add + Gemma RMSNorm
//   - GPU-side GroupedTile + indirect dispatch builder (zero CPU sync)
//   - Dense attention helpers (L0..L2 full-context bitmap + 64-split decode vec)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#ifdef MM_HAS_NAX
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct MmDenseArgs {
  uint N;
  uint K;
  uint R;
  uint extra;
};

struct MmAdd2Args {
  uint rows;
  uint width;
  float eps;
  uint pad;
};

struct MmTileBuildArgs {
  uint experts;
  uint slots;
  uint bm;
  uint max_tiles;
  uint gu_gx;
  uint dn_gx;
  uint pad0;
  uint pad1;
};

struct MmGroupedTile {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct MmFp4ExpertPtrs {
  uint64_t wg;
  uint64_t sg;
  uint64_t wu;
  uint64_t su;
  uint64_t wd;
  uint64_t sd;
  float s2_g;
  float s2_u;
  float s2_d;
  float pad;
};

struct MmGroupedArgs {
  uint hidden, inter, e_start, e_count, topk, n_rows, n_tiles, act_mode;
  float scale_g, scale_u, scale_d, act_limit;
  float act_alpha, pad0, pad1, pad2;
};

struct MmDenseVecArgs {
  uint rows;
  uint pos;
  uint heads;
  uint groups;
  uint topk;
  float scale;
  uint sel;
  uint all;
};

// Exact OCP UE8M0 scale multiplied by 256.0f (undoes half2's 2^-8 shift from E4M3).
inline float mm_ue8m0_x256(uint code) {
  if (code == 255u) return NAN;
  return (code <= 246u) ? as_type<float>((code + 8u) << 23)
                        : (as_type<float>(code << 23) * 256.0f);
}

// Two E4M3FN codes (bytes 0 and 2 of word) as a half2 holding value / 256.
inline half2 mm_e4m3_h2(uint word) {
  return as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8));
}

// 32-element unscaled dot product between bfloat4[8] activations and 32 FP8 E4M3 weights (scaled by 2^-8).
inline float mm_mxfp8_dot32_unscaled(const thread bfloat4 x[8], uint4 w0, uint4 w1) {
  float4 s0 = float4(0.0f);
  float4 s1 = float4(0.0f);
  #pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    const uint u0 = w0[j];
    const half2 a0 = mm_e4m3_h2(u0);
    const half2 b0 = mm_e4m3_h2(u0 >> 8);
    s0 = fma(float4(x[j]), float4(float(a0.x), float(b0.x), float(a0.y), float(b0.y)), s0);
    const uint u1 = w1[j];
    const half2 a1 = mm_e4m3_h2(u1);
    const half2 b1 = mm_e4m3_h2(u1 >> 8);
    s1 = fma(float4(x[4u + j]), float4(float(a1.x), float(b1.x), float(a1.y), float(b1.y)), s1);
  }
  const float4 t = s0 + s1;
  return (t.x + t.y) + (t.z + t.w);
}

// ============================================================================
// 1. BF16 Embedding Lookup -> FP32 Residual
// grid = (ceil(hidden/4), n_rows, 1) threads
// ============================================================================
[[kernel]] void mm_nvfp4_embed_bf16(
    const device uint* IDS [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    constant MmDenseArgs& a [[buffer(2)]],
    device float* RESID [[buffer(3)]],
    uint2 p [[thread_position_in_grid]]) {
  const uint c4 = p.x;
  const uint r = p.y;
  if (r >= a.R || (c4 * 4u) >= a.N) return;
  const uint id = IDS[r];
  const bfloat4 v = *(const device bfloat4*)(W + size_t(id) * a.N + c4 * 4u);
  *(device float4*)(RESID + size_t(r) * a.N + c4 * 4u) = float4(v);
}

// ============================================================================
// 2. Fast BF16 LM-Head GEMV (16-byte coalesced uint4 loads, RT = 1, 2, 4, 8)
// RT=1: SG=1, RPS=1 (32 threads/TG); RT=2,4,8: SG=4, RPS=1 (128 threads/TG, hoisted W)
// ============================================================================
template <uint RT, uint SG>
[[kernel]] void mm_nvfp4_bf16_matvec(
    const device uint4* X [[buffer(0)]],
    const device uint4* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant MmDenseArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * SG + sg;
  if (row >= a.N) return;
  const uint r0 = tg.y * RT;
  if (r0 >= a.R) return;
  const uint nr = min(RT, a.R - r0);
  const uint K8 = a.K >> 3; // uint4s per row (8 bfloats = 16 bytes)

  float4 acc0[RT];
  float4 acc1[RT];
  #pragma unroll
  for (uint m = 0; m < RT; ++m) {
    acc0[m] = float4(0.0f);
    acc1[m] = float4(0.0f);
  }

  const device uint4* wr = W + size_t(row) * K8;
  for (uint k8 = lane; k8 < K8; k8 += 32u) {
    const uint4 wv = wr[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    if (RT == 1u) {
      const uint4 xv = X[size_t(r0) * K8 + k8];
      acc0[0] = fma(float4(as_type<bfloat4>(xv.xy)), w0, acc0[0]);
      acc1[0] = fma(float4(as_type<bfloat4>(xv.zw)), w1, acc1[0]);
    } else {
      #pragma unroll
      for (uint m = 0; m < RT; ++m) {
        if (m < nr) {
          const uint4 xv = X[size_t(r0 + m) * K8 + k8];
          acc0[m] = fma(float4(as_type<bfloat4>(xv.xy)), w0, acc0[m]);
          acc1[m] = fma(float4(as_type<bfloat4>(xv.zw)), w1, acc1[m]);
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < RT; ++m) {
    if (m < nr) {
      const float4 t = acc0[m] + acc1[m];
      const float s = simd_sum((t.x + t.y) + (t.z + t.w));
      if (lane == 0u) Y[size_t(r0 + m) * a.N + row] = bfloat(s);
    }
  }
}

template [[host_name("mm_nvfp4_bf16_mv_r1")]] [[kernel]] decltype(mm_nvfp4_bf16_matvec<1, 1>) mm_nvfp4_bf16_matvec<1, 1>;
template [[host_name("mm_nvfp4_bf16_mv_r2")]] [[kernel]] decltype(mm_nvfp4_bf16_matvec<2, 4>) mm_nvfp4_bf16_matvec<2, 4>;
template [[host_name("mm_nvfp4_bf16_mv_r4")]] [[kernel]] decltype(mm_nvfp4_bf16_matvec<4, 4>) mm_nvfp4_bf16_matvec<4, 4>;
template [[host_name("mm_nvfp4_bf16_mv_r8")]] [[kernel]] decltype(mm_nvfp4_bf16_matvec<8, 4>) mm_nvfp4_bf16_matvec<8, 4>;

// ============================================================================
// 3. Fast MXFP8 g32 Decode GEMV (F8_E4M3 [N, K] + U8 UE8M0 [N, K/32])
// 1 lane = 1 group of 32 weights -> 1024 K elements / SIMDgroup step (8B uint2 loads)
// RT=1: SG=1, RPS=1 (971 GB/s cold DRAM on M5 Ultra); RT=2,4,8: hoisted FP8 dequant!
// ============================================================================
template <uint RT, uint SG>
[[kernel]] void mm_nvfp4_mxfp8_matvec(
    const device bfloat* X [[buffer(0)]],
    const device uint2* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant MmDenseArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.x * SG + sg;
  if (row >= a.N) return;
  const uint r0 = tg.y * RT;
  if (r0 >= a.R) return;
  const uint nr = min(RT, a.R - r0);
  const uint groups = a.K >> 5;
  const uint w_stride8 = a.K >> 3; // uint2s per row (8-byte aligned for all safetensors)

  float acc[RT];
  #pragma unroll
  for (uint m = 0; m < RT; ++m) acc[m] = 0.0f;

  const device uint2* wr = W + size_t(row) * w_stride8;
  const device uchar* sr = S + size_t(row) * groups;

  for (uint g = lane; g < groups; g += 32u) {
    const uint k_off = g << 5;
    const size_t w_at = size_t(g) << 2;
    const uint4 w0 = uint4(wr[w_at], wr[w_at + 1u]);
    const uint4 w1 = uint4(wr[w_at + 2u], wr[w_at + 3u]);
    const float sc = mm_ue8m0_x256(sr[g]);

    if (RT == 1u) {
      bfloat4 xv[8];
      const device bfloat4* xp = (const device bfloat4*)(X + size_t(r0) * a.K + k_off);
      #pragma unroll
      for (uint i = 0; i < 8u; ++i) xv[i] = xp[i];
      acc[0] = fma(mm_mxfp8_dot32_unscaled(xv, w0, w1), sc, acc[0]);
    } else {
      // Hoist FP8 E4M3 dequant ONCE across all RT rows (4x-8x ALU reduction for C=4/C=8!)
      float4 wf[8];
      #pragma unroll
      for (uint j = 0; j < 4u; ++j) {
        const uint u0 = w0[j];
        const half2 a0 = mm_e4m3_h2(u0), b0 = mm_e4m3_h2(u0 >> 8);
        wf[j] = float4(float(a0.x), float(b0.x), float(a0.y), float(b0.y));
        const uint u1 = w1[j];
        const half2 a1 = mm_e4m3_h2(u1), b1 = mm_e4m3_h2(u1 >> 8);
        wf[4u + j] = float4(float(a1.x), float(b1.x), float(a1.y), float(b1.y));
      }
      #pragma unroll
      for (uint m = 0; m < RT; ++m) {
        if (m < nr) {
          const device bfloat4* xp = (const device bfloat4*)(X + size_t(r0 + m) * a.K + k_off);
          float4 s0 = float4(0.0f);
          float4 s1 = float4(0.0f);
          #pragma unroll
          for (uint j = 0; j < 4u; ++j) {
            s0 = fma(float4(xp[j]), wf[j], s0);
            s1 = fma(float4(xp[4u + j]), wf[4u + j], s1);
          }
          const float4 t = s0 + s1;
          acc[m] = fma((t.x + t.y) + (t.z + t.w), sc, acc[m]);
        }
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < RT; ++m) {
    if (m < nr) {
      const float s = simd_sum(acc[m]);
      if (lane == 0u) Y[size_t(r0 + m) * a.N + row] = bfloat(s);
    }
  }
}

template [[host_name("mm_nvfp4_mxfp8_mv_r1")]] [[kernel]] decltype(mm_nvfp4_mxfp8_matvec<1, 1>) mm_nvfp4_mxfp8_matvec<1, 1>;
template [[host_name("mm_nvfp4_mxfp8_mv_r2")]] [[kernel]] decltype(mm_nvfp4_mxfp8_matvec<2, 4>) mm_nvfp4_mxfp8_matvec<2, 4>;
template [[host_name("mm_nvfp4_mxfp8_mv_r4")]] [[kernel]] decltype(mm_nvfp4_mxfp8_matvec<4, 4>) mm_nvfp4_mxfp8_matvec<4, 4>;
template [[host_name("mm_nvfp4_mxfp8_mv_r8")]] [[kernel]] decltype(mm_nvfp4_mxfp8_matvec<8, 4>) mm_nvfp4_mxfp8_matvec<8, 4>;

// ============================================================================
// 4. MXFP8 g32 Prefill: Metal 4 NAX (85 TFLOPS) + simdgroup_matrix fallback
// ============================================================================
#ifdef MM_HAS_NAX
inline short2 mm_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline vec<bfloat, 8> mm_nax_get_tg(const threadgroup bfloat* p, int ld, int r, int c, short2 h) {
  const threadgroup bfloat* q = p + (r + h.y) * ld + (c + h.x);
  return vec<bfloat, 8>(*(const threadgroup bfloat4*)q, *(const threadgroup bfloat4*)(q + 8 * ld));
}

inline void mm_nax_mma_16x32(thread vec<float, 8>& lo, thread vec<float, 8>& hi,
                             thread const vec<bfloat, 8>& a,
                             thread const vec<bfloat, 8>& b0,
                             thread const vec<bfloat, 8>& b1) {
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma unroll
  for (short e = 0; e < 8; e++) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  #pragma unroll
  for (short e = 0; e < 8; e++) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

// Metal 4 NAX MXFP8 g32 Prefill: BM=64, BN=64, BK=32, 4 SGs (128 threads), 8 KB TG SRAM, direct fragment store.
// grid = (ceil(N / 64), ceil(R / 64), 1), TG = (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]] void mm_nvfp4_mxfp8_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant MmDenseArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint n0 = tg.x * 64u;
  const uint m0 = tg.y * 64u;
  if (n0 >= a.N || m0 >= a.R) return;

  threadgroup bfloat tg_x[64 * 32]; // 4 KB
  threadgroup bfloat tg_w[64 * 32]; // 4 KB

  const uint sg_m = sg >> 1; // 0..1 -> 32 rows (2 x 16)
  const uint sg_n = sg & 1u; // 0..1 -> 32 cols
  const short2 home = mm_nax_home(ushort(lane));

  vec<float, 8> acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

  const uint xm_r0 = tid >> 3;        // 0..15
  const uint xm_c4 = (tid & 7u) * 4u; // 0..28
  const uint wr_r0 = tid >> 2;        // 0..31
  const uint wr_q  = tid & 3u;        // 0..3 (8 bytes each)
  const uint groups = a.K >> 5;

  for (uint k0 = 0; k0 < a.K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint mr = xm_r0 + pass * 16u;
      threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_x + mr * 32u + xm_c4);
      if ((m0 + mr) < a.R && (k0 + xm_c4) < a.K) {
        *dst = *(const device bfloat4*)(X + size_t(m0 + mr) * a.K + k0 + xm_c4);
      } else {
        *dst = bfloat4(bfloat(0.0f));
      }
    }
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint wr = wr_r0 + pass * 32u;
      const uint rg = n0 + wr;
      threadgroup bfloat4* wdst = (threadgroup bfloat4*)(tg_w + wr * 32u + wr_q * 8u);
      if (rg < a.N && (k0 + wr_q * 8u) < a.K) {
        const uint2 raw = *(const device uint2*)(W + size_t(rg) * a.K + k0 + wr_q * 8u);
        const float sc = mm_ue8m0_x256(S[size_t(rg) * groups + (k0 >> 5)]);
        const half2 a0 = mm_e4m3_h2(raw.x), b0 = mm_e4m3_h2(raw.x >> 8);
        const half2 a1 = mm_e4m3_h2(raw.y), b1 = mm_e4m3_h2(raw.y >> 8);
        wdst[0] = bfloat4(bfloat(float(a0.x) * sc), bfloat(float(b0.x) * sc),
                          bfloat(float(a0.y) * sc), bfloat(float(b0.y) * sc));
        wdst[1] = bfloat4(bfloat(float(a1.x) * sc), bfloat(float(b1.x) * sc),
                          bfloat(float(a1.y) * sc), bfloat(float(b1.y) * sc));
      } else {
        wdst[0] = bfloat4(bfloat(0.0f));
        wdst[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const vec<bfloat, 8> x0 = mm_nax_get_tg(tg_x, 32, int(sg_m * 32u + 0u),  ks, home);
      const vec<bfloat, 8> x1 = mm_nax_get_tg(tg_x, 32, int(sg_m * 32u + 16u), ks, home);
      const vec<bfloat, 8> w0 = mm_nax_get_tg(tg_w, 32, int(sg_n * 32u + 0u),  ks, home);
      const vec<bfloat, 8> w1 = mm_nax_get_tg(tg_w, 32, int(sg_n * 32u + 16u), ks, home);
      mm_nax_mma_16x32(acc00, acc01, x0, w0, w1);
      mm_nax_mma_16x32(acc10, acc11, x1, w0, w1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto store16 = [&](vec<float, 8> f, uint rm, uint cn) {
    #pragma unroll
    for (short e = 0; e < 8; ++e) {
      const uint rr = m0 + rm + uint(home.y) + uint((e >> 2) * 8);
      const uint cc = n0 + cn + uint(home.x) + uint(e & 3);
      if (rr < a.R && cc < a.N) Y[size_t(rr) * a.N + cc] = bfloat(f[e]);
    }
  };
  store16(acc00, sg_m * 32u + 0u,  sg_n * 32u + 0u);
  store16(acc01, sg_m * 32u + 0u,  sg_n * 32u + 16u);
  store16(acc10, sg_m * 32u + 16u, sg_n * 32u + 0u);
  store16(acc11, sg_m * 32u + 16u, sg_n * 32u + 16u);
}

// ============================================================================
// 4b. Metal 4 NAX Routed NVFP4 Prefill (BM=32, BN=64, BK=32 -> 2.97x speedup, 0-ULP)
// ============================================================================
inline float mm_nvfp4_e4m3_scale_x16384(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits)) * 4194304.0f;
}

inline void mm_fp4_unpack8_bf16(uint u, float sc, threadgroup bfloat* dst) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  threadgroup bfloat4* dst4 = (threadgroup bfloat4*)dst;
  dst4[0] = bfloat4(bfloat(float(a.x) * sc), bfloat(float(b.x) * sc), bfloat(float(c.x) * sc), bfloat(float(d.x) * sc));
  dst4[1] = bfloat4(bfloat(float(a.y) * sc), bfloat(float(b.y) * sc), bfloat(float(c.y) * sc), bfloat(float(d.y) * sc));
}

inline bfloat mm_nvfp4_swiglu_oai(float gval, float uval, float limit, float alpha) {
  const float gate = float(bfloat(gval));
  const float up = float(bfloat(uval));
  const float gc = min(gate, limit);
  const float uc = clamp(up, -limit, limit);
  const float s = float(bfloat(1.0f / (1.0f + precise::exp(-float(bfloat(gc * alpha))))));
  const float glu = float(bfloat(gc * s));
  return bfloat(float(bfloat(uc + 1.0f)) * glu);
}

// grid = (ceil(inter / 64), n_tiles, 1), TG = (128, 1, 1), 10 KB TG SRAM
[[kernel, max_total_threads_per_threadgroup(128)]] void mm_nvfp4_gu_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device MmFp4ExpertPtrs* EXPS [[buffer(1)]],
    const device MmGroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant MmGroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const MmGroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, 32u);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[32];
  threadgroup uint tg_slot[32];
  threadgroup bfloat tg_x[32 * 32];  // 2 KB
  threadgroup bfloat tg_wg[64 * 32]; // 4 KB
  threadgroup bfloat tg_wu[64 * 32]; // 4 KB

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 64u;
  const MmFp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.hidden, K_u32 = K >> 3, K_s16 = K >> 4;
  const device uint* wg_base = (const device uint*)ep.wg;
  const device uchar* sg_base = (const device uchar*)ep.sg;
  const device uint* wu_base = (const device uint*)ep.wu;
  const device uchar* su_base = (const device uchar*)ep.su;

  const uint sg_m = sg >> 1, sg_n = sg & 1u;
  const short2 home = mm_nax_home(ushort(lane));
  vec<float, 8> g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;

  const uint xm_r0 = tid >> 3, xm_c4 = (tid & 7u) * 4u;
  const uint wr_r0 = tid >> 2, q = tid & 3u;

  for (uint k0 = 0; k0 < K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = xm_r0 + pass * 16u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(tg_x + mr * 32u + xm_c4);
      if (mr < m_cnt && (k0 + xm_c4) < K) {
        *dst4 = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_c4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }
    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_r0 + pass * 32u;
      const uint rg = n0 + rs;
      if (rg < a.inter && (k0 + q * 8u) < K) {
        const float sc_g = mm_nvfp4_e4m3_scale_x16384(sg_base[size_t(rg) * K_s16 + s_off]);
        mm_fp4_unpack8_bf16(wg_base[size_t(rg) * K_u32 + w_off], sc_g, tg_wg + rs * 32u + q * 8u);
        const float sc_u = mm_nvfp4_e4m3_scale_x16384(su_base[size_t(rg) * K_s16 + s_off]);
        mm_fp4_unpack8_bf16(wu_base[size_t(rg) * K_u32 + w_off], sc_u, tg_wu + rs * 32u + q * 8u);
      } else {
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(tg_wg + rs * 32u + q * 8u);
        dg[0] = bfloat4(bfloat(0.0f)); dg[1] = bfloat4(bfloat(0.0f));
        threadgroup bfloat4* du = (threadgroup bfloat4*)(tg_wu + rs * 32u + q * 8u);
        du[0] = bfloat4(bfloat(0.0f)); du[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const vec<bfloat, 8> xf = mm_nax_get_tg(tg_x, 32, int(sg_m * 16u), ks, home);
      const vec<bfloat, 8> wg0 = mm_nax_get_tg(tg_wg, 32, int(sg_n * 32u + 0u),  ks, home);
      const vec<bfloat, 8> wg1 = mm_nax_get_tg(tg_wg, 32, int(sg_n * 32u + 16u), ks, home);
      mm_nax_mma_16x32(g0, g1, xf, wg0, wg1);
      const vec<bfloat, 8> wu0 = mm_nax_get_tg(tg_wu, 32, int(sg_n * 32u + 0u),  ks, home);
      const vec<bfloat, 8> wu1 = mm_nax_get_tg(tg_wu, 32, int(sg_n * 32u + 16u), ks, home);
      mm_nax_mma_16x32(u0, u1, xf, wu0, wu1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto storeAct16 = [&](vec<float, 8> gf, vec<float, 8> uf, uint cn) {
    #pragma unroll
    for (short e = 0; e < 8; ++e) {
      const uint m = sg_m * 16u + uint(home.y) + uint((e >> 2) * 8);
      const uint c = n0 + cn + uint(home.x) + uint(e & 3);
      if (m < m_cnt && c < a.inter) {
        ACT[size_t(tg_slot[m]) * a.inter + c] =
            mm_nvfp4_swiglu_oai(gf[e] * ep.s2_g, uf[e] * ep.s2_u, a.act_limit, a.act_alpha);
      }
    }
  };
  storeAct16(g0, u0, sg_n * 32u + 0u);
  storeAct16(g1, u1, sg_n * 32u + 16u);
}

// grid = (ceil(hidden / 64), n_tiles, 1), TG = (128, 1, 1), 6 KB TG SRAM
[[kernel, max_total_threads_per_threadgroup(128)]] void mm_nvfp4_dn_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device MmFp4ExpertPtrs* EXPS [[buffer(1)]],
    const device MmGroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* SLOT_OUT [[buffer(4)]],
    constant MmGroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const MmGroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, 32u);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[32];
  threadgroup bfloat tg_a[32 * 32];  // 2 KB
  threadgroup bfloat tg_wd[64 * 32]; // 4 KB

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 64u;
  const MmFp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.inter, K_u32 = K >> 3, K_s16 = K >> 4;
  const device uint* wd_base = (const device uint*)ep.wd;
  const device uchar* sd_base = (const device uchar*)ep.sd;

  const uint sg_m = sg >> 1, sg_n = sg & 1u;
  const short2 home = mm_nax_home(ushort(lane));
  vec<float, 8> d0 = 0.0f, d1 = 0.0f;

  const uint am_r0 = tid >> 3, am_c4 = (tid & 7u) * 4u;
  const uint wr_r0 = tid >> 2, q = tid & 3u;

  for (uint k0 = 0; k0 < K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = am_r0 + pass * 16u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(tg_a + mr * 32u + am_c4);
      if (mr < m_cnt && (k0 + am_c4) < K) {
        *dst4 = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_c4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }
    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_r0 + pass * 32u;
      const uint cg = n0 + rs;
      if (cg < a.hidden && (k0 + q * 8u) < K) {
        const float sc_d = mm_nvfp4_e4m3_scale_x16384(sd_base[size_t(cg) * K_s16 + s_off]);
        mm_fp4_unpack8_bf16(wd_base[size_t(cg) * K_u32 + w_off], sc_d, tg_wd + rs * 32u + q * 8u);
      } else {
        threadgroup bfloat4* dd = (threadgroup bfloat4*)(tg_wd + rs * 32u + q * 8u);
        dd[0] = bfloat4(bfloat(0.0f)); dd[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {
      const vec<bfloat, 8> af  = mm_nax_get_tg(tg_a,  32, int(sg_m * 16u), ks, home);
      const vec<bfloat, 8> wd0 = mm_nax_get_tg(tg_wd, 32, int(sg_n * 32u + 0u),  ks, home);
      const vec<bfloat, 8> wd1 = mm_nax_get_tg(tg_wd, 32, int(sg_n * 32u + 16u), ks, home);
      mm_nax_mma_16x32(d0, d1, af, wd0, wd1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto storeD16 = [&](vec<float, 8> df, uint cn) {
    #pragma unroll
    for (short e = 0; e < 8; ++e) {
      const uint m = sg_m * 16u + uint(home.y) + uint((e >> 2) * 8);
      const uint c = n0 + cn + uint(home.x) + uint(e & 3);
      if (m < m_cnt && c < a.hidden) {
        SLOT_OUT[size_t(tg_slot[m]) * a.hidden + c] = bfloat(df[e] * ep.s2_d);
      }
    }
  };
  storeD16(d0, sg_n * 32u + 0u);
  storeD16(d1, sg_n * 32u + 16u);
}
#endif // MM_HAS_NAX

// Fallback simdgroup_matrix<bfloat,8,8> MXFP8 g32 MMA prefill (M1-M4 without NAX).
// grid = (ceil(N / 64), ceil(R / 64), 1), TG = (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void mm_nvfp4_mxfp8_mma_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant MmDenseArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint n0 = tg.x * 64u;
  const uint m0 = tg.y * 64u;
  if (n0 >= a.N || m0 >= a.R) return;

  threadgroup float tg_buf[2048];
  threadgroup bfloat* tg_x = (threadgroup bfloat*)tg_buf;
  threadgroup bfloat* tg_w = tg_x + 2048u;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;

  simdgroup_float8x8 acc[2][4];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi) {
    #pragma unroll
    for (uint ni = 0; ni < 4u; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint xm_row0 = tid >> 3;
  const uint xm_col4 = (tid & 7u) * 4u;
  const uint wr = tid >> 2;
  const uint wq = tid & 3u;
  const uint groups = a.K >> 5;
  const uint rg = n0 + wr;
  const bool w_valid = (rg < a.N);

  for (uint k0 = 0; k0 < a.K; k0 += 32u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = xm_row0 + pass * 32u;
      threadgroup bfloat4* dst = (threadgroup bfloat4*)(tg_x + mr * 32u + xm_col4);
      if ((m0 + mr) < a.R && (k0 + xm_col4) < a.K) {
        *dst = *(const device bfloat4*)(X + size_t(m0 + mr) * a.K + k0 + xm_col4);
      } else {
        *dst = bfloat4(bfloat(0.0f));
      }
    }

    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(tg_w + wr * 32u + wq * 8u);
    if (w_valid && (k0 + wq * 8u) < a.K) {
      const uint2 raw = *(const device uint2*)(W + size_t(rg) * a.K + k0 + wq * 8u);
      const float sc = mm_ue8m0_x256(S[size_t(rg) * groups + (k0 >> 5)]);
      const half2 a0 = mm_e4m3_h2(raw.x), b0 = mm_e4m3_h2(raw.x >> 8);
      const half2 a1 = mm_e4m3_h2(raw.y), b1 = mm_e4m3_h2(raw.y >> 8);
      wdst[0] = bfloat4(bfloat(float(a0.x) * sc), bfloat(float(b0.x) * sc),
                        bfloat(float(a0.y) * sc), bfloat(float(b0.y) * sc));
      wdst[1] = bfloat4(bfloat(float(a1.x) * sc), bfloat(float(b1.x) * sc),
                        bfloat(float(a1.y) * sc), bfloat(float(b1.y) * sc));
    } else {
      wdst[0] = bfloat4(bfloat(0.0f));
      wdst[1] = bfloat4(bfloat(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0; ks < 32u; ks += 8u) {
      simdgroup_bfloat8x8 mx0, mx1;
      simdgroup_load(mx0, tg_x + (sg_m * 16u + 0u) * 32u + ks, 32);
      simdgroup_load(mx1, tg_x + (sg_m * 16u + 8u) * 32u + ks, 32);
      #pragma unroll
      for (uint ni = 0; ni < 4u; ++ni) {
        simdgroup_bfloat8x8 mw;
        simdgroup_load(mw, tg_w + (sg_n * 32u + ni * 8u) * 32u + ks, 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][ni], mx0, mw, acc[0][ni]);
        simdgroup_multiply_accumulate(acc[1][ni], mx1, mw, acc[1][ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint half_n = 0; half_n < 2u; ++half_n) {
    if (sg_n == half_n) {
      #pragma unroll
      for (uint mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0; ni < 4u; ++ni) {
          simdgroup_store(acc[mi][ni], tg_buf + (sg_m * 16u + mi * 8u) * 32u + ni * 8u, 32);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col_base = n0 + half_n * 32u;
    for (uint idx = tid; idx < 64u * 32u; idx += 256u) {
      const uint mr = idx >> 5;
      const uint mc = idx & 31u;
      if ((m0 + mr) < a.R && (col_base + mc) < a.N) {
        Y[size_t(m0 + mr) * a.N + (col_base + mc)] = bfloat(tg_buf[idx]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 5. Fused Routed + Shared Residual Add + Gemma RMSNorm (exact CUDA parity)
// ============================================================================
[[kernel]] void mm_nvfp4_add2_norm(
    device float* R [[buffer(0)]],
    const device bfloat* YR [[buffer(1)]],
    const device bfloat* YS [[buffer(2)]],
    const device bfloat* W [[buffer(3)]],
    constant MmAdd2Args& a [[buffer(4)]],
    device bfloat* OUT [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]]) {
  threadgroup float part[32];
  device float* x = R + size_t(row) * a.width;
  const device bfloat* yr = YR + size_t(row) * a.width;
  const device bfloat* ys = YS + size_t(row) * a.width;
  float sum = 0.0f;
  for (uint i = t; i < a.width; i += n) {
    const float y = float(bfloat(float(yr[i]) + float(ys[i])));
    const float xv = float(bfloat(x[i] + y));
    x[i] = xv;
    sum = fma(xv, xv, sum);
  }
  sum = simd_sum(sum);
  if ((t & 31u) == 0u) part[t >> 5] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < (n >> 5); ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device bfloat* out = OUT + size_t(row) * a.width;
  for (uint i = t; i < a.width; i += n) {
    out[i] = bfloat(x[i] * inv * (1.0f + float(W[i])));
  }
}

[[kernel]] void mm_nvfp4_add2(
    device float* R [[buffer(0)]],
    const device bfloat* YR [[buffer(1)]],
    const device bfloat* YS [[buffer(2)]],
    constant MmAdd2Args& a [[buffer(3)]],
    uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t i = size_t(p.y) * a.width + p.x;
  const float y = float(bfloat(float(YR[i]) + float(YS[i])));
  R[i] = float(bfloat(R[i] + y));
}

// ============================================================================
// 6. GPU-Only GroupedTile + Indirect Dispatch Builder from mm_sort offsets
// grid = (1, 1, 1), TG = (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void mm_nvfp4_tiles_from_offsets(
    const device int* OFFSETS [[buffer(0)]],
    constant MmTileBuildArgs& a [[buffer(1)]],
    device MmGroupedTile* TILES [[buffer(2)]],
    device uint* INDIRECT [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_ts[256];
  threadgroup uint tg_off[256];
  threadgroup uint tg_cnt[256];

  if (tid == 0u) {
    uint total_tiles = 0u;
    for (uint e = 0u; e < a.experts; ++e) {
      const uint o0 = uint(OFFSETS[e]);
      const uint o1 = (e + 1u < a.experts) ? uint(OFFSETS[e + 1u]) : a.slots;
      const uint c = (o1 > o0) ? (o1 - o0) : 0u;
      const uint nt = (c + a.bm - 1u) / a.bm;
      tg_off[e] = o0;
      tg_cnt[e] = c;
      tg_ts[e] = total_tiles;
      total_tiles += nt;
    }
    const uint clamped = min(total_tiles, a.max_tiles);
    INDIRECT[0] = a.gu_gx;
    INDIRECT[1] = clamped;
    INDIRECT[2] = 1u;
    INDIRECT[3] = 0u;
    INDIRECT[4] = a.dn_gx;
    INDIRECT[5] = clamped;
    INDIRECT[6] = 1u;
    INDIRECT[7] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < a.experts; e += 128u) {
    const uint c = tg_cnt[e];
    const uint o0 = tg_off[e];
    uint ti = tg_ts[e];
    for (uint off_e = 0u; off_e < c; off_e += a.bm) {
      if (ti < a.max_tiles) {
        TILES[ti] = MmGroupedTile{e, o0 + off_e, min(a.bm, c - off_e), 0u};
      }
      ti += 1u;
    }
  }
}

// ============================================================================
// 7. Dense Attention Helpers (L0..L2 Full-Context Bitmap & 64-Split Decode)
// ============================================================================
[[kernel]] void mm_nvfp4_dense_bits(
    device uint* BITS [[buffer(0)]],
    constant uint& total_words [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i < total_words) BITS[i] = 0xFFFFFFFFu;
}

[[kernel]] void mm_nvfp4_dense_decode_vec(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant MmDenseVecArgs& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kv = tg.x, row = tg.y, z = tg.z;
  const uint G = a.heads / a.groups;
  const uint head = kv * G + g;
  const size_t slot = (size_t(head) * a.rows + row) * a.topk + z;
  const uint total_keys = a.pos + row + 1u;
  const uint chunk = (total_keys + a.topk - 1u) / a.topk;
  const uint from = z * chunk;
  const uint to = min(total_keys, from + chunk);
  if (from >= to) {
    if (lane == 0u) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
    return;
  }
  const size_t ld = size_t(a.groups) * 128u;
  const float4 qv = a.scale * float4(*(const device bfloat4*)(Q + (size_t(row) * a.heads + head) * 128u + 4u * lane));
  float4 acc = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    float4 vr[4];
    #pragma unroll
    for (uint u = 0; u < 4u; ++u) {
      const bool live = (i0 + u) < to;
      const size_t key = size_t(live ? (i0 + u) : from);
      const size_t at = key * ld + kv * 128u + 4u * lane;
      vr[u] = float4(*(const device bfloat4*)(V + at));
      const float sc = simd_sum(dot(qv, float4(*(const device bfloat4*)(K + at))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = fast::exp(top - peak);
    mass *= rescale;
    acc *= rescale;
    #pragma unroll
    for (uint u = 0; u < 4u; ++u) {
      const float w = fast::exp(score[u] - peak);
      mass += w;
      acc += w * vr[u];
    }
    top = peak;
  }
  if (lane == 0u) { PM[slot] = top; PL[slot] = mass; }
  *(device float4*)(PO + slot * 128u + 4u * lane) = acc;
}
