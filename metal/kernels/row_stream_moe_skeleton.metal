// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (shared row-streaming decode skeleton included by quant shaders)
#ifndef HYBRIDAFD_ROW_STREAM_MOE_SKELETON_METAL
#define HYBRIDAFD_ROW_STREAM_MOE_SKELETON_METAL

#include <metal_stdlib>
using namespace metal;

// Compile-time codec trait macros (overridden by codec headers before including this skeleton;
// zero new [[function_constant]] indices so PSO constants 0..5 stay strictly unchanged).
#ifndef RS_CODEC_HAS_SCALE
#define RS_CODEC_HAS_SCALE true
#endif
#ifndef RS_CODEC_GU_FUSED_MLP
#define RS_CODEC_GU_FUSED_MLP false
#endif
#ifndef RS_CODEC_SWIZZLE_TG_X
#define RS_CODEC_SWIZZLE_TG_X false
#endif

constant constexpr uint RS_MAX_RPS = 8u;
constant constexpr uint RS_MAX_TOPK_STATIC = 10u;

// Scale addressing geometry for row-streaming codecs (pre-landing Block-128 FP8 2D blocks).
constant constexpr uint RS_SCALE_ADDR_ROW_GROUP = 0u;
constant constexpr uint RS_SCALE_ADDR_BLOCK2D   = 1u;

template <uint ScaleAddr>
inline size_t rs_scale_row_index(size_t row) {
  return (ScaleAddr == RS_SCALE_ADDR_BLOCK2D) ? (row >> 7) : row;
}

template <uint ScaleAddr>
inline size_t rs_scale_expert_row(uint expert, uint dim, uint row) {
  return (ScaleAddr == RS_SCALE_ADDR_BLOCK2D)
      ? (size_t(expert) * size_t((dim + 127u) >> 7) + size_t(row >> 7))
      : (size_t(expert) * size_t(dim) + size_t(row));
}

template <uint ScaleAddr>
inline size_t rs_scale_j_offset(uint j, uint KG, uint offg) {
  return (ScaleAddr == RS_SCALE_ADDR_BLOCK2D) ? size_t(offg) : (size_t(j) * KG + offg);
}

template <typename Codec>
inline size_t rs_scale_j_from_j4(size_t j4, uint j, uint KG, uint offg) {
  if (Codec::SCALE_ADDR == RS_SCALE_ADDR_BLOCK2D) return size_t(offg);
  if (Codec::W_SHIFT == Codec::S_SHIFT) return j4;
  return size_t(j) * KG + offg;
}

// ============================================================================
// 1. Contiguous Fused Gate + Up + SwiGLU Row-Streaming Decode Skeleton
// ============================================================================
template <typename Codec>
inline void rs_fused_gu_k_step(
    uint k0,
    uint tid,
    uint lane,
    uint K4,
    uint KG,
    bool row_valid,
    const device bfloat* x_base,
    const device bfloat* xr,
    threadgroup bfloat4* tg_x,
    const device uint4* wg0,
    const device typename Codec::ScaleT* sg0,
    const device typename Codec::BiasT* bg0,
    const device uint4* wu0,
    const device typename Codec::ScaleT* su0,
    const device typename Codec::BiasT* bu0,
    thread float acc_g[RS_MAX_RPS],
    thread float acc_u[RS_MAX_RPS]) {
  typename Codec::ActVec xv;
  if (CFG_STAGE_X != 0u) {
    const uint nthreads = CFG_SG_PER_TG * 32u;
    const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
    for (uint idx = tid; idx < Codec::TG_X_BF4; idx += nthreads) {
      tg_x[idx] = src4[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Codec::load_act_tg(tg_x + lane * (Codec::LANE_WIDTH >> 2), xv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    Codec::load_act_dev(xr + k0, xv);
  }
  if (!row_valid) return;
  const uint off4 = k0 >> Codec::W_SHIFT;
  const uint offg = k0 >> Codec::S_SHIFT;
  if (RS_CODEC_GU_FUSED_MLP) {
    uint4 wgv[RS_MAX_RPS];
    uint4 wuv[RS_MAX_RPS];
    typename Codec::ScaleT sgv[RS_MAX_RPS];
    typename Codec::ScaleT suv[RS_MAX_RPS];
    typename Codec::BiasT bgv[RS_MAX_RPS];
    typename Codec::BiasT buv[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_offset<Codec::SCALE_ADDR>(j, KG, offg);
        wgv[j] = wg0[j4];
        wuv[j] = wu0[j4];
        if (RS_CODEC_HAS_SCALE) {
          sgv[j] = sg0[jg];
          suv[j] = su0[jg];
        }
        if (Codec::HAS_BIAS) {
          bgv[j] = bg0[jg];
          buv[j] = bu0[jg];
        }
      }
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const typename Codec::ScaleT s0 = RS_CODEC_HAS_SCALE ? sgv[j] : typename Codec::ScaleT(0);
        const typename Codec::ScaleT s1 = RS_CODEC_HAS_SCALE ? suv[j] : typename Codec::ScaleT(0);
        const typename Codec::BiasT b0 = Codec::HAS_BIAS ? bgv[j] : typename Codec::BiasT(0.0f);
        const typename Codec::BiasT b1 = Codec::HAS_BIAS ? buv[j] : typename Codec::BiasT(0.0f);
        acc_g[j] = Codec::dot_fma(xv, wgv[j], s0, b0, acc_g[j]);
        acc_u[j] = Codec::dot_fma(xv, wuv[j], s1, b1, acc_u[j]);
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_offset<Codec::SCALE_ADDR>(j, KG, offg);
        const typename Codec::ScaleT sgv = RS_CODEC_HAS_SCALE ? sg0[jg] : typename Codec::ScaleT(0);
        const typename Codec::ScaleT suv = RS_CODEC_HAS_SCALE ? su0[jg] : typename Codec::ScaleT(0);
        const typename Codec::BiasT bgv = Codec::HAS_BIAS ? bg0[jg] : typename Codec::BiasT(0.0f);
        const typename Codec::BiasT buv = Codec::HAS_BIAS ? bu0[jg] : typename Codec::BiasT(0.0f);
        acc_g[j] = Codec::dot_fma(xv, wg0[j4], sgv, bgv, acc_g[j]);
        acc_u[j] = Codec::dot_fma(xv, wu0[j4], suv, buv, acc_u[j]);
      }
    }
  }
}

template <typename Codec>
inline void rs_fused_gate_up(
    const device bfloat* X,
    const device uint4* WG,
    const device typename Codec::ScaleT* SG,
    const device typename Codec::BiasT* BG,
    const device uint4* WU,
    const device typename Codec::ScaleT* SU,
    const device typename Codec::BiasT* BU,
    const device uint* IDS,
    device bfloat* ACT,
    uint hidden,
    uint inter,
    uint e_start,
    uint e_count,
    uint topk,
    float scale_g,
    float scale_u,
    bool clamped_swiglu,
    float act_limit,
    threadgroup bfloat4* tg_x,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < e_start || raw >= e_start + e_count) return;
  const uint expert = raw - e_start;
  const uint rows_per_tg = CFG_SG_PER_TG * CFG_RPS;
  const uint n_gx = (inter + rows_per_tg - 1u) / rows_per_tg;
  const uint eff_tg_x = RS_CODEC_SWIZZLE_TG_X ? ((tg.x + slot * 17u) % n_gx) : tg.x;
  const uint row0 = (eff_tg_x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;
  device bfloat* out = ACT + size_t(slot) * inter + row0;

  const uint K = hidden;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;
  const device bfloat* x_base = X + size_t(slot / topk) * K;
  const device bfloat* xr = x_base + lane * Codec::LANE_WIDTH;
  const size_t base_r = size_t(expert) * inter + row0;
  const size_t scale_base_r = rs_scale_expert_row<Codec::SCALE_ADDR>(expert, inter, row0);
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device typename Codec::ScaleT* sg0 = RS_CODEC_HAS_SCALE ? (SG + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
  const device typename Codec::BiasT* bg0 = Codec::HAS_BIAS ? (BG + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device typename Codec::ScaleT* su0 = RS_CODEC_HAS_SCALE ? (SU + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
  const device typename Codec::BiasT* bu0 = Codec::HAS_BIAS ? (BU + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;

  float acc_g[RS_MAX_RPS];
  float acc_u[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      acc_g[j] = 0.0f;
      acc_u[j] = 0.0f;
    }
  }

  uint k0 = 0;
  if (CFG_K_UNROLL >= 2u) {
    for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
      rs_fused_gu_k_step<Codec>(k0, tid, lane, K4, KG, row_valid, x_base, xr, tg_x,
                                wg0, sg0, bg0, wu0, su0, bu0, acc_g, acc_u);
      rs_fused_gu_k_step<Codec>(k0 + Codec::K_STEP, tid, lane, K4, KG, row_valid, x_base, xr, tg_x,
                                wg0, sg0, bg0, wu0, su0, bu0, acc_g, acc_u);
    }
  }
  for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
    rs_fused_gu_k_step<Codec>(k0, tid, lane, K4, KG, row_valid, x_base, xr, tg_x,
                              wg0, sg0, bg0, wu0, su0, bu0, acc_g, acc_u);
  }
  if (row_valid && k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
    typename Codec::ActVec xv;
    Codec::load_act_dev(xr + k0, xv);
    const uint off4 = k0 >> Codec::W_SHIFT;
    const uint offg = k0 >> Codec::S_SHIFT;
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_offset<Codec::SCALE_ADDR>(j, KG, offg);
        const typename Codec::ScaleT sgv = RS_CODEC_HAS_SCALE ? sg0[jg] : typename Codec::ScaleT(0);
        const typename Codec::ScaleT suv = RS_CODEC_HAS_SCALE ? su0[jg] : typename Codec::ScaleT(0);
        const typename Codec::BiasT bgv = Codec::HAS_BIAS ? bg0[jg] : typename Codec::BiasT(0.0f);
        const typename Codec::BiasT buv = Codec::HAS_BIAS ? bu0[jg] : typename Codec::BiasT(0.0f);
        acc_g[j] = Codec::dot_fma(xv, wg0[j4], sgv, bgv, acc_g[j]);
        acc_u[j] = Codec::dot_fma(xv, wu0[j4], suv, buv, acc_u[j]);
      }
    }
  }
  if (!row_valid) return;
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      const float gval = Codec::HAS_TENSOR_SCALE ? (simd_sum(acc_g[j]) * scale_g) : simd_sum(acc_g[j]);
      const float uval = Codec::HAS_TENSOR_SCALE ? (simd_sum(acc_u[j]) * scale_u) : simd_sum(acc_u[j]);
      if (lane == 0 && (row0 + j) < inter) {
        float gate = float(bfloat(gval));
        float up = float(bfloat(uval));
        if (clamped_swiglu && act_limit > 0.0f) {
          gate = min(gate, act_limit);
          up = clamp(up, -act_limit, act_limit);
        }
        const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
        out[j] = bfloat(silu * up);
      }
    }
  }
}

// ============================================================================
// 2. Contiguous Fused Down-Proj + Weighted TopK Combine Skeleton
// ============================================================================
template <typename Codec>
inline void rs_fused_dc_k_step_mlp(
    uint k0,
    uint K4,
    uint KG,
    const device bfloat* ar,
    const device uint4* wd0,
    const device typename Codec::ScaleT* sd0,
    const device typename Codec::BiasT* bd0,
    thread float edot[RS_MAX_RPS]) {
  typename Codec::ActVec av;
  Codec::load_act_dev(ar + k0, av);
  const uint off4 = k0 >> Codec::W_SHIFT;
  const uint offg = k0 >> Codec::S_SHIFT;
  if (CFG_RPS >= Codec::DC_FUSED_MLP_MIN_RPS) {
    uint4 wv[RS_MAX_RPS];
    typename Codec::ScaleT sv[RS_MAX_RPS];
    typename Codec::BiasT bv[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_offset<Codec::SCALE_ADDR>(j, KG, offg);
        wv[j] = wd0[j4];
        if (RS_CODEC_HAS_SCALE) sv[j] = sd0[jg];
        if (Codec::HAS_BIAS) bv[j] = bd0[jg];
      }
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sv[j] : typename Codec::ScaleT(0);
        const typename Codec::BiasT bval = Codec::HAS_BIAS ? bv[j] : typename Codec::BiasT(0.0f);
        edot[j] = Codec::dot_fma(av, wv[j], sval, bval, edot[j]);
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_offset<Codec::SCALE_ADDR>(j, KG, offg);
        const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sd0[jg] : typename Codec::ScaleT(0);
        const typename Codec::BiasT bval = Codec::HAS_BIAS ? bd0[jg] : typename Codec::BiasT(0.0f);
        edot[j] = Codec::dot_fma(av, wd0[j4], sval, bval, edot[j]);
      }
    }
  }
}

inline void rs_store_comb_vec(device bfloat* y_out, const thread float comb[RS_MAX_RPS], uint col0, uint hidden) {
  if (CFG_RPS == 8u && (col0 + 8u) <= hidden) {
    *(device bfloat4*)(y_out + 0u) = bfloat4(bfloat(comb[0]), bfloat(comb[1]), bfloat(comb[2]), bfloat(comb[3]));
    *(device bfloat4*)(y_out + 4u) = bfloat4(bfloat(comb[4]), bfloat(comb[5]), bfloat(comb[6]), bfloat(comb[7]));
  } else if (CFG_RPS == 4u && (col0 + 4u) <= hidden) {
    *(device bfloat4*)(y_out) = bfloat4(bfloat(comb[0]), bfloat(comb[1]), bfloat(comb[2]), bfloat(comb[3]));
  } else if (CFG_RPS == 2u && (col0 + 2u) <= hidden) {
    *(device bfloat2*)(y_out) = bfloat2(bfloat(comb[0]), bfloat(comb[1]));
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) y_out[j] = bfloat(comb[j]);
    }
  }
}

// Dynamic-TG down_combine (unbounded topk; used by MXFP4 & NVFP4).
template <typename Codec>
inline void rs_fused_down_combine_dynamic(
    const device bfloat* ACT,
    const device uint4* WD,
    const device typename Codec::ScaleT* SD,
    const device uint* IDS,
    const device float* WTS,
    device bfloat* Y,
    uint hidden,
    uint inter,
    uint e_start,
    uint e_count,
    uint topk,
    float scale_d,
    threadgroup float* partial,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint n_gx = (hidden + CFG_RPS - 1u) / CFG_RPS;
  const uint eff_tg_x = RS_CODEC_SWIZZLE_TG_X ? ((tg.x + tg.y * 17u) % n_gx) : tg.x;
  const uint col0 = eff_tg_x * CFG_RPS;
  if (col0 >= hidden) return;
  const uint r = tg.y;
  const uint row_base = r * topk;
  device bfloat* y_out = Y + size_t(r) * hidden + col0;

  const uint K = inter;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;

  if (CFG_SG_PER_TG == 1u) {
    float comb[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) comb[j] = 0.0f;
    }
    for (uint tk = 0; tk < topk; ++tk) {
      const uint slot = row_base + tk;
      const uint raw = IDS[slot];
      if (raw < e_start || raw >= e_start + e_count) continue;
      const uint expert = raw - e_start;
      const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
      const size_t base_r = size_t(expert) * hidden + col0;
      const size_t scale_base_r = rs_scale_expert_row<Codec::SCALE_ADDR>(expert, hidden, col0);
      const device uint4* wd0 = WD + base_r * K4 + lane;
      const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? (SD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
      float edot[RS_MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
          rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
          rs_fused_dc_k_step_mlp<Codec>(k0 + Codec::K_STEP, K4, KG, ar, wd0, sd0, nullptr, edot);
        }
      }
      for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
      }
      if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) {
          const float dval = Codec::HAS_TENSOR_SCALE ? (simd_sum(edot[j]) * scale_d) : simd_sum(edot[j]);
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dval)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      rs_store_comb_vec(y_out, comb, col0, hidden);
    }
    return;
  }

  const uint stride = CFG_RPS + 1u;
  for (uint tk = sg; tk < topk; tk += CFG_SG_PER_TG) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw < e_start || raw >= e_start + e_count) {
      if (lane == 0) {
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS) partial[tk * stride + j] = 0.0f;
        }
      }
      continue;
    }
    const uint expert = raw - e_start;
    const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
    const size_t base_r = size_t(expert) * hidden + col0;
    const size_t scale_base_r = rs_scale_expert_row<Codec::SCALE_ADDR>(expert, hidden, col0);
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? (SD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
    float edot[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
        rs_fused_dc_k_step_mlp<Codec>(k0 + Codec::K_STEP, K4, KG, ar, wd0, sd0, nullptr, edot);
      }
    }
    for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
      rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
    }
    if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
      rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, nullptr, edot);
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const float dval = Codec::HAS_TENSOR_SCALE ? (simd_sum(edot[j]) * scale_d) : simd_sum(edot[j]);
        if (lane == 0) partial[tk * stride + j] = float(bfloat(dval));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < CFG_RPS && (col0 + lane) < hidden) {
    float acc = 0.0f;
    for (uint tk = 0; tk < topk; ++tk) {
      const uint raw = IDS[row_base + tk];
      if (raw >= e_start && raw < e_start + e_count) {
        acc = fma(WTS[row_base + tk], partial[tk * stride + lane], acc);
      }
    }
    y_out[lane] = bfloat(acc);
  }
}

// Static-TG compacted down_combine (used by Affine4 & Affine8, topk <= 10).
template <typename Codec>
inline void rs_fused_down_combine_static(
    const device bfloat* ACT,
    const device uint4* WD,
    const device typename Codec::ScaleT* SD,
    const device typename Codec::BiasT* BD,
    const device uint* IDS,
    const device float* WTS,
    device bfloat* Y,
    uint hidden,
    uint inter,
    uint e_start,
    uint e_count,
    uint topk,
    threadgroup float (*partial)[RS_MAX_RPS + 1u],
    uint sg,
    uint lane,
    uint3 tg) {
  const uint n_gx = (hidden + CFG_RPS - 1u) / CFG_RPS;
  const uint eff_tg_x = RS_CODEC_SWIZZLE_TG_X ? ((tg.x + tg.y * 17u) % n_gx) : tg.x;
  const uint col0 = eff_tg_x * CFG_RPS;
  if (col0 >= hidden) return;
  const uint r = tg.y;
  const uint row_base = r * topk;

  uint active_tk[RS_MAX_TOPK_STATIC];
  uint active_n = 0;
  for (uint tk = 0; tk < topk; ++tk) {
    const uint raw = IDS[row_base + tk];
    if (raw >= e_start && raw < e_start + e_count) {
      active_tk[active_n++] = tk;
    }
  }
  device bfloat* y_out = Y + size_t(r) * hidden + col0;
  if (active_n == 0) {
    if (sg == 0 && lane < CFG_RPS && (col0 + lane) < hidden) {
      y_out[lane] = bfloat(0.0f);
    }
    return;
  }

  const uint K = inter;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;

  if (CFG_SG_PER_TG == 1u) {
    float comb[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) comb[j] = 0.0f;
    }
    for (uint ai = 0; ai < active_n; ++ai) {
      const uint tk = active_tk[ai];
      const uint slot = row_base + tk;
      const uint expert = IDS[slot] - e_start;
      const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
      const size_t base_r = size_t(expert) * hidden + col0;
      const size_t scale_base_r = rs_scale_expert_row<Codec::SCALE_ADDR>(expert, hidden, col0);
      const device uint4* wd0 = WD + base_r * K4 + lane;
      const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? (SD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
      const device typename Codec::BiasT* bd0 = BD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT);
      float edot[RS_MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
          rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
          rs_fused_dc_k_step_mlp<Codec>(k0 + Codec::K_STEP, K4, KG, ar, wd0, sd0, bd0, edot);
        }
      }
      for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
      }
      if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) {
          const float dval = simd_sum(edot[j]);
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dval)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      rs_store_comb_vec(y_out, comb, col0, hidden);
    }
    return;
  }

  for (uint ai = sg; ai < active_n; ai += CFG_SG_PER_TG) {
    const uint tk = active_tk[ai];
    const uint slot = row_base + tk;
    const uint expert = IDS[slot] - e_start;
    const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
    const size_t base_r = size_t(expert) * hidden + col0;
    const size_t scale_base_r = rs_scale_expert_row<Codec::SCALE_ADDR>(expert, hidden, col0);
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? (SD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
    const device typename Codec::BiasT* bd0 = BD + scale_base_r * KG + (lane >> Codec::LANE_S_SHIFT);
    float edot[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
        rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
        rs_fused_dc_k_step_mlp<Codec>(k0 + Codec::K_STEP, K4, KG, ar, wd0, sd0, bd0, edot);
      }
    }
    for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
      rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
    }
    if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
      rs_fused_dc_k_step_mlp<Codec>(k0, K4, KG, ar, wd0, sd0, bd0, edot);
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const float dval = simd_sum(edot[j]);
        if (lane == 0) partial[ai][j] = float(bfloat(dval));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < CFG_RPS && (col0 + lane) < hidden) {
    float acc = 0.0f;
    for (uint ai = 0; ai < active_n; ++ai) {
      const uint tk = active_tk[ai];
      acc = fma(WTS[row_base + tk], partial[ai][lane], acc);
    }
    y_out[lane] = bfloat(acc);
  }
}

// ============================================================================
// 3. Pointer-Table Decode Kernels (MXFP4 & NVFP4; requires fp4_common.metal)
// ============================================================================
#ifdef HYBRIDAFD_FP4_COMMON_METAL

template <typename Codec>
inline void rs_ptrs_gu_k_step(
    uint k0,
    uint tid,
    uint lane,
    uint K,
    uint K4,
    uint row0,
    uint inter,
    bool has_gate,
    bool row_valid,
    const device bfloat* x_base,
    const device bfloat* xr,
    threadgroup bfloat4* tg_x,
    const device uint2* wg0,
    const device typename Codec::ScaleT* sg0,
    const device uint2* wu0,
    const device typename Codec::ScaleT* su0,
    thread float acc_g[RS_MAX_RPS],
    thread float acc_u[RS_MAX_RPS]) {
  typename Codec::ActVec xv;
  if (CFG_STAGE_X != 0u) {
    const uint nthreads = CFG_SG_PER_TG * 32u;
    const uint rem_k4 = min(Codec::TG_X_BF4, (K - k0) >> 2);
    const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
    for (uint idx = tid; idx < rem_k4; idx += nthreads) {
      tg_x[idx] = src4[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
      Codec::load_act_tg(tg_x + lane * (Codec::LANE_WIDTH >> 2), xv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    if (row_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
      Codec::load_act_dev(xr + k0, xv);
    }
  }
  if (!row_valid || (k0 + lane * Codec::LANE_WIDTH) >= K) return;
  const uint off4 = k0 >> Codec::W_SHIFT;
  const uint KG = (Codec::W_SHIFT == Codec::S_SHIFT) ? K4 : (K >> Codec::S_SHIFT);
  const uint offg = (Codec::W_SHIFT == Codec::S_SHIFT) ? off4 : (k0 >> Codec::S_SHIFT);
  if (CFG_RPS >= Codec::GU_PTRS_MLP_MIN_RPS) {
    uint4 wuv[RS_MAX_RPS];
    typename Codec::ScaleT suv[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
        wuv[j] = load_u4_al8(wu0 + j4 * 2u);
        if (RS_CODEC_HAS_SCALE) suv[j] = su0[jg];
      }
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        const typename Codec::ScaleT sv = RS_CODEC_HAS_SCALE ? suv[j] : typename Codec::ScaleT(0);
        acc_u[j] = Codec::dot_fma(xv, wuv[j], sv, typename Codec::BiasT(0.0f), acc_u[j]);
      }
    }
    if (has_gate) {
      uint4 wgv[RS_MAX_RPS];
      typename Codec::ScaleT sgv[RS_MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < inter) {
          const size_t j4 = size_t(j) * K4 + off4;
          const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
          wgv[j] = load_u4_al8(wg0 + j4 * 2u);
          if (RS_CODEC_HAS_SCALE) sgv[j] = sg0[jg];
        }
      }
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < inter) {
          const typename Codec::ScaleT sv = RS_CODEC_HAS_SCALE ? sgv[j] : typename Codec::ScaleT(0);
          acc_g[j] = Codec::dot_fma(xv, wgv[j], sv, typename Codec::BiasT(0.0f), acc_g[j]);
        }
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
        if (has_gate) {
          const typename Codec::ScaleT sgv = RS_CODEC_HAS_SCALE ? sg0[jg] : typename Codec::ScaleT(0);
          acc_g[j] = Codec::dot_fma(xv, load_u4_al8(wg0 + j4 * 2u), sgv, typename Codec::BiasT(0.0f), acc_g[j]);
        }
        const typename Codec::ScaleT suv = RS_CODEC_HAS_SCALE ? su0[jg] : typename Codec::ScaleT(0);
        acc_u[j] = Codec::dot_fma(xv, load_u4_al8(wu0 + j4 * 2u), suv, typename Codec::BiasT(0.0f), acc_u[j]);
      }
    }
  }
}

template <typename Codec>
inline void rs_ptrs_gate_up_dec(
    const device bfloat* X,
    const device Fp4ExpertPtrs* EXPS,
    const device uint* IDS,
    device bfloat* ACT,
    constant GroupedArgs& a,
    bool has_gate_override_defined,
    uint has_gate_override,
    bool act_mode_override_defined,
    uint act_mode_override,
    threadgroup bfloat4* tg_x,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint row0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < a.inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;

  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const bool has_gate = has_gate_override_defined ? (has_gate_override != 0u) : ((ep.wg != 0ull) && (a.act_mode != 3u));
  const uint act_mode = act_mode_override_defined ? act_mode_override : a.act_mode;

  const uint K = a.hidden;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;
  const device bfloat* x_base = X + size_t(slot / a.topk) * K;
  const device bfloat* xr = x_base + lane * Codec::LANE_WIDTH;
  const uint r_safe = min(row0, a.inter - 1u);
  const size_t sr_safe = rs_scale_row_index<Codec::SCALE_ADDR>(size_t(r_safe));
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(r_safe) * K4 + lane) * 2u) : nullptr;
  const device typename Codec::ScaleT* sg0 = (has_gate && RS_CODEC_HAS_SCALE) ? ((const device typename Codec::ScaleT*)ep.sg + sr_safe * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(r_safe) * K4 + lane) * 2u;
  const device typename Codec::ScaleT* su0 = RS_CODEC_HAS_SCALE ? ((const device typename Codec::ScaleT*)ep.su + sr_safe * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;

  float acc_g[RS_MAX_RPS];
  float acc_u[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      if (has_gate) acc_g[j] = 0.0f;
      acc_u[j] = 0.0f;
    }
  }

  uint k0 = 0;
  if (CFG_K_UNROLL >= 2u) {
    for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
      rs_ptrs_gu_k_step<Codec>(k0, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                               x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
      rs_ptrs_gu_k_step<Codec>(k0 + Codec::K_STEP, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                               x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
    }
  }
  for (; k0 < K; k0 += Codec::K_STEP) {
    rs_ptrs_gu_k_step<Codec>(k0, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                             x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
  }

  if (!row_valid) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;
  bfloat res[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS && (row0 + j) < a.inter) {
      const float gv = has_gate ? (Codec::HAS_TENSOR_SCALE ? (simd_sum(acc_g[j]) * ep.s2_g) : simd_sum(acc_g[j])) : 0.0f;
      const float uv = Codec::HAS_TENSOR_SCALE ? (simd_sum(acc_u[j]) * ep.s2_u) : simd_sum(acc_u[j]);
      res[j] = fp4_apply_act(gv, uv, act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap);
    }
  }
  if (lane == 0) {
    if (Codec::GU_PTRS_VEC_STORE && CFG_RPS == 8u && (row0 + 8u) <= a.inter) {
      *(device bfloat4*)(out + 0u) = bfloat4(res[0], res[1], res[2], res[3]);
      *(device bfloat4*)(out + 4u) = bfloat4(res[4], res[5], res[6], res[7]);
    } else if (Codec::GU_PTRS_VEC_STORE && CFG_RPS == 4u && (row0 + 4u) <= a.inter) {
      *(device bfloat4*)(out) = bfloat4(res[0], res[1], res[2], res[3]);
    } else if (Codec::GU_PTRS_VEC_STORE && CFG_RPS == 2u && (row0 + 2u) <= a.inter) {
      *(device bfloat2*)(out) = bfloat2(res[0], res[1]);
    } else {
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) out[j] = res[j];
      }
    }
  }
}

template <typename Codec>
inline void rs_ptrs_dc_k_step(
    uint k0,
    uint K4,
    uint KG,
    uint col0,
    uint hidden,
    const device bfloat* ar,
    const device uint2* wd0,
    const device typename Codec::ScaleT* sd0,
    thread float edot[RS_MAX_RPS]) {
  typename Codec::ActVec av;
  Codec::load_act_dev(ar + k0, av);
  const uint off4 = k0 >> Codec::W_SHIFT;
  const uint offg = (Codec::W_SHIFT == Codec::S_SHIFT) ? off4 : (k0 >> Codec::S_SHIFT);
  if (CFG_RPS >= Codec::DC_PTRS_MLP_MIN_RPS) {
    uint4 wv[RS_MAX_RPS];
    typename Codec::ScaleT sv[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
        wv[j] = load_u4_al8(wd0 + j4 * 2u);
        if (RS_CODEC_HAS_SCALE) sv[j] = sd0[jg];
      }
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) {
        const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sv[j] : typename Codec::ScaleT(0);
        edot[j] = Codec::dot_fma(av, wv[j], sval, typename Codec::BiasT(0.0f), edot[j]);
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
        const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sd0[jg] : typename Codec::ScaleT(0);
        edot[j] = Codec::dot_fma(av, load_u4_al8(wd0 + j4 * 2u), sval, typename Codec::BiasT(0.0f), edot[j]);
      }
    }
  }
}

template <typename Codec>
inline void rs_ptrs_down_combine_dec(
    const device bfloat* ACT,
    const device Fp4ExpertPtrs* EXPS,
    const device uint* IDS,
    const device float* WTS,
    device bfloat* Y,
    constant GroupedArgs& a,
    threadgroup float* partial,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint col0 = tg.x * CFG_RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;
  const size_t sc_col0 = rs_scale_row_index<Codec::SCALE_ADDR>(size_t(col0));

  if (CFG_SG_PER_TG == 1u) {
    float comb[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) comb[j] = 0.0f;
    }
    for (uint tk = 0; tk < a.topk; ++tk) {
      const uint slot = row_base + tk;
      const uint raw = IDS[slot];
      if (raw < a.e_start || raw >= a.e_start + a.e_count) continue;
      const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
      const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
      const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
      const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? ((const device typename Codec::ScaleT*)ep.sd + sc_col0 * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
      float edot[RS_MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
          rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
          rs_ptrs_dc_k_step<Codec>(k0 + Codec::K_STEP, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
        }
      }
      for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
        rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
      if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
        rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (col0 + j) < a.hidden) {
          const float dv = Codec::HAS_TENSOR_SCALE ? (simd_sum(edot[j]) * ep.s2_d) : simd_sum(edot[j]);
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dv)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      if (Codec::DC_PTRS_VEC_STORE && CFG_RPS == 8u && (col0 + 8u) <= a.hidden) {
        *(device bfloat4*)(y_out + 0u) = bfloat4(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d), bfloat(comb[2] * a.scale_d), bfloat(comb[3] * a.scale_d));
        *(device bfloat4*)(y_out + 4u) = bfloat4(bfloat(comb[4] * a.scale_d), bfloat(comb[5] * a.scale_d), bfloat(comb[6] * a.scale_d), bfloat(comb[7] * a.scale_d));
      } else if (Codec::DC_PTRS_VEC_STORE && CFG_RPS == 4u && (col0 + 4u) <= a.hidden) {
        *(device bfloat4*)(y_out) = bfloat4(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d), bfloat(comb[2] * a.scale_d), bfloat(comb[3] * a.scale_d));
      } else if (Codec::DC_PTRS_VEC_STORE && CFG_RPS == 2u && (col0 + 2u) <= a.hidden) {
        *(device bfloat2*)(y_out) = bfloat2(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d));
      } else {
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS && (col0 + j) < a.hidden) y_out[j] = bfloat(comb[j] * a.scale_d);
        }
      }
    }
    return;
  }

  const uint stride = CFG_RPS + 1u;
  for (uint tk = sg; tk < a.topk; tk += CFG_SG_PER_TG) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw < a.e_start || raw >= a.e_start + a.e_count) {
      if (lane == 0) {
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS) partial[tk * stride + j] = 0.0f;
        }
      }
      continue;
    }
    const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
    const device bfloat* ar = ACT + size_t(slot) * K + lane * Codec::LANE_WIDTH;
    const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
    const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE ? ((const device typename Codec::ScaleT*)ep.sd + sc_col0 * KG + (lane >> Codec::LANE_S_SHIFT)) : nullptr;
    float edot[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2u * Codec::K_STEP <= K; k0 += 2u * Codec::K_STEP) {
        rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
        rs_ptrs_dc_k_step<Codec>(k0 + Codec::K_STEP, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
    }
    for (; k0 + Codec::K_STEP <= K; k0 += Codec::K_STEP) {
      rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
    }
    if (k0 < K && (k0 + lane * Codec::LANE_WIDTH) < K) {
      rs_ptrs_dc_k_step<Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < a.hidden) {
        const float dv = Codec::HAS_TENSOR_SCALE ? (simd_sum(edot[j]) * ep.s2_d) : simd_sum(edot[j]);
        if (lane == 0) partial[tk * stride + j] = float(bfloat(dv));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < CFG_RPS && (col0 + lane) < a.hidden) {
    float acc = 0.0f;
    for (uint tk = 0; tk < a.topk; ++tk) {
      const uint raw = IDS[row_base + tk];
      if (raw >= a.e_start && raw < a.e_start + a.e_count) {
        acc = fma(WTS[row_base + tk], partial[tk * stride + lane], acc);
      }
    }
    y_out[lane] = bfloat(acc * a.scale_d);
  }
}

template <typename Codec>
inline void rs_ptrs_up_relu2_narrow_dec(
    const device bfloat* X,
    const device Fp4ExpertPtrs* EXPS,
    const device uint* IDS,
    device bfloat* ACT,
    constant GroupedArgs& a,
    threadgroup bfloat4* tg_x,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint row0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < a.inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;

  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const uint K = a.hidden;
  const uint K4 = K >> Codec::W_SHIFT;
  const device bfloat* x_base = X + size_t(slot / a.topk) * K;
  const uint r_safe = min(row0, a.inter - 1u);
  const size_t sr_safe = rs_scale_row_index<Codec::SCALE_ADDR>(size_t(r_safe));
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(r_safe) * K4 + lane) * 2u;
  const device typename Codec::ScaleT* su0 = (const device typename Codec::ScaleT*)ep.su + sr_safe * K4 + lane;

  float acc_u[RS_MAX_RPS];
  if (K == Codec::K_STEP) {
    typename Codec::ActVec xv;
    if (CFG_STAGE_X != 0u) {
      const uint nthreads = CFG_SG_PER_TG * 32u;
      const device bfloat4* src4 = (const device bfloat4*)x_base;
      for (uint idx = tid; idx < Codec::TG_X_BF4; idx += nthreads) {
        tg_x[idx] = src4[idx];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_valid) Codec::load_act_tg(tg_x + lane * (Codec::LANE_WIDTH >> 2), xv);
    } else {
      Codec::load_act_dev(x_base + lane * Codec::LANE_WIDTH, xv);
    }
    if (!row_valid) return;

    uint4 wv0[4];
    typename Codec::ScaleT sv0[4];
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      if (j < CFG_RPS && (row0 + j) < a.inter) {
        const size_t j4 = size_t(j) * K4;
        wv0[j] = load_u4_al8(wu0 + j4 * 2u);
        sv0[j] = su0[j4];
      }
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      if (j < CFG_RPS && (row0 + j) < a.inter) {
        acc_u[j] = Codec::dot_fma(xv, wv0[j], sv0[j], typename Codec::BiasT(0.0f), 0.0f);
      }
    }
    if (CFG_RPS > 4u) {
      uint4 wv1[4];
      typename Codec::ScaleT sv1[4];
      #pragma unroll
      for (uint j = 4u; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) {
          const size_t j4 = size_t(j) * K4;
          wv1[j - 4u] = load_u4_al8(wu0 + j4 * 2u);
          sv1[j - 4u] = su0[j4];
        }
      }
      #pragma unroll
      for (uint j = 4u; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) {
          acc_u[j] = Codec::dot_fma(xv, wv1[j - 4u], sv1[j - 4u], typename Codec::BiasT(0.0f), 0.0f);
        }
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) acc_u[j] = 0.0f;
    }
    const device bfloat* xr = x_base + lane * Codec::LANE_WIDTH;
    for (uint k0 = 0; k0 < K; k0 += Codec::K_STEP) {
      typename Codec::ActVec xv;
      if (CFG_STAGE_X != 0u) {
        const uint nthreads = CFG_SG_PER_TG * 32u;
        const uint rem_k4 = min(Codec::TG_X_BF4, (K - k0) >> 2);
        const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
        for (uint idx = tid; idx < rem_k4; idx += nthreads) {
          tg_x[idx] = src4[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
          Codec::load_act_tg(tg_x + lane * (Codec::LANE_WIDTH >> 2), xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        if (row_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
          Codec::load_act_dev(xr + k0, xv);
        }
      }
      if (row_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
        const uint off4 = k0 >> Codec::W_SHIFT;
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS && (row0 + j) < a.inter) {
            const size_t j4 = size_t(j) * K4 + off4;
            acc_u[j] = Codec::dot_fma(xv, load_u4_al8(wu0 + j4 * 2u), su0[j4], typename Codec::BiasT(0.0f), acc_u[j]);
          }
        }
      }
    }
    if (!row_valid) return;
  }

  device bfloat* out = ACT + size_t(slot) * a.inter + row0;
  bfloat res[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS && (row0 + j) < a.inter) {
      const float uv = Codec::HAS_TENSOR_SCALE ? (simd_sum(acc_u[j]) * ep.s2_u) : simd_sum(acc_u[j]);
      const float r = max(float(bfloat(uv)), 0.0f);
      res[j] = bfloat(r * r);
    }
  }
  if (lane == 0) {
    if (CFG_RPS == 8u && (row0 + 8u) <= a.inter) {
      *(device bfloat4*)(out + 0u) = bfloat4(res[0], res[1], res[2], res[3]);
      *(device bfloat4*)(out + 4u) = bfloat4(res[4], res[5], res[6], res[7]);
    } else if (CFG_RPS == 4u && (row0 + 4u) <= a.inter) {
      *(device bfloat4*)(out) = bfloat4(res[0], res[1], res[2], res[3]);
    } else if (CFG_RPS == 2u && (row0 + 2u) <= a.inter) {
      *(device bfloat2*)(out) = bfloat2(res[0], res[1]);
    } else {
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) out[j] = res[j];
      }
    }
  }
}

// Per-slot pointer-table down_proj decode (outputs SLOT_OUT[slot, hidden] for models with
// per-expert output RMSNorm before weighted combine, e.g. Amazon Ergo).
// grid = (ceil(hidden / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
template <typename Codec>
inline void rs_ptrs_down_slots_dec(
    const device bfloat* ACT,
    const device Fp4ExpertPtrs* EXPS,
    const device uint* IDS,
    device bfloat* SLOT_OUT,
    constant GroupedArgs& a,
    threadgroup bfloat4* tg_a,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint col0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool col_valid = (col0 < a.hidden);
  if (CFG_STAGE_X == 0u && !col_valid) return;

  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const uint K = a.inter;
  const uint K4 = K >> Codec::W_SHIFT;
  const uint KG = K >> Codec::S_SHIFT;
  const device bfloat* a_base = ACT + size_t(slot) * K;
  const device bfloat* ar = a_base + lane * Codec::LANE_WIDTH;
  const uint c_safe = min(col0, a.hidden - 1u);
  const size_t sc_safe = rs_scale_row_index<Codec::SCALE_ADDR>(size_t(c_safe));
  const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(c_safe) * K4 + lane) * 2u;
  const device typename Codec::ScaleT* sd0 = RS_CODEC_HAS_SCALE
      ? ((const device typename Codec::ScaleT*)ep.sd + sc_safe * KG + (lane >> Codec::LANE_S_SHIFT))
      : nullptr;

  float edot[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS) edot[j] = 0.0f;
  }

  for (uint k0 = 0; k0 < K; k0 += Codec::K_STEP) {
    typename Codec::ActVec av;
    if (CFG_STAGE_X != 0u) {
      const uint nthreads = CFG_SG_PER_TG * 32u;
      const uint rem_k4 = min(Codec::TG_X_BF4, (K - k0) >> 2);
      const device bfloat4* src4 = (const device bfloat4*)(a_base + k0);
      for (uint idx = tid; idx < rem_k4; idx += nthreads) {
        tg_a[idx] = src4[idx];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (col_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
        Codec::load_act_tg(tg_a + lane * (Codec::LANE_WIDTH >> 2), av);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      if (col_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
        Codec::load_act_dev(ar + k0, av);
      }
    }
    if (col_valid && (k0 + lane * Codec::LANE_WIDTH) < K) {
      const uint off4 = k0 >> Codec::W_SHIFT;
      const uint offg = (Codec::W_SHIFT == Codec::S_SHIFT) ? off4 : (k0 >> Codec::S_SHIFT);
      if (CFG_RPS >= Codec::DC_PTRS_MLP_MIN_RPS) {
        uint4 wv[RS_MAX_RPS];
        typename Codec::ScaleT sv[RS_MAX_RPS];
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS && (col0 + j) < a.hidden) {
            const size_t j4 = size_t(j) * K4 + off4;
            const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
            wv[j] = load_u4_al8(wd0 + j4 * 2u);
            if (RS_CODEC_HAS_SCALE) sv[j] = sd0[jg];
          }
        }
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS && (col0 + j) < a.hidden) {
            const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sv[j] : typename Codec::ScaleT(0);
            edot[j] = Codec::dot_fma(av, wv[j], sval, typename Codec::BiasT(0.0f), edot[j]);
          }
        }
      } else {
        #pragma unroll
        for (uint j = 0; j < RS_MAX_RPS; ++j) {
          if (j < CFG_RPS && (col0 + j) < a.hidden) {
            const size_t j4 = size_t(j) * K4 + off4;
            const size_t jg = rs_scale_j_from_j4<Codec>(j4, j, KG, offg);
            const typename Codec::ScaleT sval = RS_CODEC_HAS_SCALE ? sd0[jg] : typename Codec::ScaleT(0);
            edot[j] = Codec::dot_fma(av, load_u4_al8(wd0 + j4 * 2u), sval, typename Codec::BiasT(0.0f), edot[j]);
          }
        }
      }
    }
  }

  if (!col_valid) return;
  device bfloat* out = SLOT_OUT + size_t(slot) * a.hidden + col0;
  bfloat res[RS_MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < RS_MAX_RPS; ++j) {
    if (j < CFG_RPS && (col0 + j) < a.hidden) {
      const float dv = Codec::HAS_TENSOR_SCALE ? (simd_sum(edot[j]) * ep.s2_d) : simd_sum(edot[j]);
      if (lane == 0) res[j] = bfloat(dv);
    }
  }
  if (lane == 0) {
    if (CFG_RPS == 8u && (col0 + 8u) <= a.hidden && ((a.hidden & 3u) == 0u)) {
      *(device bfloat4*)(out + 0u) = bfloat4(res[0], res[1], res[2], res[3]);
      *(device bfloat4*)(out + 4u) = bfloat4(res[4], res[5], res[6], res[7]);
    } else if (CFG_RPS == 4u && (col0 + 4u) <= a.hidden && ((a.hidden & 3u) == 0u)) {
      *(device bfloat4*)(out) = bfloat4(res[0], res[1], res[2], res[3]);
    } else if (CFG_RPS == 2u && (col0 + 2u) <= a.hidden && ((a.hidden & 1u) == 0u)) {
      *(device bfloat2*)(out) = bfloat2(res[0], res[1]);
    } else {
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (col0 + j) < a.hidden) out[j] = res[j];
      }
    }
  }
}

#endif // HYBRIDAFD_FP4_COMMON_METAL

#endif // HYBRIDAFD_ROW_STREAM_MOE_SKELETON_METAL
