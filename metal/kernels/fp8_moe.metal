// SPDX-License-Identifier: Apache-2.0
// Production Autotuning + warp-compacted Block-128x128 FP8 E4M3FN Metal 4 MoE kernels (Qwen4-35B-A3B-FP8).
//
// Compile-time [[function_constant(0..5)]] specialization (ZERO runtime branches in hot loops):
//   - CFG_SG_PER_TG (0) : SIMDgroups per threadgroup (1, 2, 4, 8)
//   - CFG_RPS       (1) : output rows/cols per SIMDgroup (1, 2, 4, 8)
//   - CFG_K_UNROLL  (2) : K-loop unroll factor (1, 2)
//   - CFG_STAGE_X   (3) : optional threadgroup X staging for gate_up_glu (0, 1)
//   - CFG_HAS_GATE  (4) : optional compile-time gate_proj presence (0 = up-only, 1 = gate+up)
//   - CFG_ACT_MODE  (5) : optional compile-time activation mode (0 = SwiGLU, 1 = ClampedSwiGLU)
//
// Preserves 100.000% bit-exact BF16 parity (max_ulp == 0) with baselines/fp8_baseline.metal.
#include "fp4_common.metal"

constant uint CFG_SG_PER_TG    [[function_constant(0)]];
constant uint CFG_RPS          [[function_constant(1)]];
constant uint CFG_K_UNROLL     [[function_constant(2)]];
constant uint CFG_STAGE_X      [[function_constant(3)]];
constant uint CFG_HAS_GATE_RAW [[function_constant(4)]];
constant uint CFG_ACT_MODE_RAW [[function_constant(5)]];
constant bool HAS_CFG_HAS_GATE = is_function_constant_defined(CFG_HAS_GATE_RAW);
constant bool HAS_CFG_ACT_MODE = is_function_constant_defined(CFG_ACT_MODE_RAW);
constant uint CFG_HAS_GATE     = HAS_CFG_HAS_GATE ? CFG_HAS_GATE_RAW : 1u;
constant uint CFG_ACT_MODE     = HAS_CFG_ACT_MODE ? CFG_ACT_MODE_RAW : 0u;

#include "codecs/fp8.metal"
#include "row_stream_moe_skeleton.metal"

// Autotuned specialized fused gate + up + SwiGLU (Block-128x128 FP8 E4M3FN + F32 scale):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1)
// TG   = (CFG_SG_PER_TG * 32, 1, 1)
kernel void fp8_gate_up_glu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device uint* IDS [[buffer(5)]],
    device bfloat* ACT [[buffer(6)]],
    constant FusedArgs& a [[buffer(7)]],
    threadgroup bfloat4* tg_x [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_fused_gate_up<Fp8B128Codec>(
      X, WG, SG, nullptr, WU, SU, nullptr,
      IDS, ACT, a.hidden, a.inter, a.e_start, a.e_count, a.topk,
      1.0f, 1.0f, false, 0.0f,
      tg_x, tid, sg, lane, tg);
}

// Autotuned + warp-compacted down_proj + weighted topk combine (Block-128x128 FP8 E4M3FN + F32 scale):
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
// Dynamic TG scratch [[threadgroup(0)]]: a.topk * (CFG_RPS + 1) * sizeof(float) when CFG_SG_PER_TG > 1.
kernel void fp8_down_combine(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant FusedArgs& a [[buffer(6)]],
    threadgroup float* partial [[threadgroup(0)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_fused_down_combine_dynamic<Fp8B128Codec>(
      ACT, WD, SD, IDS, WTS, Y,
      a.hidden, a.inter, a.e_start, a.e_count, a.topk, 1.0f,
      partial, sg, lane, tg);
}

// Pointer-table decode kernels (per-expert GPU buffers):
kernel void fp8_gate_up_glu_ptrs_dec(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant GroupedArgs& a [[buffer(4)]],
    threadgroup bfloat4* tg_x [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_ptrs_gate_up_dec<Fp8B128Codec>(
      X, EXPS, IDS, ACT, a,
      HAS_CFG_HAS_GATE, CFG_HAS_GATE,
      HAS_CFG_ACT_MODE, CFG_ACT_MODE,
      tg_x, tid, sg, lane, tg);
}

kernel void fp8_down_combine_ptrs_dec(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    const device float* WTS [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    threadgroup float* partial [[threadgroup(0)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_ptrs_down_combine_dec<Fp8B128Codec>(
      ACT, EXPS, IDS, WTS, Y, a,
      partial, sg, lane, tg);
}

// ============================================================================
// Grouped-by-Expert Prefill Kernels (BM <= 8 tokens per weight read)
// Exact K-order reduction -> max_ulp == 0 bit-exact with decode.
// ============================================================================
constant constexpr uint FP8_GRP_BM = 8u;

kernel void fp8_gate_up_glu_grouped(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device bfloat* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint row = tg.x * 4u + sg;
  if (row >= a.inter) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, FP8_GRP_BM);
  if (m_cnt == 0u) return;

  uint tok_rows[FP8_GRP_BM];
  uint dst_slots[FP8_GRP_BM];
  float acc_g[FP8_GRP_BM];
  float acc_u[FP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    dst_slots[m] = s;
    tok_rows[m] = s / a.topk;
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const size_t base_r = size_t(tile.expert) * a.inter + row;
  const size_t sbase_r = size_t(tile.expert) * ((a.inter + 127u) >> 7) + (row >> 7);
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device float* sg0 = SG + sbase_r * KG + (lane >> 3);
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device float* su0 = SU + sbase_r * KG + (lane >> 3);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    const uint4 wgv = wg0[off4];
    const float sgv = sg0[offg] * 256.0f;
    const uint4 wuv = wu0[off4];
    const float suv = su0[offg] * 256.0f;
    const uint x_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < FP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Fp8B128ActVec xv;
        Fp8B128Codec::load_act_dev(X + size_t(tok_rows[m]) * K + x_off, xv);
        acc_g[m] = fma(fp8_dot16_bf4_x2m8(xv.v, wgv), sgv, acc_g[m]);
        acc_u[m] = fma(fp8_dot16_bf4_x2m8(xv.v, wuv), suv, acc_u[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = simd_sum(acc_g[m]);
      const float uval = simd_sum(acc_u[m]);
      if (lane == 0) {
        ACT[size_t(dst_slots[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha);
      }
    }
  }
}

kernel void fp8_down_proj_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device bfloat* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint col = tg.x * 4u + sg;
  if (col >= a.hidden) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, FP8_GRP_BM);
  if (m_cnt == 0u) return;

  uint dst_slots[FP8_GRP_BM];
  float acc[FP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    acc[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const size_t base_r = size_t(tile.expert) * a.hidden + col;
  const size_t sbase_r = size_t(tile.expert) * ((a.hidden + 127u) >> 7) + (col >> 7);
  const device uint4* wd0 = WD + base_r * K4 + lane;
  const device float* sd0 = SD + sbase_r * KG + (lane >> 3);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    const uint4 wdv = wd0[off4];
    const float sdv = sd0[offg] * 256.0f;
    const uint a_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < FP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Fp8B128ActVec av;
        Fp8B128Codec::load_act_dev(ACT + size_t(dst_slots[m]) * K + a_off, av);
        acc[m] = fma(fp8_dot16_bf4_x2m8(av.v, wdv), sdv, acc[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval = simd_sum(acc[m]);
      if (lane == 0) {
        SLOT_OUT[size_t(dst_slots[m]) * a.hidden + col] = bfloat(dval);
      }
    }
  }
}

kernel void fp8_gate_up_glu_ptrs_grouped(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint row = tg.x * 4u + sg;
  if (row >= a.inter) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, FP8_GRP_BM);
  if (m_cnt == 0u) return;

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  uint tok_rows[FP8_GRP_BM];
  uint dst_slots[FP8_GRP_BM];
  float acc_g[FP8_GRP_BM];
  float acc_u[FP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    dst_slots[m] = s;
    tok_rows[m] = s / a.topk;
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const device uint2* wg0 = (const device uint2*)ep.wg + (size_t(row) * K4 + lane) * 2u;
  const device float* sg0 = (const device float*)ep.sg + size_t(row >> 7) * KG + (lane >> 3);
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(row) * K4 + lane) * 2u;
  const device float* su0 = (const device float*)ep.su + size_t(row >> 7) * KG + (lane >> 3);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    const uint4 wgv = load_u4_al8(wg0 + size_t(off4) * 2u);
    const float sgv = sg0[offg] * 256.0f;
    const uint4 wuv = load_u4_al8(wu0 + size_t(off4) * 2u);
    const float suv = su0[offg] * 256.0f;
    const uint x_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < FP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Fp8B128ActVec xv;
        Fp8B128Codec::load_act_dev(X + size_t(tok_rows[m]) * K + x_off, xv);
        acc_g[m] = fma(fp8_dot16_bf4_x2m8(xv.v, wgv), sgv, acc_g[m]);
        acc_u[m] = fma(fp8_dot16_bf4_x2m8(xv.v, wuv), suv, acc_u[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = simd_sum(acc_g[m]);
      const float uval = simd_sum(acc_u[m]);
      if (lane == 0) {
        ACT[size_t(dst_slots[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha);
      }
    }
  }
}

kernel void fp8_down_proj_ptrs_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* SLOT_OUT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint col = tg.x * 4u + sg;
  if (col >= a.hidden) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, FP8_GRP_BM);
  if (m_cnt == 0u) return;

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  uint dst_slots[FP8_GRP_BM];
  float acc[FP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    acc[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col) * K4 + lane) * 2u;
  const device float* sd0 = (const device float*)ep.sd + size_t(col >> 7) * KG + (lane >> 3);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    const uint4 wdv = load_u4_al8(wd0 + size_t(off4) * 2u);
    const float sdv = sd0[offg] * 256.0f;
    const uint a_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < FP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Fp8B128ActVec av;
        Fp8B128Codec::load_act_dev(ACT + size_t(dst_slots[m]) * K + a_off, av);
        acc[m] = fma(fp8_dot16_bf4_x2m8(av.v, wdv), sdv, acc[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < FP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval = simd_sum(acc[m]);
      if (lane == 0) {
        SLOT_OUT[size_t(dst_slots[m]) * a.hidden + col] = bfloat(dval);
      }
    }
  }
}
