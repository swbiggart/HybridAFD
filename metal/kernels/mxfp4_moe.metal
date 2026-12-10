// SPDX-License-Identifier: Apache-2.0
// Production Autotuning + warp-compacted MXFP4 (E2M1 + UE8M0 g32) Metal 4 MoE kernels.
//
// Compile-time [[function_constant(0..5)]] specialization (ZERO runtime branches in hot loops):
//   - CFG_SG_PER_TG (0) : SIMDgroups per threadgroup (1, 2, 4, 8)
//   - CFG_RPS       (1) : output rows/cols per SIMDgroup (1, 2, 4, 8)
//   - CFG_K_UNROLL  (2) : K-loop unroll factor (1, 2)
//   - CFG_STAGE_X   (3) : optional threadgroup X staging for gate_up_glu (0, 1)
//   - CFG_HAS_GATE  (4) : optional compile-time gate_proj presence (0 = up-only, 1 = gate+up)
//   - CFG_ACT_MODE  (5) : optional compile-time activation mode (0..3)
//
// Preserves 100.000% bit-exact BF16 parity (max_ulp == 0) with baselines/mxfp4_baseline.metal.
#include "fp4_common.metal"

constant uint CFG_SG_PER_TG    [[function_constant(0)]];
constant uint CFG_RPS          [[function_constant(1)]];
constant uint CFG_K_UNROLL     [[function_constant(2)]];
constant uint CFG_STAGE_X      [[function_constant(3)]];
constant uint CFG_HAS_GATE_RAW [[function_constant(4)]];
constant uint CFG_ACT_MODE_RAW [[function_constant(5)]];
constant float CFG_ACT_LIMIT_RAW [[function_constant(6)]];
constant bool HAS_CFG_HAS_GATE = is_function_constant_defined(CFG_HAS_GATE_RAW);
constant bool HAS_CFG_ACT_MODE = is_function_constant_defined(CFG_ACT_MODE_RAW);
constant bool HAS_CFG_ACT_LIMIT = is_function_constant_defined(CFG_ACT_LIMIT_RAW);
constant uint CFG_HAS_GATE     = HAS_CFG_HAS_GATE ? CFG_HAS_GATE_RAW : 1u;
constant uint CFG_ACT_MODE     = HAS_CFG_ACT_MODE ? CFG_ACT_MODE_RAW : 0u;
constant float CFG_ACT_LIMIT   = HAS_CFG_ACT_LIMIT ? CFG_ACT_LIMIT_RAW : 0.0f;

#include "codecs/mxfp4.metal"
#include "row_stream_moe_skeleton.metal"

// Autotuned specialized fused gate + up + SwiGLU (MXFP4 E2M1 + UE8M0 g32):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1)
// TG   = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp4_gate_up_glu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
    const device uint* IDS [[buffer(5)]],
    device bfloat* ACT [[buffer(6)]],
    constant FusedArgs& a [[buffer(7)]],
    threadgroup bfloat4* tg_x [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_fused_gate_up<Mxfp4Codec>(
      X, WG, SG, nullptr, WU, SU, nullptr, IDS, ACT,
      a.hidden, a.inter, a.e_start, a.e_count, a.topk,
      1.0f, 1.0f, (CFG_ACT_MODE == 1u), CFG_ACT_LIMIT,
      tg_x, tid, sg, lane, tg);
}

// Autotuned + warp-compacted down_proj + weighted topk combine (MXFP4 E2M1 + UE8M0 g32):
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp4_down_combine(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device uchar* SD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant FusedArgs& a [[buffer(6)]],
    threadgroup float* partial [[threadgroup(0)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_fused_down_combine_dynamic<Mxfp4Codec>(
      ACT, WD, SD, IDS, WTS, Y,
      a.hidden, a.inter, a.e_start, a.e_count, a.topk, 1.0f,
      partial, sg, lane, tg);
}

// ============================================================================
// Grouped-by-Expert Prefill Kernels (BM <= 8 tokens per weight read, ZERO stack spills)
// Uses threadgroup X/ACT staging + compile-time unrolled scalar accumulators.
// Preserves exact K-order reduction -> max_ulp == 0 bit-exact with decode.
// ============================================================================
constant constexpr uint MXFP4_GRP_BM = 8u;

// grid = (ceil(inter / (4 * 1)), n_tiles, 1), TG = (128, 1, 1) [4 SIMDgroups, 1 row/SG]
kernel void mxfp4_gate_up_glu_grouped(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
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
  const uint m_cnt = min(tile.count, MXFP4_GRP_BM);
  if (m_cnt == 0u) return;

  uint tok_rows[MXFP4_GRP_BM];
  uint dst_slots[MXFP4_GRP_BM];
  float acc_g[MXFP4_GRP_BM];
  float acc_u[MXFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    dst_slots[m] = s;
    tok_rows[m] = s / a.topk;
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const size_t base_r = size_t(tile.expert) * a.inter + row;
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device uchar* sg0 = SG + base_r * K4 + lane;
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device uchar* su0 = SU + base_r * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    if (k0 + lane * 32u >= K) break;
    const uint off4 = k0 >> 5;
    const uint4 wgv = wg0[off4];
    const uchar sgv = sg0[off4];
    const uint4 wuv = wu0[off4];
    const uchar suv = su0[off4];
    const uint x_off = k0 + lane * 32u;
    #pragma unroll
    for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
      if (m < m_cnt) {
        bfloat4 xv[8];
        load_bf16_32_bf4(X + size_t(tok_rows[m]) * K + x_off, xv);
        acc_g[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wgv), sgv, acc_g[m]);
        acc_u[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wuv), suv, acc_u[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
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

// grid = (ceil(hidden / 4), n_tiles, 1), TG = (128, 1, 1) [4 SIMDgroups, 1 col/SG]
kernel void mxfp4_down_proj_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device uchar* SD [[buffer(2)]],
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
  const uint m_cnt = min(tile.count, MXFP4_GRP_BM);
  if (m_cnt == 0u) return;

  uint dst_slots[MXFP4_GRP_BM];
  float acc[MXFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    acc[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 5;
  const size_t base_r = size_t(tile.expert) * a.hidden + col;
  const device uint4* wd0 = WD + base_r * K4 + lane;
  const device uchar* sd0 = SD + base_r * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    if (k0 + lane * 32u >= K) break;
    const uint off4 = k0 >> 5;
    const uint4 wdv = wd0[off4];
    const uchar sdv = sd0[off4];
    const uint a_off = k0 + lane * 32u;
    #pragma unroll
    for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
      if (m < m_cnt) {
        bfloat4 av[8];
        load_bf16_32_bf4(ACT + size_t(dst_slots[m]) * K + a_off, av);
        acc[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(av, wdv), sdv, acc[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval = simd_sum(acc[m]);
      if (lane == 0) {
        SLOT_OUT[size_t(dst_slots[m]) * a.hidden + col] = bfloat(dval);
      }
    }
  }
}

// ============================================================================
// Pointer-Table Zero-Copy MXFP4 Kernels (arbitrary safetensors layouts)
// Specialized via [[function_constant(0..5)]] for zero runtime branch/register overhead.
// ============================================================================

// Autotuned specialized decode fused gate+up+act (pointer-table zero-copy):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp4_gate_up_glu_ptrs_dec(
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
  rs_ptrs_gate_up_dec<Mxfp4Codec>(
      X, EXPS, IDS, ACT, a,
      HAS_CFG_HAS_GATE, CFG_HAS_GATE, HAS_CFG_ACT_MODE, CFG_ACT_MODE,
      tg_x, tid, sg, lane, tg);
}

// Autotuned specialized decode fused down_proj + weighted topk combine (pointer-table zero-copy):
// ZERO active_tk register bloat, dynamic TG partial [[threadgroup(0)]] = a.topk * (CFG_RPS + 1) * 4B.
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp4_down_combine_ptrs_dec(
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
  rs_ptrs_down_combine_dec<Mxfp4Codec>(
      ACT, EXPS, IDS, WTS, Y, a, partial, sg, lane, tg);
}

// Per-slot pointer-table down_proj decode (outputs SLOT_OUT for models with per-expert output RMSNorm, e.g. Ergo):
// grid = (ceil(hidden / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp4_down_slots_ptrs_dec(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    device bfloat* SLOT_OUT [[buffer(3)]],
    constant GroupedArgs& a [[buffer(4)]],
    threadgroup bfloat4* tg_a [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  rs_ptrs_down_slots_dec<Mxfp4Codec>(
      ACT, EXPS, IDS, SLOT_OUT, a, tg_a, tid, sg, lane, tg);
}

// Grouped-by-expert pointer-table gate+up+act (BM <= 8, threadgroup X staging, ZERO spills):
// grid = (ceil(inter / 4), n_tiles, 1), TG = (128, 1, 1)
kernel void mxfp4_gate_up_glu_ptrs_grouped(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, MXFP4_GRP_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[MXFP4_GRP_BM];
  threadgroup uint tg_slot[MXFP4_GRP_BM];
  threadgroup bfloat4 tg_x[MXFP4_GRP_BM][256];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row = tg.x * 4u + sg;
  const bool row_valid = (row < a.inter);
  const Fp4ExpertPtrs ep = EXPS[tile.expert];

  float acc_g[MXFP4_GRP_BM];
  float acc_u[MXFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);
  const uint r_clamped = min(row, a.inter - 1u);
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(r_clamped) * K4 + lane) * 2u) : nullptr;
  const device uchar* sg0 = has_gate ? ((const device uchar*)ep.sg + size_t(r_clamped) * K4 + lane) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(r_clamped) * K4 + lane) * 2u;
  const device uchar* su0 = (const device uchar*)ep.su + size_t(r_clamped) * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    const uint rem_k4 = min(256u, (K - k0) >> 2);
    for (uint m = 0; m < m_cnt; ++m) {
      const device bfloat4* xsrc = (const device bfloat4*)(X + size_t(tg_tok[m]) * K + k0);
      if (tid < rem_k4) tg_x[m][tid] = xsrc[tid];
      if (tid + 128u < rem_k4) tg_x[m][tid + 128u] = xsrc[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_valid && (k0 + lane * 32u) < K) {
      const uint off4 = k0 >> 5;
      const uint4 wgv = has_gate ? load_u4_al8(wg0 + off4 * 2u) : uint4(0u);
      const uchar sgv = has_gate ? sg0[off4] : uchar(0u);
      const uint4 wuv = load_u4_al8(wu0 + off4 * 2u);
      const uchar suv = su0[off4];
      const uint lane_x = lane * 8u;
      #pragma unroll
      for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
        if (m < m_cnt) {
          bfloat4 xv[8];
          load_bf16_32_tg(&tg_x[m][lane_x], xv);
          if (has_gate) acc_g[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wgv), sgv, acc_g[m]);
          acc_u[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wuv), suv, acc_u[m]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!row_valid) return;
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = has_gate ? simd_sum(acc_g[m]) : 0.0f;
      const float uval = simd_sum(acc_u[m]);
      if (lane == 0) {
        ACT[size_t(tg_slot[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap);
      }
    }
  }
}

// Grouped-by-expert pointer-table down_proj (BM <= 8, RPS=2 cols/SG, threadgroup ACT staging, ZERO spills):
// grid = (ceil(hidden / 8), n_tiles, 1), TG = (128, 1, 1)
kernel void mxfp4_down_proj_ptrs_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* SLOT_OUT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, MXFP4_GRP_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[MXFP4_GRP_BM];
  threadgroup bfloat4 tg_a[MXFP4_GRP_BM][256];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col0 = (tg.x * 4u + sg) * 2u;
  const bool valid0 = (col0 < a.hidden);
  const bool valid1 = (col0 + 1u < a.hidden);
  const Fp4ExpertPtrs ep = EXPS[tile.expert];

  float acc0[MXFP4_GRP_BM];
  float acc1[MXFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 5;
  const uint c0_clamped = min(col0, a.hidden - 1u);
  const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(c0_clamped) * K4 + lane) * 2u;
  const device uchar* sd0 = (const device uchar*)ep.sd + size_t(c0_clamped) * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    const uint rem_k4 = min(256u, (K - k0) >> 2);
    for (uint m = 0; m < m_cnt; ++m) {
      const device bfloat4* asrc = (const device bfloat4*)(ACT + size_t(tg_slot[m]) * K + k0);
      if (tid < rem_k4) tg_a[m][tid] = asrc[tid];
      if (tid + 128u < rem_k4) tg_a[m][tid + 128u] = asrc[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid0 && (k0 + lane * 32u) < K) {
      const uint off4 = k0 >> 5;
      const uint4 wdv0 = load_u4_al8(wd0 + off4 * 2u);
      const uchar sdv0 = sd0[off4];
      const uint4 wdv1 = valid1 ? load_u4_al8(wd0 + (K4 + off4) * 2u) : uint4(0u);
      const uchar sdv1 = valid1 ? sd0[K4 + off4] : uchar(0u);
      const uint lane_a = lane * 8u;
      #pragma unroll
      for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
        if (m < m_cnt) {
          bfloat4 av[8];
          load_bf16_32_tg(&tg_a[m][lane_a], av);
          acc0[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(av, wdv0), sdv0, acc0[m]);
          if (valid1) acc1[m] = mxfp4_scaled_fma(mxfp4_dot32_bf4(av, wdv1), sdv1, acc1[m]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!valid0) return;
  #pragma unroll
  for (uint m = 0; m < MXFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval0 = simd_sum(acc0[m]);
      const float dval1 = valid1 ? simd_sum(acc1[m]) : 0.0f;
      if (lane == 0) {
        device bfloat* out = SLOT_OUT + size_t(tg_slot[m]) * a.hidden + col0;
        out[0] = bfloat(dval0);
        if (valid1) out[1] = bfloat(dval1);
      }
    }
  }
}

// ============================================================================
// Metal 4 Tensor-Unit (simdgroup_matrix<bfloat,8,8>) Grouped Prefill Kernels
// Strictly for prefill (n_rows >= 33): BM=32, BN=32, BK=64 (12 KB TG SRAM, zero spills!).
// ============================================================================
constant constexpr uint MXFP4_MMA_BM = 32u;

inline float mxfp4_ue8m0_scale_x16384(uchar sc) {
  return as_type<float>(uint(sc) << 23) * 16384.0f;
}

// grid = (ceil(inter / 32), n_tiles, 1), TG = (128, 1, 1) [4 SGs: 2x2 over 32x32, BK=64]
kernel void mxfp4_gate_up_glu_mma_prefill(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* ACT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, MXFP4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[MXFP4_MMA_BM];
  threadgroup uint tg_slot[MXFP4_MMA_BM];
  threadgroup bfloat tg_x[32][64];
  threadgroup bfloat tg_wg[32][64];
  threadgroup bfloat tg_wu[32][64];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);
  const uint K = a.hidden;
  const uint K_u32 = K >> 3;
  const uint K_s32 = K >> 5;
  const device uint* wg_base = has_gate ? (const device uint*)ep.wg : nullptr;
  const device uchar* sg_base = has_gate ? (const device uchar*)ep.sg : nullptr;
  const device uint* wu_base = (const device uint*)ep.wu;
  const device uchar* su_base = (const device uchar*)ep.su;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  simdgroup_float8x8 acc_g[2][2];
  simdgroup_float8x8 acc_u[2][2];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi) {
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      if (has_gate) acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint xm_row0 = tid >> 4;
  const uint xm_col4 = (tid & 15u) * 4u;
  const uint wr_row0 = tid >> 3;
  const uint q = tid & 7u;

  for (uint k0 = 0; k0 < K; k0 += 64u) {
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint mr = xm_row0 + pass * 8u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
      if (mr < m_cnt && (k0 + xm_col4) < K) {
        *dst4 = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 5) + (q >> 2);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint rg = n0 + rs;
      if (rg < a.inter && (k0 + q * 8u) < K) {
        if (has_gate) {
          const float sc_g = mxfp4_ue8m0_scale_x16384(sg_base[size_t(rg) * K_s32 + s_off]);
          fp4_unpack8_bf16(wg_base[size_t(rg) * K_u32 + w_off], sc_g, &tg_wg[rs][q * 8u]);
        }
        const float sc_u = mxfp4_ue8m0_scale_x16384(su_base[size_t(rg) * K_s32 + s_off]);
        fp4_unpack8_bf16(wu_base[size_t(rg) * K_u32 + w_off], sc_u, &tg_wu[rs][q * 8u]);
      } else {
        if (has_gate) {
          threadgroup bfloat4* dg = (threadgroup bfloat4*)(&tg_wg[rs][q * 8u]);
          dg[0] = bfloat4(bfloat(0.0f)); dg[1] = bfloat4(bfloat(0.0f));
        }
        threadgroup bfloat4* du = (threadgroup bfloat4*)(&tg_wu[rs][q * 8u]);
        du[0] = bfloat4(bfloat(0.0f)); du[1] = bfloat4(bfloat(0.0f));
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
        simdgroup_bfloat8x8 mwu;
        if (has_gate) {
          simdgroup_bfloat8x8 mwg;
          simdgroup_load(mwg, &tg_wg[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc_g[0][ni], mx0, mwg, acc_g[0][ni]);
          simdgroup_multiply_accumulate(acc_g[1][ni], mx1, mwg, acc_g[1][ni]);
        }
        simdgroup_load(mwu, &tg_wu[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_u[0][ni], mx0, mwu, acc_u[0][ni]);
        simdgroup_multiply_accumulate(acc_u[1][ni], mx1, mwu, acc_u[1][ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_og = (threadgroup float*)&tg_wg[0][0];
  threadgroup float* tg_ou = (threadgroup float*)&tg_wu[0][0];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi) {
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      const uint off = (sg_m * 16u + mi * 8u) * 32u + (sg_n * 16u + ni * 8u);
      if (has_gate) simdgroup_store(acc_g[mi][ni], tg_og + off, 32);
      simdgroup_store(acc_u[mi][ni], tg_ou + off, 32);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    const uint out_r = n0 + c;
    if (out_r < a.inter) {
      const float gv = has_gate ? tg_og[m * 32u + c] : 0.0f;
      ACT[size_t(tg_slot[m]) * a.inter + out_r] =
          fp4_apply_act(gv, tg_ou[m * 32u + c], a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap);
    }
  }
}

// grid = (ceil(hidden / 32), n_tiles, 1), TG = (128, 1, 1) [4 SGs: 2x2 over 32x32, BK=64, 8 KB TG SRAM]
kernel void mxfp4_down_proj_mma_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device bfloat* SLOT_OUT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, MXFP4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[MXFP4_MMA_BM];
  threadgroup bfloat tg_a[32][64];
  threadgroup bfloat tg_wd[32][64];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.inter;
  const uint K_u32 = K >> 3;
  const uint K_s32 = K >> 5;
  const device uint* wd_base = (const device uint*)ep.wd;
  const device uchar* sd_base = (const device uchar*)ep.sd;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  simdgroup_float8x8 acc[2][2];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi) {
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint am_row0 = tid >> 4;
  const uint am_col4 = (tid & 15u) * 4u;
  const uint wr_row0 = tid >> 3;
  const uint q = tid & 7u;

  for (uint k0 = 0; k0 < K; k0 += 64u) {
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
      const uint mr = am_row0 + pass * 8u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_a[mr][am_col4]);
      if (mr < m_cnt && (k0 + am_col4) < K) {
        *dst4 = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    const uint w_off = (k0 >> 3) + q;
    const uint s_off = (k0 >> 5) + (q >> 2);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint cg = n0 + rs;
      if (cg < a.hidden && (k0 + q * 8u) < K) {
        const float sc_d = mxfp4_ue8m0_scale_x16384(sd_base[size_t(cg) * K_s32 + s_off]);
        fp4_unpack8_bf16(wd_base[size_t(cg) * K_u32 + w_off], sc_d, &tg_wd[rs][q * 8u]);
      } else {
        threadgroup bfloat4* dd = (threadgroup bfloat4*)(&tg_wd[rs][q * 8u]);
        dd[0] = bfloat4(bfloat(0.0f)); dd[1] = bfloat4(bfloat(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0; ks < 64u; ks += 8u) {
      simdgroup_bfloat8x8 ma0, ma1;
      simdgroup_load(ma0, &tg_a[sg_m * 16u + 0u][ks], 64);
      simdgroup_load(ma1, &tg_a[sg_m * 16u + 8u][ks], 64);
      #pragma unroll
      for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_bfloat8x8 mwd;
        simdgroup_load(mwd, &tg_wd[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][ni], ma0, mwd, acc[0][ni]);
        simdgroup_multiply_accumulate(acc[1][ni], ma1, mwd, acc[1][ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_od = (threadgroup float*)&tg_wd[0][0];
  #pragma unroll
  for (uint mi = 0; mi < 2u; ++mi) {
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      simdgroup_store(acc[mi][ni], tg_od + (sg_m * 16u + mi * 8u) * 32u + (sg_n * 16u + ni * 8u), 32);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    const uint out_c = n0 + c;
    if (out_c < a.hidden) {
      SLOT_OUT[size_t(tg_slot[m]) * a.hidden + out_c] = bfloat(tg_od[m * 32u + c]);
    }
  }
}

#if defined(HYBRIDAFD_HAS_NAX) && HYBRIDAFD_HAS_NAX
// ============================================================================
// Metal 4 NAX Grouped MoE Prefill (Apple M5+ / applegpu_g17+):
//   BM=64, BN=64 (gate+up+act) / BN=128 (down), BK=64, TG=256 (8-SG NAX).
//   Supports both pointer-table (Ergo/generic) and contiguous (DeepSeek-V4.1) layouts.
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void mxfp4_gate_up_glu_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* ACT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[64][64];
  threadgroup bfloat Wg[64][64];
  threadgroup bfloat Wu[64][64];
  threadgroup uint tg_slot[64];
  threadgroup uint tg_tok[64];

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);
  nax_moe_mxfp4_gu_m64n64_body(
      X,
      has_gate ? (const device uint2*)ep.wg : nullptr,
      has_gate ? (const device uchar*)ep.sg : nullptr,
      (const device uint2*)ep.wu,
      (const device uchar*)ep.su,
      has_gate,
      SLOTS, tile.offset, m_cnt, ACT, a.hidden, a.inter, a.topk,
      a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap,
      Xs, Wg, Wu, tg_slot, tg_tok, tid, tg.x * 64u);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mxfp4_down_proj_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* SLOT_OUT [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[64][64];
  threadgroup bfloat Wd[128][64];
  threadgroup uint tg_slot[64];

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  nax_moe_mxfp4_dn_m64n128_body(
      ACT, (const device uint2*)ep.wd, (const device uchar*)ep.sd,
      SLOTS, tile.offset, m_cnt, SLOT_OUT, a.inter, a.hidden,
      Xs, Wd, tg_slot, tid, tg.x * 128u);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mxfp4_contig_gate_up_glu_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device ushort* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[64][64];
  threadgroup bfloat Wg[64][64];
  threadgroup bfloat Wu[64][64];
  threadgroup uint tg_slot[64];
  threadgroup uint tg_tok[64];

  const uint K = a.hidden;
  const size_t e_w_stride = size_t(a.inter) * size_t(K >> 4);
  const size_t e_s_stride = size_t(a.inter) * size_t(K >> 5);
  const device uint2* wg_e = (const device uint2*)WG + size_t(tile.expert) * e_w_stride;
  const device uchar* sg_e = SG + size_t(tile.expert) * e_s_stride;
  const device uint2* wu_e = (const device uint2*)WU + size_t(tile.expert) * e_w_stride;
  const device uchar* su_e = SU + size_t(tile.expert) * e_s_stride;
  const bool has_gate = (a.act_mode != 3u);
  nax_moe_mxfp4_gu_m64n64_body(
      X, wg_e, sg_e, wu_e, su_e, has_gate,
      SLOTS, tile.offset, m_cnt, ACT, K, a.inter, a.topk,
      a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap,
      Xs, Wg, Wu, tg_slot, tg_tok, tid, tg.x * 64u);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void mxfp4_contig_down_proj_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device uchar* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[64][64];
  threadgroup bfloat Wd[128][64];
  threadgroup uint tg_slot[64];

  const uint K = a.inter;
  const size_t e_w_stride = size_t(a.hidden) * size_t(K >> 4);
  const size_t e_s_stride = size_t(a.hidden) * size_t(K >> 5);
  const device uint2* wd_e = (const device uint2*)WD + size_t(tile.expert) * e_w_stride;
  const device uchar* sd_e = SD + size_t(tile.expert) * e_s_stride;
  nax_moe_mxfp4_dn_m64n128_body(
      ACT, wd_e, sd_e, SLOTS, tile.offset, m_cnt, SLOT_OUT, K, a.hidden,
      Xs, Wd, tg_slot, tid, tg.x * 128u);
}
#endif // HYBRIDAFD_HAS_NAX
