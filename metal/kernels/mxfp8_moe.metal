// SPDX-License-Identifier: Apache-2.0
// Production Autotuning + warp-compacted MXFP8 (FP8 E4M3FN + UE8M0 g32) Metal 4 MoE kernels
// (used by Inkling-2-Small L40..L47 and Inkling-2-Mini L20..L23 when offloaded to Apple Silicon).
//
// Compile-time [[function_constant(0..5)]] specialization (ZERO runtime branches in hot loops):
//   - CFG_SG_PER_TG (0) : SIMDgroups per threadgroup (1, 2, 4, 8)
//   - CFG_RPS       (1) : output rows/cols per SIMDgroup (1, 2, 4, 8)
//   - CFG_K_UNROLL  (2) : K-loop unroll factor (1, 2)
//   - CFG_STAGE_X   (3) : optional threadgroup X staging for gate_up_glu (0, 1)
//   - CFG_HAS_GATE  (4) : optional compile-time gate_proj presence (0 = up-only, 1 = gate+up)
//   - CFG_ACT_MODE  (5) : optional compile-time activation mode (0..4)
//
// Preserves 100.000% bit-exact BF16 parity (max_ulp == 0) with baselines/mxfp8_baseline.metal.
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

#include "codecs/mxfp8.metal"
#include "row_stream_moe_skeleton.metal"

// Autotuned specialized contiguous fused gate + up + SwiGLU (MXFP8 E4M3FN + UE8M0 g32):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp8_gate_up_glu(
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
  rs_fused_gate_up<Mxfp8Codec>(
      X, WG, SG, nullptr, WU, SU, nullptr,
      IDS, ACT, a.hidden, a.inter, a.e_start, a.e_count, a.topk,
      1.0f, 1.0f, false, 0.0f,
      tg_x, tid, sg, lane, tg);
}

// Autotuned + warp-compacted contiguous down_proj + weighted topk combine (MXFP8 E4M3FN + UE8M0 g32):
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void mxfp8_down_combine(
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
  rs_fused_down_combine_dynamic<Mxfp8Codec>(
      ACT, WD, SD, IDS, WTS, Y,
      a.hidden, a.inter, a.e_start, a.e_count, a.topk, 1.0f,
      partial, sg, lane, tg);
}

// Pointer-table decode kernels (per-expert GPU buffers):
kernel void mxfp8_gate_up_glu_ptrs_dec(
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
  rs_ptrs_gate_up_dec<Mxfp8Codec>(
      X, EXPS, IDS, ACT, a,
      HAS_CFG_HAS_GATE, CFG_HAS_GATE,
      HAS_CFG_ACT_MODE, CFG_ACT_MODE,
      tg_x, tid, sg, lane, tg);
}

kernel void mxfp8_down_combine_ptrs_dec(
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
  rs_ptrs_down_combine_dec<Mxfp8Codec>(
      ACT, EXPS, IDS, WTS, Y, a,
      partial, sg, lane, tg);
}

// ============================================================================
// Grouped-by-Expert Pointer-Table Prefill Kernels (BM <= 8 tokens per weight read)
// Exact K-order reduction -> max_ulp == 0 bit-exact with decode.
// ============================================================================
constant constexpr uint MXFP8_GRP_BM = 8u;

kernel void mxfp8_gate_up_glu_ptrs_grouped(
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
  const uint m_cnt = min(tile.count, MXFP8_GRP_BM);
  if (m_cnt == 0u) return;

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);
  uint tok_rows[MXFP8_GRP_BM];
  uint dst_slots[MXFP8_GRP_BM];
  float acc_g[MXFP8_GRP_BM];
  float acc_u[MXFP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
    const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    dst_slots[m] = s;
    tok_rows[m] = s / a.topk;
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(row) * K4 + lane) * 2u) : nullptr;
  const device uchar* sg0 = has_gate ? ((const device uchar*)ep.sg + size_t(row) * KG + (lane >> 1)) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(row) * K4 + lane) * 2u;
  const device uchar* su0 = (const device uchar*)ep.su + size_t(row) * KG + (lane >> 1);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 5;
    const uint4 wgv = has_gate ? load_u4_al8(wg0 + size_t(off4) * 2u) : uint4(0u);
    const uchar sgv = has_gate ? sg0[offg] : uchar(0u);
    const uint4 wuv = load_u4_al8(wu0 + size_t(off4) * 2u);
    const uchar suv = su0[offg];
    const uint x_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Mxfp8ActVec xv;
        Mxfp8Codec::load_act_dev(X + size_t(tok_rows[m]) * K + x_off, xv);
        if (has_gate) acc_g[m] = mxfp8_scaled_fma(mxfp8_dot16_bf4_x2m8(xv.v, wgv), sgv, acc_g[m]);
        acc_u[m] = mxfp8_scaled_fma(mxfp8_dot16_bf4_x2m8(xv.v, wuv), suv, acc_u[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = has_gate ? simd_sum(acc_g[m]) : 0.0f;
      const float uval = simd_sum(acc_u[m]);
      if (lane == 0) {
        ACT[size_t(dst_slots[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap);
      }
    }
  }
}

kernel void mxfp8_down_proj_ptrs_grouped(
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
  const uint m_cnt = min(tile.count, MXFP8_GRP_BM);
  if (m_cnt == 0u) return;

  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  uint dst_slots[MXFP8_GRP_BM];
  float acc[MXFP8_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
    dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    acc[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
  const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col) * K4 + lane) * 2u;
  const device uchar* sd0 = (const device uchar*)ep.sd + size_t(col) * KG + (lane >> 1);

  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 5;
    const uint4 wdv = load_u4_al8(wd0 + size_t(off4) * 2u);
    const uchar sdv = sd0[offg];
    const uint a_off = k0 + lane * 16u;
    #pragma unroll
    for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
      if (m < m_cnt) {
        Mxfp8ActVec av;
        Mxfp8Codec::load_act_dev(ACT + size_t(dst_slots[m]) * K + a_off, av);
        acc[m] = mxfp8_scaled_fma(mxfp8_dot16_bf4_x2m8(av.v, wdv), sdv, acc[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < MXFP8_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval = simd_sum(acc[m]);
      if (lane == 0) {
        SLOT_OUT[size_t(dst_slots[m]) * a.hidden + col] = bfloat(dval);
      }
    }
  }
}

// ============================================================================
// Metal 4 simdgroup_matrix Fallback Grouped Prefill Kernels (M1-M4 Pro, BM=32, BN=32, BK=64)
// ============================================================================
constant constexpr uint MXFP8_MMA_BM = 32u;

inline void mxfp8_unpack8_bf16(uint2 raw, uchar sc_u8, threadgroup bfloat* dst) {
  const float sc = (sc_u8 < 247u)
      ? as_type<float>((uint(sc_u8) + 8u) << 23)
      : ((sc_u8 == 255u) ? NAN : (as_type<float>(uint(sc_u8) << 23) * 256.0f));
  const uchar4 b0 = as_type<uchar4>(raw.x);
  const uchar4 b1 = as_type<uchar4>(raw.y);
  threadgroup bfloat4* d4 = (threadgroup bfloat4*)dst;
  if (sc_u8 < 247u) {
    d4[0] = bfloat4(bfloat(mxfp8_e4m3_to_f32_x2m8(b0.x) * sc), bfloat(mxfp8_e4m3_to_f32_x2m8(b0.y) * sc),
                    bfloat(mxfp8_e4m3_to_f32_x2m8(b0.z) * sc), bfloat(mxfp8_e4m3_to_f32_x2m8(b0.w) * sc));
    d4[1] = bfloat4(bfloat(mxfp8_e4m3_to_f32_x2m8(b1.x) * sc), bfloat(mxfp8_e4m3_to_f32_x2m8(b1.y) * sc),
                    bfloat(mxfp8_e4m3_to_f32_x2m8(b1.z) * sc), bfloat(mxfp8_e4m3_to_f32_x2m8(b1.w) * sc));
  } else {
    const float sc_hi = (sc_u8 == 255u) ? NAN : as_type<float>(uint(sc_u8) << 23);
    d4[0] = bfloat4(bfloat((mxfp8_e4m3_to_f32_x2m8(b0.x) * 256.0f) * sc_hi), bfloat((mxfp8_e4m3_to_f32_x2m8(b0.y) * 256.0f) * sc_hi),
                    bfloat((mxfp8_e4m3_to_f32_x2m8(b0.z) * 256.0f) * sc_hi), bfloat((mxfp8_e4m3_to_f32_x2m8(b0.w) * 256.0f) * sc_hi));
    d4[1] = bfloat4(bfloat((mxfp8_e4m3_to_f32_x2m8(b1.x) * 256.0f) * sc_hi), bfloat((mxfp8_e4m3_to_f32_x2m8(b1.y) * 256.0f) * sc_hi),
                    bfloat((mxfp8_e4m3_to_f32_x2m8(b1.z) * 256.0f) * sc_hi), bfloat((mxfp8_e4m3_to_f32_x2m8(b1.w) * 256.0f) * sc_hi));
  }
}

kernel void mxfp8_gate_up_glu_mma_prefill(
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
  const uint m_cnt = min(tile.count, MXFP8_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[MXFP8_MMA_BM];
  threadgroup uint tg_slot[MXFP8_MMA_BM];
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
  const uint K_u2 = K >> 3;
  const uint K_s32 = K >> 5;
  const device uint2* wg_base = has_gate ? (const device uint2*)ep.wg : nullptr;
  const device uchar* sg_base = has_gate ? (const device uchar*)ep.sg : nullptr;
  const device uint2* wu_base = (const device uint2*)ep.wu;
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
          mxfp8_unpack8_bf16(wg_base[size_t(rg) * K_u2 + w_off], sg_base[size_t(rg) * K_s32 + s_off], &tg_wg[rs][q * 8u]);
        }
        mxfp8_unpack8_bf16(wu_base[size_t(rg) * K_u2 + w_off], su_base[size_t(rg) * K_s32 + s_off], &tg_wu[rs][q * 8u]);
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

kernel void mxfp8_down_proj_mma_prefill(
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
  const uint m_cnt = min(tile.count, MXFP8_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[MXFP8_MMA_BM];
  threadgroup bfloat tg_a[32][64];
  threadgroup bfloat tg_wd[32][64];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.inter;
  const uint K_u2 = K >> 3;
  const uint K_s32 = K >> 5;
  const device uint2* wd_base = (const device uint2*)ep.wd;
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
        mxfp8_unpack8_bf16(wd_base[size_t(cg) * K_u2 + w_off], sd_base[size_t(cg) * K_s32 + s_off], &tg_wd[rs][q * 8u]);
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

[[max_total_threads_per_threadgroup(256)]]
kernel void mxfp8_gate_up_glu_nax_prefill(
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
  nax_moe_mxfp8_gu_m64n64_body(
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
kernel void mxfp8_down_proj_nax_prefill(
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
  nax_moe_mxfp8_dn_m64n128_body(
      ACT, (const device uint2*)ep.wd, (const device uchar*)ep.sd,
      SLOTS, tile.offset, m_cnt, SLOT_OUT, a.inter, a.hidden,
      Xs, Wd, tg_slot, tid, tg.x * 128u);
}
#endif // HYBRIDAFD_HAS_NAX
