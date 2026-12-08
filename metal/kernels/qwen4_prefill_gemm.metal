// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (Phase-keyed Metal 4 simdgroup MMA grouped prefill GEMM for Qwen4 BF16 & FP8-B128)
//
// Dispatched strictly when `(req_flags & AFD_FLAG_PREFILL) != 0` with ZERO occupancy gating.
// Decode/verify (`!AFD_FLAG_PREFILL`) ALWAYS stays on the 0-ULP autotuned row-streaming GEMV.
//
// Properties:
// - Tile: BM=16, BN=32, BK=64 (4 SIMDgroups = 128 threads: 2x2 over 16x32 output tile).
// - Strictly row-independent along M (every row follows the exact same 8x8x8 MMA K-reduction tree
//   regardless of chunk size or expert batch count) -> mathematically chunk-invariant (`cold == warm`).
// - FP8-B128 exactness: every finite FP8 E4M3FN code converts losslessly to bfloat16 (x 2^-8);
//   each 128-wide K-block accumulates in FP32 and applies its exact F32 block-128 scale (`sc * 256.0f`)
//   before adding into the outer FP32 accumulator.
#ifndef HYBRIDAFD_QWEN4_PREFILL_GEMM_METAL
#define HYBRIDAFD_QWEN4_PREFILL_GEMM_METAL

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant constexpr uint Q4_MMA_BM = 16u;

inline bfloat q4_fp8_to_bf16_x2m8(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return bfloat(NAN);
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return bfloat(float(as_type<half>(hbits)));
}

// ============================================================================
// 1. BF16 Contiguous Grouped MMA Prefill: Gate + Up + SwiGLU
// grid = (ceil(inter / 32), n_tiles, 1), TG = (128, 1, 1)
// ============================================================================
kernel void qwen4_bf16_gate_up_glu_mma_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device bfloat* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)SG; (void)SU;
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, Q4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[Q4_MMA_BM];
  threadgroup uint tg_slot[Q4_MMA_BM];
  threadgroup bfloat tg_x[16][64];
  threadgroup bfloat tg_wg[32][64];
  threadgroup bfloat tg_wu[32][64];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const uint K = a.hidden;
  const device bfloat* wg_e = (const device bfloat*)WG + size_t(tile.expert) * size_t(a.inter) * K;
  const device bfloat* wu_e = (const device bfloat*)WU + size_t(tile.expert) * size_t(a.inter) * K;

  const uint sg_m = sg >> 1; // 0..1 (each covers 8 rows)
  const uint sg_n = sg & 1u; // 0..1 (each covers 16 cols = 2 x 8)
  simdgroup_float8x8 acc_g[2];
  simdgroup_float8x8 acc_u[2];
  #pragma unroll
  for (uint ni = 0; ni < 2u; ++ni) {
    acc_g[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  // Load geometry for 128 threads:
  // tg_x[16][64] = 16 * 16 bfloat4 = 256 bfloat4 -> 2 passes of 128 threads
  const uint xm_row0 = tid >> 4;        // 0..7
  const uint xm_col4 = (tid & 15u) * 4u; // 0,4,..,60
  // tg_w[32][64] = 32 * 8 uint4 (8 bfloat each) = 256 uint4 -> 2 passes of 128 threads
  const uint wr_row0 = tid >> 3;        // 0..15
  const uint wr_col8 = (tid & 7u) * 8u; // 0,8,..,56

  for (uint k0 = 0; k0 < K; k0 += 64u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = xm_row0 + pass * 8u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
      if (mr < m_cnt && (k0 + xm_col4) < K) {
        *dst4 = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint rg = n0 + rs;
      threadgroup uint4* dg = (threadgroup uint4*)(&tg_wg[rs][wr_col8]);
      threadgroup uint4* du = (threadgroup uint4*)(&tg_wu[rs][wr_col8]);
      if (rg < a.inter && (k0 + wr_col8) < K) {
        *dg = *(const device uint4*)(wg_e + size_t(rg) * K + k0 + wr_col8);
        *du = *(const device uint4*)(wu_e + size_t(rg) * K + k0 + wr_col8);
      } else {
        *dg = uint4(0u);
        *du = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0; ks < 64u; ks += 8u) {
      simdgroup_bfloat8x8 mx;
      simdgroup_load(mx, &tg_x[sg_m * 8u][ks], 64);
      #pragma unroll
      for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_bfloat8x8 mwg, mwu;
        simdgroup_load(mwg, &tg_wg[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_g[ni], mx, mwg, acc_g[ni]);
        simdgroup_load(mwu, &tg_wu[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_u[ni], mx, mwu, acc_u[ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_og = (threadgroup float*)&tg_wg[0][0]; // 16*32 floats = 2 KB
  threadgroup float* tg_ou = (threadgroup float*)&tg_wu[0][0];
  #pragma unroll
  for (uint ni = 0; ni < 2u; ++ni) {
    const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
    simdgroup_store(acc_g[ni], tg_og + off, 32);
    simdgroup_store(acc_u[ni], tg_ou + off, 32);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    const uint out_r = n0 + c;
    if (out_r < a.inter) {
      ACT[size_t(tg_slot[m]) * a.inter + out_r] =
          fp4_apply_act(tg_og[m * 32u + c], tg_ou[m * 32u + c], a.act_mode, a.act_limit, a.act_alpha);
    }
  }
}

// ============================================================================
// 2. BF16 Contiguous Grouped MMA Prefill: Down Projection
// grid = (ceil(hidden / 32), n_tiles, 1), TG = (128, 1, 1)
// ============================================================================
kernel void qwen4_bf16_down_proj_mma_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device bfloat* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)SD;
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, Q4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[Q4_MMA_BM];
  threadgroup bfloat tg_a[16][64];
  threadgroup bfloat tg_wd[32][64];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const uint K = a.inter;
  const device bfloat* wd_e = (const device bfloat*)WD + size_t(tile.expert) * size_t(a.hidden) * K;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  simdgroup_float8x8 acc[2];
  #pragma unroll
  for (uint ni = 0; ni < 2u; ++ni) {
    acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint am_row0 = tid >> 4;
  const uint am_col4 = (tid & 15u) * 4u;
  const uint wr_row0 = tid >> 3;
  const uint wr_col8 = (tid & 7u) * 8u;

  for (uint k0 = 0; k0 < K; k0 += 64u) {
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint mr = am_row0 + pass * 8u;
      threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_a[mr][am_col4]);
      if (mr < m_cnt && (k0 + am_col4) < K) {
        *dst4 = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_col4);
      } else {
        *dst4 = bfloat4(bfloat(0.0f));
      }
    }

    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint cg = n0 + rs;
      threadgroup uint4* dd = (threadgroup uint4*)(&tg_wd[rs][wr_col8]);
      if (cg < a.hidden && (k0 + wr_col8) < K) {
        *dd = *(const device uint4*)(wd_e + size_t(cg) * K + k0 + wr_col8);
      } else {
        *dd = uint4(0u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint ks = 0; ks < 64u; ks += 8u) {
      simdgroup_bfloat8x8 ma;
      simdgroup_load(ma, &tg_a[sg_m * 8u][ks], 64);
      #pragma unroll
      for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_bfloat8x8 mwd;
        simdgroup_load(mwd, &tg_wd[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[ni], ma, mwd, acc[ni]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* tg_od = (threadgroup float*)&tg_wd[0][0];
  #pragma unroll
  for (uint ni = 0; ni < 2u; ++ni) {
    const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
    simdgroup_store(acc[ni], tg_od + off, 32);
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

// ============================================================================
// 3. FP8-B128 Contiguous Grouped MMA Prefill: Gate + Up + SwiGLU
// Exact per-128-K-block F32 scale accumulation (zero early bfloat scaling).
// grid = (ceil(inter / 32), n_tiles, 1), TG = (128, 1, 1)
// ============================================================================
kernel void qwen4_fp8_gate_up_glu_mma_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device bfloat* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, Q4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[Q4_MMA_BM];
  threadgroup uint tg_slot[Q4_MMA_BM];
  threadgroup bfloat tg_x[16][64];
  threadgroup bfloat tg_wg[32][64];
  threadgroup bfloat tg_wu[32][64];
  threadgroup float tg_tot_g[16 * 32];
  threadgroup float tg_tot_u[16 * 32];
  threadgroup float* tg_tmp_g = (threadgroup float*)&tg_wg[0][0];
  threadgroup float* tg_tmp_u = (threadgroup float*)&tg_wu[0][0];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
    tg_tot_g[idx] = 0.0f;
    tg_tot_u[idx] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const uint K = a.hidden;
  const uint KG = K >> 7;
  const uint NG = (a.inter + 127u) >> 7;
  const uint n_blk = n0 >> 7; // All 32 cols share 1 128-row scale block (n0 is a multiple of 32)
  const device uchar* wg_e = (const device uchar*)WG + size_t(tile.expert) * size_t(a.inter) * K;
  const device uchar* wu_e = (const device uchar*)WU + size_t(tile.expert) * size_t(a.inter) * K;
  const device float* sg_blk = SG + (size_t(tile.expert) * NG + n_blk) * KG;
  const device float* su_blk = SU + (size_t(tile.expert) * NG + n_blk) * KG;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;

  const uint xm_row0 = tid >> 4;
  const uint xm_col4 = (tid & 15u) * 4u;
  // FP8 unpack: 32 rows x 64 cols = 2048 bytes -> 128 threads x 2 passes x 8 bytes (uint2)
  const uint wr_row0 = tid >> 3;        // 0..15
  const uint wr_col8 = (tid & 7u) * 8u; // 0,8,..,56

  for (uint kb = 0; kb < K; kb += 128u) {
    simdgroup_float8x8 blk_g[2];
    simdgroup_float8x8 blk_u[2];
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      blk_g[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      blk_u[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    #pragma unroll
    for (uint sub = 0; sub < 2u; ++sub) {
      const uint k0 = kb + sub * 64u;
      #pragma unroll
      for (uint pass = 0; pass < 2u; ++pass) {
        const uint mr = xm_row0 + pass * 8u;
        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
        if (mr < m_cnt && (k0 + xm_col4) < K) {
          *dst4 = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
        } else {
          *dst4 = bfloat4(bfloat(0.0f));
        }
      }

      #pragma unroll
      for (uint pass = 0; pass < 2u; ++pass) {
        const uint rs = wr_row0 + pass * 16u;
        const uint rg = n0 + rs;
        threadgroup bfloat* dg = &tg_wg[rs][wr_col8];
        threadgroup bfloat* du = &tg_wu[rs][wr_col8];
        if (rg < a.inter && (k0 + wr_col8) < K) {
          const uint2 vg = *(const device uint2*)(wg_e + size_t(rg) * K + k0 + wr_col8);
          const uint2 vu = *(const device uint2*)(wu_e + size_t(rg) * K + k0 + wr_col8);
          const uchar4 g0 = as_type<uchar4>(vg.x), g1 = as_type<uchar4>(vg.y);
          const uchar4 u0 = as_type<uchar4>(vu.x), u1 = as_type<uchar4>(vu.y);
          dg[0] = q4_fp8_to_bf16_x2m8(g0.x); dg[1] = q4_fp8_to_bf16_x2m8(g0.y);
          dg[2] = q4_fp8_to_bf16_x2m8(g0.z); dg[3] = q4_fp8_to_bf16_x2m8(g0.w);
          dg[4] = q4_fp8_to_bf16_x2m8(g1.x); dg[5] = q4_fp8_to_bf16_x2m8(g1.y);
          dg[6] = q4_fp8_to_bf16_x2m8(g1.z); dg[7] = q4_fp8_to_bf16_x2m8(g1.w);
          du[0] = q4_fp8_to_bf16_x2m8(u0.x); du[1] = q4_fp8_to_bf16_x2m8(u0.y);
          du[2] = q4_fp8_to_bf16_x2m8(u0.z); du[3] = q4_fp8_to_bf16_x2m8(u0.w);
          du[4] = q4_fp8_to_bf16_x2m8(u1.x); du[5] = q4_fp8_to_bf16_x2m8(u1.y);
          du[6] = q4_fp8_to_bf16_x2m8(u1.z); du[7] = q4_fp8_to_bf16_x2m8(u1.w);
        } else {
          threadgroup bfloat4* dg4 = (threadgroup bfloat4*)dg;
          threadgroup bfloat4* du4 = (threadgroup bfloat4*)du;
          dg4[0] = bfloat4(bfloat(0.0f)); dg4[1] = bfloat4(bfloat(0.0f));
          du4[0] = bfloat4(bfloat(0.0f)); du4[1] = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint ks = 0; ks < 64u; ks += 8u) {
        simdgroup_bfloat8x8 mx;
        simdgroup_load(mx, &tg_x[sg_m * 8u][ks], 64);
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
          simdgroup_bfloat8x8 mwg, mwu;
          simdgroup_load(mwg, &tg_wg[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk_g[ni], mx, mwg, blk_g[ni]);
          simdgroup_load(mwu, &tg_wu[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk_u[ni], mx, mwu, blk_u[ni]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Apply exact FP32 block-128 scale and accumulate into outer FP32 total.
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
      simdgroup_store(blk_g[ni], tg_tmp_g + off, 32);
      simdgroup_store(blk_u[ni], tg_tmp_u + off, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_g = sg_blk[kb >> 7] * 256.0f;
    const float sc_u = su_blk[kb >> 7] * 256.0f;
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
      tg_tot_g[idx] = fma(tg_tmp_g[idx], sc_g, tg_tot_g[idx]);
      tg_tot_u[idx] = fma(tg_tmp_u[idx], sc_u, tg_tot_u[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    const uint out_r = n0 + c;
    if (out_r < a.inter) {
      ACT[size_t(tg_slot[m]) * a.inter + out_r] =
          fp4_apply_act(tg_tot_g[m * 32u + c], tg_tot_u[m * 32u + c], a.act_mode, a.act_limit, a.act_alpha);
    }
  }
}

// ============================================================================
// 4. FP8-B128 Contiguous Grouped MMA Prefill: Down Projection
// Exact per-128-K-block F32 scale accumulation.
// grid = (ceil(hidden / 32), n_tiles, 1), TG = (128, 1, 1)
// ============================================================================
kernel void qwen4_fp8_down_proj_mma_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device bfloat* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, Q4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[Q4_MMA_BM];
  threadgroup bfloat tg_a[16][64];
  threadgroup bfloat tg_wd[32][64];
  threadgroup float tg_tot[16 * 32];
  threadgroup float* tg_tmp = (threadgroup float*)&tg_wd[0][0];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  for (uint idx = tid; idx < 16u * 32u; idx += 128u) tg_tot[idx] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const uint K = a.inter;
  const uint KG = K >> 7;
  const uint NG = (a.hidden + 127u) >> 7;
  const uint n_blk = n0 >> 7;
  const device uchar* wd_e = (const device uchar*)WD + size_t(tile.expert) * size_t(a.hidden) * K;
  const device float* sd_blk = SD + (size_t(tile.expert) * NG + n_blk) * KG;

  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;

  const uint am_row0 = tid >> 4;
  const uint am_col4 = (tid & 15u) * 4u;
  const uint wr_row0 = tid >> 3;
  const uint wr_col8 = (tid & 7u) * 8u;

  for (uint kb = 0; kb < K; kb += 128u) {
    simdgroup_float8x8 blk[2];
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      blk[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    #pragma unroll
    for (uint sub = 0; sub < 2u; ++sub) {
      const uint k0 = kb + sub * 64u;
      #pragma unroll
      for (uint pass = 0; pass < 2u; ++pass) {
        const uint mr = am_row0 + pass * 8u;
        threadgroup bfloat4* dst4 = (threadgroup bfloat4*)(&tg_a[mr][am_col4]);
        if (mr < m_cnt && (k0 + am_col4) < K) {
          *dst4 = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_col4);
        } else {
          *dst4 = bfloat4(bfloat(0.0f));
        }
      }

      #pragma unroll
      for (uint pass = 0; pass < 2u; ++pass) {
        const uint rs = wr_row0 + pass * 16u;
        const uint cg = n0 + rs;
        threadgroup bfloat* dd = &tg_wd[rs][wr_col8];
        if (cg < a.hidden && (k0 + wr_col8) < K) {
          const uint2 vd = *(const device uint2*)(wd_e + size_t(cg) * K + k0 + wr_col8);
          const uchar4 d0 = as_type<uchar4>(vd.x), d1 = as_type<uchar4>(vd.y);
          dd[0] = q4_fp8_to_bf16_x2m8(d0.x); dd[1] = q4_fp8_to_bf16_x2m8(d0.y);
          dd[2] = q4_fp8_to_bf16_x2m8(d0.z); dd[3] = q4_fp8_to_bf16_x2m8(d0.w);
          dd[4] = q4_fp8_to_bf16_x2m8(d1.x); dd[5] = q4_fp8_to_bf16_x2m8(d1.y);
          dd[6] = q4_fp8_to_bf16_x2m8(d1.z); dd[7] = q4_fp8_to_bf16_x2m8(d1.w);
        } else {
          threadgroup bfloat4* dd4 = (threadgroup bfloat4*)dd;
          dd4[0] = bfloat4(bfloat(0.0f)); dd4[1] = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint ks = 0; ks < 64u; ks += 8u) {
        simdgroup_bfloat8x8 ma;
        simdgroup_load(ma, &tg_a[sg_m * 8u][ks], 64);
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
          simdgroup_bfloat8x8 mwd;
          simdgroup_load(mwd, &tg_wd[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk[ni], ma, mwd, blk[ni]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
      const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
      simdgroup_store(blk[ni], tg_tmp + off, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc_d = sd_blk[kb >> 7] * 256.0f;
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
      tg_tot[idx] = fma(tg_tmp[idx], sc_d, tg_tot[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
    const uint m = idx >> 5;
    const uint c = idx & 31u;
    const uint out_c = n0 + c;
    if (out_c < a.hidden) {
      SLOT_OUT[size_t(tg_slot[m]) * a.hidden + out_c] = bfloat(tg_tot[m * 32u + c]);
    }
  }
}

#if defined(HYBRIDAFD_HAS_NAX) && HYBRIDAFD_HAS_NAX
// ============================================================================
// 5. Metal 4 NAX Contiguous Grouped Prefill (Apple M5+ / applegpu_g17+):
//    BM=64, BN=64 (gate+up+act) and BM=64, BN=128 (down), BK=64, TG=256 (8-simdgroup NAX).
//    Strictly row-independent along M -> 0-ULP chunk/pass-size invariant!
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_bf16_gate_up_glu_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device ushort* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)SG; (void)SU;
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[2][64][64];
  threadgroup uint tg_slot[64];
  threadgroup uint tg_tok[64];

  const uint K = a.hidden;
  device bfloat* wg_e = (device bfloat*)WG + size_t(tile.expert) * size_t(a.inter) * K;
  device bfloat* wu_e = (device bfloat*)WU + size_t(tile.expert) * size_t(a.inter) * K;
  nax_moe_bf16_gu_m64n64_body(
      X, wg_e, wu_e, SLOTS, tile.offset, m_cnt, ACT, K, a.inter, a.topk,
      a.act_mode, a.act_limit, a.act_alpha, Xs, tg_slot, tg_tok, tid, sg, lane, tg.x * 64u);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_bf16_down_proj_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)SD;
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat smem[2 * 64 * 64];
  threadgroup uint tg_slot[64];

  const uint K = a.inter;
  device bfloat* wd_e = (device bfloat*)WD + size_t(tile.expert) * size_t(a.hidden) * K;
  nax_moe_bf16_dn_m64n128_body(
      ACT, wd_e, SLOTS, tile.offset, m_cnt, SLOT_OUT, K, a.hidden,
      smem, tg_slot, tid, sg, lane, tg.x * 128u);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_fp8_gate_up_glu_nax_prefill(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
    const device GroupedTile* TILES [[buffer(5)]],
    const device uint* SLOTS [[buffer(6)]],
    device ushort* ACT [[buffer(7)]],
    constant GroupedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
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

  const uint n0 = tg.x * 64u;
  const uint K = a.hidden;
  const uint KG = K >> 7;
  const uint NG = (a.inter + 127u) >> 7;
  const uint n_blk = n0 >> 7;
  const device uchar* wg_e = (const device uchar*)WG + size_t(tile.expert) * size_t(a.inter) * K;
  const device uchar* wu_e = (const device uchar*)WU + size_t(tile.expert) * size_t(a.inter) * K;
  const device float* sg_blk = SG + (size_t(tile.expert) * NG + n_blk) * KG;
  const device float* su_blk = SU + (size_t(tile.expert) * NG + n_blk) * KG;

  nax_moe_fp8_gu_m64n64_body(
      X, wg_e, sg_blk, wu_e, su_blk, SLOTS, tile.offset, m_cnt, ACT, K, a.inter, a.topk,
      a.act_mode, a.act_limit, a.act_alpha, Xs, Wg, Wu, tg_slot, tg_tok, tid, sg, lane, n0);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qwen4_fp8_down_proj_nax_prefill(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* SLOT_OUT [[buffer(5)]],
    constant GroupedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NAX_MOE_BM);
  if (m_cnt == 0u) return;

  threadgroup bfloat Xs[64][64];
  threadgroup bfloat Wd[128][64];
  threadgroup uint tg_slot[64];

  const uint n0 = tg.x * 128u;
  const uint K = a.inter;
  const uint KG = K >> 7;
  const uint NG = (a.hidden + 127u) >> 7;
  const uint n_blk = n0 >> 7;
  const device uchar* wd_e = (const device uchar*)WD + size_t(tile.expert) * size_t(a.hidden) * K;
  const device float* sd_blk = SD + (size_t(tile.expert) * NG + n_blk) * KG;

  nax_moe_fp8_dn_m64n128_body(
      ACT, wd_e, sd_blk, SLOTS, tile.offset, m_cnt, SLOT_OUT, K, a.hidden,
      Xs, Wd, tg_slot, tid, sg, lane, n0);
}
#endif // HYBRIDAFD_HAS_NAX

#endif // HYBRIDAFD_QWEN4_PREFILL_GEMM_METAL
