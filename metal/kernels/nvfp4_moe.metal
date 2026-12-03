// SPDX-License-Identifier: Apache-2.0
// Production Autotuning + warp-compacted NVFP4 (E2M1 + FP8 E4M3 g16 + per-tensor FP32 scale)
// Metal 4 MoE kernels.
//
// Compile-time [[function_constant(0..5)]] specialization (ZERO runtime branches in hot loops):
//   - CFG_SG_PER_TG (0) : SIMDgroups per threadgroup (1, 2, 4, 8)
//   - CFG_RPS       (1) : output rows/cols per SIMDgroup (1, 2, 4, 8)
//   - CFG_K_UNROLL  (2) : K-loop unroll factor (1, 2)
//   - CFG_STAGE_X   (3) : optional threadgroup X staging for gate_up_glu (0, 1)
//   - CFG_HAS_GATE  (4) : optional compile-time gate_proj presence (0 = up-only, 1 = gate+up)
//   - CFG_ACT_MODE  (5) : optional compile-time activation mode (0..3)
//
// Preserves 100.000% bit-exact BF16 parity (max_ulp == 0) with baselines/nvfp4_baseline.metal.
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

constant constexpr uint MAX_RPS = 8u;

// Exact OCP FP8 E4M3FN decode multiplied by 2^14 to undo mxfp4_dot8_bf4's 2^-14 factor.
inline float nvfp4_e4m3_scale_x16384(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits)) * 4194304.0f;
}

// Exact NVFP4 32-weight block-16 E4M3 FMA reusing the shared E2M1 nibble unpack.
inline float nvfp4_dot32_fma(const thread bfloat4 x[8], uint4 w4, uchar2 sc, float acc) {
  const float p0 = mxfp4_dot8_bf4(x[0], x[1], w4.x) + mxfp4_dot8_bf4(x[2], x[3], w4.y);
  const float p1 = mxfp4_dot8_bf4(x[4], x[5], w4.z) + mxfp4_dot8_bf4(x[6], x[7], w4.w);
  acc = fma(p0, nvfp4_e4m3_scale_x16384(sc.x), acc);
  return fma(p1, nvfp4_e4m3_scale_x16384(sc.y), acc);
}

inline void nvfp4_gu_k_step(
    uint k0,
    uint tid,
    uint lane,
    uint K4,
    bool row_valid,
    const device bfloat* x_base,
    const device bfloat* xr,
    threadgroup bfloat4* tg_x,
    const device uint4* wg0,
    const device uchar2* sg0_nv,
    const device uint4* wu0,
    const device uchar2* su0_nv,
    thread float acc_g[MAX_RPS],
    thread float acc_u[MAX_RPS]) {
  bfloat4 xv[8];
  if (CFG_STAGE_X != 0u) {
    const uint nthreads = CFG_SG_PER_TG * 32u;
    const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
    for (uint idx = tid; idx < 256u; idx += nthreads) {
      tg_x[idx] = src4[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    load_bf16_32_tg(tg_x + lane * 8u, xv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    load_bf16_32_bf4(xr + k0, xv);
  }
  if (!row_valid) return;
  const uint off4 = k0 >> 5;
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      const size_t j4 = size_t(j) * K4 + off4;
      acc_g[j] = nvfp4_dot32_fma(xv, wg0[j4], sg0_nv[j4], acc_g[j]);
      acc_u[j] = nvfp4_dot32_fma(xv, wu0[j4], su0_nv[j4], acc_u[j]);
    }
  }
}

// Autotuned specialized fused gate + up + SwiGLU (NVFP4 E2M1 + FP8 E4M3 g16 + per-tensor scale):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1)
// TG   = (CFG_SG_PER_TG * 32, 1, 1)
kernel void nvfp4_gate_up_glu(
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
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint expert = raw - a.e_start;
  const uint row0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < a.inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const device bfloat* x_base = X + size_t(slot / a.topk) * K;
  const device bfloat* xr = x_base + lane * 32u;
  const size_t base_r = size_t(expert) * a.inter + row0;
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device uchar2* sg0_nv = (const device uchar2*)SG + base_r * K4 + lane;
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device uchar2* su0_nv = (const device uchar2*)SU + base_r * K4 + lane;

  float acc_g[MAX_RPS];
  float acc_u[MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      acc_g[j] = 0.0f;
      acc_u[j] = 0.0f;
    }
  }

  uint k0 = 0;
  if (CFG_K_UNROLL >= 2u) {
    for (; k0 + 2048u <= K; k0 += 2048u) {
      nvfp4_gu_k_step(k0, tid, lane, K4, row_valid, x_base, xr, tg_x,
                      wg0, sg0_nv, wu0, su0_nv, acc_g, acc_u);
      nvfp4_gu_k_step(k0 + 1024u, tid, lane, K4, row_valid, x_base, xr, tg_x,
                      wg0, sg0_nv, wu0, su0_nv, acc_g, acc_u);
    }
  }
  for (; k0 + 1024u <= K; k0 += 1024u) {
    nvfp4_gu_k_step(k0, tid, lane, K4, row_valid, x_base, xr, tg_x,
                    wg0, sg0_nv, wu0, su0_nv, acc_g, acc_u);
  }
  if (row_valid && k0 < K && (k0 + lane * 32u) < K) {
    bfloat4 xv[8];
    load_bf16_32_bf4(xr + k0, xv);
    const uint off4 = k0 >> 5;
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        acc_g[j] = nvfp4_dot32_fma(xv, wg0[j4], sg0_nv[j4], acc_g[j]);
        acc_u[j] = nvfp4_dot32_fma(xv, wu0[j4], su0_nv[j4], acc_u[j]);
      }
    }
  }
  if (!row_valid) return;
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      const float gval = simd_sum(acc_g[j]) * a.scale_g;
      const float uval = simd_sum(acc_u[j]) * a.scale_u;
      if (lane == 0 && (row0 + j) < a.inter) {
        const float gate = float(bfloat(gval));
        const float up = float(bfloat(uval));
        const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
        out[j] = bfloat(silu * up);
      }
    }
  }
}

inline void nvfp4_dc_k_step_mlp(
    uint k0,
    uint K4,
    const device bfloat* ar,
    const device uint4* wd0,
    const device uchar2* sd0_nv,
    thread float edot[MAX_RPS]) {
  bfloat4 av[8];
  load_bf16_32_bf4(ar + k0, av);
  const uint off4 = k0 >> 5;
  if (CFG_RPS >= 4u) {
    uint4 wv[MAX_RPS];
    uchar2 sv_nv[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        wv[j] = wd0[j4];
        sv_nv[j] = sd0_nv[j4];
      }
    }
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        edot[j] = nvfp4_dot32_fma(av, wv[j], sv_nv[j], edot[j]);
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const size_t j4 = size_t(j) * K4 + off4;
        edot[j] = nvfp4_dot32_fma(av, wd0[j4], sd0_nv[j4], edot[j]);
      }
    }
  }
}

// Autotuned + warp-compacted down_proj + weighted topk combine (NVFP4 E2M1 + E4M3 g16 + tensor scale):
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
// Dynamic TG scratch [[threadgroup(0)]]: a.topk * (CFG_RPS + 1) * sizeof(float) when CFG_SG_PER_TG > 1.
kernel void nvfp4_down_combine(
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
  const uint col0 = tg.x * CFG_RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 5;

  if (CFG_SG_PER_TG == 1u) {
    float comb[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) comb[j] = 0.0f;
    }
    for (uint tk = 0; tk < a.topk; ++tk) {
      const uint slot = row_base + tk;
      const uint raw = IDS[slot];
      if (raw < a.e_start || raw >= a.e_start + a.e_count) continue;
      const uint expert = raw - a.e_start;
      const device bfloat* ar = ACT + size_t(slot) * K + lane * 32u;
      const size_t base_r = size_t(expert) * a.hidden + col0;
      const device uint4* wd0 = WD + base_r * K4 + lane;
      const device uchar2* sd0_nv = (const device uchar2*)SD + base_r * K4 + lane;
      float edot[MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2048u <= K; k0 += 2048u) {
          nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
          nvfp4_dc_k_step_mlp(k0 + 1024u, K4, ar, wd0, sd0_nv, edot);
        }
      }
      for (; k0 + 1024u <= K; k0 += 1024u) {
        nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
      }
      if (k0 < K && (k0 + lane * 32u) < K) {
        nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS) {
          const float dval = simd_sum(edot[j]) * a.scale_d;
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dval)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      if (CFG_RPS == 8u && (col0 + 8u) <= a.hidden) {
        *(device bfloat4*)(y_out + 0u) = bfloat4(bfloat(comb[0]), bfloat(comb[1]), bfloat(comb[2]), bfloat(comb[3]));
        *(device bfloat4*)(y_out + 4u) = bfloat4(bfloat(comb[4]), bfloat(comb[5]), bfloat(comb[6]), bfloat(comb[7]));
      } else if (CFG_RPS == 4u && (col0 + 4u) <= a.hidden) {
        *(device bfloat4*)(y_out) = bfloat4(bfloat(comb[0]), bfloat(comb[1]), bfloat(comb[2]), bfloat(comb[3]));
      } else if (CFG_RPS == 2u && (col0 + 2u) <= a.hidden) {
        *(device bfloat2*)(y_out) = bfloat2(bfloat(comb[0]), bfloat(comb[1]));
      } else {
        #pragma unroll
        for (uint j = 0; j < MAX_RPS; ++j) {
          if (j < CFG_RPS && (col0 + j) < a.hidden) y_out[j] = bfloat(comb[j]);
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
        for (uint j = 0; j < MAX_RPS; ++j) {
          if (j < CFG_RPS) partial[tk * stride + j] = 0.0f;
        }
      }
      continue;
    }
    const uint expert = raw - a.e_start;
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 32u;
    const size_t base_r = size_t(expert) * a.hidden + col0;
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device uchar2* sd0_nv = (const device uchar2*)SD + base_r * K4 + lane;
    float edot[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2048u <= K; k0 += 2048u) {
        nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
        nvfp4_dc_k_step_mlp(k0 + 1024u, K4, ar, wd0, sd0_nv, edot);
      }
    }
    for (; k0 + 1024u <= K; k0 += 1024u) {
      nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
    }
    if (k0 < K && (k0 + lane * 32u) < K) {
      nvfp4_dc_k_step_mlp(k0, K4, ar, wd0, sd0_nv, edot);
    }
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) {
        const float dval = simd_sum(edot[j]) * a.scale_d;
        if (lane == 0) partial[tk * stride + j] = float(bfloat(dval));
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
    y_out[lane] = bfloat(acc);
  }
}

// ============================================================================
// Grouped-by-Expert Prefill Kernels (BM <= 8 tokens per weight read, ZERO stack spills)
// Uses threadgroup X/ACT staging + compile-time unrolled scalar accumulators.
// Preserves exact K-order reduction -> max_ulp == 0 bit-exact with decode.
// ============================================================================
constant constexpr uint NVFP4_GRP_BM = 8u;

// grid = (ceil(inter / 4), n_tiles, 1), TG = (128, 1, 1) [4 SIMDgroups, 1 row/SG]
kernel void nvfp4_gate_up_glu_grouped(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
    const device float* TS_G [[buffer(5)]],
    const device float* TS_U [[buffer(6)]],
    const device GroupedTile* TILES [[buffer(7)]],
    const device uint* SLOTS [[buffer(8)]],
    device bfloat* ACT [[buffer(9)]],
    constant GroupedArgs& a [[buffer(10)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint row = tg.x * 4u + sg;
  if (row >= a.inter) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NVFP4_GRP_BM);
  if (m_cnt == 0u) return;

  const float scale_g = TS_G[tile.expert];
  const float scale_u = TS_U[tile.expert];

  uint tok_rows[NVFP4_GRP_BM];
  uint dst_slots[NVFP4_GRP_BM];
  float acc_g[NVFP4_GRP_BM];
  float acc_u[NVFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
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
  const device uchar2* sg0_nv = (const device uchar2*)SG + base_r * K4 + lane;
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device uchar2* su0_nv = (const device uchar2*)SU + base_r * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    if (k0 + lane * 32u >= K) break;
    const uint off4 = k0 >> 5;
    const uint4 wgv = wg0[off4];
    const uchar2 sgv = sg0_nv[off4];
    const uint4 wuv = wu0[off4];
    const uchar2 suv = su0_nv[off4];
    const uint x_off = k0 + lane * 32u;
    #pragma unroll
    for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
      if (m < m_cnt) {
        bfloat4 xv[8];
        load_bf16_32_bf4(X + size_t(tok_rows[m]) * K + x_off, xv);
        acc_g[m] = nvfp4_dot32_fma(xv, wgv, sgv, acc_g[m]);
        acc_u[m] = nvfp4_dot32_fma(xv, wuv, suv, acc_u[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = simd_sum(acc_g[m]) * scale_g;
      const float uval = simd_sum(acc_u[m]) * scale_u;
      if (lane == 0) {
        ACT[size_t(dst_slots[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha);
      }
    }
  }
}

// grid = (ceil(hidden / 4), n_tiles, 1), TG = (128, 1, 1) [4 SIMDgroups, 1 col/SG]
kernel void nvfp4_down_proj_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device uchar* SD [[buffer(2)]],
    const device float* TS_D [[buffer(3)]],
    const device GroupedTile* TILES [[buffer(4)]],
    const device uint* SLOTS [[buffer(5)]],
    device bfloat* SLOT_OUT [[buffer(6)]],
    constant GroupedArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  if (tg.y >= a.n_tiles) return;
  const uint col = tg.x * 4u + sg;
  if (col >= a.hidden) return;
  const GroupedTile tile = TILES[tg.y];
  const uint m_cnt = min(tile.count, NVFP4_GRP_BM);
  if (m_cnt == 0u) return;

  const float scale_d = TS_D[tile.expert];

  uint dst_slots[NVFP4_GRP_BM];
  float acc[NVFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
    acc[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 5;
  const size_t base_r = size_t(tile.expert) * a.hidden + col;
  const device uint4* wd0 = WD + base_r * K4 + lane;
  const device uchar2* sd0_nv = (const device uchar2*)SD + base_r * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    if (k0 + lane * 32u >= K) break;
    const uint off4 = k0 >> 5;
    const uint4 wdv = wd0[off4];
    const uchar2 sdv = sd0_nv[off4];
    const uint a_off = k0 + lane * 32u;
    #pragma unroll
    for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
      if (m < m_cnt) {
        bfloat4 av[8];
        load_bf16_32_bf4(ACT + size_t(dst_slots[m]) * K + a_off, av);
        acc[m] = nvfp4_dot32_fma(av, wdv, sdv, acc[m]);
      }
    }
  }

  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval = simd_sum(acc[m]) * scale_d;
      if (lane == 0) {
        SLOT_OUT[size_t(dst_slots[m]) * a.hidden + col] = bfloat(dval);
      }
    }
  }
}

// ============================================================================
// Pointer-Table Zero-Copy NVFP4 Kernels (per-expert weight_scale_2 + act_mode)
// Specialized via [[function_constant(0..5)]] for zero runtime branch/register overhead.
// ============================================================================

inline void nvfp4_ptrs_gu_k_step(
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
    const device uchar2* sg0,
    const device uint2* wu0,
    const device uchar2* su0,
    thread float acc_g[MAX_RPS],
    thread float acc_u[MAX_RPS]) {
  bfloat4 xv[8];
  if (CFG_STAGE_X != 0u) {
    const uint nthreads = CFG_SG_PER_TG * 32u;
    const uint rem_k4 = min(256u, (K - k0) >> 2);
    const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
    for (uint idx = tid; idx < rem_k4; idx += nthreads) {
      tg_x[idx] = src4[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_valid && (k0 + lane * 32u) < K) {
      load_bf16_32_tg(tg_x + lane * 8u, xv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!row_valid || (k0 + lane * 32u) >= K) return;
  } else {
    if (!row_valid || (k0 + lane * 32u) >= K) return;
    load_bf16_32_bf4(xr + k0, xv);
  }
  const uint off4 = k0 >> 5;
  if (CFG_RPS >= 4u) {
    uint4 wuv[MAX_RPS];
    uchar2 suv[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        wuv[j] = load_u4_al8(wu0 + j4 * 2u);
        suv[j] = su0[j4];
      }
    }
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        acc_u[j] = nvfp4_dot32_fma(xv, wuv[j], suv[j], acc_u[j]);
      }
    }
    if (has_gate) {
      uint4 wgv[MAX_RPS];
      uchar2 sgv[MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < inter) {
          const size_t j4 = size_t(j) * K4 + off4;
          wgv[j] = load_u4_al8(wg0 + j4 * 2u);
          sgv[j] = sg0[j4];
        }
      }
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < inter) {
          acc_g[j] = nvfp4_dot32_fma(xv, wgv[j], sgv[j], acc_g[j]);
        }
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (row0 + j) < inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        if (has_gate) acc_g[j] = nvfp4_dot32_fma(xv, load_u4_al8(wg0 + j4 * 2u), sg0[j4], acc_g[j]);
        acc_u[j] = nvfp4_dot32_fma(xv, load_u4_al8(wu0 + j4 * 2u), su0[j4], acc_u[j]);
      }
    }
  }
}

// Autotuned specialized decode fused gate+up+act (pointer-table zero-copy):
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1)
// TG   = (CFG_SG_PER_TG * 32, 1, 1)
kernel void nvfp4_gate_up_glu_ptrs_dec(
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
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint row0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < a.inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;

  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const bool has_gate = HAS_CFG_HAS_GATE ? (CFG_HAS_GATE != 0u) : ((ep.wg != 0ull) && (a.act_mode != 3u));
  const uint act_mode = HAS_CFG_ACT_MODE ? CFG_ACT_MODE : a.act_mode;

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const device bfloat* x_base = X + size_t(slot / a.topk) * K;
  const device bfloat* xr = x_base + lane * 32u;
  const uint r_safe = min(row0, a.inter - 1u);
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(r_safe) * K4 + lane) * 2u) : nullptr;
  const device uchar2* sg0 = has_gate ? ((const device uchar2*)ep.sg + size_t(r_safe) * K4 + lane) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(r_safe) * K4 + lane) * 2u;
  const device uchar2* su0 = (const device uchar2*)ep.su + size_t(r_safe) * K4 + lane;

  float acc_g[MAX_RPS];
  float acc_u[MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS) {
      if (has_gate) acc_g[j] = 0.0f;
      acc_u[j] = 0.0f;
    }
  }

  uint k0 = 0;
  if (CFG_K_UNROLL >= 2u) {
    for (; k0 + 2048u <= K; k0 += 2048u) {
      nvfp4_ptrs_gu_k_step(k0, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                           x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
      nvfp4_ptrs_gu_k_step(k0 + 1024u, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                           x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
    }
  }
  for (; k0 < K; k0 += 1024u) {
    nvfp4_ptrs_gu_k_step(k0, tid, lane, K, K4, row0, a.inter, has_gate, row_valid,
                         x_base, xr, tg_x, wg0, sg0, wu0, su0, acc_g, acc_u);
  }

  if (!row_valid) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;
  bfloat res[MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS && (row0 + j) < a.inter) {
      const float gv = has_gate ? (simd_sum(acc_g[j]) * ep.s2_g) : 0.0f;
      const float uv = simd_sum(acc_u[j]) * ep.s2_u;
      res[j] = fp4_apply_act(gv, uv, act_mode, a.act_limit, a.act_alpha);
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
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) out[j] = res[j];
      }
    }
  }
}

// H3 Dedicated Narrow-K LatentMoE Up+ReLU^2 Decode Kernel (no gate_proj, K <= 2048, e.g. H_lat=1024):
// Eliminates gate registers, runtime branches, and K-loop overhead for K=1024 while maximizing
// xv[8] register reuse across CFG_RPS (4/8) consecutive output rows with full 512B coalesced loads.
// Preserves 100.000% bit-exact BF16 parity (max_ulp == 0) with baseline.
// grid = (ceil(inter / (CFG_SG_PER_TG * CFG_RPS)), n_rows * topk, 1)
// TG   = (CFG_SG_PER_TG * 32, 1, 1)
kernel void nvfp4_up_relu2_narrow_dec(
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
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint row0 = (tg.x * CFG_SG_PER_TG + sg) * CFG_RPS;
  const bool row_valid = (row0 < a.inter);
  if (CFG_STAGE_X == 0u && !row_valid) return;

  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const device bfloat* x_base = X + size_t(slot / a.topk) * K;
  const uint r_safe = min(row0, a.inter - 1u);
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(r_safe) * K4 + lane) * 2u;
  const device uchar2* su0 = (const device uchar2*)ep.su + size_t(r_safe) * K4 + lane;

  float acc_u[MAX_RPS];
  if (K == 1024u) {
    // Fast single-K-step path (zero loop overhead, 100% coalesced 512B loads per row):
    bfloat4 xv[8];
    if (CFG_STAGE_X != 0u) {
      const uint nthreads = CFG_SG_PER_TG * 32u;
      const device bfloat4* src4 = (const device bfloat4*)x_base;
      for (uint idx = tid; idx < 256u; idx += nthreads) {
        tg_x[idx] = src4[idx];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (row_valid) load_bf16_32_tg(tg_x + lane * 8u, xv);
    } else {
      load_bf16_32_bf4(x_base + lane * 32u, xv);
    }
    if (!row_valid) return;

    // Issue loads in 4-row MLP batches to saturate Apple Silicon DRAM bandwidth
    uint4 wv0[4];
    uchar2 sv0[4];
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
        acc_u[j] = nvfp4_dot32_fma(xv, wv0[j], sv0[j], 0.0f);
      }
    }
    if (CFG_RPS > 4u) {
      uint4 wv1[4];
      uchar2 sv1[4];
      #pragma unroll
      for (uint j = 4u; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) {
          const size_t j4 = size_t(j) * K4;
          wv1[j - 4u] = load_u4_al8(wu0 + j4 * 2u);
          sv1[j - 4u] = su0[j4];
        }
      }
      #pragma unroll
      for (uint j = 4u; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) {
          acc_u[j] = nvfp4_dot32_fma(xv, wv1[j - 4u], sv1[j - 4u], 0.0f);
        }
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) acc_u[j] = 0.0f;
    }
    const device bfloat* xr = x_base + lane * 32u;
    for (uint k0 = 0; k0 < K; k0 += 1024u) {
      bfloat4 xv[8];
      if (CFG_STAGE_X != 0u) {
        const uint nthreads = CFG_SG_PER_TG * 32u;
        const uint rem_k4 = min(256u, (K - k0) >> 2);
        const device bfloat4* src4 = (const device bfloat4*)(x_base + k0);
        for (uint idx = tid; idx < rem_k4; idx += nthreads) {
          tg_x[idx] = src4[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row_valid && (k0 + lane * 32u) < K) load_bf16_32_tg(tg_x + lane * 8u, xv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        if (row_valid && (k0 + lane * 32u) < K) load_bf16_32_bf4(xr + k0, xv);
      }
      if (row_valid && (k0 + lane * 32u) < K) {
        const uint off4 = k0 >> 5;
        #pragma unroll
        for (uint j = 0; j < MAX_RPS; ++j) {
          if (j < CFG_RPS && (row0 + j) < a.inter) {
            const size_t j4 = size_t(j) * K4 + off4;
            acc_u[j] = nvfp4_dot32_fma(xv, load_u4_al8(wu0 + j4 * 2u), su0[j4], acc_u[j]);
          }
        }
      }
    }
    if (!row_valid) return;
  }

  device bfloat* out = ACT + size_t(slot) * a.inter + row0;
  bfloat res[MAX_RPS];
  #pragma unroll
  for (uint j = 0; j < MAX_RPS; ++j) {
    if (j < CFG_RPS && (row0 + j) < a.inter) {
      const float r = max(float(bfloat(simd_sum(acc_u[j]) * ep.s2_u)), 0.0f);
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
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (row0 + j) < a.inter) out[j] = res[j];
      }
    }
  }
}

inline void nvfp4_ptrs_dc_k_step(
    uint k0,
    uint K4,
    uint col0,
    uint hidden,
    const device bfloat* ar,
    const device uint2* wd0,
    const device uchar2* sd0,
    thread float edot[MAX_RPS]) {
  bfloat4 av[8];
  load_bf16_32_bf4(ar + k0, av);
  const uint off4 = k0 >> 5;
  if (CFG_RPS >= 2u) {
    uint4 wv[MAX_RPS];
    uchar2 sv[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) {
        const size_t j4 = size_t(j) * K4 + off4;
        wv[j] = load_u4_al8(wd0 + j4 * 2u);
        sv[j] = sd0[j4];
      }
    }
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < hidden) {
        edot[j] = nvfp4_dot32_fma(av, wv[j], sv[j], edot[j]);
      }
    }
  } else {
    edot[0] = nvfp4_dot32_fma(av, load_u4_al8(wd0 + off4 * 2u), sd0[off4], edot[0]);
  }
}

// Autotuned specialized decode fused down_proj + weighted topk combine (pointer-table zero-copy):
// ZERO active_tk[32] register bloat, dynamic TG partial [[threadgroup(0)]] = a.topk * (CFG_RPS + 1) * 4B.
// grid = (ceil(hidden / CFG_RPS), n_rows, 1), TG = (CFG_SG_PER_TG * 32, 1, 1)
kernel void nvfp4_down_combine_ptrs_dec(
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
  const uint col0 = tg.x * CFG_RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 5;

  if (CFG_SG_PER_TG == 1u) {
    float comb[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) comb[j] = 0.0f;
    }
    for (uint tk = 0; tk < a.topk; ++tk) {
      const uint slot = row_base + tk;
      const uint raw = IDS[slot];
      if (raw < a.e_start || raw >= a.e_start + a.e_count) continue;
      const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
      const device bfloat* ar = ACT + size_t(slot) * K + lane * 32u;
      const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
      const device uchar2* sd0 = (const device uchar2*)ep.sd + size_t(col0) * K4 + lane;
      float edot[MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2048u <= K; k0 += 2048u) {
          nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
          nvfp4_ptrs_dc_k_step(k0 + 1024u, K4, col0, a.hidden, ar, wd0, sd0, edot);
        }
      }
      for (; k0 + 1024u <= K; k0 += 1024u) {
        nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
      }
      if (k0 < K && (k0 + lane * 32u) < K) {
        nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < MAX_RPS; ++j) {
        if (j < CFG_RPS && (col0 + j) < a.hidden) {
          const float dv = simd_sum(edot[j]) * ep.s2_d;
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dv)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      if (CFG_RPS == 8u && (col0 + 8u) <= a.hidden) {
        *(device bfloat4*)(y_out + 0u) = bfloat4(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d), bfloat(comb[2] * a.scale_d), bfloat(comb[3] * a.scale_d));
        *(device bfloat4*)(y_out + 4u) = bfloat4(bfloat(comb[4] * a.scale_d), bfloat(comb[5] * a.scale_d), bfloat(comb[6] * a.scale_d), bfloat(comb[7] * a.scale_d));
      } else if (CFG_RPS == 4u && (col0 + 4u) <= a.hidden) {
        *(device bfloat4*)(y_out) = bfloat4(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d), bfloat(comb[2] * a.scale_d), bfloat(comb[3] * a.scale_d));
      } else if (CFG_RPS == 2u && (col0 + 2u) <= a.hidden) {
        *(device bfloat2*)(y_out) = bfloat2(bfloat(comb[0] * a.scale_d), bfloat(comb[1] * a.scale_d));
      } else {
        #pragma unroll
        for (uint j = 0; j < MAX_RPS; ++j) {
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
        for (uint j = 0; j < MAX_RPS; ++j) {
          if (j < CFG_RPS) partial[tk * stride + j] = 0.0f;
        }
      }
      continue;
    }
    const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 32u;
    const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
    const device uchar2* sd0 = (const device uchar2*)ep.sd + size_t(col0) * K4 + lane;
    float edot[MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2048u <= K; k0 += 2048u) {
        nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
        nvfp4_ptrs_dc_k_step(k0 + 1024u, K4, col0, a.hidden, ar, wd0, sd0, edot);
      }
    }
    for (; k0 + 1024u <= K; k0 += 1024u) {
      nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
    }
    if (k0 < K && (k0 + lane * 32u) < K) {
      nvfp4_ptrs_dc_k_step(k0, K4, col0, a.hidden, ar, wd0, sd0, edot);
    }
    #pragma unroll
    for (uint j = 0; j < MAX_RPS; ++j) {
      if (j < CFG_RPS && (col0 + j) < a.hidden) {
        const float dv = simd_sum(edot[j]) * ep.s2_d;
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

// Grouped-by-expert pointer-table gate+up+act (BM <= 8, threadgroup X staging, ZERO register spills):
// grid = (ceil(inter / 4), n_tiles, 1), TG = (128, 1, 1)
kernel void nvfp4_gate_up_glu_ptrs_grouped(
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
  const uint m_cnt = min(tile.count, NVFP4_GRP_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[NVFP4_GRP_BM];
  threadgroup uint tg_slot[NVFP4_GRP_BM];
  threadgroup bfloat4 tg_x[NVFP4_GRP_BM][256];

  if (tid < m_cnt) {
    const uint s = SLOTS[tile.offset + tid];
    tg_slot[tid] = s;
    tg_tok[tid] = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row = tg.x * 4u + sg;
  const bool row_valid = (row < a.inter);
  const Fp4ExpertPtrs ep = EXPS[tile.expert];

  float acc_g[NVFP4_GRP_BM];
  float acc_u[NVFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    acc_g[m] = 0.0f;
    acc_u[m] = 0.0f;
  }

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(min(row, a.inter - 1u)) * K4 + lane) * 2u) : nullptr;
  const device uchar2* sg0 = has_gate ? ((const device uchar2*)ep.sg + size_t(min(row, a.inter - 1u)) * K4 + lane) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(min(row, a.inter - 1u)) * K4 + lane) * 2u;
  const device uchar2* su0 = (const device uchar2*)ep.su + size_t(min(row, a.inter - 1u)) * K4 + lane;

  for (uint k0 = 0; k0 < K; k0 += 1024u) {
    const uint rem_k4 = min(256u, (K - k0) >> 2);
    // Cooperative coalesced load of m_cnt x 1024 bf16 into threadgroup SRAM (128 threads, 2x bfloat4/thread/tok)
    for (uint m = 0; m < m_cnt; ++m) {
      const device bfloat4* xsrc = (const device bfloat4*)(X + size_t(tg_tok[m]) * K + k0);
      if (tid < rem_k4) tg_x[m][tid] = xsrc[tid];
      if (tid + 128u < rem_k4) tg_x[m][tid + 128u] = xsrc[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_valid && (k0 + lane * 32u) < K) {
      const uint off4 = k0 >> 5;
      const uint4 wgv = has_gate ? load_u4_al8(wg0 + off4 * 2u) : uint4(0u);
      const uchar2 sgv = has_gate ? sg0[off4] : uchar2(0u);
      const uint4 wuv = load_u4_al8(wu0 + off4 * 2u);
      const uchar2 suv = su0[off4];
      const uint lane_x = lane * 8u;
      #pragma unroll
      for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
        if (m < m_cnt) {
          bfloat4 xv[8];
          load_bf16_32_tg(&tg_x[m][lane_x], xv);
          if (has_gate) acc_g[m] = nvfp4_dot32_fma(xv, wgv, sgv, acc_g[m]);
          acc_u[m] = nvfp4_dot32_fma(xv, wuv, suv, acc_u[m]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!row_valid) return;
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float gval = has_gate ? (simd_sum(acc_g[m]) * ep.s2_g) : 0.0f;
      const float uval = simd_sum(acc_u[m]) * ep.s2_u;
      if (lane == 0) {
        ACT[size_t(tg_slot[m]) * a.inter + row] =
            fp4_apply_act(gval, uval, a.act_mode, a.act_limit, a.act_alpha);
      }
    }
  }
}

// Grouped-by-expert pointer-table down_proj (BM <= 8, RPS=2 cols/SG, threadgroup ACT staging, ZERO spills):
// grid = (ceil(hidden / 8), n_tiles, 1), TG = (128, 1, 1)
kernel void nvfp4_down_proj_ptrs_grouped(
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
  const uint m_cnt = min(tile.count, NVFP4_GRP_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[NVFP4_GRP_BM];
  threadgroup bfloat4 tg_a[NVFP4_GRP_BM][256];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col0 = (tg.x * 4u + sg) * 2u;
  const bool valid0 = (col0 < a.hidden);
  const bool valid1 = (col0 + 1u < a.hidden);
  const Fp4ExpertPtrs ep = EXPS[tile.expert];

  float acc0[NVFP4_GRP_BM];
  float acc1[NVFP4_GRP_BM];
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  const uint K = a.inter;
  const uint K4 = K >> 5;
  const uint c0_clamped = min(col0, a.hidden - 1u);
  const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(c0_clamped) * K4 + lane) * 2u;
  const device uchar2* sd0 = (const device uchar2*)ep.sd + size_t(c0_clamped) * K4 + lane;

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
      const uchar2 sdv0 = sd0[off4];
      const uint4 wdv1 = valid1 ? load_u4_al8(wd0 + (K4 + off4) * 2u) : uint4(0u);
      const uchar2 sdv1 = valid1 ? sd0[K4 + off4] : uchar2(0u);
      const uint lane_a = lane * 8u;
      #pragma unroll
      for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
        if (m < m_cnt) {
          bfloat4 av[8];
          load_bf16_32_tg(&tg_a[m][lane_a], av);
          acc0[m] = nvfp4_dot32_fma(av, wdv0, sdv0, acc0[m]);
          if (valid1) acc1[m] = nvfp4_dot32_fma(av, wdv1, sdv1, acc1[m]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!valid0) return;
  #pragma unroll
  for (uint m = 0; m < NVFP4_GRP_BM; ++m) {
    if (m < m_cnt) {
      const float dval0 = simd_sum(acc0[m]) * ep.s2_d;
      const float dval1 = valid1 ? (simd_sum(acc1[m]) * ep.s2_d) : 0.0f;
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
constant constexpr uint NVFP4_MMA_BM = 32u;

// grid = (ceil(inter / 32), n_tiles, 1), TG = (128, 1, 1) [4 SGs: 2x2 over 32x32]
kernel void nvfp4_gate_up_glu_mma_prefill(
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
  const uint m_cnt = min(tile.count, NVFP4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_tok[NVFP4_MMA_BM];
  threadgroup uint tg_slot[NVFP4_MMA_BM];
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
  const uint K_s16 = K >> 4;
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
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint rg = n0 + rs;
      if (rg < a.inter && (k0 + q * 8u) < K) {
        if (has_gate) {
          const float sc_g = nvfp4_e4m3_scale_x16384(sg_base[size_t(rg) * K_s16 + s_off]);
          fp4_unpack8_bf16(wg_base[size_t(rg) * K_u32 + w_off], sc_g, &tg_wg[rs][q * 8u]);
        }
        const float sc_u = nvfp4_e4m3_scale_x16384(su_base[size_t(rg) * K_s16 + s_off]);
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
      const float gv = has_gate ? (tg_og[m * 32u + c] * ep.s2_g) : 0.0f;
      const float uv = tg_ou[m * 32u + c] * ep.s2_u;
      ACT[size_t(tg_slot[m]) * a.inter + out_r] = fp4_apply_act(gv, uv, a.act_mode, a.act_limit, a.act_alpha);
    }
  }
}

// grid = (ceil(hidden / 32), n_tiles, 1), TG = (128, 1, 1) [4 SGs: 2x2 over 32x32, BK=64, 8 KB TG SRAM]
kernel void nvfp4_down_proj_mma_prefill(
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
  const uint m_cnt = min(tile.count, NVFP4_MMA_BM);
  if (m_cnt == 0u) return;

  threadgroup uint tg_slot[NVFP4_MMA_BM];
  threadgroup bfloat tg_a[32][64];
  threadgroup bfloat tg_wd[32][64];

  if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n0 = tg.x * 32u;
  const Fp4ExpertPtrs ep = EXPS[tile.expert];
  const uint K = a.inter;
  const uint K_u32 = K >> 3;
  const uint K_s16 = K >> 4;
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
    const uint s_off = (k0 >> 4) + (q >> 1);
    #pragma unroll
    for (uint pass = 0; pass < 2u; ++pass) {
      const uint rs = wr_row0 + pass * 16u;
      const uint cg = n0 + rs;
      if (cg < a.hidden && (k0 + q * 8u) < K) {
        const float sc_d = nvfp4_e4m3_scale_x16384(sd_base[size_t(cg) * K_s16 + s_off]);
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
      SLOT_OUT[size_t(tg_slot[m]) * a.hidden + out_c] = bfloat(tg_od[m * 32u + c] * ep.s2_d);
    }
  }
}
