// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (appended to nvfp4_moe.metal at EP>1 compile; inherits [[function_constant(0..3)]] CFG_SG_PER_TG/CFG_RPS/CFG_K_UNROLL)
// FP32-output NVFP4 pointer-table down_proj + weighted combine kernel for EP=2
// partial-sum accumulation without an intermediate eout buffer.
// Appended by `metal/afd_moe_worker.zig` after `nvfp4_moe.metal` when `ep.world > 1`,
// reusing `Nvfp4Codec`, `rs_scale_row_index`, and `rs_ptrs_dc_k_step` without altering
// the shared `row_stream_moe_skeleton.metal` or `nvfp4_moe.metal` shader digests.

kernel void nvfp4_down_combine_ptrs_dec_f32(
    const device bfloat* ACT [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    const device float* WTS [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant GroupedArgs& a [[buffer(5)]],
    threadgroup float* partial [[threadgroup(0)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint col0 = tg.x * CFG_RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device float* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> Nvfp4Codec::W_SHIFT;
  const uint KG = K >> Nvfp4Codec::S_SHIFT;
  const size_t sc_col0 = rs_scale_row_index<Nvfp4Codec::SCALE_ADDR>(size_t(col0));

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
      const device bfloat* ar = ACT + size_t(slot) * K + lane * Nvfp4Codec::LANE_WIDTH;
      const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
      const device typename Nvfp4Codec::ScaleT* sd0 =
          (const device typename Nvfp4Codec::ScaleT*)ep.sd + sc_col0 * KG + (lane >> Nvfp4Codec::LANE_S_SHIFT);
      float edot[RS_MAX_RPS];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS) edot[j] = 0.0f;
      }
      uint k0 = 0;
      if (CFG_K_UNROLL >= 2u) {
        for (; k0 + 2u * Nvfp4Codec::K_STEP <= K; k0 += 2u * Nvfp4Codec::K_STEP) {
          rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
          rs_ptrs_dc_k_step<Nvfp4Codec>(k0 + Nvfp4Codec::K_STEP, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
        }
      }
      for (; k0 + Nvfp4Codec::K_STEP <= K; k0 += Nvfp4Codec::K_STEP) {
        rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
      if (k0 < K && (k0 + lane * Nvfp4Codec::LANE_WIDTH) < K) {
        rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
      const float wt = WTS[slot];
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (col0 + j) < a.hidden) {
          const float dv = simd_sum(edot[j]) * ep.s2_d;
          if (lane == 0) comb[j] = fma(wt, float(bfloat(dv)), comb[j]);
        }
      }
    }
    if (lane == 0) {
      #pragma unroll
      for (uint j = 0; j < RS_MAX_RPS; ++j) {
        if (j < CFG_RPS && (col0 + j) < a.hidden) y_out[j] = comb[j] * a.scale_d;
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
    const device bfloat* ar = ACT + size_t(slot) * K + lane * Nvfp4Codec::LANE_WIDTH;
    const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
    const device typename Nvfp4Codec::ScaleT* sd0 =
        (const device typename Nvfp4Codec::ScaleT*)ep.sd + sc_col0 * KG + (lane >> Nvfp4Codec::LANE_S_SHIFT);
    float edot[RS_MAX_RPS];
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
      if (j < CFG_RPS) edot[j] = 0.0f;
    }
    uint k0 = 0;
    if (CFG_K_UNROLL >= 2u) {
      for (; k0 + 2u * Nvfp4Codec::K_STEP <= K; k0 += 2u * Nvfp4Codec::K_STEP) {
        rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
        rs_ptrs_dc_k_step<Nvfp4Codec>(k0 + Nvfp4Codec::K_STEP, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
      }
    }
    for (; k0 + Nvfp4Codec::K_STEP <= K; k0 += Nvfp4Codec::K_STEP) {
      rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
    }
    if (k0 < K && (k0 + lane * Nvfp4Codec::LANE_WIDTH) < K) {
      rs_ptrs_dc_k_step<Nvfp4Codec>(k0, K4, KG, col0, a.hidden, ar, wd0, sd0, edot);
    }
    #pragma unroll
    for (uint j = 0; j < RS_MAX_RPS; ++j) {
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
    y_out[lane] = acc * a.scale_d;
  }
}
