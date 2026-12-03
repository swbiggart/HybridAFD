// SPDX-License-Identifier: Apache-2.0
// Production MXFP4 (E2M1 + UE8M0 g32) Metal 4 baseline kernels (immutable bit-exact reference).
//   - mxfp4_gate_up_glu   : hardcoded SG=2, RPS=2 (TG = 64)
//   - mxfp4_down_combine  : hardcoded SG=4, RPS=4 (TG = 128)
//   - afd_mxfp4_mem_copy  : Gate 5 raw DRAM bandwidth floor (via ../fp4_common.metal)
//
// Precision contract: exact E2M1 decode (scaled by 2^-14) + UE8M0 g32 exact FMA +
// simd_sum + explicit bfloat() rounding + precise::exp(-gate) + exact tk=0..topk-1 FMA combine.
#include "../fp4_common.metal"

constant uint CFG_ACT_MODE_RAW [[function_constant(5)]];
constant float CFG_ACT_LIMIT_RAW [[function_constant(6)]];
constant bool HAS_CFG_ACT_MODE = is_function_constant_defined(CFG_ACT_MODE_RAW);
constant bool HAS_CFG_ACT_LIMIT = is_function_constant_defined(CFG_ACT_LIMIT_RAW);
constant uint CFG_ACT_MODE     = HAS_CFG_ACT_MODE ? CFG_ACT_MODE_RAW : 0u;
constant float CFG_ACT_LIMIT   = HAS_CFG_ACT_LIMIT ? CFG_ACT_LIMIT_RAW : 0.0f;

// Exact UE8M0 power-of-2 FMA undoing mxfp4_dot8's 2^-14 factor (exact for all e != 255).
inline float mxfp4_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return fma(p, as_type<float>((uint(e) + 14u) << 23), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23),
             as_type<float>(uint(d - d1 + 127) << 23), acc);
}

// Fused gate + up + SwiGLU (MXFP4 E2M1 + UE8M0 g32, hardcoded SG=2, RPS=2):
// grid = (ceil(inter / 4), n_rows * topk, 1), TG = (64, 1, 1) [2 SGs x 2 rows]
kernel void mxfp4_gate_up_glu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
    const device uint* IDS [[buffer(5)]],
    device bfloat* ACT [[buffer(6)]],
    constant FusedArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint expert = raw - a.e_start;
  constexpr uint RPS = 2;
  const uint row0 = (tg.x * 2u + sg) * RPS;
  if (row0 >= a.inter) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 5;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 32u;
  const size_t base_r = size_t(expert) * a.inter + row0;
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device uchar* sg0 = SG + base_r * K4 + lane;
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device uchar* su0 = SU + base_r * K4 + lane;

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  uint k0 = 0;
  for (; k0 + 1024u <= K; k0 += 1024u) {
    bfloat4 xv[8];
    load_bf16_32_bf4(xr + k0, xv);
    const uint off4 = k0 >> 5;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      const size_t j4 = size_t(j) * K4 + off4;
      acc_g[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wg0[j4]), sg0[j4], acc_g[j]);
      acc_u[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wu0[j4]), su0[j4], acc_u[j]);
    }
  }
  if (k0 < K && (k0 + lane * 32u) < K) {
    bfloat4 xv[8];
    load_bf16_32_bf4(xr + k0, xv);
    const uint off4 = k0 >> 5;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      const size_t j4 = size_t(j) * K4 + off4;
      acc_g[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wg0[j4]), sg0[j4], acc_g[j]);
      acc_u[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(xv, wu0[j4]), su0[j4], acc_u[j]);
    }
  }
  #pragma unroll
  for (uint j = 0; j < RPS; ++j) {
    const float gval = simd_sum(acc_g[j]);
    const float uval = simd_sum(acc_u[j]);
    if (lane == 0 && (row0 + j) < a.inter) {
      float gate = float(bfloat(gval));
      float up = float(bfloat(uval));
      if (CFG_ACT_MODE == 1u && CFG_ACT_LIMIT > 0.0f) {
        gate = min(gate, CFG_ACT_LIMIT);
        up = clamp(up, -CFG_ACT_LIMIT, CFG_ACT_LIMIT);
      }
      const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
      out[j] = bfloat(silu * up);
    }
  }
}

// Fused active-compacted 4-SG down_proj + weighted topk combine (MXFP4 E2M1 + UE8M0 g32):
// grid = (ceil(hidden / 4), n_rows, 1), TG = (128, 1, 1) [hardcoded SG=4, RPS=4]
kernel void mxfp4_down_combine(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device uchar* SD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant FusedArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint RPS = 4;
  threadgroup float partial[10][RPS];
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;

  uint active_tk[10];
  uint active_n = 0;
  for (uint tk = 0; tk < a.topk; ++tk) {
    const uint raw = IDS[row_base + tk];
    if (raw >= a.e_start && raw < a.e_start + a.e_count) {
      active_tk[active_n++] = tk;
    }
  }
  if (active_n == 0) {
    if (sg == 0 && lane < RPS && (col0 + lane) < a.hidden) {
      Y[size_t(r) * a.hidden + col0 + lane] = bfloat(0.0f);
    }
    return;
  }

  const uint K = a.inter;
  const uint K4 = K >> 5;
  for (uint ai = sg; ai < active_n; ai += 4u) {
    const uint tk = active_tk[ai];
    const uint slot = row_base + tk;
    const uint expert = IDS[slot] - a.e_start;
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 32u;
    const size_t base_r = size_t(expert) * a.hidden + col0;
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device uchar* sd0 = SD + base_r * K4 + lane;
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint k0 = 0;
    for (; k0 + 1024u <= K; k0 += 1024u) {
      bfloat4 av[8];
      load_bf16_32_bf4(ar + k0, av);
      const uint off4 = k0 >> 5;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        const size_t j4 = size_t(j) * K4 + off4;
        edot[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(av, wd0[j4]), sd0[j4], edot[j]);
      }
    }
    if (k0 < K && (k0 + lane * 32u) < K) {
      bfloat4 av[8];
      load_bf16_32_bf4(ar + k0, av);
      const uint off4 = k0 >> 5;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        const size_t j4 = size_t(j) * K4 + off4;
        edot[j] = mxfp4_scaled_fma(mxfp4_dot32_bf4(av, wd0[j4]), sd0[j4], edot[j]);
      }
    }
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      const float dval = simd_sum(edot[j]);
      if (lane == 0) partial[ai][j] = float(bfloat(dval));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < RPS && (col0 + lane) < a.hidden) {
    float acc = 0.0f;
    for (uint ai = 0; ai < active_n; ++ai) {
      const uint tk = active_tk[ai];
      acc = fma(WTS[row_base + tk], partial[ai][lane], acc);
    }
    Y[size_t(r) * a.hidden + col0 + lane] = bfloat(acc);
  }
}
