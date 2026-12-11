// SPDX-License-Identifier: Apache-2.0
// Independent Block-128x128 FP8 E4M3FN Metal 4 baseline kernels (immutable bit-exact reference).
// Does NOT include row_stream_moe_skeleton.metal or codecs/fp8.metal.
//   - fp8_gate_up_glu    : hardcoded SG=2, RPS=2 (TG = 64)
//   - fp8_down_combine   : hardcoded SG=4, RPS=4 (TG = 128)
//   - afd_mxfp4_mem_copy : Gate 5 raw DRAM bandwidth floor (via ../fp4_common.metal)
#include "../fp4_common.metal"

inline float fp8_ref_e4m3_x2m8(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits));
}

inline float fp8_ref_dot4_x2m8(bfloat4 v, uint u) {
  const uchar4 b = as_type<uchar4>(u);
  return fma(float(v.x), fp8_ref_e4m3_x2m8(b.x),
         fma(float(v.y), fp8_ref_e4m3_x2m8(b.y),
         fma(float(v.z), fp8_ref_e4m3_x2m8(b.z),
             float(v.w) * fp8_ref_e4m3_x2m8(b.w))));
}

inline float fp8_ref_dot16_x2m8(const thread bfloat4 x[4], uint4 w4) {
  return (fp8_ref_dot4_x2m8(x[0], w4.x) + fp8_ref_dot4_x2m8(x[1], w4.y)) +
         (fp8_ref_dot4_x2m8(x[2], w4.z) + fp8_ref_dot4_x2m8(x[3], w4.w));
}

inline void fp8_ref_load16(const device bfloat* p, thread bfloat4 x[4]) {
  x[0] = *(const device bfloat4*)(p + 0u);
  x[1] = *(const device bfloat4*)(p + 4u);
  x[2] = *(const device bfloat4*)(p + 8u);
  x[3] = *(const device bfloat4*)(p + 12u);
}

// Fused gate + up + SwiGLU (Block-128x128 FP8 E4M3FN + F32 scale, hardcoded SG=2, RPS=2):
// grid = (ceil(inter / 4), n_rows * topk, 1), TG = (64, 1, 1)
kernel void fp8_gate_up_glu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG [[buffer(1)]],
    const device float* SG [[buffer(2)]],
    const device uint4* WU [[buffer(3)]],
    const device float* SU [[buffer(4)]],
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
  constexpr uint RPS = 2u;
  const uint row0 = (tg.x * 2u + sg) * RPS;
  if (row0 >= a.inter) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 16u;
  const size_t base_r = size_t(expert) * a.inter + row0;
  const size_t sbase_r = size_t(expert) * ((a.inter + 127u) >> 7) + (row0 >> 7);
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device float* sg0 = SG + sbase_r * KG + (lane >> 3);
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device float* su0 = SU + sbase_r * KG + (lane >> 3);

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    bfloat4 xv[4];
    fp8_ref_load16(xr + k0, xv);
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((row0 + j) < a.inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        acc_g[j] = fma(fp8_ref_dot16_x2m8(xv, wg0[j4]), sg0[offg] * 256.0f, acc_g[j]);
        acc_u[j] = fma(fp8_ref_dot16_x2m8(xv, wu0[j4]), su0[offg] * 256.0f, acc_u[j]);
      }
    }
  }
  #pragma unroll
  for (uint j = 0; j < RPS; ++j) {
    const float gv = simd_sum(acc_g[j]);
    const float uv = simd_sum(acc_u[j]);
    if (lane == 0 && (row0 + j) < a.inter) {
      const float gate = float(bfloat(gv));
      const float up = float(bfloat(uv));
      const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
      out[j] = bfloat(silu * up);
    }
  }
}

// Fused down_proj + weighted topk combine (Block-128x128 FP8 E4M3FN + F32 scale, hardcoded SG=4, RPS=4):
// grid = (ceil(hidden / 4), n_rows, 1), TG = (128, 1, 1)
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
  constexpr uint RPS = 4u;
  constexpr uint stride = RPS + 1u;
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  for (uint tk = sg; tk < a.topk; tk += 4u) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw < a.e_start || raw >= a.e_start + a.e_count) {
      if (lane == 0) {
        for (uint j = 0; j < RPS; ++j) partial[tk * stride + j] = 0.0f;
      }
      continue;
    }
    const uint expert = raw - a.e_start;
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 16u;
    const size_t base_r = size_t(expert) * a.hidden + col0;
    const size_t sbase_r = size_t(expert) * ((a.hidden + 127u) >> 7) + (col0 >> 7);
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device float* sd0 = SD + sbase_r * KG + (lane >> 3);
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = 0; k0 < K; k0 += 512u) {
      if (k0 + lane * 16u >= K) break;
      bfloat4 av[4];
      fp8_ref_load16(ar + k0, av);
      const uint off4 = k0 >> 4;
      const uint offg = k0 >> 7;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        if ((col0 + j) < a.hidden) {
          edot[j] = fma(fp8_ref_dot16_x2m8(av, wd0[size_t(j) * K4 + off4]), sd0[offg] * 256.0f, edot[j]);
        }
      }
    }
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      const float dval = simd_sum(edot[j]);
      if (lane == 0) partial[tk * stride + j] = float(bfloat(dval));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < RPS && (col0 + lane) < a.hidden) {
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

// Independent pointer-table reference decode kernels (Block-128x128 FP8 E4M3FN + F32 scale,
// supporting clamped SwiGLU / act_mode via fp4_apply_act for Hy4-flash & GLM-5.3-Flash).
// grid = (ceil(inter / 8), n_rows * topk, 1), TG = (128, 1, 1) (hardcoded SG=4, RPS=2)
kernel void fp8_gate_up_glu_ptrs_dec(
    const device bfloat* X [[buffer(0)]],
    const device Fp4ExpertPtrs* EXPS [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant GroupedArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint expert = raw - a.e_start;
  constexpr uint RPS = 2u;
  const uint row0 = (tg.x * 4u + sg) * RPS;
  if (row0 >= a.inter) return;
  const Fp4ExpertPtrs ep = EXPS[expert];
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 16u;
  const device uint2* wg0 = (const device uint2*)ep.wg + (size_t(row0) * K4 + lane) * 2u;
  const device float* sg0 = (const device float*)ep.sg + size_t(row0 >> 7) * KG + (lane >> 3);
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(row0) * K4 + lane) * 2u;
  const device float* su0 = (const device float*)ep.su + size_t(row0 >> 7) * KG + (lane >> 3);

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    bfloat4 xv[4];
    fp8_ref_load16(xr + k0, xv);
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 7;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((row0 + j) < a.inter) {
        const size_t j2 = (size_t(j) * K4 + off4) * 2u;
        const uint4 wgv = uint4(wg0[j2].x, wg0[j2].y, wg0[j2 + 1u].x, wg0[j2 + 1u].y);
        const uint4 wuv = uint4(wu0[j2].x, wu0[j2].y, wu0[j2 + 1u].x, wu0[j2 + 1u].y);
        acc_g[j] = fma(fp8_ref_dot16_x2m8(xv, wgv), sg0[offg] * 256.0f, acc_g[j]);
        acc_u[j] = fma(fp8_ref_dot16_x2m8(xv, wuv), su0[offg] * 256.0f, acc_u[j]);
      }
    }
  }
  #pragma unroll
  for (uint j = 0; j < RPS; ++j) {
    const float gv = simd_sum(acc_g[j]);
    const float uv = simd_sum(acc_u[j]);
    if (lane == 0 && (row0 + j) < a.inter) {
      out[j] = fp4_apply_act(gv, uv, a.act_mode, a.act_limit, a.act_alpha);
    }
  }
}

// grid = (ceil(hidden / 4), n_rows, 1), TG = (128, 1, 1) (hardcoded SG=4, RPS=4)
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
  constexpr uint RPS = 4u;
  constexpr uint stride = RPS + 1u;
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 7;
  for (uint tk = sg; tk < a.topk; tk += 4u) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw < a.e_start || raw >= a.e_start + a.e_count) {
      if (lane == 0) {
        for (uint j = 0; j < RPS; ++j) partial[tk * stride + j] = 0.0f;
      }
      continue;
    }
    const uint expert = raw - a.e_start;
    const Fp4ExpertPtrs ep = EXPS[expert];
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 16u;
    const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
    const device float* sd0 = (const device float*)ep.sd + size_t(col0 >> 7) * KG + (lane >> 3);
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = 0; k0 < K; k0 += 512u) {
      if (k0 + lane * 16u >= K) break;
      bfloat4 av[4];
      fp8_ref_load16(ar + k0, av);
      const uint off4 = k0 >> 4;
      const uint offg = k0 >> 7;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        if ((col0 + j) < a.hidden) {
          const size_t j2 = (size_t(j) * K4 + off4) * 2u;
          const uint4 wdv = uint4(wd0[j2].x, wd0[j2].y, wd0[j2 + 1u].x, wd0[j2 + 1u].y);
          edot[j] = fma(fp8_ref_dot16_x2m8(av, wdv), sd0[offg] * 256.0f, edot[j]);
        }
      }
    }
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      const float dval = simd_sum(edot[j]);
      if (lane == 0) partial[tk * stride + j] = float(bfloat(dval));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < RPS && (col0 + lane) < a.hidden) {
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
