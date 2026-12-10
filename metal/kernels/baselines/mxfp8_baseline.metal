// SPDX-License-Identifier: Apache-2.0
// Independent MXFP8 (FP8 E4M3FN + UE8M0 g32) Metal 4 baseline kernels (immutable bit-exact reference).
// Does NOT include row_stream_moe_skeleton.metal or codecs/mxfp8.metal.
//   - mxfp8_gate_up_glu          : hardcoded SG=2, RPS=2 (TG = 64)
//   - mxfp8_down_combine         : hardcoded SG=4, RPS=4 (TG = 128)
//   - mxfp8_gate_up_glu_ptrs_dec : pointer-table hardcoded SG=2, RPS=2 (TG = 64)
//   - mxfp8_down_combine_ptrs_dec: pointer-table hardcoded SG=4, RPS=4 (TG = 128)
//   - afd_mxfp4_mem_copy         : Gate 5 raw DRAM bandwidth floor (via ../fp4_common.metal)
#include "../fp4_common.metal"

inline float mxfp8_ref_e4m3_x2m8(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits));
}

inline float mxfp8_ref_dot4_x2m8(bfloat4 v, uint u) {
  const uchar4 b = as_type<uchar4>(u);
  return fma(float(v.x), mxfp8_ref_e4m3_x2m8(b.x),
         fma(float(v.y), mxfp8_ref_e4m3_x2m8(b.y),
         fma(float(v.z), mxfp8_ref_e4m3_x2m8(b.z),
             float(v.w) * mxfp8_ref_e4m3_x2m8(b.w))));
}

inline float mxfp8_ref_dot16_x2m8(const thread bfloat4 x[4], uint4 w4) {
  return (mxfp8_ref_dot4_x2m8(x[0], w4.x) + mxfp8_ref_dot4_x2m8(x[1], w4.y)) +
         (mxfp8_ref_dot4_x2m8(x[2], w4.z) + mxfp8_ref_dot4_x2m8(x[3], w4.w));
}

inline float mxfp8_ref_scaled_fma(float p, uchar e, float acc) {
  if (e < 247u) return fma(p, as_type<float>((uint(e) + 8u) << 23), acc);
  if (e == 255u) return NAN;
  return fma(p * 256.0f, as_type<float>(uint(e) << 23), acc);
}

// Independent baseline activation reference (does not share implementation with production skeleton):
inline bfloat mxfp8_baseline_act(float gval, float uval, uint act_mode, float limit, float alpha, float gate_softcap, float up_softcap) {
  float up = float(bfloat(uval));
  if (act_mode == 3u) {
    const float r = max(up, 0.0f);
    return bfloat(r * r);
  }
  float gate = float(bfloat(gval));
  if (act_mode == 4u) {
    const float gcap = (gate_softcap > 0.0f) ? gate_softcap : 4.0f;
    const float ucap = (up_softcap > 0.0f) ? up_softcap : 25.0f;
    const float gc = gcap * precise::tanh(precise::divide(gate, gcap));
    const float uc = ucap * precise::tanh(precise::divide(up, ucap));
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gate));
    return bfloat((gc * sig) * uc);
  }
  if (act_mode == 2u) {
    const float a_val = (alpha > 0.0f) ? alpha : 1.702f;
    const float gc = min(gate, limit);
    const float uc = clamp(up, -limit, limit);
    const float s = float(bfloat(1.0f / (1.0f + precise::exp(-float(bfloat(gc * a_val))))));
    const float glu = float(bfloat(gc * s));
    return bfloat(float(bfloat(uc + 1.0f)) * glu);
  }
  if (act_mode == 1u && limit > 0.0f) {
    gate = min(gate, limit);
    up = clamp(up, -limit, limit);
  }
  const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
  return bfloat(silu * up);
}

inline void mxfp8_ref_load16(const device bfloat* p, thread bfloat4 x[4]) {
  x[0] = *(const device bfloat4*)(p + 0u);
  x[1] = *(const device bfloat4*)(p + 4u);
  x[2] = *(const device bfloat4*)(p + 8u);
  x[3] = *(const device bfloat4*)(p + 12u);
}

// Contiguous fused gate + up + SwiGLU (MXFP8 E4M3FN + UE8M0 g32, hardcoded SG=2, RPS=2):
kernel void mxfp8_gate_up_glu(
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
  constexpr uint RPS = 2u;
  const uint row0 = (tg.x * 2u + sg) * RPS;
  if (row0 >= a.inter) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 16u;
  const size_t base_r = size_t(expert) * a.inter + row0;
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device uchar* sg0 = SG + base_r * KG + (lane >> 1);
  const device uint4* wu0 = WU + base_r * K4 + lane;
  const device uchar* su0 = SU + base_r * KG + (lane >> 1);

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    bfloat4 xv[4];
    mxfp8_ref_load16(xr + k0, xv);
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 5;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((row0 + j) < a.inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = size_t(j) * KG + offg;
        acc_g[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(xv, wg0[j4]), sg0[jg], acc_g[j]);
        acc_u[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(xv, wu0[j4]), su0[jg], acc_u[j]);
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

// Contiguous fused down_proj + weighted topk combine (MXFP8 E4M3FN + UE8M0 g32, hardcoded SG=4, RPS=4):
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
  constexpr uint RPS = 4u;
  constexpr uint stride = RPS + 1u;
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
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
    const device uint4* wd0 = WD + base_r * K4 + lane;
    const device uchar* sd0 = SD + base_r * KG + (lane >> 1);
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = 0; k0 < K; k0 += 512u) {
      if (k0 + lane * 16u >= K) break;
      bfloat4 av[4];
      mxfp8_ref_load16(ar + k0, av);
      const uint off4 = k0 >> 4;
      const uint offg = k0 >> 5;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        if ((col0 + j) < a.hidden) {
          edot[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(av, wd0[size_t(j) * K4 + off4]), sd0[size_t(j) * KG + offg], edot[j]);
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

// Pointer-table decode reference (hardcoded SG=2, RPS=2):
kernel void mxfp8_gate_up_glu_ptrs_dec(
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
  constexpr uint RPS = 2u;
  const uint row0 = (tg.x * 2u + sg) * RPS;
  if (row0 >= a.inter) return;
  const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
  const bool has_gate = (ep.wg != 0ull) && (a.act_mode != 3u);

  const uint K = a.hidden;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 16u;
  const device uint2* wg0 = has_gate ? ((const device uint2*)ep.wg + (size_t(row0) * K4 + lane) * 2u) : nullptr;
  const device uchar* sg0 = has_gate ? ((const device uchar*)ep.sg + size_t(row0) * KG + (lane >> 1)) : nullptr;
  const device uint2* wu0 = (const device uint2*)ep.wu + (size_t(row0) * K4 + lane) * 2u;
  const device uchar* su0 = (const device uchar*)ep.su + size_t(row0) * KG + (lane >> 1);

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  for (uint k0 = 0; k0 < K; k0 += 512u) {
    if (k0 + lane * 16u >= K) break;
    bfloat4 xv[4];
    mxfp8_ref_load16(xr + k0, xv);
    const uint off4 = k0 >> 4;
    const uint offg = k0 >> 5;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((row0 + j) < a.inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        const size_t jg = size_t(j) * KG + offg;
        if (has_gate) acc_g[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(xv, load_u4_al8(wg0 + j4 * 2u)), sg0[jg], acc_g[j]);
        acc_u[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(xv, load_u4_al8(wu0 + j4 * 2u)), su0[jg], acc_u[j]);
      }
    }
  }
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;
  #pragma unroll
  for (uint j = 0; j < RPS; ++j) {
    if ((row0 + j) < a.inter) {
      const float gv = has_gate ? simd_sum(acc_g[j]) : 0.0f;
      const float uv = simd_sum(acc_u[j]);
      if (lane == 0) out[j] = mxfp8_baseline_act(gv, uv, a.act_mode, a.act_limit, a.act_alpha, a.gate_softcap, a.up_softcap);
    }
  }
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
  constexpr uint RPS = 4u;
  constexpr uint stride = RPS + 1u;
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 4;
  const uint KG = K >> 5;
  for (uint tk = sg; tk < a.topk; tk += 4u) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw < a.e_start || raw >= a.e_start + a.e_count) {
      if (lane == 0) {
        for (uint j = 0; j < RPS; ++j) partial[tk * stride + j] = 0.0f;
      }
      continue;
    }
    const Fp4ExpertPtrs ep = EXPS[raw - a.e_start];
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 16u;
    const device uint2* wd0 = (const device uint2*)ep.wd + (size_t(col0) * K4 + lane) * 2u;
    const device uchar* sd0 = (const device uchar*)ep.sd + size_t(col0) * KG + (lane >> 1);
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = 0; k0 < K; k0 += 512u) {
      if (k0 + lane * 16u >= K) break;
      bfloat4 av[4];
      mxfp8_ref_load16(ar + k0, av);
      const uint off4 = k0 >> 4;
      const uint offg = k0 >> 5;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        if ((col0 + j) < a.hidden) {
          edot[j] = mxfp8_ref_scaled_fma(mxfp8_ref_dot16_x2m8(av, load_u4_al8(wd0 + (size_t(j) * K4 + off4) * 2u)), sd0[size_t(j) * KG + offg], edot[j]);
        }
      }
    }
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((col0 + j) < a.hidden) {
        const float dval = simd_sum(edot[j]);
        if (lane == 0) partial[tk * stride + j] = float(bfloat(dval));
      }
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
    y_out[lane] = bfloat(acc * a.scale_d);
  }
}
