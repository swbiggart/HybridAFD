// SPDX-License-Identifier: Apache-2.0
// Independent native BF16 Metal 4 baseline kernels (immutable bit-exact reference).
// Does NOT include row_stream_moe_skeleton.metal or codecs/bf16.metal.
//   - bf16_gate_up_glu   : hardcoded SG=2, RPS=2 (TG = 64)
//   - bf16_down_combine  : hardcoded SG=4, RPS=4 (TG = 128)
//   - afd_mxfp4_mem_copy : Gate 5 raw DRAM bandwidth floor (via ../fp4_common.metal)
#include "../fp4_common.metal"

inline float bf16_ref_dot4(bfloat4 x, bfloat4 w) {
  return fma(float(x.x), float(w.x),
         fma(float(x.y), float(w.y),
         fma(float(x.z), float(w.z),
             float(x.w) * float(w.w))));
}

inline float bf16_ref_dot8(const thread bfloat4 x[2], uint4 w4) {
  return bf16_ref_dot4(x[0], as_type<bfloat4>(w4.xy)) +
         bf16_ref_dot4(x[1], as_type<bfloat4>(w4.zw));
}

inline void bf16_ref_load8(const device bfloat* p, thread bfloat4 x[2]) {
  x[0] = *(const device bfloat4*)(p + 0u);
  x[1] = *(const device bfloat4*)(p + 4u);
}

// Fused gate + up + SwiGLU (native BF16, hardcoded SG=2, RPS=2):
// grid = (ceil(inter / 4), n_rows * topk, 1), TG = (64, 1, 1)
kernel void bf16_gate_up_glu(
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
  (void)SG; (void)SU;
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) return;
  const uint expert = raw - a.e_start;
  constexpr uint RPS = 2u;
  const uint row0 = (tg.x * 2u + sg) * RPS;
  if (row0 >= a.inter) return;
  device bfloat* out = ACT + size_t(slot) * a.inter + row0;

  const uint K = a.hidden;
  const uint K4 = K >> 3;
  const device bfloat* xr = X + size_t(slot / a.topk) * K + lane * 8u;
  const size_t base_r = size_t(expert) * a.inter + row0;
  const device uint4* wg0 = WG + base_r * K4 + lane;
  const device uint4* wu0 = WU + base_r * K4 + lane;

  float acc_g[RPS] = { 0.0f, 0.0f };
  float acc_u[RPS] = { 0.0f, 0.0f };
  for (uint k0 = 0; k0 < K; k0 += 256u) {
    if (k0 + lane * 8u >= K) break;
    bfloat4 xv[2];
    bf16_ref_load8(xr + k0, xv);
    const uint off4 = k0 >> 3;
    #pragma unroll
    for (uint j = 0; j < RPS; ++j) {
      if ((row0 + j) < a.inter) {
        const size_t j4 = size_t(j) * K4 + off4;
        acc_g[j] += bf16_ref_dot8(xv, wg0[j4]);
        acc_u[j] += bf16_ref_dot8(xv, wu0[j4]);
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

// Fused down_proj + weighted topk combine (native BF16, hardcoded SG=4, RPS=4):
// grid = (ceil(hidden / 4), n_rows, 1), TG = (128, 1, 1)
kernel void bf16_down_combine(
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
  (void)SD;
  constexpr uint RPS = 4u;
  constexpr uint stride = RPS + 1u;
  const uint col0 = tg.x * RPS;
  if (col0 >= a.hidden) return;
  const uint r = tg.y;
  const uint row_base = r * a.topk;
  device bfloat* y_out = Y + size_t(r) * a.hidden + col0;

  const uint K = a.inter;
  const uint K4 = K >> 3;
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
    const device bfloat* ar = ACT + size_t(slot) * K + lane * 8u;
    const size_t base_r = size_t(expert) * a.hidden + col0;
    const device uint4* wd0 = WD + base_r * K4 + lane;
    float edot[RPS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k0 = 0; k0 < K; k0 += 256u) {
      if (k0 + lane * 8u >= K) break;
      bfloat4 av[2];
      bf16_ref_load8(ar + k0, av);
      const uint off4 = k0 >> 3;
      #pragma unroll
      for (uint j = 0; j < RPS; ++j) {
        if ((col0 + j) < a.hidden) {
          edot[j] += bf16_ref_dot8(av, wd0[size_t(j) * K4 + off4]);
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
