// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (shared FP4 E2M1 nibble unpack, BF16 loads, prefill FP8 E4M3 wire codec, FusedArgs, grouped combine, and DRAM floor included by mxfp4 and nvfp4 shaders)
#ifndef HYBRIDAFD_FP4_COMMON_METAL
#define HYBRIDAFD_FP4_COMMON_METAL

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Unpack 8 E2M1 weights from one uint32 word into 2 vectorized bfloat4 stores scaled by `sc` (float).
inline void fp4_unpack8_bf16(uint u, float sc, threadgroup bfloat* dst) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x00008000u | ((u << 4) & 0x80000000u)));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  threadgroup bfloat4* dst4 = (threadgroup bfloat4*)dst;
  dst4[0] = bfloat4(bfloat(float(a.x) * sc), bfloat(float(b.x) * sc), bfloat(float(c.x) * sc), bfloat(float(d.x) * sc));
  dst4[1] = bfloat4(bfloat(float(a.y) * sc), bfloat(float(b.y) * sc), bfloat(float(c.y) * sc), bfloat(float(d.y) * sc));
}

// Exact E2M1 8-weight dot product from one packed uint32 word (scaled by 2^-14 as exact half2 pairs).
inline float mxfp4_dot8_bf4(bfloat4 v0, bfloat4 v1, uint u) {
  const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
  const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
  const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
  const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
  float s0 = fma(float(v0.x), float(a.x),
             fma(float(v0.y), float(b.x),
             fma(float(v0.z), float(c.x),
                 float(v0.w) * float(d.x))));
  float s1 = fma(float(v1.x), float(a.y),
             fma(float(v1.y), float(b.y),
             fma(float(v1.z), float(c.y),
                 float(v1.w) * float(d.y))));
  return s0 + s1;
}

inline float mxfp4_dot32_bf4(const thread bfloat4 x[8], uint4 w4) {
  return (mxfp4_dot8_bf4(x[0], x[1], w4.x) + mxfp4_dot8_bf4(x[2], x[3], w4.y)) +
         (mxfp4_dot8_bf4(x[4], x[5], w4.z) + mxfp4_dot8_bf4(x[6], x[7], w4.w));
}

inline uint4 load_u4_al8(const device uint2* p) {
  return uint4(p[0], p[1]);
}

inline void load_bf16_32_bf4(const device bfloat* p, thread bfloat4 x[8]) {
  #pragma unroll
  for (uint i = 0; i < 8; ++i) {
    x[i] = *(const device bfloat4*)(p + i * 4u);
  }
}

inline void load_bf16_32_tg(const threadgroup bfloat4* p, thread bfloat4 x[8]) {
  #pragma unroll
  for (uint i = 0; i < 8; ++i) {
    x[i] = p[i];
  }
}

struct FusedArgs {
  uint hidden, inter, e_start, e_count, topk, n_rows;
  float scale_g, scale_u, scale_d;
};

struct Fp4ExpertPtrs {
  uint64_t wg;
  uint64_t sg;
  uint64_t wu;
  uint64_t su;
  uint64_t wd;
  uint64_t sd;
  float s2_g;
  float s2_u;
  float s2_d;
  float pad;
};

struct GroupedTile {
  uint expert;
  uint offset;
  uint count;
  uint pad;
};

struct GroupedArgs {
  uint hidden, inter, e_start, e_count, topk, n_rows, n_tiles, act_mode;
  float scale_g, scale_u, scale_d, act_limit;
  float act_alpha, gate_softcap, up_softcap, pad2;
};

// Shared activation helper for grouped prefill & pointer-table decode:
//   act_mode == 0: standard SwiGLU
//   act_mode == 1: clamped SwiGLU (DeepSeek-V4.1, limit=10.0)
//   act_mode == 2: SwiGLU-OAI (alpha=a.act_alpha [default 1.702], limit=7.0)
//   act_mode == 3: ReLU^2 (non-gated up_proj only)
//   act_mode == 4: SoftcappedSwiGLU (Inkling-2: exact BF16-rounded inputs matching CUDA ink2o::act)
inline bfloat fp4_apply_act(
    float gval,
    float uval,
    uint act_mode,
    float limit,
    float alpha = 1.702f,
    float gate_softcap = 0.0f,
    float up_softcap = 0.0f) {
  if (act_mode == 4u) {
    // Match TensorFold CUDA modelopt.cu ink2o::act: BF16-rounded gate & up inputs,
    // g = gate_cap * tanh(raw / gate_cap), u = up_cap * tanh(up / up_cap),
    // sigmoid = 1 / (1 + exp(-raw)), out = bfloat((g * sigmoid) * u).
    const float raw = float(bfloat(gval));
    const float u_in = float(bfloat(uval));
    const float gcap = (gate_softcap > 0.0f) ? gate_softcap : 4.0f;
    const float ucap = (up_softcap > 0.0f) ? up_softcap : 25.0f;
    const float g_eff = gcap * precise::tanh(precise::divide(raw, gcap));
    const float u_eff = ucap * precise::tanh(precise::divide(u_in, ucap));
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-raw));
    return bfloat((g_eff * sig) * u_eff);
  }
  float up = float(bfloat(uval));
  if (act_mode == 3u) {
    const float r = max(up, 0.0f);
    return bfloat(r * r);
  }
  float gate = float(bfloat(gval));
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

// Exact OCP FP8 E4M3FN decode (0x7F/0xFF sanitized to 0.0f; zero NaN/Inf).
inline float fp8_wire_e4m3_to_float(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return 0.0f;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits)) * 256.0f;
}

// Exact round-to-nearest-even FP32 -> OCP FP8 E4M3FN (clamped to [-448, +448], zero NaN/Inf).
inline uchar fp8_wire_float_to_e4m3(float x) {
  if (!isfinite(x) || x == 0.0f) return uchar(0u);
  const bool neg = signbit(x);
  const float a = fabs(x);
  if (a >= 448.0f) return neg ? uchar(0xFEu) : uchar(0x7Eu);
  uint mag = 0u;
  if (a < 0.015625f) {
    mag = min(8u, uint(rint(a * 512.0f)));
  } else {
    uint bits = as_type<uint>(a);
    bits += 0x0007FFFFu + ((bits >> 20) & 1u);
    int exp = int((bits >> 23) & 0xFFu) - 120;
    uint mant = (bits >> 20) & 0x07u;
    if (exp <= 0) {
      mag = 0u;
    } else if (exp >= 15) {
      mag = (exp == 15 && mant <= 6u) ? ((15u << 3) | mant) : 0x7Eu;
    } else {
      mag = (uint(exp) << 3) | mant;
    }
  }
  if (mag == 0u) return uchar(0u);
  return uchar(neg ? (mag | 0x80u) : mag);
}

// Prefill-only FP8 wire dequantization kernel (scales[n_rows] + fp8[n_rows * hidden] -> bfloat[n_rows * hidden]).
// grid = (ceil(hidden / 256), n_rows, 1), TG = (256, 1, 1)
kernel void afd_fp8_wire_dequant_rows(
    const device float* SCALES [[buffer(0)]],
    const device uchar* SRC_FP8 [[buffer(1)]],
    device bfloat* DST_BF16 [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // x = n_rows, y = hidden
    uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (r >= dims.x || c >= dims.y) return;
  const float sc = isfinite(SCALES[r]) ? SCALES[r] : 0.0f;
  const size_t idx = size_t(r) * dims.y + c;
  DST_BF16[idx] = bfloat(fp8_wire_e4m3_to_float(SRC_FP8[idx]) * sc);
}

// Prefill-only FP8 wire quantization kernel (bfloat[n_rows * hidden] -> scales[n_rows] + fp8[n_rows * hidden]).
// grid = (1, n_rows, 1), TG = (256, 1, 1)
kernel void afd_fp8_wire_quant_rows(
    const device bfloat* SRC_BF16 [[buffer(0)]],
    device float* OUT_SCALES [[buffer(1)]],
    device uchar* DST_FP8 [[buffer(2)]],
    constant uint2& dims [[buffer(3)]], // x = n_rows, y = hidden
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint r = tg.y;
  if (r >= dims.x) return;
  const uint hidden = dims.y;
  const device bfloat* src = SRC_BF16 + size_t(r) * hidden;
  device uchar* dst = DST_FP8 + size_t(r) * hidden;

  float local_max = 0.0f;
  for (uint c = tid; c < hidden; c += 256u) {
    float v = float(src[c]);
    if (isfinite(v)) local_max = max(local_max, fabs(v));
  }
  local_max = simd_max(local_max);
  threadgroup float sg_max[8];
  if (lane == 0u) sg_max[sg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float amax = 0.0f;
  if (sg == 0u) {
    float v = (lane < 8u) ? sg_max[lane] : 0.0f;
    amax = simd_max(v);
    if (lane == 0u) {
      sg_max[0] = amax;
      OUT_SCALES[r] = (amax > 1e-30f) ? (amax / 448.0f) : 1.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  amax = sg_max[0];
  const float inv_scale = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
  for (uint c = tid; c < hidden; c += 256u) {
    float v = float(src[c]);
    dst[c] = (amax > 1e-30f && isfinite(v)) ? fp8_wire_float_to_e4m3(v * inv_scale) : uchar(0u);
  }
}

// Exact weighted top-k combine after grouped down_proj (matches down_combine FMA order bit-for-bit).
// grid = (ceil(hidden / 256), n_rows, 1), TG = (256, 1, 1)
kernel void fp4_weighted_combine(
    const device bfloat* EOUT [[buffer(0)]],
    const device uint* IDS [[buffer(1)]],
    const device float* WTS [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant FusedArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (r >= a.n_rows || c >= a.hidden) return;
  const uint row_base = r * a.topk;
  float acc = 0.0f;
  for (uint tk = 0u; tk < a.topk; ++tk) {
    const uint raw = IDS[row_base + tk];
    if (raw >= a.e_start && raw < a.e_start + a.e_count) {
      const uint slot = row_base + tk;
      acc = fma(WTS[slot], float(EOUT[size_t(slot) * a.hidden + c]), acc);
    }
  }
  Y[size_t(r) * a.hidden + c] = bfloat(acc * a.scale_d);
}

// Exact FP32 weighted top-k combine after grouped down_proj (for lossless EP=2 TB5 RDMA/TCP reduction).
// grid = (ceil(hidden / 256), n_rows, 1), TG = (256, 1, 1)
kernel void fp4_weighted_combine_f32(
    const device bfloat* EOUT [[buffer(0)]],
    const device uint* IDS [[buffer(1)]],
    const device float* WTS [[buffer(2)]],
    device float* Y_F32 [[buffer(3)]],
    constant FusedArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (r >= a.n_rows || c >= a.hidden) return;
  const uint row_base = r * a.topk;
  float acc = 0.0f;
  for (uint tk = 0u; tk < a.topk; ++tk) {
    const uint raw = IDS[row_base + tk];
    if (raw >= a.e_start && raw < a.e_start + a.e_count) {
      const uint slot = row_base + tk;
      acc = fma(WTS[slot], float(EOUT[size_t(slot) * a.hidden + c]), acc);
    }
  }
  Y_F32[size_t(r) * a.hidden + c] = acc * a.scale_d;
}

// High-parallelism 2-stage per-expert RMSNorm + weighted combine (Amazon Ergo):
// Stage 1: compute per-slot rstd[slot] = rsqrt(mean(EOUT[slot, :]^2) + rms_eps) across all (n_rows * topk) slots.
// grid = (1, n_rows * topk, 1), TG = (256, 1, 1)
kernel void fp4_rmsnorm_slot_rstd(
    const device bfloat* EOUT [[buffer(0)]],
    const device uint* IDS [[buffer(1)]],
    device float* RSTD [[buffer(2)]],
    constant FusedArgs& a [[buffer(3)]],
    constant float& rms_eps [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint slot = tg.y;
  const uint raw = IDS[slot];
  if (raw < a.e_start || raw >= a.e_start + a.e_count) {
    if (tid == 0u) RSTD[slot] = 0.0f;
    return;
  }
  const uint H = a.hidden;
  const device bfloat* e_row = EOUT + size_t(slot) * H;
  float lsq = 0.0f;
  if ((H & 3u) == 0u) {
    for (uint c0 = tid * 4u; c0 < H; c0 += 1024u) {
      const bfloat4 bv = *(const device bfloat4*)(e_row + c0);
      const float4 fv = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
      lsq = fma(fv.x, fv.x, fma(fv.y, fv.y, fma(fv.z, fv.z, fma(fv.w, fv.w, lsq))));
    }
  } else {
    for (uint c = tid; c < H; c += 256u) {
      const float v = float(e_row[c]);
      lsq = fma(v, v, lsq);
    }
  }
  lsq = simd_sum(lsq);
  threadgroup float sg_sq[8];
  if (lane == 0u) sg_sq[sg] = lsq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
    if (lane == 0u) {
      RSTD[slot] = precise::rsqrt(tot / float(H) + rms_eps);
    }
  }
}

// Stage 2: barrier-free parallel apply scale + BF16 round + FP32 weighted combine.
// grid = (ceil(hidden / 256), n_rows, 1), TG = (256, 1, 1)
template <typename OutT>
inline void fp4_rmsnorm_apply_combine_impl(
    const device bfloat* EOUT,
    const device float* E_NORM,
    const device float* RSTD,
    const device uint* IDS,
    const device float* WTS,
    device OutT* Y,
    constant FusedArgs& a,
    uint2 gid) {
  const uint c = gid.x;
  const uint r = gid.y;
  if (r >= a.n_rows || c >= a.hidden) return;
  const uint H = a.hidden;
  const uint row_base = r * a.topk;
  float acc = 0.0f;
  for (uint tk = 0u; tk < a.topk; ++tk) {
    const uint slot = row_base + tk;
    const uint raw = IDS[slot];
    if (raw >= a.e_start && raw < a.e_start + a.e_count) {
      const uint local_e = raw - a.e_start;
      const float v = float(EOUT[size_t(slot) * H + c]);
      const float sc = E_NORM[size_t(local_e) * H + c];
      const float normed = float(bfloat(v * RSTD[slot] * sc));
      acc = fma(WTS[slot], normed, acc);
    }
  }
  Y[size_t(r) * H + c] = OutT(acc * a.scale_d);
}

kernel void fp4_rmsnorm_apply_combine(
    const device bfloat* EOUT [[buffer(0)]],
    const device float* E_NORM [[buffer(1)]],
    const device float* RSTD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant FusedArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  fp4_rmsnorm_apply_combine_impl<bfloat>(EOUT, E_NORM, RSTD, IDS, WTS, Y, a, gid);
}

kernel void fp4_rmsnorm_apply_combine_f32(
    const device bfloat* EOUT [[buffer(0)]],
    const device float* E_NORM [[buffer(1)]],
    const device float* RSTD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device float* Y_F32 [[buffer(5)]],
    constant FusedArgs& a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  fp4_rmsnorm_apply_combine_impl<float>(EOUT, E_NORM, RSTD, IDS, WTS, Y_F32, a, gid);
}

// Zero-compute raw DRAM bandwidth floor kernel shared by MXFP4, NVFP4, and MXFP8.
kernel void afd_mxfp4_mem_copy(
    const device uint4* W [[buffer(0)]],
    const device uint* UNIQ_IDS [[buffer(1)]],
    device uint* SINK [[buffer(2)]],
    constant uint& u4_per_expert [[buffer(3)]],
    constant uint& n_uniq [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint uidx = tg.y;
  if (uidx >= n_uniq) return;
  const uint eid = UNIQ_IDS[uidx];
  const uint chunks = 64u;
  const size_t chunk = (size_t(u4_per_expert) + chunks - 1u) / chunks;
  const size_t base = size_t(eid) * size_t(u4_per_expert) + size_t(tg.x) * chunk;
  const size_t end = min(size_t(eid + 1u) * size_t(u4_per_expert), base + chunk);
  uint4 acc = uint4(0u);
  for (size_t i = base + tid; i < end; i += 256u) acc ^= W[i];
  const uint v = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (v == 0xdeadbeefu) SINK[0] = v;
}

#endif // HYBRIDAFD_FP4_COMMON_METAL
