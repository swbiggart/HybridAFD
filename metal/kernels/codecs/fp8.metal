// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (Block-128x128 FP8 E4M3FN + F32 scale codec traits for row-streaming decode skeleton)
#ifndef HYBRIDAFD_CODEC_FP8_METAL
#define HYBRIDAFD_CODEC_FP8_METAL

#define RS_CODEC_HAS_SCALE true
#define RS_CODEC_GU_FUSED_MLP true
#define RS_CODEC_SWIZZLE_TG_X true

#include <metal_stdlib>
using namespace metal;

// Exact OCP FP8 E4M3FN byte -> FP32 scaled by 2^-8 (exact for all 254 finite normal/subnormal codes).
// Multiplying the accumulated dot16 by (sc * 256.0f) restores the exact 2^8 factor with zero mantissa rounding.
inline float fp8_e4m3_to_f32_x2m8(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits));
}

inline float fp8_dot4_bf4_x2m8(bfloat4 v, uint u) {
  const uchar4 b = as_type<uchar4>(u);
  return fma(float(v.x), fp8_e4m3_to_f32_x2m8(b.x),
         fma(float(v.y), fp8_e4m3_to_f32_x2m8(b.y),
         fma(float(v.z), fp8_e4m3_to_f32_x2m8(b.z),
             float(v.w) * fp8_e4m3_to_f32_x2m8(b.w))));
}

inline float fp8_dot16_bf4_x2m8(const thread bfloat4 x[4], uint4 w4) {
  return (fp8_dot4_bf4_x2m8(x[0], w4.x) + fp8_dot4_bf4_x2m8(x[1], w4.y)) +
         (fp8_dot4_bf4_x2m8(x[2], w4.z) + fp8_dot4_bf4_x2m8(x[3], w4.w));
}

struct Fp8B128ActVec {
  bfloat4 v[4];
};

struct Fp8B128Codec {
  static constant constexpr uint BYTES_PER_WEIGHT_X2 = 2u;
  static constant constexpr uint LANE_WIDTH = 16u;
  static constant constexpr uint GROUP_SIZE = 128u;
  static constant constexpr uint K_STEP = 512u;
  static constant constexpr uint TG_X_BF4 = 128u;
  static constant constexpr uint W_SHIFT = 4u;
  static constant constexpr uint S_SHIFT = 7u;
  static constant constexpr uint LANE_S_SHIFT = 3u;
  static constant constexpr uint SCALE_ADDR = 1u; // block2d (128x128)
  static constant constexpr uint SCALE_DTYPE_ID = 3u; // f32_block
  static constant constexpr bool HAS_SCALE = true;
  static constant constexpr bool HAS_BIAS = false;
  static constant constexpr bool HAS_TENSOR_SCALE = false;
  static constant constexpr uint DC_FUSED_MLP_MIN_RPS = 4u;
  static constant constexpr uint GU_PTRS_MLP_MIN_RPS = 4u;
  static constant constexpr uint DC_PTRS_MLP_MIN_RPS = 2u;
  static constant constexpr bool GU_PTRS_VEC_STORE = true;
  static constant constexpr bool DC_PTRS_VEC_STORE = true;

  using ActVec = Fp8B128ActVec;
  using ScaleT = float;
  using BiasT = bfloat;

  static inline void load_act_dev(const device bfloat* p, thread ActVec& out) {
    out.v[0] = *(const device bfloat4*)(p + 0u);
    out.v[1] = *(const device bfloat4*)(p + 4u);
    out.v[2] = *(const device bfloat4*)(p + 8u);
    out.v[3] = *(const device bfloat4*)(p + 12u);
  }

  static inline void load_act_tg(const threadgroup bfloat4* p, thread ActVec& out) {
    out.v[0] = p[0];
    out.v[1] = p[1];
    out.v[2] = p[2];
    out.v[3] = p[3];
  }

  static inline float dot_fma(const thread ActVec& x, uint4 w4, ScaleT sc, BiasT /*bias*/, float acc) {
    return fma(fp8_dot16_bf4_x2m8(x.v, w4), sc * 256.0f, acc);
  }
};

#endif // HYBRIDAFD_CODEC_FP8_METAL
