// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (MXFP8 E4M3FN + UE8M0 g32 codec traits for row-streaming decode skeleton)
#ifndef HYBRIDAFD_CODEC_MXFP8_METAL
#define HYBRIDAFD_CODEC_MXFP8_METAL

#define RS_CODEC_HAS_SCALE true
#define RS_CODEC_GU_FUSED_MLP true
#define RS_CODEC_SWIZZLE_TG_X false

#include <metal_stdlib>
using namespace metal;

// Exact OCP FP8 E4M3FN byte -> FP32 scaled by 2^-8 (exact for all 254 finite normal/subnormal codes).
inline float mxfp8_e4m3_to_f32_x2m8(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits));
}

inline float mxfp8_dot4_bf4_x2m8(bfloat4 v, uint u) {
  const uchar4 b = as_type<uchar4>(u);
  return fma(float(v.x), mxfp8_e4m3_to_f32_x2m8(b.x),
         fma(float(v.y), mxfp8_e4m3_to_f32_x2m8(b.y),
         fma(float(v.z), mxfp8_e4m3_to_f32_x2m8(b.z),
             float(v.w) * mxfp8_e4m3_to_f32_x2m8(b.w))));
}

inline float mxfp8_dot16_bf4_x2m8(const thread bfloat4 x[4], uint4 w4) {
  return (mxfp8_dot4_bf4_x2m8(x[0], w4.x) + mxfp8_dot4_bf4_x2m8(x[1], w4.y)) +
         (mxfp8_dot4_bf4_x2m8(x[2], w4.z) + mxfp8_dot4_bf4_x2m8(x[3], w4.w));
}

// Exact UE8M0 block-32 scale multiply-add undoing the 2^-8 factor of mxfp8_dot16_bf4_x2m8.
// Exact on Apple GPU FTZ hardware for all normal UE8M0 scale codes e in [10, 254] (e == 255 -> NAN);
// codes e in [0, 9] produce FP32 subnormals that Apple GPU FTZ flushes to zero.
//   e in [10, 246]: (e + 8) in [18, 254] -> normal FP32 2^(e - 119); p * 2^(e - 119) = true * 2^(e - 127)
//   e in [247, 254]: (p * 256.0f) * 2^(e - 127)
//   e == 255: NAN
inline float mxfp8_scaled_fma(float p, uchar e, float acc) {
  if (e < 247u) return fma(p, as_type<float>((uint(e) + 8u) << 23), acc);
  if (e == 255u) return NAN;
  return fma(p * 256.0f, as_type<float>(uint(e) << 23), acc);
}

struct Mxfp8ActVec {
  bfloat4 v[4];
};

struct Mxfp8Codec {
  static constant constexpr uint BYTES_PER_WEIGHT_X2 = 2u;
  static constant constexpr uint LANE_WIDTH = 16u;
  static constant constexpr uint GROUP_SIZE = 32u;
  static constant constexpr uint K_STEP = 512u;
  static constant constexpr uint TG_X_BF4 = 128u;
  static constant constexpr uint W_SHIFT = 4u;
  static constant constexpr uint S_SHIFT = 5u;
  static constant constexpr uint LANE_S_SHIFT = 1u;
  static constant constexpr uint SCALE_ADDR = 0u;    // row_group (1D UE8M0 per 32 weights)
  static constant constexpr uint SCALE_DTYPE_ID = 0u; // ue8m0
  static constant constexpr bool HAS_SCALE = true;
  static constant constexpr bool HAS_BIAS = false;
  static constant constexpr bool HAS_TENSOR_SCALE = false;
  static constant constexpr uint DC_FUSED_MLP_MIN_RPS = 4u;
  static constant constexpr uint GU_PTRS_MLP_MIN_RPS = 4u;
  static constant constexpr uint DC_PTRS_MLP_MIN_RPS = 2u;
  static constant constexpr bool GU_PTRS_VEC_STORE = true;
  static constant constexpr bool DC_PTRS_VEC_STORE = true;

  using ActVec = Mxfp8ActVec;
  using ScaleT = uchar;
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
    return mxfp8_scaled_fma(mxfp8_dot16_bf4_x2m8(x.v, w4), sc, acc);
  }
};

#endif // HYBRIDAFD_CODEC_MXFP8_METAL
