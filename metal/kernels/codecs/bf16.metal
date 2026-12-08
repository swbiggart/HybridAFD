// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (Native unquantized BF16 codec traits for row-streaming decode skeleton)
#ifndef HYBRIDAFD_CODEC_BF16_METAL
#define HYBRIDAFD_CODEC_BF16_METAL

#define RS_CODEC_HAS_SCALE false
#define RS_CODEC_GU_FUSED_MLP true
#define RS_CODEC_SWIZZLE_TG_X true

#include <metal_stdlib>
using namespace metal;

inline float bf16_dot4(bfloat4 x, bfloat4 w) {
  return fma(float(x.x), float(w.x),
         fma(float(x.y), float(w.y),
         fma(float(x.z), float(w.z),
             float(x.w) * float(w.w))));
}

inline float bf16_dot8_u4(const thread bfloat4 x[2], uint4 w4) {
  const bfloat4 w0 = as_type<bfloat4>(w4.xy);
  const bfloat4 w1 = as_type<bfloat4>(w4.zw);
  return bf16_dot4(x[0], w0) + bf16_dot4(x[1], w1);
}

struct Bf16ActVec {
  bfloat4 v[2];
};

struct Bf16Codec {
  static constant constexpr uint BYTES_PER_WEIGHT_X2 = 4u;
  static constant constexpr uint LANE_WIDTH = 8u;
  static constant constexpr uint GROUP_SIZE = 8u;
  static constant constexpr uint K_STEP = 256u;
  static constant constexpr uint TG_X_BF4 = 64u;
  static constant constexpr uint W_SHIFT = 3u;
  static constant constexpr uint S_SHIFT = 3u;
  static constant constexpr uint LANE_S_SHIFT = 0u;
  static constant constexpr uint SCALE_ADDR = 0u; // none
  static constant constexpr uint SCALE_DTYPE_ID = 4u; // none
  static constant constexpr bool HAS_SCALE = false;
  static constant constexpr bool HAS_BIAS = false;
  static constant constexpr bool HAS_TENSOR_SCALE = false;
  static constant constexpr uint DC_FUSED_MLP_MIN_RPS = 4u;
  static constant constexpr uint GU_PTRS_MLP_MIN_RPS = 4u;
  static constant constexpr uint DC_PTRS_MLP_MIN_RPS = 2u;
  static constant constexpr bool GU_PTRS_VEC_STORE = true;
  static constant constexpr bool DC_PTRS_VEC_STORE = true;

  using ActVec = Bf16ActVec;
  using ScaleT = float;
  using BiasT = bfloat;

  static inline void load_act_dev(const device bfloat* p, thread ActVec& out) {
    out.v[0] = *(const device bfloat4*)(p + 0u);
    out.v[1] = *(const device bfloat4*)(p + 4u);
  }

  static inline void load_act_tg(const threadgroup bfloat4* p, thread ActVec& out) {
    out.v[0] = p[0];
    out.v[1] = p[1];
  }

  static inline float dot_fma(const thread ActVec& x, uint4 w4, ScaleT /*sc*/, BiasT /*bias*/, float acc) {
    return acc + bf16_dot8_u4(x.v, w4);
  }
};

#endif // HYBRIDAFD_CODEC_BF16_METAL
