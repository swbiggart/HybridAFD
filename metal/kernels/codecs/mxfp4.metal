// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (MXFP4 E2M1 + UE8M0 g32 codec traits for row-streaming decode skeleton)
#ifndef HYBRIDAFD_CODEC_MXFP4_METAL
#define HYBRIDAFD_CODEC_MXFP4_METAL

// Requires fp4_common.metal included by the root shader before this header.

inline float mxfp4_scaled_fma(float p, uchar e, float acc) {
  if (e - 1u < 240u) return fma(p, as_type<float>((uint(e) + 14u) << 23), acc);
  if (e == 255u) return NAN;
  const int d = int(e) - 127, d1 = d / 2;
  return fma(p * 16384.0f * as_type<float>(uint(d1 + 127) << 23),
             as_type<float>(uint(d - d1 + 127) << 23), acc);
}

struct Mxfp4ActVec {
  bfloat4 v[8];
};

struct Mxfp4Codec {
  static constant constexpr uint BYTES_PER_WEIGHT_X2 = 1u;
  static constant constexpr uint LANE_WIDTH = 32u;
  static constant constexpr uint GROUP_SIZE = 32u;
  static constant constexpr uint K_STEP = 1024u;
  static constant constexpr uint TG_X_BF4 = 256u;
  static constant constexpr uint W_SHIFT = 5u;
  static constant constexpr uint S_SHIFT = 5u;
  static constant constexpr uint LANE_S_SHIFT = 0u;
  static constant constexpr uint SCALE_ADDR = 0u; // row_group
  static constant constexpr uint SCALE_DTYPE_ID = 0u; // ue8m0
  static constant constexpr bool HAS_BIAS = false;
  static constant constexpr bool HAS_TENSOR_SCALE = false;
  static constant constexpr uint DC_FUSED_MLP_MIN_RPS = 4u;
  static constant constexpr uint GU_PTRS_MLP_MIN_RPS = 99u;
  static constant constexpr uint DC_PTRS_MLP_MIN_RPS = 99u;
  static constant constexpr bool GU_PTRS_VEC_STORE = false;
  static constant constexpr bool DC_PTRS_VEC_STORE = false;

  using ActVec = Mxfp4ActVec;
  using ScaleT = uchar;
  using BiasT = bfloat;

  static inline void load_act_dev(const device bfloat* p, thread ActVec& out) {
    load_bf16_32_bf4(p, out.v);
  }

  static inline void load_act_tg(const threadgroup bfloat4* p, thread ActVec& out) {
    load_bf16_32_tg(p, out.v);
  }

  static inline float dot_fma(const thread ActVec& x, uint4 w4, ScaleT sc, BiasT /*bias*/, float acc) {
    return mxfp4_scaled_fma(mxfp4_dot32_bf4(x.v, w4), sc, acc);
  }
};

#endif // HYBRIDAFD_CODEC_MXFP4_METAL
