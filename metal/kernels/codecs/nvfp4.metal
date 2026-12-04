// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (NVFP4 E2M1 + FP8 E4M3 g16 + tensor scale codec traits for row-streaming decode skeleton)
#ifndef HYBRIDAFD_CODEC_NVFP4_METAL
#define HYBRIDAFD_CODEC_NVFP4_METAL

// Requires fp4_common.metal included by the root shader before this header.

// Exact OCP FP8 E4M3FN decode multiplied by 2^14 to undo mxfp4_dot8_bf4's 2^-14 factor.
inline float nvfp4_e4m3_scale_x16384(uchar c) {
  const uint mag = uint(c & 0x7Fu);
  if (mag == 0x7Fu) return NAN;
  const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
  return float(as_type<half>(hbits)) * 4194304.0f;
}

// Exact NVFP4 32-weight block-16 E4M3 FMA reusing the shared E2M1 nibble unpack.
inline float nvfp4_dot32_fma(const thread bfloat4 x[8], uint4 w4, uchar2 sc, float acc) {
  const float p0 = mxfp4_dot8_bf4(x[0], x[1], w4.x) + mxfp4_dot8_bf4(x[2], x[3], w4.y);
  const float p1 = mxfp4_dot8_bf4(x[4], x[5], w4.z) + mxfp4_dot8_bf4(x[6], x[7], w4.w);
  acc = fma(p0, nvfp4_e4m3_scale_x16384(sc.x), acc);
  return fma(p1, nvfp4_e4m3_scale_x16384(sc.y), acc);
}

struct Nvfp4ActVec {
  bfloat4 v[8];
};

struct Nvfp4Codec {
  static constant constexpr uint BYTES_PER_WEIGHT_X2 = 1u;
  static constant constexpr uint LANE_WIDTH = 32u;
  static constant constexpr uint GROUP_SIZE = 16u;
  static constant constexpr uint K_STEP = 1024u;
  static constant constexpr uint TG_X_BF4 = 256u;
  static constant constexpr uint W_SHIFT = 5u;
  static constant constexpr uint S_SHIFT = 5u;
  static constant constexpr uint LANE_S_SHIFT = 0u;
  static constant constexpr uint SCALE_ADDR = 0u; // row_group
  static constant constexpr uint SCALE_DTYPE_ID = 1u; // fp8_e4m3
  static constant constexpr bool HAS_BIAS = false;
  static constant constexpr bool HAS_TENSOR_SCALE = true;
  static constant constexpr uint DC_FUSED_MLP_MIN_RPS = 4u;
  static constant constexpr uint GU_PTRS_MLP_MIN_RPS = 4u;
  static constant constexpr uint DC_PTRS_MLP_MIN_RPS = 2u;
  static constant constexpr bool GU_PTRS_VEC_STORE = true;
  static constant constexpr bool DC_PTRS_VEC_STORE = true;

  using ActVec = Nvfp4ActVec;
  using ScaleT = uchar2;
  using BiasT = bfloat;

  static inline void load_act_dev(const device bfloat* p, thread ActVec& out) {
    load_bf16_32_bf4(p, out.v);
  }

  static inline void load_act_tg(const threadgroup bfloat4* p, thread ActVec& out) {
    load_bf16_32_tg(p, out.v);
  }

  static inline float dot_fma(const thread ActVec& x, uint4 w4, ScaleT sc, BiasT /*bias*/, float acc) {
    return nvfp4_dot32_fma(x.v, w4, sc, acc);
  }
};

#endif // HYBRIDAFD_CODEC_NVFP4_METAL
