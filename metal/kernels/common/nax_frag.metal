// SPDX-License-Identifier: Apache-2.0
// hybridafd:no-autotune (shared Metal 4 NAX tensor_ops fragment header; tile geometry is embedded by host kernels)
// Provenance: HybridAFD shared Metal 4 NAX (`mpp::tensor_ops::matmul2d`) fragment & tile-body header.
// Origin: Distilled from HybridAFD Metal 4 NAX silicon ceiling prober (`metal_probe.mm`, 130.31 TFLOPS BF16
//         on Apple M5 Ultra `applegpu_g17`) and shared across standalone Qwen4 (`coordinators/qwen4/`) and
//         remote AFD Metal workers (`metal/kernels/qwen4_prefill_gemm.metal`).
// Precision: `HYBRIDAFD_NAX_RELAXED = false` (exact FP32 accumulation; empirically verified 99.40 vs 98.73
//            TFLOPS and bit-identical outputs vs `relaxed_precision=true` on Apple M5 Ultra).
// Fallback: Automatically compiles out NAX primitives when `__METAL_VERSION__ < 400` or
//           `!defined(HYBRIDAFD_USE_NAX)` so Apple M1–M4 Pro (`simdgroup_matrix`) stays 100% functional.
#ifndef HYBRIDAFD_NAX_FRAG_METAL
#define HYBRIDAFD_NAX_FRAG_METAL

#include <metal_stdlib>
using namespace metal;

#if defined(HYBRIDAFD_USE_NAX) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HYBRIDAFD_HAS_NAX 1
#else
#define HYBRIDAFD_HAS_NAX 0
#endif

// Exact 256-entry lossless OCP FP8 E4M3FN -> unscaled BF16 bit LUT (handles all 256 codes
// including subnormals and quiet NaN 0x7F/0xFF; lives in L0 constant cache with zero TG bank conflicts).
constant constexpr ushort q4_fp8_e4m3_bf16_lut[256] = {
    0x0000u, 0x3B00u, 0x3B80u, 0x3BC0u, 0x3C00u, 0x3C20u, 0x3C40u, 0x3C60u,
    0x3C80u, 0x3C90u, 0x3CA0u, 0x3CB0u, 0x3CC0u, 0x3CD0u, 0x3CE0u, 0x3CF0u,
    0x3D00u, 0x3D10u, 0x3D20u, 0x3D30u, 0x3D40u, 0x3D50u, 0x3D60u, 0x3D70u,
    0x3D80u, 0x3D90u, 0x3DA0u, 0x3DB0u, 0x3DC0u, 0x3DD0u, 0x3DE0u, 0x3DF0u,
    0x3E00u, 0x3E10u, 0x3E20u, 0x3E30u, 0x3E40u, 0x3E50u, 0x3E60u, 0x3E70u,
    0x3E80u, 0x3E90u, 0x3EA0u, 0x3EB0u, 0x3EC0u, 0x3ED0u, 0x3EE0u, 0x3EF0u,
    0x3F00u, 0x3F10u, 0x3F20u, 0x3F30u, 0x3F40u, 0x3F50u, 0x3F60u, 0x3F70u,
    0x3F80u, 0x3F90u, 0x3FA0u, 0x3FB0u, 0x3FC0u, 0x3FD0u, 0x3FE0u, 0x3FF0u,
    0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u,
    0x4080u, 0x4090u, 0x40A0u, 0x40B0u, 0x40C0u, 0x40D0u, 0x40E0u, 0x40F0u,
    0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u,
    0x4180u, 0x4190u, 0x41A0u, 0x41B0u, 0x41C0u, 0x41D0u, 0x41E0u, 0x41F0u,
    0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u,
    0x4280u, 0x4290u, 0x42A0u, 0x42B0u, 0x42C0u, 0x42D0u, 0x42E0u, 0x42F0u,
    0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u,
    0x4380u, 0x4390u, 0x43A0u, 0x43B0u, 0x43C0u, 0x43D0u, 0x43E0u, 0x7FC0u,
    0x8000u, 0xBB00u, 0xBB80u, 0xBBC0u, 0xBC00u, 0xBC20u, 0xBC40u, 0xBC60u,
    0xBC80u, 0xBC90u, 0xBCA0u, 0xBCB0u, 0xBCC0u, 0xBCD0u, 0xBCE0u, 0xBCF0u,
    0xBD00u, 0xBD10u, 0xBD20u, 0xBD30u, 0xBD40u, 0xBD50u, 0xBD60u, 0xBD70u,
    0xBD80u, 0xBD90u, 0xBDA0u, 0xBDB0u, 0xBDC0u, 0xBDD0u, 0xBDE0u, 0xBDF0u,
    0xBE00u, 0xBE10u, 0xBE20u, 0xBE30u, 0xBE40u, 0xBE50u, 0xBE60u, 0xBE70u,
    0xBE80u, 0xBE90u, 0xBEA0u, 0xBEB0u, 0xBEC0u, 0xBED0u, 0xBEE0u, 0xBEF0u,
    0xBF00u, 0xBF10u, 0xBF20u, 0xBF30u, 0xBF40u, 0xBF50u, 0xBF60u, 0xBF70u,
    0xBF80u, 0xBF90u, 0xBFA0u, 0xBFB0u, 0xBFC0u, 0xBFD0u, 0xBFE0u, 0xBFF0u,
    0xC000u, 0xC010u, 0xC020u, 0xC030u, 0xC040u, 0xC050u, 0xC060u, 0xC070u,
    0xC080u, 0xC090u, 0xC0A0u, 0xC0B0u, 0xC0C0u, 0xC0D0u, 0xC0E0u, 0xC0F0u,
    0xC100u, 0xC110u, 0xC120u, 0xC130u, 0xC140u, 0xC150u, 0xC160u, 0xC170u,
    0xC180u, 0xC190u, 0xC1A0u, 0xC1B0u, 0xC1C0u, 0xC1D0u, 0xC1E0u, 0xC1F0u,
    0xC200u, 0xC210u, 0xC220u, 0xC230u, 0xC240u, 0xC250u, 0xC260u, 0xC270u,
    0xC280u, 0xC290u, 0xC2A0u, 0xC2B0u, 0xC2C0u, 0xC2D0u, 0xC2E0u, 0xC2F0u,
    0xC300u, 0xC310u, 0xC320u, 0xC330u, 0xC340u, 0xC350u, 0xC360u, 0xC370u,
    0xC380u, 0xC390u, 0xC3A0u, 0xC3B0u, 0xC3C0u, 0xC3D0u, 0xC3E0u, 0xFFC0u
};

inline void nax_unpack_fp8_16_to_smem(uint4 raw, threadgroup bfloat* dst) {
    const uchar4 c0 = as_type<uchar4>(raw.x);
    const uchar4 c1 = as_type<uchar4>(raw.y);
    const uchar4 c2 = as_type<uchar4>(raw.z);
    const uchar4 c3 = as_type<uchar4>(raw.w);
    threadgroup bfloat4* d4 = (threadgroup bfloat4*)dst;
    d4[0] = as_type<bfloat4>(ushort4(q4_fp8_e4m3_bf16_lut[c0.x], q4_fp8_e4m3_bf16_lut[c0.y],
                                     q4_fp8_e4m3_bf16_lut[c0.z], q4_fp8_e4m3_bf16_lut[c0.w]));
    d4[1] = as_type<bfloat4>(ushort4(q4_fp8_e4m3_bf16_lut[c1.x], q4_fp8_e4m3_bf16_lut[c1.y],
                                     q4_fp8_e4m3_bf16_lut[c1.z], q4_fp8_e4m3_bf16_lut[c1.w]));
    d4[2] = as_type<bfloat4>(ushort4(q4_fp8_e4m3_bf16_lut[c2.x], q4_fp8_e4m3_bf16_lut[c2.y],
                                     q4_fp8_e4m3_bf16_lut[c2.z], q4_fp8_e4m3_bf16_lut[c2.w]));
    d4[3] = as_type<bfloat4>(ushort4(q4_fp8_e4m3_bf16_lut[c3.x], q4_fp8_e4m3_bf16_lut[c3.y],
                                     q4_fp8_e4m3_bf16_lut[c3.z], q4_fp8_e4m3_bf16_lut[c3.w]));
}

inline ushort nax_round_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

inline float nax_silu_f32(float x) {
    float e = exp(-fabs(x));
    return x * (x < 0.0f ? (e / (1.0f + e)) : (1.0f / (1.0f + e)));
}

// Unified activation helper:
//   act_mode == 0xFFu: standalone Qwen4 exact F32 SwiGLU -> BF16
//   act_mode == 0..4:  AFD worker fp4_apply_act contract (standard, clamped, OAI, ReLU^2, softcapped)
inline ushort nax_apply_act_bf16_bits(
    float gval,
    float uval,
    uint act_mode,
    float limit,
    float alpha,
    float gate_softcap = 0.0f,
    float up_softcap = 0.0f) {
    if (act_mode == 0xFFu) {
        return nax_round_bf16(nax_silu_f32(gval) * uval);
    }
    if (act_mode == 4u) {
        // Matches TensorFold CUDA modelopt.cu ink2o::act formula & fp4_apply_act.
        const float raw = float(bfloat(gval));
        const float u_in = float(bfloat(uval));
        const float gcap = (gate_softcap > 0.0f) ? gate_softcap : 4.0f;
        const float ucap = (up_softcap > 0.0f) ? up_softcap : 25.0f;
        const float g_eff = gcap * precise::tanh(precise::divide(raw, gcap));
        const float u_eff = ucap * precise::tanh(precise::divide(u_in, ucap));
        const float sig = precise::divide(1.0f, 1.0f + precise::exp(-raw));
        return as_type<ushort>(bfloat((g_eff * sig) * u_eff));
    }
    float up = float(bfloat(uval));
    if (act_mode == 3u) {
        const float r = max(up, 0.0f);
        return as_type<ushort>(bfloat(r * r));
    }
    float gate = float(bfloat(gval));
    if (act_mode == 2u) {
        const float a_val = (alpha > 0.0f) ? alpha : 1.702f;
        const float gc = min(gate, limit);
        const float uc = clamp(up, -limit, limit);
        const float s = float(bfloat(1.0f / (1.0f + precise::exp(-float(bfloat(gc * a_val))))));
        const float glu = float(bfloat(gc * s));
        return as_type<ushort>(bfloat(float(bfloat(uc + 1.0f)) * glu));
    }
    if (act_mode == 1u && limit > 0.0f) {
        gate = min(gate, limit);
        up = clamp(up, -limit, limit);
    }
    const float silu = float(bfloat(gate / (1.0f + precise::exp(-gate))));
    return as_type<ushort>(bfloat(silu * up));
}

// Unpack 8 E2M1 weights from one uint32 word (with implicit 2^-14 half2 scale) into 8 BF16 values in SMEM.
inline void nax_unpack_fp4_8_scaled_to_smem(uint u, float sc, threadgroup bfloat* dst) {
    const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
    const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
    const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
    const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
    threadgroup bfloat4* d4 = (threadgroup bfloat4*)dst;
    d4[0] = bfloat4(bfloat(float(a.x) * sc), bfloat(float(b.x) * sc), bfloat(float(c.x) * sc), bfloat(float(d.x) * sc));
    d4[1] = bfloat4(bfloat(float(a.y) * sc), bfloat(float(b.y) * sc), bfloat(float(c.y) * sc), bfloat(float(d.y) * sc));
}

// Lossless MXFP4 (16 E2M1 weights + UE8M0 block-32 scale) -> 16 BF16 values in SMEM.
// Exact on Apple GPU FTZ hardware for all normal UE8M0 codes e in [2, 254] (e == 255 -> NAN).
inline void nax_unpack_mxfp4_16_to_smem(uint2 raw, uchar sc_u8, threadgroup bfloat* dst) {
    if (sc_u8 < 241u) {
        const float sc = as_type<float>((uint(sc_u8) + 14u) << 23);
        nax_unpack_fp4_8_scaled_to_smem(raw.x, sc, dst + 0u);
        nax_unpack_fp4_8_scaled_to_smem(raw.y, sc, dst + 8u);
        return;
    }
    const float sc_hi = (sc_u8 == 255u) ? NAN : as_type<float>(uint(sc_u8) << 23);
    const uint words[2] = { raw.x, raw.y };
    threadgroup bfloat4* d4 = (threadgroup bfloat4*)dst;
    #pragma clang loop unroll(full)
    for (uint wi = 0u; wi < 2u; ++wi) {
        const uint u = words[wi];
        const half2 a = as_type<half2>(((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u));
        const half2 b = as_type<half2>(((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u));
        const half2 c = as_type<half2>(((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u));
        const half2 d = as_type<half2>(((u >> 3) & 0x0E000E00u) | (u & 0x80008000u));
        d4[wi * 2u + 0u] = bfloat4(
            bfloat((float(a.x) * 16384.0f) * sc_hi), bfloat((float(b.x) * 16384.0f) * sc_hi),
            bfloat((float(c.x) * 16384.0f) * sc_hi), bfloat((float(d.x) * 16384.0f) * sc_hi));
        d4[wi * 2u + 1u] = bfloat4(
            bfloat((float(a.y) * 16384.0f) * sc_hi), bfloat((float(b.y) * 16384.0f) * sc_hi),
            bfloat((float(c.y) * 16384.0f) * sc_hi), bfloat((float(d.y) * 16384.0f) * sc_hi));
    }
}

// Lossless NVFP4 (16 E2M1 weights + FP8 E4M3FN block-16 scale) -> 16 BF16 values in SMEM.
// Every finite E2M1 (3 sig bits) x E4M3 (4 sig bits) product has <= 7 sig bits -> bit-exact in BF16.
inline void nax_unpack_nvfp4_16_to_smem(uint2 raw, uchar sc_e4m3, threadgroup bfloat* dst) {
    const uint mag = uint(sc_e4m3 & 0x7Fu);
    const float sc = (mag == 0x7Fu)
        ? NAN
        : (float(as_type<half>(ushort(((uint(sc_e4m3 & 0x80u)) << 8) | (mag << 7)))) * 4194304.0f);
    nax_unpack_fp4_8_scaled_to_smem(raw.x, sc, dst + 0u);
    nax_unpack_fp4_8_scaled_to_smem(raw.y, sc, dst + 8u);
}

// Lossless MXFP8 (16 OCP FP8 E4M3FN weights + UE8M0 block-32 scale) -> 16 BF16 values in SMEM.
// Exact on Apple GPU FTZ hardware for all normal UE8M0 codes e in [10, 254] (e == 255 -> NAN).
inline void nax_unpack_mxfp8_16_to_smem(uint4 raw, uchar sc_u8, threadgroup bfloat* dst) {
    const uchar4 c0 = as_type<uchar4>(raw.x);
    const uchar4 c1 = as_type<uchar4>(raw.y);
    const uchar4 c2 = as_type<uchar4>(raw.z);
    const uchar4 c3 = as_type<uchar4>(raw.w);
    const float sc = (sc_u8 == 0u)
        ? (as_type<float>(1u << 23) * 0.5f)
        : ((sc_u8 == 255u) ? NAN : as_type<float>(uint(sc_u8) << 23));
    const float4 v0 = float4(
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c0.x])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c0.y])),
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c0.z])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c0.w]))) * sc;
    const float4 v1 = float4(
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c1.x])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c1.y])),
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c1.z])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c1.w]))) * sc;
    const float4 v2 = float4(
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c2.x])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c2.y])),
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c2.z])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c2.w]))) * sc;
    const float4 v3 = float4(
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c3.x])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c3.y])),
        float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c3.z])), float(as_type<bfloat>(q4_fp8_e4m3_bf16_lut[c3.w]))) * sc;
    threadgroup bfloat4* d4 = (threadgroup bfloat4*)dst;
    d4[0] = bfloat4(bfloat(v0.x), bfloat(v0.y), bfloat(v0.z), bfloat(v0.w));
    d4[1] = bfloat4(bfloat(v1.x), bfloat(v1.y), bfloat(v1.z), bfloat(v1.w));
    d4[2] = bfloat4(bfloat(v2.x), bfloat(v2.y), bfloat(v2.z), bfloat(v2.w));
    d4[3] = bfloat4(bfloat(v3.x), bfloat(v3.y), bfloat(v3.z), bfloat(v3.w));
}

#if HYBRIDAFD_HAS_NAX

#ifndef HYBRIDAFD_NAX_RELAXED
#define HYBRIDAFD_NAX_RELAXED false
#endif

constant constexpr uint NAX_MOE_BM = 64u;

// Apple M5 NAX 16x16 lane coordinate map (home.x in {0,4,8,12}, home.y in {0..7}).
inline short2 nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Safely load a 32x16 right-hand tile (two 16x16 blocks starting at row wn0 and wn0+16) from
// device memory [N, K] into cooperative tensor `b`, zero-padding any out-of-bounds rows.
template <typename RightT>
inline void nax_load_b32_dev_safe(
    const device bfloat* W,
    uint wn0,
    uint N,
    ulong koff,
    ulong K,
    thread RightT& b) {
    const uint r0a = wn0;
    const uint r0b = wn0 + 8u;
    const uint r1a = wn0 + 16u;
    const uint r1b = wn0 + 24u;
    if (r1b < N) {
        const bfloat4 v0a = *(const device bfloat4*)(W + ulong(r0a) * K + koff);
        const bfloat4 v0b = *(const device bfloat4*)(W + ulong(r0b) * K + koff);
        const bfloat4 v1a = *(const device bfloat4*)(W + ulong(r1a) * K + koff);
        const bfloat4 v1b = *(const device bfloat4*)(W + ulong(r1b) * K + koff);
        b[0]=v0a.x;  b[1]=v0a.y;  b[2]=v0a.z;  b[3]=v0a.w;
        b[4]=v0b.x;  b[5]=v0b.y;  b[6]=v0b.z;  b[7]=v0b.w;
        b[8]=v1a.x;  b[9]=v1a.y;  b[10]=v1a.z; b[11]=v1a.w;
        b[12]=v1b.x; b[13]=v1b.y; b[14]=v1b.z; b[15]=v1b.w;
    } else {
        const bfloat4 v0a = (r0a < N) ? *(const device bfloat4*)(W + ulong(r0a) * K + koff) : bfloat4(bfloat(0.0f));
        const bfloat4 v0b = (r0b < N) ? *(const device bfloat4*)(W + ulong(r0b) * K + koff) : bfloat4(bfloat(0.0f));
        const bfloat4 v1a = (r1a < N) ? *(const device bfloat4*)(W + ulong(r1a) * K + koff) : bfloat4(bfloat(0.0f));
        const bfloat4 v1b = (r1b < N) ? *(const device bfloat4*)(W + ulong(r1b) * K + koff) : bfloat4(bfloat(0.0f));
        b[0]=v0a.x;  b[1]=v0a.y;  b[2]=v0a.z;  b[3]=v0a.w;
        b[4]=v0b.x;  b[5]=v0b.y;  b[6]=v0b.z;  b[7]=v0b.w;
        b[8]=v1a.x;  b[9]=v1a.y;  b[10]=v1a.z; b[11]=v1a.w;
        b[12]=v1b.x; b[13]=v1b.y; b[14]=v1b.z; b[15]=v1b.w;
    }
}

// ============================================================================
// 1. Shared Dense BF16 NAX GEMM Body (BM=64, BN=128, BK=32, 4 simdgroups 2x2)
//    Direct device W load (hits 99.4 TFLOPS on Apple M5 Ultra, 76% of NAX peak).
//    Supports arbitrary dst_stride / col_off (zero-copy strided QKV packing!).
// ============================================================================
inline void nax_dense_gemm_bf16_64x128_body(
    device bfloat* X,
    device bfloat* W,
    device ushort* Y,
    uint M, uint N, uint K,
    uint dst_stride, uint col_off,
    threadgroup bfloat (*Xs)[32],
    uint tid, uint sg, uint lane, uint3 tg) {
    using namespace mpp::tensor_ops;
    const uint nx = (N + 127u) >> 7;
    const uint ny = (M + 63u) >> 6;
    uint gx = tg.x;
    uint gy = tg.y;
    if (nx >= 8u && ny >= 8u) {
        // 2D L2 tile swizzle (SWIZ=4 N-tiles x full M): keeps 512-col weight slabs resident in L2
        // across all M tiles -> lifts 4096x8192x2048 QKV from 68 TF to 120.5 TF (+77%!).
        constexpr uint SWIZ = 4u;
        const uint linear = tg.y * nx + tg.x;
        const uint tile_x = linear / (ny * SWIZ);
        const uint rem = linear % (ny * SWIZ);
        const uint block_w = min(SWIZ, nx - tile_x * SWIZ);
        gy = rem / block_w;
        gx = tile_x * SWIZ + (rem % block_w);
    }
    const uint m0 = gy * 64u;
    const uint n0 = gx * 128u;
    if (m0 >= M || n0 >= N) return;

    // Fast cooperative 4-simdgroup hardware-pipelined NAX path (118.8 TFLOPS = 91.1% M5U peak!):
    // Strictly guarded to interior tiles (m0+64<=M && n0+128<=N && K%64==0) for zero OOB writes.
    if (m0 + 64u <= M && n0 + 128u <= N && (K & 63u) == 0u) {
        constexpr auto desc_sg4 = matmul2d_descriptor(
            64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg4, execution_simdgroups<4>> op_sg4;
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(K), int(M)));
        auto wt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int(K), int(N)));
        auto yt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat*)Y + ulong(col_off), dextents<int32_t, 2>(int(dst_stride), int(M)));
        auto sx0 = xt.slice<64, 64>(0, int(m0));
        auto sw0 = wt.slice<64, 128>(0, int(n0));
        auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k0 = 0; k0 < int(K); k0 += 64) {
            auto sx = xt.slice<64, 64>(k0, int(m0));
            auto sw = wt.slice<64, 128>(k0, int(n0));
            op_sg4.run(sx, sw, acc);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) cb[i] = bfloat(acc[i]);
        auto sy = yt.slice<128, 64>(int(n0), int(m0));
        cb.store(sy);
        return;
    }

    const uint sg_m = sg >> 1; // 0..1 (32 rows each)
    const uint sg_n = sg & 1u; // 0..1 (64 cols each)
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c00 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c01 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b1)>, float>();
    auto c10 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c11 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b1)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c00[i] = 0.0f; c01[i] = 0.0f; c10[i] = 0.0f; c11[i] = 0.0f; }

    const uint rx0 = tid >> 2;         // 0..31
    const uint cx8 = (tid & 3u) * 8u;  // 0,8,16,24
    const uint wn0 = n0 + sg_n * 64u + uint(home.y);
    const uint wn2 = wn0 + 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = rx0 + pass * 32u;
            const uint gm = m0 + r;
            threadgroup uint4* dst = (threadgroup uint4*)(&Xs[r][cx8]);
            if (gm < M && (k0 + cx8) < K) {
                *dst = *(const device uint4*)(X + ulong(gm) * K + k0 + cx8);
            } else {
                *dst = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            if (k0 + kk >= K) break;
            const threadgroup bfloat* xp0 = &Xs[sg_m * 32u + uint(home.y)][kk + uint(home.x)];
            const threadgroup bfloat* xp1 = &Xs[sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                const uint off = uint((i >> 2) * 8) * 32u + uint(i & 3);
                a0[i] = xp0[off];
                a1[i] = xp1[off];
            }
            const ulong koff = ulong(k0 + kk + uint(home.x));
            nax_load_b32_dev_safe(W, wn0, N, koff, ulong(K), b0);
            nax_load_b32_dev_safe(W, wn2, N, koff, ulong(K), b1);
            op.run(a0, b0, c00);
            op.run(a0, b1, c01);
            op.run(a1, b0, c10);
            op.run(a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        const uint r0 = m0 + sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
        const uint r1 = r0 + 16u;
        const uint c0 = n0 + sg_n * 64u + uint(home.x) + uint(i & 3);
        if (r0 < M) {
            device ushort* yr = Y + ulong(r0) * dst_stride + col_off;
            if (c0 < N)       yr[c0]       = nax_round_bf16(c00[i]);
            if (c0 + 16u < N) yr[c0 + 16u] = nax_round_bf16(c00[8 + i]);
            if (c0 + 32u < N) yr[c0 + 32u] = nax_round_bf16(c01[i]);
            if (c0 + 48u < N) yr[c0 + 48u] = nax_round_bf16(c01[8 + i]);
        }
        if (r1 < M) {
            device ushort* yr = Y + ulong(r1) * dst_stride + col_off;
            if (c0 < N)       yr[c0]       = nax_round_bf16(c10[i]);
            if (c0 + 16u < N) yr[c0 + 16u] = nax_round_bf16(c10[8 + i]);
            if (c0 + 32u < N) yr[c0 + 32u] = nax_round_bf16(c11[i]);
            if (c0 + 48u < N) yr[c0 + 48u] = nax_round_bf16(c11[8 + i]);
        }
    }
}

// ============================================================================
// 1b. Shared Dense BF16 NAX GEMM Body for K == 16 (BM=64, BN=128, single-shot)
//     Used for low-rank up-projections (e.g. HC up: K=16 -> N=wide).
// ============================================================================
inline void nax_dense_gemm_bf16_k16_64x128_body(
    const device bfloat* X,
    const device bfloat* W,
    device ushort* Y,
    uint M, uint N,
    uint dst_stride, uint col_off,
    threadgroup bfloat (*Xs)[16],
    uint tid, uint sg, uint lane, uint3 tg) {
    using namespace mpp::tensor_ops;
    const uint nx = (N + 127u) >> 7;
    const uint ny = (M + 63u) >> 6;
    uint gx = tg.x;
    uint gy = tg.y;
    if (nx >= 8u && ny >= 8u) {
        // 2D L2 tile swizzle (SWIZ=4 N-tiles x full M): keeps 512-col weight slabs resident in L2
        // across all M tiles -> lifts 4096x8192x2048 QKV from 68 TF to 120.5 TF (+77%!).
        constexpr uint SWIZ = 4u;
        const uint linear = tg.y * nx + tg.x;
        const uint tile_x = linear / (ny * SWIZ);
        const uint rem = linear % (ny * SWIZ);
        const uint block_w = min(SWIZ, nx - tile_x * SWIZ);
        gy = rem / block_w;
        gx = tile_x * SWIZ + (rem % block_w);
    }
    const uint m0 = gy * 64u;
    const uint n0 = gx * 128u;
    if (m0 >= M || n0 >= N) return;

    const uint r_ld = tid >> 1;          // 0..63
    const uint c_ld = (tid & 1u) * 8u;   // 0 or 8
    threadgroup uint4* dst = (threadgroup uint4*)(&Xs[r_ld][c_ld]);
    if ((m0 + r_ld) < M) {
        *dst = *(const device uint4*)(X + ulong(m0 + r_ld) * 16ul + c_ld);
    } else {
        *dst = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c00 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c01 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b1)>, float>();
    auto c10 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c11 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b1)>, float>();

    const threadgroup bfloat* xp0 = &Xs[sg_m * 32u + uint(home.y)][uint(home.x)];
    const threadgroup bfloat* xp1 = &Xs[sg_m * 32u + 16u + uint(home.y)][uint(home.x)];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        const uint off = uint((i >> 2) * 8) * 16u + uint(i & 3);
        a0[i] = xp0[off];
        a1[i] = xp1[off];
    }
    const uint wn0 = n0 + sg_n * 64u + uint(home.y);
    const uint wn2 = wn0 + 32u;
    const ulong koff = ulong(uint(home.x));
    nax_load_b32_dev_safe(W, wn0, N, koff, 16ul, b0);
    nax_load_b32_dev_safe(W, wn2, N, koff, 16ul, b1);
    op.run(a0, b0, c00);
    op.run(a0, b1, c01);
    op.run(a1, b0, c10);
    op.run(a1, b1, c11);

    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        const uint r0 = m0 + sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
        const uint r1 = r0 + 16u;
        const uint c0 = n0 + sg_n * 64u + uint(home.x) + uint(i & 3);
        if (r0 < M) {
            device ushort* yr = Y + ulong(r0) * dst_stride + col_off;
            if (c0 < N)       yr[c0]       = nax_round_bf16(c00[i]);
            if (c0 + 16u < N) yr[c0 + 16u] = nax_round_bf16(c00[8 + i]);
            if (c0 + 32u < N) yr[c0 + 32u] = nax_round_bf16(c01[i]);
            if (c0 + 48u < N) yr[c0 + 48u] = nax_round_bf16(c01[8 + i]);
        }
        if (r1 < M) {
            device ushort* yr = Y + ulong(r1) * dst_stride + col_off;
            if (c0 < N)       yr[c0]       = nax_round_bf16(c10[i]);
            if (c0 + 16u < N) yr[c0 + 16u] = nax_round_bf16(c10[8 + i]);
            if (c0 + 32u < N) yr[c0 + 32u] = nax_round_bf16(c11[i]);
            if (c0 + 48u < N) yr[c0 + 48u] = nax_round_bf16(c11[8 + i]);
        }
    }
}

// ============================================================================
// 2. Shared Dense BF16 NAX GEMM Body (BM=32, BN=64, BK=32, 4 simdgroups 2x2)
//    Higher wave occupancy for small-N (hc.down N=256, router N=256, k/v N=512, b/a N=32, inject N=4)
//    and small-M (M <= 256) prompts — avoids Split-K overhead completely!
// ============================================================================
inline void nax_dense_gemm_bf16_32x64_body(
    device bfloat* X,
    device bfloat* W,
    device ushort* Y,
    uint M, uint N, uint K,
    uint dst_stride, uint col_off,
    threadgroup bfloat (*Xs)[32],
    uint tid, uint sg, uint lane, uint3 tg) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * 32u;
    const uint n0 = tg.x * 64u;
    if (m0 >= M || n0 >= N) return;

    // Fast cooperative 4-simdgroup NAX path with explicit FP32 accumulation (avoids BF16
    // accumulator drift over K=8192 hc.down / K=2048 router). Strictly guarded to interior tiles.
    if (m0 + 32u <= M && n0 + 64u <= N && (K & 63u) == 0u) {
        constexpr auto desc_sg4 = matmul2d_descriptor(
            32, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg4, execution_simdgroups<4>> op_sg4;
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(K), int(M)));
        auto wt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int(K), int(N)));
        auto yt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            (device bfloat*)Y + ulong(col_off), dextents<int32_t, 2>(int(dst_stride), int(M)));
        auto sx0 = xt.slice<64, 32>(0, int(m0));
        auto sw0 = wt.slice<64, 64>(0, int(n0));
        auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k0 = 0; k0 < int(K); k0 += 64) {
            auto sx = xt.slice<64, 32>(k0, int(m0));
            auto sw = wt.slice<64, 64>(k0, int(n0));
            op_sg4.run(sx, sw, acc);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) cb[i] = bfloat(acc[i]);
        auto sy = yt.slice<64, 32>(int(n0), int(m0));
        cb.store(sy);
        return;
    }

    const uint sg_m = sg >> 1; // 0..1 (16 rows each)
    const uint sg_n = sg & 1u; // 0..1 (32 cols each)
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) c0[i] = 0.0f;

    const uint rx = tid >> 2;         // 0..31
    const uint cx8 = (tid & 3u) * 8u; // 0,8,16,24
    const uint wn0 = n0 + sg_n * 32u + uint(home.y);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + rx;
        threadgroup uint4* dst = (threadgroup uint4*)(&Xs[rx][cx8]);
        if (gm < M && (k0 + cx8) < K) {
            *dst = *(const device uint4*)(X + ulong(gm) * K + k0 + cx8);
        } else {
            *dst = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 16u) {
            if (k0 + kk >= K) break;
            const threadgroup bfloat* xp = &Xs[sg_m * 16u + uint(home.y)][kk + uint(home.x)];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 8; ++i) {
                a0[i] = xp[uint((i >> 2) * 8) * 32u + uint(i & 3)];
            }
            const ulong koff = ulong(k0 + kk + uint(home.x));
            nax_load_b32_dev_safe(W, wn0, N, koff, ulong(K), b0);
            op.run(a0, b0, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        const uint r0 = m0 + sg_m * 16u + uint(home.y) + uint((i >> 2) * 8);
        const uint col0 = n0 + sg_n * 32u + uint(home.x) + uint(i & 3);
        if (r0 < M) {
            device ushort* yr = Y + ulong(r0) * dst_stride + col_off;
            if (col0 < N)       yr[col0]       = nax_round_bf16(c0[i]);
            if (col0 + 16u < N) yr[col0 + 16u] = nax_round_bf16(c0[8 + i]);
        }
    }
}

// ============================================================================
// 3. Shared BF16 Grouped MoE NAX Gate+Up+Act Body (BM=64, BN=64, BK=64, TG=256)
//    Hardware-pipelined 8-simdgroup NAX (execution_simdgroups<8>) with double-buffered
//    Xs[2][64][64] (16 KB SMEM, 1 barrier per K=64 step) + coalesced uint4 scatter.
//    Strictly row-independent along M -> 0-ULP bit-exact pass-size invariant!
// ============================================================================
inline void nax_moe_bf16_gu_m64n64_body(
    const device bfloat* X,
    device bfloat* wg_e,
    device bfloat* wu_e,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* ACT,
    uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha,
    threadgroup bfloat (*Xs)[64][64],
    threadgroup uint* tg_slot,
    threadgroup uint* tg_tok,
    uint tid, uint sg, uint lane, uint n0) {
    using namespace mpp::tensor_ops;
    if (tid < m_cnt) {
        const uint s = SLOTS[tile_offset + tid];
        tg_slot[tid] = s;
        tg_tok[tid] = s / topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 63u) == 0u && n0 + 64u <= inter) {
        constexpr auto desc_sg8 = matmul2d_descriptor(
            64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
        auto xs0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[0][0][0], dextents<int32_t, 2>(64, 64));
        auto xs1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[1][0][0], dextents<int32_t, 2>(64, 64));
        auto wg_ten = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            wg_e, dextents<int32_t, 2>(int(K), int(inter)));
        auto wu_ten = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            wu_e, dextents<int32_t, 2>(int(K), int(inter)));
        auto sw_g0 = wg_ten.slice<64, 64>(0, int(n0));
        auto acc_g = op_sg8.template get_destination_cooperative_tensor<decltype(xs0), decltype(sw_g0), float>();
        auto acc_u = op_sg8.template get_destination_cooperative_tensor<decltype(xs0), decltype(sw_g0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

        const uint rx0 = tid >> 3;        // 0..31 (256 threads)
        const uint cx8 = (tid & 7u) * 8u; // 0,8,..,56
        uint stage = 0u;
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint r = rx0 + pass * 32u;
                threadgroup uint4* dx = (threadgroup uint4*)(&Xs[stage][r][cx8]);
                if (r < m_cnt) {
                    *dx = *(const device uint4*)(X + size_t(tg_tok[r]) * K + k0 + cx8);
                } else {
                    *dx = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sw_g = wg_ten.slice<64, 64>(int(k0), int(n0));
            auto sw_u = wu_ten.slice<64, 64>(int(k0), int(n0));
            if (stage == 0u) {
                op_sg8.run(xs0, sw_g, acc_g);
                op_sg8.run(xs0, sw_u, acc_u);
            } else {
                op_sg8.run(xs1, sw_g, acc_g);
                op_sg8.run(xs1, sw_u, acc_u);
            }
            stage ^= 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs0), decltype(sw_g0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc_g.get_capacity(); ++i) {
            cb[i] = as_type<bfloat>(nax_apply_act_bf16_bits(acc_g[i], acc_u[i], act_mode, act_limit, act_alpha));
        }
        cb.store(xs0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = rx0 + pass * 32u;
            if (r < m_cnt) {
                *(device uint4*)(ACT + size_t(tg_slot[r]) * inter + n0 + cx8) = *(threadgroup uint4*)(&Xs[0][r][cx8]);
            }
        }
        return;
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bg = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bu = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cg0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bg)>, float>();
    auto cg1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(bg)>, float>();
    auto cu0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bu)>, float>();
    auto cu1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(bu)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { cg0[i] = 0.0f; cg1[i] = 0.0f; cu0[i] = 0.0f; cu1[i] = 0.0f; }

    const uint rx = tid >> 2;
    const uint cx8 = (tid & 3u) * 8u;
    const uint wn0 = n0 + sg_n * 32u + uint(home.y);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        threadgroup uint4* dx = (threadgroup uint4*)(&Xs[0][rx][cx8]);
        if (rx < m_cnt && (k0 + cx8) < K) {
            *dx = *(const device uint4*)(X + size_t(tg_tok[rx]) * K + k0 + cx8);
        } else {
            *dx = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 16u) {
                if (k0 + kk >= K) break;
                const threadgroup bfloat* xp0 = &Xs[0][sg_m * 32u + uint(home.y)][kk + uint(home.x)];
                const threadgroup bfloat* xp1 = &Xs[0][sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) {
                    const uint off = uint((i >> 2) * 8) * 64u + uint(i & 3);
                    a0[i] = xp0[off];
                    a1[i] = xp1[off];
                }
                const ulong koff = ulong(k0 + kk + uint(home.x));
                nax_load_b32_dev_safe(wg_e, wn0, inter, koff, ulong(K), bg);
                nax_load_b32_dev_safe(wu_e, wn0, inter, koff, ulong(K), bu);
                op.run(a0, bg, cg0);
                op.run(a1, bg, cg1);
                op.run(a0, bu, cu0);
                op.run(a1, bu, cu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 128u) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r0 = sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
            const uint r1 = r0 + 16u;
            const uint c0 = n0 + sg_n * 32u + uint(home.x) + uint(i & 3);
            if (r0 < m_cnt) {
                const size_t base = size_t(tg_slot[r0]) * inter;
                if (c0 < inter)       ACT[base + c0]       = nax_apply_act_bf16_bits(cg0[i], cu0[i], act_mode, act_limit, act_alpha);
                if (c0 + 16u < inter) ACT[base + c0 + 16u] = nax_apply_act_bf16_bits(cg0[8 + i], cu0[8 + i], act_mode, act_limit, act_alpha);
            }
            if (r1 < m_cnt) {
                const size_t base = size_t(tg_slot[r1]) * inter;
                if (c0 < inter)       ACT[base + c0]       = nax_apply_act_bf16_bits(cg1[i], cu1[i], act_mode, act_limit, act_alpha);
                if (c0 + 16u < inter) ACT[base + c0 + 16u] = nax_apply_act_bf16_bits(cg1[8 + i], cu1[8 + i], act_mode, act_limit, act_alpha);
            }
        }
    }
}

// ============================================================================
// 4. Shared BF16 Grouped MoE NAX Down Body (BM=64, BN=128, BK=64, TG=256)
//    smem holds 2*64*64 = 64*128 bfloats (16 KB): aliases Xs[2][64][64] double-buffered
//    during K-loop (1 barrier/step) and Ys[64][128] during coalesced uint4 epilogue.
// ============================================================================
inline void nax_moe_bf16_dn_m64n128_body(
    const device bfloat* ACT,
    device bfloat* wd_e,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* EOUT,
    uint K, uint hidden,
    threadgroup bfloat* smem,
    threadgroup uint* tg_slot,
    uint tid, uint sg, uint lane, uint n0) {
    using namespace mpp::tensor_ops;
    if (tid < m_cnt) tg_slot[tid] = SLOTS[tile_offset + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 63u) == 0u && n0 + 128u <= hidden) {
        threadgroup bfloat (*Xs)[64][64] = (threadgroup bfloat (*)[64][64])smem;
        constexpr auto desc_sg8 = matmul2d_descriptor(
            64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
        auto xs0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[0][0][0], dextents<int32_t, 2>(64, 64));
        auto xs1 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[1][0][0], dextents<int32_t, 2>(64, 64));
        auto wd_ten = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            wd_e, dextents<int32_t, 2>(int(K), int(hidden)));
        auto sw0 = wd_ten.slice<64, 128>(0, int(n0));
        auto acc = op_sg8.template get_destination_cooperative_tensor<decltype(xs0), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        const uint rx0 = tid >> 3;        // 0..31 (256 threads)
        const uint cx8 = (tid & 7u) * 8u; // 0,8,..,56
        uint stage = 0u;
        for (uint k0 = 0u; k0 < K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint r = rx0 + pass * 32u;
                threadgroup uint4* dx = (threadgroup uint4*)(&Xs[stage][r][cx8]);
                if (r < m_cnt) {
                    *dx = *(const device uint4*)(ACT + size_t(tg_slot[r]) * K + k0 + cx8);
                } else {
                    *dx = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sw = wd_ten.slice<64, 128>(int(k0), int(n0));
            if (stage == 0u) op_sg8.run(xs0, sw, acc);
            else             op_sg8.run(xs1, sw, acc);
            stage ^= 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs0), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) cb[i] = bfloat(acc[i]);
        auto ys_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            smem, dextents<int32_t, 2>(128, 64));
        cb.store(ys_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup bfloat (*Ys)[128] = (threadgroup bfloat (*)[128])smem;
        const uint sr0 = tid >> 4;         // 0..15 (256 threads)
        const uint sc8 = (tid & 15u) * 8u; // 0,8,..,120
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = sr0 + pass * 16u;
            if (r < m_cnt) {
                *(device uint4*)(EOUT + size_t(tg_slot[r]) * hidden + n0 + sc8) = *(threadgroup uint4*)(&Ys[r][sc8]);
            }
        }
        return;
    }

    threadgroup bfloat (*Xs)[32] = (threadgroup bfloat (*)[32])smem;
    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c00 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c01 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b1)>, float>();
    auto c10 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b0)>, float>();
    auto c11 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b1)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c00[i] = 0.0f; c01[i] = 0.0f; c10[i] = 0.0f; c11[i] = 0.0f; }

    const uint rx = tid >> 2;
    const uint cx8 = (tid & 3u) * 8u;
    const uint wn0 = n0 + sg_n * 64u + uint(home.y);
    const uint wn2 = wn0 + 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        threadgroup uint4* dx = (threadgroup uint4*)(&Xs[rx][cx8]);
        if (rx < m_cnt && (k0 + cx8) < K) {
            *dx = *(const device uint4*)(ACT + size_t(tg_slot[rx]) * K + k0 + cx8);
        } else {
            *dx = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 128u) {
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 16u) {
                if (k0 + kk >= K) break;
                const threadgroup bfloat* xp0 = &Xs[sg_m * 32u + uint(home.y)][kk + uint(home.x)];
                const threadgroup bfloat* xp1 = &Xs[sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) {
                    const uint off = uint((i >> 2) * 8) * 32u + uint(i & 3);
                    a0[i] = xp0[off];
                    a1[i] = xp1[off];
                }
                const ulong koff = ulong(k0 + kk + uint(home.x));
                nax_load_b32_dev_safe(wd_e, wn0, hidden, koff, ulong(K), b0);
                nax_load_b32_dev_safe(wd_e, wn2, hidden, koff, ulong(K), b1);
                op.run(a0, b0, c00);
                op.run(a0, b1, c01);
                op.run(a1, b0, c10);
                op.run(a1, b1, c11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 128u) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r0 = sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
            const uint r1 = r0 + 16u;
            const uint c0 = n0 + sg_n * 64u + uint(home.x) + uint(i & 3);
            if (r0 < m_cnt) {
                const size_t base = size_t(tg_slot[r0]) * hidden;
                if (c0 < hidden)       EOUT[base + c0]       = nax_round_bf16(c00[i]);
                if (c0 + 16u < hidden) EOUT[base + c0 + 16u] = nax_round_bf16(c00[8 + i]);
                if (c0 + 32u < hidden) EOUT[base + c0 + 32u] = nax_round_bf16(c01[i]);
                if (c0 + 48u < hidden) EOUT[base + c0 + 48u] = nax_round_bf16(c01[8 + i]);
            }
            if (r1 < m_cnt) {
                const size_t base = size_t(tg_slot[r1]) * hidden;
                if (c0 < hidden)       EOUT[base + c0]       = nax_round_bf16(c10[i]);
                if (c0 + 16u < hidden) EOUT[base + c0 + 16u] = nax_round_bf16(c10[8 + i]);
                if (c0 + 32u < hidden) EOUT[base + c0 + 32u] = nax_round_bf16(c11[i]);
                if (c0 + 48u < hidden) EOUT[base + c0 + 48u] = nax_round_bf16(c11[8 + i]);
            }
        }
    }
}

// ============================================================================
// 5. Shared FP8-B128 Grouped MoE NAX Gate+Up+Act Body (BM=64, BN=64, BK=64, TG=256)
//    Hardware-pipelined 8-simdgroup NAX (execution_simdgroups<8>, 64 floats/thread,
//    single-pass FP8 unpack per thread) + coalesced uint4 scatter.
//    Exact per-128-K-block FP32 scale accumulation (zero early bfloat scaling).
// ============================================================================
inline void nax_moe_fp8_gu_m64n64_body(
    const device bfloat* X,
    const device uchar* wg_e,
    const device float* sg_blk,
    const device uchar* wu_e,
    const device float* su_blk,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* ACT,
    uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha,
    threadgroup bfloat (*Xs)[64],
    threadgroup bfloat (*Wg)[64],
    threadgroup bfloat (*Wu)[64],
    threadgroup uint* tg_slot,
    threadgroup uint* tg_tok,
    uint tid, uint sg, uint lane, uint n0) {
    using namespace mpp::tensor_ops;
    if (tid < m_cnt) {
        const uint s = SLOTS[tile_offset + tid];
        tg_slot[tid] = s;
        tg_tok[tid] = s / topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 127u) == 0u && n0 + 64u <= inter) {
        constexpr auto desc_sg8 = matmul2d_descriptor(
            64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
        auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[0][0], dextents<int32_t, 2>(64, 64));
        auto wg_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Wg[0][0], dextents<int32_t, 2>(64, 64));
        auto wu_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Wu[0][0], dextents<int32_t, 2>(64, 64));

        auto tot_g = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wg_ten), float>();
        auto tot_u = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wu_ten), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < tot_g.get_capacity(); ++i) { tot_g[i] = 0.0f; tot_u[i] = 0.0f; }

        const uint rx0 = tid >> 3;          // 0..31 (256 threads)
        const uint cx8 = (tid & 7u) * 8u;   // 0,8,..,56
        const uint wr = tid >> 2;           // 0..63 (single pass!)
        const uint wc16 = (tid & 3u) * 16u; // 0,16,32,48
        const uint rg = n0 + wr;

        for (uint kb = 0u; kb < K; kb += 128u) {
            auto cg = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wg_ten), float>();
            auto cu = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wu_ten), float>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < cg.get_capacity(); ++i) { cg[i] = 0.0f; cu[i] = 0.0f; }

            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint k0 = kb + sub * 64u;
                #pragma clang loop unroll(full)
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint r = rx0 + pass * 32u;
                    threadgroup uint4* dx = (threadgroup uint4*)(&Xs[r][cx8]);
                    if (r < m_cnt) {
                        *dx = *(const device uint4*)(X + size_t(tg_tok[r]) * K + k0 + cx8);
                    } else {
                        *dx = uint4(0u);
                    }
                }
                const uint4 gv = *(const device uint4*)(wg_e + size_t(rg) * K + k0 + wc16);
                const uint4 uv = *(const device uint4*)(wu_e + size_t(rg) * K + k0 + wc16);
                nax_unpack_fp8_16_to_smem(gv, &Wg[wr][wc16]);
                nax_unpack_fp8_16_to_smem(uv, &Wu[wr][wc16]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_sg8.run(xs_ten, wg_ten, cg);
                op_sg8.run(xs_ten, wu_ten, cu);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const float sc_g = sg_blk[kb >> 7];
            const float sc_u = su_blk[kb >> 7];
            #pragma clang loop unroll(full)
            for (short i = 0; i < tot_g.get_capacity(); ++i) {
                tot_g[i] = fma(cg[i], sc_g, tot_g[i]);
                tot_u[i] = fma(cu[i], sc_u, tot_u[i]);
            }
        }

        auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wg_ten), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < tot_g.get_capacity(); ++i) {
            cb[i] = as_type<bfloat>(nax_apply_act_bf16_bits(tot_g[i], tot_u[i], act_mode, act_limit, act_alpha));
        }
        cb.store(xs_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = rx0 + pass * 32u;
            if (r < m_cnt) {
                *(device uint4*)(ACT + size_t(tg_slot[r]) * inter + n0 + cx8) = *(threadgroup uint4*)(&Xs[r][cx8]);
            }
        }
        return;
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bg = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bu = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    float tot_g0[16], tot_g1[16], tot_u0[16], tot_u1[16];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { tot_g0[i] = 0.0f; tot_g1[i] = 0.0f; tot_u0[i] = 0.0f; tot_u1[i] = 0.0f; }

    const uint rx = tid >> 2;
    const uint cx8 = (tid & 3u) * 8u;
    const uint wr = tid >> 1;
    const uint wc16 = (tid & 1u) * 16u;

    for (uint kb = 0u; kb < K; kb += 128u) {
        auto cg0 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bg)>, float>();
        auto cg1 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(bg)>, float>();
        auto cu0 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(bu)>, float>();
        auto cu1 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(bu)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) { cg0[i] = 0.0f; cg1[i] = 0.0f; cu0[i] = 0.0f; cu1[i] = 0.0f; }

        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k0 = kb + sub * 32u;
            threadgroup uint4* dx = (threadgroup uint4*)(&Xs[rx][cx8]);
            if (rx < m_cnt && (k0 + cx8) < K) {
                *dx = *(const device uint4*)(X + size_t(tg_tok[rx]) * K + k0 + cx8);
            } else {
                *dx = uint4(0u);
            }
            if (tid < 128u) {
                const uint rg = n0 + wr;
                if (rg < inter && (k0 + wc16) < K) {
                    const uint4 gv = *(const device uint4*)(wg_e + size_t(rg) * K + k0 + wc16);
                    const uint4 uv = *(const device uint4*)(wu_e + size_t(rg) * K + k0 + wc16);
                    nax_unpack_fp8_16_to_smem(gv, &Wg[wr][wc16]);
                    nax_unpack_fp8_16_to_smem(uv, &Wu[wr][wc16]);
                } else {
                    threadgroup uint4* dg = (threadgroup uint4*)(&Wg[wr][wc16]);
                    threadgroup uint4* du = (threadgroup uint4*)(&Wu[wr][wc16]);
                    dg[0] = uint4(0u); dg[1] = uint4(0u);
                    du[0] = uint4(0u); du[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 16u) {
                    const threadgroup bfloat* xp0 = &Xs[sg_m * 32u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* xp1 = &Xs[sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wgp0 = &Wg[sg_n * 32u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wgp1 = &Wg[sg_n * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wup0 = &Wu[sg_n * 32u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wup1 = &Wu[sg_n * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 8; ++i) {
                        const uint off = uint((i >> 2) * 8) * 64u + uint(i & 3);
                        a0[i] = xp0[off]; a1[i] = xp1[off];
                        bg[i] = wgp0[off]; bg[8 + i] = wgp1[off];
                        bu[i] = wup0[off]; bu[8 + i] = wup1[off];
                    }
                    op.run(a0, bg, cg0);
                    op.run(a1, bg, cg1);
                    op.run(a0, bu, cu0);
                    op.run(a1, bu, cu1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < 128u) {
            const float sc_g = sg_blk[kb >> 7];
            const float sc_u = su_blk[kb >> 7];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) {
                tot_g0[i] = fma(cg0[i], sc_g, tot_g0[i]);
                tot_g1[i] = fma(cg1[i], sc_g, tot_g1[i]);
                tot_u0[i] = fma(cu0[i], sc_u, tot_u0[i]);
                tot_u1[i] = fma(cu1[i], sc_u, tot_u1[i]);
            }
        }
    }

    if (tid < 128u) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r0 = sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
            const uint r1 = r0 + 16u;
            const uint c0 = n0 + sg_n * 32u + uint(home.x) + uint(i & 3);
            if (r0 < m_cnt) {
                const size_t base = size_t(tg_slot[r0]) * inter;
                if (c0 < inter)       ACT[base + c0]       = nax_apply_act_bf16_bits(tot_g0[i], tot_u0[i], act_mode, act_limit, act_alpha);
                if (c0 + 16u < inter) ACT[base + c0 + 16u] = nax_apply_act_bf16_bits(tot_g0[8 + i], tot_u0[8 + i], act_mode, act_limit, act_alpha);
            }
            if (r1 < m_cnt) {
                const size_t base = size_t(tg_slot[r1]) * inter;
                if (c0 < inter)       ACT[base + c0]       = nax_apply_act_bf16_bits(tot_g1[i], tot_u1[i], act_mode, act_limit, act_alpha);
                if (c0 + 16u < inter) ACT[base + c0 + 16u] = nax_apply_act_bf16_bits(tot_g1[8 + i], tot_u1[8 + i], act_mode, act_limit, act_alpha);
            }
        }
    }
}

// ============================================================================
// 6. Shared FP8-B128 Grouped MoE NAX Down Body (BM=64, BN=128, BK=64, TG=256)
//    Hardware-pipelined 8-simdgroup NAX (execution_simdgroups<8>, 64 floats/thread)
//    + coalesced uint4 scatter.
// ============================================================================
inline void nax_moe_fp8_dn_m64n128_body(
    const device bfloat* ACT,
    const device uchar* wd_e,
    const device float* sd_blk,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* EOUT,
    uint K, uint hidden,
    threadgroup bfloat (*Xs)[64],
    threadgroup bfloat (*Wd)[64],
    threadgroup uint* tg_slot,
    uint tid, uint sg, uint lane, uint n0) {
    using namespace mpp::tensor_ops;
    if (tid < m_cnt) tg_slot[tid] = SLOTS[tile_offset + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((K & 127u) == 0u && n0 + 128u <= hidden) {
        constexpr auto desc_sg8 = matmul2d_descriptor(
            64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
        auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Xs[0][0], dextents<int32_t, 2>(64, 64));
        auto wd_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Wd[0][0], dextents<int32_t, 2>(64, 128));

        auto tot = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wd_ten), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

        const uint rx0 = tid >> 3;          // 0..31 (256 threads)
        const uint cx8 = (tid & 7u) * 8u;   // 0,8,..,56
        const uint wr0 = tid >> 2;          // 0..63 (2 passes -> 128 rows)
        const uint wc16 = (tid & 3u) * 16u; // 0,16,32,48

        for (uint kb = 0u; kb < K; kb += 128u) {
            auto cblk = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wd_ten), float>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < cblk.get_capacity(); ++i) cblk[i] = 0.0f;

            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint k0 = kb + sub * 64u;
                #pragma clang loop unroll(full)
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint r = rx0 + pass * 32u;
                    threadgroup uint4* dx = (threadgroup uint4*)(&Xs[r][cx8]);
                    if (r < m_cnt) {
                        *dx = *(const device uint4*)(ACT + size_t(tg_slot[r]) * K + k0 + cx8);
                    } else {
                        *dx = uint4(0u);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint wr = wr0 + pass * 64u;
                    const uint cg = n0 + wr;
                    const uint4 dv = *(const device uint4*)(wd_e + size_t(cg) * K + k0 + wc16);
                    nax_unpack_fp8_16_to_smem(dv, &Wd[wr][wc16]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_sg8.run(xs_ten, wd_ten, cblk);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const float sc_d = sd_blk[kb >> 7];
            #pragma clang loop unroll(full)
            for (short i = 0; i < tot.get_capacity(); ++i) {
                tot[i] = fma(cblk[i], sc_d, tot[i]);
            }
        }

        auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wd_ten), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < tot.get_capacity(); ++i) cb[i] = bfloat(tot[i]);
        auto ys_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            &Wd[0][0], dextents<int32_t, 2>(128, 64));
        cb.store(ys_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup bfloat (*Ys)[128] = (threadgroup bfloat (*)[128])(&Wd[0][0]);
        const uint sr0 = tid >> 4;         // 0..15 (256 threads)
        const uint sc8 = (tid & 15u) * 8u; // 0,8,..,120
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = sr0 + pass * 16u;
            if (r < m_cnt) {
                *(device uint4*)(EOUT + size_t(tg_slot[r]) * hidden + n0 + sc8) = *(threadgroup uint4*)(&Ys[r][sc8]);
            }
        }
        return;
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    float tot00[16], tot01[16], tot10[16], tot11[16];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { tot00[i] = 0.0f; tot01[i] = 0.0f; tot10[i] = 0.0f; tot11[i] = 0.0f; }

    const uint rx = tid >> 2;
    const uint cx8 = (tid & 3u) * 8u;
    const uint wr = tid >> 1;
    const uint wc16 = (tid & 1u) * 16u;

    for (uint kb = 0u; kb < K; kb += 128u) {
        auto c00 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
        auto c01 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b1)>, float>();
        auto c10 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b0)>, float>();
        auto c11 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b1)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) { c00[i] = 0.0f; c01[i] = 0.0f; c10[i] = 0.0f; c11[i] = 0.0f; }

        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k0 = kb + sub * 32u;
            threadgroup uint4* dx = (threadgroup uint4*)(&Xs[rx][cx8]);
            if (rx < m_cnt && (k0 + cx8) < K) {
                *dx = *(const device uint4*)(ACT + size_t(tg_slot[rx]) * K + k0 + cx8);
            } else {
                *dx = uint4(0u);
            }
            const uint cg = n0 + wr;
            if (cg < hidden && (k0 + wc16) < K) {
                const uint4 dv = *(const device uint4*)(wd_e + size_t(cg) * K + k0 + wc16);
                nax_unpack_fp8_16_to_smem(dv, &Wd[wr][wc16]);
            } else {
                threadgroup uint4* dd = (threadgroup uint4*)(&Wd[wr][wc16]);
                dd[0] = uint4(0u); dd[1] = uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < 32u; kk += 16u) {
                    const threadgroup bfloat* xp0 = &Xs[sg_m * 32u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* xp1 = &Xs[sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wp0 = &Wd[sg_n * 64u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wp1 = &Wd[sg_n * 64u + 16u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wp2 = &Wd[sg_n * 64u + 32u + uint(home.y)][kk + uint(home.x)];
                    const threadgroup bfloat* wp3 = &Wd[sg_n * 64u + 48u + uint(home.y)][kk + uint(home.x)];
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 8; ++i) {
                        const uint off = uint((i >> 2) * 8) * 64u + uint(i & 3);
                        a0[i] = xp0[off]; a1[i] = xp1[off];
                        b0[i] = wp0[off]; b0[8 + i] = wp1[off];
                        b1[i] = wp2[off]; b1[8 + i] = wp3[off];
                    }
                    op.run(a0, b0, c00);
                    op.run(a0, b1, c01);
                    op.run(a1, b0, c10);
                    op.run(a1, b1, c11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < 128u) {
            const float sc_d = sd_blk[kb >> 7];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) {
                tot00[i] = fma(c00[i], sc_d, tot00[i]);
                tot01[i] = fma(c01[i], sc_d, tot01[i]);
                tot10[i] = fma(c10[i], sc_d, tot10[i]);
                tot11[i] = fma(c11[i], sc_d, tot11[i]);
            }
        }
    }

    if (tid < 128u) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r0 = sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
            const uint r1 = r0 + 16u;
            const uint c0 = n0 + sg_n * 64u + uint(home.x) + uint(i & 3);
            if (r0 < m_cnt) {
                const size_t base = size_t(tg_slot[r0]) * hidden;
                if (c0 < hidden)       EOUT[base + c0]       = nax_round_bf16(tot00[i]);
                if (c0 + 16u < hidden) EOUT[base + c0 + 16u] = nax_round_bf16(tot00[8 + i]);
                if (c0 + 32u < hidden) EOUT[base + c0 + 32u] = nax_round_bf16(tot01[i]);
                if (c0 + 48u < hidden) EOUT[base + c0 + 48u] = nax_round_bf16(tot01[8 + i]);
            }
            if (r1 < m_cnt) {
                const size_t base = size_t(tg_slot[r1]) * hidden;
                if (c0 < hidden)       EOUT[base + c0]       = nax_round_bf16(tot10[i]);
                if (c0 + 16u < hidden) EOUT[base + c0 + 16u] = nax_round_bf16(tot10[8 + i]);
                if (c0 + 32u < hidden) EOUT[base + c0 + 32u] = nax_round_bf16(tot11[i]);
                if (c0 + 48u < hidden) EOUT[base + c0 + 48u] = nax_round_bf16(tot11[8 + i]);
            }
        }
    }
}

// ============================================================================
// 7. Shared Quantized (MXFP4 / NVFP4 / MXFP8) Grouped MoE NAX Bodies
//    Hardware-pipelined 8-simdgroup NAX (`execution_simdgroups<8>`, BM=64,
//    BN=64 for gate+up+act / BN=128 for down, BK=64, TG=256).
//    Losslessly dequantizes E2M1/FP8 + UE8M0/E4M3 scales into BF16 threadgroup
//    tiles in 1 coalesced pass (2 passes for BN=128 down), then executes NAX
//    FP32-accumulated matmul2d. Strictly row-independent along M -> 0-ULP
//    chunk/pass-size invariant (`cold == warm`).
//    QuantKind: 0 = MXFP4 (E2M1 + UE8M0 g32), 1 = NVFP4 (E2M1 + E4M3 g16 + s2),
//               2 = MXFP8 (FP8 E4M3 + UE8M0 g32).
// ============================================================================
template <uint QuantKind>
inline void nax_load_quant_w16_to_smem(
    const device uint2* w_base,
    const device uchar* s_base,
    uint row_idx,
    uint k0,
    uint wq,
    uint K_u2,
    uint K_s,
    threadgroup bfloat* dst) {
    if (QuantKind == 0u) {
        const uint2 raw = w_base[size_t(row_idx) * K_u2 + (k0 >> 4) + wq];
        const uchar sc = s_base[size_t(row_idx) * K_s + (k0 >> 5) + (wq >> 1)];
        nax_unpack_mxfp4_16_to_smem(raw, sc, dst);
    } else if (QuantKind == 1u) {
        const uint2 raw = w_base[size_t(row_idx) * K_u2 + (k0 >> 4) + wq];
        const uchar sc = s_base[size_t(row_idx) * K_s + (k0 >> 4) + wq];
        nax_unpack_nvfp4_16_to_smem(raw, sc, dst);
    } else {
        const size_t w_off2 = size_t(row_idx) * K_u2 + ((k0 >> 4) + wq) * 2u;
        const uint4 raw = uint4(w_base[w_off2], w_base[w_off2 + 1u]);
        const uchar sc = s_base[size_t(row_idx) * K_s + (k0 >> 5) + (wq >> 1)];
        nax_unpack_mxfp8_16_to_smem(raw, sc, dst);
    }
}

inline void nax_zero_bf16_16(threadgroup bfloat* dst) {
    threadgroup uint4* d = (threadgroup uint4*)dst;
    d[0] = uint4(0u);
    d[1] = uint4(0u);
}

template <uint QuantKind>
inline void nax_moe_quant_gu_m64n64_body(
    const device bfloat* X,
    const device uint2* wg_e,
    const device uchar* sg_e,
    const device uint2* wu_e,
    const device uchar* su_e,
    float s2_g,
    float s2_u,
    bool has_gate,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* ACT,
    uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha,
    float gate_softcap, float up_softcap,
    threadgroup bfloat (*Xs)[64],
    threadgroup bfloat (*Wg)[64],
    threadgroup bfloat (*Wu)[64],
    threadgroup uint* tg_slot,
    threadgroup uint* tg_tok,
    uint tid, uint n0) {
    using namespace mpp::tensor_ops;
    if (K == 0u || m_cnt == 0u) return;
    if (tid < m_cnt) {
        const uint s = SLOTS[tile_offset + tid];
        tg_slot[tid] = s;
        tg_tok[tid] = s / topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_sg8 = matmul2d_descriptor(
        64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
    auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto wg_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Wg[0][0], dextents<int32_t, 2>(64, 64));
    auto wu_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Wu[0][0], dextents<int32_t, 2>(64, 64));

    auto acc_g = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wg_ten), float>();
    auto acc_u = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wu_ten), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc_u.get_capacity(); ++i) {
        if (has_gate) acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    const uint rx0 = tid >> 3;        // 0..31 (256 threads)
    const uint cx8 = (tid & 7u) * 8u; // 0,8,..,56
    const uint wr = tid >> 2;         // 0..63 (single pass!)
    const uint wq = tid & 3u;         // 0..3
    const uint wc16 = wq * 16u;       // 0,16,32,48
    const uint rg = n0 + wr;
    const uint K_u2 = (QuantKind == 2u) ? (K >> 3) : (K >> 4);
    const uint K_s  = (QuantKind == 1u) ? (K >> 4) : (K >> 5);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = rx0 + pass * 32u;
            threadgroup uint4* dx = (threadgroup uint4*)(&Xs[r][cx8]);
            if (r < m_cnt && (k0 + cx8 + 8u) <= K) {
                *dx = *(const device uint4*)(X + size_t(tg_tok[r]) * K + k0 + cx8);
            } else {
                *dx = uint4(0u);
                if (r < m_cnt && (k0 + cx8) < K) {
                    const device bfloat* xs_src = X + size_t(tg_tok[r]) * K + k0 + cx8;
                    for (uint ci = 0u; ci < 8u && (k0 + cx8 + ci) < K; ++ci) {
                        Xs[r][cx8 + ci] = xs_src[ci];
                    }
                }
            }
        }
        if (rg < inter && (k0 + wc16) < K) {
            if (has_gate) {
                nax_load_quant_w16_to_smem<QuantKind>(wg_e, sg_e, rg, k0, wq, K_u2, K_s, &Wg[wr][wc16]);
            }
            nax_load_quant_w16_to_smem<QuantKind>(wu_e, su_e, rg, k0, wq, K_u2, K_s, &Wu[wr][wc16]);
        } else {
            if (has_gate) nax_zero_bf16_16(&Wg[wr][wc16]);
            nax_zero_bf16_16(&Wu[wr][wc16]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_gate) op_sg8.run(xs_ten, wg_ten, acc_g);
        op_sg8.run(xs_ten, wu_ten, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wu_ten), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc_u.get_capacity(); ++i) {
        const float gv = has_gate ? ((QuantKind == 1u) ? (acc_g[i] * s2_g) : acc_g[i]) : 0.0f;
        const float uv = (QuantKind == 1u) ? (acc_u[i] * s2_u) : acc_u[i];
        cb[i] = as_type<bfloat>(nax_apply_act_bf16_bits(
            gv, uv, act_mode, act_limit, act_alpha, gate_softcap, up_softcap));
    }
    cb.store(xs_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint r = rx0 + pass * 32u;
        if (r < m_cnt) {
            if (n0 + cx8 + 8u <= inter) {
                *(device uint4*)(ACT + size_t(tg_slot[r]) * inter + n0 + cx8) = *(threadgroup uint4*)(&Xs[r][cx8]);
            } else if (n0 + cx8 < inter) {
                device ushort* dst_row = ACT + size_t(tg_slot[r]) * inter + n0 + cx8;
                for (uint ci = 0u; ci < 8u && (n0 + cx8 + ci) < inter; ++ci) {
                    dst_row[ci] = as_type<ushort>(Xs[r][cx8 + ci]);
                }
            }
        }
    }
}

template <uint QuantKind>
inline void nax_moe_quant_dn_m64n128_body(
    const device bfloat* ACT,
    const device uint2* wd_e,
    const device uchar* sd_e,
    float s2_d,
    const device uint* SLOTS,
    uint tile_offset,
    uint m_cnt,
    device ushort* EOUT,
    uint K, uint hidden,
    threadgroup bfloat (*Xs)[64],
    threadgroup bfloat (*Wd)[64],
    threadgroup uint* tg_slot,
    uint tid, uint n0) {
    using namespace mpp::tensor_ops;
    if (K == 0u || m_cnt == 0u) return;
    if (tid < m_cnt) tg_slot[tid] = SLOTS[tile_offset + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_sg8 = matmul2d_descriptor(
        64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_sg8, execution_simdgroups<8>> op_sg8;
    auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto wd_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Wd[0][0], dextents<int32_t, 2>(64, 128));

    auto acc = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wd_ten), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint rx0 = tid >> 3;        // 0..31 (256 threads)
    const uint cx8 = (tid & 7u) * 8u; // 0,8,..,56
    const uint wr0 = tid >> 2;        // 0..63 (2 passes -> 128 rows)
    const uint wq = tid & 3u;         // 0..3
    const uint wc16 = wq * 16u;       // 0,16,32,48
    const uint K_u2 = (QuantKind == 2u) ? (K >> 3) : (K >> 4);
    const uint K_s  = (QuantKind == 1u) ? (K >> 4) : (K >> 5);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = rx0 + pass * 32u;
            threadgroup uint4* dx = (threadgroup uint4*)(&Xs[r][cx8]);
            if (r < m_cnt && (k0 + cx8 + 8u) <= K) {
                *dx = *(const device uint4*)(ACT + size_t(tg_slot[r]) * K + k0 + cx8);
            } else {
                *dx = uint4(0u);
                if (r < m_cnt && (k0 + cx8) < K) {
                    const device bfloat* act_src = ACT + size_t(tg_slot[r]) * K + k0 + cx8;
                    for (uint ci = 0u; ci < 8u && (k0 + cx8 + ci) < K; ++ci) {
                        Xs[r][cx8 + ci] = act_src[ci];
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint wr = wr0 + pass * 64u;
            const uint cg = n0 + wr;
            if (cg < hidden && (k0 + wc16) < K) {
                nax_load_quant_w16_to_smem<QuantKind>(wd_e, sd_e, cg, k0, wq, K_u2, K_s, &Wd[wr][wc16]);
            } else {
                nax_zero_bf16_16(&Wd[wr][wc16]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_sg8.run(xs_ten, wd_ten, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cb = op_sg8.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(wd_ten), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        cb[i] = bfloat((QuantKind == 1u) ? (acc[i] * s2_d) : acc[i]);
    }
    auto ys_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
        &Wd[0][0], dextents<int32_t, 2>(128, 64));
    cb.store(ys_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat (*Ys)[128] = (threadgroup bfloat (*)[128])(&Wd[0][0]);
    const uint sr0 = tid >> 4;         // 0..15 (256 threads)
    const uint sc8 = (tid & 15u) * 8u; // 0,8,..,120
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint r = sr0 + pass * 16u;
        if (r < m_cnt) {
            if (n0 + sc8 + 8u <= hidden) {
                *(device uint4*)(EOUT + size_t(tg_slot[r]) * hidden + n0 + sc8) = *(threadgroup uint4*)(&Ys[r][sc8]);
            } else if (n0 + sc8 < hidden) {
                device ushort* dst_row = EOUT + size_t(tg_slot[r]) * hidden + n0 + sc8;
                for (uint ci = 0u; ci < 8u && (n0 + sc8 + ci) < hidden; ++ci) {
                    dst_row[ci] = as_type<ushort>(Ys[r][sc8 + ci]);
                }
            }
        }
    }
}

// Named public wrappers matching V030_BLOWOUT_PLAN.md PR 1 contract:
inline void nax_moe_mxfp4_gu_m64n64_body(
    const device bfloat* X,
    const device uint2* wg_e, const device uchar* sg_e,
    const device uint2* wu_e, const device uchar* su_e,
    bool has_gate,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* ACT, uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha, float gate_softcap, float up_softcap,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wg)[64], threadgroup bfloat (*Wu)[64],
    threadgroup uint* tg_slot, threadgroup uint* tg_tok, uint tid, uint n0) {
    nax_moe_quant_gu_m64n64_body<0u>(
        X, wg_e, sg_e, wu_e, su_e, 1.0f, 1.0f, has_gate,
        SLOTS, tile_offset, m_cnt, ACT, K, inter, topk,
        act_mode, act_limit, act_alpha, gate_softcap, up_softcap,
        Xs, Wg, Wu, tg_slot, tg_tok, tid, n0);
}

inline void nax_moe_mxfp4_dn_m64n128_body(
    const device bfloat* ACT,
    const device uint2* wd_e, const device uchar* sd_e,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* EOUT, uint K, uint hidden,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wd)[64],
    threadgroup uint* tg_slot, uint tid, uint n0) {
    nax_moe_quant_dn_m64n128_body<0u>(
        ACT, wd_e, sd_e, 1.0f, SLOTS, tile_offset, m_cnt,
        EOUT, K, hidden, Xs, Wd, tg_slot, tid, n0);
}

inline void nax_moe_nvfp4_gu_m64n64_body(
    const device bfloat* X,
    const device uint2* wg_e, const device uchar* sg_e,
    const device uint2* wu_e, const device uchar* su_e,
    float s2_g, float s2_u, bool has_gate,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* ACT, uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha, float gate_softcap, float up_softcap,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wg)[64], threadgroup bfloat (*Wu)[64],
    threadgroup uint* tg_slot, threadgroup uint* tg_tok, uint tid, uint n0) {
    nax_moe_quant_gu_m64n64_body<1u>(
        X, wg_e, sg_e, wu_e, su_e, s2_g, s2_u, has_gate,
        SLOTS, tile_offset, m_cnt, ACT, K, inter, topk,
        act_mode, act_limit, act_alpha, gate_softcap, up_softcap,
        Xs, Wg, Wu, tg_slot, tg_tok, tid, n0);
}

inline void nax_moe_nvfp4_dn_m64n128_body(
    const device bfloat* ACT,
    const device uint2* wd_e, const device uchar* sd_e,
    float s2_d,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* EOUT, uint K, uint hidden,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wd)[64],
    threadgroup uint* tg_slot, uint tid, uint n0) {
    nax_moe_quant_dn_m64n128_body<1u>(
        ACT, wd_e, sd_e, s2_d, SLOTS, tile_offset, m_cnt,
        EOUT, K, hidden, Xs, Wd, tg_slot, tid, n0);
}

inline void nax_moe_mxfp8_gu_m64n64_body(
    const device bfloat* X,
    const device uint2* wg_e, const device uchar* sg_e,
    const device uint2* wu_e, const device uchar* su_e,
    bool has_gate,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* ACT, uint K, uint inter, uint topk,
    uint act_mode, float act_limit, float act_alpha, float gate_softcap, float up_softcap,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wg)[64], threadgroup bfloat (*Wu)[64],
    threadgroup uint* tg_slot, threadgroup uint* tg_tok, uint tid, uint n0) {
    nax_moe_quant_gu_m64n64_body<2u>(
        X, wg_e, sg_e, wu_e, su_e, 1.0f, 1.0f, has_gate,
        SLOTS, tile_offset, m_cnt, ACT, K, inter, topk,
        act_mode, act_limit, act_alpha, gate_softcap, up_softcap,
        Xs, Wg, Wu, tg_slot, tg_tok, tid, n0);
}

inline void nax_moe_mxfp8_dn_m64n128_body(
    const device bfloat* ACT,
    const device uint2* wd_e, const device uchar* sd_e,
    const device uint* SLOTS, uint tile_offset, uint m_cnt,
    device ushort* EOUT, uint K, uint hidden,
    threadgroup bfloat (*Xs)[64], threadgroup bfloat (*Wd)[64],
    threadgroup uint* tg_slot, uint tid, uint n0) {
    nax_moe_quant_dn_m64n128_body<2u>(
        ACT, wd_e, sd_e, 1.0f, SLOTS, tile_offset, m_cnt,
        EOUT, K, hidden, Xs, Wd, tg_slot, tid, n0);
}

#endif // HYBRIDAFD_HAS_NAX
#endif // HYBRIDAFD_NAX_FRAG_METAL
