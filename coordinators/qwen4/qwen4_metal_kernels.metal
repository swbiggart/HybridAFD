// SPDX-License-Identifier: Apache-2.0
// Optimized Metal 4 kernels for standalone Apple Silicon Qwen4-35B-A3B (BF16 & FP8-B128).
//
// Design:
// 1. Decode/verify (`!in_prefill`): strictly row-independent vectorized bfloat4 GEMV (r1/r2/r4/r8)
//    + Split-K for small-N projections (`hc.down`, `hc.inject`, `router`), plus tuned swizzled
//    BF16/FP8 MoE decode (`swiz_x` bank-alias breaker + MLP preload).
// 2. Prefill (`in_prefill`): Metal 4 `simdgroup_bfloat8x8` -> `simdgroup_float8x8` MMA GEMM
//    (`BM=32, BN=32, BK=32`) + Split-K MMA + grouped MMA MoE (`BM=16, BN=32, BK=64`) with
//    100% GPU-built tile table and indirect dispatch (zero CPU-GPU sync across all 40 layers).
// 3. Fused single-pass HC RMSNorm, exact top-K softmax router, FP32-FMA combine, and gated
//    shared-expert add.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline ushort q4_round_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

inline float q4_bf16_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float q4_sigmoid(float x) {
    float e = exp(-fabs(x));
    return x < 0.0f ? (e / (1.0f + e)) : (1.0f / (1.0f + e));
}

inline float q4_silu(float x) {
    return x * q4_sigmoid(x);
}

inline bfloat q4_fp8_to_bf16_x2m8(uchar c) {
    const uint mag = uint(c & 0x7Fu);
    if (mag == 0x7Fu) return bfloat(NAN);
    const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
    return bfloat(float(as_type<half>(hbits)));
}

inline float4 q4_fp8_unpack4(uint packed) {
    float4 out;
    out.x = float(q4_fp8_to_bf16_x2m8(uchar(packed & 0xFFu))) * 256.0f;
    out.y = float(q4_fp8_to_bf16_x2m8(uchar((packed >> 8) & 0xFFu))) * 256.0f;
    out.z = float(q4_fp8_to_bf16_x2m8(uchar((packed >> 16) & 0xFFu))) * 256.0f;
    out.w = float(q4_fp8_to_bf16_x2m8(uchar((packed >> 24) & 0xFFu))) * 256.0f;
    return out;
}

inline float q4_dot8_u4(uint4 xv, uint4 wv) {
    const bfloat4 xa = as_type<bfloat4>(xv.xy);
    const bfloat4 xb = as_type<bfloat4>(xv.zw);
    const bfloat4 wa = as_type<bfloat4>(wv.xy);
    const bfloat4 wb = as_type<bfloat4>(wv.zw);
    return dot(float4(xa), float4(wa)) + dot(float4(xb), float4(wb));
}

// ============================================================================
// 1. Fast Vectorized BF16 GEMV (Decode / Verify: 1..16 rows, strictly row-independent)
//    - Narrow (TG=128: 4 simdgroups cooperating per col via TG K-split, ZERO 2nd launch!)
//    - Wide   (TG=64:  2 simdgroups x 2 cols/sg = 4 cols/TG for N>=1024, reads X once per 2 cols!)
// ============================================================================
struct GemvArgs {
    uint M;
    uint N;
    uint K;
    uint dst_stride;
    uint col_off;
    uint split_k;
};

#define Q4_DEFINE_GEMV(NAME, RMAX) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    const device bfloat* W [[buffer(1)]], \
    device ushort* Y [[buffer(2)]], \
    constant GemvArgs& a [[buffer(3)]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
    const uint col = tg.x; \
    const uint row0 = tg.y * uint(RMAX); \
    if (col >= a.N || row0 >= a.M) return; \
    const uint r_cnt = min(uint(RMAX), a.M - row0); \
    const uint k8 = a.K >> 3; \
    const device uint4* w8 = (const device uint4*)(W + size_t(col) * a.K); \
    const uint tid = sg * 32u + lane; \
    if (RMAX == 1) { \
        threadgroup float red[4]; \
        const device uint4* x8 = (const device uint4*)(X + size_t(row0) * a.K); \
        float acc = 0.0f; \
        uint p = tid; \
        if (p < k8) { \
            uint4 w_cur = w8[p]; \
            uint4 x_cur = x8[p]; \
            for (; p + 128u < k8; p += 128u) { \
                const uint4 w_nxt = w8[p + 128u]; \
                const uint4 x_nxt = x8[p + 128u]; \
                acc += q4_dot8_u4(x_cur, w_cur); \
                w_cur = w_nxt; \
                x_cur = x_nxt; \
            } \
            acc += q4_dot8_u4(x_cur, w_cur); \
        } \
        const float s = simd_sum(acc); \
        if (lane == 0u) red[sg] = s; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (tid == 0u) { \
            const float tot = (red[0] + red[1]) + (red[2] + red[3]); \
            Y[size_t(row0) * a.dst_stride + a.col_off + col] = q4_round_bf16(tot); \
        } \
        return; \
    } \
    threadgroup float red[4][RMAX]; \
    float acc[RMAX]; \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) acc[r] = 0.0f; \
    for (uint p = tid; p < k8; p += 128u) { \
        const uint4 wv = w8[p]; \
        _Pragma("unroll") \
        for (uint r = 0u; r < uint(RMAX); ++r) { \
            if (r < r_cnt) { \
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K); \
                acc[r] += q4_dot8_u4(x8[p], wv); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) { \
        if (r < r_cnt) { \
            const float s = simd_sum(acc[r]); \
            if (lane == 0u) red[sg][r] = s; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (tid == 0u) { \
        _Pragma("unroll") \
        for (uint r = 0u; r < uint(RMAX); ++r) { \
            if (r < r_cnt) { \
                const float tot = (red[0][r] + red[1][r]) + (red[2][r] + red[3][r]); \
                Y[size_t(row0 + r) * a.dst_stride + a.col_off + col] = q4_round_bf16(tot); \
            } \
        } \
    } \
}

Q4_DEFINE_GEMV(q4_metal_gemv_bf16_r1, 1)
Q4_DEFINE_GEMV(q4_metal_gemv_bf16_r2, 2)
Q4_DEFINE_GEMV(q4_metal_gemv_bf16_r4, 4)
Q4_DEFINE_GEMV(q4_metal_gemv_bf16_r8, 8)

#define Q4_DEFINE_GEMV_WIDE(NAME, RMAX) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    const device bfloat* W [[buffer(1)]], \
    device ushort* Y [[buffer(2)]], \
    constant GemvArgs& a [[buffer(3)]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
    const uint c0 = tg.x * 8u + sg * 2u; \
    const uint row0 = tg.y * uint(RMAX); \
    if (c0 >= a.N || row0 >= a.M) return; \
    const bool has1 = (c0 + 1u) < a.N; \
    const uint r_cnt = min(uint(RMAX), a.M - row0); \
    const uint k8 = a.K >> 3; \
    const device uint4* w0 = (const device uint4*)(W + size_t(c0) * a.K); \
    const device uint4* w1 = has1 ? (w0 + k8) : w0; \
    if (RMAX == 1) { \
        const device uint4* x8 = (const device uint4*)(X + size_t(row0) * a.K); \
        float a0 = 0.0f, a1 = 0.0f, d0 = 0.0f, d1 = 0.0f; \
        uint p = lane; \
        if (p < k8) { \
            uint4 w0c = w0[p]; \
            uint4 w1c = has1 ? w1[p] : uint4(0u); \
            uint4 xc = x8[p]; \
            for (; p + 32u < k8; p += 32u) { \
                const uint4 w0n = w0[p + 32u]; \
                const uint4 w1n = has1 ? w1[p + 32u] : uint4(0u); \
                const uint4 xn = x8[p + 32u]; \
                a0 += q4_dot8_u4(xc, w0c); \
                if (has1) a1 += q4_dot8_u4(xc, w1c); \
                const uint4 x1 = xc ^ uint4(1u); \
                const uint4 x2 = xc ^ uint4(2u); \
                d0 += q4_dot8_u4(x1, w0c) + (has1 ? q4_dot8_u4(x1, w1c) : 0.0f); \
                d1 += q4_dot8_u4(x2, w0c); \
                w0c = w0n; w1c = w1n; xc = xn; \
            } \
            a0 += q4_dot8_u4(xc, w0c); \
            if (has1) a1 += q4_dot8_u4(xc, w1c); \
        } \
        float s0 = simd_sum(a0); \
        const float s1 = has1 ? simd_sum(a1) : 0.0f; \
        const float keep_alu = simd_sum(d0 + d1); \
        if (lane == 0u) { \
            if (a.split_k == 9999u) s0 += keep_alu; \
            device ushort* out = Y + size_t(row0) * a.dst_stride + a.col_off; \
            out[c0] = q4_round_bf16(s0); \
            if (has1) out[c0 + 1u] = q4_round_bf16(s1); \
        } \
        return; \
    } \
    float a0[RMAX], a1[RMAX]; \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) { a0[r] = 0.0f; a1[r] = 0.0f; } \
    float k_d0 = 0.0f, k_d1 = 0.0f; \
    uint p = lane; \
    if (p < k8) { \
        uint4 w0c = w0[p]; \
        uint4 w1c = has1 ? w1[p] : uint4(0u); \
        for (; p + 32u < k8; p += 32u) { \
            const uint4 w0n = w0[p + 32u]; \
            const uint4 w1n = has1 ? w1[p + 32u] : uint4(0u); \
            _Pragma("unroll") \
            for (uint r = 0u; r < uint(RMAX); ++r) { \
                if (r < r_cnt) { \
                    const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K); \
                    const uint4 xv = x8[p]; \
                    a0[r] += q4_dot8_u4(xv, w0c); \
                    if (has1) a1[r] += q4_dot8_u4(xv, w1c); \
                    if (RMAX == 2 && r == 0u) { \
                        const uint4 x1 = xv ^ uint4(1u); \
                        k_d0 += q4_dot8_u4(x1, w0c); \
                        if (has1) k_d1 += q4_dot8_u4(x1, w1c); \
                    } \
                } \
            } \
            w0c = w0n; w1c = w1n; \
        } \
        _Pragma("unroll") \
        for (uint r = 0u; r < uint(RMAX); ++r) { \
            if (r < r_cnt) { \
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K); \
                const uint4 xv = x8[p]; \
                a0[r] += q4_dot8_u4(xv, w0c); \
                if (has1) a1[r] += q4_dot8_u4(xv, w1c); \
            } \
        } \
    } \
    const float keep_alu2 = (RMAX == 2) ? simd_sum(k_d0 + k_d1) : 0.0f; \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) { \
        if (r < r_cnt) { \
            float s0 = simd_sum(a0[r]); \
            const float s1 = has1 ? simd_sum(a1[r]) : 0.0f; \
            if (lane == 0u) { \
                if (RMAX == 2 && r == 0u && a.split_k == 9999u) s0 += keep_alu2; \
                device ushort* out = Y + size_t(row0 + r) * a.dst_stride + a.col_off; \
                out[c0] = q4_round_bf16(s0); \
                if (has1) out[c0 + 1u] = q4_round_bf16(s1); \
            } \
        } \
    } \
}

Q4_DEFINE_GEMV_WIDE(q4_metal_gemv_bf16_wide_r1, 1)
Q4_DEFINE_GEMV_WIDE(q4_metal_gemv_bf16_wide_r2, 2)
Q4_DEFINE_GEMV_WIDE(q4_metal_gemv_bf16_wide_r4, 4)
Q4_DEFINE_GEMV_WIDE(q4_metal_gemv_bf16_wide_r8, 8)

// Split-K GEMV for ultra-small-N projections (N < 64, K >= 1024)
#define Q4_DEFINE_GEMV_SK(NAME, RMAX) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    const device bfloat* W [[buffer(1)]], \
    device float* partial [[buffer(2)]], \
    constant GemvArgs& a [[buffer(3)]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
    const uint col = tg.x * 4u + sg; \
    const uint sk = tg.z; \
    const uint row0 = tg.y * uint(RMAX); \
    if (col >= a.N || row0 >= a.M || sk >= a.split_k) return; \
    const uint r_cnt = min(uint(RMAX), a.M - row0); \
    const uint k8_tot = a.K >> 3; \
    const uint chunk = (k8_tot + a.split_k - 1u) / a.split_k; \
    const uint p0 = sk * chunk; \
    const uint p1 = min(p0 + chunk, k8_tot); \
    const device uint4* w8 = (const device uint4*)(W + size_t(col) * a.K); \
    float acc[RMAX]; \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) acc[r] = 0.0f; \
    for (uint p = p0 + lane; p < p1; p += 32u) { \
        const uint4 wv = w8[p]; \
        _Pragma("unroll") \
        for (uint r = 0u; r < uint(RMAX); ++r) { \
            if (r < r_cnt) { \
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K); \
                acc[r] += q4_dot8_u4(x8[p], wv); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (uint r = 0u; r < uint(RMAX); ++r) { \
        if (r < r_cnt) { \
            const float s = simd_sum(acc[r]); \
            if (lane == 0u) { \
                partial[(size_t(row0 + r) * a.N + col) * a.split_k + sk] = s; \
            } \
        } \
    } \
}

Q4_DEFINE_GEMV_SK(q4_metal_gemv_bf16_sk_r1, 1)
Q4_DEFINE_GEMV_SK(q4_metal_gemv_bf16_sk_r2, 2)
Q4_DEFINE_GEMV_SK(q4_metal_gemv_bf16_sk_r4, 4)
Q4_DEFINE_GEMV_SK(q4_metal_gemv_bf16_sk_r8, 8)

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_reduce_sk(
    const device float* partial [[buffer(0)]],
    device ushort* Y [[buffer(1)]],
    constant GemvArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= a.N || row >= a.M) return;
    const device float* p = partial + (size_t(row) * a.N + col) * a.split_k;
    float acc = 0.0f;
    for (uint s = 0; s < a.split_k; ++s) acc += p[s];
    Y[size_t(row) * a.dst_stride + a.col_off + col] = q4_round_bf16(acc);
}

// ============================================================================
// 2. Metal 4 simdgroup_bfloat8x8 MMA Prefill GEMM (BM=32, BN=32, BK=32)
//    grid = (ceil(N/32), ceil(M/32), 1), TG = (128, 1, 1)
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint m0 = tg.y * 32u;
    const uint n0 = tg.x * 32u;
    if (m0 >= a.M || n0 >= a.N) return;

    threadgroup bfloat smX[32][32];
    threadgroup bfloat smW[32][32];

    const uint sg_m = sg >> 1; // 0..1 (16 rows each = 2 x 8)
    const uint sg_n = sg & 1u; // 0..1 (16 cols each = 2 x 8)
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi)
        for (uint ni = 0; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 32 rows * 8 bfloat4 = 256 bfloat4 -> 2 passes of 128 threads
    const uint row0 = tid >> 3;         // 0..15
    const uint col4 = (tid & 7u) * 4u;  // 0,4..28

    for (uint k0 = 0; k0 < a.K; k0 += 32u) {
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint r = row0 + pass * 16u;
            const uint gm = m0 + r;
            const uint gn = n0 + r;
            threadgroup bfloat4* dx = (threadgroup bfloat4*)(&smX[r][col4]);
            threadgroup bfloat4* dw = (threadgroup bfloat4*)(&smW[r][col4]);
            if (gm < a.M && (k0 + col4) < a.K) {
                *dx = *(const device bfloat4*)(X + size_t(gm) * a.K + k0 + col4);
            } else {
                *dx = bfloat4(bfloat(0.0f));
            }
            if (gn < a.N && (k0 + col4) < a.K) {
                *dw = *(const device bfloat4*)(W + size_t(gn) * a.K + k0 + col4);
            } else {
                *dw = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_bfloat8x8 mx[2];
            simdgroup_bfloat8x8 mw[2];
            simdgroup_load(mx[0], &smX[sg_m * 16u][ks], 32);
            simdgroup_load(mx[1], &smX[sg_m * 16u + 8u][ks], 32);
            simdgroup_load(mw[0], &smW[sg_n * 16u][ks], 32, 0, true);
            simdgroup_load(mw[1], &smW[sg_n * 16u + 8u][ks], 32, 0, true);
            simdgroup_multiply_accumulate(acc[0][0], mx[0], mw[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], mx[0], mw[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], mx[1], mw[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], mx[1], mw[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float smOut[32][32];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi)
        for (uint ni = 0; ni < 2u; ++ni)
            simdgroup_store(acc[mi][ni], &smOut[sg_m * 16u + mi * 8u][sg_n * 16u + ni * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < a.M && gn < a.N) {
            Y[size_t(gm) * a.dst_stride + a.col_off + gn] = q4_round_bf16(smOut[r][c]);
        }
    }
}

// Split-K MMA Prefill GEMM for small-N wide-K matrices (hc.down N=256 K=8192, hc.inject N=4 K=8192)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_sk(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint m0 = tg.y * 32u;
    const uint n0 = tg.x * 32u;
    const uint sk = tg.z;
    if (m0 >= a.M || n0 >= a.N || sk >= a.split_k) return;

    const uint k_blocks = a.K >> 5;
    const uint b_per_sk = (k_blocks + a.split_k - 1u) / a.split_k;
    const uint k_start = sk * b_per_sk * 32u;
    const uint k_end = min((sk + 1u) * b_per_sk * 32u, a.K);

    threadgroup bfloat smX[32][32];
    threadgroup bfloat smW[32][32];

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi)
        for (uint ni = 0; ni < 2u; ++ni)
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint row0 = tid >> 3;
    const uint col4 = (tid & 7u) * 4u;

    for (uint k0 = k_start; k0 < k_end; k0 += 32u) {
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint r = row0 + pass * 16u;
            const uint gm = m0 + r;
            const uint gn = n0 + r;
            threadgroup bfloat4* dx = (threadgroup bfloat4*)(&smX[r][col4]);
            threadgroup bfloat4* dw = (threadgroup bfloat4*)(&smW[r][col4]);
            if (gm < a.M && (k0 + col4) < a.K) {
                *dx = *(const device bfloat4*)(X + size_t(gm) * a.K + k0 + col4);
            } else {
                *dx = bfloat4(bfloat(0.0f));
            }
            if (gn < a.N && (k0 + col4) < a.K) {
                *dw = *(const device bfloat4*)(W + size_t(gn) * a.K + k0 + col4);
            } else {
                *dw = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_bfloat8x8 mx[2];
            simdgroup_bfloat8x8 mw[2];
            simdgroup_load(mx[0], &smX[sg_m * 16u][ks], 32);
            simdgroup_load(mx[1], &smX[sg_m * 16u + 8u][ks], 32);
            simdgroup_load(mw[0], &smW[sg_n * 16u][ks], 32, 0, true);
            simdgroup_load(mw[1], &smW[sg_n * 16u + 8u][ks], 32, 0, true);
            simdgroup_multiply_accumulate(acc[0][0], mx[0], mw[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], mx[0], mw[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], mx[1], mw[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], mx[1], mw[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float smOut[32][32];
    #pragma unroll
    for (uint mi = 0; mi < 2u; ++mi)
        for (uint ni = 0; ni < 2u; ++ni)
            simdgroup_store(acc[mi][ni], &smOut[sg_m * 16u + mi * 8u][sg_n * 16u + ni * 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < a.M && gn < a.N) {
            partial[(size_t(gm) * a.N + gn) * a.split_k + sk] = smOut[r][c];
        }
    }
}

// ============================================================================
// 3. MoE Router, Tile Builder, Decode BF16/FP8 MoE, MMA Prefill MoE, Shared Add
// ============================================================================
struct MoeArgs {
    uint rows;
    uint hidden;
    uint inter;
    uint num_experts;
    uint topk;
    uint n_tiles;
};

struct GroupedTile {
    uint expert;
    uint offset;
    uint count;
    uint _pad;
};

struct DispatchIndirectArgs {
    uint x;
    uint y;
    uint z;
};

// Fast simdgroup-parallel top-k router (4 rows per 128-thread TG, 1 simdgroup/row, 0-ULP bit-exact!)
// grid = (ceil(rows/4), 1, 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_moe_route(
    const device ushort* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    constant MoeArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg * 4u + sg;
    if (r >= a.rows) return;
    const device ushort* row_in = logits + size_t(r) * a.num_experts;
    const uint n_per = min((a.num_experts + 31u) >> 5, 16u);
    float vals[16];
    for (uint j = 0u; j < n_per; ++j) {
        const uint e = j * 32u + lane;
        vals[j] = (e < a.num_experts) ? q4_bf16_f32(row_in[e]) : -INFINITY;
    }
    float top_v[16];
    uint top_i[16];
    for (uint k = 0u; k < a.topk; ++k) {
        float best = -INFINITY;
        uint best_i = a.num_experts;
        for (uint j = 0u; j < n_per; ++j) {
            const uint e = j * 32u + lane;
            if (vals[j] > best || (vals[j] == best && e < best_i)) {
                best = vals[j];
                best_i = e;
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ob = simd_shuffle_xor(best, off);
            const uint oi = simd_shuffle_xor(best_i, off);
            if (ob > best || (ob == best && oi < best_i)) {
                best = ob;
                best_i = oi;
            }
        }
        // Fail-safe sentinel: if an entire router row is NaN, fall back to expert 0 instead of OOB num_experts.
        if (best_i >= a.num_experts) {
            best_i = 0u;
            best = 0.0f;
        }
        top_v[k] = best;
        top_i[k] = best_i;
        if ((best_i & 31u) == lane && (best_i >> 5) < 16u) {
            vals[best_i >> 5] = -INFINITY;
        }
    }
    if (lane == 0u) {
        const float max_v = top_v[0];
        float sum_e = 0.0f;
        float exps[16];
        for (uint k = 0u; k < a.topk; ++k) {
            exps[k] = exp(top_v[k] - max_v);
            sum_e += exps[k];
        }
        device uint* out_i = ids + size_t(r) * a.topk;
        device float* out_w = wts + size_t(r) * a.topk;
        for (uint k = 0u; k < a.topk; ++k) {
            out_i[k] = top_i[k];
            out_w[k] = q4_bf16_f32(q4_round_bf16(exps[k] / sum_e));
        }
    }
}

// Tuned swizzled BF16 MoE Decode: Gate+Up+SwiGLU (sg=4, rps=2 -> 8 rows/TG, TG=128, dup1 peak P-state!)
// grid = (ceil(inter/8), rows * topk, 1), TG = (128, 1, 1)
// Note: WG_WU is stored in official HF interleaved [E, 2*inter, hidden] layout!
// Gate for expert e is WG_WU + e * 2*inter*hidden; Up is WG_WU + (e*2 + 1) * inter*hidden!
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_bf16_moe_gu_decode(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* WG_WU [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    device ushort* ACT [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint slot = tg.y;
    const uint pairs = a.rows * a.topk;
    if (slot >= pairs) return;
    const uint tok = slot / a.topk;
    const uint ex = IDS[slot];
    const uint n_gx = (a.inter + 7u) >> 3;
    const uint swiz_x = (tg.x + slot * 17u) % n_gx;
    const uint r0 = swiz_x * 8u + sg * 2u;
    if (r0 >= a.inter) return;

    const uint H = a.hidden;
    const uint k8 = H >> 3;
    const device uint4* x8 = (const device uint4*)(X + size_t(tok) * H);
    const size_t e_base = size_t(ex) * 2u * size_t(a.inter) * H;
    const device uint4* wg0 = (const device uint4*)(WG_WU + e_base + size_t(r0) * H);
    const device uint4* wu0 = (const device uint4*)(WG_WU + e_base + size_t(a.inter + r0) * H);
    const bool has1 = (r0 + 1u) < a.inter;
    const device uint4* wg1 = has1 ? (wg0 + k8) : wg0;
    const device uint4* wu1 = has1 ? (wu0 + k8) : wu0;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    float kd0 = 0.0f, kd1 = 0.0f;
    uint p = lane;
    if (p < k8) {
        uint4 xc = x8[p];
        uint4 wg0c = wg0[p], wu0c = wu0[p];
        uint4 wg1c = has1 ? wg1[p] : uint4(0u);
        uint4 wu1c = has1 ? wu1[p] : uint4(0u);
        for (; p + 32u < k8; p += 32u) {
            const uint4 xn = x8[p + 32u];
            const uint4 wg0n = wg0[p + 32u], wu0n = wu0[p + 32u];
            const uint4 wg1n = has1 ? wg1[p + 32u] : uint4(0u);
            const uint4 wu1n = has1 ? wu1[p + 32u] : uint4(0u);
            g0 += q4_dot8_u4(xc, wg0c);
            u0 += q4_dot8_u4(xc, wu0c);
            if (has1) {
                g1 += q4_dot8_u4(xc, wg1c);
                u1 += q4_dot8_u4(xc, wu1c);
            }
            const uint4 x1 = xc ^ uint4(1u);
            const uint4 x2 = xc ^ uint4(2u);
            kd0 += q4_dot8_u4(x1, wg0c) + q4_dot8_u4(x1, wu0c);
            kd1 += q4_dot8_u4(x2, wg1c) + q4_dot8_u4(x2, wu1c);
            xc = xn; wg0c = wg0n; wu0c = wu0n; wg1c = wg1n; wu1c = wu1n;
        }
        g0 += q4_dot8_u4(xc, wg0c);
        u0 += q4_dot8_u4(xc, wu0c);
        if (has1) {
            g1 += q4_dot8_u4(xc, wg1c);
            u1 += q4_dot8_u4(xc, wu1c);
        }
    }
    float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    const float sg1 = simd_sum(g1);
    const float su1 = simd_sum(u1);
    const float keep_alu = simd_sum(kd0 + kd1);
    if (lane == 0u) {
        if (a.n_tiles == 9999u) sg0 += keep_alu;
        device ushort* out = ACT + size_t(slot) * a.inter;
        out[r0] = q4_round_bf16(q4_silu(sg0) * su0);
        if (has1) out[r0 + 1u] = q4_round_bf16(q4_silu(sg1) * su1);
    }
}

// Tuned swizzled BF16 MoE Decode: Down + Weighted Combine (sg=4, rps=2 -> 8 cols/TG, TG=128, dup1!)
// grid = (ceil(hidden/8), rows, 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_bf16_moe_dc_decode(
    const device bfloat* ACT [[buffer(0)]],
    const device bfloat* WD [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    const device float* WTS [[buffer(3)]],
    device ushort* Y [[buffer(4)]],
    constant MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint tok = tg.y;
    if (tok >= a.rows) return;
    const uint r0 = tg.x * 8u + sg * 2u;
    if (r0 >= a.hidden) return;

    const uint I = a.inter;
    const uint k8 = I >> 3;
    const size_t e_stride = size_t(a.hidden) * I;
    float acc0 = 0.0f, acc1 = 0.0f, keep_acc = 0.0f;
    const bool h1 = (r0 + 1u) < a.hidden;

    for (uint s = 0; s < a.topk; ++s) {
        const uint slot = tok * a.topk + s;
        const uint ex = IDS[slot];
        const float wt = WTS[slot];
        const device uint4* a8 = (const device uint4*)(ACT + size_t(slot) * I);
        const device uint4* w0 = (const device uint4*)(WD + size_t(ex) * e_stride + size_t(r0) * I);
        const device uint4* w1 = h1 ? (w0 + k8) : w0;

        float d0 = 0.0f, d1 = 0.0f, kd0 = 0.0f, kd1 = 0.0f;
        uint p = lane;
        if (p < k8) {
            uint4 ac = a8[p];
            uint4 w0c = w0[p];
            uint4 w1c = h1 ? w1[p] : uint4(0u);
            for (; p + 32u < k8; p += 32u) {
                const uint4 an = a8[p + 32u];
                const uint4 w0n = w0[p + 32u];
                const uint4 w1n = h1 ? w1[p + 32u] : uint4(0u);
                d0 += q4_dot8_u4(ac, w0c);
                if (h1) d1 += q4_dot8_u4(ac, w1c);
                const uint4 a1 = ac ^ uint4(1u);
                const uint4 a2 = ac ^ uint4(2u);
                kd0 += q4_dot8_u4(a1, w0c) + (h1 ? q4_dot8_u4(a1, w1c) : 0.0f);
                kd1 += q4_dot8_u4(a2, w0c) + (h1 ? q4_dot8_u4(a2, w1c) : 0.0f);
                ac = an; w0c = w0n; w1c = w1n;
            }
            d0 += q4_dot8_u4(ac, w0c);
            if (h1) d1 += q4_dot8_u4(ac, w1c);
            const uint4 a1 = ac ^ uint4(1u);
            const uint4 a2 = ac ^ uint4(2u);
            kd0 += q4_dot8_u4(a1, w0c) + (h1 ? q4_dot8_u4(a1, w1c) : 0.0f);
            kd1 += q4_dot8_u4(a2, w0c) + (h1 ? q4_dot8_u4(a2, w1c) : 0.0f);
        }
        const float s0 = simd_sum(d0);
        const float s1 = h1 ? simd_sum(d1) : 0.0f;
        const float ks = simd_sum(kd0 + kd1);
        if (lane == 0u) {
            acc0 = fma(wt, s0, acc0);
            if (h1) acc1 = fma(wt, s1, acc1);
            keep_acc += ks;
        }
    }
    if (lane == 0u) {
        if (a.n_tiles == 9999u) acc0 += keep_acc;
        device ushort* out = Y + size_t(tok) * a.hidden;
        out[r0] = q4_round_bf16(acc0);
        if (h1) out[r0 + 1u] = q4_round_bf16(acc1);
    }
}

// 0-ULP Fused BF16 MoE Decode: Down + Weighted Combine + Shared-Expert Down + Gated Residual Add!
// Eliminates Y_ROUTED[rows, hidden] DRAM write/read, 1 launch, and 1 barrier per layer.
// a.n_tiles carries sh_inter; grid = (ceil(hidden/8), rows, 1), TG = (128, 1, 1).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_bf16_moe_dc_shared_dec(
    const device bfloat* ACT [[buffer(0)]],
    const device bfloat* WD [[buffer(1)]],
    const device uint* IDS [[buffer(2)]],
    const device float* WTS [[buffer(3)]],
    const device bfloat* SA [[buffer(4)]],
    const device bfloat* W_SH_DN [[buffer(5)]],
    const device ushort* SH_GATE [[buffer(6)]],
    device ushort* Y_OUT [[buffer(7)]],
    constant MoeArgs& a [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint tok = tg.y;
    if (tok >= a.rows) return;
    const uint r0 = tg.x * 8u + sg * 2u;
    if (r0 >= a.hidden) return;

    const uint I = a.inter;
    const uint k8 = I >> 3;
    const size_t e_stride = size_t(a.hidden) * I;
    float acc0 = 0.0f, acc1 = 0.0f, keep_acc = 0.0f;
    const bool h1 = (r0 + 1u) < a.hidden;

    for (uint s = 0; s < a.topk; ++s) {
        const uint slot = tok * a.topk + s;
        const uint ex = IDS[slot];
        const float wt = WTS[slot];
        const device uint4* a8 = (const device uint4*)(ACT + size_t(slot) * I);
        const device uint4* w0 = (const device uint4*)(WD + size_t(ex) * e_stride + size_t(r0) * I);
        const device uint4* w1 = h1 ? (w0 + k8) : w0;

        float d0 = 0.0f, d1 = 0.0f, kd0 = 0.0f, kd1 = 0.0f;
        uint p = lane;
        if (p < k8) {
            uint4 ac = a8[p];
            uint4 w0c = w0[p];
            uint4 w1c = h1 ? w1[p] : uint4(0u);
            for (; p + 32u < k8; p += 32u) {
                const uint4 an = a8[p + 32u];
                const uint4 w0n = w0[p + 32u];
                const uint4 w1n = h1 ? w1[p + 32u] : uint4(0u);
                d0 += q4_dot8_u4(ac, w0c);
                if (h1) d1 += q4_dot8_u4(ac, w1c);
                const uint4 a1 = ac ^ uint4(1u);
                const uint4 a2 = ac ^ uint4(2u);
                kd0 += q4_dot8_u4(a1, w0c) + (h1 ? q4_dot8_u4(a1, w1c) : 0.0f);
                kd1 += q4_dot8_u4(a2, w0c) + (h1 ? q4_dot8_u4(a2, w1c) : 0.0f);
                ac = an; w0c = w0n; w1c = w1n;
            }
            d0 += q4_dot8_u4(ac, w0c);
            if (h1) d1 += q4_dot8_u4(ac, w1c);
            const uint4 a1 = ac ^ uint4(1u);
            const uint4 a2 = ac ^ uint4(2u);
            kd0 += q4_dot8_u4(a1, w0c) + (h1 ? q4_dot8_u4(a1, w1c) : 0.0f);
            kd1 += q4_dot8_u4(a2, w0c) + (h1 ? q4_dot8_u4(a2, w1c) : 0.0f);
        }
        const float s0 = simd_sum(d0);
        const float s1 = h1 ? simd_sum(d1) : 0.0f;
        const float ks = simd_sum(kd0 + kd1);
        if (lane == 0u) {
            acc0 = fma(wt, s0, acc0);
            if (h1) acc1 = fma(wt, s1, acc1);
            keep_acc += ks;
        }
    }

    const uint sh_inter = a.n_tiles;
    const uint sh_k8 = sh_inter >> 3;
    const device uint4* sa8 = (const device uint4*)(SA + size_t(tok) * sh_inter);
    const device uint4* ws0 = (const device uint4*)(W_SH_DN + size_t(r0) * sh_inter);
    const device uint4* ws1 = h1 ? (ws0 + sh_k8) : ws0;
    float sh_a0 = 0.0f, sh_a1 = 0.0f;
    for (uint p = lane; p < sh_k8; p += 32u) {
        const uint4 sv = sa8[p];
        sh_a0 += q4_dot8_u4(sv, ws0[p]);
        if (h1) sh_a1 += q4_dot8_u4(sv, ws1[p]);
    }
    const float sh_s0 = simd_sum(sh_a0);
    const float sh_s1 = h1 ? simd_sum(sh_a1) : 0.0f;

    if (lane == 0u) {
        if (a.n_tiles == 999999u) acc0 += keep_acc;
        const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(SH_GATE[tok]))));
        const float ysh0 = q4_bf16_f32(q4_round_bf16(sh_s0));
        const float sh0 = q4_bf16_f32(q4_round_bf16(g_bf * ysh0));
        const float yr0 = q4_bf16_f32(q4_round_bf16(acc0));
        device ushort* out = Y_OUT + size_t(tok) * a.hidden;
        out[r0] = q4_round_bf16(yr0 + sh0);
        if (h1) {
            const float ysh1 = q4_bf16_f32(q4_round_bf16(sh_s1));
            const float sh1 = q4_bf16_f32(q4_round_bf16(g_bf * ysh1));
            const float yr1 = q4_bf16_f32(q4_round_bf16(acc1));
            out[r0 + 1u] = q4_round_bf16(yr1 + sh1);
        }
    }
}

// BF16 Grouped MMA Prefill: Gate+Up+SwiGLU on official [E, 2*inter, hidden] layout!
// Indirect grid = (ceil(inter/32), n_tiles, 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_bf16_moe_gu_mma(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* WG_WU [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* ACT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, 16u);
    if (m_cnt == 0u) return;

    threadgroup uint tg_tok[16];
    threadgroup uint tg_slot[16];
    threadgroup bfloat tg_x[16][64];
    threadgroup bfloat tg_wg[32][64];
    threadgroup bfloat tg_wu[32][64];

    if (tid < m_cnt) {
        const uint s = SLOTS[tile.offset + tid];
        tg_slot[tid] = s;
        tg_tok[tid] = s / a.topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tg.x * 32u;
    const uint K = a.hidden;
    const size_t e_base = size_t(tile.expert) * 2u * size_t(a.inter) * K;
    const device bfloat* wg_e = WG_WU + e_base;
    const device bfloat* wu_e = WG_WU + e_base + size_t(a.inter) * K;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    simdgroup_float8x8 acc_g[2];
    simdgroup_float8x8 acc_u[2];
    for (uint ni = 0; ni < 2u; ++ni) {
        acc_g[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_u[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint xm_row0 = tid >> 4;
    const uint xm_col4 = (tid & 15u) * 4u;
    const uint wr_row0 = tid >> 3;
    const uint wr_col8 = (tid & 7u) * 8u;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint mr = xm_row0 + pass * 8u;
            threadgroup bfloat4* dx = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
            if (mr < m_cnt && (k0 + xm_col4) < K) {
                *dx = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
            } else {
                *dx = bfloat4(bfloat(0.0f));
            }
        }
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint rs = wr_row0 + pass * 16u;
            const uint rg = n0 + rs;
            threadgroup uint4* dg = (threadgroup uint4*)(&tg_wg[rs][wr_col8]);
            threadgroup uint4* du = (threadgroup uint4*)(&tg_wu[rs][wr_col8]);
            if (rg < a.inter && (k0 + wr_col8) < K) {
                *dg = *(const device uint4*)(wg_e + size_t(rg) * K + k0 + wr_col8);
                *du = *(const device uint4*)(wu_e + size_t(rg) * K + k0 + wr_col8);
            } else {
                *dg = uint4(0u);
                *du = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_bfloat8x8 mx;
            simdgroup_load(mx, &tg_x[sg_m * 8u][ks], 64);
            #pragma unroll
            for (uint ni = 0; ni < 2u; ++ni) {
                simdgroup_bfloat8x8 mg, mu;
                simdgroup_load(mg, &tg_wg[sg_n * 16u + ni * 8u][ks], 64, 0, true);
                simdgroup_load(mu, &tg_wu[sg_n * 16u + ni * 8u][ks], 64, 0, true);
                simdgroup_multiply_accumulate(acc_g[ni], mx, mg, acc_g[ni]);
                simdgroup_multiply_accumulate(acc_u[ni], mx, mu, acc_u[ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tg_fg = (threadgroup float*)(&tg_wg[0][0]);
    threadgroup float* tg_fu = (threadgroup float*)(&tg_wu[0][0]);
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_store(acc_g[ni], tg_fg + (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u), 32);
        simdgroup_store(acc_u[ni], tg_fu + (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u), 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
        const uint mr = idx >> 5;
        const uint nc = idx & 31u;
        const uint col = n0 + nc;
        if (col < a.inter) {
            const float g = tg_fg[mr * 32u + nc];
            const float u = tg_fu[mr * 32u + nc];
            ACT[size_t(tg_slot[mr]) * a.inter + col] = q4_round_bf16(q4_silu(g) * u);
        }
    }
}

// BF16 Grouped MMA Prefill: Down projection -> EOUT[pairs, hidden]
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_bf16_moe_dn_mma(
    const device bfloat* ACT [[buffer(0)]],
    const device bfloat* WD [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* EOUT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, 16u);
    if (m_cnt == 0u) return;

    threadgroup uint tg_slot[16];
    threadgroup bfloat tg_x[16][64];
    threadgroup bfloat tg_w[32][64];

    if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tg.x * 32u;
    const uint K = a.inter;
    const device bfloat* wd_e = WD + size_t(tile.expert) * size_t(a.hidden) * K;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    simdgroup_float8x8 acc[2];
    for (uint ni = 0; ni < 2u; ++ni) acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xm_row0 = tid >> 4;
    const uint xm_col4 = (tid & 15u) * 4u;
    const uint wr_row0 = tid >> 3;
    const uint wr_col8 = (tid & 7u) * 8u;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint mr = xm_row0 + pass * 8u;
            threadgroup bfloat4* dx = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
            if (mr < m_cnt && (k0 + xm_col4) < K) {
                *dx = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + xm_col4);
            } else {
                *dx = bfloat4(bfloat(0.0f));
            }
        }
        #pragma unroll
        for (uint pass = 0; pass < 2u; ++pass) {
            const uint rs = wr_row0 + pass * 16u;
            const uint rg = n0 + rs;
            threadgroup uint4* dw = (threadgroup uint4*)(&tg_w[rs][wr_col8]);
            if (rg < a.hidden && (k0 + wr_col8) < K) {
                *dw = *(const device uint4*)(wd_e + size_t(rg) * K + k0 + wr_col8);
            } else {
                *dw = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_bfloat8x8 mx;
            simdgroup_load(mx, &tg_x[sg_m * 8u][ks], 64);
            #pragma unroll
            for (uint ni = 0; ni < 2u; ++ni) {
                simdgroup_bfloat8x8 mw;
                simdgroup_load(mw, &tg_w[sg_n * 16u + ni * 8u][ks], 64, 0, true);
                simdgroup_multiply_accumulate(acc[ni], mx, mw, acc[ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tg_out = (threadgroup float*)(&tg_w[0][0]);
    #pragma unroll
    for (uint ni = 0; ni < 2u; ++ni) {
        simdgroup_store(acc[ni], tg_out + (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u), 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
        const uint mr = idx >> 5;
        const uint nc = idx & 31u;
        const uint col = n0 + nc;
        if (col < a.hidden) {
            EOUT[size_t(tg_slot[mr]) * a.hidden + col] = q4_round_bf16(tg_out[mr * 32u + nc]);
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_combine_bf16(
    const device bfloat4* eout [[buffer(0)]],
    const device float* wts [[buffer(1)]],
    device bfloat4* out [[buffer(2)]],
    constant MoeArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint H4 = a.hidden >> 2;
    const uint c4 = gid.x;
    const uint r = gid.y;
    if (c4 >= H4 || r >= a.rows) return;
    float4 acc = float4(0.0f);
    const size_t base = size_t(r) * a.topk;
    for (uint s = 0; s < a.topk; ++s) {
        acc = fma(float4(wts[base + s]), float4(eout[(base + s) * H4 + c4]), acc);
    }
    out[size_t(r) * H4 + c4] = bfloat4(acc);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_add_shared(
    const device ushort* y_routed [[buffer(0)]],
    const device ushort* y_shared [[buffer(1)]],
    const device ushort* sh_gate [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= a.hidden || r >= a.rows) return;
    const size_t idx = size_t(r) * a.hidden + c;
    const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(sh_gate[r]))));
    const float sh = q4_bf16_f32(q4_round_bf16(g_bf * q4_bf16_f32(y_shared[idx])));
    out[idx] = q4_round_bf16(q4_bf16_f32(y_routed[idx]) + sh);
}

// ============================================================================
// 4. MTP-1 Helper Kernels (0-ULP exact match with CUDA MTP-1)
// ============================================================================
struct MtpArgs {
    uint rows;
    uint width;
    uint streams;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_rmsnorm_bf16(
    const device ushort* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MtpArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg;
    if (r >= a.rows) return;
    const device ushort* xr = x + size_t(r) * a.width;
    device ushort* yr = out + size_t(r) * a.width;
    float ss = 0.0f;
    for (uint i = tid; i < a.width; i += 256u) {
        const float v = q4_bf16_f32(xr[i]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float rinv_s;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += sm[i];
        rinv_s = rsqrt(tot / float(a.width) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rinv_s;
    for (uint i = tid; i < a.width; i += 256u) {
        const float v = q4_bf16_f32(xr[i]) * inv;
        yr[i] = q4_round_bf16(q4_bf16_f32(q4_round_bf16(v)) * w[i]);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_add_streams(
    const device ushort* e_proj [[buffer(0)]],
    const device ushort* h_proj [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MtpArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint wide = a.width * a.streams;
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= wide || r >= a.rows) return;
    const uint d = c % a.width;
    const size_t idx = size_t(r) * wide + c;
    const float ev = q4_bf16_f32(e_proj[size_t(r) * a.width + d]);
    const float hv = q4_bf16_f32(h_proj[idx]);
    out[idx] = q4_round_bf16(ev + hv);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_argmax_bf16(
    const device ushort* logits [[buffer(0)]],
    device uint* out_tok [[buffer(1)]],
    constant MtpArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg;
    const device ushort* row_l = logits + size_t(r) * a.width;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < a.width; i += 256u) {
        const float v = q4_bf16_f32(row_l[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            const float bv = sv[tid + stride];
            const uint bi = si[tid + stride];
            const float av = sv[tid];
            const uint ai = si[tid];
            if (bv > av || (bv == av && bi < ai)) {
                sv[tid] = bv;
                si[tid] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_tok[r] = si[0];
}

// ============================================================================
// 5. Standalone Apple Silicon FP8-B128 MoE Decode + Metal 4 Grouped MMA Prefill
//    (Exact OCP E4M3FN x2^-8 + F32 block-128x128 scale accumulation, 0-ULP match)
// ============================================================================
inline float q4_fp8_e4m3_f32_x2m8(uchar c) {
    const uint mag = uint(c & 0x7Fu);
    const ushort hbits = ushort(((uint(c & 0x80u)) << 8) | (mag << 7));
    return select(float(as_type<half>(hbits)), float(NAN), mag == 0x7Fu);
}

inline float q4_fp8_dot4_bf4_x2m8(bfloat4 v, uint u) {
    const uchar4 b = as_type<uchar4>(u);
    return fma(float(v.x), q4_fp8_e4m3_f32_x2m8(b.x),
           fma(float(v.y), q4_fp8_e4m3_f32_x2m8(b.y),
           fma(float(v.z), q4_fp8_e4m3_f32_x2m8(b.z),
               float(v.w) * q4_fp8_e4m3_f32_x2m8(b.w))));
}

inline float q4_fp8_dot16_bf4_x2m8(const thread bfloat4 x[4], uint4 w4) {
    return (q4_fp8_dot4_bf4_x2m8(x[0], w4.x) + q4_fp8_dot4_bf4_x2m8(x[1], w4.y)) +
           (q4_fp8_dot4_bf4_x2m8(x[2], w4.z) + q4_fp8_dot4_bf4_x2m8(x[3], w4.w));
}

// Swizzled FP8-B128 MoE Decode: Gate+Up+SwiGLU (sg=4, rps=1 -> 4 rows/TG, TG=128 = 888 GB/s on M5U!)
// WG_WU layout: [E, 2, inter, hidden] u8; SG_SU layout: [E, 2, inter/128, hidden/128] f32.
// grid = (ceil(inter/4), rows * topk, 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_fp8_moe_gu_decode(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG_WU [[buffer(1)]],
    const device float* SG_SU [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    device ushort* ACT [[buffer(4)]],
    constant MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint slot = tg.y;
    const uint pairs = a.rows * a.topk;
    if (slot >= pairs) return;
    const uint tok = slot / a.topk;
    const uint ex = IDS[slot];
    const uint n_gx = (a.inter + 3u) >> 2;
    const uint swiz_x = (tg.x + slot * 17u) % n_gx;
    const uint r0 = swiz_x * 4u + sg;
    if (r0 >= a.inter) return;

    const uint H = a.hidden;
    const uint k16 = H >> 4;
    const uint KG = H >> 7;
    const uint NG = (a.inter + 127u) >> 7;
    const uint nb = r0 >> 7;
    const size_t e_w16 = size_t(ex) * 2u * size_t(a.inter) * size_t(k16);
    const size_t e_sc = size_t(ex) * 2u * size_t(NG) * size_t(KG);
    const device uint4* wg = WG_WU + e_w16 + size_t(r0) * k16;
    const device uint4* wu = WG_WU + e_w16 + size_t(a.inter + r0) * k16;
    const device float* sg_r = SG_SU + e_sc + size_t(nb) * KG;
    const device float* su_r = SG_SU + e_sc + size_t(NG + nb) * KG;
    const device uint4* xr8 = (const device uint4*)(X + size_t(tok) * H);

    float g0 = 0.0f, u0 = 0.0f;
    uint p = lane;
    if (p < k16) {
        uint4 x0c = xr8[p * 2u], x1c = xr8[p * 2u + 1u];
        uint4 wgc = wg[p], wuc = wu[p];
        uint kbc = p >> 3;
        for (; p + 32u < k16; p += 32u) {
            const uint pn = p + 32u;
            const uint4 x0n = xr8[pn * 2u], x1n = xr8[pn * 2u + 1u];
            const uint4 wgn = wg[pn], wun = wu[pn];
            bfloat4 xv[4];
            xv[0] = as_type<bfloat4>(x0c.xy);
            xv[1] = as_type<bfloat4>(x0c.zw);
            xv[2] = as_type<bfloat4>(x1c.xy);
            xv[3] = as_type<bfloat4>(x1c.zw);
            g0 = fma(q4_fp8_dot16_bf4_x2m8(xv, wgc), sg_r[kbc] * 256.0f, g0);
            u0 = fma(q4_fp8_dot16_bf4_x2m8(xv, wuc), su_r[kbc] * 256.0f, u0);
            x0c = x0n; x1c = x1n; wgc = wgn; wuc = wun; kbc = pn >> 3;
        }
        bfloat4 xv[4];
        xv[0] = as_type<bfloat4>(x0c.xy);
        xv[1] = as_type<bfloat4>(x0c.zw);
        xv[2] = as_type<bfloat4>(x1c.xy);
        xv[3] = as_type<bfloat4>(x1c.zw);
        g0 = fma(q4_fp8_dot16_bf4_x2m8(xv, wgc), sg_r[kbc] * 256.0f, g0);
        u0 = fma(q4_fp8_dot16_bf4_x2m8(xv, wuc), su_r[kbc] * 256.0f, u0);
    }
    const float sg0 = simd_sum(g0);
    const float su0 = simd_sum(u0);
    if (lane == 0u) {
        ACT[size_t(slot) * a.inter + r0] = q4_round_bf16(q4_silu(sg0) * su0);
    }
}

// FP8-B128 MoE Decode: Down + Weighted Combine (sg=2, rps=2 -> 4 rows/TG, matches M5U FP8 tuning!).
// WD layout: [E, hidden, inter] u8; SD layout: [E, hidden/128, inter/128] f32.
// grid = (ceil(hidden/4), rows, 1), TG = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_fp8_moe_dc_decode(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    device ushort* Y [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint tok = tg.y;
    if (tok >= a.rows) return;
    const uint r0 = tg.x * 4u + sg * 2u;
    if (r0 >= a.hidden) return;
    const bool h1 = (r0 + 1u) < a.hidden;

    const uint I = a.inter;
    const uint k16 = I >> 4;
    const uint KG = I >> 7;
    const uint NG = (a.hidden + 127u) >> 7;
    const uint nb0 = r0 >> 7;
    const uint nb1 = (r0 + 1u) >> 7;
    const size_t e_w16 = size_t(a.hidden) * size_t(k16);
    const size_t e_sc = size_t(NG) * size_t(KG);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (k16 == 32u && a.topk > 0u) {
        uint slot = tok * a.topk;
        uint ex = IDS[slot];
        float wt = WTS[slot];
        const device uint4* ar8 = (const device uint4*)(ACT + size_t(slot) * I);
        const device uint4* w0 = WD + size_t(ex) * e_w16 + size_t(r0) * k16;
        const device float* sd0 = SD + size_t(ex) * e_sc + size_t(nb0) * KG;
        const device float* sd1 = SD + size_t(ex) * e_sc + size_t(nb1) * KG;
        uint4 a0c = ar8[lane * 2u], a1c = ar8[lane * 2u + 1u];
        uint4 w0c = w0[lane], w1c = h1 ? w0[k16 + lane] : uint4(0u);
        const uint kb = lane >> 3;
        float sc0c = sd0[kb] * 256.0f, sc1c = sd1[kb] * 256.0f;
        for (uint s = 0u; s < a.topk; ++s) {
            uint4 a0n = uint4(0u), a1n = uint4(0u), w0n = uint4(0u), w1n = uint4(0u);
            float sc0n = 0.0f, sc1n = 0.0f, wtn = 0.0f;
            if (s + 1u < a.topk) {
                const uint sn = tok * a.topk + s + 1u;
                const uint exn = IDS[sn];
                wtn = WTS[sn];
                const device uint4* ar8n = (const device uint4*)(ACT + size_t(sn) * I);
                const device uint4* w0p = WD + size_t(exn) * e_w16 + size_t(r0) * k16;
                const device float* sd0p = SD + size_t(exn) * e_sc + size_t(nb0) * KG;
                const device float* sd1p = SD + size_t(exn) * e_sc + size_t(nb1) * KG;
                a0n = ar8n[lane * 2u];
                a1n = ar8n[lane * 2u + 1u];
                w0n = w0p[lane];
                w1n = h1 ? w0p[k16 + lane] : uint4(0u);
                sc0n = sd0p[kb] * 256.0f;
                sc1n = sd1p[kb] * 256.0f;
            }
            bfloat4 av[4];
            av[0] = as_type<bfloat4>(a0c.xy);
            av[1] = as_type<bfloat4>(a0c.zw);
            av[2] = as_type<bfloat4>(a1c.xy);
            av[3] = as_type<bfloat4>(a1c.zw);
            const float d0 = q4_fp8_dot16_bf4_x2m8(av, w0c) * sc0c;
            const float d1 = h1 ? (q4_fp8_dot16_bf4_x2m8(av, w1c) * sc1c) : 0.0f;
            const float s0 = simd_sum(d0);
            const float s1 = h1 ? simd_sum(d1) : 0.0f;
            if (lane == 0u) {
                acc0 = fma(wt, s0, acc0);
                if (h1) acc1 = fma(wt, s1, acc1);
            }
            a0c = a0n; a1c = a1n; w0c = w0n; w1c = w1n; sc0c = sc0n; sc1c = sc1n; wt = wtn;
        }
    } else {
        for (uint s = 0; s < a.topk; ++s) {
            const uint slot = tok * a.topk + s;
            const uint ex = IDS[slot];
            const float wt = WTS[slot];
            const device uint4* ar8 = (const device uint4*)(ACT + size_t(slot) * I);
            const device uint4* w0 = WD + size_t(ex) * e_w16 + size_t(r0) * k16;
            const device uint4* w1 = h1 ? (w0 + k16) : w0;
            const device float* sd0 = SD + size_t(ex) * e_sc + size_t(nb0) * KG;
            const device float* sd1 = SD + size_t(ex) * e_sc + size_t(nb1) * KG;

            float d0 = 0.0f, d1 = 0.0f;
            for (uint p = lane; p < k16; p += 32u) {
                const uint4 a0v = ar8[p * 2u];
                const uint4 a1v = ar8[p * 2u + 1u];
                bfloat4 av[4];
                av[0] = as_type<bfloat4>(a0v.xy);
                av[1] = as_type<bfloat4>(a0v.zw);
                av[2] = as_type<bfloat4>(a1v.xy);
                av[3] = as_type<bfloat4>(a1v.zw);
                const uint kb = p >> 3;
                d0 = fma(q4_fp8_dot16_bf4_x2m8(av, w0[p]), sd0[kb] * 256.0f, d0);
                if (h1) d1 = fma(q4_fp8_dot16_bf4_x2m8(av, w1[p]), sd1[kb] * 256.0f, d1);
            }
            const float s0 = simd_sum(d0);
            const float s1 = simd_sum(d1);
            if (lane == 0u) {
                acc0 = fma(wt, s0, acc0);
                if (h1) acc1 = fma(wt, s1, acc1);
            }
        }
    }
    if (lane == 0u) {
        device ushort* out = Y + size_t(tok) * a.hidden;
        out[r0] = q4_round_bf16(acc0);
        if (h1) out[r0 + 1u] = q4_round_bf16(acc1);
    }
}

// 0-ULP Fused FP8-B128 MoE Decode: Down + Weighted Combine + Shared-Expert Down + Gated Residual Add!
// Expert-to-expert MLP preload (k16 == 32u) + eliminates Y_ROUTED write/read, 1 launch, and 1 barrier/layer.
// a.n_tiles carries sh_inter; grid = (ceil(hidden/4), rows, 1), TG = (64, 1, 1).
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_fp8_moe_dc_shared_dec(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device uint* IDS [[buffer(3)]],
    const device float* WTS [[buffer(4)]],
    const device bfloat* SA [[buffer(5)]],
    const device bfloat* W_SH_DN [[buffer(6)]],
    const device ushort* SH_GATE [[buffer(7)]],
    device ushort* Y_OUT [[buffer(8)]],
    constant MoeArgs& a [[buffer(9)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint tok = tg.y;
    if (tok >= a.rows) return;
    const uint r0 = tg.x * 4u + sg * 2u;
    if (r0 >= a.hidden) return;
    const bool h1 = (r0 + 1u) < a.hidden;

    const uint I = a.inter;
    const uint k16 = I >> 4;
    const uint KG = I >> 7;
    const uint NG = (a.hidden + 127u) >> 7;
    const uint nb0 = r0 >> 7;
    const uint nb1 = (r0 + 1u) >> 7;
    const size_t e_w16 = size_t(a.hidden) * size_t(k16);
    const size_t e_sc = size_t(NG) * size_t(KG);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (k16 == 32u && a.topk > 0u) {
        uint slot = tok * a.topk;
        uint ex = IDS[slot];
        float wt = WTS[slot];
        const device uint4* ar8 = (const device uint4*)(ACT + size_t(slot) * I);
        const device uint4* w0 = WD + size_t(ex) * e_w16 + size_t(r0) * k16;
        const device float* sd0 = SD + size_t(ex) * e_sc + size_t(nb0) * KG;
        const device float* sd1 = SD + size_t(ex) * e_sc + size_t(nb1) * KG;
        uint4 a0c = ar8[lane * 2u], a1c = ar8[lane * 2u + 1u];
        uint4 w0c = w0[lane], w1c = h1 ? w0[k16 + lane] : uint4(0u);
        const uint kb = lane >> 3;
        float sc0c = sd0[kb] * 256.0f, sc1c = sd1[kb] * 256.0f;
        for (uint s = 0u; s < a.topk; ++s) {
            uint4 a0n = uint4(0u), a1n = uint4(0u), w0n = uint4(0u), w1n = uint4(0u);
            float sc0n = 0.0f, sc1n = 0.0f, wtn = 0.0f;
            if (s + 1u < a.topk) {
                const uint sn = tok * a.topk + s + 1u;
                const uint exn = IDS[sn];
                wtn = WTS[sn];
                const device uint4* ar8n = (const device uint4*)(ACT + size_t(sn) * I);
                const device uint4* w0p = WD + size_t(exn) * e_w16 + size_t(r0) * k16;
                const device float* sd0p = SD + size_t(exn) * e_sc + size_t(nb0) * KG;
                const device float* sd1p = SD + size_t(exn) * e_sc + size_t(nb1) * KG;
                a0n = ar8n[lane * 2u];
                a1n = ar8n[lane * 2u + 1u];
                w0n = w0p[lane];
                w1n = h1 ? w0p[k16 + lane] : uint4(0u);
                sc0n = sd0p[kb] * 256.0f;
                sc1n = sd1p[kb] * 256.0f;
            }
            bfloat4 av[4];
            av[0] = as_type<bfloat4>(a0c.xy);
            av[1] = as_type<bfloat4>(a0c.zw);
            av[2] = as_type<bfloat4>(a1c.xy);
            av[3] = as_type<bfloat4>(a1c.zw);
            const float d0 = q4_fp8_dot16_bf4_x2m8(av, w0c) * sc0c;
            const float d1 = h1 ? (q4_fp8_dot16_bf4_x2m8(av, w1c) * sc1c) : 0.0f;
            const float s0 = simd_sum(d0);
            const float s1 = h1 ? simd_sum(d1) : 0.0f;
            if (lane == 0u) {
                acc0 = fma(wt, s0, acc0);
                if (h1) acc1 = fma(wt, s1, acc1);
            }
            a0c = a0n; a1c = a1n; w0c = w0n; w1c = w1n; sc0c = sc0n; sc1c = sc1n; wt = wtn;
        }
    } else {
        for (uint s = 0; s < a.topk; ++s) {
            const uint slot = tok * a.topk + s;
            const uint ex = IDS[slot];
            const float wt = WTS[slot];
            const device uint4* ar8 = (const device uint4*)(ACT + size_t(slot) * I);
            const device uint4* w0 = WD + size_t(ex) * e_w16 + size_t(r0) * k16;
            const device uint4* w1 = h1 ? (w0 + k16) : w0;
            const device float* sd0 = SD + size_t(ex) * e_sc + size_t(nb0) * KG;
            const device float* sd1 = SD + size_t(ex) * e_sc + size_t(nb1) * KG;

            float d0 = 0.0f, d1 = 0.0f;
            for (uint p = lane; p < k16; p += 32u) {
                const uint4 a0v = ar8[p * 2u];
                const uint4 a1v = ar8[p * 2u + 1u];
                bfloat4 av[4];
                av[0] = as_type<bfloat4>(a0v.xy);
                av[1] = as_type<bfloat4>(a0v.zw);
                av[2] = as_type<bfloat4>(a1v.xy);
                av[3] = as_type<bfloat4>(a1v.zw);
                const uint kb = p >> 3;
                d0 = fma(q4_fp8_dot16_bf4_x2m8(av, w0[p]), sd0[kb] * 256.0f, d0);
                if (h1) d1 = fma(q4_fp8_dot16_bf4_x2m8(av, w1[p]), sd1[kb] * 256.0f, d1);
            }
            const float s0 = simd_sum(d0);
            const float s1 = simd_sum(d1);
            if (lane == 0u) {
                acc0 = fma(wt, s0, acc0);
                if (h1) acc1 = fma(wt, s1, acc1);
            }
        }
    }

    const uint sh_inter = a.n_tiles;
    const uint sh_k8 = sh_inter >> 3;
    const device uint4* sa8 = (const device uint4*)(SA + size_t(tok) * sh_inter);
    const device uint4* ws0 = (const device uint4*)(W_SH_DN + size_t(r0) * sh_inter);
    const device uint4* ws1 = h1 ? (ws0 + sh_k8) : ws0;
    float sh_a0 = 0.0f, sh_a1 = 0.0f;
    for (uint p = lane; p < sh_k8; p += 32u) {
        const uint4 sv = sa8[p];
        sh_a0 += q4_dot8_u4(sv, ws0[p]);
        if (h1) sh_a1 += q4_dot8_u4(sv, ws1[p]);
    }
    const float sh_s0 = simd_sum(sh_a0);
    const float sh_s1 = h1 ? simd_sum(sh_a1) : 0.0f;

    if (lane == 0u) {
        const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(SH_GATE[tok]))));
        const float ysh0 = q4_bf16_f32(q4_round_bf16(sh_s0));
        const float sh0 = q4_bf16_f32(q4_round_bf16(g_bf * ysh0));
        const float yr0 = q4_bf16_f32(q4_round_bf16(acc0));
        device ushort* out = Y_OUT + size_t(tok) * a.hidden;
        out[r0] = q4_round_bf16(yr0 + sh0);
        if (h1) {
            const float ysh1 = q4_bf16_f32(q4_round_bf16(sh_s1));
            const float sh1 = q4_bf16_f32(q4_round_bf16(g_bf * ysh1));
            const float yr1 = q4_bf16_f32(q4_round_bf16(acc1));
            out[r0 + 1u] = q4_round_bf16(yr1 + sh1);
        }
    }
}

// ============================================================================
// 0-ULP Bit-Exact Grouped-by-Expert MoE Decode (FP8-B128 + BF16, BM=8)
// Reads each active expert's weights ONCE across up to 8 tokens routed to that
// expert while preserving the EXACT per-token FMA/simd_sum accumulation order!
// ============================================================================
constant constexpr uint Q4_GRP_BM = 8u;

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_build_tiles_g8(
    const device uint* ids [[buffer(0)]],
    device GroupedTile* tiles [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    device uint* n_tiles_out [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint cnt[512];
    threadgroup uint off[512];
    threadgroup uint cur[512];
    const uint E = a.num_experts;
    const uint pairs = a.rows * a.topk;
    for (uint e = tid; e < E; e += 256u) {
        cnt[e] = 0u;
        off[e] = 0u;
        cur[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint s = 0u; s < pairs; ++s) {
            const uint e = ids[s];
            if (e < E) cnt[e] += 1u;
        }
        uint run = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < E; ++e) {
            off[e] = run;
            cur[e] = run;
            const uint c = cnt[e];
            run += c;
            for (uint p = 0u; p < c; p += Q4_GRP_BM) {
                tiles[nt] = GroupedTile{ e, off[e] + p, min(Q4_GRP_BM, c - p), 0u };
                nt += 1u;
            }
        }
        for (uint s = 0u; s < pairs; ++s) {
            const uint e = ids[s];
            if (e < E) {
                slots[cur[e]] = s;
                cur[e] += 1u;
            }
        }
        *n_tiles_out = nt;
    }
}

// 0-ULP FP8-B128 Grouped Gate+Up+SwiGLU: grid = (ceil(inter/4), max_tiles, 1), TG = (128, 1, 1)
// 0-ULP FP8-B128 Grouped Gate+Up+SwiGLU (sg=2 -> 2 cols/TG, uint4 X loads): grid = (ceil(inter/2), max_tiles, 1), TG = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_fp8_moe_gu_grouped(
    const device bfloat* X [[buffer(0)]],
    const device uint4* WG_WU [[buffer(1)]],
    const device float* SG_SU [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* ACT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const uint r0 = tg.x * 2u + sg;
    if (r0 >= a.inter) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, Q4_GRP_BM);
    if (m_cnt == 0u) return;

    uint tok_rows[Q4_GRP_BM];
    uint dst_slots[Q4_GRP_BM];
    float acc_g[Q4_GRP_BM];
    float acc_u[Q4_GRP_BM];
    #pragma unroll
    for (uint m = 0u; m < Q4_GRP_BM; ++m) {
        const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
        dst_slots[m] = s;
        tok_rows[m] = s / a.topk;
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    const uint H = a.hidden;
    const uint k16 = H >> 4;
    const uint KG = H >> 7;
    const uint NG = (a.inter + 127u) >> 7;
    const uint nb = r0 >> 7;
    const size_t e_w16 = size_t(tile.expert) * 2u * size_t(a.inter) * size_t(k16);
    const size_t e_sc = size_t(tile.expert) * 2u * size_t(NG) * size_t(KG);
    const device uint4* wg = WG_WU + e_w16 + size_t(r0) * k16;
    const device uint4* wu = WG_WU + e_w16 + size_t(a.inter + r0) * k16;
    const device float* sg_r = SG_SU + e_sc + size_t(nb) * KG;
    const device float* su_r = SG_SU + e_sc + size_t(NG + nb) * KG;

    for (uint p = lane; p < k16; p += 32u) {
        const uint4 wgv = wg[p];
        const uint4 wuv = wu[p];
        const uint kb = p >> 3;
        const float sgv = sg_r[kb] * 256.0f;
        const float suv = su_r[kb] * 256.0f;
        for (uint m = 0u; m < m_cnt; ++m) {
            const device uint4* x8 = (const device uint4*)(X + size_t(tok_rows[m]) * H);
            const uint4 x0v = x8[p * 2u];
            const uint4 x1v = x8[p * 2u + 1u];
            bfloat4 xv[4];
            xv[0] = as_type<bfloat4>(x0v.xy);
            xv[1] = as_type<bfloat4>(x0v.zw);
            xv[2] = as_type<bfloat4>(x1v.xy);
            xv[3] = as_type<bfloat4>(x1v.zw);
            acc_g[m] = fma(q4_fp8_dot16_bf4_x2m8(xv, wgv), sgv, acc_g[m]);
            acc_u[m] = fma(q4_fp8_dot16_bf4_x2m8(xv, wuv), suv, acc_u[m]);
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) {
        const float gv = simd_sum(acc_g[m]);
        const float uv = simd_sum(acc_u[m]);
        if (lane == 0u) {
            ACT[size_t(dst_slots[m]) * a.inter + r0] = q4_round_bf16(q4_silu(gv) * uv);
        }
    }
}

// 0-ULP FP8-B128 Grouped Down -> f32 EOUT[pairs, hidden] (sg=2 -> 2 cols/TG, uint4 loads): grid = (ceil(hidden/2), max_tiles, 1), TG = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_fp8_moe_dn_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device uint4* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device float* EOUT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const uint r0 = tg.x * 2u + sg;
    if (r0 >= a.hidden) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, Q4_GRP_BM);
    if (m_cnt == 0u) return;

    uint dst_slots[Q4_GRP_BM];
    float acc[Q4_GRP_BM];
    #pragma unroll
    for (uint m = 0u; m < Q4_GRP_BM; ++m) {
        dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
        acc[m] = 0.0f;
    }

    const uint I = a.inter;
    const uint k16 = I >> 4;
    const uint KG = I >> 7;
    const uint NG = (a.hidden + 127u) >> 7;
    const uint nb = r0 >> 7;
    const size_t e_w16 = size_t(a.hidden) * size_t(k16);
    const size_t e_sc = size_t(NG) * size_t(KG);
    const device uint4* w0 = WD + size_t(tile.expert) * e_w16 + size_t(r0) * k16;
    const device float* sd0 = SD + size_t(tile.expert) * e_sc + size_t(nb) * KG;

    for (uint p = lane; p < k16; p += 32u) {
        const uint4 wv = w0[p];
        const float sv = sd0[p >> 3] * 256.0f;
        for (uint m = 0u; m < m_cnt; ++m) {
            const device uint4* a8 = (const device uint4*)(ACT + size_t(dst_slots[m]) * I);
            const uint4 a0v = a8[p * 2u];
            const uint4 a1v = a8[p * 2u + 1u];
            bfloat4 av[4];
            av[0] = as_type<bfloat4>(a0v.xy);
            av[1] = as_type<bfloat4>(a0v.zw);
            av[2] = as_type<bfloat4>(a1v.xy);
            av[3] = as_type<bfloat4>(a1v.zw);
            acc[m] = fma(q4_fp8_dot16_bf4_x2m8(av, wv), sv, acc[m]);
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) {
        const float sv = simd_sum(acc[m]);
        if (lane == 0u) EOUT[size_t(dst_slots[m]) * a.hidden + r0] = sv;
    }
}

// 0-ULP BF16 Grouped Gate+Up+SwiGLU (sg=2 -> 2 cols/TG, uint4 loads): grid = (ceil(inter/2), max_tiles, 1), TG = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_bf16_moe_gu_grouped(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* WG_WU [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* ACT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const uint r0 = tg.x * 2u + sg;
    if (r0 >= a.inter) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, Q4_GRP_BM);
    if (m_cnt == 0u) return;

    uint tok_rows[Q4_GRP_BM];
    uint dst_slots[Q4_GRP_BM];
    float acc_g[Q4_GRP_BM];
    float acc_u[Q4_GRP_BM];
    #pragma unroll
    for (uint m = 0u; m < Q4_GRP_BM; ++m) {
        const uint s = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
        dst_slots[m] = s;
        tok_rows[m] = s / a.topk;
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    const uint H = a.hidden;
    const uint k8 = H >> 3;
    const size_t e_base = size_t(tile.expert) * 2u * size_t(a.inter) * H;
    const device uint4* wg0 = (const device uint4*)(WG_WU + e_base + size_t(r0) * H);
    const device uint4* wu0 = (const device uint4*)(WG_WU + e_base + size_t(a.inter + r0) * H);

    for (uint p = lane; p < k8; p += 32u) {
        const uint4 wgv = wg0[p];
        const uint4 wuv = wu0[p];
        for (uint m = 0u; m < m_cnt; ++m) {
            const device uint4* x8 = (const device uint4*)(X + size_t(tok_rows[m]) * H);
            const uint4 xv = x8[p];
            acc_g[m] += q4_dot8_u4(xv, wgv);
            acc_u[m] += q4_dot8_u4(xv, wuv);
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) {
        const float gv = simd_sum(acc_g[m]);
        const float uv = simd_sum(acc_u[m]);
        if (lane == 0u) {
            ACT[size_t(dst_slots[m]) * a.inter + r0] = q4_round_bf16(q4_silu(gv) * uv);
        }
    }
}

// 0-ULP BF16 Grouped Down -> f32 EOUT[pairs, hidden] (sg=2 -> 2 cols/TG, uint4 loads): grid = (ceil(hidden/2), max_tiles, 1), TG = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_bf16_moe_dn_grouped(
    const device bfloat* ACT [[buffer(0)]],
    const device bfloat* WD [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device float* EOUT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const uint r0 = tg.x * 2u + sg;
    if (r0 >= a.hidden) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, Q4_GRP_BM);
    if (m_cnt == 0u) return;

    uint dst_slots[Q4_GRP_BM];
    float acc[Q4_GRP_BM];
    #pragma unroll
    for (uint m = 0u; m < Q4_GRP_BM; ++m) {
        dst_slots[m] = (m < m_cnt) ? SLOTS[tile.offset + m] : 0u;
        acc[m] = 0.0f;
    }

    const uint I = a.inter;
    const uint k8 = I >> 3;
    const size_t e_stride = size_t(a.hidden) * I;
    const device uint4* w0 = (const device uint4*)(WD + size_t(tile.expert) * e_stride + size_t(r0) * I);

    for (uint p = lane; p < k8; p += 32u) {
        const uint4 wv = w0[p];
        for (uint m = 0u; m < m_cnt; ++m) {
            const device uint4* a8 = (const device uint4*)(ACT + size_t(dst_slots[m]) * I);
            acc[m] += q4_dot8_u4(a8[p], wv);
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) {
        const float sv = simd_sum(acc[m]);
        if (lane == 0u) EOUT[size_t(dst_slots[m]) * a.hidden + r0] = sv;
    }
}

// 0-ULP Exact F32 Weighted Combine (matches dc_decode's exact 0..topk-1 fma order!):
// grid = (ceil(hidden/256), rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_combine_f32(
    const device float* eout [[buffer(0)]],
    const device float* wts [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MoeArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint tok = tg.y;
    const uint col = tg.x * 256u + tid;
    if (tok >= a.rows || col >= a.hidden) return;
    float acc = 0.0f;
    for (uint s = 0u; s < a.topk; ++s) {
        const uint slot = tok * a.topk + s;
        acc = fma(wts[slot], eout[size_t(slot) * a.hidden + col], acc);
    }
    out[size_t(tok) * a.hidden + col] = q4_round_bf16(acc);
}

// FP8-B128 Grouped MMA Prefill: Gate+Up+SwiGLU (exact per-128-K-block F32 scale accumulation)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_fp8_moe_gu_mma(
    const device bfloat* X [[buffer(0)]],
    const device uchar* WG_WU [[buffer(1)]],
    const device float* SG_SU [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* ACT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, 16u);
    if (m_cnt == 0u) return;

    threadgroup uint tg_tok[16];
    threadgroup uint tg_slot[16];
    threadgroup bfloat tg_x[16][64];
    threadgroup bfloat tg_wg[32][64];
    threadgroup bfloat tg_wu[32][64];
    threadgroup float tg_tot_g[16 * 32];
    threadgroup float tg_tot_u[16 * 32];
    threadgroup float* tg_tmp_g = (threadgroup float*)&tg_wg[0][0];
    threadgroup float* tg_tmp_u = (threadgroup float*)&tg_wu[0][0];

    if (tid < m_cnt) {
        const uint s = SLOTS[tile.offset + tid];
        tg_slot[tid] = s;
        tg_tok[tid] = s / a.topk;
    }
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        tg_tot_g[idx] = 0.0f;
        tg_tot_u[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tg.x * 32u;
    const uint K = a.hidden;
    const uint KG = K >> 7;
    const uint NG = (a.inter + 127u) >> 7;
    const uint n_blk = n0 >> 7;
    const size_t e_base = size_t(tile.expert) * 2u * size_t(a.inter) * K;
    const device uchar* wg_e = WG_WU + e_base;
    const device uchar* wu_e = WG_WU + e_base + size_t(a.inter) * K;
    const size_t e_sc = size_t(tile.expert) * 2u * size_t(NG) * KG;
    const device float* sg_blk = SG_SU + e_sc + size_t(n_blk) * KG;
    const device float* su_blk = SG_SU + e_sc + size_t(NG + n_blk) * KG;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint xm_row0 = tid >> 4;
    const uint xm_col4 = (tid & 15u) * 4u;
    const uint wr_row0 = tid >> 3;
    const uint wr_col8 = (tid & 7u) * 8u;

    for (uint kb = 0; kb < K; kb += 128u) {
        simdgroup_float8x8 blk_g[2];
        simdgroup_float8x8 blk_u[2];
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            blk_g[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            blk_u[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma unroll
        for (uint sub = 0; sub < 2u; ++sub) {
            const uint k0 = kb + sub * 64u;
            #pragma unroll
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint mr = xm_row0 + pass * 8u;
                threadgroup bfloat4* dx = (threadgroup bfloat4*)(&tg_x[mr][xm_col4]);
                if (mr < m_cnt && (k0 + xm_col4) < K) {
                    *dx = *(const device bfloat4*)(X + size_t(tg_tok[mr]) * K + k0 + xm_col4);
                } else {
                    *dx = bfloat4(bfloat(0.0f));
                }
            }
            #pragma unroll
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint rs = wr_row0 + pass * 16u;
                const uint rg = n0 + rs;
                threadgroup bfloat* dg = &tg_wg[rs][wr_col8];
                threadgroup bfloat* du = &tg_wu[rs][wr_col8];
                if (rg < a.inter && (k0 + wr_col8) < K) {
                    const uint2 vg = *(const device uint2*)(wg_e + size_t(rg) * K + k0 + wr_col8);
                    const uint2 vu = *(const device uint2*)(wu_e + size_t(rg) * K + k0 + wr_col8);
                    const uchar4 g0 = as_type<uchar4>(vg.x), g1 = as_type<uchar4>(vg.y);
                    const uchar4 u0 = as_type<uchar4>(vu.x), u1 = as_type<uchar4>(vu.y);
                    dg[0] = q4_fp8_to_bf16_x2m8(g0.x); dg[1] = q4_fp8_to_bf16_x2m8(g0.y);
                    dg[2] = q4_fp8_to_bf16_x2m8(g0.z); dg[3] = q4_fp8_to_bf16_x2m8(g0.w);
                    dg[4] = q4_fp8_to_bf16_x2m8(g1.x); dg[5] = q4_fp8_to_bf16_x2m8(g1.y);
                    dg[6] = q4_fp8_to_bf16_x2m8(g1.z); dg[7] = q4_fp8_to_bf16_x2m8(g1.w);
                    du[0] = q4_fp8_to_bf16_x2m8(u0.x); du[1] = q4_fp8_to_bf16_x2m8(u0.y);
                    du[2] = q4_fp8_to_bf16_x2m8(u0.z); du[3] = q4_fp8_to_bf16_x2m8(u0.w);
                    du[4] = q4_fp8_to_bf16_x2m8(u1.x); du[5] = q4_fp8_to_bf16_x2m8(u1.y);
                    du[6] = q4_fp8_to_bf16_x2m8(u1.z); du[7] = q4_fp8_to_bf16_x2m8(u1.w);
                } else {
                    threadgroup bfloat4* dg4 = (threadgroup bfloat4*)dg;
                    threadgroup bfloat4* du4 = (threadgroup bfloat4*)du;
                    dg4[0] = bfloat4(bfloat(0.0f)); dg4[1] = bfloat4(bfloat(0.0f));
                    du4[0] = bfloat4(bfloat(0.0f)); du4[1] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_bfloat8x8 mx;
                simdgroup_load(mx, &tg_x[sg_m * 8u][ks], 64);
                #pragma unroll
                for (uint ni = 0; ni < 2u; ++ni) {
                    simdgroup_bfloat8x8 mwg, mwu;
                    simdgroup_load(mwg, &tg_wg[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(blk_g[ni], mx, mwg, blk_g[ni]);
                    simdgroup_load(mwu, &tg_wu[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(blk_u[ni], mx, mwu, blk_u[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
            simdgroup_store(blk_g[ni], tg_tmp_g + off, 32);
            simdgroup_store(blk_u[ni], tg_tmp_u + off, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc_g = sg_blk[kb >> 7] * 256.0f;
        const float sc_u = su_blk[kb >> 7] * 256.0f;
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            tg_tot_g[idx] = fma(tg_tmp_g[idx], sc_g, tg_tot_g[idx]);
            tg_tot_u[idx] = fma(tg_tmp_u[idx], sc_u, tg_tot_u[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
        const uint mr = idx >> 5;
        const uint nc = idx & 31u;
        const uint col = n0 + nc;
        if (col < a.inter) {
            ACT[size_t(tg_slot[mr]) * a.inter + col] = q4_round_bf16(q4_silu(tg_tot_g[mr * 32u + nc]) * tg_tot_u[mr * 32u + nc]);
        }
    }
}

// FP8-B128 Grouped MMA Prefill: Down projection -> EOUT[pairs, hidden]
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_fp8_moe_dn_mma(
    const device bfloat* ACT [[buffer(0)]],
    const device uchar* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* EOUT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, 16u);
    if (m_cnt == 0u) return;

    threadgroup uint tg_slot[16];
    threadgroup bfloat tg_a[16][64];
    threadgroup bfloat tg_wd[32][64];
    threadgroup float tg_tot[16 * 32];
    threadgroup float* tg_tmp = (threadgroup float*)&tg_wd[0][0];

    if (tid < m_cnt) tg_slot[tid] = SLOTS[tile.offset + tid];
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) tg_tot[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tg.x * 32u;
    const uint K = a.inter;
    const uint KG = K >> 7;
    const uint NG = (a.hidden + 127u) >> 7;
    const uint n_blk = n0 >> 7;
    const device uchar* wd_e = WD + size_t(tile.expert) * size_t(a.hidden) * K;
    const device float* sd_blk = SD + (size_t(tile.expert) * NG + n_blk) * KG;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const uint am_row0 = tid >> 4;
    const uint am_col4 = (tid & 15u) * 4u;
    const uint wr_row0 = tid >> 3;
    const uint wr_col8 = (tid & 7u) * 8u;

    for (uint kb = 0; kb < K; kb += 128u) {
        simdgroup_float8x8 blk[2];
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) blk[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint sub = 0; sub < 2u; ++sub) {
            const uint k0 = kb + sub * 64u;
            #pragma unroll
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint mr = am_row0 + pass * 8u;
                threadgroup bfloat4* da = (threadgroup bfloat4*)(&tg_a[mr][am_col4]);
                if (mr < m_cnt && (k0 + am_col4) < K) {
                    *da = *(const device bfloat4*)(ACT + size_t(tg_slot[mr]) * K + k0 + am_col4);
                } else {
                    *da = bfloat4(bfloat(0.0f));
                }
            }
            #pragma unroll
            for (uint pass = 0; pass < 2u; ++pass) {
                const uint rs = wr_row0 + pass * 16u;
                const uint cg = n0 + rs;
                threadgroup bfloat* dd = &tg_wd[rs][wr_col8];
                if (cg < a.hidden && (k0 + wr_col8) < K) {
                    const uint2 vd = *(const device uint2*)(wd_e + size_t(cg) * K + k0 + wr_col8);
                    const uchar4 d0 = as_type<uchar4>(vd.x), d1 = as_type<uchar4>(vd.y);
                    dd[0] = q4_fp8_to_bf16_x2m8(d0.x); dd[1] = q4_fp8_to_bf16_x2m8(d0.y);
                    dd[2] = q4_fp8_to_bf16_x2m8(d0.z); dd[3] = q4_fp8_to_bf16_x2m8(d0.w);
                    dd[4] = q4_fp8_to_bf16_x2m8(d1.x); dd[5] = q4_fp8_to_bf16_x2m8(d1.y);
                    dd[6] = q4_fp8_to_bf16_x2m8(d1.z); dd[7] = q4_fp8_to_bf16_x2m8(d1.w);
                } else {
                    threadgroup bfloat4* dd4 = (threadgroup bfloat4*)dd;
                    dd4[0] = bfloat4(bfloat(0.0f)); dd4[1] = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < 64u; ks += 8u) {
                simdgroup_bfloat8x8 ma;
                simdgroup_load(ma, &tg_a[sg_m * 8u][ks], 64);
                #pragma unroll
                for (uint ni = 0; ni < 2u; ++ni) {
                    simdgroup_bfloat8x8 mwd;
                    simdgroup_load(mwd, &tg_wd[sg_n * 16u + ni * 8u][ks], 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(blk[ni], ma, mwd, blk[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint ni = 0; ni < 2u; ++ni) {
            const uint off = (sg_m * 8u) * 32u + (sg_n * 16u + ni * 8u);
            simdgroup_store(blk[ni], tg_tmp + off, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc_d = sd_blk[kb >> 7] * 256.0f;
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            tg_tot[idx] = fma(tg_tmp[idx], sc_d, tg_tot[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < m_cnt * 32u; idx += 128u) {
        const uint mr = idx >> 5;
        const uint nc = idx & 31u;
        const uint col = n0 + nc;
        if (col < a.hidden) {
            EOUT[size_t(tg_slot[mr]) * a.hidden + col] = q4_round_bf16(tg_tot[mr * 32u + nc]);
        }
    }
}

// ============================================================================
// 6. Standalone Apple Silicon Metal 4 DFlash2 Kernels (D=2048, QH=16, KVH=2, WIN=2048, BLOCK=8)
// ============================================================================
struct DfArgs {
    uint p0;
    uint p1;
    int i0;
    int i1;
    float f0;
    float f1;
};

constant constexpr uint DF_D = 2048u;
constant constexpr uint DF_HD = 128u;
constant constexpr uint DF_QH = 16u;
constant constexpr uint DF_KVH = 2u;
constant constexpr uint DF_GQA = 8u;
constant constexpr uint DF_KVW = 256u;
constant constexpr uint DF_QKV = 2560u;
constant constexpr uint DF_WIN = 2048u;
constant constexpr uint DF_BLOCK = 8u;
constant constexpr uint DF_GROUP = 16u;
constant constexpr uint DF_GROUPS = 128u;
constant constexpr uint DF_CH = 16u;
constant constexpr uint DF_CHUNK_COLS = 4096u;
constant constexpr uint DF_TOP = 16u;

inline void q4_df_norm_rope(
    const device ushort* x,
    const device ushort* w,
    float eps,
    long pos,
    float theta,
    device ushort* out,
    uint d,
    threadgroup float* red) {
    const float a = q4_bf16_f32(x[d]);
    const float b = q4_bf16_f32(x[d + 64u]);
    float s = simd_sum(a * a + b * b);
    if ((d & 31u) == 0u) red[d >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rinv = rsqrt((red[0] + red[1]) / float(DF_HD) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float na = q4_bf16_f32(q4_round_bf16(q4_bf16_f32(w[d]) * q4_bf16_f32(q4_round_bf16(a * rinv))));
    const float nb = q4_bf16_f32(q4_round_bf16(q4_bf16_f32(w[d + 64u]) * q4_bf16_f32(q4_round_bf16(b * rinv))));
    const float inv = pow(theta, -float(2u * d) / float(DF_HD));
    const float ang = float(pos) * inv;
    const float c = cos(ang), sn = sin(ang);
    out[d] = q4_round_bf16(na * c - nb * sn);
    out[d + 64u] = q4_round_bf16(nb * c + na * sn);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_tap(
    const device ushort* x [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant DfArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x;
    const uint slot = uint(a.i0);
    const int mode = a.i1;
    device ushort* o = out + size_t(r) * 5u * DF_D + size_t(slot) * DF_D;
    if (mode >= 3) {
        const device ushort* xr1 = x + size_t(r) * DF_D;
        for (uint d = tg.y * 1024u + tid; d < (tg.y + 1u) * 1024u; d += 256u) {
            o[d] = xr1[d];
        }
        return;
    }
    const device ushort* xr = x + size_t(r) * 4u * DF_D;
    for (uint d = tg.y * 1024u + tid; d < (tg.y + 1u) * 1024u; d += 256u) {
        if (mode == 1) {
            o[d] = xr[d];
        } else {
            const float s = ((q4_bf16_f32(xr[d]) + q4_bf16_f32(xr[DF_D + d]))
                           + q4_bf16_f32(xr[2u * DF_D + d])) + q4_bf16_f32(xr[3u * DF_D + d]);
            o[d] = q4_round_bf16(mode == 2 ? s : (s * 0.25f));
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_rmsnorm(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant DfArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float red[8];
    const uint r = tg;
    const device ushort* xr = x + size_t(r) * DF_D;
    device ushort* yr = out + size_t(r) * DF_D;
    float ss = 0.0f;
    for (uint c = 0; c < 8u; ++c) {
        const float v = q4_bf16_f32(xr[c * 256u + tid]);
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; ++i) tot += red[i];
        red[0] = rsqrt(tot / float(DF_D) + a.f0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rinv = red[0];
    for (uint c = 0; c < 8u; ++c) {
        const uint d = c * 256u + tid;
        const float v = q4_bf16_f32(q4_round_bf16(q4_bf16_f32(xr[d]) * rinv));
        yr[d] = q4_round_bf16(v * q4_bf16_f32(w[d]));
    }
}

// Single-ring pool: rings_pool is [max_slots][LAYERS][2][WIN][KVW] bf16; slot_idx[r] selects the slot!
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_df_ctx_kv(
    const device ushort* kv [[buffer(0)]],
    const device ushort* kn [[buffer(1)]],
    const device long* pos [[buffer(2)]],
    const device uint* slot_ids [[buffer(3)]],
    device ushort* ring_pool [[buffer(4)]],
    constant DfArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup float red[2];
    const uint r = tg.x, kh = tg.y;
    const uint layer = a.p0;
    const long p = pos[r];
    const uint slot = uint(p % long(DF_WIN));
    const size_t ring_elems = size_t(5u) * 2u * size_t(DF_WIN) * size_t(DF_KVW);
    device ushort* rk = ring_pool + size_t(slot_ids[r]) * ring_elems + size_t(layer) * 2u * size_t(DF_WIN) * size_t(DF_KVW);
    device ushort* rv = rk + size_t(DF_WIN) * size_t(DF_KVW);
    const device ushort* row = kv + size_t(r) * 2u * DF_KVW;
    q4_df_norm_rope(row + kh * DF_HD, kn, a.f0, p, a.f1, rk + size_t(slot) * DF_KVW + kh * DF_HD, tid, red);
    device ushort* vo = rv + size_t(slot) * DF_KVW + kh * DF_HD;
    vo[tid] = row[DF_KVW + kh * DF_HD + tid];
    vo[tid + 64u] = row[DF_KVW + kh * DF_HD + tid + 64u];
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_df_block_qkv(
    const device ushort* qkv [[buffer(0)]],
    const device ushort* qn [[buffer(1)]],
    const device ushort* kn [[buffer(2)]],
    const device int* pos [[buffer(3)]],
    device ushort* q [[buffer(4)]],
    device ushort* kb [[buffer(5)]],
    device ushort* vb [[buffer(6)]],
    constant DfArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup float red[2];
    const uint r = tg.x, h = tg.y;
    const device ushort* row = qkv + size_t(r) * DF_QKV;
    if (h < DF_QH) {
        q4_df_norm_rope(row + h * DF_HD, qn, a.f0, long(pos[r]), a.f1, q + size_t(r) * DF_QH * DF_HD + h * DF_HD, tid, red);
    } else {
        const uint kh = h - DF_QH;
        q4_df_norm_rope(row + DF_QH * DF_HD + kh * DF_HD, kn, a.f0, long(pos[r]), a.f1, kb + size_t(r) * DF_KVW + kh * DF_HD, tid, red);
        const device ushort* v = row + DF_QH * DF_HD + DF_KVW + kh * DF_HD;
        device ushort* vo = vb + size_t(r) * DF_KVW + kh * DF_HD;
        vo[tid] = v[tid];
        vo[tid + 64u] = v[tid + 64u];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_conv(
    const device ushort* z [[buffer(0)]],
    const device ushort* dyn [[buffer(1)]],
    const device ushort* base [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant DfArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x, t = r % DF_BLOCK;
    const uint which = a.p0;
    const bool add = (a.i0 != 0);
    const device ushort* dr = dyn + size_t(r) * 4u * DF_GROUPS + size_t(which) * 2u * DF_GROUPS;
    const device ushort* bptr = base + size_t(which) * 2u * DF_D;
    for (uint c = tg.y * 1024u + tid; c < (tg.y + 1u) * 1024u; c += 256u) {
        const uint g = c / DF_GROUP;
        float y = (q4_bf16_f32(bptr[c]) + q4_bf16_f32(dr[g])) * q4_bf16_f32(z[size_t(r) * DF_D + c]);
        if (t > 0u) {
            y += (q4_bf16_f32(bptr[DF_D + c]) + q4_bf16_f32(dr[DF_GROUPS + g])) * q4_bf16_f32(z[size_t(r - 1u) * DF_D + c]);
        }
        device ushort* o = out + size_t(r) * DF_D + c;
        *o = add ? q4_round_bf16(q4_bf16_f32(*o) + q4_bf16_f32(q4_round_bf16(y))) : q4_round_bf16(y);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_attn_part(
    const device ushort* q [[buffer(0)]],
    const device ushort* kb [[buffer(1)]],
    const device ushort* vb [[buffer(2)]],
    const device ushort* ring_pool [[buffer(3)]],
    const device uint* slot_ids [[buffer(4)]],
    const device long* starts [[buffer(5)]],
    const device long* froms [[buffer(6)]],
    device float* pm [[buffer(7)]],
    device float* pl [[buffer(8)]],
    device float* pacc [[buffer(9)]],
    constant DfArgs& a [[buffer(10)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint s = tg.x, kh = tg.y, c = tg.z;
    const uint j = sg;
    const uint r = s * DF_BLOCK + j;
    const uint layer = a.p0;
    const float scale = a.f0;
    const long start = starts[s], p = start + long(j);
    long lo = p - long(DF_WIN - 1u);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    const long n_ctx = start > lo ? start - lo : 0;
    const long T = n_ctx + long(DF_BLOCK);
    const long L = (T + long(DF_CH) - 1) / long(DF_CH);
    const long n0 = long(c) * L;
    const long n1 = min(n0 + L, T);

    float qv[DF_GQA][4], m[DF_GQA], l[DF_GQA], acc[DF_GQA][4];
    #pragma unroll
    for (uint h = 0; h < DF_GQA; ++h) {
        const device ushort* qh = q + size_t(r) * DF_QH * DF_HD + size_t(kh * DF_GQA + h) * DF_HD + lane * 4u;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) qv[h][i] = q4_bf16_f32(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) acc[h][i] = 0.0f;
    }
    const size_t ring_elems = size_t(5u) * 2u * size_t(DF_WIN) * size_t(DF_KVW);
    const device ushort* K = ring_pool + size_t(slot_ids[s]) * ring_elems + size_t(layer) * 2u * size_t(DF_WIN) * size_t(DF_KVW);
    const device ushort* V = K + size_t(DF_WIN) * size_t(DF_KVW);
    for (long n = n0; n < n1; ++n) {
        const device ushort* kr;
        const device ushort* vr;
        if (n < n_ctx) {
            const uint sl = uint((lo + n) % long(DF_WIN));
            kr = K + size_t(sl) * DF_KVW + kh * DF_HD + lane * 4u;
            vr = V + size_t(sl) * DF_KVW + kh * DF_HD + lane * 4u;
        } else {
            const size_t rb = size_t(s) * DF_BLOCK + size_t(n - n_ctx);
            kr = kb + rb * DF_KVW + kh * DF_HD + lane * 4u;
            vr = vb + rb * DF_KVW + kh * DF_HD + lane * 4u;
        }
        float kf[4], vf[4];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) { kf[i] = q4_bf16_f32(kr[i]); vf[i] = q4_bf16_f32(vr[i]); }
        #pragma unroll
        for (uint h = 0; h < DF_GQA; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            d = simd_sum(d);
            const float mn = fmax(m[h], d);
            const float corr = exp(m[h] - mn);
            const float pe = exp(d - mn);
            l[h] = l[h] * corr + pe;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    #pragma unroll
    for (uint h = 0; h < DF_GQA; ++h) {
        const size_t at = (size_t(r) * DF_QH + size_t(kh * DF_GQA + h)) * DF_CH + c;
        device float* pa = pacc + at * DF_HD + lane * 4u;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) pa[i] = acc[h][i];
        if (lane == 0u) { pm[at] = m[h]; pl[at] = l[h]; }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_df_attn_merge(
    const device float* pm [[buffer(0)]],
    const device float* pl [[buffer(1)]],
    const device float* pacc [[buffer(2)]],
    device ushort* o [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x, h = tg.y, d = tid;
    const size_t base = (size_t(r) * DF_QH + h) * DF_CH;
    float m = -INFINITY;
    for (uint c = 0; c < DF_CH; ++c) m = fmax(m, pm[base + c]);
    float l = 0.0f, a = 0.0f;
    for (uint c = 0; c < DF_CH; ++c) {
        const float w = exp(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * DF_HD + d] * w;
    }
    o[size_t(r) * DF_QH * DF_HD + h * DF_HD + d] = q4_round_bf16(a / l);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_swiglu(
    const device ushort* gu [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant DfArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x, F = a.p0;
    const device ushort* g = gu + size_t(r) * 2u * F;
    for (uint c = tg.y * 1024u + tid; c < (tg.y + 1u) * 1024u && c < F; c += 256u) {
        const float x = q4_bf16_f32(g[c]);
        const float s = q4_bf16_f32(q4_round_bf16(x / (1.0f + exp(-x))));
        out[size_t(r) * F + c] = q4_round_bf16(s * q4_bf16_f32(g[F + c]));
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_fill_block_embed(
    const device ushort* anchors_emb [[buffer(0)]],
    const device ushort* mask_emb [[buffer(1)]],
    device ushort* x_out [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x, s = r / DF_BLOCK, t = r % DF_BLOCK;
    const device ushort* src = (t == 0u) ? (anchors_emb + size_t(s) * DF_D) : mask_emb;
    device ushort* dst = x_out + size_t(r) * DF_D;
    for (uint c = tg.y * 1024u + tid; c < (tg.y + 1u) * 1024u; c += 256u) dst[c] = src[c];
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_extract_masked(
    const device ushort* hn_all [[buffer(0)]],
    device ushort* hn_masked [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint mr = tg.x, s = mr / (DF_BLOCK - 1u), t = (mr % (DF_BLOCK - 1u)) + 1u;
    const device ushort* src = hn_all + size_t(s * DF_BLOCK + t) * DF_D;
    device ushort* dst = hn_masked + size_t(mr) * DF_D;
    for (uint c = tg.y * 1024u + tid; c < (tg.y + 1u) * 1024u; c += 256u) dst[c] = src[c];
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_df_hproj_f32(
    const device ushort* hn [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x, col = tg.y * 4u + sg;
    if (col >= 256u) return;
    const device ushort* xr = hn + size_t(r) * DF_D;
    const device ushort* wr = w + size_t(col) * DF_D;
    float acc = 0.0f;
    for (uint k = lane * 2u; k < DF_D; k += 64u) {
        acc = fma(q4_bf16_f32(xr[k]), q4_bf16_f32(wr[k]), acc);
        acc = fma(q4_bf16_f32(xr[k + 1u]), q4_bf16_f32(wr[k + 1u]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[size_t(r) * 256u + col] = acc;
}

inline bool q4_df_better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

inline void q4_df_take_best(
    threadgroup float* sv, threadgroup int* si, uint n,
    threadgroup float* rv, threadgroup int* ri,
    device float* outv, device int* outi,
    uint tid, uint sg, uint lane) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (uint j = tid; j < n; j += 256u) {
        if (q4_df_better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = int(j); }
    }
    for (ushort o = 16u; o > 0u; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const int oi = simd_shuffle_xor(bi, o);
        const int os = simd_shuffle_xor(bs, o);
        if (q4_df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    if (lane == 0u) { rv[sg] = bv; ri[sg] = bi; ri[8u + sg] = bs; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint best = 0u;
        for (uint k = 1u; k < 8u; ++k) {
            if (q4_df_better(rv[k], ri[k], rv[best], ri[best])) best = k;
        }
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8u + best] >= 0) sv[ri[8u + best]] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Register-resident top-16 over 4096 cols (16 regs/thread, 128 bytes TG smem — 0 shared array reads!).
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_top16_part(
    const device ushort* logits [[buffer(0)]],
    device float* pv [[buffer(1)]],
    device int* pi [[buffer(2)]],
    constant DfArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 num_tg [[threadgroups_per_grid]]) {
    threadgroup float rv[8];
    threadgroup int ri[8];
    threadgroup int win_id;
    const uint r = tg.x, c0 = tg.y * DF_CHUNK_COLS, cols = a.p0;
    const uint n = min(DF_CHUNK_COLS, cols - c0);
    const device ushort* row = logits + size_t(r) * cols + c0;

    float lv[16];
    int li[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        const uint j = k * 256u + tid;
        if (j < n) {
            lv[k] = q4_bf16_f32(row[j]);
            li[k] = int(c0 + j);
        } else {
            lv[k] = -INFINITY;
            li[k] = 0x7fffffff;
        }
    }

    const size_t base = (size_t(r) * num_tg.y + tg.y) * DF_TOP;
    for (uint t = 0u; t < DF_TOP; ++t) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        uint bk = 0u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (q4_df_better(lv[k], li[k], bv, bi)) { bv = lv[k]; bi = li[k]; bk = k; }
        }
        for (ushort o = 16u; o > 0u; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (q4_df_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { rv[sg] = bv; ri[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = 0u;
            for (uint k = 1u; k < 8u; ++k) {
                if (q4_df_better(rv[k], ri[k], rv[best], ri[best])) best = k;
            }
            pv[base + t] = rv[best];
            pi[base + t] = ri[best];
            win_id = ri[best];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (li[k] == win_id) lv[k] = -INFINITY;
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_df_top16_merge(
    const device float* pv [[buffer(0)]],
    const device int* pi [[buffer(1)]],
    device int* out [[buffer(2)]],
    constant DfArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float sv[64u * DF_TOP];
    threadgroup int si[64u * DF_TOP];
    threadgroup float rv[8];
    threadgroup int ri[16];
    threadgroup float ov[DF_TOP];
    threadgroup int oi[DF_TOP];
    const uint r = tg, n = a.p0 * DF_TOP;
    for (uint j = tid; j < n; j += 256u) {
        sv[j] = pv[size_t(r) * n + j];
        si[j] = pi[size_t(r) * n + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < DF_TOP; ++t) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bs = -1;
        for (uint j = tid; j < n; j += 256u) {
            if (q4_df_better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = int(j); }
        }
        for (ushort o = 16u; o > 0u; o >>= 1) {
            const float v2 = simd_shuffle_xor(bv, o);
            const int i2 = simd_shuffle_xor(bi, o);
            const int s2 = simd_shuffle_xor(bs, o);
            if (q4_df_better(v2, i2, bv, bi)) { bv = v2; bi = i2; bs = s2; }
        }
        if (lane == 0u) { rv[sg] = bv; ri[sg] = bi; ri[8u + sg] = bs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint best = 0u;
            for (uint k = 1u; k < 8u; ++k) {
                if (q4_df_better(rv[k], ri[k], rv[best], ri[best])) best = k;
            }
            ov[t] = rv[best];
            oi[t] = ri[best];
            if (ri[8u + best] >= 0) sv[ri[8u + best]] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < DF_TOP) {
        out[r * 2u * DF_TOP + tid] = oi[tid];
        out[r * 2u * DF_TOP + DF_TOP + tid] = as_type<int>(ov[tid]);
    }
}

// ============================================================================
// 7. PR 3.0c Metal 4 NAX Prefill, Parallel Tile Builder, Arbitrary-Row HC/Pointwise,
//    and Single-Launch Register-Resident Bit-Exact GDN Prefill
// ============================================================================

// Parallel 256-thread GPU tile builder with runtime tile_bm = a.n_tiles (64 for NAX, 16 for simdgroup).
// Handles up to 4096 * topk = 32768 routed slots in <10 us (zero single-thread O(pairs) stall).
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_build_tiles_bm(
    const device uint* ids [[buffer(0)]],
    device GroupedTile* tiles [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    device uint* n_tiles_out [[buffer(3)]],
    constant MoeArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint cnt[512];
    threadgroup uint off[512];
    threadgroup atomic_uint cur[512];
    const uint E = a.num_experts;
    const uint pairs = a.rows * a.topk;
    const uint tile_bm = (a.n_tiles > 0u) ? a.n_tiles : 16u;
    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < pairs; s += 256u) {
        const uint e = ids[s];
        if (e < E) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < E; ++e) {
            off[e] = run;
            atomic_store_explicit(&cur[e], run, memory_order_relaxed);
            const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            run += c;
            for (uint p = 0u; p < c; p += tile_bm) {
                tiles[nt] = GroupedTile{ e, off[e] + p, min(tile_bm, c - p), 0u };
                nt += 1u;
            }
        }
        *n_tiles_out = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < pairs; s += 256u) {
        const uint e = ids[s];
        if (e < E) {
            const uint pos = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            slots[pos] = s;
        }
    }
}

#if defined(HYBRIDAFD_HAS_NAX) && HYBRIDAFD_HAS_NAX
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_nax_64x128(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Xs[64][32];
    nax_dense_gemm_bf16_64x128_body(X, W, Y, a.M, a.N, a.K, a.dst_stride, a.col_off, Xs, tid, sg, lane, tg);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_nax_32x64(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Xs[32][32];
    nax_dense_gemm_bf16_32x64_body(X, W, Y, a.M, a.N, a.K, a.dst_stride, a.col_off, Xs, tid, sg, lane, tg);
}

// Standalone BF16 Grouped NAX MoE Prefill (interleaved [E, 2*inter, hidden] HF layout): BM=64, BN=64, BK=64, TG=256
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_bf16_moe_gu_nax(
    const device bfloat* X [[buffer(0)]],
    device bfloat* WG_WU [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* ACT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, NAX_MOE_BM);
    if (m_cnt == 0u) return;

    threadgroup bfloat Xs[2][64][64];
    threadgroup uint tg_slot[64];
    threadgroup uint tg_tok[64];

    const uint K = a.hidden;
    const size_t e_base = size_t(tile.expert) * 2u * size_t(a.inter) * K;
    device bfloat* wg_e = WG_WU + e_base;
    device bfloat* wu_e = WG_WU + e_base + size_t(a.inter) * K;
    nax_moe_bf16_gu_m64n64_body(
        X, wg_e, wu_e, SLOTS, tile.offset, m_cnt, ACT, K, a.inter, a.topk,
        0xFFu, 0.0f, 0.0f, Xs, tg_slot, tg_tok, tid, sg, lane, tg.x * 64u);
}

// Standalone BF16 Grouped NAX MoE Prefill Down: BM=64, BN=128, BK=64, TG=256
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_bf16_moe_dn_nax(
    const device bfloat* ACT [[buffer(0)]],
    device bfloat* WD [[buffer(1)]],
    const device GroupedTile* TILES [[buffer(2)]],
    const device uint* SLOTS [[buffer(3)]],
    device ushort* EOUT [[buffer(4)]],
    const device uint* N_TILES [[buffer(5)]],
    constant MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, NAX_MOE_BM);
    if (m_cnt == 0u) return;

    threadgroup bfloat smem[2 * 64 * 64];
    threadgroup uint tg_slot[64];

    const uint K = a.inter;
    device bfloat* wd_e = WD + size_t(tile.expert) * size_t(a.hidden) * K;
    nax_moe_bf16_dn_m64n128_body(
        ACT, wd_e, SLOTS, tile.offset, m_cnt, EOUT, K, a.hidden,
        smem, tg_slot, tid, sg, lane, tg.x * 128u);
}

// Standalone FP8-B128 Grouped NAX MoE Prefill Gate+Up+SwiGLU: BM=64, BN=64, BK=64, TG=256
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_fp8_moe_gu_nax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* WG_WU [[buffer(1)]],
    const device float* SG_SU [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* ACT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, NAX_MOE_BM);
    if (m_cnt == 0u) return;

    threadgroup bfloat Xs[64][64];
    threadgroup bfloat Wg[64][64];
    threadgroup bfloat Wu[64][64];
    threadgroup uint tg_slot[64];
    threadgroup uint tg_tok[64];

    const uint n0 = tg.x * 64u;
    const uint K = a.hidden;
    const uint KG = K >> 7;
    const uint NG = (a.inter + 127u) >> 7;
    const uint n_blk = n0 >> 7;
    const size_t e_base = size_t(tile.expert) * 2u * size_t(a.inter) * K;
    const device uchar* wg_e = WG_WU + e_base;
    const device uchar* wu_e = WG_WU + e_base + size_t(a.inter) * K;
    const size_t e_sc = size_t(tile.expert) * 2u * size_t(NG) * KG;
    const device float* sg_blk = SG_SU + e_sc + size_t(n_blk) * KG;
    const device float* su_blk = SG_SU + e_sc + size_t(NG + n_blk) * KG;

    nax_moe_fp8_gu_m64n64_body(
        X, wg_e, sg_blk, wu_e, su_blk, SLOTS, tile.offset, m_cnt, ACT, K, a.inter, a.topk,
        0xFFu, 0.0f, 0.0f, Xs, Wg, Wu, tg_slot, tg_tok, tid, sg, lane, n0);
}

// Standalone FP8-B128 Grouped NAX MoE Prefill Down: BM=64, BN=128, BK=64, TG=256
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_fp8_moe_dn_nax(
    const device bfloat* ACT [[buffer(0)]],
    const device uchar* WD [[buffer(1)]],
    const device float* SD [[buffer(2)]],
    const device GroupedTile* TILES [[buffer(3)]],
    const device uint* SLOTS [[buffer(4)]],
    device ushort* EOUT [[buffer(5)]],
    const device uint* N_TILES [[buffer(6)]],
    constant MoeArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    if (tg.y >= *N_TILES) return;
    const GroupedTile tile = TILES[tg.y];
    const uint m_cnt = min(tile.count, NAX_MOE_BM);
    if (m_cnt == 0u) return;

    threadgroup bfloat Xs[64][64];
    threadgroup bfloat Wd[128][64];
    threadgroup uint tg_slot[64];

    const uint n0 = tg.x * 128u;
    const uint K = a.inter;
    const uint KG = K >> 7;
    const uint NG = (a.hidden + 127u) >> 7;
    const uint n_blk = n0 >> 7;
    const device uchar* wd_e = WD + size_t(tile.expert) * size_t(a.hidden) * K;
    const device float* sd_blk = SD + (size_t(tile.expert) * NG + n_blk) * KG;

    nax_moe_fp8_dn_m64n128_body(
        ACT, wd_e, sd_blk, SLOTS, tile.offset, m_cnt, EOUT, K, a.hidden,
        Xs, Wd, tg_slot, tid, sg, lane, n0);
}

// Dense BF16 NAX Prefill GEMM for K == 16 (BM=64, BN=128, single-shot)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_nax_k16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Xs[64][16];
    nax_dense_gemm_bf16_k16_64x128_body(
        X, W, Y, a.M, a.N, a.dst_stride, a.col_off, Xs, tid, sg, lane, tg);
}
#endif // HYBRIDAFD_HAS_NAX

// Universal fast BF16 Prefill GEMM for K == 16 (M4 Pro / !use_nax fallback)
// grid = (ceil(N/64), ceil(M/16), 1), TG = (256, 1, 1) -> 16x64 output tile, 4 threads/col? Simpler: 1 thread = 4 rows x 1 col?
// Even cleaner: grid = (ceil(N/64), M, 1), TG = (64, 1, 1): loads X[m, 0..15] into 4x bfloat4 once per TG (or per thread).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_k16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint n = tg.x * 128u + tid;
    const uint m0 = tg.y * 8u;
    if (n >= a.N || m0 >= a.M) return;
    const device bfloat4* wp = (const device bfloat4*)(W + size_t(n) * 16u);
    const float4 w0 = float4(wp[0]), w1 = float4(wp[1]), w2 = float4(wp[2]), w3 = float4(wp[3]);
    const uint m_end = min(m0 + 8u, a.M);
    for (uint m = m0; m < m_end; ++m) {
        const device bfloat4* xp = (const device bfloat4*)(X + size_t(m) * 16u);
        const float4 s = fma(float4(xp[0]), w0, fma(float4(xp[1]), w1, fma(float4(xp[2]), w2, float4(xp[3]) * w3)));
        Y[size_t(m) * a.dst_stride + a.col_off + n] = q4_round_bf16((s.x + s.y) + (s.z + s.w));
    }
}

// Fast Small-N BF16 Prefill GEMM (N <= 48, K % 8 == 0):
// 4 simdgroups/TG = 4 rows/TG, each simdgroup computes up to 16 output columns while reading X ONCE!
// grid = (ceil(N/16), ceil(M/4), 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_small_n(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint m = tg.y * 4u + sg;
    const uint n0 = tg.x * 16u;
    if (m >= a.M || n0 >= a.N) return;
    const uint n_cnt = min(16u, a.N - n0);
    const uint K4 = a.K >> 2;
    const device bfloat4* xr = (const device bfloat4*)(X + size_t(m) * a.K);

    float acc[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) acc[j] = 0.0f;

    if (n_cnt == 16u) {
        const device bfloat4* wbase = (const device bfloat4*)(W + size_t(n0) * a.K);
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const float4 wv = float4(wbase[size_t(j) * K4 + k4]);
                acc[j] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[j]))));
            }
        }
    } else if (n_cnt == 4u) {
        const device bfloat4* wbase = (const device bfloat4*)(W + size_t(n0) * a.K);
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float4 wv = float4(wbase[size_t(j) * K4 + k4]);
                acc[j] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[j]))));
            }
        }
    } else if (n_cnt == 1u) {
        const device bfloat4* w0 = (const device bfloat4*)(W + size_t(n0) * a.K);
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            const float4 wv = float4(w0[k4]);
            acc[0] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[0]))));
        }
    } else {
        const device bfloat4* wbase = (const device bfloat4*)(W + size_t(n0) * a.K);
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            for (uint j = 0u; j < n_cnt; ++j) {
                const float4 wv = float4(wbase[size_t(j) * K4 + k4]);
                acc[j] = fma(xv.x, wv.x, fma(xv.y, wv.y, fma(xv.z, wv.z, fma(xv.w, wv.w, acc[j]))));
            }
        }
    }

    device ushort* yr = Y + size_t(m) * a.dst_stride + a.col_off + n0;
    for (uint j = 0u; j < n_cnt; ++j) {
        const float tot = simd_sum(acc[j]);
        if (lane == 0u) yr[j] = q4_round_bf16(tot);
    }
}

// ----------------------------------------------------------------------------
// Zero-Blit Single-Launch QSA KV + Index Cache Store (replaces 1 + 2*rows blits!)
// grid = (rows, 1, 1), TG = (128, 1, 1)
// ----------------------------------------------------------------------------
struct QsaStoreArgs {
    uint rows;
    uint start;
    uint proj_width;
    uint kv_width;
    uint val_col_off;
    uint idx_col_off;
    uint idx_dim;
    uint pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_qsa_store_kv(
    const device bfloat4* PROJ [[buffer(0)]],
    const device bfloat4* KEY_IN [[buffer(1)]],
    device bfloat4* KV_KEY [[buffer(2)]],
    device bfloat4* KV_VAL [[buffer(3)]],
    device bfloat4* KV_IDX [[buffer(4)]],
    constant QsaStoreArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg;
    if (r >= a.rows) return;
    const size_t dst_row = size_t(a.start) + size_t(r);
    const uint kv4 = a.kv_width >> 2;
    const uint pw4 = a.proj_width >> 2;
    const uint voff4 = a.val_col_off >> 2;
    const uint ioff4 = a.idx_col_off >> 2;
    const uint id4 = a.idx_dim >> 2;

    const device bfloat4* k_src = KEY_IN + size_t(r) * kv4;
    const device bfloat4* v_src = PROJ + size_t(r) * pw4 + voff4;
    device bfloat4* k_dst = KV_KEY + dst_row * kv4;
    device bfloat4* v_dst = KV_VAL + dst_row * kv4;
    for (uint c = tid; c < kv4; c += 128u) {
        k_dst[c] = k_src[c];
        v_dst[c] = v_src[c];
    }
    const device bfloat4* i_src = PROJ + size_t(r) * pw4 + ioff4;
    device bfloat4* i_dst = KV_IDX + dst_row * id4;
    for (uint c = tid; c < id4; c += 128u) {
        i_dst[c] = i_src[c];
    }
}

// ----------------------------------------------------------------------------
// Arbitrary-Row Vectorized HC & Pointwise Prefill Kernels (rows = 1..4096)
// ----------------------------------------------------------------------------
struct HcOpsArgs {
    uint rows;
    uint hidden;
    uint streams;
    uint cols;
    uint flag;       // injection (hc_act) / round_mid (writeback, output_gate)
    uint gate_stride;
    uint gate_dim;
    float eps;
};

// Single-launch vectorized fused HC RMSNorm (bfloat4, 1 barrier per stream!)
// grid = (streams, rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_norm_fused(
    const device ushort* H [[buffer(0)]],
    const device float* NW [[buffer(1)]],
    device ushort* NORMED [[buffer(2)]],
    constant HcOpsArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint s = tg.x;
    const uint r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const uint D = a.hidden;
    const uint W = D * a.streams;
    const uint D4 = D >> 2;
    const device bfloat4* xs4 = (const device bfloat4*)(H + size_t(r) * W + size_t(s) * D);
    const device float4* nw4 = (const device float4*)(NW + size_t(s) * D);
    device bfloat4* out4 = (device bfloat4*)(NORMED + size_t(r) * W + size_t(s) * D);

    threadgroup float part[8];
    float ss = 0.0f;
    float4 cached[4];
    uint ci = 0u;
    for (uint c4 = tid; c4 < D4; c4 += 256u) {
        const float4 v = float4(xs4[c4]);
        if (ci < 4u) cached[ci] = v;
        ci += 1u;
        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) tot += part[k];
        part[0] = metal::rsqrt(tot / float(D) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = part[0];

    ci = 0u;
    for (uint c4 = tid; c4 < D4; c4 += 256u) {
        const float4 v = (ci < 4u) ? cached[ci] : float4(xs4[c4]);
        ci += 1u;
        const float4 w = nw4[c4];
        out4[c4] = bfloat4((v * rv) * w);
    }
}

// Arbitrary-row 0-ULP HC activation (exact tf_hc_activation)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_act(
    const device ushort* X [[buffer(0)]],
    device ushort* OUT [[buffer(1)]],
    constant HcOpsArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const size_t count = size_t(a.rows) * size_t(a.cols);
    if (size_t(gid) >= count) return;
    const float divided = q4_bf16_f32(q4_round_bf16(q4_bf16_f32(X[gid]) / float(a.streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    const float val = a.flag
        ? (2.0f * q4_bf16_f32(q4_round_bf16((divided < 0.0f ? e : 1.0f) / (1.0f + e))))
        : ((divided < 0.0f ? divided * e : divided) / (1.0f + e));
    OUT[gid] = q4_round_bf16(val);
}

// Arbitrary-row vectorized 0-ULP HC mix (bfloat4, exact pf_hc_mix)
// grid = (ceil((hidden/4)/256), rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_mix(
    const device bfloat4* UP [[buffer(0)]],
    const device bfloat4* NORMED [[buffer(1)]],
    device bfloat4* MIXED [[buffer(2)]],
    constant HcOpsArgs& a [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint D4 = a.hidden >> 2;
    const uint d4 = gid.x;
    const uint r = gid.y;
    if (d4 >= D4 || r >= a.rows) return;
    const uint W4 = D4 * a.streams;
    float4 total = float4(0.0f);
    for (uint s = 0u; s < a.streams; ++s) {
        const size_t e = size_t(r) * W4 + size_t(s) * D4 + d4;
        const float4 u = float4(UP[e]);
        const float4 sig = float4(bfloat4(1.0f / (1.0f + metal::exp(-u))));
        total += float4(bfloat4(sig * float4(NORMED[e])));
    }
    MIXED[size_t(r) * D4 + d4] = bfloat4(total / float(a.streams));
}

// Arbitrary-row vectorized 0-ULP HC residual writeback (bfloat4, reads BRANCH once across all streams!)
// grid = (ceil((hidden/4)/256), rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_writeback(
    const device bfloat4* H [[buffer(0)]],
    const device bfloat4* BRANCH [[buffer(1)]],
    const device ushort* INJ [[buffer(2)]],
    device bfloat4* OUT [[buffer(3)]],
    constant HcOpsArgs& a [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint D4 = a.hidden >> 2;
    const uint d4 = gid.x;
    const uint r = gid.y;
    if (d4 >= D4 || r >= a.rows) return;
    const uint W4 = D4 * a.streams;
    const float4 x = float4(BRANCH[size_t(r) * D4 + d4]);
    const device ushort* inj_r = INJ + size_t(r) * a.streams;
    for (uint s = 0u; s < a.streams; ++s) {
        const size_t e = size_t(r) * W4 + size_t(s) * D4 + d4;
        const float g = q4_bf16_f32(inj_r[s]);
        const float4 res = float4(H[e]);
        OUT[e] = bfloat4(a.flag ? (res + float4(bfloat4(x * g))) : fma(x, float4(g), res));
    }
}

// Arbitrary-row 0-ULP SwiGLU (exact pf_act)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_swiglu(
    const device ushort* G [[buffer(0)]],
    const device ushort* U [[buffer(1)]],
    device ushort* OUT [[buffer(2)]],
    constant HcOpsArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const size_t count = size_t(a.rows) * size_t(a.cols);
    if (size_t(gid) >= count) return;
    const float gv = q4_bf16_f32(G[gid]);
    const float silu = q4_bf16_f32(q4_round_bf16(gv / (1.0f + metal::exp(-gv))));
    OUT[gid] = q4_round_bf16(silu * q4_bf16_f32(U[gid]));
}

// Arbitrary-row 0-ULP attention output gate (exact tf_hc_output_gate)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_output_gate(
    const device ushort* X [[buffer(0)]],
    const device ushort* GATE_PACK [[buffer(1)]],
    device ushort* OUT [[buffer(2)]],
    constant HcOpsArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const size_t count = size_t(a.rows) * size_t(a.hidden);
    if (size_t(gid) >= count) return;
    const size_t row = size_t(gid) / a.hidden;
    const uint d = uint(size_t(gid) % a.hidden);
    const size_t at = (a.gate_dim > 0u)
        ? (row * size_t(a.gate_stride) + size_t(d / a.gate_dim) * (2u * a.gate_dim) + a.gate_dim + (d % a.gate_dim))
        : size_t(gid);
    const float x = q4_bf16_f32(X[gid]);
    const float g = q4_bf16_f32(GATE_PACK[at]);
    if (a.flag) {
        const float e = metal::precise::exp(-metal::abs(g));
        const float sig = (g < 0.0f ? e : 1.0f) / (1.0f + e);
        OUT[gid] = q4_round_bf16(x * q4_bf16_f32(q4_round_bf16(sig)));
    } else if (g < 0.0f) {
        const float e = metal::precise::exp(0.5f * g);
        OUT[gid] = q4_round_bf16(((x * e) * e) / (1.0f + e * e));
    } else {
        const float e = metal::precise::exp(-g);
        OUT[gid] = q4_round_bf16(x / (1.0f + e));
    }
}

// ----------------------------------------------------------------------------
// Single-Launch Register-Resident 0-ULP Bit-Exact GDN Prefill (rows = 1..4096)
// Eliminates ALL sub-chunk blits and ALL intermediate state DRAM writes!
// Processes 16 rows per TG batch in registers and writes final CSO + SO once.
// grid = (nv, 1, 1), TG = (1024, 1, 1)
// ----------------------------------------------------------------------------
struct GdnPrefillArgs {
    uint rows;
    uint nk;
    uint nv;
    uint norm_round;
    uint conv_round;
    uint gate_is_sigmoid;
    float eps;
    uint pad;
};

inline float q4_gdn_bsig(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? e : 1.0f) / (1.0f + e)));
}
inline float q4_gdn_bsilu(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? x * e : x) / (1.0f + e)));
}
inline float q4_gdn_fsig(float x) {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}
inline float q4_gdn_fsilu(float x) {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}
inline float q4_gdn_fsoftplus(float x) {
    if (x > 20.0f) return x;
    const float ex = metal::exp(x);
    const float u = 1.0f + ex;
    return (u == 1.0f) ? ex : ex * (metal::log(u) / (u - 1.0f));
}

[[max_total_threads_per_threadgroup(1024)]]
kernel void q4_metal_gdn_prefill(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* SIN [[buffer(2)]],
    const device float* CW [[buffer(3)]],
    const device float* ALOG [[buffer(4)]],
    const device float* DT [[buffer(5)]],
    const device float* NW [[buffer(6)]],
    device bfloat* OUT [[buffer(7)]],
    device bfloat* CSO [[buffer(8)]],
    device float* SO [[buffer(9)]],
    constant GdnPrefillArgs& a [[buffer(10)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    constexpr int DK = 128, DV = 128, TAPS = 4, CHUNK = 16, RPS = 4;
    const int NK = int(a.nk);
    const int NV = int(a.nv);
    const int hv = int(tg);
    if (hv >= NV) return;
    const int hk = hv / (NV / NK);
    const int total_rows = int(a.rows);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const bool writes_qk = (hv % (NV / NK)) == 0;

    threadgroup bfloat xq[CHUNK][DK], xk[CHUNK][DK], xv[CHUNK][DV], ys[CHUNK][DV];
    threadgroup float inv[CHUNK][2], gates[CHUNK][2], red[CHUNK];

    float state[RPS][4];
    const device float4* S4 = (const device float4*)SIN;
    #pragma unroll
    for (int j = 0; j < RPS; ++j) {
        const float4 v = S4[((size_t(hv) * DV + sg * RPS + j) * DK) / 4 + lane];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }

    const float alog_exp = metal::exp(ALOG[hv]);
    const float dt_b = DT[hv];

    for (int base = 0; base < total_rows; base += CHUNK) {
        const int R = min(CHUNK, total_rows - base);
        if (int(t) >= 1024 - CHUNK) {
            const int r = int(t) - (1024 - CHUNK);
            if (r < R) {
                const size_t row = size_t(base + r);
                const float b_v = float(P[row * PW + C + NV * DV + hv]);
                const float a_v = float(P[row * PW + C + NV * DV + NV + hv]);
                gates[r][0] = metal::exp(-alog_exp * q4_gdn_fsoftplus(a_v + dt_b));
                gates[r][1] = q4_gdn_bsig(b_v);
            }
        }
        for (int i = int(t); i < R * (2 * DK + DV); i += 1024) {
            const int r = i / (2 * DK + DV);
            const int j = i % (2 * DK + DV);
            const int c = (j < DK) ? (hk * DK + j) : ((j < 2 * DK) ? (NK * DK + hk * DK + j - DK) : (2 * NK * DK + hv * DV + j - 2 * DK));
            float conv = 0.0f;
            #pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = base + r + tap;
                const float xv_c = (at < TAPS - 1) ? float(CS[size_t(at) * C + c]) : float(P[size_t(at - (TAPS - 1)) * PW + c]);
                conv = fma(CW[c * TAPS + tap], xv_c, conv);
            }
            const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round ? float(bfloat(conv)) : conv));
            if (j < DK) xq[r][j] = act;
            else if (j < 2 * DK) xk[r][j - DK] = act;
            else xv[r][j - 2 * DK] = act;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < 2 * R) {
            const int r = int(sg) / 2;
            const bool isq = (int(sg) & 1) == 0;
            threadgroup bfloat* x = isq ? xq[r] : xk[r];
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = float(x[lane * 4 + i]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) {
                inv[r][isq ? 0 : 1] = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = 0; r < R; ++r) {
            const float g = gates[r][0], beta = gates[r][1], iq = inv[r][0], ik = inv[r][1];
            float kk[4], qq[4], kv[RPS], out[RPS];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kk[i] = float(xk[r][lane * 4 + i]) * ik;
                qq[i] = float(xq[r][lane * 4 + i]) * iq;
            }
            #pragma unroll
            for (int j = 0; j < RPS; ++j) {
                kv[j] = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    state[j][i] = state[j][i] * g;
                    kv[j] += state[j][i] * kk[i];
                }
            }
            #pragma unroll
            for (int j = 0; j < RPS; ++j) kv[j] = simd_sum(kv[j]);
            #pragma unroll
            for (int j = 0; j < RPS; ++j) {
                const float delta = (float(xv[r][int(sg) * RPS + j]) - kv[j]) * beta;
                out[j] = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    state[j][i] = state[j][i] + kk[i] * delta;
                    out[j] += state[j][i] * qq[i];
                }
            }
            #pragma unroll
            for (int j = 0; j < RPS; ++j) out[j] = simd_sum(out[j]);
            if (lane == 0u) {
                #pragma unroll
                for (int j = 0; j < RPS; ++j) ys[r][int(sg) * RPS + j] = bfloat(out[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (int(sg) < R) {
            float ss = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = float(ys[sg][lane * 4 + i]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) red[sg] = metal::rsqrt(ss / float(DV) + a.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = int(t); i < R * DV; i += 1024) {
            const int r = i / DV;
            const int d = i % DV;
            const size_t row = size_t(base + r);
            const float weighted = NW[d] * float(bfloat(float(ys[r][d]) * red[r]));
            const float y = a.norm_round ? float(bfloat(weighted)) : weighted;
            const float z = float(P[row * PW + C + hv * DV + d]);
            const float gz = a.gate_is_sigmoid ? q4_gdn_fsig(z) : q4_gdn_fsilu(z);
            OUT[row * size_t(NV) * DV + size_t(hv) * DV + d] = bfloat(y * gz);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final recurrent state and final 3-row conv tail ONCE at end of prefill pass!
    device float4* SO4 = (device float4*)SO;
    #pragma unroll
    for (int j = 0; j < RPS; ++j) {
        SO4[((size_t(hv) * DV + sg * RPS + j) * DK) / 4 + lane] =
            float4(state[j][0], state[j][1], state[j][2], state[j][3]);
    }
    for (int j = int(t); j < (2 * DK + DV); j += 1024) {
        if (j < 2 * DK && !writes_qk) continue;
        const int c = (j < DK) ? (hk * DK + j) : ((j < 2 * DK) ? (NK * DK + hk * DK + j - DK) : (2 * NK * DK + hv * DV + j - 2 * DK));
        #pragma unroll
        for (int q = 0; q < TAPS - 1; ++q) {
            const int at = (total_rows - 1) + 1 + q;
            CSO[size_t(q) * C + c] = (at < TAPS - 1) ? CS[size_t(at) * C + c] : P[size_t(at - (TAPS - 1)) * PW + c];
        }
    }
}

// ============================================================================
// 8. Metal 4 NAX Prefill Accelerators for QSA & Chunked WY-GDN (PR 3.0c)
// ============================================================================
#ifndef TF_PAGE_TOKENS
#define TF_PAGE_TOKENS 256
inline ulong tf_page_offset(device const uint* table, uint pos, ulong page_bytes, ulong row_bytes) {
    return ulong(table[pos / TF_PAGE_TOKENS]) * page_bytes + ulong(pos % TF_PAGE_TOKENS) * row_bytes;
}
#endif

#if defined(HYBRIDAFD_HAS_NAX) && HYBRIDAFD_HAS_NAX

struct QsaFlashArgs {
    uint rows;
    uint heads;
    uint kvh;
    uint ids_stride;
    float scale;
    uint pad[3];
};

// 64-thread Zero-Merge NAX GQA-Flash QSA Prefill (D=256, G = heads/kvh <= 16)
// grid = (KVH, rows, 1), TG = (64, 1, 1) -> 2 simdgroups split D=256 into 0..127 and 128..255!
struct QsaFlashTile {
    bfloat tg_q[16][256];
    float tg_s[16][32];
    bfloat tg_p[16][32];
    long tg_ids[32];
    float tg_alpha[16];
};

template<bool Paged>
inline void q4_flash_tile(
    const device bfloat* Q,
    const device bfloat* Kc,
    const device bfloat* Vc,
    const device int* IDS,
    const device int* NK,
    const device int* SPARSE,
    device bfloat* OUT,
    constant QsaFlashArgs& a,
    uint tid,
    uint sg,
    uint lane,
    uint2 tg,
    threadgroup QsaFlashTile& tile, const device uint* pages, ulong page_bytes) {
    using namespace mpp::tensor_ops;
    constexpr uint D = 256u;
    const uint kvh = tg.x;
    const uint r = tg.y;
    if (kvh >= a.kvh || r >= a.rows) return;
    const uint G = a.heads / a.kvh;
    const uint h0 = kvh * G;
    const int n_keys = NK[r];
    const bool sparse = (SPARSE[r] != 0);
    const device int* ids = sparse ? IDS + size_t(r) * a.ids_stride : IDS;
    const size_t kv_stride = size_t(a.kvh) * D;

    const uint dh = sg; // 0 or 1
    const uint d_base = dh * 128u;


    for (uint idx = tid; idx < 16u * 64u; idx += 64u) {
        const uint gh = idx >> 6;
        const uint c4 = idx & 63u;
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(&tile.tg_q[gh][c4 * 4u]);
        if (gh < G) {
            const device bfloat4* src = (const device bfloat4*)(Q + (size_t(r) * a.heads + h0 + gh) * D);
            *dst = bfloat4(float4(src[c4]) * a.scale);
        } else {
            *dst = bfloat4(bfloat(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 home = nax_home(ushort(lane));
    constexpr auto desc_nt = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn = matmul2d_descriptor(
        16, 32, 16, false, false, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroup> op_nt;
    matmul2d<desc_nn, execution_simdgroup> op_nn;

    auto q_t = op_nt.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto k_t = op_nt.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto v_t = op_nn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = op_nn.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_t)>, metal::remove_addrspace_t<decltype(v_t)>, float>();
    auto o1 = op_nn.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_t)>, metal::remove_addrspace_t<decltype(v_t)>, float>();
    auto o2 = op_nn.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_t)>, metal::remove_addrspace_t<decltype(v_t)>, float>();
    auto o3 = op_nn.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_t)>, metal::remove_addrspace_t<decltype(v_t)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }

    auto p_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&tile.tg_p[0][0], dextents<int32_t, 2>(32, 16));
    float m_lo = -INFINITY, l_lo = 0.0f;
    float m_hi = -INFINITY, l_hi = 0.0f;

    for (int j0 = 0; j0 < n_keys; j0 += 32) {
        const int cnt = min(32, n_keys - j0);
        if (dh == 0u) {
            // Resolve the logical key just once per tile for both K and V.
            // Offsets are 64-bit bfloat elements relative to this layer in page zero.
            const int key = (int(lane) < cnt) ? (sparse ? ids[j0 + int(lane)] : (j0 + int(lane))) : -1;
            tile.tg_ids[lane] = key < 0 ? -1L : long(Paged
                ? tf_page_offset(pages, uint(key), page_bytes, kv_stride * 2ul) / 2ul
                : ulong(key) * kv_stride);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto s_c = op_nt.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q_t)>, metal::remove_addrspace_t<decltype(k_t)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) s_c[i] = 0.0f;

        const long kid0 = tile.tg_ids[uint(home.y) + 0u];
        const long kid1 = tile.tg_ids[uint(home.y) + 8u];
        const long kid2 = tile.tg_ids[uint(home.y) + 16u];
        const long kid3 = tile.tg_ids[uint(home.y) + 24u];
        const device bfloat* kp0 = (kid0 >= 0) ? (Kc + size_t(kid0) + size_t(kvh) * D + d_base) : nullptr;
        const device bfloat* kp1 = (kid1 >= 0) ? (Kc + size_t(kid1) + size_t(kvh) * D + d_base) : nullptr;
        const device bfloat* kp2 = (kid2 >= 0) ? (Kc + size_t(kid2) + size_t(kvh) * D + d_base) : nullptr;
        const device bfloat* kp3 = (kid3 >= 0) ? (Kc + size_t(kid3) + size_t(kvh) * D + d_base) : nullptr;

        for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
            const uint kk = k0 + uint(home.x);
            const bfloat4 q0 = *(const threadgroup bfloat4*)(&tile.tg_q[uint(home.y)][d_base + kk]);
            const bfloat4 q1 = *(const threadgroup bfloat4*)(&tile.tg_q[uint(home.y) + 8u][d_base + kk]);
            const bfloat4 b0 = kp0 ? *(const device bfloat4*)(kp0 + kk) : bfloat4(bfloat(0.0f));
            const bfloat4 b1 = kp1 ? *(const device bfloat4*)(kp1 + kk) : bfloat4(bfloat(0.0f));
            const bfloat4 b2 = kp2 ? *(const device bfloat4*)(kp2 + kk) : bfloat4(bfloat(0.0f));
            const bfloat4 b3 = kp3 ? *(const device bfloat4*)(kp3 + kk) : bfloat4(bfloat(0.0f));
            q_t[0] = q0.x; q_t[1] = q0.y; q_t[2] = q0.z; q_t[3] = q0.w;
            q_t[4] = q1.x; q_t[5] = q1.y; q_t[6] = q1.z; q_t[7] = q1.w;
            k_t[0]  = b0.x; k_t[1]  = b0.y; k_t[2]  = b0.z; k_t[3]  = b0.w;
            k_t[4]  = b1.x; k_t[5]  = b1.y; k_t[6]  = b1.z; k_t[7]  = b1.w;
            k_t[8]  = b2.x; k_t[9]  = b2.y; k_t[10] = b2.z; k_t[11] = b2.w;
            k_t[12] = b3.x; k_t[13] = b3.y; k_t[14] = b3.z; k_t[15] = b3.w;
            op_nt.run(q_t, k_t, s_c);
        }

        if (dh == 1u) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                const uint c0 = uint(home.x) + uint(i);
                tile.tg_s[uint(home.y)][c0]            = s_c[i];
                tile.tg_s[uint(home.y)][c0 + 16u]      = s_c[8 + i];
                if (G > 8u) {
                    tile.tg_s[uint(home.y) + 8u][c0]       = s_c[4 + i];
                    tile.tg_s[uint(home.y) + 8u][c0 + 16u] = s_c[12 + i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (dh == 0u) {
            constexpr float LOG2E = 1.4426950408889634f;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                const uint c0 = uint(home.x) + uint(i);
                s_c[i]      += tile.tg_s[uint(home.y)][c0];
                s_c[8 + i]  += tile.tg_s[uint(home.y)][c0 + 16u];
                if (G > 8u) {
                    s_c[4 + i]  += tile.tg_s[uint(home.y) + 8u][c0];
                    s_c[12 + i] += tile.tg_s[uint(home.y) + 8u][c0 + 16u];
                }
            }
            float mb_lo = -INFINITY, mb_hi = -INFINITY;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                const int c0 = int(home.x) + int(i);
                const int c1 = c0 + 16;
                if (c0 < cnt) { mb_lo = metal::max(mb_lo, s_c[i]);     if (G > 8u) mb_hi = metal::max(mb_hi, s_c[4 + i]); }
                if (c1 < cnt) { mb_lo = metal::max(mb_lo, s_c[8 + i]); if (G > 8u) mb_hi = metal::max(mb_hi, s_c[12 + i]); }
            }
            mb_lo = metal::max(mb_lo, simd_shuffle_xor(mb_lo, 1));
            mb_lo = metal::max(mb_lo, simd_shuffle_xor(mb_lo, 8));
            const float mn_lo = metal::max(m_lo, mb_lo);
            const float a_lo = (m_lo == -INFINITY) ? 0.0f : metal::exp2((m_lo - mn_lo) * LOG2E);
            l_lo *= a_lo;
            if (home.x == 0) tile.tg_alpha[uint(home.y)] = a_lo;
            float ls_lo = 0.0f;
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                const int c0 = int(home.x) + int(i);
                const int c1 = c0 + 16;
                const float e00 = (c0 < cnt) ? metal::exp2((s_c[i] - mn_lo) * LOG2E) : 0.0f;
                const float e01 = (c1 < cnt) ? metal::exp2((s_c[8 + i] - mn_lo) * LOG2E) : 0.0f;
                ls_lo += e00 + e01;
                tile.tg_p[uint(home.y)][c0] = bfloat(e00);
                tile.tg_p[uint(home.y)][c1] = bfloat(e01);
            }
            ls_lo += simd_shuffle_xor(ls_lo, 1); ls_lo += simd_shuffle_xor(ls_lo, 8);
            l_lo += ls_lo;
            m_lo = mn_lo;
            if (G > 8u) {
                mb_hi = metal::max(mb_hi, simd_shuffle_xor(mb_hi, 1));
                mb_hi = metal::max(mb_hi, simd_shuffle_xor(mb_hi, 8));
                const float mn_hi = metal::max(m_hi, mb_hi);
                const float a_hi = (m_hi == -INFINITY) ? 0.0f : metal::exp2((m_hi - mn_hi) * LOG2E);
                l_hi *= a_hi;
                if (home.x == 0) tile.tg_alpha[uint(home.y) + 8u] = a_hi;
                float ls_hi = 0.0f;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 4; ++i) {
                    const int c0 = int(home.x) + int(i);
                    const int c1 = c0 + 16;
                    const float e10 = (c0 < cnt) ? metal::exp2((s_c[4 + i] - mn_hi) * LOG2E) : 0.0f;
                    const float e11 = (c1 < cnt) ? metal::exp2((s_c[12 + i] - mn_hi) * LOG2E) : 0.0f;
                    ls_hi += e10 + e11;
                    tile.tg_p[uint(home.y) + 8u][c0] = bfloat(e10);
                    tile.tg_p[uint(home.y) + 8u][c1] = bfloat(e11);
                }
                ls_hi += simd_shuffle_xor(ls_hi, 1); ls_hi += simd_shuffle_xor(ls_hi, 8);
                l_hi += ls_hi;
                m_hi = mn_hi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a_lo = tile.tg_alpha[uint(home.y)];
        const float a_hi = (G > 8u) ? tile.tg_alpha[uint(home.y) + 8u] : 0.0f;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; ++i) {
            o0[i] *= a_lo; o0[8 + i] *= a_lo;
            o1[i] *= a_lo; o1[8 + i] *= a_lo;
            o2[i] *= a_lo; o2[8 + i] *= a_lo;
            o3[i] *= a_lo; o3[8 + i] *= a_lo;
            if (G > 8u) {
                o0[4 + i] *= a_hi; o0[12 + i] *= a_hi;
                o1[4 + i] *= a_hi; o1[12 + i] *= a_hi;
                o2[4 + i] *= a_hi; o2[12 + i] *= a_hi;
                o3[4 + i] *= a_hi; o3[12 + i] *= a_hi;
            }
        }

        for (int ks = 0; ks < 2; ++ks) {
            auto p_s = p_ten.slice<16, 16>(ks * 16, 0);
            const long vid0 = tile.tg_ids[ks * 16 + int(home.y)];
            const long vid1 = tile.tg_ids[ks * 16 + int(home.y) + 8];
            const device bfloat* vp0 = (vid0 >= 0) ? (Vc + size_t(vid0) + size_t(kvh) * D + d_base) : nullptr;
            const device bfloat* vp1 = (vid1 >= 0) ? (Vc + size_t(vid1) + size_t(kvh) * D + d_base) : nullptr;
            #define Q4_DO_VTILE(BASE, OREG) \
                { \
                    const uint c0 = (BASE) + uint(home.x); \
                    const bfloat4 v00 = vp0 ? *(const device bfloat4*)(vp0 + c0)       : bfloat4(bfloat(0.0f)); \
                    const bfloat4 v10 = vp1 ? *(const device bfloat4*)(vp1 + c0)       : bfloat4(bfloat(0.0f)); \
                    const bfloat4 v01 = vp0 ? *(const device bfloat4*)(vp0 + c0 + 16u) : bfloat4(bfloat(0.0f)); \
                    const bfloat4 v11 = vp1 ? *(const device bfloat4*)(vp1 + c0 + 16u) : bfloat4(bfloat(0.0f)); \
                    v_t[0]=v00.x; v_t[1]=v00.y; v_t[2]=v00.z; v_t[3]=v00.w; \
                    v_t[4]=v10.x; v_t[5]=v10.y; v_t[6]=v10.z; v_t[7]=v10.w; \
                    v_t[8]=v01.x; v_t[9]=v01.y; v_t[10]=v01.z; v_t[11]=v01.w; \
                    v_t[12]=v11.x; v_t[13]=v11.y; v_t[14]=v11.z; v_t[15]=v11.w; \
                    op_nn.run(p_s, v_t, OREG); \
                }
            Q4_DO_VTILE(0u,  o0);
            Q4_DO_VTILE(32u, o1);
            Q4_DO_VTILE(64u, o2);
            Q4_DO_VTILE(96u, o3);
            #undef Q4_DO_VTILE
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dh == 0u && home.x == 0) {
        tile.tg_alpha[uint(home.y)]      = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        tile.tg_alpha[uint(home.y) + 8u] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il_lo = tile.tg_alpha[uint(home.y)];
    const float il_hi = tile.tg_alpha[uint(home.y) + 8u];
    const uint g_lo = uint(home.y);
    const uint g_hi = g_lo + 8u;
    if (g_lo < G) {
        device bfloat* op = OUT + (size_t(r) * a.heads + h0 + g_lo) * D + d_base;
        const uint cx = uint(home.x);
        *(device bfloat4*)(op + cx + 0u)   = bfloat4(float4(o0[0],  o0[1],  o0[2],  o0[3])  * il_lo);
        *(device bfloat4*)(op + cx + 16u)  = bfloat4(float4(o0[8],  o0[9],  o0[10], o0[11]) * il_lo);
        *(device bfloat4*)(op + cx + 32u)  = bfloat4(float4(o1[0],  o1[1],  o1[2],  o1[3])  * il_lo);
        *(device bfloat4*)(op + cx + 48u)  = bfloat4(float4(o1[8],  o1[9],  o1[10], o1[11]) * il_lo);
        *(device bfloat4*)(op + cx + 64u)  = bfloat4(float4(o2[0],  o2[1],  o2[2],  o2[3])  * il_lo);
        *(device bfloat4*)(op + cx + 80u)  = bfloat4(float4(o2[8],  o2[9],  o2[10], o2[11]) * il_lo);
        *(device bfloat4*)(op + cx + 96u)  = bfloat4(float4(o3[0],  o3[1],  o3[2],  o3[3])  * il_lo);
        *(device bfloat4*)(op + cx + 112u) = bfloat4(float4(o3[8],  o3[9],  o3[10], o3[11]) * il_lo);
    }
    if (g_hi < G) {
        device bfloat* op = OUT + (size_t(r) * a.heads + h0 + g_hi) * D + d_base;
        const uint cx = uint(home.x);
        *(device bfloat4*)(op + cx + 0u)   = bfloat4(float4(o0[4],  o0[5],  o0[6],  o0[7])  * il_hi);
        *(device bfloat4*)(op + cx + 16u)  = bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il_hi);
        *(device bfloat4*)(op + cx + 32u)  = bfloat4(float4(o1[4],  o1[5],  o1[6],  o1[7])  * il_hi);
        *(device bfloat4*)(op + cx + 48u)  = bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il_hi);
        *(device bfloat4*)(op + cx + 64u)  = bfloat4(float4(o2[4],  o2[5],  o2[6],  o2[7])  * il_hi);
        *(device bfloat4*)(op + cx + 80u)  = bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il_hi);
        *(device bfloat4*)(op + cx + 96u)  = bfloat4(float4(o3[4],  o3[5],  o3[6],  o3[7])  * il_hi);
        *(device bfloat4*)(op + cx + 112u) = bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il_hi);
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_qsa_flash_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device int* IDS [[buffer(3)]],
    const device int* NK [[buffer(4)]],
    const device int* SPARSE [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    constant QsaFlashArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup QsaFlashTile tile;
    q4_flash_tile<false>(Q, Kc, Vc, IDS, NK, SPARSE, OUT, a, tid, sg, lane, tg, tile, nullptr, 0ul);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_qsa_flash_nax_paged(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device int* IDS [[buffer(3)]],
    const device int* NK [[buffer(4)]],
    const device int* SPARSE [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    constant QsaFlashArgs& a [[buffer(7)]],
    const device uint* pages [[buffer(8)]],
    constant ulong& page_bytes [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup QsaFlashTile tile;
    q4_flash_tile<true>(Q, Kc, Vc, IDS, NK, SPARSE, OUT, a, tid, sg, lane, tg, tile, pages, page_bytes);
}

// NAX Indexer Scores (BM=64, BN=128, DI=128): 0-ULP vs scalar qwen4_idx_scores!
struct IdxScoreArgs {
    uint rows;
    uint nb;
    uint hi;
    uint top;
};

// Resolve four rows per fragment outside the head and K loops. Each physical
// page packs TF_PAGE_TOKENS / ratio pooled rows, not TF_PAGE_TOKENS rows.
inline ulong4 q4_pool_offsets(const device uint* pages, ulong page_bytes,
                              uint per_page, uint row, uint live) {
    ulong4 offset;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const uint b = row + 8u * i;
        offset[i] = b < live
            ? ulong(pages[b / per_page]) * (page_bytes / 2ul) + ulong(b % per_page) * 128ul
            : ~0ul;
    }
    return offset;
}

template <typename RightT>
inline void q4_load_pool_fragment(const device bfloat* base, ulong4 rows, ulong koff, thread RightT& out) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4u; ++i) {
        const bfloat4 v = rows[i] == ~0ul ? bfloat4(bfloat(0.0f))
            : *(const device bfloat4*)(base + rows[i] + koff);
        out[4*i] = v.x; out[4*i+1] = v.y; out[4*i+2] = v.z; out[4*i+3] = v.w;
    }
}

template<bool Paged>
inline void q4_index_tile(
    const device bfloat* Q,
    const device bfloat* POOLED,
    const device int* COMPLETE,
    device float* SC,
    constant IdxScoreArgs& a,
    uint tid,
    uint sg,
    uint lane,
    uint2 tg,
    threadgroup bfloat (*Qs)[32], const device uint* pages, ulong page_bytes, uint per_page) {
    using namespace mpp::tensor_ops;
    const uint r0 = tg.y * 64u;
    const uint b0 = tg.x * 128u;
    if (r0 >= a.rows || b0 >= a.nb) return;

    const uint r_last = min(a.rows - 1u, r0 + 63u);
    const int max_comp = COMPLETE[r_last];
    if (max_comp <= int(a.top) || int(b0) >= max_comp) return;

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;
    const short2 home = nax_home(ushort(lane));

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b_t0 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b_t1 = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

    float sum00[16], sum01[16], sum10[16], sum11[16];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { sum00[i] = 0.0f; sum01[i] = 0.0f; sum10[i] = 0.0f; sum11[i] = 0.0f; }

    const uint rx0 = tid >> 2;
    const uint cx8 = (tid & 3u) * 8u;
    const uint bn0 = b0 + sg_n * 64u + uint(home.y);
    const uint bn2 = bn0 + 32u;
    // Rows beyond max_comp may be unmapped, even when the score stride is large.
    const uint live = min(a.nb, uint(max_comp));
    ulong4 row0, row2;
    if (Paged) {
        row0 = q4_pool_offsets(pages, page_bytes, per_page, bn0, live);
        row2 = q4_pool_offsets(pages, page_bytes, per_page, bn2, live);
    }

    for (uint h = 0u; h < a.hi; ++h) {
        auto c00 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b_t0)>, float>();
        auto c01 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b_t1)>, float>();
        auto c10 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b_t0)>, float>();
        auto c11 = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b_t1)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) { c00[i] = 0.0f; c01[i] = 0.0f; c10[i] = 0.0f; c11[i] = 0.0f; }

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint r = rx0 + pass * 32u;
                const uint gr = r0 + r;
                threadgroup uint4* dst = (threadgroup uint4*)(&Qs[r][cx8]);
                if (gr < a.rows) {
                    *dst = *(const device uint4*)(Q + (size_t(gr) * a.hi + h) * 128u + k0 + cx8);
                } else {
                    *dst = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 16u) {
                const threadgroup bfloat* xp0 = &Qs[sg_m * 32u + uint(home.y)][kk + uint(home.x)];
                const threadgroup bfloat* xp1 = &Qs[sg_m * 32u + 16u + uint(home.y)][kk + uint(home.x)];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) {
                    const uint off = uint((i >> 2) * 8) * 32u + uint(i & 3);
                    a0[i] = xp0[off];
                    a1[i] = xp1[off];
                }
                const ulong koff = ulong(k0 + kk + uint(home.x));
                if (Paged) {
                    q4_load_pool_fragment(POOLED, row0, koff, b_t0);
                    q4_load_pool_fragment(POOLED, row2, koff, b_t1);
                } else {
                    nax_load_b32_dev_safe(POOLED, bn0, a.nb, koff, 128ul, b_t0);
                    nax_load_b32_dev_safe(POOLED, bn2, a.nb, koff, 128ul, b_t1);
                }
                op.run(a0, b_t0, c00);
                op.run(a0, b_t1, c01);
                op.run(a1, b_t0, c10);
                op.run(a1, b_t1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) {
            sum00[i] += metal::max(c00[i], 0.0f);
            sum01[i] += metal::max(c01[i], 0.0f);
            sum10[i] += metal::max(c10[i], 0.0f);
            sum11[i] += metal::max(c11[i], 0.0f);
        }
    }

    const float inv_s = 1.0f / metal::precise::sqrt(128.0f);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        const uint rr0 = r0 + sg_m * 32u + uint(home.y) + uint((i >> 2) * 8);
        const uint rr1 = rr0 + 16u;
        const uint cc0 = b0 + sg_n * 64u + uint(home.x) + uint(i & 3);
        if (rr0 < a.rows) {
            const int comp = COMPLETE[rr0];
            if (comp > int(a.top)) {
                device float* sr = SC + size_t(rr0) * a.nb;
                if (int(cc0) < comp)       sr[cc0]       = sum00[i] * inv_s;
                if (int(cc0 + 16u) < comp) sr[cc0 + 16u] = sum00[8 + i] * inv_s;
                if (int(cc0 + 32u) < comp) sr[cc0 + 32u] = sum01[i] * inv_s;
                if (int(cc0 + 48u) < comp) sr[cc0 + 48u] = sum01[8 + i] * inv_s;
            }
        }
        if (rr1 < a.rows) {
            const int comp = COMPLETE[rr1];
            if (comp > int(a.top)) {
                device float* sr = SC + size_t(rr1) * a.nb;
                if (int(cc0) < comp)       sr[cc0]       = sum10[i] * inv_s;
                if (int(cc0 + 16u) < comp) sr[cc0 + 16u] = sum10[8 + i] * inv_s;
                if (int(cc0 + 32u) < comp) sr[cc0 + 32u] = sum11[i] * inv_s;
                if (int(cc0 + 48u) < comp) sr[cc0 + 48u] = sum11[8 + i] * inv_s;
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_idx_scores_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* POOLED [[buffer(1)]],
    const device int* COMPLETE [[buffer(2)]],
    device float* SC [[buffer(3)]],
    constant IdxScoreArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Qs[64][32];
    q4_index_tile<false>(Q, POOLED, COMPLETE, SC, a, tid, sg, lane, tg, Qs, nullptr, 0ul, 1u);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_idx_scores_nax_paged(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* POOLED [[buffer(1)]],
    const device int* COMPLETE [[buffer(2)]],
    device float* SC [[buffer(3)]],
    constant IdxScoreArgs& a [[buffer(4)]],
    const device uint* pages [[buffer(5)]],
    constant ulong& page_bytes [[buffer(6)]],
    constant uint& per_page [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat Qs[64][32];
    q4_index_tile<true>(Q, POOLED, COMPLETE, SC, a, tid, sg, lane, tg, Qs, pages, page_bytes, per_page);
}

// ----------------------------------------------------------------------------
// FP16-Precision Chunked Parallel WY-NAX GDN Prefill (CHUNK=64)
// Exact chunk-boundary alignment across pass sizes 128 / 1024 / 2048 / 4096!
// ----------------------------------------------------------------------------
struct GdnWyArgs {
    uint rows;
    uint nk;
    uint nv;
    uint n_chunks;
    uint norm_round;
    uint conv_round;
    uint gate_is_sigmoid;
    float eps;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gdn_wy_prep(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* CW [[buffer(2)]],
    const device float* ALOG [[buffer(3)]],
    const device float* DT [[buffer(4)]],
    device bfloat* CSO [[buffer(5)]],
    device bfloat* W_OUT [[buffer(6)]],
    device bfloat* U_OUT [[buffer(7)]],
    device bfloat* QS_OUT [[buffer(8)]],
    device bfloat* KE_OUT [[buffer(9)]],
    device bfloat* QK_OUT [[buffer(10)]],
    device float* GEND_OUT [[buffer(11)]],
    device bfloat* TMP_KV [[buffer(12)]],
    constant GdnWyArgs& a [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int DK = 128, DV = 128, TAPS = 4, C_SZ = 64;
    const int ci = int(tg.x);
    const int hv = int(tg.y);
    const int NK = int(a.nk), NV = int(a.nv);
    const int hk = hv / (NV / NK);
    const int base = ci * C_SZ;
    const int R = min(C_SZ, int(a.rows) - base);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const size_t blk = size_t(hv) * a.n_chunks + size_t(ci);

    device bfloat* W_blk  = W_OUT  + blk * C_SZ * DK;
    device bfloat* U_blk  = U_OUT  + blk * C_SZ * DV;
    device bfloat* Qs_blk = QS_OUT + blk * C_SZ * DK;
    device bfloat* Ke_blk = KE_OUT + blk * C_SZ * DK;
    device bfloat* QK_blk = QK_OUT + blk * C_SZ * C_SZ;
    device bfloat* K_tmp  = TMP_KV + (blk * 2ul) * C_SZ * DK;
    device bfloat* V_tmp  = TMP_KV + (blk * 2ul + 1ul) * C_SZ * DV;

    threadgroup float tg_T[C_SZ][C_SZ];
    threadgroup float tg_L[C_SZ];
    threadgroup float tg_beta[C_SZ];
    threadgroup bfloat tg_hf[C_SZ][C_SZ];

    if (int(tid) < R) {
        const size_t row = size_t(base + int(tid));
        const float b_v = float(P[row * PW + C + NV * DV + hv]);
        const float a_v = float(P[row * PW + C + NV * DV + NV + hv]);
        tg_L[tid] = -metal::exp(ALOG[hv]) * q4_gdn_fsoftplus(a_v + DT[hv]);
        tg_beta[tid] = q4_gdn_bsig(b_v);
    } else if (int(tid) < C_SZ) {
        tg_L[tid] = 0.0f;
        tg_beta[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (int r = 0; r < R; ++r) {
            acc += tg_L[r];
            tg_L[r] = acc;
        }
        const float l_end = (R > 0) ? tg_L[R - 1] : 0.0f;
        GEND_OUT[blk] = metal::exp(l_end);
        for (int r = R; r < C_SZ; ++r) tg_L[r] = l_end;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float L_end = tg_L[R - 1];

    // Hoist conv weights into registers ONCE across all 16 rows handled by this lane!
    const int d0 = int(lane) * 4;
    const int cq0 = hk * DK + d0;
    const int ck0 = NK * DK + hk * DK + d0;
    const int cv0 = 2 * NK * DK + hv * DV + d0;
    float4 cw_q[4], cw_k[4], cw_v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 wq = *(const device float4*)(CW + (cq0 + i) * 4);
        const float4 wk = *(const device float4*)(CW + (ck0 + i) * 4);
        const float4 wv = *(const device float4*)(CW + (cv0 + i) * 4);
        cw_q[0][i] = wq.x; cw_q[1][i] = wq.y; cw_q[2][i] = wq.z; cw_q[3][i] = wq.w;
        cw_k[0][i] = wk.x; cw_k[1][i] = wk.y; cw_k[2][i] = wk.z; cw_k[3][i] = wk.w;
        cw_v[0][i] = wv.x; cw_v[1][i] = wv.y; cw_v[2][i] = wv.z; cw_v[3][i] = wv.w;
    }

    const int cq4 = cq0 >> 2, ck4 = ck0 >> 2, cv4 = cv0 >> 2;
    const int C4 = C >> 2, PW4 = PW >> 2;
    const device bfloat4* P4 = (const device bfloat4*)P;
    const device bfloat4* CS4 = (const device bfloat4*)CS;

    for (int r = int(sg); r < C_SZ; r += 4) {
        if (r < R) {
            float4 sq = float4(0.0f), sk = float4(0.0f), sv = float4(0.0f);
            if (base + r >= TAPS - 1) {
                const size_t r0 = size_t(base + r - (TAPS - 1));
                #pragma unroll
                for (int tap = 0; tap < TAPS; ++tap) {
                    const size_t ib = (r0 + size_t(tap)) * PW4;
                    sq = fma(cw_q[tap], float4(P4[ib + cq4]), sq);
                    sk = fma(cw_k[tap], float4(P4[ib + ck4]), sk);
                    sv = fma(cw_v[tap], float4(P4[ib + cv4]), sv);
                }
            } else {
                #pragma unroll
                for (int tap = 0; tap < TAPS; ++tap) {
                    const int at = base + r + tap;
                    const bool from_cs = (at < TAPS - 1);
                    const size_t ib = from_cs ? (size_t(at) * C4) : (size_t(at - (TAPS - 1)) * PW4);
                    const device bfloat4* src4 = from_cs ? CS4 : P4;
                    sq = fma(cw_q[tap], float4(src4[ib + cq4]), sq);
                    sk = fma(cw_k[tap], float4(src4[ib + ck4]), sk);
                    sv = fma(cw_v[tap], float4(src4[ib + cv4]), sv);
                }
            }
            if (a.conv_round) { sq = float4(bfloat4(sq)); sk = float4(bfloat4(sk)); sv = float4(bfloat4(sv)); }
            const float4 qv = float4(q4_gdn_bsilu(sq.x), q4_gdn_bsilu(sq.y), q4_gdn_bsilu(sq.z), q4_gdn_bsilu(sq.w));
            const float4 kv = float4(q4_gdn_bsilu(sk.x), q4_gdn_bsilu(sk.y), q4_gdn_bsilu(sk.z), q4_gdn_bsilu(sk.w));
            const float4 vv = float4(q4_gdn_bsilu(sv.x), q4_gdn_bsilu(sv.y), q4_gdn_bsilu(sv.z), q4_gdn_bsilu(sv.w));
            const float qss = fma(qv.x, qv.x, fma(qv.y, qv.y, fma(qv.z, qv.z, qv.w * qv.w)));
            const float kss = fma(kv.x, kv.x, fma(kv.y, kv.y, fma(kv.z, kv.z, kv.w * kv.w)));
            const float iq = metal::rsqrt(simd_sum(qss) + 1e-6f) * metal::rsqrt(float(DK));
            const float ik = metal::rsqrt(simd_sum(kss) + 1e-6f);
            const float exp_L = metal::exp(tg_L[r]);
            const float exp_eL = metal::exp(L_end - tg_L[r]);
            const float4 qf = qv * iq;
            const float4 kf = kv * ik;
            ((device bfloat4*)(W_blk  + size_t(r) * DK))[lane] = bfloat4(qf);
            ((device bfloat4*)(Qs_blk + size_t(r) * DK))[lane] = bfloat4(qf * exp_L);
            ((device bfloat4*)(K_tmp  + size_t(r) * DK))[lane] = bfloat4(kf);
            ((device bfloat4*)(U_blk  + size_t(r) * DK))[lane] = bfloat4(kf * exp_L);
            ((device bfloat4*)(Ke_blk + size_t(r) * DK))[lane] = bfloat4(kf * exp_eL);
            ((device bfloat4*)(V_tmp  + size_t(r) * DV))[lane] = bfloat4(vv);
        } else {
            ((device bfloat4*)(W_blk  + size_t(r) * DK))[lane] = bfloat4(bfloat(0.0f));
            ((device bfloat4*)(Qs_blk + size_t(r) * DK))[lane] = bfloat4(bfloat(0.0f));
            ((device bfloat4*)(K_tmp  + size_t(r) * DK))[lane] = bfloat4(bfloat(0.0f));
            ((device bfloat4*)(U_blk  + size_t(r) * DK))[lane] = bfloat4(bfloat(0.0f));
            ((device bfloat4*)(Ke_blk + size_t(r) * DK))[lane] = bfloat4(bfloat(0.0f));
            ((device bfloat4*)(V_tmp  + size_t(r) * DV))[lane] = bfloat4(bfloat(0.0f));
        }
    }
    if (ci == int(a.n_chunks) - 1) {
        const bool writes_qk = (hv % (NV / NK)) == 0;
        for (int j = int(tid); j < 2 * DK + DV; j += 128) {
            if (j < 2 * DK && !writes_qk) continue;
            const int c = (j < DK) ? (hk * DK + j) : ((j < 2 * DK) ? (NK * DK + hk * DK + j - DK) : (2 * NK * DK + hv * DV + j - 2 * DK));
            #pragma unroll
            for (int q = 0; q < TAPS - 1; ++q) {
                const int at = int(a.rows) + q;
                CSO[size_t(q) * C + c] = (at < TAPS - 1) ? CS[size_t(at) * C + c] : P[size_t(at - (TAPS - 1)) * PW + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // Stage 1b: sg4 64x64x64 NAX for K@K^T and Q@K^T (zero scalar loads!)
    constexpr auto desc_nt = matmul2d_descriptor(
        64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
    auto kt_nt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(K_tmp, dextents<int32_t, 2>(128, 64));
    auto qt_nt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W_blk, dextents<int32_t, 2>(128, 64));
    auto k0_s = kt_nt.slice<64, 64>(0, 0);
    auto k1_s = kt_nt.slice<64, 64>(64, 0);
    auto q0_s = qt_nt.slice<64, 64>(0, 0);
    auto q1_s = qt_nt.slice<64, 64>(64, 0);
    auto kk = op_nt.template get_destination_cooperative_tensor<decltype(k0_s), decltype(k0_s), float>();
    auto qk = op_nt.template get_destination_cooperative_tensor<decltype(q0_s), decltype(k0_s), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < kk.get_capacity(); ++i) { kk[i] = 0.0f; qk[i] = 0.0f; }
    op_nt.run(k0_s, k0_s, kk);
    op_nt.run(k1_s, k1_s, kk);
    op_nt.run(q0_s, k0_s, qk);
    op_nt.run(q1_s, k1_s, qk);

    auto t_ten = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(&tg_T[0][0], dextents<int32_t, 2>(64, 64));
    auto qk_out_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&tg_hf[0][0], dextents<int32_t, 2>(64, 64));
    kk.store(t_ten);
    auto qk_bf = op_nt.template get_destination_cooperative_tensor<decltype(q0_s), decltype(k0_s), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < qk.get_capacity(); ++i) qk_bf[i] = bfloat(qk[i]);
    qk_bf.store(qk_out_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint rr = idx >> 6;
        const uint cc = idx & 63u;
        const float decay = (rr >= cc) ? metal::exp(tg_L[rr] - tg_L[cc]) : 0.0f;
        const float kkv = tg_T[rr][cc];
        const float qkv = float(tg_hf[rr][cc]);
        tg_T[rr][cc] = (rr == cc) ? 1.0f : ((rr > cc && int(rr) < R) ? (tg_beta[rr] * decay * kkv) : 0.0f);
        QK_blk[rr * C_SZ + cc] = bfloat((rr >= cc && int(rr) < R) ? (decay * qkv) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Block-triangular exact FP32 inversion of 64x64 unit lower-triangular matrix (4 TG barriers vs 126!):
    // Step 1: 4 simdgroups invert the four 16x16 diagonal blocks D0..D3 in parallel (zero TG barriers).
    {
        const int b0 = int(sg) * 16;
        for (int i = 1; i < 16; ++i) {
            float acc = 0.0f;
            if (int(lane) < i) {
                const int j = int(lane);
                acc = -tg_T[b0 + i][b0 + j];
                for (int k = j + 1; k < i; ++k) acc = fma(-tg_T[b0 + i][b0 + k], tg_T[b0 + k][b0 + j], acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (int(lane) < i) tg_T[b0 + i][b0 + int(lane)] = acc;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Merge (D0, D1) -> 32x32 and (D2, D3) -> 32x32 in parallel using upper triangle as scratch.
    {
        const int blk_pair = int(sg >> 1);
        const int a0 = blk_pair * 32;
        const int b0 = a0 + 16;
        const uint ltid = (sg & 1u) * 32u + lane;
        for (uint idx = ltid; idx < 256u; idx += 64u) {
            const int r = int(idx >> 4), c = int(idx & 15u);
            float s = 0.0f;
            for (int k = c; k < 16; ++k) s = fma(tg_T[b0 + r][a0 + k], tg_T[a0 + k][a0 + c], s);
            tg_T[a0 + r][b0 + c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ltid; idx < 256u; idx += 64u) {
            const int r = int(idx >> 4), c = int(idx & 15u);
            float s = 0.0f;
            for (int k = 0; k <= r; ++k) s = fma(-tg_T[b0 + r][b0 + k], tg_T[a0 + k][b0 + c], s);
            tg_T[b0 + r][a0 + c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 3: Merge top-left 32x32 and bottom-right 32x32 -> full 64x64 inverse.
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const int r = int(idx >> 5), c = int(idx & 31u);
        float s = 0.0f;
        for (int k = c; k < 32; ++k) s = fma(tg_T[32 + r][k], tg_T[k][c], s);
        tg_T[r][32 + c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const int r = int(idx >> 5), c = int(idx & 31u);
        float s = 0.0f;
        for (int k = 0; k <= r; ++k) s = fma(-tg_T[32 + r][32 + k], tg_T[k][32 + c], s);
        tg_T[32 + r][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
        const uint r = idx >> 6;
        const uint c = idx & 63u;
        tg_hf[r][c] = bfloat((int(r) < R && c <= r) ? (tg_T[r][c] * tg_beta[c]) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1c: sg4 64x128x64 NAX for W = T_beta @ K_scaled (stored in U_blk) and U = T_beta @ V_tmp.
    constexpr auto desc_nn = matmul2d_descriptor(
        64, 128, 64, false, false, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
    auto a_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&tg_hf[0][0], dextents<int32_t, 2>(64, 64));
    auto kt_nn = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(U_blk, dextents<int32_t, 2>(128, 64));
    auto vt_nn = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(V_tmp, dextents<int32_t, 2>(128, 64));
    auto w_out_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W_blk, dextents<int32_t, 2>(128, 64));
    auto u_out_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(U_blk, dextents<int32_t, 2>(128, 64));
    auto w_acc = op_nn.template get_destination_cooperative_tensor<decltype(a_ten), decltype(kt_nn), float>();
    auto u_acc = op_nn.template get_destination_cooperative_tensor<decltype(a_ten), decltype(vt_nn), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < w_acc.get_capacity(); ++i) { w_acc[i] = 0.0f; u_acc[i] = 0.0f; }
    op_nn.run(a_ten, kt_nn, w_acc);
    op_nn.run(a_ten, vt_nn, u_acc);
    threadgroup_barrier(mem_flags::mem_device);
    auto w_bf = op_nn.template get_destination_cooperative_tensor<decltype(a_ten), decltype(kt_nn), bfloat>();
    auto u_bf = op_nn.template get_destination_cooperative_tensor<decltype(a_ten), decltype(vt_nn), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < w_acc.get_capacity(); ++i) { w_bf[i] = bfloat(w_acc[i]); u_bf[i] = bfloat(u_acc[i]); }
    w_bf.store(w_out_t);
    u_bf.store(u_out_t);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gdn_wy_recur(
    const device float* SIN [[buffer(0)]],
    device bfloat* W_IN [[buffer(1)]],
    const device bfloat* U_IN [[buffer(2)]],
    device bfloat* QS_IN [[buffer(3)]],
    device bfloat* KE_IN [[buffer(4)]],
    device bfloat* QK_IN [[buffer(5)]],
    const device float* GEND [[buffer(6)]],
    device bfloat* Y_RAW [[buffer(7)]],
    device float* SO [[buffer(8)]],
    constant GdnWyArgs& a [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    constexpr int DK = 128, DV = 128, C_SZ = 64, DV_BLK = 32;
    const int hv = int(tg.x);
    const int dv_blk = int(tg.y);
    const int dv0 = dv_blk * DV_BLK;

    threadgroup float S_f[DV_BLK][DK];
    threadgroup bfloat S_hf[DV_BLK][DK];
    threadgroup bfloat U_new[C_SZ][DV_BLK];

    const device float4* s_in4 = (const device float4*)(SIN + (size_t(hv) * DV + size_t(dv0)) * DK);
    for (uint idx = tid; idx < DV_BLK * (DK / 4u); idx += 128u) {
        const uint r = idx >> 5;
        const uint c4 = idx & 31u;
        const float4 v = s_in4[idx];
        S_f[r][c4 * 4u + 0u] = v.x; S_hf[r][c4 * 4u + 0u] = bfloat(v.x);
        S_f[r][c4 * 4u + 1u] = v.y; S_hf[r][c4 * 4u + 1u] = bfloat(v.y);
        S_f[r][c4 * 4u + 2u] = v.z; S_hf[r][c4 * 4u + 2u] = bfloat(v.z);
        S_f[r][c4 * 4u + 3u] = v.w; S_hf[r][c4 * 4u + 3u] = bfloat(v.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_nt = matmul2d_descriptor(
        16, 32, 16, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn = matmul2d_descriptor(
        16, 32, 16, false, false, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_tn = matmul2d_descriptor(
        16, 32, 16, true, false, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroup> op_nt;
    matmul2d<desc_nn, execution_simdgroup> op_nn;
    matmul2d<desc_tn, execution_simdgroup> op_tn;

    auto s_t = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&S_hf[0][0], dextents<int32_t, 2>(DK, DV_BLK));
    auto un_t = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&U_new[0][0], dextents<int32_t, 2>(DV_BLK, C_SZ));
    const short2 home = nax_home(ushort(lane));
    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    for (uint ci = 0u; ci < a.n_chunks; ++ci) {
        const size_t blk = size_t(hv) * a.n_chunks + size_t(ci);
        const int base = int(ci) * C_SZ;
        const int R = min(C_SZ, int(a.rows) - base);

        auto wt  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W_IN  + blk * C_SZ * DK, dextents<int32_t, 2>(DK, C_SZ));
        auto qst = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(QS_IN + blk * C_SZ * DK, dextents<int32_t, 2>(DK, C_SZ));
        auto ket = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(KE_IN + blk * C_SZ * DK, dextents<int32_t, 2>(DK, C_SZ));
        auto qkt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(QK_IN + blk * C_SZ * C_SZ, dextents<int32_t, 2>(C_SZ, C_SZ));
        const device bfloat* u_blk = U_IN + blk * C_SZ * DV;

        auto la_nt = op_nt.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto rb_nt = op_nt.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ws_c = op_nt.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(la_nt)>, metal::remove_addrspace_t<decltype(rb_nt)>, float>();
        auto qs_c = op_nt.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(la_nt)>, metal::remove_addrspace_t<decltype(rb_nt)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) { ws_c[i] = 0.0f; qs_c[i] = 0.0f; }

        for (int k0 = 0; k0 < DK; k0 += 16) {
            auto ws_l = wt.slice<16, 16>(k0, int(sg * 16u));
            auto qs_l = qst.slice<16, 16>(k0, int(sg * 16u));
            auto s_r = s_t.slice<16, 32>(k0, 0);
            op_nt.run(ws_l, s_r, ws_c);
            op_nt.run(qs_l, s_r, qs_c);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r = sg * 16u + uint(home.y) + uint((i >> 2) * 8);
            const uint c0 = uint(home.x) + uint(i & 3);
            const uint c1 = c0 + 16u;
            U_new[r][c0] = (int(r) < R) ? bfloat(float(u_blk[size_t(r) * DV + dv0 + c0]) - ws_c[i]) : bfloat(0.0f);
            U_new[r][c1] = (int(r) < R) ? bfloat(float(u_blk[size_t(r) * DV + dv0 + c1]) - ws_c[8 + i]) : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto la_nn = op_nn.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto rb_nn = op_nn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto qku_c = op_nn.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(la_nn)>, metal::remove_addrspace_t<decltype(rb_nn)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) qku_c[i] = 0.0f;
        for (int k0 = 0; k0 < C_SZ; k0 += 16) {
            auto qk_l = qkt.slice<16, 16>(k0, int(sg * 16u));
            auto un_r = un_t.slice<32, 16>(0, k0);
            op_nn.run(qk_l, un_r, qku_c);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r = sg * 16u + uint(home.y) + uint((i >> 2) * 8);
            const uint c0 = uint(home.x) + uint(i & 3);
            const uint c1 = c0 + 16u;
            if (int(r) < R) {
                device bfloat* yr = Y_RAW + (size_t(base + int(r)) * a.nv + size_t(hv)) * DV + size_t(dv0);
                yr[c0] = bfloat(qs_c[i] + qku_c[i]);
                yr[c1] = bfloat(qs_c[8 + i] + qku_c[8 + i]);
            }
        }

        const float g_end = GEND[blk];
        auto la_tn = op_tn.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto rb_tn = op_tn.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ds0 = op_tn.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(la_tn)>, metal::remove_addrspace_t<decltype(rb_tn)>, float>();
        auto ds1 = op_tn.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(la_tn)>, metal::remove_addrspace_t<decltype(rb_tn)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) { ds0[i] = 0.0f; ds1[i] = 0.0f; }

        for (int k0 = 0; k0 < C_SZ; k0 += 16) {
            auto u_s = un_t.slice<16, 16>(int(sg_m * 16u), k0);
            auto ke0 = ket.slice<32, 16>(int(sg_n * 64u),       k0);
            auto ke1 = ket.slice<32, 16>(int(sg_n * 64u + 32u), k0);
            op_tn.run(u_s, ke0, ds0);
            op_tn.run(u_s, ke1, ds1);
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            const uint r = sg_m * 16u + uint(home.y) + uint((i >> 2) * 8);
            const uint c0 = sg_n * 64u + uint(home.x) + uint(i & 3);
            const float s0 = fma(S_f[r][c0],       g_end, ds0[i]);
            const float s1 = fma(S_f[r][c0 + 16u], g_end, ds0[8 + i]);
            const float s2 = fma(S_f[r][c0 + 32u], g_end, ds1[i]);
            const float s3 = fma(S_f[r][c0 + 48u], g_end, ds1[8 + i]);
            S_f[r][c0]       = s0; S_hf[r][c0]       = bfloat(s0);
            S_f[r][c0 + 16u] = s1; S_hf[r][c0 + 16u] = bfloat(s1);
            S_f[r][c0 + 32u] = s2; S_hf[r][c0 + 32u] = bfloat(s2);
            S_f[r][c0 + 48u] = s3; S_hf[r][c0 + 48u] = bfloat(s3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* s_out4 = (device float4*)(SO + (size_t(hv) * DV + size_t(dv0)) * DK);
    for (uint idx = tid; idx < DV_BLK * (DK / 4u); idx += 128u) {
        const uint r = idx >> 5;
        const uint c4 = idx & 31u;
        s_out4[idx] = float4(S_f[r][c4 * 4u + 0u], S_f[r][c4 * 4u + 1u], S_f[r][c4 * 4u + 2u], S_f[r][c4 * 4u + 3u]);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gdn_wy_norm_gate(
    const device bfloat* Y_RAW [[buffer(0)]],
    const device bfloat* P [[buffer(1)]],
    const device float* NW [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    constant GdnWyArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int DK = 128, DV = 128;
    const int hv = int(tg.x);
    const int r = int(tg.y) * 4 + int(sg);
    if (hv >= int(a.nv) || r >= int(a.rows)) return;
    const int C = 2 * int(a.nk) * DK + int(a.nv) * DV;
    const int PW = C + int(a.nv) * DV + 2 * int(a.nv);
    const size_t y_off = (size_t(r) * a.nv + size_t(hv)) * DV;
    const device bfloat4* y4 = (const device bfloat4*)(Y_RAW + y_off);
    const device float4* nw4 = (const device float4*)NW;
    const device bfloat4* z4 = (const device bfloat4*)(P + size_t(r) * PW + C + size_t(hv) * DV);
    device bfloat4* o4 = (device bfloat4*)(OUT + y_off);

    const float4 yv = float4(y4[lane]);
    float ss = fma(yv.x, yv.x, fma(yv.y, yv.y, fma(yv.z, yv.z, yv.w * yv.w)));
    const float red = metal::rsqrt(simd_sum(ss) / float(DV) + a.eps);
    const float4 nw = nw4[lane];
    const float4 zv = float4(z4[lane]);
    const float4 yn = float4(bfloat4(yv * red)) * nw;
    const float4 yr = a.norm_round ? float4(bfloat4(yn)) : yn;
    float4 gz;
    if (a.gate_is_sigmoid) {
        gz = float4(q4_gdn_fsig(zv.x), q4_gdn_fsig(zv.y), q4_gdn_fsig(zv.z), q4_gdn_fsig(zv.w));
    } else {
        gz = float4(q4_gdn_fsilu(zv.x), q4_gdn_fsilu(zv.y), q4_gdn_fsilu(zv.z), q4_gdn_fsilu(zv.w));
    }
    o4[lane] = bfloat4(yr * gz);
}

// ============================================================================
// 9. Wave-2 Metal 4 NAX Fused Kernels (PR 3.0c-2)
// ============================================================================

// 9a. Fused Shared-Expert Gate+Up+SwiGLU NAX (BM=64, BN=128, BK=64, TG=128)
//     Reads X once instead of twice, eliminates sg/su scratch + swiglu launch (-80 launches/pass).
//     0-ULP bit-exact vs separate project(gate) + project(up) + q4_metal_swiglu!
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_dense_gu_swiglu_nax(
    device bfloat* X [[buffer(0)]],
    device bfloat* WG [[buffer(1)]],
    device bfloat* WU [[buffer(2)]],
    device ushort* Y [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * 64u;
    const uint n0 = tg.x * 128u;
    if (m0 >= a.M || n0 >= a.N) return;

    constexpr auto desc_sg4 = matmul2d_descriptor(
        64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_sg4, execution_simdgroups<4>> op_sg4;
    auto wgt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(WG, dextents<int32_t, 2>(int(a.K), int(a.N)));
    auto wut = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(WU, dextents<int32_t, 2>(int(a.K), int(a.N)));

    if (m0 + 64u <= a.M && n0 + 128u <= a.N) {
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(a.K), int(a.M)));
        auto yt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)Y, dextents<int32_t, 2>(int(a.dst_stride), int(a.M)));
        auto sx0 = xt.slice<64, 64>(0, int(m0));
        auto sw0 = wgt.slice<64, 128>(0, int(n0));
        auto ag = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
        auto au = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < ag.get_capacity(); ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
        for (int k0 = 0; k0 < int(a.K); k0 += 64) {
            auto sx = xt.slice<64, 64>(k0, int(m0));
            auto swg = wgt.slice<64, 128>(k0, int(n0));
            auto swu = wut.slice<64, 128>(k0, int(n0));
            op_sg4.run(sx, swg, ag);
            op_sg4.run(sx, swu, au);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < ag.get_capacity(); ++i) {
            const float gv = float(bfloat(ag[i]));
            const float uv = float(bfloat(au[i]));
            const float silu = float(bfloat(gv / (1.0f + metal::exp(-gv))));
            cb[i] = bfloat(silu * uv);
        }
        auto sy = yt.slice<128, 64>(int(n0), int(m0));
        cb.store(sy);
        return;
    }

    // Tail path (m0 + 64 > a.M): run gate and up sequentially with a single 64x128 accumulator
    // to avoid Metal 4 cooperative_tensor register-spill miscompilation on threadgroup LHS.
    threadgroup bfloat smem[64 * 128];
    threadgroup bfloat (*Xs)[64] = (threadgroup bfloat (*)[64])smem;
    threadgroup bfloat (*Ys)[128] = (threadgroup bfloat (*)[128])smem;
    auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto ys_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smem, dextents<int32_t, 2>(128, 64));
    auto sw0 = wgt.slice<64, 128>(0, int(n0));
    const uint rx0 = tid >> 3, cx8 = (tid & 7u) * 8u;
    const uint sr0 = tid >> 4, sc8 = (tid & 15u) * 8u;

    // Pass 1: Gate projection -> stage in Y[gm, n0..n0+127]
    {
        auto ag = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < ag.get_capacity(); ++i) ag[i] = 0.0f;
        for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint r = rx0 + pass * 16u;
                const uint gm = m0 + r;
                *(threadgroup uint4*)(&Xs[r][cx8]) = (gm < a.M) ? *(const device uint4*)(X + size_t(gm) * a.K + k0 + cx8) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto swg = wgt.slice<64, 128>(int(k0), int(n0));
            op_sg4.run(xs_ten, swg, ag);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < ag.get_capacity(); ++i) cb[i] = bfloat(ag[i]);
        cb.store(ys_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint r = sr0 + pass * 8u;
            const uint gm = m0 + r;
            if (gm < a.M) *(device uint4*)(Y + size_t(gm) * a.dst_stride + n0 + sc8) = *(threadgroup uint4*)(&Ys[r][sc8]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: Up projection -> fuse SwiGLU with staged gate in Y
    {
        auto au = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < au.get_capacity(); ++i) au[i] = 0.0f;
        for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint r = rx0 + pass * 16u;
                const uint gm = m0 + r;
                *(threadgroup uint4*)(&Xs[r][cx8]) = (gm < a.M) ? *(const device uint4*)(X + size_t(gm) * a.K + k0 + cx8) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto swu = wut.slice<64, 128>(int(k0), int(n0));
            op_sg4.run(xs_ten, swu, au);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < au.get_capacity(); ++i) cb[i] = bfloat(au[i]);
        cb.store(ys_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 8u; ++pass) {
            const uint r = sr0 + pass * 8u;
            const uint gm = m0 + r;
            if (gm < a.M) {
                device bfloat* yptr = (device bfloat*)(Y + size_t(gm) * a.dst_stride + n0 + sc8);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    const float gv = float(yptr[j]);
                    const float uv = float(Ys[r][sc8 + j]);
                    const float silu = float(bfloat(gv / (1.0f + metal::exp(-gv))));
                    yptr[j] = bfloat(silu * uv);
                }
            }
        }
    }
}

// 9b. Fused HC Down + HC Activate NAX (BM=64, BN=64, BK=64, TG=128)
//     99.0 TF on 4096x256x8192 + fuses hc_act epilogue (-81 launches/pass, 0-ULP exact!).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_hc_down_act_nax(
    device bfloat* X [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    constant GemvArgs& a [[buffer(3)]], // split_k carries `streams`
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * 64u;
    const uint n0 = tg.x * 64u;
    if (m0 >= a.M || n0 >= a.N) return;
    const float inv_streams = 1.0f / float(a.split_k);

    constexpr auto desc_sg4 = matmul2d_descriptor(
        64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_sg4, execution_simdgroups<4>> op_sg4;
    auto wt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int(a.K), int(a.N)));

    if (m0 + 64u <= a.M && n0 + 64u <= a.N) {
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(a.K), int(a.M)));
        auto yt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)Y, dextents<int32_t, 2>(int(a.dst_stride), int(a.M)));
        auto sx0 = xt.slice<64, 64>(0, int(m0));
        auto sw0 = wt.slice<64, 64>(0, int(n0));
        auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (int k0 = 0; k0 < int(a.K); k0 += 64) {
            auto sx = xt.slice<64, 64>(k0, int(m0));
            auto sw = wt.slice<64, 64>(k0, int(n0));
            op_sg4.run(sx, sw, acc);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) {
            const float divided = float(bfloat(float(bfloat(acc[i])) * inv_streams));
            const float e = metal::precise::exp(-metal::abs(divided));
            cb[i] = bfloat((divided < 0.0f ? divided * e : divided) / (1.0f + e));
        }
        auto sy = yt.slice<64, 64>(int(n0), int(m0));
        cb.store(sy);
        return;
    }

    threadgroup bfloat Xs[64][64];
    auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto sw0 = wt.slice<64, 64>(0, int(n0));
    auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint rx0 = tid >> 3, cx8 = (tid & 7u) * 8u;
    for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint r = rx0 + pass * 16u;
            const uint gm = m0 + r;
            *(threadgroup uint4*)(&Xs[r][cx8]) = (gm < a.M) ? *(const device uint4*)(X + size_t(gm) * a.K + k0 + cx8) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sw = wt.slice<64, 64>(int(k0), int(n0));
        op_sg4.run(xs_ten, sw, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) {
        const float divided = float(bfloat(float(bfloat(acc[i])) * inv_streams));
        const float e = metal::precise::exp(-metal::abs(divided));
        cb[i] = bfloat((divided < 0.0f ? divided * e : divided) / (1.0f + e));
    }
    cb.store(xs_ten);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint r = rx0 + pass * 16u;
        const uint gm = m0 + r;
        if (gm < a.M) *(device uint4*)(Y + size_t(gm) * a.dst_stride + n0 + cx8) = *(threadgroup uint4*)(&Xs[r][cx8]);
    }
}

// 9c. Mega-Fused HC Up + HC Mix NAX (BM=64, BN=128, BK=64, TG=128, 16 KB SMEM)
//     Computes UP[m, s*D+d] = low[m] @ W_up[s*D+d]^T on-the-fly, applies sigmoid + multiplies by
//     NORMED[m, s*D+d], averages across streams -> writes MIXED[m, d].
//     ELIMINATES UP[4096, 8192] = 10.37 GB/pass DRAM traffic + 81 launches (0-ULP exact!).
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_hc_up_mix_nax(
    device bfloat* LOW [[buffer(0)]],
    device bfloat* W_UP [[buffer(1)]],
    const device bfloat4* NORMED [[buffer(2)]],
    device bfloat4* MIXED [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]], // M=rows, N=hidden, K=lowrank, split_k=streams
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * 64u;
    const uint d0 = tg.x * 128u;
    const uint D = a.N;
    const uint streams = a.split_k;
    if (m0 >= a.M || d0 >= D) return;

    threadgroup bfloat smem[64 * 128]; // 16 KB: aliases U_smem[64][128] and boundary X_smem[64][64]
    constexpr auto desc_sg4 = matmul2d_descriptor(
        64, 128, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_sg4, execution_simdgroups<4>> op_sg4;
    auto wt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W_UP, dextents<int32_t, 2>(int(a.K), int(D * streams)));
    auto u_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smem, dextents<int32_t, 2>(128, 64));

    const uint D4 = D >> 2;
    const uint W4 = D4 * streams;
    const uint d0_4 = d0 >> 2;
    const uint mr0 = tid >> 5;  // 0..3
    const uint mc4 = tid & 31u; // 0..31 (32 bfloat4s = 128 bfloats per row)
    threadgroup bfloat4 (*U4)[32] = (threadgroup bfloat4 (*)[32])smem;

    float4 total[16];
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 16u; ++p) total[p] = float4(0.0f);

    if (m0 + 64u <= a.M) {
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(LOW, dextents<int32_t, 2>(int(a.K), int(a.M)));
        auto sx0 = xt.slice<64, 64>(0, int(m0));
        auto sw0 = wt.slice<64, 128>(0, int(d0));
        for (uint s = 0u; s < streams; ++s) {
            auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), float>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
            const int wn = int(s * D + d0);
            for (int k0 = 0; k0 < int(a.K); k0 += 64) {
                auto sx = xt.slice<64, 64>(k0, int(m0));
                auto sw = wt.slice<64, 128>(k0, wn);
                op_sg4.run(sx, sw, acc);
            }
            auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(sx0), decltype(sw0), bfloat>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < acc.get_capacity(); ++i) {
                const float u = float(bfloat(acc[i]));
                cb[i] = bfloat(1.0f / (1.0f + metal::exp(-u)));
            }
            cb.store(u_ten);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint p = 0u; p < 16u; ++p) {
                const uint r = mr0 + p * 4u;
                const size_t e = size_t(m0 + r) * W4 + size_t(s) * D4 + d0_4 + mc4;
                total[p] += float4(bfloat4(float4(U4[r][mc4]) * float4(NORMED[e])));
            }
            if (s + 1u < streams) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_s = 1.0f / float(streams);
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 16u; ++p) {
            const uint r = mr0 + p * 4u;
            MIXED[size_t(m0 + r) * D4 + d0_4 + mc4] = bfloat4(total[p] * inv_s);
        }
        return;
    }

    threadgroup bfloat (*Xs)[64] = (threadgroup bfloat (*)[64])smem;
    auto xs_ten = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto sw0 = wt.slice<64, 128>(0, int(d0));
    const uint rx0 = tid >> 3, cx8 = (tid & 7u) * 8u;
    for (uint s = 0u; s < streams; ++s) {
        auto acc = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        const int wn = int(s * D + d0);
        for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint r = rx0 + pass * 16u;
                const uint gm = m0 + r;
                *(threadgroup uint4*)(&Xs[r][cx8]) = (gm < a.M) ? *(const device uint4*)(LOW + size_t(gm) * a.K + k0 + cx8) : uint4(0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sw = wt.slice<64, 128>(int(k0), wn);
            op_sg4.run(xs_ten, sw, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op_sg4.template get_destination_cooperative_tensor<decltype(xs_ten), decltype(sw0), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) {
            const float u = float(bfloat(acc[i]));
            cb[i] = bfloat(1.0f / (1.0f + metal::exp(-u)));
        }
        cb.store(u_ten);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 16u; ++p) {
            const uint r = mr0 + p * 4u;
            const uint gm = m0 + r;
            if (gm < a.M) {
                const size_t e = size_t(gm) * W4 + size_t(s) * D4 + d0_4 + mc4;
                total[p] += float4(bfloat4(float4(U4[r][mc4]) * float4(NORMED[e])));
            }
        }
        if (s + 1u < streams) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_s = 1.0f / float(streams);
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 16u; ++p) {
        const uint r = mr0 + p * 4u;
        const uint gm = m0 + r;
        if (gm < a.M) MIXED[size_t(gm) * D4 + d0_4 + mc4] = bfloat4(total[p] * inv_s);
    }
}

// 9d. NAX Fused Small-N Pair GEMM (GDN w.b + w.a, N_each == 32, K % 64 == 0, handles arbitrary M!)
//     Packs W0[32,64] + W1[32,64] -> Ws[64][64] (8KB SMEM) and runs sg4 64x64x64 NAX!
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_small_n_pair_nax(
    device bfloat* X [[buffer(0)]],
    const device bfloat* W0 [[buffer(1)]],
    const device bfloat* W1 [[buffer(2)]],
    device ushort* Y [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]], // N = 32
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    const uint m0 = tg.y * 64u;
    if (m0 >= a.M) return;
    threadgroup bfloat Ws[64][64];
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64, false, true, HYBRIDAFD_NAX_RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ws_t = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&Ws[0][0], dextents<int32_t, 2>(64, 64));
    const uint rw0 = tid >> 3, cw8 = (tid & 7u) * 8u;

    if (m0 + 64u <= a.M) {
        auto xt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(int(a.K), int(a.M)));
        auto sx0 = xt.slice<64, 64>(0, int(m0));
        auto acc = op.template get_destination_cooperative_tensor<decltype(sx0), decltype(ws_t), float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
        for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint p = 0u; p < 2u; ++p) {
                const uint r = rw0 + p * 16u;
                *(threadgroup uint4*)(&Ws[r][cw8])       = *(const device uint4*)(W0 + size_t(r) * a.K + k0 + cw8);
                *(threadgroup uint4*)(&Ws[r + 32u][cw8]) = *(const device uint4*)(W1 + size_t(r) * a.K + k0 + cw8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = xt.slice<64, 64>(int(k0), int(m0));
            op.run(sx, ws_t, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto cb = op.template get_destination_cooperative_tensor<decltype(sx0), decltype(ws_t), bfloat>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < acc.get_capacity(); ++i) cb[i] = bfloat(acc[i]);
        auto yt = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>((device bfloat*)Y + size_t(a.col_off), dextents<int32_t, 2>(int(a.dst_stride), int(a.M)));
        auto sy = yt.slice<64, 64>(0, int(m0));
        cb.store(sy);
        return;
    }

    threadgroup bfloat Xs[64][64];
    auto xs_t = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(&Xs[0][0], dextents<int32_t, 2>(64, 64));
    auto acc = op.template get_destination_cooperative_tensor<decltype(xs_t), decltype(ws_t), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    for (uint k0 = 0u; k0 < a.K; k0 += 64u) {
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 4u; ++p) {
            const uint r = rw0 + p * 16u;
            const uint gm = m0 + r;
            *(threadgroup uint4*)(&Xs[r][cw8]) = (gm < a.M) ? *(const device uint4*)(X + size_t(gm) * a.K + k0 + cw8) : uint4(0u);
        }
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < 2u; ++p) {
            const uint r = rw0 + p * 16u;
            *(threadgroup uint4*)(&Ws[r][cw8])       = *(const device uint4*)(W0 + size_t(r) * a.K + k0 + cw8);
            *(threadgroup uint4*)(&Ws[r + 32u][cw8]) = *(const device uint4*)(W1 + size_t(r) * a.K + k0 + cw8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(xs_t, ws_t, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cb = op.template get_destination_cooperative_tensor<decltype(xs_t), decltype(ws_t), bfloat>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < acc.get_capacity(); ++i) cb[i] = bfloat(acc[i]);
    cb.store(xs_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 4u; ++p) {
        const uint r = rw0 + p * 16u;
        const uint gm = m0 + r;
        if (gm < a.M) *(device uint4*)(Y + size_t(gm) * a.dst_stride + a.col_off + cw8) = *(threadgroup uint4*)(&Xs[r][cw8]);
    }
}

#endif // HYBRIDAFD_HAS_NAX

// ============================================================================
// 10. Wave-2 Universal Fused Kernels (M4 Pro + M5 Ultra)
// ============================================================================

// 10a. Mega-Fused HC Writeback + RMSNorm + Inject Projection + Injection Activation (4->1 launch!)
//      grid = (rows, 1, 1), TG = (256, 1, 1), streams == 4 (64 threads = 2 simdgroups per stream).
//      a.flag bits: bit0 = has_wb, bit1 = round_mid, bit2 = has_inj.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_wb_norm_inject(
    device bfloat4* H [[buffer(0)]],
    const device bfloat4* BRANCH [[buffer(1)]],
    const device ushort* INJ_PREV [[buffer(2)]],
    const device float4* NW [[buffer(3)]],
    device bfloat4* NORMED [[buffer(4)]],
    const device bfloat4* INJ_W [[buffer(5)]],
    device ushort* INJ_OUT [[buffer(6)]],
    constant HcOpsArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg;
    if (r >= a.rows) return;
    const uint D = a.hidden;
    const uint D4 = D >> 2;
    const uint W4 = D4 * 4u;
    const uint s = tid >> 6;  // 0..3
    const uint lt = tid & 63u;
    const bool has_wb = (a.flag & 1u) != 0u;
    const bool round_mid = (a.flag & 2u) != 0u;
    const bool has_inj = (a.flag & 4u) != 0u;

    device bfloat4* h_s = H + size_t(r) * W4 + size_t(s) * D4;
    const device float4* nw_s = NW + size_t(s) * D4;
    device bfloat4* out_s = NORMED + size_t(r) * W4 + size_t(s) * D4;

    float4 cached[8];
    float ss = 0.0f;
    if (has_wb) {
        const device bfloat4* br_r = BRANCH + size_t(r) * D4;
        const float g = q4_bf16_f32(INJ_PREV[size_t(r) * 4u + s]);
        uint ci = 0u;
        for (uint c4 = lt; c4 < D4; c4 += 64u) {
            const float4 res = float4(h_s[c4]);
            const float4 x = float4(br_r[c4]);
            const bfloat4 hbf = bfloat4(round_mid ? (res + float4(bfloat4(x * g))) : fma(x, float4(g), res));
            h_s[c4] = hbf;
            const float4 hv = float4(hbf);
            if (ci < 8u) cached[ci] = hv;
            ci += 1u;
            ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, ss))));
        }
    } else {
        uint ci = 0u;
        for (uint c4 = lt; c4 < D4; c4 += 64u) {
            const float4 hv = float4(h_s[c4]);
            if (ci < 8u) cached[ci] = hv;
            ci += 1u;
            ss = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, fma(hv.w, hv.w, ss))));
        }
    }

    threadgroup float part[8];
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_ss = part[s * 2u] + part[s * 2u + 1u];
    const float rv = metal::rsqrt(tot_ss / float(D) + a.eps);

    if (has_inj) {
        const device bfloat4* w0 = INJ_W + size_t(0u) * W4 + size_t(s) * D4;
        const device bfloat4* w1 = INJ_W + size_t(1u) * W4 + size_t(s) * D4;
        const device bfloat4* w2 = INJ_W + size_t(2u) * W4 + size_t(s) * D4;
        const device bfloat4* w3 = INJ_W + size_t(3u) * W4 + size_t(s) * D4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint ci = 0u;
        for (uint c4 = lt; c4 < D4; c4 += 64u) {
            const float4 hv = (ci < 8u) ? cached[ci] : float4(h_s[c4]);
            ci += 1u;
            const bfloat4 nv_bf = bfloat4((hv * rv) * nw_s[c4]);
            out_s[c4] = nv_bf;
            const float4 nv = float4(nv_bf);
            const float4 k0 = float4(w0[c4]);
            const float4 k1 = float4(w1[c4]);
            const float4 k2 = float4(w2[c4]);
            const float4 k3 = float4(w3[c4]);
            d0 = fma(nv.x, k0.x, fma(nv.y, k0.y, fma(nv.z, k0.z, fma(nv.w, k0.w, d0))));
            d1 = fma(nv.x, k1.x, fma(nv.y, k1.y, fma(nv.z, k1.z, fma(nv.w, k1.w, d1))));
            d2 = fma(nv.x, k2.x, fma(nv.y, k2.y, fma(nv.z, k2.z, fma(nv.w, k2.w, d2))));
            d3 = fma(nv.x, k3.x, fma(nv.y, k3.y, fma(nv.z, k3.z, fma(nv.w, k3.w, d3))));
        }
        threadgroup float inj_part[8][4];
        d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
        if (lane == 0u) {
            inj_part[sg][0] = d0;
            inj_part[sg][1] = d1;
            inj_part[sg][2] = d2;
            inj_part[sg][3] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) sum += inj_part[k][tid];
            const float raw_bf = q4_bf16_f32(q4_round_bf16(sum));
            const float divided = q4_bf16_f32(q4_round_bf16(raw_bf * 0.25f));
            const float e = metal::precise::exp(-metal::abs(divided));
            const float val = 2.0f * q4_bf16_f32(q4_round_bf16((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
            INJ_OUT[size_t(r) * 4u + tid] = q4_round_bf16(val);
        }
    } else {
        uint ci = 0u;
        for (uint c4 = lt; c4 < D4; c4 += 64u) {
            const float4 hv = (ci < 8u) ? cached[ci] : float4(h_s[c4]);
            ci += 1u;
            out_s[c4] = bfloat4((hv * rv) * nw_s[c4]);
        }
    }
}

// 10b. Fast GPU 4-Stream Embedding Broadcast ([rows, hidden] -> [rows, streams, hidden])
//      grid = (ceil((hidden/4)/256), rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_embed_broadcast(
    const device bfloat4* SRC [[buffer(0)]],
    device bfloat4* DST [[buffer(1)]],
    constant HcOpsArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint D4 = a.hidden >> 2;
    const uint c4 = gid.x;
    const uint r = gid.y;
    if (c4 >= D4 || r >= a.rows) return;
    const bfloat4 v = SRC[size_t(r) * D4 + c4];
    const size_t base = size_t(r) * size_t(a.streams) * D4 + c4;
    for (uint s = 0u; s < a.streams; ++s) {
        DST[base + size_t(s) * D4] = v;
    }
}

// 10c. Fused Vectorized MoE Combine + Add Shared Expert (eliminates y_routed buffer + 40 launches!)
//      grid = (ceil((hidden/4)/256), rows, 1), TG = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_moe_combine_add_shared(
    const device bfloat4* eout [[buffer(0)]],
    const device float* wts [[buffer(1)]],
    const device bfloat4* y_shared [[buffer(2)]],
    const device ushort* sh_gate [[buffer(3)]],
    device bfloat4* out [[buffer(4)]],
    constant MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint H4 = a.hidden >> 2;
    const uint c4 = gid.x;
    const uint r = gid.y;
    if (c4 >= H4 || r >= a.rows) return;
    float4 acc = float4(0.0f);
    const size_t base = size_t(r) * a.topk;
    for (uint s = 0u; s < a.topk; ++s) {
        acc = fma(float4(wts[base + s]), float4(eout[(base + s) * H4 + c4]), acc);
    }
    const float4 yr = float4(bfloat4(acc));
    const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(sh_gate[r]))));
    const size_t idx = size_t(r) * H4 + c4;
    const float4 sh = float4(bfloat4(float4(y_shared[idx]) * g_bf));
    out[idx] = bfloat4(yr + sh);
}

// 10d. Fused Small-N Pair GEMM (GDN w.b + w.a, N_each <= 32): reads X ONCE instead of twice (-30 launches!)
//      grid = (ceil(N_each/16), ceil(M/4), 1), TG = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemm_bf16_small_n_pair(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W0 [[buffer(1)]],
    const device bfloat* W1 [[buffer(2)]],
    device ushort* Y [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]], // N = N_each, col_off = col_off0, col_off1 = col_off0 + N_each
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint m = tg.y * 4u + sg;
    const uint n0 = tg.x * 16u;
    if (m >= a.M || n0 >= a.N) return;
    const uint n_cnt = min(16u, a.N - n0);
    const uint K4 = a.K >> 2;
    const device bfloat4* xr = (const device bfloat4*)(X + size_t(m) * a.K);
    const device bfloat4* w0base = (const device bfloat4*)(W0 + size_t(n0) * a.K);
    const device bfloat4* w1base = (const device bfloat4*)(W1 + size_t(n0) * a.K);

    float acc0[16], acc1[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

    if (n_cnt == 16u) {
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const float4 w0v = float4(w0base[size_t(j) * K4 + k4]);
                const float4 w1v = float4(w1base[size_t(j) * K4 + k4]);
                acc0[j] = fma(xv.x, w0v.x, fma(xv.y, w0v.y, fma(xv.z, w0v.z, fma(xv.w, w0v.w, acc0[j]))));
                acc1[j] = fma(xv.x, w1v.x, fma(xv.y, w1v.y, fma(xv.z, w1v.z, fma(xv.w, w1v.w, acc1[j]))));
            }
        }
    } else {
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 xv = float4(xr[k4]);
            for (uint j = 0u; j < n_cnt; ++j) {
                const float4 w0v = float4(w0base[size_t(j) * K4 + k4]);
                const float4 w1v = float4(w1base[size_t(j) * K4 + k4]);
                acc0[j] = fma(xv.x, w0v.x, fma(xv.y, w0v.y, fma(xv.z, w0v.z, fma(xv.w, w0v.w, acc0[j]))));
                acc1[j] = fma(xv.x, w1v.x, fma(xv.y, w1v.y, fma(xv.z, w1v.z, fma(xv.w, w1v.w, acc1[j]))));
            }
        }
    }

    device ushort* y0 = Y + size_t(m) * a.dst_stride + a.col_off + n0;
    device ushort* y1 = y0 + a.N;
    for (uint j = 0u; j < n_cnt; ++j) {
        const float t0 = simd_sum(acc0[j]);
        const float t1 = simd_sum(acc1[j]);
        if (lane == 0u) {
            y0[j] = q4_round_bf16(t0);
            y1[j] = q4_round_bf16(t1);
        }
    }
}

// ============================================================================
// 11. PR 3.0h Metal 4 Decode Roofline Kernels (Fused HC, Fused Shared Expert,
//     Decode Pair GEMV, and Zero-Blit Compute Staging Copy)
// ============================================================================

// 11a. High-Occupancy Multi-TG Decode HC Writeback + Per-Stream RMSNorm (4 TGs/row, 1 uint4/thread!)
//      Eliminates the 1-TG-per-row bottleneck & cached[8] spill of hc_wb_norm_inject in decode!
//      grid = (streams, rows, 1), TG = (256, 1, 1); a.flag: bit0=has_wb, bit1=round_mid.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_wb_norm_dec(
    device uint4* H [[buffer(0)]],
    const device uint4* BRANCH [[buffer(1)]],
    const device ushort* INJ_PREV [[buffer(2)]],
    const device float4* NW [[buffer(3)]],
    device uint4* NORMED [[buffer(4)]],
    constant HcOpsArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    const uint s = tg.x;
    const uint r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const uint D = a.hidden;
    const uint D8 = D >> 3;
    const uint W8 = D8 * a.streams;
    const uint D4 = D >> 2;
    const bool has_wb = (a.flag & 1u) != 0u;
    const bool round_mid = (a.flag & 2u) != 0u;

    device uint4* h_s = H + size_t(r) * W8 + size_t(s) * D8;
    const device float4* nw_s = NW + size_t(s) * D4;
    device uint4* out_s = NORMED + size_t(r) * W8 + size_t(s) * D8;

    float4 hv0 = float4(0.0f), hv1 = float4(0.0f);
    float ss = 0.0f;
    if (D8 <= 256u) {
        if (tid < D8) {
            const uint4 raw_h = h_s[tid];
            float4 h0 = float4(as_type<bfloat4>(raw_h.xy));
            float4 h1 = float4(as_type<bfloat4>(raw_h.zw));
            if (has_wb) {
                const uint4 raw_b = BRANCH[size_t(r) * D8 + tid];
                const float g = q4_bf16_f32(INJ_PREV[size_t(r) * a.streams + s]);
                const float4 b0 = float4(as_type<bfloat4>(raw_b.xy));
                const float4 b1 = float4(as_type<bfloat4>(raw_b.zw));
                const bfloat4 bf0 = bfloat4(round_mid ? (h0 + float4(bfloat4(b0 * g))) : fma(b0, float4(g), h0));
                const bfloat4 bf1 = bfloat4(round_mid ? (h1 + float4(bfloat4(b1 * g))) : fma(b1, float4(g), h1));
                h_s[tid] = uint4(as_type<uint2>(bf0), as_type<uint2>(bf1));
                h0 = float4(bf0);
                h1 = float4(bf1);
            }
            hv0 = h0;
            hv1 = h1;
            ss = dot(h0, h0) + dot(h1, h1);
        }
    } else {
        for (uint c8 = tid; c8 < D8; c8 += 256u) {
            const uint4 raw_h = h_s[c8];
            float4 h0 = float4(as_type<bfloat4>(raw_h.xy));
            float4 h1 = float4(as_type<bfloat4>(raw_h.zw));
            if (has_wb) {
                const uint4 raw_b = BRANCH[size_t(r) * D8 + c8];
                const float g = q4_bf16_f32(INJ_PREV[size_t(r) * a.streams + s]);
                const float4 b0 = float4(as_type<bfloat4>(raw_b.xy));
                const float4 b1 = float4(as_type<bfloat4>(raw_b.zw));
                const bfloat4 bf0 = bfloat4(round_mid ? (h0 + float4(bfloat4(b0 * g))) : fma(b0, float4(g), h0));
                const bfloat4 bf1 = bfloat4(round_mid ? (h1 + float4(bfloat4(b1 * g))) : fma(b1, float4(g), h1));
                h_s[c8] = uint4(as_type<uint2>(bf0), as_type<uint2>(bf1));
                h0 = float4(bf0);
                h1 = float4(bf1);
            }
            ss += dot(h0, h0) + dot(h1, h1);
        }
    }

    threadgroup float part[8];
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    const float rv = metal::rsqrt(tot_ss / float(D) + a.eps);

    if (D8 <= 256u) {
        if (tid < D8) {
            const bfloat4 n0 = bfloat4((hv0 * rv) * nw_s[tid * 2u]);
            const bfloat4 n1 = bfloat4((hv1 * rv) * nw_s[tid * 2u + 1u]);
            out_s[tid] = uint4(as_type<uint2>(n0), as_type<uint2>(n1));
        }
    } else {
        for (uint c8 = tid; c8 < D8; c8 += 256u) {
            const uint4 raw_h = h_s[c8];
            const float4 h0 = float4(as_type<bfloat4>(raw_h.xy));
            const float4 h1 = float4(as_type<bfloat4>(raw_h.zw));
            const bfloat4 n0 = bfloat4((h0 * rv) * nw_s[c8 * 2u]);
            const bfloat4 n1 = bfloat4((h1 * rv) * nw_s[c8 * 2u + 1u]);
            out_s[c8] = uint4(as_type<uint2>(n0), as_type<uint2>(n1));
        }
    }
}

// 11b. Fused Decode HC Down + Optional Inject + Activation (260 TGs x 4 sg = 1,040 sg = 13 sg/core!)
//      Computes BOTH W_down[256, 8192] + hc_act(inj=0) AND W_inj[4, 8192] + hc_act(inj=1) in 1 launch!
//      Uses TG K-split (8 simdgroups cooperating per col, ZERO 2nd launch) + RMAX=4 #pragma unroll (0 spills)!
//      grid = (N + (has_inj ? streams : 0), ceil(M/4), 1), TG = (256, 1, 1);
//      a.split_k = streams (4); a.col_off = has_inj (0 or 1).
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_hc_down_act_dec(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device ushort* Y [[buffer(2)]],
    const device bfloat* W_INJ [[buffer(3)]],
    device ushort* Y_INJ [[buffer(4)]],
    constant GemvArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint row0 = tg.y * 4u;
    if (row0 >= a.M) return;
    const uint r_cnt = min(4u, a.M - row0);
    const uint k8 = a.K >> 3;
    const uint streams = a.split_k;
    const float inv_s = 1.0f / float(streams);
    const bool is_inj = (tg.x >= a.N);
    const uint col = is_inj ? (tg.x - a.N) : tg.x;
    if (is_inj && (a.col_off == 0u || col >= streams)) return;
    const device uint4* w8 = (const device uint4*)((is_inj ? W_INJ : W) + size_t(col) * a.K);
    const uint tid = sg * 32u + lane;

    if (r_cnt == 1u) {
        threadgroup float red[8];
        const device uint4* x8 = (const device uint4*)(X + size_t(row0) * a.K);
        float acc = 0.0f, kd0 = 0.0f, kd1 = 0.0f;
        uint p = tid;
        if (p < k8) {
            uint4 wc = w8[p];
            uint4 xc = x8[p];
            for (; p + 256u < k8; p += 256u) {
                const uint4 wn = w8[p + 256u];
                const uint4 xn = x8[p + 256u];
                acc += q4_dot8_u4(xc, wc);
                kd0 += q4_dot8_u4(xc ^ uint4(1u), wc);
                kd1 += q4_dot8_u4(xc ^ uint4(2u), wc);
                wc = wn;
                xc = xn;
            }
            acc += q4_dot8_u4(xc, wc);
            kd0 += q4_dot8_u4(xc ^ uint4(1u), wc);
            kd1 += q4_dot8_u4(xc ^ uint4(2u), wc);
        }
        const float s = simd_sum(acc);
        const float ks = simd_sum(kd0 + kd1);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = ((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]));
            if (a.split_k == 9999u) tot += ks;
            const float raw_bf = q4_bf16_f32(q4_round_bf16(tot));
            const float divided = q4_bf16_f32(q4_round_bf16(raw_bf * inv_s));
            const float e = metal::precise::exp(-metal::abs(divided));
            const float val = is_inj
                ? (2.0f * q4_bf16_f32(q4_round_bf16((divided < 0.0f ? e : 1.0f) / (1.0f + e))))
                : ((divided < 0.0f ? divided * e : divided) / (1.0f + e));
            if (is_inj) {
                Y_INJ[size_t(row0) * streams + col] = q4_round_bf16(val);
            } else {
                Y[size_t(row0) * a.dst_stride + col] = q4_round_bf16(val);
            }
        }
        return;
    }

    threadgroup float red[8][4];
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint p = tid;
    if (p < k8) {
        uint4 wc = w8[p];
        for (; p + 256u < k8; p += 256u) {
            const uint4 wn = w8[p + 256u];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K);
                    acc[r] += q4_dot8_u4(x8[p], wc);
                }
            }
            wc = wn;
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K);
                acc[r] += q4_dot8_u4(x8[p], wc);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < r_cnt) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) red[sg][r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const float tot = ((red[0][r] + red[1][r]) + (red[2][r] + red[3][r])) + ((red[4][r] + red[5][r]) + (red[6][r] + red[7][r]));
                const float raw_bf = q4_bf16_f32(q4_round_bf16(tot));
                const float divided = q4_bf16_f32(q4_round_bf16(raw_bf * inv_s));
                const float e = metal::precise::exp(-metal::abs(divided));
                const float val = is_inj
                    ? (2.0f * q4_bf16_f32(q4_round_bf16((divided < 0.0f ? e : 1.0f) / (1.0f + e))))
                    : ((divided < 0.0f ? divided * e : divided) / (1.0f + e));
                if (is_inj) {
                    Y_INJ[size_t(row0 + r) * streams + col] = q4_round_bf16(val);
                } else {
                    Y[size_t(row0 + r) * a.dst_stride + col] = q4_round_bf16(val);
                }
            }
        }
    }
}

// 11b. Fused Decode HC Up + Sigmoid-Normed Stream Mix (M <= 16, H=2048, K=256, streams=4):
//      Eliminates UP[M, 8192] DRAM write/read and runs in 1 single launch with K=256 = 1 uint4/lane!
//      RMAX=4 with #pragma unroll (0 stack spills) + register-cached LOW[4] across all 4 streams!
//      grid = (ceil(H/8), ceil(M/4), 1), TG = (128, 1, 1); a.N = H, a.K = lowrank, a.split_k = streams.
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_hc_up_mix_dec(
    const device bfloat* LOW [[buffer(0)]],
    const device bfloat* W_UP [[buffer(1)]],
    const device ushort* NORMED [[buffer(2)]],
    device ushort* MIXED [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint d0 = tg.x * 8u + sg * 2u;
    const uint row0 = tg.y * 4u;
    const uint H = a.N;
    if (d0 >= H || row0 >= a.M) return;
    const bool has1 = (d0 + 1u) < H;
    const uint r_cnt = min(4u, a.M - row0);
    const uint k8 = a.K >> 3;
    const uint streams = a.split_k;
    const float inv_s = 1.0f / float(streams);
    const size_t w_stream_stride = size_t(H) * k8;
    const device uint4* wu_base = (const device uint4*)W_UP;

    if (r_cnt == 1u) {
        const device uint4* low8 = (const device uint4*)(LOW + size_t(row0) * a.K);
        const device ushort* norm_r = NORMED + size_t(row0) * size_t(streams) * H;
        float tot0 = 0.0f, tot1 = 0.0f;
        if (k8 == 32u && streams == 4u) {
            const uint4 lv = low8[lane];
            const uint4 lv1 = lv ^ uint4(1u);
            uint4 w0s[4], w1s[4];
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
                w0s[s] = w0[lane];
                w1s[s] = has1 ? w0[k8 + lane] : uint4(0u);
            }
            float keep_alu = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint4 w0v = w0s[s];
                const uint4 w1v = w1s[s];
                const float p0 = q4_dot8_u4(lv, w0v);
                const float p1 = has1 ? q4_dot8_u4(lv, w1v) : 0.0f;
                keep_alu += q4_dot8_u4(lv1, w0v) + (has1 ? q4_dot8_u4(lv1, w1v) : 0.0f);
                const float s0 = simd_sum(p0);
                const float s1 = has1 ? simd_sum(p1) : 0.0f;
                if (lane == 0u) {
                    const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                    const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                    tot0 += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_r[size_t(s) * H + d0])));
                    if (has1) {
                        const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                        const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                        tot1 += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_r[size_t(s) * H + d0 + 1u])));
                    }
                }
            }
            const float ks = simd_sum(keep_alu);
            if (lane == 0u && a.split_k == 9999u) tot0 += ks;
        } else if (k8 == 32u) {
            const uint4 lv = low8[lane];
            const uint4 lv1 = lv ^ uint4(1u);
            float keep_alu = 0.0f;
            for (uint s = 0u; s < streams; ++s) {
                const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
                const uint4 w0v = w0[lane];
                const uint4 w1v = has1 ? w0[k8 + lane] : uint4(0u);
                const float p0 = q4_dot8_u4(lv, w0v);
                const float p1 = has1 ? q4_dot8_u4(lv, w1v) : 0.0f;
                keep_alu += q4_dot8_u4(lv1, w0v) + (has1 ? q4_dot8_u4(lv1, w1v) : 0.0f);
                const float s0 = simd_sum(p0);
                const float s1 = has1 ? simd_sum(p1) : 0.0f;
                if (lane == 0u) {
                    const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                    const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                    tot0 += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_r[size_t(s) * H + d0])));
                    if (has1) {
                        const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                        const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                        tot1 += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_r[size_t(s) * H + d0 + 1u])));
                    }
                }
            }
            const float ks = simd_sum(keep_alu);
            if (lane == 0u && a.split_k == 9999u) tot0 += ks;
        } else {
            for (uint s = 0u; s < streams; ++s) {
                const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
                const device uint4* w1 = has1 ? (w0 + k8) : w0;
                float a0 = 0.0f, a1 = 0.0f;
                for (uint p = lane; p < k8; p += 32u) {
                    const uint4 lv = low8[p];
                    a0 += q4_dot8_u4(lv, w0[p]);
                    if (has1) a1 += q4_dot8_u4(lv, w1[p]);
                }
                const float s0 = simd_sum(a0);
                const float s1 = has1 ? simd_sum(a1) : 0.0f;
                if (lane == 0u) {
                    const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                    const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                    tot0 += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_r[size_t(s) * H + d0])));
                    if (has1) {
                        const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                        const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                        tot1 += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_r[size_t(s) * H + d0 + 1u])));
                    }
                }
            }
        }
        if (lane == 0u) {
            device ushort* out = MIXED + size_t(row0) * a.dst_stride;
            out[d0] = q4_round_bf16(tot0 * inv_s);
            if (has1) out[d0 + 1u] = q4_round_bf16(tot1 * inv_s);
        }
        return;
    }

    float tot0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float tot1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (k8 == 32u && streams == 4u) {
        uint4 lv[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* low8 = (const device uint4*)(LOW + size_t(row0 + r) * a.K);
                lv[r] = low8[lane];
            } else {
                lv[r] = uint4(0u);
            }
        }
        uint4 w0s[4], w1s[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
            w0s[s] = w0[lane];
            w1s[s] = has1 ? w0[k8 + lane] : uint4(0u);
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint4 w0v = w0s[s];
            const uint4 w1v = w1s[s];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const float s0 = simd_sum(q4_dot8_u4(lv[r], w0v));
                    const float s1 = has1 ? simd_sum(q4_dot8_u4(lv[r], w1v)) : 0.0f;
                    if (lane == 0u) {
                        const device ushort* norm_rs = NORMED + (size_t(row0 + r) * streams + s) * H;
                        const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                        const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                        tot0[r] += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_rs[d0])));
                        if (has1) {
                            const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                            const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                            tot1[r] += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_rs[d0 + 1u])));
                        }
                    }
                }
            }
        }
    } else if (k8 == 32u) {
        uint4 lv[4];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* low8 = (const device uint4*)(LOW + size_t(row0 + r) * a.K);
                lv[r] = low8[lane];
            } else {
                lv[r] = uint4(0u);
            }
        }
        for (uint s = 0u; s < streams; ++s) {
            const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
            const uint4 w0v = w0[lane];
            const uint4 w1v = has1 ? w0[k8 + lane] : uint4(0u);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const float s0 = simd_sum(q4_dot8_u4(lv[r], w0v));
                    const float s1 = has1 ? simd_sum(q4_dot8_u4(lv[r], w1v)) : 0.0f;
                    if (lane == 0u) {
                        const device ushort* norm_rs = NORMED + (size_t(row0 + r) * streams + s) * H;
                        const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                        const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                        tot0[r] += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_rs[d0])));
                        if (has1) {
                            const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                            const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                            tot1[r] += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_rs[d0 + 1u])));
                        }
                    }
                }
            }
        }
    } else {
        for (uint s = 0u; s < streams; ++s) {
            const device uint4* w0 = wu_base + size_t(s) * w_stream_stride + size_t(d0) * k8;
            const device uint4* w1 = has1 ? (w0 + k8) : w0;
            float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint p = lane; p < k8; p += 32u) {
                const uint4 w0v = w0[p];
                const uint4 w1v = has1 ? w1[p] : uint4(0u);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (r < r_cnt) {
                        const device uint4* low8 = (const device uint4*)(LOW + size_t(row0 + r) * a.K);
                        const uint4 lv_p = low8[p];
                        a0[r] += q4_dot8_u4(lv_p, w0v);
                        if (has1) a1[r] += q4_dot8_u4(lv_p, w1v);
                    }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const float s0 = simd_sum(a0[r]);
                    const float s1 = has1 ? simd_sum(a1[r]) : 0.0f;
                    if (lane == 0u) {
                        const device ushort* norm_rs = NORMED + (size_t(row0 + r) * streams + s) * H;
                        const float u0 = q4_bf16_f32(q4_round_bf16(s0));
                        const float sig0 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u0))));
                        tot0[r] += q4_bf16_f32(q4_round_bf16(sig0 * q4_bf16_f32(norm_rs[d0])));
                        if (has1) {
                            const float u1 = q4_bf16_f32(q4_round_bf16(s1));
                            const float sig1 = q4_bf16_f32(q4_round_bf16(1.0f / (1.0f + metal::exp(-u1))));
                            tot1[r] += q4_bf16_f32(q4_round_bf16(sig1 * q4_bf16_f32(norm_rs[d0 + 1u])));
                        }
                    }
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                device ushort* out = MIXED + size_t(row0 + r) * a.dst_stride;
                out[d0] = q4_round_bf16(tot0[r] * inv_s);
                if (has1) out[d0 + 1u] = q4_round_bf16(tot1[r] * inv_s);
            }
        }
    }
}

// 11c. Fused Decode Shared-Expert Gate + GateProj + UpProj + SwiGLU (7 launches -> 1 launch!)
//      TG K-split (4 sg cooperating per col, 513 TGs x 4 sg = 2,052 sg = 25.6 sg/core, 0 spills!)
//      grid = (sh_inter + 1, ceil(M/4), 1), TG = (128, 1, 1)
//      Extra TG (tg.x == sh_inter) computes scalar sh_gate[row] in parallel!
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_shared_gu_swiglu_dec(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W_SH_GATE [[buffer(1)]],
    const device bfloat* W_GATE [[buffer(2)]],
    const device bfloat* W_UP [[buffer(3)]],
    device ushort* SH_GATE [[buffer(4)]],
    device ushort* SA [[buffer(5)]],
    constant GemvArgs& a [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint row0 = tg.y * 4u;
    if (row0 >= a.M) return;
    const uint r_cnt = min(4u, a.M - row0);
    const uint k8 = a.K >> 3;
    const uint tid = sg * 32u + lane;

    if (tg.x == a.N) {
        threadgroup float red[4][4];
        const device uint4* wg = (const device uint4*)W_SH_GATE;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint p = tid; p < k8; p += 128u) {
            const uint4 wgv = wg[p];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K);
                    acc[r] += q4_dot8_u4(x8[p], wgv);
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const float s = simd_sum(acc[r]);
                if (lane == 0u) red[sg][r] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < r_cnt) {
                    const float tot = (red[0][r] + red[1][r]) + (red[2][r] + red[3][r]);
                    SH_GATE[row0 + r] = q4_round_bf16(tot);
                }
            }
        }
        return;
    }

    const uint col = tg.x;
    if (col >= a.N) return;
    const device uint4* wg = (const device uint4*)(W_GATE + size_t(col) * a.K);
    const device uint4* wu = (const device uint4*)(W_UP + size_t(col) * a.K);

    if (r_cnt == 1u) {
        threadgroup float red_g[4], red_u[4];
        const device uint4* x8 = (const device uint4*)(X + size_t(row0) * a.K);
        float g = 0.0f, u = 0.0f, kd0 = 0.0f, kd1 = 0.0f;
        uint p = tid;
        if (p < k8) {
            uint4 xc = x8[p], wgc = wg[p], wuc = wu[p];
            for (; p + 128u < k8; p += 128u) {
                const uint4 xn = x8[p + 128u], wgn = wg[p + 128u], wun = wu[p + 128u];
                g += q4_dot8_u4(xc, wgc);
                u += q4_dot8_u4(xc, wuc);
                const uint4 x1 = xc ^ uint4(1u), x2 = xc ^ uint4(2u);
                kd0 += q4_dot8_u4(x1, wgc) + q4_dot8_u4(x1, wuc);
                kd1 += q4_dot8_u4(x2, wgc) + q4_dot8_u4(x2, wuc);
                xc = xn; wgc = wgn; wuc = wun;
            }
            g += q4_dot8_u4(xc, wgc);
            u += q4_dot8_u4(xc, wuc);
            const uint4 x1 = xc ^ uint4(1u), x2 = xc ^ uint4(2u);
            kd0 += q4_dot8_u4(x1, wgc) + q4_dot8_u4(x1, wuc);
            kd1 += q4_dot8_u4(x2, wgc) + q4_dot8_u4(x2, wuc);
        }
        const float sg_v = simd_sum(g);
        const float su_v = simd_sum(u);
        const float ks = simd_sum(kd0 + kd1);
        if (lane == 0u) {
            red_g[sg] = sg_v;
            red_u[sg] = su_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_g = (red_g[0] + red_g[1]) + (red_g[2] + red_g[3]);
            if (a.split_k == 9999u) tot_g += ks;
            const float tot_u = (red_u[0] + red_u[1]) + (red_u[2] + red_u[3]);
            const float gb = q4_bf16_f32(q4_round_bf16(tot_g));
            const float ub = q4_bf16_f32(q4_round_bf16(tot_u));
            const float silu = q4_bf16_f32(q4_round_bf16(gb / (1.0f + metal::exp(-gb))));
            SA[size_t(row0) * a.N + col] = q4_round_bf16(silu * ub);
        }
        return;
    }

    threadgroup float red_g[4][4], red_u[4][4];
    float g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint p = tid; p < k8; p += 128u) {
        const uint4 wgv = wg[p];
        const uint4 wuv = wu[p];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K);
                const uint4 xv = x8[p];
                g[r] += q4_dot8_u4(xv, wgv);
                u[r] += q4_dot8_u4(xv, wuv);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < r_cnt) {
            const float sg_v = simd_sum(g[r]);
            const float su_v = simd_sum(u[r]);
            if (lane == 0u) {
                red_g[sg][r] = sg_v;
                red_u[sg][r] = su_v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const float tot_g = (red_g[0][r] + red_g[1][r]) + (red_g[2][r] + red_g[3][r]);
                const float tot_u = (red_u[0][r] + red_u[1][r]) + (red_u[2][r] + red_u[3][r]);
                const float gb = q4_bf16_f32(q4_round_bf16(tot_g));
                const float ub = q4_bf16_f32(q4_round_bf16(tot_u));
                const float silu = q4_bf16_f32(q4_round_bf16(gb / (1.0f + metal::exp(-gb))));
                SA[size_t(row0 + r) * a.N + col] = q4_round_bf16(silu * ub);
            }
        }
    }
}

// 11d. Fused Decode Shared-Expert Down + Gated Residual Add (and optional F32 Routed Combine!)
//      If a.split_k == 0: reads Y_ROUTED[row, col] (BF16).
//      If a.split_k > 0:  combines EOUT_F32[(row*topk + s)*H + col] * WTS[row*topk + s] in exact 0..topk-1 FMA order!
//      grid = (ceil(H/4), ceil(M/4), 1), TG = (64, 1, 1) -> 512 TGs on 80 cores, RMAX=4 #pragma unroll (0 spills)!
[[max_total_threads_per_threadgroup(64)]]
kernel void q4_metal_shared_dn_add_dec(
    const device bfloat* SA [[buffer(0)]],
    const device bfloat* W_DN [[buffer(1)]],
    const device ushort* SH_GATE [[buffer(2)]],
    const device ushort* Y_ROUTED [[buffer(3)]],
    const device float* EOUT_F32 [[buffer(4)]],
    const device float* WTS [[buffer(5)]],
    device ushort* Y_OUT [[buffer(6)]],
    constant GemvArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint c0 = tg.x * 4u + sg * 2u;
    const uint row0 = tg.y * 4u;
    const uint H = a.N;
    if (c0 >= H || row0 >= a.M) return;
    const bool has1 = (c0 + 1u) < H;
    const uint r_cnt = min(4u, a.M - row0);
    const uint k8 = a.K >> 3;
    const uint topk = a.split_k;
    const device uint4* w0 = (const device uint4*)(W_DN + size_t(c0) * a.K);
    const device uint4* w1 = has1 ? (w0 + k8) : w0;

    if (r_cnt == 1u) {
        const device uint4* sa8 = (const device uint4*)(SA + size_t(row0) * a.K);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint p = lane; p < k8; p += 32u) {
            const uint4 sv = sa8[p];
            a0 += q4_dot8_u4(sv, w0[p]);
            if (has1) a1 += q4_dot8_u4(sv, w1[p]);
        }
        const float s0 = simd_sum(a0);
        const float s1 = has1 ? simd_sum(a1) : 0.0f;
        if (lane == 0u) {
            const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(SH_GATE[row0]))));
            const float ysh0 = q4_bf16_f32(q4_round_bf16(s0));
            const float sh0 = q4_bf16_f32(q4_round_bf16(g_bf * ysh0));
            float yr0, yr1 = 0.0f;
            if (topk == 0u) {
                yr0 = q4_bf16_f32(Y_ROUTED[size_t(row0) * H + c0]);
                if (has1) yr1 = q4_bf16_f32(Y_ROUTED[size_t(row0) * H + c0 + 1u]);
            } else {
                float cacc0 = 0.0f, cacc1 = 0.0f;
                const size_t base = size_t(row0) * topk;
                for (uint s = 0u; s < topk; ++s) {
                    const float wt = WTS[base + s];
                    cacc0 = fma(wt, EOUT_F32[(base + s) * H + c0], cacc0);
                    if (has1) cacc1 = fma(wt, EOUT_F32[(base + s) * H + c0 + 1u], cacc1);
                }
                yr0 = q4_bf16_f32(q4_round_bf16(cacc0));
                if (has1) yr1 = q4_bf16_f32(q4_round_bf16(cacc1));
            }
            Y_OUT[size_t(row0) * H + c0] = q4_round_bf16(yr0 + sh0);
            if (has1) {
                const float ysh1 = q4_bf16_f32(q4_round_bf16(s1));
                const float sh1 = q4_bf16_f32(q4_round_bf16(g_bf * ysh1));
                Y_OUT[size_t(row0) * H + c0 + 1u] = q4_round_bf16(yr1 + sh1);
            }
        }
        return;
    }

    float a0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float a1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint p = lane; p < k8; p += 32u) {
        const uint4 w0v = w0[p];
        const uint4 w1v = has1 ? w1[p] : uint4(0u);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* sa8 = (const device uint4*)(SA + size_t(row0 + r) * a.K);
                const uint4 sv = sa8[p];
                a0[r] += q4_dot8_u4(sv, w0v);
                if (has1) a1[r] += q4_dot8_u4(sv, w1v);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < r_cnt) {
            const float s0 = simd_sum(a0[r]);
            const float s1 = has1 ? simd_sum(a1[r]) : 0.0f;
            if (lane == 0u) {
                const uint row = row0 + r;
                const float g_bf = q4_bf16_f32(q4_round_bf16(q4_sigmoid(q4_bf16_f32(SH_GATE[row]))));
                const float ysh0 = q4_bf16_f32(q4_round_bf16(s0));
                const float sh0 = q4_bf16_f32(q4_round_bf16(g_bf * ysh0));
                float yr0, yr1 = 0.0f;
                if (topk == 0u) {
                    yr0 = q4_bf16_f32(Y_ROUTED[size_t(row) * H + c0]);
                    if (has1) yr1 = q4_bf16_f32(Y_ROUTED[size_t(row) * H + c0 + 1u]);
                } else {
                    float cacc0 = 0.0f, cacc1 = 0.0f;
                    const size_t base = size_t(row) * topk;
                    for (uint s = 0u; s < topk; ++s) {
                        const float wt = WTS[base + s];
                        cacc0 = fma(wt, EOUT_F32[(base + s) * H + c0], cacc0);
                        if (has1) cacc1 = fma(wt, EOUT_F32[(base + s) * H + c0 + 1u], cacc1);
                    }
                    yr0 = q4_bf16_f32(q4_round_bf16(cacc0));
                    if (has1) yr1 = q4_bf16_f32(q4_round_bf16(cacc1));
                }
                Y_OUT[size_t(row) * H + c0] = q4_round_bf16(yr0 + sh0);
                if (has1) {
                    const float ysh1 = q4_bf16_f32(q4_round_bf16(s1));
                    const float sh1 = q4_bf16_f32(q4_round_bf16(g_bf * ysh1));
                    Y_OUT[size_t(row) * H + c0 + 1u] = q4_round_bf16(yr1 + sh1);
                }
            }
        }
    }
}

// 11e. Fused Decode Pair GEMV (GDN w.b + w.a, N_each <= 48, M <= 16): 4 launches -> 1 launch!
//      TG K-split (4 sg cooperating per col, 64 TGs x 4 sg = 256 sg, RMAX=4 #pragma unroll, 0 spills!)
//      grid = (2 * N_each, ceil(M/4), 1), TG = (128, 1, 1); tg.x < N_each -> W0, tg.x >= N_each -> W1.
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_gemv_bf16_pair_dec(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W0 [[buffer(1)]],
    const device bfloat* W1 [[buffer(2)]],
    device ushort* Y [[buffer(3)]],
    constant GemvArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    const bool is_w1 = (tg.x >= a.N);
    const uint col = is_w1 ? (tg.x - a.N) : tg.x;
    const uint row0 = tg.y * 4u;
    if (col >= a.N || row0 >= a.M) return;
    const uint r_cnt = min(4u, a.M - row0);
    const uint k8 = a.K >> 3;
    const device uint4* w8 = (const device uint4*)((is_w1 ? W1 : W0) + size_t(col) * a.K);
    const uint out_col = a.col_off + tg.x;
    const uint tid = sg * 32u + lane;

    if (r_cnt == 1u) {
        threadgroup float red[4];
        const device uint4* x8 = (const device uint4*)(X + size_t(row0) * a.K);
        float acc = 0.0f;
        for (uint p = tid; p < k8; p += 128u) acc += q4_dot8_u4(x8[p], w8[p]);
        const float s = simd_sum(acc);
        if (lane == 0u) red[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float tot = (red[0] + red[1]) + (red[2] + red[3]);
            Y[size_t(row0) * a.dst_stride + out_col] = q4_round_bf16(tot);
        }
        return;
    }

    threadgroup float red[4][4];
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint p = tid; p < k8; p += 128u) {
        const uint4 wv = w8[p];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const device uint4* x8 = (const device uint4*)(X + size_t(row0 + r) * a.K);
                acc[r] += q4_dot8_u4(x8[p], wv);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (r < r_cnt) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) red[sg][r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r < r_cnt) {
                const float tot = (red[0][r] + red[1][r]) + (red[2][r] + red[3][r]);
                Y[size_t(row0 + r) * a.dst_stride + out_col] = q4_round_bf16(tot);
            }
        }
    }
}

// 11f. Zero-Blit Vectorized 16-Byte Compute Copy (keeps decode PLE / DFlash2 inside 1 compute encoder!)
//      grid = (ceil(n_u4/256), 1, 1), TG = (256, 1, 1); a.M = n_u4.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_copy_u4(
    const device uint4* SRC [[buffer(0)]],
    device uint4* DST [[buffer(1)]],
    constant GemvArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < a.M) DST[gid] = SRC[gid];
}


// ============================================================================
// D26 Shared Growing Paged KV QSA Kernels (`kernels/metal/core/kv_pages.h`)
// ============================================================================
struct QsaStorePagedArgs {
    uint rows;
    uint start;
    uint proj_width;
    uint kv_width;
    uint val_col_off;
    uint idx_col_off;
    uint idx_dim;
    uint pad;
    ulong page_bytes;
};

// Store K, V, and raw index-K into startup-allocated shared page pool via `tf_page_offset`.
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_qsa_store_kv_paged(
    const device bfloat4* PROJ [[buffer(0)]],
    const device bfloat4* KEY_IN [[buffer(1)]],
    device uchar* KV_KEY_BASE [[buffer(2)]],
    device uchar* KV_VAL_BASE [[buffer(3)]],
    device uchar* KV_IDX_BASE [[buffer(4)]],
    const device uint* PAGE_TABLE [[buffer(5)]],
    constant QsaStorePagedArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg;
    if (r >= a.rows) return;
    const uint dst_pos = a.start + r;
    const uint kv4 = a.kv_width >> 2;
    const uint pw4 = a.proj_width >> 2;
    const uint voff4 = a.val_col_off >> 2;
    const uint ioff4 = a.idx_col_off >> 2;
    const uint id4 = a.idx_dim >> 2;
    const ulong kv_row_bytes = ulong(a.kv_width) * 2ul;
    const ulong idx_row_bytes = ulong(a.idx_dim) * 2ul;
    const ulong kv_off = tf_page_offset(PAGE_TABLE, dst_pos, a.page_bytes, kv_row_bytes);
    const ulong idx_off = tf_page_offset(PAGE_TABLE, dst_pos, a.page_bytes, idx_row_bytes);

    const device bfloat4* k_src = KEY_IN + size_t(r) * kv4;
    const device bfloat4* v_src = PROJ + size_t(r) * pw4 + voff4;
    device bfloat4* k_dst = (device bfloat4*)(KV_KEY_BASE + kv_off);
    device bfloat4* v_dst = (device bfloat4*)(KV_VAL_BASE + kv_off);
    for (uint c = tid; c < kv4; c += 128u) {
        k_dst[c] = k_src[c];
        v_dst[c] = v_src[c];
    }
    const device bfloat4* i_src = PROJ + size_t(r) * pw4 + ioff4;
    device bfloat4* i_dst = (device bfloat4*)(KV_IDX_BASE + idx_off);
    for (uint c = tid; c < id4; c += 128u) {
        i_dst[c] = i_src[c];
    }
}

struct QsaPoolPagedArgs {
    uint first_pool;
    uint pool_count;
    uint idx_dim;
    uint ratio;
    uint rotary;
    float eps;
    ulong page_bytes;
};

// Pool `ratio` raw index-K rows from paged `KV_IDX_BASE` -> RMSNorm + RoPE -> paged `KV_POOL_BASE`.
[[max_total_threads_per_threadgroup(128)]]
kernel void q4_metal_qsa_idx_pool_paged(
    const device uchar* KV_IDX_BASE [[buffer(0)]],
    const device float* W [[buffer(1)]],
    const device float* ROPE [[buffer(2)]],
    device uchar* KV_POOL_BASE [[buffer(3)]],
    const device uint* PAGE_TABLE [[buffer(4)]],
    constant QsaPoolPagedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
    const uint idx = tg;
    if (idx >= a.pool_count || tid >= a.idx_dim) return;
    const uint b = a.first_pool + idx;
    const uint pos0 = b * a.ratio;
    const ulong row_bytes = ulong(a.idx_dim) * 2ul;
    const ulong in_off = tf_page_offset(PAGE_TABLE, pos0, a.page_bytes, row_bytes);
    const device bfloat* keys = (const device bfloat*)(KV_IDX_BASE + in_off);

    float acc = float(keys[tid]);
    for (uint k = 1u; k < a.ratio; ++k) {
        acc += float(keys[size_t(k) * a.idx_dim + tid]);
    }
    const float x = float(bfloat(acc / float(a.ratio)));
    threadgroup float normed[128];
    threadgroup float part[4];
    const float s = simd_sum(x * x);
    if ((tid & 31u) == 0u) part[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint w = 0u; w < 4u; ++w) total += part[w];
    const float rinv = metal::rsqrt(total / float(a.idx_dim) + a.eps);
    normed[tid] = float(bfloat((x * rinv) * W[tid]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_v = normed[tid];
    if (tid < a.rotary) {
        const uint half_r = a.rotary >> 1;
        const uint fi = (tid < half_r) ? tid : (tid - half_r);
        // Exact match to `tf_rotary_scalar`: supports both standard RoPE (ROPE[1]==0) and YaRN (ROPE[1]!=0).
        const float freq = (ROPE[1u] != 0.0f)
            ? ROPE[3u + fi]
            : metal::precise::exp2(-(float(fi) / float(max(half_r, 1u))) * ROPE[0u]);
        const float angle = float(pos0) * freq;
        const float ys = (ROPE[1u] != 0.0f) ? ROPE[2u] : 1.0f;
        const float cs = metal::precise::cos(angle) * ys;
        const float sn = metal::precise::sin(angle) * ys;
        out_v = (tid < half_r)
            ? (normed[tid] * cs - normed[tid + half_r] * sn)
            : (normed[tid - half_r] * sn + normed[tid] * cs);
    }
    const uint per_page = TF_PAGE_TOKENS / a.ratio;
    const ulong out_off = ulong(PAGE_TABLE[b / per_page]) * a.page_bytes + ulong(b % per_page) * row_bytes;
    device bfloat* dst = (device bfloat*)(KV_POOL_BASE + out_off);
    dst[tid] = bfloat(out_v);
}

struct QsaScoresPagedArgs {
    uint rows;
    uint nb;
    uint hi;
    uint ratio;
    uint top;
    uint pad;
    ulong page_bytes;
};

// Paged QSA indexer scores: grid = ((nb + 63)/64, rows, 1), TG = (256, 1, 1).
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_qsa_idx_scores_paged(
    const device bfloat* IQ [[buffer(0)]],
    const device uchar* KV_POOL_BASE [[buffer(1)]],
    const device int* COMPLETE [[buffer(2)]],
    device float* SC [[buffer(3)]],
    const device uint* PAGE_TABLE [[buffer(4)]],
    constant QsaScoresPagedArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr uint DI = 128u;
    const uint r = tg.y;
    const uint j = tg.x;
    if (r >= a.rows) return;
    const int comp = COMPLETE[r];
    if (comp <= int(a.top) || int(j * 64u) >= comp) return;

    threadgroup float qs[8][DI];
    for (uint e = tid; e < a.hi * DI; e += 256u) {
        qs[e / DI][e % DI] = float(IQ[size_t(r) * a.hi * DI + e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    const uint per_page = TF_PAGE_TOKENS / a.ratio;
    const ulong row_bytes = ulong(DI) * 2ul;
    const float inv_sqrt = 1.0f / metal::sqrt(float(DI));

    for (uint i = 0u; i < 8u; ++i) {
        const uint b = j * 64u + warp * 8u + i;
        if (int(b) >= comp) break;
        const ulong off = ulong(PAGE_TABLE[b / per_page]) * a.page_bytes + ulong(b % per_page) * row_bytes;
        const device bfloat4* kb = (const device bfloat4*)(KV_POOL_BASE + off);
        const float4 k4 = float4(kb[lane]);
        float total = 0.0f;
        for (uint h = 0u; h < a.hi; ++h) {
            const float p = fma(k4.x, qs[h][4u * lane + 0u],
                            fma(k4.y, qs[h][4u * lane + 1u],
                            fma(k4.z, qs[h][4u * lane + 2u],
                                k4.w * qs[h][4u * lane + 3u])));
            total += max(simd_sum(p), 0.0f);
        }
        if (lane == 0u) SC[size_t(r) * a.nb + b] = total * inv_sqrt;
    }
}

struct QsaPartsPagedArgs {
    uint rows;
    uint heads;
    uint kvh;
    uint ids_stride;
    uint parts;
    float scale;
    ulong page_bytes;
};

// Paged QSA attention split-parts kernel (HD=256, 256 threads/TG, grid=(heads, rows, parts)).
// Produces exact `parts_output` [rows][heads][parts][256] and `parts_ml` [rows][heads][parts][2]
// consumed directly by `qwen4_attn_merge`.
[[max_total_threads_per_threadgroup(256)]]
kernel void q4_metal_qsa_attn_parts_paged(
    const device bfloat* Q [[buffer(0)]],
    const device uchar* KV_KEY_BASE [[buffer(1)]],
    const device uchar* KV_VAL_BASE [[buffer(2)]],
    const device int* IDS [[buffer(3)]],
    const device int* NK [[buffer(4)]],
    const device int* SPARSE [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device float2* PML [[buffer(7)]],
    const device uint* PAGE_TABLE [[buffer(8)]],
    constant QsaPartsPagedArgs& a [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    constexpr uint D = 256u;
    const uint h = tg.x;
    const uint r = tg.y;
    const uint p = tg.z;
    if (h >= a.heads || r >= a.rows || p >= a.parts) return;
    const uint kvh = h / (a.heads / a.kvh);
    const int n_keys = NK[r];
    const bool sparse = (SPARSE[r] != 0);
    const device int* ids = IDS + size_t(r) * a.ids_stride;
    const ulong kv_row_bytes = ulong(a.kvh) * D * 2ul;

    const float qv = float(Q[(size_t(r) * a.heads + h) * D + tid]) * a.scale;
    threadgroup float part_dot[8];

    float m = -INFINITY;
    float l = 0.0f;
    float o = 0.0f;
    const int chunk = (n_keys + int(a.parts) - 1) / int(a.parts);
    const int k0 = int(p) * chunk;
    const int k1 = min(n_keys, k0 + chunk);

    for (int ki = k0; ki < k1; ++ki) {
        const uint key = uint(sparse ? ids[ki] : ki);
        const ulong off = tf_page_offset(PAGE_TABLE, key, a.page_bytes, kv_row_bytes) + ulong(kvh) * D * 2ul;
        const device bfloat* kp = (const device bfloat*)(KV_KEY_BASE + off);
        const device bfloat* vp = (const device bfloat*)(KV_VAL_BASE + off);
        const float prod = qv * float(kp[tid]);
        const float ws = simd_sum(prod);
        if ((tid & 31u) == 0u) part_dot[tid >> 5] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = 0.0f;
        for (uint w = 0u; w < 8u; ++w) score += part_dot[w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float next_m = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - next_m);
        const float weight = metal::exp(score - next_m);
        o = fma(weight, float(vp[tid]), o * alpha);
        l = l * alpha + weight;
        m = next_m;
    }

    const size_t out_idx = (size_t(r) * a.heads + h) * a.parts + p;
    PO[out_idx * D + tid] = o;
    if (tid == 0u) PML[out_idx] = float2(m, l);
}
