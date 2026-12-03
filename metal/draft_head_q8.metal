// SPDX-License-Identifier: Apache-2.0
// Clean-room Q8_128 draft-only vocabulary head kernel for DSpark on Apple Silicon (lossless target BF16 lm_head untouched).
// Layout: W is [N][K] signed int8 (K multiple of 128), S is [N][K/128] half scale per 128-col group.
// Each simdgroup (32 lanes) owns `Cols` adjacent output rows and streams 128 bytes (char4 x 32 lanes = 1 cache line) per group.
//
// Compile-time [[function_constant(0)]] specialization (safe default 4 when unspecialized):
//   - CFG_SG_PER_TG (0) : SIMDgroups per threadgroup (1, 2, 4, 8; default 4)
#include <metal_stdlib>
using namespace metal;

constant uint CFG_SG_PER_TG [[function_constant(0)]];
constant bool HAS_CFG_SG_PER_TG = is_function_constant_defined(CFG_SG_PER_TG);
constant uint EFFECTIVE_SG_PER_TG = HAS_CFG_SG_PER_TG ? CFG_SG_PER_TG : 4u;

struct TfDsv41DraftQ8Args {
    uint k;
    uint n;
    uint rows;
    uint groups;
};

template <uint Rows, uint Cols>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_draft_head_q8(
    const device bfloat* X [[buffer(0)]],
    const device char* W [[buffer(1)]],
    const device half* S [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant TfDsv41DraftQ8Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = (tg * EFFECTIVE_SG_PER_TG + sg) * Cols;
    if (n0 >= a.n) return;
    const uint G = a.groups;
    const ulong K = ulong(a.k);

    float acc[Cols][Rows];
    #pragma unroll
    for (uint c = 0u; c < Cols; ++c) {
        #pragma unroll
        for (uint r = 0u; r < Rows; ++r) acc[c][r] = 0.0f;
    }

    for (uint g = 0u; g < G; ++g) {
        const ulong g_off = ulong(g) * 128ul;
        float4 xv[Rows];
        #pragma unroll
        for (uint r = 0u; r < Rows; ++r) {
            xv[r] = float4(reinterpret_cast<const device bfloat4*>(X + ulong(r) * K + g_off)[lane]);
        }
        #pragma unroll
        for (uint c = 0u; c < Cols; ++c) {
            const uint col = n0 + c;
            if (col < a.n) {
                const char4 w4 = reinterpret_cast<const device char4*>(W + ulong(col) * K + g_off)[lane];
                const float4 wf = float4(w4);
                const float sc = float(S[ulong(col) * G + g]);
                #pragma unroll
                for (uint r = 0u; r < Rows; ++r) {
                    acc[c][r] = fma(dot(xv[r], wf), sc, acc[c][r]);
                }
            }
        }
    }

    #pragma unroll
    for (uint c = 0u; c < Cols; ++c) {
        const uint col = n0 + c;
        if (col < a.n) {
            #pragma unroll
            for (uint r = 0u; r < Rows; ++r) {
                const float val = simd_sum(acc[c][r]);
                if (lane == 0u) Y[ulong(r) * a.n + col] = val;
            }
        }
    }
}

#define DRAFT_Q8_INST(R, C) \
    template [[host_name("tf_dsv41_draft_head_q8_r" #R)]] [[kernel]] decltype(tf_dsv41_draft_head_q8<R, C>) tf_dsv41_draft_head_q8<R, C>;

DRAFT_Q8_INST(1, 4)
DRAFT_Q8_INST(2, 4)
DRAFT_Q8_INST(3, 4)
DRAFT_Q8_INST(4, 4)
DRAFT_Q8_INST(5, 2)
DRAFT_Q8_INST(6, 2)
DRAFT_Q8_INST(7, 2)
DRAFT_Q8_INST(8, 2)
