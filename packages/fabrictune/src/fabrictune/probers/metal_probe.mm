// SPDX-License-Identifier: Apache-2.0
// Standalone Apple Silicon Metal silicon ceiling prober (<= 512 MiB GPU footprint).
// Measures >= 5 ms multi-pass single-CB DRAM bandwidth (after >= 650 ms DVFS warmup
// with clock-pinning keep-hot), FP16/BF16/INT8 compute TFLOPS with runtime device-buffer
// operands (zero constant-folding/LICM), timed kernel output verification, and
// non-tautological 0-ULP IEEE-754 FMA SHA-256 parity.
//
// Build:
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     metal_probe.mm -o fabrictune-metal-probe

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

static const char* kProbeMSL = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void st_keep_hot(
    device float* out [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  float a = float(tid & 63u) * 0.001f + 1.0f;
  float b = 1.0001f;
  float c = 0.9999f;
  for (uint i = 0; i < iters; ++i) {
    a = fma(a, b, c);
    b = fma(b, c, 1e-4f);
  }
  if (tid < 1024u) out[tid] = a + b;
}

kernel void st_dram_stream(
    const device uint4* src [[buffer(0)]],
    device uint* sink [[buffer(1)]],
    constant uint& total_u4 [[buffer(2)]],
    constant uint& n_groups [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const size_t chunk = (size_t(total_u4) + size_t(n_groups) - 1u) / size_t(n_groups);
  const size_t base = size_t(tg) * chunk;
  const size_t end = min(size_t(total_u4), base + chunk);
  uint4 acc0 = uint4(0u), acc1 = uint4(0u), acc2 = uint4(0u), acc3 = uint4(0u);
  size_t i = base + tid;
  for (; i + 768u < end; i += 1024u) {
    acc0 ^= src[i];
    acc1 ^= src[i + 256u];
    acc2 ^= src[i + 512u];
    acc3 ^= src[i + 768u];
  }
  for (; i < end; i += 256u) {
    acc0 ^= src[i];
  }
  const uint4 acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
  const uint v = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (tid == 0u && tg < 256u) sink[tg] = v;
}

kernel void st_tflops_fp16(
    device half* out [[buffer(0)]],
    constant uint& k_iters [[buffer(1)]],
    const device half* in_seed [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup half smem[256];
  if (tid < 256u) {
    smem[tid] = in_seed[(tid + tg) & 255u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 a0, b0, a1, b1;
  simdgroup_half8x8 c0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0f));
  simdgroup_half8x8 c1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0f));
  simdgroup_half8x8 c2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0f));
  simdgroup_half8x8 c3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0f));
  simdgroup_load(a0, smem, 8);
  simdgroup_load(b0, smem + 64, 8);
  simdgroup_load(a1, smem + 128, 8);
  simdgroup_load(b1, smem + 192, 8);

  for (uint i = 0; i < k_iters; ++i) {
    simdgroup_multiply_accumulate(c0, a0, b0, c0);
    simdgroup_multiply_accumulate(c1, a0, b1, c1);
    simdgroup_multiply_accumulate(c2, a1, b0, c2);
    simdgroup_multiply_accumulate(c3, a1, b1, c3);
  }
  simdgroup_store(c0, smem, 8);
  simdgroup_store(c1, smem + 64, 8);
  simdgroup_store(c2, smem + 128, 8);
  simdgroup_store(c3, smem + 192, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && tid == 0u) {
    out[tg & 4095u] = smem[0] + smem[64] + smem[128] + smem[192];
  }
}

// Runtime device-buffer-fed INT8 4x dot4 compute kernel.
// Every char4 lane is fed back from loop-carried accumulators so LLVM -O2 cannot
// constant-fold, hoist (LICM), or strength-reduce any of the 16 multiplies + 16 adds/iter.
kernel void st_tflops_int8(
    device int* out [[buffer(0)]],
    constant uint& k_iters [[buffer(1)]],
    const device char4* in_ab [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const uint idx = tid & 1023u;
  char4 a0 = in_ab[idx];
  char4 b0 = in_ab[idx + 1024u];
  char4 a1 = in_ab[idx + 2048u];
  char4 b1 = in_ab[idx + 3072u];
  int acc0 = int(a0.x) + int(tid & 7u) + 1;
  int acc1 = int(b0.y) + int((tid >> 3) & 7u) + 3;
  int acc2 = int(a1.z) + int((tid >> 6) & 7u) + 5;
  int acc3 = int(b1.w) + int((tid >> 9) & 7u) + 7;
  for (uint i = 0; i < k_iters; ++i) {
    int d0 = int(a0.x) * int(b0.x) + int(a0.y) * int(b0.y) + int(a0.z) * int(b0.z) + int(a0.w) * int(b0.w);
    int d1 = int(a0.x) * int(b1.x) + int(a0.y) * int(b1.y) + int(a0.z) * int(b1.z) + int(a0.w) * int(b1.w);
    int d2 = int(a1.x) * int(b0.x) + int(a1.y) * int(b0.y) + int(a1.z) * int(b0.z) + int(a1.w) * int(b0.w);
    int d3 = int(a1.x) * int(b1.x) + int(a1.y) * int(b1.y) + int(a1.z) * int(b1.z) + int(a1.w) * int(b1.w);
    acc0 += d0;
    acc1 += d1;
    acc2 += d2;
    acc3 += d3;
    a0 = as_type<char4>(acc0 ^ 0x5a3c96a5);
    b0 = as_type<char4>(acc1 ^ 0x3c96a55a);
    a1 = as_type<char4>(acc2 ^ 0x96a55a3c);
    b1 = as_type<char4>(acc3 ^ 0xa55a3c96);
  }
  int sum = acc0 ^ acc1 ^ acc2 ^ acc3;
  if ((tid & 255u) == 0u) {
    out[(tid >> 8) & 4095u] = sum;
  }
}

kernel void st_parity_verify(
    const device float* x [[buffer(0)]],
    const device float* y [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= n) return;
  // Non-tautological IEEE-754 fused FMA chain over full-23-bit mantissa inputs.
  // Exercises round-to-nearest-even and fused-vs-unfused cancellation; 0-ULP vs CPU std::fmaf.
  float a = x[tid];
  float b = y[tid];
  float c = fma(a, b, 0.31415927f);
  float d = fma(c, -0.71828183f, a);
  float e = fma(d, b, -c);
  out[tid] = fma(e, 1.41421356f, d);
}
)";

static const char* kBf16MSL = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void st_tflops_bf16(
    device bfloat* out [[buffer(0)]],
    constant uint& k_iters [[buffer(1)]],
    const device bfloat* in_seed [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat smem[256];
  if (tid < 256u) {
    smem[tid] = in_seed[(tid + tg) & 255u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_bfloat8x8 a0, b0, a1, b1;
  simdgroup_bfloat8x8 c0 = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));
  simdgroup_bfloat8x8 c1 = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));
  simdgroup_bfloat8x8 c2 = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));
  simdgroup_bfloat8x8 c3 = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.0f));
  simdgroup_load(a0, smem, 8);
  simdgroup_load(b0, smem + 64, 8);
  simdgroup_load(a1, smem + 128, 8);
  simdgroup_load(b1, smem + 192, 8);

  for (uint i = 0; i < k_iters; ++i) {
    simdgroup_multiply_accumulate(c0, a0, b0, c0);
    simdgroup_multiply_accumulate(c1, a0, b1, c1);
    simdgroup_multiply_accumulate(c2, a1, b0, c2);
    simdgroup_multiply_accumulate(c3, a1, b1, c3);
  }
  simdgroup_store(c0, smem, 8);
  simdgroup_store(c1, smem + 64, 8);
  simdgroup_store(c2, smem + 128, 8);
  simdgroup_store(c3, smem + 192, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && tid == 0u) {
    out[tg & 4095u] = smem[0] + smem[64] + smem[128] + smem[192];
  }
}

struct GroupedGemmArgs {
  uint num_experts;
  uint e_buf;
  uint m_e;
  uint K;
  uint N;
  uint m_total;
};

// Realistic grouped-GEMM occupancy kernel (simdgroup_bfloat8x8, BM=16, BN=32, BK=32).
// Computes Y[e * m_e + r, c] = sum_k X[row_idx[e * m_e + r], k] * W[(e % e_buf), c, k].
kernel void st_grouped_gemm_simd_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device uint* row_idx [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant GroupedGemmArgs& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint e = tg.z;
  const uint m0 = tg.y * 16u;
  const uint n0 = tg.x * 32u;
  if (e >= p.num_experts || m0 >= p.m_e || n0 >= p.N) return;

  const uint eb = e % p.e_buf;
  const device bfloat* We = W + (ulong(eb) * ulong(p.N) + ulong(n0)) * ulong(p.K);
  const uint base_row = e * p.m_e + m0;
  const uint valid_m = min(16u, p.m_e - m0);

  threadgroup bfloat Xs[16 * 32];
  threadgroup bfloat Ws[32 * 32];
  threadgroup float Cs[16 * 32];
  threadgroup uint s_ridx[16];

  if (tid < 16u) {
    s_ridx[tid] = (tid < valid_m) ? row_idx[base_row + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg >> 1;  // 0..1 (8 rows each)
  const uint sg_n = sg & 1u;  // 0..1 (16 cols each)

  simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
    // Load Xs[16, 32] (512 elements across 128 threads = 4 elements/thread)
    const uint xr = tid >> 3;        // 0..15
    const uint xc = (tid & 7u) * 4u; // 0,4,..,28
    if (xr < valid_m) {
      const device bfloat* xp = X + ulong(s_ridx[xr]) * ulong(p.K) + k0 + xc;
      Xs[xr * 32u + xc + 0u] = xp[0];
      Xs[xr * 32u + xc + 1u] = xp[1];
      Xs[xr * 32u + xc + 2u] = xp[2];
      Xs[xr * 32u + xc + 3u] = xp[3];
    } else {
      Xs[xr * 32u + xc + 0u] = bfloat(0.0f);
      Xs[xr * 32u + xc + 1u] = bfloat(0.0f);
      Xs[xr * 32u + xc + 2u] = bfloat(0.0f);
      Xs[xr * 32u + xc + 3u] = bfloat(0.0f);
    }

    // Load Ws transposed into [K=32, N=32] (1024 elements across 128 threads = 8 elements/thread)
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint idx = pass * 128u + tid;
      const uint wn = idx >> 3;        // 0..31
      const uint wk = (idx & 7u) * 4u; // 0,4,..,28
      const device bfloat* wp = We + ulong(wn) * ulong(p.K) + k0 + wk;
      Ws[(wk + 0u) * 32u + wn] = wp[0];
      Ws[(wk + 1u) * 32u + wn] = wp[1];
      Ws[(wk + 2u) * 32u + wn] = wp[2];
      Ws[(wk + 3u) * 32u + wn] = wp[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_bfloat8x8 a, b0, b1;
      simdgroup_load(a, Xs + sg_m * 8u * 32u + kk, 32);
      simdgroup_load(b0, Ws + kk * 32u + sg_n * 16u + 0u, 32);
      simdgroup_load(b1, Ws + kk * 32u + sg_n * 16u + 8u, 32);
      simdgroup_multiply_accumulate(c0, a, b0, c0);
      simdgroup_multiply_accumulate(c1, a, b1, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(c0, Cs + sg_m * 8u * 32u + sg_n * 16u + 0u, 32);
  simdgroup_store(c1, Cs + sg_m * 8u * 32u + sg_n * 16u + 8u, 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < valid_m * 32u; i += 128u) {
    const uint r = i >> 5;
    const uint c = i & 31u;
    Y[ulong(base_row + r) * ulong(p.N) + n0 + c] = bfloat(Cs[r * 32u + c]);
  }
}
)";

static const char* kNaxMSL = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define FT_UNROLL _Pragma("clang loop unroll(full)")

inline short2 ft_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
inline void ft_nax_tflops_impl(
    device float* out,
    uint k_iters,
    const device T* in_seed,
    threadgroup T* smem,
    threadgroup float* tg_sum,
    uint tid,
    uint sg,
    uint lane,
    uint tg) {
  for (uint i = tid; i < 512u; i += 128u) {
    smem[i] = in_seed[(i + tg) & 255u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b0 = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto b1 = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  auto c1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b1)>, float>();
  auto c2 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  auto c3 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a1)>, metal::remove_addrspace_t<decltype(b1)>, float>();

  FT_UNROLL
  for (short e = 0; e < 8; ++e) {
    a0[e] = smem[(lane * 8u + uint(e)) & 255u];
    a1[e] = smem[(lane * 8u + uint(e) + 128u) & 255u];
  }
  FT_UNROLL
  for (short e = 0; e < 16; ++e) {
    b0[e] = smem[(lane * 8u + uint(e) + 64u) & 255u];
    b1[e] = smem[(lane * 8u + uint(e) + 192u) & 255u];
    c0[e] = 0.0f;
    c1[e] = 0.0f;
    c2[e] = 0.0f;
    c3[e] = 0.0f;
  }

#pragma clang loop unroll(disable)
  for (uint i = 0; i < k_iters; ++i) {
    op.run(a0, b0, c0);
    op.run(a0, b1, c1);
    op.run(a1, b0, c2);
    op.run(a1, b1, c3);
  }

  float acc = 0.0f;
  FT_UNROLL
  for (short e = 0; e < 16; ++e) {
    acc += c0[e] * c0[e] + c1[e] * c1[e] + c2[e] * c2[e] + c3[e] * c3[e];
  }
  acc = simd_sum(acc);
  if (lane == 0u) tg_sum[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    out[tg & 4095u] = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
  }
}

kernel void st_tflops_nax_fp16(
    device float* out [[buffer(0)]],
    constant uint& k_iters [[buffer(1)]],
    const device half* in_seed [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup half smem[512];
  threadgroup float tg_sum[4];
  ft_nax_tflops_impl<half>(out, k_iters, in_seed, smem, tg_sum, tid, sg, lane, tg);
}

kernel void st_tflops_nax_bf16(
    device float* out [[buffer(0)]],
    constant uint& k_iters [[buffer(1)]],
    const device bfloat* in_seed [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat smem[512];
  threadgroup float tg_sum[4];
  ft_nax_tflops_impl<bfloat>(out, k_iters, in_seed, smem, tg_sum, tid, sg, lane, tg);
}

struct GroupedGemmArgs {
  uint num_experts;
  uint e_buf;
  uint m_e;
  uint K;
  uint N;
  uint m_total;
};

// Metal 4 NAX grouped-GEMM occupancy kernel (BM=16, BN=128 for small m_e; BM=32, BN=64 for m_e>=32).
// Uses 16x32x16 TB=true matmul2d directly against row-major W[E_buf, N, K].
template <uint BM, uint BN, uint SG_M, uint SG_N>
inline void ft_grouped_gemm_nax_impl(
    const device bfloat* X,
    const device bfloat* W,
    const device uint* row_idx,
    device bfloat* Y,
    constant GroupedGemmArgs& p,
    threadgroup bfloat* Xs,
    threadgroup uint* s_ridx,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg) {
  const uint e = tg.z;
  const uint m0 = tg.y * BM;
  const uint n0 = tg.x * BN;
  if (e >= p.num_experts || m0 >= p.m_e || n0 >= p.N) return;

  const uint eb = e % p.e_buf;
  const device bfloat* We = W + (ulong(eb) * ulong(p.N) + ulong(n0)) * ulong(p.K);
  const uint base_row = e * p.m_e + m0;
  const uint valid_m = min(BM, p.m_e - m0);

  if (tid < BM) {
    s_ridx[tid] = (tid < valid_m) ? row_idx[base_row + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = sg / SG_N;
  const uint sg_n = sg % SG_N;
  const short2 home = ft_nax_home(ushort(lane));

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  FT_UNROLL
  for (short i = 0; i < 16; ++i) {
    acc[i] = 0.0f;
  }

  for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
    // Stage Xs[BM, 32] into threadgroup memory
    for (uint idx = tid; idx < BM * 8u; idx += 128u) {
      const uint xr = idx >> 3;
      const uint xc = (idx & 7u) * 4u;
      if (xr < valid_m) {
        const device bfloat* xp = X + ulong(s_ridx[xr]) * ulong(p.K) + k0 + xc;
        Xs[xr * 32u + xc + 0u] = xp[0];
        Xs[xr * 32u + xc + 1u] = xp[1];
        Xs[xr * 32u + xc + 2u] = xp[2];
        Xs[xr * 32u + xc + 3u] = xp[3];
      } else {
        Xs[xr * 32u + xc + 0u] = bfloat(0.0f);
        Xs[xr * 32u + xc + 1u] = bfloat(0.0f);
        Xs[xr * 32u + xc + 2u] = bfloat(0.0f);
        Xs[xr * 32u + xc + 3u] = bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FT_UNROLL
    for (uint kk = 0u; kk < 32u; kk += 16u) {
      const threadgroup bfloat* xp = Xs + (sg_m * 16u + uint(home.y)) * 32u + kk + uint(home.x);
      FT_UNROLL
      for (short i = 0; i < 8; ++i) {
        left[i] = xp[(i >> 2) * 8u * 32u + (i & 3)];
      }
      const device bfloat* wp0 = We + ulong(sg_n * 32u + uint(home.y)) * ulong(p.K) + k0 + kk + uint(home.x);
      const device bfloat* wp1 = We + ulong(sg_n * 32u + 16u + uint(home.y)) * ulong(p.K) + k0 + kk + uint(home.x);
      FT_UNROLL
      for (short i = 0; i < 8; ++i) {
        const ulong off = ulong((i >> 2) * 8) * ulong(p.K) + ulong(i & 3);
        right[i] = wp0[off];
        right[8 + i] = wp1[off];
      }
      op.run(left, right, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write out valid rows directly from cooperative accumulator
  FT_UNROLL
  for (short i = 0; i < 8; ++i) {
    const uint rr = sg_m * 16u + uint(home.y) + uint((i >> 2) * 8);
    const uint cc0 = n0 + sg_n * 32u + uint(home.x) + uint(i & 3);
    const uint cc1 = cc0 + 16u;
    if (rr < valid_m) {
      Y[ulong(base_row + rr) * ulong(p.N) + cc0] = bfloat(acc[i]);
      Y[ulong(base_row + rr) * ulong(p.N) + cc1] = bfloat(acc[8 + i]);
    }
  }
}

kernel void st_grouped_gemm_nax_bf16_m16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device uint* row_idx [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant GroupedGemmArgs& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat Xs[16u * 32u];
  threadgroup uint s_ridx[16u];
  ft_grouped_gemm_nax_impl<16u, 128u, 1u, 4u>(X, W, row_idx, Y, p, Xs, s_ridx, tid, sg, lane, tg);
}

kernel void st_grouped_gemm_nax_bf16_m32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device uint* row_idx [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant GroupedGemmArgs& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat Xs[32u * 32u];
  threadgroup uint s_ridx[32u];
  ft_grouped_gemm_nax_impl<32u, 64u, 2u, 2u>(X, W, row_idx, Y, p, Xs, s_ridx, tid, sg, lane, tg);
}
)MSL";

float make_non_dyadic_f32(uint32_t seed) {
  uint32_t h = seed * 0x9e3779b9u + 0x7f4a7c15u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  uint32_t sign = h & 0x80000000u;
  uint32_t exp = 123u + ((h >> 23) & 7u);      // magnitudes in [2^-4, 2^4)
  uint32_t mant = (h & 0x7fffffu) | 0x10101u;  // full 23-bit mantissa populated
  uint32_t bits = sign | (exp << 23) | mant;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t float_to_fp16_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = (bits >> 13) & 0x3ffu;
  if (exp <= 0) return sign;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant));
}

uint16_t float_to_bf16_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

std::string json_escape(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    switch (c) {
      case '"': oss << "\\\""; break;
      case '\\': oss << "\\\\"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        if (c < 0x20) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
        } else {
          oss << char(c);
        }
    }
  }
  return oss.str();
}

std::string sha256_hex(const void* data, size_t len) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data, static_cast<CC_LONG>(len), digest);
  std::ostringstream oss;
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    oss << std::hex << std::setw(2) << std::setfill('0') << int(digest[i]);
  }
  return oss.str();
}

double compute_median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t mid = v.size() / 2;
  return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

double compute_cv_pct(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  double sum = 0.0;
  for (double x : v) sum += x;
  double mean = sum / double(v.size());
  if (mean <= 0.0) return 0.0;
  double sq = 0.0;
  for (double x : v) {
    double d = x - mean;
    sq += d * d;
  }
  double sd = std::sqrt(sq / double(v.size() - 1));
  return 100.0 * sd / mean;
}

id<MTLComputePipelineState> build_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  NSError* err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) return nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  return pso;
}

void enqueue_keep_hot(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    id<MTLBuffer> buf,
    id<MTLEvent> ev,
    uint64_t& seq,
    uint32_t groups,
    uint32_t iters) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (seq > 0) [cb encodeWaitForEvent:ev value:seq];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&iters length:sizeof(iters) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    ++seq;
    [cb encodeSignalEvent:ev value:seq];
    [cb commit];
  }
}

double measure_compute_tflops(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    id<MTLComputePipelineState> kh_pipe,
    id<MTLBuffer> kh_buf,
    id<MTLBuffer> out_buf,
    id<MTLBuffer> in_buf,
    id<MTLEvent> ev,
    uint64_t& seq,
    uint32_t kh_groups,
    uint32_t kh_pulse_iters,
    uint32_t groups,
    uint32_t threads_per_tg,
    uint32_t k_iters,
    double flops_per_iter_per_tg,
    int samples) {
  std::memset([out_buf contents], 0, [out_buf length]);
  std::vector<double> tflops_samples;
  tflops_samples.reserve(samples);
  // Warmup 3 dispatches
  for (int w = 0; w < 3; ++w) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (seq > 0) [cb encodeWaitForEvent:ev value:seq];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:out_buf offset:0 atIndex:0];
      [enc setBytes:&k_iters length:sizeof(k_iters) atIndex:1];
      [enc setBuffer:in_buf offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
      [enc endEncoding];
      ++seq;
      [cb encodeSignalEvent:ev value:seq];
      [cb commit];
      [cb waitUntilCompleted];
    }
  }
  const double total_flops = double(groups) * double(k_iters) * flops_per_iter_per_tg;
  for (int s = 0; s < samples; ++s) {
    enqueue_keep_hot(queue, kh_pipe, kh_buf, ev, seq, kh_groups, kh_pulse_iters);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (seq > 0) [cb encodeWaitForEvent:ev value:seq];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:out_buf offset:0 atIndex:0];
      [enc setBytes:&k_iters length:sizeof(k_iters) atIndex:1];
      [enc setBuffer:in_buf offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(threads_per_tg, 1, 1)];
      [enc endEncoding];
      ++seq;
      [cb encodeSignalEvent:ev value:seq];
      [cb commit];
      [cb waitUntilCompleted];
      double dt = [cb GPUEndTime] - [cb GPUStartTime];
      if (dt > 0.0) {
        tflops_samples.push_back(total_flops / (dt * 1e12));
      }
    }
  }
  return compute_median(tflops_samples);
}

uint64_t fnv1a_nonzero_check(const void* data, size_t nbytes, bool* out_any_nonzero) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  bool any_nz = false;
  for (size_t i = 0; i < nbytes; ++i) {
    if (p[i] != 0u) any_nz = true;
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  if (out_any_nonzero) *out_any_nonzero = any_nz;
  return h;
}

struct GroupedGemmArgsHost {
  uint32_t num_experts;
  uint32_t e_buf;
  uint32_t m_e;
  uint32_t K;
  uint32_t N;
  uint32_t m_total;
};

uint32_t detect_apple_gpu_generation(id<MTLDevice> dev) {
  if (![dev respondsToSelector:@selector(architecture)]) return 0u;
  id arch = [dev performSelector:@selector(architecture)];
  if (!arch || ![arch respondsToSelector:@selector(name)]) return 0u;
  NSString* ns = [arch performSelector:@selector(name)];
  if (!ns) return 0u;
  std::string s = [ns UTF8String];
  // Parse applegpu_g<N> (M1=13, M2=14, M3=15, M4=16, M5=17)
  const std::string prefix = "applegpu_g";
  size_t pos = s.find(prefix);
  if (pos == std::string::npos) return 0u;
  size_t i = pos + prefix.size();
  uint32_t gen = 0u;
  while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
    gen = gen * 10u + uint32_t(s[i] - '0');
    ++i;
  }
  return gen;
}

double measure_grouped_gemm_tflops(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pipe,
    id<MTLComputePipelineState> kh_pipe,
    id<MTLBuffer> kh_buf,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> idx_buf,
    id<MTLBuffer> y_buf,
    id<MTLEvent> ev,
    uint64_t& seq,
    uint32_t kh_groups,
    uint32_t kh_pulse_iters,
    const GroupedGemmArgsHost& args,
    MTLSize grid,
    MTLSize tg,
    int samples) {
  const double total_flops = 2.0 * double(args.num_experts) * double(args.m_e) * double(args.K) * double(args.N);
  std::vector<double> tflops_samples;
  tflops_samples.reserve(samples);

  // Warmup 3 dispatches
  for (int w = 0; w < 3; ++w) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (seq > 0) [cb encodeWaitForEvent:ev value:seq];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:x_buf offset:0 atIndex:0];
      [enc setBuffer:w_buf offset:0 atIndex:1];
      [enc setBuffer:idx_buf offset:0 atIndex:2];
      [enc setBuffer:y_buf offset:0 atIndex:3];
      [enc setBytes:&args length:sizeof(args) atIndex:4];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      ++seq;
      [cb encodeSignalEvent:ev value:seq];
      [cb commit];
      [cb waitUntilCompleted];
    }
  }

  for (int s = 0; s < samples; ++s) {
    enqueue_keep_hot(queue, kh_pipe, kh_buf, ev, seq, kh_groups, kh_pulse_iters);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (seq > 0) [cb encodeWaitForEvent:ev value:seq];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pipe];
      [enc setBuffer:x_buf offset:0 atIndex:0];
      [enc setBuffer:w_buf offset:0 atIndex:1];
      [enc setBuffer:idx_buf offset:0 atIndex:2];
      [enc setBuffer:y_buf offset:0 atIndex:3];
      [enc setBytes:&args length:sizeof(args) atIndex:4];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      ++seq;
      [cb encodeSignalEvent:ev value:seq];
      [cb commit];
      [cb waitUntilCompleted];
      double dt = [cb GPUEndTime] - [cb GPUStartTime];
      if (dt > 0.0) {
        tflops_samples.push_back(total_flops / (dt * 1e12));
      }
    }
  }
  return compute_median(tflops_samples);
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t buffer_mib = 384;
  uint32_t warmup_ms = 700;
  double min_window_ms = 5.0;
  int samples = 11;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--buffer-mib" && i + 1 < argc) {
      buffer_mib = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--warmup-ms" && i + 1 < argc) {
      warmup_ms = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (a == "--min-window-ms" && i + 1 < argc) {
      min_window_ms = std::atof(argv[++i]);
    } else if (a == "--samples" && i + 1 < argc) {
      samples = std::atoi(argv[++i]);
    }
  }
  if (buffer_mib < 64) buffer_mib = 64;
  if (buffer_mib > 480) buffer_mib = 480;  // Strict <= 512 MiB total footprint
  if (warmup_ms < 650) warmup_ms = 650;
  if (min_window_ms < 5.0) min_window_ms = 5.0;
  if (samples < 5) samples = 5;

  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "ERROR: no Metal device found\n");
      return 1;
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!queue) {
      std::fprintf(stderr, "ERROR: failed to create MTLCommandQueue\n");
      return 1;
    }

    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = NO;
#endif
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kProbeMSL]
                                           options:opts
                                             error:&err];
    if (!lib) {
      std::fprintf(stderr, "ERROR: MSL compile failed: %s\n",
                   err ? [[err localizedDescription] UTF8String] : "unknown");
      return 1;
    }

    id<MTLComputePipelineState> p_kh = build_pipe(dev, lib, "st_keep_hot");
    id<MTLComputePipelineState> p_dram = build_pipe(dev, lib, "st_dram_stream");
    id<MTLComputePipelineState> p_fp16 = build_pipe(dev, lib, "st_tflops_fp16");
    id<MTLComputePipelineState> p_int8 = build_pipe(dev, lib, "st_tflops_int8");
    id<MTLComputePipelineState> p_parity = build_pipe(dev, lib, "st_parity_verify");
    if (!p_kh || !p_dram || !p_fp16 || !p_int8 || !p_parity) {
      std::fprintf(stderr, "ERROR: failed to build core Metal pipelines\n");
      return 1;
    }

    // Optional BF16 simdgroup_bfloat8x8 + grouped-GEMM simdgroup pipelines (Metal 3.1+/4)
    id<MTLComputePipelineState> p_bf16 = nil;
    id<MTLComputePipelineState> p_gg_simd_bf16 = nil;
    {
      NSError* berr = nil;
      MTLCompileOptions* bopts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
      if (@available(macOS 14.0, *)) {
        bopts.languageVersion = MTLLanguageVersion3_1;
      }
#endif
      id<MTLLibrary> blib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBf16MSL]
                                              options:bopts
                                                error:&berr];
      if (blib) {
        p_bf16 = build_pipe(dev, blib, "st_tflops_bf16");
        p_gg_simd_bf16 = build_pipe(dev, blib, "st_grouped_gemm_simd_bf16");
      }
    }

    // Optional Metal 4 NAX tensor-unit pipelines (Apple M5 / applegpu_g17+ only; clean fallback on M1-M4).
    const uint32_t gpu_gen = detect_apple_gpu_generation(dev);
    const bool hw_has_nax = (gpu_gen >= 17u) && [dev respondsToSelector:@selector(newMTL4CommandQueue)];
    id<MTLComputePipelineState> p_nax_fp16 = nil;
    id<MTLComputePipelineState> p_nax_bf16 = nil;
    id<MTLComputePipelineState> p_gg_nax_m16 = nil;
    id<MTLComputePipelineState> p_gg_nax_m32 = nil;
    if (hw_has_nax) {
      NSOperatingSystemVersion osver = [[NSProcessInfo processInfo] operatingSystemVersion];
      const uint32_t lv_candidates[2] = {
          (osver.majorVersion >= 27) ? ((4u << 16) | 1u) : ((4u << 16) | 0u),
          ((4u << 16) | 0u),
      };
      id<MTLLibrary> nlib = nil;
      for (int ci = 0; ci < 2 && !nlib; ++ci) {
        if (ci == 1 && lv_candidates[1] == lv_candidates[0]) break;
        NSError* nerr = nil;
        MTLCompileOptions* nopts = [[MTLCompileOptions alloc] init];
        nopts.languageVersion = static_cast<MTLLanguageVersion>(lv_candidates[ci]);
        nlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kNaxMSL]
                                 options:nopts
                                   error:&nerr];
      }
      if (nlib) {
        p_nax_fp16 = build_pipe(dev, nlib, "st_tflops_nax_fp16");
        p_nax_bf16 = build_pipe(dev, nlib, "st_tflops_nax_bf16");
        p_gg_nax_m16 = build_pipe(dev, nlib, "st_grouped_gemm_nax_bf16_m16");
        p_gg_nax_m32 = build_pipe(dev, nlib, "st_grouped_gemm_nax_bf16_m32");
      }
    }
    const bool nax_supported = (p_nax_fp16 != nil && p_nax_bf16 != nil);

    // Allocate 3 equal buffers (total buffer_mib, e.g. 3 x 128 MiB = 384 MiB) so multi-pass
    // sweeps have fine sub-pass granularity while evicting SLC.
    const size_t sub_bytes = (size_t(buffer_mib) * 1024u * 1024u) / 3u;
    const size_t aligned_sub_bytes = (sub_bytes / 16u) * 16u;
    const size_t dram_bytes = aligned_sub_bytes * 3u;
    const uint32_t sub_u4 = static_cast<uint32_t>(aligned_sub_bytes / 16u);
    const uint32_t dram_groups = 4096u;
    const uint32_t kh_groups = 2048u;

    id<MTLBuffer> dram_bufs[3] = {nil, nil, nil};
    for (int k = 0; k < 3; ++k) {
      dram_bufs[k] = [dev newBufferWithLength:aligned_sub_bytes options:MTLResourceStorageModeShared];
      if (!dram_bufs[k]) {
        std::fprintf(stderr, "ERROR: DRAM buffer allocation failed\n");
        return 1;
      }
      uint32_t* p = static_cast<uint32_t*>([dram_bufs[k] contents]);
      const size_t n_u32 = aligned_sub_bytes / sizeof(uint32_t);
      for (size_t i = 0; i < n_u32; ++i) {
        p[i] = static_cast<uint32_t>((i + size_t(k) * 13u) * 2654435761u + 17u);
      }
    }
    const size_t in_fp16_bytes = 256u * sizeof(uint16_t);
    const size_t in_bf16_bytes = 256u * sizeof(uint16_t);
    const size_t in_int8_bytes = 4096u * 4u;  // 4096 char4 vectors = 16 KiB
    id<MTLBuffer> sink_buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> kh_buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
    id<MTLBuffer> in_fp16_buf = [dev newBufferWithLength:in_fp16_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> in_bf16_buf = [dev newBufferWithLength:in_bf16_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> in_int8_buf = [dev newBufferWithLength:in_int8_bytes options:MTLResourceStorageModeShared];
    if (!sink_buf || !kh_buf || !out_buf || !in_fp16_buf || !in_bf16_buf || !in_int8_buf) {
      std::fprintf(stderr, "ERROR: scratch buffer allocation failed\n");
      return 1;
    }

    // Populate runtime device buffers for FP16, BF16, and INT8 compute kernels
    {
      uint16_t* h_fp16 = static_cast<uint16_t*>([in_fp16_buf contents]);
      uint16_t* h_bf16 = static_cast<uint16_t*>([in_bf16_buf contents]);
      for (uint32_t i = 0; i < 256u; ++i) {
        float val = 0.01f * float((i & 15u) + 1u) * ((i & 16u) ? -1.0f : 1.0f);
        h_fp16[i] = float_to_fp16_bits(val);
        h_bf16[i] = float_to_bf16_bits(val);
      }
      int8_t* h_i8 = static_cast<int8_t*>([in_int8_buf contents]);
      uint32_t rng = 0x13579bdfu;
      for (size_t i = 0; i < in_int8_bytes; ++i) {
        rng = rng * 1664525u + 1013904223u;
        int8_t v = static_cast<int8_t>((int((rng >> 24) & 0x7fu) - 64));
        if (v == 0) v = 17;
        h_i8[i] = v;
      }
      std::memset([sink_buf contents], 0, 4096);
    }

    // 1. Run >= 650 ms pure-ALU DVFS warmup FIRST, then calibrate keep-hot rate at hot clocks.
    id<MTLEvent> sync_ev = [dev newEvent];
    uint64_t sync_seq = 0;

    auto run_keep_hot_sync_ms = [&](uint32_t iters) -> double {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (sync_seq > 0) [cb encodeWaitForEvent:sync_ev value:sync_seq];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_kh];
        [enc setBuffer:kh_buf offset:0 atIndex:0];
        [enc setBytes:&iters length:sizeof(iters) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(kh_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        return dt > 0.0 ? dt : 0.0;
      }
    };

    const uint32_t cal_iters = 2000u;
    double warmed_ms = 0.0;
    while (warmed_ms < double(warmup_ms)) {
      double dt = run_keep_hot_sync_ms(cal_iters);
      warmed_ms += (dt > 0.0 ? dt : 1.0);
    }
    std::vector<double> cal_ms_samples;
    for (int i = 0; i < 5; ++i) {
      double dt = run_keep_hot_sync_ms(cal_iters);
      if (dt > 0.001) cal_ms_samples.push_back(dt);
    }
    double med_cal_ms = cal_ms_samples.empty() ? 0.5 : compute_median(cal_ms_samples);
    double iters_per_ms = double(cal_iters) / std::max(med_cal_ms, 0.01);
    auto kh_iters_for_ms = [&](double ms) -> uint32_t {
      double raw = iters_per_ms * ms;
      if (raw < 256.0) raw = 256.0;
      if (raw > 200000.0) raw = 200000.0;
      return static_cast<uint32_t>(raw);
    };
    const uint32_t kh_pulse_iters = kh_iters_for_ms(3.5);

    auto run_dram_cb_ms = [&](int n_subpasses, double kh_ms) -> double {
      if (kh_ms > 0.0) {
        enqueue_keep_hot(queue, p_kh, kh_buf, sync_ev, sync_seq, kh_groups, kh_iters_for_ms(kh_ms));
      }
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (sync_seq > 0) [cb encodeWaitForEvent:sync_ev value:sync_seq];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_dram];
        [enc setBuffer:sink_buf offset:0 atIndex:1];
        [enc setBytes:&sub_u4 length:sizeof(sub_u4) atIndex:2];
        [enc setBytes:&dram_groups length:sizeof(dram_groups) atIndex:3];
        for (int p = 0; p < n_subpasses; ++p) {
          [enc setBuffer:dram_bufs[p % 3] offset:0 atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(dram_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        return dt > 0.0 ? dt : 0.0;
      }
    };

    // 2. Calibrate sub-pass count so window strictly sustains >= min_window_ms (>= 5.0 ms)
    (void)run_dram_cb_ms(6, 3.5);
    double six_sub_ms = run_dram_cb_ms(6, 3.5);
    double one_sub_ms = (six_sub_ms > 0.02) ? (six_sub_ms / 6.0) : 0.2;
    double target_ms = std::max(min_window_ms * 1.04, 5.20);
    int passes = static_cast<int>(std::ceil(target_ms / one_sub_ms));
    if (passes < 3) passes = 3;
    if (passes > 192) passes = 192;

    // 3. Timed DRAM floor measurement (2 warmup CBs + timed CBs, each preceded by 3.5 ms keep-hot).
    (void)run_dram_cb_ms(passes, 3.5);
    double check_ms = run_dram_cb_ms(passes, 3.5);
    if (check_ms > 0.0 && check_ms < min_window_ms * 1.01) {
      passes = std::min(192, static_cast<int>(std::ceil((min_window_ms * 1.04) / (check_ms / double(passes)))));
      (void)run_dram_cb_ms(passes, 3.5);
    }

    std::vector<double> dram_ms_samples;
    std::vector<double> dram_gbps_samples;
    dram_ms_samples.reserve(samples);
    dram_gbps_samples.reserve(samples);
    const double bytes_per_cb = double(aligned_sub_bytes) * double(passes);

    for (int s = 0; s < samples; ++s) {
      double dt_ms = run_dram_cb_ms(passes, 3.5);
      if (dt_ms > 0.0) {
        dram_ms_samples.push_back(dt_ms);
        dram_gbps_samples.push_back(bytes_per_cb / (dt_ms * 1e-3 * 1e9));
      }
    }

    const double dram_window_ms = compute_median(dram_ms_samples);
    const double dram_floor_gbps = compute_median(dram_gbps_samples);
    const double dram_cv_pct = compute_cv_pct(dram_gbps_samples);

    // Fail closed if DRAM probe window < 5.0 ms or DRAM output checksum is zero
    bool dram_nz = false;
    (void)fnv1a_nonzero_check([sink_buf contents], 256u * sizeof(uint32_t), &dram_nz);
    if (dram_window_ms < 5.0 || dram_floor_gbps <= 0.0 || !dram_nz) {
      std::fprintf(stderr,
                   "ERROR: DRAM probe failed closed (window_ms=%.4f < 5.0, gbps=%.4f, sink_nonzero=%d)\n",
                   dram_window_ms, dram_floor_gbps, dram_nz ? 1 : 0);
      return 3;
    }

    // Release DRAM stream buffers before grouped-GEMM allocation to keep peak GPU footprint <= 512 MiB.
    for (int k = 0; k < 3; ++k) {
      dram_bufs[k] = nil;
    }

    // 4. Compute TFLOPS: simdgroup (FP16, BF16), matmul2d NAX (FP16, BF16 on M5+), INT8 + output checksums
    const uint32_t mma_groups = 4096u;
    const uint32_t mma_iters = 512u;
    const double fp16_tflops = measure_compute_tflops(
        queue, p_fp16, p_kh, kh_buf, out_buf, in_fp16_buf, sync_ev, sync_seq,
        kh_groups, kh_pulse_iters, mma_groups, 256u, mma_iters, 32768.0, 9);
    bool fp16_nz = false;
    (void)fnv1a_nonzero_check([out_buf contents], 4096u * sizeof(uint16_t), &fp16_nz);

    bool has_bf16 = (p_bf16 != nil);
    double bf16_tflops = 0.0;
    bool bf16_nz = true;
    if (has_bf16) {
      bf16_tflops = measure_compute_tflops(
          queue, p_bf16, p_kh, kh_buf, out_buf, in_bf16_buf, sync_ev, sync_seq,
          kh_groups, kh_pulse_iters, mma_groups, 256u, mma_iters, 32768.0, 9);
      (void)fnv1a_nonzero_check([out_buf contents], 4096u * sizeof(uint16_t), &bf16_nz);
    }

    double nax_fp16_tflops = 0.0;
    double nax_bf16_tflops = 0.0;
    bool nax_fp16_nz = true;
    bool nax_bf16_nz = true;
    if (nax_supported) {
      // 4 simdgroups/TG * 4 ops/sg * (2 * 16 * 32 * 16) = 262,144 FLOPs/iter/TG
      const uint32_t nax_groups = 4096u;
      const uint32_t nax_iters = 512u;
      nax_fp16_tflops = measure_compute_tflops(
          queue, p_nax_fp16, p_kh, kh_buf, out_buf, in_fp16_buf, sync_ev, sync_seq,
          kh_groups, kh_pulse_iters, nax_groups, 128u, nax_iters, 262144.0, 9);
      (void)fnv1a_nonzero_check([out_buf contents], 4096u * sizeof(float), &nax_fp16_nz);

      nax_bf16_tflops = measure_compute_tflops(
          queue, p_nax_bf16, p_kh, kh_buf, out_buf, in_bf16_buf, sync_ev, sync_seq,
          kh_groups, kh_pulse_iters, nax_groups, 128u, nax_iters, 262144.0, 9);
      (void)fnv1a_nonzero_check([out_buf contents], 4096u * sizeof(float), &nax_bf16_nz);
    }

    // INT8: 4 dot4s per thread = 16 MACs = 32 ops/iter/thread * 256 threads = 8192 ops/iter/tg.
    const double int8_tflops = measure_compute_tflops(
        queue, p_int8, p_kh, kh_buf, out_buf, in_int8_buf, sync_ev, sync_seq,
        kh_groups, kh_pulse_iters, 4096u, 256u, 512u, 8192.0, 9);
    bool int8_nz = false;
    (void)fnv1a_nonzero_check([out_buf contents], 4096u * sizeof(int32_t), &int8_nz);

    const bool kernel_outputs_ok = dram_nz && fp16_nz && bf16_nz && nax_fp16_nz && nax_bf16_nz && int8_nz;
    if (!kernel_outputs_ok) {
      std::fprintf(stderr,
                   "ERROR: timed compute kernel output checksum verification failed (fp16=%d bf16=%d nax_fp16=%d nax_bf16=%d int8=%d)\n",
                   fp16_nz ? 1 : 0, bf16_nz ? 1 : 0, nax_fp16_nz ? 1 : 0, nax_bf16_nz ? 1 : 0, int8_nz ? 1 : 0);
      return 4;
    }

    // 4b. Grouped-GEMM occupancy probe (moe_256e_h2048_i512: E=256, topk=8, hidden=2048, inter=512, M_total=128/512/2048)
    const uint32_t gg_experts = 256u;
    const uint32_t gg_topk = 8u;
    const uint32_t gg_K = 2048u;
    const uint32_t gg_N = 512u;
    const uint32_t gg_m_points[3] = {128u, 512u, 2048u};
    const size_t gg_expert_bytes = size_t(gg_N) * size_t(gg_K) * sizeof(uint16_t);  // 2 MiB/expert
    uint32_t gg_e_buf = static_cast<uint32_t>((size_t(buffer_mib) * 1024u * 1024u) / gg_expert_bytes);
    if (gg_e_buf > gg_experts) gg_e_buf = gg_experts;
    if (gg_e_buf < 16u) gg_e_buf = 16u;

    double gg_simd_tflops[3] = {0.0, 0.0, 0.0};
    double gg_nax_tflops[3] = {0.0, 0.0, 0.0};
    bool has_gg_probe = (p_gg_simd_bf16 != nil);
    bool has_gg_nax = nax_supported && (p_gg_nax_m16 != nil) && (p_gg_nax_m32 != nil);
    size_t gg_alloc_bytes = 0u;
    if (has_gg_probe) {
      const size_t w_bytes = size_t(gg_e_buf) * gg_expert_bytes;
      const size_t x_bytes = size_t(2048u) * size_t(gg_K) * sizeof(uint16_t);       // 8 MiB
      const size_t y_bytes = size_t(2048u) * size_t(gg_topk) * size_t(gg_N) * sizeof(uint16_t);  // 16 MiB
      const size_t idx_bytes = size_t(2048u) * size_t(gg_topk) * sizeof(uint32_t);  // 64 KiB
      gg_alloc_bytes = w_bytes + x_bytes + y_bytes + idx_bytes;

      id<MTLBuffer> gg_w = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> gg_x = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> gg_y = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> gg_idx = [dev newBufferWithLength:idx_bytes options:MTLResourceStorageModeShared];
      if (!gg_w || !gg_x || !gg_y || !gg_idx) {
        std::fprintf(stderr, "ERROR: grouped-GEMM buffer allocation failed\n");
        return 1;
      }
      // Populate deterministic non-zero BF16 weights and activations
      uint16_t* wp = static_cast<uint16_t*>([gg_w contents]);
      const size_t w_n16 = w_bytes / sizeof(uint16_t);
      const uint16_t lut16[8] = {
          float_to_bf16_bits(0.03125f), float_to_bf16_bits(-0.0234375f),
          float_to_bf16_bits(0.015625f), float_to_bf16_bits(-0.0390625f),
          float_to_bf16_bits(0.02734375f), float_to_bf16_bits(-0.01953125f),
          float_to_bf16_bits(0.046875f), float_to_bf16_bits(-0.01171875f),
      };
      for (size_t i = 0; i < w_n16; ++i) {
        wp[i] = lut16[(i * 11u + (i >> 10)) & 7u];
      }
      uint16_t* xp = static_cast<uint16_t*>([gg_x contents]);
      const size_t x_n16 = x_bytes / sizeof(uint16_t);
      for (size_t i = 0; i < x_n16; ++i) {
        xp[i] = lut16[(i * 5u + 3u) & 7u];
      }

      for (int pi = 0; pi < 3; ++pi) {
        const uint32_t m_total = gg_m_points[pi];
        const uint32_t m_e = (m_total * gg_topk) / gg_experts;  // 4, 16, 64
        uint32_t* ridx = static_cast<uint32_t*>([gg_idx contents]);
        for (uint32_t e = 0; e < gg_experts; ++e) {
          for (uint32_t r = 0; r < m_e; ++r) {
            ridx[e * m_e + r] = (e * 37u + r * 13u) % m_total;
          }
        }
        const GroupedGemmArgsHost gargs = {gg_experts, gg_e_buf, m_e, gg_K, gg_N, m_total};
        const size_t active_y_bytes = size_t(gg_experts) * size_t(m_e) * size_t(gg_N) * sizeof(uint16_t);

        std::memset([gg_y contents], 0, active_y_bytes);
        MTLSize simd_grid = MTLSizeMake((gg_N + 31u) / 32u, (m_e + 15u) / 16u, gg_experts);
        gg_simd_tflops[pi] = measure_grouped_gemm_tflops(
            queue, p_gg_simd_bf16, p_kh, kh_buf, gg_x, gg_w, gg_idx, gg_y,
            sync_ev, sync_seq, kh_groups, kh_pulse_iters, gargs,
            simd_grid, MTLSizeMake(128u, 1u, 1u), 9);
        bool ggs_nz = false;
        (void)fnv1a_nonzero_check([gg_y contents], std::min<size_t>(active_y_bytes, 65536u), &ggs_nz);
        if (!ggs_nz || gg_simd_tflops[pi] <= 0.0) {
          std::fprintf(stderr, "ERROR: grouped-GEMM simdgroup probe failed at M_total=%u\n", m_total);
          return 4;
        }

        if (has_gg_nax) {
          std::memset([gg_y contents], 0, active_y_bytes);
          id<MTLComputePipelineState> nax_pipe = (m_e >= 32u) ? p_gg_nax_m32 : p_gg_nax_m16;
          MTLSize nax_grid = (m_e >= 32u)
              ? MTLSizeMake((gg_N + 63u) / 64u, (m_e + 31u) / 32u, gg_experts)
              : MTLSizeMake((gg_N + 127u) / 128u, (m_e + 15u) / 16u, gg_experts);
          gg_nax_tflops[pi] = measure_grouped_gemm_tflops(
              queue, nax_pipe, p_kh, kh_buf, gg_x, gg_w, gg_idx, gg_y,
              sync_ev, sync_seq, kh_groups, kh_pulse_iters, gargs,
              nax_grid, MTLSizeMake(128u, 1u, 1u), 9);
          bool ggn_nz = false;
          (void)fnv1a_nonzero_check([gg_y contents], std::min<size_t>(active_y_bytes, 65536u), &ggn_nz);
          if (!ggn_nz || gg_nax_tflops[pi] <= 0.0) {
            std::fprintf(stderr, "ERROR: grouped-GEMM NAX probe failed at M_total=%u\n", m_total);
            return 4;
          }
        }
      }
      gg_w = nil;
      gg_x = nil;
      gg_y = nil;
      gg_idx = nil;
    }

    // 5. Non-tautological 0-ULP IEEE-754 FMA parity verification + SHA-256 digest
    const uint32_t parity_n = 65536u;
    const size_t parity_bytes = size_t(parity_n) * sizeof(float);
    id<MTLBuffer> px_buf = [dev newBufferWithLength:parity_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> py_buf = [dev newBufferWithLength:parity_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> po_buf = [dev newBufferWithLength:parity_bytes options:MTLResourceStorageModeShared];
    if (!px_buf || !py_buf || !po_buf) {
      std::fprintf(stderr, "ERROR: parity buffer allocation failed\n");
      return 1;
    }
    float* px = static_cast<float*>([px_buf contents]);
    float* py = static_cast<float*>([py_buf contents]);
    std::vector<float> ref_out(parity_n, 0.0f);
    uint32_t rounding_divergences = 0;
    for (uint32_t i = 0; i < parity_n; ++i) {
      float a = make_non_dyadic_f32(i * 2u + 1u);
      float b = make_non_dyadic_f32(i * 2u + 2u);
      px[i] = a;
      py[i] = b;
      float c = std::fmaf(a, b, 0.31415927f);
      float d = std::fmaf(c, -0.71828183f, a);
      float e = std::fmaf(d, b, -c);
      ref_out[i] = std::fmaf(e, 1.41421356f, d);
      // Confirm inputs genuinely exercise fused rounding (prevent FP contraction via volatile products)
      volatile float ab = a * b;
      float cu = ab + 0.31415927f;
      volatile float cm = cu * -0.71828183f;
      float du = cm + a;
      volatile float dm = du * b;
      float eu = dm - cu;
      volatile float em = eu * 1.41421356f;
      float ru = em + du;
      if (std::memcmp(&ref_out[i], &ru, sizeof(float)) != 0) {
        rounding_divergences++;
      }
    }
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_parity];
      [enc setBuffer:px_buf offset:0 atIndex:0];
      [enc setBuffer:py_buf offset:0 atIndex:1];
      [enc setBuffer:po_buf offset:0 atIndex:2];
      [enc setBytes:&parity_n length:sizeof(parity_n) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((parity_n + 255u) / 256u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }
    const float* gpu_out = static_cast<const float*>([po_buf contents]);
    bool parity_ok = (rounding_divergences > 1000u) &&
                     (std::memcmp(gpu_out, ref_out.data(), parity_bytes) == 0);
    std::string parity_sha = sha256_hex(gpu_out, parity_bytes);

    const size_t base_scratch_bytes =
        4096u + 4096u + 65536u + in_fp16_bytes + in_bf16_bytes + in_int8_bytes + 3u * parity_bytes;
    const size_t peak_phase_bytes = std::max(dram_bytes, gg_alloc_bytes) + base_scratch_bytes;
    const double total_footprint_mib = double(peak_phase_bytes) / (1024.0 * 1024.0);
    std::string dev_name = [[dev name] UTF8String];

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n";
    std::cout << "  \"ok\": true,\n";
    std::cout << "  \"backend\": \"metal\",\n";
    std::cout << "  \"device_name\": \"" << json_escape(dev_name) << "\",\n";
    std::cout << "  \"ceilings\": {\n";
    std::cout << "    \"dram_floor_GB_s\": " << dram_floor_gbps << ",\n";
    std::cout << "    \"dram_probe_window_ms\": " << dram_window_ms << ",\n";
    std::cout << "    \"dram_probe_buffer_mib\": " << buffer_mib << ",\n";
    std::cout << "    \"dram_probe_passes\": " << passes << ",\n";
    std::cout << "    \"fp16_tflops\": " << fp16_tflops << ",\n";
    if (has_bf16) {
      std::cout << "    \"bf16_tflops\": " << bf16_tflops << ",\n";
    } else {
      std::cout << "    \"bf16_tflops\": null,\n";
    }
    std::cout << "    \"fp8_tflops\": null,\n";
    std::cout << "    \"fp4_tflops\": null,\n";
    std::cout << "    \"int8_tflops\": " << int8_tflops << ",\n";
    std::cout << "    \"tflops_by_path\": {\n";
    std::cout << "      \"nax_supported\": " << (nax_supported ? "true" : "false") << ",\n";
    std::cout << "      \"simdgroup\": {\n";
    std::cout << "        \"fp16\": " << fp16_tflops << ",\n";
    if (has_bf16) {
      std::cout << "        \"bf16\": " << bf16_tflops << "\n";
    } else {
      std::cout << "        \"bf16\": null\n";
    }
    std::cout << "      },\n";
    if (nax_supported) {
      std::cout << "      \"matmul2d_nax\": {\n";
      std::cout << "        \"fp16\": " << nax_fp16_tflops << ",\n";
      std::cout << "        \"bf16\": " << nax_bf16_tflops << "\n";
      std::cout << "      }\n";
    } else {
      std::cout << "      \"matmul2d_nax\": null\n";
    }
    if (has_gg_probe) {
      std::cout << "    },\n";
      std::cout << "    \"grouped_gemm_occupancy\": {\n";
      std::cout << "      \"shape\": {\n";
      std::cout << "        \"num_experts\": " << gg_experts << ",\n";
      std::cout << "        \"topk\": " << gg_topk << ",\n";
      std::cout << "        \"hidden\": " << gg_K << ",\n";
      std::cout << "        \"inter\": " << gg_N << ",\n";
      std::cout << "        \"dtype\": \"bf16\",\n";
      std::cout << "        \"weight_pool_experts\": " << gg_e_buf << "\n";
      std::cout << "      },\n";
      std::cout << "      \"points\": {\n";
      for (int pi = 0; pi < 3; ++pi) {
        const uint32_t m_total = gg_m_points[pi];
        const double rpe = double(m_total * gg_topk) / double(gg_experts);
        const double active_tf = has_gg_nax ? gg_nax_tflops[pi] : gg_simd_tflops[pi];
        std::cout << "        \"m_" << m_total << "\": {\n";
        std::cout << "          \"m_total\": " << m_total << ",\n";
        std::cout << "          \"rows_per_expert\": " << rpe << ",\n";
        std::cout << "          \"simdgroup_tflops\": " << gg_simd_tflops[pi] << ",\n";
        if (has_gg_nax) {
          std::cout << "          \"matmul2d_nax_tflops\": " << gg_nax_tflops[pi] << ",\n";
        } else {
          std::cout << "          \"matmul2d_nax_tflops\": null,\n";
        }
        std::cout << "          \"active_tflops\": " << active_tf << "\n";
        std::cout << "        }" << (pi < 2 ? "," : "") << "\n";
      }
      std::cout << "      }\n";
      std::cout << "    }\n";
    } else {
      std::cout << "    }\n";
    }
    std::cout << "  },\n";
    std::cout << "  \"verification\": {\n";
    std::cout << "    \"parity_0ulp_ok\": " << (parity_ok ? "true" : "false") << ",\n";
    std::cout << "    \"parity_0ulp_sha256\": \"" << parity_sha << "\",\n";
    std::cout << "    \"probe_footprint_mib\": " << total_footprint_mib << ",\n";
    std::cout << "    \"warmup_ms\": " << static_cast<int>(std::round(warmed_ms)) << ",\n";
    std::cout << "    \"cv_pct\": " << dram_cv_pct << "\n";
    std::cout << "  }\n";
    std::cout << "}\n";
    return parity_ok ? 0 : 2;
  }
}
