// SPDX-License-Identifier: Apache-2.0
// Standalone HybridAFD CUDA MoE glue kernels (Rule R-B clean: plain typed device pointers & dims only).
#include <cuda_bf16.h>
#include <stdint.h>

namespace {
__device__ __forceinline__ float afd_bf(const __nv_bfloat16 x) { return __bfloat162float(x); }
}

extern "C" __global__ void __launch_bounds__(256) tf_mm3_afd_pack_partial(
    const __nv_bfloat16* __restrict__ Y_ROUTED,
    const float* __restrict__ SY,
    float* __restrict__ OUT,
    int rows,
    int hidden) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= hidden || r >= rows) return;
  OUT[((size_t)r * 2) * hidden + i] = Y_ROUTED ? afd_bf(Y_ROUTED[(size_t)r * hidden + i]) : 0.0f;
  OUT[((size_t)r * 2 + 1) * hidden + i] = SY[(size_t)r * hidden + i];
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_pack_route(
    const int* __restrict__ pi,
    const float* __restrict__ wi,
    uint32_t* __restrict__ io,
    float* __restrict__ wo,
    int rows,
    int topk) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * topk) return;
  const int src = (idx / topk) * (topk + 1) + (idx % topk);
  io[idx] = static_cast<uint32_t>(pi[src]);
  wo[idx] = wi[src];
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_src_rows(
    int* __restrict__ src,
    int rows,
    int topk) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * topk) src[idx] = idx / topk;
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_combine_routed_f32(
    const float* __restrict__ y_f32,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int topk,
    int dims) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  for (int d = blockIdx.y * 256 + threadIdx.x; d < dims; d += gridDim.y * 256) {
    float acc = 0.0f;
    for (int k = 0; k < topk; ++k) {
      acc = __fmaf_rn(wts[r * (topk + 1) + k], y_f32[(r * topk + k) * dims + d], acc);
    }
    out[r * dims + d] = __float2bfloat16_rn(acc);
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_afd_add_shared(
    const __nv_bfloat16* __restrict__ yr,
    const __nv_bfloat16* __restrict__ ys,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int topk,
    int dims) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const float sw = wts[r * (topk + 1) + topk];
  for (int d = blockIdx.y * 256 + threadIdx.x; d < dims; d += gridDim.y * 256) {
    const int64_t idx = r * dims + d;
    out[idx] = __float2bfloat16_rn(__fmaf_rn(sw, afd_bf(ys[idx]), afd_bf(yr[idx])));
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_super_relu2_bf16(
    __nv_bfloat16* __restrict__ X,
    int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float v = afd_bf(X[i]);
    const float r = v > 0.0f ? v : 0.0f;
    X[i] = __float2bfloat16_rn(__fmul_rn(r, r));
  }
}

// General-GQA bidirectional sliding-window attention for MiniMax-M3 Qwen3DSparkModel (D=128).
// Q [rows, hq, 128], KC/VC [cap, hk, 128], O [rows, hq, 128], keys in [lo, hi] inclusive.
// Grid: (hq, rows, 1), Block: (32, 1, 1) — one warp per (row, q_head), 4 elements per lane.
extern "C" __global__ void __launch_bounds__(32) tf_mm3_dspark_attn(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    __nv_bfloat16* __restrict__ O,
    int rows,
    int hq,
    int hk,
    int lo,
    int hi,
    float scale) {
  const int qh = blockIdx.x;
  const int row = blockIdx.y;
  const int lane = threadIdx.x;
  if (qh >= hq || row >= rows || hk <= 0 || hq < hk) return;
  const int gqa = hq / hk;
  const int kvh = qh / gqa;
  const int d0 = lane * 4;

  const __nv_bfloat16* q_ptr = Q + ((size_t)row * hq + qh) * 128 + d0;
  const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr);
  const __nv_bfloat162 q01 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.x);
  const __nv_bfloat162 q23 = *reinterpret_cast<const __nv_bfloat162*>(&q_raw.y);
  const float q0 = __bfloat162float(q01.x);
  const float q1 = __bfloat162float(q01.y);
  const float q2 = __bfloat162float(q23.x);
  const float q3 = __bfloat162float(q23.y);

  float m = -1e38f;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  bool has_any = false;

  for (int k = lo; k <= hi; ++k) {
    const size_t kv_off = ((size_t)k * hk + kvh) * 128 + d0;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(KC + kv_off);
    const __nv_bfloat162 k01 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.x);
    const __nv_bfloat162 k23 = *reinterpret_cast<const __nv_bfloat162*>(&k_raw.y);
    float dot = q0 * __bfloat162float(k01.x) + q1 * __bfloat162float(k01.y)
              + q2 * __bfloat162float(k23.x) + q3 * __bfloat162float(k23.y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    const float sc = dot * scale;
    const float m_new = has_any ? fmaxf(m, sc) : sc;
    const float alpha = has_any ? expf(m - m_new) : 0.0f;
    const float p = expf(sc - m_new);
    l = l * alpha + p;
    m = m_new;
    has_any = true;

    const uint2 v_raw = *reinterpret_cast<const uint2*>(VC + kv_off);
    const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.x);
    const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&v_raw.y);
    o0 = o0 * alpha + p * __bfloat162float(v01.x);
    o1 = o1 * alpha + p * __bfloat162float(v01.y);
    o2 = o2 * alpha + p * __bfloat162float(v23.x);
    o3 = o3 * alpha + p * __bfloat162float(v23.y);
  }

  const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
  uint2 o_raw;
  __nv_bfloat162 o01 = __halves2bfloat162(__float2bfloat16_rn(o0 * inv), __float2bfloat16_rn(o1 * inv));
  __nv_bfloat162 o23 = __halves2bfloat162(__float2bfloat16_rn(o2 * inv), __float2bfloat16_rn(o3 * inv));
  o_raw.x = *reinterpret_cast<const unsigned int*>(&o01);
  o_raw.y = *reinterpret_cast<const unsigned int*>(&o23);
  *reinterpret_cast<uint2*>(O + ((size_t)row * hq + qh) * 128 + d0) = o_raw;
}
