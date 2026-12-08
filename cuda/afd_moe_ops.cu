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
