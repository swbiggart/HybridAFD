// SPDX-License-Identifier: Apache-2.0
// OAI SwiGLU (limit < 0 => alpha=1.702, clamp limit=-limit) wrapper over TensorFold's nvfp4_experts.cu.
// Zero patches to third_party/tensorfold/zig/kernels/cuda/experts.cuh.
// Shadow both `swiglu` and `epilogue` while including experts.cuh so that `epilogue<>` (used by
// unit_full / nvfp4_expert_kernel / nvfp4_expert_waves / prompt_tiles) routes EPI == 2 through the
// OAI-aware `swiglu` below rather than `tf_upstream_swiglu`.
#define swiglu tf_upstream_swiglu
#define epilogue tf_upstream_epilogue
#include "experts.cuh"
#undef epilogue
#undef swiglu

namespace {
__device__ __forceinline__ float swiglu(float g, float u, float limit) {
  float gv = bf(g), uv = bf(u);
  if (limit < 0.f) {
    const float lim = -limit;
    const float gc = gv > lim ? lim : gv;
    const float uc = uv > lim ? lim : (uv < -lim ? -lim : uv);
    return bf(uc + 1.f) * bf(gc * bf(1.f / (1.f + expf(-bf(gc * 1.702f)))));
  }
  return tf_upstream_swiglu(g, u, limit);
}

template <int EPI, int M, int RT>
__device__ __forceinline__ void epilogue(const float (&acc)[M][RT][NTW][4], int r, void* out, int N, int col0, int pr0,
                                         int pr1, bool v0, bool v1, float limit) {
  if constexpr (EPI != 2) {
    tf_upstream_epilogue<EPI, M, RT>(acc, r, out, N, col0, pr0, pr1, v0, v1, limit);
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (!(h ? v1 : v0)) continue;
      const size_t row = (size_t)(h ? pr1 : pr0) * N;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const int col = col0 + 8 * j;
        const float o0 = swiglu(acc[0][r][j][2 * h], acc[M - 1][r][j][2 * h], limit);
        const float o1 = swiglu(acc[0][r][j][2 * h + 1], acc[M - 1][r][j][2 * h + 1], limit);
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col) =
            __floats2bfloat162_rn(o0, o1);
      }
    }
  }
}
}  // namespace

#include "nvfp4_experts.cu"
