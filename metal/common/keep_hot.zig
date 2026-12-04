// SPDX-License-Identifier: Apache-2.0
//! Shared Apple Silicon DVFS clock-pinning keep-hot MSL kernel source.
pub const KEEPHOT_MSL: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void tf_afd_keep_hot(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    \\  float a = float(tid & 63u) * 0.001f + 1.0f;
    \\  float b = 1.0001f;
    \\  float c = 0.9999f;
    \\  for (uint i = 0; i < iters; ++i) {
    \\    a = fma(a, b, c);
    \\    b = fma(b, c, 1e-4f);
    \\  }
    \\  if (tid < 1024u) out[tid] = a + b;
    \\}
    \\
;
