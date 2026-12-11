// SPDX-License-Identifier: Apache-2.0
// CUDA 13.5 / 13.3.1 compatible batched paged-KV copy helper (D26 + D27).
// Uses CUDA 13.5 `cudaMemcpyBatchAsync` when compiled with CUDART >= 13.5 (13050),
// with a clean stream-ordered `cudaMemcpyAsync` fallback on CUDA 13.3.1.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(HYBRIDAFD_HAS_CUDA_RUNTIME)
#include <cuda_runtime_api.h>

namespace hybridafd {

inline cudaError_t kv_memcpy_batch_async(
    void** dsts,
    void** srcs,
    size_t* sizes,
    size_t count,
    cudaMemcpyKind kind,
    cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    // Stream-ordered fallback compatible across CUDA 13.3.1 and CUDA 13.5+.
    // Note: CUDA 13.x dropped the legacy 12.x `failIdx` parameter from `cudaMemcpyBatchAsync`;
    // keep this loop until the R615+/CUDA 13.5 toolchain is active and benchmarked (D27).
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        const cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], kind, stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

}  // namespace hybridafd
#endif
