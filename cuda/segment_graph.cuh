// SPDX-License-Identifier: Apache-2.0
// Thin reusable Inter-RPC CUDA Segment Graph Cache + sm_120 PDL helpers (H4 / D28).
//
// Compatible with CUDA 13.3.1 (and gated CUDA 13.5+ APIs via CUDART_VERSION >= 13050).
// Preserves D26 fixed-pointer invariants, zero mid-pass allocations, and Class E bit-exactness.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) && !defined(HYBRIDAFD_SEGMENT_GRAPH_HOST_MOCK)
#include <cuda_runtime.h>
#endif

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13050)
#define HYBRIDAFD_HAS_CUDA_135 1
#else
#define HYBRIDAFD_HAS_CUDA_135 0
#endif

namespace hybridafd {

// ============================================================================
// Runtime Environment Toggles (`AFD_CUDA_SEGMENT_GRAPHS`, `AFD_CUDA_PDL`)
// ============================================================================

inline bool parse_env_flag(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return default_val;
    if (v[0] == '0' || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) return false;
    if (v[0] == '1' || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) return true;
    return default_val;
}

inline bool env_segment_graphs_enabled() {
    if (!parse_env_flag("AFD_CUDA_GRAPHS", true)) return false;
    return parse_env_flag("AFD_CUDA_SEGMENT_GRAPHS", true);
}

inline bool env_pdl_enabled() {
    return parse_env_flag("AFD_CUDA_PDL", true);
}

inline uint16_t segment_batch_bucket(uint32_t rows) {
    if (rows == 0u) return 0u;
    if (rows <= 16u) return static_cast<uint16_t>(rows);
    if (rows <= 32u) return 32u;
    if (rows <= 64u) return 64u;
    if (rows <= 128u) return 128u;
    if (rows <= 256u) return 256u;
    if (rows <= 512u) return 512u;
    return static_cast<uint16_t>(rows > 65535u ? 65535u : rows);
}

// ============================================================================
// sm_90 / sm_120 Programmatic Dependent Launch (PDL) Helpers (Class E Exact)
// ============================================================================

#if defined(__CUDACC__) && !defined(HYBRIDAFD_SEGMENT_GRAPH_HOST_MOCK)
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Dependent kernel prologue: releases next grid early, then blocks before reading prior writes.
// Callers MUST omit `const __restrict__` on inputs written by the predecessor grid so reads stay coherent.
__device__ __forceinline__ void pdl_enter() {
    pdl_trigger();
    pdl_wait();
}

// Safe host launch wrapper enabling PDL when supported (sm_90+ and CUDA >= 12.0).
// Falls back cleanly to standard triple-chevron launch when disabled or on older CUDA.
template <typename KernelFn, typename... Args>
inline cudaError_t launch_with_pdl(
    cudaStream_t stream,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    bool enable_pdl,
    KernelFn kernel,
    Args... args
) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
#endif
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
    return cudaGetLastError();
}

// CUDA 13.5+ batched memcpy helper with CUDA 13.3.1 fallback.
inline cudaError_t memcpy_batch_or_async(
    void** dsts,
    const void** srcs,
    const size_t* sizes,
    size_t count,
    cudaMemcpyKind kind,
    cudaStream_t stream
) {
#if HYBRIDAFD_HAS_CUDA_135
    if (count > 1) {
        cudaMemcpyAttributes attr{};
        if (kind == cudaMemcpyHostToDevice) {
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        } else if (kind == cudaMemcpyDeviceToHost) {
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        } else {
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        }
        size_t attr_idx = 0;
        size_t fail_idx = 0;
        cudaError_t err = cudaMemcpyBatchAsync(
            dsts,
            const_cast<void**>(srcs),
            const_cast<size_t*>(sizes),
            count,
            &attr,
            &attr_idx,
            1,
            &fail_idx,
            stream
        );
        if (err == cudaSuccess) return cudaSuccess;
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], kind, stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
#endif  // defined(__CUDACC__) && !defined(HYBRIDAFD_SEGMENT_GRAPH_HOST_MOCK)

// ============================================================================
// Keyed Inter-RPC CUDA Segment Graph Cache (Zero Mid-Pass Allocations)
// ============================================================================

enum class SegmentKind : uint8_t {
    ATTN_ROUTER   = 0,
    SHARED_EXPERT = 1,
    COMBINE_POST  = 2,
    LOCAL_LAYER   = 3,
    FULL_DECODE   = 4,
    HEAD_TAIL     = 5,
    ROUTER_PACK   = 6,
    CUSTOM        = 7,
};

struct SegmentKey {
    uint16_t layer_id = 0;
    SegmentKind seg_kind = SegmentKind::ATTN_ROUTER;
    uint16_t batch_bucket = 1;
    uint8_t lane_id = 0;
    uint32_t flags = 0;

    bool operator==(const SegmentKey& o) const {
        return layer_id == o.layer_id &&
               seg_kind == o.seg_kind &&
               batch_bucket == o.batch_bucket &&
               lane_id == o.lane_id &&
               flags == o.flags;
    }
};

// Fixed-pointer invariant signature (D26 paged KV pool / page-table / scratch compatible).
struct PointerSignature {
    uint64_t p0 = 0;  // e.g. KV pool base or primary input ptr
    uint64_t p1 = 0;  // e.g. page-table base or secondary ptr
    uint64_t p2 = 0;  // e.g. scratch base
    uint64_t p3 = 0;  // e.g. IO/staging buffer ptr
    uint64_t p4 = 0;  // e.g. output ptr

    bool operator==(const PointerSignature& o) const {
        return p0 == o.p0 && p1 == o.p1 && p2 == o.p2 && p3 == o.p3 && p4 == o.p4;
    }

    bool operator!=(const PointerSignature& o) const { return !(*this == o); }

    static PointerSignature from_ptrs(
        const void* a0,
        const void* a1 = nullptr,
        const void* a2 = nullptr,
        const void* a3 = nullptr,
        const void* a4 = nullptr
    ) {
        return PointerSignature{
            reinterpret_cast<uint64_t>(a0),
            reinterpret_cast<uint64_t>(a1),
            reinterpret_cast<uint64_t>(a2),
            reinterpret_cast<uint64_t>(a3),
            reinterpret_cast<uint64_t>(a4),
        };
    }
};

struct SegmentGraphStats {
    bool enabled = false;
    bool pdl_enabled = false;
    uint64_t captures = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t replays = 0;
    uint64_t invalidations = 0;
    uint64_t evictions = 0;
    uint64_t capture_failures = 0;
};

enum class SegmentRunOutcome : uint8_t {
    REPLAYED       = 0,
    CAPTURED       = 1,
    EAGER          = 2,
    FALLBACK_EAGER = 3,
};

#if defined(__CUDACC__) && !defined(HYBRIDAFD_SEGMENT_GRAPH_HOST_MOCK)
struct CudaGraphBackendOps {
    using StreamType = cudaStream_t;
    using ExecType = cudaGraphExec_t;

    static bool begin_capture(StreamType stream) {
        return cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    }

    static bool end_capture_instantiate_upload(StreamType stream, ExecType* out_exec) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream, &graph) != cudaSuccess || !graph) {
            return false;
        }
        cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || !exec) {
            return false;
        }
        if (cudaGraphUpload(exec, stream) != cudaSuccess) {
            cudaGraphExecDestroy(exec);
            return false;
        }
        *out_exec = exec;
        return true;
    }

    static void abort_capture(StreamType stream) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph) {
            cudaGraphDestroy(graph);
        }
    }

    static bool launch(ExecType exec, StreamType stream) {
        return cudaGraphLaunch(exec, stream) == cudaSuccess;
    }

    static void destroy(ExecType exec) {
        if (exec) cudaGraphExecDestroy(exec);
    }
};
#endif

template <size_t Capacity = 256, typename BackendOps =
#if defined(__CUDACC__) && !defined(HYBRIDAFD_SEGMENT_GRAPH_HOST_MOCK)
          CudaGraphBackendOps
#else
          void
#endif
          >
class SegmentGraphCache {
public:
    using StreamType = typename BackendOps::StreamType;
    using ExecType = typename BackendOps::ExecType;

    struct Entry {
        bool used = false;
        SegmentKey key{};
        PointerSignature ptr_sig{};
        ExecType exec{};
        uint64_t lru = 0;
    };

    SegmentGraphCache() = default;
    ~SegmentGraphCache() { clear(); }

    SegmentGraphCache(const SegmentGraphCache&) = delete;
    SegmentGraphCache& operator=(const SegmentGraphCache&) = delete;

    void configure(bool enable_graphs, bool enable_pdl) {
        stats_.enabled = enable_graphs;
        stats_.pdl_enabled = enable_pdl;
    }

    bool enabled() const { return stats_.enabled; }
    bool pdl_enabled() const { return stats_.pdl_enabled; }
    size_t active_count() const { return active_count_; }
    const SegmentGraphStats& stats() const { return stats_; }

    void reset_counters() {
        stats_.captures = 0;
        stats_.hits = 0;
        stats_.misses = 0;
        stats_.replays = 0;
        stats_.invalidations = 0;
        stats_.evictions = 0;
        stats_.capture_failures = 0;
    }

    void clear() {
        for (size_t i = 0; i < Capacity; ++i) {
            if (entries_[i].used) {
                BackendOps::destroy(entries_[i].exec);
                entries_[i].used = false;
                entries_[i].lru = 0;
            }
        }
        active_count_ = 0;
    }

    size_t invalidate_on_pool_drift(uint64_t pool_base, uint64_t page_table_base) {
        size_t n = 0;
        for (size_t i = 0; i < Capacity; ++i) {
            if (!entries_[i].used) continue;
            if (entries_[i].ptr_sig.p0 != pool_base || entries_[i].ptr_sig.p1 != page_table_base) {
                BackendOps::destroy(entries_[i].exec);
                entries_[i].used = false;
                entries_[i].lru = 0;
                if (active_count_ > 0) --active_count_;
                ++stats_.invalidations;
                ++n;
            }
        }
        return n;
    }

    template <typename RecordFn>
    SegmentRunOutcome capture_or_replay(
        StreamType stream,
        const SegmentKey& key,
        const PointerSignature& ptr_sig,
        RecordFn&& record_fn
    ) {
        if (!stats_.enabled) {
            record_fn();
            return SegmentRunOutcome::EAGER;
        }

        // 1. Lookup with fixed-pointer invariant verification
        for (size_t i = 0; i < Capacity; ++i) {
            Entry& ent = entries_[i];
            if (!ent.used || !(ent.key == key)) continue;
            if (ent.ptr_sig == ptr_sig) {
                ent.lru = ++lru_clock_;
                ++stats_.hits;
                if (BackendOps::launch(ent.exec, stream)) {
                    ++stats_.replays;
                    return SegmentRunOutcome::REPLAYED;
                }
                // Launch error -> invalidate and fall through to eager
                BackendOps::destroy(ent.exec);
                ent.used = false;
                if (active_count_ > 0) --active_count_;
                ++stats_.invalidations;
                record_fn();
                return SegmentRunOutcome::FALLBACK_EAGER;
            }
            // Pointer drift detected: destroy stale executable and re-capture cleanly
            BackendOps::destroy(ent.exec);
            ent.used = false;
            ent.lru = 0;
            if (active_count_ > 0) --active_count_;
            ++stats_.invalidations;
            break;
        }
        ++stats_.misses;

        // 2. Miss or invalidated pointer: capture segment, instantiate, upload, launch, and cache
        if (!BackendOps::begin_capture(stream)) {
            ++stats_.capture_failures;
            record_fn();
            return SegmentRunOutcome::FALLBACK_EAGER;
        }
        record_fn();
        ExecType exec{};
        if (!BackendOps::end_capture_instantiate_upload(stream, &exec)) {
            ++stats_.capture_failures;
            record_fn();
            return SegmentRunOutcome::FALLBACK_EAGER;
        }
        if (!BackendOps::launch(exec, stream)) {
            BackendOps::destroy(exec);
            ++stats_.capture_failures;
            record_fn();
            return SegmentRunOutcome::FALLBACK_EAGER;
        }

        insert_entry(key, ptr_sig, exec);
        ++stats_.replays;
        return SegmentRunOutcome::CAPTURED;
    }

private:
    void insert_entry(const SegmentKey& key, const PointerSignature& ptr_sig, ExecType exec) {
        size_t victim = 0;
        uint64_t best_lru = UINT64_MAX;
        bool found_exact = false;
        bool found_empty = false;

        for (size_t i = 0; i < Capacity; ++i) {
            if (entries_[i].used && entries_[i].key == key) {
                victim = i;
                found_exact = true;
                break;
            }
            if (!entries_[i].used && !found_empty) {
                victim = i;
                found_empty = true;
            } else if (!found_empty && entries_[i].lru < best_lru) {
                best_lru = entries_[i].lru;
                victim = i;
            }
        }

        if (entries_[victim].used) {
            BackendOps::destroy(entries_[victim].exec);
            if (!found_exact) ++stats_.evictions;
        } else {
            ++active_count_;
        }

        entries_[victim].used = true;
        entries_[victim].key = key;
        entries_[victim].ptr_sig = ptr_sig;
        entries_[victim].exec = exec;
        entries_[victim].lru = ++lru_clock_;
        ++stats_.captures;
    }

    Entry entries_[Capacity]{};
    uint64_t lru_clock_ = 0;
    size_t active_count_ = 0;
    SegmentGraphStats stats_{};
};

}  // namespace hybridafd
