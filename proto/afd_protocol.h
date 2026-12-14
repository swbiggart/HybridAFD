// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stddef.h>
#include <stdint.h>

// ============================================================================
// HybridAFD Wire Protocol (TCP-only, BF16 Default)
// Coordinator: CUDA Blackwell (sm_120 / sm_121)
// Worker:      Apple Silicon Metal 4 / NAX Routed-MoE (MXFP4 / NVFP4 / Affine)
// ============================================================================

#define AFD_PROTO_VERSION       1u
#define AFD_WIRE_MAGIC          0x41464431u  // "AFD1" (universal FP4/MXFP4)
#define AFD2_WIRE_MAGIC         0x41464432u  // "AFD2" (affine quantized)
#define AFD3_WIRE_MAGIC         0x41464433u  // "AFD3" (extended EP/FP4)
#define AFD_DEFAULT_PORT        29950
#define AFD_MAX_DECODE_ROWS     128
#define AFD_MAX_PREFILL_ROWS    2688
#define AFD_HELLO_MAX_TOKEN_LEN       256u
#define AFD_MAX_CTRL_PAYLOAD          65536u
#define AFD_MAX_BENCH_PROBE_BYTES     (4u * 1024u * 1024u) // 4 MiB hard cap per probe frame
#define AFD_PROBE_IDLE_WINDOW_NS      5000000000ULL        // 5s idle window after last_rpc_ns
#define AFD_TUNING_DIGEST_MAX_REQ_LEN 256u                 // Selector JSON {"quant":..,"shape":..}
// Prefill-only FP8 E4M3FN wire compression threshold (STRICTLY OPT-IN via --wire-fp8;
// default wire format is lossless raw BF16; FP8 wire is lossy / not bit-exact).
// Strictly n_rows > 32 (all decode n_rows <= 32 stays 100% raw BF16 bit-exact).
#define AFD_FP8_WIRE_MIN_ROWS   33

// Status codes
enum AfdStatus : uint32_t {
    AFD_STATUS_OK            = 0,
    AFD_STATUS_UNAUTHORIZED  = 1,
    AFD_STATUS_INVALID_REQ   = 2,
    AFD_STATUS_INTERNAL_ERR  = 3,
    AFD_STATUS_BUSY          = 4, // Active/recent inference or concurrent probe in flight
};

// Operations
enum AfdOp : uint16_t {
    AFD_OP_HEALTH        = 1,
    AFD_OP_MOE_REQ       = 2,
    AFD_OP_MOE_RESP      = 3,
    AFD_OP_PING          = 4,
    AFD_OP_RESET_STATS   = 5,
    AFD_OP_MODEL_INFO    = 6, // Runtime model dimension & capability handshake
    AFD_OP_WORKER_INFO   = 7, // JSON worker metadata (chip_slug, tuning_table, active kernels, remote_mask, NIC/host telemetry)
    AFD_OP_HELLO         = 8, // Shared-secret token handshake (payload: UTF-8 token bytes <= AFD_HELLO_MAX_TOKEN_LEN)
    AFD_OP_BENCH_PROBE   = 9, // Authenticated RTT + decode/prefill throughput probe
    AFD_OP_TUNING_DIGEST = 10, // Request: <=256B JSON {"quant":..,"shape":..}; Reply: <=64 KiB JSON (sha256 + per-(op,batch,n_uniq,pairs) tuned_us)
    AFD_OP_EXPERT_CONTRACT = 11, // Empty authenticated request, fixed AfdExpertContractResp response
    AFD_OP_ERR           = 0xFFFF,
};

// Request/response flags
enum AfdFlags : uint16_t {
    AFD_FLAG_NONE             = 0x0000,
    AFD_FLAG_ZSTD_SHUFFLE     = 0x0001,  // Lossless BF16 2-byte shuffle + zstd level-1 (GPU -> Mac prefill)
    AFD_FLAG_PREFILL          = 0x0002,  // Route to Metal 4 grouped/NAX prefill path
    AFD_FLAG_ZLIB_SHUFFLE     = 0x0004,  // Lossless BF16 2-byte shuffle + zlib level-1 (Mac -> GPU prefill)
    AFD_FLAG_FP8_WIRE         = 0x0008,  // Opt-in lossy prefill-only (n_rows > 32) per-row FP8 E4M3FN + FP32 scale wire (2.0x)
    AFD_FLAG_WTS_PRESCALED    = 0x0010,  // Coordinator already applied routed_scaling_factor to wts[]
    AFD_FLAG_DUAL_STRIPED     = 0x0020,  // Direct dual-10GbE EP=2 partial-FP32 RPC (RTX <-> Rank 0 & Rank 1 in parallel)
    AFD_FLAG_DUAL_BROADCAST   = 0x0040,  // Reserved for cross-family dual-NIC single-row broadcast
    AFD_FLAG_PARTIAL_ALL_ZERO = 0x0080,  // Response flag (with AFD_FLAG_DUAL_STRIPED): rank owned 0 active experts (0-byte payload)
};

// Worker capability bits advertised in AfdModelInfoResp.cap_flags
enum AfdCapFlags : uint32_t {
    AFD_CAP_NONE            = 0x00000000u,
    AFD_CAP_FP8_WIRE        = 0x00000001u,
    AFD_CAP_GROUPED_PREFILL = 0x00000002u,
    AFD_CAP_PINGPONG        = 0x00000004u,
    AFD_CAP_WORKER_INFO     = 0x00000008u,
    AFD_CAP_AUTH_REQUIRED   = 0x00000010u,
    AFD_CAP_DUAL_STRIPED    = 0x00000020u,
    AFD_CAP_BENCH_PROBE     = 0x00000040u, // Worker supports AFD_OP_BENCH_PROBE (ONLY set when auth token active!)
    AFD_CAP_TUNING_DIGEST   = 0x00000080u, // Worker supports AFD_OP_TUNING_DIGEST
    AFD_CAP_EXPERT_CONTRACT = 0x00000200u, // Checkpoint evidence available for this loaded worker
    AFD_CAP_PROBE_ONLY      = 0x00000100u, // Weightless --probe-only daemon (serve MUST refuse launch!)
};

// Bench probe kinds & flags (AfdBenchProbeReq)
#define AFD_BENCH_PROBE_ECHO_RTT     0u
#define AFD_BENCH_PROBE_UPLINK_SINK  1u
#define AFD_BENCH_PROBE_DOWNLINK_SRC 2u
#define AFD_BENCH_PROBE_BIDIR_ECHO   3u
#define AFD_BENCH_PROBE_FLAG_TOUCH   0x00000001u

#pragma pack(push, 1)

struct AfdWireHdr {
    uint32_t magic;       // AFD_WIRE_MAGIC / AFD2_WIRE_MAGIC / AFD3_WIRE_MAGIC
    uint16_t op;          // AfdOp
    uint16_t flags;       // AfdFlags
    uint32_t seq_id;      // monotonic sequence ID
    uint32_t payload_len; // bytes immediately following this 16-byte header
};

struct AfdHelloResp {
    uint32_t status;       // AfdStatus (0 = OK, 1 = UNAUTHORIZED)
    uint32_t wire_version; // AFD_PROTO_VERSION (1 = dynamic model dims + BF16 default + AFD_OP_HELLO auth)
};

struct AfdMoeReqMeta {
    uint16_t layer_id;    // [K..total_layers-1]
    uint16_t mb_id;       // microbatch slot [0..1]
    uint32_t n_rows;      // [1..AFD_MAX_PREFILL_ROWS]
    // Followed by (with hidden_dim & topk negotiated via AFD_OP_MODEL_INFO):
    //   uint32_t ids[n_rows * topk]
    //   float    wts[n_rows * topk]
    //   if (flags & AFD_FLAG_FP8_WIRE):     // OPT-IN ONLY, valid when n_rows >= AFD_FP8_WIRE_MIN_ROWS
    //       float   x_scales[n_rows]        // per-row scale = max_abs / 448.0f (finite > 0)
    //       uint8_t x_fp8[n_rows * hidden]  // OCP FP8 E4M3FN codes (no NaN/Inf)
    //   else if (flags & AFD_FLAG_ZSTD_SHUFFLE):
    //       AfdCompHdr + AfdCompBlock[num_blocks] + compressed byte-shuffled BF16 blocks
    //   else:                               // DEFAULT: raw lossless BF16
    //       uint16_t x_bf16[n_rows * hidden]
};

struct AfdMoeRespMeta {
    uint16_t layer_id;
    uint16_t mb_id;
    uint32_t n_rows;
    uint32_t status;      // 0 = OK
    uint32_t mac_gpu_us;  // Metal GPU execution time (microseconds)
    uint32_t mac_wall_us; // Worker end-to-end handler time (microseconds)
    // Followed by:
    //   if (flags & AFD_FLAG_FP8_WIRE):     // OPT-IN ONLY, valid when n_rows >= AFD_FP8_WIRE_MIN_ROWS
    //       float   y_scales[n_rows]
    //       uint8_t y_fp8[n_rows * hidden]
    //   else if (flags & AFD_FLAG_ZLIB_SHUFFLE):
    //       AfdCompHdr + AfdCompBlock[num_blocks] + compressed byte-shuffled BF16 blocks
    //   else:                               // DEFAULT: raw lossless BF16
    //       uint16_t y_bf16[n_rows * hidden]
};

struct AfdCompHdr {
    uint32_t num_blocks;
    uint32_t total_rows;
};

struct AfdCompBlock {
    uint32_t row_offset;
    uint32_t row_count;
    uint32_t raw_bytes;
    uint32_t comp_bytes;
};

// Fixed 144-byte health response (<8I14Q) — wire-compatible with HybridAFD Dashboard telemetry
struct AfdHealthResp {
    uint32_t status;                  // 0 = OK
    uint32_t start_layer;             // first remote layer K
    uint32_t num_layers;              // remote layer count
    uint32_t max_microbatches;        // 2
    uint32_t max_decode_rows;         // 128
    uint32_t max_prefill_rows;        // 2688
    uint32_t simulate_256gb;          // 1 if hard cap active
    uint32_t worker_pid;              // macOS PID for isolation checks
    uint64_t metal_active_bytes;      // MTLDevice.currentAllocatedSize
    uint64_t metal_peak_bytes;        // Lifetime peak Metal bytes
    uint64_t metal_limit_bytes;       // Metal wired cap
    uint64_t phys_cur_bytes;          // proc_pid_rusage phys_footprint
    uint64_t phys_peak_bytes;         // lifetime_max_phys_footprint
    uint64_t phys_limit_bytes;        // Physical memory cap
    uint64_t scratch_arena_bytes;     // Preallocated MoE scratch arena bytes
    uint64_t reserve_cap_bytes;       // Reserve guard byte cap
    uint64_t moe_calls;               // Total MoE calls served
    uint64_t moe_rows_total;          // Total rows processed
    uint64_t reserve_overflows;       // Must be 0
    uint64_t max_mid_pass_growth;     // Must be 0
    uint64_t total_gpu_us;            // Cumulative Metal GPU microseconds
    uint64_t total_wall_us;           // Cumulative handler wall microseconds
};

// Quantization modes carried in AfdModelInfoResp.fp4_mode (field name preserved for wire compat).
// Wire activations remain lossless BF16 across all quantization pairs; explicit opt-in dual-quant
// (e.g., CUDA BF16 + Mac FP8B128 via AFD_REMOTE_QUANT / --remote-quant) matches AfdModelInfoResp.fp4_mode
// against the explicitly requested remote quant rather than silently downgrading precision.
#define AFD_QUANT_MXFP4          0u
#define AFD_QUANT_NVFP4          1u
#define AFD_QUANT_FP8B128        2u
#define AFD_QUANT_BF16           3u
#define AFD_QUANT_FP8_PER_TENSOR 4u

// Runtime model geometry & capability negotiation response (AFD_OP_MODEL_INFO, 32 bytes)
struct AfdModelInfoResp {
    uint32_t hidden_dim;     // Runtime hidden dimension from config.json
    uint32_t inter_dim;      // Runtime MoE intermediate dimension from config.json
    uint32_t num_experts;    // Runtime routed expert count from config.json
    uint32_t topk;           // Runtime active experts per token from config.json
    uint32_t total_layers;   // Runtime total transformer layer count from config.json
    uint32_t fp4_mode;       // AFD_QUANT_*: 0=mxfp4, 1=nvfp4, 2=fp8b128, 3=bf16, 4=fp8_pt
    uint32_t cap_flags;      // Bitmask of AfdCapFlags
    uint32_t wire_version;   // AFD_PROTO_VERSION (1 = dynamic model dims + BF16 default + AFD_OP_HELLO auth)
};

// Optional v1 evidence, exchanged after HELLO on each inference lane.
// MODEL_INFO and the MoE request format remain unchanged. All integers are little-endian.
// Format revision 1 covers BF16, dynamic E4M3 128x128 blocks and ModelOpt NVFP4 g16.
// Architecture / routing revision 1 is Qwen4 MoE with physical HF IDs and SiLU.
// Revision 2 is GLM-5.3-Flash with three dense layers, normalized sigmoid top-8,
// a correction bias, routed scale 2.5 and clamped SiLU. Both require prescaled weights.
// Equal identity fields do not imply equal output across different quantizations.
struct AfdExpertContractResp {
    uint32_t version, architecture, quant, format_revision;
    uint32_t vocabulary, required_flags, routed_scale_bits, routing_revision;
    uint64_t mask_lo, mask_hi;
    uint8_t tokenizer_sha256[32];  // tokenizer.json
    uint8_t routers_sha256[32];    // BF16 gates in layer/expert order, each followed by its F32 bias for GLM
};

// Request payload for AFD_OP_BENCH_PROBE (16 bytes meta + tx_bytes)
struct AfdBenchProbeReq {
    uint32_t probe_kind;     // 0 = echo_rtt, 1 = uplink_sink (GPU->Mac), 2 = downlink_src (Mac->GPU), 3 = bidir_echo
    uint32_t tx_bytes;       // Payload bytes sent by client (<= AFD_MAX_BENCH_PROBE_BYTES)
    uint32_t rx_bytes;       // Payload bytes requested back from worker (<= AFD_MAX_BENCH_PROBE_BYTES)
    uint32_t flags;          // Bit 0: touch_payload (non-zero verify), reserved=0
};

// Response payload for AFD_OP_BENCH_PROBE (16 bytes meta + rx_bytes)
struct AfdBenchProbeResp {
    uint32_t status;         // AfdStatus (0 = OK, 1 = UNAUTHORIZED, 2 = INVALID_REQ, 4 = BUSY)
    uint32_t rx_bytes;       // Actual bytes echoed/generated following this header (0 on error/BUSY)
    uint64_t worker_recv_ns; // Monotonic worker timestamp delta (ns) spent reading request + preparing reply
};

#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(AfdExpertContractResp) == 112, "AfdExpertContractResp ABI");
static_assert(sizeof(AfdBenchProbeReq) == 16, "AfdBenchProbeReq must be 16 bytes");
static_assert(sizeof(AfdBenchProbeResp) == 16, "AfdBenchProbeResp must be 16 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct AfdExpertContractResp) == 112, "AfdExpertContractResp ABI");
_Static_assert(sizeof(struct AfdBenchProbeReq) == 16, "AfdBenchProbeReq must be 16 bytes");
_Static_assert(sizeof(struct AfdBenchProbeResp) == 16, "AfdBenchProbeResp must be 16 bytes");
#endif

static inline size_t afd_wire_bf16_bytes(uint32_t n_rows, uint32_t hidden_dim) {
    return (size_t)n_rows * (size_t)hidden_dim * sizeof(uint16_t);
}

static inline size_t afd_wire_f32_bytes(uint32_t n_rows, uint32_t hidden_dim) {
    return (size_t)n_rows * (size_t)hidden_dim * sizeof(float);
}

static inline size_t afd_wire_fp8_bytes(uint32_t n_rows, uint32_t hidden_dim) {
    return (size_t)n_rows * (sizeof(float) + (size_t)hidden_dim);
}

static inline int afd_wire_fp8_allowed(uint32_t n_rows, uint16_t flags) {
    return (n_rows >= AFD_FP8_WIRE_MIN_ROWS) && ((flags & AFD_FLAG_FP8_WIRE) != 0u);
}
