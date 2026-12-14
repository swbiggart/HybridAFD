// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AFD_API_MAX_SLOTS   16
#define AFD_API_MAX_ROWS    128
#define AFD_API_DSPARK_CAND 64

#define AFD_LINK_SINGLE_10GBE       0u
#define AFD_LINK_DUAL_10GBE_STRIPED 1u

// Per-window decode row histogram buckets: [b1, b2_3, b4_7, b8_15, b16p].
// Splits cleanly at <4 (serial fallback) vs >=4 (staggered 2-MB ping-pong).
#define AFD_WINDOW_ROW_BUCKETS      5u

static inline uint32_t afd_window_row_bucket(uint32_t rows) {
    if (rows <= 1u) return 0u;
    if (rows <= 3u) return 1u;
    if (rows <= 7u) return 2u;
    if (rows <= 15u) return 3u;
    return 4u;
}

typedef struct AfdConfig {
    const char* ckpt_dir;
    const char* peer_host;       // Mac Studio IP (e.g. "127.0.0.1" or LAN IP)
    uint16_t    peer_port;       // default 29950
    uint16_t    transport;       // 0 = TCP (dual-socket; TCP only)
    uint32_t    mtu;             // 1500 or 9000
    uint32_t    local_layers;    // K local layers on CUDA coordinator
    uint32_t    max_slots;       // 4, 8, or 16
    uint32_t    max_context;     // 65536 .. 524288
    uint32_t    pingpong;        // 1 = 2-microbatch ping-pong for multi-slot (C>=2)
    uint32_t    intra_pingpong;  // 1 = causal 2-microbatch split even on C=1 batched (B>=4)
    uint32_t    use_dspark;      // 1 = load & serve DSpark on CUDA coordinator
    uint32_t    prefill_compress;// 0 = raw BF16, 1 = zstd/zlib lossless, 2 = prefill-only FP8 E4M3 wire
    uint32_t    dspark_block;    // default 7 (or 5)
    uint64_t    prefix_cache_bytes; // host RAM prefix cache cap (default 32 GiB)
    // Dual-10GbE striped transport (2x 10GbE = 20GbE direct RTX <-> Mac Rank 0 & Rank 1)
    uint32_t    link_topology;   // 0 = single_10gbe (default), 1 = dual_10gbe_striped
    uint16_t    peer1_port;      // Rank 1 Mac port (0 = same as peer_port)
    uint16_t    tp_size;         // 0 or 2 = TP=2 (2 GPUs, default), 1 = TP=1 (single GPU)
    const char* peer1_host;      // Rank 1 Mac IP (required when link_topology == 1)
    const char* nic0_iface;      // Optional Linux NIC0 interface for SO_BINDTODEVICE (e.g. "enp74s0")
    const char* nic0_src_ip;     // Optional NIC0 local IPv4 for bind(src_ip)
    const char* nic1_iface;      // Optional Linux NIC1 interface for SO_BINDTODEVICE (e.g. "enp3s0")
    const char* nic1_src_ip;     // Optional NIC1 local IPv4 for bind(src_ip)
} AfdConfig;

// Dynamic runtime model geometry queried via afd_get_model_dims()
typedef struct AfdModelDims {
    uint32_t layers;
    uint32_t hidden;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t q_lora;
    uint32_t kv_lora;
    uint32_t moe_inter;
    uint32_t experts;
    uint32_t topk;
    uint32_t vocab;
    uint32_t dense_layers;
    uint32_t fp4_mode;          // 0 = mxfp4 (UE8M0 g32), 1 = nvfp4 (E4M3 g16 + tensor scale)
    uint32_t fp8_wire_min_rows; // 33 (n_rows > 32 strictly prefill-only)
} AfdModelDims;

typedef struct AfdSegIn {
    uint32_t slot_id;
    uint32_t pos_start;
    uint32_t n_tokens;
    uint32_t rewind_base;
    uint32_t rewind_kept;        // 0xFFFFFFFF = no rewind
    uint32_t lookback_len;
    uint32_t lookback[3];
    const uint32_t* tokens;
} AfdSegIn;

typedef struct AfdDsparkAsk {
    uint32_t slot_id;
    uint32_t anchor;
    uint64_t start_pos;
    uint64_t seed;
    uint64_t pos0;
    float    temperature;
    float    top_p;
    float    min_p;
    uint32_t top_k;
    uint32_t sampled;
    uint32_t need_cands;         // 1 = also populate out_cand[block_n * 64] & out_base[block_n * 64]
} AfdDsparkAsk;

typedef struct AfdHealthInfo {
    uint32_t ok;
    uint32_t local_layers;
    uint32_t max_slots;
    uint32_t max_context;
    uint32_t transport;
    uint32_t pingpong;
    uint32_t intra_pingpong;
    uint32_t active_snapshots;

    uint64_t gpu_alloc_bytes[2];
    uint64_t gpu_vram_used_bytes[2];
    uint64_t gpu_vram_peak_bytes[2];
    uint64_t gpu_vram_total_bytes[2];
    uint64_t host_rss_bytes;
    uint64_t host_hwm_bytes;
    uint64_t engram_bytes;
    uint64_t snapshot_bytes;

    // Mac Studio worker health proxy
    uint32_t mac_worker_pid;
    uint32_t mac_start_layer;
    uint32_t mac_simulate_256gb;
    uint32_t pad0;
    uint64_t mac_metal_active_bytes;
    uint64_t mac_metal_peak_bytes;
    uint64_t mac_metal_limit_bytes;
    uint64_t mac_phys_cur_bytes;
    uint64_t mac_phys_peak_bytes;
    uint64_t mac_reserve_overflows;
    uint64_t mac_max_mid_pass_growth;

    // Cumulative exact timing decomposition (microseconds)
    uint64_t window_calls;
    uint64_t window_rows;
    uint64_t pingpong_calls;
    uint64_t prefill_calls;
    uint64_t dspark_calls;
    uint64_t us_engram;
    uint64_t us_l0_to_k;
    uint64_t us_upper_total;
    uint64_t us_rtx_upper_only;
    uint64_t us_mac_gpu;
    uint64_t us_mac_wall;
    uint64_t us_wire_rtt;
    uint64_t us_lm_head;
    uint64_t us_dspark;
    uint64_t us_prefill_lower;
    uint64_t us_prefill_upper_rtx;
    uint64_t us_prefill_mac_rpc;
    uint64_t wire_bytes_tx;
    uint64_t wire_bytes_rx;

    // Step-anatomy overlap & FP8 prefill wire telemetry
    uint64_t fp8_wire_calls;
    uint64_t us_overlap_saved;
    double   overlap_hidden_ratio;

    // Gate 5 v3 uncensored coordinator telemetry (appended for ABI stability)
    uint64_t us_coord_shared_expert;
    uint64_t us_recv_blocked;
    // Per-window decode row histogram: [0]=b1, [1]=b2_3, [2]=b4_7, [3]=b8_15, [4]=b16p
    uint64_t window_row_buckets[AFD_WINDOW_ROW_BUCKETS];
} AfdHealthInfo;

void* afd_init(const AfdConfig* cfg);
void  afd_shutdown(void* handle);
int   afd_get_model_dims(void* handle, AfdModelDims* out);

// Prefill a prompt into `slot_id`. Uses prefix cache automatically.
// Writes exact FP32 logits for the final token into `out_last_logits[dims.vocab]`.
// Returns 0 on success, <0 on error.
int afd_prefill(
    void* handle,
    uint32_t slot_id,
    const uint32_t* ids,
    uint32_t total_len,
    uint32_t* out_resumed_len,
    uint32_t* out_taps_rows,
    float* out_last_logits);

// Batched exact short-prompt prefill over `n_prompts` fresh prompts (sum(lens) <= 128).
// Returns 0 on success (writes `n_prompts * dims.vocab` last-token logits into `out_last_logits`),
// returns 1 if any prompt hits prefix cache (caller should fall back to per-prompt afd_prefill),
// returns <0 on error.
int afd_prefill_many(
    void* handle,
    const uint32_t* slot_ids,
    const uint32_t* const* ids_ptrs,
    const uint32_t* lens,
    uint32_t n_prompts,
    float* out_last_logits);

// Run decode/verify window over `n_segs` segments (total rows <= 128).
// Writes exact FP32 logits for every row into `out_logits[total_rows * dims.vocab]`.
int afd_window(
    void* handle,
    const AfdSegIn* segs,
    uint32_t n_segs,
    float* out_logits);

// Rewind slot KV carry / SWA state after a verify window kept `kept_count` rows starting at `base_pos`.
int afd_slot_keep(void* handle, uint32_t slot_id, uint32_t base_pos, uint32_t kept_count);
int afd_slot_release(void* handle, uint32_t slot_id);

// DSpark drafter C ABI (all running natively on CUDA GDDR7)
int  afd_dspark_ingest(void* handle, uint32_t slot_id, uint64_t start_pos, uint32_t row_offset, uint32_t n_rows, int from_prefill);
int  afd_dspark_propose(
    void* handle,
    const AfdDsparkAsk* asks,
    uint32_t n_asks,
    uint32_t block_n,
    uint32_t* out_drafts,
    float* out_conf,
    int32_t* out_cand,
    float* out_base);
void afd_dspark_reset(void* handle, uint32_t slot_id);

// Direct host access to DSpark Markov tables (for Zig tree/filtered fallback if needed)
const uint16_t* afd_dspark_markov_w1(void* handle);
const uint16_t* afd_dspark_markov_w2(void* handle);
const float*    afd_dspark_conf_w(void* handle);

int  afd_health(void* handle, AfdHealthInfo* out);
void afd_reset_stats(void* handle);
int  afd_set_runtime_opts(void* handle, int transport, int pingpong, int intra_pingpong);
int  afd_run_rank1_daemon(const AfdConfig* cfg);

#ifdef __cplusplus
}
#endif
