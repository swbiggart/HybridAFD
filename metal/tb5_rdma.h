// SPDX-License-Identifier: Apache-2.0
// Striped Thunderbolt 5 RDMA (Apple librdma / ibverbs UC) transport for 2-Mac HybridAFD EP=2.
//
// Constraints enforced (live-verified on macOS 27.2 M5 Ultra):
//   - Dynamic dlopen("/usr/lib/librdma.dylib") for control-plane symbols (zero hard link dep)
//   - IBV_QPT_UC + IBV_MTU_4096 + is_global=1 + auto/explicit sgid_index + hop_limit=1 + max_sge=1
//   - Exact send.length == recv.length via fixed per-lane slot sizes (16 KiB decode, 60 KiB prefill)
//   - Deterministic window credit flow control (W=24, B=12, RING=32): 0 extra ACKs on decode,
//     deadlock-free pipelined streaming on large decode/prefill
//   - Up to 4 symmetric TB5 HCAs (1..4 cables) and up to 3 QPs/HCA (mb=0, mb=1, prefill)
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TB5_MAX_DEVS        4u
#define TB5_MAX_LANES       3u
#define TB5_LANE_DEC0       0u
#define TB5_LANE_DEC1       1u
#define TB5_LANE_PREFILL    2u

#define TB5_DEC_SLOT_BYTES  16384u  // 16 KiB fixed slot for low-latency decode (lanes 0 & 1)
#define TB5_PF_SLOT_BYTES   61440u  // 60 KiB fixed slot for high-BW prefill (lane 2)
#define TB5_RING_SLOTS      32u     // Pre-posted recvs per QP per cable
#define TB5_WINDOW_SLOTS    24u     // In-flight chunks/cable before credit ACK needed
#define TB5_ACK_BATCH       12u     // Credit grant batch (B <= W/2 -> deadlock-free)

#define TB5_MAX_MSG_BYTES   (128u * 1024u * 1024u)

typedef struct Tb5Iov {
    void*  base;
    size_t len;
} Tb5Iov;

// Model & kernel-path compatibility descriptor exchanged during Rank 0 <-> Rank 1 bootstrap.
typedef struct Tb5ModelCompat {
    uint32_t hidden;
    uint32_t inter;
    uint32_t experts;
    uint32_t topk;
    uint32_t start_layer;
    uint32_t num_layers;
    uint32_t compat_flags; // bit 0: xmma_decode, bit 1: xmma_prefill, bits 8..23: nax_min_rows
    uint32_t reserved;
    uint64_t remote_mask_lo;
    uint64_t remote_mask_hi;
} Tb5ModelCompat;

typedef struct Tb5Config {
    uint32_t       is_rank0;        // 1 = Rank 0 (connects to peer), 0 = Rank 1 (listens)
    uint32_t       num_devs;        // 1..TB5_MAX_DEVS
    const char*    dev_names[TB5_MAX_DEVS];
    const char*    bind_ip;         // Rank 1 listen IP (required non-empty IPv4)
    const char*    peer_ip;         // Rank 0 peer IP
    const char*    allowed_peer_ip; // Optional Rank 1 bootstrap peer IP allowlist (--allow-peer)
    uint16_t       port;            // Bootstrap TCP port (default 29960)
    const char*    auth_token;      // Optional shared-secret token (NULL if --unsafe-no-auth)
    uint32_t       auth_token_len;
    uint32_t       timeout_ms;      // Active RPC poll timeout in ms (default 15000)
    int32_t        gid_index;       // -1 = auto (prefer IPv4-mapped RoCEv2 ::ffff:a.b.c.d else GID[0]), >= 0 explicit
    Tb5ModelCompat compat;          // Exchanged & strictly matched across ranks at bootstrap
} Tb5Config;

typedef struct Tb5Fabric Tb5Fabric;

// Per-lane async send handle so Rank 0 can overlap TB5 RDMA TX with local Metal GPU commit.
typedef struct Tb5SendState {
    uint32_t lane;
    uint32_t msg_id;
    uint32_t total_bytes;
    uint32_t total_chunks;
    uint32_t next_chunk;
    uint32_t chunks_per_dev[TB5_MAX_DEVS];
    uint32_t sent_on_dev[TB5_MAX_DEVS];
    uint32_t credits[TB5_MAX_DEVS];
    uint32_t send_inflight[TB5_MAX_DEVS];
    uint32_t need_acks[TB5_MAX_DEVS];
    uint32_t got_acks[TB5_MAX_DEVS];
    // Saved scatter-gather descriptor for streaming continuation (> TB5_WINDOW_SLOTS/cable)
    Tb5Iov   iovs[8];
    uint32_t niov;
    uint32_t active;
} Tb5SendState;

// Returns 1 if Apple librdma is compiled in and loadable at runtime, 0 otherwise.
int tb5_rdma_available(void);

// Pre-weight-load validation: verify librdma loads, device list has 1..4 unique names,
// every requested HCA exists and is IBV_PORT_ACTIVE, and the requested GID index (or auto) is valid.
// Returns 0 on success, <0 on error.
int tb5_check_devices(const char* const* dev_names, uint32_t num_devs, char* err_buf, size_t err_cap);
int tb5_check_devices_gid(const char* const* dev_names, uint32_t num_devs, int32_t gid_index, char* err_buf, size_t err_cap);

// Open TB5 RDMA fabric (bootstrap TCP auth + compat check + QP/GID exchange + RTS barrier + data-path probe).
// Returns 0 on success, negative errno/code on failure (writes short message to err_buf).
int tb5_fabric_open(const Tb5Config* cfg, Tb5Fabric** out_fab, char* err_buf, size_t err_cap);

// Close fabric, destroy QPs/CQs/MRs/PDs/contexts and bootstrap socket.
void tb5_fabric_close(Tb5Fabric* fab);

// Mark fabric dead so any active/idle sibling lane thread aborts immediately.
void tb5_fabric_mark_dead(Tb5Fabric* fab);

// Returns actual number of active RDMA devices (1..4) and active lanes (2 or 3).
uint32_t tb5_fabric_num_devs(const Tb5Fabric* fab);
uint32_t tb5_fabric_num_lanes(const Tb5Fabric* fab);

// Returns 1 if peer bootstrap TCP socket is still alive, 0 if peer disconnected or faulted.
int tb5_fabric_peer_alive(Tb5Fabric* fab);

// Begin a striped RDMA send across all active cables on `lane` (0, 1, or 2).
// Immediately posts up to TB5_WINDOW_SLOTS chunks per cable (all chunks for decode!)
// so NIC DMA overlaps with local GPU execution. Must be completed with tb5_send_finish().
// Note: if total_chunks_per_cable > TB5_WINDOW_SLOTS, caller must keep `iovs[*].base`
// valid until tb5_send_finish() returns.
int tb5_send_start(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov, Tb5SendState* st);

// Finish streaming any remaining chunks, drain send CQ completions and credit ACKs.
int tb5_send_finish(Tb5Fabric* fab, Tb5SendState* st);

// Synchronous send convenience wrapper (start + finish).
int tb5_send_iov(Tb5Fabric* fab, uint32_t lane, const Tb5Iov* iovs, uint32_t niov);

// Receive a striped RDMA message on `lane` into scatter-gather `iovs` (total capacity >= msg_bytes).
// If `idle_wait != 0`, blocks indefinitely waiting for the first chunk while monitoring peer TCP EOF
// (returns 1 on clean peer EOF / stop, 0 on message received, <0 on error).
// If `idle_wait == 0`, enforces cfg->timeout_ms from start.
int tb5_recv_iov(
    Tb5Fabric* fab,
    uint32_t lane,
    const Tb5Iov* iovs,
    uint32_t niov,
    uint32_t* out_bytes,
    int idle_wait
);

#ifdef __cplusplus
}
#endif
