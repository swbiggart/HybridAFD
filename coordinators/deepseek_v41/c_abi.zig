// SPDX-License-Identifier: Apache-2.0
//! C ABI bindings for libdsv41_hybrid_afd.so (Blackwell CUDA + Apple Silicon Metal 4 Hybrid AFD).
const std = @import("std");

pub const AFD_API_MAX_SLOTS: u32 = 16;
pub const AFD_API_MAX_ROWS: u32 = 128;
pub const AFD_API_DSPARK_CAND: u32 = 64;

pub const AFD_LINK_SINGLE_10GBE: u32 = 0;
pub const AFD_LINK_DUAL_10GBE_STRIPED: u32 = 1;

// Feature bitflags carried in AfdConfig.use_dspark (mirrors cuda/dsv41_vision_api.h).
pub const AFD_CFG_FLAG_DSPARK: u32 = 1 << 0;
pub const AFD_CFG_FLAG_VISION: u32 = 1 << 1;

pub const AfdConfig = extern struct {
    ckpt_dir: [*:0]const u8,
    peer_host: [*:0]const u8,
    peer_port: u16,
    transport: u16,
    mtu: u32,
    local_layers: u32,
    max_slots: u32,
    max_context: u32,
    pingpong: u32,
    intra_pingpong: u32,
    use_dspark: u32,
    prefill_compress: u32,
    dspark_block: u32,
    prefix_cache_bytes: u64,
    link_topology: u32 = AFD_LINK_SINGLE_10GBE,
    peer1_port: u16 = 0,
    tp_size: u16 = 2,
    peer1_host: ?[*:0]const u8 = null,
    nic0_iface: ?[*:0]const u8 = null,
    nic0_src_ip: ?[*:0]const u8 = null,
    nic1_iface: ?[*:0]const u8 = null,
    nic1_src_ip: ?[*:0]const u8 = null,
};

comptime {
    if (@sizeOf(AfdConfig) != 112) @compileError("AfdConfig ABI mismatch vs cuda/afd_engine_api.h");
}

pub const AfdModelDims = extern struct {
    layers: u32,
    hidden: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    q_lora: u32,
    kv_lora: u32,
    moe_inter: u32,
    experts: u32,
    topk: u32,
    vocab: u32,
    dense_layers: u32,
    fp4_mode: u32,
    fp8_wire_min_rows: u32,
};

pub const AfdSegIn = extern struct {
    slot_id: u32,
    pos_start: u32,
    n_tokens: u32,
    rewind_base: u32,
    rewind_kept: u32,
    lookback_len: u32,
    lookback: [3]u32,
    tokens: [*]const u32,
};

pub const AfdDsparkAsk = extern struct {
    slot_id: u32,
    anchor: u32,
    start_pos: u64,
    seed: u64,
    pos0: u64,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    sampled: u32,
    need_cands: u32,
};

pub const AfdHealthInfo = extern struct {
    ok: u32,
    local_layers: u32,
    max_slots: u32,
    max_context: u32,
    transport: u32,
    pingpong: u32,
    intra_pingpong: u32,
    active_snapshots: u32,

    gpu_alloc_bytes: [2]u64,
    gpu_vram_used_bytes: [2]u64,
    gpu_vram_peak_bytes: [2]u64,
    gpu_vram_total_bytes: [2]u64,
    host_rss_bytes: u64,
    host_hwm_bytes: u64,
    engram_bytes: u64,
    snapshot_bytes: u64,

    mac_worker_pid: u32,
    mac_start_layer: u32,
    mac_simulate_256gb: u32,
    pad0: u32,
    mac_metal_active_bytes: u64,
    mac_metal_peak_bytes: u64,
    mac_metal_limit_bytes: u64,
    mac_phys_cur_bytes: u64,
    mac_phys_peak_bytes: u64,
    mac_reserve_overflows: u64,
    mac_max_mid_pass_growth: u64,

    window_calls: u64,
    window_rows: u64,
    pingpong_calls: u64,
    prefill_calls: u64,
    dspark_calls: u64,
    us_engram: u64,
    us_l0_to_k: u64,
    us_upper_total: u64,
    us_rtx_upper_only: u64,
    us_mac_gpu: u64,
    us_mac_wall: u64,
    us_wire_rtt: u64,
    us_lm_head: u64,
    us_dspark: u64,
    us_prefill_lower: u64,
    us_prefill_upper_rtx: u64,
    us_prefill_mac_rpc: u64,
    wire_bytes_tx: u64,
    wire_bytes_rx: u64,

    fp8_wire_calls: u64,
    us_overlap_saved: u64,
    overlap_hidden_ratio: f64,

    us_coord_shared_expert: u64 = 0,
    us_recv_blocked: u64 = 0,
    window_row_buckets: [5]u64 = .{ 0, 0, 0, 0, 0 },
};

comptime {
    if (@sizeOf(AfdHealthInfo) != 432) @compileError("AfdHealthInfo ABI mismatch vs cuda/afd_engine_api.h");
}

pub extern "c" fn afd_init(cfg: *const AfdConfig) ?*anyopaque;
pub extern "c" fn afd_shutdown(handle: *anyopaque) void;
pub extern "c" fn afd_get_model_dims(handle: *anyopaque, out: *AfdModelDims) c_int;

// Mirrors AfdImageIn / afd_prefill_vision / afd_has_vision in cuda/dsv41_vision_api.h.
pub const AfdImageIn = extern struct {
    at: u32,
    tokens: u32,
    gh: u32,
    gw: u32,
    pixels: [*]const f32,
};

comptime {
    if (@sizeOf(AfdImageIn) != 24) @compileError("AfdImageIn ABI mismatch vs cuda/dsv41_vision_api.h");
}

pub extern "c" fn afd_prefill(
    handle: *anyopaque,
    slot_id: u32,
    ids: [*]const u32,
    total_len: u32,
    out_resumed_len: *u32,
    out_taps_rows: *u32,
    out_last_logits: [*]f32,
) c_int;

pub extern "c" fn afd_prefill_vision(
    handle: *anyopaque,
    slot_id: u32,
    ids: [*]const u32,
    total_len: u32,
    images: [*]const AfdImageIn,
    n_images: u32,
    out_resumed_len: *u32,
    out_taps_rows: *u32,
    out_last_logits: [*]f32,
) c_int;

pub extern "c" fn afd_has_vision(handle: *anyopaque) c_int;

pub extern "c" fn afd_prefill_many(
    handle: *anyopaque,
    slot_ids: [*]const u32,
    ids_ptrs: [*]const [*]const u32,
    lens: [*]const u32,
    n_prompts: u32,
    out_last_logits: [*]f32,
) c_int;

pub extern "c" fn afd_window(
    handle: *anyopaque,
    segs: [*]const AfdSegIn,
    n_segs: u32,
    out_logits: [*]f32,
) c_int;

pub extern "c" fn afd_slot_keep(handle: *anyopaque, slot_id: u32, base_pos: u32, kept_count: u32) c_int;
pub extern "c" fn afd_slot_release(handle: *anyopaque, slot_id: u32) c_int;

pub extern "c" fn afd_dspark_ingest(
    handle: *anyopaque,
    slot_id: u32,
    start_pos: u64,
    row_offset: u32,
    n_rows: u32,
    from_prefill: c_int,
) c_int;

pub extern "c" fn afd_dspark_propose(
    handle: *anyopaque,
    asks: [*]const AfdDsparkAsk,
    n_asks: u32,
    block_n: u32,
    out_drafts: [*]u32,
    out_conf: [*]f32,
    out_cand: ?[*]i32,
    out_base: ?[*]f32,
) c_int;

pub extern "c" fn afd_dspark_reset(handle: *anyopaque, slot_id: u32) void;
pub extern "c" fn afd_dspark_markov_w1(handle: *anyopaque) ?[*]const u16;
pub extern "c" fn afd_dspark_markov_w2(handle: *anyopaque) ?[*]const u16;
pub extern "c" fn afd_dspark_conf_w(handle: *anyopaque) ?[*]const f32;

pub extern "c" fn afd_health(handle: *anyopaque, out: *AfdHealthInfo) c_int;
pub extern "c" fn afd_reset_stats(handle: *anyopaque) void;
pub extern "c" fn afd_set_runtime_opts(handle: *anyopaque, transport: c_int, pingpong: c_int, intra_pingpong: c_int) c_int;
