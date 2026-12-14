// SPDX-License-Identifier: Apache-2.0
//! C ABI bindings for libergo_hybrid_afd.so (Blackwell CUDA + Apple Silicon Metal 4 Hybrid AFD).
//! 100% ABI-compatible with cuda/afd_engine_api.h.
const std = @import("std");

pub const AFD_API_MAX_SLOTS: u32 = 16;
pub const AFD_API_MAX_ROWS: u32 = 128;
pub const AFD_API_DSPARK_CAND: u32 = 64;

pub const AFD_LINK_SINGLE_10GBE: u32 = 0;
pub const AFD_LINK_DUAL_10GBE_STRIPED: u32 = 1;
pub const AFD_ERR_KV_EXHAUSTED: c_int = -3;

pub const LinkTopology = struct {
    abi_code: u32,
    name: []const u8,
    dual_peer: bool,
};

/// Parse `AFD_LINK_TOPOLOGY` across all supported single-Mac and EP=2 dual-Mac transports:
///   - `single_10gbe` / `0`     -> single peer TCP (10GbE / 2.5GbE + optional TB5 RDMA/TCP)
///   - `single_40g_usb4`        -> single peer 40Gbps USB4 IP-over-Thunderbolt TCP
///   - `dual_10gbe_striped` / `1` -> dual direct 10GbE striped EP=2 (Rank 0 + Rank 1)
///   - `dual_40g_usb4`          -> dual direct 40Gbps USB4 striped EP=2 (Rank 0 + Rank 1)
pub fn parseLinkTopology(raw: []const u8) LinkTopology {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "dual_40g_usb4")) {
        return .{
            .abi_code = AFD_LINK_DUAL_10GBE_STRIPED,
            .name = "dual_40g_usb4",
            .dual_peer = true,
        };
    }
    if (std.ascii.eqlIgnoreCase(s, "dual_10gbe_striped") or std.mem.eql(u8, s, "1")) {
        return .{
            .abi_code = AFD_LINK_DUAL_10GBE_STRIPED,
            .name = "dual_10gbe_striped",
            .dual_peer = true,
        };
    }
    if (std.ascii.eqlIgnoreCase(s, "single_40g_usb4")) {
        return .{
            .abi_code = AFD_LINK_SINGLE_10GBE,
            .name = "single_40g_usb4",
            .dual_peer = false,
        };
    }
    return .{
        .abi_code = AFD_LINK_SINGLE_10GBE,
        .name = "single_10gbe",
        .dual_peer = false,
    };
}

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
    if (@sizeOf(AfdModelDims) != 56) @compileError("AfdModelDims ABI mismatch vs cuda/afd_engine_api.h");
    if (@sizeOf(AfdSegIn) != 48) @compileError("AfdSegIn ABI mismatch vs cuda/afd_engine_api.h");
    if (@sizeOf(AfdDsparkAsk) != 56) @compileError("AfdDsparkAsk ABI mismatch vs cuda/afd_engine_api.h");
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

pub extern "c" fn afd_prefill(
    handle: *anyopaque,
    slot_id: u32,
    ids: [*]const u32,
    total_len: u32,
    out_resumed_len: *u32,
    out_taps_rows: *u32,
    out_last_logits: [*]f32,
) c_int;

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
pub extern "c" fn afd_run_rank1_daemon(cfg: *const AfdConfig) c_int;

pub fn totalVramUsed(hi: *const AfdHealthInfo) u64 {
    return hi.gpu_vram_used_bytes[0] + hi.gpu_vram_used_bytes[1];
}

pub fn totalVramPeak(hi: *const AfdHealthInfo) u64 {
    return hi.gpu_vram_peak_bytes[0] + hi.gpu_vram_peak_bytes[1];
}

pub fn totalVramLimit(hi: *const AfdHealthInfo) u64 {
    return hi.gpu_vram_total_bytes[0] + hi.gpu_vram_total_bytes[1];
}

// ============================================================================
// ABI & Topology Unit Tests (`zig test coordinators/ergo/c_abi.zig`)
// ============================================================================

test "AfdConfig and ABI struct sizes and offsets match cuda/afd_engine_api.h" {
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(AfdConfig));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(AfdConfig, "prefix_cache_bytes"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(AfdConfig, "link_topology"));
    try std.testing.expectEqual(@as(usize, 70), @offsetOf(AfdConfig, "tp_size"));
    try std.testing.expectEqual(@as(usize, 72), @offsetOf(AfdConfig, "peer1_host"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AfdModelDims));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(AfdSegIn));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(AfdDsparkAsk));
}

test "parseLinkTopology handles all 4 single and dual topologies" {
    const s10 = parseLinkTopology("single_10gbe");
    try std.testing.expectEqual(AFD_LINK_SINGLE_10GBE, s10.abi_code);
    try std.testing.expectEqualStrings("single_10gbe", s10.name);
    try std.testing.expect(!s10.dual_peer);

    const s40 = parseLinkTopology("single_40g_usb4");
    try std.testing.expectEqual(AFD_LINK_SINGLE_10GBE, s40.abi_code);
    try std.testing.expectEqualStrings("single_40g_usb4", s40.name);
    try std.testing.expect(!s40.dual_peer);

    const d10 = parseLinkTopology("dual_10gbe_striped");
    try std.testing.expectEqual(AFD_LINK_DUAL_10GBE_STRIPED, d10.abi_code);
    try std.testing.expectEqualStrings("dual_10gbe_striped", d10.name);
    try std.testing.expect(d10.dual_peer);

    const d40 = parseLinkTopology("DUAL_40G_USB4");
    try std.testing.expectEqual(AFD_LINK_DUAL_10GBE_STRIPED, d40.abi_code);
    try std.testing.expectEqualStrings("dual_40g_usb4", d40.name);
    try std.testing.expect(d40.dual_peer);

    const num1 = parseLinkTopology("1");
    try std.testing.expectEqual(AFD_LINK_DUAL_10GBE_STRIPED, num1.abi_code);
    try std.testing.expect(num1.dual_peer);
}
