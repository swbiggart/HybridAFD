// SPDX-License-Identifier: Apache-2.0
//! Native server entry point for Amazon Ergo (1.1T / 55B Active MXFP4) HybridAFD CUDA Coordinator.
const std = @import("std");
const api = @import("engine_api");
const host = @import("dsv41");
const backend = @import("backend.zig");
const c_abi = @import("c_abi.zig");
const dspark_adaptive = @import("dspark_adaptive.zig");
const wire = @import("afd_common").afd_client;

const serve_lanes = host.serve_lanes;
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"cuda"};
pub const families: []const api.Family = &.{.{ .model_type = "ergo", .formats = &.{"mxfp4"}, .raw_text = false }};

pub const DEFAULT_LOCAL_LAYERS: u32 = 16; // L0 dense + L1..L15 MoE on GPU, L16..L63 on Mac (10 for 1M ctx, 19 for DGX Spark)
pub const MIN_LOCAL_LAYERS: u32 = 1;
pub const MAX_LOCAL_LAYERS: u32 = 63;
pub const DEFAULT_CONTEXT_TOKENS: u32 = 131072;
pub const MAX_CONTEXT_TOKENS: u32 = 1048576; // 1M context (16 global KV layers = 64 KiB/tok = 64 GiB)

pub fn chip(_: Allocator) ?[]const u8 {
    return "CUDA Blackwell + Apple Silicon HybridAFD (Ergo 1.1T MXFP4)";
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn envStr(name: [*:0]const u8, fallback: []const u8) []const u8 {
    const raw = std.c.getenv(name) orelse return fallback;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else fallback;
}

fn envU32(name: [*:0]const u8, fallback: u32) u32 {
    const raw = std.c.getenv(name) orelse return fallback;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (s.len == 0) return fallback;
    return std.fmt.parseInt(u32, s, 10) catch fallback;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "ergo")) {
        problem.* = try std.fmt.allocPrint(a, "this HybridAFD build serves ergo checkpoints only, not {s}", .{o.model_type});
        return null;
    }

    if (std.c.getenv("TF_DSV41_DRAFT_PLAIN_STREAMS") == null) {
        _ = setenv("TF_DSV41_DRAFT_PLAIN_STREAMS", "0", 0);
    }

    const peer_host = envStr("AFD_PEER_HOST", "127.0.0.1");
    const peer_port: u16 = @intCast(@min(envU32("AFD_PEER_PORT", 29950), 65535));
    const transport: u16 = 0; // TCP only
    const mtu = envU32("AFD_MTU", 1500);
    const local_layers = std.math.clamp(envU32("AFD_LOCAL_LAYERS", DEFAULT_LOCAL_LAYERS), MIN_LOCAL_LAYERS, MAX_LOCAL_LAYERS);
    const tp_size: u16 = if (envU32("AFD_TP_SIZE", 2) == 1) 1 else 2;
    const pingpong = envU32("AFD_PINGPONG", 1);
    const intra_pingpong = envU32("AFD_INTRA_PINGPONG", 1);
    const prefill_compress = envU32("AFD_PREFILL_COMPRESS", 1);
    const stats_port: u16 = @intCast(@min(envU32("AFD_STATS_PORT", 8091), 65535));
    const stats_bind_lan = wire.envBool("AFD_STATS_BIND_LAN", false);
    const no_mtp = wire.envBool("AFD_NO_MTP", false);
    const use_dspark_env = wire.envBool("AFD_USE_DSPARK", true);
    const drafts_enabled = o.drafts and !no_mtp and use_dspark_env;
    const dspark_block = std.math.clamp(envU32("AFD_DSPARK_BLOCK", dspark_adaptive.DEFAULT_BLOCK), 1, dspark_adaptive.MAX_BLOCK);
    const dspark_policy = dspark_adaptive.Policy.parse(envStr("AFD_DSPARK_POLICY", "adaptive"));
    const dspark_min_k = std.math.clamp(envU32("AFD_DSPARK_MIN_K", 1), 1, dspark_block);
    const dspark_window = envU32("AFD_DSPARK_WINDOW", 1024);
    const dspark_noise_tok = envU32("AFD_DSPARK_NOISE_TOK", 4);

    const topo = c_abi.parseLinkTopology(envStr("AFD_LINK_TOPOLOGY", "single_10gbe"));
    const peer1_host = envStr("AFD_PEER1_HOST", "");
    const peer1_port: u16 = @intCast(@min(envU32("AFD_PEER1_PORT", peer_port), 65535));
    const nic0_iface = envStr("AFD_NIC0_IFACE", "");
    const nic0_src_ip = envStr("AFD_NIC0_SRC_IP", "");
    const nic1_iface = envStr("AFD_NIC1_IFACE", "");
    const nic1_src_ip = envStr("AFD_NIC1_SRC_IP", "");

    const slots: u32 = @max(1, @min(o.lanes, c_abi.AFD_API_MAX_SLOTS));
    const default_ctx = std.math.clamp(envU32("AFD_MAX_CONTEXT", DEFAULT_CONTEXT_TOKENS), 2048, MAX_CONTEXT_TOKENS);
    const max_context: u32 = if (o.context) |c_val| @intCast(@max(2048, @min(c_val, MAX_CONTEXT_TOKENS))) else default_ctx;
    const cache_bytes: u64 = if (o.prompt_cache_gib) |g|
        @intFromFloat(@max(g, 0.0) * @as(f64, @floatFromInt(@as(u64, 1) << 30)))
    else if (std.c.getenv("AFD_PREFIX_CACHE_GIB") != null)
        @as(u64, envU32("AFD_PREFIX_CACHE_GIB", 0)) << 30
    else
        0;

    std.log.info("ergo hybrid-afd opening: peer={s}:{d} topo={s} peer1={s}:{d} transport=tcp mtu={d} K={d} tp={d} slots={d} ctx={d} pp={d} intra_pp={d} drafts={} dspark={d}/{s}", .{
        peer_host,
        peer_port,
        topo.name,
        if (peer1_host.len > 0) peer1_host else "-",
        peer1_port,
        mtu,
        local_layers,
        tp_size,
        slots,
        max_context,
        pingpong,
        intra_pingpong,
        drafts_enabled,
        dspark_block,
        dspark_policy.name(),
    });

    const b = backend.Backend.open(gpa, .{
        .ckpt_dir = o.dir,
        .peer_host = peer_host,
        .peer_port = peer_port,
        .transport = transport,
        .mtu = mtu,
        .local_layers = local_layers,
        .tp_size = tp_size,
        .slots = slots,
        .max_context = max_context,
        .pingpong = pingpong,
        .intra_pingpong = intra_pingpong,
        .drafts = drafts_enabled,
        .prefill_compress = prefill_compress,
        .dspark_block = dspark_block,
        .dspark_policy = dspark_policy,
        .dspark_min_k = dspark_min_k,
        .dspark_window = dspark_window,
        .dspark_noise_tok = dspark_noise_tok,
        .prefix_cache_bytes = cache_bytes,
        .stats_port = stats_port,
        .stats_bind_lan = stats_bind_lan,
        .link_topology = topo.abi_code,
        .link_topology_name = topo.name,
        .peer1_host = peer1_host,
        .peer1_port = peer1_port,
        .nic0_iface = nic0_iface,
        .nic0_src_ip = nic0_src_ip,
        .nic1_iface = nic1_iface,
        .nic1_src_ip = nic1_src_ip,
    }) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "Ergo HybridAFD engine failed to open {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };

    const s = serve_lanes.Served.open(gpa, io, b.model(), o.dir, @intCast(max_context)) catch |e| {
        b.model().close(b);
        problem.* = try std.fmt.allocPrint(a, "Ergo HybridAFD lanes failed to start ({s})", .{@errorName(e)});
        return null;
    };
    return .{ .engine = s.engine(), .close = serve_lanes.Served.close, .ctx = s, .halt = serve_lanes.Served.halt };
}
