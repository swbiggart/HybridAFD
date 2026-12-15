// SPDX-License-Identifier: Apache-2.0
//! Native server entry point for DeepSeek-V4.1-Flash HybridAFD CUDA Coordinator.
const std = @import("std");
const api = @import("engine_api");
const host = @import("dsv41");
const backend = @import("backend.zig");
const c_abi = @import("c_abi.zig");
const dspark_adaptive = @import("dspark_adaptive.zig");

const serve_lanes = host.serve_lanes;
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"cuda"};
pub const families: []const api.Family = &.{.{ .model_type = "deepseek_v41", .formats = &.{"fp8"}, .raw_text = false }};

pub fn chip(_: Allocator) ?[]const u8 {
    return "CUDA Blackwell + Apple Silicon HybridAFD";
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

fn envTruthy(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "deepseek_v41")) {
        problem.* = try std.fmt.allocPrint(a, "this HybridAFD build serves deepseek_v41 checkpoints only, not {s}", .{o.model_type});
        return null;
    }

    if (std.c.getenv("TF_DSV41_DRAFT_PLAIN_STREAMS") == null) {
        _ = setenv("TF_DSV41_DRAFT_PLAIN_STREAMS", "0", 0);
    }

    const peer_host = envStr("AFD_PEER_HOST", "127.0.0.1");
    const peer_port: u16 = @intCast(@min(envU32("AFD_PEER_PORT", 29950), 65535));
    const transport: u16 = 0; // TCP only
    const mtu = envU32("AFD_MTU", 1500);
    const local_layers = envU32("AFD_LOCAL_LAYERS", 20);
    const tp_size: u16 = if (envU32("AFD_TP_SIZE", 2) == 1) 1 else 2;
    const pingpong = envU32("AFD_PINGPONG", 1);
    const intra_pingpong = envU32("AFD_INTRA_PINGPONG", 1);
    const prefill_compress = envU32("AFD_PREFILL_COMPRESS", 1);
    const stats_port: u16 = @intCast(@min(envU32("AFD_STATS_PORT", 28131), 65535));
    const stats_bind_lan = blk: {
        const raw = std.mem.trim(u8, envStr("AFD_STATS_BIND_LAN", ""), " \t\r\n");
        break :blk std.mem.eql(u8, raw, "1") or std.ascii.eqlIgnoreCase(raw, "true");
    };
    const dspark_block = std.math.clamp(envU32("AFD_DSPARK_BLOCK", dspark_adaptive.DEFAULT_BLOCK), 1, dspark_adaptive.MAX_BLOCK);
    const dspark_policy = dspark_adaptive.Policy.parse(envStr("AFD_DSPARK_POLICY", "adaptive"));
    const dspark_min_k = std.math.clamp(envU32("AFD_DSPARK_MIN_K", 1), 1, dspark_block);

    const link_topo_str = envStr("AFD_LINK_TOPOLOGY", "single_10gbe");
    const link_topology: u32 = if (std.ascii.eqlIgnoreCase(link_topo_str, "dual_10gbe_striped") or std.mem.eql(u8, link_topo_str, "1"))
        c_abi.AFD_LINK_DUAL_10GBE_STRIPED
    else
        c_abi.AFD_LINK_SINGLE_10GBE;
    const peer1_host = envStr("AFD_PEER1_HOST", "");
    const peer1_port: u16 = @intCast(@min(envU32("AFD_PEER1_PORT", peer_port), 65535));
    const nic0_iface = envStr("AFD_NIC0_IFACE", "");
    const nic0_src_ip = envStr("AFD_NIC0_SRC_IP", "");
    const nic1_iface = envStr("AFD_NIC1_IFACE", "");
    const nic1_src_ip = envStr("AFD_NIC1_SRC_IP", "");

    const slots: u32 = @max(1, @min(o.lanes, 16));
    const default_ctx = envU32("AFD_MAX_CONTEXT", 131072);
    const max_context: u32 = if (o.context) |c_val| @intCast(@max(2048, @min(c_val, 266240))) else default_ctx;
    const cache_bytes: u64 = if (o.prompt_cache_gib) |g|
        @intFromFloat(@max(g, 0.0) * @as(f64, @floatFromInt(@as(u64, 1) << 30)))
    else
        @as(u64, envU32("AFD_PREFIX_CACHE_GIB", 32)) << 30;

    const drafts_enabled = o.drafts and !envTruthy("AFD_NO_MTP") and !envTruthy("TF_AFD_NO_MTP");

    std.log.info("dsv41 hybrid-afd opening: peer={s}:{d} topo={s} peer1={s}:{d} transport=tcp mtu={d} K={d} slots={d} ctx={d} pp={d} intra_pp={d} drafts={} dspark={d}/{s}", .{
        peer_host,
        peer_port,
        if (link_topology == c_abi.AFD_LINK_DUAL_10GBE_STRIPED) "dual_10gbe_striped" else "single_10gbe",
        if (peer1_host.len > 0) peer1_host else "-",
        peer1_port,
        mtu,
        local_layers,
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
        .prefix_cache_bytes = cache_bytes,
        .stats_port = stats_port,
        .stats_bind_lan = stats_bind_lan,
        .link_topology = link_topology,
        .peer1_host = peer1_host,
        .peer1_port = peer1_port,
        .nic0_iface = nic0_iface,
        .nic0_src_ip = nic0_src_ip,
        .nic1_iface = nic1_iface,
        .nic1_src_ip = nic1_src_ip,
        .vision = o.vision != null,
        .image_tokens = if (o.vision) |v| v.image_tokens else 4096,
        .max_images = if (o.vision) |v| v.max_images else 4,
        .io = io,
    }) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "HybridAFD engine failed to open {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };

    const s = serve_lanes.Served.open(gpa, io, b.model(), o.dir, @intCast(max_context)) catch |e| {
        b.model().close(b);
        problem.* = try std.fmt.allocPrint(a, "HybridAFD lanes failed to start ({s})", .{@errorName(e)});
        return null;
    };
    return .{ .engine = s.engine(), .close = serve_lanes.Served.close, .ctx = s, .halt = serve_lanes.Served.halt };
}
