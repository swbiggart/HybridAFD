// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD3) coordinator adapter for MiniMax-M3-NVFP4 over `afd_common`.
const std = @import("std");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;

pub const AFD_WIRE_MAGIC: u32 = wire.AFD3_WIRE_MAGIC;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = wire.AFD_FP8_WIRE_MIN_ROWS;
pub const WireHdr = wire.WireHdr;
pub const HelloResp = wire.HelloResp;
pub const ModelInfoResp = wire.ModelInfoResp;
pub const MoeReqMeta = wire.MoeReqMeta;
pub const MoeRespMeta = wire.MoeRespMeta;
pub const CompHdr = wire.CompHdr;
pub const CompBlock = wire.CompBlock;
pub const HealthResp = wire.Afd3HealthResp;
pub const PendingRpc = wire.PendingRpc;
pub const GlobalStats = stats_http.GlobalStats;

pub const nowNs = wire.nowNs;
pub const envU32 = wire.envU32;
pub const envBool = wire.envBool;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{
    .quant_mode = wire.AFD_QUANT_NVFP4,
    .local_layers = 60,
    .port = 29951,
    .prefill_compress_enabled = true,
});

var active_client_mu: std.atomic.Mutex = .unlocked;
var active_client: ?*Client = null;

fn lockActiveClient() void {
    while (!active_client_mu.tryLock()) std.Thread.yield() catch {};
}

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "MiniMax-M3-NVFP4",
    .drafter_label = "dspark",
    .include_local_mask = true,
    .include_prefill_compress = true,
    .include_host_vram_drafter_worker = true,
};

pub fn setDrafterEnabled(enabled: bool) void {
    global_stats.setDrafterEnabled(enabled);
}

pub fn recordDraftRound(proposed: usize, accepted: usize) void {
    global_stats.recordDraftRound(proposed, accepted);
}

pub fn sampleGpuVramPeak() u64 {
    return global_stats.sampleGpuVramPeak();
}

pub fn formatStatsJson(a: std.mem.Allocator) ![]u8 {
    lockActiveClient();
    if (active_client) |c| c.refreshTelemetry();
    active_client_mu.unlock();
    return stats_http.formatStatsJson(a, &global_stats, STATS_SPEC, null);
}

pub fn resetStats() void {
    global_stats.resetCounters();
}

/// 60-bit residency mask (bit i == 1 => layer i routed experts resident on GPU; 0 => remote worker).
/// When TF_AFD_REMOTE is unset, returns null (all layers local).
pub fn configuredLocalMask() ?u64 {
    if (std.c.getenv("TF_AFD_REMOTE") == null) return null;
    if (std.c.getenv("TF_AFD_LOCAL_MASK")) |ev| {
        const s = std.mem.span(ev);
        const parsed = std.fmt.parseInt(u64, s, 0) catch 0;
        if (parsed != 0) return parsed | 0x7; // L0..2 dense always local
    }
    const k: usize = @min(envU32("TF_AFD_LOCAL_LAYERS", 27), 60);
    const policy_3bit = blk: {
        const ev = std.c.getenv("TF_AFD_POLICY") orelse break :blk false;
        break :blk std.mem.eql(u8, std.mem.span(ev), "3bit_first");
    };
    var mask: u64 = 0x7;
    if (!policy_3bit) {
        if (k > 3) {
            for (3..k) |i| mask |= (@as(u64, 1) << @intCast(i));
        }
        return mask;
    }
    // 3bit_first priority order: L18..45 (28x 3-bit), L17 (mixed), L46..59, L3..16
    const order = [_]u6{
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45,
        17, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
        59, 3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16,
    };
    const n_moe = if (k > 3) k - 3 else 0;
    for (order[0..@min(n_moe, order.len)]) |li| mask |= (@as(u64, 1) << li);
    return mask;
}

pub fn isLocalLayer(layer_id: usize) bool {
    const mask = configuredLocalMask() orelse return true;
    if (layer_id >= 64) return true;
    return ((mask >> @intCast(layer_id)) & 1) != 0;
}

pub const Client = struct {
    a: std.mem.Allocator,
    inner: *wire.Client,
    local_mask: u64,
    total_layers: usize,
    pingpong: bool,
    pingpong_min_rows: usize,
    worker_cap_flags: u32,
    overlap_shared: bool,
    prefill_compress: bool,
    fp8_wire: bool,
    compress_min_rows: usize,

    pub fn pipelineConfig(c: *const Client) pipeline.PipelineConfig {
        return .{
            .enabled = c.pingpong,
            .min_rows = c.pingpong_min_rows,
            .worker_cap_flags = c.worker_cap_flags,
        };
    }

    pub fn initFromEnv(a: std.mem.Allocator, total_layers: usize, hidden: usize, topk: usize, inter: usize, experts: usize) !?*Client {
        const remote_c = std.c.getenv("TF_AFD_REMOTE") orelse return null;
        const hp = try wire.parseHostPort(std.mem.span(remote_c), 29951);
        const local_mask = configuredLocalMask() orelse return null;

        const pingpong = pipeline.envPingPongEnabled();
        // Default min_rows=16 on MiniMax-M3 so C=1 6L DSpark (M<=8) keeps single-lane
        // full H2 spin-wait/prearm (49-55 tok/s) while C=4/C=8 & prefill (M>=16) interleave.
        const pingpong_min_rows: usize = pipeline.envMinRowsWithDefault(pipeline.DEFAULT_AFD3_PINGPONG_MIN_ROWS);
        const overlap_shared = envBool("TF_AFD_OVERLAP_SHARED", true);
        const prefill_compress = envBool("TF_AFD_PREFILL_COMPRESS", false);
        const fp8_wire = envBool("TF_AFD_FP8_WIRE", envBool("AFD_FP8_WIRE", false));
        const compress_min_rows: usize = envU32("TF_AFD_COMPRESS_MIN_ROWS", 128);

        const inner = try wire.Client.open(a, .{
            .host = hp.host,
            .port = hp.port,
            .magic = AFD_WIRE_MAGIC,
            .hidden = hidden,
            .topk = topk,
            .open_ctrl_socket = true,
            .wts_prescaled = false,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .overlap_shared = overlap_shared,
            .prefill_compress = prefill_compress,
            .fp8_wire = fp8_wire,
            .compress_min_rows = compress_min_rows,
            .max_prefill_buf_rows = 2048,
            .tx_flat_bytes = 512 * 1024,
            .socket_buf_bytes = 8 * 1024 * 1024,
            .busy_poll_us = 200,
            .connect_retries = 15,
            .io_timeout_sec = 0,
            .load_codec = true,
        });
        errdefer inner.deinit();

        const hr = try inner.queryHealthAfd3();
        const mi = try inner.queryModelInfo();
        try wire.requireHomogeneous(mi, hidden, inter, experts, topk, total_layers, wire.AFD_QUANT_NVFP4);
        try inner.checkInferenceLanes(mi, null);
        inner.has_worker_info = (mi.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;
        const worker_caps = mi.cap_flags;

        var needed_remote_mask: u64 = 0;
        var n_local: u32 = 0;
        var n_remote: u32 = 0;
        for (0..total_layers) |i| {
            if (((local_mask >> @intCast(i)) & 1) != 0) {
                n_local += 1;
            } else {
                n_remote += 1;
                needed_remote_mask |= (@as(u64, 1) << @intCast(i));
            }
        }
        if (hr.status != 0 or (hr.remote_mask & needed_remote_mask) != needed_remote_mask) {
            std.log.err("[mm3-afd] Mac worker mask mismatch: worker=0x{x}, needed=0x{x}", .{ hr.remote_mask, needed_remote_mask });
            return error.AfdLayerMismatch;
        }

        const c = try a.create(Client);
        c.* = .{
            .a = a,
            .inner = inner,
            .local_mask = local_mask,
            .total_layers = total_layers,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .worker_cap_flags = worker_caps,
            .overlap_shared = overlap_shared,
            .prefill_compress = prefill_compress,
            .fp8_wire = fp8_wire,
            .compress_min_rows = compress_min_rows,
        };

        global_stats.setHost(hp.host, hp.port);
        global_stats.local_mask.store(local_mask, .monotonic);
        global_stats.local_layers.store(n_local, .monotonic);
        global_stats.remote_layers.store(n_remote, .monotonic);
        global_stats.pingpong_enabled.store(pingpong, .monotonic);
        global_stats.overlap_shared_enabled.store(overlap_shared, .monotonic);
        global_stats.prefill_compress_enabled.store(prefill_compress, .monotonic);
        global_stats.fp8_wire_enabled.store(fp8_wire, .monotonic);
        global_stats.mac_metal_active_bytes.store(hr.metal_active_bytes, .monotonic);
        global_stats.mac_metal_peak_bytes.store(hr.metal_peak_bytes, .monotonic);
        global_stats.mac_phys_cur_bytes.store(hr.phys_cur_bytes, .monotonic);
        global_stats.mac_phys_peak_bytes.store(hr.phys_peak_bytes, .monotonic);
        global_stats.mac_reserve_overflows.store(hr.reserve_overflows, .monotonic);
        global_stats.mac_max_mid_pass_growth.store(hr.max_mid_pass_growth, .monotonic);
        if (inner.has_worker_info) inner.refreshWorkerInfo(&global_stats);

        lockActiveClient();
        active_client = c;
        active_client_mu.unlock();
        global_stats.active.store(true, .release);

        std.log.info("[mm3-afd] Connected to Mac Metal worker {s}:{d} (local={d}, remote={d}, mask=0x{x}, mac_metal={d:.2} GiB, pingpong={}@{d}, overlap_shared={}, zstd={}, zlib={})", .{
            hp.host,                                                            hp.port,  n_local,           n_remote,       local_mask,
            @as(f64, @floatFromInt(hr.metal_active_bytes)) / @as(f64, 1 << 30), pingpong, pingpong_min_rows, overlap_shared, inner.codec.zstd_compress != null,
            inner.codec.zlib_uncompress != null,
        });
        return c;
    }

    pub fn deinit(c: *Client) void {
        global_stats.active.store(false, .release);
        lockActiveClient();
        if (active_client == c) active_client = null;
        active_client_mu.unlock();
        c.inner.deinit();
        c.a.destroy(c);
    }

    pub fn health(c: *Client) !HealthResp {
        return c.inner.queryHealthAfd3();
    }

    pub fn modelInfo(c: *Client) !ModelInfoResp {
        return c.inner.queryModelInfo();
    }

    pub fn refreshWorkerInfo(c: *Client) void {
        c.inner.refreshWorkerInfo(&global_stats);
    }

    pub fn refreshTelemetry(c: *Client) void {
        c.inner.refreshTelemetry(&global_stats);
    }

    pub fn sendMoe(
        c: *Client,
        mb_id: usize,
        layer_id: u16,
        n_rows: u32,
        ids: [*]const i32,
        wts: [*]const f32,
        x_bf16: [*]const u16,
        is_prefill: bool,
    ) !PendingRpc {
        return c.inner.sendMoe(mb_id, layer_id, n_rows, @ptrCast(ids), wts, x_bf16, is_prefill, &global_stats);
    }

    pub fn recvMoe(c: *Client, p: PendingRpc, y_bf16_dst: [*]u16) !MoeRespMeta {
        return c.inner.recvMoe(p, y_bf16_dst, &global_stats);
    }
};
