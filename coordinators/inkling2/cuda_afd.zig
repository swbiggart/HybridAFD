// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD1) coordinator adapter for Thinking Machines Inkling-2 (`Mini` & `Small`) over `afd_common`.
const std = @import("std");
const cuda = @import("cuda");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;
const config = @import("config.zig");
const plan = @import("plan.zig");

pub const AFD_WIRE_MAGIC: u32 = wire.AFD_WIRE_MAGIC;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = wire.AFD_FP8_WIRE_MIN_ROWS;
pub const WireHdr = wire.WireHdr;
pub const HelloResp = wire.HelloResp;
pub const ModelInfoResp = wire.ModelInfoResp;
pub const MoeReqMeta = wire.MoeReqMeta;
pub const MoeRespMeta = wire.MoeRespMeta;
pub const HealthResp = wire.HealthResp;
pub const PendingRpc = wire.PendingRpc;
pub const GlobalStats = stats_http.GlobalStats;

pub const nowNs = wire.nowNs;
pub const envU32 = wire.envU32;
pub const envBool = wire.envBool;
pub const parseLayerMask = wire.parseLayerMask;
pub const combinePrefixAndMask = wire.combinePrefixAndMask;
pub const isLocalLayer = wire.isLocalLayer;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{
    .quant_mode = wire.AFD_QUANT_NVFP4,
    .local_layers = 24,
    .port = wire.AFD_DEFAULT_PORT,
    .prefill_compress_enabled = false,
});

var active_client_mu: std.atomic.Mutex = .unlocked;
var active_client: ?*Client = null;

fn lockActiveClient() void {
    while (!active_client_mu.tryLock()) std.Thread.yield() catch {};
}

const STATS_SPEC_MINI: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "Inkling-2-Mini-NVFP4",
    .drafter_label = "dspark",
    .include_local_mask = true,
    .include_prefill_compress = false,
    .include_host_vram_drafter_worker = true,
};

const STATS_SPEC_SMALL: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "Inkling-2-Small-NVFP4",
    .drafter_label = "dspark",
    .include_local_mask = true,
    .include_prefill_compress = false,
    .include_host_vram_drafter_worker = true,
};

pub fn isEnabled() bool {
    return std.c.getenv("TF_AFD_REMOTE") != null;
}

/// Compute the 128-bit local-layer mask from `TF_AFD_LOCAL_LAYERS` + `TF_AFD_LOCAL_LAYER_MASK`.
/// Unless `TF_AFD_ALLOW_REMOTE_MXFP8=1`, any `.mxfp8` boundary layer is automatically forced local
/// on GPU so the Mac Metal 4 worker runs pure NVFP4.
pub fn configuredLocalLayerMask(num_layers: u32, precisions: []const plan.Precision) !u128 {
    var mask = try wire.configuredLocalLayerMaskFromEnv(num_layers);
    const peer_mask = try configuredPeerLayerMask(num_layers);
    const allow_remote_mxfp8 = envBool("TF_AFD_ALLOW_REMOTE_MXFP8", false);
    if (!allow_remote_mxfp8) {
        for (precisions[0..num_layers], 0..) |prec, li| {
            if (prec == .mxfp8 and li < wire.MAX_LAYER_MASK_LAYERS and !isLocalLayer(li, peer_mask)) {
                mask |= (@as(u128, 1) << @intCast(li));
            }
        }
    }
    return mask;
}

/// Optional disjoint layer mask for a second local CUDA peer GPU (`TF_AFD_PEER_LAYER_MASK`).
pub fn configuredPeerLayerMask(layers: u32) !u128 {
    if (std.c.getenv("TF_AFD_PEER_LAYER_MASK")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len > 0) return try wire.parseLayerMask(s, layers);
    }
    return 0;
}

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
    var is_small = false;
    lockActiveClient();
    if (active_client) |c| {
        c.refreshTelemetry();
        is_small = c.total_layers >= 48;
    }
    active_client_mu.unlock();
    const u = cuda.memory.usage(false);
    if (u.peak > 0) _ = global_stats.gpu_vram_peak_bytes.fetchMax(u.peak, .monotonic);
    return stats_http.formatStatsJson(a, &global_stats, if (is_small) STATS_SPEC_SMALL else STATS_SPEC_MINI, null);
}

pub fn resetStats() void {
    global_stats.resetCounters();
}

pub const Client = struct {
    a: std.mem.Allocator,
    inner: *wire.Client,
    hidden: usize,
    topk: usize,
    total_layers: usize,
    local_mask: u128,
    pingpong: bool,
    pingpong_min_rows: usize,
    worker_cap_flags: u32,
    fp8_wire: bool,

    pub fn pipelineConfig(c: *const Client) pipeline.PipelineConfig {
        return .{
            .enabled = c.pingpong,
            .min_rows = c.pingpong_min_rows,
            .worker_cap_flags = c.worker_cap_flags,
        };
    }

    pub fn initFromEnv(a: std.mem.Allocator, text: config.Text, local_mask: u128) !?*Client {
        const remote_c = std.c.getenv("TF_AFD_REMOTE") orelse return null;
        const hp = try wire.parseHostPort(std.mem.span(remote_c), wire.AFD_DEFAULT_PORT);

        const pingpong = pipeline.envPingPongEnabled();
        const pingpong_min_rows: usize = pipeline.envMinRowsWithDefault(pipeline.DEFAULT_PINGPONG_MIN_ROWS);
        const fp8_wire = envBool("TF_AFD_FP8_WIRE", envBool("AFD_FP8_WIRE", false));
        const h: usize = text.hidden;
        const tk: usize = text.topk;

        const inner = try wire.Client.open(a, .{
            .host = hp.host,
            .port = hp.port,
            .magic = AFD_WIRE_MAGIC,
            .hidden = h,
            .topk = tk,
            .open_ctrl_socket = true,
            .wts_prescaled = true,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .overlap_shared = false,
            .prefill_compress = false,
            .fp8_wire = fp8_wire,
            .max_prefill_buf_rows = 2048,
            .tx_flat_bytes = 512 * 1024,
            .socket_buf_bytes = 8 * 1024 * 1024,
            .busy_poll_us = 200,
            .connect_retries = 15,
            .io_timeout_sec = 0,
            .load_codec = false,
        });
        errdefer inner.deinit();

        const mi = try inner.queryModelInfo();
        try wire.requireHomogeneous(mi, h, text.expert_inter, text.experts, tk, text.layers, wire.AFD_QUANT_NVFP4);
        try inner.checkInferenceLanes(mi, null);
        inner.has_worker_info = (mi.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;
        const worker_caps: u32 = if (mi.cap_flags != 0) mi.cap_flags else wire.AFD_CAP_PINGPONG;

        const hr = try inner.queryHealth();
        var n_local: u32 = 0;
        var n_remote: u32 = 0;
        for (0..text.layers) |li| {
            if (isLocalLayer(li, local_mask)) n_local += 1 else n_remote += 1;
        }
        if (hr.status != 0 or hr.num_layers < n_remote) {
            std.log.err("[inkling2-afd] Mac worker layer mismatch: worker(status={d},start={d},n={d}) vs local(remote={d},mask=0x{x})", .{
                hr.status, hr.start_layer, hr.num_layers, n_remote, local_mask,
            });
            return error.AfdLayerMismatch;
        }

        const c = try a.create(Client);
        c.* = .{
            .a = a,
            .inner = inner,
            .hidden = h,
            .topk = tk,
            .total_layers = text.layers,
            .local_mask = local_mask,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .worker_cap_flags = worker_caps,
            .fp8_wire = fp8_wire,
        };

        global_stats.setHost(hp.host, hp.port);
        global_stats.local_mask.store(@truncate(local_mask), .monotonic);
        global_stats.local_layers.store(n_local, .monotonic);
        global_stats.remote_layers.store(n_remote, .monotonic);
        global_stats.pingpong_enabled.store(pingpong and ((worker_caps & wire.AFD_CAP_PINGPONG) != 0), .monotonic);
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

        std.log.info("[inkling2-afd] Connected to Mac Metal worker {s}:{d} (local={d}, remote={d}, mask=0x{x}, H={d}, topk={d}, mac_metal={d:.2} GiB, fp8_wire={}, pingpong={}@{d})", .{
            hp.host,                                                            hp.port,  n_local,  n_remote,          local_mask, h, tk,
            @as(f64, @floatFromInt(hr.metal_active_bytes)) / @as(f64, 1 << 30), fp8_wire, pingpong, pingpong_min_rows,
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

pub const State = struct {
    client: *Client,
    max_rows: usize,
    hx: cuda.HostBuffer,
    hy: cuda.HostBuffer,
    hpick: cuda.HostBuffer,
    hwts: cuda.HostBuffer,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, text: config.Text, local_mask: u128, max_rows: usize) !?*State {
        const client = (try Client.initFromEnv(gpa, text, local_mask)) orelse return null;
        errdefer client.deinit();
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        var hx = try cuda.HostBuffer.alloc(d, max_rows * text.hidden * 2);
        errdefer hx.free();
        var hy = try cuda.HostBuffer.alloc(d, max_rows * text.hidden * 2);
        errdefer hy.free();
        var hpick = try cuda.HostBuffer.alloc(d, max_rows * text.topk * 4);
        errdefer hpick.free();
        var hwts = try cuda.HostBuffer.alloc(d, max_rows * text.topk * 4);
        errdefer hwts.free();
        st.* = .{
            .client = client,
            .max_rows = max_rows,
            .hx = hx,
            .hy = hy,
            .hpick = hpick,
            .hwts = hwts,
        };
        return st;
    }

    pub fn deinit(st: *State, gpa: std.mem.Allocator) void {
        st.hx.free();
        st.hy.free();
        st.hpick.free();
        st.hwts.free();
        st.client.deinit();
        gpa.destroy(st);
    }
};
