// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD3) coordinator adapter for Qwen4-35B-A3B (FP8 & BF16) over `afd_common`.
const std = @import("std");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;

pub const AFD_WIRE_MAGIC: u32 = wire.AFD3_WIRE_MAGIC;
pub const AFD_QUANT_FP8B128: u32 = wire.AFD_QUANT_FP8B128;
pub const AFD_QUANT_BF16: u32 = wire.AFD_QUANT_BF16;

pub const WireHdr = wire.WireHdr;
pub const HelloResp = wire.HelloResp;
pub const ModelInfoResp = wire.ModelInfoResp;
pub const MoeReqMeta = wire.MoeReqMeta;
pub const MoeRespMeta = wire.MoeRespMeta;
pub const HealthResp = wire.Afd3HealthResp;
pub const RowBucketStats = stats_http.RowBucketStats;
pub const GlobalStats = stats_http.GlobalStats;

pub const rowBucketIndex = stats_http.rowBucketIndex;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{
    .local_layers = 40,
    .quant_mode = AFD_QUANT_FP8B128,
});
pub var cuda_graph_enabled: std.atomic.Value(u32) = .init(0);
pub var cuda_graph_captures: std.atomic.Value(u64) = .init(0);
pub var cuda_graph_hits: std.atomic.Value(u64) = .init(0);
pub var dflash_max_k: std.atomic.Value(u32) = .init(0);
var active_client_ptr: std.atomic.Value(usize) = .init(0);

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .bucketed,
    .family_name = "qwen4_moe",
};

pub fn sampleGpuVramPeak() u64 {
    return global_stats.sampleGpuVramPeak();
}

pub fn setDrafterEnabled(enabled: bool) void {
    global_stats.setDrafterEnabled(enabled);
}

pub fn recordDrafterStep(accepted: bool) void {
    global_stats.recordDrafterStep(accepted);
}

pub fn setCudaTuningState(loaded: bool, gemv_bf16_nw: u32) void {
    global_stats.setCudaTuningState(loaded, gemv_bf16_nw);
}

pub fn setCudaGraphEnabled(enabled: bool) void {
    cuda_graph_enabled.store(if (enabled) 1 else 0, .release);
}

pub fn recordCudaGraphCapture() void {
    _ = cuda_graph_captures.fetchAdd(1, .monotonic);
}

pub fn recordCudaGraphHit() void {
    _ = cuda_graph_hits.fetchAdd(1, .monotonic);
}

pub fn setDFlashMaxK(max_k: u32) void {
    dflash_max_k.store(max_k, .release);
}

pub fn resetStats() void {
    global_stats.resetCounters();
    cuda_graph_captures.store(0, .release);
    cuda_graph_hits.store(0, .release);
    const p = active_client_ptr.load(.acquire);
    if (p != 0) {
        const c: *Client = @ptrFromInt(p);
        c.sendResetStats() catch {};
    }
}

pub fn formatStatsJson(a: std.mem.Allocator) ![]u8 {
    var mh: stats_http.MacHealthSnapshot = .{};
    const p = active_client_ptr.load(.acquire);
    if (p != 0) {
        const c: *Client = @ptrFromInt(p);
        if (c.queryHealth()) |h| {
            global_stats.mac_metal_peak_bytes.store(h.metal_peak_bytes, .release);
            global_stats.mac_phys_peak_bytes.store(h.phys_peak_bytes, .release);
            global_stats.mac_reserve_overflows.store(h.reserve_overflows, .release);
            mh = .{
                .status = h.status,
                .num_remote_layers = h.num_remote_layers,
                .metal_active_bytes = h.metal_active_bytes,
                .metal_peak_bytes = h.metal_peak_bytes,
                .phys_cur_bytes = h.phys_cur_bytes,
                .phys_peak_bytes = h.phys_peak_bytes,
                .reserve_overflows = h.reserve_overflows,
                .max_mid_pass_growth = h.max_mid_pass_growth,
                .moe_calls = h.moe_calls,
            };
        } else |_| {}
        c.inner.refreshWorkerInfo(&global_stats);
    }
    const base = try stats_http.formatStatsJson(a, &global_stats, STATS_SPEC, mh);
    const close_idx = std.mem.lastIndexOfScalar(u8, base, '}') orelse return base;
    defer a.free(base);
    return std.fmt.allocPrint(
        a,
        "{s},\"cuda_graph_enabled\":{},\"cuda_graph_captures\":{d},\"cuda_graph_hits\":{d},\"dflash_proposals\":{d},\"dflash_max_k\":{d}}}",
        .{
            base[0..close_idx],
            cuda_graph_enabled.load(.acquire) != 0,
            cuda_graph_captures.load(.monotonic),
            cuda_graph_hits.load(.monotonic),
            global_stats.dflash_proposals.load(.acquire),
            dflash_max_k.load(.acquire),
        },
    );
}

pub fn envWorkerSpec() ?[]const u8 {
    if (std.c.getenv("AFD_WORKER")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return s;
    }
    if (std.c.getenv("TF_AFD_REMOTE")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return s;
    }
    return null;
}

pub fn parseLocalMaskStrict(total_layers: usize, has_worker: bool) !u64 {
    const full: u64 = if (total_layers >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(total_layers)) - 1;
    if (!has_worker) return full;
    if (std.c.getenv("AFD_LOCAL_LAYER_MASK")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) {
            const parsed = std.fmt.parseInt(u64, s, 0) catch return error.InvalidLocalLayerMask;
            return parsed & full;
        }
    }
    if (std.c.getenv("AFD_LOCAL_LAYERS") orelse std.c.getenv("TF_AFD_LOCAL_LAYERS")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) {
            const k = std.fmt.parseInt(usize, s, 10) catch return error.InvalidLocalLayerCount;
            if (k == 0) return 0;
            if (k >= total_layers) return full;
            return (@as(u64, 1) << @intCast(k)) - 1;
        }
    }
    return full;
}

pub fn parseLocalMask(total_layers: usize, has_worker: bool) u64 {
    return parseLocalMaskStrict(total_layers, has_worker) catch {
        const full: u64 = if (total_layers >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(total_layers)) - 1;
        return full;
    };
}

pub const Client = struct {
    inner: *wire.Client,
    pending: [2]wire.PendingRpc = undefined,
    pingpong: bool = true,
    pingpong_min_rows: usize = 2,
    worker_cap_flags: u32 = wire.AFD_CAP_PINGPONG,

    pub fn pipelineConfig(self: *const Client) pipeline.PipelineConfig {
        return .{
            .enabled = self.pingpong,
            .min_rows = self.pingpong_min_rows,
            .worker_cap_flags = self.worker_cap_flags,
        };
    }

    pub fn open(spec: []const u8, hidden: usize, inter: usize, experts: usize, topk: usize, layers: usize, quant_mode: u32, remote_mask: u64) !Client {
        const hp = try wire.parseHostPort(spec, wire.AFD_DEFAULT_PORT);
        const pingpong = pipeline.envPingPongEnabled();
        const pingpong_min_rows = pipeline.envMinRows();
        const inner = try wire.Client.open(std.heap.c_allocator, .{
            .host = hp.host,
            .port = hp.port,
            .magic = AFD_WIRE_MAGIC,
            .hidden = hidden,
            .topk = topk,
            .open_ctrl_socket = true,
            .wts_prescaled = true,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .prefill_compress = false,
            .fp8_wire = false,
            .max_prefill_buf_rows = 0,
            .tx_flat_bytes = 0,
            .socket_buf_bytes = 4 * 1024 * 1024,
            .busy_poll_us = 50,
            .connect_retries = 1,
            .io_timeout_sec = 120,
            .ctrl_timeout_sec = 120,
            .load_codec = false,
            .warn_busy_poll = true,
        });
        errdefer inner.deinit();

        const info = try inner.queryModelInfo();
        if (info.hidden_dim != hidden or info.inter_dim != inter or info.num_experts != experts or info.topk != topk or info.total_layers != layers or info.fp4_mode != quant_mode) {
            std.log.err("qwen4_afd: worker mismatch H={d}/{d} I={d}/{d} E={d}/{d} K={d}/{d} L={d}/{d} mode={d}/{d}", .{
                info.hidden_dim, hidden, info.inter_dim, inter, info.num_experts, experts, info.topk, topk, info.total_layers, layers, info.fp4_mode, quant_mode,
            });
            return error.AfdWorkerModelMismatch;
        }
        inner.has_worker_info = (info.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;
        const worker_caps: u32 = if (info.cap_flags != 0) info.cap_flags else wire.AFD_CAP_PINGPONG;
        global_stats.pingpong_enabled.store(pingpong and ((worker_caps & wire.AFD_CAP_PINGPONG) != 0), .release);

        const health = try inner.queryHealthAfd3();
        if ((health.remote_mask & remote_mask) != remote_mask) {
            std.log.err("qwen4_afd: worker missing remote layers want=0x{x} have=0x{x}", .{ remote_mask, health.remote_mask });
            return error.AfdWorkerLayerMismatch;
        }
        if (inner.has_worker_info) inner.refreshWorkerInfo(&global_stats);

        std.log.info("qwen4_afd: connected to Mac worker {s} (mode={d}, remote_mask=0x{x}, pingpong={}@{d}, mac_metal={d:.2} GiB)", .{
            spec,
            quant_mode,
            remote_mask,
            pingpong,
            pingpong_min_rows,
            @as(f64, @floatFromInt(health.metal_active_bytes)) / @as(f64, 1 << 30),
        });
        return .{
            .inner = inner,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .worker_cap_flags = worker_caps,
        };
    }

    pub fn registerGlobal(self: *Client) void {
        active_client_ptr.store(@intFromPtr(self), .release);
    }

    pub fn close(self: *Client) void {
        if (active_client_ptr.load(.acquire) == @intFromPtr(self)) {
            active_client_ptr.store(0, .release);
        }
        self.inner.deinit();
    }

    pub fn queryModelInfo(self: *Client) !ModelInfoResp {
        return self.inner.queryModelInfo();
    }

    pub fn queryHealth(self: *Client) !HealthResp {
        return self.inner.queryHealthAfd3();
    }

    pub fn sendResetStats(self: *Client) !void {
        return self.inner.sendResetStats();
    }

    pub fn sendMoe(self: *Client, layer_id: usize, mb: usize, n_rows: usize, is_prefill: bool, ids: []const u32, wts: []const f32, x_bf16: []const u16) !void {
        if (n_rows == 0 or n_rows > wire.AFD_MAX_PREFILL_ROWS) return error.AfdInvalidRequest;
        const lane = mb & 1;
        self.pending[lane] = try self.inner.sendMoe(
            lane,
            @intCast(layer_id),
            @intCast(n_rows),
            @ptrCast(ids.ptr),
            wts.ptr,
            x_bf16.ptr,
            is_prefill,
            &global_stats,
        );
    }

    pub fn recvMoe(self: *Client, mb: usize, n_rows: usize, y_bf16: []u16) !void {
        const lane = mb & 1;
        if (self.pending[lane].n_rows != n_rows) return error.AfdProtocolError;
        _ = try self.inner.recvMoe(self.pending[lane], y_bf16.ptr, &global_stats);
    }
};
