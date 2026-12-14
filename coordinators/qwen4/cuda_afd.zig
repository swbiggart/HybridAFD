// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD3) coordinator adapter for Qwen4-35B-A3B (FP8 & BF16) over `afd_common`.
const std = @import("std");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;

pub const AFD_WIRE_MAGIC: u32 = wire.AFD3_WIRE_MAGIC;
pub const AFD_QUANT_MXFP4: u32 = wire.AFD_QUANT_MXFP4;
pub const AFD_QUANT_NVFP4: u32 = wire.AFD_QUANT_NVFP4;
pub const AFD_QUANT_FP8B128: u32 = wire.AFD_QUANT_FP8B128;
pub const AFD_QUANT_BF16: u32 = wire.AFD_QUANT_BF16;

pub fn qwen4Spec() common.expert_contract.ContractSpec {
    return .{
        .architecture = common.expert_contract.arch_standard_moe,
        .routing_revision = common.expert_contract.arch_standard_moe,
        .vocabulary = 248320,
        .routed_scale_bits = @bitCast(@as(f32, 1.0)),
        .allowed_layers = (@as(u128, 1) << 40) - 1,
        .num_experts = 256,
        .router_prefix_fmt = "model.language_model.layers.{d}.mlp.gate.",
        .has_bias = false,
    };
}

pub fn qwen4SupportedPair(local: u32, peer: u32) bool {
    return (local == AFD_QUANT_FP8B128 and peer == AFD_QUANT_BF16) or
        (local == AFD_QUANT_BF16 and peer == AFD_QUANT_FP8B128);
}

pub const RemoteQuantPolicy = wire.RemoteQuantPolicy;
pub const quantModeName = wire.quantModeName;
pub const parseQuantModeStrict = wire.parseQuantModeStrict;
pub const resolveRemoteQuantPolicy = wire.resolveRemoteQuantPolicy;
pub const resolveRemoteQuantFromEnv = wire.resolveRemoteQuantFromEnv;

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

pub fn envLocalFp8WeightsDir() ?[]const u8 {
    if (std.c.getenv("AFD_LOCAL_FP8_WEIGHTS_DIR")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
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

    pub fn open(
        spec: []const u8,
        hidden: usize,
        inter: usize,
        experts: usize,
        topk: usize,
        layers: usize,
        local_quant: u32,
        expected_remote_quant: u32,
        remote_mask: u64,
        proof: ?@import("afd_common").expert_contract.Evidence,
    ) !Client {
        const ec = @import("afd_common").expert_contract;
        const hp = try wire.parseHostPort(spec, wire.AFD_DEFAULT_PORT);
        const pingpong = pipeline.envPingPongEnabled();
        const pingpong_min_rows = pipeline.envMinRowsWithDefault(pipeline.DEFAULT_PINGPONG_MIN_ROWS);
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
        try wire.requireModel(info, hidden, inter, experts, topk, layers, expected_remote_quant);
        if ((local_quant != expected_remote_quant) != (proof != null)) return error.ExpertContractRequired;
        var bound_verifier: ?ec.BoundVerifier = null;
        if (proof) |local| {
            if (local.quant != local_quant or local.mask_lo != remote_mask or local.mask_hi != 0)
                return error.InvalidExpertContract;
            bound_verifier = .{
                .local = local,
                .spec = qwen4Spec(),
                .pair_fn = qwen4SupportedPair,
            };
        }
        const verifier_opt: ?wire.ContractVerifier = if (bound_verifier != null)
            .{ .ctx = &bound_verifier.?, .verify_fn = ec.BoundVerifier.verifyPeerBytes }
        else
            null;
        try inner.checkInferenceLanes(info, verifier_opt);
        inner.has_worker_info = (info.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;
        const worker_caps: u32 = if (info.cap_flags != 0) info.cap_flags else wire.AFD_CAP_PINGPONG;
        global_stats.pingpong_enabled.store(pingpong and ((worker_caps & wire.AFD_CAP_PINGPONG) != 0), .release);

        const health = try inner.queryHealthAfd3();
        if (health.status != 0 or (health.remote_mask & remote_mask) != remote_mask) {
            std.log.err("qwen4_afd: worker missing remote layers want=0x{x} have=0x{x}", .{ remote_mask, health.remote_mask });
            return error.AfdWorkerLayerMismatch;
        }
        if (inner.has_worker_info) inner.refreshWorkerInfo(&global_stats);

        const dual_quant = (local_quant != expected_remote_quant);
        if (dual_quant) {
            std.log.info(
                "qwen4_afd: EXPLICIT DUAL-QUANT ACTIVE (cuda_local={s}, mac_remote={s}, wire=bf16_lossless)",
                .{ quantModeName(local_quant), quantModeName(expected_remote_quant) },
            );
        }
        std.log.info("qwen4_afd: connected to Mac worker {s} (local={s}, remote={s}, dual_quant={}, remote_mask=0x{x}, pingpong={}@{d}, mac_metal={d:.2} GiB)", .{
            spec,
            quantModeName(local_quant),
            quantModeName(expected_remote_quant),
            dual_quant,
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
