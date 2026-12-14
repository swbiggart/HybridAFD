// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD3) coordinator adapter for Tencent/Hy4-flash-FP8 LatentMoE over `afd_common`.
//!
//! Offloads routed FP8-B128 experts on layers `[K..41]` (`hidden = c.latent = 1536`, `topk = 16`)
//! to the Mac Metal 4 worker (`metal/afd_moe_worker.zig`) while overlapping the GPU-resident
//! shared expert (`shared_experts.{gate,up,down}`) and keeping MLA, compressed indexer, iHC,
//! async NVMe Engram, and built-in 5-layer `DFly2` speculative drafter on CUDA.
const std = @import("std");
const cuda = @import("cuda");
const common = @import("afd_common");
const wire = common.afd_client;
const afd3 = common.afd3_session;
const stats_http = common.stats_http;
const config = @import("config.zig");
const policy = @import("afd_policy.zig");

pub const GlobalStats = stats_http.GlobalStats;
pub const isEnabled = policy.isEnabled;
pub const configuredLocalLayers = policy.configuredLocalLayers;
pub const configuredLocalMask = policy.configuredLocalMask;
pub const isLocalLayer = policy.isLocalLayer;
pub const resolveEngramMode = policy.resolveEngramMode;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{
    .quant_mode = wire.AFD_QUANT_FP8B128,
    .local_layers = policy.TOTAL_LAYERS,
    .port = wire.AFD_DEFAULT_PORT,
    .prefill_compress_enabled = false,
});

var active_slot: afd3.Afd3SessionSlot = .{};

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "Tencent/Hy4-flash-FP8",
    .drafter_label = "dfly2",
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
    return active_slot.formatStatsJson(a, &global_stats, STATS_SPEC);
}

pub fn resetStats() void {
    global_stats.resetCounters();
}

/// Pinned host staging + AFD3 session for Hy4-flash remote routed LatentMoE layers `[K..41]`.
pub const AfdState = struct {
    sess: *afd3.Afd3Session,
    d: *const cuda.Driver,
    hx: cuda.HostBuffer, // bf16 [max_rows, latent]
    hy: cuda.HostBuffer, // bf16 [max_rows, latent]
    hids: cuda.HostBuffer, // i32 [max_rows, top_k]
    hwts: cuda.HostBuffer, // f32 [max_rows, top_k]
    max_rows: usize,

    pub fn initIfEnabled(gpa: std.mem.Allocator, d: *const cuda.Driver, c: config.Config, rank: usize, max_rows: usize) !?*AfdState {
        if (rank != 0) return null;
        const local_mask = policy.configuredLocalMask(c.layers) orelse return null;
        const remote_mask = policy.remoteMaskFromLocal(c.layers, local_mask);
        const sess = (try afd3.Afd3Session.openFromEnv(gpa, .{
            .inter = c.expert_width,
            .experts = c.experts,
            .local_quant = wire.AFD_QUANT_FP8B128,
            .tag = "hy4-afd",
            .hidden = c.latent,
            .topk = c.top_k,
            .total_layers = c.layers,
            .local_mask = local_mask,
            .remote_mask = remote_mask,
            .wts_prescaled = true, // `k.route.topk` already applies `routed_scale = 3.998`
            .default_pingpong_min_rows = common.afd_pipeline.DEFAULT_AFD3_PINGPONG_MIN_ROWS,
        }, &global_stats)) orelse return null;
        errdefer sess.deinit(&global_stats);

        const st = try gpa.create(AfdState);
        errdefer gpa.destroy(st);
        var hx = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2);
        errdefer hx.free();
        var hy = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2);
        errdefer hy.free();
        var hids = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4);
        errdefer hids.free();
        const hwts = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4);

        active_slot.bind(sess);
        st.* = .{
            .sess = sess,
            .d = d,
            .hx = hx,
            .hy = hy,
            .hids = hids,
            .hwts = hwts,
            .max_rows = max_rows,
        };
        return st;
    }

    pub fn deinit(st: *AfdState, gpa: std.mem.Allocator) void {
        st.hwts.free();
        st.hids.free();
        st.hy.free();
        st.hx.free();
        active_slot.unbind(st.sess);
        st.sess.deinit(&global_stats);
        gpa.destroy(st);
    }

    /// Execute remote Mac Metal routed LatentMoE for `layer_idx` (`latent_dev: bf16 [rows, c.latent]`,
    /// `picks_dev: i32 [rows, c.top_k]`, `wts_dev: f32 [rows, c.top_k]`) and upload combined result to
    /// `comb_dev: bf16 [rows, c.latent]`. Invokes `runSharedFn(shared_ctx)` on GPU during the RPC
    /// whenever `overlap_shared` is enabled so shared_experts overlaps remote routed experts.
    pub fn runRemoteMoe(
        st: *AfdState,
        s: cuda.Stream,
        c: config.Config,
        layer_idx: usize,
        rows: usize,
        prompt: bool,
        latent_dev: u64,
        picks_dev: u64,
        wts_dev: u64,
        comb_dev: u64,
        shared_ctx: anytype,
        comptime runSharedFn: fn (@TypeOf(shared_ctx)) anyerror!void,
    ) !void {
        if (rows == 0) return;
        if (rows > st.max_rows) return error.TooManyRows;
        const d = st.d;
        const x_bytes = rows * c.latent * 2;
        const ids_bytes = rows * c.top_k * 4;
        const wts_bytes = rows * c.top_k * 4;

        try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hx.bytes.ptr, latent_dev, x_bytes, s.handle), "cuMemcpyDtoHAsync(hy4.hx)");
        try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hids.bytes.ptr, picks_dev, ids_bytes, s.handle), "cuMemcpyDtoHAsync(hy4.hids)");
        try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hwts.bytes.ptr, wts_dev, wts_bytes, s.handle), "cuMemcpyDtoHAsync(hy4.hwts)");
        try s.synchronize();

        try st.sess.runChunkedMoe(
            &global_stats,
            @intCast(layer_idx),
            rows,
            prompt,
            @ptrCast(@alignCast(st.hids.bytes.ptr)),
            @ptrCast(@alignCast(st.hwts.bytes.ptr)),
            @ptrCast(@alignCast(st.hx.bytes.ptr)),
            @ptrCast(@alignCast(st.hy.bytes.ptr)),
            shared_ctx,
            runSharedFn,
        );

        try d.check(d.api.cuMemcpyHtoDAsync_v2(comb_dev, st.hy.bytes.ptr, x_bytes, s.handle), "cuMemcpyHtoDAsync(hy4.comb)");
    }
};
