// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD3) coordinator adapter for `zai-org/GLM-5.3-Flash` (`FP8-B128`) over `afd_common`.
//!
//! Offloads routed FP8-B128 MoE experts on layers `[K..44]` (`H=4096`, `E=288`, `topk=8`)
//! to the Mac Metal 4 worker (`metal/afd_moe_worker.zig`) while overlapping the GPU-resident
//! shared expert (`moe.project`) and keeping KDA, MLA/DSA, DFlash2 / MTP-1 drafters, and
//! D26 growing paged KV (`cuda_pages.zig`) on CUDA.
const std = @import("std");
const cuda = @import("cuda");
const common = @import("afd_common");
const afd_moe_fatbin = @import("afd_moe_fatbin");
const wire = common.afd_client;
const afd3 = common.afd3_session;
const stats_http = common.stats_http;
const cfg = @import("config.zig");
const policy = @import("afd_policy.zig");

pub const GlobalStats = stats_http.GlobalStats;
pub const isEnabled = policy.isEnabled;
pub const configuredLocalLayers = policy.configuredLocalLayers;
pub const configuredLocalMask = policy.configuredLocalMask;
pub const isLocalLayer = policy.isLocalLayer;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{
    .quant_mode = wire.AFD_QUANT_FP8B128,
    .local_layers = policy.TOTAL_LAYERS,
    .port = wire.AFD_DEFAULT_PORT,
    .prefill_compress_enabled = false,
});

var active_slot: afd3.Afd3SessionSlot = .{};

fn glm53Spec() common.expert_contract.ContractSpec {
    return .{
        .architecture = common.expert_contract.arch_bias_moe,
        .routing_revision = common.expert_contract.arch_bias_moe,
        .vocabulary = 154880,
        .routed_scale_bits = @bitCast(@as(f32, 2.5)),
        .allowed_layers = ((@as(u128, 1) << 45) - 1) & ~@as(u128, 7),
        .num_experts = 288,
        .router_prefix_fmt = "model.language_model.layers.{d}.mlp.gate.",
        .has_bias = true,
    };
}

fn glm53SupportedPair(local: u32, peer: u32) bool {
    return local == wire.AFD_QUANT_FP8B128 and peer == wire.AFD_QUANT_NVFP4;
}

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "zai-org/GLM-5.3-Flash",
    .drafter_label = "dflash2",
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

/// Pinned host staging + AFD3 session + `tf_afd_add_bf16_f32` combine kernel for GLM-5.3-Flash remote layers `[K..44]`.
pub const AfdState = struct {
    sess: *afd3.Afd3Session,
    d: *const cuda.Driver,
    ops_mod: cuda.Module,
    add_bf16_f32: cuda.Function,
    hx: cuda.HostBuffer, // bf16 [max_rows, hidden]
    hy: cuda.HostBuffer, // bf16 [max_rows, hidden]
    hids_raw: cuda.HostBuffer, // i32 [max_rows, top_k + 1]
    hwts_raw: cuda.HostBuffer, // f32 [max_rows, top_k + 1]
    packed_ids: []i32, // [max_rows * top_k]
    packed_wts: []f32, // [max_rows * top_k]
    hidden: usize,
    topk: usize,
    max_rows: usize,

    pub fn initIfEnabled(gpa: std.mem.Allocator, d: *const cuda.Driver, c: cfg.Config, rank: usize, max_rows: usize, io: std.Io, checkpoint: []const u8, config_text: []const u8, raw_fp8: bool) !?*AfdState {
        if (rank != 0) return null;
        const total_layers: usize = c.layers;
        const requested = try wire.resolveRemoteQuantFromEnv(wire.AFD_QUANT_FP8B128);
        const local_mask = policy.configuredLocalMask(total_layers) orelse {
            if (requested.dual_quant) return error.DualQuantRequiresRemoteLayers;
            return null;
        };
        const remote_mask = policy.remoteMaskFromLocal(total_layers, local_mask);
        // This adapter executes the original FP8-B128 CUDA expert path. A
        // converted or mixed local checkpoint cannot advertise that format.
        if (!raw_fp8 and remote_mask != 0) return error.UnsupportedLocalExpertFormat;
        const ec = common.expert_contract;
        var bound_verifier: ?ec.BoundVerifier = null;
        if (requested.dual_quant) {
            if (remote_mask == 0) return error.DualQuantRequiresRemoteLayers;
            if (!glm53SupportedPair(wire.AFD_QUANT_FP8B128, requested.expected_remote_quant))
                return error.UnsupportedDualQuantPair;
            const spec = glm53Spec();
            var ck = try @import("core").Checkpoint.openModel(gpa, io, checkpoint);
            defer ck.close();
            const ev = try ec.coordinatorWithSpec(gpa, io, checkpoint, config_text, &ck, spec, wire.AFD_QUANT_FP8B128, remote_mask);
            bound_verifier = .{
                .local = ev,
                .spec = spec,
                .pair_fn = glm53SupportedPair,
            };
        }
        const verifier_opt: ?wire.ContractVerifier = if (bound_verifier != null)
            .{ .ctx = &bound_verifier.?, .verify_fn = ec.BoundVerifier.verifyPeerBytes }
        else
            null;
        const sess = (try afd3.Afd3Session.openFromEnv(gpa, .{
            .contract_verifier = verifier_opt,
            .dual_quant_admitted = bound_verifier != null,
            .inter = c.moe_inter,
            .experts = c.experts,
            .local_quant = wire.AFD_QUANT_FP8B128,
            .tag = "glm53-afd",
            .hidden = c.hidden,
            .topk = c.topk,
            .total_layers = total_layers,
            .local_mask = local_mask,
            .remote_mask = remote_mask,
            .wts_prescaled = true, // `tf_glm_topk` already applies `routed_scale = 2.5`
            .default_pingpong_min_rows = common.afd_pipeline.DEFAULT_AFD3_PINGPONG_MIN_ROWS,
        }, &global_stats)) orelse return null;
        errdefer sess.deinit(&global_stats);

        var ops_mod = try cuda.Module.load(d, afd_moe_fatbin.bytes);
        errdefer ops_mod.unload();
        const add_fn = try ops_mod.function("tf_afd_add_bf16_f32");
        const st = try gpa.create(AfdState);
        errdefer gpa.destroy(st);
        const h: usize = c.hidden;
        const tk: usize = c.topk;
        const slots = tk + 1;
        var hx = try cuda.HostBuffer.alloc(d, max_rows * h * 2);
        errdefer hx.free();
        var hy = try cuda.HostBuffer.alloc(d, max_rows * h * 2);
        errdefer hy.free();
        var hids_raw = try cuda.HostBuffer.alloc(d, max_rows * slots * 4);
        errdefer hids_raw.free();
        var hwts_raw = try cuda.HostBuffer.alloc(d, max_rows * slots * 4);
        errdefer hwts_raw.free();
        const packed_ids = try gpa.alloc(i32, max_rows * tk);
        errdefer gpa.free(packed_ids);
        const packed_wts = try gpa.alloc(f32, max_rows * tk);

        active_slot.bind(sess);
        st.* = .{
            .sess = sess,
            .d = d,
            .ops_mod = ops_mod,
            .add_bf16_f32 = add_fn,
            .hx = hx,
            .hy = hy,
            .hids_raw = hids_raw,
            .hwts_raw = hwts_raw,
            .packed_ids = packed_ids,
            .packed_wts = packed_wts,
            .hidden = h,
            .topk = tk,
            .max_rows = max_rows,
        };
        return st;
    }

    pub fn deinit(st: *AfdState, gpa: std.mem.Allocator) void {
        gpa.free(st.packed_wts);
        gpa.free(st.packed_ids);
        st.hwts_raw.free();
        st.hids_raw.free();
        st.hy.free();
        st.hx.free();
        st.ops_mod.unload();
        active_slot.unbind(st.sess);
        st.sess.deinit(&global_stats);
        gpa.destroy(st);
    }

    /// Execute remote Mac Metal routed MoE for rows `[lo, hi)` of `layer_idx`, overlapping GPU shared expert
    /// (`runSharedFn(shared_ctx)` writing `sy_dev + lo * hidden * 4`), uploading bf16 routed output into `ey_scratch`,
    /// and launching `tf_afd_add_bf16_f32` to produce exact fp32 `out = float(y_routed) + sy`.
    pub fn runRemoteMoe(
        st: *AfdState,
        s: cuda.Stream,
        layer_idx: u32,
        x_dev: u64,
        x_stride: usize,
        pick_dev: u64,
        wts_dev: u64,
        sy_dev: u64,
        ey_scratch: u64,
        lo: usize,
        hi: usize,
        prompt: bool,
        out_f32: u64,
        shared_ctx: anytype,
        comptime runSharedFn: fn (@TypeOf(shared_ctx)) anyerror!void,
    ) !void {
        const n = hi - lo;
        if (n == 0) return;
        if (n > st.max_rows) return error.TooManyRows;
        const d = st.d;
        const h = st.hidden;
        const tk = st.topk;
        const slots = tk + 1;

        if (x_stride == h) {
            try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hx.bytes.ptr, x_dev + lo * h * 2, n * h * 2, s.handle), "cuMemcpyDtoHAsync(glm.hx)");
        } else {
            for (0..n) |r| {
                try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hx.bytes.ptr + r * h * 2, x_dev + (lo + r) * x_stride * 2, h * 2, s.handle), "cuMemcpyDtoHAsync(glm.hx.row)");
            }
        }
        try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hids_raw.bytes.ptr, pick_dev + lo * slots * 4, n * slots * 4, s.handle), "cuMemcpyDtoHAsync(glm.hids)");
        try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hwts_raw.bytes.ptr, wts_dev + lo * slots * 4, n * slots * 4, s.handle), "cuMemcpyDtoHAsync(glm.hwts)");
        try s.synchronize();

        const raw_ids: [*]const i32 = @ptrCast(@alignCast(st.hids_raw.bytes.ptr));
        const raw_wts: [*]const f32 = @ptrCast(@alignCast(st.hwts_raw.bytes.ptr));
        policy.packRoutedStrided(n, tk, raw_ids[0 .. n * slots], raw_wts[0 .. n * slots], st.packed_ids[0 .. n * tk], st.packed_wts[0 .. n * tk]);

        try st.sess.runChunkedMoe(
            &global_stats,
            @intCast(layer_idx),
            n,
            prompt,
            st.packed_ids.ptr,
            st.packed_wts.ptr,
            @ptrCast(@alignCast(st.hx.bytes.ptr)),
            @ptrCast(@alignCast(st.hy.bytes.ptr)),
            shared_ctx,
            runSharedFn,
        );

        const y_dev = ey_scratch + lo * h * 2;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(y_dev, st.hy.bytes.ptr, n * h * 2, s.handle), "cuMemcpyHtoDAsync(glm.y_routed)");
        const total_elems = n * h;
        var args: cuda.Args = .{};
        args.add(y_dev);
        args.add(sy_dev + lo * h * 4);
        args.add(out_f32);
        args.add(@as(c_int, @intCast(total_elems)));
        try cuda.launch.launch(st.add_bf16_f32, .{ .grid = .{ .x = @intCast((total_elems + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
    }
};
