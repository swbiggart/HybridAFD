// SPDX-License-Identifier: Apache-2.0
//! High-Level AFD3 Session & Registry (Shared by AFD3 Family Coordinators).
//!
//! Scoped strictly to AFD3 coordinator families (not in `shared_wire` or `standalone_deps.cuda`),
//! so edits here never invalidate non-AFD3 coordinators or standalone baselines.
const std = @import("std");
const stats_http = @import("stats_http.zig");
const afd_pipeline = @import("afd_pipeline.zig");
const afd_client = @import("afd_client.zig");

pub const Afd3SessionConfig = struct {
    contract_verifier: ?afd_client.ContractVerifier = null,
    dual_quant_admitted: bool = false,
    inter: usize,
    experts: usize,
    local_quant: u32,
    tag: []const u8,
    hidden: usize,
    topk: usize,
    total_layers: usize,
    local_mask: u128,
    remote_mask: u128,
    wts_prescaled: bool = true,
    default_port: u16 = afd_client.AFD_DEFAULT_PORT,
    default_pingpong_min_rows: usize = afd_pipeline.DEFAULT_AFD3_PINGPONG_MIN_ROWS,
    max_prefill_buf_rows: usize = 4096,
};

pub fn validateAfd3Admission(cfg: Afd3SessionConfig, requested: afd_client.RemoteQuantPolicy, fp8_wire: bool) !void {
    if (cfg.total_layers == 0 or cfg.total_layers > 128 or !cfg.wts_prescaled) return error.AfdLayerMismatch;
    const valid_bits: u128 = if (cfg.total_layers == 128)
        std.math.maxInt(u128)
    else
        (@as(u128, 1) << @intCast(cfg.total_layers)) - 1;
    if ((cfg.remote_mask & cfg.local_mask) != 0 or (cfg.local_mask | cfg.remote_mask) != valid_bits)
        return error.AfdLayerMismatch;
    if (!requested.dual_quant) {
        if (cfg.contract_verifier != null or cfg.dual_quant_admitted) return error.UnexpectedExpertContract;
        return;
    }
    if (cfg.contract_verifier == null) return error.ExpertContractRequired;
    if (!cfg.dual_quant_admitted or fp8_wire or cfg.remote_mask == 0) return error.IncompatibleExpertContract;
}

fn buildAfd3ClientConfig(hp: afd_client.HostPort, cfg: Afd3SessionConfig) afd_client.ClientConfig {
    return .{
        .host = hp.host,
        .port = hp.port,
        .magic = afd_client.AFD3_WIRE_MAGIC,
        .hidden = cfg.hidden,
        .topk = cfg.topk,
        .wts_prescaled = cfg.wts_prescaled,
        .pingpong = afd_pipeline.envPingPongEnabled(),
        .pingpong_min_rows = afd_pipeline.envMinRowsWithDefault(cfg.default_pingpong_min_rows),
        .overlap_shared = afd_client.envBool("TF_AFD_OVERLAP_SHARED", true),
        .prefill_compress = afd_client.envBool("TF_AFD_PREFILL_COMPRESS", false),
        .fp8_wire = afd_client.envBool("TF_AFD_FP8_WIRE", afd_client.envBool("AFD_FP8_WIRE", false)),
        .compress_min_rows = afd_client.envU32("TF_AFD_COMPRESS_MIN_ROWS", 128),
        .max_prefill_buf_rows = cfg.max_prefill_buf_rows,
        .io_timeout_sec = 30,
        .load_codec = true,
    };
}

fn publishAfd3HandshakeStats(
    stats: *stats_http.GlobalStats,
    hp: afd_client.HostPort,
    local_mask: u128,
    n_local: u32,
    n_remote: u32,
    open_cfg: afd_client.ClientConfig,
    worker_cap_flags: u32,
    hr: afd_client.Afd3HealthResp,
) void {
    stats.setHost(hp.host, hp.port);
    stats.setLocalLayerMask(local_mask);
    stats.local_layers.store(n_local, .monotonic);
    stats.remote_layers.store(n_remote, .monotonic);
    stats.pingpong_enabled.store(open_cfg.pingpong and ((worker_cap_flags & afd_client.AFD_CAP_PINGPONG) != 0), .monotonic);
    stats.overlap_shared_enabled.store(open_cfg.overlap_shared, .monotonic);
    stats.prefill_compress_enabled.store(open_cfg.prefill_compress, .monotonic);
    stats.fp8_wire_enabled.store(open_cfg.fp8_wire, .monotonic);
    stats.mac_metal_active_bytes.store(hr.metal_active_bytes, .monotonic);
    stats.mac_metal_peak_bytes.store(hr.metal_peak_bytes, .monotonic);
    stats.mac_phys_cur_bytes.store(hr.phys_cur_bytes, .monotonic);
    stats.mac_phys_peak_bytes.store(hr.phys_peak_bytes, .monotonic);
    stats.mac_reserve_overflows.store(hr.reserve_overflows, .monotonic);
    stats.mac_max_mid_pass_growth.store(hr.max_mid_pass_growth, .monotonic);
}

/// Shared chunked MoE dispatcher backed by `afd_pipeline.TwoLanePipeline.stepLayerTwoLane`.
/// Guarantees clean `errdefer` lane drain on errors and zero synthetic `+480 us` overlap guesses.
pub fn runChunkedMoeWithPipeline(
    comptime PendingTok: type,
    transport: anytype,
    pipe_cfg: afd_pipeline.PipelineConfig,
    hidden: usize,
    topk: usize,
    overlap_shared: bool,
    fp8_wire: bool,
    stats: ?*stats_http.GlobalStats,
    layer_id: u16,
    rows: usize,
    prompt: bool,
    ids_ptr: [*]const i32,
    wts_ptr: [*]const f32,
    x_ptr: [*]const u16,
    y_ptr: [*]u16,
    shared_ctx: anytype,
    comptime runSharedFn: fn (@TypeOf(shared_ctx)) anyerror!void,
) !void {
    const max_chunk: usize = 2048;
    var pipe = afd_pipeline.TwoLanePipeline(PendingTok).init(pipe_cfg.enabled);
    var shared_launched = false;
    var off: usize = 0;
    while (off < rows) {
        // Send two full prefill blocks together when each would otherwise
        // split again. Each socket and scratch buffer still sees <=2048 rows.
        // Respect a threshold that suppressed splitting on the original blocks.
        const remaining = rows - off;
        const pair = prompt and !fp8_wire and remaining >= 2 * max_chunk and
            pipe_cfg.canInterleave(max_chunk, true, false);
        const chunk = if (pair) 2 * max_chunk else @min(max_chunk, remaining);
        const is_pf = prompt or (chunk > 128);
        const can_pp = pipe_cfg.canInterleave(chunk, is_pf, fp8_wire);
        const ranges = afd_pipeline.splitRows(chunk, pipe_cfg.min_rows, can_pp);

        const Hooks = struct {
            tr: @TypeOf(transport),
            stats_ptr: ?*stats_http.GlobalStats,
            h_dim: usize,
            k_top: usize,
            chunk_off: usize,
            is_prefill: bool,
            overlap_sh: bool,
            shared_done: *bool,
            ids_p: [*]const i32,
            wts_p: [*]const f32,
            x_p: [*]const u16,
            y_p: [*]u16,
            sh_ctx: @TypeOf(shared_ctx),

            pub fn gpuPrepLane(_: *@This(), _: usize, _: afd_pipeline.LaneRange) !void {}

            pub fn sendMoe(hk: *@This(), lid: usize, lane: afd_pipeline.LaneRange) !PendingTok {
                const abs_row = hk.chunk_off + lane.row0;
                const ids_bytes: [*]const u8 = @ptrCast(hk.ids_p + abs_row * hk.k_top);
                return hk.tr.sendMoe(
                    lane.lane,
                    @intCast(lid),
                    @intCast(lane.rows),
                    ids_bytes,
                    hk.wts_p + abs_row * hk.k_top,
                    hk.x_p + abs_row * hk.h_dim,
                    hk.is_prefill,
                    hk.stats_ptr,
                );
            }

            pub fn gpuShared(hk: *@This(), _: usize, _: afd_pipeline.LaneRange) !void {
                if (!hk.shared_done.* and hk.overlap_sh) {
                    try runSharedFn(hk.sh_ctx);
                    hk.shared_done.* = true;
                }
            }

            pub fn recvMoe(hk: *@This(), _: usize, lane: afd_pipeline.LaneRange, tok: PendingTok) !void {
                const abs_row = hk.chunk_off + lane.row0;
                _ = try hk.tr.recvMoe(tok, hk.y_p + abs_row * hk.h_dim, hk.stats_ptr);
            }

            pub fn drainMoe(hk: *@This(), _: usize, lane: afd_pipeline.LaneRange, tok: PendingTok) !void {
                const abs_row = hk.chunk_off + lane.row0;
                _ = try hk.tr.recvMoe(tok, hk.y_p + abs_row * hk.h_dim, null);
            }

            pub fn gpuFinishLane(_: *@This(), _: usize, _: afd_pipeline.LaneRange) !void {}
        };

        var hooks: Hooks = .{
            .tr = transport,
            .stats_ptr = stats,
            .h_dim = hidden,
            .k_top = topk,
            .chunk_off = off,
            .is_prefill = is_pf,
            .overlap_sh = overlap_shared,
            .shared_done = &shared_launched,
            .ids_p = ids_ptr,
            .wts_p = wts_ptr,
            .x_p = x_ptr,
            .y_p = y_ptr,
            .sh_ctx = shared_ctx,
        };
        _ = try pipe.stepLayerTwoLane(layer_id, ranges, &hooks, stats);
        off += chunk;
    }
    if (!shared_launched) try runSharedFn(shared_ctx);
}

pub const Afd3Session = struct {
    a: std.mem.Allocator,
    inner: *afd_client.Client,
    local_mask: u128,
    total_layers: usize,
    hidden: usize,
    topk: usize,
    pingpong: bool,
    pingpong_min_rows: usize,
    worker_cap_flags: u32 = afd_client.AFD_CAP_PINGPONG,
    overlap_shared: bool,
    fp8_wire: bool,

    pub fn pipelineConfig(s: *const Afd3Session) afd_pipeline.PipelineConfig {
        return .{
            .enabled = s.pingpong,
            .min_rows = s.pingpong_min_rows,
            .worker_cap_flags = s.worker_cap_flags,
        };
    }

    pub fn openFromEnv(
        a: std.mem.Allocator,
        cfg: Afd3SessionConfig,
        stats: *stats_http.GlobalStats,
    ) !?*Afd3Session {
        const requested = try afd_client.resolveRemoteQuantFromEnv(cfg.local_quant);
        if (cfg.remote_mask == 0 or std.c.getenv("TF_AFD_REMOTE") == null) {
            if (requested.dual_quant) return error.DualQuantRequiresRemoteLayers;
            return null;
        }
        const remote_c = std.c.getenv("TF_AFD_REMOTE") orelse return error.AfdModelMismatch;
        const hp = try afd_client.parseHostPort(std.mem.span(remote_c), cfg.default_port);
        const open_cfg = buildAfd3ClientConfig(hp, cfg);
        try validateAfd3Admission(cfg, requested, open_cfg.fp8_wire);

        const inner = try afd_client.Client.open(a, open_cfg);
        errdefer inner.deinit();

        const mi = inner.queryModelInfo() catch |err| {
            std.log.err("[{s}] Mac worker AFD_OP_MODEL_INFO handshake failed: {s}", .{ cfg.tag, @errorName(err) });
            return error.AfdModelMismatch;
        };
        try afd_client.requireModel(mi, cfg.hidden, cfg.inter, cfg.experts, cfg.topk, cfg.total_layers, requested.expected_remote_quant);
        try inner.checkInferenceLanes(mi, cfg.contract_verifier);
        inner.has_worker_info = (mi.cap_flags & afd_client.AFD_CAP_WORKER_INFO) != 0;
        const worker_caps: u32 = if (mi.cap_flags != 0) mi.cap_flags else afd_client.AFD_CAP_PINGPONG;

        const hr = try inner.queryHealthAfd3();
        const need_lo: u64 = @truncate(cfg.remote_mask);
        const need_hi: u64 = @truncate(cfg.remote_mask >> 64);
        if (hr.status != 0 or hr.num_remote_layers < @popCount(cfg.remote_mask) or (hr.remote_mask & need_lo) != need_lo) {
            std.log.err("[{s}] Mac worker mask mismatch: worker_lo=0x{x}, needed_lo=0x{x}, count={d}", .{
                cfg.tag, hr.remote_mask, need_lo, hr.num_remote_layers,
            });
            return error.AfdLayerMismatch;
        }
        if (need_hi != 0) {
            const wi_mask = inner.queryWorkerRemoteMask128() catch {
                std.log.err("[{s}] Mac worker missing 128-bit remote_mask_lo/hi in WORKER_INFO for layers >= 64", .{cfg.tag});
                return error.AfdLayerMismatch;
            };
            if ((wi_mask & cfg.remote_mask) != cfg.remote_mask) {
                std.log.err("[{s}] Mac worker 128-bit mask mismatch: worker=0x{x}, needed=0x{x}", .{ cfg.tag, wi_mask, cfg.remote_mask });
                return error.AfdLayerMismatch;
            }
        }

        const n_remote: u32 = @popCount(cfg.remote_mask);
        const n_local: u32 = @intCast(cfg.total_layers - n_remote);
        const sess = try a.create(Afd3Session);
        sess.* = .{
            .a = a,
            .inner = inner,
            .local_mask = cfg.local_mask,
            .total_layers = cfg.total_layers,
            .hidden = cfg.hidden,
            .topk = cfg.topk,
            .pingpong = open_cfg.pingpong,
            .pingpong_min_rows = open_cfg.pingpong_min_rows,
            .worker_cap_flags = worker_caps,
            .overlap_shared = open_cfg.overlap_shared,
            .fp8_wire = open_cfg.fp8_wire,
        };

        stats.quant_mode.store(cfg.local_quant, .release);
        stats.remote_quant_mode.store(mi.fp4_mode, .release);
        stats.dual_quant.store(requested.dual_quant, .release);
        publishAfd3HandshakeStats(stats, hp, cfg.local_mask, n_local, n_remote, open_cfg, worker_caps, hr);
        if (inner.has_worker_info) inner.refreshWorkerInfo(stats);
        stats.active.store(true, .release);

        std.log.info("[{s}] Connected to Mac Metal worker {s}:{d} (local={d}, remote={d}, mask=0x{x}, H={d}, topk={d}, mac_metal={d:.2} GiB, fp8_wire={}, pingpong={}@{d})", .{
            cfg.tag,
            hp.host,
            hp.port,
            n_local,
            n_remote,
            cfg.local_mask,
            cfg.hidden,
            cfg.topk,
            @as(f64, @floatFromInt(hr.metal_active_bytes)) / @as(f64, 1 << 30),
            open_cfg.fp8_wire,
            open_cfg.pingpong and ((worker_caps & afd_client.AFD_CAP_PINGPONG) != 0),
            open_cfg.pingpong_min_rows,
        });
        return sess;
    }

    pub fn deinit(s: *Afd3Session, stats: *stats_http.GlobalStats) void {
        stats.active.store(false, .release);
        s.inner.deinit();
        s.a.destroy(s);
    }

    pub fn refreshTelemetry(s: *Afd3Session, stats: *stats_http.GlobalStats) void {
        s.inner.refreshTelemetry(stats);
    }

    /// Execute remote MoE with up to 2048 rows per lane via shared `afd_pipeline.stepLayerTwoLane`
    /// with optional 2-microbatch ping-pong and GPU shared-expert overlap.
    pub fn runChunkedMoe(
        s: *Afd3Session,
        stats: *stats_http.GlobalStats,
        layer_id: u16,
        rows: usize,
        prompt: bool,
        ids_ptr: [*]const i32,
        wts_ptr: [*]const f32,
        x_ptr: [*]const u16,
        y_ptr: [*]u16,
        shared_ctx: anytype,
        comptime runSharedFn: fn (@TypeOf(shared_ctx)) anyerror!void,
    ) !void {
        return runChunkedMoeWithPipeline(
            afd_client.PendingRpc,
            s.inner,
            s.pipelineConfig(),
            s.hidden,
            s.topk,
            s.overlap_shared,
            s.fp8_wire,
            stats,
            layer_id,
            rows,
            prompt,
            ids_ptr,
            wts_ptr,
            x_ptr,
            y_ptr,
            shared_ctx,
            runSharedFn,
        );
    }
};

/// Thread-safe active-session holder + `/afd_stats` helper shared across AFD3 coordinators.
pub const Afd3SessionSlot = struct {
    mu: std.atomic.Mutex = .unlocked,
    session: ?*Afd3Session = null,

    fn lock(self: *Afd3SessionSlot) void {
        while (!self.mu.tryLock()) std.Thread.yield() catch {};
    }

    pub fn bind(self: *Afd3SessionSlot, sess: *Afd3Session) void {
        self.lock();
        self.session = sess;
        self.mu.unlock();
    }

    pub fn unbind(self: *Afd3SessionSlot, sess: *Afd3Session) void {
        self.lock();
        if (self.session == sess) self.session = null;
        self.mu.unlock();
    }

    pub fn formatStatsJson(
        self: *Afd3SessionSlot,
        a: std.mem.Allocator,
        stats: *stats_http.GlobalStats,
        spec: stats_http.StatsFormatSpec,
    ) ![]u8 {
        self.lock();
        if (self.session) |sess| sess.refreshTelemetry(stats);
        self.mu.unlock();
        return stats_http.formatStatsJson(a, stats, spec, null);
    }
};
