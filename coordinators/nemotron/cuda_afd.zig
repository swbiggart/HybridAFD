// SPDX-License-Identifier: Apache-2.0
//! HybridAFD (AFD3) coordinator adapter for Nemotron-H LatentMoE (`NVFP4` & `BF16+NVFP4` dual-quant) over `afd_common`.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;
const Config = @import("config.zig").Config;

pub const AFD_WIRE_MAGIC: u32 = wire.AFD3_WIRE_MAGIC;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = wire.AFD_FP8_WIRE_MIN_ROWS;
pub const MTP_LAYER_ID: usize = 1 << 16;

pub const WireHdr = wire.WireHdr;
pub const HelloResp = wire.HelloResp;
pub const ModelInfoResp = wire.ModelInfoResp;
pub const MoeReqMeta = wire.MoeReqMeta;
pub const MoeRespMeta = wire.MoeRespMeta;
pub const HealthResp = wire.Afd3HealthResp;
pub const PendingRpc = wire.PendingRpc;
pub const GlobalStats = stats_http.GlobalStats;

pub const nowNs = wire.nowNs;
pub const envU32 = wire.envU32;
pub const envBool = wire.envBool;

pub var global_stats: GlobalStats = GlobalStats.initWithDefaults(.{ .quant_mode = wire.AFD_QUANT_NVFP4 });

var active_client_mu: std.atomic.Mutex = .unlocked;
var active_client: ?*Client = null;

fn lockActiveClient() void {
    while (!active_client_mu.tryLock()) std.Thread.yield() catch {};
}

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "Nemotron-3-Super-120B-A12B",
    .drafter_label = "mtp",
    .include_start_layer = true,
    .include_local_mask = true,
    .include_prefill_compress = false,
    .include_host_vram_drafter_worker = true,
};

pub fn localQuantWireId(cfg: Config) u32 {
    return switch (cfg.local_quant) {
        .nvfp4 => wire.AFD_QUANT_NVFP4,
        .bf16 => wire.AFD_QUANT_BF16,
        .fp8_pt => wire.AFD_QUANT_FP8_PER_TENSOR,
    };
}

pub fn nemotronSupportedPair(local: u32, peer: u32) bool {
    return (local == wire.AFD_QUANT_BF16 and peer == wire.AFD_QUANT_NVFP4) or
        (local == wire.AFD_QUANT_FP8_PER_TENSOR and peer == wire.AFD_QUANT_NVFP4);
}

pub fn nemotronSpec(cfg: Config) common.expert_contract.ContractSpec {
    var allowed: u128 = 0;
    for (0..cfg.layers) |li| {
        if (cfg.kinds[li] == .moe) allowed |= (@as(u128, 1) << @intCast(li));
    }
    return .{
        .architecture = common.expert_contract.arch_latent_moe,
        .routing_revision = common.expert_contract.arch_latent_moe,
        .vocabulary = @intCast(cfg.vocab),
        .routed_scale_bits = @bitCast(cfg.routed_scaling),
        .allowed_layers = allowed,
        .num_experts = @intCast(cfg.experts),
        .router_prefix_fmt = "backbone.layers.{d}.mixer.gate.",
        .has_bias = true,
    };
}

pub fn isEnabled() bool {
    return std.c.getenv("TF_AFD_REMOTE") != null;
}

fn rawMaskEnv() ?[]const u8 {
    if (std.c.getenv("TF_AFD_LOCAL_LAYER_MASK")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (s.len > 0) return s;
    }
    if (std.c.getenv("AFD_LOCAL_LAYER_MASK")) |p| {
        const s = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (s.len > 0) return s;
    }
    return null;
}

pub fn hasExplicitLocalMask() bool {
    return rawMaskEnv() != null;
}

pub fn configuredLocalLayers() ?u32 {
    if (!isEnabled()) return null;
    return envU32("TF_AFD_LOCAL_LAYERS", 0);
}

pub fn configuredLocalMask(total_layers: usize) !?u128 {
    if (!isEnabled()) return null;
    const n_layers: u32 = @intCast(total_layers);
    const prefix_k: u32 = envU32("TF_AFD_LOCAL_LAYERS", 0);
    if (rawMaskEnv()) |raw| {
        const parsed = try wire.parseLayerMask(raw, n_layers);
        return try wire.combinePrefixAndMask(n_layers, prefix_k, parsed);
    }
    return try wire.combinePrefixAndMask(n_layers, prefix_k, 0);
}

pub fn validateEnv(cfg: Config) !void {
    if (!isEnabled()) return;
    _ = try configuredLocalMask(cfg.layers);
    if (hasExplicitLocalMask() and envU32("TF_AFD_RANK1_LOCAL_LAYERS", 0) > 0) {
        std.log.err("[nemotron-afd] TF_AFD_RANK1_LOCAL_LAYERS cannot be combined with TF_AFD_LOCAL_LAYER_MASK (use symmetric TP=2 mask)", .{});
        return error.InvalidLayerMask;
    }
    const local_q = localQuantWireId(cfg);
    const requested = try wire.resolveRemoteQuantFromEnv(local_q);
    if (requested.dual_quant and !nemotronSupportedPair(local_q, requested.expected_remote_quant)) {
        return error.UnsupportedDualQuantPair;
    }
}

pub fn configuredRank1LocalLayers() u32 {
    if (hasExplicitLocalMask()) return 0;
    const k0 = configuredLocalLayers() orelse return 0;
    return @max(k0, envU32("TF_AFD_RANK1_LOCAL_LAYERS", k0));
}

pub fn hasRank1FullLayers() bool {
    if (hasExplicitLocalMask()) return false;
    const k0 = configuredLocalLayers() orelse return false;
    return configuredRank1LocalLayers() > k0;
}

pub fn isRank1FullLayer(layer_id: usize) bool {
    if (layer_id == MTP_LAYER_ID or hasExplicitLocalMask()) return false;
    const k0 = configuredLocalLayers() orelse return false;
    const k1 = configuredRank1LocalLayers();
    return layer_id >= k0 and layer_id < k1;
}

pub fn remoteStartLayer() ?u32 {
    if (!isEnabled()) return null;
    if (hasExplicitLocalMask()) return 0;
    return configuredRank1LocalLayers();
}

pub fn isLocalLayer(layer_id: usize) bool {
    if (!isEnabled()) return true;
    if (layer_id == MTP_LAYER_ID) return true;
    if (rawMaskEnv()) |raw| {
        const mask = wire.parseLayerMask(raw, 128) catch return false;
        const prefix_k: u32 = envU32("TF_AFD_LOCAL_LAYERS", 0);
        const eff = wire.combinePrefixAndMask(128, prefix_k, mask) catch return false;
        return wire.isLocalLayer(layer_id, eff);
    }
    const k = configuredLocalLayers() orelse return true;
    return layer_id < k;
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
    lockActiveClient();
    if (active_client) |c| c.refreshTelemetry();
    active_client_mu.unlock();
    return stats_http.formatStatsJson(a, &global_stats, STATS_SPEC, null);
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
    start_layer: u32,
    pingpong: bool,
    pingpong_min_rows: usize,
    worker_cap_flags: u32,
    overlap_shared: bool,
    fp8_wire: bool,

    pub fn pipelineConfig(c: *const Client) pipeline.PipelineConfig {
        return .{
            .enabled = c.pingpong,
            .min_rows = c.pingpong_min_rows,
            .worker_cap_flags = c.worker_cap_flags,
        };
    }

    pub fn initFromEnv(a: std.mem.Allocator, io: std.Io, cfg: Config, model_dir: []const u8) !?*Client {
        const remote_c = std.c.getenv("TF_AFD_REMOTE") orelse return null;
        if (cfg.latent == 0) return null;
        try validateEnv(cfg);
        const hp = try wire.parseHostPort(std.mem.span(remote_c), wire.AFD_DEFAULT_PORT);
        const start_layer = remoteStartLayer() orelse return null;

        const local_q = localQuantWireId(cfg);
        const requested = try wire.resolveRemoteQuantFromEnv(local_q);

        var local_moe_mask: u128 = 0;
        var remote_moe_mask: u128 = 0;
        var n_local_moe: u32 = 0;
        var n_remote_moe: u32 = 0;
        for (0..cfg.layers) |li| {
            if (cfg.kinds[li] != .moe) continue;
            const bit = @as(u128, 1) << @intCast(li);
            if (isLocalLayer(li) or isRank1FullLayer(li)) {
                local_moe_mask |= bit;
                n_local_moe += 1;
            } else {
                remote_moe_mask |= bit;
                n_remote_moe += 1;
            }
        }
        if (remote_moe_mask == 0) {
            if (requested.dual_quant) return error.DualQuantRequiresRemoteLayers;
            return null;
        }

        const pingpong = pipeline.envPingPongEnabled();
        const pingpong_min_rows: usize = pipeline.envMinRowsWithDefault(pipeline.DEFAULT_PINGPONG_MIN_ROWS);
        const overlap_shared = envBool("TF_AFD_OVERLAP_SHARED", true);
        const fp8_wire = envBool("TF_AFD_FP8_WIRE", envBool("AFD_FP8_WIRE", false));
        if (requested.dual_quant and fp8_wire) return error.IncompatibleExpertContract;

        const ec = common.expert_contract;
        var bound_verifier: ?ec.BoundVerifier = null;
        if (requested.dual_quant) {
            if (!nemotronSupportedPair(local_q, requested.expected_remote_quant))
                return error.UnsupportedDualQuantPair;
            const spec = nemotronSpec(cfg);
            const cfg_path = try std.fs.path.join(a, &.{ model_dir, "config.json" });
            defer a.free(cfg_path);
            const config_text = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(8 << 20));
            defer a.free(config_text);
            var ck = try core.Checkpoint.openModel(a, io, model_dir);
            defer ck.close();
            const ev = try ec.coordinatorWithSpec(a, io, model_dir, config_text, &ck, spec, local_q, remote_moe_mask);
            bound_verifier = .{
                .local = ev,
                .spec = spec,
                .pair_fn = nemotronSupportedPair,
            };
        }
        const verifier_opt: ?wire.ContractVerifier = if (bound_verifier != null)
            .{ .ctx = &bound_verifier.?, .verify_fn = ec.BoundVerifier.verifyPeerBytes }
        else
            null;

        const h: usize = cfg.latent;
        const tk: usize = cfg.top_k;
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
            .overlap_shared = overlap_shared,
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
        try wire.requireModel(mi, h, cfg.expert_width, cfg.experts, tk, cfg.layers, requested.expected_remote_quant);
        try inner.checkInferenceLanes(mi, verifier_opt);
        inner.has_worker_info = (mi.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;

        const hr = try inner.queryHealthAfd3();
        const need_lo: u64 = @truncate(remote_moe_mask);
        const need_hi: u64 = @truncate(remote_moe_mask >> 64);
        if (hr.status != 0 or hr.num_remote_layers < n_remote_moe or (hr.remote_mask & need_lo) != need_lo) {
            std.log.err("[nemotron-afd] Mac worker mask mismatch: worker_lo=0x{x}, needed_lo=0x{x}, count={d}/{d}", .{
                hr.remote_mask, need_lo, hr.num_remote_layers, n_remote_moe,
            });
            return error.AfdLayerMismatch;
        }
        if (need_hi != 0) {
            const wi_mask = inner.queryWorkerRemoteMask128() catch {
                std.log.err("[nemotron-afd] Mac worker missing 128-bit remote_mask_lo/hi in WORKER_INFO for layers >= 64", .{});
                return error.AfdLayerMismatch;
            };
            if ((wi_mask & remote_moe_mask) != remote_moe_mask) {
                std.log.err("[nemotron-afd] Mac worker 128-bit mask mismatch: worker=0x{x}, needed=0x{x}", .{ wi_mask, remote_moe_mask });
                return error.AfdLayerMismatch;
            }
        }

        const c = try a.create(Client);
        c.* = .{
            .a = a,
            .inner = inner,
            .hidden = h,
            .topk = tk,
            .total_layers = cfg.layers,
            .local_mask = local_moe_mask,
            .start_layer = start_layer,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .worker_cap_flags = if (mi.cap_flags != 0) mi.cap_flags else wire.AFD_CAP_PINGPONG,
            .overlap_shared = overlap_shared,
            .fp8_wire = fp8_wire,
        };

        global_stats.quant_mode.store(local_q, .release);
        global_stats.remote_quant_mode.store(mi.fp4_mode, .release);
        global_stats.dual_quant.store(requested.dual_quant, .release);
        global_stats.setHost(hp.host, hp.port);
        global_stats.setLocalLayerMask(local_moe_mask);
        global_stats.start_layer.store(start_layer, .monotonic);
        global_stats.local_layers.store(n_local_moe, .monotonic);
        global_stats.remote_layers.store(n_remote_moe, .monotonic);
        global_stats.pingpong_enabled.store(pingpong, .monotonic);
        global_stats.overlap_shared_enabled.store(overlap_shared, .monotonic);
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

        std.log.info("[nemotron-afd] Connected AFD3 Mac Metal worker {s}:{d} (local_q={s}, remote_q={s}, local_moe={d}, remote_moe={d}, mask=0x{x}, H_lat={d}, topk={d}, mac_metal={d:.2} GiB, fp8_wire={}, pingpong={}@{d})", .{
            hp.host,
            hp.port,
            wire.quantModeName(local_q),
            wire.quantModeName(mi.fp4_mode),
            n_local_moe,
            n_remote_moe,
            local_moe_mask,
            h,
            tk,
            @as(f64, @floatFromInt(hr.metal_active_bytes)) / @as(f64, 1 << 30),
            fp8_wire,
            pingpong,
            pingpong_min_rows,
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

pub const State = struct {
    client: *Client,
    hx: cuda.HostBuffer,
    hy: cuda.HostBuffer,
    hpick: cuda.HostBuffer,
    hids: cuda.HostBuffer,
    hwts: cuda.HostBuffer,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, c: Config, model_dir: []const u8, max_rows: usize) !?*State {
        if (c.rank != 0 or c.latent == 0) return null;
        const client = (try Client.initFromEnv(gpa, io, c, model_dir)) orelse return null;
        errdefer client.deinit();
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        const own = c.ownShares();
        st.client = client;
        st.hx = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2);
        errdefer st.hx.free();
        st.hy = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2);
        errdefer st.hy.free();
        st.hpick = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * own * 4);
        errdefer st.hpick.free();
        st.hids = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4);
        errdefer st.hids.free();
        st.hwts = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4);
        return st;
    }

    pub fn deinit(st: *State, gpa: std.mem.Allocator) void {
        st.hx.free();
        st.hy.free();
        st.hpick.free();
        st.hids.free();
        st.hwts.free();
        st.client.deinit();
        gpa.destroy(st);
    }
};
