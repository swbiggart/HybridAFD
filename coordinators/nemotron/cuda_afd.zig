// SPDX-License-Identifier: Apache-2.0
//! Thin HybridAFD (AFD1) coordinator adapter for Nemotron-H LatentMoE over `afd_common`.
const std = @import("std");
const cuda = @import("cuda");
const common = @import("afd_common");
const wire = common.afd_client;
pub const pipeline = common.afd_pipeline;
const stats_http = common.stats_http;
const Config = @import("config.zig").Config;

pub const AFD_WIRE_MAGIC: u32 = wire.AFD_WIRE_MAGIC;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = wire.AFD_FP8_WIRE_MIN_ROWS;
pub const MTP_LAYER_ID: usize = 1 << 16;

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

pub var global_stats: GlobalStats = .{};

var active_client_mu: std.atomic.Mutex = .unlocked;
var active_client: ?*Client = null;

fn lockActiveClient() void {
    while (!active_client_mu.tryLock()) std.Thread.yield() catch {};
}

const STATS_SPEC: stats_http.StatsFormatSpec = .{
    .style = .standard,
    .model_name = "Nemotron-3-Super-120B-A12B-NVFP4",
    .drafter_label = "mtp",
    .include_start_layer = true,
    .include_prefill_compress = false,
    .include_host_vram_drafter_worker = true,
};

pub fn isEnabled() bool {
    return std.c.getenv("TF_AFD_REMOTE") != null;
}

pub fn configuredLocalLayers() ?u32 {
    if (!isEnabled()) return null;
    return envU32("TF_AFD_LOCAL_LAYERS", 0);
}

pub fn configuredRank1LocalLayers() u32 {
    const k0 = configuredLocalLayers() orelse return 0;
    return @max(k0, envU32("TF_AFD_RANK1_LOCAL_LAYERS", k0));
}

pub fn hasRank1FullLayers() bool {
    const k0 = configuredLocalLayers() orelse return false;
    return configuredRank1LocalLayers() > k0;
}

pub fn isRank1FullLayer(layer_id: usize) bool {
    if (layer_id == MTP_LAYER_ID) return false;
    const k0 = configuredLocalLayers() orelse return false;
    const k1 = configuredRank1LocalLayers();
    return layer_id >= k0 and layer_id < k1;
}

pub fn remoteStartLayer() ?u32 {
    if (!isEnabled()) return null;
    return configuredRank1LocalLayers();
}

pub fn isLocalLayer(layer_id: usize) bool {
    const k = configuredLocalLayers() orelse return true;
    if (layer_id == MTP_LAYER_ID) return true;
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

    pub fn initFromEnv(a: std.mem.Allocator, cfg: Config) !?*Client {
        const remote_c = std.c.getenv("TF_AFD_REMOTE") orelse return null;
        if (cfg.latent == 0) return null;
        const hp = try wire.parseHostPort(std.mem.span(remote_c), wire.AFD_DEFAULT_PORT);
        const start_layer = remoteStartLayer() orelse return null;

        const pingpong = pipeline.envPingPongEnabled();
        const pingpong_min_rows: usize = pipeline.envMinRows();
        const overlap_shared = envBool("TF_AFD_OVERLAP_SHARED", true);
        const fp8_wire = envBool("TF_AFD_FP8_WIRE", envBool("AFD_FP8_WIRE", false));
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
        if (mi.hidden_dim != h or mi.topk != tk or mi.total_layers != cfg.layers) {
            std.log.err("[nemotron-afd] Mac worker model mismatch: worker(H={d},K={d},L={d},v={d}) != local(H={d},K={d},L={d})", .{
                mi.hidden_dim, mi.topk, mi.total_layers, mi.wire_version, h, tk, cfg.layers,
            });
            return error.AfdModelMismatch;
        }
        inner.has_worker_info = (mi.cap_flags & wire.AFD_CAP_WORKER_INFO) != 0;

        const hr = try inner.queryHealth();
        var n_local_moe: u32 = 0;
        var n_remote_moe: u32 = 0;
        for (0..cfg.layers) |li| {
            if (cfg.kinds[li] != .moe) continue;
            if (li < start_layer) n_local_moe += 1 else n_remote_moe += 1;
        }
        if (hr.status != 0 or hr.start_layer > start_layer or hr.num_layers < n_remote_moe) {
            std.log.err("[nemotron-afd] Mac worker layer mismatch: worker(start={d},n={d}) vs local(start={d},remote_moe={d})", .{
                hr.start_layer, hr.num_layers, start_layer, n_remote_moe,
            });
            return error.AfdLayerMismatch;
        }

        const c = try a.create(Client);
        c.* = .{
            .a = a,
            .inner = inner,
            .hidden = h,
            .topk = tk,
            .total_layers = cfg.layers,
            .start_layer = start_layer,
            .pingpong = pingpong,
            .pingpong_min_rows = pingpong_min_rows,
            .worker_cap_flags = if (mi.cap_flags != 0) mi.cap_flags else wire.AFD_CAP_PINGPONG,
            .overlap_shared = overlap_shared,
            .fp8_wire = fp8_wire,
        };

        global_stats.setHost(hp.host, hp.port);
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

        std.log.info("[nemotron-afd] Connected to Mac Metal worker {s}:{d} (start_layer={d}, local_moe={d}, remote_moe={d}, H_lat={d}, topk={d}, mac_metal={d:.2} GiB, fp8_wire={}, pingpong={}@{d})", .{
            hp.host,                                                            hp.port,  start_layer, n_local_moe,       n_remote_moe, h, tk,
            @as(f64, @floatFromInt(hr.metal_active_bytes)) / @as(f64, 1 << 30), fp8_wire, pingpong,    pingpong_min_rows,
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
        return c.inner.queryHealth();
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

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, c: Config, max_rows: usize) !?*State {
        if (c.rank != 0 or c.latent == 0) return null;
        const client = (try Client.initFromEnv(gpa, c)) orelse return null;
        errdefer client.deinit();
        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        const own = c.ownShares();
        st.* = .{
            .client = client,
            .hx = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2),
            .hy = try cuda.HostBuffer.alloc(d, max_rows * c.latent * 2),
            .hpick = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * own * 4),
            .hids = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4),
            .hwts = try cuda.HostBuffer.alloc(d, max_rows * c.top_k * 4),
        };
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
