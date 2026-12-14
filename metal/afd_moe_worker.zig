// SPDX-License-Identifier: Apache-2.0
//! Ultra-thin Apple Silicon Metal 4 / NAX Routed-MoE Worker for HybridAFD.
//!
//! Loads ONLY remote routed experts (`w1/w3/w2`) via zero-copy mmap + Metal 4 residency set.
//! Contract-capable workers read router rows once for identity. Never loads `L0..K-1`, `embed`, `head`, `norm`, `mtp`, `engram`, or attention/shared weights.
//! Serves concurrent dual-socket TCP (`TCP_NODELAY`) MoE RPCs with mandatory token auth on non-loopback binds,
//! 2 preallocated decode microbatch arenas (`<=128` rows each), and 1 prefill NAX arena (`<=2688` rows).
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pkg = @import("dsv41_metal");
const tuning_loader = @import("tuning_loader.zig");
const wire_safety = @import("wire_safety.zig");
const ep_rdma = @import("ep_rdma.zig");
const common_wire = @import("common/wire.zig");
const expert_contract = @import("expert_contract");
const common_version = @import("common/version.zig");
const common_auth = @import("common/auth.zig");
const common_zstd = @import("common/zstd_bounded.zig");
const common_stats = @import("common/stats.zig");
const common_hop = @import("common/hop_opt.zig");
const common_keep_hot = @import("common/keep_hot.zig");
const pso_spec = @import("common/pso_spec.zig");
const hf_direct = @import("common/hf_direct_loader.zig");

pub const tf_metal4 = true;

const EpPartition = ep_rdma.EpPartition;

const ExPlanArgs = extern struct { pairs: u32, experts: u32, first: u32, last: u32 };
const ExXpArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, beta: f32 = 0, lin: f32 = 0 };

fn exPlanRange(p: *const ex.Pipelines, e: mtl.ComputeEncoder, r: ex.Route, c: ex.Call, first: u32, last: u32) void {
    e.setPipeline(p.plan);
    e.setBuffer(r.ids.buf, r.ids.off, 0);
    e.setBuffer(r.slots.buf, r.slots.off, 1);
    e.setBuffer(r.nslots.buf, r.nslots.off, 2);
    e.setBuffer(r.pairs.buf, r.pairs.off, 3);
    e.setBuffer(r.where.buf, r.where.off, 4);
    e.setValue(ExPlanArgs{ .pairs = c.rows * c.topk, .experts = c.experts, .first = first, .last = last }, 5);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

fn exCombineRange(
    p: *const ex.Pipelines,
    e: mtl.ComputeEncoder,
    out: ex.Ref,
    r: ex.Route,
    weights_ref: ex.Ref,
    y: ex.Ref,
    f32_out: bool,
    c: ex.Call,
    grp_start: u32,
    grp_count: u32,
) void {
    e.setPipeline(if (f32_out) p.combine_f32 else p.combine);
    e.setBuffer(out.buf, out.off, 0);
    e.setBuffer(r.where.buf, r.where.off, 1);
    e.setBuffer(weights_ref.buf, weights_ref.off, 2);
    e.setBuffer(y.buf, y.off, 3);
    e.setBuffer(r.ids.buf, r.ids.off, 4);
    e.setValue(ExXpArgs{ .K = c.n, .N = c.k, .topk = c.topk, .rows_max = c.rows }, 5);
    e.setValue([3]u32{ ex.perGroup(c), grp_start, grp_count }, 6);
    e.dispatchThreads(mtl.Size.of(c.k, c.rows, 1), mtl.Size.of(256, 1, 1));
}

const Allocator = std.mem.Allocator;
const Config = host.config.Config;
const Pack = host.pack.Pack;
const names = host.names;
const ex = pkg.pipelines.experts;
const xm = pkg.pipelines.xmma;
const mapped = pkg.mapped;
const weights = pkg.weights;
const TuningConfig = tuning_loader.TuningConfig;
const SpecializedTable = tuning_loader.SpecializedTable;
const RuntimeModelDims = tuning_loader.RuntimeModelDims;

const FP4_COMMON_MSL: []const u8 = @embedFile("kernels/fp4_common.metal");
const ROW_STREAM_SKELETON_MSL: []const u8 = @embedFile("kernels/row_stream_moe_skeleton.metal");
const CODEC_MXFP4_MSL: []const u8 = @embedFile("kernels/codecs/mxfp4.metal");
const CODEC_NVFP4_MSL: []const u8 = @embedFile("kernels/codecs/nvfp4.metal");
const CODEC_FP8_MSL: []const u8 = @embedFile("kernels/codecs/fp8.metal");
const CODEC_BF16_MSL: []const u8 = @embedFile("kernels/codecs/bf16.metal");
const CODEC_MXFP8_MSL: []const u8 = @embedFile("kernels/codecs/mxfp8.metal");
const MXFP4_TUNED_MSL: []const u8 = @embedFile("kernels/mxfp4_moe.metal");
const NVFP4_TUNED_MSL: []const u8 = @embedFile("kernels/nvfp4_moe.metal");
const NVFP4_EP_F32_MSL: []const u8 = @embedFile("kernels/nvfp4_ep_f32.metal");
const FP8_TUNED_MSL: []const u8 = @embedFile("kernels/fp8_moe.metal");
const BF16_TUNED_MSL: []const u8 = @embedFile("kernels/bf16_moe.metal");
const MXFP8_TUNED_MSL: []const u8 = @embedFile("kernels/mxfp8_moe.metal");
const NAX_FRAG_MSL: []const u8 = @embedFile("kernels/common/nax_frag.metal");
const QWEN4_PREFILL_GEMM_MSL: []const u8 = @embedFile("kernels/qwen4_prefill_gemm.metal");

fn expandFp4Includes(a: Allocator, src: []const u8) ![]u8 {
    const entries = [_]pso_spec.IncludeEntry{
        .{ .name = "fp4_common.metal", .content = FP4_COMMON_MSL },
        .{ .name = "row_stream_moe_skeleton.metal", .content = ROW_STREAM_SKELETON_MSL },
        .{ .name = "codecs/mxfp4.metal", .content = CODEC_MXFP4_MSL },
        .{ .name = "codecs/nvfp4.metal", .content = CODEC_NVFP4_MSL },
        .{ .name = "codecs/fp8.metal", .content = CODEC_FP8_MSL },
        .{ .name = "codecs/bf16.metal", .content = CODEC_BF16_MSL },
        .{ .name = "codecs/mxfp8.metal", .content = CODEC_MXFP8_MSL },
    };
    return pso_spec.expandMslIncludes(a, src, &entries);
}

pub const AFD_QUANT_MXFP4: u32 = common_wire.AFD_QUANT_MXFP4;
pub const AFD_QUANT_NVFP4: u32 = common_wire.AFD_QUANT_NVFP4;
pub const AFD_QUANT_FP8B128: u32 = common_wire.AFD_QUANT_FP8B128;
pub const AFD_QUANT_BF16: u32 = common_wire.AFD_QUANT_BF16;

const w_routed = @import("worker/routed_layer.zig");
const w_arenas = @import("worker/arenas.zig");
const w_prearm = @import("worker/prearm.zig");
const w_net = @import("worker/net_io.zig");
const w_tcp = @import("worker/tcp_handler.zig");
const w_ep = @import("worker/ep_peer.zig");
const w_probe = @import("worker/probe_daemon.zig");

const Fp4Mode = w_routed.Fp4Mode;
const ContiguousMxfp4 = w_routed.ContiguousMxfp4;
const RoutedLayer = w_routed.RoutedLayer;
const DecodeTimer = w_arenas.DecodeTimer;
const DecodeArena = w_arenas.DecodeArena;
const PrefillArena = w_arenas.PrefillArena;
const DecompTask = w_arenas.DecompTask;
const CompTask = w_arenas.CompTask;
const PrearmPath = w_prearm.PrearmPath;
const PrearmCtrl = w_prearm.PrearmCtrl;
const ArmedDecode = w_prearm.ArmedDecode;
const ProbeDaemon = w_probe.ProbeDaemon;
const probeAcceptLoop = w_probe.probeAcceptLoop;
const runEpPeerLane = w_ep.runEpPeerLane;
const runEpStartupEchoProbe = w_ep.runEpStartupEchoProbe;
const TcpAcceptArgs = w_tcp.TcpAcceptArgs(Worker);
const tcpAcceptLoop = w_tcp.tcpAcceptLoop;
const elapsedUsU32 = w_net.elapsedUsU32;
const FusedArgs = pso_spec.FusedArgs;
const GroupedTile = pso_spec.GroupedTile;
const GroupedArgs = pso_spec.GroupedArgs;

const AFD_WIRE_MAGIC = common_wire.AFD_WIRE_MAGIC;
const AFD3_WIRE_MAGIC = common_wire.AFD3_WIRE_MAGIC;
const AFD_OP_HEALTH = common_wire.AFD_OP_HEALTH;
const AFD_OP_MOE_REQ = common_wire.AFD_OP_MOE_REQ;
const AFD_OP_MOE_RESP = common_wire.AFD_OP_MOE_RESP;
const AFD_OP_PING = common_wire.AFD_OP_PING;
const AFD_OP_RESET_STATS = common_wire.AFD_OP_RESET_STATS;
const AFD_OP_MODEL_INFO = common_wire.AFD_OP_MODEL_INFO;
const AFD_OP_WORKER_INFO = common_wire.AFD_OP_WORKER_INFO;
const AFD_OP_HELLO = common_wire.AFD_OP_HELLO;
const AFD_OP_BENCH_PROBE = common_wire.AFD_OP_BENCH_PROBE;
const AFD_OP_TUNING_DIGEST = common_wire.AFD_OP_TUNING_DIGEST;
const AFD_OP_ERR = common_wire.AFD_OP_ERR;

const AFD_STATUS_OK = common_wire.AFD_STATUS_OK;
const AFD_STATUS_UNAUTHORIZED = common_wire.AFD_STATUS_UNAUTHORIZED;
const AFD_STATUS_INVALID_REQ = common_wire.AFD_STATUS_INVALID_REQ;
const AFD_STATUS_INTERNAL_ERR = common_wire.AFD_STATUS_INTERNAL_ERR;
const AFD_STATUS_BUSY = common_wire.AFD_STATUS_BUSY;

const AFD_FLAG_ZSTD_SHUFFLE = common_wire.AFD_FLAG_ZSTD_SHUFFLE;
const AFD_FLAG_PREFILL = common_wire.AFD_FLAG_PREFILL;
const AFD_FLAG_ZLIB_SHUFFLE = common_wire.AFD_FLAG_ZLIB_SHUFFLE;
const AFD_FLAG_FP8_WIRE = common_wire.AFD_FLAG_FP8_WIRE;
const AFD_FLAG_WTS_PRESCALED = common_wire.AFD_FLAG_WTS_PRESCALED;
const AFD_FLAG_DUAL_STRIPED = common_wire.AFD_FLAG_DUAL_STRIPED;
const AFD_FLAG_PARTIAL_ALL_ZERO = common_wire.AFD_FLAG_PARTIAL_ALL_ZERO;

const AFD_FP8_WIRE_MIN_ROWS = common_wire.AFD_FP8_WIRE_MIN_ROWS;
const AFD_HELLO_MAX_TOKEN_LEN = common_wire.AFD_HELLO_MAX_TOKEN_LEN;
const AFD_MAX_CTRL_PAYLOAD = common_wire.AFD_MAX_CTRL_PAYLOAD;
const AFD_MAX_BENCH_PROBE_BYTES = common_wire.AFD_MAX_BENCH_PROBE_BYTES;
const AFD_PROBE_IDLE_WINDOW_NS = common_wire.AFD_PROBE_IDLE_WINDOW_NS;
const AFD_TUNING_DIGEST_MAX_REQ_LEN = common_wire.AFD_TUNING_DIGEST_MAX_REQ_LEN;
const AFD_CAP_FP8_WIRE = common_wire.AFD_CAP_FP8_WIRE;
const AFD_CAP_GROUPED_PREFILL = common_wire.AFD_CAP_GROUPED_PREFILL;
const AFD_CAP_PINGPONG = common_wire.AFD_CAP_PINGPONG;
const AFD_CAP_WORKER_INFO = common_wire.AFD_CAP_WORKER_INFO;
const AFD_CAP_AUTH_REQUIRED = common_wire.AFD_CAP_AUTH_REQUIRED;
const AFD_CAP_DUAL_STRIPED = common_wire.AFD_CAP_DUAL_STRIPED;
const AFD_CAP_BENCH_PROBE = common_wire.AFD_CAP_BENCH_PROBE;
const AFD_CAP_TUNING_DIGEST = common_wire.AFD_CAP_TUNING_DIGEST;
const AFD_CAP_PROBE_ONLY = common_wire.AFD_CAP_PROBE_ONLY;

const AFD_BENCH_PROBE_ECHO_RTT = common_wire.AFD_BENCH_PROBE_ECHO_RTT;
const AFD_BENCH_PROBE_UPLINK_SINK = common_wire.AFD_BENCH_PROBE_UPLINK_SINK;
const AFD_BENCH_PROBE_DOWNLINK_SRC = common_wire.AFD_BENCH_PROBE_DOWNLINK_SRC;
const AFD_BENCH_PROBE_BIDIR_ECHO = common_wire.AFD_BENCH_PROBE_BIDIR_ECHO;
const AFD_BENCH_PROBE_FLAG_TOUCH = common_wire.AFD_BENCH_PROBE_FLAG_TOUCH;

const MAX_DECODE_ROWS: u32 = w_arenas.MAX_DECODE_ROWS;
const MAX_PREFILL_ROWS: u32 = w_arenas.MAX_PREFILL_ROWS;
const MAX_COMP_THREADS: usize = wire_safety.MAX_COMP_THREADS;
const MAX_CONCURRENT_CONNS: u32 = w_net.MAX_CONCURRENT_CONNS;
const GRP_TILE_BM: u32 = 8;
const MMA_TILE_BM: u32 = 32;

const Fp4ExpertPtrs = pso_spec.Fp4ExpertPtrs;

const Afd3HealthResp = common_wire.Afd3HealthResp;
const ModelInfoResp = common_wire.ModelInfoResp;
const BenchProbeReq = common_wire.BenchProbeReq;
const BenchProbeResp = common_wire.BenchProbeResp;
const KEEPHOT_MSL = common_keep_hot.KEEPHOT_MSL;

const WireHdr = common_wire.WireHdr;
const MoeReqMeta = common_wire.MoeReqMeta;
const MoeRespMeta = common_wire.MoeRespMeta;
const CompHdr = wire_safety.CompHdr;
const CompBlock = wire_safety.CompBlock;
const HealthResp = common_wire.HealthResp;
const HelloResp = common_wire.HelloResp;
const RUsageV4 = common_stats.RUsageV4;

extern "c" fn getpid() c_int;
extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

const gpuBucket = w_prearm.gpuBucket;

fn measureGpuUsImmediate(cmd: mtl.CommandBuffer) ?u32 {
    if (cmd.gpuTimes()) |t| {
        if (t[1] > t[0]) {
            const us = (t[1] - t[0]) * 1_000_000.0;
            if (us > 0.0 and us < 60_000_000.0) {
                return @max(@as(u32, 1), @as(u32, @intFromFloat(us + 0.5)));
            }
        }
    }
    return null;
}

fn measureGpuUs(cmd: mtl.CommandBuffer, wait_elapsed_us: u32) u32 {
    return measureGpuUsImmediate(cmd) orelse wait_elapsed_us;
}

const envU32 = common_stats.envU32;
const envBool = common_stats.envBool;
const SO_NOSIGPIPE = common_wire.SO_NOSIGPIPE;
const ZlibApi = common_zstd.ZlibApi;
const nowNs = common_stats.nowNs;
const readPhys = common_stats.readPhys;
const align256 = common_stats.align256;

// ============================================================================
// Worker State
// ============================================================================
const Mxfp8Pipes = struct {
    ptrs_dec_gu: SpecializedTable,
    ptrs_dec_dc: SpecializedTable,
    ptrs_grp_gu: mtl.Pipeline,
    ptrs_grp_dn: mtl.Pipeline,
    mma_pf_gu: mtl.Pipeline,
    mma_pf_dn: mtl.Pipeline,
    nax: bool = false,

    fn deinit(self: *Mxfp8Pipes) void {
        self.ptrs_dec_gu.deinit();
        self.ptrs_dec_dc.deinit();
        self.ptrs_grp_gu.deinit();
        self.ptrs_grp_dn.deinit();
        self.mma_pf_gu.deinit();
        self.mma_pf_dn.deinit();
    }
};
const Worker = struct {
    a: Allocator,
    io: std.Io,
    device: mtl.Device,
    queues: [2]mtl.Queue,
    dual_queue: bool,
    keephot_queue: mtl.Queue,
    keephot_pipe: mtl.Pipeline,
    keephot_buf: mtl.Buffer,
    ex_pipes: ex.Pipelines,
    xm_pipes: xm.Pipelines,
    tuned_gu_pipes: SpecializedTable,
    tuned_dc_pipes: SpecializedTable,
    ptrs_dec_gu_pipes: SpecializedTable,
    ptrs_dec_dc_pipes: SpecializedTable,
    ptrs_dec_dc_f32_pipes: ?SpecializedTable = null,
    ptrs_dec_ds_pipes: ?SpecializedTable = null,
    grp_gu_pipe: mtl.Pipeline,
    grp_dn_pipe: mtl.Pipeline,
    grp_comb_pipe: mtl.Pipeline,
    grp_comb_f32_pipe: mtl.Pipeline,
    rmsnorm_rstd_pipe: mtl.Pipeline,
    rmsnorm_comb_pipe: mtl.Pipeline,
    rmsnorm_comb_f32_pipe: mtl.Pipeline,
    ptrs_grp_gu_pipe: mtl.Pipeline,
    ptrs_grp_dn_pipe: mtl.Pipeline,
    mma_pf_gu_pipe: ?mtl.Pipeline = null,
    mma_pf_dn_pipe: ?mtl.Pipeline = null,
    contig_nax_gu_pipe: ?mtl.Pipeline = null,
    contig_nax_dn_pipe: ?mtl.Pipeline = null,
    q4_nax_pf: bool = false,
    fp4_nax_pf: bool = false,
    mxfp8_pipes: ?Mxfp8Pipes = null,
    fp8_deq_pipe: mtl.Pipeline,
    fp8_q_pipe: mtl.Pipeline,
    dims: RuntimeModelDims,
    map: ?mapped.Map,
    layers: []?RoutedLayer,
    start_layer: u32,
    num_layers: u32,
    remote_mask: u128 = 0,
    resident: ?mtl.resident.Resident,
    decode_arenas: [2]DecodeArena,
    prefill_arena: PrefillArena,
    // Dynamic per-arena expert grouping buffers (sized to >= max(E, 1024); removes hard 512 expert cap!)
    dec_counts: [2][]u32 = .{ &.{}, &.{} },
    dec_offsets: [2][]u32 = .{ &.{}, &.{} },
    dec_cursor: [2][]u32 = .{ &.{}, &.{} },
    pf_counts: []u32 = &.{},
    pf_offsets: []u32 = &.{},
    pf_cursor: []u32 = &.{},
    zlib: ZlibApi,
    simulate_256gb: bool,
    enforce_cap: bool,
    metal_limit: u64 = 215 * (1 << 30),
    phys_limit: u64 = 220 * (1 << 30),
    reserve_cap: u64 = 2560 * (1 << 20),
    scratch_arena_bytes: u64 = 0,

    // Tunables parsed once at boot (zero hot-path getenv!)
    fp4_mode: Fp4Mode = .mxfp4,
    tuning: TuningConfig = .{},
    chip_slug_buf: [64]u8 = @splat(0),
    chip_slug_len: usize = 0,
    decode_gu_kernel: []const u8 = "",
    decode_dc_kernel: []const u8 = "",
    prefill_kernel: []const u8 = "",
    tuned_decode: bool = true,
    grouped_prefill: bool = true,
    ptrs_grp_min_rows: u32 = 6,
    mma_min_occ: u32 = 12,
    nax_min_rows: u32 = MAX_DECODE_ROWS + 1,
    xmma_decode: bool = true,
    xmma_prefill: bool = false,
    keephot_enabled: bool = true,
    keephot_iters: u32 = 1024,
    keephot_period_us: u32 = 0,
    keephot_min_gap_us: u32 = 1100,
    keephot_groups: u32 = 1024,
    keephot_window_ns: u64 = 2_000_000_000,
    // H0/H2 host wait/recv & pre-armed SharedEvent indirect decode state (Class E bit-identical)
    spin_wait_us: u32 = 600,
    spin_recv_us: u32 = 1200,
    spin_recv_window_ns: u64 = 50_000_000,
    prearm_enabled: bool = false,
    last_multi_mb_ns: std.atomic.Value(u64) = .init(0),
    // Updated under submit_mu[0] using actual submissions on this rank.
    normalized_order: common_hop.DecodeOrder = .{},
    normalized_rehearsed: [2]bool = .{ false, false },
    last_decode_rows_global: std.atomic.Value(u32) = .init(1),
    queue_armed: [2]std.atomic.Value(bool) = .{ .init(false), .init(false) },
    gate_ev: [2]mtl.SharedEvent = undefined,
    gate_tick: [2]u64 = .{ 0, 0 },
    prearm_ctrl_buf: [2]mtl.Buffer = undefined,
    armed: [2]ArmedDecode = .{ .{}, .{} },
    hop_stats: common_hop.HopTimingStats = .{},

    // Synchronization:
    // - `mb_mu[0..1]` serialize access to decode_arenas[0..1] (and per-MB queue when dual_queue=true!)
    // - `prefill_mu` serializes access to prefill_arena + xmma_cert.State
    // - `submit_mu[0..1]` serialize encode+commit per queue (zero cross-MB lock contention when dual_queue=true!)
    // - `stats_mu` protects telemetry + memory peak counters
    mb_mu: [2]std.Io.Mutex = .{ .init, .init },
    mb_lock_wait_ns: [2]u64 = .{ 0, 0 },
    pf_bank_mu: [2]std.Io.Mutex = .{ .init, .init },
    prefill_mu: std.Io.Mutex = .init,
    submit_mu: [2]std.Io.Mutex = .{ .init, .init },
    stats_mu: std.Io.Mutex = .init,
    stop: std.atomic.Value(bool) = .init(false),
    active_conns: std.atomic.Value(u32) = .init(0),
    active_rpcs: std.atomic.Value(u32) = .init(0),
    last_rpc_ns: std.atomic.Value(u64) = .init(0),
    decode_timer_faults: std.atomic.Value(u64) = .init(0),
    last_hw_gpu_us: [4]std.atomic.Value(u32) = .{ .init(0), .init(0), .init(0), .init(0) },

    // Auth token (mandatory for non-loopback binds unless --unsafe-no-auth)
    auth_token: ?[]const u8 = null,

    // Host silicon telemetry, single preallocated 4 MiB bench-probe scratch buffer, and atomic busy lock
    host_telemetry: common_stats.HostTelemetry = .{},
    probe_scratch: []u8 = &.{},
    probe_busy: std.atomic.Value(bool) = .init(false),
    fallback_dram_floor: f64 = 0.0,
    explicit_tuning_path: ?[]const u8 = null,

    // EP=2 state (TB5 RDMA or TCP fallback in single_10gbe mode, or direct RTX <-> Mac Rank 0 & 1 in dual_10gbe_striped mode)
    ep: EpPartition = .{ .world = 1, .rank = 0, .first = 0, .last = 0, .per_group = 0, .grp_start = 0, .grp_count = 8 },
    dual_10gbe_striped: bool = false,
    ep_fab: ?ep_rdma.EpFabric = null,
    ep_transport_name: []const u8 = "none",
    rdma_devs_buf: [256]u8 = @splat(0),
    rdma_devs_len: usize = 0,
    rdma_links: u32 = 0,
    rdma_lanes: u32 = 0,
    ep_peer_fatal: std.atomic.Value(bool) = .init(false),
    ep_seq: std.atomic.Value(u32) = .init(1),
    ep_peer_rtt_p50_us: ?f64 = null,
    ep_peer_bw_GB_s: ?f64 = null,
    dec_peer_y_f32: [2][]f32 = .{ &.{}, &.{} },
    pf_peer_y_f32: []f32 = &.{},
    total_rdma_us: u64 = 0,
    total_peer_gpu_us: u64 = 0,
    ep_rpc_calls: u64 = 0,

    // Telemetry
    metal_peak: u64 = 0,
    phys_peak: u64 = 0,
    moe_calls: u64 = 0,
    moe_rows_total: u64 = 0,
    reserve_overflows: u64 = 0,
    max_mid_pass_growth: u64 = 0,
    total_gpu_us: u64 = 0,
    total_wall_us: u64 = 0,
    load_elapsed_ms: f64 = 0.0,
    load_progress_ms: u64 = 0,
    load_bytes_loaded: u64 = 0,
    load_bytes_total: u64 = 0,
    sharded_arena_bytes: u64 = 0,
    direct_hf_active: bool = false,
    expert_proof: ?expert_contract.Evidence = null,
    direct_layout_name: []const u8 = "unknown",

    // Preallocated host scratch buffers for prefill zstd decode / zlib encode (2 banks for mb=0/1 overlap!)
    decomp_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },
    comp_shuf_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },
    comp_out_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },

    fn init(
        a: Allocator,
        io: std.Io,
        ckpt_dir: []const u8,
        start_layer: u32,
        simulate_256gb: bool,
        tuning_path: ?[]const u8,
        fp4_mode: Fp4Mode,
        ep_world: u32,
        ep_rank: u32,
        direct_hf: bool,
        load_threads: u32,
        local_layer_mask_spec: ?[]const u8,
    ) !*Worker {
        const raw_limit = if (std.c.getenv("TF_AFD_METAL_LIMIT_GIB")) |v| std.mem.span(v) else null;
        const limits = try common_stats.WorkerLimits.init(simulate_256gb, raw_limit, common_stats.readTotalRamGib(), common_stats.readWiredLimitMb());
        if (limits.active) std.log.info("afd_moe_worker: enforced Metal cap {d} bytes, physical cap {d} bytes", .{ limits.metal, limits.physical });
        const w = try a.create(Worker);
        errdefer a.destroy(w);

        const cfg_opt: ?Config = Config.read(a, io, ckpt_dir) catch null;
        var dims = RuntimeModelDims.loadFromCkpt(a, ckpt_dir) catch blk: {
            if (cfg_opt) |c| {
                break :blk RuntimeModelDims{
                    .num_layers = c.layers,
                    .hidden = c.hidden,
                    .inter = c.expert_width,
                    .experts = c.experts,
                    .topk = c.topk,
                    .act_mode = 1,
                    .act_limit = c.swiglu_limit,
                };
            }
            return error.InvalidModelConfig;
        };
        if (dims.num_layers == 0 or dims.hidden == 0 or dims.inter == 0 or dims.experts == 0 or dims.topk == 0) {
            if (cfg_opt) |c| {
                if (dims.num_layers == 0) dims.num_layers = c.layers;
                if (dims.hidden == 0) dims.hidden = c.hidden;
                if (dims.inter == 0) dims.inter = c.expert_width;
                if (dims.experts == 0) dims.experts = c.experts;
                if (dims.topk == 0) dims.topk = c.topk;
            }
        }
        const local_layer_mask: u128 = if (local_layer_mask_spec) |spec|
            try parseLocalLayerMaskArg(spec, dims.num_layers)
        else
            0;
        if (local_layer_mask == 0 and start_layer >= dims.num_layers) return error.InvalidStartLayer;
        const ep = try EpPartition.init(dims.experts, ep_world, ep_rank);
        if (ep.world > 1 and !((fp4_mode == .mxfp4 and (cfg_opt != null or dims.expert_output_rms_norm)) or
            (fp4_mode == .nvfp4 and dims.is_inkling2) or
            fp4_mode == .bf16))
        {
            std.log.err("afd_moe_worker: --ep-world 2 requires an MXFP4 (DeepSeek-V4.1/Ergo), Inkling-2 NVFP4, or BF16 checkpoint", .{});
            return error.UnsupportedEpModel;
        }

        const device = try mtl.Device.init();
        errdefer device.deinit();
        const dual_queue = envBool("TF_AFD_DUAL_QUEUE", false);
        const q0 = try pkg.boot.openQueue(device, device.hasMetal4());
        errdefer q0.deinit();
        const q1 = if (dual_queue) try pkg.boot.openQueue(device, device.hasMetal4()) else q0;
        errdefer if (dual_queue) q1.deinit();

        // Lightweight Metal 3 queue + 4 KiB buffer for idle-aware GPU clock-pinning heartbeat (0 MiB constant pages!)
        const keephot_queue = try device.queue();
        errdefer keephot_queue.deinit();
        const kh_lib = try mtl.Library.fromSource(device, KEEPHOT_MSL, mtl.CompileOptions.mlx());
        defer kh_lib.deinit();
        const keephot_pipe = try mtl.Pipeline.init(device, kh_lib, "tf_afd_keep_hot", false);
        errdefer keephot_pipe.deinit();
        const keephot_buf = try device.buffer(4096, mtl.ResourceOptions.shared);
        errdefer keephot_buf.deinit();

        const gate_ev0 = try device.sharedEvent();
        errdefer gate_ev0.deinit();
        const gate_ev1 = try device.sharedEvent();
        errdefer gate_ev1.deinit();
        const prearm_ctrl0 = try device.buffer(@max(@sizeOf(PrearmCtrl), 256), mtl.ResourceOptions.shared);
        errdefer prearm_ctrl0.deinit();
        const prearm_ctrl1 = try device.buffer(@max(@sizeOf(PrearmCtrl), 256), mtl.ResourceOptions.shared);
        errdefer prearm_ctrl1.deinit();
        @memset(prearm_ctrl0.contents()[0..@max(@sizeOf(PrearmCtrl), 256)], 0);
        @memset(prearm_ctrl1.contents()[0..@max(@sizeOf(PrearmCtrl), 256)], 0);
        const spin_wait_us = envU32("HYBRIDAFD_SPIN_WAIT_US", 600);
        const spin_recv_us = envU32("HYBRIDAFD_SPIN_RECV_US", 1200);
        const spin_recv_win_ms = envU32("HYBRIDAFD_SPIN_RECV_WINDOW_MS", 50);
        const prearm_enabled = (q0.m4 != null) and (!dual_queue or q1.m4 != null) and envBool("HYBRIDAFD_PREARM_DECODE", true);

        const ex_pipes = try ex.Pipelines.load(a, device);
        errdefer {
            var ep_p = ex_pipes;
            ep_p.deinit();
        }
        const xm_pipes = try xm.Pipelines.load(a, device);
        errdefer {
            var xp = xm_pipes;
            xp.deinit();
        }
        std.log.info("afd_moe_worker: Metal 4 NAX pipelines loaded (xmma_units={}, dual_queue={}, ep={d}/{d} E=[{d}..{d}))", .{
            xm_pipes.xu != null,
            dual_queue,
            ep.rank,
            ep.world,
            ep.first,
            ep.last,
        });

        var pack = try Pack.open(a, io, ckpt_dir);
        defer pack.deinit();

        const layer_sel = if (local_layer_mask != 0)
            try hf_direct.LayerSelection.fromLocalLayerMaskChecked(dims.num_layers, local_layer_mask)
        else
            hf_direct.LayerSelection.fromLocalLayers(dims.num_layers, start_layer);

        var first_moe_layer: ?u32 = null;
        for (0..dims.num_layers) |li| {
            if (layer_sel.includes(@intCast(li)) and dims.isMoeLayer(li)) {
                first_moe_layer = @intCast(li);
                break;
            }
        }
        const probe_layer = first_moe_layer orelse return error.NoRemoteMoeLayers;
        const is_stacked_ergo = RoutedLayer.hasStackedNormLayer(&pack, probe_layer);
        const is_stacked_inkling2 = RoutedLayer.hasStackedSoftcapExperts(&pack, probe_layer);
        if (is_stacked_ergo and fp4_mode != .mxfp4) {
            std.log.err("afd_moe_worker: detected Ergo stacked MXFP4 checkpoint but --fp4-mode={s} (expected mxfp4)", .{fp4_mode.slug()});
            return error.QuantModeMismatch;
        }
        if (is_stacked_inkling2 and fp4_mode != .nvfp4) {
            std.log.err("afd_moe_worker: detected Inkling-2 stacked NVFP4/MXFP8 checkpoint but --fp4-mode={s} (expected nvfp4)", .{fp4_mode.slug()});
            return error.QuantModeMismatch;
        }
        const ddims: hf_direct.Dims = .{
            .experts = dims.experts,
            .hidden = dims.hidden,
            .inter = dims.inter,
            .no_gate = dims.no_gate,
        };
        const direct_layout: hf_direct.Layout = if (is_stacked_ergo or is_stacked_inkling2)
            .pre_sliced
        else
            try hf_direct.detectLayoutForRange(&pack, probe_layer, dims.num_layers, fp4_mode.toDirectQuant(), ddims, .{ .first = ep.first, .last = ep.last });
        const eff_threads = std.math.clamp(load_threads, 1, hf_direct.MAX_LOAD_THREADS);
        // Engage unified F_NOCACHE direct HF loader (zero mmap) whenever:
        //   - operator passes --direct-hf (and not a dedicated stacked Ergo/Inkling-2 format), OR
        //   - official BF16/FP8 layout (never mmap full HF shards), OR
        //   - official fused gate_up_proj layout, OR
        //   - unmodified full official HF directory containing non-expert backbone tensors.
        const use_direct_hf = (!is_stacked_ergo and !is_stacked_inkling2) and (direct_hf or
            (direct_layout.isOfficial() and (fp4_mode == .bf16 or fp4_mode == .fp8b128 or direct_layout.isFused() or hf_direct.hasNonExpertTensors(&pack))));

        // NEVER mmap full official HF shards (which contain dense backbone, PLE, and local GPU layers),
        // Inkling-2 stacked checkpoints (whose w13 is deinterleaved into per-layer arenas, avoiding double-wiring),
        // or when --direct-hf or EP=2 sharding (except pre-sliced Ergo) is active.
        const need_mmap = (!use_direct_hf and !is_stacked_inkling2) and (ep.world == 1 or is_stacked_ergo);

        std.log.info("afd_moe_worker: checkpoint loader={s} (layout={s}, quant={s}, mmap={}, threads={d})", .{
            if (is_stacked_ergo) "ergo_stacked" else if (is_stacked_inkling2) "inkling2_stacked" else if (use_direct_hf) "hf_direct_nocache" else "mmap_sliced",
            @tagName(direct_layout),
            fp4_mode.slug(),
            need_mmap,
            eff_threads,
        });

        var map: ?mapped.Map = if (need_mmap) try mapped.Map.open(a, device, &pack) else null;
        errdefer if (map) |*m| m.deinit();

        const layers = try a.alloc(?RoutedLayer, dims.num_layers);
        @memset(layers, null);
        errdefer {
            for (layers) |*opt| if (opt.*) |*l| l.deinit();
            a.free(layers);
        }
        var use_generic_fp4 = (cfg_opt == null) or (fp4_mode != .mxfp4) or is_stacked_ergo or is_stacked_inkling2;
        var remote_mask: u128 = 0;
        var loaded_count: u32 = 0;
        var has_mxfp8_layers = false;
        var sharded_arena_bytes: u64 = 0;
        const map_ptr: ?*mapped.Map = if (map) |*m| m else null;
        var load_progress: hf_direct.LoadProgress = .{};
        if (use_direct_hf) {
            var planned_layers: u64 = 0;
            for (0..dims.num_layers) |li| {
                if (layer_sel.includes(@intCast(li)) and dims.isMoeLayer(li)) planned_layers += 1;
            }
            const lp_plan = hf_direct.planLayerBytes(
                fp4_mode.toDirectQuant(),
                .{ .experts = dims.experts, .hidden = dims.hidden, .inter = dims.inter, .no_gate = dims.no_gate },
                .{ .first = ep.first, .last = ep.last },
            ) catch null;
            if (lp_plan) |pl| {
                load_progress.begin(pl.payloadBytes() * planned_layers);
            }
        }
        const load_t0_ns = nowNs();
        for (0..dims.num_layers) |li| {
            if (!layer_sel.includes(@intCast(li)) or !dims.isMoeLayer(li)) continue;
            const layer_res = if (RoutedLayer.hasStackedNormLayer(&pack, @intCast(li))) blk: {
                use_generic_fp4 = true;
                break :blk try RoutedLayer.loadStackedNormFp4(a, io, device, &pack, @intCast(li), map_ptr, dims, ep);
            } else if (RoutedLayer.hasStackedSoftcapExperts(&pack, @intCast(li))) blk: {
                use_generic_fp4 = true;
                break :blk try RoutedLayer.loadStackedSoftcap(a, io, device, &pack, @intCast(li), map_ptr, dims, ep);
            } else if (use_direct_hf) blk: {
                if (ep.world > 1 and fp4_mode != .mxfp4 and fp4_mode != .bf16) return error.UnsupportedEpModel;
                break :blk try RoutedLayer.loadDirectHf(a, device, &pack, direct_layout, @intCast(li), fp4_mode, dims, ep, eff_threads, &load_progress);
            } else if (fp4_mode == .fp8b128 or fp4_mode == .bf16) blk: {
                if (ep.world > 1) return error.UnsupportedEpModel;
                break :blk try RoutedLayer.loadContiguousStacked(a, io, device, &pack, @intCast(li), map_ptr orelse return error.MissingMmap, fp4_mode, dims);
            } else if (!use_generic_fp4) blk: {
                if (RoutedLayer.load(a, io, device, &pack, &cfg_opt.?, @intCast(li), map_ptr, fp4_mode, dims, ep)) |rl| {
                    break :blk rl;
                } else |_| {
                    if (ep.world > 1) return error.UnsupportedEpModel;
                    use_generic_fp4 = true;
                    break :blk try RoutedLayer.loadGenericFp4(a, io, device, &pack, @intCast(li), map_ptr orelse return error.MissingMmap, fp4_mode, dims);
                }
            } else blk: {
                if (ep.world > 1) return error.UnsupportedEpModel;
                break :blk try RoutedLayer.loadGenericFp4(a, io, device, &pack, @intCast(li), map_ptr orelse return error.MissingMmap, fp4_mode, dims);
            };
            if (layer_res.is_mxfp8) has_mxfp8_layers = true;
            sharded_arena_bytes += layer_res.arena.length();
            layers[li] = layer_res;
            if (li < 128) remote_mask |= (@as(u128, 1) << @intCast(li));
            loaded_count += 1;
        }
        load_progress.finish();
        const lp_snap = load_progress.snapshot();
        const load_elapsed_ms: f64 = @as(f64, @floatFromInt(nowNs() - load_t0_ns)) / 1_000_000.0;
        if (loaded_count == 0) return error.NoRemoteMoeLayers;
        if (dims.expert_output_rms_norm) {
            for (layers) |opt| if (opt) |l| {
                if (l.expert_norm == null) {
                    std.log.err("afd_moe_worker: expert_output_rms_norm is enabled but layer {d} has no expert_output_norm.scale", .{l.layer});
                    return error.MissingExpertNorm;
                }
            };
        }
        std.log.info("afd_moe_worker: loaded {d} remote MoE layer(s) in {d:.1} ms ({d:.2} GiB arena)", .{
            loaded_count,
            load_elapsed_ms,
            @as(f64, @floatFromInt(sharded_arena_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });

        var decode_arenas: [2]DecodeArena = .{
            try DecodeArena.init(device, dims, ep.world),
            try DecodeArena.init(device, dims, ep.world),
        };
        errdefer {
            decode_arenas[0].deinit();
            decode_arenas[1].deinit();
        }
        // The EP leader waits for its own dispatch independently of RDMA.
        // Give each microbatch its own stamps on both ranks.
        if (q0.m4 != null and (!dual_queue or q1.m4 != null)) {
            for (&decode_arenas) |*ar| ar.timer = try DecodeTimer.init(device);
            std.log.info("Metal 4 decode timer: per-encoder timestamps, EP rank {d}/{d}", .{ ep.rank, ep.world });
        }
        var prefill_arena = try PrefillArena.init(device, dims, ep.world);
        errdefer prefill_arena.deinit();

        // Gather all buffers into one Metal residency set (<= 215 GiB under simulate_256gb).
        // For Ergo stacked per-layer shards, wire ONLY backing buffers of loaded layers so a
        // shared shard directory does not wire skipped local layers.
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        if (dims.expert_output_rms_norm) {
            for (layers) |opt| if (opt) |l| {
                for (l.backing()) |bk| {
                    var seen = false;
                    for (bufs.items) |b| if (b.id == bk.id) {
                        seen = true;
                        break;
                    };
                    if (!seen) try bufs.append(a, bk);
                }
                try bufs.append(a, l.table);
            };
        } else {
            if (map) |*m| try m.buffers(a, &bufs);
            for (layers) |opt| if (opt) |l| {
                try bufs.appendSlice(a, &.{ l.arena, l.table });
                if (l.ptrs) |pb| try bufs.append(a, pb);
            };
        }
        try bufs.appendSlice(a, &.{ decode_arenas[0].buf, decode_arenas[1].buf, prefill_arena.buf, keephot_buf });
        const res_limit_gib = envU32("TF_AFD_RESIDENCY_LIMIT_GIB", 0);
        const res_limit: ?u64 = if (res_limit_gib > 0)
            @min(@as(u64, res_limit_gib) << 30, if (limits.active) limits.metal else std.math.maxInt(u64))
        else if (limits.active)
            limits.metal
        else
            null;
        const resident = try mtl.resident.Resident.holdUnder(a, io, device, q0, bufs.items, "afd routed experts", res_limit);
        if (dual_queue) {
            if (resident) |res| q1.addResidencySet(res.held.set);
        }

        const scratch_bytes: u64 = decode_arenas[0].total_bytes + decode_arenas[1].total_bytes + prefill_arena.total_bytes + 4096;

        var has_ptrs_layers = false;
        for (layers) |opt| if (opt) |l| {
            if (l.ptrs != null) {
                has_ptrs_layers = true;
                break;
            }
        };
        var chip_slug_buf: [64]u8 = @splat(0);
        const host_chip_slug = TuningConfig.detectChipSlug(&chip_slug_buf);
        const pref_shape = fp4_mode.preferredShape(dims);
        const use_narrow_gu = (fp4_mode == .nvfp4) and dims.no_gate and (dims.hidden <= 2048);
        const active_gu_variant: pso_spec.KernelVariant = if (use_narrow_gu)
            .narrow
        else if (has_ptrs_layers or fp4_mode == .nvfp4)
            .ptrs_dec
        else
            .fused;
        const active_dc_variant: pso_spec.KernelVariant = if (has_ptrs_layers or fp4_mode == .nvfp4) .ptrs_dec else .fused;
        const ptrs_gu_variant: pso_spec.KernelVariant = if (use_narrow_gu) .narrow else .ptrs_dec;
        const shape_query: tuning_loader.ShapeQuery = .{
            .kernel_variant = switch (active_gu_variant) {
                .narrow => "narrow",
                .ptrs_dec => "ptrs_dec",
                .fused => "fused",
            },
            .has_gate = !dims.no_gate,
            .exact_k = dims.hidden,
            .inter = dims.inter,
            .topk = dims.topk,
        };
        const tuning = TuningConfig.loadEx(a, tuning_path, fp4_mode.slug(), pref_shape, shape_query);
        if (tuning.loaded and tuning.tableChipSlug().len > 0 and !std.mem.eql(u8, tuning.tableChipSlug(), host_chip_slug)) {
            std.log.warn(
                "afd_moe_worker: tuning table chip mismatch! host={s}, table={s} ({s})",
                .{ host_chip_slug, tuning.tableChipSlug(), tuning.sourcePath() },
            );
        }
        const raw_fp4_msl = switch (fp4_mode) {
            .mxfp4 => MXFP4_TUNED_MSL,
            .nvfp4 => NVFP4_TUNED_MSL,
            .fp8b128 => FP8_TUNED_MSL,
            .bf16 => BF16_TUNED_MSL,
        };
        const fp4_msl_base = try expandFp4Includes(a, raw_fp4_msl);
        defer a.free(fp4_msl_base);
        const can_use_nax = device.tensorUnits() and device.hasMetal4() and !envBool("HYBRIDAFD_DISABLE_NAX", false);
        const q4_nax_pf = (fp4_mode == .fp8b128 or fp4_mode == .bf16) and can_use_nax;
        const fp4_nax_pf = (fp4_mode == .mxfp4 or fp4_mode == .nvfp4) and can_use_nax;
        const need_nvfp4_ep_f32 = fp4_mode == .nvfp4 and ep.world > 1 and !dims.expert_output_rms_norm;
        const fp4_msl_extra: ?[]u8 = if (fp4_mode == .fp8b128 or fp4_mode == .bf16)
            try std.mem.concat(a, u8, &.{
                fp4_msl_base,
                if (q4_nax_pf) "\n#define HYBRIDAFD_USE_NAX 1\n" else "\n",
                NAX_FRAG_MSL,
                "\n",
                QWEN4_PREFILL_GEMM_MSL,
            })
        else if (fp4_nax_pf and need_nvfp4_ep_f32)
            try std.mem.concat(a, u8, &.{
                "#define HYBRIDAFD_USE_NAX 1\n",
                NAX_FRAG_MSL,
                "\n",
                fp4_msl_base,
                "\n",
                NVFP4_EP_F32_MSL,
            })
        else if (fp4_nax_pf)
            try std.mem.concat(a, u8, &.{
                "#define HYBRIDAFD_USE_NAX 1\n",
                NAX_FRAG_MSL,
                "\n",
                fp4_msl_base,
            })
        else if (need_nvfp4_ep_f32)
            try std.mem.concat(a, u8, &.{
                fp4_msl_base,
                "\n",
                NVFP4_EP_F32_MSL,
            })
        else
            null;
        defer if (fp4_msl_extra) |buf| a.free(buf);
        const fp4_msl: []const u8 = fp4_msl_extra orelse fp4_msl_base;
        const codec_spec: pso_spec.Codec = fp4_mode.codecSpec();
        const act_spec: pso_spec.ActMode = @fromBackingInt(@intCast(dims.act_mode));
        // Validate EVERY loaded bucket (or compiled-in default if unloaded) against the dispatched variant.
        try pso_spec.validateTuningBuckets(
            codec_spec,
            active_gu_variant,
            active_dc_variant,
            act_spec,
            !dims.no_gate,
            dims.hidden,
            dims.inter,
            dims.topk,
            tuning,
        );
        const mxfp4_lib = try mtl.Library.fromSource(device, fp4_msl, mtl.CompileOptions.mlx());
        defer mxfp4_lib.deinit();
        const gu_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_gate_up_glu",
            .nvfp4 => "nvfp4_gate_up_glu",
            .fp8b128 => "fp8_gate_up_glu",
            .bf16 => "bf16_gate_up_glu",
        };
        const dc_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_down_combine",
            .nvfp4 => "nvfp4_down_combine",
            .fp8b128 => "fp8_down_combine",
            .bf16 => "bf16_down_combine",
        };
        const grp_gu_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_gate_up_glu_grouped",
            .nvfp4 => "nvfp4_gate_up_glu_grouped",
            .fp8b128 => "fp8_gate_up_glu_grouped",
            .bf16 => "bf16_gate_up_glu_grouped",
        };
        const grp_dn_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_down_proj_grouped",
            .nvfp4 => "nvfp4_down_proj_grouped",
            .fp8b128 => "fp8_down_proj_grouped",
            .bf16 => "bf16_down_proj_grouped",
        };
        const ptrs_dec_gu_fn: [:0]const u8 = if (use_narrow_gu)
            "nvfp4_up_relu2_narrow_dec"
        else switch (fp4_mode) {
            .mxfp4 => "mxfp4_gate_up_glu_ptrs_dec",
            .nvfp4 => "nvfp4_gate_up_glu_ptrs_dec",
            .fp8b128 => "fp8_gate_up_glu_ptrs_dec",
            .bf16 => "bf16_gate_up_glu_ptrs_dec",
        };
        const ptrs_dec_dc_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_down_combine_ptrs_dec",
            .nvfp4 => "nvfp4_down_combine_ptrs_dec",
            .fp8b128 => "fp8_down_combine_ptrs_dec",
            .bf16 => "bf16_down_combine_ptrs_dec",
        };
        const ptrs_grp_gu_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_gate_up_glu_ptrs_grouped",
            .nvfp4 => "nvfp4_gate_up_glu_ptrs_grouped",
            .fp8b128 => "fp8_gate_up_glu_ptrs_grouped",
            .bf16 => "bf16_gate_up_glu_ptrs_grouped",
        };
        const ptrs_grp_dn_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => "mxfp4_down_proj_ptrs_grouped",
            .nvfp4 => "nvfp4_down_proj_ptrs_grouped",
            .fp8b128 => "fp8_down_proj_ptrs_grouped",
            .bf16 => "bf16_down_proj_ptrs_grouped",
        };
        const has_mma_pf = true;
        const mma_pf_gu_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => if (fp4_nax_pf) "mxfp4_gate_up_glu_nax_prefill" else "mxfp4_gate_up_glu_mma_prefill",
            .nvfp4 => if (fp4_nax_pf) "nvfp4_gate_up_glu_nax_prefill" else "nvfp4_gate_up_glu_mma_prefill",
            .fp8b128 => if (q4_nax_pf) "qwen4_fp8_gate_up_glu_nax_prefill" else "qwen4_fp8_gate_up_glu_mma_prefill",
            .bf16 => if (q4_nax_pf) "qwen4_bf16_gate_up_glu_nax_prefill" else "qwen4_bf16_gate_up_glu_mma_prefill",
        };
        const mma_pf_dn_fn: [:0]const u8 = switch (fp4_mode) {
            .mxfp4 => if (fp4_nax_pf) "mxfp4_down_proj_nax_prefill" else "mxfp4_down_proj_mma_prefill",
            .nvfp4 => if (fp4_nax_pf) "nvfp4_down_proj_nax_prefill" else "nvfp4_down_proj_mma_prefill",
            .fp8b128 => if (q4_nax_pf) "qwen4_fp8_down_proj_nax_prefill" else "qwen4_fp8_down_proj_mma_prefill",
            .bf16 => if (q4_nax_pf) "qwen4_bf16_down_proj_nax_prefill" else "qwen4_bf16_down_proj_mma_prefill",
        };
        const fused_fcs = pso_spec.functionConstantsFor(codec_spec, .fused, .gate_up_glu, act_spec, !dims.no_gate, dims.act_limit, dims.swiglu_alpha);
        const ptrs_fcs = pso_spec.functionConstantsFor(codec_spec, ptrs_gu_variant, .gate_up_glu, act_spec, !dims.no_gate, dims.act_limit, dims.swiglu_alpha);
        var tuned_gu_pipes = try SpecializedTable.initWithConstsEx(device, mxfp4_lib, gu_fn, &tuning, false, fused_fcs.fc4_has_gate, fused_fcs.fc5_act_mode, fused_fcs.fc6_f32);
        errdefer tuned_gu_pipes.deinit();
        var tuned_dc_pipes = try SpecializedTable.init(device, mxfp4_lib, dc_fn, &tuning, true);
        errdefer tuned_dc_pipes.deinit();
        var ptrs_dec_gu_pipes = try SpecializedTable.initWithConsts(device, mxfp4_lib, ptrs_dec_gu_fn, &tuning, false, ptrs_fcs.fc4_has_gate, ptrs_fcs.fc5_act_mode);
        errdefer ptrs_dec_gu_pipes.deinit();
        var ptrs_dec_dc_pipes = try SpecializedTable.initWithConsts(device, mxfp4_lib, ptrs_dec_dc_fn, &tuning, true, null, null);
        errdefer ptrs_dec_dc_pipes.deinit();
        var ptrs_dec_dc_f32_pipes: ?SpecializedTable = if (fp4_mode == .nvfp4 and ep.world > 1 and !dims.expert_output_rms_norm)
            try SpecializedTable.initWithConsts(device, mxfp4_lib, "nvfp4_down_combine_ptrs_dec_f32", &tuning, true, null, null)
        else
            null;
        errdefer if (ptrs_dec_dc_f32_pipes) |*t| t.deinit();
        var ptrs_dec_ds_pipes: ?SpecializedTable = if (fp4_mode == .mxfp4 and dims.expert_output_rms_norm)
            try SpecializedTable.initWithConsts(device, mxfp4_lib, "mxfp4_down_slots_ptrs_dec", &tuning, true, null, null)
        else
            null;
        errdefer if (ptrs_dec_ds_pipes) |*t| t.deinit();
        const grp_gu_pipe = try mtl.Pipeline.init(device, mxfp4_lib, grp_gu_fn, false);
        errdefer grp_gu_pipe.deinit();
        const grp_dn_pipe = try mtl.Pipeline.init(device, mxfp4_lib, grp_dn_fn, false);
        errdefer grp_dn_pipe.deinit();
        const grp_comb_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_weighted_combine", false);
        errdefer grp_comb_pipe.deinit();
        const grp_comb_f32_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_weighted_combine_f32", false);
        errdefer grp_comb_f32_pipe.deinit();
        const rmsnorm_rstd_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_rmsnorm_slot_rstd", false);
        errdefer rmsnorm_rstd_pipe.deinit();
        const rmsnorm_comb_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_rmsnorm_apply_combine", false);
        errdefer rmsnorm_comb_pipe.deinit();
        const rmsnorm_comb_f32_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_rmsnorm_apply_combine_f32", false);
        errdefer rmsnorm_comb_f32_pipe.deinit();
        const ptrs_grp_gu_pipe = try mtl.Pipeline.init(device, mxfp4_lib, ptrs_grp_gu_fn, false);
        errdefer ptrs_grp_gu_pipe.deinit();
        const ptrs_grp_dn_pipe = try mtl.Pipeline.init(device, mxfp4_lib, ptrs_grp_dn_fn, false);
        errdefer ptrs_grp_dn_pipe.deinit();
        const mma_pf_gu_pipe: ?mtl.Pipeline = if (has_mma_pf) try mtl.Pipeline.init(device, mxfp4_lib, mma_pf_gu_fn, false) else null;
        errdefer if (mma_pf_gu_pipe) |p| p.deinit();
        const mma_pf_dn_pipe: ?mtl.Pipeline = if (has_mma_pf) try mtl.Pipeline.init(device, mxfp4_lib, mma_pf_dn_fn, false) else null;
        errdefer if (mma_pf_dn_pipe) |p| p.deinit();
        const contig_nax_gu_pipe: ?mtl.Pipeline = if (fp4_mode == .mxfp4 and fp4_nax_pf)
            try mtl.Pipeline.init(device, mxfp4_lib, "mxfp4_contig_gate_up_glu_nax_prefill", false)
        else
            null;
        errdefer if (contig_nax_gu_pipe) |p| p.deinit();
        const contig_nax_dn_pipe: ?mtl.Pipeline = if (fp4_mode == .mxfp4 and fp4_nax_pf)
            try mtl.Pipeline.init(device, mxfp4_lib, "mxfp4_contig_down_proj_nax_prefill", false)
        else
            null;
        errdefer if (contig_nax_dn_pipe) |p| p.deinit();

        var mxfp8_pipes: ?Mxfp8Pipes = null;
        errdefer if (mxfp8_pipes) |*mp| mp.deinit();
        if (has_mxfp8_layers) {
            const mxfp8_base = try expandFp4Includes(a, MXFP8_TUNED_MSL);
            defer a.free(mxfp8_base);
            const mxfp8_src_extra: ?[]u8 = if (can_use_nax)
                try std.mem.concat(a, u8, &.{ "#define HYBRIDAFD_USE_NAX 1\n", NAX_FRAG_MSL, "\n", mxfp8_base })
            else
                null;
            defer if (mxfp8_src_extra) |buf| a.free(buf);
            const mxfp8_lib = try mtl.Library.fromSource(device, mxfp8_src_extra orelse mxfp8_base, mtl.CompileOptions.mlx());
            defer mxfp8_lib.deinit();
            const mxfp8_tuning_override: ?[]const u8 = if (tuning_path) |tp|
                (if (std.mem.indexOf(u8, tp, "mxfp8") != null) tp else null)
            else
                null;
            const mxfp8_tuning = TuningConfig.loadEx(a, mxfp8_tuning_override, "mxfp8", pref_shape, shape_query);
            try pso_spec.validateTuningBuckets(
                .mxfp8,
                .ptrs_dec,
                .ptrs_dec,
                act_spec,
                !dims.no_gate,
                dims.hidden,
                dims.inter,
                dims.topk,
                mxfp8_tuning,
            );
            const m8_fcs = pso_spec.functionConstantsFor(.mxfp8, .ptrs_dec, .gate_up_glu, act_spec, !dims.no_gate, dims.act_limit, dims.swiglu_alpha);
            var m8_dec_gu = try SpecializedTable.initWithConsts(device, mxfp8_lib, "mxfp8_gate_up_glu_ptrs_dec", &mxfp8_tuning, false, m8_fcs.fc4_has_gate, m8_fcs.fc5_act_mode);
            errdefer m8_dec_gu.deinit();
            var m8_dec_dc = try SpecializedTable.initWithConsts(device, mxfp8_lib, "mxfp8_down_combine_ptrs_dec", &mxfp8_tuning, true, null, null);
            errdefer m8_dec_dc.deinit();
            const m8_grp_gu = try mtl.Pipeline.init(device, mxfp8_lib, "mxfp8_gate_up_glu_ptrs_grouped", false);
            errdefer m8_grp_gu.deinit();
            const m8_grp_dn = try mtl.Pipeline.init(device, mxfp8_lib, "mxfp8_down_proj_ptrs_grouped", false);
            errdefer m8_grp_dn.deinit();
            const m8_pf_gu = try mtl.Pipeline.init(device, mxfp8_lib, if (can_use_nax) "mxfp8_gate_up_glu_nax_prefill" else "mxfp8_gate_up_glu_mma_prefill", false);
            errdefer m8_pf_gu.deinit();
            const m8_pf_dn = try mtl.Pipeline.init(device, mxfp8_lib, if (can_use_nax) "mxfp8_down_proj_nax_prefill" else "mxfp8_down_proj_mma_prefill", false);
            errdefer m8_pf_dn.deinit();
            mxfp8_pipes = .{
                .ptrs_dec_gu = m8_dec_gu,
                .ptrs_dec_dc = m8_dec_dc,
                .ptrs_grp_gu = m8_grp_gu,
                .ptrs_grp_dn = m8_grp_dn,
                .mma_pf_gu = m8_pf_gu,
                .mma_pf_dn = m8_pf_dn,
                .nax = can_use_nax,
            };
            std.log.info("afd_moe_worker: compiled MXFP8 mixed-precision pipelines (nax={})", .{can_use_nax});
        }
        const fp8_deq_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "afd_fp8_wire_dequant_rows", false);
        errdefer fp8_deq_pipe.deinit();
        const fp8_q_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "afd_fp8_wire_quant_rows", false);
        errdefer fp8_q_pipe.deinit();

        const default_nax_min = tuning.nax_min_rows orelse (MAX_DECODE_ROWS + 1);
        const default_xmma_dec = if (use_generic_fp4 or fp4_mode != .mxfp4) false else (tuning.xmma_decode orelse true);
        const tuned_dec = envBool("TF_AFD_TUNED_DECODE", true);
        const grouped_pf = envBool("TF_AFD_GROUPED_PREFILL", use_generic_fp4 or fp4_mode != .mxfp4);
        const default_ptrs_grp_min: u32 = if (use_narrow_gu) 16 else 6;
        const ptrs_grp_min = envU32("TF_AFD_PTRS_GRP_MIN_ROWS", default_ptrs_grp_min);
        const mma_min_occ = envU32("TF_AFD_MMA_MIN_OCC", 12);
        const nax_min = envU32("TF_AFD_NAX_MIN_ROWS", default_nax_min);
        const xmma_dec = if (use_generic_fp4 or fp4_mode != .mxfp4) false else envBool("TF_AFD_XMMA_DECODE", default_xmma_dec);
        const xmma_pf = envBool("TF_AFD_XMMA_PREFILL", false);
        const kh_on = envBool("TF_AFD_KEEPHOT", true);
        const kh_def = common_hop.defaultClockGuard(host_chip_slug);
        const kh_iters = envU32("TF_AFD_KEEPHOT_ITERS", kh_def.iters);
        const kh_period = envU32("TF_AFD_KEEPHOT_PERIOD_US", kh_def.period_us);
        const kh_min_gap = envU32("TF_AFD_KEEPHOT_MIN_GAP_US", 1100);
        const kh_groups = envU32("TF_AFD_KEEPHOT_GROUPS", kh_def.groups);
        const kh_win_ms = envU32("TF_AFD_KEEPHOT_WINDOW_MS", 2000);

        const active_dec_gu: []const u8 = if (has_ptrs_layers) ptrs_dec_gu_fn else gu_fn;
        const active_dec_dc: []const u8 = if (has_ptrs_layers) ptrs_dec_dc_fn else dc_fn;
        const active_pf_k: []const u8 = if (has_ptrs_layers and has_mma_pf) mma_pf_gu_fn else if (has_ptrs_layers) ptrs_grp_gu_fn else grp_gu_fn;
        const b1_gu = if (has_ptrs_layers) ptrs_dec_gu_pipes.select(1).cfg else tuned_gu_pipes.select(1).cfg;
        const b1_dc = if (has_ptrs_layers) ptrs_dec_dc_pipes.select(1).cfg else tuned_dc_pipes.select(1).cfg;

        if (tuning.loaded) {
            std.log.info(
                "afd_moe_worker: loaded {s} tuning {s} (host={s}, table_chip={s}, shape={s}, gu={s}[sg={d},rps={d},ku={d},sx={d}], dc={s}[sg={d},rps={d},ku={d}], mma_min_occ={d}, kh_gap_us={d})",
                .{ fp4_mode.slug(), tuning.sourcePath(), host_chip_slug, tuning.tableChipSlug(), tuning.matchedShape(), active_dec_gu, b1_gu.sg_per_tg, b1_gu.rps, b1_gu.k_unroll, b1_gu.stage_x, active_dec_dc, b1_dc.sg_per_tg, b1_dc.rps, b1_dc.k_unroll, mma_min_occ, kh_min_gap },
            );
        } else {
            std.log.info(
                "afd_moe_worker: using built-in {s} defaults (host={s}, pref_shape={s}, gu={s}[sg={d},rps={d}], dc={s}[sg={d},rps={d}], mma_min_occ={d}, kh_gap_us={d})",
                .{ fp4_mode.slug(), host_chip_slug, pref_shape, active_dec_gu, b1_gu.sg_per_tg, b1_gu.rps, active_dec_dc, b1_dc.sg_per_tg, b1_dc.rps, mma_min_occ, kh_min_gap },
            );
        }

        const grp_cap: usize = @max(@as(usize, dims.experts), 1024);
        const dec_counts: [2][]u32 = .{ try a.alloc(u32, grp_cap), try a.alloc(u32, grp_cap) };
        const dec_offsets: [2][]u32 = .{ try a.alloc(u32, grp_cap), try a.alloc(u32, grp_cap) };
        const dec_cursor: [2][]u32 = .{ try a.alloc(u32, grp_cap), try a.alloc(u32, grp_cap) };
        const pf_counts = try a.alloc(u32, grp_cap);
        const pf_offsets = try a.alloc(u32, grp_cap);
        const pf_cursor = try a.alloc(u32, grp_cap);

        var first_loaded_layer: u32 = dims.num_layers;
        for (layers, 0..) |opt, li| {
            if (opt != null) {
                first_loaded_layer = @intCast(li);
                break;
            }
        }
        const proof = if (ep.world == 1 and use_direct_hf and remote_mask != 0)
            expert_contract.workerAuto(a, io, &pack, @backingInt(fp4_mode), remote_mask) catch |err| blk: {
                std.log.info("Mixed-quant evidence unavailable ({s}), homogeneous worker only", .{@errorName(err)});
                break :blk null;
            }
        else
            null;
        w.* = .{
            .expert_proof = proof,
            .a = a,
            .io = io,
            .device = device,
            .queues = .{ q0, q1 },
            .dual_queue = dual_queue,
            .keephot_queue = keephot_queue,
            .keephot_pipe = keephot_pipe,
            .keephot_buf = keephot_buf,
            .ex_pipes = ex_pipes,
            .xm_pipes = xm_pipes,
            .tuned_gu_pipes = tuned_gu_pipes,
            .tuned_dc_pipes = tuned_dc_pipes,
            .ptrs_dec_gu_pipes = ptrs_dec_gu_pipes,
            .ptrs_dec_dc_pipes = ptrs_dec_dc_pipes,
            .ptrs_dec_dc_f32_pipes = ptrs_dec_dc_f32_pipes,
            .ptrs_dec_ds_pipes = ptrs_dec_ds_pipes,
            .grp_gu_pipe = grp_gu_pipe,
            .grp_dn_pipe = grp_dn_pipe,
            .grp_comb_pipe = grp_comb_pipe,
            .grp_comb_f32_pipe = grp_comb_f32_pipe,
            .rmsnorm_rstd_pipe = rmsnorm_rstd_pipe,
            .rmsnorm_comb_pipe = rmsnorm_comb_pipe,
            .rmsnorm_comb_f32_pipe = rmsnorm_comb_f32_pipe,
            .ptrs_grp_gu_pipe = ptrs_grp_gu_pipe,
            .ptrs_grp_dn_pipe = ptrs_grp_dn_pipe,
            .mma_pf_gu_pipe = mma_pf_gu_pipe,
            .mma_pf_dn_pipe = mma_pf_dn_pipe,
            .contig_nax_gu_pipe = contig_nax_gu_pipe,
            .contig_nax_dn_pipe = contig_nax_dn_pipe,
            .q4_nax_pf = q4_nax_pf,
            .fp4_nax_pf = fp4_nax_pf,
            .mxfp8_pipes = mxfp8_pipes,
            .fp8_deq_pipe = fp8_deq_pipe,
            .fp8_q_pipe = fp8_q_pipe,
            .dims = dims,
            .map = map,
            .layers = layers,
            .start_layer = if (local_layer_mask != 0 and first_loaded_layer < dims.num_layers) first_loaded_layer else start_layer,
            .num_layers = loaded_count,
            .remote_mask = remote_mask,
            .resident = resident,
            .decode_arenas = decode_arenas,
            .prefill_arena = prefill_arena,
            .dec_counts = dec_counts,
            .dec_offsets = dec_offsets,
            .dec_cursor = dec_cursor,
            .pf_counts = pf_counts,
            .pf_offsets = pf_offsets,
            .pf_cursor = pf_cursor,
            .zlib = ZlibApi.load(),
            .simulate_256gb = simulate_256gb,
            .enforce_cap = limits.active,
            .metal_limit = limits.metal,
            .phys_limit = limits.physical,
            .scratch_arena_bytes = scratch_bytes,
            .fp4_mode = fp4_mode,
            .tuning = tuning,
            .chip_slug_buf = chip_slug_buf,
            .chip_slug_len = host_chip_slug.len,
            .decode_gu_kernel = active_dec_gu,
            .decode_dc_kernel = active_dec_dc,
            .prefill_kernel = active_pf_k,
            .tuned_decode = tuned_dec,
            .grouped_prefill = grouped_pf,
            .ptrs_grp_min_rows = ptrs_grp_min,
            .mma_min_occ = mma_min_occ,
            .nax_min_rows = nax_min,
            .xmma_decode = xmma_dec,
            .xmma_prefill = xmma_pf,
            .keephot_enabled = kh_on,
            .keephot_iters = kh_iters,
            .keephot_period_us = kh_period,
            .keephot_min_gap_us = kh_min_gap,
            .keephot_groups = kh_groups,
            .keephot_window_ns = @as(u64, kh_win_ms) * 1_000_000,
            .spin_wait_us = spin_wait_us,
            .spin_recv_us = spin_recv_us,
            .spin_recv_window_ns = @as(u64, spin_recv_win_ms) * 1_000_000,
            .prearm_enabled = prearm_enabled,
            .gate_ev = .{ gate_ev0, gate_ev1 },
            .prearm_ctrl_buf = .{ prearm_ctrl0, prearm_ctrl1 },
            .ep = ep,
            .load_elapsed_ms = load_elapsed_ms,
            .load_progress_ms = if (lp_snap.elapsed_ms > 0) lp_snap.elapsed_ms else @as(u64, @intFromFloat(@max(0.0, load_elapsed_ms))),
            .load_bytes_loaded = lp_snap.bytes_loaded,
            .load_bytes_total = lp_snap.bytes_total,
            .sharded_arena_bytes = sharded_arena_bytes,
            .direct_hf_active = use_direct_hf,
            .direct_layout_name = @tagName(direct_layout),
        };

        if (ep.world == 2 and ep.rank == 0) {
            for (0..2) |mb| {
                w.dec_peer_y_f32[mb] = try a.alloc(f32, @as(usize, MAX_DECODE_ROWS) * dims.hidden);
                @memset(w.dec_peer_y_f32[mb], 0.0);
            }
            w.pf_peer_y_f32 = try a.alloc(f32, @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
            @memset(w.pf_peer_y_f32, 0.0);
        }

        // Single preallocated 4 MiB bench-probe scratch buffer (zero per-connection heap growth)
        w.probe_scratch = try a.alloc(u8, AFD_MAX_BENCH_PROBE_BYTES);
        @memset(w.probe_scratch, 0x5A);
        w.scratch_arena_bytes += AFD_MAX_BENCH_PROBE_BYTES;
        w.host_telemetry = common_stats.HostTelemetry.collectStatic();
        w.explicit_tuning_path = tuning_path;
        w.fallback_dram_floor = if (w.tuning.dramFloorGbps() > 0.0)
            w.tuning.dramFloorGbps()
        else
            TuningConfig.detectFallbackDramFloor(a, w.host_telemetry.chipSlug(), w.host_telemetry.gpu_cores);

        // Preallocate per-thread compression scratch buffers (2 banks for concurrent 2-socket prefill overlap)
        const blk_raw: usize = ((MAX_PREFILL_ROWS + MAX_COMP_THREADS - 1) / MAX_COMP_THREADS) * dims.hidden * 2;
        const dec_sz: usize = @max(blk_raw, 4 * 1024 * 1024) + std.compress.zstd.block_size_max;
        for (0..2) |bank| {
            for (0..MAX_COMP_THREADS) |i| {
                w.decomp_bufs[bank][i] = try a.alloc(u8, dec_sz);
                w.comp_shuf_bufs[bank][i] = try a.alloc(u8, blk_raw);
                w.comp_out_bufs[bank][i] = try a.alloc(u8, blk_raw + 65536);
            }
        }

        // Warmup Metal 4 pipelines, command buffer allocators, both queues' buffer tables, and keephot BEFORE serving
        try w.warmup();

        const cur_metal = device.allocated();
        const phys = readPhys();
        w.metal_peak = cur_metal;
        w.phys_peak = @max(phys.cur, phys.peak);
        if (w.enforce_cap) try common_stats.WorkerLimits.checkPhysical(w.phys_limit, phys);
        if (w.enforce_cap and cur_metal > w.metal_limit) {
            std.log.err("afd_moe_worker: METAL CAP EXCEEDED AT BOOT: metal={d:.2} GiB, phys={d:.2} GiB", .{
                @as(f64, @floatFromInt(cur_metal)) / @as(f64, 1 << 30),
                @as(f64, @floatFromInt(phys.cur)) / @as(f64, 1 << 30),
            });
            return error.Simulated256GbMemoryCapExceeded;
        }
        const mapped_shards: usize = if (w.map) |m| m.stats.shards else 0;
        const wired_weight_bytes: u64 = if (w.map) |m| m.stats.wired else sharded_arena_bytes;
        std.log.info(
            "afd_moe_worker: READY H={d} I={d} E={d} (local={d} [{d}..{d}) ep={d}/{d}) topk={d} layers=[{d}..{d}) ({d} shards, {d:.2} GiB weights, {d:.1} MiB scratch), metal={d:.2} GiB, phys={d:.2} GiB, sim256={}, dual_q={}, grp_pf={}, keephot={}",
            .{
                dims.hidden,
                dims.inter,
                dims.experts,
                ep.count(),
                ep.first,
                ep.last,
                ep.rank,
                ep.world,
                dims.topk,
                start_layer,
                dims.num_layers,
                mapped_shards,
                @as(f64, @floatFromInt(wired_weight_bytes)) / @as(f64, 1 << 30),
                @as(f64, @floatFromInt(scratch_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(cur_metal)) / @as(f64, 1 << 30),
                @as(f64, @floatFromInt(phys.cur)) / @as(f64, 1 << 30),
                simulate_256gb,
                dual_queue,
                grouped_pf,
                kh_on,
            },
        );
        std.log.info(
            "afd_moe_worker: clock guard enabled={} groups={d} iters={d} period_us={d} min_gap_us={d} window_ms={d}",
            .{ kh_on, kh_groups, kh_iters, kh_period, kh_min_gap, kh_win_ms },
        );
        return w;
    }

    fn submitKeepHotRetained(w: *Worker) mtl.CommandBuffer {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = w.keephot_queue.commandBuffer();
        const e = cmd.compute(.serial);
        e.setPipeline(w.keephot_pipe);
        e.setBuffer(w.keephot_buf, 0, 0);
        e.setValue(w.keephot_iters, 1);
        e.dispatchGroups(mtl.Size.of(w.keephot_groups, 1, 1), mtl.Size.of(256, 1, 1));
        e.end();
        cmd.commit();
        _ = mtl.objc.retain(cmd.id);
        return cmd;
    }

    fn retireKeepHotRetained(_: *Worker, cmd: mtl.CommandBuffer) bool {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        cmd.wait();
        const ok = cmd.failure() == null;
        mtl.objc.release(cmd.id);
        return ok;
    }

    fn keepHotShouldContinue(w: *Worker) bool {
        if (w.stop.load(.acquire)) return false;
        if (w.active_rpcs.load(.acquire) != 0) return false;
        const last = w.last_rpc_ns.load(.acquire);
        if (last == 0) return false;
        const now = nowNs();
        const gap_ns = if (now > last) now - last else 0;
        const min_gap_ns: u64 = @as(u64, w.keephot_min_gap_us) * 1000;
        return gap_ns >= min_gap_ns and gap_ns <= w.keephot_window_ns;
    }

    fn runKeepHotOnce(w: *Worker) void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = w.keephot_queue.commandBufferUnretained();
        const e = cmd.compute(.serial);
        e.setPipeline(w.keephot_pipe);
        e.setBuffer(w.keephot_buf, 0, 0);
        e.setValue(w.keephot_iters, 1);
        e.dispatchGroups(mtl.Size.of(w.keephot_groups, 1, 1), mtl.Size.of(256, 1, 1));
        e.end();
        cmd.commit();
        common_hop.finishClockGuard(cmd, w.keephot_period_us);
    }

    // Boot is single-threaded and every gated rehearsal has been disarmed.
    // Metal 4 allocates a slot's first constant page on setValue. Pre-arm
    // uses a bound control buffer instead, so merely cycling the ring can
    // leave holes. Use only the private scratch buffer, before sampling caps.
    fn warmConstantPages(w: *Worker, qi: usize) !void {
        const queue = w.queues[qi];
        const state = queue.m4 orelse return;
        const plan = common_hop.ConstantPageWarmup.plan(state);
        if (plan.missing == 0) return;
        for (0..plan.commands) |_| {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = queue.commandBuffer();
            const e = cmd.compute(.serial);
            e.setPipeline(w.keephot_pipe);
            e.setBuffer(w.keephot_buf, 0, 0);
            e.setValue(@as(u32, 1), 1);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cmd.commit();
            cmd.wait();
            if (cmd.failure() != null) return error.ConstantPageWarmupFailed;
        }
        if (common_hop.ConstantPageWarmup.plan(state).missing != 0) return error.ConstantPageWarmupIncomplete;
        std.log.info("afd_moe_worker: queue {d} primed {d} missing constant pages in {d} commands", .{ qi, plan.missing, plan.commands });
    }

    fn warmup(w: *Worker) !void {
        const H = w.dims.hidden;
        const E_cnt = w.ep.count();
        const TK = w.dims.topk;
        const inv_tk: f32 = 1.0 / @as(f32, @floatFromInt(TK));
        const f32_out = (w.ep.world > 1);
        var first_layer: ?u32 = null;
        for (w.start_layer..w.layers.len) |li| {
            if (w.layers[li] != null) {
                first_layer = @intCast(li);
                break;
            }
        }
        const fl = first_layer orelse return error.NoRemoteMoeLayers;
        // Warm up ALL loaded layers on BOTH queues (registers every shard/table address in Metal 4 tables -> 0 mid-pass growth!)
        for (0..2) |mb| {
            const ar = &w.decode_arenas[mb];
            @memset(ar.buf.contents()[ar.x.off .. ar.x.off + 16 * @as(usize, H) * 2], 0);
            const ids: [*]u32 = @ptrCast(@alignCast(ar.buf.contents() + ar.ids.off));
            const wts: [*]f32 = @ptrCast(@alignCast(ar.buf.contents() + ar.wts.off));
            for (0..16 * @as(usize, TK)) |k| {
                ids[k] = w.ep.first + @as(u32, @intCast(k % E_cnt));
                wts[k] = inv_tk;
            }
            for (w.start_layer..w.layers.len) |li| {
                if (w.layers[li] == null) continue;
                _ = try w.execDecodeLocal(@intCast(li), @intCast(mb), 1, false, f32_out);
                _ = try w.execDecodeLocal(@intCast(li), @intCast(mb), 2, false, f32_out);
                _ = try w.execDecodeLocal(@intCast(li), @intCast(mb), 4, false, f32_out);
                _ = try w.execDecodeLocal(@intCast(li), @intCast(mb), 8, false, f32_out);
                _ = try w.execDecodeLocal(@intCast(li), @intCast(mb), 16, false, f32_out);
            }
            if (w.xmma_decode) {
                _ = try w.execDecodeXmma(@intCast(fl), @intCast(mb), 16, f32_out);
            }
            // No connections exist yet. Rehearse the gated encoder as well as
            // the ordinary commit, using the same initialized arena and IDs.
            if (w.normalizedPrearm(1)) {
                const lane: u32 = @intCast(mb);
                const next = w.nextRemoteLayer(fl) orelse continue;
                if (next <= fl or w.layers[next].?.ptrs == null or w.layers[next].?.is_mxfp8) continue;
                defer w.disarmAll();
                const out = if (f32_out) ar.y_f32 else ar.y;
                const stride = @as(usize, H) * (if (f32_out) @as(usize, 4) else 2);
                const act_stride = @as(usize, TK) * w.dims.inter * 2;
                const slot_stride = @as(usize, TK) * H * 2;
                const norm_stride = @as(usize, TK) * 4;
                const reference = try w.a.alloc(u8, 4 * (act_stride + slot_stride + norm_stride + stride));
                defer w.a.free(reference);
                const x: [*]u16 = @ptrCast(@alignCast(ar.buf.contents() + ar.x.off));
                @memset(x[0 .. H * 4], 0x3f80);
                defer @memset(x[0 .. H * 4], 0);
                // Compare the gated result against ordinary submission using
                // the same nonzero input, even when a rank writes FP32.
                for (1..5) |n| {
                    const rows: u32 = @intCast(n);
                    if (!w.normalizedPrearm(rows)) break;
                    const spans = [_][]u8{
                        ar.act.buf.contents()[ar.act.off .. ar.act.off + n * act_stride],
                        ar.eout.buf.contents()[ar.eout.off .. ar.eout.off + n * slot_stride],
                        ar.slot_rstd.buf.contents()[ar.slot_rstd.off .. ar.slot_rstd.off + n * norm_stride],
                        out.buf.contents()[out.off .. out.off + n * stride],
                    };
                    _ = try w.execDecodeLocal(next, lane, rows, false, f32_out);
                    // Poison every intermediate. The next command must actually
                    // write each stage, even if the final combine needs only a subset.
                    var off: usize = 0;
                    for (spans) |bytes| {
                        @memcpy(reference[off..][0..bytes.len], bytes);
                        off += bytes.len;
                        @memset(bytes, 0xa5);
                    }
                    w.prepareDecode(fl, lane, rows, .rehearsal);
                    if (w.armed[0].path != .ptrs_normalized or !w.armed[0].active) return error.MissingGatedDecode;
                    const hits = w.hop_stats.prearm_hits.load(.monotonic);
                    _ = try w.execDecodeLocal(next, lane, rows, false, f32_out);
                    if (w.hop_stats.prearm_hits.load(.monotonic) != hits + 1) return error.MissingGatedDecode;
                    off = 0;
                    for (spans) |bytes| {
                        if (!std.mem.eql(u8, reference[off..][0..bytes.len], bytes)) return error.GatedDecodeMismatch;
                        off += bytes.len;
                        @memset(bytes, 0x5a);
                    }
                    w.prepareDecode(fl, lane, rows, .rehearsal);
                    if (!w.armed[0].active or w.armed[0].path != .ptrs_normalized) return error.MissingGatedDecode;
                    w.disarmAll();
                    for (spans) |bytes| {
                        if (!std.mem.allEqual(u8, bytes, 0x5a)) return error.GatedDecodeCancellationFailed;
                    }
                }
                w.normalized_rehearsed[mb] = true;
            } else if (w.prearm_enabled and w.ep.world == 1) {
                const lane: u32 = @intCast(mb);
                const qi = w.queueIdx(lane);
                defer w.disarmAll();
                w.prepareDecode(fl, lane, 1, .rehearsal);
                if (w.armed[qi].active) {
                    const next = w.armed[qi].layer_id;
                    _ = try w.execDecodeLocal(next, lane, 1, false, false);
                }
            }
        }
        {
            const pa = &w.prefill_arena;
            const n_warm: u32 = 130;
            for (0..2) |bk| {
                @memset(pa.buf.contents()[pa.x[bk].off .. pa.x[bk].off + @as(usize, n_warm) * H * 2], 0);
                const ids: [*]u32 = @ptrCast(@alignCast(pa.buf.contents() + pa.ids[bk].off));
                const wts: [*]f32 = @ptrCast(@alignCast(pa.buf.contents() + pa.wts[bk].off));
                for (0..@as(usize, n_warm) * TK) |i| {
                    ids[i] = w.ep.first + @as(u32, @intCast(i % E_cnt));
                    wts[i] = inv_tk;
                }
            }
            _ = try w.execPrefillLocal(fl, 0, n_warm, false, false, f32_out);
            if (!f32_out and w.grouped_prefill and (w.layers[fl].?.contig != null or w.layers[fl].?.ptrs != null)) {
                _ = try w.execPrefillLocal(fl, 0, n_warm, true, false, false);
            }
        }
        try w.warmConstantPages(0);
        if (w.dual_queue) try w.warmConstantPages(1);
        w.runKeepHotOnce();
        // The first live request starts without a warmup latency prediction.
        for (&w.last_hw_gpu_us) |*bucket| bucket.store(0, .release);
        // Reset counters after warmup
        w.moe_calls = 0;
        w.moe_rows_total = 0;
        w.reserve_overflows = 0;
        w.max_mid_pass_growth = 0;
        w.total_gpu_us = 0;
        w.total_wall_us = 0;
        w.total_rdma_us = 0;
        w.total_peer_gpu_us = 0;
        w.ep_rpc_calls = 0;
        w.normalized_order = .{};
        if (w.prearm_enabled and (w.ep.world == 1 or w.normalizedPrearm(1))) {
            std.log.info("afd_moe_worker: warmup gated decode hits={d}", .{w.hop_stats.prearm_hits.load(.monotonic)});
        }
        w.hop_stats.reset();
    }

    pub fn recordPass(w: *Worker, before_metal: u64, n_rows: u32, gpu_us: u32, wall_us: u32) !void {
        const after_metal = w.device.allocated();
        const growth: u64 = if (after_metal > before_metal) after_metal - before_metal else 0;

        w.stats_mu.lockUncancelable(w.io);
        const call_idx = w.moe_calls;
        w.moe_calls += 1;
        w.moe_rows_total += n_rows;
        w.total_gpu_us += gpu_us;
        w.total_wall_us += wall_us;
        if (after_metal > w.metal_peak) w.metal_peak = after_metal;
        if (growth > w.max_mid_pass_growth) w.max_mid_pass_growth = growth;
        if (growth > 0) {
            w.reserve_overflows += 1;
            w.stats_mu.unlock(w.io);
            std.log.err("afd_moe_worker: MID-PASS METAL ALLOCATION +{d} bytes (before={d}, after={d})", .{ growth, before_metal, after_metal });
            if (w.enforce_cap) return error.MidPassMetalAllocation;
            return;
        }
        const sample_phys = (call_idx & 63) == 0;
        w.stats_mu.unlock(w.io);

        if (sample_phys) {
            const phys = readPhys();
            w.stats_mu.lockUncancelable(w.io);
            if (phys.cur > w.phys_peak) w.phys_peak = phys.cur;
            if (phys.peak > w.phys_peak) w.phys_peak = phys.peak;
            if (w.enforce_cap) common_stats.WorkerLimits.checkPhysical(w.phys_limit, phys) catch |err| {
                w.reserve_overflows += 1;
                w.stats_mu.unlock(w.io);
                return err;
            };
            w.stats_mu.unlock(w.io);
        }
        if (w.enforce_cap and after_metal > w.metal_limit) {
            w.stats_mu.lockUncancelable(w.io);
            w.reserve_overflows += 1;
            w.stats_mu.unlock(w.io);
            return error.Simulated256GbMemoryCapExceeded;
        }
    }

    pub inline fn queueIdx(w: *const Worker, mb: u32) usize {
        return if (w.dual_queue) @intCast(mb & 1) else 0;
    }

    pub inline fn prearmCtrl(w: *Worker, qi: usize) *PrearmCtrl {
        return @ptrCast(@alignCast(w.prearm_ctrl_buf[qi].contents()));
    }

    pub inline fn setQueueArmed(w: *Worker, qi: usize, armed: bool) void {
        w.queue_armed[qi].store(armed, .release);
    }

    pub const hasArmed = w_prearm.hasArmed;
    pub const disarmQueueLocked = w_prearm.disarmQueueLocked;
    pub const disarmStale = w_prearm.disarmStale;
    pub const disarmAll = w_prearm.disarmAll;
    pub const skipNormalizedLane = w_prearm.skipNormalizedLane;
    pub const nextRemoteLayer = w_prearm.nextRemoteLayer;
    pub const isMultiLaneActive = w_prearm.isMultiLaneActive;
    pub const effectiveSpinWaitUs = w_prearm.effectiveSpinWaitUs;
    pub const effectiveSpinRecvUs = w_prearm.effectiveSpinRecvUs;
    pub const normalizedPrearm = w_prearm.normalizedPrearm;
    pub const prepareDecode = w_prearm.prepareDecode;

    /// Called under mb_mu for this arena after command completion. One
    /// source feeds both telemetry and adaptation, including asynchronous EP.
    fn finishDecodeTiming(w: *Worker, cmd: mtl.CommandBuffer, mb: u32, rows: u32, start_ns: u64, wait_ns: u64, fallback_us: u32) !u32 {
        const ar = &w.decode_arenas[mb & 1];
        const lock_ns = w.mb_lock_wait_ns[mb & 1];
        w.mb_lock_wait_ns[mb & 1] = 0;
        const measured = if (ar.timer) |t|
            t.elapsedUs(start_ns) catch |err| {
                _ = w.decode_timer_faults.fetchAdd(1, .monotonic);
                std.log.err("decode timestamp failure on rank {d} lane {d}: {s}", .{ w.ep.rank, mb & 1, @errorName(err) });
                return err;
            }
        else
            measureGpuUsImmediate(cmd);
        // Legacy Metal may not have delivered its command feedback yet.
        const sample = measured orelse fallback_us;
        w.last_hw_gpu_us[gpuBucket(rows)].store(sample, .release);
        if (measured) |us| w.hop_stats.recordQueueWait(wait_ns + lock_ns, us);
        return sample;
    }

    /// Commit direct decode Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitDecodeDirect(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        try pso_spec.requireUpstreamTable(w.fp4_mode.codecSpec(), layer.table.length(), w.dims.experts, @sizeOf(ex.ExpertPtrs));
        const ar = &w.decode_arenas[mb & 1];
        const qi = w.queueIdx(mb);
        const call: ex.Call = .{ .rows = n_rows, .k = w.dims.hidden, .n = w.dims.inter, .experts = w.dims.experts, .topk = w.dims.topk };
        try ex.check(call);
        const route: ex.Route = .{
            .ids = ar.ids,
            .weights = ar.wts,
            .slots = ar.slots,
            .nslots = ar.nslots,
            .pairs = ar.pairs,
            .where = ar.where,
        };
        const table: ex.Ref = .{ .buf = layer.table };
        const y_ref = if (f32_out) ar.y_f32 else ar.y;

        w.submit_mu[qi].lockUncancelable(w.io);
        defer w.submit_mu[qi].unlock(w.io);
        w.disarmQueueLocked(qi, false);
        const cmd = w.queues[qi].commandBuffer();
        const e = cmd.compute(.concurrent);
        if (ar.timer) |timer| timer.stamp(e, 0);
        ex.use(e, layer.backing());
        ex.quant(&w.ex_pipes, e, ar.x, ar.xq, ar.xqs, call);
        exPlanRange(&w.ex_pipes, e, route, call, w.ep.first, w.ep.last);
        e.barrier();
        ex.upCoded(&w.ex_pipes, e, ar.xq, ar.xqs, table, route, ar.act, call);
        e.barrier();
        ex.down(&w.ex_pipes, e, ar.act, table, route, ar.eout, call);
        e.barrier();
        exCombineRange(&w.ex_pipes, e, ar.eout, route, ar.ones, y_ref, f32_out, call, w.ep.grp_start, w.ep.grp_count);
        if (ar.timer) |timer| timer.stamp(e, 1);
        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute decode routed MoE (`1..128` rows) on microbatch arena `mb` using exact direct kernels.
    fn execDecodeDirect(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const start_ns = nowNs();
        const cmd = try w.commitDecodeDirect(layer_id, mb, n_rows, f32_out);
        const wait_ns = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
        const elapsed_us: u32 = @intCast(wait_ns / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return w.finishDecodeTiming(cmd, mb, n_rows, start_ns, wait_ns, elapsed_us);
    }

    /// Commit NAX XMMA decode Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitDecodeXmma(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        try pso_spec.requireUpstreamTable(w.fp4_mode.codecSpec(), layer.table.length(), w.dims.experts, @sizeOf(ex.ExpertPtrs));
        const ar = &w.decode_arenas[mb & 1];
        const qi = w.queueIdx(mb);
        const dcall: ex.Call = .{ .rows = n_rows, .k = w.dims.hidden, .n = w.dims.inter, .experts = w.dims.experts, .topk = w.dims.topk };
        const xcall: xm.Call = .{ .rows = n_rows, .k = w.dims.hidden, .n = w.dims.inter, .experts = w.dims.experts };
        try xm.check(xcall);
        const route: ex.Route = .{
            .ids = ar.ids,
            .weights = ar.wts,
            .slots = ar.slots,
            .nslots = ar.nslots,
            .pairs = ar.pairs,
            .where = ar.where,
        };
        const table: ex.Ref = .{ .buf = layer.table };
        const y_ref = if (f32_out) ar.y_f32 else ar.y;

        w.submit_mu[qi].lockUncancelable(w.io);
        defer w.submit_mu[qi].unlock(w.io);
        w.disarmQueueLocked(qi, false);
        const cmd = w.queues[qi].commandBuffer();
        const e = cmd.compute(.serial);
        if (ar.timer) |timer| timer.stamp(e, 0);
        ex.use(e, layer.backing());
        exPlanRange(&w.ex_pipes, e, route, dcall, w.ep.first, w.ep.last);
        xm.tiles(&w.xm_pipes, e, route, ar.xtiles);
        xm.quant(&w.xm_pipes, e, ar.x, ar.xcodes, ar.xscales, xcall);
        xm.up(&w.xm_pipes, e, ar.xcodes, ar.xscales, table, route, ar.xtiles, ar.act, xcall);
        xm.down(&w.xm_pipes, e, ar.act, ar.xdq, table, ar.xtiles, ar.eout, xcall);
        exCombineRange(&w.ex_pipes, e, ar.eout, route, ar.ones, y_ref, f32_out, dcall, w.ep.grp_start, w.ep.grp_count);
        if (ar.timer) |timer| timer.stamp(e, 1);
        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute decode routed MoE (`1..128` rows) on microbatch arena `mb` via single-pass bit-equal NAX (`xmma`).
    fn execDecodeXmma(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const start_ns = nowNs();
        const cmd = try w.commitDecodeXmma(layer_id, mb, n_rows, f32_out);
        const wait_ns = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
        const elapsed_us: u32 = @intCast(wait_ns / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: decode xmma GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return w.finishDecodeTiming(cmd, mb, n_rows, start_ns, wait_ns, elapsed_us);
    }

    /// Execute decode routed MoE (`1..128` rows) via specialized function-constant
    /// `mxfp4_gate_up_glu` + `mxfp4_down_combine` pipelines loaded from `tuning/<chip>_mxfp4.json`.
    fn execDecodeTuned(w: *Worker, layer_id: u32, mb: u32, n_rows: u32) !u32 {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        const contig = layer.contig orelse return w.execDecodeDirect(layer_id, mb, n_rows, false);
        const ar = &w.decode_arenas[mb & 1];
        const qi = w.queueIdx(mb);
        const gu = w.tuned_gu_pipes.select(n_rows);
        const dc = w.tuned_dc_pipes.select(n_rows);
        const fargs: FusedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = 0,
            .e_count = w.dims.experts,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = 1.0,
        };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const start_ns = nowNs();

        const gu_l = pso_spec.gateUpDecodeLaunch(w.fp4_mode.codecSpec(), gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, w.dims.inter, n_rows * w.dims.topk);
        const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);

        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[qi].lockUncancelable(w.io);
            defer w.submit_mu[qi].unlock(w.io);
            const a_hit = w.armed[qi].active and
                w.armed[qi].path == .tuned and
                w.armed[qi].layer_id == layer_id and
                w.armed[qi].mb == (mb & 1) and
                w.armed[qi].gu_pipe_id == @intFromPtr(gu.pipe.id) and
                w.armed[qi].dc_pipe_id == @intFromPtr(dc.pipe.id) and
                w.armed[qi].gu_tg_mem == gu_l.tg_mem_bytes and
                w.armed[qi].dc_tg_mem == dc_l.tg_mem_bytes and
                w.armed[qi].gu_tg_threads == gu_l.tg_threads and
                w.armed[qi].dc_tg_threads == dc_l.tg_threads;
            if (a_hit) {
                const ctrl = w.prearmCtrl(qi);
                ctrl.fargs = fargs;
                ctrl.ind_gu = .{ gu_l.grid_x, gu_l.grid_y, 1 };
                ctrl.ind_dc = .{ dc_l.grid_x, dc_l.grid_y, 1 };
                const tick = w.armed[qi].gate_tick;
                cmd = w.armed[qi].cmd;
                w.armed[qi].active = false;
                w.setQueueArmed(qi, false);
                w.gate_ev[qi].set(tick);
                _ = w.hop_stats.prearm_hits.fetchAdd(1, .monotonic);
            } else {
                w.disarmQueueLocked(qi, true);
                cmd = w.queues[qi].commandBuffer();
                const e = cmd.compute(.serial);
                if (ar.timer) |t| t.stamp(e, 0);
                ex.use(e, layer.backing());

                // 1. Fused FP4 gate + up + SwiGLU
                e.setPipeline(gu.pipe);
                e.setBuffer(ar.x.buf, ar.x.off, 0);
                e.setBuffer(contig.wg_buf, contig.wg_off, 1);
                e.setBuffer(contig.sg_buf, contig.sg_off, 2);
                e.setBuffer(contig.wu_buf, contig.wu_off, 3);
                e.setBuffer(contig.su_buf, contig.su_off, 4);
                e.setBuffer(ar.ids.buf, ar.ids.off, 5);
                e.setBuffer(ar.act.buf, ar.act.off, 6);
                e.setValue(fargs, 7);
                if (gu_l.tg_mem_bytes > 0) e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
                e.dispatchGroups(
                    mtl.Size.of(gu_l.grid_x, gu_l.grid_y, 1),
                    mtl.Size.of(gu_l.tg_threads, 1, 1),
                );

                // 2. Fused FP4 warp-compacted down_proj + weighted topk combine
                e.setPipeline(dc.pipe);
                e.setBuffer(ar.act.buf, ar.act.off, 0);
                e.setBuffer(contig.wd_buf, contig.wd_off, 1);
                e.setBuffer(contig.sd_buf, contig.sd_off, 2);
                e.setBuffer(ar.ids.buf, ar.ids.off, 3);
                e.setBuffer(ar.wts.buf, ar.wts.off, 4);
                e.setBuffer(ar.y.buf, ar.y.off, 5);
                e.setValue(fargs, 6);
                if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
                e.dispatchGroups(
                    mtl.Size.of(dc_l.grid_x, dc_l.grid_y, 1),
                    mtl.Size.of(dc_l.tg_threads, 1, 1),
                );

                if (ar.timer) |t| t.stamp(e, 1);
                e.end();
                cmd.commit();
            }
        }
        const wait_ns = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
        const elapsed_us: u32 = @intCast(wait_ns / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: tuned decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return w.finishDecodeTiming(cmd, mb, n_rows, start_ns, wait_ns, elapsed_us);
    }

    pub fn encodeCombine(
        w: *Worker,
        e: mtl.ComputeEncoder,
        layer: *const RoutedLayer,
        eout: ex.Ref,
        slot_rstd: ex.Ref,
        ids: ex.Ref,
        wts: ex.Ref,
        y_dst: ex.Ref,
        fargs: FusedArgs,
        n_rows: u32,
        f32_out: bool,
        gate: ?mtl.Buffer,
    ) void {
        if (w.dims.expert_output_rms_norm) {
            const enorm = layer.expert_norm.?;
            e.setPipeline(w.rmsnorm_rstd_pipe);
            e.setBuffer(eout.buf, eout.off, 0);
            e.setBuffer(ids.buf, ids.off, 1);
            e.setBuffer(slot_rstd.buf, slot_rstd.off, 2);
            if (gate) |ctrl| e.setBuffer(ctrl, @offsetOf(PrearmCtrl, "fargs"), 3) else e.setValue(fargs, 3);
            e.setValue(w.dims.rms_eps, 4);
            if (gate) |ctrl| {
                e.dispatchIndirect(ctrl, @offsetOf(PrearmCtrl, "ind_norm"), mtl.Size.of(256, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(1, n_rows * w.dims.topk, 1), mtl.Size.of(256, 1, 1));
            }

            e.setPipeline(if (f32_out) w.rmsnorm_comb_f32_pipe else w.rmsnorm_comb_pipe);
            e.setBuffer(eout.buf, eout.off, 0);
            e.setBuffer(enorm.buf, enorm.off, 1);
            e.setBuffer(slot_rstd.buf, slot_rstd.off, 2);
            e.setBuffer(ids.buf, ids.off, 3);
            e.setBuffer(wts.buf, wts.off, 4);
            e.setBuffer(y_dst.buf, y_dst.off, 5);
            if (gate) |ctrl| {
                e.setBuffer(ctrl, @offsetOf(PrearmCtrl, "fargs"), 6);
                e.dispatchIndirect(ctrl, @offsetOf(PrearmCtrl, "ind_comb"), mtl.Size.of(256, 1, 1));
            } else {
                e.setValue(fargs, 6);
                e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));
            }
        } else {
            e.setPipeline(if (f32_out) w.grp_comb_f32_pipe else w.grp_comb_pipe);
            e.setBuffer(eout.buf, eout.off, 0);
            e.setBuffer(ids.buf, ids.off, 1);
            e.setBuffer(wts.buf, wts.off, 2);
            e.setBuffer(y_dst.buf, y_dst.off, 3);
            e.setValue(fargs, 4);
            e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));
        }
    }

    fn commitDecodePtrs(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        const ptrs_buf = layer.ptrs orelse return error.MissingPtrs;
        const ar = &w.decode_arenas[mb & 1];
        const q_idx: usize = w.queueIdx(mb);
        const need_slots_combine = w.dims.expert_output_rms_norm or f32_out;
        const can_ds_dec = w.dims.expert_output_rms_norm and (w.ptrs_dec_ds_pipes != null) and !layer.is_mxfp8;
        const can_f32_dc = f32_out and !w.dims.expert_output_rms_norm and !layer.is_mxfp8 and (w.ptrs_dec_dc_f32_pipes != null);
        const use_grouped = (n_rows >= w.ptrs_grp_min_rows) or (need_slots_combine and !can_ds_dec and !can_f32_dc);
        const e_first = w.ep.first;
        const e_last = w.ep.last;
        const e_count = w.ep.count();
        var n_tiles: u32 = 0;

        if (use_grouped) {
            const base = ar.buf.contents();
            const npairs: usize = @as(usize, n_rows) * w.dims.topk;
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
            const counts = w.dec_counts[mb & 1][0..e_count];
            const offsets = w.dec_offsets[mb & 1][0..e_count];
            const cursor = w.dec_cursor[mb & 1][0..e_count];
            @memset(counts, 0);
            for (0..npairs) |s| {
                const eid = ids_ptr[s];
                if (eid >= e_first and eid < e_last) counts[eid - e_first] += 1;
            }
            var cur: u32 = 0;
            const tiles_ptr: [*]GroupedTile = @ptrCast(@alignCast(base + ar.grp_tiles.off));
            const slots_ptr: [*]u32 = @ptrCast(@alignCast(base + ar.grp_slots.off));
            for (0..e_count) |le| {
                offsets[le] = cur;
                const c = counts[le];
                var off_e: u32 = 0;
                while (off_e < c) : (off_e += GRP_TILE_BM) {
                    const take = @min(GRP_TILE_BM, c - off_e);
                    tiles_ptr[n_tiles] = .{ .expert = @intCast(le), .offset = cur + off_e, .count = take };
                    n_tiles += 1;
                }
                cur += c;
            }
            @memcpy(cursor, offsets);
            for (0..npairs) |s| {
                const eid = ids_ptr[s];
                if (eid >= e_first and eid < e_last) {
                    const le = eid - e_first;
                    const pos = cursor[le];
                    slots_ptr[pos] = @intCast(s);
                    cursor[le] = pos + 1;
                }
            }
        }

        const eff_scale_d: f32 = if (wts_prescaled) 1.0 else w.dims.routed_scale;
        const gargs: GroupedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = e_first,
            .e_count = e_count,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .n_tiles = n_tiles,
            .act_mode = w.dims.act_mode,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
            .act_limit = w.dims.act_limit,
            .act_alpha = w.dims.swiglu_alpha,
            .gate_softcap = w.dims.mlp_gate_softcap,
            .up_softcap = w.dims.mlp_up_softcap,
        };
        const fargs: FusedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = e_first,
            .e_count = e_count,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
        };
        const y_dst = if (f32_out) ar.y_f32 else ar.y;

        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[q_idx].lockUncancelable(w.io);
            defer w.submit_mu[q_idx].unlock(w.io);
            var prearm_hit = false;
            if (w.normalizedPrearm(1)) {
                if (w.normalizedPrearm(n_rows) and !use_grouped and can_ds_dec and !layer.is_mxfp8 and f32_out == (w.ep.world > 1)) {
                    w.normalized_order.submitted(.{ .lane = mb & 1, .layer = layer_id, .rows = n_rows });
                } else w.normalized_order = .{};
            }
            const predicted = &w.armed[q_idx];
            if (!use_grouped and can_ds_dec and predicted.active and predicted.path == .ptrs_normalized and
                predicted.mb == (mb & 1) and predicted.layer_id == layer_id and
                predicted.ergo.?.matches(n_rows, f32_out))
            {
                const ctrl = w.prearmCtrl(predicted.mb);
                // The next request owns both the scaling mode and contents.
                // Only the fixed grids and pipeline choices were predicted.
                ctrl.gargs = gargs;
                ctrl.fargs = fargs;
                predicted.ergo.?.issue(ctrl);
                predicted.active = false;
                w.setQueueArmed(q_idx, false);
                w.gate_ev[q_idx].set(predicted.gate_tick);
                _ = w.hop_stats.prearm_hits.fetchAdd(1, .monotonic);
                return predicted.cmd;
            }
            const can_prearm_this = !layer.is_mxfp8 and !f32_out and !need_slots_combine and !can_f32_dc;
            if (can_prearm_this and w.armed[q_idx].active and w.armed[q_idx].layer_id == layer_id and w.armed[q_idx].mb == (mb & 1)) {
                if (use_grouped and w.armed[q_idx].path == .ptrs_grouped) {
                    const ctrl = w.prearmCtrl(q_idx);
                    ctrl.gargs = gargs;
                    ctrl.fargs = fargs;
                    if (n_tiles > 0) {
                        const dn_cols_per_tg: u32 = if (w.fp4_mode == .fp8b128 or w.fp4_mode == .bf16) 4 else 8;
                        ctrl.ind_gu = .{ (w.dims.inter + 3) / 4, n_tiles, 1 };
                        ctrl.ind_dc = .{ (w.dims.hidden + dn_cols_per_tg - 1) / dn_cols_per_tg, n_tiles, 1 };
                    } else {
                        ctrl.ind_gu = .{ 0, 0, 0 };
                        ctrl.ind_dc = .{ 0, 0, 0 };
                    }
                    ctrl.ind_comb = .{ (w.dims.hidden + 255) / 256, n_rows, 1 };
                    const tick = w.armed[q_idx].gate_tick;
                    cmd = w.armed[q_idx].cmd;
                    w.armed[q_idx].active = false;
                    w.setQueueArmed(q_idx, false);
                    w.gate_ev[q_idx].set(tick);
                    _ = w.hop_stats.prearm_hits.fetchAdd(1, .monotonic);
                    prearm_hit = true;
                } else if (!use_grouped and w.armed[q_idx].path == .ptrs_direct) {
                    const npairs: u32 = n_rows * w.dims.topk;
                    const gu = w.ptrs_dec_gu_pipes.select(n_rows);
                    const dc = w.ptrs_dec_dc_pipes.select(n_rows);
                    const gu_l = pso_spec.gateUpDecodeLaunch(w.fp4_mode.codecSpec(), gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, w.dims.inter, npairs);
                    const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);
                    if (w.armed[q_idx].gu_pipe_id == @intFromPtr(gu.pipe.id) and
                        w.armed[q_idx].dc_pipe_id == @intFromPtr(dc.pipe.id) and
                        w.armed[q_idx].gu_tg_mem == gu_l.tg_mem_bytes and
                        w.armed[q_idx].dc_tg_mem == dc_l.tg_mem_bytes and
                        w.armed[q_idx].gu_tg_threads == gu_l.tg_threads and
                        w.armed[q_idx].dc_tg_threads == dc_l.tg_threads)
                    {
                        const ctrl = w.prearmCtrl(q_idx);
                        ctrl.gargs = gargs;
                        ctrl.ind_gu = .{ gu_l.grid_x, gu_l.grid_y, 1 };
                        ctrl.ind_dc = .{ dc_l.grid_x, dc_l.grid_y, 1 };
                        const tick = w.armed[q_idx].gate_tick;
                        cmd = w.armed[q_idx].cmd;
                        w.armed[q_idx].active = false;
                        w.setQueueArmed(q_idx, false);
                        w.gate_ev[q_idx].set(tick);
                        _ = w.hop_stats.prearm_hits.fetchAdd(1, .monotonic);
                        prearm_hit = true;
                    }
                }
            }
            if (!prearm_hit) {
                w.disarmQueueLocked(q_idx, true);
                cmd = w.queues[q_idx].commandBuffer();
                const e = cmd.compute(.serial);
                if (ar.timer) |t| t.stamp(e, 0);
                ex.use(e, layer.backing());

                if (use_grouped) {
                    if (n_tiles > 0) {
                        const grp_gu = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_grp_gu else w.ptrs_grp_gu_pipe;
                        const grp_dn = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_grp_dn else w.ptrs_grp_dn_pipe;
                        e.setPipeline(grp_gu);
                        e.setBuffer(ar.x.buf, ar.x.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
                        e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
                        e.setBuffer(ar.act.buf, ar.act.off, 4);
                        e.setValue(gargs, 5);
                        e.dispatchGroups(mtl.Size.of((w.dims.inter + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(grp_dn);
                        e.setBuffer(ar.act.buf, ar.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
                        e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
                        e.setBuffer(ar.eout.buf, ar.eout.off, 4);
                        e.setValue(gargs, 5);
                        const dn_cols_per_tg: u32 = if (layer.is_mxfp8 or w.fp4_mode == .fp8b128 or w.fp4_mode == .bf16) 4 else 8;
                        e.dispatchGroups(mtl.Size.of((w.dims.hidden + dn_cols_per_tg - 1) / dn_cols_per_tg, n_tiles, 1), mtl.Size.of(128, 1, 1));
                    }
                    w.encodeCombine(e, layer, ar.eout, ar.slot_rstd, ar.ids, ar.wts, y_dst, fargs, n_rows, f32_out, null);
                } else {
                    const npairs: u32 = n_rows * w.dims.topk;
                    const codec_spec: pso_spec.Codec = if (layer.is_mxfp8) .mxfp8 else w.fp4_mode.codecSpec();
                    const gu = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_dec_gu.select(n_rows) else w.ptrs_dec_gu_pipes.select(n_rows);
                    const gu_l = pso_spec.gateUpDecodeLaunch(codec_spec, gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, w.dims.inter, npairs);

                    e.setPipeline(gu.pipe);
                    e.setBuffer(ar.x.buf, ar.x.off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                    e.setBuffer(ar.act.buf, ar.act.off, 3);
                    e.setValue(gargs, 4);
                    if (gu_l.tg_mem_bytes > 0) e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
                    e.dispatchGroups(
                        mtl.Size.of(gu_l.grid_x, gu_l.grid_y, 1),
                        mtl.Size.of(gu_l.tg_threads, 1, 1),
                    );

                    if (need_slots_combine and can_ds_dec) {
                        const ds = w.ptrs_dec_ds_pipes.?.select(n_rows);
                        const ds_l = pso_spec.gateUpDecodeLaunch(codec_spec, ds.cfg.sg_per_tg, ds.cfg.rps, ds.cfg.stage_x, w.dims.hidden, npairs);
                        e.setPipeline(ds.pipe);
                        e.setBuffer(ar.act.buf, ar.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                        e.setBuffer(ar.eout.buf, ar.eout.off, 3);
                        e.setValue(gargs, 4);
                        if (ds_l.tg_mem_bytes > 0) e.setThreadgroupMemory(ds_l.tg_mem_bytes, 0);
                        e.dispatchGroups(
                            mtl.Size.of(ds_l.grid_x, ds_l.grid_y, 1),
                            mtl.Size.of(ds_l.tg_threads, 1, 1),
                        );
                        w.encodeCombine(e, layer, ar.eout, ar.slot_rstd, ar.ids, ar.wts, y_dst, fargs, n_rows, f32_out, null);
                    } else if (can_f32_dc) {
                        const dc = w.ptrs_dec_dc_f32_pipes.?.select(n_rows);
                        const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);
                        e.setPipeline(dc.pipe);
                        e.setBuffer(ar.act.buf, ar.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                        e.setBuffer(ar.wts.buf, ar.wts.off, 3);
                        e.setBuffer(ar.y_f32.buf, ar.y_f32.off, 4);
                        e.setValue(gargs, 5);
                        if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
                        e.dispatchGroups(
                            mtl.Size.of(dc_l.grid_x, dc_l.grid_y, 1),
                            mtl.Size.of(dc_l.tg_threads, 1, 1),
                        );
                    } else {
                        const dc = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_dec_dc.select(n_rows) else w.ptrs_dec_dc_pipes.select(n_rows);
                        const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);
                        e.setPipeline(dc.pipe);
                        e.setBuffer(ar.act.buf, ar.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                        e.setBuffer(ar.wts.buf, ar.wts.off, 3);
                        e.setBuffer(ar.y.buf, ar.y.off, 4);
                        e.setValue(gargs, 5);
                        if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
                        e.dispatchGroups(
                            mtl.Size.of(dc_l.grid_x, dc_l.grid_y, 1),
                            mtl.Size.of(dc_l.tg_threads, 1, 1),
                        );
                    }
                }

                if (ar.timer) |t| t.stamp(e, 1);
                e.end();
                cmd.commit();
            }
        }
        return cmd;
    }

    fn execDecodePtrs(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const start_ns = nowNs();
        const cmd = try w.commitDecodePtrs(layer_id, mb, n_rows, wts_prescaled, f32_out);
        const wait_ns = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
        const elapsed_us: u32 = @intCast(wait_ns / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: ptrs decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return w.finishDecodeTiming(cmd, mb, n_rows, start_ns, wait_ns, elapsed_us);
    }

    fn dispatch(w: *const Worker, layer_id: u32, allow_contig: bool) !pso_spec.LocalDispatch {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        return pso_spec.localDispatch(w.fp4_mode.codecSpec(), layer.ptrs != null, layer.contig != null, allow_contig);
    }

    pub fn execDecodeLocal(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool, f32_out: bool) !u32 {
        const xmma = w.xmma_decode and n_rows >= w.nax_min_rows;
        switch (try w.dispatch(layer_id, !f32_out and w.tuned_decode and !xmma)) {
            .pointers => return w.execDecodePtrs(layer_id, mb, n_rows, wts_prescaled, f32_out),
            .contiguous => return w.execDecodeTuned(layer_id, mb, n_rows),
            .upstream => {},
        }
        // TensorFold direct MXFP4 decode supports at most 16 rows.
        if (xmma or n_rows > 16) return w.execDecodeXmma(layer_id, mb, n_rows, f32_out);
        return w.execDecodeDirect(layer_id, mb, n_rows, f32_out);
    }

    fn commitDecodeLocalAsync(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool, f32_out: bool) !mtl.CommandBuffer {
        if (try w.dispatch(layer_id, false) == .pointers)
            return w.commitDecodePtrs(layer_id, mb, n_rows, wts_prescaled, f32_out);
        if ((w.xmma_decode and n_rows >= w.nax_min_rows) or n_rows > 16)
            return w.commitDecodeXmma(layer_id, mb, n_rows, f32_out);
        return w.commitDecodeDirect(layer_id, mb, n_rows, f32_out);
    }

    /// Overlapped EP=2 decode on Rank 0:
    ///   1. Post non-blocking striped TB5 RDMA dispatch to Rank 1
    ///   2. Immediately commit local Metal 4 GPU (`E=[0, ep.last)` -> FP32 `y_f32`)
    ///   3. Finish RDMA TX, wait local Metal GPU (measuring true local GPU execution
    ///      while Rank 1 computes concurrently into pre-posted RDMA RX buffers)
    ///   4. Receive Rank 1 FP32 partial (measuring exposed tail + total wall) and SIMD
    ///      `bf16_rne(y0_f32 + y1_f32)` (0-ULP bit-exact!)
    fn execDecodeEp2(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool) !u32 {
        const fab = w.ep_fab orelse return error.RdmaNotConnected;
        const lane: u32 = mb & 1;
        const ar = &w.decode_arenas[lane];
        const base = ar.buf.contents();
        const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
        const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
        const has_remote = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.last, w.dims.experts);
        if (!has_local) w.skipNormalizedLane(lane);

        const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
        const y_bf16_ptr: [*]u16 = @ptrCast(@alignCast(base + ar.y.off));

        if (!has_remote) {
            if (!has_local) {
                @memset(base[ar.y.off .. ar.y.off + total_elems * 2], 0);
                return 0;
            }
            // All active experts belong to Rank 0: run locally straight into BF16 with 0 RDMA bytes!
            return w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, false);
        }

        const seq = w.ep_seq.fetchAdd(1, .acq_rel);
        var req_hdr: ep_rdma.EpReqHdr = .{
            .seq_id = seq,
            .op = ep_rdma.EP_OP_MOE_DECODE,
            .flags = if (wts_prescaled) ep_rdma.EP_REQ_FLAG_WTS_PRESCALED else ep_rdma.EP_REQ_FLAG_NONE,
            .layer_id = @intCast(layer_id),
            .mb_id = @intCast(lane),
            .n_rows = n_rows,
        };
        const ids_b = n_pairs * 4;
        const wts_b = ids_b;
        const x_b = total_elems * 2;
        const tx_iovs = [4]ep_rdma.Tb5Iov{
            .{ .base = &req_hdr, .len = @sizeOf(ep_rdma.EpReqHdr) },
            .{ .base = base + ar.ids.off, .len = ids_b },
            .{ .base = base + ar.wts.off, .len = wts_b },
            .{ .base = base + ar.x.off, .len = x_b },
        };

        const t_rdma0 = nowNs();
        var send_st: ep_rdma.EpSendState = .{};
        if (fab.sendStart(lane, &tx_iovs, &send_st) != 0) {
            std.log.err("afd_moe_worker: EP=2 sendStart ({s}) decode L{d} lane={d} failed", .{ fab.transportName(), layer_id, lane });
            return error.RdmaSendFailed;
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var local_cmd: ?mtl.CommandBuffer = null;
        var t_gpu0: u64 = 0;
        const submit_ns = nowNs();
        if (has_local) {
            local_cmd = w.commitDecodeLocalAsync(layer_id, mb, n_rows, wts_prescaled, true) catch |err| {
                // Request chunks are already in flight on `lane`; fail fabric fast so the lane cannot desync.
                fab.markDead();
                return err;
            };
            t_gpu0 = nowNs();
        }

        if (fab.sendFinish(&send_st) != 0) {
            if (local_cmd) |c| c.wait();
            std.log.err("afd_moe_worker: EP=2 sendFinish ({s}) decode L{d} lane={d} failed", .{ fab.transportName(), layer_id, lane });
            return error.RdmaSendFailed;
        }

        // Resolve local stamps before the peer receive. The legacy fallback
        // includes host time from commit through completion.
        var local_gpu_us: u32 = 0;
        if (local_cmd) |cmd| {
            const local_wait_ns = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
            const wait_us: u32 = elapsedUsU32(t_gpu0);
            if (cmd.status() == .@"error") {
                if (cmd.failure()) |msg| {
                    std.log.err("afd_moe_worker: EP=2 local decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
                }
                fab.markDead();
                return error.MetalCommandFailed;
            }
            local_gpu_us = w.finishDecodeTiming(cmd, mb, n_rows, submit_ns, local_wait_ns, wait_us) catch |err| {
                // The request is on the wire. Never accept a reply for it on a later hop.
                fab.markDead();
                return err;
            };
        } else {
            w.mb_lock_wait_ns[mb & 1] = 0;
        }

        var resp_hdr: ep_rdma.EpRespHdr = undefined;
        const peer_f32 = w.dec_peer_y_f32[lane];
        const rx_iovs = [2]ep_rdma.Tb5Iov{
            .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
            .{ .base = peer_f32.ptr, .len = total_elems * 4 },
        };
        var got_bytes: u32 = 0;
        if (fab.recvIov(lane, &rx_iovs, &got_bytes, false) != 0) {
            std.log.err("afd_moe_worker: EP=2 recvIov ({s}) decode L{d} lane={d} failed", .{ fab.transportName(), layer_id, lane });
            return error.RdmaRecvFailed;
        }
        const rdma_roundtrip_us: u32 = elapsedUsU32(t_rdma0);

        if (got_bytes < @sizeOf(ep_rdma.EpRespHdr)) {
            std.log.err("afd_moe_worker: EP=2 truncated peer decode resp ({d}B < {d}B)", .{ got_bytes, @sizeOf(ep_rdma.EpRespHdr) });
            fab.markDead();
            return error.RdmaPeerError;
        }
        if (resp_hdr.magic != ep_rdma.EP_WIRE_MAGIC or resp_hdr.seq_id != seq or resp_hdr.status != 0) {
            std.log.err("afd_moe_worker: EP=2 bad peer decode resp magic=0x{x} seq={d}!={d} status={d}", .{
                resp_hdr.magic,
                resp_hdr.seq_id,
                seq,
                resp_hdr.status,
            });
            fab.markDead();
            return error.RdmaPeerError;
        }

        const peer_zero = (resp_hdr.flags & ep_rdma.EP_RESP_FLAG_ALL_ZERO) != 0;
        if (!peer_zero and got_bytes != @sizeOf(ep_rdma.EpRespHdr) + total_elems * 4) {
            std.log.err("afd_moe_worker: EP=2 decode peer byte len mismatch {d} != {d}", .{
                got_bytes,
                @sizeOf(ep_rdma.EpRespHdr) + total_elems * 4,
            });
            return error.RdmaPeerError;
        }

        const local_f32: [*]const f32 = @ptrCast(@alignCast(base + ar.y_f32.off));
        if (has_local and !peer_zero) {
            ep_rdma.reduceF32PairToBf16(local_f32, peer_f32.ptr, y_bf16_ptr, total_elems);
        } else if (has_local) {
            ep_rdma.convertF32ToBf16(local_f32, y_bf16_ptr, total_elems);
        } else if (!peer_zero) {
            ep_rdma.convertF32ToBf16(peer_f32.ptr, y_bf16_ptr, total_elems);
        } else {
            @memset(base[ar.y.off .. ar.y.off + total_elems * 2], 0);
        }

        const rdma_overhead_us: u32 = if (rdma_roundtrip_us > resp_hdr.peer_gpu_us)
            rdma_roundtrip_us - resp_hdr.peer_gpu_us
        else
            0;
        w.hop_stats.recordRdmaRtt(rdma_overhead_us);
        w.stats_mu.lockUncancelable(w.io);
        w.total_rdma_us += rdma_overhead_us;
        w.total_peer_gpu_us += resp_hdr.peer_gpu_us;
        w.ep_rpc_calls += 1;
        w.stats_mu.unlock(w.io);

        return @max(local_gpu_us, resp_hdr.peer_gpu_us);
    }

    pub fn execDecode(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool) !u32 {
        if (w.ep.world == 2 and w.ep.rank == 0) {
            return w.execDecodeEp2(layer_id, mb, n_rows, wts_prescaled);
        }
        return w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, false);
    }

    /// Commit grouped/NAX prefill Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitPrefillGrouped(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        if (layer.ptrs == null and layer.contig == null) return error.ContiguousRequired;
        const pa = &w.prefill_arena;
        const base = pa.buf.contents();
        const e_first = w.ep.first;
        const e_last = w.ep.last;
        const e_count = w.ep.count();
        const npairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));

        // O(npairs + E) host grouping by expert -> count active local experts first so NAX/MMA prefill
        // is ONLY selected when average occupancy per active expert justifies tile unpack.
        const counts = w.pf_counts[0..e_count];
        const offsets = w.pf_offsets[0..e_count];
        const cursor = w.pf_cursor[0..e_count];
        @memset(counts, 0);
        var active_experts: usize = 0;
        var owned_pairs: usize = 0;
        for (0..npairs) |s| {
            const eid = ids_ptr[s];
            if (eid >= e_first and eid < e_last) {
                const le = eid - e_first;
                if (counts[le] == 0) active_experts += 1;
                counts[le] += 1;
                owned_pairs += 1;
            }
        }
        const use_q4_mma_pf = (layer.contig != null) and
            (w.fp4_mode == .bf16 or w.fp4_mode == .fp8b128) and
            (w.mma_pf_gu_pipe != null and w.mma_pf_dn_pipe != null);
        const use_contig_nax_pf = (layer.contig != null) and
            (w.fp4_mode == .mxfp4) and w.fp4_nax_pf and
            (w.contig_nax_gu_pipe != null and w.contig_nax_dn_pipe != null) and
            (n_rows >= AFD_FP8_WIRE_MIN_ROWS) and
            (active_experts > 0) and
            (owned_pairs >= active_experts * @as(usize, w.mma_min_occ));
        const has_ptrs_pf_pipes = if (layer.is_mxfp8)
            (w.mxfp8_pipes != null)
        else
            (w.mma_pf_gu_pipe != null and w.mma_pf_dn_pipe != null);
        const use_mma_pf = (layer.ptrs != null) and
            (w.fp4_mode != .bf16 and w.fp4_mode != .fp8b128) and
            has_ptrs_pf_pipes and
            (n_rows >= AFD_FP8_WIRE_MIN_ROWS) and
            (active_experts > 0) and
            (owned_pairs >= active_experts * @as(usize, w.mma_min_occ));
        const use_nax_tile = use_contig_nax_pf or (use_mma_pf and (if (layer.is_mxfp8) w.mxfp8_pipes.?.nax else w.fp4_nax_pf));
        const tile_bm: u32 = if (use_q4_mma_pf)
            (if (w.q4_nax_pf) 64 else 16)
        else if (use_nax_tile)
            64
        else if (use_mma_pf)
            MMA_TILE_BM
        else
            GRP_TILE_BM;

        const tiles_ptr: [*]GroupedTile = @ptrCast(@alignCast(base + pa.grp_tiles.off));
        const slots_ptr: [*]u32 = @ptrCast(@alignCast(base + pa.grp_slots.off));
        var cur: u32 = 0;
        var n_tiles: u32 = 0;
        for (0..e_count) |le| {
            offsets[le] = cur;
            const c = counts[le];
            var off_e: u32 = 0;
            while (off_e < c) : (off_e += tile_bm) {
                const take = @min(tile_bm, c - off_e);
                tiles_ptr[n_tiles] = .{ .expert = @intCast(le), .offset = cur + off_e, .count = take };
                n_tiles += 1;
            }
            cur += c;
        }
        @memcpy(cursor, offsets);
        for (0..npairs) |s| {
            const eid = ids_ptr[s];
            if (eid >= e_first and eid < e_last) {
                const le = eid - e_first;
                const pos = cursor[le];
                slots_ptr[pos] = @intCast(s);
                cursor[le] = pos + 1;
            }
        }

        const eff_scale_d: f32 = if (wts_prescaled) 1.0 else w.dims.routed_scale;
        const gargs: GroupedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = e_first,
            .e_count = e_count,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .n_tiles = n_tiles,
            .act_mode = w.dims.act_mode,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
            .act_limit = w.dims.act_limit,
            .act_alpha = w.dims.swiglu_alpha,
            .gate_softcap = w.dims.mlp_gate_softcap,
            .up_softcap = w.dims.mlp_up_softcap,
        };
        const fargs: FusedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = e_first,
            .e_count = e_count,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
        };
        const fp8_dims: [2]u32 = .{ n_rows, w.dims.hidden };
        const y_dst = if (f32_out) pa.y_f32[bk] else pa.y[bk];

        w.submit_mu[0].lockUncancelable(w.io);
        defer w.submit_mu[0].unlock(w.io);
        w.disarmQueueLocked(0, false);
        const cmd = w.queues[0].commandBuffer();
        const e = cmd.compute(.serial);
        ex.use(e, layer.backing());

        if (fp8_wire) {
            e.setPipeline(w.fp8_deq_pipe);
            e.setBuffer(pa.fp8_in_scales[bk].buf, pa.fp8_in_scales[bk].off, 0);
            e.setBuffer(pa.fp8_in_data[bk].buf, pa.fp8_in_data[bk].off, 1);
            e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 2);
            e.setValue(fp8_dims, 3);
            e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));
        }

        if (n_tiles > 0) {
            if (use_q4_mma_pf or use_contig_nax_pf) {
                const contig = layer.contig.?;
                const bn_gu: u32 = if (use_contig_nax_pf or w.q4_nax_pf) 64 else 32;
                const bn_dn: u32 = if (use_contig_nax_pf or w.q4_nax_pf) 128 else 32;
                const tg_sz: u32 = if (use_contig_nax_pf or w.q4_nax_pf) 256 else 128;
                e.setPipeline(if (use_contig_nax_pf) w.contig_nax_gu_pipe.? else w.mma_pf_gu_pipe.?);
                e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                e.setBuffer(contig.wg_buf, contig.wg_off, 1);
                e.setBuffer(contig.sg_buf, contig.sg_off, 2);
                e.setBuffer(contig.wu_buf, contig.wu_off, 3);
                e.setBuffer(contig.su_buf, contig.su_off, 4);
                e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 5);
                e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 6);
                e.setBuffer(pa.act.buf, pa.act.off, 7);
                e.setValue(gargs, 8);
                e.dispatchGroups(mtl.Size.of((w.dims.inter + bn_gu - 1) / bn_gu, n_tiles, 1), mtl.Size.of(tg_sz, 1, 1));

                e.setPipeline(if (use_contig_nax_pf) w.contig_nax_dn_pipe.? else w.mma_pf_dn_pipe.?);
                e.setBuffer(pa.act.buf, pa.act.off, 0);
                e.setBuffer(contig.wd_buf, contig.wd_off, 1);
                e.setBuffer(contig.sd_buf, contig.sd_off, 2);
                e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 3);
                e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 4);
                e.setBuffer(pa.eout.buf, pa.eout.off, 5);
                e.setValue(gargs, 6);
                e.dispatchGroups(mtl.Size.of((w.dims.hidden + bn_dn - 1) / bn_dn, n_tiles, 1), mtl.Size.of(tg_sz, 1, 1));
            } else if (layer.ptrs) |ptrs_buf| {
                if (use_mma_pf) {
                    const pf_gu = if (layer.is_mxfp8) w.mxfp8_pipes.?.mma_pf_gu else w.mma_pf_gu_pipe.?;
                    const pf_dn = if (layer.is_mxfp8) w.mxfp8_pipes.?.mma_pf_dn else w.mma_pf_dn_pipe.?;
                    const bn_gu: u32 = if (use_nax_tile) 64 else 32;
                    const bn_dn: u32 = if (use_nax_tile) 128 else 32;
                    const tg_sz: u32 = if (use_nax_tile) 256 else 128;

                    e.setPipeline(pf_gu);
                    e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                    e.setBuffer(pa.act.buf, pa.act.off, 4);
                    e.setValue(gargs, 5);
                    e.dispatchGroups(mtl.Size.of((w.dims.inter + bn_gu - 1) / bn_gu, n_tiles, 1), mtl.Size.of(tg_sz, 1, 1));

                    e.setPipeline(pf_dn);
                    e.setBuffer(pa.act.buf, pa.act.off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                    e.setBuffer(pa.eout.buf, pa.eout.off, 4);
                    e.setValue(gargs, 5);
                    e.dispatchGroups(mtl.Size.of((w.dims.hidden + bn_dn - 1) / bn_dn, n_tiles, 1), mtl.Size.of(tg_sz, 1, 1));
                } else {
                    const grp_gu = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_grp_gu else w.ptrs_grp_gu_pipe;
                    const grp_dn = if (layer.is_mxfp8) w.mxfp8_pipes.?.ptrs_grp_dn else w.ptrs_grp_dn_pipe;
                    e.setPipeline(grp_gu);
                    e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                    e.setBuffer(pa.act.buf, pa.act.off, 4);
                    e.setValue(gargs, 5);
                    e.dispatchGroups(mtl.Size.of((w.dims.inter + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));

                    e.setPipeline(grp_dn);
                    e.setBuffer(pa.act.buf, pa.act.off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                    e.setBuffer(pa.eout.buf, pa.eout.off, 4);
                    e.setValue(gargs, 5);
                    const pf_dn_cols: u32 = if (layer.is_mxfp8 or w.fp4_mode == .fp8b128 or w.fp4_mode == .bf16) 4 else 8;
                    e.dispatchGroups(mtl.Size.of((w.dims.hidden + pf_dn_cols - 1) / pf_dn_cols, n_tiles, 1), mtl.Size.of(128, 1, 1));
                }
            } else {
                const contig = layer.contig.?;
                // 1. Grouped gate + up + activation
                e.setPipeline(w.grp_gu_pipe);
                e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                e.setBuffer(contig.wg_buf, contig.wg_off, 1);
                e.setBuffer(contig.sg_buf, contig.sg_off, 2);
                e.setBuffer(contig.wu_buf, contig.wu_off, 3);
                e.setBuffer(contig.su_buf, contig.su_off, 4);
                if (w.fp4_mode == .nvfp4) {
                    e.setBuffer(pa.ts_ones.buf, pa.ts_ones.off, 5);
                    e.setBuffer(pa.ts_ones.buf, pa.ts_ones.off, 6);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 7);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 8);
                    e.setBuffer(pa.act.buf, pa.act.off, 9);
                    e.setValue(gargs, 10);
                } else {
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 5);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 6);
                    e.setBuffer(pa.act.buf, pa.act.off, 7);
                    e.setValue(gargs, 8);
                }
                e.dispatchGroups(mtl.Size.of((w.dims.inter + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));

                // 2. Grouped down_proj
                e.setPipeline(w.grp_dn_pipe);
                e.setBuffer(pa.act.buf, pa.act.off, 0);
                e.setBuffer(contig.wd_buf, contig.wd_off, 1);
                e.setBuffer(contig.sd_buf, contig.sd_off, 2);
                if (w.fp4_mode == .nvfp4) {
                    e.setBuffer(pa.ts_ones.buf, pa.ts_ones.off, 3);
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 4);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 5);
                    e.setBuffer(pa.eout.buf, pa.eout.off, 6);
                    e.setValue(gargs, 7);
                } else {
                    e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 3);
                    e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 4);
                    e.setBuffer(pa.eout.buf, pa.eout.off, 5);
                    e.setValue(gargs, 6);
                }
                e.dispatchGroups(mtl.Size.of((w.dims.hidden + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));
            }
        }

        // 3. Deterministic weighted topk combine (with optional per-expert RMSNorm) -> y_dst
        w.encodeCombine(e, layer, pa.eout, pa.slot_rstd, pa.ids[bk], pa.wts[bk], y_dst, fargs, n_rows, f32_out, null);

        if (fp8_wire and !f32_out) {
            e.setPipeline(w.fp8_q_pipe);
            e.setBuffer(pa.y[bk].buf, pa.y[bk].off, 0);
            e.setBuffer(pa.fp8_out_scales[bk].buf, pa.fp8_out_scales[bk].off, 1);
            e.setBuffer(pa.fp8_out_data[bk].buf, pa.fp8_out_data[bk].off, 2);
            e.setValue(fp8_dims, 3);
            e.dispatchGroups(mtl.Size.of(1, n_rows, 1), mtl.Size.of(256, 1, 1));
        }

        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute prefill routed MoE (`n_rows > 32`) via grouped-by-expert Metal 4 NAX/MMA/FP4 kernels
    /// with optional fused FP8 E4M3FN wire dequant/quant and per-expert RMSNorm combine.
    fn execPrefillGrouped(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = try w.commitPrefillGrouped(layer_id, bk, n_rows, fp8_wire, wts_prescaled, f32_out);
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: grouped prefill GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return measureGpuUs(cmd, elapsed_us);
    }

    /// Commit NAX XMMA prefill Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitPrefillXmma(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        try pso_spec.requireUpstreamTable(w.fp4_mode.codecSpec(), layer.table.length(), w.dims.experts, @sizeOf(ex.ExpertPtrs));
        const pa = &w.prefill_arena;
        const dcall: ex.Call = .{ .rows = n_rows, .k = w.dims.hidden, .n = w.dims.inter, .experts = w.dims.experts, .topk = w.dims.topk };
        const xcall: xm.Call = .{ .rows = n_rows, .k = w.dims.hidden, .n = w.dims.inter, .experts = w.dims.experts };
        try xm.check(xcall);

        const route: ex.Route = .{
            .ids = pa.ids[bk],
            .weights = pa.wts[bk],
            .slots = pa.slots,
            .nslots = pa.nslots,
            .pairs = pa.pairs,
            .where = pa.where,
        };
        const table: ex.Ref = .{ .buf = layer.table };
        const y_ref = if (f32_out) pa.y_f32[bk] else pa.y[bk];

        w.submit_mu[0].lockUncancelable(w.io);
        defer w.submit_mu[0].unlock(w.io);
        w.disarmQueueLocked(0, false);
        const cmd = w.queues[0].commandBuffer();
        const e = cmd.compute(.serial);
        ex.use(e, layer.backing());
        exPlanRange(&w.ex_pipes, e, route, dcall, w.ep.first, w.ep.last);
        xm.tiles(&w.xm_pipes, e, route, pa.xtiles);
        xm.quant(&w.xm_pipes, e, pa.x[bk], pa.xcodes, pa.xscales, xcall);
        xm.up(&w.xm_pipes, e, pa.xcodes, pa.xscales, table, route, pa.xtiles, pa.act, xcall);
        xm.down(&w.xm_pipes, e, pa.act, pa.xdq, table, pa.xtiles, pa.eout, xcall);
        exCombineRange(&w.ex_pipes, e, pa.eout, route, pa.ones, y_ref, f32_out, dcall, w.ep.grp_start, w.ep.grp_count);
        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute prefill routed MoE (`1..2688` rows) via single-pass bit-equal NAX (`xmma`) using I/O bank `bk`.
    fn execPrefillXmma(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = try w.commitPrefillXmma(layer_id, bk, n_rows, f32_out);
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: prefill xmma GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return measureGpuUs(cmd, elapsed_us);
    }

    const ReduceSliceTask = struct {
        a: [*]const f32,
        b: [*]const f32,
        dst: [*]u16,
        n: usize,

        fn run(self: *ReduceSliceTask) void {
            ep_rdma.reduceF32PairToBf16(self.a, self.b, self.dst, self.n);
        }
    };

    fn reduceF32PairFast(a_ptr: [*]const f32, b_ptr: [*]const f32, dst: [*]u16, n: usize) void {
        if (n < 256 * 5120) {
            ep_rdma.reduceF32PairToBf16(a_ptr, b_ptr, dst, n);
            return;
        }
        const n_threads: usize = 4;
        var tasks: [n_threads]ReduceSliceTask = undefined;
        var threads: [n_threads - 1]std.Thread = undefined;
        const chunk = (n / n_threads) & ~@as(usize, 7);
        var off: usize = 0;
        for (0..n_threads) |ti| {
            const len = if (ti + 1 == n_threads) (n - off) else chunk;
            tasks[ti] = .{ .a = a_ptr + off, .b = b_ptr + off, .dst = dst + off, .n = len };
            off += len;
        }
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |t| t.join();
        for (0..n_threads - 1) |ti| {
            const t = std.Thread.spawn(.{}, ReduceSliceTask.run, .{&tasks[ti]}) catch {
                tasks[ti].run();
                continue;
            };
            threads[spawned] = t;
            spawned += 1;
        }
        tasks[n_threads - 1].run();
    }

    fn execPrefillEp2(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, wts_prescaled: bool) !u32 {
        const fab = w.ep_fab orelse return error.RdmaNotConnected;
        const pa = &w.prefill_arena;
        const base = pa.buf.contents();
        const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
        const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
        const has_remote = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.last, w.dims.experts);
        const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
        const y_bf16_ptr: [*]u16 = @ptrCast(@alignCast(base + pa.y[bk].off));

        if (!has_remote) {
            if (!has_local) {
                @memset(base[pa.y[bk].off .. pa.y[bk].off + total_elems * 2], 0);
                return 0;
            }
            return w.execPrefillLocal(layer_id, bk, n_rows, false, wts_prescaled, false);
        }

        // Use dedicated prefill lane (lane 2, 60 KiB slots) if negotiated, else lock lane 0
        const use_lane2 = (w.rdma_lanes >= 3);
        const lane: u32 = if (use_lane2) ep_rdma.LANE_PREFILL else ep_rdma.LANE_DEC0;
        if (!use_lane2) w.mb_mu[0].lockUncancelable(w.io);
        defer if (!use_lane2) w.mb_mu[0].unlock(w.io);

        const seq = w.ep_seq.fetchAdd(1, .acq_rel);
        var req_hdr: ep_rdma.EpReqHdr = .{
            .seq_id = seq,
            .op = ep_rdma.EP_OP_MOE_PREFILL,
            .flags = if (wts_prescaled) ep_rdma.EP_REQ_FLAG_WTS_PRESCALED else ep_rdma.EP_REQ_FLAG_NONE,
            .layer_id = @intCast(layer_id),
            .mb_id = @intCast(bk),
            .n_rows = n_rows,
        };
        const ids_b = n_pairs * 4;
        const wts_b = ids_b;
        const x_b = total_elems * 2;
        const tx_iovs = [4]ep_rdma.Tb5Iov{
            .{ .base = &req_hdr, .len = @sizeOf(ep_rdma.EpReqHdr) },
            .{ .base = base + pa.ids[bk].off, .len = ids_b },
            .{ .base = base + pa.wts[bk].off, .len = wts_b },
            .{ .base = base + pa.x[bk].off, .len = x_b },
        };

        const t_rdma0 = nowNs();
        var send_st: ep_rdma.EpSendState = .{};
        if (fab.sendStart(lane, &tx_iovs, &send_st) != 0) {
            std.log.err("afd_moe_worker: EP=2 sendStart ({s}) prefill L{d} rows={d} failed", .{ fab.transportName(), layer_id, n_rows });
            return error.RdmaSendFailed;
        }

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var local_cmd: ?mtl.CommandBuffer = null;
        var t_gpu0: u64 = 0;
        if (has_local) {
            local_cmd = w.commitPrefillLocalAsync(layer_id, bk, n_rows, wts_prescaled, true) catch |err| {
                // Request chunks are already in flight on `lane`; fail fabric fast so the lane cannot desync.
                fab.markDead();
                return err;
            };
            t_gpu0 = nowNs();
        }

        if (fab.sendFinish(&send_st) != 0) {
            if (local_cmd) |c| c.wait();
            std.log.err("afd_moe_worker: EP=2 sendFinish ({s}) prefill L{d} rows={d} failed", .{ fab.transportName(), layer_id, n_rows });
            return error.RdmaSendFailed;
        }

        var resp_hdr: ep_rdma.EpRespHdr = undefined;
        const peer_f32 = w.pf_peer_y_f32;
        const rx_iovs = [2]ep_rdma.Tb5Iov{
            .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
            .{ .base = peer_f32.ptr, .len = total_elems * 4 },
        };
        var got_bytes: u32 = 0;
        if (fab.recvIov(lane, &rx_iovs, &got_bytes, false) != 0) {
            if (local_cmd) |c| c.wait();
            std.log.err("afd_moe_worker: EP=2 recvIov ({s}) prefill L{d} rows={d} failed", .{ fab.transportName(), layer_id, n_rows });
            return error.RdmaRecvFailed;
        }
        const rdma_roundtrip_us: u32 = elapsedUsU32(t_rdma0);

        var local_gpu_us: u32 = 0;
        if (local_cmd) |cmd| {
            _ = common_hop.waitCmdSpinThenBlock(cmd, w.effectiveSpinWaitUs(n_rows), &w.hop_stats);
            const wait_us: u32 = elapsedUsU32(t_gpu0);
            if (cmd.status() == .@"error") {
                if (cmd.failure()) |msg| {
                    std.log.err("afd_moe_worker: EP=2 local prefill GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
                }
                return error.MetalCommandFailed;
            }
            local_gpu_us = measureGpuUs(cmd, wait_us);
        }

        if (got_bytes < @sizeOf(ep_rdma.EpRespHdr)) {
            std.log.err("afd_moe_worker: EP=2 truncated peer prefill resp ({d}B < {d}B)", .{ got_bytes, @sizeOf(ep_rdma.EpRespHdr) });
            fab.markDead();
            return error.RdmaPeerError;
        }
        if (resp_hdr.magic != ep_rdma.EP_WIRE_MAGIC or resp_hdr.seq_id != seq or resp_hdr.status != 0) {
            std.log.err("afd_moe_worker: EP=2 bad peer prefill resp magic=0x{x} seq={d}!={d} status={d}", .{
                resp_hdr.magic,
                resp_hdr.seq_id,
                seq,
                resp_hdr.status,
            });
            fab.markDead();
            return error.RdmaPeerError;
        }

        const peer_zero = (resp_hdr.flags & ep_rdma.EP_RESP_FLAG_ALL_ZERO) != 0;
        if (!peer_zero and got_bytes != @sizeOf(ep_rdma.EpRespHdr) + total_elems * 4) {
            return error.RdmaPeerError;
        }

        const local_f32: [*]const f32 = @ptrCast(@alignCast(base + pa.y_f32[bk].off));
        if (has_local and !peer_zero) {
            reduceF32PairFast(local_f32, peer_f32.ptr, y_bf16_ptr, total_elems);
        } else if (has_local) {
            ep_rdma.convertF32ToBf16(local_f32, y_bf16_ptr, total_elems);
        } else if (!peer_zero) {
            ep_rdma.convertF32ToBf16(peer_f32.ptr, y_bf16_ptr, total_elems);
        } else {
            @memset(base[pa.y[bk].off .. pa.y[bk].off + total_elems * 2], 0);
        }

        const rdma_overhead_us: u32 = if (rdma_roundtrip_us > resp_hdr.peer_gpu_us)
            rdma_roundtrip_us - resp_hdr.peer_gpu_us
        else
            0;
        w.stats_mu.lockUncancelable(w.io);
        w.total_rdma_us += rdma_overhead_us;
        w.total_peer_gpu_us += resp_hdr.peer_gpu_us;
        w.ep_rpc_calls += 1;
        w.stats_mu.unlock(w.io);

        return @max(local_gpu_us, resp_hdr.peer_gpu_us);
    }

    fn runFp8WireDeq(w: *Worker, bk: usize, n_rows: u32) !void {
        const pa = &w.prefill_arena;
        const fp8_dims: [2]u32 = .{ n_rows, w.dims.hidden };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[0].lockUncancelable(w.io);
            defer w.submit_mu[0].unlock(w.io);
            w.disarmQueueLocked(0, false);
            cmd = w.queues[0].commandBuffer();
            const e = cmd.compute(.serial);
            e.setPipeline(w.fp8_deq_pipe);
            e.setBuffer(pa.fp8_in_scales[bk].buf, pa.fp8_in_scales[bk].off, 0);
            e.setBuffer(pa.fp8_in_data[bk].buf, pa.fp8_in_data[bk].off, 1);
            e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 2);
            e.setValue(fp8_dims, 3);
            e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cmd.commit();
        }
        cmd.wait();
    }

    fn runFp8WireQuant(w: *Worker, bk: usize, n_rows: u32) !void {
        const pa = &w.prefill_arena;
        const fp8_dims: [2]u32 = .{ n_rows, w.dims.hidden };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[0].lockUncancelable(w.io);
            defer w.submit_mu[0].unlock(w.io);
            w.disarmQueueLocked(0, false);
            cmd = w.queues[0].commandBuffer();
            const e = cmd.compute(.serial);
            e.setPipeline(w.fp8_q_pipe);
            e.setBuffer(pa.y[bk].buf, pa.y[bk].off, 0);
            e.setBuffer(pa.fp8_out_scales[bk].buf, pa.fp8_out_scales[bk].off, 1);
            e.setBuffer(pa.fp8_out_data[bk].buf, pa.fp8_out_data[bk].off, 2);
            e.setValue(fp8_dims, 3);
            e.dispatchGroups(mtl.Size.of(1, n_rows, 1), mtl.Size.of(256, 1, 1));
            e.end();
            cmd.commit();
        }
        cmd.wait();
    }

    fn commitPrefillLocalAsync(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, wts_prescaled: bool, f32_out: bool) !mtl.CommandBuffer {
        if (try w.dispatch(layer_id, w.grouped_prefill) != .upstream)
            return w.commitPrefillGrouped(layer_id, bk, n_rows, false, wts_prescaled, f32_out);
        return w.commitPrefillXmma(layer_id, bk, n_rows, f32_out);
    }

    pub fn execPrefillLocal(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool, f32_out: bool) !u32 {
        if (try w.dispatch(layer_id, w.grouped_prefill) != .upstream)
            return w.execPrefillGrouped(layer_id, bk, n_rows, fp8_wire, wts_prescaled, f32_out);
        if (fp8_wire) try w.runFp8WireDeq(bk, n_rows);
        const gpu_us = try w.execPrefillXmma(layer_id, bk, n_rows, f32_out);
        if (fp8_wire and !f32_out) try w.runFp8WireQuant(bk, n_rows);
        return gpu_us;
    }

    pub fn execPrefill(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool) !u32 {
        if (w.ep.world == 2 and w.ep.rank == 0) {
            if (fp8_wire) try w.runFp8WireDeq(bk, n_rows);
            const gpu_us = try w.execPrefillEp2(layer_id, bk, n_rows, wts_prescaled);
            if (fp8_wire) try w.runFp8WireQuant(bk, n_rows);
            return gpu_us;
        }
        return w.execPrefillLocal(layer_id, bk, n_rows, fp8_wire, wts_prescaled, false);
    }

    pub fn buildAfd3Health(w: *Worker) Afd3HealthResp {
        const h = w.buildHealth();
        return .{
            .status = h.status,
            .num_remote_layers = h.num_layers,
            .max_microbatches = h.max_microbatches,
            .max_decode_rows = h.max_decode_rows,
            .max_prefill_rows = h.max_prefill_rows,
            .worker_pid = h.worker_pid,
            .remote_mask = @truncate(w.remote_mask),
            .metal_active_bytes = h.metal_active_bytes,
            .metal_peak_bytes = h.metal_peak_bytes,
            .metal_limit_bytes = h.metal_limit_bytes,
            .phys_cur_bytes = h.phys_cur_bytes,
            .phys_peak_bytes = h.phys_peak_bytes,
            .phys_limit_bytes = h.phys_limit_bytes,
            .scratch_arena_bytes = h.scratch_arena_bytes,
            .reserve_cap_bytes = h.reserve_cap_bytes,
            .moe_calls = h.moe_calls,
            .moe_rows_total = h.moe_rows_total,
            .reserve_overflows = h.reserve_overflows,
            .max_mid_pass_growth = h.max_mid_pass_growth,
            .total_gpu_us = h.total_gpu_us,
            .total_wall_us = h.total_wall_us,
        };
    }

    pub fn buildModelInfo(w: *const Worker) ModelInfoResp {
        var caps: u32 = AFD_CAP_FP8_WIRE | AFD_CAP_GROUPED_PREFILL | AFD_CAP_PINGPONG | AFD_CAP_WORKER_INFO | AFD_CAP_TUNING_DIGEST;
        if (w.expert_proof != null) caps |= common_wire.AFD_CAP_EXPERT_CONTRACT;
        if (w.dual_10gbe_striped) caps |= AFD_CAP_DUAL_STRIPED;
        return .{
            .hidden_dim = w.dims.hidden,
            .inter_dim = w.dims.inter,
            .num_experts = w.dims.experts,
            .topk = w.dims.topk,
            .total_layers = w.dims.num_layers,
            .fp4_mode = @backingInt(w.fp4_mode),
            .cap_flags = caps,
            .wire_version = common_wire.AFD_PROTO_VERSION,
        };
    }

    pub fn buildWorkerInfoJson(w: *Worker, fd: c_int, buf: []u8) []const u8 {
        const host_chip = w.chip_slug_buf[0..w.chip_slug_len];
        const b1_gu = w.ptrs_dec_gu_pipes.select(1).cfg;
        const b1_dc = w.ptrs_dec_dc_pipes.select(1).cfg;
        const lo: u64 = @truncate(w.remote_mask);
        const hi: u64 = @truncate(w.remote_mask >> 64);
        const rdma_devs = w.rdma_devs_buf[0..w.rdma_devs_len];
        w.stats_mu.lockUncancelable(w.io);
        const ep_calls = w.ep_rpc_calls;
        const rdma_us = w.total_rdma_us;
        const peer_gpu_us = w.total_peer_gpu_us;
        w.stats_mu.unlock(w.io);
        const rdma_avg_us: f64 = if (ep_calls > 0) @as(f64, @floatFromInt(rdma_us)) / @as(f64, @floatFromInt(ep_calls)) else 0.0;
        const peer_gpu_avg_us: f64 = if (ep_calls > 0) @as(f64, @floatFromInt(peer_gpu_us)) / @as(f64, @floatFromInt(ep_calls)) else 0.0;

        const nic = common_stats.resolveConnNicInfo(fd, &w.host_telemetry);
        const wired_limit_mb = common_stats.readWiredLimitMb();
        const swap_used_mb = common_stats.readSwapUsedMb();
        const low_power_mode = common_stats.readLowPowerMode();
        const mac_wired_gib: f64 = @as(f64, @floatFromInt(w.device.allocated())) / @as(f64, @floatFromInt(@as(u64, 1) << 30));
        const dram_floor: f64 = if (w.tuning.dramFloorGbps() > 0.0) w.tuning.dramFloorGbps() else w.fallback_dram_floor;
        var rtt_buf: [32]u8 = undefined;
        const rtt_str = if (w.ep_peer_rtt_p50_us) |v| (std.fmt.bufPrint(&rtt_buf, "{d:.2}", .{v}) catch "null") else "null";
        var bw_buf: [32]u8 = undefined;
        const bw_str = if (w.ep_peer_bw_GB_s) |v| (std.fmt.bufPrint(&bw_buf, "{d:.3}", .{v}) catch "null") else "null";

        var nic_iface_esc_buf: [192]u8 = undefined;
        var nic_media_esc_buf: [320]u8 = undefined;
        const nic_iface_esc = common_stats.jsonEscapeBuf(nic.iface(), &nic_iface_esc_buf);
        const nic_media_esc = common_stats.jsonEscapeBuf(nic.media(), &nic_media_esc_buf);

        const p1 = std.fmt.bufPrint(
            buf,
            "{{\"probe_only\":false,\"chip_slug\":\"{s}\",\"sku_id\":\"{s}\",\"gpu_cores\":{d},\"total_ram_gib\":{d:.2},\"usable_wired_gib\":{d:.2},\"mac_wired_gib\":{d:.3},\"wired_limit_mb\":{d},\"swap_used_mb\":{d:.2},\"low_power_mode\":{},\"dram_floor_GB_s\":{d:.4},\"tuning_sha256\":\"{s}\",\"nic_iface\":\"{s}\",\"nic_media\":\"{s}\",\"nic_mtu\":{d},\"nic_link_Gbps\":{d:.2},\"supported_quants\":[\"mxfp4\",\"nvfp4\",\"fp8\",\"bf16\"]",
            .{
                host_chip,
                w.host_telemetry.skuId(),
                w.host_telemetry.gpu_cores,
                w.host_telemetry.total_ram_gib,
                w.host_telemetry.usable_wired_gib,
                mac_wired_gib,
                wired_limit_mb,
                swap_used_mb,
                low_power_mode,
                dram_floor,
                w.tuning.sha256Hex(),
                nic_iface_esc,
                nic_media_esc,
                nic.mtu,
                nic.link_gbps,
            },
        ) catch return "{}";
        const p2 = std.fmt.bufPrint(
            buf[p1.len..],
            ",\"tuning_loaded\":{},\"tuning_path\":\"{s}\",\"tuning_chip_slug\":\"{s}\",\"tuning_shape\":\"{s}\",\"fp4_mode\":\"{s}\",\"decode_gu_kernel\":\"{s}\",\"decode_dc_kernel\":\"{s}\",\"decode_gu_b1\":{{\"sg\":{d},\"rps\":{d},\"k_unroll\":{d},\"stage_x\":{d}}},\"decode_dc_b1\":{{\"sg\":{d},\"rps\":{d},\"k_unroll\":{d}}},\"prefill_kernel\":\"{s}\",\"mma_min_occ\":{d},\"keephot_min_gap_us\":{d},\"num_remote_layers\":{d},\"remote_mask_lo\":{d},\"remote_mask_hi\":{d},\"hidden\":{d},\"inter\":{d},\"experts\":{d},\"topk\":{d},\"act_mode\":{d},\"routed_scale\":{d:.4},\"swiglu_alpha\":{d:.4}",
            .{
                w.tuning.loaded,
                w.tuning.sourcePath(),
                w.tuning.tableChipSlug(),
                w.tuning.matchedShape(),
                w.fp4_mode.slug(),
                w.decode_gu_kernel,
                w.decode_dc_kernel,
                b1_gu.sg_per_tg,
                b1_gu.rps,
                b1_gu.k_unroll,
                b1_gu.stage_x,
                b1_dc.sg_per_tg,
                b1_dc.rps,
                b1_dc.k_unroll,
                w.prefill_kernel,
                w.mma_min_occ,
                w.keephot_min_gap_us,
                w.num_layers,
                lo,
                hi,
                w.dims.hidden,
                w.dims.inter,
                w.dims.experts,
                w.dims.topk,
                w.dims.act_mode,
                w.dims.routed_scale,
                w.dims.swiglu_alpha,
            },
        ) catch return "{}";
        var hop_buf: [1024]u8 = undefined;
        const hop_snap = w.hop_stats.snapshot();
        const hop_frag = w.hop_stats.formatJsonFragment(&hop_buf);
        var rdma_rtt_buf: [32]u8 = undefined;
        const rdma_rtt_str = if (hop_snap.rdma_rtt_us) |v| (std.fmt.bufPrint(&rdma_rtt_buf, "{d:.2}", .{v}) catch "null") else "null";
        var qw_buf: [32]u8 = undefined;
        const qw_str = if (hop_snap.avg_queue_wait_us) |v| (std.fmt.bufPrint(&qw_buf, "{d:.2}", .{v}) catch "null") else "null";
        var inf_buf: [32]u8 = undefined;
        const inf_str = if (hop_snap.avg_inflight_rpcs) |v| (std.fmt.bufPrint(&inf_buf, "{d:.2}", .{v}) catch "null") else "null";
        const p3 = std.fmt.bufPrint(
            buf[p1.len + p2.len ..],
            ",\"ep_world\":{d},\"ep_rank\":{d},\"ep_first\":{d},\"ep_last\":{d},\"ep_transport\":\"{s}\",\"ep_peer_rtt_p50_us\":{s},\"ep_peer_bw_GB_s\":{s},\"link_topology\":\"{s}\",\"rdma_links\":{d},\"rdma_lanes\":{d},\"rdma_devs\":\"{s}\",\"ep_rpc_calls\":{d},\"rdma_avg_us\":{d:.2},\"rdma_rtt_us\":{s},\"peer_gpu_avg_us\":{d:.2},\"avg_queue_wait_us\":{s},\"avg_inflight_rpcs\":{s},\"load_bytes_loaded\":{d},\"load_bytes_total\":{d},\"load_elapsed_ms\":{d},\"h2_spin_wait_us\":{d},\"h2_spin_recv_us\":{d},\"h2_prearm_enabled\":{},\"decode_timer\":\"{s}\",\"decode_timer_faults\":{d}{s}}}",
            .{
                w.ep.world,
                w.ep.rank,
                w.ep.first,
                w.ep.last,
                w.ep_transport_name,
                rtt_str,
                bw_str,
                if (w.dual_10gbe_striped) "dual_10gbe_striped" else "single_10gbe",
                w.rdma_links,
                w.rdma_lanes,
                rdma_devs,
                ep_calls,
                rdma_avg_us,
                rdma_rtt_str,
                peer_gpu_avg_us,
                qw_str,
                inf_str,
                w.load_bytes_loaded,
                w.load_bytes_total,
                w.load_progress_ms,
                w.spin_wait_us,
                w.spin_recv_us,
                w.prearm_enabled,
                if (w.decode_arenas[0].timer != null) "encoder_ticks" else "legacy_feedback_or_wait",
                w.decode_timer_faults.load(.monotonic),
                hop_frag,
            },
        ) catch return "{}";
        return buf[0 .. p1.len + p2.len + p3.len];
    }

    pub fn buildHealth(w: *Worker) HealthResp {
        const cur_metal = w.device.allocated();
        const phys = readPhys();
        const peer_ok: bool = if (w.ep.world > 1 and !w.dual_10gbe_striped)
            (w.ep_fab != null and w.ep_fab.?.peerAlive())
        else
            true;
        w.stats_mu.lockUncancelable(w.io);
        defer w.stats_mu.unlock(w.io);
        if (cur_metal > w.metal_peak) w.metal_peak = cur_metal;
        if (phys.cur > w.phys_peak) w.phys_peak = phys.cur;
        if (phys.peak > w.phys_peak) w.phys_peak = phys.peak;
        return .{
            .status = if (peer_ok) 0 else 3,
            .start_layer = w.start_layer,
            .num_layers = w.num_layers,
            .max_microbatches = 2,
            .max_decode_rows = MAX_DECODE_ROWS,
            .max_prefill_rows = MAX_PREFILL_ROWS,
            .simulate_256gb = if (w.simulate_256gb) 1 else 0,
            .worker_pid = @intCast(getpid()),
            .metal_active_bytes = cur_metal,
            .metal_peak_bytes = w.metal_peak,
            .metal_limit_bytes = if (w.enforce_cap) w.metal_limit else 0,
            .phys_cur_bytes = phys.cur,
            .phys_peak_bytes = w.phys_peak,
            .phys_limit_bytes = if (w.enforce_cap) w.phys_limit else 0,
            .scratch_arena_bytes = w.scratch_arena_bytes,
            .reserve_cap_bytes = w.reserve_cap,
            .moe_calls = w.moe_calls,
            .moe_rows_total = w.moe_rows_total,
            .reserve_overflows = w.reserve_overflows,
            .max_mid_pass_growth = w.max_mid_pass_growth,
            .total_gpu_us = w.total_gpu_us,
            .total_wall_us = w.total_wall_us,
        };
    }

    pub fn resetStats(w: *Worker) void {
        w.stats_mu.lockUncancelable(w.io);
        defer w.stats_mu.unlock(w.io);
        w.moe_calls = 0;
        w.moe_rows_total = 0;
        w.total_gpu_us = 0;
        w.total_wall_us = 0;
        w.total_rdma_us = 0;
        w.total_peer_gpu_us = 0;
        w.ep_rpc_calls = 0;
        w.hop_stats.reset();
    }

    pub fn decompressZstdRows(w: *Worker, bank: u32, payload: []const u8, n_rows: u32, dst: [*]u8) !void {
        const bk: usize = bank & 1;
        const plan = try wire_safety.validateCompressedBlocks(
            payload,
            n_rows,
            w.dims.hidden,
            w.decomp_bufs[bk][0].len -| wire_safety.ZSTD_BLOCK_HEADROOM,
        );
        var tasks: [MAX_COMP_THREADS]DecompTask = undefined;
        var threads: [MAX_COMP_THREADS]std.Thread = undefined;
        for (0..plan.num_blocks) |bi| {
            const b = plan.blocks[bi];
            tasks[bi] = .{
                .comp = b.comp,
                .scratch = w.decomp_bufs[bk][bi],
                .raw_bytes = b.raw_bytes,
                .row_offset = b.row_offset,
                .row_count = b.row_count,
                .hidden = w.dims.hidden,
                .dst = dst,
            };
        }
        if (plan.num_blocks == 1) {
            tasks[0].run();
        } else {
            var spawned: usize = 0;
            defer for (threads[0..spawned]) |t| t.join();
            for (0..plan.num_blocks) |bi| {
                threads[bi] = try std.Thread.spawn(.{}, DecompTask.run, .{&tasks[bi]});
                spawned += 1;
            }
        }
        for (0..plan.num_blocks) |bi| if (tasks[bi].failed) return error.ZstdDecodeFailed;
    }

    pub fn compressZlibRows(w: *Worker, bank: u32, src: [*]const u8, n_rows: u32, out_buf: *std.ArrayList(u8)) !bool {
        if (w.zlib.compress2 == null) return false;
        const bk: usize = bank & 1;
        const nb: u32 = @intCast(@min(@as(usize, n_rows), MAX_COMP_THREADS));
        var tasks: [MAX_COMP_THREADS]CompTask = undefined;
        var threads: [MAX_COMP_THREADS]std.Thread = undefined;
        for (0..nb) |bi| {
            const r0: u32 = @intCast((@as(usize, n_rows) * bi) / nb);
            const r1: u32 = @intCast((@as(usize, n_rows) * (bi + 1)) / nb);
            tasks[bi] = .{
                .zlib = w.zlib,
                .src = src,
                .shuf = w.comp_shuf_bufs[bk][bi],
                .out = w.comp_out_bufs[bk][bi],
                .row_offset = r0,
                .row_count = r1 - r0,
                .hidden = w.dims.hidden,
            };
        }
        if (nb == 1) {
            tasks[0].run();
        } else {
            var spawned: usize = 0;
            defer for (threads[0..spawned]) |t| t.join();
            for (0..nb) |bi| {
                threads[bi] = try std.Thread.spawn(.{}, CompTask.run, .{&tasks[bi]});
                spawned += 1;
            }
        }
        var total_comp: usize = 0;
        for (0..nb) |bi| {
            if (tasks[bi].failed) return false;
            total_comp += tasks[bi].comp_len;
        }
        const hdr_sz = @sizeOf(CompHdr) + @as(usize, nb) * @sizeOf(CompBlock);
        const total = hdr_sz + total_comp;
        if (total >= @as(usize, n_rows) * w.dims.hidden * 2) return false; // skip if incompressible
        try out_buf.resize(w.a, total);
        var at: usize = 0;
        const ch: CompHdr = .{ .num_blocks = nb, .total_rows = n_rows };
        @memcpy(out_buf.items[at..][0..@sizeOf(CompHdr)], std.mem.asBytes(&ch));
        at += @sizeOf(CompHdr);
        for (0..nb) |bi| {
            const b: CompBlock = .{
                .row_offset = tasks[bi].row_offset,
                .row_count = tasks[bi].row_count,
                .raw_bytes = tasks[bi].row_count * w.dims.hidden * 2,
                .comp_bytes = @intCast(tasks[bi].comp_len),
            };
            @memcpy(out_buf.items[at..][0..@sizeOf(CompBlock)], std.mem.asBytes(&b));
            at += @sizeOf(CompBlock);
        }
        for (0..nb) |bi| {
            @memcpy(out_buf.items[at..][0..tasks[bi].comp_len], tasks[bi].out[0..tasks[bi].comp_len]);
            at += tasks[bi].comp_len;
        }
        return true;
    }

    fn keepaliveLoop(w: *Worker) void {
        var ts = std.c.timespec{ .sec = 0, .nsec = 500_000_000 }; // 500 ms
        while (!w.stop.load(.acquire)) {
            _ = std.c.nanosleep(&ts, null);
            if (w.stop.load(.acquire)) break;
            // Disarm any stale pre-armed command buffer (> 50 ms) on secondary queue too,
            // bounding GPU event wait lifetime even under a mid-frame stalled peer.
            if (w.dual_queue) {
                w.submit_mu[1].lockUncancelable(w.io);
                if (w.armed[1].active and (nowNs() -| w.armed[1].armed_at_ns) >= 50_000_000) {
                    w.disarmQueueLocked(1, false);
                }
                w.submit_mu[1].unlock(w.io);
            }
            if (w.resident) |*res| {
                w.submit_mu[0].lockUncancelable(w.io);
                defer w.submit_mu[0].unlock(w.io);
                if (w.armed[0].active) {
                    if ((nowNs() -| w.armed[0].armed_at_ns) >= 50_000_000) {
                        w.disarmQueueLocked(0, false);
                    } else {
                        // Live pre-arm in flight: never queue a keepalive commit behind the gate.
                        continue;
                    }
                }
                var t = res.target();
                mtl.keepalive.Target.tick(&t);
            }
        }
    }

    /// Submit bounded keep-hot dispatches in idle gaps. Positive-period policies submit
    /// one command buffer at a time with a sleep interval; zero-period policies pipeline
    /// at most two command buffers in flight while idle and drain immediately on RPC arrival.
    fn keepHotLoop(w: *Worker) void {
        var ts_active = std.c.timespec{
            .sec = 0,
            .nsec = @as(c_long, if (w.keephot_period_us > 0) w.keephot_period_us else 50) * 1000,
        };
        var ts_idle = std.c.timespec{ .sec = 0, .nsec = 5_000_000 }; // 5 ms sleep when server idle
        const min_gap_ns: u64 = @as(u64, w.keephot_min_gap_us) * 1000;
        const poll_gap = w.keephot_period_us == 0 and min_gap_ns == 0;
        var poll = common_hop.ClockGuardPoll{};
        var logged_kh_err = false;
        while (!w.stop.load(.acquire)) {
            const last = w.last_rpc_ns.load(.acquire);
            if (last == 0) {
                _ = std.c.nanosleep(&ts_idle, null);
                continue;
            }
            const now = nowNs();
            const gap_ns = if (now > last) now - last else 0;
            if (gap_ns > w.keephot_window_ns) {
                _ = std.c.nanosleep(&ts_idle, null);
                continue;
            }
            if (w.active_rpcs.load(.acquire) == 0) {
                poll.idle();
                if (gap_ns >= min_gap_ns) {
                    if (w.keephot_period_us == 0) {
                        const ok = common_hop.runClockGuardPipeline(
                            mtl.CommandBuffer,
                            w,
                            Worker.submitKeepHotRetained,
                            Worker.retireKeepHotRetained,
                            Worker.keepHotShouldContinue,
                        );
                        if (!ok) {
                            if (!logged_kh_err) {
                                logged_kh_err = true;
                                std.log.warn("afd_moe_worker: clock guard GPU dispatch failed; backing off", .{});
                            }
                            _ = std.c.nanosleep(&ts_idle, null);
                        }
                        continue;
                    }
                    w.runKeepHotOnce();
                }
            } else if (poll_gap and poll.busy(now, w.spin_wait_us)) {
                std.atomic.spinLoopHint();
                continue;
            }
            _ = std.c.nanosleep(&ts_active, null);
        }
    }
};

fn parseLocalLayerMaskArg(raw_spec: []const u8, num_layers: u32) !u128 {
    const trimmed = std.mem.trim(u8, raw_spec, " \t\r\n");
    if (trimmed.len == 0) return 0;
    if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X")) {
        const mask = try std.fmt.parseInt(u128, trimmed[2..], 16);
        if (num_layers < 128) {
            const valid_bits: u128 = (@as(u128, 1) << @intCast(num_layers)) - 1;
            if ((mask & ~valid_bits) != 0) return error.InvalidLayerMask;
        }
        return mask;
    }
    var mask: u128 = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t\r\n");
        if (tok.len == 0) return error.InvalidLayerMask;
        if (std.mem.indexOfScalar(u8, tok, '-')) |dash| {
            const lo = try std.fmt.parseInt(u32, std.mem.trim(u8, tok[0..dash], " \t"), 10);
            const hi = try std.fmt.parseInt(u32, std.mem.trim(u8, tok[dash + 1 ..], " \t"), 10);
            if (lo > hi or hi >= num_layers or hi >= 128) return error.InvalidLayerMask;
            var i: u32 = lo;
            while (i <= hi) : (i += 1) {
                mask |= (@as(u128, 1) << @intCast(i));
            }
        } else {
            const idx = try std.fmt.parseInt(u32, tok, 10);
            if (idx >= num_layers or idx >= 128) return error.InvalidLayerMask;
            mask |= (@as(u128, 1) << @intCast(idx));
        }
    }
    return mask;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var ckpt_dir: []const u8 = "./models/mac_routed_ckpt";
    var bind_ip: []const u8 = "127.0.0.1";
    var port: u16 = 29950;
    var start_layer: u32 = 20;
    var simulate_256gb: bool = false;
    var tuning_path: ?[]const u8 = null;
    var fp4_mode: Fp4Mode = .mxfp4;
    var token: ?[]const u8 = null;
    var allow_peer: ?[]const u8 = null;
    var unsafe_no_auth: bool = false;
    var probe_only: bool = false;
    var direct_hf: bool = false;
    var load_threads: u32 = hf_direct.DEFAULT_LOAD_THREADS;
    var local_layer_mask: ?[]const u8 = null;
    var verify_load_only: bool = false;
    var ep_world: u32 = 1;
    var ep_rank: u32 = 0;
    var dual_10gbe_striped: bool = false;
    var ep_transport: ep_rdma.EpTransportMode = .auto;
    var rdma_gid: i32 = -1;
    var rdma_gid_str: []const u8 = "auto";
    var rdma_devs_csv: []const u8 = "rdma_en2,rdma_en13,rdma_en3,rdma_en4";
    var rdma_peer: ?[]const u8 = null;
    var rdma_bind: ?[]const u8 = null;
    var rdma_port: u16 = 29960;

    if (std.c.getenv("HYBRIDAFD_TOKEN")) |ev| {
        const s = std.mem.span(ev);
        if (s.len > 0) token = s;
    } else if (std.c.getenv("AFD_TOKEN")) |ev| {
        const s = std.mem.span(ev);
        if (s.len > 0) token = s;
    }

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--version") or std.mem.eql(u8, arg, "-V")) {
            var vbuf: [128]u8 = undefined;
            const vline = std.fmt.bufPrint(&vbuf, "hybridafd-mac-worker {s} (proto=v{d}, target=darwin-arm64)\n", .{ common_version.VERSION, common_wire.AFD_PROTO_VERSION }) catch unreachable;
            _ = std.c.write(1, vline.ptr, vline.len);
            return;
        } else if (std.mem.eql(u8, arg, "--ckpt") or std.mem.eql(u8, arg, "--model")) {
            ckpt_dir = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--bind")) {
            bind_ip = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--port")) {
            port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--start-layer")) {
            start_layer = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--mtu")) {
            _ = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--token")) {
            const tok_arg = args.next() orelse return error.MissingArg;
            token = if (tok_arg.len > 0) tok_arg else null;
        } else if (std.mem.eql(u8, arg, "--allow-peer")) {
            allow_peer = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--unsafe-no-auth")) {
            unsafe_no_auth = true;
        } else if (std.mem.eql(u8, arg, "--probe-only")) {
            probe_only = true;
        } else if (std.mem.eql(u8, arg, "--direct-hf")) {
            direct_hf = true;
        } else if (std.mem.eql(u8, arg, "--load-threads")) {
            load_threads = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--local-layer-mask")) {
            local_layer_mask = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--verify-load-only")) {
            verify_load_only = true;
        } else if (std.mem.eql(u8, arg, "--tuning")) {
            tuning_path = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--fp4-mode")) {
            const mode_str = args.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, mode_str, "mxfp4")) {
                fp4_mode = .mxfp4;
            } else if (std.mem.eql(u8, mode_str, "nvfp4")) {
                fp4_mode = .nvfp4;
            } else if (std.mem.eql(u8, mode_str, "fp8") or std.mem.eql(u8, mode_str, "fp8b128")) {
                fp4_mode = .fp8b128;
            } else if (std.mem.eql(u8, mode_str, "bf16")) {
                fp4_mode = .bf16;
            } else {
                std.log.err("afd_moe_worker: invalid --fp4-mode '{s}' (expected mxfp4|nvfp4|fp8|bf16)", .{mode_str});
                return error.InvalidFp4Mode;
            }
        } else if (std.mem.eql(u8, arg, "--simulate-256gb-studio")) {
            simulate_256gb = true;
        } else if (std.mem.eql(u8, arg, "--ep-world")) {
            ep_world = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ep-rank")) {
            ep_rank = try std.fmt.parseInt(u32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--rdma-devs")) {
            rdma_devs_csv = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--rdma-peer")) {
            rdma_peer = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--rdma-bind")) {
            rdma_bind = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--rdma-port")) {
            rdma_port = try std.fmt.parseInt(u16, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ep-transport")) {
            const tr_str = args.next() orelse return error.MissingArg;
            ep_transport = ep_rdma.EpTransportMode.parse(tr_str) catch {
                std.log.err("afd_moe_worker: invalid --ep-transport '{s}' (expected auto|rdma|tcp)", .{tr_str});
                return error.InvalidEpTransport;
            };
        } else if (std.mem.eql(u8, arg, "--rdma-gid")) {
            const gid_arg = args.next() orelse return error.MissingArg;
            rdma_gid = ep_rdma.parseRdmaGid(gid_arg) catch {
                std.log.err("afd_moe_worker: invalid --rdma-gid '{s}' (expected auto or 0..255)", .{gid_arg});
                return error.InvalidRdmaGid;
            };
            rdma_gid_str = gid_arg;
        } else if (std.mem.eql(u8, arg, "--link-topology")) {
            const topo_str = args.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, topo_str, "single_10gbe") or std.mem.eql(u8, topo_str, "single_40g_usb4")) {
                dual_10gbe_striped = false;
            } else if (std.mem.eql(u8, topo_str, "dual_10gbe_striped") or std.mem.eql(u8, topo_str, "dual_40g_usb4")) {
                dual_10gbe_striped = true;
            } else {
                std.log.err("afd_moe_worker: invalid --link-topology '{s}' (expected single_10gbe|dual_10gbe_striped|single_40g_usb4|dual_40g_usb4)", .{topo_str});
                return error.InvalidLinkTopology;
            }
        } else {
            std.log.err("afd_moe_worker: unknown flag '{s}'", .{arg});
            return error.UnknownFlag;
        }
    }

    if (ep_world != 1 and ep_world != 2) {
        std.log.err("afd_moe_worker: --ep-world must be 1 or 2 (got {d})", .{ep_world});
        return error.InvalidEpWorld;
    }
    if (ep_rank >= ep_world) {
        std.log.err("afd_moe_worker: --ep-rank {d} out of range for --ep-world {d}", .{ ep_rank, ep_world });
        return error.InvalidEpRank;
    }
    if (dual_10gbe_striped and ep_world != 2) {
        std.log.err("afd_moe_worker: --link-topology dual_10gbe_striped requires --ep-world 2", .{});
        return error.DualStripedRequiresEp2;
    }
    const use_rdma = (ep_world == 2 and !dual_10gbe_striped);
    if (use_rdma and rdma_port == 0) {
        std.log.err("afd_moe_worker: --rdma-port must be 1..65535 (got 0)", .{});
        return error.InvalidRdmaPort;
    }
    if (use_rdma and ep_rank == 0 and (rdma_peer == null or rdma_peer.?.len == 0)) {
        std.log.err("afd_moe_worker: --ep-world 2 --ep-rank 0 (single_10gbe) requires --rdma-peer <ip>", .{});
        return error.MissingArg;
    }

    const is_loopback = std.mem.eql(u8, bind_ip, "127.0.0.1");
    const rdma_bind_eff = rdma_bind orelse bind_ip;
    if (use_rdma and ep_rank == 1) {
        if (rdma_bind_eff.len == 0) {
            std.log.err("afd_moe_worker: --ep-world 2 --ep-rank 1 requires non-empty --rdma-bind IPv4", .{});
            return error.BadBindIp;
        }
        var rb_z: [64:0]u8 = @splat(0);
        @memcpy(rb_z[0..@min(rdma_bind_eff.len, 63)], rdma_bind_eff[0..@min(rdma_bind_eff.len, 63)]);
        var tmp_rb: u32 = 0;
        if (inet_pton(std.c.AF.INET, &rb_z, &tmp_rb) != 1) {
            std.log.err("afd_moe_worker: invalid --rdma-bind IP '{s}'", .{rdma_bind_eff});
            return error.BadBindIp;
        }
    }
    const rdma_is_loopback = std.mem.eql(u8, rdma_bind_eff, "127.0.0.1");
    if ((!is_loopback or (use_rdma and ep_rank == 1 and !rdma_is_loopback)) and token == null and !unsafe_no_auth) {
        std.log.err("afd_moe_worker: refusing non-loopback bind without --token / HYBRIDAFD_TOKEN (pass --unsafe-no-auth to override)", .{});
        return error.AuthTokenRequired;
    }

    var allowed_peer_addr: ?u32 = null;
    if (allow_peer) |ap| {
        var ap_z: [64:0]u8 = @splat(0);
        @memcpy(ap_z[0..@min(ap.len, 63)], ap[0..@min(ap.len, 63)]);
        var tmp_in: u32 = 0;
        if (inet_pton(std.c.AF.INET, &ap_z, &tmp_in) != 1) {
            std.log.err("afd_moe_worker: invalid --allow-peer IP '{s}'", .{ap});
            return error.InvalidAllowPeer;
        }
        allowed_peer_addr = tmp_in;
    }

    if (probe_only) {
        const eff_token: ?[]const u8 = token;
        const d = try ProbeDaemon.init(gpa, eff_token, tuning_path);
        const lfd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (lfd < 0) return error.SocketCreateFailed;
        defer _ = std.c.close(lfd);
        var one: c_int = 1;
        _ = std.c.setsockopt(lfd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, &one, @sizeOf(c_int));
        var addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
        addr.len = @sizeOf(std.c.sockaddr.in);
        addr.family = std.c.AF.INET;
        addr.port = std.mem.nativeToBig(u16, port);
        var ip_z: [64:0]u8 = @splat(0);
        @memcpy(ip_z[0..@min(bind_ip.len, 63)], bind_ip[0..@min(bind_ip.len, 63)]);
        if (inet_pton(std.c.AF.INET, &ip_z, &addr.addr) != 1) return error.BadBindIp;
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.BindFailed;
        if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;

        std.log.info(
            "afd_moe_worker: PROBE-ONLY listening on {s}:{d} (sku={s}, ram={d:.1} GiB, auth={s}, bench_probe={}, model_mem=0 GiB)",
            .{
                bind_ip,
                port,
                d.host_telemetry.skuId(),
                d.host_telemetry.total_ram_gib,
                if (eff_token != null) "token" else "none",
                eff_token != null,
            },
        );
        probeAcceptLoop(d, lfd, allowed_peer_addr);
        return;
    }

    // Fail-fast EP=2 transport validation BEFORE loading ~69-138 GiB of Metal weights (single_10gbe EP=2 only).
    var parsed_devs: ep_rdma.ParsedDevs = .{};
    var resolved_transport: ep_rdma.EpTransportMode = ep_transport;
    if (use_rdma) {
        switch (ep_transport) {
            .tcp => {
                resolved_transport = .tcp;
                std.log.info("afd_moe_worker: --ep-transport tcp selected (skipping Apple librdma probe)", .{});
            },
            .rdma => {
                parsed_devs = try ep_rdma.ParsedDevs.parseCsv(rdma_devs_csv);
                const dev_ptrs = parsed_devs.cPtrs();
                var chk_err: [256]u8 = @splat(0);
                const chk_rc = ep_rdma.tb5_check_devices_gid(&dev_ptrs, parsed_devs.count, rdma_gid, &chk_err, chk_err.len);
                if (chk_rc != 0) {
                    std.log.err("afd_moe_worker: TB5 RDMA pre-flight check failed (rc={d}): {s}", .{ chk_rc, std.mem.sliceTo(&chk_err, 0) });
                    return error.RdmaInitFailed;
                }
                resolved_transport = .rdma;
            },
            .auto => {
                if (ep_rdma.tb5_rdma_available() != 0) {
                    if (ep_rdma.ParsedDevs.parseCsv(rdma_devs_csv)) |pdevs| {
                        const dev_ptrs = pdevs.cPtrs();
                        var chk_err: [256]u8 = @splat(0);
                        const chk_rc = ep_rdma.tb5_check_devices_gid(&dev_ptrs, pdevs.count, rdma_gid, &chk_err, chk_err.len);
                        if (chk_rc == 0) {
                            parsed_devs = pdevs;
                            resolved_transport = .rdma;
                        } else {
                            std.log.warn("afd_moe_worker: --ep-transport auto: TB5 RDMA unavailable ({s}); falling back to plain TCP EP=2", .{
                                std.mem.sliceTo(&chk_err, 0),
                            });
                            resolved_transport = .tcp;
                        }
                    } else |err| {
                        std.log.warn("afd_moe_worker: --ep-transport auto: invalid --rdma-devs ({s}); falling back to plain TCP EP=2", .{@errorName(err)});
                        resolved_transport = .tcp;
                    }
                } else {
                    std.log.warn("afd_moe_worker: --ep-transport auto: Apple librdma unavailable (run 'rdma_ctl enable' in Recovery for TB5 RDMA); falling back to plain TCP EP=2", .{});
                    resolved_transport = .tcp;
                }
            },
        }
    }

    const w = try Worker.init(gpa, io, ckpt_dir, start_layer, simulate_256gb, tuning_path, fp4_mode, ep_world, ep_rank, direct_hf, load_threads, local_layer_mask);
    w.auth_token = token;
    w.dual_10gbe_striped = dual_10gbe_striped;

    if (verify_load_only) {
        var combined = std.crypto.hash.sha2.Sha256.init(.{});
        var first_hex: [64]u8 = @splat('0');
        var first_layer_id: i64 = -1;
        for (w.layers, 0..) |opt, li| {
            if (opt) |*rl| {
                var lh = std.crypto.hash.sha2.Sha256.init(.{});
                try rl.hashLogicalContents(&lh, w.fp4_mode, w.dims, w.ep);
                try rl.hashLogicalContents(&combined, w.fp4_mode, w.dims, w.ep);
                if (first_layer_id < 0) {
                    var ldig: [32]u8 = undefined;
                    lh.final(&ldig);
                    first_hex = std.fmt.bytesToHex(ldig, .lower);
                    first_layer_id = @intCast(li);
                }
            }
        }
        var cdig: [32]u8 = undefined;
        combined.final(&cdig);
        const comb_hex = std.fmt.bytesToHex(cdig, .lower);
        const swap_mb = common_stats.readSwapUsedMb();
        var out_buf: [1024]u8 = undefined;
        const jline = try std.fmt.bufPrint(
            &out_buf,
            "{{\"ok\":true,\"direct_hf\":{},\"layout\":\"{s}\",\"quant\":\"{s}\",\"loaded_layers\":{d},\"first_layer\":{d},\"load_ms\":{d:.2},\"arena_bytes\":{d},\"metal_allocated_bytes\":{d},\"swap_used_mb\":{d:.2},\"first_layer_sha256\":\"{s}\",\"combined_sha256\":\"{s}\"}}\n",
            .{
                w.direct_hf_active,
                w.direct_layout_name,
                w.fp4_mode.slug(),
                w.num_layers,
                first_layer_id,
                w.load_elapsed_ms,
                w.sharded_arena_bytes,
                w.metal_peak,
                swap_mb,
                first_hex,
                comb_hex,
            },
        );
        _ = std.c.write(1, jline.ptr, jline.len);
        return;
    }

    // Start keepalive thread (keeps wired Metal residency set pinned across idle gaps)
    const ka_thread = try std.Thread.spawn(.{}, Worker.keepaliveLoop, .{w});
    ka_thread.detach();

    // Start idle-aware GPU clock-pinning thread (prevents DVFS drops across GPU gaps)
    if (w.keephot_enabled) {
        const kh_thread = try std.Thread.spawn(.{}, Worker.keepHotLoop, .{w});
        kh_thread.detach();
    }

    // Open EP=2 fabric (striped TB5 RDMA or hardened 3-lane TCP fallback) when --ep-world 2 in single_10gbe mode
    if (use_rdma) {
        if (resolved_transport == .rdma) {
            const copy_len = @min(rdma_devs_csv.len, w.rdma_devs_buf.len - 1);
            @memcpy(w.rdma_devs_buf[0..copy_len], rdma_devs_csv[0..copy_len]);
            w.rdma_devs_len = copy_len;
        } else {
            w.rdma_devs_len = 0;
        }

        var bind_z: [64:0]u8 = @splat(0);
        @memcpy(bind_z[0..@min(rdma_bind_eff.len, 63)], rdma_bind_eff[0..@min(rdma_bind_eff.len, 63)]);
        var peer_z: [64:0]u8 = @splat(0);
        if (rdma_peer) |rp| {
            @memcpy(peer_z[0..@min(rp.len, 63)], rp[0..@min(rp.len, 63)]);
        }
        var allow_z: [64:0]u8 = @splat(0);
        if (allow_peer) |ap| {
            @memcpy(allow_z[0..@min(ap.len, 63)], ap[0..@min(ap.len, 63)]);
        }

        const compat_flags: u32 = (if (w.xmma_decode) @as(u32, 1) else 0) |
            (if (w.xmma_prefill) @as(u32, 2) else 0) |
            ((@as(u32, w.nax_min_rows) & 0xFFFF) << 8);
        const cfg: ep_rdma.Tb5Config = .{
            .is_rank0 = if (ep_rank == 0) 1 else 0,
            .num_devs = if (resolved_transport == .rdma) parsed_devs.count else 0,
            .dev_names = if (resolved_transport == .rdma) parsed_devs.cPtrs() else .{ null, null, null, null },
            .bind_ip = if (ep_rank == 1) @ptrCast(&bind_z) else null,
            .peer_ip = if (ep_rank == 0) @ptrCast(&peer_z) else null,
            .allowed_peer_ip = if (ep_rank == 1 and allow_peer != null) @ptrCast(&allow_z) else null,
            .port = rdma_port,
            .auth_token = if (token) |t| t.ptr else null,
            .auth_token_len = if (token) |t| @intCast(t.len) else 0,
            .timeout_ms = 15000,
            .gid_index = rdma_gid,
            .compat = .{
                .hidden = w.dims.hidden,
                .inter = w.dims.inter,
                .experts = w.dims.experts,
                .topk = w.dims.topk,
                .start_layer = w.start_layer,
                .num_layers = w.num_layers,
                .compat_flags = compat_flags,
                .reserved = 0,
                .remote_mask_lo = @truncate(w.remote_mask),
                .remote_mask_hi = @truncate(w.remote_mask >> 64),
            },
        };
        var err_buf: [256]u8 = @splat(0);
        if (resolved_transport == .rdma) {
            std.log.info("afd_moe_worker: EP=2 rank={d} opening TB5 RDMA ({d} cables: {s}, gid={s}, port={d})...", .{
                ep_rank,
                parsed_devs.count,
                rdma_devs_csv,
                rdma_gid_str,
                rdma_port,
            });
        } else {
            std.log.info("afd_moe_worker: EP=2 rank={d} opening plain TCP EP=2 fabric (port={d})...", .{
                ep_rank,
                rdma_port,
            });
        }
        const fab = ep_rdma.EpFabric.open(gpa, resolved_transport, &cfg, &err_buf) catch |err| {
            std.log.err("afd_moe_worker: EP=2 fabric open ({s}) failed ({s}): {s}", .{
                resolved_transport.name(),
                @errorName(err),
                std.mem.sliceTo(&err_buf, 0),
            });
            return error.RdmaInitFailed;
        };
        w.ep_fab = fab;
        w.ep_transport_name = fab.transportName();
        w.rdma_links = fab.numDevs();
        w.rdma_lanes = fab.numLanes();
        std.log.info("afd_moe_worker: EP=2 {s} READY (rank={d}/2, links={d}, lanes={d}, E=[{d}..{d}))", .{
            w.ep_transport_name,
            ep_rank,
            w.rdma_links,
            w.rdma_lanes,
            w.ep.first,
            w.ep.last,
        });
        if (ep_rank == 0) {
            runEpStartupEchoProbe(w);
        }
    }
    defer if (w.ep_fab) |fab| fab.close();

    // Start TCP-only listener (on Rank 0: serves RTX coordinator; on Rank 1: serves health/worker_info telemetry)
    const lfd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (lfd < 0) return error.SocketCreateFailed;
    defer _ = std.c.close(lfd);
    var one: c_int = 1;
    _ = std.c.setsockopt(lfd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, &one, @sizeOf(c_int));
    var addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
    addr.len = @sizeOf(std.c.sockaddr.in);
    addr.family = std.c.AF.INET;
    addr.port = std.mem.nativeToBig(u16, port);
    var ip_z: [64:0]u8 = @splat(0);
    @memcpy(ip_z[0..@min(bind_ip.len, 63)], bind_ip[0..@min(bind_ip.len, 63)]);
    if (inet_pton(std.c.AF.INET, &ip_z, &addr.addr) != 1) return error.BadBindIp;
    if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.BindFailed;
    if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;

    std.log.info("afd_moe_worker: TCP listening on {s}:{d} (auth={s}, allow_peer={s}, ep={d}/{d}, ep_transport={s}, topo={s}, rdma_links={d})", .{
        bind_ip,
        port,
        if (token != null) "token" else "none",
        allow_peer orelse "any",
        ep_rank,
        ep_world,
        w.ep_transport_name,
        if (dual_10gbe_striped) "dual_10gbe_striped" else "single_10gbe",
        w.rdma_links,
    });

    if (use_rdma and ep_rank == 1) {
        // Rank 1: serve health/telemetry TCP in background, run dedicated per-lane TB5 RDMA worker threads
        const tcp_t = try std.Thread.spawn(.{}, tcpAcceptLoop, .{TcpAcceptArgs{
            .w = w,
            .lfd = lfd,
            .allowed_peer_addr = allowed_peer_addr,
        }});
        tcp_t.detach();

        var lane_threads: [ep_rdma.MAX_LANES]std.Thread = undefined;
        for (0..w.rdma_lanes) |li| {
            lane_threads[li] = try std.Thread.spawn(.{}, runEpPeerLane, .{ w, @as(u32, @intCast(li)) });
        }
        for (0..w.rdma_lanes) |li| {
            lane_threads[li].join();
        }
        if (w.ep_peer_fatal.load(.acquire)) {
            std.log.err("afd_moe_worker: EP=2 Rank 1 exited with fatal RDMA/peer error (moe_calls={d}, overflows={d})", .{
                w.moe_calls,
                w.reserve_overflows,
            });
            return error.RdmaPeerError;
        }
        std.log.info("afd_moe_worker: EP=2 Rank 1 exited cleanly (moe_calls={d}, overflows={d}, growth={d}B)", .{
            w.moe_calls,
            w.reserve_overflows,
            w.max_mid_pass_growth,
        });
        return;
    }

    tcpAcceptLoop(.{
        .w = w,
        .lfd = lfd,
        .allowed_peer_addr = allowed_peer_addr,
    });
}
