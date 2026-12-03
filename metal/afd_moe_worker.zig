// SPDX-License-Identifier: Apache-2.0
//! Ultra-thin Apple Silicon Metal 4 / NAX Routed-MoE Worker for HybridAFD.
//!
//! Loads ONLY remote routed experts (`w1/w3/w2`) via zero-copy mmap + Metal 4 residency set.
//! NEVER opens, mmaps, or allocates `L0..K-1`, `embed`, `head`, `norm`, `mtp`, `engram`, or attention/shared weights.
//! Serves concurrent dual-socket TCP (`TCP_NODELAY`) MoE RPCs with mandatory token auth on non-loopback binds,
//! 2 preallocated decode microbatch arenas (`<=128` rows each), and 1 prefill NAX arena (`<=2688` rows).
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pkg = @import("dsv41_metal");
const tuning_loader = @import("tuning_loader.zig");
const wire_safety = @import("wire_safety.zig");
const ep_rdma = @import("ep_rdma.zig");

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
const MXFP4_TUNED_MSL: []const u8 = @embedFile("kernels/mxfp4_moe.metal");
const NVFP4_TUNED_MSL: []const u8 = @embedFile("kernels/nvfp4_moe.metal");

fn expandFp4Common(a: Allocator, src: []const u8) ![]u8 {
    const marker = "#include \"fp4_common.metal\"";
    if (std.mem.indexOf(u8, src, marker)) |pos| {
        const out = try a.alloc(u8, pos + FP4_COMMON_MSL.len + (src.len - pos - marker.len));
        @memcpy(out[0..pos], src[0..pos]);
        @memcpy(out[pos .. pos + FP4_COMMON_MSL.len], FP4_COMMON_MSL);
        @memcpy(out[pos + FP4_COMMON_MSL.len ..], src[pos + marker.len ..]);
        return out;
    }
    return a.dupe(u8, src);
}

const Fp4Mode = enum(u32) {
    mxfp4 = 0,
    nvfp4 = 1,

    fn slug(self: Fp4Mode) []const u8 {
        return switch (self) {
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
        };
    }

    fn preferredShape(self: Fp4Mode, dims: RuntimeModelDims) []const u8 {
        return switch (self) {
            .mxfp4 => "dsv41",
            .nvfp4 => if (dims.no_gate and dims.hidden <= 2048)
                "nemotron3_super"
            else if (dims.act_mode == 2)
                "minimax_m3"
            else
                "minimax_m3",
        };
    }
};

const FusedArgs = extern struct {
    hidden: u32,
    inter: u32,
    e_start: u32,
    e_count: u32,
    topk: u32,
    n_rows: u32,
    scale_g: f32,
    scale_u: f32,
    scale_d: f32,
};

const GroupedTile = extern struct {
    expert: u32,
    offset: u32,
    count: u32,
    pad: u32 = 0,
};

const GroupedArgs = extern struct {
    hidden: u32,
    inter: u32,
    e_start: u32,
    e_count: u32,
    topk: u32,
    n_rows: u32,
    n_tiles: u32,
    act_mode: u32,
    scale_g: f32,
    scale_u: f32,
    scale_d: f32,
    act_limit: f32,
    act_alpha: f32 = 1.702,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const AFD_WIRE_MAGIC: u32 = 0x41464431; // "AFD1"
const AFD3_WIRE_MAGIC: u32 = 0x41464433; // "AFD3" (MiniMax-M3 coordinator compat)
const AFD_OP_HEALTH: u16 = 1;
const AFD_OP_MOE_REQ: u16 = 2;
const AFD_OP_MOE_RESP: u16 = 3;
const AFD_OP_PING: u16 = 4;
const AFD_OP_RESET_STATS: u16 = 5;
const AFD_OP_MODEL_INFO: u16 = 6;
const AFD_OP_WORKER_INFO: u16 = 7;
const AFD_OP_HELLO: u16 = 8;
const AFD_OP_ERR: u16 = 0xFFFF;

const AFD_STATUS_OK: u32 = 0;
const AFD_STATUS_UNAUTHORIZED: u32 = 1;

const AFD_FLAG_ZSTD_SHUFFLE: u16 = 0x0001;
const AFD_FLAG_PREFILL: u16 = 0x0002;
const AFD_FLAG_ZLIB_SHUFFLE: u16 = 0x0004;
const AFD_FLAG_FP8_WIRE: u16 = 0x0008;
const AFD_FLAG_WTS_PRESCALED: u16 = 0x0010;
const AFD_FLAG_DUAL_STRIPED: u16 = 0x0020;
const AFD_FLAG_PARTIAL_ALL_ZERO: u16 = 0x0080;

const AFD_FP8_WIRE_MIN_ROWS: u32 = 33;
const AFD_HELLO_MAX_TOKEN_LEN: usize = 256;
const AFD_MAX_CTRL_PAYLOAD: usize = 65536;
const AFD_CAP_FP8_WIRE: u32 = 1 << 0;
const AFD_CAP_GROUPED_PREFILL: u32 = 1 << 1;
const AFD_CAP_PINGPONG: u32 = 1 << 2;
const AFD_CAP_WORKER_INFO: u32 = 1 << 3;
const AFD_CAP_AUTH_REQUIRED: u32 = 1 << 4;
const AFD_CAP_DUAL_STRIPED: u32 = 1 << 5;

const MAX_DECODE_ROWS: u32 = 128;
const MAX_PREFILL_ROWS: u32 = 2688;
const MAX_COMP_THREADS: usize = wire_safety.MAX_COMP_THREADS;
const MAX_CONCURRENT_CONNS: u32 = 16;
const GRP_TILE_BM: u32 = 8;
const MMA_TILE_BM: u32 = 32;

const Fp4ExpertPtrs = extern struct {
    wg: u64,
    sg: u64,
    wu: u64,
    su: u64,
    wd: u64,
    sd: u64,
    s2_g: f32,
    s2_u: f32,
    s2_d: f32,
    pad: f32 = 0.0,
};

const Afd3HealthResp = extern struct {
    status: u32 align(1),
    num_remote_layers: u32 align(1),
    max_microbatches: u32 align(1),
    max_decode_rows: u32 align(1),
    max_prefill_rows: u32 align(1),
    worker_pid: u32 align(1),
    remote_mask: u64 align(1),
    metal_active_bytes: u64 align(1),
    metal_peak_bytes: u64 align(1),
    metal_limit_bytes: u64 align(1),
    phys_cur_bytes: u64 align(1),
    phys_peak_bytes: u64 align(1),
    phys_limit_bytes: u64 align(1),
    scratch_arena_bytes: u64 align(1),
    reserve_cap_bytes: u64 align(1),
    moe_calls: u64 align(1),
    moe_rows_total: u64 align(1),
    reserve_overflows: u64 align(1),
    max_mid_pass_growth: u64 align(1),
    total_gpu_us: u64 align(1),
    total_wall_us: u64 align(1),
};

const ModelInfoResp = extern struct {
    hidden_dim: u32 align(1),
    inter_dim: u32 align(1),
    num_experts: u32 align(1),
    topk: u32 align(1),
    total_layers: u32 align(1),
    fp4_mode: u32 align(1),
    cap_flags: u32 align(1),
    wire_version: u32 align(1),
};

const KEEPHOT_MSL: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void tf_afd_keep_hot(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    \\  float a = float(tid & 63u) * 0.001f + 1.0f;
    \\  float b = 1.0001f;
    \\  float c = 0.9999f;
    \\  for (uint i = 0; i < iters; ++i) {
    \\    a = fma(a, b, c);
    \\    b = fma(b, c, 1e-4f);
    \\  }
    \\  if (tid < 1024u) out[tid] = a + b;
    \\}
    \\
;

const WireHdr = extern struct {
    magic: u32 align(1),
    op: u16 align(1),
    flags: u16 align(1),
    seq_id: u32 align(1),
    payload_len: u32 align(1),
};

const MoeReqMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
};

const MoeRespMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
    status: u32 align(1),
    mac_gpu_us: u32 align(1),
    mac_wall_us: u32 align(1),
};

const CompHdr = wire_safety.CompHdr;
const CompBlock = wire_safety.CompBlock;

const HealthResp = extern struct {
    status: u32 align(1),
    start_layer: u32 align(1),
    num_layers: u32 align(1),
    max_microbatches: u32 align(1),
    max_decode_rows: u32 align(1),
    max_prefill_rows: u32 align(1),
    simulate_256gb: u32 align(1),
    worker_pid: u32 align(1),
    metal_active_bytes: u64 align(1),
    metal_peak_bytes: u64 align(1),
    metal_limit_bytes: u64 align(1),
    phys_cur_bytes: u64 align(1),
    phys_peak_bytes: u64 align(1),
    phys_limit_bytes: u64 align(1),
    scratch_arena_bytes: u64 align(1),
    reserve_cap_bytes: u64 align(1),
    moe_calls: u64 align(1),
    moe_rows_total: u64 align(1),
    reserve_overflows: u64 align(1),
    max_mid_pass_growth: u64 align(1),
    total_gpu_us: u64 align(1),
    total_wall_us: u64 align(1),
};

const HelloResp = extern struct {
    status: u32 align(1),
    wire_version: u32 align(1),
};

const RUsageV4 = extern struct {
    uuid: [16]u8,
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
    child_user_time: u64,
    child_system_time: u64,
    child_pkg_idle_wkups: u64,
    child_interrupt_wkups: u64,
    child_pageins: u64,
    child_elapsed_abstime: u64,
    diskio_bytesread: u64,
    diskio_byteswritten: u64,
    cpu_time_qos_default: u64,
    cpu_time_qos_maintenance: u64,
    cpu_time_qos_background: u64,
    cpu_time_qos_utility: u64,
    cpu_time_qos_legacy: u64,
    cpu_time_qos_user_initiated: u64,
    cpu_time_qos_user_interactive: u64,
    billed_system_time: u64,
    serviced_system_time: u64,
    logical_writes: u64,
    lifetime_max_phys_footprint: u64,
    instructions: u64,
    cycles: u64,
    billed_energy: u64,
    serviced_energy: u64,
    interval_max_phys_footprint: u64,
    runnable_time: u64,
};

extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;
extern "c" fn getpid() c_int;
extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn readv(fd: c_int, iov: [*]const std.posix.iovec, iovcnt: c_int) isize;
extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

fn gpuBucket(n_rows: u32) usize {
    if (n_rows <= 1) return 0;
    if (n_rows <= 4) return 1;
    if (n_rows <= 16) return 2;
    return 3;
}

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

fn envU32(name: [*:0]const u8, default: u32) u32 {
    const ev = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, std.mem.span(ev), 10) catch default;
}

fn envBool(name: [*:0]const u8, default: bool) bool {
    const ev = std.c.getenv(name) orelse return default;
    const s = std.mem.span(ev);
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    return default;
}

const SO_NOSIGPIPE: u32 = 0x1022;
const RTLD_NOW: c_int = 2;

const ZlibCompress2Fn = *const fn ([*]u8, *c_ulong, [*]const u8, c_ulong, c_int) callconv(.c) c_int;
const ZlibCompressBoundFn = *const fn (c_ulong) callconv(.c) c_ulong;

const ZlibApi = struct {
    compress2: ?ZlibCompress2Fn = null,
    compressBound: ?ZlibCompressBoundFn = null,

    fn load() ZlibApi {
        const h = dlopen("/usr/lib/libz.1.dylib", RTLD_NOW) orelse dlopen("libz.dylib", RTLD_NOW) orelse return .{};
        const c2 = dlsym(h, "compress2") orelse return .{};
        const cb = dlsym(h, "compressBound") orelse return .{};
        return .{
            .compress2 = @ptrCast(@alignCast(c2)),
            .compressBound = @ptrCast(@alignCast(cb)),
        };
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn readPhys() struct { cur: u64, peak: u64 } {
    var info: RUsageV4 = undefined;
    if (proc_pid_rusage(getpid(), 4, &info) != 0) return .{ .cur = 0, .peak = 0 };
    return .{ .cur = info.phys_footprint, .peak = info.lifetime_max_phys_footprint };
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

// ============================================================================
// Routed-Only Layer Weights (ZERO non-routed tensors mapped or allocated)
// ============================================================================
const ContiguousMxfp4 = struct {
    wg_buf: mtl.Buffer,
    wg_off: usize,
    sg_buf: mtl.Buffer,
    sg_off: usize,
    wu_buf: mtl.Buffer,
    wu_off: usize,
    su_buf: mtl.Buffer,
    su_off: usize,
    wd_buf: mtl.Buffer,
    wd_off: usize,
    sd_buf: mtl.Buffer,
    sd_off: usize,
};

const RoutedLayer = struct {
    layer: u32,
    arena: mtl.Buffer,
    table: mtl.Buffer,
    ptrs: ?mtl.Buffer = null,
    contig: ?ContiguousMxfp4 = null,
    back: [weights.max_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    fn backing(l: *const RoutedLayer) []const mtl.Buffer {
        return l.back[0..l.nback];
    }

    fn deinit(l: *RoutedLayer) void {
        if (l.ptrs) |p| p.deinit();
        l.arena.deinit();
        l.table.deinit();
    }

    fn addBacking(l: *RoutedLayer, b: mtl.Buffer) void {
        for (l.back[0..l.nback]) |x| {
            if (x.id == b.id) return;
        }
        if (l.nback < l.back.len) {
            l.back[l.nback] = b;
            l.nback += 1;
        }
    }

    fn lookupExpertTensor(pack: *const Pack, layer: u32, e: u32, role: u8, kind: []const u8, buf: []u8) ?host.pack.Info {
        // role: 0=gate(w1), 1=up(w3), 2=down(w2)
        const w_names: [3][]const u8 = .{ "w1", "w3", "w2" };
        const p_names: [3][]const u8 = .{ "gate_proj", "up_proj", "down_proj" };
        const prefixes = [_][]const u8{
            "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.{s}.{s}",
            "backbone.layers.{d}.mixer.experts.{d}.{s}.{s}",
            "model.layers.{d}.mlp.experts.{d}.{s}.{s}",
            "model.layers.{d}.block_sparse_moe.experts.{d}.{s}.{s}",
        };
        inline for (prefixes) |fmt| {
            if (std.fmt.bufPrint(buf, fmt, .{ layer, e, w_names[role], kind })) |k| {
                if (pack.names.get(k)) |info| return info;
            } else |_| {}
            if (std.fmt.bufPrint(buf, fmt, .{ layer, e, p_names[role], kind })) |k| {
                if (pack.names.get(k)) |info| return info;
            } else |_| {}
        }
        return null;
    }

    fn readScalarF32(io: std.Io, pack: *const Pack, map: *mapped.Map, info: host.pack.Info) !f32 {
        if (try map.place(info, 1)) |pl| {
            var bytes: [4]u8 = undefined;
            @memcpy(&bytes, pl.buf.contents()[pl.off .. pl.off + 4]);
            return @bitCast(bytes);
        }
        var path_buf: [1024]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[info.file] });
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        var bytes: [4]u8 = undefined;
        _ = try f.readPositionalAll(io, &bytes, info.start);
        return @bitCast(bytes);
    }

    fn loadGenericFp4(a: Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, layer: u32, map: *mapped.Map, fp4_mode: Fp4Mode, dims: RuntimeModelDims) !RoutedLayer {
        var name_buf: [256]u8 = undefined;
        const E = dims.experts;
        const exp_ptrs = try a.alloc(Fp4ExpertPtrs, E);
        defer a.free(exp_ptrs);

        // First pass: check if any tensors need arena copy (alignment < 16); collect mapped placements
        const CopyItem = struct { info: host.pack.Info, off: usize };
        var copies: std.ArrayList(CopyItem) = .empty;
        defer copies.deinit(a);
        var arena_bytes: usize = 0;

        var out: RoutedLayer = .{
            .layer = layer,
            .arena = undefined,
            .table = undefined,
        };
        const PlaceSlot = struct { buf: ?mtl.Buffer, off: usize };
        const slots = try a.alloc([6]PlaceSlot, E);
        defer a.free(slots);

        for (0..E) |ei| {
            const e: u32 = @intCast(ei);
            const g_w = if (dims.no_gate) null else lookupExpertTensor(pack, layer, e, 0, "weight", &name_buf);
            const g_s = if (dims.no_gate) null else lookupExpertTensor(pack, layer, e, 0, "weight_scale", &name_buf);
            if (!dims.no_gate and (g_w == null or g_s == null)) return error.MissingExpertTensor;
            const infos = [6]?host.pack.Info{
                g_w,
                g_s,
                lookupExpertTensor(pack, layer, e, 1, "weight", &name_buf) orelse return error.MissingExpertTensor,
                lookupExpertTensor(pack, layer, e, 1, "weight_scale", &name_buf) orelse return error.MissingExpertTensor,
                lookupExpertTensor(pack, layer, e, 2, "weight", &name_buf) orelse return error.MissingExpertTensor,
                lookupExpertTensor(pack, layer, e, 2, "weight_scale", &name_buf) orelse return error.MissingExpertTensor,
            };
            for (infos, 0..) |opt_info, si| {
                const info = opt_info orelse {
                    slots[ei][si] = .{ .buf = null, .off = std.math.maxInt(usize) };
                    continue;
                };
                const al: u32 = if (si % 2 == 0) 8 else 2;
                if (try map.place(info, al)) |pl| {
                    slots[ei][si] = .{ .buf = pl.buf, .off = pl.off };
                    out.addBacking(pl.buf);
                } else {
                    const aligned = align256(arena_bytes);
                    try copies.append(a, .{ .info = info, .off = aligned });
                    slots[ei][si] = .{ .buf = null, .off = aligned };
                    arena_bytes = aligned + info.nbytes;
                }
            }
            var s2_g: f32 = 1.0;
            var s2_u: f32 = 1.0;
            var s2_d: f32 = 1.0;
            if (fp4_mode == .nvfp4) {
                if (!dims.no_gate) {
                    if (lookupExpertTensor(pack, layer, e, 0, "weight_scale_2", &name_buf)) |s2_info| {
                        s2_g = try readScalarF32(io, pack, map, s2_info);
                    }
                }
                if (lookupExpertTensor(pack, layer, e, 1, "weight_scale_2", &name_buf)) |s2_info| {
                    s2_u = try readScalarF32(io, pack, map, s2_info);
                }
                if (lookupExpertTensor(pack, layer, e, 2, "weight_scale_2", &name_buf)) |s2_info| {
                    s2_d = try readScalarF32(io, pack, map, s2_info);
                }
            }
            exp_ptrs[ei] = .{
                .wg = 0,
                .sg = 0,
                .wu = 0,
                .su = 0,
                .wd = 0,
                .sd = 0,
                .s2_g = s2_g,
                .s2_u = s2_u,
                .s2_d = s2_d,
            };
        }

        const arena = try device.buffer(@max(arena_bytes, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        if (copies.items.len > 0) {
            var path_buf: [1024]u8 = undefined;
            for (copies.items) |it| {
                const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[it.info.file] });
                const f = try std.Io.Dir.cwd().openFile(io, path, .{});
                defer f.close(io);
                _ = try f.readPositionalAll(io, arena.contents()[it.off .. it.off + it.info.nbytes], it.info.start);
            }
        }
        const table = try device.buffer(256, mtl.ResourceOptions.shared);
        errdefer table.deinit();
        const ptrs_buf = try device.buffer(@as(usize, E) * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
        errdefer ptrs_buf.deinit();
        const dst_ptrs = ptrs_buf.slice(Fp4ExpertPtrs, E);
        for (0..E) |ei| {
            var ep = exp_ptrs[ei];
            ep.wg = if (slots[ei][0].off == std.math.maxInt(usize)) 0 else (slots[ei][0].buf orelse arena).gpuAddress() + slots[ei][0].off;
            ep.sg = if (slots[ei][1].off == std.math.maxInt(usize)) 0 else (slots[ei][1].buf orelse arena).gpuAddress() + slots[ei][1].off;
            ep.wu = (slots[ei][2].buf orelse arena).gpuAddress() + slots[ei][2].off;
            ep.su = (slots[ei][3].buf orelse arena).gpuAddress() + slots[ei][3].off;
            ep.wd = (slots[ei][4].buf orelse arena).gpuAddress() + slots[ei][4].off;
            ep.sd = (slots[ei][5].buf orelse arena).gpuAddress() + slots[ei][5].off;
            dst_ptrs[ei] = ep;
        }
        out.arena = arena;
        out.table = table;
        out.ptrs = ptrs_buf;
        out.addBacking(arena);
        out.addBacking(ptrs_buf);
        return out;
    }

    fn isContiguousPlaces(ptrs: []const [6]weights.Place, arena: mtl.Buffer, comptime idx: usize, stride: usize) ?struct { buf: mtl.Buffer, off: usize } {
        if (ptrs.len == 0) return null;
        const b0 = ptrs[0][idx].buf orelse arena;
        const off0 = ptrs[0][idx].off;
        for (ptrs, 0..) |p, e| {
            const b = p[idx].buf orelse arena;
            if (b.id != b0.id) return null;
            if (p[idx].off != off0 + e * stride) return null;
        }
        return .{ .buf = b0, .off = off0 };
    }

    fn detectContiguous(ptrs: []const [6]weights.Place, arena: mtl.Buffer, fp4_mode: Fp4Mode, dims: RuntimeModelDims) ?ContiguousMxfp4 {
        const scale_group: usize = if (fp4_mode == .nvfp4) 16 else 32;
        const gu_w_stride: usize = @as(usize, dims.inter) * (dims.hidden / 2);
        const gu_s_stride: usize = @as(usize, dims.inter) * (dims.hidden / scale_group);
        const dn_w_stride: usize = @as(usize, dims.hidden) * (dims.inter / 2);
        const dn_s_stride: usize = @as(usize, dims.hidden) * (dims.inter / scale_group);
        const wg = isContiguousPlaces(ptrs, arena, 0, gu_w_stride) orelse return null;
        const sg = isContiguousPlaces(ptrs, arena, 1, gu_s_stride) orelse return null;
        const wu = isContiguousPlaces(ptrs, arena, 2, gu_w_stride) orelse return null;
        const su = isContiguousPlaces(ptrs, arena, 3, gu_s_stride) orelse return null;
        const wd = isContiguousPlaces(ptrs, arena, 4, dn_w_stride) orelse return null;
        const sd = isContiguousPlaces(ptrs, arena, 5, dn_s_stride) orelse return null;
        return .{
            .wg_buf = wg.buf,
            .wg_off = wg.off,
            .sg_buf = sg.buf,
            .sg_off = sg.off,
            .wu_buf = wu.buf,
            .wu_off = wu.off,
            .su_buf = su.buf,
            .su_off = su.off,
            .wd_buf = wd.buf,
            .wd_off = wd.off,
            .sd_buf = sd.buf,
            .sd_off = sd.off,
        };
    }

    fn load(a: Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*mapped.Map, fp4_mode: Fp4Mode, dims: RuntimeModelDims, ep: EpPartition) !RoutedLayer {
        var loader: weights.Loader = .{ .a = a, .pack = pack, .map = map };
        defer loader.items.deinit(a);
        var block_buf: [32]u8 = undefined;
        const block = try names.blockPrefix(c, layer, &block_buf);
        const ptrs = try a.alloc([6]weights.Place, dims.experts);
        defer a.free(ptrs);
        for (ptrs, 0..) |*p, e| {
            if (!ep.ownsExpert(@intCast(e))) {
                p.* = @splat(.{ .buf = null, .off = 0 });
                continue;
            }
            const w1 = try loader.mxfp4(block, @intCast(e), .w1, c);
            const w3 = try loader.mxfp4(block, @intCast(e), .w3, c);
            const w2 = try loader.mxfp4(block, @intCast(e), .w2, c);
            p.* = .{ w1[0], w1[1], w3[0], w3[1], w2[0], w2[1] };
        }
        const arena = try device.buffer(@max(loader.size, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        if (loader.size > 0) try loader.fill(io, arena.contents()[0..loader.size]);
        const table = try device.buffer(@as(usize, dims.experts) * @sizeOf(ex.ExpertPtrs), mtl.ResourceOptions.shared);
        errdefer table.deinit();
        for (table.slice(ex.ExpertPtrs, dims.experts), ptrs, 0..) |*t, p, e| {
            if (!ep.ownsExpert(@intCast(e))) {
                t.* = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
                continue;
            }
            t.* = .{
                .w1p = (p[0].buf orelse arena).gpuAddress() + p[0].off,
                .w1s = (p[1].buf orelse arena).gpuAddress() + p[1].off,
                .w3p = (p[2].buf orelse arena).gpuAddress() + p[2].off,
                .w3s = (p[3].buf orelse arena).gpuAddress() + p[3].off,
                .w2p = (p[4].buf orelse arena).gpuAddress() + p[4].off,
                .w2s = (p[5].buf orelse arena).gpuAddress() + p[5].off,
            };
        }
        var out: RoutedLayer = .{
            .layer = layer,
            .arena = arena,
            .table = table,
            .contig = if (ep.world == 1) detectContiguous(ptrs, arena, fp4_mode, dims) else null,
        };
        out.back[0] = arena;
        @memcpy(out.back[1 .. 1 + loader.nback], loader.back[0..loader.nback]);
        out.nback = loader.nback + 1;
        return out;
    }
};

// ============================================================================
// Preallocated Decode Microbatch Arena (up to 128 rows) & Prefill Arena (up to 2688 rows)
// ============================================================================
const DecodeArena = struct {
    buf: mtl.Buffer,
    x: ex.Ref,
    y: ex.Ref,
    y_f32: ex.Ref,
    ids: ex.Ref,
    wts: ex.Ref,
    ones: ex.Ref,
    xq: ex.Ref,
    xqs: ex.Ref,
    slots: ex.Ref,
    nslots: ex.Ref,
    pairs: ex.Ref,
    where: ex.Ref,
    act: ex.Ref,
    eout: ex.Ref,
    // Lock-free per-MB single-pass NAX (xmma) scratch (~5.2 MiB per MB)
    xtiles: ex.Ref,
    xcodes: ex.Ref,
    xscales: ex.Ref,
    xdq: ex.Ref,
    // Per-MB grouped-by-expert decode staging (~24 KiB per MB)
    grp_tiles: ex.Ref,
    grp_slots: ex.Ref,
    total_bytes: usize,

    fn init(device: mtl.Device, dims: RuntimeModelDims, ep_world: u32) !DecodeArena {
        const call: ex.Call = .{ .rows = MAX_DECODE_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts, .topk = dims.topk };
        const eb = ex.bytes(call);
        const xmb = xm.bytes(.{ .rows = MAX_DECODE_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts }, true);
        const npairs: usize = @as(usize, MAX_DECODE_ROWS) * dims.topk;
        const max_grp_tiles: usize = npairs + dims.experts;

        var off: usize = 0;
        const x_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const y_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const y_f32_off = off;
        if (ep_world > 1) {
            off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 4);
        }
        const ids_off = off;
        off = align256(off + npairs * 4);
        const wts_off = off;
        off = align256(off + npairs * 4);
        const ones_off = off;
        off = align256(off + npairs * 4);
        const xq_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const xqs_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * (dims.hidden / 32) * 4);
        const slots_off = off;
        off = align256(off + eb[0]);
        const nslots_off = off;
        off = align256(off + @max(eb[1], 64));
        const pairs_off = off;
        off = align256(off + eb[2]);
        const where_off = off;
        off = align256(off + eb[3]);
        const act_off = off;
        off = align256(off + @max(@max(eb[4], xmb[3]), npairs * dims.inter * 2));
        const eout_off = off;
        off = align256(off + @max(@max(eb[5], xmb[4]), npairs * dims.hidden * 2));
        const xtiles_off = off;
        off = align256(off + xmb[0]);
        const xcodes_off = off;
        off = align256(off + xmb[1]);
        const xscales_off = off;
        off = align256(off + xmb[2]);
        const xdq_off = off;
        off = align256(off + xmb[5]);
        const grp_tiles_off = off;
        off = align256(off + max_grp_tiles * @sizeOf(GroupedTile));
        const grp_slots_off = off;
        off = align256(off + npairs * 4);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const ones_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ones_off));
        for (0..npairs) |i| ones_ptr[i] = 1.0;

        return .{
            .buf = buf,
            .x = .{ .buf = buf, .off = x_off },
            .y = .{ .buf = buf, .off = y_off },
            .y_f32 = .{ .buf = buf, .off = y_f32_off },
            .ids = .{ .buf = buf, .off = ids_off },
            .wts = .{ .buf = buf, .off = wts_off },
            .ones = .{ .buf = buf, .off = ones_off },
            .xq = .{ .buf = buf, .off = xq_off },
            .xqs = .{ .buf = buf, .off = xqs_off },
            .slots = .{ .buf = buf, .off = slots_off },
            .nslots = .{ .buf = buf, .off = nslots_off },
            .pairs = .{ .buf = buf, .off = pairs_off },
            .where = .{ .buf = buf, .off = where_off },
            .act = .{ .buf = buf, .off = act_off },
            .eout = .{ .buf = buf, .off = eout_off },
            .xtiles = .{ .buf = buf, .off = xtiles_off },
            .xcodes = .{ .buf = buf, .off = xcodes_off },
            .xscales = .{ .buf = buf, .off = xscales_off },
            .xdq = .{ .buf = buf, .off = xdq_off },
            .grp_tiles = .{ .buf = buf, .off = grp_tiles_off },
            .grp_slots = .{ .buf = buf, .off = grp_slots_off },
            .total_bytes = off,
        };
    }

    fn deinit(a: *DecodeArena) void {
        a.buf.deinit();
    }
};

const PrefillArena = struct {
    buf: mtl.Buffer,
    // Dual zero-copy I/O banks (bank[0..1]) so nc=2 raw 10GbE sockets overlap TCP readv/writev 100% with GPU!
    x: [2]ex.Ref,
    y: [2]ex.Ref,
    y_f32: [2]ex.Ref,
    ids: [2]ex.Ref,
    wts: [2]ex.Ref,
    // FP8 E4M3FN prefill wire staging banks (n_rows >= 33 only!)
    fp8_in_scales: [2]ex.Ref,
    fp8_in_data: [2]ex.Ref,
    fp8_out_scales: [2]ex.Ref,
    fp8_out_data: [2]ex.Ref,
    // Grouped-by-expert Metal 4 prefill staging
    grp_tiles: ex.Ref,
    grp_slots: ex.Ref,
    ts_ones: ex.Ref,
    ones: ex.Ref,
    slots: ex.Ref,
    nslots: ex.Ref,
    pairs: ex.Ref,
    where: ex.Ref,
    xtiles: ex.Ref,
    xcodes: ex.Ref,
    xscales: ex.Ref,
    act: ex.Ref,
    eout: ex.Ref,
    xdq: ex.Ref,
    total_bytes: usize,

    fn init(device: mtl.Device, dims: RuntimeModelDims, ep_world: u32) !PrefillArena {
        const xmb = xm.bytes(.{ .rows = MAX_PREFILL_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts }, true);
        const npairs: usize = @as(usize, MAX_PREFILL_ROWS) * dims.topk;
        const max_grp_tiles: usize = npairs + dims.experts;

        var off: usize = 0;
        var x_off: [2]usize = undefined;
        var y_off: [2]usize = undefined;
        var y_f32_off: [2]usize = undefined;
        var ids_off: [2]usize = undefined;
        var wts_off: [2]usize = undefined;
        var fp8_is_off: [2]usize = undefined;
        var fp8_id_off: [2]usize = undefined;
        var fp8_os_off: [2]usize = undefined;
        var fp8_od_off: [2]usize = undefined;
        for (0..2) |bk| {
            x_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 2);
            y_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 2);
            y_f32_off[bk] = off;
            if (ep_world > 1) {
                off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 4);
            }
            ids_off[bk] = off;
            off = align256(off + npairs * 4);
            wts_off[bk] = off;
            off = align256(off + npairs * 4);
            fp8_is_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * 4);
            fp8_id_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
            fp8_os_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * 4);
            fp8_od_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
        }
        const grp_tiles_off = off;
        off = align256(off + max_grp_tiles * @sizeOf(GroupedTile));
        const grp_slots_off = off;
        off = align256(off + npairs * 4);
        const ts_ones_off = off;
        off = align256(off + @as(usize, dims.experts) * 4);
        const ones_off = off;
        off = align256(off + npairs * 4);
        const slots_off = off;
        off = align256(off + 12 * npairs);
        const nslots_off = off;
        off = align256(off + 64);
        const pairs_off = off;
        off = align256(off + 4 * npairs);
        const where_off = off;
        off = align256(off + 4 * npairs);
        const xtiles_off = off;
        off = align256(off + xmb[0]);
        const xcodes_off = off;
        off = align256(off + xmb[1]);
        const xscales_off = off;
        off = align256(off + xmb[2]);
        const act_off = off;
        off = align256(off + @max(xmb[3], npairs * dims.inter * 2));
        const eout_off = off;
        off = align256(off + @max(xmb[4], npairs * dims.hidden * 2));
        const xdq_off = off;
        off = align256(off + xmb[5]);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const ones_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ones_off));
        for (0..npairs) |i| ones_ptr[i] = 1.0;
        const ts_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ts_ones_off));
        for (0..dims.experts) |i| ts_ptr[i] = 1.0;

        return .{
            .buf = buf,
            .x = .{ .{ .buf = buf, .off = x_off[0] }, .{ .buf = buf, .off = x_off[1] } },
            .y = .{ .{ .buf = buf, .off = y_off[0] }, .{ .buf = buf, .off = y_off[1] } },
            .y_f32 = .{ .{ .buf = buf, .off = y_f32_off[0] }, .{ .buf = buf, .off = y_f32_off[1] } },
            .ids = .{ .{ .buf = buf, .off = ids_off[0] }, .{ .buf = buf, .off = ids_off[1] } },
            .wts = .{ .{ .buf = buf, .off = wts_off[0] }, .{ .buf = buf, .off = wts_off[1] } },
            .fp8_in_scales = .{ .{ .buf = buf, .off = fp8_is_off[0] }, .{ .buf = buf, .off = fp8_is_off[1] } },
            .fp8_in_data = .{ .{ .buf = buf, .off = fp8_id_off[0] }, .{ .buf = buf, .off = fp8_id_off[1] } },
            .fp8_out_scales = .{ .{ .buf = buf, .off = fp8_os_off[0] }, .{ .buf = buf, .off = fp8_os_off[1] } },
            .fp8_out_data = .{ .{ .buf = buf, .off = fp8_od_off[0] }, .{ .buf = buf, .off = fp8_od_off[1] } },
            .grp_tiles = .{ .buf = buf, .off = grp_tiles_off },
            .grp_slots = .{ .buf = buf, .off = grp_slots_off },
            .ts_ones = .{ .buf = buf, .off = ts_ones_off },
            .ones = .{ .buf = buf, .off = ones_off },
            .slots = .{ .buf = buf, .off = slots_off },
            .nslots = .{ .buf = buf, .off = nslots_off },
            .pairs = .{ .buf = buf, .off = pairs_off },
            .where = .{ .buf = buf, .off = where_off },
            .xtiles = .{ .buf = buf, .off = xtiles_off },
            .xcodes = .{ .buf = buf, .off = xcodes_off },
            .xscales = .{ .buf = buf, .off = xscales_off },
            .act = .{ .buf = buf, .off = act_off },
            .eout = .{ .buf = buf, .off = eout_off },
            .xdq = .{ .buf = buf, .off = xdq_off },
            .total_bytes = off,
        };
    }

    fn deinit(a: *PrefillArena) void {
        a.buf.deinit();
    }
};

// ============================================================================
// Lossless BF16 Byte-Shuffle + Zstd Decompress / Zlib Compress Helpers
// ============================================================================
inline fn unshuffleBf16(hi: []const u8, lo: []const u8, dst_bytes: []u8) void {
    const n = hi.len;
    const V = @Vector(16, u8);
    const mask_lo: [16]i32 = .{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
    const mask_hi: [16]i32 = .{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 };
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const lo_v: V = lo[i..][0..16].*;
        const hi_v: V = hi[i..][0..16].*;
        dst_bytes[2 * i ..][0..16].* = @shuffle(u8, lo_v, hi_v, mask_lo);
        dst_bytes[2 * i + 16 ..][0..16].* = @shuffle(u8, lo_v, hi_v, mask_hi);
    }
    const dst_u16: [*]align(1) u16 = @ptrCast(dst_bytes.ptr);
    while (i < n) : (i += 1) {
        dst_u16[i] = (@as(u16, hi[i]) << 8) | @as(u16, lo[i]);
    }
}

inline fn shuffleBf16(src_bytes: []const u8, hi: []u8, lo: []u8) void {
    const n = hi.len;
    const V = @Vector(16, u8);
    const mask_lo: [16]i32 = .{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
    const mask_hi: [16]i32 = .{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a: V = src_bytes[2 * i ..][0..16].*;
        const b: V = src_bytes[2 * i + 16 ..][0..16].*;
        lo[i..][0..16].* = @shuffle(u8, a, b, mask_lo);
        hi[i..][0..16].* = @shuffle(u8, a, b, mask_hi);
    }
    const src_u16: [*]align(1) const u16 = @ptrCast(src_bytes.ptr);
    while (i < n) : (i += 1) {
        const v = src_u16[i];
        hi[i] = @truncate(v >> 8);
        lo[i] = @truncate(v & 0xFF);
    }
}

fn zstdDecodeInto(compressed: []const u8, dst_buf: []u8, expected_raw: usize) ![]const u8 {
    return wire_safety.zstdDecodeIntoBounded(compressed, dst_buf, expected_raw);
}

const DecompTask = struct {
    comp: []const u8,
    scratch: []u8,
    raw_bytes: usize,
    row_offset: u32,
    row_count: u32,
    hidden: u32,
    dst: [*]u8,
    failed: bool = false,

    fn run(self: *DecompTask) void {
        const raw = zstdDecodeInto(self.comp, self.scratch, self.raw_bytes) catch {
            self.failed = true;
            return;
        };
        const bf_cnt = @as(usize, self.row_count) * self.hidden;
        const dst_off = @as(usize, self.row_offset) * self.hidden * 2;
        unshuffleBf16(raw[0..bf_cnt], raw[bf_cnt .. 2 * bf_cnt], self.dst[dst_off .. dst_off + bf_cnt * 2]);
    }
};

const CompTask = struct {
    zlib: ZlibApi,
    src: [*]const u8,
    shuf: []u8,
    out: []u8,
    row_offset: u32,
    row_count: u32,
    hidden: u32,
    comp_len: usize = 0,
    failed: bool = false,

    fn run(self: *CompTask) void {
        const bf_cnt = @as(usize, self.row_count) * self.hidden;
        const raw_b = bf_cnt * 2;
        const src_off = @as(usize, self.row_offset) * raw_b / self.row_count;
        shuffleBf16(self.src[src_off .. src_off + raw_b], self.shuf[0..bf_cnt], self.shuf[bf_cnt .. 2 * bf_cnt]);
        var dst_len: c_ulong = @intCast(self.out.len);
        const rc = self.zlib.compress2.?(self.out.ptr, &dst_len, self.shuf.ptr, @intCast(raw_b), 1);
        if (rc != 0) {
            self.failed = true;
            return;
        }
        self.comp_len = @intCast(dst_len);
    }
};

// ============================================================================
// Worker State
// ============================================================================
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
    grp_gu_pipe: mtl.Pipeline,
    grp_dn_pipe: mtl.Pipeline,
    grp_comb_pipe: mtl.Pipeline,
    ptrs_grp_gu_pipe: mtl.Pipeline,
    ptrs_grp_dn_pipe: mtl.Pipeline,
    mma_pf_gu_pipe: mtl.Pipeline,
    mma_pf_dn_pipe: mtl.Pipeline,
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
    keephot_iters: u32 = 512,
    keephot_period_us: u32 = 50,
    keephot_min_gap_us: u32 = 1100,
    keephot_groups: u32 = 512,
    keephot_window_ns: u64 = 2_000_000_000,

    // Synchronization:
    // - `mb_mu[0..1]` serialize access to decode_arenas[0..1] (and per-MB queue when dual_queue=true!)
    // - `prefill_mu` serializes access to prefill_arena + xmma_cert.State
    // - `submit_mu[0..1]` serialize encode+commit per queue (zero cross-MB lock contention when dual_queue=true!)
    // - `stats_mu` protects telemetry + memory peak counters
    mb_mu: [2]std.Io.Mutex = .{ .init, .init },
    pf_bank_mu: [2]std.Io.Mutex = .{ .init, .init },
    prefill_mu: std.Io.Mutex = .init,
    submit_mu: [2]std.Io.Mutex = .{ .init, .init },
    stats_mu: std.Io.Mutex = .init,
    stop: std.atomic.Value(bool) = .init(false),
    active_conns: std.atomic.Value(u32) = .init(0),
    active_rpcs: std.atomic.Value(u32) = .init(0),
    last_rpc_ns: std.atomic.Value(u64) = .init(0),
    last_hw_gpu_us: [4]std.atomic.Value(u32) = .{ .init(0), .init(0), .init(0), .init(0) },
    last_dec_cmd: [2]?mtl.CommandBuffer = .{ null, null },
    last_dec_rows: [2]u32 = .{ 1, 1 },

    // Auth token (mandatory for non-loopback binds unless --unsafe-no-auth)
    auth_token: ?[]const u8 = null,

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

    // Preallocated host scratch buffers for prefill zstd decode / zlib encode (2 banks for mb=0/1 overlap!)
    decomp_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },
    comp_shuf_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },
    comp_out_bufs: [2][MAX_COMP_THREADS][]u8 = .{ @splat(&.{}), @splat(&.{}) },

    fn init(a: Allocator, io: std.Io, ckpt_dir: []const u8, start_layer: u32, simulate_256gb: bool, tuning_path: ?[]const u8, fp4_mode: Fp4Mode, ep_world: u32, ep_rank: u32) !*Worker {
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
        if (start_layer >= dims.num_layers) return error.InvalidStartLayer;
        const ep = try EpPartition.init(dims.experts, ep_world, ep_rank);
        if (ep.world > 1 and (cfg_opt == null or fp4_mode != .mxfp4)) {
            std.log.err("afd_moe_worker: --ep-world 2 currently requires DeepSeek-V4.1 MXFP4 checkpoint", .{});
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
        // True EP=2 per-rank memory sharding: when ep.world > 1, do NOT mmap/wire the full
        // unsharded 384-expert safetensors files into Metal residency (~138.3 GiB). Instead,
        // `RoutedLayer.load(..., map=null, ep)` reads ONLY this rank's owned expert half
        // (E=[0..192) on Rank 0, E=[192..384) on Rank 1) into per-layer arenas (~69.2 GiB/Mac),
        // staying 100% compatible with unsharded L20..L39 directories on disk!
        var map: ?mapped.Map = if (ep.world == 1) try mapped.Map.open(a, device, &pack) else null;
        errdefer if (map) |*m| m.deinit();

        const layers = try a.alloc(?RoutedLayer, dims.num_layers);
        @memset(layers, null);
        errdefer {
            for (layers) |*opt| if (opt.*) |*l| l.deinit();
            a.free(layers);
        }
        var use_generic_fp4 = (cfg_opt == null) or (fp4_mode == .nvfp4);
        var remote_mask: u128 = 0;
        var loaded_count: u32 = 0;
        var sharded_arena_bytes: u64 = 0;
        const map_ptr: ?*mapped.Map = if (map) |*m| m else null;
        for (start_layer..dims.num_layers) |li| {
            if (!dims.isMoeLayer(li)) continue;
            const layer_res = if (!use_generic_fp4) blk: {
                if (RoutedLayer.load(a, io, device, &pack, &cfg_opt.?, @intCast(li), map_ptr, fp4_mode, dims, ep)) |rl| {
                    break :blk rl;
                } else |_| {
                    if (ep.world > 1) return error.UnsupportedEpModel;
                    use_generic_fp4 = true;
                    break :blk try RoutedLayer.loadGenericFp4(a, io, device, &pack, @intCast(li), map_ptr.?, fp4_mode, dims);
                }
            } else blk: {
                if (ep.world > 1) return error.UnsupportedEpModel;
                break :blk try RoutedLayer.loadGenericFp4(a, io, device, &pack, @intCast(li), map_ptr.?, fp4_mode, dims);
            };
            sharded_arena_bytes += layer_res.arena.length();
            layers[li] = layer_res;
            if (li < 128) remote_mask |= (@as(u128, 1) << @intCast(li));
            loaded_count += 1;
        }
        if (loaded_count == 0) return error.NoRemoteMoeLayers;

        var decode_arenas: [2]DecodeArena = .{
            try DecodeArena.init(device, dims, ep.world),
            try DecodeArena.init(device, dims, ep.world),
        };
        errdefer {
            decode_arenas[0].deinit();
            decode_arenas[1].deinit();
        }
        var prefill_arena = try PrefillArena.init(device, dims, ep.world);
        errdefer prefill_arena.deinit();

        // Gather all buffers into one Metal residency set (<= 215 GiB under simulate_256gb)
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        if (map) |*m| try m.buffers(a, &bufs);
        for (layers[start_layer..]) |opt| if (opt) |l| {
            try bufs.appendSlice(a, &.{ l.arena, l.table });
            if (l.ptrs) |pb| try bufs.append(a, pb);
        };
        try bufs.appendSlice(a, &.{ decode_arenas[0].buf, decode_arenas[1].buf, prefill_arena.buf, keephot_buf });
        const env_limit_gib = envU32("TF_AFD_METAL_LIMIT_GIB", 0);
        const res_limit_gib = envU32("TF_AFD_RESIDENCY_LIMIT_GIB", 0);
        const eff_metal_limit: u64 = if (env_limit_gib > 0) @as(u64, env_limit_gib) * (1 << 30) else 215 * (1 << 30);
        const enforce_cap = simulate_256gb or (env_limit_gib > 0);
        const res_limit: ?u64 = if (res_limit_gib > 0)
            @as(u64, res_limit_gib) * (1 << 30)
        else if (enforce_cap)
            eff_metal_limit
        else
            null;
        const resident = try mtl.resident.Resident.holdUnder(a, io, device, q0, bufs.items, "afd routed experts", res_limit);
        if (dual_queue) {
            if (resident) |res| q1.addResidencySet(res.held.set);
        }

        const scratch_bytes: u64 = decode_arenas[0].total_bytes + decode_arenas[1].total_bytes + prefill_arena.total_bytes + 4096;

        var chip_slug_buf: [64]u8 = @splat(0);
        const host_chip_slug = TuningConfig.detectChipSlug(&chip_slug_buf);
        const pref_shape = fp4_mode.preferredShape(dims);
        const tuning = TuningConfig.load(a, tuning_path, fp4_mode.slug(), pref_shape);
        if (tuning.loaded and tuning.tableChipSlug().len > 0 and !std.mem.eql(u8, tuning.tableChipSlug(), host_chip_slug)) {
            std.log.warn(
                "afd_moe_worker: tuning table chip mismatch! host={s}, table={s} ({s})",
                .{ host_chip_slug, tuning.tableChipSlug(), tuning.sourcePath() },
            );
        }
        const raw_fp4_msl = if (fp4_mode == .nvfp4) NVFP4_TUNED_MSL else MXFP4_TUNED_MSL;
        const fp4_msl = try expandFp4Common(a, raw_fp4_msl);
        defer a.free(fp4_msl);
        const mxfp4_lib = try mtl.Library.fromSource(device, fp4_msl, mtl.CompileOptions.mlx());
        defer mxfp4_lib.deinit();
        const use_narrow_gu = (fp4_mode == .nvfp4) and dims.no_gate and (dims.hidden <= 2048);
        const gu_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_gate_up_glu" else "mxfp4_gate_up_glu";
        const dc_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_down_combine" else "mxfp4_down_combine";
        const grp_gu_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_gate_up_glu_grouped" else "mxfp4_gate_up_glu_grouped";
        const grp_dn_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_down_proj_grouped" else "mxfp4_down_proj_grouped";
        const ptrs_dec_gu_fn: [:0]const u8 = if (use_narrow_gu)
            "nvfp4_up_relu2_narrow_dec"
        else if (fp4_mode == .nvfp4)
            "nvfp4_gate_up_glu_ptrs_dec"
        else
            "mxfp4_gate_up_glu_ptrs_dec";
        const ptrs_dec_dc_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_down_combine_ptrs_dec" else "mxfp4_down_combine_ptrs_dec";
        const ptrs_grp_gu_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_gate_up_glu_ptrs_grouped" else "mxfp4_gate_up_glu_ptrs_grouped";
        const ptrs_grp_dn_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_down_proj_ptrs_grouped" else "mxfp4_down_proj_ptrs_grouped";
        const mma_pf_gu_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_gate_up_glu_mma_prefill" else "mxfp4_gate_up_glu_mma_prefill";
        const mma_pf_dn_fn: [:0]const u8 = if (fp4_mode == .nvfp4) "nvfp4_down_proj_mma_prefill" else "mxfp4_down_proj_mma_prefill";
        const has_gate_c: u32 = if (dims.no_gate) 0 else 1;
        const gu_act_mode: ?u32 = if (fp4_mode == .mxfp4) dims.act_mode else null;
        const gu_act_limit: ?f32 = if (fp4_mode == .mxfp4) dims.act_limit else null;
        var tuned_gu_pipes = try SpecializedTable.initWithConstsEx(device, mxfp4_lib, gu_fn, &tuning, false, null, gu_act_mode, gu_act_limit);
        errdefer tuned_gu_pipes.deinit();
        var tuned_dc_pipes = try SpecializedTable.init(device, mxfp4_lib, dc_fn, &tuning, true);
        errdefer tuned_dc_pipes.deinit();
        var ptrs_dec_gu_pipes = try SpecializedTable.initWithConsts(device, mxfp4_lib, ptrs_dec_gu_fn, &tuning, false, has_gate_c, dims.act_mode);
        errdefer ptrs_dec_gu_pipes.deinit();
        var ptrs_dec_dc_pipes = try SpecializedTable.initWithConsts(device, mxfp4_lib, ptrs_dec_dc_fn, &tuning, true, null, null);
        errdefer ptrs_dec_dc_pipes.deinit();
        const grp_gu_pipe = try mtl.Pipeline.init(device, mxfp4_lib, grp_gu_fn, false);
        errdefer grp_gu_pipe.deinit();
        const grp_dn_pipe = try mtl.Pipeline.init(device, mxfp4_lib, grp_dn_fn, false);
        errdefer grp_dn_pipe.deinit();
        const grp_comb_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "fp4_weighted_combine", false);
        errdefer grp_comb_pipe.deinit();
        const ptrs_grp_gu_pipe = try mtl.Pipeline.init(device, mxfp4_lib, ptrs_grp_gu_fn, false);
        errdefer ptrs_grp_gu_pipe.deinit();
        const ptrs_grp_dn_pipe = try mtl.Pipeline.init(device, mxfp4_lib, ptrs_grp_dn_fn, false);
        errdefer ptrs_grp_dn_pipe.deinit();
        const mma_pf_gu_pipe = try mtl.Pipeline.init(device, mxfp4_lib, mma_pf_gu_fn, false);
        errdefer mma_pf_gu_pipe.deinit();
        const mma_pf_dn_pipe = try mtl.Pipeline.init(device, mxfp4_lib, mma_pf_dn_fn, false);
        errdefer mma_pf_dn_pipe.deinit();
        const fp8_deq_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "afd_fp8_wire_dequant_rows", false);
        errdefer fp8_deq_pipe.deinit();
        const fp8_q_pipe = try mtl.Pipeline.init(device, mxfp4_lib, "afd_fp8_wire_quant_rows", false);
        errdefer fp8_q_pipe.deinit();

        const default_nax_min = tuning.nax_min_rows orelse (MAX_DECODE_ROWS + 1);
        const default_xmma_dec = if (use_generic_fp4 or fp4_mode == .nvfp4) false else (tuning.xmma_decode orelse true);
        const tuned_dec = envBool("TF_AFD_TUNED_DECODE", true);
        const grouped_pf = envBool("TF_AFD_GROUPED_PREFILL", use_generic_fp4 or fp4_mode == .nvfp4);
        const default_ptrs_grp_min: u32 = if (use_narrow_gu) 16 else 6;
        const ptrs_grp_min = envU32("TF_AFD_PTRS_GRP_MIN_ROWS", default_ptrs_grp_min);
        const mma_min_occ = envU32("TF_AFD_MMA_MIN_OCC", 12);
        const nax_min = envU32("TF_AFD_NAX_MIN_ROWS", default_nax_min);
        const xmma_dec = if (use_generic_fp4 or fp4_mode == .nvfp4) false else envBool("TF_AFD_XMMA_DECODE", default_xmma_dec);
        const xmma_pf = envBool("TF_AFD_XMMA_PREFILL", false);
        const kh_on = envBool("TF_AFD_KEEPHOT", true);
        const kh_iters = envU32("TF_AFD_KEEPHOT_ITERS", 512);
        const kh_period = envU32("TF_AFD_KEEPHOT_PERIOD_US", 50);
        const kh_min_gap = envU32("TF_AFD_KEEPHOT_MIN_GAP_US", 1100);
        const kh_groups = envU32("TF_AFD_KEEPHOT_GROUPS", 512);
        const kh_win_ms = envU32("TF_AFD_KEEPHOT_WINDOW_MS", 2000);

        const active_dec_gu: []const u8 = if (use_generic_fp4) ptrs_dec_gu_fn else gu_fn;
        const active_dec_dc: []const u8 = if (use_generic_fp4) ptrs_dec_dc_fn else dc_fn;
        const active_pf_k: []const u8 = if (use_generic_fp4) mma_pf_gu_fn else grp_gu_fn;
        const b1_gu = ptrs_dec_gu_pipes.select(1).cfg;
        const b1_dc = ptrs_dec_dc_pipes.select(1).cfg;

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

        w.* = .{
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
            .grp_gu_pipe = grp_gu_pipe,
            .grp_dn_pipe = grp_dn_pipe,
            .grp_comb_pipe = grp_comb_pipe,
            .ptrs_grp_gu_pipe = ptrs_grp_gu_pipe,
            .ptrs_grp_dn_pipe = ptrs_grp_dn_pipe,
            .mma_pf_gu_pipe = mma_pf_gu_pipe,
            .mma_pf_dn_pipe = mma_pf_dn_pipe,
            .fp8_deq_pipe = fp8_deq_pipe,
            .fp8_q_pipe = fp8_q_pipe,
            .dims = dims,
            .map = map,
            .layers = layers,
            .start_layer = start_layer,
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
            .simulate_256gb = enforce_cap,
            .metal_limit = eff_metal_limit,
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
            .ep = ep,
        };

        if (ep.world == 2 and ep.rank == 0) {
            for (0..2) |mb| {
                w.dec_peer_y_f32[mb] = try a.alloc(f32, @as(usize, MAX_DECODE_ROWS) * dims.hidden);
                @memset(w.dec_peer_y_f32[mb], 0.0);
            }
            w.pf_peer_y_f32 = try a.alloc(f32, @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
            @memset(w.pf_peer_y_f32, 0.0);
        }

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
        if (simulate_256gb and (cur_metal > w.metal_limit or phys.cur > w.phys_limit)) {
            std.log.err("afd_moe_worker: 256GB CAP EXCEEDED AT BOOT: metal={d:.2} GiB, phys={d:.2} GiB", .{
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
        return w;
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
        cmd.wait();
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
            if (w.grouped_prefill and w.ep.world == 1 and w.layers[fl] != null and (w.layers[fl].?.contig != null or w.layers[fl].?.ptrs != null)) {
                _ = try w.execPrefillGrouped(fl, 0, n_warm, false, false);
                _ = try w.execPrefillGrouped(fl, 0, n_warm, true, false);
            } else {
                _ = try w.execPrefillXmma(fl, 0, n_warm, f32_out);
            }
        }
        w.runKeepHotOnce();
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
    }

    fn recordPass(w: *Worker, before_metal: u64, n_rows: u32, gpu_us: u32, wall_us: u32) !void {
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
            if (w.simulate_256gb) return error.MidPassMetalAllocation;
            return;
        }
        const sample_phys = (call_idx & 63) == 0;
        w.stats_mu.unlock(w.io);

        var phys_cur: u64 = 0;
        if (sample_phys) {
            const phys = readPhys();
            phys_cur = phys.cur;
            w.stats_mu.lockUncancelable(w.io);
            if (phys.cur > w.phys_peak) w.phys_peak = phys.cur;
            if (phys.peak > w.phys_peak) w.phys_peak = phys.peak;
            w.stats_mu.unlock(w.io);
        }
        if (w.simulate_256gb and (after_metal > w.metal_limit or (sample_phys and phys_cur > w.phys_limit))) {
            w.stats_mu.lockUncancelable(w.io);
            w.reserve_overflows += 1;
            w.stats_mu.unlock(w.io);
            return error.Simulated256GbMemoryCapExceeded;
        }
    }

    inline fn queueIdx(w: *const Worker, mb: u32) usize {
        return if (w.dual_queue) @intCast(mb & 1) else 0;
    }

    /// Commit direct decode Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitDecodeDirect(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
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
        const cmd = w.queues[qi].commandBuffer();
        const e = cmd.compute(.concurrent);
        ex.use(e, layer.backing());
        ex.quant(&w.ex_pipes, e, ar.x, ar.xq, ar.xqs, call);
        exPlanRange(&w.ex_pipes, e, route, call, w.ep.first, w.ep.last);
        e.barrier();
        ex.upCoded(&w.ex_pipes, e, ar.xq, ar.xqs, table, route, ar.act, call);
        e.barrier();
        ex.down(&w.ex_pipes, e, ar.act, table, route, ar.eout, call);
        e.barrier();
        exCombineRange(&w.ex_pipes, e, ar.eout, route, ar.ones, y_ref, f32_out, call, w.ep.grp_start, w.ep.grp_count);
        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute decode routed MoE (`1..128` rows) on microbatch arena `mb` using exact direct kernels.
    fn execDecodeDirect(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = try w.commitDecodeDirect(layer_id, mb, n_rows, f32_out);
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return measureGpuUs(cmd, elapsed_us);
    }

    /// Commit NAX XMMA decode Metal command buffer asynchronously (caller owns objc autorelease pool).
    fn commitDecodeXmma(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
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
        const cmd = w.queues[qi].commandBuffer();
        const e = cmd.compute(.serial);
        ex.use(e, layer.backing());
        exPlanRange(&w.ex_pipes, e, route, dcall, w.ep.first, w.ep.last);
        xm.tiles(&w.xm_pipes, e, route, ar.xtiles);
        xm.quant(&w.xm_pipes, e, ar.x, ar.xcodes, ar.xscales, xcall);
        xm.up(&w.xm_pipes, e, ar.xcodes, ar.xscales, table, route, ar.xtiles, ar.act, xcall);
        xm.down(&w.xm_pipes, e, ar.act, ar.xdq, table, ar.xtiles, ar.eout, xcall);
        exCombineRange(&w.ex_pipes, e, ar.eout, route, ar.ones, y_ref, f32_out, dcall, w.ep.grp_start, w.ep.grp_count);
        e.end();
        cmd.commit();
        return cmd;
    }

    /// Execute decode routed MoE (`1..128` rows) on microbatch arena `mb` via single-pass bit-equal NAX (`xmma`).
    fn execDecodeXmma(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !u32 {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = try w.commitDecodeXmma(layer_id, mb, n_rows, f32_out);
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: decode xmma GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return measureGpuUs(cmd, elapsed_us);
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

        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[qi].lockUncancelable(w.io);
            defer w.submit_mu[qi].unlock(w.io);
            cmd = w.queues[qi].commandBuffer();
            const e = cmd.compute(.serial);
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
            if (gu.cfg.stage_x != 0) {
                e.setThreadgroupMemory(256 * 8, 0);
            }
            const gu_cols_per_tg = gu.cfg.sg_per_tg * gu.cfg.rps;
            const gu_gx = (w.dims.inter + gu_cols_per_tg - 1) / gu_cols_per_tg;
            e.dispatchGroups(
                mtl.Size.of(gu_gx, n_rows * w.dims.topk, 1),
                mtl.Size.of(gu.cfg.sg_per_tg * 32, 1, 1),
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
            if (dc.cfg.sg_per_tg > 1) {
                const raw_tg = @as(usize, w.dims.topk) * (dc.cfg.rps + 1) * @sizeOf(f32);
                e.setThreadgroupMemory((raw_tg + 15) & ~@as(usize, 15), 0);
            }
            const dc_gx = (w.dims.hidden + dc.cfg.rps - 1) / dc.cfg.rps;
            e.dispatchGroups(
                mtl.Size.of(dc_gx, n_rows, 1),
                mtl.Size.of(dc.cfg.sg_per_tg * 32, 1, 1),
            );

            e.end();
            cmd.commit();
        }
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: tuned decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        return measureGpuUs(cmd, elapsed_us);
    }

    fn execDecodePtrs(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool) !u32 {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        const ptrs_buf = layer.ptrs orelse return error.MissingPtrs;
        const ar = &w.decode_arenas[mb & 1];
        const q_idx: usize = w.queueIdx(mb);
        const use_grouped = n_rows >= w.ptrs_grp_min_rows;
        var n_tiles: u32 = 0;

        if (use_grouped) {
            const base = ar.buf.contents();
            const E: usize = w.dims.experts;
            const npairs: usize = @as(usize, n_rows) * w.dims.topk;
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
            const counts = w.dec_counts[mb & 1][0..E];
            const offsets = w.dec_offsets[mb & 1][0..E];
            const cursor = w.dec_cursor[mb & 1][0..E];
            @memset(counts, 0);
            for (0..npairs) |s| {
                const eid = ids_ptr[s];
                if (eid < E) counts[eid] += 1;
            }
            var cur: u32 = 0;
            const tiles_ptr: [*]GroupedTile = @ptrCast(@alignCast(base + ar.grp_tiles.off));
            const slots_ptr: [*]u32 = @ptrCast(@alignCast(base + ar.grp_slots.off));
            for (0..E) |e| {
                offsets[e] = cur;
                const c = counts[e];
                var off_e: u32 = 0;
                while (off_e < c) : (off_e += GRP_TILE_BM) {
                    const take = @min(GRP_TILE_BM, c - off_e);
                    tiles_ptr[n_tiles] = .{ .expert = @intCast(e), .offset = cur + off_e, .count = take };
                    n_tiles += 1;
                }
                cur += c;
            }
            @memcpy(cursor, offsets);
            for (0..npairs) |s| {
                const eid = ids_ptr[s];
                if (eid < E) {
                    const pos = cursor[eid];
                    slots_ptr[pos] = @intCast(s);
                    cursor[eid] = pos + 1;
                }
            }
        }

        const eff_scale_d: f32 = if (wts_prescaled) 1.0 else w.dims.routed_scale;
        const gargs: GroupedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = 0,
            .e_count = w.dims.experts,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .n_tiles = n_tiles,
            .act_mode = w.dims.act_mode,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
            .act_limit = w.dims.act_limit,
            .act_alpha = w.dims.swiglu_alpha,
        };
        const fargs: FusedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = 0,
            .e_count = w.dims.experts,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
        };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[q_idx].lockUncancelable(w.io);
            defer w.submit_mu[q_idx].unlock(w.io);
            // Non-blocking hardware GPU timestamp harvest of the previous completed commit on this queue
            // BEFORE commandBuffer() recycles the Metal 4 slot (zero sleep, zero socket-thread stall!).
            if (w.last_dec_cmd[q_idx]) |prev_cmd| {
                if (measureGpuUsImmediate(prev_cmd)) |hw_prev| {
                    w.last_hw_gpu_us[gpuBucket(w.last_dec_rows[q_idx])].store(hw_prev, .release);
                }
                w.last_dec_cmd[q_idx] = null;
            }
            cmd = w.queues[q_idx].commandBuffer();
            const e = cmd.compute(.serial);
            ex.use(e, layer.backing());

            if (use_grouped) {
                if (n_tiles > 0) {
                    e.setPipeline(w.ptrs_grp_gu_pipe);
                    e.setBuffer(ar.x.buf, ar.x.off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
                    e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
                    e.setBuffer(ar.act.buf, ar.act.off, 4);
                    e.setValue(gargs, 5);
                    e.dispatchGroups(mtl.Size.of((w.dims.inter + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));

                    e.setPipeline(w.ptrs_grp_dn_pipe);
                    e.setBuffer(ar.act.buf, ar.act.off, 0);
                    e.setBuffer(ptrs_buf, 0, 1);
                    e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
                    e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
                    e.setBuffer(ar.eout.buf, ar.eout.off, 4);
                    e.setValue(gargs, 5);
                    e.dispatchGroups(mtl.Size.of((w.dims.hidden + 7) / 8, n_tiles, 1), mtl.Size.of(128, 1, 1));
                }
                e.setPipeline(w.grp_comb_pipe);
                e.setBuffer(ar.eout.buf, ar.eout.off, 0);
                e.setBuffer(ar.ids.buf, ar.ids.off, 1);
                e.setBuffer(ar.wts.buf, ar.wts.off, 2);
                e.setBuffer(ar.y.buf, ar.y.off, 3);
                e.setValue(fargs, 4);
                e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));
            } else {
                const npairs: u32 = n_rows * w.dims.topk;
                const gu = w.ptrs_dec_gu_pipes.select(n_rows);
                const dc = w.ptrs_dec_dc_pipes.select(n_rows);

                e.setPipeline(gu.pipe);
                e.setBuffer(ar.x.buf, ar.x.off, 0);
                e.setBuffer(ptrs_buf, 0, 1);
                e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                e.setBuffer(ar.act.buf, ar.act.off, 3);
                e.setValue(gargs, 4);
                if (gu.cfg.stage_x != 0) {
                    e.setThreadgroupMemory(256 * 8, 0);
                }
                const gu_cols_per_tg = gu.cfg.sg_per_tg * gu.cfg.rps;
                const gu_gx = (w.dims.inter + gu_cols_per_tg - 1) / gu_cols_per_tg;
                e.dispatchGroups(
                    mtl.Size.of(gu_gx, npairs, 1),
                    mtl.Size.of(gu.cfg.sg_per_tg * 32, 1, 1),
                );

                e.setPipeline(dc.pipe);
                e.setBuffer(ar.act.buf, ar.act.off, 0);
                e.setBuffer(ptrs_buf, 0, 1);
                e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                e.setBuffer(ar.wts.buf, ar.wts.off, 3);
                e.setBuffer(ar.y.buf, ar.y.off, 4);
                e.setValue(gargs, 5);
                if (dc.cfg.sg_per_tg > 1) {
                    const raw_tg = @as(usize, w.dims.topk) * (dc.cfg.rps + 1) * @sizeOf(f32);
                    e.setThreadgroupMemory((raw_tg + 15) & ~@as(usize, 15), 0);
                }
                const dc_gx = (w.dims.hidden + dc.cfg.rps - 1) / dc.cfg.rps;
                e.dispatchGroups(
                    mtl.Size.of(dc_gx, n_rows, 1),
                    mtl.Size.of(dc.cfg.sg_per_tg * 32, 1, 1),
                );
            }

            e.end();
            cmd.commit();
            w.last_dec_cmd[q_idx] = cmd;
            w.last_dec_rows[q_idx] = n_rows;
        }
        const t0 = nowNs();
        cmd.wait();
        const elapsed_us: u32 = @intCast((nowNs() - t0) / 1000);
        if (cmd.status() == .@"error") {
            if (cmd.failure()) |msg| {
                std.log.err("afd_moe_worker: ptrs decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
            }
            return error.MetalCommandFailed;
        }
        if (measureGpuUsImmediate(cmd)) |hw| {
            w.last_hw_gpu_us[gpuBucket(n_rows)].store(hw, .release);
            return hw;
        }
        const cached = w.last_hw_gpu_us[gpuBucket(n_rows)].load(.acquire);
        return if (cached > 0) cached else elapsed_us;
    }

    fn execDecodeLocal(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool, f32_out: bool) !u32 {
        if (!f32_out) {
            if (w.layers[layer_id]) |layer| {
                if (layer.ptrs != null) {
                    return w.execDecodePtrs(layer_id, mb, n_rows, wts_prescaled);
                }
            }
        }
        if (w.xmma_decode and n_rows >= w.nax_min_rows) {
            return w.execDecodeXmma(layer_id, mb, n_rows, f32_out);
        }
        if (!f32_out and w.tuned_decode) {
            if (w.layers[layer_id]) |layer| {
                if (layer.contig != null) {
                    return w.execDecodeTuned(layer_id, mb, n_rows);
                }
            }
        }
        // Upstream TensorFold ex.check() caps direct decode kernels at rows <= 16;
        // route 17..128 rows through the NAX XMMA path instead.
        if (n_rows > 16) {
            return w.execDecodeXmma(layer_id, mb, n_rows, f32_out);
        }
        return w.execDecodeDirect(layer_id, mb, n_rows, f32_out);
    }

    fn commitDecodeLocalAsync(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, f32_out: bool) !mtl.CommandBuffer {
        if ((w.xmma_decode and n_rows >= w.nax_min_rows) or n_rows > 16) {
            return w.commitDecodeXmma(layer_id, mb, n_rows, f32_out);
        }
        return w.commitDecodeDirect(layer_id, mb, n_rows, f32_out);
    }

    /// Overlapped EP=2 decode on Rank 0:
    ///   1. Post non-blocking striped TB5 RDMA dispatch to Rank 1
    ///   2. Immediately commit local Metal 4 GPU (`E=[0, 192)` -> FP32 `y_f32`)
    ///   3. Drain RDMA TX + receive Rank 1 FP32 partial while local GPU computes
    ///   4. Wait local GPU + SIMD `bf16_rne(y0_f32 + y1_f32)` (0-ULP bit-exact!)
    fn execDecodeEp2(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool) !u32 {
        const fab = w.ep_fab orelse return error.RdmaNotConnected;
        const lane: u32 = mb & 1;
        const ar = &w.decode_arenas[lane];
        const base = ar.buf.contents();
        const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
        const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
        const has_remote = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.last, w.dims.experts);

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
        if (has_local) {
            local_cmd = w.commitDecodeLocalAsync(layer_id, mb, n_rows, true) catch |err| {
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

        var resp_hdr: ep_rdma.EpRespHdr = undefined;
        const peer_f32 = w.dec_peer_y_f32[lane];
        const rx_iovs = [2]ep_rdma.Tb5Iov{
            .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
            .{ .base = peer_f32.ptr, .len = total_elems * 4 },
        };
        var got_bytes: u32 = 0;
        if (fab.recvIov(lane, &rx_iovs, &got_bytes, false) != 0) {
            if (local_cmd) |c| c.wait();
            std.log.err("afd_moe_worker: EP=2 recvIov ({s}) decode L{d} lane={d} failed", .{ fab.transportName(), layer_id, lane });
            return error.RdmaRecvFailed;
        }
        const rdma_roundtrip_us: u32 = elapsedUsU32(t_rdma0);

        var local_gpu_us: u32 = 0;
        if (local_cmd) |cmd| {
            cmd.wait();
            const wait_us: u32 = elapsedUsU32(t_gpu0);
            if (cmd.status() == .@"error") {
                if (cmd.failure()) |msg| {
                    std.log.err("afd_moe_worker: EP=2 local decode GPU failure on L{d}: {s}", .{ layer_id, std.mem.span(msg) });
                }
                return error.MetalCommandFailed;
            }
            local_gpu_us = measureGpuUs(cmd, wait_us);
        }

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
        w.stats_mu.lockUncancelable(w.io);
        w.total_rdma_us += rdma_overhead_us;
        w.total_peer_gpu_us += resp_hdr.peer_gpu_us;
        w.ep_rpc_calls += 1;
        w.stats_mu.unlock(w.io);

        return @max(local_gpu_us, resp_hdr.peer_gpu_us);
    }

    fn execDecode(w: *Worker, layer_id: u32, mb: u32, n_rows: u32, wts_prescaled: bool) !u32 {
        if (w.ep.world == 2 and w.ep.rank == 0) {
            return w.execDecodeEp2(layer_id, mb, n_rows, wts_prescaled);
        }
        return w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, false);
    }

    /// Execute prefill routed MoE (`n_rows > 32`) via grouped-by-expert Metal 4 FP4 kernels
    /// with occupancy-gated MMA prefill dispatch (H5) and optional fused FP8 E4M3FN wire dequant/quant.
    fn execPrefillGrouped(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool) !u32 {
        const layer = &(w.layers[layer_id] orelse return error.InvalidLayer);
        if (layer.ptrs == null and layer.contig == null) return error.ContiguousRequired;
        const pa = &w.prefill_arena;
        const base = pa.buf.contents();
        const E: usize = w.dims.experts;
        const npairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));

        // O(npairs + E) host grouping by expert -> count active experts first so MMA prefill (BM=32)
        // is ONLY selected when average occupancy per active expert justifies BM=32 tile unpack (H5).
        const counts = w.pf_counts[0..E];
        const offsets = w.pf_offsets[0..E];
        const cursor = w.pf_cursor[0..E];
        @memset(counts, 0);
        var active_experts: usize = 0;
        for (0..npairs) |s| {
            const eid = ids_ptr[s];
            if (eid < E) {
                if (counts[eid] == 0) active_experts += 1;
                counts[eid] += 1;
            }
        }
        const use_mma_pf = (layer.ptrs != null) and
            (n_rows >= AFD_FP8_WIRE_MIN_ROWS) and
            (active_experts > 0) and
            (npairs >= active_experts * @as(usize, w.mma_min_occ));
        const tile_bm: u32 = if (use_mma_pf) MMA_TILE_BM else GRP_TILE_BM;

        var cur: u32 = 0;
        var n_tiles: u32 = 0;
        const tiles_ptr: [*]GroupedTile = @ptrCast(@alignCast(base + pa.grp_tiles.off));
        const slots_ptr: [*]u32 = @ptrCast(@alignCast(base + pa.grp_slots.off));
        for (0..E) |e| {
            offsets[e] = cur;
            const c = counts[e];
            var off_e: u32 = 0;
            while (off_e < c) : (off_e += tile_bm) {
                const take = @min(tile_bm, c - off_e);
                tiles_ptr[n_tiles] = .{ .expert = @intCast(e), .offset = cur + off_e, .count = take };
                n_tiles += 1;
            }
            cur += c;
        }
        @memcpy(cursor, offsets);
        for (0..npairs) |s| {
            const eid = ids_ptr[s];
            if (eid < E) {
                const pos = cursor[eid];
                slots_ptr[pos] = @intCast(s);
                cursor[eid] = pos + 1;
            }
        }

        const eff_scale_d: f32 = if (wts_prescaled) 1.0 else w.dims.routed_scale;
        const gargs: GroupedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = 0,
            .e_count = w.dims.experts,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .n_tiles = n_tiles,
            .act_mode = w.dims.act_mode,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
            .act_limit = w.dims.act_limit,
            .act_alpha = w.dims.swiglu_alpha,
        };
        const fargs: FusedArgs = .{
            .hidden = w.dims.hidden,
            .inter = w.dims.inter,
            .e_start = 0,
            .e_count = w.dims.experts,
            .topk = w.dims.topk,
            .n_rows = n_rows,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = eff_scale_d,
        };
        const fp8_dims: [2]u32 = .{ n_rows, w.dims.hidden };

        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var cmd: mtl.CommandBuffer = undefined;
        {
            w.submit_mu[0].lockUncancelable(w.io);
            defer w.submit_mu[0].unlock(w.io);
            cmd = w.queues[0].commandBuffer();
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
                if (layer.ptrs) |ptrs_buf| {
                    if (use_mma_pf) {
                        e.setPipeline(w.mma_pf_gu_pipe);
                        e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                        e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                        e.setBuffer(pa.act.buf, pa.act.off, 4);
                        e.setValue(gargs, 5);
                        e.dispatchGroups(mtl.Size.of((w.dims.inter + 31) / 32, n_tiles, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(w.mma_pf_dn_pipe);
                        e.setBuffer(pa.act.buf, pa.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                        e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                        e.setBuffer(pa.eout.buf, pa.eout.off, 4);
                        e.setValue(gargs, 5);
                        e.dispatchGroups(mtl.Size.of((w.dims.hidden + 31) / 32, n_tiles, 1), mtl.Size.of(128, 1, 1));
                    } else {
                        e.setPipeline(w.ptrs_grp_gu_pipe);
                        e.setBuffer(pa.x[bk].buf, pa.x[bk].off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                        e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                        e.setBuffer(pa.act.buf, pa.act.off, 4);
                        e.setValue(gargs, 5);
                        e.dispatchGroups(mtl.Size.of((w.dims.inter + 3) / 4, n_tiles, 1), mtl.Size.of(128, 1, 1));

                        e.setPipeline(w.ptrs_grp_dn_pipe);
                        e.setBuffer(pa.act.buf, pa.act.off, 0);
                        e.setBuffer(ptrs_buf, 0, 1);
                        e.setBuffer(pa.grp_tiles.buf, pa.grp_tiles.off, 2);
                        e.setBuffer(pa.grp_slots.buf, pa.grp_slots.off, 3);
                        e.setBuffer(pa.eout.buf, pa.eout.off, 4);
                        e.setValue(gargs, 5);
                        e.dispatchGroups(mtl.Size.of((w.dims.hidden + 7) / 8, n_tiles, 1), mtl.Size.of(128, 1, 1));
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

            // 3. Deterministic weighted topk combine -> y[bk]
            e.setPipeline(w.grp_comb_pipe);
            e.setBuffer(pa.eout.buf, pa.eout.off, 0);
            e.setBuffer(pa.ids[bk].buf, pa.ids[bk].off, 1);
            e.setBuffer(pa.wts[bk].buf, pa.wts[bk].off, 2);
            e.setBuffer(pa.y[bk].buf, pa.y[bk].off, 3);
            e.setValue(fargs, 4);
            e.dispatchGroups(mtl.Size.of((w.dims.hidden + 255) / 256, n_rows, 1), mtl.Size.of(256, 1, 1));

            if (fp8_wire) {
                e.setPipeline(w.fp8_q_pipe);
                e.setBuffer(pa.y[bk].buf, pa.y[bk].off, 0);
                e.setBuffer(pa.fp8_out_scales[bk].buf, pa.fp8_out_scales[bk].off, 1);
                e.setBuffer(pa.fp8_out_data[bk].buf, pa.fp8_out_data[bk].off, 2);
                e.setValue(fp8_dims, 3);
                e.dispatchGroups(mtl.Size.of(1, n_rows, 1), mtl.Size.of(256, 1, 1));
            }

            e.end();
            cmd.commit();
        }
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
            return w.execPrefillXmma(layer_id, bk, n_rows, false);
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
            local_cmd = w.commitPrefillXmma(layer_id, bk, n_rows, true) catch |err| {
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
            cmd.wait();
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

    fn execPrefill(w: *Worker, layer_id: u32, bk: usize, n_rows: u32, fp8_wire: bool, wts_prescaled: bool) !u32 {
        if (w.ep.world == 2 and w.ep.rank == 0) {
            if (fp8_wire) try w.runFp8WireDeq(bk, n_rows);
            const gpu_us = try w.execPrefillEp2(layer_id, bk, n_rows, wts_prescaled);
            if (fp8_wire) try w.runFp8WireQuant(bk, n_rows);
            return gpu_us;
        }
        if (w.grouped_prefill) {
            if (w.layers[layer_id]) |layer| {
                if (layer.ptrs != null or layer.contig != null) {
                    return w.execPrefillGrouped(layer_id, bk, n_rows, fp8_wire, wts_prescaled);
                }
            }
        }
        if (fp8_wire) try w.runFp8WireDeq(bk, n_rows);
        const gpu_us = try w.execPrefillXmma(layer_id, bk, n_rows, false);
        if (fp8_wire) try w.runFp8WireQuant(bk, n_rows);
        return gpu_us;
    }

    fn buildAfd3Health(w: *Worker) Afd3HealthResp {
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

    fn buildModelInfo(w: *const Worker) ModelInfoResp {
        var caps: u32 = AFD_CAP_FP8_WIRE | AFD_CAP_GROUPED_PREFILL | AFD_CAP_PINGPONG | AFD_CAP_WORKER_INFO;
        if (w.dual_10gbe_striped) caps |= AFD_CAP_DUAL_STRIPED;
        return .{
            .hidden_dim = w.dims.hidden,
            .inter_dim = w.dims.inter,
            .num_experts = w.dims.experts,
            .topk = w.dims.topk,
            .total_layers = w.dims.num_layers,
            .fp4_mode = @backingInt(w.fp4_mode),
            .cap_flags = caps,
            .wire_version = 2,
        };
    }

    fn buildWorkerInfoJson(w: *Worker, buf: []u8) []const u8 {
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
        const p1 = std.fmt.bufPrint(
            buf,
            "{{\"chip_slug\":\"{s}\",\"tuning_loaded\":{},\"tuning_path\":\"{s}\",\"tuning_chip_slug\":\"{s}\",\"tuning_shape\":\"{s}\",\"fp4_mode\":\"{s}\",\"decode_gu_kernel\":\"{s}\",\"decode_dc_kernel\":\"{s}\",\"decode_gu_b1\":{{\"sg\":{d},\"rps\":{d},\"k_unroll\":{d},\"stage_x\":{d}}},\"decode_dc_b1\":{{\"sg\":{d},\"rps\":{d},\"k_unroll\":{d}}},\"prefill_kernel\":\"{s}\",\"mma_min_occ\":{d},\"keephot_min_gap_us\":{d},\"num_remote_layers\":{d},\"remote_mask_lo\":{d},\"remote_mask_hi\":{d},\"hidden\":{d},\"inter\":{d},\"experts\":{d},\"topk\":{d},\"act_mode\":{d},\"routed_scale\":{d:.4},\"swiglu_alpha\":{d:.4}",
            .{
                host_chip,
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
        const p2 = std.fmt.bufPrint(
            buf[p1.len..],
            ",\"ep_world\":{d},\"ep_rank\":{d},\"ep_first\":{d},\"ep_last\":{d},\"ep_transport\":\"{s}\",\"link_topology\":\"{s}\",\"rdma_links\":{d},\"rdma_lanes\":{d},\"rdma_devs\":\"{s}\",\"ep_rpc_calls\":{d},\"rdma_avg_us\":{d:.2},\"peer_gpu_avg_us\":{d:.2}}}",
            .{
                w.ep.world,
                w.ep.rank,
                w.ep.first,
                w.ep.last,
                w.ep_transport_name,
                if (w.dual_10gbe_striped) "dual_10gbe_striped" else "single_10gbe",
                w.rdma_links,
                w.rdma_lanes,
                rdma_devs,
                ep_calls,
                rdma_avg_us,
                peer_gpu_avg_us,
            },
        ) catch return "{}";
        return buf[0 .. p1.len + p2.len];
    }

    fn buildHealth(w: *Worker) HealthResp {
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
            .metal_limit_bytes = w.metal_limit,
            .phys_cur_bytes = phys.cur,
            .phys_peak_bytes = w.phys_peak,
            .phys_limit_bytes = w.phys_limit,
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

    fn resetStats(w: *Worker) void {
        w.stats_mu.lockUncancelable(w.io);
        defer w.stats_mu.unlock(w.io);
        w.moe_calls = 0;
        w.moe_rows_total = 0;
        w.total_gpu_us = 0;
        w.total_wall_us = 0;
        w.total_rdma_us = 0;
        w.total_peer_gpu_us = 0;
        w.ep_rpc_calls = 0;
    }

    fn decompressZstdRows(w: *Worker, bank: u32, payload: []const u8, n_rows: u32, dst: [*]u8) !void {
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

    fn compressZlibRows(w: *Worker, bank: u32, src: [*]const u8, n_rows: u32, out_buf: *std.ArrayList(u8)) !bool {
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
            if (w.resident) |*res| {
                w.submit_mu[0].lockUncancelable(w.io);
                defer w.submit_mu[0].unlock(w.io);
                var t = res.target();
                mtl.keepalive.Target.tick(&t);
            }
        }
    }

    /// Idle-aware GPU clock-pinning loop: ONLY fires during inter-step RTX gaps (> 1.1 ms since last RPC,
    /// < keephot_window_ns) so it has ZERO interference with inter-layer RPCs (< 1 ms) while keeping M5 Ultra
    /// locked at peak P-state across 6-24 ms RTX L0..K-1 / DSpark gaps!
    fn keepHotLoop(w: *Worker) void {
        var ts_active = std.c.timespec{ .sec = 0, .nsec = @as(c_long, w.keephot_period_us) * 1000 };
        var ts_idle = std.c.timespec{ .sec = 0, .nsec = 5_000_000 }; // 5 ms sleep when server idle
        const min_gap_ns: u64 = @as(u64, w.keephot_min_gap_us) * 1000;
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
            if (w.active_rpcs.load(.acquire) == 0 and gap_ns >= min_gap_ns) {
                w.runKeepHotOnce();
            }
            _ = std.c.nanosleep(&ts_active, null);
        }
    }
};

// ============================================================================
// Security & ReleaseFast Bounds-Safety Helpers
// ============================================================================
fn constantTimeTokenEql(expected: []const u8, got: []const u8) bool {
    if (expected.len == 0 or expected.len != got.len) return false;
    var diff: u8 = 0;
    for (expected, got) |a, b| diff |= a ^ b;
    return diff == 0;
}

fn elapsedUsU32(start_ns: u64) u32 {
    const now = nowNs();
    const us = if (now > start_ns) (now - start_ns) / 1000 else 0;
    return @intCast(@min(us, std.math.maxInt(u32)));
}

// ============================================================================
// POSIX Socket Helpers (TCP only)
// ============================================================================
fn sendAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.send(fd, data.ptr + off, data.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

fn writev3All(fd: c_int, a: []const u8, b: []const u8, c_slice: []const u8) !void {
    var iov: [3]std.posix.iovec_const = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
    };
    var idx: usize = 0;
    while (idx < 3) {
        while (idx < 3 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 3) break;
        const n = std.c.writev(fd, @ptrCast(&iov[idx]), @intCast(3 - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
        }
        if (n == 0) return error.SocketClosed;
        var rem: usize = @intCast(n);
        while (idx < 3 and rem > 0) {
            if (rem >= iov[idx].len) {
                rem -= iov[idx].len;
                iov[idx].len = 0;
                idx += 1;
            } else {
                iov[idx].base += rem;
                iov[idx].len -= rem;
                rem = 0;
            }
        }
    }
}

fn writev4All(fd: c_int, a: []const u8, b: []const u8, c_slice: []const u8, d_slice: []const u8) !void {
    var iov: [4]std.posix.iovec_const = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
        .{ .base = d_slice.ptr, .len = d_slice.len },
    };
    var idx: usize = 0;
    while (idx < 4) {
        while (idx < 4 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 4) break;
        const n = std.c.writev(fd, @ptrCast(&iov[idx]), @intCast(4 - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
        }
        if (n == 0) return error.SocketClosed;
        var rem: usize = @intCast(n);
        while (idx < 4 and rem > 0) {
            if (rem >= iov[idx].len) {
                rem -= iov[idx].len;
                iov[idx].len = 0;
                idx += 1;
            } else {
                iov[idx].base += rem;
                iov[idx].len -= rem;
                rem = 0;
            }
        }
    }
}

fn recvAll(fd: c_int, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

fn readv3All(fd: c_int, a: []u8, b: []u8, c_slice: []u8) !void {
    var iov: [3]std.posix.iovec = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
    };
    var idx: usize = 0;
    while (idx < 3) {
        while (idx < 3 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 3) break;
        const n = readv(fd, @ptrCast(&iov[idx]), @intCast(3 - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        var rem: usize = @intCast(n);
        while (idx < 3 and rem > 0) {
            if (rem >= iov[idx].len) {
                rem -= iov[idx].len;
                iov[idx].len = 0;
                idx += 1;
            } else {
                iov[idx].base += rem;
                iov[idx].len -= rem;
                rem = 0;
            }
        }
    }
}

fn recvAllDeadline(fd: c_int, dst: []u8, deadline_ns: ?u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        if (deadline_ns) |dl| {
            if (nowNs() >= dl) return error.AuthDeadlineExceeded;
        }
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

fn recvHdrIdleAware(fd: c_int, dst: []u8, authed: bool, auth_deadline_ns: ?u64, stop: *const std.atomic.Value(bool)) !void {
    var off: usize = 0;
    while (off < dst.len) {
        if (!authed) {
            if (auth_deadline_ns) |dl| {
                if (nowNs() >= dl) return error.AuthDeadlineExceeded;
            }
        }
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            // Allow authenticated persistent connections to sit idle between prompts,
            // while enforcing hard SO_RCVTIMEO and absolute deadline on unauthenticated sockets.
            if (authed and off == 0 and err == @backingInt(std.c.E.AGAIN) and !stop.load(.acquire)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

fn handleTcpConn(w: *Worker, fd: c_int) void {
    defer {
        _ = std.c.close(fd);
        _ = w.active_conns.fetchSub(1, .acq_rel);
    }
    // H6: elevate RPC thread QoS to USER_INTERACTIVE to prevent macOS P-core scheduling jitter
    _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
    var bsz: c_int = 8 * 1024 * 1024;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int));
    var tv_auth: std.c.timeval = .{ .sec = 2, .usec = 0 };
    var tv_io: std.c.timeval = .{ .sec = 30, .usec = 0 };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_auth, @sizeOf(std.c.timeval));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv_io, @sizeOf(std.c.timeval));

    var rx_buf: std.ArrayList(u8) = .empty;
    defer rx_buf.deinit(w.a);
    var tx_comp: std.ArrayList(u8) = .empty;
    defer tx_comp.deinit(w.a);
    // Per-connection host staging for prefill so TCP recv+zstd & zlib+send overlap across sockets!
    var pf_ids_stage: std.ArrayList(u8) = .empty;
    defer pf_ids_stage.deinit(w.a);
    var pf_wts_stage: std.ArrayList(u8) = .empty;
    defer pf_wts_stage.deinit(w.a);
    var pf_x_stage: std.ArrayList(u8) = .empty;
    defer pf_x_stage.deinit(w.a);
    var pf_y_stage: std.ArrayList(u8) = .empty;
    defer pf_y_stage.deinit(w.a);

    var authed: bool = (w.auth_token == null);
    const auth_deadline_ns: ?u64 = if (authed) null else (nowNs() + 3 * std.time.ns_per_s);
    if (authed) {
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
    }

    while (!w.stop.load(.acquire)) {
        var hdr: WireHdr = undefined;
        recvHdrIdleAware(fd, std.mem.asBytes(&hdr), authed, auth_deadline_ns, &w.stop) catch break;
        if (hdr.magic != AFD_WIRE_MAGIC and hdr.magic != AFD3_WIRE_MAGIC) {
            std.log.err("afd_moe_worker: bad wire magic 0x{x}", .{hdr.magic});
            break;
        }
        const reply_magic = hdr.magic;

        if (hdr.op == AFD_OP_HELLO) {
            if (hdr.payload_len > AFD_HELLO_MAX_TOKEN_LEN) {
                std.log.err("afd_moe_worker: AFD_OP_HELLO token too long ({d}B)", .{hdr.payload_len});
                break;
            }
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAllDeadline(fd, rx_buf.items[0..hdr.payload_len], if (authed) null else auth_deadline_ns) catch break;
            }
            const got_tok = if (hdr.payload_len > 0) rx_buf.items[0..hdr.payload_len] else "";
            const ok = if (w.auth_token) |exp| constantTimeTokenEql(exp, got_tok) else true;
            const resp: HelloResp = .{
                .status = if (ok) AFD_STATUS_OK else AFD_STATUS_UNAUTHORIZED,
                .wire_version = 2,
            };
            const rh: WireHdr = .{
                .magic = reply_magic,
                .op = AFD_OP_HELLO,
                .flags = 0,
                .seq_id = hdr.seq_id,
                .payload_len = @sizeOf(HelloResp),
            };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&resp)) catch break;
            if (!ok) {
                std.log.warn("afd_moe_worker: rejected client with invalid AFD_OP_HELLO token", .{});
                break;
            }
            authed = true;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
            continue;
        }

        if (!authed) {
            std.log.warn("afd_moe_worker: rejected unauthenticated op={d} before AFD_OP_HELLO", .{hdr.op});
            const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
            sendAll(fd, std.mem.asBytes(&rh)) catch {};
            break;
        }

        if (hdr.op == AFD_OP_HEALTH) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            if (reply_magic == AFD3_WIRE_MAGIC) {
                const resp3 = w.buildAfd3Health();
                const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_HEALTH, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(Afd3HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp3)) catch break;
            } else {
                const resp = w.buildHealth();
                const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_HEALTH, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp)) catch break;
            }
        } else if (hdr.op == AFD_OP_PING) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_PING, .flags = 0, .seq_id = hdr.seq_id, .payload_len = hdr.payload_len };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            if (hdr.payload_len > 0) sendAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
        } else if (hdr.op == AFD_OP_RESET_STATS) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            w.resetStats();
            if (reply_magic == AFD3_WIRE_MAGIC) {
                const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_RESET_STATS, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
            } else {
                const resp = w.buildHealth();
                const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_RESET_STATS, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp)) catch break;
            }
        } else if (hdr.op == AFD_OP_MODEL_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            var info = w.buildModelInfo();
            if (w.auth_token != null) info.cap_flags |= AFD_CAP_AUTH_REQUIRED;
            const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_MODEL_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(ModelInfoResp) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&info)) catch break;
        } else if (hdr.op == AFD_OP_WORKER_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            var jbuf: [1536]u8 = undefined;
            const json_bytes = w.buildWorkerInfoJson(&jbuf);
            const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_WORKER_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @intCast(json_bytes.len) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, json_bytes) catch break;
        } else if (hdr.op == AFD_OP_MOE_REQ) {
            const is_dual_flag = (hdr.flags & AFD_FLAG_DUAL_STRIPED) != 0;
            if (w.dual_10gbe_striped) {
                if (w.ep.world != 2 or !is_dual_flag or (hdr.flags & AFD_FLAG_FP8_WIRE) != 0) {
                    std.log.err("afd_moe_worker: rejecting MOE_REQ in dual_10gbe_striped mode (rank={d}, flags=0x{x})", .{ w.ep.rank, hdr.flags });
                    const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
            } else {
                if (w.ep.world == 2 and w.ep.rank != 0) {
                    std.log.err("afd_moe_worker: rejecting AFD_OP_MOE_REQ on EP Rank {d} (connect coordinator to Rank 0)", .{w.ep.rank});
                    const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
                if (is_dual_flag) {
                    std.log.err("afd_moe_worker: rejecting AFD_FLAG_DUAL_STRIPED in single_10gbe mode", .{});
                    const rh: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
            }
            const wall_t0 = nowNs();
            _ = w.active_rpcs.fetchAdd(1, .acq_rel);
            defer {
                w.last_rpc_ns.store(nowNs(), .release);
                _ = w.active_rpcs.fetchSub(1, .acq_rel);
            }
            if (hdr.payload_len < @sizeOf(MoeReqMeta)) break;
            var meta: MoeReqMeta = undefined;
            recvAll(fd, std.mem.asBytes(&meta)) catch break;
            const rem_len: usize = hdr.payload_len - @sizeOf(MoeReqMeta);
            const n_rows = meta.n_rows;
            const layer_id: u32 = meta.layer_id;

            if (meta.mb_id >= 2 or layer_id >= w.layers.len or w.layers[layer_id] == null or n_rows == 0 or n_rows > MAX_PREFILL_ROWS) {
                std.log.err("afd_moe_worker: invalid MOE_REQ layer={d} mb={d} rows={d}", .{ layer_id, meta.mb_id, n_rows });
                break;
            }
            const mb: u32 = meta.mb_id;

            const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
            const ids_b: usize = n_pairs * 4;
            const wts_b: usize = ids_b;
            const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
            const x_raw_b: usize = total_elems * 2;
            const is_zstd = (hdr.flags & AFD_FLAG_ZSTD_SHUFFLE) != 0;
            const is_prefill_flag = (hdr.flags & AFD_FLAG_PREFILL) != 0;
            const is_fp8_wire = (hdr.flags & AFD_FLAG_FP8_WIRE) != 0;
            const wts_prescaled = (hdr.flags & AFD_FLAG_WTS_PRESCALED) != 0;
            if (is_fp8_wire and n_rows < AFD_FP8_WIRE_MIN_ROWS) {
                std.log.err("afd_moe_worker: AFD_FLAG_FP8_WIRE forbidden for decode n_rows={d} (< {d})", .{ n_rows, AFD_FP8_WIRE_MIN_ROWS });
                break;
            }
            if (rem_len < ids_b + wts_b) {
                std.log.err("afd_moe_worker: truncated MOE_REQ payload rem_len={d} < {d}", .{ rem_len, ids_b + wts_b });
                break;
            }
            if (w.dual_10gbe_striped) {
                // Enforce strict per-op row cap: decode (!AFD_FLAG_PREFILL) strictly <= MAX_DECODE_ROWS
                if (!is_prefill_flag and n_rows > MAX_DECODE_ROWS) {
                    std.log.err("afd_moe_worker: dual_10gbe_striped decode row cap exceeded rows={d} > {d}", .{ n_rows, MAX_DECODE_ROWS });
                    const rh_err: WireHdr = .{ .magic = reply_magic, .op = AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh_err)) catch {};
                    break;
                }
                const use_prefill_path = is_prefill_flag or (n_rows > MAX_DECODE_ROWS);
                const y_f32_b: usize = total_elems * 4;
                if (!use_prefill_path) {
                    w.mb_mu[mb].lockUncancelable(w.io);
                    defer w.mb_mu[mb].unlock(w.io);
                    const ar = &w.decode_arenas[mb];
                    const base = ar.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        readv3All(fd, base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + ar.x.off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        readv3All(fd, base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], base[ar.x.off .. ar.x.off + x_raw_b]) catch break;
                    }
                    const dec_ids: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
                    wire_safety.validateExpertIds(dec_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in dual_10gbe decode MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    const has_local = ep_rdma.hasOwnedExpert(dec_ids, n_pairs, w.ep.first, w.ep.last);
                    const before_metal = w.device.allocated();
                    const gpu_us: u32 = if (has_local)
                        w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, true) catch |err| {
                            std.log.err("afd_moe_worker: dual_10gbe decode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                            break;
                        }
                    else
                        0;
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const resp_flags: u16 = AFD_FLAG_DUAL_STRIPED | (if (!has_local) AFD_FLAG_PARTIAL_ALL_ZERO else 0);
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + (if (has_local) y_f32_b else 0)),
                    };
                    if (has_local) {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[ar.y_f32.off .. ar.y_f32.off + y_f32_b]) catch break;
                    } else {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), &.{}) catch break;
                    }
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                } else {
                    const bk: usize = mb;
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + pa.x[bk].off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    }
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in dual_10gbe prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    const has_local = ep_rdma.hasOwnedExpert(pf_ids, n_pairs, w.ep.first, w.ep.last);
                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    if (has_local) {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefillXmma(layer_id, bk, n_rows, true) catch |err| {
                            std.log.err("afd_moe_worker: dual_10gbe prefill L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                            break;
                        };
                    } else {
                        before_metal = w.device.allocated();
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const resp_flags: u16 = AFD_FLAG_DUAL_STRIPED | (if (!has_local) AFD_FLAG_PARTIAL_ALL_ZERO else 0);
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + (if (has_local) y_f32_b else 0)),
                    };
                    if (has_local) {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[pa.y_f32[bk].off .. pa.y_f32[bk].off + y_f32_b]) catch break;
                    } else {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), &.{}) catch break;
                    }
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                }
                continue;
            }
            const want_prefill = is_fp8_wire or (n_rows > MAX_DECODE_ROWS) or
                (w.grouped_prefill and n_rows >= AFD_FP8_WIRE_MIN_ROWS);

            if (!want_prefill) {
                // Fast zero-copy direct readv into Metal shared decode arena for this microbatch!
                // Decode (n_rows <= 32) is ALWAYS raw BF16 bit-exact!
                if (n_rows > MAX_DECODE_ROWS) break;
                w.mb_mu[mb].lockUncancelable(w.io);
                defer w.mb_mu[mb].unlock(w.io);
                const ar = &w.decode_arenas[mb];
                const base = ar.buf.contents();
                if (is_zstd) {
                    const comp_len = rem_len - ids_b - wts_b;
                    if (comp_len == 0 or comp_len > x_raw_b + 65536) {
                        std.log.err("afd_moe_worker: bad zstd comp_len={d} (x_raw_b={d})", .{ comp_len, x_raw_b });
                        break;
                    }
                    rx_buf.resize(w.a, comp_len) catch |err| {
                        std.log.err("afd_moe_worker: rx_buf resize failed: {s}", .{@errorName(err)});
                        break;
                    };
                    readv3All(fd, base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], rx_buf.items[0..comp_len]) catch |err| {
                        std.log.err("afd_moe_worker: decode zstd readv3All failed: {s}", .{@errorName(err)});
                        break;
                    };
                    w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + ar.x.off) catch |err| {
                        std.log.err("afd_moe_worker: decode decompressZstdRows failed: {s}", .{@errorName(err)});
                        break;
                    };
                } else {
                    if (rem_len != ids_b + wts_b + x_raw_b) {
                        std.log.err("afd_moe_worker: decode rem_len={d} != expected {d}", .{ rem_len, ids_b + wts_b + x_raw_b });
                        break;
                    }
                    readv3All(fd, base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], base[ar.x.off .. ar.x.off + x_raw_b]) catch |err| {
                        std.log.err("afd_moe_worker: decode readv3All failed: {s}", .{@errorName(err)});
                        break;
                    };
                }
                const dec_ids: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
                wire_safety.validateExpertIds(dec_ids, n_pairs, w.dims.experts) catch {
                    std.log.err("afd_moe_worker: out-of-range expert id in decode MOE_REQ (experts={d})", .{w.dims.experts});
                    break;
                };

                const before_metal = w.device.allocated();
                const gpu_us = w.execDecode(layer_id, mb, n_rows, wts_prescaled) catch |err| {
                    std.log.err("afd_moe_worker: execDecode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                    break;
                };
                const wall_us: u32 = elapsedUsU32(wall_t0);

                const rmeta: MoeRespMeta = .{
                    .layer_id = meta.layer_id,
                    .mb_id = meta.mb_id,
                    .n_rows = n_rows,
                    .status = 0,
                    .mac_gpu_us = gpu_us,
                    .mac_wall_us = wall_us,
                };
                const rh: WireHdr = .{
                    .magic = reply_magic,
                    .op = AFD_OP_MOE_RESP,
                    .flags = 0,
                    .seq_id = hdr.seq_id,
                    .payload_len = @intCast(@sizeOf(MoeRespMeta) + x_raw_b),
                };
                writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[ar.y.off .. ar.y.off + x_raw_b]) catch break;
                w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
            } else if (is_fp8_wire) {
                // Opt-in prefill-only FP8 E4M3FN wire path (n_rows >= 33, lossy)
                const bk: usize = mb;
                const sc_b: usize = @as(usize, n_rows) * 4;
                const q_b: usize = @as(usize, n_rows) * w.dims.hidden;
                if (rem_len != ids_b + wts_b + sc_b + q_b) break;
                w.pf_bank_mu[bk].lockUncancelable(w.io);
                defer w.pf_bank_mu[bk].unlock(w.io);
                const pa = &w.prefill_arena;
                const base = pa.buf.contents();
                readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.fp8_in_scales[bk].off .. pa.fp8_in_scales[bk].off + sc_b]) catch break;
                recvAll(fd, base[pa.fp8_in_data[bk].off .. pa.fp8_in_data[bk].off + q_b]) catch break;
                const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                    std.log.err("afd_moe_worker: out-of-range expert id in fp8 prefill MOE_REQ (experts={d})", .{w.dims.experts});
                    break;
                };

                var before_metal: u64 = 0;
                var gpu_us: u32 = 0;
                {
                    w.prefill_mu.lockUncancelable(w.io);
                    defer w.prefill_mu.unlock(w.io);
                    before_metal = w.device.allocated();
                    gpu_us = w.execPrefill(layer_id, bk, n_rows, true, wts_prescaled) catch break;
                }
                const wall_us: u32 = elapsedUsU32(wall_t0);
                const rmeta: MoeRespMeta = .{
                    .layer_id = meta.layer_id,
                    .mb_id = meta.mb_id,
                    .n_rows = n_rows,
                    .status = 0,
                    .mac_gpu_us = gpu_us,
                    .mac_wall_us = wall_us,
                };
                const rh: WireHdr = .{
                    .magic = reply_magic,
                    .op = AFD_OP_MOE_RESP,
                    .flags = AFD_FLAG_FP8_WIRE,
                    .seq_id = hdr.seq_id,
                    .payload_len = @intCast(@sizeOf(MoeRespMeta) + sc_b + q_b),
                };
                writev4All(
                    fd,
                    std.mem.asBytes(&rh),
                    std.mem.asBytes(&rmeta),
                    base[pa.fp8_out_scales[bk].off .. pa.fp8_out_scales[bk].off + sc_b],
                    base[pa.fp8_out_data[bk].off .. pa.fp8_out_data[bk].off + q_b],
                ) catch break;
                w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
            } else {
                const want_zlib = ((hdr.flags & AFD_FLAG_ZLIB_SHUFFLE) != 0) and (n_rows >= 256);
                const bk: usize = mb;
                if (!is_zstd and !want_zlib) {
                    if (rem_len != ids_b + wts_b + x_raw_b) break;
                    // Zero-copy dual-bank raw BF16 prefill (default)
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in raw prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefill(layer_id, bk, n_rows, false, wts_prescaled) catch break;
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = AFD_OP_MOE_RESP,
                        .flags = 0,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + x_raw_b),
                    };
                    writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[pa.y[bk].off .. pa.y[bk].off + x_raw_b]) catch break;
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                } else {
                    // Lossless compressed prefill path (2.5 GbE)
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + pa.x[bk].off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        readv3All(fd, base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    }
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in zstd prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };

                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefill(layer_id, bk, n_rows, false, wts_prescaled) catch break;
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);

                    var resp_flags: u16 = 0;
                    var y_slice: []const u8 = base[pa.y[bk].off .. pa.y[bk].off + x_raw_b];
                    if (want_zlib) {
                        if (w.compressZlibRows(mb, base + pa.y[bk].off, n_rows, &tx_comp) catch false) {
                            resp_flags = AFD_FLAG_ZLIB_SHUFFLE;
                            y_slice = tx_comp.items;
                        }
                    }
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + y_slice.len),
                    };
                    writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), y_slice) catch break;
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                }
            }
        } else {
            std.log.err("afd_moe_worker: unknown op {d}", .{hdr.op});
            break;
        }
    }
}

/// Rank 1 (EP=2 peer) per-lane service loop (TB5 RDMA or plain TCP).
fn runEpPeerLane(w: *Worker, lane: u32) void {
    _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const fab = w.ep_fab orelse return;
    const is_pf_capable = (lane == ep_rdma.LANE_PREFILL) or (w.rdma_lanes < 3 and lane == ep_rdma.LANE_DEC0);
    const max_rows: usize = if (is_pf_capable) MAX_PREFILL_ROWS else MAX_DECODE_ROWS;
    const max_bytes: usize = @sizeOf(ep_rdma.EpReqHdr) +
        max_rows * @as(usize, w.dims.topk) * 8 +
        max_rows * @as(usize, w.dims.hidden) * 2;
    const rx_buf = w.a.alloc(u8, max_bytes) catch {
        std.log.err("afd_moe_worker: EP peer lane {d} alloc failed ({d}B)", .{ lane, max_bytes });
        w.ep_peer_fatal.store(true, .release);
        w.stop.store(true, .release);
        fab.markDead();
        return;
    };
    defer w.a.free(rx_buf);

    std.log.info("afd_moe_worker: EP=2 peer lane {d} ({s}) serving E=[{d}..{d}) (max_rows={d})", .{
        lane,
        fab.transportName(),
        w.ep.first,
        w.ep.last,
        max_rows,
    });

    while (!w.stop.load(.acquire)) {
        const rx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = rx_buf.ptr, .len = rx_buf.len }};
        var got_bytes: u32 = 0;
        const rc = fab.recvIov(lane, &rx_iovs, &got_bytes, true);
        if (rc == 1) {
            std.log.info("afd_moe_worker: EP=2 peer lane {d} detected Rank 0 disconnect; shutting down", .{lane});
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }
        if (rc < 0) {
            std.log.err("afd_moe_worker: EP=2 peer lane {d} recvIov ({s}) error rc={d}", .{ lane, fab.transportName(), rc });
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }
        if (got_bytes < @sizeOf(ep_rdma.EpReqHdr)) {
            std.log.err("afd_moe_worker: EP=2 peer lane {d} truncated req ({d}B)", .{ lane, got_bytes });
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }

        const wall_t0 = nowNs();
        _ = w.active_rpcs.fetchAdd(1, .acq_rel);
        defer {
            w.last_rpc_ns.store(nowNs(), .release);
            _ = w.active_rpcs.fetchSub(1, .acq_rel);
        }

        const req = std.mem.bytesToValue(ep_rdma.EpReqHdr, rx_buf[0..@sizeOf(ep_rdma.EpReqHdr)]);
        if (req.magic != ep_rdma.EP_WIRE_MAGIC) {
            std.log.err("afd_moe_worker: EP=2 peer bad magic 0x{x}", .{req.magic});
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }

        const layer_id: u32 = req.layer_id;
        const n_rows: u32 = req.n_rows;
        const wts_prescaled = (req.flags & ep_rdma.EP_REQ_FLAG_WTS_PRESCALED) != 0;
        const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_b: usize = n_pairs * 4;
        const wts_b: usize = ids_b;
        const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
        const x_b: usize = total_elems * 2;
        const expected_b: usize = @sizeOf(ep_rdma.EpReqHdr) + ids_b + wts_b + x_b;

        // Enforce per-op row caps strictly (never allow > MAX_DECODE_ROWS into the 128-row decode arena)
        // and immediately reply status=2 on unknown op instead of stalling Rank 0 until timeout.
        const op_max_rows: usize = switch (req.op) {
            ep_rdma.EP_OP_MOE_DECODE => MAX_DECODE_ROWS,
            ep_rdma.EP_OP_MOE_PREFILL => if (is_pf_capable) MAX_PREFILL_ROWS else 0,
            else => 0,
        };

        if (op_max_rows == 0 or n_rows == 0 or n_rows > op_max_rows or layer_id >= w.layers.len or w.layers[layer_id] == null or got_bytes != expected_b) {
            std.log.warn("afd_moe_worker: EP=2 peer lane {d} rejected invalid req op={d} layer={d} rows={d} (max={d}) bytes={d}!=exp {d}", .{
                lane,
                req.op,
                layer_id,
                n_rows,
                op_max_rows,
                got_bytes,
                expected_b,
            });
            var err_resp: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = 2,
                .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = 0,
                .peer_wall_us = elapsedUsU32(wall_t0),
            };
            const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
            if (fab.sendIov(lane, &tx_err) != 0) {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            continue;
        }

        const off_ids = @sizeOf(ep_rdma.EpReqHdr);
        const off_wts = off_ids + ids_b;
        const off_x = off_wts + wts_b;

        if (req.op == ep_rdma.EP_OP_MOE_DECODE) {
            const mb: u32 = lane & 1;
            w.mb_mu[mb].lockUncancelable(w.io);
            defer w.mb_mu[mb].unlock(w.io);
            const ar = &w.decode_arenas[mb];
            const base = ar.buf.contents();
            @memcpy(base[ar.ids.off .. ar.ids.off + ids_b], rx_buf[off_ids .. off_ids + ids_b]);
            @memcpy(base[ar.wts.off .. ar.wts.off + wts_b], rx_buf[off_wts .. off_wts + wts_b]);
            @memcpy(base[ar.x.off .. ar.x.off + x_b], rx_buf[off_x .. off_x + x_b]);
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
            wire_safety.validateExpertIds(ids_ptr, n_pairs, w.dims.experts) catch {
                var err_resp: ep_rdma.EpRespHdr = .{ .seq_id = req.seq_id, .status = 2, .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO, .peer_gpu_us = 0, .peer_wall_us = elapsedUsU32(wall_t0) };
                const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                _ = fab.sendIov(lane, &tx_err);
                continue;
            };

            const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
            const before_metal = w.device.allocated();
            var gpu_us: u32 = 0;
            var status: u32 = 0;
            if (has_local) {
                gpu_us = w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, true) catch |err| blk: {
                    std.log.err("afd_moe_worker: EP peer decode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                    status = 3;
                    break :blk 0;
                };
            }
            const wall_us: u32 = elapsedUsU32(wall_t0);
            var resp_hdr: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = status,
                .flags = if (has_local and status == 0) ep_rdma.EP_RESP_FLAG_NONE else ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = gpu_us,
                .peer_wall_us = wall_us,
            };
            const send_rc = if (has_local and status == 0) blk: {
                const tx_iovs = [2]ep_rdma.Tb5Iov{
                    .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
                    .{ .base = base + ar.y_f32.off, .len = total_elems * 4 },
                };
                break :blk fab.sendIov(lane, &tx_iovs);
            } else blk: {
                const tx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                break :blk fab.sendIov(lane, &tx_iovs);
            };
            if (send_rc != 0) {
                std.log.err("afd_moe_worker: EP peer lane {d} send resp failed rc={d}", .{ lane, send_rc });
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            if (status == 0) w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            };
        } else if (req.op == ep_rdma.EP_OP_MOE_PREFILL) {
            w.prefill_mu.lockUncancelable(w.io);
            defer w.prefill_mu.unlock(w.io);
            const pa = &w.prefill_arena;
            const base = pa.buf.contents();
            const bk: usize = 0;
            @memcpy(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], rx_buf[off_ids .. off_ids + ids_b]);
            @memcpy(base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf[off_wts .. off_wts + wts_b]);
            @memcpy(base[pa.x[bk].off .. pa.x[bk].off + x_b], rx_buf[off_x .. off_x + x_b]);
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
            wire_safety.validateExpertIds(ids_ptr, n_pairs, w.dims.experts) catch {
                var err_resp: ep_rdma.EpRespHdr = .{ .seq_id = req.seq_id, .status = 2, .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO, .peer_gpu_us = 0, .peer_wall_us = elapsedUsU32(wall_t0) };
                const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                _ = fab.sendIov(lane, &tx_err);
                continue;
            };

            const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
            const before_metal = w.device.allocated();
            var gpu_us: u32 = 0;
            var status: u32 = 0;
            if (has_local) {
                gpu_us = w.execPrefillXmma(layer_id, bk, n_rows, true) catch |err| blk: {
                    std.log.err("afd_moe_worker: EP peer prefill L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                    status = 3;
                    break :blk 0;
                };
            }
            const wall_us: u32 = elapsedUsU32(wall_t0);
            var resp_hdr: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = status,
                .flags = if (has_local and status == 0) ep_rdma.EP_RESP_FLAG_NONE else ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = gpu_us,
                .peer_wall_us = wall_us,
            };
            const send_rc = if (has_local and status == 0) blk: {
                const tx_iovs = [2]ep_rdma.Tb5Iov{
                    .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
                    .{ .base = base + pa.y_f32[bk].off, .len = total_elems * 4 },
                };
                break :blk fab.sendIov(lane, &tx_iovs);
            } else blk: {
                const tx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                break :blk fab.sendIov(lane, &tx_iovs);
            };
            if (send_rc != 0) {
                std.log.err("afd_moe_worker: EP peer prefill lane {d} send resp failed rc={d}", .{ lane, send_rc });
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            if (status == 0) w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            };
        }
    }
}

const TcpAcceptArgs = struct {
    w: *Worker,
    lfd: c_int,
    allowed_peer_addr: ?u32,
};

fn tcpAcceptLoop(args: TcpAcceptArgs) void {
    const w = args.w;
    while (!w.stop.load(.acquire)) {
        var peer: std.c.sockaddr.in = undefined;
        var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        const cfd = std.c.accept(args.lfd, @ptrCast(&peer), &peer_len);
        if (cfd < 0) {
            var backoff = std.c.timespec{ .sec = 0, .nsec = 10_000_000 }; // 10 ms backoff on transient accept error
            _ = std.c.nanosleep(&backoff, null);
            continue;
        }
        if (args.allowed_peer_addr) |want_addr| {
            if (peer.addr != want_addr) {
                std.log.warn("afd_moe_worker: rejected connection from disallowed peer", .{});
                _ = std.c.close(cfd);
                continue;
            }
        }
        const prev_conns = w.active_conns.fetchAdd(1, .acq_rel);
        if (prev_conns >= MAX_CONCURRENT_CONNS) {
            _ = w.active_conns.fetchSub(1, .acq_rel);
            std.log.warn("afd_moe_worker: max concurrent connections ({d}) reached; rejecting peer", .{MAX_CONCURRENT_CONNS});
            _ = std.c.close(cfd);
            continue;
        }
        const t = std.Thread.spawn(.{}, handleTcpConn, .{ w, cfd }) catch {
            _ = w.active_conns.fetchSub(1, .acq_rel);
            _ = std.c.close(cfd);
            continue;
        };
        t.detach();
    }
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
        if (std.mem.eql(u8, arg, "--ckpt") or std.mem.eql(u8, arg, "--model")) {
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
        } else if (std.mem.eql(u8, arg, "--tuning")) {
            tuning_path = args.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--fp4-mode")) {
            const mode_str = args.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, mode_str, "mxfp4")) {
                fp4_mode = .mxfp4;
            } else if (std.mem.eql(u8, mode_str, "nvfp4")) {
                fp4_mode = .nvfp4;
            } else {
                std.log.err("afd_moe_worker: invalid --fp4-mode '{s}' (expected mxfp4|nvfp4)", .{mode_str});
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

    const w = try Worker.init(gpa, io, ckpt_dir, start_layer, simulate_256gb, tuning_path, fp4_mode, ep_world, ep_rank);
    w.auth_token = token;
    w.dual_10gbe_striped = dual_10gbe_striped;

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
