// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! MiniMax-M3.1-Flash native CUDA at TP (--tp, --rank, NCCL's root): rank 0 serves.

const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const core = @import("core");
const cfg = @import("config.zig");
const shard = @import("cuda_shard.zig");
const weights = @import("cuda_weights.zig");
const engine = @import("cuda_engine.zig");
const state = @import("cuda_state.zig");
const follow = @import("cuda_follow.zig");
const mm_lanes = @import("cuda_lanes.zig");
const vision_mod = @import("cuda_vision.zig");
const afd = @import("cuda_afd.zig");

/// config.json's name in the release and its published packs (the family is minimax_m3).
pub const model_type = "minimax_m3_vl";
pub const formats: []const []const u8 = &.{ "exl3", "modelopt-nvfp4", "modelopt-mixed" };
pub const default_context: i64 = 32768;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.prompt_rows;
/// Kept prompt states align to `snap_grid = 64` (half of one 128-token KV page) for warm TTFT hits.
pub const snap_grid: u32 = engine.snap_grid;
pub const explains_open = true;

/// The server's reading of this rank's room after its load (the budget streams are admitted by); null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    room: ?Room = null,
    vision: ?vision_mod.Limits = null, // --vision: the last rank's tower, every rank's image rows
    rank: u32 = 0, // the launch's, resolved from --tp/--rank and TF_MINIMAX_* (native/cuda_launch.zig)
    tp: u32 = 1,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
    launch_from: []const u8 = "",
};
/// An image takes at most 576 tokens; a request's images 4096 in all unless --vision-image-tokens says otherwise.
pub const default_image_tokens: u32 = 4096;
/// The smallest room among the other ranks and whose it is.
pub const Peer = struct { bytes: u64, rank: usize };

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 1,
    learn_bytes: usize = 0,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    peer_room: ?Peer = null,
    target: *anyopaque, // the prompt cache keeps this rank group's states (snap_*)
    vision: ?*vision_mod.Images = null, // the server's image offer (rank 0's processor and limits)
    /// D26 shared growing paged KV layout: eliminates non-paged per-slot KV slab caps.
    layout: ?core.kv_pool.Layout = null,
    engine_paged: bool = false,
    host_snaps: bool = false,
};

/// Startup pool attachment invoked once by `native/cuda.zig` after `kv_pool.plan` determines
/// pooled stream concurrency (`streams + 1`) and shared KV `pages` across all ranks.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    try own.lanes.x.pool(@as(usize, streams) + 1, pages);
}

/// Expose MiniMax-M3's shared growing KV pool to TensorFold's load/admission ledger.
pub fn kvPool(p: *anyopaque) ?core.kv_pool.Source {
    const own: *Owned = @ptrCast(@alignCast(p));
    const kp = own.e.kv_pool orelse return null;
    return .{ .pool = kp.rawPool(), .page_tokens = state.page_tokens };
}

/// The tower's bytes on this rank: the last rank holds it, sized from its tensors (every rank's staging is small).
pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
    const p = checked(.{ .rank = rank, .world = world }) catch return 0;
    return if (p.rank + 1 == p.world) vision_mod.Tower.bytesFor(a, io, dir) else 0;
}

pub const Place = struct { rank: usize, world: usize };

/// This rank's place as the launch resolved it (`o.rank` of `o.tp`).
pub fn place(o: anytype) !Place {
    return checked(.{ .rank = o.rank, .world = o.tp });
}

fn checked(p: Place) !Place {
    if (p.world < 1 or p.rank >= p.world) return error.NoRank;
    return p;
}

/// The dump tool's place: TF_MINIMAX_RANK of TF_MINIMAX_WORLD (both, or neither for one rank), its input as before.
pub fn toolPlace() !Place {
    const env = @import("sys").environment;
    const r = try env.read(?u64, "TF_MINIMAX_RANK", null);
    const w = try env.read(?u64, "TF_MINIMAX_WORLD", null);
    if (r == null and w == null) return .{ .rank = 0, .world = 1 };
    if (r == null or w == null) return error.NoRank;
    const p: Place = .{ .rank = @intCast(r.?), .world = @intCast(w.?) };
    if (p.world < 1 or p.rank >= p.world) return error.NoRank;
    return p;
}

pub fn benchmark(p: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .ranks = if (own.group) |g| @intCast(g.world) else 1, .group = own.benchmark_group };
}

/// MiniMax-M3.1-Flash on CUDA is served only as it was run: on GB10 (sm_121), at two TP ranks.
pub fn admit(sm: u32, world: usize) error{ MiniMaxM3RequiresSm121, MiniMaxM3RequiresTwoRanks }!void {
    if (sm != 120 and sm != 121) return error.MiniMaxM3RequiresSm121;
    if (world != 1 and world != 2) return error.MiniMaxM3RequiresTwoRanks;
}

/// The weights' bytes: the text shards (the tower's counted by visionBytes) and dspark/'s (drafts are on by default).
pub fn tensorWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision: bool) !u64 {
    _ = vision;
    return try shardBytes(a, io, dir, true) + (draftBytes(a, io, dir) catch 0);
}

fn shardBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, skip_tower: bool) !u64 {
    const files = try core.checkpoint.shardFiles(a, io, dir);
    defer core.checkpoint.freeShardFiles(a, files);
    var total: u64 = 0;
    for (files) |f| {
        if (skip_tower and std.mem.indexOf(u8, std.fs.path.basename(f), "vision") != null) continue;
        total += (try std.Io.Dir.cwd().statFile(io, f, .{})).size;
    }
    return total;
}

fn draftBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const sub = try std.fs.path.join(a, &.{ dir, "dspark" });
    defer a.free(sub);
    const raw = try shardBytes(a, io, sub, false);
    // Qwen3DSparkModel stores weights as F32 + a 2.29 GiB lm_head shared with target; cast to BF16 -> ~3.85 GiB VRAM.
    const cfg_path = try std.fs.path.join(a, &.{ sub, "config.json" });
    defer a.free(cfg_path);
    const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 20)) catch return raw;
    defer a.free(cfg_text);
    if (std.mem.indexOf(u8, cfg_text, "\"Qwen3DSparkModel\"") != null and std.mem.indexOf(u8, cfg_text, "\"float32\"") != null) {
        const shared_lm_head: u64 = 200064 * 6144 * 2;
        const body = if (raw > shared_lm_head) raw - shared_lm_head else raw;
        return body / 2;
    }
    return raw;
}

fn parseDecimal(text: []const u8) ?usize {
    if (text.len == 0) return null;
    if (text.len > 1 and text[0] == '0') return null;
    for (text) |ch| if (ch < '0' or ch > '9') return null;
    return std.fmt.parseInt(usize, text, 10) catch null;
}

/// True iff `name` is a routed-expert tensor belonging to a remote HybridAFD MoE layer
/// (i.e. a tensor skipped by `cuda_weights.Loader.moe` when `!afd.isLocalLayer(i)`).
fn isRemoteRoutedTensor(name: []const u8, c: *const cfg.Config, local_mask: u64) bool {
    const layer_prefix = weights.prefix ++ "model.layers.";
    if (!std.mem.startsWith(u8, name, layer_prefix)) return false;
    const after_layer = name[layer_prefix.len..];
    const dot1 = std.mem.indexOfScalar(u8, after_layer, '.') orelse return false;
    const li = parseDecimal(after_layer[0..dot1]) orelse return false;
    if (li >= c.layers or li >= 64 or !c.layer[li].moe) return false;
    if (((local_mask >> @intCast(li)) & 1) != 0) return false;
    const mid = ".block_sparse_moe.experts.";
    const after_li = after_layer[dot1..];
    if (!std.mem.startsWith(u8, after_li, mid)) return false;
    const after_exp = after_li[mid.len..];
    const dot2 = std.mem.indexOfScalar(u8, after_exp, '.') orelse return false;
    const ei = parseDecimal(after_exp[0..dot2]) orelse return false;
    if (ei >= c.experts) return false;
    const tail = after_exp[dot2 + 1 ..];
    const dot3 = std.mem.indexOfScalar(u8, tail, '.') orelse return false;
    const proj = tail[0..dot3];
    if (!std.mem.eql(u8, proj, "w1") and !std.mem.eql(u8, proj, "w2") and !std.mem.eql(u8, proj, "w3")) return false;
    const leaf = tail[dot3 + 1 ..];
    const allowed = [_][]const u8{
        "weight", "weight_scale", "weight_scale_2", "input_scale",
        "trellis", "suh", "svh", "mcg", "mul1",
    };
    for (allowed) |ok| if (std.mem.eql(u8, leaf, ok)) return true;
    return false;
}

/// Exact byte total of remote routed-expert tensors actually present in the checkpoint's
/// non-vision safetensors headers. Pre-sliced checkpoints that already omit remote layers
/// return 0 so they never earn double-credit during CUDA memory admission.
fn remoteRoutedBytes(io: std.Io, dir: []const u8, c: *const cfg.Config, local_mask: u64) !u64 {
    const scratch = std.heap.page_allocator;
    const files = try core.checkpoint.shardFiles(scratch, io, dir);
    defer core.checkpoint.freeShardFiles(scratch, files);
    var remote: u64 = 0;
    for (files) |path| {
        if (std.mem.indexOf(u8, std.fs.path.basename(path), "vision") != null) continue;
        var header = try core.safetensors.Metadata.read(scratch, io, path);
        defer header.deinit();
        for (header.names.keys(), header.names.values()) |name, entry| {
            if (isRemoteRoutedTensor(name, c, local_mask)) {
                remote = try std.math.add(u64, remote, entry.end - entry.begin);
            }
        }
    }
    return remote;
}

/// Bytes this rank's weights take: its share of the split axes (excluding remote HybridAFD routed
/// experts present in the checkpoint); the embeddings, the routers and dspark/ counted whole.
pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, drafts: bool, rank: u32, world: u32) u64 {
    _ = drafts; // dspark/ is counted whole (drafts are on by default)
    const p = checked(.{ .rank = rank, .world = world }) catch return total;
    const c = cfg.Config.read(a, io, dir) catch return total;
    const f = (shard.Share.of(&c, p.rank, p.world) catch return total).part(&c);
    var moe: u64 = 0;
    for (c.layer[0..c.layers]) |l| moe += @intFromBool(l.moe);
    const draft = draftBytes(a, io, dir) catch 0;
    const whole = @as(u64, c.vocab) * c.hidden * 2 + moe * (@as(u64, c.experts) * c.hidden + c.experts) * 4 + draft;
    var local_total = total;
    var remote: u64 = 0;
    const mask_opt = afd.configuredLocalMask();
    if (mask_opt) |local_mask| {
        const text_budget = total -| draft;
        const scanned = remoteRoutedBytes(io, dir, &c, local_mask) catch 0;
        if (scanned > 0 and scanned <= text_budget) {
            remote = scanned;
            local_total = total - remote;
        }
    }
    const charge: u64 = if (local_total < whole) local_total else @intCast(@as(u128, local_total - whole) * f[0] / f[1] + whole);
    if (mask_opt) |local_mask| {
        std.log.info("minimax_m3: admission rank {d}/{d}, local_mask=0x{x}, weights {d} of {d} bytes (remote_routed={d})", .{ p.rank, p.world, local_mask, charge, total, remote });
    }
    return charge;
}

/// Slots for `context` plus a verify window, whole index blocks.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + engine.window_rows, 128);
}

pub const window_rows: u32 = engine.window_rows;

const Owned = struct {
    gpa: std.mem.Allocator,
    lib: ?cuda.nccl.Library = null,
    comm: cuda.nccl.Comm = null,
    benchmark_group: ?[]const u8 = null,
    group: ?cuda.tp_group.Group = null, // lib and comm (owned above) with RoCE writes for two ranks' small gathers
    e: *engine.Engine,
    link: ?follow.Link = null,
    lanes: mm_lanes.Lanes,
    place: Place,
};

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    _ = kernels;
    try @import("sys").environment.checkScope(.minimax_m3, @import("sys").environment.Process{});
    try cuda.rendezvous.fromMaster(o, cuda.rendezvous.Process{}, cuda.rendezvous.Process{}); // before the liveness line
    const p = try place(o);
    try admit(@intCast(try ctx.attribute(.compute_capability_major) * 10 + try ctx.attribute(.compute_capability_minor)), p.world);
    if (p.world > 1 and std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
    if (p.world > 1) try cuda.tp_watch.start(io, p.rank, p.world);
    if (p.world > 1) std.log.info("[tensorfold] minimax: rank {d} of {d} ({s})", .{ p.rank, p.world, o.launch_from });
    return openRank(gpa, io, ctx, dir, o, p) catch |err| {
        cuda.tp_watch.fail(@errorName(err));
        return err;
    };
}

fn openRank(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, o: Options, p: Place) !Loaded {
    const priority_copies = try cuda.priority_copies.read("TF_MINIMAX_COPIES", o.drafts);
    var load_cache = core.checkpoint.cache.Load.begin(io, p.world > 1);
    defer load_cache.deinit();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = undefined, .lanes = undefined, .place = p };
    if (p.world > 1) {
        var lib = try cuda.nccl.Library.open();
        errdefer lib.close();
        var id: cuda.nccl.UniqueId = undefined;
        if (p.rank == 0) {
            try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
            cuda.tp_watch.sendId(&id.internal);
        } else id.internal = try cuda.tp_watch.takeId(io);
        var comm: cuda.nccl.Comm = null;
        try lib.check(lib.api.ncclCommInitRank(&comm, @intCast(p.world), id, @intCast(p.rank)), "ncclCommInitRank");
        own.lib = lib;
        own.comm = comm;
    }
    const cap = capacity(o.context);
    {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(text);
        if (std.mem.indexOf(u8, text, "\"exl3\"") != null) try @import("cuda_exl3.zig").admit(gpa, text);
    }
    // the release's DSpark head drafts when drafts are on and dspark/ is there
    const has = blk: {
        const path = try std.fs.path.join(gpa, &.{ dir, "dspark", "config.json" });
        defer gpa.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch break :blk false;
        break :blk true;
    };
    own.e = try engine.Engine.init(gpa, io, ctx.d, ctx, dir, p.rank, p.world, .{
        .capacity = cap,
        .drafts = o.drafts,
        .drafter = o.drafts and has,
        .vision = o.vision,
        .defer_bind = true,
    });
    errdefer own.e.deinit();
    if (p.world > 1) {
        own.link = try follow.Link.init(gpa, ctx.d, &own.lib.?, own.comm, own.e.stream, @max(cap, engine.prompt_rows));
    }
    errdefer if (own.link) |*l| l.deinit();
    if (p.world > 1) {
        // small gathers by RoCE writes on two ranks, both or neither (TF_ROCE=0: NCCL; TF_ROCE_MAX_KB: the cap)
        own.group = .{ .lib = own.lib.?, .comm = own.comm, .rank = p.rank, .world = p.world };
        if (p.world == 2) try own.group.?.openRoce(gpa, io, ctx.d, own.e.stream, try roceBytes((@import("sys").environment.Process{}).get("TF_ROCE_MAX_KB")));
        own.e.exchange = .{ .nccl = .{ .lib = &own.lib.?, .comm = own.comm, .group = &own.group.? } };
    }
    errdefer if (own.group) |*g| if (g.fast) |f| f.deinit();
    if (p.world > 1) try load_cache.finishAfter(.{ io, own.e.checkpoint_digest }, cuda.tp_watch.ready) else load_cache.finish();
    // rank 0 admits by the smallest room of the ranks
    var peer: ?Peer = null;
    if (p.world > 1) {
        const mine: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
        var rooms = try cuda.DeviceBuffer.alloc(ctx.d, 8 * p.world);
        defer rooms.free();
        const at = rooms.ptr + p.rank * 8;
        try rooms.upload(p.rank * 8, std.mem.asBytes(&mine));
        try own.lib.?.check(own.lib.?.api.ncclAllGather(at, rooms.ptr, 8, .u8, own.comm, own.e.stream.handle), "ncclAllGather");
        try own.e.stream.synchronize();
        const all = try gpa.alloc(u64, p.world);
        defer gpa.free(all);
        try rooms.download(0, std.mem.sliceAsBytes(all));
        for (all[1..], 1..) |r, q| if (peer == null or r < peer.?.bytes) {
            peer = .{ .bytes = r, .rank = q };
        };
    }
    own.benchmark_group = if (own.group) |*g| try core.benchmark_group.cuda(gpa, io, ctx, g, own.e.stream) else null;
    errdefer if (own.benchmark_group) |b| gpa.free(b);
    if (p.rank != 0) {
        follow.follow(own.e, &own.link.?) catch |err| {
            std.log.err("rank {d}: following rank 0 stopped ({s})", .{ p.rank, @errorName(err) });
            cuda.tp_watch.fail(@errorName(err));
            std.c._exit(1);
        };
        cuda.tp_watch.ended();
        std.log.info("rank {d}: rank 0 ended; leaving", .{p.rank});
        release(own);
        std.process.exit(0);
    }
    if (own.link) |*l| l.asleep = cuda.tp_watch.open();
    own.lanes = .{ .x = .{ .e = own.e, .link = if (own.link) |*l| l else null } };
    own.lanes.priority_copies = priority_copies;
    var facts = own.lanes.facts();
    facts.draft_kv = if (own.e.drafter) |d| .{ .bytes = @import("cuda_dspark.zig").Caches.bytes(d.w.c.layers, d.w.c.kv_heads / own.e.share.world, own.e.capacity), .dtype = .bf16 } else null;
    _ = @import("cuda_afd.zig").global_stats.sampleGpuVramPeak();
    const fixed_stream_bytes = own.e.seqFixedBytes();
    const kv_layout = state.kvLayout(&own.e.c, own.e.share.kv.len(), own.e.capacity, fixed_stream_bytes);
    return .{
        .backend = own.lanes.backend(),
        .facts = facts,
        .rows = mm_lanes.max_rows,
        .stream_bytes = @intCast(fixed_stream_bytes),
        .free_streams = 1,
        .ctx = own,
        .deinit = close,
        .peer_room = peer,
        .target = own,
        .vision = own.e.images,
        .layout = kv_layout,
        .engine_paged = true,
        .host_snaps = @import("cuda_afd_helpers.zig").useHostSnaps(own.e.afd != null),
    };
}

/// A state kept at `at` (rounded as every rank's copy): its bytes on this rank, the largest's.
pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    return own.e.stateBytes(at);
}

/// The prompt pass stands at `at` (a mark at a chunk start): every rank copies the state there under one new id.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    _ = owner;
    const own: *Owned = @ptrCast(@alignCast(ptr));
    if (own.e.pos() != at) return error.NotAtMark;
    const k = try own.gpa.create(engine.Kept);
    errdefer own.gpa.destroy(k);
    k.* = try own.lanes.x.save(at);
    return k;
}

/// A restore outside a prompt pass would leave the other ranks behind: states resume inside it (Lanes.resumeFrom).
pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    _ = ptr;
    _ = owner;
    _ = saved;
    return error.RestoredInPromptPass;
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const k: *engine.Kept = @ptrCast(@alignCast(saved));
    own.lanes.x.drop(k.id);
    own.gpa.destroy(k);
}

fn close(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    cuda.tp_watch.ended();
    own.lanes.x.end() catch {};
    own.lanes.deinit();
    release(own);
}

/// TF_ROCE_MAX_KB in KiB (default 4 MiB, as GLM's): a rank's largest gather by RoCE writes.
fn roceBytes(text: ?[]const u8) !usize {
    const v = text orelse return 4096 << 10;
    const n = std.fmt.parseInt(usize, v, 10) catch return error.BadRoceCap;
    if (n == 0 or n > std.math.maxInt(u32) / 1024) return error.BadRoceCap;
    return n * 1024;
}

fn release(own: *Owned) void {
    if (own.link) |*l| l.deinit();
    own.e.deinit();
    if (own.group) |*g| if (g.fast) |f| f.deinit();
    if (own.lib) |*lib| {
        _ = lib.api.ncclCommDestroy(own.comm);
        lib.close();
    }
    if (own.benchmark_group) |b| own.gpa.free(b);
    own.gpa.destroy(own);
}

/// The server's words for this family's refusals.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.NoRank => "MiniMax-M3.1-Flash runs at TP over two hosts: launch both with --tp 2 and --rank 0 or 1",
        error.NoCommId => "MiniMax-M3.1-Flash's ranks meet over NCCL: give --master (rank 0's address) or set NCCL_COMM_ID to rank 0's address:port on both hosts",
        error.RendezvousDisagree => "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values",
        error.MasterTooLong => "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address",
        error.MiniMaxM3RequiresSm121 => "MiniMax-M3.1-Flash on CUDA is served on GB10 (sm_121) only so far, and this GPU is another",
        error.MiniMaxM3RequiresTwoRanks => "MiniMax-M3.1-Flash on CUDA is served at two TP ranks only so far: launch both hosts with --tp 2",
        error.NotExl3 => "MiniMax-M3.1-Flash on CUDA serves a published EXL3 pack (quantization_config quant_method \"exl3\"), e.g. Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw",
        error.UnsupportedExl3 => "this EXL3 pack is not one the CUDA kernels read: exllamav3 1.x on the mul1 codebook, every projection at a width the dense kernels build",
        error.UnexpectedMiniMaxTensor => "a tensor is not stored as MiniMax-M3.1-Flash's EXL3 packs store it (the log names it)",
        error.NoVision => "images need --vision on every rank (the last rank runs the tower)",
        else => null,
    };
}

test "refusals explain themselves; a capacity holds the window plus a verify window in whole blocks" {
    try std.testing.expect(explain(null, error.MiniMaxM3RequiresSm121) != null);
    try std.testing.expect(explain(null, error.MiniMaxM3RequiresTwoRanks) != null);
    try std.testing.expect(explain(null, error.NotExl3) != null);
    try std.testing.expectEqual(@as(usize, 32768 + 128), capacity(32768));
}

test "MiniMax-M3.1-Flash is admitted on GB10 (sm_121) at two TP ranks only" {
    try admit(121, 2);
    try std.testing.expectError(error.MiniMaxM3RequiresSm121, admit(120, 2));
    try std.testing.expectError(error.MiniMaxM3RequiresSm121, admit(90, 2));
    try std.testing.expectError(error.MiniMaxM3RequiresTwoRanks, admit(121, 1));
    try std.testing.expectError(error.MiniMaxM3RequiresTwoRanks, admit(121, 4));
}

test "the tower's scratch is load's buffers at the largest image" {
    // load's eleven scratch buffers at 2,304 patches (576 tokens, 2 x 2 patches each), summed by hand
    try std.testing.expectEqual(@as(u64, 183_785_472), vision_mod.Tower.scratch_bytes);
}

test "MiniMax's place is the launch's; the tower counts only on the last rank" {
    try std.testing.expectEqual(Place{ .rank = 1, .world = 2 }, try place(.{ .rank = @as(u32, 1), .tp = @as(u32, 2) }));
    try std.testing.expectError(error.NoRank, place(.{ .rank = @as(u32, 2), .tp = @as(u32, 2) }));
    try std.testing.expectEqual(@as(u64, 0), try visionBytes(std.testing.allocator, std.testing.io, "missing", 0, 2));
}

test "MiniMax AFD admission identifies only remote routed-expert tensors" {
    var c: cfg.Config = .{};
    c.layers = 60;
    c.experts = 128;
    for (0..60) |i| c.layer[i] = .{ .sparse = false, .moe = (i >= 3) };
    // K=17 => layers 0..16 local (bits 0..16 set), layers 17..59 remote
    const mask_k17: u64 = (@as(u64, 1) << 17) - 1;
    try std.testing.expect(isRemoteRoutedTensor("language_model.model.layers.17.block_sparse_moe.experts.0.w1.weight", &c, mask_k17));
    try std.testing.expect(isRemoteRoutedTensor("language_model.model.layers.59.block_sparse_moe.experts.127.w3.weight_scale_2", &c, mask_k17));
    try std.testing.expect(isRemoteRoutedTensor("language_model.model.layers.20.block_sparse_moe.experts.5.w2.trellis", &c, mask_k17));
    // Local MoE layer, dense layer, shared expert, router, out-of-range, leading zero, unknown suffix -> all false
    for ([_][]const u8{
        "language_model.model.layers.16.block_sparse_moe.experts.0.w1.weight",
        "language_model.model.layers.2.block_sparse_moe.experts.0.w1.weight",
        "language_model.model.layers.17.block_sparse_moe.shared_experts.gate_proj.weight",
        "language_model.model.layers.17.block_sparse_moe.gate.weight",
        "language_model.model.layers.60.block_sparse_moe.experts.0.w1.weight",
        "language_model.model.layers.17.block_sparse_moe.experts.128.w1.weight",
        "language_model.model.layers.017.block_sparse_moe.experts.0.w1.weight",
        "language_model.model.layers.17.block_sparse_moe.experts.0.w1.weight.bak",
        "language_model.model.layers.17.block_sparse_moe.experts.0.w4.weight",
        "vision_tower.layers.17.block_sparse_moe.experts.0.w1.weight",
    }) |name| {
        try std.testing.expect(!isRemoteRoutedTensor(name, &c, mask_k17));
    }
}
