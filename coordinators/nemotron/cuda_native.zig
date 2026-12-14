// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Nemotron's CUDA engine, MTP head and lane backend behind the native family interface.
const std = @import("std");
const platform = @import("sys");
const cuda = @import("cuda");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const state = @import("cuda_state.zig");
const Head = @import("cuda_mtp.zig").Head;
const Lanes = @import("cuda_lanes.zig").Cuda;
const lone = @import("cuda_lone.zig");
const reuse = @import("cuda_reuse.zig");
const pages_mod = @import("cuda_pages.zig");
const kv = @import("core").kv_pool;

pub const snap_bytes = reuse.bytes;
pub const snap_save = reuse.save;
pub const snap_restore = reuse.restore;
pub const snap_drop = reuse.drop;
pub const snap_slots = reuse.slots; // the snapshot slots it makes come out of the cache's budget
pub const snap_place = reuse.place; // device or host states, as the native host finds the cache fits on the card
pub const kept_states = reuse; // their shape, a blank one and copies out and in, for the disk (--learn-conversations)
/// Cut-invariant prefill requests message starts by default (cuda_prompt_cuts.zig).
pub const snap_cut_invariant = true;
const core = @import("core");

/// Sliding Weights' learner (--slide): lessons change the weights this engine's lanes decode with.
pub const slide = @import("cuda_slide.zig");

pub const model_type = "nemotron_h";
pub const explains_open = true; // explain() words open refusals too (--vision on a checkpoint without a tower)
/// Nemotron 3.5 Bolt's config: the language model under llm_config, beside its vision tower's.
pub const also_model_types: []const []const u8 = &.{ "nemotron_h_omni", "nemo_speechlm" };
pub const formats: []const []const u8 = &.{ "mlx-q4g64", "modelopt-nvfp4", "modelopt-ggml" };
pub const default_context: i64 = engine.default_context;
pub const max_segments: u32 = @import("cuda_segments.zig").MAX;
pub const prompt_rows: u32 = state.pass_rows;
pub const window_rows: u32 = state.max_rows; // a request's last verify window: its pages hold that many rows past it
pub const max_drafts: u32 = @import("cuda_mtp.zig").max_chain; // Super's; open refuses more than a checkpoint's window holds

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    slide_forget: bool = false,
    vision: ?vision.Limits = null,
    precision: ?@import("config.zig").Precision = null,
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    rank: u32 = 0, // the launch's, resolved from --tp/--rank and TF_NEMOTRON_* (native/cuda_launch.zig)
    tp: u32 = 1,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
    launch_from: []const u8 = "",
};

pub fn usageEnabled(o: Options, bolt: bool, latent: usize) bool {
    return @import("lanes").pocket_usage.enabled(o.slide, o.slide_forget) and !bolt and latent == 0;
}
pub fn setUsageEnabled(p: *anyopaque, enabled: bool) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.lanes.usage_enabled = enabled;
}
pub const vision = @import("cuda_vision.zig");

/// Thinking budgets the lone driver takes (cuda_lone.zig): above it, the stream goes to the lane core before its cut.
pub const lone_min_budget = @import("cuda_lone.zig").min_budget;

/// Nanoseconds a reply's background pass waits for the next request first: its first chunk holds the GPU.
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;

/// A lone drafted stream's own driver: decodes it until it finishes (false) or `yield` hands it over (true).
pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

/// What the native server drives: the lane backend, the facts its round loop reads, and how to free it.
pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    /// Device bytes each admitted stream allocates for its own sequence (caches, state, head caches).
    stream_bytes: usize,
    /// Streams that allocate nothing: the first takes the engine's own sequence, whose buffers the graphs hold.
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null, // called with `ctx`; null: every stream in the lane core
    target: *reuse.Target, // the prompt cache copies this engine (cuda_reuse.zig)
    learns: ?*engine.Engine = null, // --slide: the engine its learner trains, whose sites it attached at load
    learn_bytes: usize = 0, // --slide: what its trainer allocates at the first lesson, kept out of the streams' room
    vision: ?*vision.Vision = null, // --vision: the tower the server's image requests reach
    audio: ?*@import("cuda_audio.zig").Audio = null, // a Transcribe checkpoint's encoder the server's audio requests reach
    taps: []const u32 = &.{}, // the rows a recorder may ask `backend` for (empty: none)
    pocket_usage: bool = false,
    host_snaps: bool = false, // a discrete card: prompt states go to pinned host memory when the cache does not fit
    /// The other streams' memory as one pool of KV pages (null: each allocates a window at its prefill).
    layout: ?kv.Layout = null,
    /// One kept snapshot's slot (its Mamba states).
    snap_bytes: usize,
};

pub fn benchmark(p: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .ranks = if (own.e.tp) |g| @intCast(g.world) else 1, .group = own.e.benchmark_group };
}

/// The pool behind the engine's own sequence: `streams` paged sequences and `pages` KV pages, made now.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.pages = try pages_mod.Pages.init(own.gpa, own.e, streams, pages);
    own.lanes.pages = own.pages;
    own.lanes.paged_only = paging() == .all and streams > 0; // --parallel 1 has no paged stream: its own serves
}

/// Whether a request's caches fit now (the lane host's admission, on its engine thread).
pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return own.lanes.fits(prompt, max_tokens);
}

/// The pool the lane host's ledger admits this family's promises by (#1943).
pub fn ledgerPool(p: *anyopaque) ?*kv.Pool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return if (own.pages) |pg| &pg.pool else null;
}

/// The first shard, index or config.json in `dir` that a write in place would reach through a link, or null.
pub fn linked(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.linked(arena, io, dir);
}

/// A shared expert's projection config.json keeps unquantized, as an earlier release's lessons left it, or null.
pub fn plainShared(arena: std.mem.Allocator, io: std.Io, dir: []const u8) !?[]const u8 {
    return core.shard_edit.plainShared(arena, io, dir);
}

const Owned = struct { gpa: std.mem.Allocator, e: *engine.Engine, head: ?*Head, lanes: Lanes, target: reuse.Target, carve: ?*cuda.Carveout, living: ?@import("cuda_sites.zig").Sites = null, taps: [1]u32 = undefined, pages: ?*pages_mod.Pages = null };

/// Own-sequence graphs support both draw modes; drafting also captures the head.
pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    try @import("sys").environment.checkScope(.nemotron, @import("sys").environment.Process{});
    try cuda.rendezvous.fromMaster(o, cuda.rendezvous.Process{}, cuda.rendezvous.Process{}); // before the liveness line
    if (o.tp > 1) std.log.info("[tensorfold] nemotron: rank {d} of {d} ({s})", .{ o.rank, o.tp, o.launch_from });
    if (o.rank != 0) { // expert ranks never serve
        @import("cuda_worker.zig").serve(gpa, io, ctx, dir, o.precision, .{ .rank = o.rank, .world = o.tp }) catch |err| {
            cuda.tp_watch.fail(@errorName(err)); // rank 0 stops with this rank's error
            std.log.err("expert rank stopped: {s}", .{@errorName(err)});
            std.c._exit(1); // a stream may still wait on rank 0: a normal exit would join it
        };
        std.process.exit(0);
    }
    const carve = try openCarveout(gpa, ctx);
    errdefer if (carve) |c| closeCarveout(gpa, c);
    const afd_mod = @import("cuda_afd.zig");
    const afd_active = afd_mod.isEnabled();
    const no_mtp = afd_mod.envBool("TF_AFD_NO_MTP", false);
    const e = try engine.Engine.init(gpa, io, ctx, dir, kernels, .{ .context = o.context, .mtp = o.drafts and !no_mtp, .graphs = !afd_active, .sampling = null, .segments = o.segments, .carveout = carve, .slide = o.slide, .vision = o.vision, .precision = o.precision, .place = .{ .rank = o.rank, .world = o.tp } });
    errdefer e.deinit();
    if (o.mtp_drafts) |n| if (n >= state.windowRows(e.c)) return error.DraftsPastWindow;
    const head_enabled = o.drafts and !e.c.bolt and !no_mtp;
    const head: ?*Head = if (head_enabled) try Head.init(e) else null;
    errdefer if (head) |h| h.deinit();
    afd_mod.setDrafterEnabled(head != null);
    if (head) |h| try h.capture();
    if (!afd_active and !head_enabled) try e.captureWindows();
    try e.setSampling(.{ .seed = 0, .temperature = 1.0 });
    if (!afd_active) try e.captureWindows();
    if (head) |h| try h.capture();
    try e.setSampling(null);
    e.snap_host = false; // states on the device until the native host places them (snap_place)
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = e, .head = head, .lanes = try Lanes.init(gpa, e, head), .target = .{ .e = e, .head = head }, .carve = carve };
    errdefer own.lanes.deinit();
    own.lanes.copy_drafts = o.drafts and !e.c.salm; // a copied <|audio|> has no audio row
    own.lanes.usage_enabled = usageEnabled(o, e.c.bolt, e.c.latent);
    own.lanes.mtp_drafts = o.mtp_drafts;
    own.lanes.mtp_confidence = o.mtp_confidence;
    own.living = try slide.loadLiving(gpa, io, e, dir); // before the lanes' costs are measured: they decode through it
    errdefer if (own.living) |*s| s.deinit();
    try own.lanes.measure(io, dir);
    _ = afd_mod.sampleGpuVramPeak();
    own.taps = .{engine.finalTap(e.c)};
    var facts = own.lanes.facts();
    const admission = @import("cuda_admission.zig");
    if (admission.sharedDepthRate(e.afd != null, head != null, e.c.wide_rounds, o.mtp_confidence != null)) |rate| {
        facts.depth_rate = rate;
        std.log.info("nemotron: shared MTP uses live row costs and depth_rate={d:.2}", .{rate});
    }
    facts.draft_kv = if (head) |h| .{ .bytes = 2 * h.kvBytes(), .dtype = .bf16 } else null;
    return .{
        .backend = own.lanes.backend(),
        .pocket_usage = own.lanes.usage_enabled,
        .facts = facts,
        .rows = facts.exact_width,
        .stream_bytes = e.seqBytes(),
        .ctx = own,
        .deinit = release,
        .target = &own.target,
        .lone = if (head != null) loneRun else null,
        .learns = if (o.slide) e else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").Trainer.memory(e.c) else 0,
        .vision = e.vision,
        .audio = e.audio,
        .taps = &own.taps,
        .host_snaps = e.k.discrete, // a card with its own memory may keep prompt states in the host's (GB10 shares one)
        .layout = if (o.slide or e.k.triton != null or paging() == .off) null else pages_mod.layout(e), // our glue pages; the learner reads windows
        .snap_bytes = reuse.mambaBytes(e.c),
    };
}

/// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
    const own: *Owned = @ptrCast(@alignCast(p));
    return .{ .e = own.e, .dir = dir, .living = &own.living };
}

fn loneRun(p: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool {
    const own: *Owned = @ptrCast(@alignCast(p));
    return lone.run(own.gpa, &own.lanes, s, .{ .ctx = hooks, .committed = committed, .yield = yield, .resumed = resumed });
}

/// A request this engine refuses, in words; null: none of its own.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    const narrow = cuda.qlinear.Affine4Kernels.max_rows; // the one window narrower than max_drafts + 1 rows
    return switch (err) {
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
        error.VisionRefused => "--vision: this checkpoint has no image tower the CUDA engine reads (Nemotron Omni's RADIO); serve it without --vision",
        error.NoVision => "this server reads no images: start it with --vision",
        error.NemotronServedWithoutVision => "image inputs need the server started with --vision",
        error.PrecisionNotBuilt => "--precision checkpoint: NVIDIA's FP4 and FP8 math is built for Nemotron 3.5 Super VL's NVFP4 checkpoint so far; serve this one with --precision full",
        error.DraftsPastWindow => std.fmt.comptimePrint("--mtp-drafts: this checkpoint verifies windows of {d} rows, so a round drafts {d} at most; serve it with --mtp-drafts {d} or fewer", .{ narrow, narrow - 1, narrow - 1 }),
        error.CheckpointMathNeedsBlackwell => "--precision checkpoint: NVIDIA's FP4 math runs on Blackwell (compute capability 12.x); serve with --precision full",
        error.RendezvousDisagree => "NCCL_COMM_ID differs from --master:--master-port: give one of them, or equal values",
        error.MasterTooLong => "--master: too long for NCCL's root address (host:port in 320 bytes); give rank 0's address",
        else => null,
    };
}

fn release(p: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(p));
    own.lanes.deinit();
    if (own.pages) |x| x.deinit();
    if (own.living) |*s| s.deinit();
    if (own.head) |h| h.deinit();
    own.e.deinit();
    if (own.carve) |c| closeCarveout(own.gpa, c);
    own.gpa.destroy(own);
}

/// TF_CUDA_CARVEOUT=1: the display carveout KV planes go to first (cuda/carveout.zig); null when it is off.
fn openCarveout(gpa: std.mem.Allocator, ctx: *const cuda.Context) !?*cuda.Carveout {
    const bytes = (try cuda.carveout.requested(false, env("TF_CUDA_CARVEOUT"), env("TF_CUDA_CARVEOUT_MIB"))) orelse return null;
    const raw_card = (@import("sys").environment.Process{}).get("TF_DRM_CARD") orelse cuda.carveout.default_card;
    const card = try gpa.dupeSentinel(u8, raw_card, 0);
    defer gpa.free(card);
    const c = try gpa.create(cuda.Carveout);
    errdefer gpa.destroy(c);
    c.* = cuda.Carveout.open(ctx.d, card, bytes) catch |err| {
        std.log.err("display carveout of {d} MiB from {s}: {t} (needs nvidia_drm modeset=1, the card's device node and no display in use)", .{ bytes >> 20, card, err });
        return err;
    };
    std.log.info("display carveout: {d} MiB from {s}; KV planes go there first", .{ bytes >> 20, card });
    return c;
}

fn closeCarveout(gpa: std.mem.Allocator, c: *cuda.Carveout) void {
    c.close();
    gpa.destroy(c);
}

const Paging = enum { off, on, all };

/// TF_KV_PAGES: 0 gives every stream a window at its prefill, as before the pool; all puts every stream on pages.
fn paging() Paging {
    return pagingOf(core.profile.get(.TF_KV_PAGES));
}

fn pagingOf(raw: ?[]const u8) Paging {
    const v = raw orelse return .on;
    return if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on;
}

test "Nemotron paging: raw values preserve the original default-on expression" {
    const values = [_]?[]const u8{ null, "", "0", "all", "on", "off", "auto", "1", "00", "+0", "false", "ALL", " all ", "0\n", "-1", "256" };
    for (values) |raw| {
        const expected: Paging = if (raw) |v|
            (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
        else
            .on;
        try std.testing.expectEqual(expected, pagingOf(raw));
    }
}

test "Nemotron paging: registered lookup preserves the native reader's live environment policy" {
    const raw = env("TF_KV_PAGES");
    const expected: @TypeOf(paging()) = if (raw) |v|
        (if (std.mem.eql(u8, v, "0")) .off else if (std.mem.eql(u8, v, "all")) .all else .on)
    else
        .on;
    try std.testing.expectEqual(expected, paging());
}

fn env(name: [:0]const u8) ?[]const u8 {
    return (@import("sys").environment.Process{}).get(name);
}

/// The tensors this family loads; the early check uses the same vision switch as open().
pub fn tensorWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, vision_on: bool) !u64 {
    return @import("core").checkpoint_weights.count(a, io, dir, vision_on);
}

test "pocket usage: final learner capability controls native capture" {
    var own: Owned = undefined;
    own.lanes.usage_enabled = true;
    setUsageEnabled(&own, false);
    try std.testing.expect(!own.lanes.usage_enabled);
    setUsageEnabled(&own, true);
    try std.testing.expect(own.lanes.usage_enabled);
}

/// Only the routed projection tensors are replaced by a placement estimate.
/// Shared and unrelated tensors stay fully charged to the coordinator.
fn isRoutedTensor(name: []const u8, kinds: []const @import("config.zig").Kind, experts: usize) bool {
    var it = std.mem.splitScalar(u8, name, '.');
    if (!std.mem.eql(u8, it.next() orelse return false, "backbone") or
        !std.mem.eql(u8, it.next() orelse return false, "layers")) return false;
    const i = std.fmt.parseUnsigned(usize, it.next() orelse return false, 10) catch return false;
    if (i >= kinds.len or kinds[i] != .moe or
        !std.mem.eql(u8, it.next() orelse return false, "mixer") or
        !std.mem.eql(u8, it.next() orelse return false, "experts")) return false;
    const e = std.fmt.parseUnsigned(usize, it.next() orelse return false, 10) catch return false;
    if (e >= experts) return false;
    const projection = it.next() orelse return false;
    if (!std.mem.eql(u8, projection, "up_proj") and !std.mem.eql(u8, projection, "down_proj")) return false;
    const leaf = it.next() orelse return false;
    return it.next() == null and (std.mem.eql(u8, leaf, "weight") or std.mem.eql(u8, leaf, "weight_scale"));
}

/// MTP layer-1 routed expert weights (`mtp.layers.1.mixer.experts.{e}.{up,down}_proj.weight`).
/// `cuda_latent.load` packs MTP routed experts into NVFP4 regardless of backbone BF16 precision.
fn isMtpRoutedTensor(name: []const u8, experts: usize) bool {
    var it = std.mem.splitScalar(u8, name, '.');
    if (!std.mem.eql(u8, it.next() orelse return false, "mtp") or
        !std.mem.eql(u8, it.next() orelse return false, "layers") or
        !std.mem.eql(u8, it.next() orelse return false, "1") or
        !std.mem.eql(u8, it.next() orelse return false, "mixer") or
        !std.mem.eql(u8, it.next() orelse return false, "experts")) return false;
    const e = std.fmt.parseUnsigned(usize, it.next() orelse return false, 10) catch return false;
    if (e >= experts) return false;
    const projection = it.next() orelse return false;
    if (!std.mem.eql(u8, projection, "up_proj") and !std.mem.eql(u8, projection, "down_proj")) return false;
    const leaf = it.next() orelse return false;
    return it.next() == null and (std.mem.eql(u8, leaf, "weight") or std.mem.eql(u8, leaf, "weight_scale"));
}

/// `cuda_latent.tableSlice` packs NVFP4 projections at 9 bytes per 16 weights + 1 f32 scale,
/// or native BF16 projections via `Bf16Experts` at 2 bytes per weight (`up + down`).
fn expertTableBytes(count: usize, dims: usize, width: usize, shares: usize, own: usize, is_bf16: bool) !u64 {
    if (shares == 0 or own == 0 or own > shares or width == 0 or dims == 0 or count == 0 or
        width % shares != 0 or width / shares % 32 != 0 or dims % 32 != 0) return error.UnexpectedTensor;
    if (is_bf16) {
        const elems = try std.math.mul(u64, dims, width / shares);
        const one = try std.math.mul(u64, elems, 2); // 2 bytes per bf16 weight
        return std.math.mul(u64, try std.math.mul(u64, one, 2), try std.math.mul(u64, count, own));
    }
    const blocks = try std.math.mul(u64, dims / 16, width / shares);
    const one = try std.math.add(u64, try std.math.mul(u64, blocks, 9), @sizeOf(f32));
    return std.math.mul(u64, try std.math.mul(u64, one, 2), try std.math.mul(u64, count, own));
}

fn rankTableBytes(kinds: []const @import("config.zig").Kind, local_mask: u128, r1_full_mask: u128, rank: u32, part: u64, full: u64, shared: u64, mtp_part: u64) !u64 {
    // The expert-only worker can also load the MTP tables even if the
    // coordinator did not request a drafter. Budget them unconditionally.
    var bytes: u64 = if (rank == 0) 0 else try std.math.add(u64, mtp_part, shared);
    for (kinds, 0..) |kind, i| {
        if (kind != .moe) continue;
        const bit = @as(u128, 1) << @intCast(i);
        if (rank == 1 and (r1_full_mask & bit) != 0) {
            bytes = try std.math.add(u64, bytes, full); // tablesFull skips shared experts
        } else {
            if ((local_mask & bit) != 0) bytes = try std.math.add(u64, bytes, part);
            if (rank > 0) bytes = try std.math.add(u64, bytes, shared);
        }
    }
    return bytes;
}

/// CUDA admission uses this rank's allocations. Device and live allocation
/// limits remain independent checks. A sliced file must never earn credit
/// for remote tensors that are already absent from its headers.
pub fn weightShare(_: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, _: bool, rank: u32, world: u32) !u64 {
    const afd = @import("cuda_afd.zig");
    if (!afd.isEnabled()) return total;
    if (world > 2) return total;
    // Do not let the engine arena retain the large ModelOpt configuration,
    // shard index or header maps. Each parser frees its temporary pages.
    const scratch = std.heap.page_allocator;
    var c = try @import("config.zig").Config.read(scratch, io, dir);
    if (!c.isSuperModelopt() or c.omni or c.salm or c.held != null) return total;
    try afd.validateEnv(c);
    try @import("cuda_latent.zig").placeAt(&c, .{ .rank = rank, .world = world });
    const kinds = c.kinds[0..c.layers];
    const is_bf16 = c.local_quant == .bf16;
    const part = try expertTableBytes(c.experts, c.latent, c.expert_width, c.shares, c.ownShares(), is_bf16);
    const full = try expertTableBytes(c.experts, c.latent, c.expert_width, 1, 1, is_bf16);
    const mtp_part = try expertTableBytes(c.experts, c.latent, c.expert_width, c.shares, c.ownShares(), false);
    // BF16 shared_experts use `shared_dense` (rank 0 only, already counted in non-routed base).
    const shared = if (is_bf16) @as(u64, 0) else try expertTableBytes(1, c.hidden, c.shared_width, c.shares, c.ownShares(), false);

    var local_mask: u128 = 0;
    var r1_full_mask: u128 = 0;
    for (kinds, 0..) |kind, i| {
        if (kind != .moe) continue;
        const bit = @as(u128, 1) << @intCast(i);
        if (afd.isLocalLayer(i)) local_mask |= bit;
        if (afd.isRank1FullLayer(i)) r1_full_mask |= bit;
    }

    var charge = try rankTableBytes(kinds, local_mask, r1_full_mask, rank, part, full, shared, mtp_part);
    if (rank == 0) {
        var routed: u64 = 0;
        var mtp_routed: u64 = 0;
        var scanned: u64 = 0;
        const paths = try core.checkpoint.shardFiles(scratch, io, dir);
        defer core.checkpoint.freeShardFiles(scratch, paths);
        for (paths) |path| {
            var header = try core.safetensors.Metadata.read(scratch, io, path);
            defer header.deinit();
            for (header.names.keys(), header.names.values()) |name, entry| {
                const n = entry.end - entry.begin;
                scanned = try std.math.add(u64, scanned, n);
                if (isRoutedTensor(name, kinds, c.experts)) {
                    routed = try std.math.add(u64, routed, n);
                } else if (isMtpRoutedTensor(name, c.experts)) {
                    mtp_routed = try std.math.add(u64, mtp_routed, n);
                }
            }
        }
        if (scanned != total) return error.UnexpectedTensor;
        const base_no_routed = total - routed - mtp_routed;
        const mtp_charge = if (mtp_routed > 0) mtp_part else @as(u64, 0);
        charge = try std.math.add(u64, charge, try std.math.add(u64, base_no_routed, mtp_charge));
    }
    std.log.info("nemotron: admission rank {d}/{d}, bf16={}, local_moe={d}, r1_full={d}, weights {d} of {d} bytes", .{
        rank, world, is_bf16, @popCount(local_mask), @popCount(r1_full_mask), charge, total,
    });
    return charge;
}

test "Nemotron admission charges split, peer-only, remote, BF16 and MTP tables separately" {
    const kinds = [_]@import("config.zig").Kind{ .mamba, .moe, .attention, .moe, .moe };
    // local_mask = layer 1 (bit 1), r1_full_mask = layer 3 (bit 3)
    try std.testing.expectEqual(@as(u64, 10), try rankTableBytes(&kinds, 1 << 1, 1 << 3, 0, 10, 20, 1, 10));
    try std.testing.expectEqual(@as(u64, 43), try rankTableBytes(&kinds, 1 << 1, 1 << 3, 1, 10, 20, 1, 10));
    // Non-contiguous mask: layers 1 and 4 local on symmetric TP=2 BF16 (shared=0, mtp=3)
    try std.testing.expectEqual(@as(u64, 20), try rankTableBytes(&kinds, (1 << 1) | (1 << 4), 0, 0, 10, 20, 0, 3));
    try std.testing.expectEqual(@as(u64, 23), try rankTableBytes(&kinds, (1 << 1) | (1 << 4), 0, 1, 10, 20, 0, 3));
    try std.testing.expectEqual(@as(u64, 2 * (32 * 32 / 16 * 9 + 4)), try expertTableBytes(1, 32, 64, 2, 1, false));
    try std.testing.expectEqual(@as(u64, 2 * (32 * 32 * 2)), try expertTableBytes(1, 32, 64, 2, 1, true));
    try std.testing.expectError(error.UnexpectedTensor, expertTableBytes(1, 32, 96, 2, 1, false));
    try std.testing.expectError(error.Overflow, expertTableBytes(std.math.maxInt(usize), 32, 64, 2, 1, false));
    try std.testing.expect(isRoutedTensor("backbone.layers.1.mixer.experts.1.down_proj.weight_scale", &kinds, 2));
    try std.testing.expect(isMtpRoutedTensor("mtp.layers.1.mixer.experts.1.up_proj.weight", 2));
    try std.testing.expect(isMtpRoutedTensor("mtp.layers.1.mixer.experts.1.down_proj.weight_scale", 2));
    try std.testing.expect(!isMtpRoutedTensor("mtp.layers.1.mixer.shared_experts.up_proj.weight", 2));
    for ([_][]const u8{ "mtp.layers.1.mixer.experts.1.up_proj.weight", "backbone.layers.1.mixer.shared_experts.up_proj.weight", "backbone.layers.0.mixer.experts.1.up_proj.weight", "backbone.layers.1.mixer.experts.2.up_proj.weight", "backbone.layers.1.mixer.experts.1.up_proj.weight.bak" }) |name| {
        try std.testing.expect(!isRoutedTensor(name, &kinds, 2));
    }
}
