// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! CUDA DSpark adapter: committed target taps into per-stream speculative heads (Mini 3L & Small 5L).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const dspark = @import("dspark.zig");
const engine = @import("loop_engine.zig");
const cuda_afd = @import("cuda_afd.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const standalone_prior = [_]f64{ 0.55, 0.45, 0.35 };
const afd_prior = [_]f64{ 0.72, 0.62, 0.52, 0.44, 0.36, 0.30, 0.25 };
const afd_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 18.0 },
    .{ .width = 2, .ms = 18.5 },
    .{ .width = 3, .ms = 19.0 },
    .{ .width = 4, .ms = 19.5 },
    .{ .width = 5, .ms = 20.0 },
    .{ .width = 6, .ms = 20.5 },
    .{ .width = 7, .ms = 21.0 },
    .{ .width = 8, .ms = 21.5 },
};

const Entry = struct {
    context: dspark.Context,
    held: [dspark.depth]u32 = undefined,
    count: usize = 0,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    target: *engine.Model,
    kernels: *engine.Kernels,
    context: u32,
    spec: dspark.Spec,
    lane: cuda.qmmf.Lane,
    weights: dspark.Weights,
    head: dspark.Head,
    entries: std.AutoHashMapUnmanaged(*Stream, *Entry) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, target: *engine.Model, kernels: *engine.Kernels, s: cuda.Stream, target_dir: []const u8, dir: []const u8) !*Drafter {
        const out = try gpa.create(Drafter);
        errdefer gpa.destroy(out);
        const mtp = target.w.c.mtp orelse return error.DSparkNotConfigured;
        const spec = try dspark.Spec.fromMtp(target.w.c.text.hidden, mtp);
        const d = target.d;
        var weights = try dspark.load(gpa, io, d, target_dir, dir, target.w.c.text.vocab, target.w.c.text.unpadded_vocab, spec);
        errdefer weights.deinit(gpa);
        var lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10);
        errdefer lane.unload();
        const head = try dspark.Head.init(gpa, d, &weights, &kernels.draft.?, &kernels.glue, .{ .w = target.w, .lane = &lane, .unembed = weights.unembed }, target.context);
        out.* = .{
            .gpa = gpa,
            .target = target,
            .kernels = kernels,
            .d = d,
            .s = s,
            .context = @intCast(target.context),
            .spec = spec,
            .lane = lane,
            .weights = weights,
            .head = head,
        };
        // A Head points at the owners, not the temporary values from load.
        out.head.w = &out.weights;
        out.head.t.lane = &out.lane;
        return out;
    }

    pub fn deinit(out: *Drafter) void {
        out.s.synchronize() catch {};
        var it = out.entries.valueIterator();
        while (it.next()) |entry| {
            entry.*.context.deinit();
            out.gpa.destroy(entry.*);
        }
        out.entries.deinit(out.gpa);
        out.head.deinit(out.gpa);
        out.lane.unload();
        out.weights.deinit(out.gpa);
        out.gpa.destroy(out);
    }

    pub fn reserve(_: *Drafter, streams: u32) !void {
        if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
    }

    pub fn drafter(out: *Drafter) dr.Drafter {
        return .{ .kind = "DSpark", .ptr = out, .vtable = &.{
            .taps = tapsFn,
            .facts = factsFn,
            .open = openFn,
            .absorb = absorbFn,
            .hold = holdFn,
            .held = heldFn,
            .release = releaseFn,
        } };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).spec.tapSlice();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const out = cast(ptr);
        const sp = out.spec;
        const is_afd = out.target.afd != null;
        const default_depth: u32 = if (is_afd) dspark.depth else 2;
        const depth: u32 = @max(1, @min(dspark.depth, cuda_afd.envU32("TF_INK2_DSPARK_DEPTH", default_depth)));
        var total_ring_rows: usize = 0;
        for (0..sp.layers) |li| {
            total_ring_rows += if (sp.local[li]) dspark.local_ring else dspark.globalRing(out.context);
        }
        return .{
            .depth = depth,
            .step_ms = 0,
            .prior = if (is_afd) afd_prior[0..@min(depth, afd_prior.len)] else &standalone_prior,
            .window_costs = if (is_afd) &afd_window_costs else &.{},
            .lane_costs = if (is_afd) &afd_window_costs else &.{},
            .plain_guard = false,
            .fixed_block = true,
            .batched = true,
            .stream_bytes = 2 * total_ring_rows * sp.kvWidth() * 2 + sp.hidden * 2,
        };
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const out = cast(ptr);
        if (out.entries.contains(stream)) return error.DSparkStreamAlreadyOpen;
        if (out.entries.count() >= engine.max_slots) return error.Inkling2TooManyStreams;
        const entry = try out.gpa.create(Entry);
        errdefer out.gpa.destroy(entry);
        entry.* = .{ .context = try dspark.Context.init(out.d, out.spec, out.context) };
        errdefer entry.context.deinit();
        try out.entries.put(out.gpa, stream, entry);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const out = cast(ptr);
        if (out.entries.fetchRemove(stream)) |owned| {
            out.s.synchronize() catch {};
            owned.value.context.deinit();
            out.gpa.destroy(owned.value);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const out = cast(ptr);
        const expected_row_bytes = out.spec.taps_n * out.spec.hidden * 2;
        for (items) |item| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            const f = item.features;
            if (item.rows != null or f.ready != .none or f.space != .device or f.dtype != .bf16 or
                f.row_bytes != expected_row_bytes or f.rows == 0 or f.rows != item.follow.len)
                return error.DraftFeaturesUnsupported;
            try out.head.absorb(out.s, &entry.context, f.buffer + f.offset, item.start, f.rows);
            if (entry.count > 0) {
                cuda_afd.recordDraftRound(entry.count, @min(entry.count, f.rows -| 1));
            }
            entry.count = 0;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const out = cast(ptr);
        if (items.len == 0 or items.len > engine.max_slots) return error.DSparkHoldGeometry;
        var contexts: [engine.max_slots]*dspark.Context = undefined;
        var pending: [engine.max_slots]u32 = undefined;
        var max_depth: usize = 0;
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream) orelse return error.DraftStreamUnknown;
            if (item.lanes != null or item.depth == 0 or item.depth > dspark.depth or
                item.position != entry.context.end + 1) return error.DSparkHoldGeometry;
            contexts[i] = &entry.context;
            pending[i] = item.pending;
            max_depth = @max(max_depth, item.depth);
        }
        var picks: [engine.max_slots * dspark.rows]u32 = undefined;
        try out.head.draftMany(out.s, contexts[0..items.len], pending[0..items.len], max_depth, picks[0 .. items.len * dspark.rows]);
        for (items, 0..) |item, i| {
            const entry = out.entries.get(item.stream).?;
            @memcpy(entry.held[0..item.depth], picks[i * dspark.rows + 1 ..][0..item.depth]);
            entry.count = item.depth;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, destinations: []const []u32) anyerror!void {
        const out = cast(ptr);
        if (streams.len != destinations.len) return error.DraftHeldCount;
        for (streams, destinations) |stream, dest| {
            const entry = out.entries.get(stream) orelse return error.DraftStreamUnknown;
            if (dest.len > entry.count) return error.DraftHeldFewer;
            @memcpy(dest, entry.held[0..dest.len]);
        }
    }
};
