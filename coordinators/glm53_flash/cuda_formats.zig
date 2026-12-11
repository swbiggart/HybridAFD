//! Which stored format a GLM CUDA projection is read in (its recipe against its tensors), and how: csf, FP8 cuts.

const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const fp8 = cuda.fp8;
const projection = @import("cuda_proj.zig");
const afd_policy = @import("afd_policy.zig");
pub const fp8pb = @import("cuda_fp8pb.zig");
pub const mxfp8 = @import("cuda_mxfp8.zig");

const Meta = core.nvfp4.Meta;
const Recipe = core.modelopt.Recipe;

/// A projection's stored format, as the loader reads it.
pub const Format = enum { bf16, nvfp4, nvfp4_csf, nvfp4_csf0, mxfp8, fp8_pb };

/// A projection's tensors as stored: its weight, its scale when it has one, or the csf_32x2_v1 or csf0_v1 parts for it.
pub const Stored = struct {
    weight: Meta,
    scale: ?Meta = null,
    csf: bool = false,
    csf0: ?Csf0Stored = null,
};

/// csf0_v1's two tensors as stored: bases [n] and offsets [n, k/64], both u8.
pub const Csf0Stored = struct { bases: Meta, offsets: Meta };

/// How a checkpoint names its formats: ModelOpt NVFP4, official HF FP8-B128, or MIXED_PRECISION's recipe per module.
pub const Declared = union(enum) {
    nvfp4,
    hf_fp8,
    mixed: ?Recipe,
};

/// Why `of` refuses: an empty shape, a width or block count that overflows, or tensors other than `declared` says.
pub const Refusal = error{ EmptyShape, ShapeOverflow, FormatMismatch };

/// True when `config.json` declares official Hugging Face block-128 FP8 (`quant_method: "fp8"`, `weight_block_size: [128, 128]`).
pub fn isHfFp8(gpa: std.mem.Allocator, config_json: []const u8) bool {
    return afd_policy.isHfFp8Config(gpa, config_json);
}

/// True when `dir/config.json` declares official Hugging Face block-128 FP8.
pub fn isHfFp8File(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(text);
    return isHfFp8(gpa, text);
}

/// The format of `stored`, or its Refusal; the shape is checked before any width or block count is computed from it.
pub fn of(declared: Declared, stored: Stored) Refusal!Format {
    const f = try fromTensors(stored);
    const ok = switch (declared) {
        .nvfp4 => f == .bf16 or f == .nvfp4,
        .hf_fp8 => f == .bf16 or f == .fp8_pb,
        .mixed => |r| if (r) |recipe| switch (recipe) {
            .nvfp4, .w4a16_nvfp4 => f == .nvfp4,
            .nvfp4_csf => f == .nvfp4_csf,
            .nvfp4_csf0, .nvfp4_nz5 => f == .nvfp4_csf0,
            .mxfp8 => f == .mxfp8,
            .fp8_pb_wo => f == .fp8_pb,
            // per-tensor FP8 with a static input scale (#1145's Qwen recipe): GLM's lanes read no such projection
            .fp8 => false,
        } else f == .bf16,
    };
    return if (ok) f else error.FormatMismatch;
}

fn fromTensors(s: Stored) Refusal!Format {
    const w = s.weight;
    if (w.shape.len != 2) return error.FormatMismatch;
    const n = w.shape[0];
    if (n == 0 or w.shape[1] == 0) return error.EmptyShape;
    const k = if (w.dtype == .u8) try checked(std.math.mul(usize, 2, w.shape[1])) else w.shape[1]; // two FP4 codes a byte
    _ = try checked(std.math.mul(usize, n, k));
    switch (w.dtype) {
        .bf16 => return if (s.scale == null and !s.csf and s.csf0 == null) .bf16 else error.FormatMismatch,
        .u8 => {
            if (s.csf0) |c| {
                if (s.csf or s.scale != null or k % 64 != 0) return error.FormatMismatch;
                const bases = c.bases.dtype == .u8 and c.bases.shape.len == 1 and c.bases.shape[0] == n;
                const offsets = c.offsets.dtype == .u8 and c.offsets.shape.len == 2 and c.offsets.shape[0] == n and c.offsets.shape[1] == k / 64;
                return if (bases and offsets) .nvfp4_csf0 else error.FormatMismatch;
            }
            if (s.csf) return if (s.scale == null) .nvfp4_csf else error.FormatMismatch;
            const sc = s.scale orelse return error.FormatMismatch;
            if (sc.dtype != .f8_e4m3 or sc.shape.len != 2 or sc.shape[0] != n) return error.FormatMismatch;
            return if (try checked(std.math.mul(usize, sc.shape[1], core.nvfp4.group)) == k) .nvfp4 else error.FormatMismatch;
        },
        .f8_e4m3 => {
            const sc = s.scale orelse return error.FormatMismatch;
            if (sc.dtype == .u8) return if (k % 32 == 0 and sc.shape.len == 2 and sc.shape[0] == n and sc.shape[1] == k / 32) .mxfp8 else error.FormatMismatch;
            if (sc.dtype != .f32) return error.FormatMismatch;
            const rb = try checked(std.math.add(usize, n, 127)) / 128;
            const cb = try checked(std.math.add(usize, k, 127)) / 128;
            const blocks = switch (sc.shape.len) {
                2 => sc.shape[0] == rb and sc.shape[1] == cb,
                4 => sc.shape[0] == rb and sc.shape[1] == 1 and sc.shape[2] == cb and sc.shape[3] == 1,
                else => false,
            };
            return if (blocks) .fp8_pb else error.FormatMismatch;
        },
        else => return error.FormatMismatch,
    }
}

/// A width or count from checked arithmetic, its overflow refused as error.ShapeOverflow.
fn checked(v: error{Overflow}!usize) error{ShapeOverflow}!usize {
    return v catch error.ShapeOverflow;
}

/// `module`'s NVFP4 linear whose block scales are csf_32x2_v1 parts, decoded into `scales` ([n, k/16] e4m3).
pub fn csfLinear(ck: *core.Checkpoint, module: []const u8, scales: []u8) !core.nvfp4.Linear {
    return (try csfParts(ck, module)).linear(scales);
}

/// A csf_32x2_v1 linear as read from the checkpoint, its scales not yet decoded: `linear` touches no checkpoint state.
pub const Csf = struct {
    parts: core.nvfp4_csf32.Parts,
    n: usize,
    k: usize,
    codes: []const u8,
    global: f32,

    /// The linear with its block scales decoded into `scales` ([n, k/16] e4m3), on any thread.
    pub fn linear(c: Csf, scales: []u8) !core.nvfp4.Linear {
        if (scales.len != try checked(std.math.mul(usize, c.n, c.k)) / core.nvfp4.group) return error.BadNvfp4;
        try core.nvfp4_csf32.decode(c.parts, c.n, c.k / core.nvfp4.group, scales);
        return .{ .n = c.n, .k = c.k, .codes = c.codes, .scales = scales, .global = c.global };
    }
};

/// `module`'s csf_32x2_v1 linear read for `Csf.linear`; it marks each tensor used, so one thread reads them.
pub fn csfParts(ck: *core.Checkpoint, module: []const u8) !Csf {
    var buf: [256]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
    if (w.dtype != .u8 or w.rank != 2) return error.BadNvfp4;
    const n = w.shape[0];
    if (n == 0 or w.shape[1] == 0) return error.EmptyShape;
    const k = try checked(std.math.mul(usize, 2, w.shape[1]));
    if (k % core.nvfp4.group != 0) return error.BadNvfp4;
    var p: core.nvfp4_csf32.Parts = undefined;
    inline for (.{ "bases", "codes", "page_bases", "offsets", "exceptions" }, .{ .u8, .u8, .u32, .u16, .u16 }) |part, dtype| {
        const t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale.csf32_" ++ part, .{module}));
        if (t.dtype != dtype or t.rank != 1) return error.BadNvfp4;
        @field(p, part) = t.bytes;
    }
    const g = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{module}));
    if (g.dtype != .f32 or g.numel() != 1) return error.BadNvfp4;
    _ = try ck.get(try std.fmt.bufPrint(&buf, "{s}.input_scale", .{module})); // the W4A4 math's, unread by W4A16
    return .{ .parts = p, .n = n, .k = k, .codes = w.bytes, .global = std.mem.bytesToValue(f32, g.bytes[0..4]) };
}

/// A csf0_v1 linear as read from the checkpoint: the packers take its scales as stored (experts32.Matrix).
pub const Csf0 = struct {
    n: usize,
    k: usize,
    matrix: cuda.experts32.Matrix,
    global: f32,
};

/// `module`'s csf0_v1 linear; it marks each tensor used, so one thread reads them.
pub fn csf0Linear(ck: *core.Checkpoint, module: []const u8) !Csf0 {
    var buf: [256]u8 = undefined;
    const w = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
    if (w.dtype != .u8 or w.rank != 2) return error.BadNvfp4;
    const n = w.shape[0];
    if (n == 0 or w.shape[1] == 0) return error.EmptyShape;
    const k = try checked(std.math.mul(usize, 2, w.shape[1]));
    if (k % 64 != 0) return error.BadNvfp4;
    const b = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale.csf0_bases", .{module}));
    if (b.dtype != .u8 or b.rank != 1 or b.shape[0] != n) return error.BadNvfp4;
    const o = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale.csf0_codes", .{module}));
    if (o.dtype != .u8 or o.rank != 2 or o.shape[0] != n or o.shape[1] != k / 64) return error.BadNvfp4;
    const g = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{module}));
    if (g.dtype != .f32 or g.numel() != 1) return error.BadNvfp4;
    _ = try ck.get(try std.fmt.bufPrint(&buf, "{s}.input_scale", .{module})); // the W4A4 math's, unread by W4A16
    return .{ .n = n, .k = k, .matrix = .{ .codes = w.bytes, .bases = b.bytes, .offsets = o.bytes }, .global = std.mem.bytesToValue(f32, g.bytes[0..4]) };
}

/// `module`'s NVFP4 linear, scales stored plain; only W4A16_NVFP4 may lack the input_scale (FP4-Local's MTP experts).
pub fn plainLinear(ck: *core.Checkpoint, module: []const u8, declared: Declared) !core.nvfp4.Linear {
    var buf: [256]u8 = undefined;
    if (ck.has(try std.fmt.bufPrint(&buf, "{s}.input_scale", .{module}))) return core.nvfp4.Linear.read(ck, module);
    const w4a16 = switch (declared) {
        .nvfp4, .hf_fp8 => false,
        .mixed => |r| if (r) |recipe| recipe == .w4a16_nvfp4 else false,
    };
    if (!w4a16) return error.NoInputScale;
    const w = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
    const s = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{module}));
    const g = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{module}));
    const d = try core.nvfp4.dims(metaOf(&w), metaOf(&s), metaOf(&g), null);
    return .{ .n = d.n, .k = d.k, .codes = w.bytes, .scales = s.bytes, .global = std.mem.bytesToValue(f32, g.bytes[0..4]) };
}

pub fn metaOf(t: *const core.checkpoint.Tensor) Meta {
    return .{ .dtype = t.dtype, .shape = t.shape[0..t.rank] };
}

/// A projection's part as a rank takes it: tensor `rel` (under the layer, for cutProj), its rows or inputs, or all.
pub const Part = struct { rel: []const u8, rows: ?[2]usize = null, cols: ?[2]usize = null };

/// Layer `i`'s projection `name` of `parts` stacked, as `cut` reads them.
pub fn cutProj(L: anytype, prefix: []const u8, i: u32, parts: []const Part, wants: []const Format, comptime name: []const u8) !projection.Proj {
    var bufs: [3][192]u8 = undefined;
    var mods: [3][]const u8 = undefined;
    if (parts.len == 0 or parts.len > bufs.len) return error.UnreadableFormat; // a tensor, [q_a | kv_a], [q | k | v]
    for (parts, 0..) |q, j| mods[j] = try std.fmt.bufPrint(&bufs[j], "{s}layers.{d}.{s}", .{ prefix, i, q.rel });
    return cut(L, L.ck, mods[0..parts.len], parts, wants, name, .{i});
}

/// Modules `mods` of `ck` cut as `parts`, stacked as `name`: bf16, or FP8 kinds packed for the lane; else refused.
pub fn cut(L: anytype, ck: *core.Checkpoint, mods: []const []const u8, parts: []const Part, wants: []const Format, comptime name: []const u8, args: anytype) !projection.Proj {
    var got: ?Format = null;
    for (mods) |m| {
        const f = try L.formatOne(ck, m, wants);
        if (got != null and got.? != f) {
            std.log.err("{s}: stored as {t}, stacked with a part stored as {t}", .{ m, f, got.? });
            return error.UnreadableFormat;
        }
        got = f;
    }
    var wb: [224]u8 = undefined;
    switch (got.?) {
        .bf16 => {
            for (parts, mods) |q, m| {
                const t = try ck.get(try std.fmt.bufPrint(&wb, "{s}.weight", .{m}));
                if (q.cols) |c| try L.cols(t, c[0], c[1], .bf16) else if (q.rows) |r| try L.rows(t, r[0], r[1], t.dim(0), .bf16) else try L.whole(t, .bf16);
            }
            return .{ .bf16 = try L.put(name, args) };
        },
        .fp8_pb => {
            var stored: [3]fp8pb.Fp8pb = undefined;
            var made: usize = 0;
            defer for (stored[0..made]) |t| t.deinit(L.gpa);
            var shares: [3]fp8pb.Share = undefined;
            for (parts, mods, 0..) |q, m, j| {
                stored[j] = try fp8pb.Fp8pb.read(L.gpa, ck, m);
                made += 1;
                const r = q.rows orelse [2]usize{ 0, stored[j].n };
                const c = q.cols orelse [2]usize{ 0, stored[j].k };
                shares[j] = .{ .p = &stored[j], .lo = r[0], .hi = r[1], .klo = c[0], .khi = c[1] };
            }
            return .{ .fp8g = try fp8g(L, shares[0..parts.len], name, args) };
        },
        .mxfp8 => {
            var stored: [3]mxfp8.Mxfp8 = undefined;
            var shares: [3]mxfp8.Share = undefined;
            for (parts, mods, 0..) |q, m, j| {
                stored[j] = try mxfp8.Mxfp8.read(ck, m);
                const r = q.rows orelse [2]usize{ 0, stored[j].n };
                const c = q.cols orelse [2]usize{ 0, stored[j].k };
                shares[j] = .{ .p = &stored[j], .lo = r[0], .hi = r[1], .klo = c[0], .khi = c[1] };
            }
            return .{ .mxfp8 = try mxLane(L, shares[0..parts.len], name, args) };
        },
        else => return error.UnreadableFormat, // no lane weight here: NVFP4 and csf are read where they are packed
    }
}

/// `shares` packed for the lane as one weight (fp8pb.pack), uploaded as `name`'s codes and scale tiles.
fn fp8g(L: anytype, shares: []const fp8pb.Share, comptime name: []const u8, args: anytype) !cuda.qmmf.Weight {
    const z = fp8pb.sizes(shares) catch |e| {
        std.log.err(name ++ ": a rank's cut leaves the lane's 64-row tiles or 64-input groups", args);
        return e;
    };
    try laneRuns(L, fp8.weight(0, 0, z.n, z.k), name, args);
    const codes = try L.gpa.alloc(u8, z.codes);
    defer L.gpa.free(codes);
    const scales = try L.gpa.alloc(f32, z.scales);
    defer L.gpa.free(scales);
    try fp8pb.pack(L.gpa, shares, codes, scales); // packed apart from L.host, then moved in for each put
    try L.host.appendSlice(L.gpa, codes);
    const c = try L.put(name ++ ".codes", args);
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(scales));
    return fp8.weight(c, try L.put(name ++ ".scales", args), z.n, z.k);
}

/// `shares` packed for the lane as one weight (mxfp8.pack), uploaded as `name`'s codes and scale tiles.
fn mxLane(L: anytype, shares: []const mxfp8.Share, comptime name: []const u8, args: anytype) !cuda.qmmf.Weight {
    const z = mxfp8.sizes(shares) catch |e| {
        std.log.err(name ++ ": a rank's cut leaves a scale byte's 32 inputs or the lane's 64-row tiles", args);
        return e;
    };
    try laneRuns(L, cuda.mxfp8.weight(0, 0, z.n, z.k), name, args);
    const codes = try L.gpa.alloc(u8, z.codes);
    defer L.gpa.free(codes);
    const scales = try L.gpa.alloc(u8, z.scales);
    defer L.gpa.free(scales);
    try mxfp8.pack(L.gpa, shares, codes, scales);
    try L.host.appendSlice(L.gpa, codes);
    const c = try L.put(name ++ ".codes", args);
    try L.host.appendSlice(L.gpa, scales);
    return cuda.mxfp8.weight(c, try L.put(name ++ ".scales", args), z.n, z.k);
}

/// A lane weight of `w`'s shape that the forward's matmul cannot run on this GPU, refused by name before its upload.
fn laneRuns(L: anytype, w: cuda.qmmf.Weight, comptime name: []const u8, args: anytype) !void {
    projection.fits(L.tools.lane, w) catch |e| {
        std.log.err(name ++ ": the lane would sum its K slices in memory on this GPU (clusters need sm_90)", args);
        return e;
    };
}

/// The refusal's text: the module, what the checkpoint declares and what its weight holds.
pub fn describe(buf: []u8, module: []const u8, declared: Declared, stored: Stored) []const u8 {
    const said = switch (declared) {
        .nvfp4 => "NVFP4",
        .hf_fp8 => "FP8-B128",
        .mixed => |r| if (r) |recipe| @tagName(recipe) else "no recipe (bf16)",
    };
    return std.fmt.bufPrint(buf, "{s}: declared {s}, stored {s} {any}", .{ module, said, @tagName(stored.weight.dtype), stored.weight.shape }) catch buf;
}

/// The entry's check (HF FP8-B128 or modelopt.admitRecipes), its table dropped: weights.load reads it again beside the tensors.
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8, why: *core.modelopt.Why) !void {
    if (isHfFp8(gpa, config_json)) return;
    var recipes = try core.modelopt.admitRecipes(gpa, config_json, why);
    defer recipes.deinit();
    if (recipes.has(.nvfp4_csf0) and recipes.has(.nvfp4_nz5)) {
        why.set("ModelOpt MIXED_PRECISION: csf0_v1 modules as both NVFP4 and NVFP4_NZ5, whose codes an engine reads one way", .{});
        return error.UnsupportedQuant;
    }
}

/// A routed expert's NVFP4 linear as read: plain scales, csf_32x2_v1's to decode, csf0_v1's; else refused by name.
pub fn expert(L: anytype, module: []const u8) !Pending {
    var buf: [224]u8 = undefined;
    if (L.ck.has(try std.fmt.bufPrint(&buf, "{s}.weight_scale.csf0_bases", .{module}))) {
        try L.formatIn(L.ck, module, .nvfp4_csf0);
        return .{ .csf0 = csf0Linear(L.ck, module) catch |e| {
            std.log.err("{s}: its csf0_v1 parts do not read as experts32.Matrix has them ({t})", .{ module, e });
            return e;
        } };
    }
    const csf = L.ck.has(try std.fmt.bufPrint(&buf, "{s}.weight_scale.csf32_bases", .{module}));
    try L.formatIn(L.ck, module, if (csf) .nvfp4_csf else .nvfp4);
    if (!csf) return .{ .plain = plainLinear(L.ck, module, L.declaredAs(module)) catch |e| switch (e) {
        error.NoInputScale => {
            std.log.err("{s}: declared NVFP4 (W4A4) but stores no input_scale", .{module});
            return error.UnreadableFormat;
        },
        else => return e,
    } };
    return .{ .csf = csfParts(L.ck, module) catch |e| {
        std.log.err("{s}: its csf_32x2_v1 parts do not read as docs/csf-scale-blocks.md has them ({t})", .{ module, e });
        return e;
    } };
}

/// A routed expert's matrix as the loader's thread read it; `linear` finishes it on any thread (csf scales decoded).
pub const Pending = union(enum) {
    csf: Csf,
    plain: core.nvfp4.Linear,
    csf0: Csf0,

    /// A block 16 linear; csf0_v1's are packed as stored (cuda_load_pack.share32), so a mixed layer's error here.
    pub fn linear(p: Pending, scales: []u8) !core.nvfp4.Linear {
        return switch (p) {
            .csf => |c| c.linear(scales),
            .plain => |l| l,
            .csf0 => error.BadNvfp4,
        };
    }
};

/// config.json's MIXED_PRECISION recipes, or null when it declares none this reader takes (the entry refuses those).
pub fn readRecipes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !?core.modelopt.Recipes {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    // the entry read and admitted config.json: failing to read it here is an error, not a config without recipes
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(text);
    var why: core.modelopt.Why = .{};
    return core.modelopt.admitRecipes(gpa, text, &why) catch |e| switch (e) {
        error.OutOfMemory => return e,
        else => null,
    };
}

const testing = std.testing;

fn meta(dtype: core.checkpoint.DType, shape: []const usize) Meta {
    return .{ .dtype = dtype, .shape = shape };
}

test "official zai-org/GLM-5.3-Flash HF FP8-B128 config admits bf16 and fp8_pb projections" {
    const gpa = testing.allocator;
    var why: core.modelopt.Why = .{};
    const cfg_text =
        \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128], "fmt": "e4m3"}}
    ;
    try testing.expect(isHfFp8(gpa, cfg_text));
    try admit(gpa, cfg_text, &why);
    try testing.expectEqual(Format.bf16, try of(.hf_fp8, .{ .weight = meta(.bf16, &.{ 4096, 4096 }) }));
    try testing.expectEqual(Format.fp8_pb, try of(.hf_fp8, .{ .weight = meta(.f8_e4m3, &.{ 2048, 4096 }), .scale = meta(.f32, &.{ 16, 32 }) }));
    try testing.expectError(error.FormatMismatch, of(.hf_fp8, .{ .weight = meta(.u8, &.{ 2048, 2048 }), .scale = meta(.f8_e4m3, &.{ 2048, 256 }) }));
}
