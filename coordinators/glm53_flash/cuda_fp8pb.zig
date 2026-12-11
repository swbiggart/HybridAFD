//! FP8_PB_WO / HF FP8-B128 (e4m3 codes, fp32 128 x 128 block scales) as a rank's lane weight: read, cut and packed on the host.

const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const fp8 = cuda.fp8;
const formats = @import("cuda_formats.zig");

/// An FP8_PB_WO / HF FP8-B128 projection as stored: e4m3 codes [n, k] and its fp32 128 x 128 block scales, copied out of the file.
pub const Fp8pb = struct {
    n: usize,
    k: usize,
    codes: []const u8,
    scales: []f32,

    /// `module`'s weight and weight_scale (or HF weight_scale_inv) ([Rb, 1, Cb, 1] or [Rb, Cb]), checked as formats.of checks them.
    pub fn read(gpa: std.mem.Allocator, ck: *core.Checkpoint, module: []const u8) !Fp8pb {
        var buf: [256]u8 = undefined;
        const w = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
        const scale_name = try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{module});
        const s = if (ck.has(scale_name))
            try ck.get(scale_name)
        else
            try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{module}));
        _ = formats.of(.{ .mixed = .fp8_pb_wo }, .{ .weight = formats.metaOf(&w), .scale = formats.metaOf(&s) }) catch return error.BadFp8pb;
        const scales = try gpa.alloc(f32, s.numel());
        for (scales, 0..) |*v, j| v.* = @bitCast(std.mem.readInt(u32, s.bytes[4 * j ..][0..4], .little));
        return .{ .n = w.dim(0), .k = w.dim(1), .codes = w.bytes, .scales = scales };
    }

    pub fn deinit(p: Fp8pb, gpa: std.mem.Allocator) void {
        gpa.free(p.scales);
    }
};

/// Rows [lo, hi) and inputs [klo, khi) of a stored projection: one part of a rank's lane weight.
pub const Share = struct { p: *const Fp8pb, lo: usize, hi: usize, klo: usize, khi: usize };

/// The rows and inputs of `parts` stacked, and the bytes and floats its packed codes and scale tiles take.
pub fn sizes(parts: []const Share) error{BadFp8Share}!struct { n: usize, k: usize, codes: usize, scales: usize } {
    if (parts.len == 0) return error.BadFp8Share;
    const k = parts[0].khi -| parts[0].klo;
    var n: usize = 0;
    for (parts) |s| {
        const inside = s.lo < s.hi and s.hi <= s.p.n and s.klo < s.khi and s.khi <= s.p.k;
        // the lane's 64-input groups and 64-row tiles: a cut off them would mix two groups' scales or rows
        if (!inside or s.khi - s.klo != k or s.klo % fp8.group != 0 or k % fp8.group != 0 or (s.hi - s.lo) % 64 != 0) return error.BadFp8Share;
        n = std.math.add(usize, n, s.hi - s.lo) catch return error.BadFp8Share;
    }
    const npad = (std.math.add(usize, n, 127) catch return error.BadFp8Share) / 128 * 128;
    if (n > std.math.maxInt(c_int) or k > std.math.maxInt(c_int) or npad > std.math.maxInt(c_int)) return error.BadFp8Share;
    const codes = std.math.mul(usize, npad, k) catch return error.BadFp8Share;
    return .{ .n = n, .k = k, .codes = codes, .scales = codes / fp8.group };
}

/// `parts` packed one after another in 64-row tiles as the lane's one weight (cuda.fp8's order); padding 0 and 1.
pub fn pack(gpa: std.mem.Allocator, parts: []const Share, codes: []u8, scales: []f32) !void {
    const z = try sizes(parts);
    if (codes.len != z.codes or scales.len != z.scales) return error.BadFp8Share;
    @memset(codes, 0);
    @memset(scales, 1.0);
    const kg = z.k / fp8.group;
    var t0: usize = 0; // tiles written
    for (parts) |s| {
        const n = s.hi - s.lo;
        const npad = fp8.padded(n);
        const cut = try gpa.alloc(u8, n * z.k);
        defer gpa.free(cut);
        for (0..n) |r| @memcpy(cut[r * z.k ..][0..z.k], s.p.codes[(s.lo + r) * s.p.k + s.klo ..][0..z.k]);
        const pc = try gpa.alloc(u8, npad * z.k);
        defer gpa.free(pc);
        fp8.packCodes(pc, cut, n, z.k);
        const ps = try gpa.alloc(f32, npad * kg);
        defer gpa.free(ps);
        fp8.packScalesAt(ps, s.p.scales, s.p.n, s.p.k, s.lo, s.klo, n, z.k);
        const tiles = n / 64;
        @memcpy(codes[t0 * 64 * z.k ..][0 .. tiles * 64 * z.k], pc[0 .. tiles * 64 * z.k]);
        @memcpy(scales[t0 * kg * 64 ..][0 .. tiles * kg * 64], ps[0 .. tiles * kg * 64]);
        t0 += tiles;
    }
}

const testing = std.testing;

/// A packed weight's scale for row `r`, input group `g` (cuda.fp8's tiles [npad/64][kg][64]).
fn tileScale(tiles: []const f32, kg: usize, r: usize, g: usize) f32 {
    return tiles[(r / 64 * kg + g) * 64 + r % 64];
}

fn fp8pbOf(codes: []const u8, scales: []f32, n: usize, k: usize) Fp8pb {
    return .{ .n = n, .k = k, .codes = codes, .scales = scales };
}

test "an FP8_PB_WO or HF FP8-B128 projection reads its block scales as stored, in either shape" {
    const gpa = testing.allocator;
    var codes: [192 * 256]u8 = undefined;
    for (&codes, 0..) |*c, j| c.* = @truncate(j * 13 + 5);
    const inv = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
    const tensors = [_]core.shard_edit.New{
        .{ .name = "a.weight", .dtype = .f8_e4m3, .shape = &.{ 192, 256 }, .bytes = &codes },
        .{ .name = "a.weight_scale", .dtype = .f32, .shape = &.{ 2, 1, 2, 1 }, .bytes = std.mem.sliceAsBytes(&inv) },
        .{ .name = "b.weight", .dtype = .f8_e4m3, .shape = &.{ 192, 256 }, .bytes = &codes },
        .{ .name = "b.weight_scale", .dtype = .f32, .shape = &.{ 2, 2 }, .bytes = std.mem.sliceAsBytes(&inv) },
        .{ .name = "d.weight", .dtype = .f8_e4m3, .shape = &.{ 192, 256 }, .bytes = &codes },
        .{ .name = "d.weight_scale_inv", .dtype = .f32, .shape = &.{ 2, 2 }, .bytes = std.mem.sliceAsBytes(&inv) },
        .{ .name = "c.weight", .dtype = .f8_e4m3, .shape = &.{ 192, 256 }, .bytes = &codes },
        .{ .name = "c.weight_scale", .dtype = .f32, .shape = &.{ 1, 2 }, .bytes = std.mem.sliceAsBytes(inv[0..2]) },
    };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir: [64]u8 = undefined;
    const at = try std.fmt.bufPrint(&dir, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var path: [96]u8 = undefined;
    try core.shard_edit.create(gpa, try std.fmt.bufPrint(&path, "{s}/model.safetensors", .{at}), &.{}, &tensors);
    var ck = try core.Checkpoint.openModel(gpa, testing.io, at);
    defer ck.close();
    inline for (.{ "a", "b", "d" }) |m| {
        const p = try Fp8pb.read(gpa, &ck, m);
        defer p.deinit(gpa);
        try testing.expectEqual(@as(usize, 192), p.n);
        try testing.expectEqual(@as(usize, 256), p.k);
        try testing.expectEqualSlices(u8, &codes, p.codes);
        try testing.expectEqualSlices(f32, &inv, p.scales);
    }
    try testing.expectError(error.BadFp8pb, Fp8pb.read(gpa, &ck, "c")); // one block row for 192 rows
}
