// SPDX-License-Identifier: Apache-2.0
//! Pure-CPU DeepSeek-V4.1 image preprocessing (PNG/JPEG/WebP decode -> Pillow resize/pad -> BF16-rounded 14x14 patches).
//! Zero Metal dependency; shared by the Linux CUDA HybridAFD coordinator to match `dsv41_metal/vision_prepare.zig` 1:1.
const std = @import("std");
const picture = @import("core").picture;

pub const Config = struct {
    patch: u32 = 14,
    ratio: u32 = 3,
    max_tokens: u32 = 1024,
    min_pixels: u32 = 295936,
    max_wh_ratio: ?u32 = null,
    image_token_id: u32 = 129264,

    pub fn patchValues(c: Config) u32 {
        return 3 * c.patch * c.patch;
    }

    pub fn check(c: Config) !void {
        if (c.patch == 0 or c.ratio == 0 or c.max_tokens < 5) return error.InvalidVisionConfig;
        if (c.patch != 14 or c.ratio != 3) return error.UnsupportedVisionGeometry;
    }

    pub fn parseFromDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
        defer a.free(text);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), text, .{});
        if (root != .object) return error.InvalidVisionConfig;
        var c: Config = .{};
        const num = struct {
            fn f(o: std.json.ObjectMap, key: []const u8) ?f64 {
                const x = o.get(key) orelse return null;
                return switch (x) {
                    .integer => |i| @floatFromInt(i),
                    .float => |fl| fl,
                    else => null,
                };
            }
        }.f;
        if (num(root.object, "image_token_id")) |x| {
            if (x < 0 or x > @as(f64, std.math.maxInt(u32))) return error.InvalidVisionConfig;
            c.image_token_id = @intFromFloat(x);
        }
        if (root.object.get("vision_config")) |v| if (v == .object) {
            if (num(v.object, "patch_size")) |x| {
                if (x <= 0 or x > 256) return error.InvalidVisionConfig;
                c.patch = @intFromFloat(x);
            }
            if (num(v.object, "downsample_ratio")) |x| {
                if (x <= 0 or x > 64) return error.InvalidVisionConfig;
                c.ratio = @intFromFloat(x);
            }
            if (num(v.object, "max_image_tokens")) |x| {
                if (x < 5 or x > 65536) return error.InvalidVisionConfig;
                c.max_tokens = @intFromFloat(x);
            }
            if (num(v.object, "min_pixels")) |x| {
                if (x < 0 or x > @as(f64, std.math.maxInt(u32))) return error.InvalidVisionConfig;
                c.min_pixels = @intFromFloat(x);
            }
            if (num(v.object, "max_wh_ratio")) |x| {
                if (x <= 0 or x > 1024) return error.InvalidVisionConfig;
                c.max_wh_ratio = @intFromFloat(x);
            }
        };
        try c.check();
        return c;
    }
};

/// Virtual id base matching TensorFold `vision_prep.zig` (Engram treats >= vbase as dead).
pub const vbase: u32 = 1 << 24;

pub fn isVid(id: u32) bool {
    return id >= vbase;
}

/// Deterministic virtual id for position `p` of an image with identity `hash` (matches TensorFold `vision_prep.vid`).
pub fn vid(hash: u64, p: u32) u32 {
    var h = std.hash.Wyhash.init(0x6d6167);
    h.update(std.mem.asBytes(&hash));
    h.update(std.mem.asBytes(&p));
    const x: u32 = @truncate(h.final());
    return vbase + x % (std.math.maxInt(u32) - vbase);
}

pub const Prepared = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, hash: u64 };
pub const Error = picture.Error || error{ OutOfMemory, TooFewTokens };

const tag: u64 = 0x6473_7634_3176;

pub fn llmGrid(gh: u32, gw: u32, ratio: u32) [2]u32 {
    return .{ (gh + ratio - 1) / ratio, (gw + ratio - 1) / ratio };
}

pub fn spanTokens(lh: u32, lw: u32) u32 {
    return lh * (lw + 1) + 2;
}

const Plan = struct { height: u32, width: u32, vit_h: u32, vit_w: u32, llm_h: u32, llm_w: u32 };

fn solve(height: f64, width: f64, patch: u32, ratio: u32, max_n: u32) [2]u32 {
    const r = height / width;
    const max_w = @sqrt(@as(f64, @floatFromInt(max_n - 2)) / r + 0.25) - 0.5;
    const max_h = max_w * r;
    const cell: u32 = patch * ratio;
    if (max_w < 1.0) return .{ (max_n - 2) / 2 * cell, cell };
    if (max_h < 1.0) return .{ cell, (max_n - 3) * cell };
    const c: f64 = @floatFromInt(cell);
    const beta = @min(@floor(max_w) * c / width, @floor(max_h) * c / height);
    const p: f64 = @floatFromInt(patch);
    return .{
        @as(u32, @intFromFloat(@floor(height * beta / p))) * patch,
        @as(u32, @intFromFloat(@floor(width * beta / p))) * patch,
    };
}

fn plan(width_in: u32, height_in: u32, cfg: Config) Plan {
    var w: f64 = @floatFromInt(width_in);
    var h: f64 = @floatFromInt(height_in);
    if (cfg.max_wh_ratio) |r| if (w > h * @as(f64, @floatFromInt(r))) {
        w = h * @as(f64, @floatFromInt(r));
    };
    if (w * h > 0 and w * h < @as(f64, @floatFromInt(cfg.min_pixels))) {
        const ratio = @sqrt(@as(f64, @floatFromInt(cfg.min_pixels)) / (w * h));
        w = @floatFromInt(@as(u64, @intFromFloat(w * ratio)));
        h = @floatFromInt(@as(u64, @intFromFloat(h * ratio)));
    }
    const p = cfg.patch;
    var bw: u32 = @as(u32, @intFromFloat(@ceil(w / @as(f64, @floatFromInt(p))))) * p;
    var bh: u32 = @as(u32, @intFromFloat(@ceil(h / @as(f64, @floatFromInt(p))))) * p;
    var g = llmGrid(bh / p, bw / p, cfg.ratio);
    if (spanTokens(g[0], g[1]) > cfg.max_tokens) {
        const s = solve(h, w, p, cfg.ratio, cfg.max_tokens);
        bh = s[0];
        bw = s[1];
        g = llmGrid(bh / p, bw / p, cfg.ratio);
    }
    return .{ .height = bh, .width = bw, .vit_h = bh / p, .vit_w = bw / p, .llm_h = g[0], .llm_w = g[1] };
}

fn roundEven(x: f64) u32 {
    const f = @floor(x);
    const d = x - f;
    const i: u32 = @intFromFloat(f);
    if (d > 0.5) return i + 1;
    if (d < 0.5) return i;
    return if (i % 2 == 0) i else i + 1;
}

fn contain(w: u32, h: u32, bw: u32, bh: u32) [2]u32 {
    const im: f64 = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h));
    const dest: f64 = @as(f64, @floatFromInt(bw)) / @as(f64, @floatFromInt(bh));
    if (im == dest) return .{ bw, bh };
    if (im > dest) {
        const nh = @max(1, roundEven(@as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(w)) * @as(f64, @floatFromInt(bw))));
        return .{ bw, nh };
    }
    const nw = @max(1, roundEven(@as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h)) * @as(f64, @floatFromInt(bh))));
    return .{ nw, bh };
}

fn padOffset(gap: u32) u32 {
    return roundEven(@as(f64, @floatFromInt(gap)) * 0.5);
}

fn bf16RoundRne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7F80_0000) == 0x7F80_0000) {
        return @truncate((bits >> 16) | if ((bits & 0x007F_FFFF) != 0) @as(u32, 0x0040) else 0);
    }
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

fn bf16Value(v: f32) f32 {
    return @bitCast(@as(u32, bf16RoundRne(v)) << 16);
}

fn patches(rgb: []const u8, height: u32, width: u32, p: u32, out: []f32) void {
    const nh = height / p;
    const nw = width / p;
    for (0..nh) |by| for (0..nw) |bx| for (0..3) |c| for (0..p) |y| for (0..p) |x| {
        const v: f32 = @floatFromInt(rgb[((by * p + y) * width + bx * p + x) * 3 + c]);
        const t = ((v / 255.0) - 0.5) / 0.5;
        out[((by * nw + bx) * 3 + c) * p * p + y * p + x] = bf16Value(t);
    };
}

pub fn prepare(io: std.Io, gpa: std.mem.Allocator, bytes: []const u8, max_tokens: u32, cfg: Config) Error!Prepared {
    var c = cfg;
    c.max_tokens = @min(max_tokens, cfg.max_tokens);
    if (c.max_tokens < 5) return error.TooFewTokens;
    var src = try picture.decode(io, gpa, bytes);
    defer src.deinit(gpa);
    const pl = plan(@intCast(src.width), @intCast(src.height), c);
    const canvas = try gpa.alloc(u8, @as(usize, pl.height) * pl.width * 3);
    defer gpa.free(canvas);
    const view = picture.resample.View.of(src.pixels, src.width, src.height);
    if (c.max_wh_ratio) |r| if (src.width >= @as(usize, r) * src.height) {
        try picture.resample.into(gpa, .pillow, view, pl.width, pl.height, canvas);
        return finish(gpa, canvas, pl, bytes, c);
    };
    const fit = contain(@intCast(src.width), @intCast(src.height), pl.width, pl.height);
    @memset(canvas, 127);
    const resized = try gpa.alloc(u8, @as(usize, fit[0]) * fit[1] * 3);
    defer gpa.free(resized);
    try picture.resample.into(gpa, .pillow, view, fit[0], fit[1], resized);
    const x0: usize = if (fit[0] != pl.width) padOffset(pl.width - fit[0]) else 0;
    const y0: usize = if (fit[0] == pl.width and fit[1] != pl.height) padOffset(pl.height - fit[1]) else 0;
    for (0..fit[1]) |y| @memcpy(canvas[((y0 + y) * pl.width + x0) * 3 ..][0 .. fit[0] * 3], resized[y * fit[0] * 3 ..][0 .. fit[0] * 3]);
    return finish(gpa, canvas, pl, bytes, c);
}

fn finish(gpa: std.mem.Allocator, canvas: []const u8, pl: Plan, bytes: []const u8, c: Config) Error!Prepared {
    const px = try gpa.alloc(f32, @as(usize, pl.vit_h) * pl.vit_w * c.patchValues());
    patches(canvas, pl.height, pl.width, c.patch, px);
    const grid = [2]u32{ pl.vit_h, pl.vit_w };
    return .{
        .pixels = px,
        .gh = pl.vit_h,
        .gw = pl.vit_w,
        .tokens = spanTokens(pl.llm_h, pl.llm_w),
        .hash = picture.identity.withGrid(picture.identity.ofBytes(tag, bytes), grid),
    };
}
