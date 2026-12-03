// SPDX-License-Identifier: Apache-2.0
//! Shared zero-dependency Autotuning table loader (`hybridafd.tuning.v1`) and
//! `MTLFunctionConstantValues` pipeline specialization helper for all HybridAFD
//! Apple Silicon Metal 4 serving workers (`mxfp4`, `nvfp4`, `affine4`, `affine8`).
//!
//! Resolution order:
//!   1. Explicit `--tuning <path>` CLI flag
//!   2. `HYBRIDAFD_TUNING_JSON` environment variable
//!   3. Auto-discovered `tuning/<chip_slug>_<quant_slug>.json`
//!   4. Shared fallback `tuning/defaults.json`
//!   5. Built-in verified safe defaults (always available, zero startup failure)
const std = @import("std");
const mtl = @import("metal");

const Allocator = std.mem.Allocator;
const objc = mtl.objc;

extern "c" fn sysctlbyname(
    name: [*:0]const u8,
    oldp: ?*anyopaque,
    oldlenp: *usize,
    newp: ?*const anyopaque,
    newlen: usize,
) c_int;

/// Metal SDK `MTLDataType` enum constants (`Float == 3`, `UInt == 33`).
const MTL_DATA_TYPE_FLOAT: usize = 3;
const MTL_DATA_TYPE_UINT: usize = 33;

pub const MAX_BUCKETS: usize = 16;

pub const TuningBucket = struct {
    batch: u32,
    sg_per_tg: u32,
    rps: u32,
    k_unroll: u32,
    stage_x: u32,

    pub fn sameCfg(a: TuningBucket, b: TuningBucket) bool {
        return a.sg_per_tg == b.sg_per_tg and
            a.rps == b.rps and
            a.k_unroll == b.k_unroll and
            a.stage_x == b.stage_x;
    }
};

pub fn defaultBucket(quant_slug: []const u8, is_down: bool) TuningBucket {
    if (std.mem.eql(u8, quant_slug, "affine4")) {
        return if (is_down)
            .{ .batch = 1, .sg_per_tg = 1, .rps = 4, .k_unroll = 1, .stage_x = 0 }
        else
            .{ .batch = 1, .sg_per_tg = 4, .rps = 2, .k_unroll = 1, .stage_x = 0 };
    }
    if (std.mem.eql(u8, quant_slug, "affine8")) {
        return if (is_down)
            .{ .batch = 1, .sg_per_tg = 8, .rps = 4, .k_unroll = 1, .stage_x = 0 }
        else
            .{ .batch = 1, .sg_per_tg = 2, .rps = 2, .k_unroll = 1, .stage_x = 0 };
    }
    if (std.mem.eql(u8, quant_slug, "nvfp4")) {
        return if (is_down)
            .{ .batch = 1, .sg_per_tg = 4, .rps = 4, .k_unroll = 1, .stage_x = 0 }
        else
            .{ .batch = 1, .sg_per_tg = 2, .rps = 2, .k_unroll = 1, .stage_x = 0 };
    }
    // Default MXFP4 (g32) verified baseline
    return if (is_down)
        .{ .batch = 1, .sg_per_tg = 4, .rps = 4, .k_unroll = 1, .stage_x = 0 }
    else
        .{ .batch = 1, .sg_per_tg = 2, .rps = 2, .k_unroll = 1, .stage_x = 0 };
}

fn quantMatches(entry_quant: []const u8, quant_slug: []const u8) bool {
    if (entry_quant.len == 0 or quant_slug.len == 0) return true;
    if (std.mem.eql(u8, entry_quant, quant_slug)) return true;
    if (std.mem.startsWith(u8, entry_quant, quant_slug)) return true;
    return false;
}

pub const TuningConfig = struct {
    loaded: bool = false,
    path_buf: [256]u8 = @splat(0),
    path_len: usize = 0,
    quant_buf: [32]u8 = @splat(0),
    quant_len: usize = 0,
    chip_slug_buf: [64]u8 = @splat(0),
    chip_slug_len: usize = 0,
    shape_buf: [64]u8 = @splat(0),
    shape_len: usize = 0,
    nax_min_rows: ?u32 = null,
    xmma_decode: ?bool = null,
    gu_buckets: [MAX_BUCKETS]TuningBucket = undefined,
    gu_len: usize = 0,
    dc_buckets: [MAX_BUCKETS]TuningBucket = undefined,
    dc_len: usize = 0,

    pub fn sourcePath(self: *const TuningConfig) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    pub fn quantSlug(self: *const TuningConfig) []const u8 {
        return self.quant_buf[0..self.quant_len];
    }

    pub fn tableChipSlug(self: *const TuningConfig) []const u8 {
        return self.chip_slug_buf[0..self.chip_slug_len];
    }

    pub fn matchedShape(self: *const TuningConfig) []const u8 {
        return self.shape_buf[0..self.shape_len];
    }

    pub fn bucketFor(self: *const TuningConfig, is_down: bool, n_rows: u32) ?TuningBucket {
        const slice = if (is_down) self.dc_buckets[0..self.dc_len] else self.gu_buckets[0..self.gu_len];
        if (slice.len == 0) return null;
        var best: ?TuningBucket = null;
        var max_b: TuningBucket = slice[0];
        for (slice) |b| {
            if (b.batch > max_b.batch) max_b = b;
            if (b.batch >= n_rows) {
                if (best == null or b.batch < best.?.batch) best = b;
            }
        }
        return best orelse max_b;
    }

    pub fn bucketForOrDefault(self: *const TuningConfig, is_down: bool, n_rows: u32) TuningBucket {
        return self.bucketFor(is_down, n_rows) orelse defaultBucket(self.quantSlug(), is_down);
    }

    pub fn detectChipSlug(out: []u8) []const u8 {
        var raw: [128]u8 = @splat(0);
        var sz: usize = raw.len - 1;
        if (sysctlbyname("machdep.cpu.brand_string", &raw, &sz, null, 0) != 0 or sz == 0) {
            const fallback = "apple_silicon";
            const n = @min(fallback.len, out.len);
            @memcpy(out[0..n], fallback[0..n]);
            return out[0..n];
        }
        var len: usize = 0;
        var prev_us = true;
        for (raw[0..sz]) |c| {
            if (c == 0) break;
            const lower: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
            const is_alnum = (lower >= 'a' and lower <= 'z') or (lower >= '0' and lower <= '9');
            if (is_alnum) {
                if (len < out.len) {
                    out[len] = lower;
                    len += 1;
                }
                prev_us = false;
            } else if (!prev_us and len < out.len) {
                out[len] = '_';
                len += 1;
                prev_us = true;
            }
        }
        while (len > 0 and out[len - 1] == '_') len -= 1;
        if (len == 0) {
            const fallback = "apple_silicon";
            const n = @min(fallback.len, out.len);
            @memcpy(out[0..n], fallback[0..n]);
            return out[0..n];
        }
        return out[0..len];
    }

    fn readSmallFile(a: Allocator, path: []const u8) ?[]u8 {
        if (path.len == 0 or path.len >= 4095) return null;
        var path_z: [4096:0]u8 = @splat(0);
        @memcpy(path_z[0..path.len], path);
        const fp = std.c.fopen(&path_z, "rb") orelse return null;
        defer _ = std.c.fclose(fp);
        var out: std.ArrayListUnmanaged(u8) = .empty;
        errdefer out.deinit(a);
        const max_cfg: usize = 32 * 1024 * 1024;
        var chunk: [65536]u8 = undefined;
        while (out.items.len < max_cfg) {
            const want = @min(chunk.len, max_cfg - out.items.len);
            const n = std.c.fread(&chunk, 1, want, fp);
            if (n == 0) break;
            out.appendSlice(a, chunk[0..n]) catch return null;
        }
        if (out.items.len == 0) return null;
        return out.toOwnedSlice(a) catch null;
    }

    fn parseJsonUint(haystack: []const u8, key: []const u8) ?u32 {
        var pat_buf: [64]u8 = undefined;
        if (key.len + 2 > pat_buf.len) return null;
        pat_buf[0] = '"';
        @memcpy(pat_buf[1 .. 1 + key.len], key);
        pat_buf[1 + key.len] = '"';
        const pat = pat_buf[0 .. key.len + 2];
        const k = std.mem.indexOf(u8, haystack, pat) orelse return null;
        var i = k + pat.len;
        while (i < haystack.len and haystack[i] != ':') : (i += 1) {}
        if (i >= haystack.len) return null;
        i += 1;
        while (i < haystack.len and (haystack[i] == ' ' or haystack[i] == '\t' or haystack[i] == '\n' or haystack[i] == '\r')) : (i += 1) {}
        const start = i;
        while (i < haystack.len and haystack[i] >= '0' and haystack[i] <= '9') : (i += 1) {}
        if (i == start) return null;
        return std.fmt.parseInt(u32, haystack[start..i], 10) catch null;
    }

    fn parseJsonBool(haystack: []const u8, key: []const u8) ?bool {
        var pat_buf: [64]u8 = undefined;
        if (key.len + 2 > pat_buf.len) return null;
        pat_buf[0] = '"';
        @memcpy(pat_buf[1 .. 1 + key.len], key);
        pat_buf[1 + key.len] = '"';
        const pat = pat_buf[0 .. key.len + 2];
        const k = std.mem.indexOf(u8, haystack, pat) orelse return null;
        var i = k + pat.len;
        while (i < haystack.len and haystack[i] != ':') : (i += 1) {}
        if (i >= haystack.len) return null;
        i += 1;
        while (i < haystack.len and (haystack[i] == ' ' or haystack[i] == '\t' or haystack[i] == '\n' or haystack[i] == '\r')) : (i += 1) {}
        if (std.mem.startsWith(u8, haystack[i..], "true")) return true;
        if (std.mem.startsWith(u8, haystack[i..], "false")) return false;
        return null;
    }

    fn parseJsonStr(haystack: []const u8, key: []const u8) ?[]const u8 {
        var pat_buf: [64]u8 = undefined;
        if (key.len + 2 > pat_buf.len) return null;
        pat_buf[0] = '"';
        @memcpy(pat_buf[1 .. 1 + key.len], key);
        pat_buf[1 + key.len] = '"';
        const pat = pat_buf[0 .. key.len + 2];
        const k = std.mem.indexOf(u8, haystack, pat) orelse return null;
        var i = k + pat.len;
        while (i < haystack.len and haystack[i] != ':') : (i += 1) {}
        if (i >= haystack.len) return null;
        i += 1;
        while (i < haystack.len and haystack[i] != '"') : (i += 1) {}
        if (i >= haystack.len) return null;
        const start = i + 1;
        i = start;
        while (i < haystack.len and haystack[i] != '"') : (i += 1) {}
        if (i >= haystack.len) return null;
        return haystack[start..i];
    }

    pub fn parseFromJson(
        text: []const u8,
        path: []const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
    ) TuningConfig {
        var out: TuningConfig = .{};
        const qn = @min(quant_slug.len, out.quant_buf.len);
        @memcpy(out.quant_buf[0..qn], quant_slug[0..qn]);
        out.quant_len = qn;

        const doc_quant = parseJsonStr(text, "quant") orelse "";
        if (parseJsonStr(text, "chip_slug")) |cs| {
            const cn = @min(cs.len, out.chip_slug_buf.len);
            @memcpy(out.chip_slug_buf[0..cn], cs[0..cn]);
            out.chip_slug_len = cn;
        }
        out.nax_min_rows = parseJsonUint(text, "nax_min_rows");
        out.xmma_decode = parseJsonBool(text, "xmma_decode");

        // Two-pass filter when preferred_shape is specified: first pass matches exact shape,
        // second pass accepts any shape matching quant_slug if exact shape had no entries.
        const max_passes: usize = if (preferred_shape != null) 2 else 1;
        var pass: usize = 0;
        while (pass < max_passes) : (pass += 1) {
            const require_shape = (pass == 0 and preferred_shape != null);
            if (std.mem.indexOf(u8, text, "\"entries\"")) |epos| {
                if (std.mem.indexOfScalarPos(u8, text, epos, '[')) |arr_start| {
                    var cur = arr_start + 1;
                    while (cur < text.len) {
                        const b1 = std.mem.indexOfScalarPos(u8, text, cur, '{') orelse break;
                        var depth: i32 = 0;
                        var b2: usize = b1;
                        while (b2 < text.len) : (b2 += 1) {
                            if (text[b2] == '{') {
                                depth += 1;
                            } else if (text[b2] == '}') {
                                depth -= 1;
                                if (depth == 0) break;
                            }
                        }
                        if (depth != 0) break;
                        const obj = text[b1 .. b2 + 1];
                        const parity_ok = parseJsonBool(obj, "parity_ok") orelse true;
                        if (parity_ok) {
                            const entry_quant = parseJsonStr(obj, "quant") orelse doc_quant;
                            const entry_shape = parseJsonStr(obj, "shape") orelse "";
                            const shape_ok = if (require_shape)
                                std.mem.eql(u8, entry_shape, preferred_shape.?)
                            else
                                true;
                            const q_ok = if (parseJsonStr(obj, "quant") != null)
                                quantMatches(entry_quant, quant_slug)
                            else
                                (require_shape or quantMatches(doc_quant, quant_slug));
                            if (shape_ok and q_ok) {
                                const op = parseJsonStr(obj, "op") orelse "";
                                const batch = parseJsonUint(obj, "batch") orelse 0;
                                const sg = parseJsonUint(obj, "sg_per_tg") orelse 0;
                                const rps = parseJsonUint(obj, "rps") orelse 0;
                                const ku = parseJsonUint(obj, "k_unroll") orelse 1;
                                const sx = parseJsonUint(obj, "stage_x") orelse 0;
                                if (batch > 0 and sg > 0 and rps > 0) {
                                    const bkt: TuningBucket = .{
                                        .batch = batch,
                                        .sg_per_tg = sg,
                                        .rps = rps,
                                        .k_unroll = ku,
                                        .stage_x = sx,
                                    };
                                    if (std.mem.eql(u8, op, "gate_up_glu") and out.gu_len < out.gu_buckets.len) {
                                        out.gu_buckets[out.gu_len] = bkt;
                                        out.gu_len += 1;
                                        if (out.shape_len == 0 and entry_shape.len > 0) {
                                            const sn = @min(entry_shape.len, out.shape_buf.len);
                                            @memcpy(out.shape_buf[0..sn], entry_shape[0..sn]);
                                            out.shape_len = sn;
                                        }
                                    } else if (std.mem.eql(u8, op, "down_combine") and out.dc_len < out.dc_buckets.len) {
                                        out.dc_buckets[out.dc_len] = bkt;
                                        out.dc_len += 1;
                                        if (out.shape_len == 0 and entry_shape.len > 0) {
                                            const sn = @min(entry_shape.len, out.shape_buf.len);
                                            @memcpy(out.shape_buf[0..sn], entry_shape[0..sn]);
                                            out.shape_len = sn;
                                        }
                                    }
                                }
                            }
                        }
                        cur = b2 + 1;
                    }
                }
            }
            if (out.gu_len > 0 or out.dc_len > 0) break;
        }

        if (out.gu_len > 0 or out.dc_len > 0 or out.nax_min_rows != null or out.xmma_decode != null) {
            out.loaded = true;
            const n = @min(path.len, out.path_buf.len);
            @memcpy(out.path_buf[0..n], path[0..n]);
            out.path_len = n;
        }
        return out;
    }

    pub fn load(
        a: Allocator,
        explicit_path: ?[]const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
    ) TuningConfig {
        var chip_buf: [64]u8 = undefined;
        const slug = detectChipSlug(&chip_buf);
        var auto_buf: [128]u8 = undefined;
        const auto_path = std.fmt.bufPrint(&auto_buf, "tuning/{s}_{s}.json", .{ slug, quant_slug }) catch "tuning/defaults.json";

        const candidates: [4]?[]const u8 = .{
            explicit_path,
            if (std.c.getenv("HYBRIDAFD_TUNING_JSON")) |ev| std.mem.span(ev) else null,
            auto_path,
            "tuning/defaults.json",
        };
        for (&candidates) |opt_path| {
            const p = opt_path orelse continue;
            if (p.len == 0) continue;
            if (readSmallFile(a, p)) |content| {
                defer a.free(content);
                const parsed = parseFromJson(content, p, quant_slug, preferred_shape);
                if (parsed.loaded) return parsed;
            }
        }
        var fallback: TuningConfig = .{};
        const qn = @min(quant_slug.len, fallback.quant_buf.len);
        @memcpy(fallback.quant_buf[0..qn], quant_slug[0..qn]);
        fallback.quant_len = qn;
        return fallback;
    }
};

pub const SpecializeError = error{ NoFunction, PipelineBuild };

/// Specialize a Metal compute pipeline via `MTLFunctionConstantValues` for the
/// 4 compile-time autotuning constants `(CFG_SG_PER_TG, CFG_RPS, CFG_K_UNROLL, CFG_STAGE_X)`
/// plus optional index-4 constant (e.g. `CFG_FP4_MODE`: 0 = MXFP4 g32, 1 = NVFP4 g16).
pub fn compileSpecializedPipelineEx(
    device: mtl.Device,
    lib: mtl.Library,
    fn_name: []const u8,
    cfg: TuningBucket,
    extra_const4: ?u32,
) SpecializeError!mtl.Pipeline {
    return compileSpecializedPipelineEx2(device, lib, fn_name, cfg, extra_const4, null);
}

pub fn compileSpecializedPipelineEx2(
    device: mtl.Device,
    lib: mtl.Library,
    fn_name: []const u8,
    cfg: TuningBucket,
    extra_const4: ?u32,
    extra_const5: ?u32,
) SpecializeError!mtl.Pipeline {
    return compileSpecializedPipelineEx3(device, lib, fn_name, cfg, extra_const4, extra_const5, null);
}

pub fn compileSpecializedPipelineEx3(
    device: mtl.Device,
    lib: mtl.Library,
    fn_name: []const u8,
    cfg: TuningBucket,
    extra_const4: ?u32,
    extra_const5: ?u32,
    extra_const6: ?f32,
) SpecializeError!mtl.Pipeline {
    const fcv = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLFunctionConstantValues"), "alloc", .{}), "init", .{});
    defer objc.release(fcv);

    var c0: u32 = cfg.sg_per_tg;
    var c1: u32 = cfg.rps;
    var c2: u32 = cfg.k_unroll;
    var c3: u32 = cfg.stage_x;
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c0)), MTL_DATA_TYPE_UINT, @as(usize, 0) });
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c1)), MTL_DATA_TYPE_UINT, @as(usize, 1) });
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c2)), MTL_DATA_TYPE_UINT, @as(usize, 2) });
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c3)), MTL_DATA_TYPE_UINT, @as(usize, 3) });
    if (extra_const4) |v4| {
        var c4: u32 = v4;
        objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c4)), MTL_DATA_TYPE_UINT, @as(usize, 4) });
    }
    if (extra_const5) |v5| {
        var c5: u32 = v5;
        objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c5)), MTL_DATA_TYPE_UINT, @as(usize, 5) });
    }
    if (extra_const6) |v6| {
        var c6: f32 = v6;
        objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&c6)), MTL_DATA_TYPE_FLOAT, @as(usize, 6) });
    }

    const name_str = objc.string(fn_name);
    defer objc.release(name_str);

    var fn_err: ?objc.Id = null;
    const func = objc.msg(?objc.Id, lib.id, "newFunctionWithName:constantValues:error:", .{ name_str, fcv, &fn_err }) orelse {
        std.log.err("tuning_loader: specialized function {s} failed: {s}", .{ fn_name, objc.errorText(fn_err) });
        return error.NoFunction;
    };
    defer objc.release(func);

    const desc = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
    defer objc.release(desc);
    objc.msg(void, desc, "setComputeFunction:", .{func});
    objc.msg(void, desc, "setSupportIndirectCommandBuffers:", .{false});

    var pipe_err: ?objc.Id = null;
    const pid = objc.msg(
        ?objc.Id,
        device.id,
        "newComputePipelineStateWithDescriptor:options:reflection:error:",
        .{ desc, @as(usize, 0), @as(?*anyopaque, null), &pipe_err },
    ) orelse {
        std.log.err("tuning_loader: specialized pipeline {s} failed: {s}", .{ fn_name, objc.errorText(pipe_err) });
        return error.PipelineBuild;
    };
    return .{ .id = pid };
}

pub fn compileSpecializedPipeline(
    device: mtl.Device,
    lib: mtl.Library,
    fn_name: []const u8,
    cfg: TuningBucket,
) SpecializeError!mtl.Pipeline {
    return compileSpecializedPipelineEx(device, lib, fn_name, cfg, null);
}

pub const SpecializedEntry = struct {
    cfg: TuningBucket,
    pipe: mtl.Pipeline,
};

/// Pre-specialized table of deduplicated `MTLComputePipelineState` instances for one op
/// (`gate_up_glu` or `down_combine`), compiled once at worker boot in < 1 ms and selected
/// by `n_rows` on the hot path with zero allocations and zero runtime branches in device code.
pub const SpecializedTable = struct {
    buckets: [MAX_BUCKETS]TuningBucket = undefined,
    bucket_pipe_idx: [MAX_BUCKETS]u8 = @splat(0),
    bucket_len: usize = 0,
    pipes: [MAX_BUCKETS]SpecializedEntry = undefined,
    pipe_len: usize = 0,

    pub fn init(
        device: mtl.Device,
        lib: mtl.Library,
        fn_name: []const u8,
        tuning: *const TuningConfig,
        is_down: bool,
    ) SpecializeError!SpecializedTable {
        return initWithConst4(device, lib, fn_name, tuning, is_down, null);
    }

    pub fn initWithConst4(
        device: mtl.Device,
        lib: mtl.Library,
        fn_name: []const u8,
        tuning: *const TuningConfig,
        is_down: bool,
        extra_const4: ?u32,
    ) SpecializeError!SpecializedTable {
        return initWithConsts(device, lib, fn_name, tuning, is_down, extra_const4, null);
    }

    pub fn initWithConsts(
        device: mtl.Device,
        lib: mtl.Library,
        fn_name: []const u8,
        tuning: *const TuningConfig,
        is_down: bool,
        extra_const4: ?u32,
        extra_const5: ?u32,
    ) SpecializeError!SpecializedTable {
        return initWithConstsEx(device, lib, fn_name, tuning, is_down, extra_const4, extra_const5, null);
    }

    pub fn initWithConstsEx(
        device: mtl.Device,
        lib: mtl.Library,
        fn_name: []const u8,
        tuning: *const TuningConfig,
        is_down: bool,
        extra_const4: ?u32,
        extra_const5: ?u32,
        extra_const6: ?f32,
    ) SpecializeError!SpecializedTable {
        var out: SpecializedTable = .{};
        errdefer out.deinit();

        const src_buckets = if (is_down)
            tuning.dc_buckets[0..tuning.dc_len]
        else
            tuning.gu_buckets[0..tuning.gu_len];

        if (src_buckets.len == 0) {
            const def = defaultBucket(tuning.quantSlug(), is_down);
            out.buckets[0] = def;
            out.bucket_pipe_idx[0] = 0;
            out.bucket_len = 1;
            out.pipes[0] = .{
                .cfg = def,
                .pipe = try compileSpecializedPipelineEx3(device, lib, fn_name, def, extra_const4, extra_const5, extra_const6),
            };
            out.pipe_len = 1;
            return out;
        }

        for (src_buckets) |b| {
            var found: ?usize = null;
            for (0..out.pipe_len) |pi| {
                if (TuningBucket.sameCfg(out.pipes[pi].cfg, b)) {
                    found = pi;
                    break;
                }
            }
            const pi = if (found) |idx| idx else blk: {
                const idx = out.pipe_len;
                out.pipes[idx] = .{
                    .cfg = b,
                    .pipe = try compileSpecializedPipelineEx3(device, lib, fn_name, b, extra_const4, extra_const5, extra_const6),
                };
                out.pipe_len += 1;
                break :blk idx;
            };
            out.buckets[out.bucket_len] = b;
            out.bucket_pipe_idx[out.bucket_len] = @intCast(pi);
            out.bucket_len += 1;
        }
        return out;
    }

    pub fn deinit(self: *SpecializedTable) void {
        for (0..self.pipe_len) |i| {
            self.pipes[i].pipe.deinit();
        }
        self.pipe_len = 0;
        self.bucket_len = 0;
    }

    pub fn select(self: *const SpecializedTable, n_rows: u32) SpecializedEntry {
        var best_idx: ?usize = null;
        var max_idx: usize = 0;
        for (0..self.bucket_len) |i| {
            const b = self.buckets[i];
            if (b.batch > self.buckets[max_idx].batch) max_idx = i;
            if (b.batch >= n_rows) {
                if (best_idx == null or b.batch < self.buckets[best_idx.?].batch) {
                    best_idx = i;
                }
            }
        }
        const chosen = best_idx orelse max_idx;
        return self.pipes[self.bucket_pipe_idx[chosen]];
    }
};

/// Runtime model geometry parsed dynamically from `<ckpt_dir>/config.json`
/// (supports both top-level and nested `"text_config"` Hugging Face schemas).
pub const RuntimeModelDims = struct {
    num_layers: u32 = 0,
    hidden: u32 = 0,
    inter: u32 = 0,
    experts: u32 = 0,
    topk: u32 = 0,
    vocab_size: u32 = 0,
    act_mode: u32 = 0, // 0=SwiGLU, 1=ClampedSwiGLU, 2=SwiGLUOai, 3=ReLU2 (no gate_proj)
    act_limit: f32 = 0.0,
    swiglu_alpha: f32 = 1.702,
    swiglu_limit: f32 = 7.0,
    routed_scale: f32 = 1.0,
    is_nvfp4: bool = false,
    no_gate: bool = false,
    has_layer_pattern: bool = false,
    moe_layer_mask: u128 = 0,

    pub fn isMoeLayer(self: RuntimeModelDims, li: usize) bool {
        if (!self.has_layer_pattern) return true;
        if (li >= 128) return false;
        return ((self.moe_layer_mask >> @intCast(li)) & 1) != 0;
    }

    fn extractObject(haystack: []const u8, key: []const u8) ?[]const u8 {
        var pat_buf: [64]u8 = undefined;
        if (key.len + 2 > pat_buf.len) return null;
        pat_buf[0] = '"';
        @memcpy(pat_buf[1 .. 1 + key.len], key);
        pat_buf[1 + key.len] = '"';
        const k = std.mem.indexOf(u8, haystack, pat_buf[0 .. key.len + 2]) orelse return null;
        var i = k + key.len + 2;
        while (i < haystack.len and haystack[i] != ':') : (i += 1) {}
        if (i >= haystack.len) return null;
        i += 1;
        while (i < haystack.len and haystack[i] != '{') : (i += 1) {}
        if (i >= haystack.len) return null;
        const start = i;
        var depth: i32 = 0;
        var in_str = false;
        while (i < haystack.len) : (i += 1) {
            const c = haystack[i];
            if (c == '"' and (i == 0 or haystack[i - 1] != '\\')) {
                in_str = !in_str;
            } else if (!in_str) {
                if (c == '{') {
                    depth += 1;
                } else if (c == '}') {
                    depth -= 1;
                    if (depth == 0) return haystack[start .. i + 1];
                }
            }
        }
        return null;
    }

    fn parseJsonFloat(haystack: []const u8, key: []const u8) ?f32 {
        var pat_buf: [64]u8 = undefined;
        if (key.len + 2 > pat_buf.len) return null;
        pat_buf[0] = '"';
        @memcpy(pat_buf[1 .. 1 + key.len], key);
        pat_buf[1 + key.len] = '"';
        const k = std.mem.indexOf(u8, haystack, pat_buf[0 .. key.len + 2]) orelse return null;
        var i = k + key.len + 2;
        while (i < haystack.len and haystack[i] != ':') : (i += 1) {}
        if (i >= haystack.len) return null;
        i += 1;
        while (i < haystack.len and (haystack[i] == ' ' or haystack[i] == '\t' or haystack[i] == '\n' or haystack[i] == '\r')) : (i += 1) {}
        const start = i;
        while (i < haystack.len) : (i += 1) {
            const c = haystack[i];
            const ok = (c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E';
            if (!ok) break;
        }
        if (i == start) return null;
        return std.fmt.parseFloat(f32, haystack[start..i]) catch null;
    }

    pub fn parseFromJson(text: []const u8) RuntimeModelDims {
        const sub = extractObject(text, "text_config") orelse text;
        var d: RuntimeModelDims = .{};
        d.num_layers = TuningConfig.parseJsonUint(sub, "num_hidden_layers") orelse
            TuningConfig.parseJsonUint(text, "num_hidden_layers") orelse 0;
        d.hidden = TuningConfig.parseJsonUint(sub, "moe_latent_size") orelse
            TuningConfig.parseJsonUint(text, "moe_latent_size") orelse
            TuningConfig.parseJsonUint(sub, "hidden_size") orelse
            TuningConfig.parseJsonUint(text, "hidden_size") orelse 0;
        d.inter = TuningConfig.parseJsonUint(sub, "moe_intermediate_size") orelse
            TuningConfig.parseJsonUint(text, "moe_intermediate_size") orelse
            TuningConfig.parseJsonUint(sub, "intermediate_size") orelse
            TuningConfig.parseJsonUint(text, "intermediate_size") orelse 0;
        d.experts = TuningConfig.parseJsonUint(sub, "n_routed_experts") orelse
            TuningConfig.parseJsonUint(sub, "num_local_experts") orelse
            TuningConfig.parseJsonUint(sub, "num_experts") orelse
            TuningConfig.parseJsonUint(text, "n_routed_experts") orelse
            TuningConfig.parseJsonUint(text, "num_local_experts") orelse
            TuningConfig.parseJsonUint(text, "num_experts") orelse 0;
        d.topk = TuningConfig.parseJsonUint(sub, "num_experts_per_tok") orelse
            TuningConfig.parseJsonUint(text, "num_experts_per_tok") orelse 0;
        d.vocab_size = TuningConfig.parseJsonUint(sub, "vocab_size") orelse
            TuningConfig.parseJsonUint(text, "vocab_size") orelse 0;
        if (parseJsonFloat(sub, "routed_scaling_factor") orelse parseJsonFloat(text, "routed_scaling_factor")) |rs| {
            d.routed_scale = rs;
        }
        if (parseJsonFloat(sub, "swiglu_alpha") orelse parseJsonFloat(text, "swiglu_alpha")) |sa| {
            d.swiglu_alpha = sa;
        }
        if (parseJsonFloat(sub, "swiglu_limit") orelse parseJsonFloat(text, "swiglu_limit")) |sl| {
            d.swiglu_limit = sl;
        }
        if (std.mem.indexOf(u8, text, "NVFP4") != null or std.mem.indexOf(u8, text, "nvfp4") != null) {
            d.is_nvfp4 = true;
        }
        if (TuningConfig.parseJsonStr(sub, "hybrid_override_pattern") orelse
            TuningConfig.parseJsonStr(text, "hybrid_override_pattern")) |pat|
        {
            if (pat.len > 0) {
                d.has_layer_pattern = true;
                var mask: u128 = 0;
                for (pat, 0..) |ch, idx| {
                    if (idx < 128 and ch == 'E') mask |= (@as(u128, 1) << @intCast(idx));
                }
                d.moe_layer_mask = mask;
            }
        }
        const mlp_act = TuningConfig.parseJsonStr(sub, "mlp_hidden_act") orelse
            TuningConfig.parseJsonStr(text, "mlp_hidden_act") orelse "";
        const mtype = TuningConfig.parseJsonStr(sub, "model_type") orelse
            TuningConfig.parseJsonStr(text, "model_type") orelse "";
        if (std.mem.eql(u8, mlp_act, "relu2")) {
            d.act_mode = 3;
            d.no_gate = true;
            // Preserve parsed routed_scaling_factor from config.json; coordinators that
            // pre-multiply router weights on GPU signal AFD_FLAG_WTS_PRESCALED in the wire header.
        } else if (std.mem.indexOf(u8, mtype, "deepseek") != null and
            (std.mem.indexOf(u8, text, "engram") != null or std.mem.indexOf(u8, mtype, "v4") != null))
        {
            d.act_mode = 1;
            d.act_limit = if (d.swiglu_limit > 0.0) d.swiglu_limit else 10.0;
        } else if (std.mem.indexOf(u8, mtype, "minimax") != null) {
            d.act_mode = 2;
            d.act_limit = d.swiglu_limit;
        }
        return d;
    }

    pub fn loadFromCkpt(a: Allocator, ckpt_dir: []const u8) !RuntimeModelDims {
        const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{ckpt_dir});
        defer a.free(cfg_path);
        const text = TuningConfig.readSmallFile(a, cfg_path) orelse return error.ConfigJsonNotFound;
        defer a.free(text);
        const d = parseFromJson(text);
        if (d.num_layers == 0 or d.hidden == 0 or d.inter == 0 or d.experts == 0 or d.topk == 0) {
            return error.InvalidModelConfig;
        }
        return d;
    }
};
