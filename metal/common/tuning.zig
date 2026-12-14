// SPDX-License-Identifier: Apache-2.0
//! Pure std-only Metal 4 Autotuning schema validator and exact-then-nearest
//! single-shape table parser (`shared_wire`). Zero Metal framework imports so
//! `zig test metal/common/tuning.zig` runs cleanly on Linux/Ubuntu CI.
const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

const macos_sysctl = struct {
    extern "c" fn sysctlbyname(
        name: [*:0]const u8,
        oldp: ?*anyopaque,
        oldlenp: *usize,
        newp: ?*const anyopaque,
        newlen: usize,
    ) c_int;
};

pub const SCHEMA_VERSION: []const u8 = "hybridafd.tuning.v1";
pub const MAX_BUCKETS: usize = 64;

pub const ShapeQuery = struct {
    kernel_variant: ?[]const u8 = null,
    has_gate: ?bool = null,
    exact_k: u32 = 0,
    inter: u32 = 0,
    topk: u32 = 0,
    expected_gpu_cores: u32 = 0,
};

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
    const Worker = @import("root");
    if (@hasDecl(Worker, "two_row_down_quants")) {
        if (twoRowDefault(Worker.two_row_down_quants, quant_slug, is_down)) |bucket| return bucket;
    }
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
    if (std.mem.eql(u8, quant_slug, "fp8") or std.mem.eql(u8, quant_slug, "fp8b128") or
        std.mem.eql(u8, quant_slug, "mxfp8") or std.mem.eql(u8, quant_slug, "mxfp8_g32"))
    {
        return if (is_down)
            .{ .batch = 1, .sg_per_tg = 4, .rps = 4, .k_unroll = 1, .stage_x = 0 }
        else
            .{ .batch = 1, .sg_per_tg = 2, .rps = 2, .k_unroll = 1, .stage_x = 0 };
    }
    if (std.mem.eql(u8, quant_slug, "bf16")) {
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

pub fn quantMatches(entry_quant: []const u8, quant_slug: []const u8) bool {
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
    sha256_buf: [64]u8 = @splat(0),
    sha256_len: usize = 0,
    table_gpu_cores: ?u32 = null,
    dram_floor_gbps: f64 = 0.0,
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

    pub fn sha256Hex(self: *const TuningConfig) []const u8 {
        return self.sha256_buf[0..self.sha256_len];
    }

    pub fn dramFloorGbps(self: *const TuningConfig) f64 {
        return self.dram_floor_gbps;
    }

    pub fn tableGpuCores(self: *const TuningConfig) ?u32 {
        return self.table_gpu_cores;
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

    pub fn parseJsonUint(haystack: []const u8, key: []const u8) ?u32 {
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

    pub fn parseJsonBool(haystack: []const u8, key: []const u8) ?bool {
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

    pub fn parseJsonStr(haystack: []const u8, key: []const u8) ?[]const u8 {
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

    fn isJsonDelimiter(c: u8) bool {
        return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == ',' or c == '}' or c == ']';
    }

    fn skipJsonString(s: []const u8, quote_pos: usize) usize {
        var i = quote_pos + 1;
        var escaped = false;
        while (i < s.len) : (i += 1) {
            if (escaped) {
                escaped = false;
            } else if (s[i] == '\\') {
                escaped = true;
            } else if (s[i] == '"') {
                return i + 1;
            }
        }
        return s.len;
    }

    fn findTopLevelKeyColon(obj: []const u8, key: []const u8) ?usize {
        var brace_depth: i32 = 0;
        var bracket_depth: i32 = 0;
        var saw_root = false;
        var i: usize = 0;
        while (i < obj.len) {
            const c = obj[i];
            if (c == '"') {
                const s_start = i + 1;
                i += 1;
                var escaped = false;
                while (i < obj.len) : (i += 1) {
                    if (escaped) {
                        escaped = false;
                    } else if (obj[i] == '\\') {
                        escaped = true;
                    } else if (obj[i] == '"') {
                        break;
                    }
                }
                const s_end = i;
                if (i < obj.len) i += 1;
                if (brace_depth == 1 and bracket_depth == 0) {
                    var j = i;
                    while (j < obj.len and (obj[j] == ' ' or obj[j] == '\t' or obj[j] == '\n' or obj[j] == '\r')) : (j += 1) {}
                    if (j < obj.len and obj[j] == ':') {
                        if (std.mem.eql(u8, obj[s_start..s_end], key)) return j;
                    }
                }
                continue;
            }
            if (c == '{') {
                brace_depth += 1;
                saw_root = true;
            } else if (c == '}') {
                brace_depth -= 1;
                if (saw_root and brace_depth <= 0) break;
            } else if (c == '[') {
                bracket_depth += 1;
            } else if (c == ']') {
                bracket_depth -= 1;
            }
            i += 1;
        }
        return null;
    }

    fn findMatchingBracket(s: []const u8, open_pos: usize, open_c: u8, close_c: u8) ?usize {
        var depth: i32 = 0;
        var in_str = false;
        var escaped = false;
        var i = open_pos;
        while (i < s.len) : (i += 1) {
            const c = s[i];
            if (in_str) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
            } else if (c == open_c) {
                depth += 1;
            } else if (c == close_c) {
                depth -= 1;
                if (depth == 0) return i;
            }
        }
        return null;
    }

    /// Return the next top-level `{ ... }` object element inside a JSON array slice `[...]`,
    /// advancing `pos` past the matched closing `}` (always makes forward progress).
    fn nextTopLevelArrayObject(arr: []const u8, pos: *usize) ?[]const u8 {
        var i = pos.*;
        while (i < arr.len) {
            const c = arr[i];
            if (c == ']') {
                pos.* = arr.len;
                return null;
            }
            if (c == '{') {
                const end = findMatchingBracket(arr, i, '{', '}') orelse {
                    pos.* = arr.len;
                    return null;
                };
                pos.* = end + 1;
                return arr[i .. end + 1];
            }
            if (c == '"') {
                i = skipJsonString(arr, i);
                continue;
            }
            if (c == '[') {
                const end = findMatchingBracket(arr, i, '[', ']') orelse {
                    pos.* = arr.len;
                    return null;
                };
                i = end + 1;
                continue;
            }
            i += 1;
        }
        pos.* = arr.len;
        return null;
    }

    pub fn parseJsonFloat(haystack: []const u8, key: []const u8) ?f64 {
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
        while (i < haystack.len) : (i += 1) {
            const c = haystack[i];
            const ok = (c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E';
            if (!ok) break;
        }
        if (i == start) return null;
        return std.fmt.parseFloat(f64, haystack[start..i]) catch null;
    }

    pub fn parseTopLevelJsonFloat(obj: []const u8, key: []const u8) ?f64 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        const start = i;
        while (i < obj.len) : (i += 1) {
            const c = obj[i];
            const ok = (c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E';
            if (!ok) break;
        }
        if (i == start) return null;
        if (i < obj.len and !isJsonDelimiter(obj[i])) return null;
        return std.fmt.parseFloat(f64, obj[start..i]) catch null;
    }

    pub fn parseTopLevelJsonUint(obj: []const u8, key: []const u8) ?u32 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        const start = i;
        while (i < obj.len and obj[i] >= '0' and obj[i] <= '9') : (i += 1) {}
        if (i == start) return null;
        if (i < obj.len and !isJsonDelimiter(obj[i])) return null;
        return std.fmt.parseInt(u32, obj[start..i], 10) catch null;
    }

    pub fn parseTopLevelJsonBool(obj: []const u8, key: []const u8) ?bool {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        if (std.mem.startsWith(u8, obj[i..], "true")) {
            const end = i + 4;
            if (end == obj.len or isJsonDelimiter(obj[end])) return true;
        }
        if (std.mem.startsWith(u8, obj[i..], "false")) {
            const end = i + 5;
            if (end == obj.len or isJsonDelimiter(obj[end])) return false;
        }
        return null;
    }

    pub fn parseTopLevelJsonStr(obj: []const u8, key: []const u8) ?[]const u8 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        if (i >= obj.len or obj[i] != '"') return null;
        const start = i + 1;
        i = start;
        var escaped = false;
        while (i < obj.len) : (i += 1) {
            if (escaped) {
                escaped = false;
            } else if (obj[i] == '\\') {
                escaped = true;
            } else if (obj[i] == '"') {
                return obj[start..i];
            }
        }
        return null;
    }

    pub fn extractTopLevelObject(obj: []const u8, key: []const u8) ?[]const u8 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        if (i >= obj.len or obj[i] != '{') return null;
        const end = findMatchingBracket(obj, i, '{', '}') orelse return null;
        return obj[i .. end + 1];
    }

    pub fn extractTopLevelArray(obj: []const u8, key: []const u8) ?[]const u8 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        if (i >= obj.len or obj[i] != '[') return null;
        const end = findMatchingBracket(obj, i, '[', ']') orelse return null;
        return obj[i .. end + 1];
    }

    fn isValidBucket(bkt: TuningBucket, is_down: bool, quant_slug: []const u8) bool {
        const sg_ok = (bkt.sg_per_tg == 1 or bkt.sg_per_tg == 2 or bkt.sg_per_tg == 4 or bkt.sg_per_tg == 8);
        const rps_ok = (bkt.rps == 1 or bkt.rps == 2 or bkt.rps == 4 or bkt.rps == 8);
        const ku_ok = (bkt.k_unroll == 1 or bkt.k_unroll == 2);
        const sx_ok = (bkt.stage_x == 0 or bkt.stage_x == 1);
        if (!sg_ok or !rps_ok or !ku_ok or !sx_ok) return false;
        const is_family1 = std.mem.eql(u8, quant_slug, "mxfp4") or
            std.mem.eql(u8, quant_slug, "nvfp4") or
            std.mem.eql(u8, quant_slug, "affine4") or
            std.mem.eql(u8, quant_slug, "affine8") or
            std.mem.eql(u8, quant_slug, "fp8") or
            std.mem.eql(u8, quant_slug, "fp8b128") or
            std.mem.eql(u8, quant_slug, "mxfp8") or
            std.mem.eql(u8, quant_slug, "mxfp8_g32") or
            std.mem.eql(u8, quant_slug, "bf16");
        if (is_family1 and bkt.stage_x != 0 and (is_down or bkt.sg_per_tg == 1)) return false;
        return true;
    }

    const ShapeMeta = struct {
        name: []const u8,
        hidden: u32,
        inter: u32,
        topk: u32,
        has_gate: bool,
        use_ptrs: bool,
        kernel_variant: []const u8,
    };

    fn nextTopLevelShapeEntry(shapes_obj: []const u8, cur: *usize) ?ShapeMeta {
        var i = cur.*;
        while (i < shapes_obj.len) {
            const c = shapes_obj[i];
            if (c == '}') {
                cur.* = shapes_obj.len;
                return null;
            }
            if (c == '"') {
                const kstart = i + 1;
                const after_key = skipJsonString(shapes_obj, i);
                if (after_key <= kstart or after_key > shapes_obj.len) {
                    cur.* = shapes_obj.len;
                    return null;
                }
                const kend = after_key - 1;
                const sname = shapes_obj[kstart..kend];
                var j = after_key;
                while (j < shapes_obj.len and (shapes_obj[j] == ' ' or shapes_obj[j] == '\t' or shapes_obj[j] == '\n' or shapes_obj[j] == '\r')) : (j += 1) {}
                if (j >= shapes_obj.len or shapes_obj[j] != ':') {
                    i = j;
                    continue;
                }
                j += 1;
                while (j < shapes_obj.len and (shapes_obj[j] == ' ' or shapes_obj[j] == '\t' or shapes_obj[j] == '\n' or shapes_obj[j] == '\r')) : (j += 1) {}
                if (j >= shapes_obj.len) {
                    cur.* = shapes_obj.len;
                    return null;
                }
                if (shapes_obj[j] == '{') {
                    const b2 = findMatchingBracket(shapes_obj, j, '{', '}') orelse {
                        cur.* = shapes_obj.len;
                        return null;
                    };
                    const sobj = shapes_obj[j .. b2 + 1];
                    const no_gate = parseTopLevelJsonBool(sobj, "no_gate") orelse false;
                    const use_ptrs = parseTopLevelJsonBool(sobj, "use_ptrs") orelse false;
                    const kv = parseTopLevelJsonStr(sobj, "kernel_variant") orelse (if (use_ptrs) "ptrs_dec" else "fused");
                    cur.* = b2 + 1;
                    return .{
                        .name = sname,
                        .hidden = parseTopLevelJsonUint(sobj, "hidden") orelse 0,
                        .inter = parseTopLevelJsonUint(sobj, "inter") orelse 0,
                        .topk = parseTopLevelJsonUint(sobj, "topk") orelse 0,
                        .has_gate = !no_gate,
                        .use_ptrs = use_ptrs or std.mem.eql(u8, kv, "ptrs_dec") or std.mem.eql(u8, kv, "narrow"),
                        .kernel_variant = kv,
                    };
                } else if (shapes_obj[j] == '[') {
                    const b2 = findMatchingBracket(shapes_obj, j, '[', ']') orelse {
                        cur.* = shapes_obj.len;
                        return null;
                    };
                    i = b2 + 1;
                    continue;
                } else if (shapes_obj[j] == '"') {
                    i = skipJsonString(shapes_obj, j);
                    continue;
                } else {
                    while (j < shapes_obj.len and shapes_obj[j] != ',' and shapes_obj[j] != '}') : (j += 1) {}
                    i = j;
                    continue;
                }
            }
            if (c == '{') {
                const end = findMatchingBracket(shapes_obj, i, '{', '}') orelse {
                    cur.* = shapes_obj.len;
                    return null;
                };
                i = end + 1;
                continue;
            }
            if (c == '[') {
                const end = findMatchingBracket(shapes_obj, i, '[', ']') orelse {
                    cur.* = shapes_obj.len;
                    return null;
                };
                i = end + 1;
                continue;
            }
            i += 1;
        }
        cur.* = shapes_obj.len;
        return null;
    }

    fn selectNearestShape(
        text: []const u8,
        doc_quant: []const u8,
        quant_slug: []const u8,
        q: ShapeQuery,
    ) ?[]const u8 {
        const shapes_obj = extractTopLevelObject(text, "shapes") orelse return null;
        var cur: usize = 1;
        var best_name: ?[]const u8 = null;
        var best_gate_pen: u32 = std.math.maxInt(u32);
        var best_var_pen: u32 = std.math.maxInt(u32);
        var best_k_pen: u32 = std.math.maxInt(u32);
        var best_i_pen: u32 = std.math.maxInt(u32);
        var best_tk_pen: u32 = std.math.maxInt(u32);
        while (nextTopLevelShapeEntry(shapes_obj, &cur)) |m| {
            if (!shapeHasQuantEntry(text, doc_quant, quant_slug, m.name)) continue;
            const gate_pen: u32 = if (q.has_gate) |hg| (if (m.has_gate == hg) 0 else 1) else 0;
            const var_pen: u32 = if (q.kernel_variant) |kv| blk: {
                if (std.mem.eql(u8, m.kernel_variant, kv)) break :blk 0;
                const want_ptrs = std.mem.eql(u8, kv, "ptrs_dec") or std.mem.eql(u8, kv, "narrow");
                break :blk if (m.use_ptrs == want_ptrs) 1 else 2;
            } else 0;
            const k_pen: u32 = if (q.exact_k > 0 and m.hidden > 0) absDiffU32(m.hidden, q.exact_k) else 0;
            const i_pen: u32 = if (q.inter > 0 and m.inter > 0) absDiffU32(m.inter, q.inter) else 0;
            const tk_pen: u32 = if (q.topk > 0 and m.topk > 0) absDiffU32(m.topk, q.topk) else 0;
            const better = (best_name == null) or
                (gate_pen < best_gate_pen) or
                (gate_pen == best_gate_pen and var_pen < best_var_pen) or
                (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen < best_k_pen) or
                (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen == best_k_pen and i_pen < best_i_pen) or
                (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen == best_k_pen and i_pen == best_i_pen and tk_pen < best_tk_pen);
            if (better) {
                best_name = m.name;
                best_gate_pen = gate_pen;
                best_var_pen = var_pen;
                best_k_pen = k_pen;
                best_i_pen = i_pen;
                best_tk_pen = tk_pen;
            }
        }
        return best_name;
    }

    fn absDiffU32(a_val: u32, b_val: u32) u32 {
        return if (a_val >= b_val) a_val - b_val else b_val - a_val;
    }

    fn shapeHasQuantEntry(
        text: []const u8,
        doc_quant: []const u8,
        quant_slug: []const u8,
        target_shape: []const u8,
    ) bool {
        const arr = extractTopLevelArray(text, "entries") orelse return false;
        var cur: usize = 1;
        while (nextTopLevelArrayObject(arr, &cur)) |obj| {
            const parity_ok = parseTopLevelJsonBool(obj, "parity_ok") orelse true;
            if (parity_ok) {
                const entry_quant = parseTopLevelJsonStr(obj, "quant") orelse doc_quant;
                const entry_shape = parseTopLevelJsonStr(obj, "shape") orelse "";
                if (quantMatches(entry_quant, quant_slug) and std.mem.eql(u8, entry_shape, target_shape)) {
                    const op = parseTopLevelJsonStr(obj, "op") orelse "";
                    if (std.mem.eql(u8, op, "gate_up_glu") or std.mem.eql(u8, op, "down_combine")) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    pub fn parseFromJson(
        text: []const u8,
        path: []const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
    ) TuningConfig {
        return parseFromJsonEx(text, path, quant_slug, preferred_shape, null);
    }

    pub fn parseFromJsonEx(
        text: []const u8,
        path: []const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
        query: ?ShapeQuery,
    ) TuningConfig {
        var out: TuningConfig = .{};
        const qn = @min(quant_slug.len, out.quant_buf.len);
        @memcpy(out.quant_buf[0..qn], quant_slug[0..qn]);
        out.quant_len = qn;

        // Fail closed on missing or unsupported TOP-LEVEL schema (ignores nested decoys).
        const sv = parseTopLevelJsonStr(text, "schema") orelse return out;
        if (!std.mem.eql(u8, sv, SCHEMA_VERSION)) return out;

        // Fail closed if table declares top-level "gpu_cores" that disagrees with host GPU cores.
        out.table_gpu_cores = parseTopLevelJsonUint(text, "gpu_cores");
        if (query) |q| {
            if (q.expected_gpu_cores > 0) {
                if (out.table_gpu_cores) |tc| {
                    if (tc != q.expected_gpu_cores) return out;
                }
            }
        }

        const doc_quant = parseTopLevelJsonStr(text, "quant") orelse "";
        if (parseTopLevelJsonStr(text, "chip_slug")) |cs| {
            const cn = @min(cs.len, out.chip_slug_buf.len);
            @memcpy(out.chip_slug_buf[0..cn], cs[0..cn]);
            out.chip_slug_len = cn;
        }
        // Strictly scope dispatch thresholds to top-level `"dispatch_thresholds": { ... }`
        // (or explicit top-level root keys). Never leak from unrelated nested objects.
        if (extractTopLevelObject(text, "dispatch_thresholds")) |dt_obj| {
            out.nax_min_rows = parseTopLevelJsonUint(dt_obj, "nax_min_rows");
            out.xmma_decode = parseTopLevelJsonBool(dt_obj, "xmma_decode");
        }
        if (out.nax_min_rows == null) {
            out.nax_min_rows = parseTopLevelJsonUint(text, "nax_min_rows");
        }
        if (out.xmma_decode == null) {
            out.xmma_decode = parseTopLevelJsonBool(text, "xmma_decode");
        }

        // Exact-then-nearest single-shape selection (never mix buckets across shapes;
        // streams through arbitrary numbers of shapes without a fixed stack cap).
        var selected_shape: ?[]const u8 = null;
        if (preferred_shape) |ps| {
            if (ps.len > 0 and shapeHasQuantEntry(text, doc_quant, quant_slug, ps)) {
                selected_shape = ps;
            }
        }
        if (selected_shape == null) {
            if (query) |q| {
                selected_shape = selectNearestShape(text, doc_quant, quant_slug, q);
            }
        }

        if (extractTopLevelArray(text, "entries")) |arr| {
            var cur: usize = 1;
            while (nextTopLevelArrayObject(arr, &cur)) |obj| {
                const parity_ok = parseTopLevelJsonBool(obj, "parity_ok") orelse true;
                if (!parity_ok) continue;
                const entry_quant = parseTopLevelJsonStr(obj, "quant") orelse doc_quant;
                const entry_shape = parseTopLevelJsonStr(obj, "shape") orelse "";
                const op = parseTopLevelJsonStr(obj, "op") orelse "";
                const is_gu = std.mem.eql(u8, op, "gate_up_glu");
                const is_dc = std.mem.eql(u8, op, "down_combine");
                if (!(is_gu or is_dc) or !quantMatches(entry_quant, quant_slug)) continue;

                if (selected_shape == null and entry_shape.len > 0) {
                    selected_shape = entry_shape;
                }
                const shape_ok = if (selected_shape) |ss|
                    std.mem.eql(u8, entry_shape, ss)
                else
                    true;
                if (!shape_ok) continue;

                // Always scope to top-level "cfg": { ... } and top-level "batch" so nested
                // "candidates" / "stats" / "metadata" objects can never shadow entry fields;
                // reject entries lacking an explicit "cfg" object.
                const cfg_scope = extractTopLevelObject(obj, "cfg") orelse continue;
                const batch = parseTopLevelJsonUint(obj, "batch") orelse 0;
                const sg = parseTopLevelJsonUint(cfg_scope, "sg_per_tg") orelse 0;
                const rps = parseTopLevelJsonUint(cfg_scope, "rps") orelse 0;
                const ku = parseTopLevelJsonUint(cfg_scope, "k_unroll") orelse 1;
                const sx = parseTopLevelJsonUint(cfg_scope, "stage_x") orelse 0;
                if (batch == 0) continue;

                const bkt: TuningBucket = .{
                    .batch = batch,
                    .sg_per_tg = sg,
                    .rps = rps,
                    .k_unroll = ku,
                    .stage_x = sx,
                };
                if (!isValidBucket(bkt, is_dc, quant_slug)) continue;

                if (is_gu) {
                    if (out.gu_len >= out.gu_buckets.len) {
                        // Fail closed rather than silently dropping buckets past MAX_BUCKETS
                        var failed: TuningConfig = .{};
                        @memcpy(failed.quant_buf[0..qn], quant_slug[0..qn]);
                        failed.quant_len = qn;
                        return failed;
                    }
                    out.gu_buckets[out.gu_len] = bkt;
                    out.gu_len += 1;
                } else {
                    if (out.dc_len >= out.dc_buckets.len) {
                        var failed: TuningConfig = .{};
                        @memcpy(failed.quant_buf[0..qn], quant_slug[0..qn]);
                        failed.quant_len = qn;
                        return failed;
                    }
                    out.dc_buckets[out.dc_len] = bkt;
                    out.dc_len += 1;
                }
                if (out.shape_len == 0 and entry_shape.len > 0) {
                    const sn = @min(entry_shape.len, out.shape_buf.len);
                    @memcpy(out.shape_buf[0..sn], entry_shape[0..sn]);
                    out.shape_len = sn;
                }
            }
        }

        if (out.gu_len > 0 or out.dc_len > 0 or out.nax_min_rows != null or out.xmma_decode != null) {
            out.loaded = true;
            const n = @min(path.len, out.path_buf.len);
            @memcpy(out.path_buf[0..n], path[0..n]);
            out.path_len = n;
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
            const hex = std.fmt.bytesToHex(digest, .lower);
            @memcpy(&out.sha256_buf, &hex);
            out.sha256_len = hex.len;
            out.dram_floor_gbps = parseTopLevelJsonFloat(text, "memcpy_floor_gbps") orelse 0.0;
        }
        return out;
    }

    pub fn normalizeQuantFilename(quant_slug: []const u8) []const u8 {
        if (std.mem.eql(u8, quant_slug, "fp8b128") or std.mem.eql(u8, quant_slug, "fp8_b128")) return "fp8";
        if (std.mem.eql(u8, quant_slug, "mxfp4_g32")) return "mxfp4";
        if (std.mem.eql(u8, quant_slug, "nvfp4_g16")) return "nvfp4";
        if (std.mem.eql(u8, quant_slug, "mxfp8_g32")) return "mxfp8";
        return quant_slug;
    }

    /// Build a selector-scoped `AFD_OP_TUNING_DIGEST` JSON response from a `hybridafd.tuning.v1`
    /// document (or null if no table file exists for the requested `(chip, quant)`).
    /// Always returns valid JSON strictly bounded by `out_buf.len` (`<= AFD_MAX_CTRL_PAYLOAD`).
    pub fn buildTuningDigestJson(
        text_opt: ?[]const u8,
        quant_slug: []const u8,
        shape_slug: []const u8,
        chip_slug: []const u8,
        gpu_cores: u32,
        fallback_dram_floor: f64,
        out_buf: []u8,
    ) []const u8 {
        const text = text_opt orelse {
            return std.fmt.bufPrint(
                out_buf,
                "{{\"tuned\":false,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"dram_floor_GB_s\":{d:.4}}}",
                .{ quant_slug, shape_slug, chip_slug, gpu_cores, fallback_dram_floor },
            ) catch "{\"tuned\":false}";
        };

        const sv = parseTopLevelJsonStr(text, "schema") orelse {
            return std.fmt.bufPrint(
                out_buf,
                "{{\"tuned\":false,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"dram_floor_GB_s\":{d:.4}}}",
                .{ quant_slug, shape_slug, chip_slug, gpu_cores, fallback_dram_floor },
            ) catch "{\"tuned\":false}";
        };
        if (!std.mem.eql(u8, sv, SCHEMA_VERSION)) {
            return std.fmt.bufPrint(
                out_buf,
                "{{\"tuned\":false,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"dram_floor_GB_s\":{d:.4}}}",
                .{ quant_slug, shape_slug, chip_slug, gpu_cores, fallback_dram_floor },
            ) catch "{\"tuned\":false}";
        }
        if (gpu_cores > 0) {
            if (parseTopLevelJsonUint(text, "gpu_cores")) |tc| {
                if (tc != gpu_cores) {
                    return std.fmt.bufPrint(
                        out_buf,
                        "{{\"tuned\":false,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"dram_floor_GB_s\":{d:.4}}}",
                        .{ quant_slug, shape_slug, chip_slug, gpu_cores, fallback_dram_floor },
                    ) catch "{\"tuned\":false}";
                }
            }
        }

        const doc_quant = parseTopLevelJsonStr(text, "quant") orelse "";
        const norm_q = normalizeQuantFilename(quant_slug);
        var dram_floor: f64 = parseTopLevelJsonFloat(text, "memcpy_floor_gbps") orelse fallback_dram_floor;
        var shape_topk: u32 = 0;

        if (extractTopLevelObject(text, "shapes")) |shapes_obj| {
            if (extractTopLevelObject(shapes_obj, shape_slug)) |sobj| {
                if (parseTopLevelJsonFloat(sobj, "memcpy_floor_gbps")) |sf| {
                    if (sf > 0.0) dram_floor = sf;
                }
                if (parseTopLevelJsonUint(sobj, "topk")) |tk| {
                    shape_topk = tk;
                }
            }
        }

        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
        const sha_hex = std.fmt.bytesToHex(digest, .lower);

        var pos: usize = 0;
        const hdr = std.fmt.bufPrint(
            out_buf[pos..],
            "{{\"tuned\":true,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"sha256\":\"{s}\",\"dram_floor_GB_s\":{d:.4},\"entries\":[",
            .{ quant_slug, shape_slug, chip_slug, gpu_cores, &sha_hex, dram_floor },
        ) catch return "{\"tuned\":false}";
        pos += hdr.len;

        var matched: usize = 0;
        if (extractTopLevelArray(text, "entries")) |arr| {
            var cur: usize = 1;
            while (nextTopLevelArrayObject(arr, &cur)) |obj| {
                const parity_ok = parseTopLevelJsonBool(obj, "parity_ok") orelse true;
                if (!parity_ok) continue;
                const entry_quant = parseTopLevelJsonStr(obj, "quant") orelse doc_quant;
                const entry_shape = parseTopLevelJsonStr(obj, "shape") orelse "";
                if (!std.mem.eql(u8, entry_shape, shape_slug)) continue;
                if (!quantMatches(entry_quant, quant_slug) and !quantMatches(entry_quant, norm_q)) continue;

                const op = parseTopLevelJsonStr(obj, "op") orelse continue;
                const batch = parseTopLevelJsonUint(obj, "batch") orelse continue;
                const tuned_us = parseTopLevelJsonFloat(obj, "tuned_us") orelse continue;
                const n_uniq_opt = parseTopLevelJsonUint(obj, "n_uniq");
                const pairs_opt: ?u32 = parseTopLevelJsonUint(obj, "pairs") orelse
                    (if (shape_topk > 0) (std.math.mul(u32, batch, shape_topk) catch null) else null);

                var nu_buf: [16]u8 = undefined;
                const nu_str = if (n_uniq_opt) |nu| (std.fmt.bufPrint(&nu_buf, "{d}", .{nu}) catch "null") else "null";
                var pr_buf: [16]u8 = undefined;
                const pr_str = if (pairs_opt) |pr| (std.fmt.bufPrint(&pr_buf, "{d}", .{pr}) catch "null") else "null";

                const comma: []const u8 = if (matched > 0) "," else "";
                const item = std.fmt.bufPrint(
                    out_buf[pos..],
                    "{s}{{\"op\":\"{s}\",\"batch\":{d},\"n_uniq\":{s},\"pairs\":{s},\"tuned_us\":{d:.4}}}",
                    .{ comma, op, batch, nu_str, pr_str, tuned_us },
                ) catch break;
                // Reserve room for closing "]}"
                if (pos + item.len + 2 > out_buf.len) break;
                pos += item.len;
                matched += 1;
            }
        }

        if (matched == 0) {
            return std.fmt.bufPrint(
                out_buf,
                "{{\"tuned\":false,\"quant\":\"{s}\",\"shape\":\"{s}\",\"chip_slug\":\"{s}\",\"gpu_cores\":{d},\"dram_floor_GB_s\":{d:.4}}}",
                .{ quant_slug, shape_slug, chip_slug, gpu_cores, dram_floor },
            ) catch "{\"tuned\":false}";
        }
        const tail = std.fmt.bufPrint(out_buf[pos..], "]}}", .{}) catch return "{\"tuned\":false}";
        return out_buf[0 .. pos + tail.len];
    }

    fn gpuCoresCompatible(content: []const u8, expected_gpu_cores: u32) bool {
        if (expected_gpu_cores == 0) return true;
        if (parseTopLevelJsonUint(content, "gpu_cores")) |tc| {
            return tc == expected_gpu_cores;
        }
        return true;
    }

    pub fn lookupTuningFileForQuant(
        a: Allocator,
        explicit_path: ?[]const u8,
        chip_slug: []const u8,
        gpu_cores: u32,
        quant_slug: []const u8,
    ) ?[]u8 {
        const norm_q = normalizeQuantFilename(quant_slug);

        // 1. Check explicit --tuning path if its quant & gpu_cores match (fail closed on mismatch).
        if (explicit_path) |ep| {
            if (ep.len > 0) {
                if (readSmallFile(a, ep)) |content| {
                    const dq = parseTopLevelJsonStr(content, "quant") orelse "";
                    if ((quantMatches(dq, quant_slug) or quantMatches(dq, norm_q)) and gpuCoresCompatible(content, gpu_cores)) {
                        return content;
                    }
                    a.free(content);
                    return null;
                }
                return null;
            }
        }

        // 2. Search HYBRIDAFD_TUNING_DIR (if set), ./tuning, and the executable's checkout.
        var dirs: [3][]const u8 = .{ "", "tuning", "" };
        var n_dirs: usize = 2;
        if (std.c.getenv("HYBRIDAFD_TUNING_DIR")) |ev| {
            const s = std.mem.span(ev);
            if (s.len > 0) dirs[0] = s;
        }
        var exe_dir_buf: [1024]u8 = undefined;
        if (comptime builtin.os.tag == .macos) {
            if (macosExeTuningDir(&exe_dir_buf)) |ed| {
                dirs[2] = ed;
                n_dirs = 3;
            }
        }

        var path_buf: [1280]u8 = undefined;
        for (dirs[0..n_dirs]) |dir| {
            if (dir.len == 0) continue;
            if (gpu_cores > 0) {
                if (std.fmt.bufPrint(&path_buf, "{s}/{s}_{d}c_{s}.json", .{ dir, chip_slug, gpu_cores, norm_q })) |p| {
                    if (readSmallFile(a, p)) |content| {
                        if (gpuCoresCompatible(content, gpu_cores)) return content;
                        a.free(content);
                    }
                } else |_| {}
            }
            if (std.fmt.bufPrint(&path_buf, "{s}/{s}_{s}.json", .{ dir, chip_slug, norm_q })) |p| {
                if (readSmallFile(a, p)) |content| {
                    if (gpuCoresCompatible(content, gpu_cores)) return content;
                    a.free(content);
                }
            } else |_| {}
        }
        return null;
    }

    pub fn detectFallbackDramFloor(a: Allocator, chip_slug: []const u8, gpu_cores: u32) f64 {
        const quants = [_][]const u8{ "mxfp4", "fp8", "nvfp4", "bf16" };
        var best: f64 = 0.0;
        for (quants) |q| {
            if (lookupTuningFileForQuant(a, null, chip_slug, gpu_cores, q)) |content| {
                defer a.free(content);
                if (parseTopLevelJsonFloat(content, "memcpy_floor_gbps")) |f| {
                    if (f > best) best = f;
                }
            }
        }
        return best;
    }

    extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;

    fn macosExeTuningDir(out_buf: []u8) ?[]const u8 {
        if (comptime builtin.os.tag != .macos) return null;
        var raw: [1024]u8 = undefined;
        var sz: u32 = raw.len;
        if (_NSGetExecutablePath(&raw, &sz) != 0) return null;
        const exe_path = std.mem.sliceTo(&raw, 0);
        return tuningDirForExe(out_buf, exe_path);
    }

    fn tuningDirForExe(out_buf: []u8, exe_path: []const u8) ?[]const u8 {
        const dir = std.fs.path.dirname(exe_path) orelse return null;
        const parent = std.fs.path.dirname(dir) orelse return null;
        const build = std.fs.path.dirname(parent) orelse return null;
        // _NSGetExecutablePath may expose the alias or the immutable directory.
        const root = if (std.mem.eql(u8, std.fs.path.basename(build), ".build") and
            std.mem.eql(u8, std.fs.path.basename(parent), "bin"))
            std.fs.path.dirname(build) orelse return null
        else
            build;
        return std.fmt.bufPrint(out_buf, "{s}/tuning", .{root}) catch null;
    }

    pub fn readSmallFile(a: Allocator, path: []const u8) ?[]u8 {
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

    pub fn detectChipSlug(out: []u8) []const u8 {
        if (comptime builtin.os.tag != .macos) {
            const fallback = "apple_silicon";
            const n = @min(fallback.len, out.len);
            @memcpy(out[0..n], fallback[0..n]);
            return out[0..n];
        }
        var raw: [128]u8 = @splat(0);
        var sz: usize = raw.len - 1;
        if (macos_sysctl.sysctlbyname("machdep.cpu.brand_string", &raw, &sz, null, 0) != 0 or sz == 0) {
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

    const c_popen_api = struct {
        extern "c" fn popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
        extern "c" fn pclose(fp: *std.c.FILE) c_int;
    };

    pub fn detectGpuCores() u32 {
        if (comptime builtin.os.tag != .macos) return 0;
        const fp = c_popen_api.popen("/usr/sbin/ioreg -rc AGXAccelerator 2>/dev/null", "r") orelse return 0;
        defer _ = c_popen_api.pclose(fp);
        var buf: [262144]u8 = undefined;
        var total: usize = 0;
        while (total < buf.len) {
            const n = std.c.fread(buf[total..].ptr, 1, buf.len - total, fp);
            if (n == 0) break;
            total += n;
        }
        const out = buf[0..total];
        const pat = "\"gpu-core-count\"";
        const idx = std.mem.indexOf(u8, out, pat) orelse return 0;
        var i = idx + pat.len;
        while (i < out.len and out[i] != '=') : (i += 1) {}
        if (i >= out.len) return 0;
        i += 1;
        while (i < out.len and (out[i] == ' ' or out[i] == '\t')) : (i += 1) {}
        const start = i;
        while (i < out.len and out[i] >= '0' and out[i] <= '9') : (i += 1) {}
        if (i == start) return 0;
        return std.fmt.parseInt(u32, out[start..i], 10) catch 0;
    }

    pub fn load(
        a: Allocator,
        explicit_path: ?[]const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
    ) TuningConfig {
        return loadEx(a, explicit_path, quant_slug, preferred_shape, null);
    }

    pub fn loadEx(
        a: Allocator,
        explicit_path: ?[]const u8,
        quant_slug: []const u8,
        preferred_shape: ?[]const u8,
        query: ?ShapeQuery,
    ) TuningConfig {
        var eff_query: ShapeQuery = query orelse .{};
        if (eff_query.expected_gpu_cores == 0) {
            eff_query.expected_gpu_cores = detectGpuCores();
        }
        const host_cores = eff_query.expected_gpu_cores;

        // Explicit --tuning path fails closed (never silently falls through to auto/defaults).
        if (explicit_path) |ep| {
            if (ep.len > 0) {
                if (readSmallFile(a, ep)) |content| {
                    defer a.free(content);
                    return parseFromJsonEx(content, ep, quant_slug, preferred_shape, eff_query);
                }
                var failed: TuningConfig = .{};
                const qn = @min(quant_slug.len, failed.quant_buf.len);
                @memcpy(failed.quant_buf[0..qn], quant_slug[0..qn]);
                failed.quant_len = qn;
                return failed;
            }
        }
        var chip_buf: [64]u8 = undefined;
        const slug = detectChipSlug(&chip_buf);
        const norm_q = normalizeQuantFilename(quant_slug);
        var core_buf: [128]u8 = undefined;
        var auto_buf: [128]u8 = undefined;
        var def_buf: [128]u8 = undefined;
        const def_path = std.fmt.bufPrint(&def_buf, "tuning/defaults_{s}.json", .{norm_q}) catch "tuning/defaults_mxfp4.json";
        const auto_path = std.fmt.bufPrint(&auto_buf, "tuning/{s}_{s}.json", .{ slug, norm_q }) catch def_path;
        const core_path: ?[]const u8 = if (host_cores > 0)
            (std.fmt.bufPrint(&core_buf, "tuning/{s}_{d}c_{s}.json", .{ slug, host_cores, norm_q }) catch null)
        else
            null;

        const candidates: [4]?[]const u8 = .{
            if (std.c.getenv("HYBRIDAFD_TUNING_JSON")) |ev| std.mem.span(ev) else null,
            core_path,
            auto_path,
            def_path,
        };
        for (&candidates) |opt_path| {
            const p = opt_path orelse continue;
            if (p.len == 0) continue;
            if (readSmallFile(a, p)) |content| {
                defer a.free(content);
                const parsed = parseFromJsonEx(content, p, quant_slug, preferred_shape, eff_query);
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

test "tuning fails closed on missing, unknown, or nested-decoy schema" {
    const v0 =
        \\{"schema": "hybridafd.tuning.v0", "quant": "mxfp4_g32", "entries": [
        \\  {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\]}
    ;
    const v99 =
        \\{"schema": "hybridafd.tuning.v99", "quant": "mxfp4_g32", "entries": [
        \\  {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\]}
    ;
    const missing =
        \\{"quant": "mxfp4_g32", "entries": [
        \\  {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\]}
    ;
    const nested_decoy_v99 =
        \\{"provenance": {"schema": "hybridafd.tuning.v1"}, "schema": "hybridafd.tuning.v99", "quant": "mxfp4_g32", "entries": [
        \\  {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\]}
    ;
    const nested_decoy_missing =
        \\{"provenance": {"schema": "hybridafd.tuning.v1"}, "quant": "mxfp4_g32", "entries": [
        \\  {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\]}
    ;
    try std.testing.expect(!TuningConfig.parseFromJson(v0, "v0.json", "mxfp4", "dsv41").loaded);
    try std.testing.expect(!TuningConfig.parseFromJson(v99, "v99.json", "mxfp4", "dsv41").loaded);
    try std.testing.expect(!TuningConfig.parseFromJson(missing, "missing.json", "mxfp4", "dsv41").loaded);
    try std.testing.expect(!TuningConfig.parseFromJson(nested_decoy_v99, "decoy1.json", "mxfp4", "dsv41").loaded);
    try std.testing.expect(!TuningConfig.parseFromJson(nested_decoy_missing, "decoy2.json", "mxfp4", "dsv41").loaded);
}

test "tuning rejects invalid buckets and scopes cfg independently of candidates" {
    const doc =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "quant": "mxfp4_g32",
        \\  "entries": [
        \\    {
        \\      "shape": "dsv41",
        \\      "op": "gate_up_glu",
        \\      "batch": 1,
        \\      "candidates": [{"sg_per_tg": 8, "rps": 8, "k_unroll": 2, "stage_x": 1, "median_us": 99.0}],
        \\      "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0},
        \\      "parity_ok": true
        \\    },
        \\    {
        \\      "shape": "dsv41",
        \\      "op": "gate_up_glu",
        \\      "batch": 8,
        \\      "cfg": {"sg_per_tg": 3, "rps": 77, "k_unroll": 9, "stage_x": 5},
        \\      "parity_ok": true
        \\    }
        \\  ]
        \\}
    ;
    const cfg = TuningConfig.parseFromJson(doc, "test.json", "mxfp4", "dsv41");
    try std.testing.expect(cfg.loaded);
    try std.testing.expectEqual(@as(usize, 1), cfg.gu_len);
    const b1 = cfg.bucketFor(false, 1).?;
    try std.testing.expectEqual(@as(u32, 2), b1.sg_per_tg);
    try std.testing.expectEqual(@as(u32, 2), b1.rps);
    try std.testing.expectEqual(@as(u32, 1), b1.k_unroll);
    try std.testing.expectEqual(@as(u32, 0), b1.stage_x);
}

test "tuning exact-then-nearest lookup prevents cross-shape bucket mixing" {
    const multi =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m5_ultra",
        \\  "quant": "nvfp4_g16",
        \\  "shapes": {
        \\    "minimax_m3": {"hidden": 6144, "inter": 3072, "topk": 4, "no_gate": false, "use_ptrs": true, "kernel_variant": "ptrs_dec"},
        \\    "nemotron3_super": {"hidden": 1024, "inter": 2688, "topk": 22, "no_gate": true, "use_ptrs": true, "kernel_variant": "narrow"},
        \\    "softcap_mini": {"hidden": 2304, "inter": 1152, "topk": 8, "no_gate": false, "use_ptrs": true, "kernel_variant": "ptrs_dec"}
        \\  },
        \\  "entries": [
        \\    {"shape": "minimax_m3", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 1, "rps": 1, "k_unroll": 1, "stage_x": 0}, "parity_ok": true},
        \\    {"shape": "nemotron3_super", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 4, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true},
        \\    {"shape": "nemotron3_super", "op": "gate_up_glu", "batch": 8, "cfg": {"sg_per_tg": 1, "rps": 4, "k_unroll": 1, "stage_x": 0}, "parity_ok": true},
        \\    {"shape": "softcap_mini", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\  ]
        \\}
    ;
    // Unseen no-gate narrow K=2048 must select nemotron3_super (NOT gated softcap_mini!)
    const ng = TuningConfig.parseFromJsonEx(multi, "test.json", "nvfp4", "unseen_nogate", .{
        .kernel_variant = "narrow",
        .has_gate = false,
        .exact_k = 2048,
        .inter = 2048,
        .topk = 8,
    });
    try std.testing.expect(ng.loaded);
    try std.testing.expectEqualStrings("nemotron3_super", ng.matchedShape());
    // Unseen gated K=1024 must select softcap_mini (NOT no-gate nemotron3_super!)
    const g = TuningConfig.parseFromJsonEx(multi, "test.json", "nvfp4", "unseen_gated", .{
        .kernel_variant = "ptrs_dec",
        .has_gate = true,
        .exact_k = 1024,
        .inter = 1152,
        .topk = 8,
    });
    try std.testing.expect(g.loaded);
    try std.testing.expectEqualStrings("softcap_mini", g.matchedShape());
    try std.testing.expectEqual(@as(usize, 1), g.gu_len);
    const b8 = g.bucketForOrDefault(false, 8);
    try std.testing.expectEqual(@as(u32, 2), b8.sg_per_tg);
    try std.testing.expectEqual(@as(u32, 2), b8.rps);
}

test "tuning real committed apple_m5_ultra_nvfp4.json distinguishes narrow no-gate vs gated" {
    const content = TuningConfig.readSmallFile(std.testing.allocator, "tuning/apple_m5_ultra_nvfp4.json") orelse return error.SkipZigTest;
    defer std.testing.allocator.free(content);
    const ng = TuningConfig.parseFromJsonEx(content, "tuning/apple_m5_ultra_nvfp4.json", "nvfp4", "unseen_nogate_k2048", .{
        .kernel_variant = "narrow",
        .has_gate = false,
        .exact_k = 2048,
        .inter = 2048,
        .topk = 8,
    });
    try std.testing.expect(ng.loaded);
    try std.testing.expectEqualStrings("nemotron3_super", ng.matchedShape());
    const g = TuningConfig.parseFromJsonEx(content, "tuning/apple_m5_ultra_nvfp4.json", "nvfp4", "unseen_gated_k1024", .{
        .kernel_variant = "ptrs_dec",
        .has_gate = true,
        .exact_k = 1024,
        .inter = 1152,
        .topk = 8,
    });
    try std.testing.expect(g.loaded);
    try std.testing.expectEqualStrings("moe_d2304_i1152_softcap", g.matchedShape());
}

test "tuning digest builds selector-scoped JSON for tuned and untuned shapes" {
    const content = TuningConfig.readSmallFile(std.testing.allocator, "tuning/apple_m5_ultra_mxfp4.json") orelse return error.SkipZigTest;
    defer std.testing.allocator.free(content);
    var out: [8192]u8 = undefined;
    const tuned = TuningConfig.buildTuningDigestJson(content, "mxfp4", "dsv41", "apple_m5_ultra", 80, 0.0, &out);
    try std.testing.expect(tuned.len < 8192);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"tuned\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"gpu_cores\":80") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"sha256\":\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"gate_up_glu\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"down_combine\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, tuned, "\"tuned_us\":") != null);

    const untuned = TuningConfig.buildTuningDigestJson(content, "mxfp4", "unknown_shape", "apple_m5_ultra", 80, 900.0, &out);
    try std.testing.expect(std.mem.indexOf(u8, untuned, "\"tuned\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, untuned, "\"dram_floor_GB_s\":") != null);

    const no_file = TuningConfig.buildTuningDigestJson(null, "bf16", "qwen4_35b", "apple_m5_ultra", 80, 950.0, &out);
    try std.testing.expect(std.mem.indexOf(u8, no_file, "\"tuned\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, no_file, "950.0000") != null);
}

test "tuning fails closed on explicit gpu_cores mismatch and allows matching or absent gpu_cores" {
    const table_40c =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m4_max",
        \\  "gpu_cores": 40,
        \\  "quant": "mxfp4_g32",
        \\  "entries": [
        \\    {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "n_uniq": 6, "pairs": 6, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\  ]
        \\}
    ;
    const table_legacy =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m4_max",
        \\  "quant": "mxfp4_g32",
        \\  "entries": [
        \\    {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\  ]
        \\}
    ;
    // Mismatched host cores (32c vs table 40c) MUST fail closed
    const bad = TuningConfig.parseFromJsonEx(table_40c, "m4_40c.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 32 });
    try std.testing.expect(!bad.loaded);

    // Matching host cores (40c == 40c) succeeds
    const good = TuningConfig.parseFromJsonEx(table_40c, "m4_40c.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 40 });
    try std.testing.expect(good.loaded);
    try std.testing.expectEqual(@as(?u32, 40), good.tableGpuCores());

    // Legacy table without gpu_cores loads cleanly on 32c host
    const leg = TuningConfig.parseFromJsonEx(table_legacy, "m4.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 32 });
    try std.testing.expect(leg.loaded);
    try std.testing.expectEqual(@as(?u32, null), leg.tableGpuCores());

    // Digest also fails closed on gpu_cores mismatch
    var out: [4096]u8 = undefined;
    const bad_dig = TuningConfig.buildTuningDigestJson(table_40c, "mxfp4", "dsv41", "apple_m4_max", 32, 400.0, &out);
    try std.testing.expect(std.mem.indexOf(u8, bad_dig, "\"tuned\":false") != null);
}

test "tuning depth-scoping: nested batch, candidates parity_ok=false, and nested nax_min_rows/xmma_decode never leak" {
    const doc =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m5_ultra",
        \\  "gpu_cores": 80,
        \\  "quant": "mxfp4_g32",
        \\  "metadata": {
        \\    "nax_min_rows": 9999,
        \\    "xmma_decode": true,
        \\    "entries": [{"shape": "bogus", "op": "gate_up_glu", "batch": 999}]
        \\  },
        \\  "entries": [
        \\    {
        \\      "shape": "dsv41",
        \\      "op": "gate_up_glu",
        \\      "stats": {"batch": 999, "nax_min_rows": 8888, "xmma_decode": true},
        \\      "candidates": [
        \\        {"batch": 999, "sg_per_tg": 8, "rps": 8, "k_unroll": 2, "stage_x": 0, "parity_ok": false},
        \\        {"batch": 777, "sg_per_tg": 4, "rps": 4, "k_unroll": 1, "stage_x": 0, "parity_ok": false}
        \\      ],
        \\      "batch": 4,
        \\      "tuned_us": 123.5,
        \\      "cfg": {"nested": {"sg_per_tg": 8}, "sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0},
        \\      "parity_ok": true
        \\    },
        \\    {
        \\      "shape": "dsv41",
        \\      "op": "down_combine",
        \\      "candidates": [{"parity_ok": true}],
        \\      "batch": 4,
        \\      "cfg": {"sg_per_tg": 4, "rps": 4, "k_unroll": 1, "stage_x": 0},
        \\      "parity_ok": false
        \\    }
        \\  ]
        \\}
    ;
    const cfg = TuningConfig.parseFromJsonEx(doc, "scoped.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 80 });
    try std.testing.expect(cfg.loaded);
    // 1. Nested batch: 999 inside stats/candidates did NOT shadow real batch: 4
    // 2. candidates[].parity_ok: false did NOT drop winning gate_up_glu entry
    try std.testing.expectEqual(@as(usize, 1), cfg.gu_len);
    const gu = cfg.gu_buckets[0];
    try std.testing.expectEqual(@as(u32, 4), gu.batch);
    try std.testing.expectEqual(@as(u32, 2), gu.sg_per_tg);
    // 3. Top-level parity_ok: false DOES drop down_combine even though candidates[] has parity_ok: true
    try std.testing.expectEqual(@as(usize, 0), cfg.dc_len);
    // 4. Nested nax_min_rows: 9999 / xmma_decode: true inside metadata/stats did NOT leak
    try std.testing.expectEqual(@as(?u32, null), cfg.nax_min_rows);
    try std.testing.expectEqual(@as(?bool, null), cfg.xmma_decode);

    // Digest also keeps winning entry despite candidates[].parity_ok == false
    var out: [4096]u8 = undefined;
    const dig = TuningConfig.buildTuningDigestJson(doc, "mxfp4", "dsv41", "apple_m5_ultra", 80, 900.0, &out);
    try std.testing.expect(std.mem.indexOf(u8, dig, "\"tuned\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, dig, "\"batch\":4") != null);
    try std.testing.expect(std.mem.indexOf(u8, dig, "\"down_combine\"") == null);

    // Valid top-level dispatch_thresholds IS accepted, while nested decoy inside dispatch_thresholds is ignored
    const with_dt =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "quant": "mxfp4_g32",
        \\  "dispatch_thresholds": {
        \\    "debug": {"nax_min_rows": 9999, "xmma_decode": true},
        \\    "nax_min_rows": 64,
        \\    "xmma_decode": false
        \\  },
        \\  "entries": [
        \\    {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\  ]
        \\}
    ;
    const dt_cfg = TuningConfig.parseFromJson(with_dt, "dt.json", "mxfp4", "dsv41");
    try std.testing.expect(dt_cfg.loaded);
    try std.testing.expectEqual(@as(?u32, 64), dt_cfg.nax_min_rows);
    try std.testing.expectEqual(@as(?bool, false), dt_cfg.xmma_decode);

    // Unknown v2 schema fails closed (built via comptime concat to keep schema-registry literal guard clean)
    const v2 =
        "{\"schema\": \"hybridafd.tuning." ++ "v2\", \"quant\": \"mxfp4_g32\", \"entries\": [" ++
        "{\"shape\": \"dsv41\", \"op\": \"gate_up_glu\", \"batch\": 1, \"cfg\": {\"sg_per_tg\": 2, \"rps\": 2, \"k_unroll\": 1, \"stage_x\": 0}, \"parity_ok\": true}" ++
        "]}";
    try std.testing.expect(!TuningConfig.parseFromJson(v2, "v2.json", "mxfp4", "dsv41").loaded);
}

test "tuning cap safety: >32 shapes stream cleanly and >MAX_BUCKETS fails closed without OOB" {
    const a = std.testing.allocator;

    // 1. 40 shapes (> old 32-shape cap): nearest-shape query MUST find shape #39 cleanly
    {
        var doc: std.ArrayList(u8) = .empty;
        defer doc.deinit(a);
        try doc.appendSlice(a, "{\"schema\":\"hybridafd.tuning.v1\",\"quant\":\"mxfp4_g32\",\"shapes\":{");
        for (0..40) |i| {
            if (i > 0) try doc.append(a, ',');
            const h: u32 = @intCast(512 + i * 128);
            try doc.print(a, "\"shape_{d}\":{{\"hidden\":{d},\"inter\":1024,\"topk\":4,\"no_gate\":false,\"use_ptrs\":false,\"kernel_variant\":\"fused\"}}", .{ i, h });
        }
        try doc.appendSlice(a, "},\"entries\":[");
        try doc.appendSlice(a, "{\"shape\":\"shape_0\",\"op\":\"gate_up_glu\",\"batch\":1,\"cfg\":{\"sg_per_tg\":2,\"rps\":2,\"k_unroll\":1,\"stage_x\":0},\"parity_ok\":true},");
        try doc.appendSlice(a, "{\"shape\":\"shape_39\",\"op\":\"gate_up_glu\",\"batch\":1,\"cfg\":{\"sg_per_tg\":4,\"rps\":2,\"k_unroll\":1,\"stage_x\":0},\"parity_ok\":true}");
        try doc.appendSlice(a, "]}");

        const target_h: u32 = 512 + 39 * 128;
        const cfg = TuningConfig.parseFromJsonEx(doc.items, "many_shapes.json", "mxfp4", "unseen_shape", .{
            .kernel_variant = "fused",
            .has_gate = true,
            .exact_k = target_h,
            .inter = 1024,
            .topk = 4,
        });
        try std.testing.expect(cfg.loaded);
        try std.testing.expectEqualStrings("shape_39", cfg.matchedShape());
        try std.testing.expectEqual(@as(u32, 4), cfg.bucketFor(false, 1).?.sg_per_tg);
    }

    // 2. 24 buckets (> old 16-bucket cap) loads cleanly; MAX_BUCKETS+1 fails closed (loaded=false)
    {
        var ok_doc: std.ArrayList(u8) = .empty;
        defer ok_doc.deinit(a);
        try ok_doc.appendSlice(a, "{\"schema\":\"hybridafd.tuning.v1\",\"quant\":\"mxfp4_g32\",\"entries\":[");
        for (1..25) |b| {
            if (b > 1) try ok_doc.append(a, ',');
            try ok_doc.print(a, "{{\"shape\":\"dsv41\",\"op\":\"gate_up_glu\",\"batch\":{d},\"cfg\":{{\"sg_per_tg\":2,\"rps\":2,\"k_unroll\":1,\"stage_x\":0}},\"parity_ok\":true}}", .{b});
        }
        try ok_doc.appendSlice(a, "]}");
        const ok_cfg = TuningConfig.parseFromJson(ok_doc.items, "24b.json", "mxfp4", "dsv41");
        try std.testing.expect(ok_cfg.loaded);
        try std.testing.expectEqual(@as(usize, 24), ok_cfg.gu_len);

        var ovf_doc: std.ArrayList(u8) = .empty;
        defer ovf_doc.deinit(a);
        try ovf_doc.appendSlice(a, "{\"schema\":\"hybridafd.tuning.v1\",\"quant\":\"mxfp4_g32\",\"entries\":[");
        for (1..MAX_BUCKETS + 2) |b| {
            if (b > 1) try ovf_doc.append(a, ',');
            try ovf_doc.print(a, "{{\"shape\":\"dsv41\",\"op\":\"gate_up_glu\",\"batch\":{d},\"cfg\":{{\"sg_per_tg\":2,\"rps\":2,\"k_unroll\":1,\"stage_x\":0}},\"parity_ok\":true}}", .{b});
        }
        try ovf_doc.appendSlice(a, "]}");
        const ovf_cfg = TuningConfig.parseFromJson(ovf_doc.items, "ovf.json", "mxfp4", "dsv41");
        try std.testing.expect(!ovf_cfg.loaded);
    }
}

// Some codebook kernels support only two rows per SIMD group on down projection.
// Only their own build roots opt in. Measured buckets still take precedence.
fn twoRowDefault(comptime formats: anytype, quant_slug: []const u8, is_down: bool) ?TuningBucket {
    inline for (formats) |format| {
        if (std.mem.eql(u8, quant_slug, format)) {
            return .{ .batch = 1, .sg_per_tg = if (is_down) 4 else 2, .rps = 2, .k_unroll = 1, .stage_x = 0 };
        }
    }
    return null;
}

test "two-row fallback is isolated to the declaring worker and listed formats" {
    const formats = [_][]const u8{ "codebook_a", "codebook_b" };
    for (formats) |quant| {
        const down = twoRowDefault(formats, quant, true).?;
        try std.testing.expectEqual(2, down.rps);
        try std.testing.expectEqual(4, down.sg_per_tg);
        try std.testing.expectEqual(2, twoRowDefault(formats, quant, false).?.sg_per_tg);
        try std.testing.expectEqual(4, defaultBucket(quant, true).rps);
    }
    for ([_][]const u8{ "affine4", "affine8", "mxfp4", "nvfp4", "bf16", "fp8", "mxfp8" }) |quant| {
        try std.testing.expectEqual(null, twoRowDefault(formats, quant, true));
        try std.testing.expectEqual(null, twoRowDefault(formats, quant, false));
    }
}

test "tuning directory follows versioned and legacy lab binary layouts" {
    var buf: [256]u8 = undefined;
    for ([_][]const u8{
        "/repo/.build/bin/hybridafd-mac-worker",
        "/repo/.build/bin/current/hybridafd-mac-worker",
        "/repo/.build/bin/0123456789abcdef0123456789abcdef01234567/hybridafd-mac-worker",
    }) |exe| {
        try std.testing.expectEqualStrings("/repo/tuning", TuningConfig.tuningDirForExe(&buf, exe).?);
    }
}
