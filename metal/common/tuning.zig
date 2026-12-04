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
pub const MAX_BUCKETS: usize = 16;

pub const ShapeQuery = struct {
    kernel_variant: ?[]const u8 = null,
    has_gate: ?bool = null,
    exact_k: u32 = 0,
    inter: u32 = 0,
    topk: u32 = 0,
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

    fn findTopLevelKeyColon(obj: []const u8, key: []const u8) ?usize {
        var brace_depth: i32 = 0;
        var bracket_depth: i32 = 0;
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
            } else if (c == '}') {
                brace_depth -= 1;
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

    fn extractTopLevelObject(obj: []const u8, key: []const u8) ?[]const u8 {
        const colon = findTopLevelKeyColon(obj, key) orelse return null;
        var i = colon + 1;
        while (i < obj.len and (obj[i] == ' ' or obj[i] == '\t' or obj[i] == '\n' or obj[i] == '\r')) : (i += 1) {}
        if (i >= obj.len or obj[i] != '{') return null;
        const end = findMatchingBracket(obj, i, '{', '}') orelse return null;
        return obj[i .. end + 1];
    }

    fn extractTopLevelArray(obj: []const u8, key: []const u8) ?[]const u8 {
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
            std.mem.eql(u8, quant_slug, "fp8b128");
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

    fn parseShapesMap(text: []const u8, out: []ShapeMeta) usize {
        var count: usize = 0;
        const shapes_obj = extractTopLevelObject(text, "shapes") orelse return 0;
        var depth: i32 = 0;
        var cur: usize = 1;
        while (cur < shapes_obj.len and count < out.len) {
            const c = shapes_obj[cur];
            if (c == '}') {
                if (depth == 0) break;
                depth -= 1;
                cur += 1;
                continue;
            }
            if (c == '{') {
                depth += 1;
                cur += 1;
                continue;
            }
            if (depth == 0 and c == '"') {
                const kstart = cur + 1;
                var kend = kstart;
                while (kend < shapes_obj.len and shapes_obj[kend] != '"') : (kend += 1) {}
                if (kend >= shapes_obj.len) break;
                const sname = shapes_obj[kstart..kend];
                var j = kend + 1;
                while (j < shapes_obj.len and shapes_obj[j] != ':') : (j += 1) {}
                if (j >= shapes_obj.len) break;
                const b1 = std.mem.indexOfScalarPos(u8, shapes_obj, j, '{') orelse break;
                const b2 = findMatchingBracket(shapes_obj, b1, '{', '}') orelse break;
                const sobj = shapes_obj[b1 .. b2 + 1];
                const no_gate = parseJsonBool(sobj, "no_gate") orelse false;
                const use_ptrs = parseJsonBool(sobj, "use_ptrs") orelse false;
                const kv = parseTopLevelJsonStr(sobj, "kernel_variant") orelse (if (use_ptrs) "ptrs_dec" else "fused");
                out[count] = .{
                    .name = sname,
                    .hidden = parseJsonUint(sobj, "hidden") orelse 0,
                    .inter = parseJsonUint(sobj, "inter") orelse 0,
                    .topk = parseJsonUint(sobj, "topk") orelse 0,
                    .has_gate = !no_gate,
                    .use_ptrs = use_ptrs or std.mem.eql(u8, kv, "ptrs_dec") or std.mem.eql(u8, kv, "narrow"),
                    .kernel_variant = kv,
                };
                count += 1;
                cur = b2 + 1;
                continue;
            }
            cur += 1;
        }
        return count;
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
        const epos = std.mem.indexOf(u8, text, "\"entries\"") orelse return false;
        const arr_start = std.mem.indexOfScalarPos(u8, text, epos, '[') orelse return false;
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
                if (quantMatches(entry_quant, quant_slug) and std.mem.eql(u8, entry_shape, target_shape)) {
                    const op = parseJsonStr(obj, "op") orelse "";
                    if (std.mem.eql(u8, op, "gate_up_glu") or std.mem.eql(u8, op, "down_combine")) {
                        return true;
                    }
                }
            }
            cur = b2 + 1;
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

        const doc_quant = parseTopLevelJsonStr(text, "quant") orelse "";
        if (parseTopLevelJsonStr(text, "chip_slug")) |cs| {
            const cn = @min(cs.len, out.chip_slug_buf.len);
            @memcpy(out.chip_slug_buf[0..cn], cs[0..cn]);
            out.chip_slug_len = cn;
        }
        out.nax_min_rows = parseJsonUint(text, "nax_min_rows");
        out.xmma_decode = parseJsonBool(text, "xmma_decode");

        // Exact-then-nearest single-shape selection (never mix buckets across shapes).
        var selected_shape: ?[]const u8 = null;
        if (preferred_shape) |ps| {
            if (ps.len > 0 and shapeHasQuantEntry(text, doc_quant, quant_slug, ps)) {
                selected_shape = ps;
            }
        }
        if (selected_shape == null) {
            if (query) |q| {
                var metas: [32]ShapeMeta = undefined;
                const n_meta = parseShapesMap(text, &metas);
                var best_idx: ?usize = null;
                var best_gate_pen: u32 = std.math.maxInt(u32);
                var best_var_pen: u32 = std.math.maxInt(u32);
                var best_k_pen: u32 = std.math.maxInt(u32);
                var best_i_pen: u32 = std.math.maxInt(u32);
                var best_tk_pen: u32 = std.math.maxInt(u32);
                for (metas[0..n_meta], 0..) |m, idx| {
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
                    const better = (best_idx == null) or
                        (gate_pen < best_gate_pen) or
                        (gate_pen == best_gate_pen and var_pen < best_var_pen) or
                        (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen < best_k_pen) or
                        (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen == best_k_pen and i_pen < best_i_pen) or
                        (gate_pen == best_gate_pen and var_pen == best_var_pen and k_pen == best_k_pen and i_pen == best_i_pen and tk_pen < best_tk_pen);
                    if (better) {
                        best_idx = idx;
                        best_gate_pen = gate_pen;
                        best_var_pen = var_pen;
                        best_k_pen = k_pen;
                        best_i_pen = i_pen;
                        best_tk_pen = tk_pen;
                    }
                }
                if (best_idx) |bi| selected_shape = metas[bi].name;
            }
        }

        if (extractTopLevelArray(text, "entries")) |arr| {
            var cur: usize = 1;
            while (cur < arr.len) {
                const b1 = std.mem.indexOfScalarPos(u8, arr, cur, '{') orelse break;
                const b2 = findMatchingBracket(arr, b1, '{', '}') orelse break;
                const obj = arr[b1 .. b2 + 1];
                const parity_ok = parseJsonBool(obj, "parity_ok") orelse true;
                if (parity_ok) {
                    const entry_quant = parseTopLevelJsonStr(obj, "quant") orelse doc_quant;
                    const entry_shape = parseTopLevelJsonStr(obj, "shape") orelse "";
                    const op = parseTopLevelJsonStr(obj, "op") orelse "";
                    const is_gu = std.mem.eql(u8, op, "gate_up_glu");
                    const is_dc = std.mem.eql(u8, op, "down_combine");
                    if ((is_gu or is_dc) and quantMatches(entry_quant, quant_slug)) {
                        if (selected_shape == null and entry_shape.len > 0) {
                            selected_shape = entry_shape;
                        }
                        const shape_ok = if (selected_shape) |ss|
                            std.mem.eql(u8, entry_shape, ss)
                        else
                            true;
                        if (shape_ok) {
                            // Always scope to nested "cfg": { ... } so "candidates" arrays can never shadow cfg fields;
                            // reject entries lacking an explicit "cfg" object.
                            const cfg_scope = extractTopLevelObject(obj, "cfg") orelse continue;
                            const batch = parseJsonUint(obj, "batch") orelse 0;
                            const sg = parseJsonUint(cfg_scope, "sg_per_tg") orelse 0;
                            const rps = parseJsonUint(cfg_scope, "rps") orelse 0;
                            const ku = parseJsonUint(cfg_scope, "k_unroll") orelse 1;
                            const sx = parseJsonUint(cfg_scope, "stage_x") orelse 0;
                            if (batch > 0) {
                                const bkt: TuningBucket = .{
                                    .batch = batch,
                                    .sg_per_tg = sg,
                                    .rps = rps,
                                    .k_unroll = ku,
                                    .stage_x = sx,
                                };
                                if (isValidBucket(bkt, is_dc, quant_slug)) {
                                    if (is_gu and out.gu_len < out.gu_buckets.len) {
                                        out.gu_buckets[out.gu_len] = bkt;
                                        out.gu_len += 1;
                                        if (out.shape_len == 0 and entry_shape.len > 0) {
                                            const sn = @min(entry_shape.len, out.shape_buf.len);
                                            @memcpy(out.shape_buf[0..sn], entry_shape[0..sn]);
                                            out.shape_len = sn;
                                        }
                                    } else if (is_dc and out.dc_len < out.dc_buckets.len) {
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
                    }
                }
                cur = b2 + 1;
            }
        }

        if (out.gu_len > 0 or out.dc_len > 0 or out.nax_min_rows != null or out.xmma_decode != null) {
            out.loaded = true;
            const n = @min(path.len, out.path_buf.len);
            @memcpy(out.path_buf[0..n], path[0..n]);
            out.path_len = n;
        }
        return out;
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
        // Explicit --tuning path fails closed (never silently falls through to auto/defaults).
        if (explicit_path) |ep| {
            if (ep.len > 0) {
                if (readSmallFile(a, ep)) |content| {
                    defer a.free(content);
                    return parseFromJsonEx(content, ep, quant_slug, preferred_shape, query);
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
        var auto_buf: [128]u8 = undefined;
        var def_buf: [128]u8 = undefined;
        const def_path = std.fmt.bufPrint(&def_buf, "tuning/defaults_{s}.json", .{quant_slug}) catch "tuning/defaults_mxfp4.json";
        const auto_path = std.fmt.bufPrint(&auto_buf, "tuning/{s}_{s}.json", .{ slug, quant_slug }) catch def_path;

        const candidates: [3]?[]const u8 = .{
            if (std.c.getenv("HYBRIDAFD_TUNING_JSON")) |ev| std.mem.span(ev) else null,
            auto_path,
            def_path,
        };
        for (&candidates) |opt_path| {
            const p = opt_path orelse continue;
            if (p.len == 0) continue;
            if (readSmallFile(a, p)) |content| {
                defer a.free(content);
                const parsed = parseFromJsonEx(content, p, quant_slug, preferred_shape, query);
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
