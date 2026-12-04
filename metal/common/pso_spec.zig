// SPDX-License-Identifier: Apache-2.0
//! Row-Streaming Metal 4 Kernel Recipe Specification, shader-exact
//! `RecipeLayout.validate()`, per-codec `MTLFunctionConstantValues` index map,
//! and recursive depth-4 `#include` resolver (`std`-only; zero Metal imports).
//!
//! Scoped EXCLUSIVELY to row-streaming workers (`afd_moe_worker.zig`, `affine_moe_worker.zig`)
//! and row-streaming quants (`mxfp4`, `nvfp4`, `affine4`, `affine8`, plus pre-landed `fp8b128`).
//! Never imported by non-row-streaming workers.
const std = @import("std");

const Allocator = std.mem.Allocator;

pub const MAX_INCLUDE_DEPTH: usize = 4;
pub const MAX_TG_MEM_BYTES: usize = 32768;
pub const AFFINE_DOWN_MAX_TOPK: u32 = 10;

pub const Codec = enum(u32) {
    mxfp4 = 0,
    nvfp4 = 1,
    affine4 = 2,
    affine8 = 3,
    fp8b128 = 4, // Block-128 FP8 (2D 128x128 scale blocks)

    pub fn slug(self: Codec) []const u8 {
        return switch (self) {
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
            .affine4 => "affine4",
            .affine8 => "affine8",
            .fp8b128 => "fp8b128",
        };
    }
};

pub const KernelVariant = enum {
    fused,
    ptrs_dec,
    narrow,
};

pub const OpKind = enum {
    gate_up_glu,
    down_combine,
};

pub const ActMode = enum(u32) {
    swiglu = 0,
    clamped_swiglu = 1,
    swiglu_oai = 2,
    relu2 = 3,
    softcapped_swiglu = 4,
};

pub const ScaleAddressing = enum {
    row_group,
    block2d,
};

pub const ScaleDtype = enum {
    ue8m0,
    fp8_e4m3,
    bf16_scale_bias,
    f32_block,
};

pub const CodecTraits = struct {
    /// Weight storage size in half-bytes per element (1 = 0.5 B/el FP4/Q4, 2 = 1.0 B/el Q8/FP8).
    bytes_per_weight_x2: u32,
    /// Number of K elements consumed per SIMD lane in one K-step.
    lane_width: u32,
    /// Quantization scale group size along K.
    group_size: u32,
    /// Full unrolled K-step across 32 SIMD lanes (32 * lane_width).
    k_step: u32,
    /// Scale addressing geometry (1D per-row groups vs 2D 128x128 blocks with `scale_row = row >> 7`).
    scale_addressing: ScaleAddressing,
    /// Scale representation.
    scale_dtype: ScaleDtype,
    /// Threadgroup staging bytes for `CFG_STAGE_X == 1` (`k_step * sizeof(bfloat)`).
    stage_x_bytes: usize,
    /// Maximum supported topk in `down_combine` (null = unbounded up to TG memory limit).
    down_max_topk: ?u32,
};

pub fn traitsFor(codec: Codec) CodecTraits {
    return switch (codec) {
        .mxfp4 => .{
            .bytes_per_weight_x2 = 1,
            .lane_width = 32,
            .group_size = 32,
            .k_step = 1024,
            .scale_addressing = .row_group,
            .scale_dtype = .ue8m0,
            .stage_x_bytes = 2048,
            .down_max_topk = null,
        },
        .nvfp4 => .{
            .bytes_per_weight_x2 = 1,
            .lane_width = 32,
            .group_size = 16,
            .k_step = 1024,
            .scale_addressing = .row_group,
            .scale_dtype = .fp8_e4m3,
            .stage_x_bytes = 2048,
            .down_max_topk = null,
        },
        .affine4 => .{
            .bytes_per_weight_x2 = 1,
            .lane_width = 32,
            .group_size = 64,
            .k_step = 1024,
            .scale_addressing = .row_group,
            .scale_dtype = .bf16_scale_bias,
            .stage_x_bytes = 2048,
            .down_max_topk = AFFINE_DOWN_MAX_TOPK,
        },
        .affine8 => .{
            .bytes_per_weight_x2 = 2,
            .lane_width = 16,
            .group_size = 64,
            .k_step = 512,
            .scale_addressing = .row_group,
            .scale_dtype = .bf16_scale_bias,
            .stage_x_bytes = 1024,
            .down_max_topk = AFFINE_DOWN_MAX_TOPK,
        },
        .fp8b128 => .{
            .bytes_per_weight_x2 = 2,
            .lane_width = 16,
            .group_size = 128,
            .k_step = 512,
            .scale_addressing = .block2d,
            .scale_dtype = .f32_block,
            .stage_x_bytes = 1024,
            .down_max_topk = null,
        },
    };
}

/// Explicit `(codec, variant, act_mode)` support matrix preventing silent activation fallback.
pub fn supportsCombo(codec: Codec, variant: KernelVariant, op: OpKind, act_mode: ActMode) bool {
    if (op == .down_combine) {
        return switch (codec) {
            .mxfp4, .nvfp4 => variant == .fused or variant == .ptrs_dec,
            .affine4, .affine8 => variant == .fused,
            .fp8b128 => variant == .ptrs_dec,
        };
    }
    return switch (codec) {
        .mxfp4 => switch (variant) {
            .fused => act_mode == .swiglu or act_mode == .clamped_swiglu,
            .ptrs_dec => true,
            .narrow => false,
        },
        .nvfp4 => switch (variant) {
            .fused => act_mode == .swiglu,
            .ptrs_dec => true,
            .narrow => act_mode == .relu2,
        },
        .affine4, .affine8 => switch (variant) {
            .fused => act_mode == .swiglu,
            .ptrs_dec, .narrow => false,
        },
        .fp8b128 => switch (variant) {
            .ptrs_dec => act_mode == .swiglu or act_mode == .clamped_swiglu,
            .fused, .narrow => false,
        },
    };
}

pub const ValidationError = error{
    InvalidDimensions,
    LaneAlignmentViolation,
    GroupAlignmentViolation,
    UnsupportedCombination,
    NarrowGateViolation,
    AffineTopkOverflow,
    InvalidLaunchParam,
    StageXForbidden,
    ThreadgroupMemoryOverflow,
};

pub const RecipeLayout = struct {
    codec: Codec,
    variant: KernelVariant,
    op: OpKind,
    act_mode: ActMode = .swiglu,
    has_gate: bool = true,
    hidden: u32,
    inter: u32,
    topk: u32,
    sg_per_tg: u32,
    rps: u32,
    k_unroll: u32 = 1,
    stage_x: u32 = 0,

    pub fn validate(self: RecipeLayout) ValidationError!void {
        const traits = traitsFor(self.codec);
        const k_dim: u32 = if (self.op == .gate_up_glu) self.hidden else self.inter;
        const out_dim: u32 = if (self.op == .gate_up_glu) self.inter else self.hidden;

        if (k_dim == 0 or out_dim == 0 or self.topk == 0) return error.InvalidDimensions;
        if (k_dim % traits.lane_width != 0) return error.LaneAlignmentViolation;
        if (k_dim % traits.group_size != 0) return error.GroupAlignmentViolation;

        if (!supportsCombo(self.codec, self.variant, self.op, self.act_mode)) {
            return error.UnsupportedCombination;
        }
        if (self.variant == .narrow) {
            if (self.codec != .nvfp4 or self.act_mode != .relu2 or self.has_gate or self.hidden > 2048) {
                return error.NarrowGateViolation;
            }
        }
        if (self.op == .down_combine) {
            if (traits.down_max_topk) |cap| {
                if (self.topk > cap) return error.AffineTopkOverflow;
            }
        }

        const sg_ok = (self.sg_per_tg == 1 or self.sg_per_tg == 2 or self.sg_per_tg == 4 or self.sg_per_tg == 8);
        const rps_ok = (self.rps == 1 or self.rps == 2 or self.rps == 4 or self.rps == 8);
        const ku_ok = (self.k_unroll == 1 or self.k_unroll == 2);
        const sx_ok = (self.stage_x == 0 or self.stage_x == 1);
        if (!sg_ok or !rps_ok or !ku_ok or !sx_ok) return error.InvalidLaunchParam;

        if (self.stage_x != 0 and (self.op == .down_combine or self.sg_per_tg == 1)) {
            return error.StageXForbidden;
        }

        const tg_bytes: usize = if (self.op == .down_combine)
            (if (self.sg_per_tg > 1) @as(usize, self.topk) * (@as(usize, self.rps) + 1) * @sizeOf(f32) else 0)
        else
            (if (self.stage_x != 0) traits.stage_x_bytes else 0);
        if (tg_bytes > MAX_TG_MEM_BYTES) return error.ThreadgroupMemoryOverflow;
    }
};

/// Semantic role of FC index 6/7 preventing silent collisions between MXFP4 `act_limit`
/// and NVFP4 `gate_softcap` / `up_softcap`.
pub const Fc6Role = enum {
    none,
    mxfp4_act_limit,
    nvfp4_gate_softcap,
};

pub const FunctionConstantMap = struct {
    fc4_has_gate: ?u32 = null,
    fc5_act_mode: ?u32 = null,
    fc6_role: Fc6Role = .none,
    fc6_f32: ?f32 = null,
    fc7_up_softcap: ?f32 = null,
};

pub fn functionConstantsFor(
    codec: Codec,
    variant: KernelVariant,
    op: OpKind,
    act_mode: ActMode,
    has_gate: bool,
    act_limit: f32,
    act_alpha: f32,
) FunctionConstantMap {
    if (op == .down_combine) return .{};
    var out: FunctionConstantMap = .{};
    if (variant == .ptrs_dec or variant == .narrow) {
        out.fc4_has_gate = if (has_gate) 1 else 0;
    }
    switch (codec) {
        .mxfp4 => {
            out.fc5_act_mode = @backingInt(act_mode);
            if (variant == .fused) {
                out.fc6_role = .mxfp4_act_limit;
                out.fc6_f32 = act_limit;
            }
        },
        .nvfp4 => {
            if (variant == .ptrs_dec or variant == .narrow) {
                out.fc5_act_mode = @backingInt(act_mode);
                if (act_mode == .softcapped_swiglu) {
                    out.fc6_role = .nvfp4_gate_softcap;
                    out.fc6_f32 = act_limit;
                    out.fc7_up_softcap = act_alpha;
                }
            }
        },
        .affine4, .affine8 => {},
        .fp8b128 => {
            out.fc5_act_mode = @backingInt(act_mode);
        },
    }
    return out;
}

pub const IncludeEntry = struct {
    name: []const u8,
    content: []const u8,
};

pub const IncludeError = error{
    IncludeDepthExceeded,
    IncludeNotFound,
    OutOfMemory,
};

fn findInclude(entries: []const IncludeEntry, raw_path: []const u8) ?[]const u8 {
    for (entries) |e| {
        if (std.mem.eql(u8, e.name, raw_path)) return e.content;
    }
    // Basename fallback matching tools/tune_runner.py:155,190
    const base = if (std.mem.lastIndexOfScalar(u8, raw_path, '/')) |slash|
        raw_path[slash + 1 ..]
    else
        raw_path;
    for (entries) |e| {
        const eb = if (std.mem.lastIndexOfScalar(u8, e.name, '/')) |s| e.name[s + 1 ..] else e.name;
        if (std.mem.eql(u8, eb, base)) return e.content;
    }
    return null;
}

fn expandMslIncludesRec(
    a: Allocator,
    src: []const u8,
    entries: []const IncludeEntry,
    depth: usize,
    out: *std.ArrayListUnmanaged(u8),
) IncludeError!void {
    if (depth > MAX_INCLUDE_DEPTH) return error.IncludeDepthExceeded;
    var it = std.mem.splitScalar(u8, src, '\n');
    var first = true;
    while (it.next()) |line| {
        if (!first) try out.append(a, '\n');
        first = false;
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "#include \"")) {
            const rest = trimmed["#include \"".len..];
            if (std.mem.indexOfScalar(u8, rest, '"')) |qend| {
                const inc_name = rest[0..qend];
                const body = findInclude(entries, inc_name) orelse return error.IncludeNotFound;
                try expandMslIncludesRec(a, body, entries, depth + 1, out);
                continue;
            }
        }
        try out.appendSlice(a, line);
    }
}

/// Recursively expand `#include "..."` directives up to depth 4 with basename fallback,
/// matching `tools/tune_runner.py:expand_metal_source`.
pub fn expandMslIncludes(
    a: Allocator,
    root_src: []const u8,
    entries: []const IncludeEntry,
) IncludeError![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    try expandMslIncludesRec(a, root_src, entries, 0, &out);
    return out.toOwnedSlice(a);
}

test "RecipeLayout.validate accepts production K-tail shapes and rejects hazards" {
    // DeepSeek-V4.1 K-tail (inter=2304 is not multiple of 1024, must PASS!)
    const dsv41_dc: RecipeLayout = .{
        .codec = .mxfp4,
        .variant = .fused,
        .op = .down_combine,
        .act_mode = .clamped_swiglu,
        .hidden = 5120,
        .inter = 2304,
        .topk = 6,
        .sg_per_tg = 4,
        .rps = 4,
    };
    try dsv41_dc.validate();

    // Nemotron narrow-K ReLU2 must PASS for H=1024 and H=1344, FAIL for H=2304
    const nem_ok: RecipeLayout = .{
        .codec = .nvfp4,
        .variant = .narrow,
        .op = .gate_up_glu,
        .act_mode = .relu2,
        .has_gate = false,
        .hidden = 1344,
        .inter = 2304,
        .topk = 22,
        .sg_per_tg = 4,
        .rps = 2,
    };
    try nem_ok.validate();
    var nem_too_wide = nem_ok;
    nem_too_wide.hidden = 2304;
    try std.testing.expectError(error.NarrowGateViolation, nem_too_wide.validate());

    // Affine down_combine topk > 10 stack cap must FAIL
    const aff_ovf: RecipeLayout = .{
        .codec = .affine4,
        .variant = .fused,
        .op = .down_combine,
        .hidden = 4096,
        .inter = 1024,
        .topk = 12,
        .sg_per_tg = 2,
        .rps = 4,
    };
    try std.testing.expectError(error.AffineTopkOverflow, aff_ovf.validate());

    // stage_x=1 forbidden on down_combine and sg_per_tg=1
    var bad_sx = dsv41_dc;
    bad_sx.stage_x = 1;
    try std.testing.expectError(error.StageXForbidden, bad_sx.validate());

    // Pre-landed fp8b128 ptrs_dec support row validates cleanly (group=128, lane=16, block2d)
    const fp8_ok: RecipeLayout = .{
        .codec = .fp8b128,
        .variant = .ptrs_dec,
        .op = .gate_up_glu,
        .act_mode = .swiglu,
        .hidden = 4096,
        .inter = 1536,
        .topk = 8,
        .sg_per_tg = 4,
        .rps = 2,
    };
    try fp8_ok.validate();
    try std.testing.expectEqual(ScaleAddressing.block2d, traitsFor(.fp8b128).scale_addressing);
    try std.testing.expectEqual(ScaleDtype.f32_block, traitsFor(.fp8b128).scale_dtype);
}

test "functionConstantsFor separates MXFP4 FC6 act_limit from NVFP4 FC6 gate_softcap" {
    const mx = functionConstantsFor(.mxfp4, .fused, .gate_up_glu, .clamped_swiglu, true, 10.0, 1.702);
    try std.testing.expectEqual(Fc6Role.mxfp4_act_limit, mx.fc6_role);
    try std.testing.expectEqual(@as(?f32, 10.0), mx.fc6_f32);
    try std.testing.expectEqual(@as(?f32, null), mx.fc7_up_softcap);

    const nv = functionConstantsFor(.nvfp4, .ptrs_dec, .gate_up_glu, .softcapped_swiglu, true, 4.0, 25.0);
    try std.testing.expectEqual(Fc6Role.nvfp4_gate_softcap, nv.fc6_role);
    try std.testing.expectEqual(@as(?f32, 4.0), nv.fc6_f32);
    try std.testing.expectEqual(@as(?f32, 25.0), nv.fc7_up_softcap);
}

test "expandMslIncludes resolves nested includes up to depth 4 and rejects depth overflow" {
    const a = std.testing.allocator;
    const entries = [_]IncludeEntry{
        .{ .name = "codecs/mxfp4.metal", .content = "#include \"fp4_common.metal\"\n// mxfp4" },
        .{ .name = "fp4_common.metal", .content = "// common" },
    };
    const expanded = try expandMslIncludes(a, "#include \"codecs/mxfp4.metal\"\n// main", &entries);
    defer a.free(expanded);
    try std.testing.expectEqualStrings("// common\n// mxfp4\n// main", expanded);

    // Cycle exceeds MAX_INCLUDE_DEPTH and fails closed
    const cyclic = [_]IncludeEntry{
        .{ .name = "a.metal", .content = "#include \"b.metal\"" },
        .{ .name = "b.metal", .content = "#include \"a.metal\"" },
    };
    try std.testing.expectError(error.IncludeDepthExceeded, expandMslIncludes(a, "#include \"a.metal\"", &cyclic));
}
