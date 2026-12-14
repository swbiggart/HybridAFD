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
    bf16 = 5, // Native unquantized BF16
    mxfp8 = 6, // MXFP8 (FP8 E4M3FN + UE8M0 block-32 scale)

    pub fn slug(self: Codec) []const u8 {
        return switch (self) {
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
            .affine4 => "affine4",
            .affine8 => "affine8",
            .fp8b128 => "fp8b128",
            .bf16 => "bf16",
            .mxfp8 => "mxfp8",
        };
    }
};

/// Direct BF16/FP8 storage is contiguous for prefill. Clamped activation and
/// distributed reduction also need rank-local expert pointers for decode.
pub fn needsDirectPtrs(codec: Codec, act_mode: u32, world: u32) bool {
    return (codec == .bf16 or codec == .fp8b128) and (world > 1 or act_mode != 0);
}

pub const LocalDispatch = enum { pointers, contiguous, upstream };

/// Only MXFP4 layers can carry a TensorFold ExpertPtrs table. A small buffer
/// used for unused bindings on other codecs is never such a table.
pub fn localDispatch(codec: Codec, ptrs: bool, contig: bool, allow_contig: bool) !LocalDispatch {
    if (ptrs) return .pointers;
    if (contig and allow_contig) return .contiguous;
    if (codec != .mxfp4) return error.UnsupportedExpertTable;
    return .upstream;
}

pub fn requireUpstreamTable(codec: Codec, length: usize, experts: u32, stride: usize) !void {
    if (codec != .mxfp4 or experts == 0 or stride == 0 or length / stride < experts)
        return error.UnsupportedExpertTable;
}

test "EP=2 BF16 dispatch selects rank-local pointers for FP32 reduction" {
    for ([_]Codec{ .bf16, .fp8b128 }) |codec| {
        try std.testing.expect(!needsDirectPtrs(codec, 0, 1));
        try std.testing.expect(needsDirectPtrs(codec, 1, 1));
        try std.testing.expectEqual(LocalDispatch.contiguous, try localDispatch(codec, false, true, true));
        const ptrs = needsDirectPtrs(codec, 0, 2);
        try std.testing.expect(ptrs);
        for ([_]bool{ false, true }) |allow_contig| {
            try std.testing.expectEqual(LocalDispatch.pointers, try localDispatch(codec, ptrs, true, allow_contig));
        }
        try std.testing.expectError(error.UnsupportedExpertTable, localDispatch(codec, false, true, false));
        try std.testing.expectError(error.UnsupportedExpertTable, requireUpstreamTable(codec, 256, 4, 32));
    }
    try std.testing.expectEqual(LocalDispatch.upstream, try localDispatch(.mxfp4, false, false, false));
    try requireUpstreamTable(.mxfp4, 192, 4, 48);
    try std.testing.expectError(error.UnsupportedExpertTable, requireUpstreamTable(.mxfp4, 191, 4, 48));
    try std.testing.expectError(error.UnsupportedExpertTable, requireUpstreamTable(.nvfp4, 192, 4, 48));
}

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
    none,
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
        .bf16 => .{
            .bytes_per_weight_x2 = 4,
            .lane_width = 8,
            .group_size = 8,
            .k_step = 256,
            .scale_addressing = .row_group,
            .scale_dtype = .none,
            .stage_x_bytes = 512,
            .down_max_topk = null,
        },
        .mxfp8 => .{
            .bytes_per_weight_x2 = 2,
            .lane_width = 16,
            .group_size = 32,
            .k_step = 512,
            .scale_addressing = .row_group,
            .scale_dtype = .ue8m0,
            .stage_x_bytes = 1024,
            .down_max_topk = null,
        },
    };
}

/// Explicit `(codec, variant, act_mode)` support matrix preventing silent activation fallback.
pub fn supportsCombo(codec: Codec, variant: KernelVariant, op: OpKind, act_mode: ActMode) bool {
    if (op == .down_combine) {
        return switch (codec) {
            .mxfp4, .nvfp4, .fp8b128, .bf16, .mxfp8 => variant == .fused or variant == .ptrs_dec,
            .affine4, .affine8 => variant == .fused,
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
        .mxfp8 => switch (variant) {
            .fused => act_mode == .swiglu,
            .ptrs_dec => true,
            .narrow => false,
        },
        .affine4, .affine8 => switch (variant) {
            .fused => act_mode == .swiglu,
            .ptrs_dec, .narrow => false,
        },
        .fp8b128, .bf16 => switch (variant) {
            .fused => act_mode == .swiglu,
            .ptrs_dec => act_mode == .swiglu or act_mode == .clamped_swiglu,
            .narrow => false,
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
        .fp8b128, .bf16, .mxfp8 => {
            if (variant == .ptrs_dec) {
                out.fc5_act_mode = @backingInt(act_mode);
            }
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

// ============================================================================
// Shared MoE Metal Kernel ABI Structs & Dispatch Geometry Helpers
// (Matching `metal/kernels/fp4_common.metal` byte-for-byte; std-only, zero Metal imports)
// ============================================================================

/// Per-expert GPU pointer table entry matching `struct Fp4ExpertPtrs` in `fp4_common.metal`.
pub const Fp4ExpertPtrs = extern struct {
    wg: u64,
    sg: u64,
    wu: u64,
    su: u64,
    wd: u64,
    sd: u64,
    s2_g: f32,
    s2_u: f32,
    s2_d: f32,
    pad: f32 = 0.0,
};

/// Grouped-by-expert prefill/decode tile descriptor matching `struct GroupedTile` in `fp4_common.metal`.
pub const GroupedTile = extern struct {
    expert: u32,
    offset: u32,
    count: u32,
    pad: u32 = 0,
};

/// Grouped & pointer-table kernel arguments matching `struct GroupedArgs` in `fp4_common.metal`.
pub const GroupedArgs = extern struct {
    hidden: u32,
    inter: u32,
    e_start: u32,
    e_count: u32,
    topk: u32,
    n_rows: u32,
    n_tiles: u32,
    act_mode: u32,
    scale_g: f32,
    scale_u: f32,
    scale_d: f32,
    act_limit: f32,
    act_alpha: f32 = 1.702,
    gate_softcap: f32 = 0.0,
    up_softcap: f32 = 0.0,
    pad2: u32 = 0,
};

/// Contiguous fused decode & weighted-combine arguments matching `struct FusedArgs` in `fp4_common.metal`.
pub const FusedArgs = extern struct {
    hidden: u32,
    inter: u32,
    e_start: u32,
    e_count: u32,
    topk: u32,
    n_rows: u32,
    scale_g: f32,
    scale_u: f32,
    scale_d: f32,
};

comptime {
    if (@sizeOf(Fp4ExpertPtrs) != 64) @compileError("Fp4ExpertPtrs ABI size mismatch (expected 64 B)");
    if (@sizeOf(GroupedTile) != 16) @compileError("GroupedTile ABI size mismatch (expected 16 B)");
    if (@sizeOf(GroupedArgs) != 64) @compileError("GroupedArgs ABI size mismatch (expected 64 B)");
    if (@sizeOf(FusedArgs) != 36) @compileError("FusedArgs ABI size mismatch (expected 36 B)");
}

/// Grid & threadgroup launch geometry for a Metal compute dispatch.
pub const DecodeLaunch = struct {
    grid_x: u32,
    grid_y: u32,
    tg_threads: u32,
    tg_mem_bytes: usize = 0,
};

/// Compute `gate_up_glu` (fused, `ptrs_dec`, or `narrow`) grid, threadgroup, and staging-memory launch geometry.
pub fn gateUpDecodeLaunch(
    codec: Codec,
    sg_per_tg: u32,
    rps: u32,
    stage_x: u32,
    inter: u32,
    slots: u32,
) DecodeLaunch {
    const rows_per_tg = sg_per_tg * rps;
    return .{
        .grid_x = (inter + rows_per_tg - 1) / rows_per_tg,
        .grid_y = slots,
        .tg_threads = sg_per_tg * 32,
        .tg_mem_bytes = if (stage_x != 0) traitsFor(codec).stage_x_bytes else 0,
    };
}

/// Compute `down_combine` (fused or `ptrs_dec`) grid, threadgroup, and 16-byte-aligned partial-sum memory geometry.
pub fn downCombineDecodeLaunch(
    sg_per_tg: u32,
    rps: u32,
    hidden: u32,
    topk: u32,
    n_rows: u32,
) DecodeLaunch {
    const raw_tg: usize = if (sg_per_tg > 1)
        @as(usize, topk) * (@as(usize, rps) + 1) * @sizeOf(f32)
    else
        0;
    return .{
        .grid_x = (hidden + rps - 1) / rps,
        .grid_y = n_rows,
        .tg_threads = sg_per_tg * 32,
        .tg_mem_bytes = if (raw_tg > 0) (raw_tg + 15) & ~@as(usize, 15) else 0,
    };
}

/// Compute `fp4_weighted_combine` / MoE combine grid geometry (256 threads per TG along `hidden`).
pub fn weightedCombineLaunch(hidden: u32, n_rows: u32) DecodeLaunch {
    return .{
        .grid_x = (hidden + 255) / 256,
        .grid_y = n_rows,
        .tg_threads = 256,
    };
}

/// Compute grouped/MMA tile-dispatched MoE grid geometry (128 threads = 4 SIMDgroups per TG).
pub fn groupedLaunch(out_dim: u32, n_tiles: u32, cols_per_tg: u32) DecodeLaunch {
    return .{
        .grid_x = (out_dim + cols_per_tg - 1) / cols_per_tg,
        .grid_y = n_tiles,
        .tg_threads = 128,
    };
}

/// Upper-bound tile count for grouped-by-expert MoE tiling with block height `bm`.
pub fn groupedTileBudget(num_experts: usize, pairs: usize, bm: usize) usize {
    return @min(num_experts, pairs) + pairs / bm + 2;
}

/// Verify weight/scale byte-offset alignment for pointer-table Metal loads (`uint2` weights + codec scale vector).
pub fn checkExpertPtrAlignment(codec: Codec, weight_off: usize, scale_off: usize) bool {
    if ((weight_off & 7) != 0) return false;
    const scale_mask: usize = switch (codec) {
        .mxfp4, .bf16, .mxfp8 => 0,
        .nvfp4, .affine4, .affine8 => 1,
        .fp8b128 => 3,
    };
    return (scale_off & scale_mask) == 0;
}

/// Validate every loaded (or fallback default) `gate_up_glu` and `down_combine` tuning bucket
/// against `RecipeLayout.validate()`. Duck-typed on `tuning` to keep `pso_spec.zig` libc-free.
pub fn validateTuningBuckets(
    codec: Codec,
    gu_variant: KernelVariant,
    dc_variant: KernelVariant,
    act_mode: ActMode,
    has_gate: bool,
    hidden: u32,
    inter: u32,
    topk: u32,
    tuning: anytype,
) ValidationError!void {
    const gu_bkts = if (tuning.gu_len > 0)
        tuning.gu_buckets[0..tuning.gu_len]
    else
        &.{tuning.bucketForOrDefault(false, 1)};
    for (gu_bkts) |bkt| {
        try (RecipeLayout{
            .codec = codec,
            .variant = gu_variant,
            .op = .gate_up_glu,
            .act_mode = act_mode,
            .has_gate = has_gate,
            .hidden = hidden,
            .inter = inter,
            .topk = topk,
            .sg_per_tg = bkt.sg_per_tg,
            .rps = bkt.rps,
            .k_unroll = bkt.k_unroll,
            .stage_x = bkt.stage_x,
        }).validate();
    }
    const dc_bkts = if (tuning.dc_len > 0)
        tuning.dc_buckets[0..tuning.dc_len]
    else
        &.{tuning.bucketForOrDefault(true, 1)};
    for (dc_bkts) |bkt| {
        try (RecipeLayout{
            .codec = codec,
            .variant = dc_variant,
            .op = .down_combine,
            .act_mode = act_mode,
            .has_gate = has_gate,
            .hidden = hidden,
            .inter = inter,
            .topk = topk,
            .sg_per_tg = bkt.sg_per_tg,
            .rps = bkt.rps,
            .k_unroll = bkt.k_unroll,
            .stage_x = bkt.stage_x,
        }).validate();
    }
}

/// Build grouped-by-expert `GroupedTile` descriptors and compacted slot permutation from precomputed per-expert `counts`.
pub fn buildGroupedTilesFromCounts(
    ids: []const u32,
    counts: []const u32,
    offsets: []u32,
    cursor: []u32,
    tiles: [*]GroupedTile,
    slots: [*]u32,
    bm: u32,
) u32 {
    const num_e = counts.len;
    var cur: u32 = 0;
    var n_tiles: u32 = 0;
    for (0..num_e) |e| {
        offsets[e] = cur;
        const c = counts[e];
        var off_e: u32 = 0;
        while (off_e < c) : (off_e += bm) {
            const take = @min(bm, c - off_e);
            tiles[n_tiles] = .{ .expert = @intCast(e), .offset = cur + off_e, .count = take };
            n_tiles += 1;
        }
        cur += c;
    }
    @memcpy(cursor[0..num_e], offsets[0..num_e]);
    for (ids, 0..) |eid, s| {
        if (eid < num_e) {
            const pos = cursor[eid];
            slots[pos] = @intCast(s);
            cursor[eid] = pos + 1;
        }
    }
    return n_tiles;
}

/// Count expert assignments in `ids` and build grouped-by-expert tiles + slot permutation in one pass.
pub fn buildGroupedTiles(
    ids: []const u32,
    counts: []u32,
    offsets: []u32,
    cursor: []u32,
    tiles: [*]GroupedTile,
    slots: [*]u32,
    bm: u32,
) u32 {
    @memset(counts, 0);
    for (ids) |eid| {
        if (eid < counts.len) counts[eid] += 1;
    }
    return buildGroupedTilesFromCounts(ids, counts, offsets, cursor, tiles, slots, bm);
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

    // Qwen4-35B-A3B fp8b128 & bf16 fused + ptrs_dec recipes validate cleanly
    const fp8_ok: RecipeLayout = .{
        .codec = .fp8b128,
        .variant = .fused,
        .op = .gate_up_glu,
        .act_mode = .swiglu,
        .hidden = 2048,
        .inter = 512,
        .topk = 8,
        .sg_per_tg = 4,
        .rps = 2,
    };
    try fp8_ok.validate();
    try std.testing.expectEqual(ScaleAddressing.block2d, traitsFor(.fp8b128).scale_addressing);
    try std.testing.expectEqual(ScaleDtype.f32_block, traitsFor(.fp8b128).scale_dtype);

    const bf16_ok: RecipeLayout = .{
        .codec = .bf16,
        .variant = .fused,
        .op = .down_combine,
        .act_mode = .swiglu,
        .hidden = 2048,
        .inter = 512,
        .topk = 8,
        .sg_per_tg = 4,
        .rps = 4,
    };
    try bf16_ok.validate();
    try std.testing.expectEqual(ScaleDtype.none, traitsFor(.bf16).scale_dtype);
    try std.testing.expectEqual(@as(u32, 256), traitsFor(.bf16).k_step);

    const mxfp8_ok: RecipeLayout = .{
        .codec = .mxfp8,
        .variant = .ptrs_dec,
        .op = .gate_up_glu,
        .act_mode = .softcapped_swiglu,
        .hidden = 4608,
        .inter = 2304,
        .topk = 8,
        .sg_per_tg = 4,
        .rps = 2,
    };
    try mxfp8_ok.validate();
    try std.testing.expectEqual(ScaleAddressing.row_group, traitsFor(.mxfp8).scale_addressing);
    try std.testing.expectEqual(ScaleDtype.ue8m0, traitsFor(.mxfp8).scale_dtype);
    try std.testing.expectEqual(@as(u32, 512), traitsFor(.mxfp8).k_step);
    try std.testing.expect(checkExpertPtrAlignment(.mxfp8, 8, 1));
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

test "MoE dispatch launch geometry, pointer alignment, and grouped tile builder" {
    const gu = gateUpDecodeLaunch(.nvfp4, 4, 2, 1, 2688, 22);
    try std.testing.expectEqual(@as(u32, 336), gu.grid_x);
    try std.testing.expectEqual(@as(u32, 22), gu.grid_y);
    try std.testing.expectEqual(@as(u32, 128), gu.tg_threads);
    try std.testing.expectEqual(@as(usize, 2048), gu.tg_mem_bytes);

    const dc = downCombineDecodeLaunch(4, 4, 1024, 22, 3);
    try std.testing.expectEqual(@as(u32, 256), dc.grid_x);
    try std.testing.expectEqual(@as(u32, 3), dc.grid_y);
    try std.testing.expectEqual(@as(u32, 128), dc.tg_threads);
    // 22 * (4 + 1) * 4 = 440 -> aligned up to 16 B = 448
    try std.testing.expectEqual(@as(usize, 448), dc.tg_mem_bytes);

    const dc_single = downCombineDecodeLaunch(1, 4, 1024, 22, 1);
    try std.testing.expectEqual(@as(usize, 0), dc_single.tg_mem_bytes);

    const comb = weightedCombineLaunch(1024, 4);
    try std.testing.expectEqual(@as(u32, 4), comb.grid_x);
    try std.testing.expectEqual(@as(u32, 4), comb.grid_y);
    try std.testing.expectEqual(@as(u32, 256), comb.tg_threads);

    try std.testing.expect(checkExpertPtrAlignment(.nvfp4, 16, 2));
    try std.testing.expect(!checkExpertPtrAlignment(.nvfp4, 4, 2));
    try std.testing.expect(!checkExpertPtrAlignment(.nvfp4, 8, 1));
    try std.testing.expect(checkExpertPtrAlignment(.fp8b128, 8, 4));
    try std.testing.expect(!checkExpertPtrAlignment(.fp8b128, 8, 2));

    // Grouped tile builder compacts slots per expert into BM-sized chunks
    const ids = [_]u32{ 2, 0, 2, 2, 1 };
    var counts: [4]u32 = undefined;
    var offsets: [4]u32 = undefined;
    var cursor: [4]u32 = undefined;
    var tiles: [8]GroupedTile = undefined;
    var slots: [5]u32 = undefined;
    const nt = buildGroupedTiles(&ids, &counts, &offsets, &cursor, &tiles, &slots, 2);
    try std.testing.expectEqual(@as(u32, 4), nt);
    try std.testing.expectEqual(@as(u32, 0), tiles[0].expert);
    try std.testing.expectEqual(@as(u32, 1), tiles[0].count);
    try std.testing.expectEqual(@as(u32, 1), tiles[1].expert);
    try std.testing.expectEqual(@as(u32, 1), tiles[1].count);
    try std.testing.expectEqual(@as(u32, 2), tiles[2].expert);
    try std.testing.expectEqual(@as(u32, 2), tiles[2].count);
    try std.testing.expectEqual(@as(u32, 2), tiles[3].expert);
    try std.testing.expectEqual(@as(u32, 1), tiles[3].count);
    try std.testing.expectEqualSlices(u32, &.{ 1, 4, 0, 2, 3 }, &slots);
}

test "FP8-B128 clamped SwiGLU (Hy4-flash & GLM-5.3-Flash) validates on ptrs_dec and rejects fused" {
    const EmptyTuning = struct {
        const Bkt = struct {
            sg_per_tg: u32 = 4,
            rps: u32 = 2,
            k_unroll: u32 = 1,
            stage_x: u32 = 0,
        };
        gu_len: usize = 0,
        dc_len: usize = 0,
        gu_buckets: [1]Bkt = .{.{}},
        dc_buckets: [1]Bkt = .{.{}},
        pub fn bucketForOrDefault(_: @This(), _: bool, _: u32) Bkt {
            return .{};
        }
    };
    const empty_tuning: EmptyTuning = .{};
    // Hy4-flash-FP8: LatentMoE H_lat=1536, I=1536, topk=16, clamped SwiGLU
    try validateTuningBuckets(.fp8b128, .ptrs_dec, .ptrs_dec, .clamped_swiglu, true, 1536, 1536, 16, empty_tuning);
    try std.testing.expectError(
        error.UnsupportedCombination,
        validateTuningBuckets(.fp8b128, .fused, .fused, .clamped_swiglu, true, 1536, 1536, 16, empty_tuning),
    );
    // GLM-5.3-Flash: H=4096, I=2048, topk=8, clamped SwiGLU
    try validateTuningBuckets(.fp8b128, .ptrs_dec, .ptrs_dec, .clamped_swiglu, true, 4096, 2048, 8, empty_tuning);
    try std.testing.expectError(
        error.UnsupportedCombination,
        validateTuningBuckets(.fp8b128, .fused, .fused, .clamped_swiglu, true, 4096, 2048, 8, empty_tuning),
    );
}
