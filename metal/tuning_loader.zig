// SPDX-License-Identifier: Apache-2.0
//! Shared zero-dependency Autotuning table loader (`hybridafd.tuning.v1`) and
//! `MTLFunctionConstantValues` pipeline specialization helper for all HybridAFD
//! Apple Silicon Metal 4 serving workers (`mxfp4`, `nvfp4`, `affine4`, `affine8`).
//!
//! Pure std-only schema validation & exact-then-nearest single-shape JSON loading
//! live in `metal/common/tuning.zig` (unit-tested on Linux & macOS CI).
const std = @import("std");
const builtin = @import("builtin");
const mtl = if (builtin.is_test) struct {
    pub const Device = struct { id: usize = 0 };
    pub const Library = struct { id: usize = 0 };
    pub const Pipeline = struct {
        id: usize = 0,
        pub fn deinit(_: Pipeline) void {}
    };
    pub const objc = struct {
        pub const Id = usize;
        pub fn class(_: []const u8) Id {
            return 0;
        }
        pub fn string(_: []const u8) Id {
            return 0;
        }
        pub fn release(_: Id) void {}
        pub fn errorText(_: ?Id) []const u8 {
            return "";
        }
        pub fn msg(comptime Ret: type, _: anytype, _: []const u8, _: anytype) Ret {
            if (Ret == void) return;
            return @as(Ret, undefined);
        }
    };
} else @import("metal");
const tuning_mod = @import("common/tuning.zig");

const Allocator = std.mem.Allocator;
const objc = mtl.objc;

pub const SCHEMA_VERSION = tuning_mod.SCHEMA_VERSION;
pub const MAX_BUCKETS = tuning_mod.MAX_BUCKETS;
pub const ShapeQuery = tuning_mod.ShapeQuery;
pub const TuningBucket = tuning_mod.TuningBucket;
pub const defaultBucket = tuning_mod.defaultBucket;
pub const TuningConfig = tuning_mod.TuningConfig;

/// Metal SDK `MTLDataType` enum constants (`Float == 3`, `UInt == 33`).
const MTL_DATA_TYPE_FLOAT: usize = 3;
const MTL_DATA_TYPE_UINT: usize = 33;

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
        if (src_buckets.len > MAX_BUCKETS) return error.PipelineBuild;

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

/// Declarative per-architecture expert defaults (non-`config.json` metadata).
pub const ExpertArchRule = struct {
    match_exact: ?[]const u8 = null,
    match_substr: ?[]const u8 = null,
    match_mlp_act: ?[]const u8 = null,
    match_softcap_present: bool = false,
    require_swiglu_limit: bool = false,
    require_engram_or_v4: bool = false,
    act_mode: u32 = 0,
    use_swiglu_limit: bool = false,
    default_act_limit: f32 = 0.0,
    no_gate: bool = false,
    expert_output_rms_norm: bool = false,
    is_inkling2: bool = false,
    default_gate_softcap: f32 = 0.0,
    default_up_softcap: f32 = 0.0,
    dense_blocks_key: ?[]const u8 = null,
    dense_blocks_default: u32 = 0,
};

pub const EXPERT_ARCH_RULES = [_]ExpertArchRule{
    .{
        .match_exact = "ergo",
        .act_mode = 3,
        .no_gate = true,
        .expert_output_rms_norm = true,
        .dense_blocks_key = "num_dense_blocks",
        .dense_blocks_default = 1,
    },
    .{
        .match_mlp_act = "relu2",
        .act_mode = 3,
        .no_gate = true,
    },
    .{
        .match_substr = "inkling2",
        .match_softcap_present = true,
        .act_mode = 4,
        .is_inkling2 = true,
        .default_gate_softcap = 4.0,
        .default_up_softcap = 25.0,
    },
    .{
        .match_substr = "minimax",
        .act_mode = 2,
        .use_swiglu_limit = true,
    },
    .{
        .match_substr = "deepseek",
        .require_engram_or_v4 = true,
        .act_mode = 1,
        .use_swiglu_limit = true,
        .default_act_limit = 10.0,
    },
    .{
        .match_substr = "hy_v4",
        .require_swiglu_limit = true,
        .act_mode = 1,
        .use_swiglu_limit = true,
        .default_act_limit = 10.0,
    },
    .{
        .match_substr = "glm5_next",
        .require_swiglu_limit = true,
        .act_mode = 1,
        .use_swiglu_limit = true,
        .default_act_limit = 10.0,
    },
    .{
        .match_substr = "glm_moe_dsa",
        .require_swiglu_limit = true,
        .act_mode = 1,
        .use_swiglu_limit = true,
        .default_act_limit = 10.0,
    },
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
    act_mode: u32 = 0, // 0=SwiGLU, 1=ClampedSwiGLU, 2=SwiGLUOai, 3=ReLU2 (no gate_proj), 4=SoftcappedSwiGLU (Inkling-2)
    act_limit: f32 = 0.0,
    swiglu_alpha: f32 = 1.702,
    swiglu_limit: f32 = 7.0,
    mlp_gate_softcap: f32 = 0.0,
    mlp_up_softcap: f32 = 0.0,
    routed_scale: f32 = 1.0,
    rms_eps: f32 = 1e-6,
    is_nvfp4: bool = false,
    is_inkling2: bool = false,
    no_gate: bool = false,
    expert_output_rms_norm: bool = false,
    has_layer_pattern: bool = false,
    moe_layer_mask: u128 = 0,

    pub fn isMoeLayer(self: RuntimeModelDims, li: usize) bool {
        if (!self.has_layer_pattern) return true;
        if (li >= 128) return false;
        return ((self.moe_layer_mask >> @intCast(li)) & 1) != 0;
    }

    fn parseTopLevelF32(obj: []const u8, key: []const u8) ?f32 {
        const v = TuningConfig.parseTopLevelJsonFloat(obj, key) orelse return null;
        return @floatCast(v);
    }

    pub fn parseFromJson(text: []const u8) RuntimeModelDims {
        const sub = TuningConfig.extractTopLevelObject(text, "text_config") orelse text;
        var d: RuntimeModelDims = .{};
        d.num_layers = TuningConfig.parseTopLevelJsonUint(sub, "num_hidden_layers") orelse
            TuningConfig.parseTopLevelJsonUint(text, "num_hidden_layers") orelse 0;
        const latent_sz = TuningConfig.parseTopLevelJsonUint(sub, "moe_latent_size") orelse
            TuningConfig.parseTopLevelJsonUint(text, "moe_latent_size") orelse 0;
        const routed_hid_sz = TuningConfig.parseTopLevelJsonUint(sub, "routed_expert_hidden_size") orelse
            TuningConfig.parseTopLevelJsonUint(text, "routed_expert_hidden_size") orelse 0;
        d.hidden = if (latent_sz > 0)
            latent_sz
        else if (routed_hid_sz > 0)
            routed_hid_sz
        else
            (TuningConfig.parseTopLevelJsonUint(sub, "hidden_size") orelse
                TuningConfig.parseTopLevelJsonUint(text, "hidden_size") orelse 0);
        d.inter = TuningConfig.parseTopLevelJsonUint(sub, "moe_intermediate_size") orelse
            TuningConfig.parseTopLevelJsonUint(text, "moe_intermediate_size") orelse
            TuningConfig.parseTopLevelJsonUint(sub, "intermediate_size") orelse
            TuningConfig.parseTopLevelJsonUint(text, "intermediate_size") orelse 0;
        d.experts = TuningConfig.parseTopLevelJsonUint(sub, "n_routed_experts") orelse
            TuningConfig.parseTopLevelJsonUint(sub, "num_local_experts") orelse
            TuningConfig.parseTopLevelJsonUint(sub, "num_experts") orelse
            TuningConfig.parseTopLevelJsonUint(text, "n_routed_experts") orelse
            TuningConfig.parseTopLevelJsonUint(text, "num_local_experts") orelse
            TuningConfig.parseTopLevelJsonUint(text, "num_experts") orelse 0;
        d.topk = TuningConfig.parseTopLevelJsonUint(sub, "num_experts_per_tok") orelse
            TuningConfig.parseTopLevelJsonUint(text, "num_experts_per_tok") orelse 0;
        d.vocab_size = TuningConfig.parseTopLevelJsonUint(sub, "vocab_size") orelse
            TuningConfig.parseTopLevelJsonUint(text, "vocab_size") orelse 0;
        if (parseTopLevelF32(sub, "moe_routed_scaling_factor") orelse
            parseTopLevelF32(text, "moe_routed_scaling_factor") orelse
            parseTopLevelF32(sub, "routed_scaling_factor") orelse
            parseTopLevelF32(text, "routed_scaling_factor") orelse
            parseTopLevelF32(sub, "route_scale") orelse
            parseTopLevelF32(text, "route_scale")) |rs|
        {
            d.routed_scale = rs;
        }
        if (parseTopLevelF32(sub, "rms_norm_eps") orelse parseTopLevelF32(text, "rms_norm_eps")) |eps| {
            d.rms_eps = eps;
        }
        if (TuningConfig.parseTopLevelJsonBool(sub, "moe_expert_output_rms_norm") orelse
            TuningConfig.parseTopLevelJsonBool(text, "moe_expert_output_rms_norm")) |enorm|
        {
            d.expert_output_rms_norm = enorm;
        }
        if (parseTopLevelF32(sub, "swiglu_alpha") orelse parseTopLevelF32(text, "swiglu_alpha")) |sa| {
            d.swiglu_alpha = sa;
        }
        var has_swiglu_limit = false;
        if (parseTopLevelF32(sub, "swiglu_limit") orelse parseTopLevelF32(text, "swiglu_limit")) |sl| {
            d.swiglu_limit = sl;
            has_swiglu_limit = sl > 0.0;
        }
        if (parseTopLevelF32(sub, "mlp_gate_softcap") orelse parseTopLevelF32(text, "mlp_gate_softcap")) |gc| {
            d.mlp_gate_softcap = gc;
        }
        if (parseTopLevelF32(sub, "mlp_up_softcap") orelse parseTopLevelF32(text, "mlp_up_softcap")) |uc| {
            d.mlp_up_softcap = uc;
        }
        if (std.mem.indexOf(u8, text, "NVFP4") != null or std.mem.indexOf(u8, text, "nvfp4") != null) {
            d.is_nvfp4 = true;
        }
        if (TuningConfig.parseTopLevelJsonStr(sub, "hybrid_override_pattern") orelse
            TuningConfig.parseTopLevelJsonStr(text, "hybrid_override_pattern")) |pat|
        {
            if (pat.len > 0) {
                d.has_layer_pattern = true;
                var mask: u128 = 0;
                for (pat, 0..) |ch, idx| {
                    if (idx < 128 and ch == 'E') mask |= (@as(u128, 1) << @intCast(idx));
                }
                d.moe_layer_mask = mask;
            }
        } else if (TuningConfig.parseTopLevelJsonUint(sub, "first_k_dense_replace") orelse
            TuningConfig.parseTopLevelJsonUint(text, "first_k_dense_replace")) |dense_k|
        {
            if (dense_k > 0 and d.num_layers > dense_k and d.num_layers <= 128) {
                d.has_layer_pattern = true;
                var mask: u128 = 0;
                var li: u32 = dense_k;
                while (li < d.num_layers) : (li += 1) {
                    mask |= (@as(u128, 1) << @intCast(li));
                }
                d.moe_layer_mask = mask;
            }
        }
        const mlp_act = TuningConfig.parseTopLevelJsonStr(sub, "mlp_hidden_act") orelse
            TuningConfig.parseTopLevelJsonStr(text, "mlp_hidden_act") orelse "";
        const mtype = TuningConfig.parseTopLevelJsonStr(sub, "model_type") orelse
            TuningConfig.parseTopLevelJsonStr(text, "model_type") orelse "";
        for (EXPERT_ARCH_RULES) |rule| {
            const matched = blk: {
                if (rule.match_exact) |ex| {
                    if (!std.mem.eql(u8, mtype, ex)) break :blk false;
                }
                if (rule.match_mlp_act) |ma| {
                    if (!std.mem.eql(u8, mlp_act, ma)) break :blk false;
                }
                if (rule.match_substr) |sub_pat| {
                    const hit_sub = std.mem.indexOf(u8, mtype, sub_pat) != null;
                    const hit_cap = rule.match_softcap_present and (d.mlp_gate_softcap > 0.0 or d.mlp_up_softcap > 0.0);
                    if (!hit_sub and !hit_cap) break :blk false;
                }
                if (rule.require_swiglu_limit and !has_swiglu_limit) break :blk false;
                if (rule.require_engram_or_v4 and
                    std.mem.indexOf(u8, text, "engram") == null and
                    std.mem.indexOf(u8, mtype, "v4") == null)
                {
                    break :blk false;
                }
                break :blk true;
            };
            if (!matched) continue;
            d.act_mode = rule.act_mode;
            if (rule.no_gate) d.no_gate = true;
            if (rule.expert_output_rms_norm) d.expert_output_rms_norm = true;
            if (rule.is_inkling2) {
                d.is_inkling2 = true;
                if (d.mlp_gate_softcap <= 0.0) d.mlp_gate_softcap = rule.default_gate_softcap;
                if (d.mlp_up_softcap <= 0.0) d.mlp_up_softcap = rule.default_up_softcap;
            }
            if (rule.use_swiglu_limit) {
                d.act_limit = if (rule.default_act_limit > 0.0)
                    (if (d.swiglu_limit > 0.0) d.swiglu_limit else rule.default_act_limit)
                else
                    d.swiglu_limit;
            }
            if (rule.dense_blocks_key) |dk| {
                const n_dense = TuningConfig.parseTopLevelJsonUint(sub, dk) orelse
                    TuningConfig.parseTopLevelJsonUint(text, dk) orelse rule.dense_blocks_default;
                if (!d.has_layer_pattern and d.num_layers > n_dense and d.num_layers <= 128) {
                    d.has_layer_pattern = true;
                    var mask: u128 = 0;
                    var li: u32 = n_dense;
                    while (li < d.num_layers) : (li += 1) {
                        mask |= (@as(u128, 1) << @intCast(li));
                    }
                    d.moe_layer_mask = mask;
                }
            }
            break;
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

// ============================================================================
// Standalone CPU-Only Contract Tests (`zig test -lc metal/tuning_loader.zig`)
// ============================================================================

test "tuning_loader: nested batch, candidates parity_ok=false, and nested nax_min_rows/xmma_decode scoping" {
    const doc =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m5_ultra",
        \\  "gpu_cores": 80,
        \\  "quant": "nvfp4_g16",
        \\  "provenance": {
        \\    "nax_min_rows": 9999,
        \\    "xmma_decode": true
        \\  },
        \\  "entries": [
        \\    {
        \\      "shape": "minimax_m3",
        \\      "op": "gate_up_glu",
        \\      "stats": {"batch": 999},
        \\      "candidates": [
        \\        {"batch": 999, "parity_ok": false, "sg_per_tg": 8, "rps": 8, "k_unroll": 2, "stage_x": 0}
        \\      ],
        \\      "batch": 8,
        \\      "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0},
        \\      "parity_ok": true
        \\    }
        \\  ]
        \\}
    ;
    const cfg = TuningConfig.parseFromJsonEx(doc, "loader_scoped.json", "nvfp4", "minimax_m3", .{ .expected_gpu_cores = 80 });
    try std.testing.expect(cfg.loaded);
    try std.testing.expectEqual(@as(usize, 1), cfg.gu_len);
    try std.testing.expectEqual(@as(u32, 8), cfg.gu_buckets[0].batch);
    try std.testing.expectEqual(@as(u32, 2), cfg.gu_buckets[0].sg_per_tg);
    try std.testing.expectEqual(@as(?u32, null), cfg.nax_min_rows);
    try std.testing.expectEqual(@as(?bool, null), cfg.xmma_decode);
}

test "tuning_loader: unknown/v2 schema and gpu_cores mismatch fail closed" {
    const v2_doc =
        "{\"schema\": \"hybridafd.tuning." ++ "v2\", \"chip_slug\": \"apple_m5_ultra\", \"gpu_cores\": 80, \"quant\": \"mxfp4_g32\", \"entries\": [" ++
        "{\"shape\": \"dsv41\", \"op\": \"gate_up_glu\", \"batch\": 1, \"cfg\": {\"sg_per_tg\": 2, \"rps\": 2, \"k_unroll\": 1, \"stage_x\": 0}, \"parity_ok\": true}" ++
        "]}";
    try std.testing.expect(!TuningConfig.parseFromJson(v2_doc, "v2.json", "mxfp4", "dsv41").loaded);

    const cores_doc =
        \\{
        \\  "schema": "hybridafd.tuning.v1",
        \\  "chip_slug": "apple_m5_max",
        \\  "gpu_cores": 40,
        \\  "quant": "mxfp4_g32",
        \\  "entries": [
        \\    {"shape": "dsv41", "op": "gate_up_glu", "batch": 1, "cfg": {"sg_per_tg": 2, "rps": 2, "k_unroll": 1, "stage_x": 0}, "parity_ok": true}
        \\  ]
        \\}
    ;
    try std.testing.expect(!TuningConfig.parseFromJsonEx(cores_doc, "40c.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 32 }).loaded);
    try std.testing.expect(TuningConfig.parseFromJsonEx(cores_doc, "40c.json", "mxfp4", "dsv41", .{ .expected_gpu_cores = 40 }).loaded);
}

test "tuning_loader: RuntimeModelDims depth-scoping ignores nested vision_config decoys" {
    const cfg_json =
        \\{
        \\  "vision_config": {
        \\    "num_hidden_layers": 27,
        \\    "hidden_size": 1152,
        \\    "intermediate_size": 4304,
        \\    "num_experts": 999,
        \\    "model_type": "vision_decoy",
        \\    "mlp_hidden_act": "relu2",
        \\    "text_config": {"hidden_size": 111}
        \\  },
        \\  "text_config": {
        \\    "num_hidden_layers": 40,
        \\    "hidden_size": 2048,
        \\    "moe_intermediate_size": 512,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "vocab_size": 248320,
        \\    "model_type": "qwen3_5_moe_text",
        \\    "routed_scaling_factor": 1.0
        \\  }
        \\}
    ;
    const dims = RuntimeModelDims.parseFromJson(cfg_json);
    try std.testing.expectEqual(@as(u32, 40), dims.num_layers);
    try std.testing.expectEqual(@as(u32, 2048), dims.hidden);
    try std.testing.expectEqual(@as(u32, 512), dims.inter);
    try std.testing.expectEqual(@as(u32, 256), dims.experts);
    try std.testing.expectEqual(@as(u32, 8), dims.topk);
    try std.testing.expectEqual(@as(u32, 248320), dims.vocab_size);
    try std.testing.expect(!dims.no_gate);
    try std.testing.expectEqual(@as(u32, 0), dims.act_mode);
}

test "tuning_loader: RuntimeModelDims parses Hy4-flash-FP8 LatentMoE and GLM-5.3-Flash configs" {
    const hy4_cfg =
        \\{
        \\  "model_type": "hy_v4_flash",
        \\  "text_config": {
        \\    "model_type": "hy_v4_flash",
        \\    "num_hidden_layers": 42,
        \\    "first_k_dense_replace": 1,
        \\    "hidden_size": 3072,
        \\    "routed_expert_hidden_size": 1536,
        \\    "moe_intermediate_size": 1536,
        \\    "n_routed_experts": 512,
        \\    "num_experts_per_tok": 16,
        \\    "vocab_size": 120832,
        \\    "routed_scaling_factor": 3.998,
        \\    "swiglu_limit": 10.0
        \\  }
        \\}
    ;
    const h = RuntimeModelDims.parseFromJson(hy4_cfg);
    try std.testing.expectEqual(@as(u32, 42), h.num_layers);
    try std.testing.expectEqual(@as(u32, 1536), h.hidden);
    try std.testing.expectEqual(@as(u32, 1536), h.inter);
    try std.testing.expectEqual(@as(u32, 512), h.experts);
    try std.testing.expectEqual(@as(u32, 16), h.topk);
    try std.testing.expectEqual(@as(u32, 1), h.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), h.act_limit, 1e-6);
    try std.testing.expect(h.has_layer_pattern);
    try std.testing.expect(!h.isMoeLayer(0));
    try std.testing.expect(h.isMoeLayer(1));
    try std.testing.expect(h.isMoeLayer(41));

    const glm_cfg =
        \\{
        \\  "model_type": "glm5_next",
        \\  "text_config": {
        \\    "model_type": "glm5_next_text",
        \\    "num_hidden_layers": 45,
        \\    "first_k_dense_replace": 3,
        \\    "hidden_size": 4096,
        \\    "moe_intermediate_size": 2048,
        \\    "n_routed_experts": 288,
        \\    "num_experts_per_tok": 8,
        \\    "vocab_size": 154880,
        \\    "routed_scaling_factor": 2.5,
        \\    "swiglu_limit": 10.0
        \\  }
        \\}
    ;
    const g = RuntimeModelDims.parseFromJson(glm_cfg);
    try std.testing.expectEqual(@as(u32, 45), g.num_layers);
    try std.testing.expectEqual(@as(u32, 4096), g.hidden);
    try std.testing.expectEqual(@as(u32, 2048), g.inter);
    try std.testing.expectEqual(@as(u32, 288), g.experts);
    try std.testing.expectEqual(@as(u32, 8), g.topk);
    try std.testing.expectEqual(@as(u32, 1), g.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), g.act_limit, 1e-6);
    try std.testing.expect(g.has_layer_pattern);
    try std.testing.expect(!g.isMoeLayer(0));
    try std.testing.expect(!g.isMoeLayer(2));
    try std.testing.expect(g.isMoeLayer(3));
    try std.testing.expect(g.isMoeLayer(44));
}

test "tuning_loader: RuntimeModelDims parses Ergo RMSNorm/ReLU2 and Inkling-2 SoftcappedSwiGLU" {
    const ergo_json =
        \\{
        \\  "model_type": "ergo",
        \\  "num_hidden_layers": 64,
        \\  "num_dense_blocks": 1,
        \\  "hidden_size": 6144,
        \\  "moe_latent_size": 0,
        \\  "moe_intermediate_size": 3072,
        \\  "num_local_experts": 128,
        \\  "num_experts_per_tok": 8,
        \\  "rms_norm_eps": 1e-5,
        \\  "moe_routed_scaling_factor": 2.828427
        \\}
    ;
    const ergo = RuntimeModelDims.parseFromJson(ergo_json);
    try std.testing.expectEqual(@as(u32, 6144), ergo.hidden);
    try std.testing.expectEqual(@as(u32, 3072), ergo.inter);
    try std.testing.expectEqual(@as(u32, 3), ergo.act_mode);
    try std.testing.expect(ergo.no_gate);
    try std.testing.expect(ergo.expert_output_rms_norm);
    try std.testing.expect(!ergo.isMoeLayer(0));
    try std.testing.expect(ergo.isMoeLayer(1));
    try std.testing.expect(ergo.isMoeLayer(63));
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), ergo.rms_eps, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 2.828427), ergo.routed_scale, 1e-5);

    const ink_json =
        \\{
        \\  "model_type": "inkling2",
        \\  "num_hidden_layers": 48,
        \\  "hidden_size": 4608,
        \\  "moe_intermediate_size": 2304,
        \\  "num_experts": 384,
        \\  "num_experts_per_tok": 8,
        \\  "mlp_gate_softcap": 4.0,
        \\  "mlp_up_softcap": 25.0,
        \\  "route_scale": 8.0
        \\}
    ;
    const ink = RuntimeModelDims.parseFromJson(ink_json);
    try std.testing.expect(ink.is_inkling2);
    try std.testing.expectEqual(@as(u32, 4), ink.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), ink.mlp_gate_softcap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), ink.mlp_up_softcap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), ink.routed_scale, 1e-6);
}

test "tuning_loader: declarative EXPERT_ARCH_RULES golden parity across all catalog model families" {
    // 1. DeepSeek-V4.1 (deepseek-v41-flash / 2.9bpw)
    const dsv = RuntimeModelDims.parseFromJson(
        \\{"model_type":"deepseek_v4","num_hidden_layers":40,"hidden_size":4096,"moe_intermediate_size":2048,"n_routed_experts":256,"num_experts_per_tok":8,"vocab_size":129280,"engram_layer_ids":[2,14],"swiglu_limit":10.0}
    );
    try std.testing.expectEqual(@as(u32, 1), dsv.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), dsv.act_limit, 1e-6);
    try std.testing.expect(!dsv.no_gate);

    // 2. GLM-5.3 MXFP4 (glm_moe_dsa)
    const glm_dsa = RuntimeModelDims.parseFromJson(
        \\{"model_type":"glm_moe_dsa","num_hidden_layers":78,"first_k_dense_replace":3,"hidden_size":6144,"moe_intermediate_size":2048,"n_routed_experts":256,"num_experts_per_tok":8,"swiglu_limit":10.0}
    );
    try std.testing.expectEqual(@as(u32, 1), glm_dsa.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), glm_dsa.act_limit, 1e-6);
    try std.testing.expect(!glm_dsa.isMoeLayer(2));
    try std.testing.expect(glm_dsa.isMoeLayer(3));
    try std.testing.expect(glm_dsa.isMoeLayer(77));

    // 3. MiniMax-M3 / M2.5 (minimax_m3)
    const mm = RuntimeModelDims.parseFromJson(
        \\{"model_type":"minimax_m3","num_hidden_layers":60,"hidden_size":3072,"moe_intermediate_size":1536,"num_local_experts":256,"num_experts_per_tok":8,"swiglu_limit":7.0}
    );
    try std.testing.expectEqual(@as(u32, 2), mm.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 7.0), mm.act_limit, 1e-6);

    // 4. Nemotron-3-Super-120B (88L latent MoE, bit 87 is MoE, hidden=latent=1024, relu2 no_gate)
    const pat = "MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMME";
    const nemo = RuntimeModelDims.parseFromJson(
        "{\"model_type\":\"nemotron_h\",\"num_hidden_layers\":88,\"hidden_size\":4096,\"moe_latent_size\":1024,\"moe_intermediate_size\":2688,\"n_routed_experts\":512,\"num_experts_per_tok\":22,\"mlp_hidden_act\":\"relu2\",\"routed_scaling_factor\":5.0,\"hybrid_override_pattern\":\"" ++ pat ++ "\"}"
    );
    try std.testing.expectEqual(@as(u32, 88), nemo.num_layers);
    try std.testing.expectEqual(@as(u32, 1024), nemo.hidden);
    try std.testing.expectEqual(@as(u32, 2688), nemo.inter);
    try std.testing.expectEqual(@as(u32, 3), nemo.act_mode);
    try std.testing.expect(nemo.no_gate);
    try std.testing.expect(!nemo.isMoeLayer(0));
    try std.testing.expect(nemo.isMoeLayer(87));

    // 5. Inkling2-Mini (inkling2_loop) + Qwen3.5/Qwen3-MoE/Qwen4 (SwiGLU default)
    const ink_m = RuntimeModelDims.parseFromJson(
        \\{"model_type":"inkling2_loop","num_hidden_layers":24,"hidden_size":2304,"moe_intermediate_size":1152,"num_experts":256,"num_experts_per_tok":8}
    );
    try std.testing.expect(ink_m.is_inkling2);
    try std.testing.expectEqual(@as(u32, 4), ink_m.act_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), ink_m.mlp_gate_softcap, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), ink_m.mlp_up_softcap, 1e-6);

    const qwen = RuntimeModelDims.parseFromJson(
        \\{"model_type":"qwen3_moe","num_hidden_layers":62,"hidden_size":6144,"moe_intermediate_size":2560,"num_experts":160,"num_experts_per_tok":8}
    );
    try std.testing.expectEqual(@as(u32, 0), qwen.act_mode);
    try std.testing.expect(!qwen.no_gate);
    try std.testing.expect(!qwen.is_inkling2);
}
