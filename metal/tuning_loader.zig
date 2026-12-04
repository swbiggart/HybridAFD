// SPDX-License-Identifier: Apache-2.0
//! Shared zero-dependency Autotuning table loader (`hybridafd.tuning.v1`) and
//! `MTLFunctionConstantValues` pipeline specialization helper for all HybridAFD
//! Apple Silicon Metal 4 serving workers (`mxfp4`, `nvfp4`, `affine4`, `affine8`).
//!
//! Pure std-only schema validation & exact-then-nearest single-shape JSON loading
//! live in `metal/common/tuning.zig` (unit-tested on Linux & macOS CI).
const std = @import("std");
const mtl = @import("metal");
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
