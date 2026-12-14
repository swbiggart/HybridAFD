// SPDX-License-Identifier: Apache-2.0
//! Generic authenticated v1 startup evidence for mixed-precision expert splits.
//!
//! Both peers validate their own local checkpoint format against their declared
//! quant ID, hash quant-invariant routing/geometry metadata plus every MoE
//! layer's physical router weight (and optional correction bias) in ascending
//! layer order using exact safetensors header shapes, and verify full u128
//! layer masks + caller-supplied supportedPair predicates.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Json = std.json.Value;

pub const mxfp4: u32 = 0;
pub const nvfp4: u32 = 1;
pub const fp8_b128: u32 = 2;
pub const bf16: u32 = 3;
pub const fp8_pt: u32 = 4;

pub const arch_standard_moe: u32 = 1;
pub const arch_bias_moe: u32 = 2;
pub const arch_latent_moe: u32 = 3;

pub const wts_prescaled: u32 = 0x10;

pub const SupportedPairFn = *const fn (local: u32, peer: u32) bool;

pub const ContractSpec = struct {
    architecture: u32,
    routing_revision: u32,
    vocabulary: u32,
    routed_scale_bits: u32,
    allowed_layers: u128,
    num_experts: usize,
    router_prefix_fmt: []const u8,
    has_bias: bool,
    required_flags: u32 = wts_prescaled,
};

pub const Evidence = extern struct {
    version: u32 align(1) = 1,
    architecture: u32 align(1) = arch_standard_moe,
    quant: u32 align(1),
    format_revision: u32 align(1) = 1,
    vocabulary: u32 align(1) = 0,
    required_flags: u32 align(1) = wts_prescaled,
    routed_scale_bits: u32 align(1) = 0x3f800000,
    routing_revision: u32 align(1) = 1,
    mask_lo: u64 align(1),
    mask_hi: u64 align(1) = 0,
    tokenizer_sha256: [32]u8,
    routers_sha256: [32]u8,
};

comptime {
    if (@sizeOf(Evidence) != 112) @compileError("AfdExpertContractResp ABI changed");
}

pub fn evidenceMask(ev: Evidence) u128 {
    return (@as(u128, ev.mask_hi) << 64) | @as(u128, ev.mask_lo);
}

pub fn maskLo(mask: u128) u64 {
    return @truncate(mask);
}

pub fn maskHi(mask: u128) u64 {
    return @truncate(mask >> 64);
}

const ROUTER_PREFIX_FMTS = [_][]const u8{
    "model.language_model.layers.{d}.mlp.gate.",
    "language_model.model.layers.{d}.mlp.gate.",
    "model.layers.{d}.mlp.gate.",
    "backbone.layers.{d}.mixer.gate.",
    "layers.{d}.ffn.gate.",
    "model.layers.{d}.ffn.gate.",
    "model.layers.{d}.block_sparse_moe.gate.",
    "model.layers.{d}.moe.gate.",
    "model.layers.{d}.feed_forward.gate.",
};

const REMAP_KEYS = [_][]const u8{
    "expert_map",
    "expert_order",
    "expert_permutation",
    "layer_map",
    "layer_order",
    "moe_router_topk_limited_devices",
    "moe_routed_scaling_factor",
};

fn expectString(v: ?Json, expected: []const u8) !void {
    const x = v orelse return error.MissingExpertMetadata;
    if (x != .string or !std.mem.eql(u8, expected, x.string)) return error.IncompatibleExpertMetadata;
}

fn expectInt(v: ?Json, expected: u32) !void {
    const x = v orelse return error.MissingExpertMetadata;
    if (x != .integer or x.integer != expected) return error.IncompatibleExpertMetadata;
}

fn getUint(v: ?Json) ?u32 {
    const x = v orelse return null;
    if (x != .integer or x.integer < 0 or x.integer > std.math.maxInt(u32)) return null;
    return @intCast(x.integer);
}

fn getF64(v: ?Json) ?f64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => @floatFromInt(x.integer),
        .float => x.float,
        else => null,
    };
}

fn rejectRemapping(v: Json) !void {
    if (v != .object) return;
    for (REMAP_KEYS) |name| {
        if (v.object.contains(name)) return error.UnsupportedRoutingConvention;
    }
}

fn hasNvfp4InMixed(qc: std.json.ObjectMap) bool {
    if (qc.get("quantized_layers")) |ql| {
        if (ql == .object) {
            var it = ql.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* == .object) {
                    if (entry.value_ptr.object.get("quant_algo")) |qa| {
                        if (qa == .string and std.mem.eql(u8, qa.string, "NVFP4")) return true;
                    }
                }
            }
        }
    }
    if (qc.get("config_groups")) |cg| {
        if (cg == .object) {
            var it = cg.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* == .object) {
                    if (entry.value_ptr.object.get("weights")) |w| {
                        if (w == .object) {
                            if (w.object.get("num_bits")) |nb| {
                                if (nb == .integer and nb.integer == 4) return true;
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}

/// Per-side local checkpoint format validation against declared quant ID.
/// Never folded into `routers_sha256` so heterogeneous peers match cleanly.
pub fn validateLocalFormat(root: Json, text_opt: ?Json, quant: u32) !void {
    if (root != .object) return error.InvalidExpertMetadata;
    if (text_opt) |t| {
        if (t != .object or t.object.contains("quantization_config")) return error.InvalidExpertMetadata;
    }
    const qc_opt = root.object.get("quantization_config");
    if (quant == bf16) {
        if (qc_opt != null and qc_opt.? != .null) return error.InvalidExpertFormat;
        return;
    }
    const qc = qc_opt orelse return error.InvalidExpertFormat;
    if (qc != .object) return error.InvalidExpertFormat;
    const fmt = qc.object;
    if (fmt.contains("format_revision") or fmt.contains("version") or fmt.contains("revision"))
        return error.InvalidExpertFormat;
    switch (quant) {
        fp8_b128 => {
            expectString(fmt.get("quant_method"), "fp8") catch return error.InvalidExpertFormat;
            expectString(fmt.get("activation_scheme"), "dynamic") catch return error.InvalidExpertFormat;
            if (fmt.get("fmt")) |f| expectString(f, "e4m3") catch return error.InvalidExpertFormat;
            const block = fmt.get("weight_block_size") orelse return error.InvalidExpertFormat;
            if (block != .array or block.array.items.len != 2) return error.InvalidExpertFormat;
            for (block.array.items) |n| expectInt(n, 128) catch return error.InvalidExpertFormat;
            for ([_][]const u8{ "weight_per_tensor", "act_per_tensor" }) |key| {
                if (fmt.get(key)) |per_tensor| {
                    if (per_tensor != .bool or per_tensor.bool) return error.InvalidExpertFormat;
                }
            }
        },
        fp8_pt => {
            expectString(fmt.get("quant_method"), "modelopt") catch return error.InvalidExpertFormat;
            expectString(fmt.get("quant_algo"), "FP8") catch return error.InvalidExpertFormat;
        },
        nvfp4 => {
            expectString(fmt.get("quant_method"), "modelopt") catch return error.InvalidExpertFormat;
            const algo = fmt.get("quant_algo") orelse return error.InvalidExpertFormat;
            if (algo != .string) return error.InvalidExpertFormat;
            if (std.mem.eql(u8, algo.string, "NVFP4")) return;
            if (std.mem.eql(u8, algo.string, "MIXED_PRECISION") and hasNvfp4InMixed(fmt)) return;
            return error.InvalidExpertFormat;
        },
        else => return error.InvalidExpertFormat,
    }
}

fn hashCanonicalValue(h: *Sha256, v: Json) !void {
    switch (v) {
        .null => h.update("null"),
        .bool => |b| h.update(if (b) "b:1" else "b:0"),
        .integer => |n| {
            const f: f64 = @floatFromInt(n);
            const norm: f64 = if (f == 0.0) 0.0 else f;
            const bits: u64 = @bitCast(norm);
            var buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &buf, bits, .little);
            h.update("n:");
            h.update(&buf);
        },
        .float => |f| {
            if (!std.math.isFinite(f)) return error.InvalidExpertMetadata;
            const norm: f64 = if (f == 0.0) 0.0 else f;
            const bits: u64 = @bitCast(norm);
            var buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &buf, bits, .little);
            h.update("n:");
            h.update(&buf);
        },
        .string => |s| {
            var len_buf: [4]u8 = undefined;
            std.mem.writeInt(u32, &len_buf, @intCast(s.len), .little);
            h.update("s:");
            h.update(&len_buf);
            h.update(":");
            h.update(s);
        },
        .array => |arr| {
            var len_buf: [4]u8 = undefined;
            std.mem.writeInt(u32, &len_buf, @intCast(arr.items.len), .little);
            h.update("a:");
            h.update(&len_buf);
            h.update("[");
            for (arr.items) |elem| {
                try hashCanonicalValue(h, elem);
                h.update(",");
            }
            h.update("]");
        },
        else => return error.InvalidExpertMetadata,
    }
}

fn getTextOrRoot(text: Json, root: Json, key: []const u8) ?Json {
    if (text == .object) {
        if (text.object.get(key)) |v| {
            if (v != .null) return v;
        }
    }
    if (root == .object) {
        if (root.object.get(key)) |v| {
            if (v != .null) return v;
        }
    }
    return null;
}

/// Hash ONLY quant-invariant routing & geometry keys into `h`.
/// Byte-identical across heterogeneous checkpoints (BF16 / FP8_B128 / FP8_PT / NVFP4).
pub fn hashQuantInvariantConfig(root: Json, h: *Sha256) !void {
    if (root != .object) return error.InvalidExpertMetadata;
    const text = root.object.get("text_config") orelse root;
    if (text != .object) return error.InvalidExpertMetadata;
    try rejectRemapping(root);
    try rejectRemapping(text);

    h.update("hybridafd.expert_contract.digest\n");
    const Pair = struct { key: []const u8, val: ?Json };
    const fields = [_]Pair{
        .{ .key = "architectures", .val = root.object.get("architectures") },
        .{ .key = "first_k_dense_replace", .val = getTextOrRoot(text, root, "first_k_dense_replace") },
        .{ .key = "hidden_act", .val = getTextOrRoot(text, root, "hidden_act") },
        .{ .key = "hidden_size", .val = getTextOrRoot(text, root, "hidden_size") },
        .{ .key = "hybrid_override_pattern", .val = getTextOrRoot(text, root, "hybrid_override_pattern") },
        .{ .key = "layer_types", .val = getTextOrRoot(text, root, "layer_types") },
        .{ .key = "mlp_hidden_act", .val = getTextOrRoot(text, root, "mlp_hidden_act") },
        .{ .key = "mlp_layer_types", .val = getTextOrRoot(text, root, "mlp_layer_types") },
        .{ .key = "model_type", .val = root.object.get("model_type") },
        .{ .key = "moe_intermediate_size", .val = getTextOrRoot(text, root, "moe_intermediate_size") },
        .{ .key = "moe_latent_size", .val = getTextOrRoot(text, root, "moe_latent_size") },
        .{ .key = "n_group", .val = getTextOrRoot(text, root, "n_group") },
        .{ .key = "n_routed_experts", .val = getTextOrRoot(text, root, "n_routed_experts") },
        .{ .key = "norm_topk_prob", .val = getTextOrRoot(text, root, "norm_topk_prob") },
        .{ .key = "num_experts", .val = getTextOrRoot(text, root, "num_experts") },
        .{ .key = "num_experts_per_tok", .val = getTextOrRoot(text, root, "num_experts_per_tok") },
        .{ .key = "num_hidden_layers", .val = getTextOrRoot(text, root, "num_hidden_layers") },
        .{ .key = "routed_scaling_factor", .val = getTextOrRoot(text, root, "routed_scaling_factor") },
        .{ .key = "scoring_func", .val = getTextOrRoot(text, root, "scoring_func") },
        .{ .key = "swiglu_limit", .val = getTextOrRoot(text, root, "swiglu_limit") },
        .{ .key = "text_model_type", .val = text.object.get("model_type") },
        .{ .key = "topk_group", .val = getTextOrRoot(text, root, "topk_group") },
        .{ .key = "topk_method", .val = getTextOrRoot(text, root, "topk_method") },
        .{ .key = "vocab_size", .val = getTextOrRoot(text, root, "vocab_size") },
    };
    for (fields) |f| {
        if (f.val) |val| {
            if (val == .null) continue;
            h.update(f.key);
            h.update("=");
            try hashCanonicalValue(h, val);
            h.update("\n");
        }
    }
}

/// Derive a generic ContractSpec directly from `config.json` without family-specific ladders.
pub fn deriveSpecFromConfig(root: Json, router_prefix_fmt: []const u8, has_bias: bool) !ContractSpec {
    if (root != .object) return error.InvalidExpertMetadata;
    const text = root.object.get("text_config") orelse root;
    if (text != .object) return error.InvalidExpertMetadata;

    const num_layers = getUint(getTextOrRoot(text, root, "num_hidden_layers")) orelse return error.MissingExpertMetadata;
    if (num_layers == 0 or num_layers > 128) return error.InvalidExpertMetadata;
    const vocab = getUint(getTextOrRoot(text, root, "vocab_size")) orelse return error.MissingExpertMetadata;
    if (vocab == 0) return error.InvalidExpertMetadata;
    const experts_val = getTextOrRoot(text, root, "n_routed_experts") orelse
        getTextOrRoot(text, root, "num_local_experts") orelse
        getTextOrRoot(text, root, "num_experts") orelse return error.MissingExpertMetadata;
    const experts = getUint(experts_val) orelse return error.InvalidExpertMetadata;
    if (experts == 0) return error.InvalidExpertMetadata;

    const scale_f64: f64 = if (getTextOrRoot(text, root, "routed_scaling_factor")) |sv| blk: {
        if (sv == .null) break :blk 1.0;
        const f = getF64(sv) orelse return error.InvalidExpertMetadata;
        if (!std.math.isFinite(f) or f <= 0.0 or f > @as(f64, std.math.floatMax(f32)))
            return error.InvalidExpertMetadata;
        break :blk f;
    } else 1.0;
    const scale_f32: f32 = @floatCast(scale_f64);
    if (!std.math.isFinite(scale_f32) or scale_f32 <= 0.0) return error.InvalidExpertMetadata;

    var allowed: u128 = 0;
    if (getTextOrRoot(text, root, "hybrid_override_pattern")) |pat_val| {
        if (pat_val != .string or pat_val.string.len != num_layers) return error.IncompatibleExpertMetadata;
        for (pat_val.string, 0..) |ch, idx| {
            if (ch == 'E') allowed |= (@as(u128, 1) << @intCast(idx));
        }
    } else if (getTextOrRoot(text, root, "first_k_dense_replace")) |dk_val| {
        if (dk_val == .null) {
            allowed = if (num_layers == 128) std.math.maxInt(u128) else (@as(u128, 1) << @intCast(num_layers)) - 1;
        } else {
            const dense_k = getUint(dk_val) orelse return error.InvalidExpertMetadata;
            if (dense_k >= num_layers) return error.IncompatibleExpertMetadata;
            var li: u32 = dense_k;
            while (li < num_layers) : (li += 1) {
                allowed |= (@as(u128, 1) << @intCast(li));
            }
        }
    } else {
        allowed = if (num_layers == 128) std.math.maxInt(u128) else (@as(u128, 1) << @intCast(num_layers)) - 1;
    }
    if (allowed == 0) return error.InvalidExpertMask;

    const has_latent = (getUint(getTextOrRoot(text, root, "moe_latent_size")) orelse 0) > 0;
    const arch_id: u32 = if (has_latent)
        arch_latent_moe
    else if (has_bias)
        arch_bias_moe
    else
        arch_standard_moe;

    return .{
        .architecture = arch_id,
        .routing_revision = arch_id,
        .vocabulary = vocab,
        .routed_scale_bits = @bitCast(scale_f32),
        .allowed_layers = allowed,
        .num_experts = experts,
        .router_prefix_fmt = router_prefix_fmt,
        .has_bias = has_bias,
        .required_flags = wts_prescaled,
    };
}

pub fn profile(spec: ContractSpec, quant: u32, mask: u128) !Evidence {
    if (mask == 0 or (mask & ~spec.allowed_layers) != 0) return error.InvalidExpertMask;
    return .{
        .version = 1,
        .architecture = spec.architecture,
        .quant = quant,
        .format_revision = 1,
        .vocabulary = spec.vocabulary,
        .required_flags = spec.required_flags,
        .routed_scale_bits = spec.routed_scale_bits,
        .routing_revision = spec.routing_revision,
        .mask_lo = maskLo(mask),
        .mask_hi = maskHi(mask),
        .tokenizer_sha256 = @splat(0),
        .routers_sha256 = @splat(0),
    };
}

fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
}

fn formatLayerKey(buf: []u8, prefix_fmt: []const u8, layer: usize, suffix: []const u8) ![]const u8 {
    const marker = "{d}";
    const pos = std.mem.indexOf(u8, prefix_fmt, marker) orelse return error.InvalidExpertRouter;
    return std.fmt.bufPrint(buf, "{s}{d}{s}{s}", .{
        prefix_fmt[0..pos],
        layer,
        prefix_fmt[pos + marker.len ..],
        suffix,
    });
}

fn hashRouterLayer(
    comptime mac: bool,
    a: std.mem.Allocator,
    io: std.Io,
    source: anytype,
    prefix_fmt: []const u8,
    layer: usize,
    expected_experts: usize,
    has_bias: bool,
    expected_router_hidden: *?usize,
    h: *Sha256,
) !void {
    var wkey_buf: [160]u8 = undefined;
    const wkey = try formatLayerKey(&wkey_buf, prefix_fmt, layer, "weight");

    var li_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &li_le, @intCast(layer), .little);
    h.update(&li_le);

    if (mac) {
        const gate = source.get(wkey) orelse return error.MissingExpertRouter;
        if (gate.rank != 2 or gate.shape[0] != expected_experts or gate.shape[1] == 0)
            return error.InvalidExpertRouter;
        const dtype_id: u8 = switch (gate.dtype) {
            .bf16 => 1,
            .f32 => 2,
            else => return error.InvalidExpertRouter,
        };
        const elem_bytes: usize = if (dtype_id == 1) 2 else 4;
        const r_hidden: usize = @intCast(gate.shape[1]);
        if (expected_router_hidden.*) |prev| {
            if (prev != r_hidden) return error.InvalidExpertRouter;
        } else {
            expected_router_hidden.* = r_hidden;
        }
        const nbytes = expected_experts * r_hidden * elem_bytes;
        if (gate.nbytes != nbytes) return error.InvalidExpertRouter;
        var meta: [17]u8 = undefined;
        meta[0] = dtype_id;
        std.mem.writeInt(u64, meta[1..9], gate.shape[0], .little);
        std.mem.writeInt(u64, meta[9..17], gate.shape[1], .little);
        h.update(&meta);
        const buf = try a.alloc(u8, nbytes);
        defer a.free(buf);
        try source.read(io, gate, .{ .offset = 0, .len = nbytes, .stride = nbytes, .count = 1 }, buf);
        h.update(buf);
    } else {
        const gate = try source.get(wkey);
        if (gate.rank != 2 or gate.shape[0] != expected_experts or gate.shape[1] == 0)
            return error.InvalidExpertRouter;
        const dtype_id: u8 = switch (gate.dtype) {
            .bf16 => 1,
            .f32 => 2,
            else => return error.InvalidExpertRouter,
        };
        const elem_bytes: usize = if (dtype_id == 1) 2 else 4;
        const r_hidden: usize = gate.shape[1];
        if (expected_router_hidden.*) |prev| {
            if (prev != r_hidden) return error.InvalidExpertRouter;
        } else {
            expected_router_hidden.* = r_hidden;
        }
        const nbytes = expected_experts * r_hidden * elem_bytes;
        if (gate.bytes.len != nbytes) return error.InvalidExpertRouter;
        var meta: [17]u8 = undefined;
        meta[0] = dtype_id;
        std.mem.writeInt(u64, meta[1..9], gate.shape[0], .little);
        std.mem.writeInt(u64, meta[9..17], gate.shape[1], .little);
        h.update(&meta);
        h.update(gate.bytes);
    }

    if (!has_bias) {
        h.update(&[_]u8{0});
        return;
    }

    var bkey_buf: [160]u8 = undefined;
    const bkey = try formatLayerKey(&bkey_buf, prefix_fmt, layer, "e_score_correction_bias");
    if (mac) {
        const bias = source.get(bkey) orelse return error.MissingExpertRouter;
        if (bias.rank != 1 or bias.shape[0] != expected_experts) return error.InvalidExpertRouter;
        const dtype_id: u8 = switch (bias.dtype) {
            .bf16 => 1,
            .f32 => 2,
            else => return error.InvalidExpertRouter,
        };
        const elem_bytes: usize = if (dtype_id == 1) 2 else 4;
        const nbytes = expected_experts * elem_bytes;
        if (bias.nbytes != nbytes) return error.InvalidExpertRouter;
        var meta: [10]u8 = undefined;
        meta[0] = 1;
        meta[1] = dtype_id;
        std.mem.writeInt(u64, meta[2..10], bias.shape[0], .little);
        h.update(&meta);
        const buf = try a.alloc(u8, nbytes);
        defer a.free(buf);
        try source.read(io, bias, .{ .offset = 0, .len = nbytes, .stride = nbytes, .count = 1 }, buf);
        h.update(buf);
    } else {
        const bias = try source.get(bkey);
        if (bias.rank != 1 or bias.shape[0] != expected_experts) return error.InvalidExpertRouter;
        const dtype_id: u8 = switch (bias.dtype) {
            .bf16 => 1,
            .f32 => 2,
            else => return error.InvalidExpertRouter,
        };
        const elem_bytes: usize = if (dtype_id == 1) 2 else 4;
        const nbytes = expected_experts * elem_bytes;
        if (bias.bytes.len != nbytes) return error.InvalidExpertRouter;
        var meta: [10]u8 = undefined;
        meta[0] = 1;
        meta[1] = dtype_id;
        std.mem.writeInt(u64, meta[2..10], bias.shape[0], .little);
        h.update(&meta);
        h.update(bias.bytes);
    }
}

fn collectWithSpec(
    comptime mac: bool,
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    config_raw: []const u8,
    source: anytype,
    spec: ContractSpec,
    quant: u32,
    mask: u128,
) !Evidence {
    var result = try profile(spec, quant, mask);
    const parsed = try std.json.parseFromSlice(Json, a, config_raw, .{});
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return error.InvalidExpertMetadata;
    const text_opt = root.object.get("text_config");
    try validateLocalFormat(root, text_opt, quant);

    {
        const tok = try bytes(a, io, dir, "tokenizer.json", 64 << 20);
        defer a.free(tok);
        if (tok.len == 0) return error.MissingTokenizer;
        Sha256.hash(tok, &result.tokenizer_sha256, .{});
    }

    var digest = Sha256.init(.{});
    try hashQuantInvariantConfig(root, &digest);
    digest.update("routers\n");
    var expected_router_hidden: ?usize = null;
    for (0..128) |layer| {
        if (((spec.allowed_layers >> @intCast(layer)) & 1) == 0) continue;
        try hashRouterLayer(
            mac,
            a,
            io,
            source,
            spec.router_prefix_fmt,
            layer,
            spec.num_experts,
            spec.has_bias,
            &expected_router_hidden,
            &digest,
        );
    }
    if (expected_router_hidden == null) return error.MissingExpertRouter;
    digest.final(&result.routers_sha256);
    return result;
}

pub fn coordinatorWithSpec(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    config_raw: []const u8,
    reader: anytype,
    spec: ContractSpec,
    quant: u32,
    mask: u128,
) !Evidence {
    return collectWithSpec(false, a, io, dir, config_raw, reader, spec, quant, mask);
}

/// Auto-discover router prefix + bias presence from a Mac HF pack and config.json.
/// Expert-only slices without routers/tokenizer fail cleanly so homogeneous serving continues.
pub fn workerAuto(a: std.mem.Allocator, io: std.Io, pack: anytype, quant: u32, mask: u128) !Evidence {
    const config_raw = try bytes(a, io, pack.dir, "config.json", 16 << 20);
    defer a.free(config_raw);
    const parsed = try std.json.parseFromSlice(Json, a, config_raw, .{});
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return error.InvalidExpertMetadata;

    // Probe which router prefix exists on the first MoE layer
    const probe_spec = try deriveSpecFromConfig(root, ROUTER_PREFIX_FMTS[0], false);
    const first_moe: usize = @ctz(probe_spec.allowed_layers);
    var chosen_prefix: ?[]const u8 = null;
    var has_bias = false;
    for (ROUTER_PREFIX_FMTS) |fmt| {
        var kbuf: [160]u8 = undefined;
        const wkey = formatLayerKey(&kbuf, fmt, first_moe, "weight") catch continue;
        if (pack.get(wkey) != null) {
            chosen_prefix = fmt;
            var bbuf: [160]u8 = undefined;
            const bkey = formatLayerKey(&bbuf, fmt, first_moe, "e_score_correction_bias") catch break;
            has_bias = (pack.get(bkey) != null);
            break;
        }
    }
    const prefix = chosen_prefix orelse return error.MissingExpertRouter;
    const spec = try deriveSpecFromConfig(root, prefix, has_bias);
    return collectWithSpec(true, a, io, pack.dir, config_raw, pack, spec, quant, mask);
}

pub fn verifyWithSpec(local: Evidence, remote: Evidence, requested: u32, flags: u32, spec: ContractSpec, pair_fn: SupportedPairFn) !void {
    if (!pair_fn(local.quant, requested)) return error.UnsupportedExpertFormat;
    if (local.required_flags != flags) return error.InvalidExpertContract;
    const local_mask = evidenceMask(local);
    const remote_mask = evidenceMask(remote);
    if (local_mask == 0 or (local_mask & ~spec.allowed_layers) != 0) return error.InvalidExpertMask;
    if (remote_mask == 0 or (remote_mask & ~spec.allowed_layers) != 0) return error.InvalidExpertMask;
    if ((remote_mask & local_mask) != local_mask) return error.InvalidExpertMask;
    var expected = try profile(spec, requested, remote_mask);
    expected.tokenizer_sha256 = local.tokenizer_sha256;
    expected.routers_sha256 = local.routers_sha256;
    if (!std.mem.eql(u8, std.mem.asBytes(&expected), std.mem.asBytes(&remote))) return error.IncompatibleExpertContract;
}

/// Bind a local Evidence + ContractSpec + SupportedPairFn into an opaque verifier
/// callback compatible with `afd_client.ContractVerifier` (zero static import in afd_client).
pub const BoundVerifier = struct {
    local: Evidence,
    spec: ContractSpec,
    pair_fn: SupportedPairFn,

    pub fn verifyPeerBytes(ctx: *const anyopaque, peer_bytes: *const [112]u8, peer_quant: u32, flags: u32) anyerror!void {
        const self: *const BoundVerifier = @ptrCast(@alignCast(ctx));
        const peer = std.mem.bytesToValue(Evidence, peer_bytes);
        try verifyWithSpec(self.local, peer, peer_quant, flags, self.spec, self.pair_fn);
    }
};

// ============================================================================
// Unit & Shared Golden Vector Tests (`zig test coordinators/common/expert_contract.zig`)
// ============================================================================

// Mirrors upstream `st.Tensor` (`rank: u8`, fixed `shape: [5]usize`).
const MockTensor = struct {
    dtype: enum { bf16, f32, u8 },
    rank: u8,
    shape: [5]usize = .{ 0, 0, 0, 0, 0 },
    bytes: []const u8,
};

const MockReader = struct {
    map: *const std.StringHashMap(MockTensor),

    pub fn get(self: *const MockReader, key: []const u8) !MockTensor {
        return self.map.get(key) orelse error.MissingExpertRouter;
    }
};

// Mirrors Mac worker `Pack` (`rank: u8`, `shape: [4]u64`, `nbytes: usize`, `read`).
const MockMacEntry = struct {
    dtype: enum { bf16, f32, u8 },
    rank: u8,
    shape: [4]u64 = .{ 0, 0, 0, 0 },
    nbytes: usize,
    bytes: []const u8,
};

const MockMacPack = struct {
    map: *const std.StringHashMap(MockMacEntry),

    pub fn get(self: *const MockMacPack, key: []const u8) ?MockMacEntry {
        return self.map.get(key);
    }

    pub fn read(_: *const MockMacPack, _: std.Io, entry: MockMacEntry, _: anytype, dst: []u8) !void {
        if (dst.len != entry.bytes.len) return error.InvalidExpertRouter;
        @memcpy(dst, entry.bytes);
    }
};

fn testBf16Fp8Pair(local: u32, peer: u32) bool {
    return (local == bf16 and peer == fp8_b128) or (local == fp8_b128 and peer == bf16);
}

fn testFp8Nvfp4Pair(local: u32, peer: u32) bool {
    return local == fp8_b128 and peer == nvfp4;
}

fn testLatentPair(local: u32, peer: u32) bool {
    return (local == bf16 and peer == nvfp4) or (local == fp8_pt and peer == nvfp4);
}

test "expert contract requires physical ordering, format, scaling, vocabulary and tokenizer" {
    const spec: ContractSpec = .{
        .architecture = arch_standard_moe,
        .routing_revision = arch_standard_moe,
        .vocabulary = 1000,
        .routed_scale_bits = @bitCast(@as(f32, 1.0)),
        .allowed_layers = (@as(u128, 1) << 40) - 1,
        .num_experts = 8,
        .router_prefix_fmt = "model.language_model.layers.{d}.mlp.gate.",
        .has_bias = false,
    };
    var local = try profile(spec, bf16, 0xff00);
    local.tokenizer_sha256 = @splat(1);
    local.routers_sha256 = @splat(2);
    var peer = local;
    peer.quant = fp8_b128;
    peer.mask_lo = 0xffff;
    try verifyWithSpec(local, peer, fp8_b128, wts_prescaled, spec, testBf16Fp8Pair);
    try std.testing.expectError(error.InvalidExpertContract, verifyWithSpec(local, peer, fp8_b128, 0, spec, testBf16Fp8Pair));
    for (0..@sizeOf(Evidence)) |i| {
        var bad = peer;
        std.mem.asBytes(&bad)[i] ^= 0x80;
        if (i >= 32 and i < 37 and i != 33) continue; // valid extra loaded layers
        if (verifyWithSpec(local, bad, fp8_b128, wts_prescaled, spec, testBf16Fp8Pair)) |_| return error.ExpectedReject else |_| {}
    }
    peer.mask_lo = 0x7fff;
    try std.testing.expectError(error.InvalidExpertMask, verifyWithSpec(local, peer, fp8_b128, wts_prescaled, spec, testBf16Fp8Pair));
}

test "bias-routed mixed format requires all routed layers and the score correction convention" {
    const spec: ContractSpec = .{
        .architecture = arch_bias_moe,
        .routing_revision = arch_bias_moe,
        .vocabulary = 2000,
        .routed_scale_bits = @bitCast(@as(f32, 2.5)),
        .allowed_layers = ((@as(u128, 1) << 45) - 1) & ~@as(u128, 7),
        .num_experts = 16,
        .router_prefix_fmt = "model.language_model.layers.{d}.mlp.gate.",
        .has_bias = true,
    };
    var local = try profile(spec, fp8_b128, spec.allowed_layers);
    local.routers_sha256 = @splat(19);
    local.tokenizer_sha256 = @splat(35);
    var peer = local;
    peer.quant = nvfp4;
    try verifyWithSpec(local, peer, nvfp4, wts_prescaled, spec, testFp8Nvfp4Pair);
    peer.routed_scale_bits = 0x3f800000;
    try std.testing.expectError(error.IncompatibleExpertContract, verifyWithSpec(local, peer, nvfp4, wts_prescaled, spec, testFp8Nvfp4Pair));
    try std.testing.expectError(error.InvalidExpertMask, profile(spec, fp8_b128, spec.allowed_layers | 1));
    try std.testing.expectError(error.UnsupportedExpertFormat, verifyWithSpec(local, peer, bf16, wts_prescaled, spec, testFp8Nvfp4Pair));
}

test "88-layer latent MoE u128 mask (bit 87), quant-invariant config digest, and fp8_pt/bf16 -> nvfp4" {
    const a = std.testing.allocator;
    const pat = "MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMME"; // 88 layers, bit 87 is 'E'
    const cfg_bf16 =
        "{\"architectures\":[\"SyntheticLatentForCausalLM\"],\"model_type\":\"synthetic_latent_moe\",\"num_hidden_layers\":88," ++
        "\"hidden_size\":16,\"moe_latent_size\":8,\"moe_intermediate_size\":32,\"n_routed_experts\":4," ++
        "\"num_experts_per_tok\":2,\"vocab_size\":1000,\"mlp_hidden_act\":\"relu2\",\"routed_scaling_factor\":5.0," ++
        "\"norm_topk_prob\":true,\"n_group\":1,\"topk_group\":1,\"hybrid_override_pattern\":\"" ++ pat ++ "\"}";
    const cfg_fp8_pt =
        "{\"architectures\":[\"SyntheticLatentForCausalLM\"],\"model_type\":\"synthetic_latent_moe\",\"num_hidden_layers\":88," ++
        "\"hidden_size\":16,\"moe_latent_size\":8,\"moe_intermediate_size\":32,\"n_routed_experts\":4," ++
        "\"num_experts_per_tok\":2,\"vocab_size\":1000,\"mlp_hidden_act\":\"relu2\",\"routed_scaling_factor\":5," ++
        "\"norm_topk_prob\":true,\"n_group\":1,\"topk_group\":1," ++
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"FP8\"}," ++
        "\"hybrid_override_pattern\":\"" ++ pat ++ "\"}";
    const cfg_nvfp4 =
        "{\"architectures\":[\"SyntheticLatentForCausalLM\"],\"model_type\":\"synthetic_latent_moe\",\"num_hidden_layers\":88," ++
        "\"hidden_size\":16,\"moe_latent_size\":8,\"moe_intermediate_size\":32,\"n_routed_experts\":4," ++
        "\"num_experts_per_tok\":2,\"vocab_size\":1000,\"mlp_hidden_act\":\"relu2\",\"routed_scaling_factor\":5.0," ++
        "\"norm_topk_prob\":true,\"n_group\":1,\"topk_group\":1," ++
        "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{\"backbone.layers.87.mixer.experts.0.up_proj\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}}}," ++
        "\"hybrid_override_pattern\":\"" ++ pat ++ "\"}";

    const p_bf16 = try std.json.parseFromSlice(Json, a, cfg_bf16, .{});
    defer p_bf16.deinit();
    const p_fp8 = try std.json.parseFromSlice(Json, a, cfg_fp8_pt, .{});
    defer p_fp8.deinit();
    const p_nv = try std.json.parseFromSlice(Json, a, cfg_nvfp4, .{});
    defer p_nv.deinit();

    // Per-side format validation succeeds on matching quant and fails closed on wrong quant
    try validateLocalFormat(p_bf16.value, null, bf16);
    try validateLocalFormat(p_fp8.value, null, fp8_pt);
    try validateLocalFormat(p_nv.value, null, nvfp4);
    try std.testing.expectError(error.InvalidExpertFormat, validateLocalFormat(p_bf16.value, null, fp8_pt));
    try std.testing.expectError(error.InvalidExpertFormat, validateLocalFormat(p_fp8.value, null, fp8_b128));
    try std.testing.expectError(error.InvalidExpertFormat, validateLocalFormat(p_fp8.value, null, nvfp4));

    // Quant-invariant routing digest is 100% byte-identical across BF16, FP8_PT, and NVFP4
    var h1 = Sha256.init(.{});
    var h2 = Sha256.init(.{});
    var h3 = Sha256.init(.{});
    try hashQuantInvariantConfig(p_bf16.value, &h1);
    try hashQuantInvariantConfig(p_fp8.value, &h2);
    try hashQuantInvariantConfig(p_nv.value, &h3);
    var d1: [32]u8 = undefined;
    var d2: [32]u8 = undefined;
    var d3: [32]u8 = undefined;
    h1.final(&d1);
    h2.final(&d2);
    h3.final(&d3);
    try std.testing.expectEqualSlices(u8, &d1, &d2);
    try std.testing.expectEqualSlices(u8, &d1, &d3);

    // Derive spec: bit 87 must be set in mask_hi (1 << 23)
    const spec = try deriveSpecFromConfig(p_bf16.value, "backbone.layers.{d}.mixer.gate.", true);
    const bit87: u128 = @as(u128, 1) << 87;
    try std.testing.expectEqual(bit87, spec.allowed_layers);
    try std.testing.expectEqual(arch_latent_moe, spec.architecture);
    try std.testing.expectEqual(@as(u32, 1000), spec.vocabulary);

    // Hash router with shape [4, 16] != latent_size (8) -> proves safetensors header shape used on BOTH coordinator & Mac worker!
    var map = std.StringHashMap(MockTensor).init(a);
    defer map.deinit();
    var mac_map = std.StringHashMap(MockMacEntry).init(a);
    defer mac_map.deinit();
    var w_bytes: [128]u8 = undefined;
    for (0..64) |i| {
        w_bytes[i * 2] = 0x11;
        w_bytes[i * 2 + 1] = 0x22;
    }
    var b_bytes: [16]u8 = undefined;
    for (0..4) |i| {
        @memcpy(b_bytes[i * 4 ..][0..4], &[_]u8{ 0x00, 0x00, 0x80, 0x3f });
    }
    try map.put("backbone.layers.87.mixer.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 16, 0, 0, 0 }, .bytes = &w_bytes });
    try map.put("backbone.layers.87.mixer.gate.e_score_correction_bias", .{ .dtype = .f32, .rank = 1, .shape = .{ 4, 0, 0, 0, 0 }, .bytes = &b_bytes });
    try mac_map.put("backbone.layers.87.mixer.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 16, 0, 0 }, .nbytes = 128, .bytes = &w_bytes });
    try mac_map.put("backbone.layers.87.mixer.gate.e_score_correction_bias", .{ .dtype = .f32, .rank = 1, .shape = .{ 4, 0, 0, 0 }, .nbytes = 16, .bytes = &b_bytes });
    const reader: MockReader = .{ .map = &map };
    const mac_pack: MockMacPack = .{ .map = &mac_map };

    var hr = Sha256.init(.{});
    try hashQuantInvariantConfig(p_bf16.value, &hr);
    hr.update("routers\n");
    var r_hid: ?usize = null;
    try hashRouterLayer(false, a, undefined, &reader, spec.router_prefix_fmt, 87, 4, true, &r_hid, &hr);
    try std.testing.expectEqual(@as(?usize, 16), r_hid);
    var rhash: [32]u8 = undefined;
    hr.final(&rhash);
    const golden_hex = std.fmt.bytesToHex(rhash, .lower);
    try std.testing.expectEqualStrings(
        "3699bf40615e6d061c854014c9d770875c9b5c25cdea31d77930c6f6337e9402",
        &golden_hex,
    );

    // Mac worker branch (mac=true) must produce the exact same golden SHA-256!
    var hm = Sha256.init(.{});
    try hashQuantInvariantConfig(p_nv.value, &hm);
    hm.update("routers\n");
    var m_hid: ?usize = null;
    try hashRouterLayer(true, a, undefined, &mac_pack, spec.router_prefix_fmt, 87, 4, true, &m_hid, &hm);
    try std.testing.expectEqual(@as(?usize, 16), m_hid);
    var mhash: [32]u8 = undefined;
    hm.final(&mhash);
    try std.testing.expectEqualSlices(u8, &rhash, &mhash);

    // Pin Standard MoE and Bias MoE golden vectors (matching cli/expert_contract.py bit-for-bit!)
    var w_std: [64]u8 = undefined;
    for (0..32) |i| {
        w_std[i * 2] = 0x33;
        w_std[i * 2 + 1] = 0x44;
    }
    const cfg_std =
        "{\"architectures\":[\"StandardMoeForCausalLM\"],\"model_type\":\"standard_moe\"," ++
        "\"text_config\":{\"model_type\":\"standard_moe_text\",\"hidden_act\":\"silu\",\"vocab_size\":1000," ++
        "\"hidden_size\":8,\"num_hidden_layers\":2,\"num_experts\":4,\"num_experts_per_tok\":2,\"moe_intermediate_size\":16}}";
    const p_std = try std.json.parseFromSlice(Json, a, cfg_std, .{});
    defer p_std.deinit();
    try map.put("model.language_model.layers.0.mlp.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 8, 0, 0, 0 }, .bytes = &w_std });
    try map.put("model.language_model.layers.1.mlp.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 8, 0, 0, 0 }, .bytes = &w_std });
    var h_std = Sha256.init(.{});
    try hashQuantInvariantConfig(p_std.value, &h_std);
    h_std.update("routers\n");
    var s_hid: ?usize = null;
    try hashRouterLayer(false, a, undefined, &reader, "model.language_model.layers.{d}.mlp.gate.", 0, 4, false, &s_hid, &h_std);
    try hashRouterLayer(false, a, undefined, &reader, "model.language_model.layers.{d}.mlp.gate.", 1, 4, false, &s_hid, &h_std);
    var d_std: [32]u8 = undefined;
    h_std.final(&d_std);
    try std.testing.expectEqualStrings(
        "3a9deaf266d9d95a40fc76ec0ae60b01fa389b18bb25f90f1ca08678ca20f53d",
        &std.fmt.bytesToHex(d_std, .lower),
    );

    const cfg_bias =
        "{\"architectures\":[\"BiasMoeForCausalLM\"],\"model_type\":\"bias_moe\"," ++
        "\"text_config\":{\"model_type\":\"bias_moe_text\",\"hidden_act\":\"silu\",\"vocab_size\":2000," ++
        "\"hidden_size\":8,\"num_hidden_layers\":3,\"first_k_dense_replace\":1,\"n_routed_experts\":4," ++
        "\"num_experts_per_tok\":2,\"moe_intermediate_size\":16,\"scoring_func\":\"sigmoid\"," ++
        "\"topk_method\":\"noaux_tc\",\"routed_scaling_factor\":2.5,\"norm_topk_prob\":true," ++
        "\"n_group\":1,\"topk_group\":1,\"swiglu_limit\":10.0}}";
    const p_bias = try std.json.parseFromSlice(Json, a, cfg_bias, .{});
    defer p_bias.deinit();
    try map.put("model.language_model.layers.2.mlp.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 4, 8, 0, 0, 0 }, .bytes = &w_std });
    try map.put("model.language_model.layers.1.mlp.gate.e_score_correction_bias", .{ .dtype = .f32, .rank = 1, .shape = .{ 4, 0, 0, 0, 0 }, .bytes = &b_bytes });
    try map.put("model.language_model.layers.2.mlp.gate.e_score_correction_bias", .{ .dtype = .f32, .rank = 1, .shape = .{ 4, 0, 0, 0, 0 }, .bytes = &b_bytes });
    var h_bias = Sha256.init(.{});
    try hashQuantInvariantConfig(p_bias.value, &h_bias);
    h_bias.update("routers\n");
    var b_hid: ?usize = null;
    try hashRouterLayer(false, a, undefined, &reader, "model.language_model.layers.{d}.mlp.gate.", 1, 4, true, &b_hid, &h_bias);
    try hashRouterLayer(false, a, undefined, &reader, "model.language_model.layers.{d}.mlp.gate.", 2, 4, true, &b_hid, &h_bias);
    var d_bias: [32]u8 = undefined;
    h_bias.final(&d_bias);
    try std.testing.expectEqualStrings(
        "ad8851210f1b67abcee08dffe7d94465ab46e45a745d2f271ccd8bca4c13e6e0",
        &std.fmt.bytesToHex(d_bias, .lower),
    );

    // Reject malformed metadata: vocab=0, string/zero routed_scaling_factor
    const bad_vocab = try std.json.parseFromSlice(Json, a, "{\"num_hidden_layers\":2,\"vocab_size\":0,\"num_experts\":4}", .{});
    defer bad_vocab.deinit();
    try std.testing.expectError(error.InvalidExpertMetadata, deriveSpecFromConfig(bad_vocab.value, "model.layers.{d}.mlp.gate.", false));
    const bad_scale = try std.json.parseFromSlice(Json, a, "{\"num_hidden_layers\":2,\"vocab_size\":10,\"num_experts\":4,\"routed_scaling_factor\":\"2.5\"}", .{});
    defer bad_scale.deinit();
    try std.testing.expectError(error.InvalidExpertMetadata, deriveSpecFromConfig(bad_scale.value, "model.layers.{d}.mlp.gate.", false));
    const bad_dense = try std.json.parseFromSlice(Json, a, "{\"num_hidden_layers\":4,\"vocab_size\":10,\"num_experts\":4,\"first_k_dense_replace\":\"bad\"}", .{});
    defer bad_dense.deinit();
    try std.testing.expectError(error.InvalidExpertMetadata, deriveSpecFromConfig(bad_dense.value, "model.layers.{d}.mlp.gate.", false));

    // Verify golden u128 evidence exchange for BOTH bf16 -> nvfp4 and fp8_pt -> nvfp4
    var loc_bf16 = try profile(spec, bf16, bit87);
    loc_bf16.tokenizer_sha256 = @splat(0xaa);
    loc_bf16.routers_sha256 = rhash;
    try std.testing.expectEqual(@as(u64, 0), loc_bf16.mask_lo);
    try std.testing.expectEqual(@as(u64, @as(u64, 1) << 23), loc_bf16.mask_hi);

    var peer_nv = try profile(spec, nvfp4, bit87);
    peer_nv.tokenizer_sha256 = @splat(0xaa);
    peer_nv.routers_sha256 = rhash;
    try verifyWithSpec(loc_bf16, peer_nv, nvfp4, wts_prescaled, spec, testLatentPair);

    var loc_fp8 = try profile(spec, fp8_pt, bit87);
    loc_fp8.tokenizer_sha256 = @splat(0xaa);
    loc_fp8.routers_sha256 = rhash;
    try verifyWithSpec(loc_fp8, peer_nv, nvfp4, wts_prescaled, spec, testLatentPair);

    // BoundVerifier callback succeeds on valid peer and rejects flipped router byte
    const bv: BoundVerifier = .{ .local = loc_bf16, .spec = spec, .pair_fn = testLatentPair };
    try BoundVerifier.verifyPeerBytes(&bv, std.mem.asBytes(&peer_nv), nvfp4, wts_prescaled);
    var bad_peer = peer_nv;
    bad_peer.routers_sha256[0] ^= 1;
    try std.testing.expectError(
        error.IncompatibleExpertContract,
        BoundVerifier.verifyPeerBytes(&bv, std.mem.asBytes(&bad_peer), nvfp4, wts_prescaled),
    );
}
