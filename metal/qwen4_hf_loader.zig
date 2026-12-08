// SPDX-License-Identifier: Apache-2.0
//! Compatibility wrapper for Qwen4-35B-A3B (BF16 & FP8-B128) Direct HF Loading.
//!
//! Delegates all safetensors layout probing, arena byte planning, and multithreaded
//! `F_NOCACHE` chunked `pread` loading to the unified `metal/common/hf_direct_loader.zig`
//! (supporting BF16, FP8-B128, MXFP4, and NVFP4). Preserves the exact public API
//! for existing Qwen4 callers and unit tests.
const std = @import("std");
const builtin = @import("builtin");
pub const direct = @import("common/hf_direct_loader.zig");

pub const Layout = enum {
    pre_sliced,
    official_bf16,
    official_fp8,
};

pub const QuantKind = enum {
    bf16,
    fp8,
};

pub const Dims = struct {
    experts: u32,
    hidden: u32,
    inter: u32,
};

pub const LayerSlices = struct {
    wg: []u8,
    sg: []u8,
    wu: []u8,
    su: []u8,
    wd: []u8,
    sd: []u8,
};

pub const LayerBytePlan = struct {
    wg_off: usize,
    wg_len: usize,
    sg_off: usize,
    sg_len: usize,
    wu_off: usize,
    wu_len: usize,
    su_off: usize,
    su_len: usize,
    wd_off: usize,
    wd_len: usize,
    sd_off: usize,
    sd_len: usize,
    total_bytes: usize,
};

fn toDirectQuant(quant: QuantKind) direct.QuantKind {
    return switch (quant) {
        .bf16 => .bf16,
        .fp8 => .fp8,
    };
}

/// Explicit 3-way fail-closed layout probe for Qwen4-35B-A3B checkpoints.
/// Delegates to `common/hf_direct_loader.zig` and maps to Qwen4's legacy 3-way enum.
pub fn detectLayout(pack: anytype, start_layer: usize, num_layers: usize, quant: QuantKind) !Layout {
    if (start_layer >= num_layers) return error.NoRemoteMoeLayers;
    const dl = direct.detectLayoutUncheckedDims(
        pack,
        @intCast(start_layer),
        @intCast(num_layers),
        toDirectQuant(quant),
    ) catch |err| switch (err) {
        error.UnsupportedCheckpointLayout => return error.UnsupportedQwen4Layout,
        else => return err,
    };
    return switch (dl) {
        .pre_sliced => .pre_sliced,
        .official_bf16_fused, .official_bf16_split => .official_bf16,
        .official_fp8_fused, .official_fp8_split => .official_fp8,
        else => error.UnsupportedQwen4Layout,
    };
}

pub fn planLayerBytes(quant: QuantKind, dims: Dims) !LayerBytePlan {
    const p = try direct.planLayerBytes(
        toDirectQuant(quant),
        .{ .experts = dims.experts, .hidden = dims.hidden, .inter = dims.inter },
        .{},
    );
    return .{
        .wg_off = p.wg_off,
        .wg_len = p.wg_len,
        .sg_off = p.sg_off,
        .sg_len = p.sg_len,
        .wu_off = p.wu_off,
        .wu_len = p.wu_len,
        .su_off = p.su_off,
        .su_len = p.su_len,
        .wd_off = p.wd_off,
        .wd_len = p.wd_len,
        .sd_off = p.sd_off,
        .sd_len = p.sd_len,
        .total_bytes = p.total_bytes,
    };
}

/// Read one remote Qwen4 layer from an unmodified official HF BF16 or FP8 checkpoint
/// directly into contiguous destination slices via `common/hf_direct_loader.zig`.
pub fn readOfficialLayer(
    a: std.mem.Allocator,
    pack: anytype,
    layout: Layout,
    layer: u32,
    dims: Dims,
    dst: LayerSlices,
) !void {
    const q: direct.QuantKind = switch (layout) {
        .official_bf16 => .bf16,
        .official_fp8 => .fp8,
        .pre_sliced => return error.UnsupportedQwen4Layout,
    };
    const ddims: direct.Dims = .{ .experts = dims.experts, .hidden = dims.hidden, .inter = dims.inter };
    const dl = direct.detectLayout(pack, layer, layer + 1, q, ddims) catch |err| switch (err) {
        error.UnsupportedCheckpointLayout => return error.MissingExpertTensor,
        else => return err,
    };
    try direct.readLayer(
        a,
        pack,
        dl,
        q,
        layer,
        ddims,
        .{
            .wg = dst.wg,
            .sg = dst.sg,
            .wu = dst.wu,
            .su = dst.su,
            .wd = dst.wd,
            .sd = dst.sd,
        },
        .{},
    );
}

// ============================================================================
// Standalone CI Unit Tests (verifies backward compatibility with Qwen4 callers)
// ============================================================================

const TestDType = enum { bf16, f8_e4m3, f32 };
const TestInfo = struct {
    file: u32,
    dtype: TestDType,
    rank: u8 = 0,
    shape: [5]usize = @splat(1),
    start: u64,
    nbytes: u64,

    pub fn dims(self: *const TestInfo) []const usize {
        return self.shape[0..self.rank];
    }
};
const TestPack = struct {
    dir: []const u8,
    missing: u32 = 0,
    files: std.ArrayList([]const u8) = .empty,
    names: std.StringHashMapUnmanaged(TestInfo) = .empty,

    fn deinit(self: *TestPack, a: std.mem.Allocator) void {
        self.files.deinit(a);
        self.names.deinit(a);
    }
};

fn sha256Hex(parts: []const []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (parts) |p| h.update(p);
    var dig: [32]u8 = undefined;
    h.final(&dig);
    return std.fmt.bytesToHex(dig, .lower);
}

test "qwen4_hf_loader: official BF16 direct load matches pre-sliced SHA-256 and fails closed" {
    const a = std.testing.allocator;
    const dims: Dims = .{ .experts = 4, .hidden = 256, .inter = 128 };
    const one_gu = @as(usize, dims.inter) * dims.hidden * 2;
    const total_gu = @as(usize, dims.experts) * 2 * one_gu;
    const total_dn = @as(usize, dims.experts) * dims.hidden * dims.inter * 2;

    var prng = std.Random.DefaultPrng.init(0x5177_3400);
    const rng = prng.random();
    const raw_gu = try a.alloc(u8, total_gu);
    defer a.free(raw_gu);
    const raw_dn = try a.alloc(u8, total_dn);
    defer a.free(raw_dn);
    rng.bytes(raw_gu);
    rng.bytes(raw_dn);

    const exp_wg = try a.alloc(u8, dims.experts * one_gu);
    defer a.free(exp_wg);
    const exp_wu = try a.alloc(u8, dims.experts * one_gu);
    defer a.free(exp_wu);
    for (0..dims.experts) |e| {
        @memcpy(exp_wg[e * one_gu ..][0..one_gu], raw_gu[e * 2 * one_gu ..][0..one_gu]);
        @memcpy(exp_wu[e * one_gu ..][0..one_gu], raw_gu[e * 2 * one_gu + one_gu ..][0..one_gu]);
    }
    const exp_sha = sha256Hex(&.{ exp_wg, exp_wu, raw_dn });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);
    {
        var pad: [64]u8 = @splat(0xAA);
        const file_buf = try a.alloc(u8, 64 + total_gu + total_dn);
        defer a.free(file_buf);
        @memcpy(file_buf[0..64], &pad);
        @memcpy(file_buf[64 .. 64 + total_gu], raw_gu);
        @memcpy(file_buf[64 + total_gu ..], raw_dn);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-00001.safetensors", .data = file_buf });
    }

    var pack: TestPack = .{ .dir = dir_path };
    defer pack.deinit(a);
    try pack.files.append(a, "model-00001.safetensors");
    try pack.names.put(a, "model.language_model.layers.11.mlp.experts.gate_up_proj", .{
        .file = 0,
        .dtype = .bf16,
        .rank = 3,
        .shape = .{ dims.experts, 2 * dims.inter, dims.hidden, 1, 1 },
        .start = 64,
        .nbytes = total_gu,
    });
    try pack.names.put(a, "model.language_model.layers.11.mlp.experts.down_proj", .{
        .file = 0,
        .dtype = .bf16,
        .rank = 3,
        .shape = .{ dims.experts, dims.hidden, dims.inter, 1, 1 },
        .start = 64 + total_gu,
        .nbytes = total_dn,
    });

    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 11, 40, .fp8));
    const layout = try detectLayout(&pack, 11, 40, .bf16);
    try std.testing.expectEqual(Layout.official_bf16, layout);

    const plan = try planLayerBytes(.bf16, dims);
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const slices: LayerSlices = .{
        .wg = arena[plan.wg_off .. plan.wg_off + plan.wg_len],
        .sg = &.{},
        .wu = arena[plan.wu_off .. plan.wu_off + plan.wu_len],
        .su = &.{},
        .wd = arena[plan.wd_off .. plan.wd_off + plan.wd_len],
        .sd = &.{},
    };
    try readOfficialLayer(a, &pack, layout, 11, dims, slices);
    const got_sha = sha256Hex(&.{ slices.wg, slices.wu, slices.wd });
    try std.testing.expectEqualStrings(&exp_sha, &got_sha);
}

test "qwen4_hf_loader: official FP8 direct load matches pre-sliced SHA-256 and fails closed" {
    const a = std.testing.allocator;
    const dims: Dims = .{ .experts = 4, .hidden = 256, .inter = 128 };
    const one_w: usize = @as(usize, dims.inter) * dims.hidden;
    const one_s: usize = (dims.inter / 128) * (dims.hidden / 128) * 4;

    var prng = std.Random.DefaultPrng.init(0xF8B1_2800);
    const rng = prng.random();

    const exp_wg = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wg);
    const exp_sg = try a.alloc(u8, dims.experts * one_s);
    defer a.free(exp_sg);
    const exp_wu = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wu);
    const exp_su = try a.alloc(u8, dims.experts * one_s);
    defer a.free(exp_su);
    const exp_wd = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wd);
    const exp_sd = try a.alloc(u8, dims.experts * one_s);
    defer a.free(exp_sd);
    for ([_][]u8{ exp_wg, exp_sg, exp_wu, exp_su, exp_wd, exp_sd }) |buf| rng.bytes(buf);
    const exp_sha = sha256Hex(&.{ exp_wg, exp_sg, exp_wu, exp_su, exp_wd, exp_sd });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    var pack: TestPack = .{ .dir = dir_path };
    defer pack.deinit(a);
    try pack.files.append(a, "model-00002.safetensors");

    var keys_owned: std.ArrayList([]u8) = .empty;
    defer {
        for (keys_owned.items) |k| a.free(k);
        keys_owned.deinit(a);
    }

    {
        var shard_data: std.ArrayList(u8) = .empty;
        defer shard_data.deinit(a);
        const roles = [3]struct { w_suf: []const u8, s_suf: []const u8, w_src: []const u8, s_src: []const u8, out_d: usize, in_d: usize }{
            .{ .w_suf = "down_proj.weight", .s_suf = "down_proj.weight_scale_inv", .w_src = exp_wd, .s_src = exp_sd, .out_d = dims.hidden, .in_d = dims.inter },
            .{ .w_suf = "up_proj.weight", .s_suf = "up_proj.weight_scale_inv", .w_src = exp_wu, .s_src = exp_su, .out_d = dims.inter, .in_d = dims.hidden },
            .{ .w_suf = "gate_proj.weight", .s_suf = "gate_proj.weight_scale_inv", .w_src = exp_wg, .s_src = exp_sg, .out_d = dims.inter, .in_d = dims.hidden },
        };
        var e_rev: usize = dims.experts;
        while (e_rev > 0) {
            e_rev -= 1;
            for (roles) |r| {
                const wk = try std.fmt.allocPrint(a, "model.language_model.layers.22.mlp.experts.{d}.{s}", .{ e_rev, r.w_suf });
                try keys_owned.append(a, wk);
                const w_pos: u64 = shard_data.items.len;
                try shard_data.appendSlice(a, r.w_src[e_rev * one_w ..][0..one_w]);
                try pack.names.put(a, wk, .{
                    .file = 0,
                    .dtype = .f8_e4m3,
                    .rank = 2,
                    .shape = .{ r.out_d, r.in_d, 1, 1, 1 },
                    .start = w_pos,
                    .nbytes = one_w,
                });

                const sk = try std.fmt.allocPrint(a, "model.language_model.layers.22.mlp.experts.{d}.{s}", .{ e_rev, r.s_suf });
                try keys_owned.append(a, sk);
                const s_pos: u64 = shard_data.items.len;
                try shard_data.appendSlice(a, r.s_src[e_rev * one_s ..][0..one_s]);
                try pack.names.put(a, sk, .{
                    .file = 0,
                    .dtype = .f32,
                    .rank = 2,
                    .shape = .{ r.out_d / 128, r.in_d / 128, 1, 1, 1 },
                    .start = s_pos,
                    .nbytes = one_s,
                });
            }
        }
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model-00002.safetensors", .data = shard_data.items });
    }

    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 22, 40, .bf16));
    const layout = try detectLayout(&pack, 22, 40, .fp8);
    try std.testing.expectEqual(Layout.official_fp8, layout);

    const plan = try planLayerBytes(.fp8, dims);
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const slices: LayerSlices = .{
        .wg = arena[plan.wg_off .. plan.wg_off + plan.wg_len],
        .sg = arena[plan.sg_off .. plan.sg_off + plan.sg_len],
        .wu = arena[plan.wu_off .. plan.wu_off + plan.wu_len],
        .su = arena[plan.su_off .. plan.su_off + plan.su_len],
        .wd = arena[plan.wd_off .. plan.wd_off + plan.wd_len],
        .sd = arena[plan.sd_off .. plan.sd_off + plan.sd_len],
    };
    try readOfficialLayer(a, &pack, layout, 22, dims, slices);
    const got_sha = sha256Hex(&.{ slices.wg, slices.sg, slices.wu, slices.su, slices.wd, slices.sd });
    try std.testing.expectEqualStrings(&exp_sha, &got_sha);

    var empty: TestPack = .{ .dir = dir_path };
    defer empty.deinit(a);
    try std.testing.expectError(error.UnsupportedQwen4Layout, detectLayout(&empty, 0, 40, .fp8));
    empty.missing = 3;
    try std.testing.expectError(error.MissingCheckpointShards, detectLayout(&empty, 0, 40, .fp8));
}
