// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! MiniMax-M3 DSpark drafter at TP: supports both NVIDIA Qwen3DSparkModel (6L SWA-1024, 6 taps, block 8,
//! F32->BF16 load cast, shared target lm_head) and the legacy 5L MXFP8 MiniMax-M3.1-Flash DSpark format.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const fw = @import("cuda_forward.zig");
const state = @import("cuda_state.zig");
const kern = @import("cuda_kernels.zig");
const afd_h = @import("cuda_afd_helpers.zig");

/// Legacy MiniMax-M3.1-Flash DSpark tensor prefix.
const legacy_prefix = "language_model.model.dspark.";

pub const max_taps = 8;

pub const Config = struct {
    layers: u32 = 5,
    heads: u32 = 64,
    kv_heads: u32 = 4,
    head_dim: u32 = 128,
    intermediate: u32 = 12288,
    rotary: u32 = 64,
    theta: f32 = 1e7,
    eps: f32 = 1e-6,
    block: u32 = 7, // rows a block runs: the anchor and its noise/mask tokens; each row drafts one token
    window: u32 = 4096, // context positions a block sees before its anchor
    noise: u32 = 200058,
    taps: [max_taps]u32 = .{ 3, 17, 31, 45, 59, 0, 0, 0 },
    taps_count: u32 = 5,
    rank: u32 = 256, // the Markov head's width
    is_qwen3: bool = false, // true for nvidia/MiniMax-M3-DSpark (Qwen3DSparkModel)
    use_silu: bool = false, // true: standard SwiGLU; false: SwiGLU-OAI
    gemma_norm: bool = true, // true: stored as (w - 1); false: standard RMSNorm w

    pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, tc: *const cfg.Config) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "dspark", "config.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        return parseJson(gpa, bytes, tc);
    }

    pub fn parseJson(gpa: std.mem.Allocator, bytes: []const u8, tc: *const cfg.Config) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadDSparkConfig;
        const o = doc.value.object;
        const int = struct {
            fn of(x: std.json.Value) !u32 {
                return if (x == .integer and x.integer > 0) @intCast(x.integer) else error.BadDSparkConfig;
            }
            fn flt(x: std.json.Value) !f32 {
                return switch (x) {
                    .integer => |i| @floatFromInt(i),
                    .float => |f| @floatCast(f),
                    else => error.BadDSparkConfig,
                };
            }
        };

        var c: Config = .{
            .heads = tc.heads,
            .kv_heads = tc.kv_heads,
            .head_dim = tc.head_dim,
            .intermediate = tc.dense_intermediate,
            .rotary = tc.rotary,
            .theta = tc.theta,
            .eps = tc.eps,
        };

        if (o.get("dflash_config")) |df_val| {
            if (df_val != .object) return error.BadDSparkConfig;
            const df = df_val.object;
            c.is_qwen3 = true;
            c.gemma_norm = false;
            c.use_silu = true;
            if (o.get("num_hidden_layers")) |v| c.layers = try int.of(v);
            if (o.get("num_attention_heads")) |v| c.heads = try int.of(v);
            if (o.get("num_key_value_heads")) |v| c.kv_heads = try int.of(v);
            if (o.get("head_dim")) |v| c.head_dim = try int.of(v);
            if (o.get("intermediate_size")) |v| c.intermediate = try int.of(v);
            c.rotary = if (o.get("rotary_dim")) |v| try int.of(v) else c.head_dim;
            if (o.get("rope_theta")) |v| c.theta = try int.flt(v);
            if (o.get("rms_norm_eps")) |v| c.eps = try int.flt(v);
            if (o.get("block_size")) |v| c.block = try int.of(v);
            if (df.get("block_size")) |v| c.block = try int.of(v);
            if (o.get("sliding_window")) |v| c.window = try int.of(v);
            if (df.get("swa_window_size")) |v| c.window = try int.of(v);
            if (df.get("mask_token_id")) |v| c.noise = try int.of(v);
            if (o.get("markov_rank")) |v| c.rank = try int.of(v);
            if (df.get("markov_rank")) |v| c.rank = try int.of(v);
            if (o.get("hidden_size")) |v| {
                if ((try int.of(v)) != tc.hidden) return error.BadDSparkConfig;
            }
            if (o.get("vocab_size")) |v| {
                if ((try int.of(v)) != tc.vocab) return error.BadDSparkConfig;
            }
            if (df.get("target_layer_ids")) |v| {
                if (v != .array or v.array.items.len == 0 or v.array.items.len > max_taps) return error.BadDSparkConfig;
                c.taps_count = @intCast(v.array.items.len);
                c.taps = @splat(0);
                for (v.array.items, 0..) |x, idx| {
                    if (x != .integer or x.integer < 0) return error.BadDSparkConfig;
                    c.taps[idx] = @intCast(x.integer);
                }
            } else return error.BadDSparkConfig;
        } else {
            if (o.get("dspark_block_size")) |v| c.block = try int.of(v);
            if (o.get("dspark_noise_token_id")) |v| c.noise = try int.of(v);
            if (o.get("dspark_markov_rank")) |v| c.rank = try int.of(v);
            if (o.get("text_config")) |t| {
                if (t != .object) return error.BadDSparkConfig;
                if (t.object.get("sliding_window")) |v| c.window = try int.of(v);
                if (t.object.get("num_hidden_layers")) |v| c.layers = try int.of(v);
            }
            if (o.get("dspark_target_layer_ids")) |v| {
                if (v != .array or v.array.items.len == 0 or v.array.items.len > max_taps) return error.BadDSparkConfig;
                c.taps_count = @intCast(v.array.items.len);
                c.taps = @splat(0);
                for (v.array.items, 0..) |x, idx| {
                    if (x != .integer or x.integer < 0) return error.BadDSparkConfig;
                    c.taps[idx] = @intCast(x.integer);
                }
            }
        }

        if (c.rank != 256 or c.head_dim != 128 or c.rotary == 0 or c.rotary > 128 or c.block == 0 or c.block > state.window_rows or c.layers == 0 or c.layers > 8 or c.kv_heads == 0 or c.heads % c.kv_heads != 0 or c.taps_count == 0 or c.taps_count > max_taps or c.window == 0) {
            return error.BadDSparkConfig;
        }
        // Validate drafter dims against shared target scratch buffers (b.q, b.o, b.qkv, b.gu, b.act) and vocab/layer bounds.
        const max_inter = @max(tc.dense_intermediate, tc.shared_intermediate);
        const max_qkv_dims = (tc.heads + 2 * tc.kv_heads) * tc.head_dim + tc.index_heads * tc.index_dim;
        const draft_qkv_dims = (@as(u64, c.heads) + 2 * @as(u64, c.kv_heads)) * @as(u64, c.head_dim);
        if (c.heads > tc.heads or draft_qkv_dims > max_qkv_dims or c.intermediate > max_inter or c.noise >= tc.vocab) {
            return error.BadDSparkConfig;
        }
        for (c.taps[0..c.taps_count]) |tap| {
            if (tap >= tc.layers) return error.BadDSparkConfig;
        }
        return c;
    }
};

/// A draft layer: q | k | v of this rank's heads, k | v alone (the context's), o by columns, the dense MLP.
pub const Layer = struct { in_norm: u64, post_norm: u64, q_norm: u64, k_norm: u64, qkv: weights.Mx, kv: weights.Mx, o: weights.Mx, mlp: weights.MxMlp };

pub const Weights = struct {
    c: Config,
    fc: weights.Mx, // bf16 [hidden][this rank's share of the taps' inputs]: a partial each rank sums
    hidden_norm: u64,
    final_norm: u64,
    w1: u64, // bf16 [vocab][256], whole
    w2: u64, // bf16 [this rank's vocabulary][256]
    layers: [8]Layer = undefined,
};

/// A sequence's draft caches: each draft layer's keys and values by position (this rank's key heads).
pub const Caches = struct {
    buf: cuda.DeviceBuffer,
    layer_bytes: usize,
    capacity: usize,
    kv_heads: usize,

    pub fn init(d: *const cuda.Driver, layers: usize, kv_heads: usize, capacity: usize) !Caches {
        const per = capacity * kv_heads * 128 * 2 * 2;
        var buf = try cuda.DeviceBuffer.alloc(d, layers * per);
        errdefer buf.free();
        try buf.fill8(0, null);
        return .{ .buf = buf, .layer_bytes = per, .capacity = capacity, .kv_heads = kv_heads };
    }

    pub fn deinit(c: *Caches) void {
        c.buf.free();
    }

    pub fn keys(c: *const Caches, l: usize) u64 {
        return c.buf.ptr + l * c.layer_bytes;
    }

    pub fn values(c: *const Caches, l: usize) u64 {
        return c.keys(l) + c.layer_bytes / 2;
    }

    pub fn bytes(layers: usize, kv_heads: usize, capacity: usize) usize {
        return layers * capacity * kv_heads * 128 * 2 * 2;
    }
};

/// IEEE round-to-nearest-even FP32 -> BF16.
inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040); // preserve quiet NaN
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Read a 1D norm vector (.f32 or .bf16), optionally subtracting 1.0 so Gemma (1 + w) kernels match standard RMSNorm.
fn loadNormVec(L: *weights.Loader, gpa: std.mem.Allocator, tensor_name: []const u8, len: usize, subtract_one: bool) !u64 {
    const t = try L.ck.get(tensor_name);
    if (t.rank != 1 or t.dim(0) != len) return error.UnexpectedMiniMaxTensor;
    if (t.dtype == .bf16 and !subtract_one) return L.put(t.bytes);
    const out = try gpa.alloc(u16, len);
    defer gpa.free(out);
    switch (t.dtype) {
        .f32 => {
            const src: [*]align(1) const f32 = @ptrCast(t.bytes.ptr);
            for (0..len) |i| {
                const v = src[i];
                out[i] = f32ToBf16(if (subtract_one) v - 1.0 else v);
            }
        },
        .bf16 => {
            const src: [*]align(1) const u16 = @ptrCast(t.bytes.ptr);
            for (0..len) |i| {
                const v = bf16ToF32(src[i]);
                out[i] = f32ToBf16(if (subtract_one) v - 1.0 else v);
            }
        },
        else => return error.UnexpectedMiniMaxTensor,
    }
    return L.put(std.mem.sliceAsBytes(out));
}

/// Read rows [r_lo, r_hi) of a 2D [rows, cols] (.f32 or .bf16) tensor as packed row-major BF16 (multi-threaded F32->BF16).
fn loadRowSliceBf16(L: *weights.Loader, gpa: std.mem.Allocator, tensor_name: []const u8, rows: usize, cols: usize, r_lo: usize, r_hi: usize) !u64 {
    const t = try L.ck.get(tensor_name);
    if (t.rank != 2 or t.dim(0) != rows or t.dim(1) != cols or r_hi > rows or r_lo >= r_hi) return error.UnexpectedMiniMaxTensor;
    const count = (r_hi - r_lo) * cols;
    if (t.dtype == .bf16) {
        return L.put(t.bytes[r_lo * cols * 2 .. r_hi * cols * 2]);
    }
    if (t.dtype != .f32) return error.UnexpectedMiniMaxTensor;
    const out = try gpa.alloc(u16, count);
    defer gpa.free(out);
    const src: [*]align(1) const f32 = @ptrCast(t.bytes.ptr);
    const base = r_lo * cols;
    const nthreads: usize = if (count >= 1 << 20) 16 else 1;
    if (nthreads == 1) {
        for (0..count) |i| out[i] = f32ToBf16(src[base + i]);
    } else {
        const Job = struct {
            src: [*]align(1) const f32,
            out: []u16,
            lo: usize,
            hi: usize,
            fn run(j: *@This()) void {
                for (j.lo..j.hi) |i| j.out[i] = f32ToBf16(j.src[i]);
            }
        };
        var jobs: [16]Job = undefined;
        var threads: [16]std.Thread = undefined;
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        const chunk = (count + nthreads - 1) / nthreads;
        for (0..nthreads) |ti| {
            const lo = @min(ti * chunk, count);
            const hi = @min(lo + chunk, count);
            jobs[ti] = .{ .src = src + base, .out = out, .lo = lo, .hi = hi };
            if (lo < hi) {
                threads[spawned] = try std.Thread.spawn(.{}, Job.run, .{&jobs[ti]});
                spawned += 1;
            }
        }
        for (threads[0..spawned]) |th| th.join();
        spawned = 0;
    }
    return L.put(std.mem.sliceAsBytes(out));
}

const Bf16Part = struct {
    name: []const u8,
    rows: ?[2]usize = null,
    cols: ?[2]usize = null,
    dims: [2]usize,
};

/// Multi-threaded equivalent of `cuda.qmmf.packBf16` across 64x64 tile groups (bit-identical output).
fn packBf16Parallel(out: []u16, w: []const u16, n: usize, k: usize) !void {
    const npad = cuda.mxfp8.padded(n);
    const total_tgs = (npad / 64) * (k / 64);
    const nthreads: usize = if (total_tgs >= 64) 16 else 1;
    if (nthreads == 1) {
        cuda.qmmf.packBf16(out, w, n, k);
        return;
    }
    const Job = struct {
        out: []u16,
        w: []const u16,
        n: usize,
        k: usize,
        tg_lo: usize,
        tg_hi: usize,
        fn run(j: *@This()) void {
            const kg = j.k / 64;
            for (j.tg_lo..j.tg_hi) |tg| {
                const row_base = (tg / kg) * 64;
                const col_base = (tg % kg) * 64;
                const dst_base = tg * 4096;
                for (0..8) |jj| {
                    for (0..4) |kt| {
                        for (0..32) |lane| {
                            const row = row_base + jj * 8 + lane / 4;
                            const col0 = col_base + kt * 16 + 2 * (lane % 4);
                            const at = dst_base + (((jj * 4 + kt) * 32 + lane) * 4);
                            if (row < j.n) {
                                const wr = j.w[row * j.k ..];
                                j.out[at + 0] = wr[col0 + 0];
                                j.out[at + 1] = wr[col0 + 1];
                                j.out[at + 2] = wr[col0 + 8];
                                j.out[at + 3] = wr[col0 + 9];
                            } else {
                                j.out[at + 0] = 0;
                                j.out[at + 1] = 0;
                                j.out[at + 2] = 0;
                                j.out[at + 3] = 0;
                            }
                        }
                    }
                }
            }
        }
    };
    var jobs: [16]Job = undefined;
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    const chunk = (total_tgs + nthreads - 1) / nthreads;
    for (0..nthreads) |ti| {
        const lo = @min(ti * chunk, total_tgs);
        const hi = @min(lo + chunk, total_tgs);
        jobs[ti] = .{ .out = out, .w = w, .n = n, .k = k, .tg_lo = lo, .tg_hi = hi };
        if (lo < hi) {
            threads[spawned] = try std.Thread.spawn(.{}, Job.run, .{&jobs[ti]});
            spawned += 1;
        }
    }
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
}

/// Stack one or more 2D (.f32 or .bf16) slices vertically into a packed BF16 lane weight (`cuda.modelopt.bf16Weight`).
fn loadBf16Lane(L: *weights.Loader, gpa: std.mem.Allocator, parts: []const Bf16Part) !weights.Mx {
    var total_n: usize = 0;
    var k: usize = 0;
    for (parts, 0..) |p, idx| {
        const t = try L.ck.get(p.name);
        if ((t.dtype != .f32 and t.dtype != .bf16) or t.rank != 2 or t.dim(0) != p.dims[0] or t.dim(1) != p.dims[1]) {
            std.log.err("minimax_m3 dspark: {s} unexpected shape/dtype", .{p.name});
            return error.UnexpectedMiniMaxTensor;
        }
        const rr = p.rows orelse [2]usize{ 0, p.dims[0] };
        const cc = p.cols orelse [2]usize{ 0, p.dims[1] };
        if (rr[1] > p.dims[0] or cc[1] > p.dims[1] or rr[0] >= rr[1] or cc[0] >= cc[1]) return error.UnexpectedMiniMaxTensor;
        const w_cols = cc[1] - cc[0];
        if (idx == 0) k = w_cols else if (k != w_cols) return error.UnexpectedMiniMaxTensor;
        total_n += rr[1] - rr[0];
    }
    if (total_n == 0 or k == 0 or total_n % 64 != 0 or k % 64 != 0) return error.UnexpectedMiniMaxTensor;

    const flat = try gpa.alloc(u16, total_n * k);
    defer gpa.free(flat);
    var dst_row: usize = 0;
    for (parts) |p| {
        const t = try L.ck.get(p.name);
        const rr = p.rows orelse [2]usize{ 0, p.dims[0] };
        const cc = p.cols orelse [2]usize{ 0, p.dims[1] };
        const src_cols = p.dims[1];
        const c0 = cc[0];
        const nrows = rr[1] - rr[0];
        switch (t.dtype) {
            .f32 => {
                const src: [*]align(1) const f32 = @ptrCast(t.bytes.ptr);
                const nthreads: usize = if (nrows * k >= 1 << 20) 16 else 1;
                if (nthreads == 1) {
                    for (0..nrows) |ri| {
                        const srow = src + (rr[0] + ri) * src_cols + c0;
                        const drow = flat[(dst_row + ri) * k ..][0..k];
                        for (0..k) |j| drow[j] = f32ToBf16(srow[j]);
                    }
                } else {
                    const Job = struct {
                        src: [*]align(1) const f32,
                        flat: []u16,
                        r_base: usize,
                        dst_base: usize,
                        src_cols: usize,
                        c0: usize,
                        k: usize,
                        lo: usize,
                        hi: usize,
                        fn run(j: *@This()) void {
                            for (j.lo..j.hi) |ri| {
                                const srow = j.src + (j.r_base + ri) * j.src_cols + j.c0;
                                const drow = j.flat[(j.dst_base + ri) * j.k ..][0..j.k];
                                for (0..j.k) |col| drow[col] = f32ToBf16(srow[col]);
                            }
                        }
                    };
                    var jobs: [16]Job = undefined;
                    var threads: [16]std.Thread = undefined;
                    var spawned: usize = 0;
                    defer for (threads[0..spawned]) |th| th.join();
                    const chunk = (nrows + nthreads - 1) / nthreads;
                    for (0..nthreads) |ti| {
                        const lo = @min(ti * chunk, nrows);
                        const hi = @min(lo + chunk, nrows);
                        jobs[ti] = .{ .src = src, .flat = flat, .r_base = rr[0], .dst_base = dst_row, .src_cols = src_cols, .c0 = c0, .k = k, .lo = lo, .hi = hi };
                        if (lo < hi) {
                            threads[spawned] = try std.Thread.spawn(.{}, Job.run, .{&jobs[ti]});
                            spawned += 1;
                        }
                    }
                    for (threads[0..spawned]) |th| th.join();
                    spawned = 0;
                }
                dst_row += nrows;
            },
            .bf16 => {
                const src: [*]align(1) const u16 = @ptrCast(t.bytes.ptr);
                for (rr[0]..rr[1]) |r| {
                    @memcpy(flat[dst_row * k ..][0..k], src[r * src_cols + c0 ..][0..k]);
                    dst_row += 1;
                }
            },
            else => return error.UnexpectedMiniMaxTensor,
        }
    }
    const tiles = try gpa.alloc(u16, cuda.mxfp8.padded(total_n) * k);
    defer gpa.free(tiles);
    try packBf16Parallel(tiles, flat, total_n, k);
    return cuda.modelopt.bf16Weight(try L.put(std.mem.sliceAsBytes(tiles)), total_n, k);
}

/// Loads the rank's share of dspark/ (beside the target's weights; uploads owned by `target`).
pub fn load(gpa: std.mem.Allocator, io: std.Io, tools: weights.Tools, dir: []const u8, target: *weights.Weights) !Weights {
    const tc = &target.config;
    const c = try Config.read(gpa, io, dir, tc);
    const sub = try std.fs.path.join(gpa, &.{ dir, "dspark" });
    defer gpa.free(sub);
    var ck = try core.Checkpoint.openModel(gpa, io, sub);
    defer core.checkpoint.cache.close(&ck);
    var L: weights.Loader = .{ .gpa = gpa, .t = tools, .w = target, .ck = &ck };
    const s = target.share;
    const h: usize = tc.hidden;
    const D: usize = c.head_dim;
    const taps_in: usize = @as(usize, c.taps_count) * h;
    if (taps_in % s.world != 0 or c.heads % s.world != 0 or c.kv_heads % s.world != 0 or c.intermediate % s.world != 0) {
        return error.UnexpectedMiniMaxTensor;
    }
    const cut = taps_in / s.world;
    const klo = s.rank * cut;
    var w: Weights = .{ .c = c, .fc = undefined, .hidden_norm = 0, .final_norm = 0, .w1 = 0, .w2 = 0 };

    if (c.is_qwen3) {
        w.fc = try loadBf16Lane(&L, gpa, &.{.{ .name = "fc.weight", .cols = .{ klo, klo + cut }, .dims = .{ h, taps_in } }});
        w.hidden_norm = try loadNormVec(&L, gpa, "hidden_norm.weight", h, !c.gemma_norm);
        w.final_norm = try loadNormVec(&L, gpa, "norm.weight", h, !c.gemma_norm);
        w.w1 = try loadRowSliceBf16(&L, gpa, "markov_head.markov_w1.weight", tc.vocab, c.rank, 0, tc.vocab);
        w.w2 = try loadRowSliceBf16(&L, gpa, "markov_head.markov_w2.weight", tc.vocab, c.rank, s.vocab.lo, s.vocab.hi);

        const q_per = c.heads / s.world;
        const kv_per = c.kv_heads / s.world;
        const inter_per = c.intermediate / s.world;
        const q_lo = s.rank * q_per * D;
        const q_hi = (s.rank + 1) * q_per * D;
        const kv_lo = s.rank * kv_per * D;
        const kv_hi = (s.rank + 1) * kv_per * D;
        const i_lo = s.rank * inter_per;
        const i_hi = (s.rank + 1) * inter_per;
        const q_full = @as(usize, c.heads) * D;
        const kv_full = @as(usize, c.kv_heads) * D;
        const inter_full: usize = c.intermediate;

        for (0..c.layers) |i| {
            var names: [11][128]u8 = undefined;
            const nm = struct {
                fn of(buf: *[128]u8, li: usize, comptime rel: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, "layers.{d}." ++ rel, .{li});
                }
            }.of;
            const qn = try nm(&names[0], i, "self_attn.q_proj.weight");
            const kn = try nm(&names[1], i, "self_attn.k_proj.weight");
            const vn = try nm(&names[2], i, "self_attn.v_proj.weight");
            const on = try nm(&names[3], i, "self_attn.o_proj.weight");
            const gn = try nm(&names[4], i, "mlp.gate_proj.weight");
            const un = try nm(&names[5], i, "mlp.up_proj.weight");
            const dn = try nm(&names[6], i, "mlp.down_proj.weight");
            const in_n = try nm(&names[7], i, "input_layernorm.weight");
            const post_n = try nm(&names[8], i, "post_attention_layernorm.weight");
            const q_n = try nm(&names[9], i, "self_attn.q_norm.weight");
            const k_n = try nm(&names[10], i, "self_attn.k_norm.weight");

            w.layers[i] = .{
                .in_norm = try loadNormVec(&L, gpa, in_n, h, !c.gemma_norm),
                .post_norm = try loadNormVec(&L, gpa, post_n, h, !c.gemma_norm),
                .q_norm = try loadNormVec(&L, gpa, q_n, D, !c.gemma_norm),
                .k_norm = try loadNormVec(&L, gpa, k_n, D, !c.gemma_norm),
                .qkv = try loadBf16Lane(&L, gpa, &.{
                    .{ .name = qn, .rows = .{ q_lo, q_hi }, .dims = .{ q_full, h } },
                    .{ .name = kn, .rows = .{ kv_lo, kv_hi }, .dims = .{ kv_full, h } },
                    .{ .name = vn, .rows = .{ kv_lo, kv_hi }, .dims = .{ kv_full, h } },
                }),
                .kv = try loadBf16Lane(&L, gpa, &.{
                    .{ .name = kn, .rows = .{ kv_lo, kv_hi }, .dims = .{ kv_full, h } },
                    .{ .name = vn, .rows = .{ kv_lo, kv_hi }, .dims = .{ kv_full, h } },
                }),
                .o = try loadBf16Lane(&L, gpa, &.{.{ .name = on, .cols = .{ q_lo, q_hi }, .dims = .{ h, q_full } }}),
                .mlp = .{
                    .gu = try loadBf16Lane(&L, gpa, &.{
                        .{ .name = gn, .rows = .{ i_lo, i_hi }, .dims = .{ inter_full, h } },
                        .{ .name = un, .rows = .{ i_lo, i_hi }, .dims = .{ inter_full, h } },
                    }),
                    .down = try loadBf16Lane(&L, gpa, &.{.{ .name = dn, .cols = .{ i_lo, i_hi }, .dims = .{ h, inter_full } }}),
                },
            };
        }
        // lm_head.weight is bit-identical to target MiniMax-M3 language_model.lm_head.weight; validate shape and reuse f.w.head to save 2.29 GiB VRAM.
        if (ck.has("lm_head.weight")) {
            const t = try ck.get("lm_head.weight");
            if (t.rank != 2 or t.dim(0) != tc.vocab or t.dim(1) != h) return error.UnexpectedMiniMaxTensor;
        }
        try ck.skip("lm_head");
        try ck.skip("confidence_head");
        std.log.info("minimax_m3: loaded Qwen3DSparkModel ({d}L, {d}Q/{d}KV, {d} taps, block={d}, swa={d}, shared lm_head)", .{
            c.layers, c.heads, c.kv_heads, c.taps_count, c.block, c.window,
        });
    } else {
        {
            const fc = try L.expect(legacy_prefix ++ "fc.weight", .{}, .bf16, &.{ h, taps_in });
            const all: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, fc.bytes));
            const part = try gpa.alloc(u16, h * cut);
            defer gpa.free(part);
            for (0..h) |r| @memcpy(part[r * cut ..][0..cut], all[r * taps_in + klo ..][0..cut]);
            const tiles = try gpa.alloc(u16, cuda.mxfp8.padded(h) * cut);
            defer gpa.free(tiles);
            cuda.qmmf.packBf16(tiles, part, h, cut);
            w.fc = cuda.modelopt.bf16Weight(try L.put(std.mem.sliceAsBytes(tiles)), h, cut);
        }
        w.hidden_norm = try L.put((try L.expect(legacy_prefix ++ "hidden_norm.weight", .{}, .bf16, &.{h})).bytes);
        w.final_norm = try L.put((try L.expect(legacy_prefix ++ "final_norm.weight", .{}, .bf16, &.{h})).bytes);
        w.w1 = try L.put((try L.expect(legacy_prefix ++ "markov_head.markov_w1.weight", .{}, .bf16, &.{ tc.vocab, c.rank })).bytes);
        const w2 = try L.expect(legacy_prefix ++ "markov_head.markov_w2.weight", .{}, .bf16, &.{ tc.vocab, c.rank });
        w.w2 = try L.put(w2.bytes[s.vocab.lo * c.rank * 2 .. s.vocab.hi * c.rank * 2]);
        const q = s.queries(tc);
        for (0..c.layers) |i| {
            var names: [8][160]u8 = undefined;
            const nm = struct {
                fn of(buf: *[160]u8, li: usize, comptime rel: []const u8) ![]const u8 {
                    return std.fmt.bufPrint(buf, legacy_prefix ++ "layers.{d}.decoder_layer." ++ rel, .{li});
                }
            }.of;
            const qn = try nm(&names[0], i, "self_attn.q_proj");
            const kn = try nm(&names[1], i, "self_attn.k_proj");
            const vn = try nm(&names[2], i, "self_attn.v_proj");
            const on = try nm(&names[3], i, "self_attn.o_proj");
            const gn = try nm(&names[4], i, "mlp.gate_proj");
            const un = try nm(&names[5], i, "mlp.up_proj");
            const dn = try nm(&names[6], i, "mlp.down_proj");
            const kv_rows = [2]usize{ s.kv.lo * D, s.kv.hi * D };
            const qd = [2]usize{ tc.heads * D, h };
            const kvd = [2]usize{ tc.kv_heads * D, h };
            const di: usize = tc.dense_intermediate;
            w.layers[i] = .{
                .in_norm = try L.put((try L.expect(legacy_prefix ++ "layers.{d}.decoder_layer.input_layernorm.weight", .{i}, .bf16, &.{h})).bytes),
                .post_norm = try L.put((try L.expect(legacy_prefix ++ "layers.{d}.decoder_layer.post_attention_layernorm.weight", .{i}, .bf16, &.{h})).bytes),
                .q_norm = try L.put((try L.expect(legacy_prefix ++ "layers.{d}.decoder_layer.self_attn.q_norm.weight", .{i}, .bf16, &.{D})).bytes),
                .k_norm = try L.put((try L.expect(legacy_prefix ++ "layers.{d}.decoder_layer.self_attn.k_norm.weight", .{i}, .bf16, &.{D})).bytes),
                .qkv = try L.mx(&.{ .{ .name = qn, .rows = .{ q.lo * D, q.hi * D }, .dims = qd }, .{ .name = kn, .rows = kv_rows, .dims = kvd }, .{ .name = vn, .rows = kv_rows, .dims = kvd } }),
                .kv = try L.mx(&.{ .{ .name = kn, .rows = kv_rows, .dims = kvd }, .{ .name = vn, .rows = kv_rows, .dims = kvd } }),
                .o = try L.mx(&.{.{ .name = on, .cols = .{ q.lo * D, q.hi * D }, .dims = .{ h, tc.heads * D } }}),
                .mlp = .{
                    .gu = try L.mx(&.{ .{ .name = gn, .rows = .{ s.dense.lo, s.dense.hi }, .dims = .{ di, h } }, .{ .name = un, .rows = .{ s.dense.lo, s.dense.hi }, .dims = .{ di, h } } }),
                    .down = try L.mx(&.{.{ .name = dn, .cols = .{ s.dense.lo, s.dense.hi }, .dims = .{ h, di } }}),
                },
            };
        }
        try ck.skip(legacy_prefix ++ "confidence_head");
    }
    try tools.stream.synchronize();
    return w;
}

/// The target layers' tap slots: each tapped layer's index among `c.taps[0..c.taps_count]`, else -1 (Forward.tap_at).
pub fn tapAt(c: *const Config, layers: usize, out: []i32) void {
    for (out[0..layers]) |*x| x.* = -1;
    for (c.taps[0..c.taps_count], 0..) |t, i| if (t < layers) {
        out[t] = @intCast(i);
    };
}

/// A rank's (value, id) in the picks' gather, padded so two ranks' gathers can go by RoCE writes (16-byte rows).
const pick_stride = 16;
/// Blocks a pass may hold: as many as a decode window's rows take (`perPass`).
const max_blocks = state.window_rows;
/// One block's picks: up to 8 ranks' (value, id), then its walk i32 [17]; 256 keeps the gathers 16-byte aligned.
const pick_set = 256;
comptime {
    std.debug.assert(8 * pick_stride + 17 * 4 <= pick_set);
}

/// One stream's block: its caches, anchor at `p`, context absorbed from `from`; `out.len` drafts.
pub const Block = struct { caches: *const Caches, anchor: u32, p: usize, from: usize, out: []u32 };

/// Runs the drafter's steps on one rank's forward machinery (`f.b` holds at least `rows` rows).
pub const Drafter = struct {
    w: Weights,
    picks: cuda.DeviceBuffer, // per block (pick_set): every rank's (value, id) at pick_stride bytes, then the walk
    scores: cuda.DeviceBuffer, // fp32 [this rank's vocabulary]: one row's Markov scores
    zero: cuda.DeviceBuffer, // fp32 [prompt rows][hidden] zeros: the residual a context row's norm adds to

    pub fn init(d: *const cuda.Driver, w: Weights, world: usize, vocab_share: usize, hidden: usize) !Drafter {
        if (world > 8) return error.TooManyRanks;
        var picks = try cuda.DeviceBuffer.alloc(d, max_blocks * pick_set);
        errdefer picks.free();
        var scores = try cuda.DeviceBuffer.alloc(d, vocab_share * 4);
        errdefer scores.free();
        const zero = try cuda.DeviceBuffer.alloc(d, state.prompt_rows * hidden * 4);
        return .{ .w = w, .picks = picks, .scores = scores, .zero = zero };
    }

    pub fn deinit(dr: *Drafter) void {
        dr.zero.free();
        dr.scores.free();
        dr.picks.free();
    }

    /// Context rows at p0.. from their taps: fc's rank share summed and normed, then each layer's keys and values.
    pub fn absorb(dr: *Drafter, f: *const fw.Forward, caches: *const Caches, taps: u64, rows: usize, p0: usize) !void {
        const c = &f.w.config;
        const dc = &dr.w.c;
        const s = f.w.share;
        const b = f.b;
        const h: usize = c.hidden;
        const taps_in = @as(usize, dc.taps_count) * h;
        const cut = taps_in / s.world;
        if (rows == 0 or rows > b.rows) return error.BadWindow;
        try f.mx(dr.w.fc, taps + s.rank * cut * 2, taps_in, rows, f.slot(rows, 1), .f32);
        try f.gather(rows, 1);
        try f.d.check(f.d.api.cuMemsetD8Async(dr.zero.ptr, 0, rows * h * 4, f.stream.handle), "cuMemsetD8Async");
        try kern.addNorm(&f.m.k, f.stream, dr.zero.ptr, b.gathered, s.world, 1, 1.0, dr.w.hidden_norm, b.x, rows, h, dc.eps);
        const hk: usize = dc.kv_heads / s.world;
        const D: usize = dc.head_dim;
        for (dr.w.layers[0..dc.layers], 0..) |l, i| {
            try f.mx(l.kv, b.x, h, rows, b.qkv, .bf16);
            const kv = kern.stacked(b.qkv, 2 * hk * D, 0, hk, D);
            try kern.prep(&f.m.k, f.stream, .{ .xq = kv[0], .xk = kv[1], .xv = kv[2], .xi = kv[3], .qw = 0, .kw = l.k_norm, .iqw = 0, .ikw = 0, .q = 0, .iq = 0, .kc = caches.keys(i), .vc = caches.values(i), .ik = 0, .rows = rows, .pos = p0, .hq = 0, .hk = hk, .hi = 0, .rotary = dc.rotary, .eps = dc.eps, .theta = dc.theta });
        }
    }

    /// A block at anchor position `p` (its context absorbed below p): `n` greedy drafts into `out`, every rank alike.
    pub fn block(dr: *Drafter, f: *const fw.Forward, caches: *const Caches, anchor: u32, p: usize, from: usize, n: usize, out: []u32) !void {
        try dr.blocks(f, &.{.{ .caches = caches, .anchor = anchor, .p = p, .from = from, .out = out[0..n] }});
    }

    /// Blocks one pass holds: the decode window's rows over a block's.
    pub fn perPass(dr: *const Drafter) usize {
        return state.window_rows / dr.w.c.block;
    }

    /// Several streams' blocks in one pass: rows stacked through the linears (weights read once), attention per stream.
    pub fn blocks(dr: *Drafter, f: *const fw.Forward, items: []const Block) !void {
        const c = &f.w.config;
        const dc = &dr.w.c;
        const s = f.w.share;
        const b = f.b;
        const h: usize = c.hidden;
        const D: usize = dc.head_dim;
        const T: usize = dc.block;
        const R = items.len * T;
        if (items.len == 0 or items.len > dr.perPass() or R > b.rows) return error.BadDraft;
        var ids: [state.window_rows]i32 = undefined; // R <= window_rows: perPass
        for (items, 0..) |it, k| {
            if (it.out.len > T or it.p + T > it.caches.capacity) return error.BadDraft;
            ids[k * T] = @intCast(it.anchor);
            for (1..T) |j| ids[k * T + j] = @intCast(dc.noise);
        }
        try cuda.copy_source.enqueue(f.d, b.ids, std.mem.sliceAsBytes(ids[0..R]), f.stream);
        try kern.embed(&f.m.k, f.stream, b.ids, f.w.embed, b.resid, R, h);
        const hq: usize = dc.heads / s.world;
        const hk: usize = dc.kv_heads / s.world;
        const inter_share: usize = dc.intermediate / s.world;
        const stride = (hq + 2 * hk) * D;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        const L = dr.w.layers[0..dc.layers];
        try kern.norm(&f.m.k, f.stream, b.resid, L[0].in_norm, b.x, R, h, dc.eps);
        for (L, 0..) |l, i| {
            try f.mx(l.qkv, b.x, h, R, b.qkv, .bf16);
            for (items, 0..) |it, k| {
                const lo = @max((it.p + 1) -| dc.window, it.from); // the anchor's window, as absorbed
                const q = b.q + k * T * hq * D * 2;
                const o_ptr = b.o + k * T * hq * D * 2;
                const in = kern.stacked(b.qkv + k * T * stride * 2, stride, hq, hk, D);
                try kern.prep(&f.m.k, f.stream, .{ .xq = in[0], .xk = in[1], .xv = in[2], .xi = in[3], .qw = l.q_norm, .kw = l.k_norm, .iqw = 0, .ikw = 0, .q = q, .iq = 0, .kc = it.caches.keys(i), .vc = it.caches.values(i), .ik = 0, .rows = T, .pos = it.p, .hq = hq, .hk = hk, .hi = 0, .rotary = dc.rotary, .eps = dc.eps, .theta = dc.theta });
                if (hq == 16 * hk) {
                    try kern.attnWindow(&f.m.k, f.stream, q, it.caches.keys(i), it.caches.values(i), o_ptr, T, hq, hk, lo, it.p + T - 1, scale);
                } else {
                    try afd_h.dsparkAttn(f.m.dspark_attn, f.stream, q, it.caches.keys(i), it.caches.values(i), o_ptr, T, hq, hk, lo, it.p + T - 1, scale);
                }
            }
            try f.mx(l.o, b.o, hq * D, R, f.slot(R, 1), .f32);
            try f.gather(R, 1);
            try kern.addNorm(&f.m.k, f.stream, b.resid, b.gathered, s.world, 1, 1.0, l.post_norm, b.x, R, h, dc.eps);
            if (dc.use_silu) {
                try f.mlpMxSilu(l.mlp, inter_share, R, f.slot(R, 1), .f32);
            } else {
                try f.mlpMx(l.mlp, inter_share, R, f.slot(R, 1), .f32);
            }
            try f.gather(R, 1);
            const next = if (i + 1 < L.len) L[i + 1].in_norm else dr.w.final_norm;
            try kern.addNorm(&f.m.k, f.stream, b.resid, b.gathered, s.world, 1, 1.0, next, b.x, R, h, dc.eps);
        }
        try f.x3(f.w.head, b.x, R, b.logits, .bf16);
        // each walk on the device: row j's pick biased by the one before (walk[0] the anchor), ranks' best gathered
        const nv = s.vocab.len();
        for (items, 0..) |it, k| {
            const base = dr.picks.ptr + k * pick_set;
            const walk = base + s.world * pick_stride;
            const head = [1]i32{@intCast(it.anchor)};
            try cuda.copy_source.enqueue(f.d, walk, std.mem.sliceAsBytes(&head), f.stream);
            for (0..it.out.len) |j| {
                try kern.markov(&f.m.k, f.stream, b.logits + (k * T + j) * nv * 2, dr.w.w2, dr.w.w1, walk + j * 4, dr.scores.ptr, nv);
                const mine = base + s.rank * pick_stride;
                try kern.top1f(&f.m.k, f.stream, dr.scores.ptr, nv, s.vocab.lo, mine, mine + 4);
                switch (f.exchange) {
                    .local => {},
                    .nccl => |x| if (x.group) |g| try g.allGather(f.stream, mine, base, pick_stride) else try x.lib.check(x.lib.api.ncclAllGather(mine, base, pick_stride, .u8, x.comm, f.stream.handle), "ncclAllGather"),
                }
                try kern.pickMerge(&f.m.k, f.stream, base, s.world, pick_stride, walk, j);
            }
        }
        try f.stream.synchronize();
        switch (f.exchange) {
            .local => {},
            .nccl => |x| if (x.group) |g| try g.check(),
        }
        for (items, 0..) |it, k| {
            var got: [17]i32 = undefined;
            const n = it.out.len;
            try cuda.DeviceBuffer.download(.{ .d = f.d, .ptr = dr.picks.ptr + k * pick_set + s.world * pick_stride, .len = (n + 1) * 4 }, 0, std.mem.sliceAsBytes(got[0 .. n + 1]));
            for (it.out, got[1 .. n + 1]) |*o, g| o.* = @intCast(g);
        }
    }
};

test "tap slots and Qwen3DSparkModel config parsing" {
    const tc = cfg.Config{};
    const qwen_json =
        \\{
        \\  "architectures": ["Qwen3DSparkModel"],
        \\  "model_type": "qwen3",
        \\  "block_size": 8,
        \\  "dflash_config": {
        \\    "mask_token_id": 200063,
        \\    "target_layer_ids": [1, 12, 23, 35, 46, 57],
        \\    "swa_window_size": 1024,
        \\    "markov_rank": 256
        \\  },
        \\  "hidden_size": 6144,
        \\  "num_hidden_layers": 6,
        \\  "num_attention_heads": 32,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "intermediate_size": 12288,
        \\  "rms_norm_eps": 1e-6,
        \\  "vocab_size": 200064,
        \\  "rope_theta": 5000000
        \\}
    ;
    const c = try Config.parseJson(std.testing.allocator, qwen_json, &tc);
    try std.testing.expect(c.is_qwen3);
    try std.testing.expect(c.use_silu);
    try std.testing.expect(!c.gemma_norm);
    try std.testing.expectEqual(@as(u32, 6), c.layers);
    try std.testing.expectEqual(@as(u32, 6), c.taps_count);
    try std.testing.expectEqual(@as(u32, 8), c.block);
    try std.testing.expectEqual(@as(u32, 32), c.heads);
    try std.testing.expectEqual(@as(u32, 8), c.kv_heads);
    try std.testing.expectEqual(@as(u32, 128), c.rotary);
    var at: [60]i32 = undefined;
    tapAt(&c, 60, &at);
    try std.testing.expectEqual(@as(i32, 0), at[1]);
    try std.testing.expectEqual(@as(i32, 5), at[57]);
    try std.testing.expectEqual(@as(i32, -1), at[3]);

    // Legacy 5L MXFP8 MiniMax-M3.1-Flash DSpark config remains supported and defaults cleanly.
    const legacy_json =
        \\{
        \\  "dspark_block_size": 7,
        \\  "dspark_noise_token_id": 200058,
        \\  "dspark_markov_rank": 256,
        \\  "dspark_target_layer_ids": [3, 17, 31, 45, 59],
        \\  "text_config": { "sliding_window": 4096, "num_hidden_layers": 5 }
        \\}
    ;
    const lc = try Config.parseJson(std.testing.allocator, legacy_json, &tc);
    try std.testing.expect(!lc.is_qwen3);
    try std.testing.expect(!lc.use_silu);
    try std.testing.expect(lc.gemma_norm);
    try std.testing.expectEqual(@as(u32, 5), lc.layers);
    try std.testing.expectEqual(@as(u32, 7), lc.block);
    try std.testing.expectEqual(@as(u32, 4096), lc.window);
    tapAt(&lc, 60, &at);
    try std.testing.expectEqual(@as(i32, 0), at[3]);
    try std.testing.expectEqual(@as(i32, 4), at[59]);
    try std.testing.expectEqual(@as(i32, -1), at[1]);

    // Out-of-bounds drafter configs must fail closed before touching shared target scratch buffers.
    const bad_heads =
        \\{"dflash_config":{"mask_token_id":200063,"target_layer_ids":[1,12]},"num_hidden_layers":6,"num_attention_heads":128,"num_key_value_heads":8,"head_dim":128,"intermediate_size":12288,"hidden_size":6144,"vocab_size":200064}
    ;
    try std.testing.expectError(error.BadDSparkConfig, Config.parseJson(std.testing.allocator, bad_heads, &tc));
    const bad_inter =
        \\{"dflash_config":{"mask_token_id":200063,"target_layer_ids":[1,12]},"num_hidden_layers":6,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":24576,"hidden_size":6144,"vocab_size":200064}
    ;
    try std.testing.expectError(error.BadDSparkConfig, Config.parseJson(std.testing.allocator, bad_inter, &tc));
    const bad_tap =
        \\{"dflash_config":{"mask_token_id":200063,"target_layer_ids":[1,60]},"num_hidden_layers":6,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":12288,"hidden_size":6144,"vocab_size":200064}
    ;
    try std.testing.expectError(error.BadDSparkConfig, Config.parseJson(std.testing.allocator, bad_tap, &tc));
    const bad_noise =
        \\{"dflash_config":{"mask_token_id":200064,"target_layer_ids":[1,12]},"num_hidden_layers":6,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":12288,"hidden_size":6144,"vocab_size":200064}
    ;
    try std.testing.expectError(error.BadDSparkConfig, Config.parseJson(std.testing.allocator, bad_noise, &tc));
}
