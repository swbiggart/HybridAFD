// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Inkling 2 (Mini 3L & Small 5L) DSpark checkpoint weights and committed per-stream caches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const wts = @import("loop_weights.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Lane = cuda.qmmf.Weight;

pub const hidden = 2304;
pub const query = 3072;
pub const kv = 1024;
pub const inter = 9216;
pub const rank = 256;
pub const markov_vocab = 201024;
/// The block's rows: the pending token, then seven masks; each mask row drafts one step.
pub const rows = 8;
pub const depth = rows - 1;
/// Context rows one absorb launch set takes.
pub const absorb_rows = 64;
pub const taps = [_]u32{ 5, 23, 41, 48 };
/// The local rings retain the last 1,024 committed keys plus eight transient draft keys.
pub const local_ring = 1024 + rows;
pub const max_layers = 8;
pub const max_taps = 16;

/// Runtime geometry for either Inkling-2-Mini (3L, H=2304, 4 taps) or Inkling-2-Small (5L, H=4608, 8 taps).
pub const Spec = struct {
    layers: usize,
    hidden: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    window: u32,
    taps_n: usize,
    taps: [max_taps]u32,
    local: [max_layers]bool,
    global_layer: usize,

    pub fn queryWidth(s: Spec) usize {
        return s.q_heads * s.head_dim;
    }

    pub fn kvWidth(s: Spec) usize {
        return s.kv_heads * s.head_dim;
    }

    pub fn fuseRows(s: Spec) usize {
        return s.layers + 1;
    }

    pub fn tapSlice(s: *const Spec) []const u32 {
        return s.taps[0..s.taps_n];
    }

    pub fn fromMtp(text_hidden: usize, mtp: config.Mtp) !Spec {
        if (mtp.layers == 0 or mtp.layers > max_layers or
            mtp.taps_n == 0 or mtp.taps_n > max_taps or
            mtp.head_dim != 128 or mtp.block != rows or mtp.rank != rank or
            mtp.window != 1024 or mtp.rope_theta != 1e6 or
            mtp.kv_heads == 0 or mtp.q_heads == 0 or mtp.q_heads % mtp.kv_heads != 0 or
            (mtp.q_heads / mtp.kv_heads) * rows > 48)
        {
            return error.UnsupportedDSparkConfig;
        }
        var global_layer: ?usize = null;
        for (0..mtp.layers) |i| {
            if (!mtp.local[i]) {
                if (global_layer == null) global_layer = i;
            }
        }
        var sp: Spec = .{
            .layers = mtp.layers,
            .hidden = text_hidden,
            .q_heads = mtp.q_heads,
            .kv_heads = mtp.kv_heads,
            .head_dim = mtp.head_dim,
            .inter = mtp.inter,
            .window = mtp.window,
            .taps_n = mtp.taps_n,
            .taps = mtp.taps,
            .local = mtp.local,
            .global_layer = global_layer orelse return error.UnsupportedDSparkConfig,
        };
        _ = &sp;
        return sp;
    }
};

/// The global ring retains `capacity` committed keys plus eight transient draft keys.
pub fn globalRing(capacity: u32) u32 {
    return capacity + rows;
}

pub const Proj = struct { qkv: Lane, ctx_kv: Lane, o: Lane, gu: Lane, down: Lane };
const Norms = struct { input: u64, post: u64, q: u64, k: u64, k_ctx: u64 };

pub const Weights = struct {
    spec: Spec,
    proj: [max_layers]Proj,
    norms: [max_layers]Norms,
    alpha: u64, // fp32 softmax of the checkpoint's [layers+1][taps_n] fuse_weight
    dflare: u64, // bf16 [layers+1][H]: the layers' then the Markov head's
    mask: u64,
    norm: u64,
    hidden_w: u64, // bf16 [H][R]
    hidden_b: u64,
    markov: u64, // bf16 [201024][R]
    rnn: u64, // bf16 [3*R][2*H + 2*R]
    rnn_b: u64,
    unembed: Lane, // packed BF16 copy of the target's output table
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(gpa);
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: *core.checkpoint.Checkpoint,
    w: *Weights,

    fn tensor(l: Loader, name: []const u8, dims: []const usize) !core.checkpoint.Tensor {
        const t = l.ck.get(name) catch |e| {
            std.log.err("inkling2 dspark: mtp.safetensors has no {s}", .{name});
            return e;
        };
        if (t.dtype != .bf16 or t.rank != dims.len) return error.DSparkTensorShape;
        for (dims, 0..) |n, i| if (t.dim(i) != n) return error.DSparkTensorShape;
        return t;
    }

    fn upload(l: Loader, bytes: []const u8) !u64 {
        var b = try DeviceBuffer.fromHost(l.d, bytes);
        errdefer b.free();
        try l.w.buffers.append(l.gpa, b);
        return b.ptr;
    }

    fn raw(l: Loader, name: []const u8, dims: []const usize) !u64 {
        return l.upload((try l.tensor(name, dims)).bytes);
    }

    const Piece = struct { suffix: []const u8, rows: usize };

    /// Join checkpoint projections before packing so the drafter projects all streams in one GEMM.
    fn joined(l: Loader, layer: usize, pieces: []const Piece, k: usize) !Lane {
        var n: usize = 0;
        for (pieces) |piece| n += piece.rows;
        const src = try l.gpa.alloc(u16, n * k);
        defer l.gpa.free(src);
        var at: usize = 0;
        for (pieces) |piece| {
            var name: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&name, "layers.{d}.{s}", .{ layer, piece.suffix });
            const t = try l.tensor(key, &.{ piece.rows, k });
            @memcpy(std.mem.sliceAsBytes(src[at..][0 .. piece.rows * k]), t.bytes);
            at += piece.rows * k;
        }
        const dest = try l.gpa.alloc(u16, cuda.modelopt.padded(n) * k);
        defer l.gpa.free(dest);
        cuda.qmmf.packBf16(dest, src, n, k);
        return cuda.modelopt.bf16Weight(try l.upload(std.mem.sliceAsBytes(dest)), n, k);
    }
};

/// Load mtp.safetensors and a packed target unembedding for the shared BF16 matmul lane.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, target_dir: []const u8, dir: []const u8, vocab: usize, valid: usize, spec: Spec) !Weights {
    var ck: core.checkpoint.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    ck.add(dir, "mtp.safetensors") catch |e| {
        std.log.err("inkling2 dspark: no mtp.safetensors in {s}", .{dir});
        return e;
    };
    const h = spec.hidden;
    const q = spec.queryWidth();
    const kvw = spec.kvWidth();
    const inter_w = spec.inter;
    const n_layers = spec.layers;
    const n_taps = spec.taps_n;
    const n_fuse = spec.fuseRows();

    var w: Weights = undefined;
    w.spec = spec;
    w.buffers = .empty;
    errdefer w.deinit(gpa);
    const l: Loader = .{ .gpa = gpa, .d = d, .ck = &ck, .w = &w };
    const dflare = try gpa.alloc(u16, n_fuse * h);
    defer gpa.free(dflare);
    for (0..n_layers) |i| {
        var b: [96]u8 = undefined;
        const n = struct {
            fn at(buf: []u8, layer: usize, s: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, s });
            }
        }.at;
        w.proj[i] = .{
            .qkv = try l.joined(i, &.{
                .{ .suffix = "self_attn.q_proj.weight", .rows = q },
                .{ .suffix = "self_attn.k_proj.weight", .rows = kvw },
                .{ .suffix = "self_attn.v_proj.weight", .rows = kvw },
            }, h),
            .ctx_kv = try l.joined(i, &.{
                .{ .suffix = "self_attn.k_proj_ctx.weight", .rows = kvw },
                .{ .suffix = "self_attn.v_proj_ctx.weight", .rows = kvw },
            }, h),
            .o = try l.joined(i, &.{.{ .suffix = "self_attn.o_proj.weight", .rows = h }}, q),
            .gu = try l.joined(i, &.{
                .{ .suffix = "mlp.gate_proj.weight", .rows = inter_w },
                .{ .suffix = "mlp.up_proj.weight", .rows = inter_w },
            }, h),
            .down = try l.joined(i, &.{.{ .suffix = "mlp.down_proj.weight", .rows = h }}, inter_w),
        };
        w.norms[i] = .{
            .input = try l.raw(try n(&b, i, "input_layernorm.weight"), &.{h}),
            .post = try l.raw(try n(&b, i, "post_attention_layernorm.weight"), &.{h}),
            .q = try l.raw(try n(&b, i, "self_attn.q_norm.weight"), &.{spec.head_dim}),
            .k = try l.raw(try n(&b, i, "self_attn.k_norm.weight"), &.{spec.head_dim}),
            .k_ctx = try l.raw(try n(&b, i, "self_attn.k_norm_ctx.weight"), &.{spec.head_dim}),
        };
        @memcpy(std.mem.sliceAsBytes(dflare[i * h ..][0..h]), (try l.tensor(try n(&b, i, "dflare_norm.weight"), &.{h})).bytes);
    }
    @memcpy(std.mem.sliceAsBytes(dflare[n_layers * h ..][0..h]), (try l.tensor("markov_head.dflare_norm.weight", &.{h})).bytes);
    w.dflare = try l.upload(std.mem.sliceAsBytes(dflare));
    const fuse = try l.tensor("fuse_weight", &.{ n_fuse, n_taps });
    const fuse_src: [*]align(1) const u16 = @ptrCast(fuse.bytes.ptr);
    const alpha = try gpa.alloc(f32, n_fuse * n_taps);
    defer gpa.free(alpha);
    for (0..n_fuse) |f| {
        var peak: f32 = -std.math.inf(f32);
        for (0..n_taps) |j| {
            const v: f32 = @bitCast(@as(u32, fuse_src[f * n_taps + j]) << 16);
            peak = @max(peak, v);
            alpha[f * n_taps + j] = v;
        }
        var sum: f32 = 0;
        for (0..n_taps) |j| {
            alpha[f * n_taps + j] = @exp(alpha[f * n_taps + j] - peak);
            sum += alpha[f * n_taps + j];
        }
        for (0..n_taps) |j| alpha[f * n_taps + j] /= sum;
    }
    w.alpha = try l.upload(std.mem.sliceAsBytes(alpha));
    w.mask = try l.raw("mask_embed", &.{h});
    w.norm = try l.raw("norm.weight", &.{h});
    w.hidden_w = try l.raw("markov_head.hidden_out.weight", &.{ h, rank });
    w.hidden_b = try l.raw("markov_head.hidden_out.bias", &.{h});
    w.markov = try l.raw("markov_head.markov_w1.weight", &.{ markov_vocab, rank });
    w.rnn = try l.raw("markov_head.rnn_proj.weight", &.{ 3 * rank, 2 * h + 2 * rank });
    w.rnn_b = try l.raw("markov_head.rnn_proj.bias", &.{3 * rank});
    var target = try core.Checkpoint.openModelPrefixes(gpa, io, target_dir, &.{"model.llm.unembed.weight"});
    defer target.close();
    const source = try target.expect("model.llm.unembed.weight", .bf16, &.{ vocab, h });
    if (valid == 0 or valid > vocab) return error.UnsupportedDSparkVocab;
    var aligned: ?[]u16 = null;
    defer if (aligned) |buf| gpa.free(buf);
    const src: []const u16 = if (@intFromPtr(source.bytes.ptr) % @alignOf(u16) == 0)
        @as([*]const u16, @ptrCast(@alignCast(source.bytes.ptr)))[0 .. valid * h]
    else blk: {
        const buf = try gpa.alloc(u16, valid * h);
        @memcpy(std.mem.sliceAsBytes(buf), source.bytes[0 .. valid * h * 2]);
        aligned = buf;
        break :blk buf;
    };
    const table = try gpa.alloc(u16, cuda.modelopt.padded(valid) * h);
    defer gpa.free(table);
    cuda.qmmf.packBf16(table, src, valid, h);
    w.unembed = cuda.modelopt.bf16Weight(try l.upload(std.mem.sliceAsBytes(table)), valid, h);
    return w;
}

pub const Kernels = @import("dspark_ops.zig").Kernels;

/// One stream's committed context: each layer's K/V ring, the newest fused Markov feature, and its span.
pub const Context = struct {
    layers: usize,
    k: [max_layers]DeviceBuffer,
    v: [max_layers]DeviceBuffer,
    rings: [max_layers]u32,
    limit: u32,
    newest: DeviceBuffer,
    from: u64 = 0,
    end: u64 = 0,

    /// `capacity`: the global layer's longest committed context; global layer rings add `rows` transient slots.
    pub fn init(d: *const cuda.Driver, spec: Spec, capacity: u32) !Context {
        if (capacity == 0 or capacity > std.math.maxInt(u32) - rows) return error.DSparkContextFull;
        var c: Context = .{
            .layers = spec.layers,
            .k = undefined,
            .v = undefined,
            .rings = @splat(0),
            .limit = capacity,
            .newest = undefined,
        };
        for (0..spec.layers) |i| {
            c.rings[i] = if (spec.local[i]) local_ring else globalRing(capacity);
        }
        const kvw = spec.kvWidth();
        var made: usize = 0;
        errdefer for (0..made) |i| {
            c.k[i].free();
            c.v[i].free();
        };
        for (0..spec.layers) |i| {
            c.k[i] = try DeviceBuffer.alloc(d, @as(usize, c.rings[i]) * kvw * 2);
            c.v[i] = DeviceBuffer.alloc(d, @as(usize, c.rings[i]) * kvw * 2) catch |e| {
                c.k[i].free();
                return e;
            };
            made += 1;
        }
        c.newest = try DeviceBuffer.alloc(d, spec.hidden * 2);
        return c;
    }

    pub fn deinit(c: *Context) void {
        c.newest.free();
        for (0..c.layers) |i| {
            c.k[i].free();
            c.v[i].free();
        }
    }

    pub const Span = struct { from: u64, end: u64 };

    /// Reject overlap and overflow before device work; a gap restarts the committed span.
    pub fn admit(c: *const Context, start: u64, n: usize) !Span {
        if (start < c.end) return error.DraftContextGap;
        const from = if (start > c.end) start else c.from;
        if (start + n - from > c.limit) return error.DSparkContextFull;
        return .{ .from = from, .end = start + n };
    }
};

/// The target's embedding and unembedding remain the plain server's exact weights.
pub const Target = struct { w: *const wts.Weights, lane: *const cuda.qmmf.Lane, unembed: Lane };
pub const Head = @import("dspark_head.zig").Head;
