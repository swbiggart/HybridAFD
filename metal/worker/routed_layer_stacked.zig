// SPDX-License-Identifier: Apache-2.0
//! Stacked-Expert Layer Loaders (Softcap NVFP4/MXFP8 & Normalized MXFP4) for `RoutedLayer`.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pkg = @import("dsv41_metal");
const tuning_loader = @import("../tuning_loader.zig");
const ep_rdma = @import("../ep_rdma.zig");
const common_stats = @import("../common/stats.zig");
const pso_spec = @import("../common/pso_spec.zig");
const rl = @import("routed_layer.zig");

const Allocator = std.mem.Allocator;
const Pack = host.pack.Pack;
const mapped = pkg.mapped;
const RuntimeModelDims = tuning_loader.RuntimeModelDims;
const EpPartition = ep_rdma.EpPartition;
const Fp4ExpertPtrs = pso_spec.Fp4ExpertPtrs;
const align256 = common_stats.align256;
const RoutedLayer = rl.RoutedLayer;
const Fp4Mode = rl.Fp4Mode;

pub fn readF32Slice(a: Allocator, io: std.Io, pack: *const Pack, map: ?*mapped.Map, info: host.pack.Info, count: usize) ![]f32 {
    const need_bytes = count * @sizeOf(f32);
    if (info.nbytes != need_bytes) return error.InvalidScaleTensor;
    const out = try a.alloc(f32, count);
    errdefer a.free(out);
    const dst_bytes = std.mem.sliceAsBytes(out);
    if (map) |m| {
        if (try m.place(info, 1)) |pl| {
            @memcpy(dst_bytes, pl.buf.contents()[pl.off .. pl.off + need_bytes]);
            return out;
        }
    }
    var path_buf: [1024]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[info.file] });
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const got = try f.readPositionalAll(io, dst_bytes, info.start);
    if (got != dst_bytes.len) return error.UnexpectedEof;
    return out;
}

pub fn hasStackedSoftcapExperts(pack: *const Pack, layer: u32) bool {
    var name_buf: [128]u8 = undefined;
    const k = std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w13_weight", .{layer}) catch return false;
    return pack.names.get(k) != null;
}

/// Inkling-2 stacked-expert loader supporting BOTH NVFP4 (L0..39/L0..19) AND MXFP8 (L40..47/L20..23)
/// as well as EP=1 and EP=2 per-rank expert sharding.
pub fn readPositionalChunked(f: std.Io.File, io_ctx: std.Io, dst: []u8, base_off: u64) !void {
    // Darwin pread(2) returns EINVAL for single reads >= 2 GiB; stream in 256 MiB chunks.
    const max_chunk: usize = 256 * 1024 * 1024;
    var done: usize = 0;
    while (done < dst.len) {
        const step = @min(max_chunk, dst.len - done);
        const got = try f.readPositionalAll(io_ctx, dst[done .. done + step], base_off + done);
        if (got != step) return error.UnexpectedEof;
        done += step;
    }
}

pub fn loadStackedSoftcap(
    a: Allocator,
    io: std.Io,
    device: mtl.Device,
    pack: *const Pack,
    layer: u32,
    map: ?*mapped.Map,
    dims: RuntimeModelDims,
    ep: EpPartition,
) !RoutedLayer {
    var nb: [128]u8 = undefined;
    const w13_w = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w13_weight", .{layer})) orelse return error.MissingExpertTensor;
    const w13_s = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w13_weight_scale", .{layer})) orelse return error.MissingExpertTensor;
    const w2_w = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w2_weight", .{layer})) orelse return error.MissingExpertTensor;
    const w2_s = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w2_weight_scale", .{layer})) orelse return error.MissingExpertTensor;

    const E: usize = dims.experts;
    const H: usize = dims.hidden;
    const I: usize = dims.inter;
    const e_local: usize = ep.count();
    const e_offset: usize = ep.first;

    const w13_amax_opt = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w13_weight_amax", .{layer}));
    const is_mxfp8 = (w13_w.nbytes == E * 2 * I * H) or (w13_amax_opt == null);

    const w13_row_bytes: usize = if (is_mxfp8) H else (H / 2);
    const s13_row_bytes: usize = if (is_mxfp8) (H / 32) else (H / 16);
    const half_w13_bytes: usize = I * w13_row_bytes;
    const w13_e_bytes: usize = 2 * half_w13_bytes;
    const half_s13_bytes: usize = I * s13_row_bytes;
    const s13_e_bytes: usize = 2 * half_s13_bytes;
    const w2_e_bytes: usize = if (is_mxfp8) (H * I) else (H * (I / 2));
    const s2_e_bytes: usize = if (is_mxfp8) (H * (I / 32)) else (H * (I / 16));

    if (w13_w.nbytes != E * w13_e_bytes or w13_s.nbytes != E * s13_e_bytes or
        w2_w.nbytes != E * w2_e_bytes or w2_s.nbytes != E * s2_e_bytes)
    {
        std.log.err("afd_moe_worker: Inkling-2 layer {d} ({s}) byte-size mismatch (w13={d}/{d}, s13={d}/{d}, w2={d}/{d}, s2={d}/{d})", .{
            layer,
            if (is_mxfp8) "mxfp8" else "nvfp4",
            w13_w.nbytes,
            E * w13_e_bytes,
            w13_s.nbytes,
            E * s13_e_bytes,
            w2_w.nbytes,
            E * w2_e_bytes,
            w2_s.nbytes,
            E * s2_e_bytes,
        });
        return error.InvalidExpertShape;
    }

    var w13_denom: f32 = 1.0;
    var w2_denom: f32 = 1.0;
    var w13_amax: ?[]f32 = null;
    var w2_amax: ?[]f32 = null;
    defer if (w13_amax) |b| a.free(b);
    defer if (w2_amax) |b| a.free(b);

    if (!is_mxfp8) {
        const w13_amax_info = w13_amax_opt.?;
        const w13_den_info = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w13_weight_outer_scale_denominator", .{layer})) orelse return error.MissingExpertTensor;
        const w2_amax_info = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w2_weight_amax", .{layer})) orelse return error.MissingExpertTensor;
        const w2_den_info = pack.names.get(try std.fmt.bufPrint(&nb, "model.llm.layers.{d}.mlp.experts.w2_weight_outer_scale_denominator", .{layer})) orelse return error.MissingExpertTensor;

        const w13_den_slice = try readF32Slice(a, io, pack, map, w13_den_info, 1);
        defer a.free(w13_den_slice);
        const w2_den_slice = try readF32Slice(a, io, pack, map, w2_den_info, 1);
        defer a.free(w2_den_slice);
        w13_denom = w13_den_slice[0];
        w2_denom = w2_den_slice[0];
        if (!std.math.isFinite(w13_denom) or w13_denom <= 0.0 or !std.math.isFinite(w2_denom) or w2_denom <= 0.0) {
            return error.InvalidOuterScaleDenominator;
        }
        w13_amax = try readF32Slice(a, io, pack, map, w13_amax_info, E);
        w2_amax = try readF32Slice(a, io, pack, map, w2_amax_info, E);
    }

    var out: RoutedLayer = .{
        .layer = layer,
        .arena = undefined,
        .table = undefined,
        .is_mxfp8 = is_mxfp8,
    };
    const CopyItem = struct { info: host.pack.Info, off: usize, src_off: usize, len: usize };
    var copies: std.ArrayList(CopyItem) = .empty;
    defer copies.deinit(a);
    var arena_bytes: usize = 0;

    // Deinterleave w13_weight / w13_weight_scale (even rows = gate, odd rows = up) for local experts into arena.
    const w13_local_bytes = e_local * w13_e_bytes;
    const s13_local_bytes = e_local * s13_e_bytes;
    const w13_arena_off = align256(arena_bytes);
    arena_bytes = w13_arena_off + w13_local_bytes;
    const s13_arena_off = align256(arena_bytes);
    arena_bytes = s13_arena_off + s13_local_bytes;

    const PlaceSlot = struct { buf: ?mtl.Buffer, off: usize };
    const w2_infos = [2]host.pack.Info{ w2_w, w2_s };
    const w2_strides = [2]usize{ w2_e_bytes, s2_e_bytes };
    var w2_places: [2]PlaceSlot = undefined;
    for (w2_infos, 0..) |info, si| {
        const al: u32 = if (si == 0) 8 else 2;
        if (map) |m| {
            if (ep.world == 1) {
                if (try m.place(info, al)) |pl| {
                    w2_places[si] = .{ .buf = pl.buf, .off = pl.off };
                    out.addBacking(pl.buf);
                    continue;
                }
            }
        }
        const aligned = align256(arena_bytes);
        const slice_bytes = e_local * w2_strides[si];
        try copies.append(a, .{
            .info = info,
            .off = aligned,
            .src_off = info.start + e_offset * w2_strides[si],
            .len = slice_bytes,
        });
        w2_places[si] = .{ .buf = null, .off = aligned };
        arena_bytes = aligned + slice_bytes;
    }

    const arena = try device.buffer(@max(arena_bytes, 256), mtl.ResourceOptions.shared);
    errdefer arena.deinit();

    const deinterleaveRows = struct {
        fn run(dst: []u8, src: []const u8, num_e: usize, inter: usize, row_bytes: usize) void {
            const half_e = inter * row_bytes;
            const full_e = 2 * half_e;
            for (0..num_e) |ei| {
                const s_base = ei * full_e;
                const g_base = ei * full_e;
                const u_base = g_base + half_e;
                for (0..inter) |r| {
                    const src_even = s_base + (2 * r) * row_bytes;
                    const src_odd = s_base + (2 * r + 1) * row_bytes;
                    @memcpy(dst[g_base + r * row_bytes ..][0..row_bytes], src[src_even..][0..row_bytes]);
                    @memcpy(dst[u_base + r * row_bytes ..][0..row_bytes], src[src_odd..][0..row_bytes]);
                }
            }
        }
    }.run;

    const loadDeinterleaved = struct {
        fn load(
            alloc: Allocator,
            io_ctx: std.Io,
            pk: *const Pack,
            mp: ?*mapped.Map,
            info: host.pack.Info,
            dst: []u8,
            e_off: usize,
            num_e: usize,
            e_stride: usize,
            inter: usize,
            row_bytes: usize,
        ) !void {
            if (mp) |m| {
                if (try m.place(info, 1)) |pl| {
                    const src_bytes = pl.buf.contents()[pl.off + e_off * e_stride ..][0 .. num_e * e_stride];
                    deinterleaveRows(dst, src_bytes, num_e, inter, row_bytes);
                    return;
                }
            }
            const expert_buf = try alloc.alloc(u8, e_stride);
            defer alloc.free(expert_buf);
            var pbuf: [1024]u8 = undefined;
            const p = try std.fmt.bufPrint(&pbuf, "{s}/{s}", .{ pk.dir, pk.files.items[info.file] });
            const f = try std.Io.Dir.cwd().openFile(io_ctx, p, .{});
            defer f.close(io_ctx);
            const half_e = inter * row_bytes;
            for (0..num_e) |ei| {
                try readPositionalChunked(f, io_ctx, expert_buf, info.start + (e_off + ei) * e_stride);
                const g_base = ei * e_stride;
                const u_base = g_base + half_e;
                for (0..inter) |r| {
                    const src_even = (2 * r) * row_bytes;
                    const src_odd = (2 * r + 1) * row_bytes;
                    @memcpy(dst[g_base + r * row_bytes ..][0..row_bytes], expert_buf[src_even..][0..row_bytes]);
                    @memcpy(dst[u_base + r * row_bytes ..][0..row_bytes], expert_buf[src_odd..][0..row_bytes]);
                }
            }
        }
    }.load;

    try loadDeinterleaved(a, io, pack, map, w13_w, arena.contents()[w13_arena_off .. w13_arena_off + w13_local_bytes], e_offset, e_local, w13_e_bytes, I, w13_row_bytes);
    try loadDeinterleaved(a, io, pack, map, w13_s, arena.contents()[s13_arena_off .. s13_arena_off + s13_local_bytes], e_offset, e_local, s13_e_bytes, I, s13_row_bytes);

    if (copies.items.len > 0) {
        var path_buf: [1024]u8 = undefined;
        for (copies.items) |it| {
            const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[it.info.file] });
            const f = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer f.close(io);
            try readPositionalChunked(f, io, arena.contents()[it.off .. it.off + it.len], it.src_off);
        }
    }
    const table = try device.buffer(256, mtl.ResourceOptions.shared);
    errdefer table.deinit();
    const ptrs_buf = try device.buffer(e_local * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
    errdefer ptrs_buf.deinit();

    const w13_w_base = arena.gpuAddress() + w13_arena_off;
    const w13_s_base = arena.gpuAddress() + s13_arena_off;
    const w2_w_base = (w2_places[0].buf orelse arena).gpuAddress() + w2_places[0].off;
    const w2_s_base = (w2_places[1].buf orelse arena).gpuAddress() + w2_places[1].off;

    const roundBf16 = struct {
        fn f(x: f32) f32 {
            var u: u32 = @bitCast(x);
            const lsb: u32 = (u >> 16) & 1;
            u +%= 0x7FFF +% lsb;
            return @bitCast(u & 0xFFFF0000);
        }
    }.f;

    const dst_ptrs = ptrs_buf.slice(Fp4ExpertPtrs, e_local);
    for (0..e_local) |le| {
        const ge = e_offset + le;
        var s2_13: f32 = 1.0;
        var s2_2: f32 = 1.0;
        if (!is_mxfp8) {
            const a13 = w13_amax.?[ge];
            const a2 = w2_amax.?[ge];
            if (!std.math.isFinite(a13) or a13 < 0.0 or !std.math.isFinite(a2) or a2 < 0.0) {
                return error.InvalidExpertAmax;
            }
            s2_13 = roundBf16(a13) / roundBf16(w13_denom);
            s2_2 = roundBf16(a2) / roundBf16(w2_denom);
        }
        const wg_addr = w13_w_base + le * w13_e_bytes;
        const sg_addr = w13_s_base + le * s13_e_bytes;
        dst_ptrs[le] = .{
            .wg = wg_addr,
            .sg = sg_addr,
            .wu = wg_addr + half_w13_bytes,
            .su = sg_addr + half_s13_bytes,
            .wd = w2_w_base + le * w2_e_bytes,
            .sd = w2_s_base + le * s2_e_bytes,
            .s2_g = s2_13,
            .s2_u = s2_13,
            .s2_d = s2_2,
        };
    }

    out.arena = arena;
    out.table = table;
    out.ptrs = ptrs_buf;
    out.addBacking(arena);
    out.addBacking(ptrs_buf);
    return out;
}

pub fn hasStackedNormLayer(pack: *const Pack, layer: u32) bool {
    var buf: [128]u8 = undefined;
    const k = std.fmt.bufPrint(&buf, "layers.{d}.feed_forward.up_proj", .{layer}) catch return false;
    return pack.names.get(k) != null;
}

pub fn loadStackedNormFp4(
    a: Allocator,
    io: std.Io,
    device: mtl.Device,
    pack: *const Pack,
    layer: u32,
    map: ?*mapped.Map,
    dims: RuntimeModelDims,
    ep: EpPartition,
) !RoutedLayer {
    var nb: [5][128]u8 = undefined;
    const k_wu = try std.fmt.bufPrint(&nb[0], "layers.{d}.feed_forward.up_proj", .{layer});
    const k_su = try std.fmt.bufPrint(&nb[1], "layers.{d}.feed_forward.up_proj_scale", .{layer});
    const k_wd = try std.fmt.bufPrint(&nb[2], "layers.{d}.feed_forward.down_proj", .{layer});
    const k_sd = try std.fmt.bufPrint(&nb[3], "layers.{d}.feed_forward.down_proj_scale", .{layer});
    const k_en = try std.fmt.bufPrint(&nb[4], "layers.{d}.feed_forward.expert_output_norm.scale", .{layer});

    const infos = [5]host.pack.Info{
        pack.names.get(k_wu) orelse return error.MissingExpertTensor,
        pack.names.get(k_su) orelse return error.MissingExpertTensor,
        pack.names.get(k_wd) orelse return error.MissingExpertTensor,
        pack.names.get(k_sd) orelse return error.MissingExpertTensor,
        pack.names.get(k_en) orelse return error.MissingExpertTensor,
    };

    if (dims.hidden % 32 != 0 or dims.inter % 32 != 0) return error.InvalidModelDims;
    const e_local: usize = ep.count();
    const e_shard: usize = infos[0].shape[0];
    if (e_shard != dims.experts and e_shard != e_local) return error.InvalidExpertShardCount;
    const e_offset: usize = if (e_shard == e_local) 0 else ep.first;

    const wu_stride: usize = @as(usize, dims.inter) * (dims.hidden / 2);
    const su_stride: usize = @as(usize, dims.inter) * (dims.hidden / 32);
    const wd_stride: usize = @as(usize, dims.hidden) * (dims.inter / 2);
    const sd_stride: usize = @as(usize, dims.hidden) * (dims.inter / 32);
    const en_stride: usize = @as(usize, dims.hidden) * 4;
    const strides = [5]usize{ wu_stride, su_stride, wd_stride, sd_stride, en_stride };
    if (infos[4].dtype != .f32) return error.UnexpectedExpertNormDtype;
    for (infos, strides) |info, stride| {
        if (info.nbytes != e_shard * stride) return error.InvalidExpertTensorSize;
    }

    var out: RoutedLayer = .{
        .layer = layer,
        .arena = undefined,
        .table = undefined,
    };
    const CopyItem = struct { info: host.pack.Info, off: usize, src_off: usize, len: usize };
    var copies: std.ArrayList(CopyItem) = .empty;
    defer copies.deinit(a);
    var arena_bytes: usize = 0;

    const PlaceSlot = struct { buf: ?mtl.Buffer, off: usize };
    var placed: [5]PlaceSlot = undefined;
    for (infos, 0..) |info, si| {
        const al: u32 = if (si == 0 or si == 2) 8 else if (si == 4) 16 else 2;
        if (map) |m| {
            if (e_shard == e_local) {
                if (try m.place(info, al)) |pl| {
                    placed[si] = .{ .buf = pl.buf, .off = pl.off };
                    out.addBacking(pl.buf);
                    continue;
                }
            }
        }
        const aligned = align256(arena_bytes);
        const slice_bytes = e_local * strides[si];
        try copies.append(a, .{
            .info = info,
            .off = aligned,
            .src_off = info.start + e_offset * strides[si],
            .len = slice_bytes,
        });
        placed[si] = .{ .buf = null, .off = aligned };
        arena_bytes = aligned + slice_bytes;
    }

    const arena = try device.buffer(@max(arena_bytes, 256), mtl.ResourceOptions.shared);
    errdefer arena.deinit();
    if (copies.items.len > 0) {
        var path_buf: [1024]u8 = undefined;
        for (copies.items) |it| {
            const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[it.info.file] });
            const f = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer f.close(io);
            try readPositionalChunked(f, io, arena.contents()[it.off .. it.off + it.len], it.src_off);
        }
    }
    const table = try device.buffer(256, mtl.ResourceOptions.shared);
    errdefer table.deinit();
    const ptrs_buf = try device.buffer(e_local * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
    errdefer ptrs_buf.deinit();
    const dst_ptrs = ptrs_buf.slice(Fp4ExpertPtrs, e_local);

    const wu_base = (placed[0].buf orelse arena).gpuAddress() + placed[0].off;
    const su_base = (placed[1].buf orelse arena).gpuAddress() + placed[1].off;
    const wd_base = (placed[2].buf orelse arena).gpuAddress() + placed[2].off;
    const sd_base = (placed[3].buf orelse arena).gpuAddress() + placed[3].off;

    for (0..e_local) |le| {
        dst_ptrs[le] = .{
            .wg = 0,
            .sg = 0,
            .wu = wu_base + le * wu_stride,
            .su = su_base + le * su_stride,
            .wd = wd_base + le * wd_stride,
            .sd = sd_base + le * sd_stride,
            .s2_g = 1.0,
            .s2_u = 1.0,
            .s2_d = 1.0,
        };
    }

    out.arena = arena;
    out.table = table;
    out.ptrs = ptrs_buf;
    out.expert_norm = .{
        .buf = placed[4].buf orelse arena,
        .off = placed[4].off,
    };
    out.addBacking(arena);
    out.addBacking(ptrs_buf);
    return out;
}
