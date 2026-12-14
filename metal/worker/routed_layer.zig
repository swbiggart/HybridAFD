// SPDX-License-Identifier: Apache-2.0
//! Quantization-Agnostic Routed MoE Layer Weights & Loader (`MXFP4`/`NVFP4`/`FP8`/`BF16`/`MXFP8`).
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const pkg = @import("dsv41_metal");
const tuning_loader = @import("../tuning_loader.zig");
const ep_rdma = @import("../ep_rdma.zig");
const common_wire = @import("../common/wire.zig");
const common_stats = @import("../common/stats.zig");
const pso_spec = @import("../common/pso_spec.zig");
const hf_direct = @import("../common/hf_direct_loader.zig");
const stacked = @import("routed_layer_stacked.zig");

const Allocator = std.mem.Allocator;
const Config = host.config.Config;
const Pack = host.pack.Pack;
const names = host.names;
const ex = pkg.pipelines.experts;
const mapped = pkg.mapped;
const weights = pkg.weights;
const RuntimeModelDims = tuning_loader.RuntimeModelDims;
const EpPartition = ep_rdma.EpPartition;
const Fp4ExpertPtrs = pso_spec.Fp4ExpertPtrs;
const align256 = common_stats.align256;

const AFD_QUANT_MXFP4 = common_wire.AFD_QUANT_MXFP4;
const AFD_QUANT_NVFP4 = common_wire.AFD_QUANT_NVFP4;
const AFD_QUANT_FP8B128 = common_wire.AFD_QUANT_FP8B128;
const AFD_QUANT_BF16 = common_wire.AFD_QUANT_BF16;

pub const Fp4Mode = enum(u32) {
    mxfp4 = AFD_QUANT_MXFP4,
    nvfp4 = AFD_QUANT_NVFP4,
    fp8b128 = AFD_QUANT_FP8B128,
    bf16 = AFD_QUANT_BF16,

    pub fn slug(self: Fp4Mode) []const u8 {
        return switch (self) {
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
            .fp8b128 => "fp8",
            .bf16 => "bf16",
        };
    }

    pub fn codecSpec(self: Fp4Mode) pso_spec.Codec {
        return switch (self) {
            .mxfp4 => .mxfp4,
            .nvfp4 => .nvfp4,
            .fp8b128 => .fp8b128,
            .bf16 => .bf16,
        };
    }

    pub fn toDirectQuant(self: Fp4Mode) hf_direct.QuantKind {
        return switch (self) {
            .mxfp4 => .mxfp4,
            .nvfp4 => .nvfp4,
            .fp8b128 => .fp8,
            .bf16 => .bf16,
        };
    }

    pub fn preferredShape(self: Fp4Mode, dims: RuntimeModelDims) []const u8 {
        return switch (self) {
            .mxfp4 => if (dims.no_gate and dims.expert_output_rms_norm) "ergo" else "dsv41",
            .nvfp4 => if (dims.no_gate and dims.hidden <= 2048)
                "nemotron3_super"
            else if (dims.act_mode == 4)
                (if (dims.hidden >= 4096) "inkling2_small" else "moe_d2304_i1152_softcap")
            else
                "minimax_m3",
            .fp8b128 => if (dims.act_mode == 1) (if (dims.topk >= 16) "hy4_flash" else "glm53_flash") else "qwen4_35b",
            .bf16 => "qwen4_35b",
        };
    }
};

pub const ContiguousMxfp4 = struct {
    wg_buf: mtl.Buffer,
    wg_off: usize,
    sg_buf: mtl.Buffer,
    sg_off: usize,
    wu_buf: mtl.Buffer,
    wu_off: usize,
    su_buf: mtl.Buffer,
    su_off: usize,
    wd_buf: mtl.Buffer,
    wd_off: usize,
    sd_buf: mtl.Buffer,
    sd_off: usize,
};

pub const RoutedLayer = struct {
    layer: u32,
    arena: mtl.Buffer,
    table: mtl.Buffer,
    ptrs: ?mtl.Buffer = null,
    contig: ?ContiguousMxfp4 = null,
    expert_norm: ?ex.Ref = null,
    is_mxfp8: bool = false,
    back: [weights.max_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    pub fn backing(l: *const RoutedLayer) []const mtl.Buffer {
        return l.back[0..l.nback];
    }

    pub fn deinit(l: *RoutedLayer) void {
        if (l.ptrs) |p| p.deinit();
        l.arena.deinit();
        l.table.deinit();
    }

    pub fn addBacking(l: *RoutedLayer, b: mtl.Buffer) void {
        for (l.back[0..l.nback]) |x| {
            if (x.id == b.id) return;
        }
        if (l.nback < l.back.len) {
            l.back[l.nback] = b;
            l.nback += 1;
        }
    }

    pub fn lookupExpertTensor(pack: *const Pack, layer: u32, e: u32, role: u8, kind: []const u8, buf: []u8) ?host.pack.Info {
        // role: 0=gate(w1), 1=up(w3), 2=down(w2)
        const w_names: [3][]const u8 = .{ "w1", "w3", "w2" };
        const p_names: [3][]const u8 = .{ "gate_proj", "up_proj", "down_proj" };
        const prefixes = [_][]const u8{
            "model.language_model.layers.{d}.mlp.experts.{d}.{s}.{s}",
            "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.{s}.{s}",
            "backbone.layers.{d}.mixer.experts.{d}.{s}.{s}",
            "model.layers.{d}.mlp.experts.{d}.{s}.{s}",
            "model.layers.{d}.block_sparse_moe.experts.{d}.{s}.{s}",
        };
        inline for (prefixes) |fmt| {
            if (std.fmt.bufPrint(buf, fmt, .{ layer, e, w_names[role], kind })) |k| {
                if (pack.names.get(k)) |info| return info;
            } else |_| {}
            if (std.fmt.bufPrint(buf, fmt, .{ layer, e, p_names[role], kind })) |k| {
                if (pack.names.get(k)) |info| return info;
            } else |_| {}
        }
        return null;
    }

    pub fn readScalarF32(io: std.Io, pack: *const Pack, map: *mapped.Map, info: host.pack.Info) !f32 {
        if (try map.place(info, 1)) |pl| {
            var bytes: [4]u8 = undefined;
            @memcpy(&bytes, pl.buf.contents()[pl.off .. pl.off + 4]);
            return @bitCast(bytes);
        }
        var path_buf: [1024]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[info.file] });
        const f = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        var bytes: [4]u8 = undefined;
        _ = try f.readPositionalAll(io, &bytes, info.start);
        return @bitCast(bytes);
    }

    pub fn loadGenericFp4(a: Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, layer: u32, map: *mapped.Map, fp4_mode: Fp4Mode, dims: RuntimeModelDims) !RoutedLayer {
        var name_buf: [256]u8 = undefined;
        const E = dims.experts;
        const exp_ptrs = try a.alloc(Fp4ExpertPtrs, E);
        defer a.free(exp_ptrs);

        // First pass: check if any tensors need arena copy (alignment < 16); collect mapped placements
        const CopyItem = struct { info: host.pack.Info, off: usize };
        var copies: std.ArrayList(CopyItem) = .empty;
        defer copies.deinit(a);
        var arena_bytes: usize = 0;

        var out: RoutedLayer = .{
            .layer = layer,
            .arena = undefined,
            .table = undefined,
        };
        const PlaceSlot = struct { buf: ?mtl.Buffer, off: usize };
        const slots = try a.alloc([6]PlaceSlot, E);
        defer a.free(slots);

        for (0..E) |ei| {
            const e: u32 = @intCast(ei);
            const scale_kind: []const u8 = if (fp4_mode == .fp8b128) "weight_scale_inv" else "weight_scale";
            const need_scale = (fp4_mode != .bf16);
            const g_w = if (dims.no_gate) null else lookupExpertTensor(pack, layer, e, 0, "weight", &name_buf);
            const g_s = if (dims.no_gate or !need_scale) null else (lookupExpertTensor(pack, layer, e, 0, scale_kind, &name_buf) orelse lookupExpertTensor(pack, layer, e, 0, "weight_scale", &name_buf));
            if (!dims.no_gate and (g_w == null or (need_scale and g_s == null))) return error.MissingExpertTensor;
            const u_s = if (!need_scale) null else (lookupExpertTensor(pack, layer, e, 1, scale_kind, &name_buf) orelse lookupExpertTensor(pack, layer, e, 1, "weight_scale", &name_buf) orelse return error.MissingExpertTensor);
            const d_s = if (!need_scale) null else (lookupExpertTensor(pack, layer, e, 2, scale_kind, &name_buf) orelse lookupExpertTensor(pack, layer, e, 2, "weight_scale", &name_buf) orelse return error.MissingExpertTensor);
            const infos = [6]?host.pack.Info{
                g_w,
                g_s,
                lookupExpertTensor(pack, layer, e, 1, "weight", &name_buf) orelse return error.MissingExpertTensor,
                u_s,
                lookupExpertTensor(pack, layer, e, 2, "weight", &name_buf) orelse return error.MissingExpertTensor,
                d_s,
            };
            for (infos, 0..) |opt_info, si| {
                const info = opt_info orelse {
                    slots[ei][si] = .{ .buf = null, .off = std.math.maxInt(usize) };
                    continue;
                };
                const al: u32 = if (si % 2 == 0) 8 else 2;
                if (try map.place(info, al)) |pl| {
                    slots[ei][si] = .{ .buf = pl.buf, .off = pl.off };
                    out.addBacking(pl.buf);
                } else {
                    const aligned = align256(arena_bytes);
                    try copies.append(a, .{ .info = info, .off = aligned });
                    slots[ei][si] = .{ .buf = null, .off = aligned };
                    arena_bytes = aligned + info.nbytes;
                }
            }
            var s2_g: f32 = 1.0;
            var s2_u: f32 = 1.0;
            var s2_d: f32 = 1.0;
            if (fp4_mode == .nvfp4) {
                if (!dims.no_gate) {
                    if (lookupExpertTensor(pack, layer, e, 0, "weight_scale_2", &name_buf)) |s2_info| {
                        s2_g = try readScalarF32(io, pack, map, s2_info);
                    }
                }
                if (lookupExpertTensor(pack, layer, e, 1, "weight_scale_2", &name_buf)) |s2_info| {
                    s2_u = try readScalarF32(io, pack, map, s2_info);
                }
                if (lookupExpertTensor(pack, layer, e, 2, "weight_scale_2", &name_buf)) |s2_info| {
                    s2_d = try readScalarF32(io, pack, map, s2_info);
                }
            }
            exp_ptrs[ei] = .{
                .wg = 0,
                .sg = 0,
                .wu = 0,
                .su = 0,
                .wd = 0,
                .sd = 0,
                .s2_g = s2_g,
                .s2_u = s2_u,
                .s2_d = s2_d,
            };
        }

        const arena = try device.buffer(@max(arena_bytes, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        if (copies.items.len > 0) {
            var path_buf: [1024]u8 = undefined;
            for (copies.items) |it| {
                const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[it.info.file] });
                const f = try std.Io.Dir.cwd().openFile(io, path, .{});
                defer f.close(io);
                _ = try f.readPositionalAll(io, arena.contents()[it.off .. it.off + it.info.nbytes], it.info.start);
            }
        }
        const table = try device.buffer(256, mtl.ResourceOptions.shared);
        errdefer table.deinit();
        const ptrs_buf = try device.buffer(@as(usize, E) * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
        errdefer ptrs_buf.deinit();
        const dst_ptrs = ptrs_buf.slice(Fp4ExpertPtrs, E);
        for (0..E) |ei| {
            var ep = exp_ptrs[ei];
            ep.wg = if (slots[ei][0].off == std.math.maxInt(usize)) 0 else (slots[ei][0].buf orelse arena).gpuAddress() + slots[ei][0].off;
            ep.sg = if (slots[ei][1].off == std.math.maxInt(usize)) 0 else (slots[ei][1].buf orelse arena).gpuAddress() + slots[ei][1].off;
            ep.wu = (slots[ei][2].buf orelse arena).gpuAddress() + slots[ei][2].off;
            ep.su = if (slots[ei][3].off == std.math.maxInt(usize)) 0 else (slots[ei][3].buf orelse arena).gpuAddress() + slots[ei][3].off;
            ep.wd = (slots[ei][4].buf orelse arena).gpuAddress() + slots[ei][4].off;
            ep.sd = if (slots[ei][5].off == std.math.maxInt(usize)) 0 else (slots[ei][5].buf orelse arena).gpuAddress() + slots[ei][5].off;
            dst_ptrs[ei] = ep;
        }
        out.arena = arena;
        out.table = table;
        out.ptrs = ptrs_buf;
        out.addBacking(arena);
        out.addBacking(ptrs_buf);
        return out;
    }

    pub const hasStackedSoftcapExperts = stacked.hasStackedSoftcapExperts;
    pub const loadStackedSoftcap = stacked.loadStackedSoftcap;
    pub const hasStackedNormLayer = stacked.hasStackedNormLayer;
    pub const loadStackedNormFp4 = stacked.loadStackedNormFp4;

    pub fn loadContiguousStacked(a: Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, layer: u32, map: *mapped.Map, fp4_mode: Fp4Mode, dims: RuntimeModelDims) !RoutedLayer {
        var name_buf: [128]u8 = undefined;
        const need_scale = (fp4_mode != .bf16);
        const keys = [6][]const u8{ "w1_weight", "w1_scale", "w3_weight", "w3_scale", "w2_weight", "w2_scale" };
        const E: u64 = dims.experts;
        const H: u64 = dims.hidden;
        const I: u64 = dims.inter;
        const w_elem: u64 = if (fp4_mode == .bf16) 2 else 1;
        const exp_w_bytes: u64 = E * I * H * w_elem;
        const exp_s_bytes: u64 = E * ((I + 127) / 128) * ((H + 127) / 128) * 4;
        var infos: [6]?host.pack.Info = @splat(null);
        for (keys, 0..) |k, si| {
            if ((si % 2 == 1) and !need_scale) continue;
            const full = try std.fmt.bufPrint(&name_buf, "layers.{d}.{s}", .{ layer, k });
            const info = pack.names.get(full) orelse return error.MissingExpertTensor;
            if (si % 2 == 0) {
                const want_dtype = if (fp4_mode == .bf16) host.pack.DType.bf16 else host.pack.DType.f8_e4m3;
                if (info.dtype != want_dtype) return error.QuantModeMismatch;
                if (info.nbytes != exp_w_bytes) return error.UnexpectedExpertTensorShape;
            } else {
                if (info.dtype != .f32) return error.QuantModeMismatch;
                if (info.nbytes != exp_s_bytes) return error.UnexpectedExpertTensorShape;
            }
            infos[si] = info;
        }

        const CopyItem = struct { info: host.pack.Info, off: usize };
        var copies: std.ArrayList(CopyItem) = .empty;
        defer copies.deinit(a);
        var arena_bytes: usize = 0;

        var out: RoutedLayer = .{
            .layer = layer,
            .arena = undefined,
            .table = undefined,
        };
        const PlaceSlot = struct { buf: ?mtl.Buffer, off: usize };
        var slots: [6]PlaceSlot = @splat(.{ .buf = null, .off = 0 });

        for (infos, 0..) |opt_info, si| {
            const info = opt_info orelse continue;
            const al: u32 = if (si % 2 == 0) 16 else 4;
            if (try map.place(info, al)) |pl| {
                slots[si] = .{ .buf = pl.buf, .off = pl.off };
                out.addBacking(pl.buf);
            } else {
                const aligned = align256(arena_bytes);
                try copies.append(a, .{ .info = info, .off = aligned });
                slots[si] = .{ .buf = null, .off = aligned };
                arena_bytes = aligned + info.nbytes;
            }
        }

        const arena = try device.buffer(@max(arena_bytes, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        if (copies.items.len > 0) {
            var path_buf: [1024]u8 = undefined;
            for (copies.items) |it| {
                const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ pack.dir, pack.files.items[it.info.file] });
                const f = try std.Io.Dir.cwd().openFile(io, path, .{});
                defer f.close(io);
                _ = try f.readPositionalAll(io, arena.contents()[it.off .. it.off + it.info.nbytes], it.info.start);
            }
        }
        const table = try device.buffer(256, mtl.ResourceOptions.shared);
        errdefer table.deinit();

        out.arena = arena;
        out.table = table;
        out.contig = .{
            .wg_buf = slots[0].buf orelse arena,
            .wg_off = slots[0].off,
            .sg_buf = if (need_scale) (slots[1].buf orelse arena) else table,
            .sg_off = if (need_scale) slots[1].off else 0,
            .wu_buf = slots[2].buf orelse arena,
            .wu_off = slots[2].off,
            .su_buf = if (need_scale) (slots[3].buf orelse arena) else table,
            .su_off = if (need_scale) slots[3].off else 0,
            .wd_buf = slots[4].buf orelse arena,
            .wd_off = slots[4].off,
            .sd_buf = if (need_scale) (slots[5].buf orelse arena) else table,
            .sd_off = if (need_scale) slots[5].off else 0,
        };
        out.addBacking(arena);
        out.addBacking(table);
        return out;
    }

    pub fn loadDirectHf(
        a: Allocator,
        device: mtl.Device,
        pack: *const Pack,
        layout: hf_direct.Layout,
        layer: u32,
        fp4_mode: Fp4Mode,
        dims: RuntimeModelDims,
        ep: EpPartition,
        load_threads: u32,
        progress: ?*hf_direct.LoadProgress,
    ) !RoutedLayer {
        const quant = fp4_mode.toDirectQuant();
        const ddims: hf_direct.Dims = .{
            .experts = dims.experts,
            .hidden = dims.hidden,
            .inter = dims.inter,
            .no_gate = dims.no_gate,
        };
        const ep_range: hf_direct.ExpertRange = .{ .first = ep.first, .last = ep.last };
        const plan = try hf_direct.planLayerBytes(quant, ddims, ep_range);
        const arena = try device.buffer(plan.total_bytes, mtl.ResourceOptions.shared);
        errdefer arena.deinit();

        const owned: usize = plan.owned_experts;
        var s2_g: ?[]f32 = null;
        var s2_u: ?[]f32 = null;
        var s2_d: ?[]f32 = null;
        if (fp4_mode == .nvfp4) {
            if (!dims.no_gate) s2_g = try a.alloc(f32, owned);
            s2_u = try a.alloc(f32, owned);
            s2_d = try a.alloc(f32, owned);
        }
        defer {
            if (s2_g) |b| a.free(b);
            if (s2_u) |b| a.free(b);
            if (s2_d) |b| a.free(b);
        }

        const slices = plan.bindSlices(arena.contents()[0..plan.total_bytes], s2_g, s2_u, s2_d);
        try hf_direct.readLayer(a, pack, layout, quant, layer, ddims, slices, .{
            .num_threads = load_threads,
            .ep = ep_range,
            .progress = progress,
        });

        const arena_gpu = arena.gpuAddress();
        if (fp4_mode == .bf16 or fp4_mode == .fp8b128) {
            const table = try device.buffer(256, mtl.ResourceOptions.shared);
            errdefer table.deinit();
            const need_scale = (fp4_mode == .fp8b128);
            var ptrs_buf: ?mtl.Buffer = null;
            errdefer if (ptrs_buf) |pb| pb.deinit();
            // The grouped path can emit FP32 partial sums for distributed
            // reduction even on plain SwiGLU models. Keep contig for NAX.
            if (pso_spec.needsDirectPtrs(fp4_mode.codecSpec(), dims.act_mode, ep.world)) {
                const pb = try device.buffer(owned * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
                ptrs_buf = pb;
                const dst_ptrs = pb.slice(Fp4ExpertPtrs, owned);
                try plan.populateDecodePtrs(dst_ptrs, arena_gpu, dims.no_gate, need_scale);
            }
            var out: RoutedLayer = .{
                .layer = layer,
                .arena = arena,
                .table = table,
                .ptrs = ptrs_buf,
                .contig = .{
                    .wg_buf = arena,
                    .wg_off = plan.wg_off,
                    .sg_buf = if (need_scale) arena else table,
                    .sg_off = if (need_scale) plan.sg_off else 0,
                    .wu_buf = arena,
                    .wu_off = plan.wu_off,
                    .su_buf = if (need_scale) arena else table,
                    .su_off = if (need_scale) plan.su_off else 0,
                    .wd_buf = arena,
                    .wd_off = plan.wd_off,
                    .sd_buf = if (need_scale) arena else table,
                    .sd_off = if (need_scale) plan.sd_off else 0,
                },
            };
            out.addBacking(arena);
            out.addBacking(table);
            if (ptrs_buf) |pb| out.addBacking(pb);
            return out;
        }

        if (fp4_mode == .mxfp4) {
            const table = try device.buffer(@as(usize, dims.experts) * @sizeOf(ex.ExpertPtrs), mtl.ResourceOptions.shared);
            errdefer table.deinit();
            for (table.slice(ex.ExpertPtrs, dims.experts), 0..) |*t, ei| {
                const e_u32: u32 = @intCast(ei);
                if (!ep.ownsExpert(e_u32)) {
                    t.* = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
                    continue;
                }
                const le: usize = e_u32 - ep.first;
                t.* = .{
                    .w1p = arena_gpu + plan.wg_off + le * plan.gu_w_stride,
                    .w1s = arena_gpu + plan.sg_off + le * plan.gu_s_stride,
                    .w3p = arena_gpu + plan.wu_off + le * plan.gu_w_stride,
                    .w3s = arena_gpu + plan.su_off + le * plan.gu_s_stride,
                    .w2p = arena_gpu + plan.wd_off + le * plan.dn_w_stride,
                    .w2s = arena_gpu + plan.sd_off + le * plan.dn_s_stride,
                };
            }
            var out: RoutedLayer = .{
                .layer = layer,
                .arena = arena,
                .table = table,
                .contig = if (ep.world == 1) .{
                    .wg_buf = arena,
                    .wg_off = plan.wg_off,
                    .sg_buf = arena,
                    .sg_off = plan.sg_off,
                    .wu_buf = arena,
                    .wu_off = plan.wu_off,
                    .su_buf = arena,
                    .su_off = plan.su_off,
                    .wd_buf = arena,
                    .wd_off = plan.wd_off,
                    .sd_buf = arena,
                    .sd_off = plan.sd_off,
                } else null,
            };
            out.addBacking(arena);
            out.addBacking(table);
            return out;
        }

        // NVFP4: populate Fp4ExpertPtrs with arena GPU addresses + weight_scale_2 scalars
        const table = try device.buffer(256, mtl.ResourceOptions.shared);
        errdefer table.deinit();
        const ptrs_buf = try device.buffer(@as(usize, dims.experts) * @sizeOf(Fp4ExpertPtrs), mtl.ResourceOptions.shared);
        errdefer ptrs_buf.deinit();
        const dst_ptrs = ptrs_buf.slice(Fp4ExpertPtrs, dims.experts);
        for (dst_ptrs, 0..) |*p, ei| {
            const e_u32: u32 = @intCast(ei);
            if (!ep.ownsExpert(e_u32)) {
                p.* = .{ .wg = 0, .sg = 0, .wu = 0, .su = 0, .wd = 0, .sd = 0, .s2_g = 1.0, .s2_u = 1.0, .s2_d = 1.0 };
                continue;
            }
            const le: usize = e_u32 - ep.first;
            p.* = .{
                .wg = if (dims.no_gate) 0 else arena_gpu + plan.wg_off + le * plan.gu_w_stride,
                .sg = if (dims.no_gate) 0 else arena_gpu + plan.sg_off + le * plan.gu_s_stride,
                .wu = arena_gpu + plan.wu_off + le * plan.gu_w_stride,
                .su = arena_gpu + plan.su_off + le * plan.gu_s_stride,
                .wd = arena_gpu + plan.wd_off + le * plan.dn_w_stride,
                .sd = arena_gpu + plan.sd_off + le * plan.dn_s_stride,
                .s2_g = if (s2_g) |arr| arr[le] else 1.0,
                .s2_u = if (s2_u) |arr| arr[le] else 1.0,
                .s2_d = if (s2_d) |arr| arr[le] else 1.0,
            };
        }
        var out: RoutedLayer = .{
            .layer = layer,
            .arena = arena,
            .table = table,
            .ptrs = ptrs_buf,
        };
        out.addBacking(arena);
        out.addBacking(ptrs_buf);
        return out;
    }

    pub fn resolveGpuPtr(l: *const RoutedLayer, addr: u64, len: usize) ?[]const u8 {
        if (addr == 0 or len == 0) return &.{};
        for (l.backing()) |b| {
            const base = b.gpuAddress();
            if (addr >= base and addr - base + len <= b.length()) {
                return b.contents()[addr - base ..][0..len];
            }
        }
        return null;
    }

    /// Update a SHA-256 hasher with the canonical logical `(wg, sg, wu, su, wd, sd[, s2])`
    /// contents of this layer's Metal buffers (independent of mmap vs direct-HF load path).
    pub fn hashLogicalContents(l: *const RoutedLayer, h: *std.crypto.hash.sha2.Sha256, fp4_mode: Fp4Mode, dims: RuntimeModelDims, ep: EpPartition) !void {
        const ddims: hf_direct.Dims = .{
            .experts = dims.experts,
            .hidden = dims.hidden,
            .inter = dims.inter,
            .no_gate = dims.no_gate,
        };
        const plan = try hf_direct.planLayerBytes(fp4_mode.toDirectQuant(), ddims, .{ .first = ep.first, .last = ep.last });
        if (l.contig) |c| {
            if (plan.wg_len > 0) h.update(c.wg_buf.contents()[c.wg_off .. c.wg_off + plan.wg_len]);
            if (plan.sg_len > 0) h.update(c.sg_buf.contents()[c.sg_off .. c.sg_off + plan.sg_len]);
            if (plan.wu_len > 0) h.update(c.wu_buf.contents()[c.wu_off .. c.wu_off + plan.wu_len]);
            if (plan.su_len > 0) h.update(c.su_buf.contents()[c.su_off .. c.su_off + plan.su_len]);
            if (plan.wd_len > 0) h.update(c.wd_buf.contents()[c.wd_off .. c.wd_off + plan.wd_len]);
            if (plan.sd_len > 0) h.update(c.sd_buf.contents()[c.sd_off .. c.sd_off + plan.sd_len]);
            return;
        }
        if (l.ptrs) |pb| {
            const arr = pb.slice(Fp4ExpertPtrs, dims.experts);
            if (!dims.no_gate) {
                for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].wg, plan.gu_w_stride) orelse return error.MissingExpertTensor);
                if (plan.gu_s_stride > 0) for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].sg, plan.gu_s_stride) orelse return error.MissingExpertTensor);
            }
            for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].wu, plan.gu_w_stride) orelse return error.MissingExpertTensor);
            if (plan.gu_s_stride > 0) for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].su, plan.gu_s_stride) orelse return error.MissingExpertTensor);
            for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].wd, plan.dn_w_stride) orelse return error.MissingExpertTensor);
            if (plan.dn_s_stride > 0) for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(arr[ei].sd, plan.dn_s_stride) orelse return error.MissingExpertTensor);
            if (fp4_mode == .nvfp4) {
                if (!dims.no_gate) {
                    for (ep.first..ep.last) |ei| {
                        var b: [4]u8 = undefined;
                        std.mem.writeInt(u32, &b, @bitCast(arr[ei].s2_g), .little);
                        h.update(&b);
                    }
                }
                for (ep.first..ep.last) |ei| {
                    var b: [4]u8 = undefined;
                    std.mem.writeInt(u32, &b, @bitCast(arr[ei].s2_u), .little);
                    h.update(&b);
                }
                for (ep.first..ep.last) |ei| {
                    var b: [4]u8 = undefined;
                    std.mem.writeInt(u32, &b, @bitCast(arr[ei].s2_d), .little);
                    h.update(&b);
                }
            }
            return;
        }
        // MXFP4 non-contiguous table (`ex.ExpertPtrs`)
        const tbl = l.table.slice(ex.ExpertPtrs, dims.experts);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w1p, plan.gu_w_stride) orelse return error.MissingExpertTensor);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w1s, plan.gu_s_stride) orelse return error.MissingExpertTensor);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w3p, plan.gu_w_stride) orelse return error.MissingExpertTensor);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w3s, plan.gu_s_stride) orelse return error.MissingExpertTensor);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w2p, plan.dn_w_stride) orelse return error.MissingExpertTensor);
        for (ep.first..ep.last) |ei| h.update(l.resolveGpuPtr(tbl[ei].w2s, plan.dn_s_stride) orelse return error.MissingExpertTensor);
    }

    pub fn isContiguousPlaces(ptrs: []const [6]weights.Place, arena: mtl.Buffer, comptime idx: usize, stride: usize) ?struct { buf: mtl.Buffer, off: usize } {
        if (ptrs.len == 0) return null;
        const b0 = ptrs[0][idx].buf orelse arena;
        const off0 = ptrs[0][idx].off;
        for (ptrs, 0..) |p, e| {
            const b = p[idx].buf orelse arena;
            if (b.id != b0.id) return null;
            if (p[idx].off != off0 + e * stride) return null;
        }
        return .{ .buf = b0, .off = off0 };
    }

    pub fn detectContiguous(ptrs: []const [6]weights.Place, arena: mtl.Buffer, fp4_mode: Fp4Mode, dims: RuntimeModelDims) ?ContiguousMxfp4 {
        const scale_group: usize = if (fp4_mode == .nvfp4) 16 else 32;
        const gu_w_stride: usize = @as(usize, dims.inter) * (dims.hidden / 2);
        const gu_s_stride: usize = @as(usize, dims.inter) * (dims.hidden / scale_group);
        const dn_w_stride: usize = @as(usize, dims.hidden) * (dims.inter / 2);
        const dn_s_stride: usize = @as(usize, dims.hidden) * (dims.inter / scale_group);
        const wg = isContiguousPlaces(ptrs, arena, 0, gu_w_stride) orelse return null;
        const sg = isContiguousPlaces(ptrs, arena, 1, gu_s_stride) orelse return null;
        const wu = isContiguousPlaces(ptrs, arena, 2, gu_w_stride) orelse return null;
        const su = isContiguousPlaces(ptrs, arena, 3, gu_s_stride) orelse return null;
        const wd = isContiguousPlaces(ptrs, arena, 4, dn_w_stride) orelse return null;
        const sd = isContiguousPlaces(ptrs, arena, 5, dn_s_stride) orelse return null;
        return .{
            .wg_buf = wg.buf,
            .wg_off = wg.off,
            .sg_buf = sg.buf,
            .sg_off = sg.off,
            .wu_buf = wu.buf,
            .wu_off = wu.off,
            .su_buf = su.buf,
            .su_off = su.off,
            .wd_buf = wd.buf,
            .wd_off = wd.off,
            .sd_buf = sd.buf,
            .sd_off = sd.off,
        };
    }

    pub fn load(a: Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*mapped.Map, fp4_mode: Fp4Mode, dims: RuntimeModelDims, ep: EpPartition) !RoutedLayer {
        var loader: weights.Loader = .{ .a = a, .pack = pack, .map = map };
        defer loader.items.deinit(a);
        var block_buf: [32]u8 = undefined;
        const block = try names.blockPrefix(c, layer, &block_buf);
        const ptrs = try a.alloc([6]weights.Place, dims.experts);
        defer a.free(ptrs);
        for (ptrs, 0..) |*p, e| {
            if (!ep.ownsExpert(@intCast(e))) {
                p.* = @splat(.{ .buf = null, .off = 0 });
                continue;
            }
            const w1 = try loader.mxfp4(block, @intCast(e), .w1, c);
            const w3 = try loader.mxfp4(block, @intCast(e), .w3, c);
            const w2 = try loader.mxfp4(block, @intCast(e), .w2, c);
            p.* = .{ w1[0], w1[1], w3[0], w3[1], w2[0], w2[1] };
        }
        const arena = try device.buffer(@max(loader.size, 256), mtl.ResourceOptions.shared);
        errdefer arena.deinit();
        if (loader.size > 0) try loader.fill(io, arena.contents()[0..loader.size]);
        const table = try device.buffer(@as(usize, dims.experts) * @sizeOf(ex.ExpertPtrs), mtl.ResourceOptions.shared);
        errdefer table.deinit();
        for (table.slice(ex.ExpertPtrs, dims.experts), ptrs, 0..) |*t, p, e| {
            if (!ep.ownsExpert(@intCast(e))) {
                t.* = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
                continue;
            }
            t.* = .{
                .w1p = (p[0].buf orelse arena).gpuAddress() + p[0].off,
                .w1s = (p[1].buf orelse arena).gpuAddress() + p[1].off,
                .w3p = (p[2].buf orelse arena).gpuAddress() + p[2].off,
                .w3s = (p[3].buf orelse arena).gpuAddress() + p[3].off,
                .w2p = (p[4].buf orelse arena).gpuAddress() + p[4].off,
                .w2s = (p[5].buf orelse arena).gpuAddress() + p[5].off,
            };
        }
        var out: RoutedLayer = .{
            .layer = layer,
            .arena = arena,
            .table = table,
            .contig = if (ep.world == 1) detectContiguous(ptrs, arena, fp4_mode, dims) else null,
        };
        out.back[0] = arena;
        @memcpy(out.back[1 .. 1 + loader.nback], loader.back[0..loader.nback]);
        out.nback = loader.nback + 1;
        return out;
    }
};
