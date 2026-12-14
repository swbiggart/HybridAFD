// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Dense graph operations on one Metal inference session; all layer arithmetic stays on the device.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");

// The reduction order for a prompt token must not depend on the width of
// the pass that happens to contain it, including after a prefix-cache hit.
fn splitAttentionRows(start: usize, rows: usize, first_plan: usize) usize {
    return @min(rows, first_plan -| start);
}

test "paged prefill keeps its reduction order across every prefix boundary" {
    const width = 128;
    for ([_]usize{ 1, 127, 128, 129, 255, 256, 4097 }) |n| {
        const cold = splitAttentionRows(0, n, width);
        try std.testing.expectEqual(@min(n, width), cold);
        for (0..n + 1) |cut| {
            const prefix = splitAttentionRows(0, cut, width);
            const rest = splitAttentionRows(cut, n - cut, width);
            try std.testing.expectEqual(cold, prefix + rest);
            try std.testing.expect(rest == 0 or cut + rest == cold);
        }
    }
}

pub fn Gpu(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Projection = core.weight_only_metal_adapter(core.weight_only, M);
    const Activation = core.hc_activation_metal_adapter(core.hc_activation, M);
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, M);
    const Hc = @import("metal_hc.zig").Kernels(M);
    const Gdn = @import("metal_gdn.zig").Kernels(M);
    const Attention = @import("metal_attention.zig").Kernels(M);
    const Ple = @import("metal_ple.zig").Kernels(M);
    const Moe = @import("metal_moe.zig").Moe(M);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const MtpType = @import("metal_mtp.zig").Mtp(M);
        pub const DFlash2Type = @import("metal_dflash2.zig").DFlash2(M);
        pub const kind: @import("native_admission.zig").Backend = .metal;
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        in_prefill: bool = false,
        prof: @import("cuda_prof.zig").MetalProfiler(M) = .{},
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        moe: ?Moe = null,
        rope: ?M.Buffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        dump_logits_path: ?[*:0]const u8 = null,
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, rounding: core.hc_pointwise.Rounding) !Self {
            _ = b.commands orelse return error.Qwen4CommandSessionMissing;
            const g = try @import("native_admission.zig").check(c, .metal, p);
            var out: Self = .{ .backend = b, .c = c, .rounding = rounding };
            if (std.c.getenv("AFD_DUMP_LOGITS_PATH")) |env_path| {
                if (env_path[0] != 0) out.dump_logits_path = env_path;
            }
            errdefer out.drop();
            const body = @embedFile("../../../kernels/metal/core/weight_only.h");
            const hc_body = @embedFile("../../../kernels/metal/core/hc_activation.h");
            const projection_text = try Projection.source(a, body, @embedFile("../../../kernels/metal/core/weight_only.metal"), false);
            defer a.free(projection_text);
            out.projection = try Projection.Kernels.load(b.device, projection_text, false);
            const activation_text = try Activation.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_activation.metal"), false);
            defer a.free(activation_text);
            out.activation = try Activation.Kernels.load(b.device, activation_text, false);
            const pointwise_text = try Pointwise.source(a, body, hc_body, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), false);
            defer a.free(pointwise_text);
            out.pointwise = try Pointwise.Kernels.load(b.device, pointwise_text, false);
            out.hc = try Hc.load(a, b.device, .{ .hidden = c.hidden, .streams = c.streams });
            var linear = false;
            var has_indexed = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                has_indexed = has_indexed or layer_kind == .indexed_attention;
            }
            if (linear) {
                const text = try @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), c.key_heads, c.value_heads, c.gate == .sigmoid);
                defer a.free(text);
                out.gdn = try Gdn.load(b.device, text, c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid);
            }
            if (has_indexed) {
                out.attention = try Attention.load(a, b.device, g);
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                out.rope = try b.upload(std.mem.sliceAsBytes(table));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(a, b.device, c);
            out.moe = try Moe.initKernels(a, b, c);
            out.prof = @import("cuda_prof.zig").MetalProfiler(M).init(b.device, b.commands);
            return out;
        }
        pub fn loadMoe(g: *Self, _: std.mem.Allocator, reader: *@import("reader.zig").Reader) !void {
            if (g.moe) |*m| try m.loadLayers(reader);
        }
        pub fn loadMtp(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader) !MtpType {
            return MtpType.load(a, g.backend, reader, g.c, &(g.moe.?));
        }
        pub fn loadDFlash2(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, model: *const Model, depth: ?u32) !DFlash2Type {
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            return try DFlash2Type.load(a, io, g.backend, dir, model, g.c, m.lib, depth);
        }
        pub fn routed(g: *Self, scratch: *Scratch, moe_w: Model.MoeWeights, layer: usize, x: Tensor) !Tensor {
            return g.moe.?.run(g, scratch, moe_w, layer, x);
        }
        fn drop(g: *Self) void {
            g.prof.deinit();
            inline for (.{ "moe", "lexical", "attention", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.deinit();
            if (g.rope) |b| g.backend.release(b);
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            @import("ple_offload.zig").pinMacInteractiveQos();
            const cmds = g.backend.commands.?;
            if (cmds.active == null) {
                // Poll and clear retired staging owners before creating the next CB.
                try cmds.poll();
                if (g.moe) |*m| m.retireStageOwners(cmds);
            }
            try cmds.begin();
        }
        pub fn submit(g: *Self) !void {
            try g.backend.commands.?.submit();
        }
        pub fn submitIfActive(g: *Self) !void {
            if (g.backend.commands.?.active != null) try g.backend.commands.?.submit();
        }
        pub fn discard(g: *Self) void {
            g.backend.commands.?.discard();
        }
        /// Optional diagnostic hook (active only when `AFD_DUMP_LOGITS_PATH` is set):
        /// appends `{u32 is_prefill, u32 rows, u32 vocab, u32 reserved}` + raw BF16 `[vocab]` logits.
        pub fn maybeDumpLogits(g: *Self, buf: M.Buffer, vocab: usize, rows: usize, prefill: bool) void {
            const path = g.dump_logits_path orelse return;
            g.backend.drain() catch |err| {
                std.log.warn("qwen4_metal: maybeDumpLogits drain failed: {s}", .{@errorName(err)});
                return;
            };
            const fp = std.c.fopen(path, "ab") orelse {
                std.log.warn("qwen4_metal: maybeDumpLogits failed to open {s}", .{std.mem.span(path)});
                return;
            };
            defer _ = std.c.fclose(fp);
            const hdr = [4]u32{ @intFromBool(prefill), @intCast(rows), @intCast(vocab), 0 };
            if (std.c.fwrite(@ptrCast(&hdr), 4, 4, fp) != 4) {
                std.log.warn("qwen4_metal: maybeDumpLogits short header write to {s}", .{std.mem.span(path)});
                return;
            }
            const raw_bytes = buf.contents();
            const nbytes = vocab * 2;
            if (std.c.fwrite(raw_bytes, 1, nbytes, fp) != nbytes) {
                std.log.warn("qwen4_metal: maybeDumpLogits short payload write ({d} bytes) to {s}", .{ nbytes, std.mem.span(path) });
            }
        }
        pub fn hasNax(g: *const Self) bool {
            return if (g.moe) |*m| m.use_nax else false;
        }
        pub fn ensureGdnWyScratch(g: *Self, rows: usize) !void {
            if (g.moe) |*m| try m.ensureGdnWyScratch(rows);
        }
        pub fn embedBroadcast(g: *Self, src_buf: M.Buffer, src_off: usize, dst: Tensor) !void {
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            m.embedBroadcast(try g.encoder(), src_buf, src_off, dst);
            g.prof.addLaunch(1);
        }
        pub fn hcWbNormInject(
            g: *Self,
            h: Tensor,
            branch: ?Tensor,
            inj_prev: ?Tensor,
            n: Model.Norm,
            normed: Tensor,
            inj_w: ?Model.Matrix,
            inj_out: ?Tensor,
            eps: f32,
        ) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            if ((!g.in_prefill or h.rows <= 16) and inj_w == null) {
                m.hcWbNormDec(try g.encoder(), h, branch, inj_prev, n.buffer, normed, g.rounding == .hf, eps);
                g.prof.addLaunch(1);
                return;
            }
            const iw_buf: ?M.Buffer = if (inj_w) |w| w.weight else null;
            m.hcWbNormInject(try g.encoder(), h, branch, inj_prev, n.buffer, normed, iw_buf, inj_out, g.rounding == .hf, eps);
            g.prof.addLaunch(1);
        }
        pub fn nextEmbedStage(g: *Self, nbytes: usize) ?Moe.StageSlice {
            return if (g.moe) |*m| m.nextEmbedStage(nbytes) else null;
        }
        pub fn nextPleStage(g: *Self, nbytes: usize) ?Moe.StageSlice {
            return if (g.moe) |*m| m.nextPleStage(nbytes) else null;
        }
        pub fn copyU4(g: *Self, src_buf: M.Buffer, src_off: usize, dst_buf: M.Buffer, dst_off: usize, nbytes: usize) !void {
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            m.copyU4(try g.encoder(), src_buf, src_off, dst_buf, dst_off, nbytes);
            g.prof.addLaunch(1);
        }
        pub fn copyU4NoBarrier(g: *Self, src_buf: M.Buffer, src_off: usize, dst_buf: M.Buffer, dst_off: usize, nbytes: usize) !void {
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            m.copyU4NoBarrier(try g.encoder(), src_buf, src_off, dst_buf, dst_off, nbytes);
            g.prof.addLaunch(1);
        }
        pub fn hcDownAct(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, streams: usize, inj_w: ?Model.Matrix, inj_out: ?Tensor) !bool {
            const m = if (g.moe) |*mv| mv else return false;
            if (w.params.format != .bf16) return false;
            const n_out: usize = @intCast(w.params.n);
            const k_in: usize = @intCast(w.params.k);
            if ((k_in & 7) != 0) return false;
            if (g.in_prefill and x.rows > 8 and m.use_nax and inj_w == null and (n_out % 64) == 0 and (k_in % 64) == 0) {
                m.hcDownActNax(try g.encoder(), x, w.weight, y, n_out, k_in, streams);
                g.prof.addLaunch(1);
                return true;
            }
            if (!g.in_prefill or x.rows <= 16) {
                const wi_buf: ?M.Buffer = if (inj_w) |iw| iw.weight else null;
                m.hcDownActDec(try g.encoder(), x, w.weight, y, wi_buf, inj_out, n_out, k_in, streams);
                g.prof.addLaunch(1);
                return true;
            }
            return false;
        }
        pub fn hcUpMix(g: *Self, w: Model.Matrix, low: Tensor, normed: Tensor, mixed: Tensor, streams: usize) !bool {
            const m = if (g.moe) |*mv| mv else return false;
            if (w.params.format != .bf16) return false;
            const hidden = g.c.hidden;
            const lowrank: usize = @intCast(w.params.k);
            if ((lowrank & 7) != 0) return false;
            if (@as(usize, @intCast(w.params.n)) != hidden * streams) return false;
            if (g.in_prefill and low.rows > 8 and m.use_nax and (hidden % 128) == 0 and (lowrank % 64) == 0) {
                m.hcUpMixNax(try g.encoder(), low, w.weight, normed, mixed, hidden, lowrank, streams);
                g.prof.addLaunch(1);
                return true;
            }
            if (!g.in_prefill or low.rows <= 16) {
                m.hcUpMixDec(try g.encoder(), low, w.weight, normed, mixed, hidden, lowrank, streams);
                g.prof.addLaunch(1);
                return true;
            }
            return false;
        }
        pub fn projectSmallNPair(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, y: Tensor, col_off: usize) !bool {
            return g.projectSmallNPairOpts(w0, w1, x, y, col_off, true);
        }
        pub fn projectSmallNPairNoBarrier(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, y: Tensor, col_off: usize) !bool {
            return g.projectSmallNPairOpts(w0, w1, x, y, col_off, false);
        }
        fn projectSmallNPairOpts(g: *Self, w0: Model.Matrix, w1: Model.Matrix, x: Tensor, y: Tensor, col_off: usize, with_barrier: bool) !bool {
            if (w0.params.format != .bf16 or w1.params.format != .bf16) return false;
            const n0: usize = @intCast(w0.params.n);
            const n1: usize = @intCast(w1.params.n);
            const k0: usize = @intCast(w0.params.k);
            const k1: usize = @intCast(w1.params.k);
            if (n0 != n1 or k0 != k1 or n0 > 48 or (k0 & 7) != 0) return false;
            if (y.rows != x.rows or col_off + n0 + n1 > y.width) return error.Qwen4ProjectionShape;
            const m = if (g.moe) |*mv| mv else return false;
            m.projectSmallNPair(try g.encoder(), x, w0.weight, w1.weight, y, n0, k0, y.width, col_off, g.in_prefill, with_barrier);
            g.prof.addLaunch(1);
            return true;
        }
        pub fn encoder(g: *Self) !M.ComputeEncoder {
            if (g.prof.active) return g.prof.ensureTimedEncoder();
            const s = g.backend.commands orelse return error.Qwen4CommandSessionMissing;
            if (s.failed) return error.MetalDeviceFailed;
            const cb = s.active orelse return error.MetalCommandMissing;
            if (s.encoding == null) s.encoding = cb.compute(.concurrent);
            return s.encoding.?;
        }
        pub fn barrier(g: *Self) !void {
            const e = try g.encoder();
            e.barrier();
        }
        fn view(comptime V: type, t: Tensor) !V {
            return .{ .buffer = t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: M.Buffer) V {
            return .{ .buffer = b, .len = b.length() };
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            if (w.params.format == .bf16) {
                if (g.moe) |*m| {
                    const n_out: usize = @intCast(w.params.n);
                    const k_in: usize = @intCast(w.params.k);
                    const launches = try m.projectBf16(try g.encoder(), x, w.weight, y, n_out, k_in, y.width, 0, g.in_prefill);
                    if (launches > 0) {
                        g.prof.addLaunch(launches);
                        return;
                    }
                }
            }
            const e = try g.encoder();
            try g.projection.?.encode(e, p, try view(Projection.View, x), raw(Projection.View, w.weight), raw(Projection.View, w.scales), raw(Projection.View, w.biases), try view(Projection.View, y));
            e.barrier();
            g.prof.addLaunch(1);
        }
        pub fn projectStrided(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, col_off: usize) !void {
            return g.projectStridedOpts(w, x, y, col_off, true);
        }
        pub fn projectStridedNoBarrier(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, col_off: usize) !void {
            return g.projectStridedOpts(w, x, y, col_off, false);
        }
        fn projectStridedOpts(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor, col_off: usize, with_barrier: bool) !void {
            if (y.rows != x.rows or col_off + @as(usize, @intCast(w.params.n)) > y.width) return error.Qwen4ProjectionShape;
            if (w.params.format == .bf16) {
                if (g.moe) |*m| {
                    const n_out: usize = @intCast(w.params.n);
                    const k_in: usize = @intCast(w.params.k);
                    const launches = if (with_barrier)
                        try m.projectBf16(try g.encoder(), x, w.weight, y, n_out, k_in, y.width, col_off, g.in_prefill)
                    else
                        try m.projectBf16NoBarrier(try g.encoder(), x, w.weight, y, n_out, k_in, y.width, col_off, g.in_prefill);
                    if (launches > 0) {
                        g.prof.addLaunch(launches);
                        return;
                    }
                }
            }
            return error.Qwen4ProjectionShape;
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (g.in_prefill or x.rows > 128) {
                if (g.moe) |*m| {
                    m.hcNormFused(try g.encoder(), n.buffer, x, y, eps);
                    g.prof.addLaunch(1);
                    return;
                }
            }
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            const e = try g.encoder();
            try g.hc.?.encode(e, .sum, p, &.{ try view(Hc.View, x), try view(Hc.View, sums) });
            e.barrier();
            try g.hc.?.encode(e, .norm, p, &.{ try view(Hc.View, x), try view(Hc.View, sums), raw(Hc.View, n.buffer), try view(Hc.View, y) });
            e.barrier();
            g.prof.addLaunch(2);
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (g.in_prefill or x.rows > 128) {
                if (g.moe) |*m| {
                    m.hcActPf(try g.encoder(), x, y, streams, injection);
                    g.prof.addLaunch(1);
                    return;
                }
            }
            const e = try g.encoder();
            try g.activation.?.encode(e, .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, x), try view(Activation.View, y));
            e.barrier();
            g.prof.addLaunch(1);
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, _: Tensor) !void {
            if (g.in_prefill or x.rows > 128) {
                if (g.moe) |*m| {
                    m.hcMixPf(try g.encoder(), up, x, y);
                    g.prof.addLaunch(1);
                    return;
                }
            }
            const e = try g.encoder();
            try g.hc.?.encode(e, .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, up), try view(Hc.View, x), try view(Hc.View, y) });
            e.barrier();
            g.prof.addLaunch(1);
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            if (g.in_prefill or x.rows > 128) {
                if (g.moe) |*m| {
                    m.hcWritebackPf(try g.encoder(), x, branch, injection, y, g.rounding == .hf);
                    g.prof.addLaunch(1);
                    return;
                }
            }
            const p: core.hc_pointwise.Params = .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding };
            const e = try g.encoder();
            try g.pointwise.?.encode(e, p, .{ try view(Pointwise.View, x), try view(Pointwise.View, branch), try view(Pointwise.View, injection), try view(Pointwise.View, y) });
            e.barrier();
            g.prof.addLaunch(1);
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (g.in_prefill or gate.rows > 128) {
                if (g.moe) |*m| {
                    m.swigluPf(try g.encoder(), gate, up, y);
                    g.prof.addLaunch(1);
                    return;
                }
            }
            const e = try g.encoder();
            try g.hc.?.encode(e, .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, gate), try view(Hc.View, up), try view(Hc.View, y) });
            e.barrier();
            g.prof.addLaunch(1);
        }
        fn stateView(comptime V: type, v: anytype) V {
            return .{ .buffer = v.buffer, .offset = v.offset, .len = v.len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), v, rows, width, element, first);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, _: Tensor) !void {
            const l = state.layout.layers[layer];
            if (state.prefill_last_only) {
                const conv0 = try state.row(0, l.conv);
                const rec0 = try state.row(0, l.recurrent);
                const cur_conv = try state.current(l.conv);
                const cur_rec = try state.current(l.recurrent);
                // Prefill GDN: BF16-dynamic-range Chunked Parallel WY-NAX (C=64) when NAX is active
                // (8-bit FP32 exponent range prevents FP16 underflow on fast-decay heads; opt-out via
                // `AFD_DISABLE_GDN_WY=1` to single-launch 0-ULP FP32 recurrence).
                if (g.moe) |*m| {
                    if (m.use_nax and std.c.getenv("AFD_DISABLE_GDN_WY") == null) {
                        const launches = try m.gdnPrefillWy(
                            try g.encoder(),
                            x,
                            cur_conv.buffer,
                            cur_conv.offset,
                            cur_rec.buffer,
                            cur_rec.offset,
                            w.conv,
                            w.alog,
                            w.dt,
                            w.norm.buffer,
                            y,
                            conv0.buffer,
                            conv0.offset,
                            rec0.buffer,
                            rec0.offset,
                            w.norm.mid_bf16,
                            w.conv_bf16,
                        );
                        g.prof.addLaunch(launches);
                        return;
                    }
                    m.gdnPrefill(
                        try g.encoder(),
                        x,
                        cur_conv.buffer,
                        cur_conv.offset,
                        cur_rec.buffer,
                        cur_rec.offset,
                        w.conv,
                        w.alog,
                        w.dt,
                        w.norm.buffer,
                        y,
                        conv0.buffer,
                        conv0.offset,
                        rec0.buffer,
                        rec0.offset,
                        w.norm.mid_bf16,
                        w.conv_bf16,
                    );
                    g.prof.addLaunch(1);
                    return;
                }
                var r: usize = 0;
                while (r < x.rows) {
                    const n = @min(@as(usize, 16), x.rows - r);
                    const sub_x = try x.subRows(r, n);
                    const sub_y = try y.subRows(r, n);
                    if (r > 0) {
                        try g.backend.copy(cur_conv.buffer, cur_conv.offset, conv0.buffer, conv0.offset, conv0.len);
                        try g.backend.copy(cur_rec.buffer, cur_rec.offset, rec0.buffer, rec0.offset, rec0.len);
                        g.prof.addBlit(2);
                    }
                    const span_conv = Gdn.View{ .buffer = conv0.buffer, .offset = conv0.offset, .len = (n - 1) * state.layout.state_bytes + conv0.len };
                    const span_rec = Gdn.View{ .buffer = rec0.buffer, .offset = rec0.offset, .len = (n - 1) * state.layout.state_bytes + rec0.len };
                    const p: @import("cuda_gdn.zig").Params = .{ .rows = n, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
                    const e_gdn_pf = try g.encoder();
                    try g.gdn.?.encode(e_gdn_pf, p, .{
                        try view(Gdn.View, sub_x),    stateView(Gdn.View, cur_conv), stateView(Gdn.View, cur_rec),
                        raw(Gdn.View, w.conv),        raw(Gdn.View, w.alog),         raw(Gdn.View, w.dt),
                        raw(Gdn.View, w.norm.buffer), try view(Gdn.View, sub_y),     span_conv,
                        span_rec,
                    });
                    e_gdn_pf.barrier();
                    g.prof.addLaunch(1);
                    if (n > 1) {
                        const last_c_off = conv0.offset + (n - 1) * state.layout.state_bytes;
                        const last_r_off = rec0.offset + (n - 1) * state.layout.state_bytes;
                        try g.backend.copy(conv0.buffer, conv0.offset, conv0.buffer, last_c_off, conv0.len);
                        try g.backend.copy(rec0.buffer, rec0.offset, rec0.buffer, last_r_off, rec0.len);
                        g.prof.addBlit(2);
                    }
                    r += n;
                }
                return;
            }
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16) };
            const e_gdn = try g.encoder();
            try g.gdn.?.encode(e_gdn, p, .{
                try view(Gdn.View, x),                               stateView(Gdn.View, try state.current(l.conv)), stateView(Gdn.View, try state.current(l.recurrent)),
                raw(Gdn.View, w.conv),                               raw(Gdn.View, w.alog),                          raw(Gdn.View, w.dt),
                raw(Gdn.View, w.norm.buffer),                        try view(Gdn.View, y),                          stateView(Gdn.View, try state.rowSpan(l.conv)),
                stateView(Gdn.View, try state.rowSpan(l.recurrent)),
            });
            e_gdn.barrier();
            g.prof.addLaunch(1);
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        // The first plan uses split attention at every prompt length.
        const qsa_plan_rows = @typeInfo(@FieldType(@import("attention_plan.zig").Plan, "positions")).array.len;

        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            var pages: ?Moe.QsaPages = null;
            var split_rows: usize = 0;
            if (comptime @hasDecl(@TypeOf(state.*), "isPaged")) {
                if (state.isPaged()) {
                    const geom = k.geometry;
                    const m = if (g.moe) |*mv| mv else return error.Qwen4PagedMetalKernelsUnavailable;
                    split_rows = splitAttentionRows(state.base_pos, x.rows, qsa_plan_rows);
                    if (split_rows == x.rows or !m.use_nax or !g.in_prefill or g.trace != null or geom.kv == 0 or
                        geom.heads % geom.kv != 0 or geom.heads / geom.kv > 16 or
                        geom.index_dim != 128 or g.c.head_dim != 256)
                    {
                        return g.indexedPaged(scratch, w, state, layer, x, y);
                    }
                    const tokens = state.kvPageTokens();
                    if (tokens != @import("state.zig").default_page_tokens or geom.ratio == 0 or
                        tokens % geom.ratio != 0) return error.UnsupportedPagedIndexRatio;
                    if (state.base_pos > state.layout.capacity or x.rows > state.layout.capacity - state.base_pos)
                        return error.Qwen4AttentionGeometry;
                    const lo = state.kvLayerOffsets(layer);
                    if (!lo.valid) return error.Qwen4AttentionGeometry;
                    // A pass straddling the boundary writes the prefix into the
                    // same retained pages before the first NAX tile reads it.
                    // indexedPaged rewinds its scratch before returning.
                    if (split_rows != 0) {
                        try g.indexedPaged(scratch, w, state, layer, try x.subRows(0, split_rows), try y.subRows(0, split_rows));
                    }
                    pages = .{
                        .backing = state.kvBacking(),
                        .layers = lo,
                        .table = state.kvTableBuffer(),
                        .table_off = state.kvTableByteOffset(),
                        .page_bytes = state.kvPageBytes(),
                        .pool_rows = @intCast(tokens / geom.ratio),
                    };
                }
            }
            const l = state.layout.layers[layer];
            const kv_key: Attention.View = if (pages) |pg|
                .{ .buffer = pg.backing, .offset = pg.layers.key_off, .len = pg.layers.key_bytes }
            else
                stateView(Attention.View, try state.kv(l.key));
            const kv_val: Attention.View = if (pages) |pg|
                .{ .buffer = pg.backing, .offset = pg.layers.value_off, .len = pg.layers.value_bytes }
            else
                stateView(Attention.View, try state.kv(l.value));
            const kv_idx: Attention.View = if (pages) |pg|
                .{ .buffer = pg.backing, .offset = pg.layers.index_off, .len = pg.layers.index_bytes }
            else
                stateView(Attention.View, try state.kv(l.index));
            const kv_pool: Attention.View = if (pages) |pg|
                .{ .buffer = pg.backing, .offset = pg.layers.pooled_off, .len = pg.layers.pooled_bytes }
            else
                stateView(Attention.View, try state.kv(l.pooled));
            if (g.moe) |*m| {
                if (m.use_nax and g.in_prefill and g.trace == null) {
                    const geom = k.geometry;
                    const score_stride = @max(@as(usize, 1), state.layout.capacity / geom.ratio);
                    const idw = try geom.ids();
                    var positions: [1024]i32 = undefined;
                    var complete: [1024]i32 = undefined;
                    var ends: [1024]i32 = undefined;
                    var keys: [1024]i32 = undefined;
                    var sparse: [1024]i32 = undefined;
                    var r = split_rows;
                    while (r < x.rows) {
                        const rem = x.rows - r;
                        const start = state.base_pos + r;
                        const max_end_1k = start + @min(rem, @as(usize, 1024));
                        const sparse_1k = (max_end_1k / geom.ratio) > geom.top;
                        const base_bpr = geom.heads * 512 + geom.kv * 512 + geom.index_heads * geom.index_dim * 2 + geom.heads * 512;
                        const bpr = base_bpr + if (sparse_1k) (score_stride * 4 + idw * 4) else 0;
                        const avail = scratch.capacity -| scratch.used;
                        const cap_rows: usize = if (sparse_1k) 512 else 1024;
                        const fit_raw = if (bpr > 0) avail / (bpr + 4096) else cap_rows;
                        const fit_aligned = (fit_raw / 64) * 64;
                        const chunk_max = @max(@as(usize, 128), @min(cap_rows, fit_aligned));
                        const n = @min(chunk_max, rem);
                        const sub_x = if (r == 0 and n == x.rows) x else try x.subRows(r, n);
                        const sub_y = if (r == 0 and n == x.rows) y else try y.subRows(r, n);
                        const first_pool = start / geom.ratio;
                        const pool_count = (start + n) / geom.ratio - first_pool;
                        var any_sparse = false;
                        for (0..n) |sr| {
                            const end = start + sr + 1;
                            const blocks = end / geom.ratio;
                            positions[sr] = @intCast(end - 1);
                            complete[sr] = @intCast(blocks);
                            ends[sr] = @intCast(end);
                            const is_sp = blocks > geom.top;
                            if (is_sp) any_sparse = true;
                            sparse[sr] = @intFromBool(is_sp);
                            keys[sr] = @intCast(if (is_sp) geom.top * geom.ratio + end % geom.ratio else end);
                        }
                        const mark = scratch.used;
                        defer scratch.rewind(mark) catch unreachable;
                        const q_buf = try view(Attention.View, try scratch.take(1, (n * geom.heads * 512 + 3) / 4, .f32));
                        const k_buf = try view(Attention.View, try scratch.take(1, (n * geom.kv * 512 + 3) / 4, .f32));
                        const iq_buf = try view(Attention.View, try scratch.take(1, (n * geom.index_heads * geom.index_dim * 2 + 3) / 4, .f32));
                        const out_buf = try view(Attention.View, try scratch.take(1, (n * geom.heads * 512 + 3) / 4, .f32));
                        const sc_buf = if (any_sparse)
                            try view(Attention.View, try scratch.take(1, n * score_stride, .f32))
                        else
                            q_buf;
                        const ids_buf = if (any_sparse)
                            try view(Attention.View, try scratch.take(1, n * idw, .f32))
                        else
                            try view(Attention.View, try scratch.take(1, 16, .f32));
                        const vx = try view(Attention.View, sub_x);
                        const e = try g.encoder();
                        // 1. qwen4_attn_prep
                        e.setPipeline(k.pipes[0]);
                        e.setBuffer(vx.buffer, vx.offset, 0);
                        e.setBytes(std.mem.sliceAsBytes(positions[0..n]), 1);
                        e.setBuffer(w.qn.buffer, 0, 2);
                        e.setBuffer(w.kn.buffer, 0, 3);
                        e.setBuffer(w.iqn.buffer, 0, 4);
                        e.setBytes(std.mem.asBytes(&g.c.eps), 5);
                        e.setBuffer(g.rope.?, 0, 6);
                        e.setBuffer(q_buf.buffer, q_buf.offset, 7);
                        e.setBuffer(k_buf.buffer, k_buf.offset, 8);
                        e.setBuffer(iq_buf.buffer, iq_buf.offset, 9);
                        e.dispatchGroups(M.Size.of(1, geom.heads + geom.kv + geom.index_heads, n), M.Size.of(256, 1, 1));
                        e.barrier();
                        // 2. Zero-blit KV + Index cache store
                        if (pages) |pg| {
                            m.qsaStoreKvPaged(
                                e,
                                vx.buffer,
                                vx.offset,
                                k_buf.buffer,
                                k_buf.offset,
                                pg.backing,
                                kv_key.offset,
                                kv_val.offset,
                                kv_idx.offset,
                                pg.table,
                                pg.table_off,
                                pg.page_bytes,
                                n,
                                start,
                                geom.projectionWidth(),
                                geom.heads,
                                geom.kv,
                                geom.index_heads,
                                geom.index_dim,
                            );
                            // Fill even dense prefixes. Later sparse queries need every completed pool row.
                            m.qsaIdxPoolPaged(
                                e,
                                pg.backing,
                                kv_idx.offset,
                                kv_pool.offset,
                                w.ikn.buffer,
                                g.rope.?,
                                pg.table,
                                pg.table_off,
                                pg.page_bytes,
                                first_pool,
                                pool_count,
                                geom.index_dim,
                                geom.ratio,
                                geom.rotary,
                                g.c.eps,
                            );
                        } else {
                            m.qsaStoreKv(
                                e,
                                vx.buffer,
                                vx.offset,
                                k_buf.buffer,
                                k_buf.offset,
                                kv_key.buffer,
                                kv_key.offset,
                                kv_val.buffer,
                                kv_val.offset,
                                kv_idx.buffer,
                                kv_idx.offset,
                                n,
                                start,
                                geom.projectionWidth(),
                                geom.heads,
                                geom.kv,
                                geom.index_heads,
                                geom.index_dim,
                            );
                            // 3. Optional qwen4_idx_pool (always run so kv_pool is populated for >8K tokens!)
                            if (pool_count > 0) {
                                e.setPipeline(k.pipes[1]);
                                e.setBuffer(kv_idx.buffer, kv_idx.offset, 0);
                                const first: i32 = @intCast(first_pool);
                                e.setBytes(std.mem.asBytes(&first), 1);
                                e.setBuffer(w.ikn.buffer, 0, 2);
                                e.setBytes(std.mem.asBytes(&g.c.eps), 3);
                                e.setBuffer(g.rope.?, 0, 4);
                                e.setBuffer(kv_pool.buffer, kv_pool.offset + first_pool * geom.index_dim * 2, 5);
                                e.dispatchGroups(M.Size.of(1, pool_count, 1), M.Size.of(128, 1, 1));
                                e.barrier();
                            }
                        }
                        // 4 & 5. Indexer scores + top-k selection (bit-exact skip when all rows are dense, i.e. blocks <= top!)
                        if (any_sparse) {
                            const shape = [_]i32{ @intCast(n), @intCast(score_stride) };
                            try m.idxScoresNax(
                                e,
                                iq_buf.buffer,
                                iq_buf.offset,
                                kv_pool.buffer,
                                kv_pool.offset,
                                complete[0..n],
                                sc_buf.buffer,
                                sc_buf.offset,
                                n,
                                score_stride,
                                geom.index_heads,
                                geom.top,
                                pages,
                            );
                            e.setPipeline(k.pipes[3]);
                            e.setBuffer(sc_buf.buffer, sc_buf.offset, 0);
                            e.setBytes(std.mem.sliceAsBytes(&shape), 1);
                            e.setBytes(std.mem.sliceAsBytes(complete[0..n]), 2);
                            e.setBytes(std.mem.sliceAsBytes(ends[0..n]), 3);
                            e.setBuffer(ids_buf.buffer, ids_buf.offset, 4);
                            e.dispatchGroups(M.Size.of(n, 1, 1), M.Size.of(1024, 1, 1));
                            e.barrier();
                        }
                        // 6. Single-launch 64-thread zero-merge NAX GQA-Flash
                        try m.qsaFlashNax(
                            e,
                            q_buf.buffer,
                            q_buf.offset,
                            kv_key.buffer,
                            kv_key.offset,
                            kv_val.buffer,
                            kv_val.offset,
                            ids_buf.buffer,
                            ids_buf.offset,
                            keys[0..n],
                            sparse[0..n],
                            out_buf.buffer,
                            out_buf.offset,
                            n,
                            geom.heads,
                            geom.kv,
                            idw,
                            0.0625,
                            pages,
                        );
                        // 7. Output gate
                        m.outputGatePf(e, out_buf.buffer, out_buf.offset, sub_x, sub_y, g.rounding == .hf, 256);
                        g.prof.addLaunch(4 + @as(u64, @intFromBool(pool_count > 0)) + (if (any_sparse) @as(u64, 2) else 0));
                        r += n;
                    }
                    return;
                }
            }
            var r: usize = 0;
            while (r < x.rows) {
                const n = @min(@as(usize, 128), x.rows - r);
                const sub_x = if (x.rows <= 128) x else try x.subRows(r, n);
                const sub_y = if (x.rows <= 128) y else try y.subRows(r, n);
                const p: @import("cuda_attention.zig").Call = .{ .rows = n, .start = state.base_pos + r, .capacity = state.layout.capacity, .eps = g.c.eps };
                const z = try @import("metal_attention.zig").sizes(k.geometry, p);
                const plan = try @import("attention_plan.zig").Plan.init(k.geometry, p);
                var v: [18]Attention.View = undefined;
                v[0] = try view(Attention.View, sub_x);
                v[1] = raw(Attention.View, w.qn.buffer);
                v[2] = raw(Attention.View, w.kn.buffer);
                v[3] = raw(Attention.View, w.iqn.buffer);
                v[4] = raw(Attention.View, w.ikn.buffer);
                v[5] = raw(Attention.View, g.rope.?);
                v[8] = kv_key;
                v[9] = kv_val;
                v[11] = kv_idx;
                v[12] = kv_pool;
                const mark = scratch.used;
                defer scratch.rewind(mark) catch unreachable;
                for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                    const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                    v[i] = try view(Attention.View, buffer);
                }
                if (g.moe) |*m| {
                    // Single-encoder zero-blit QSA path: replaces 1 + 2*n MTLBlitCommandEncoder
                    // copies with 1 vectorized bfloat4 compute dispatch on the active encoder.
                    const geom = k.geometry;
                    const e = try g.encoder();
                    // 1. qwen4_attn_prep
                    e.setPipeline(k.pipes[0]);
                    e.setBuffer(v[0].buffer, v[0].offset, 0);
                    e.setBytes(std.mem.sliceAsBytes(plan.positions[0..p.rows]), 1);
                    e.setBuffer(v[1].buffer, v[1].offset, 2);
                    e.setBuffer(v[2].buffer, v[2].offset, 3);
                    e.setBuffer(v[3].buffer, v[3].offset, 4);
                    e.setBytes(std.mem.asBytes(&p.eps), 5);
                    e.setBuffer(v[5].buffer, v[5].offset, 6);
                    e.setBuffer(v[6].buffer, v[6].offset, 7);
                    e.setBuffer(v[7].buffer, v[7].offset, 8);
                    e.setBuffer(v[10].buffer, v[10].offset, 9);
                    e.dispatchGroups(M.Size.of(1, geom.heads + geom.kv + geom.index_heads, p.rows), M.Size.of(256, 1, 1));
                    e.barrier();
                    // 2. Zero-blit KV + Index cache store (replaces 1 + 2*n blits!)
                    m.qsaStoreKv(
                        e,
                        v[0].buffer,
                        v[0].offset,
                        v[7].buffer,
                        v[7].offset,
                        v[8].buffer,
                        v[8].offset,
                        v[9].buffer,
                        v[9].offset,
                        v[11].buffer,
                        v[11].offset,
                        p.rows,
                        p.start,
                        geom.projectionWidth(),
                        geom.heads,
                        geom.kv,
                        geom.index_heads,
                        geom.index_dim,
                    );
                    // 3. Optional qwen4_idx_pool
                    if (plan.pool_count > 0) {
                        e.setPipeline(k.pipes[1]);
                        e.setBuffer(v[11].buffer, v[11].offset, 0);
                        const first: i32 = @intCast(plan.first_pool);
                        e.setBytes(std.mem.asBytes(&first), 1);
                        e.setBuffer(v[4].buffer, v[4].offset, 2);
                        e.setBytes(std.mem.asBytes(&p.eps), 3);
                        e.setBuffer(v[5].buffer, v[5].offset, 4);
                        e.setBuffer(v[12].buffer, v[12].offset + plan.first_pool * geom.index_dim * 2, 5);
                        e.dispatchGroups(M.Size.of(1, plan.pool_count, 1), M.Size.of(128, 1, 1));
                        e.barrier();
                    }
                    // 4 & 5. Indexer scores + top-k selection (bit-exact skip when all rows are dense, i.e. <= 8K!)
                    var any_sparse = false;
                    var max_complete: usize = 0;
                    for (0..p.rows) |sr| {
                        if (plan.sparse[sr] != 0) any_sparse = true;
                        const comp: usize = @intCast(@max(plan.complete[sr], 0));
                        if (comp > max_complete) max_complete = comp;
                    }
                    const use_nax_qsa = m.use_nax and g.in_prefill and g.trace == null;
                    const rows_i32 = [_]i32{@intCast(p.rows)};
                    const stride_i32 = [_]i32{@intCast(z.score_stride)};
                    const shape = [_]i32{ @intCast(p.rows), @intCast(z.score_stride) };
                    if (any_sparse or g.trace != null) {
                        if (use_nax_qsa) {
                            try m.idxScoresNax(
                                e,
                                v[10].buffer,
                                v[10].offset,
                                v[12].buffer,
                                v[12].offset,
                                plan.complete[0..p.rows],
                                v[13].buffer,
                                v[13].offset,
                                p.rows,
                                z.score_stride,
                                geom.index_heads,
                                geom.top,
                                null,
                            );
                        } else {
                            const active_blocks = if (g.trace != null or max_complete == 0) z.score_stride else @min(z.score_stride, max_complete);
                            e.setPipeline(k.pipes[2]);
                            e.setBuffer(v[10].buffer, v[10].offset, 0);
                            e.setBytes(std.mem.sliceAsBytes(&rows_i32), 1);
                            e.setBuffer(v[12].buffer, v[12].offset, 2);
                            e.setBytes(std.mem.sliceAsBytes(&stride_i32), 3);
                            e.setBytes(std.mem.sliceAsBytes(plan.complete[0..p.rows]), 4);
                            e.setBuffer(v[13].buffer, v[13].offset, 5);
                            e.dispatchGroups(M.Size.of((active_blocks + 7) / 8, (p.rows + 7) / 8, 1), M.Size.of(256, 1, 1));
                            e.barrier();
                        }
                        // 5. qwen4_idx_select
                        e.setPipeline(k.pipes[3]);
                        e.setBuffer(v[13].buffer, v[13].offset, 0);
                        e.setBytes(std.mem.sliceAsBytes(&shape), 1);
                        e.setBytes(std.mem.sliceAsBytes(plan.complete[0..p.rows]), 2);
                        e.setBytes(std.mem.sliceAsBytes(plan.ends[0..p.rows]), 3);
                        e.setBuffer(v[14].buffer, v[14].offset, 4);
                        e.dispatchGroups(M.Size.of(p.rows, 1, 1), M.Size.of(1024, 1, 1));
                        e.barrier();
                    }
                    const idx_launches: u64 = if (any_sparse or g.trace != null) 2 else 0;
                    // 6. Attention (single-launch 64-thread zero-merge NAX GQA-Flash in prefill,
                    //    or 2-launch flash-decoding parts+merge for decode/trace/M4)
                    if (use_nax_qsa) {
                        try m.qsaFlashNax(
                            e,
                            v[6].buffer,
                            v[6].offset,
                            v[8].buffer,
                            v[8].offset,
                            v[9].buffer,
                            v[9].offset,
                            v[14].buffer,
                            v[14].offset,
                            plan.keys[0..p.rows],
                            plan.sparse[0..p.rows],
                            v[17].buffer,
                            v[17].offset,
                            p.rows,
                            geom.heads,
                            geom.kv,
                            try geom.ids(),
                            0.0625,
                            null,
                        );
                        g.prof.addLaunch(3 + idx_launches + @as(u64, @intFromBool(plan.pool_count > 0)));
                    } else {
                        const kv_shape = [_]i32{ 1, @intCast(geom.kv), @intCast(p.capacity), 256 };
                        const ids_shape = [_]i32{ @intCast(p.rows), @intCast(try geom.ids()) };
                        const scale: f32 = 0.0625;
                        e.setPipeline(k.pipes[4]);
                        e.setBuffer(v[6].buffer, v[6].offset, 0);
                        e.setBuffer(v[8].buffer, v[8].offset, 1);
                        e.setBytes(std.mem.sliceAsBytes(&kv_shape), 2);
                        e.setBuffer(v[9].buffer, v[9].offset, 3);
                        e.setBuffer(v[14].buffer, v[14].offset, 4);
                        e.setBytes(std.mem.sliceAsBytes(&ids_shape), 5);
                        e.setBytes(std.mem.sliceAsBytes(plan.keys[0..p.rows]), 6);
                        e.setBytes(std.mem.sliceAsBytes(plan.sparse[0..p.rows]), 7);
                        e.setBytes(std.mem.asBytes(&scale), 8);
                        e.setBuffer(v[15].buffer, v[15].offset, 9);
                        e.setBuffer(v[16].buffer, v[16].offset, 10);
                        e.dispatchGroups(M.Size.of(geom.heads, p.rows, @import("metal_attention_source.zig").parts), M.Size.of(256, 1, 1));
                        e.barrier();
                        // 7. qwen4_attn_merge
                        e.setPipeline(k.pipes[5]);
                        e.setBuffer(v[15].buffer, v[15].offset, 0);
                        e.setBuffer(v[16].buffer, v[16].offset, 1);
                        e.setBuffer(v[0].buffer, v[0].offset, 2);
                        e.setBuffer(v[17].buffer, v[17].offset, 3);
                        e.dispatchGroups(M.Size.of(1, geom.heads, p.rows), M.Size.of(256, 1, 1));
                        e.barrier();
                        g.prof.addLaunch(4 + idx_launches + @as(u64, @intFromBool(plan.pool_count > 0)));
                    }
                } else {
                    try k.encode(g.backend.commands.?, p, v);
                    g.prof.addLaunch(5 + @as(u64, @intFromBool(plan.pool_count > 0)));
                    g.prof.addBlit(1 + 2 * n);
                }
                if (g.trace != null) {
                    try g.note(layer, "self_attn", "query", v[6], n, g.c.heads * 256, .bf16, r);
                    try g.note(layer, "self_attn", "key", v[7], n, g.c.kv_heads * 256, .bf16, r);
                    try g.note(layer, "self_attn", "index_query", v[10], n, g.c.index_heads * g.c.index_dim, .bf16, r);
                    for (0..plan.pool_count) |i| {
                        var pooled = v[12];
                        pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                        try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                    }
                    for (0..n) |sr| if (plan.complete[sr] > 0) {
                        var scores = v[13];
                        scores.offset += sr * z.score_stride * 4;
                        try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[sr]), .f32, r + sr);
                    };
                    try g.note(layer, "self_attn", "parts_output", v[15], n, g.c.heads * @import("metal_attention_source.zig").parts * 256, .f32, r);
                    try g.note(layer, "self_attn", "parts_stats", v[16], n, g.c.heads * @import("metal_attention_source.zig").parts * 2, .f32, r);
                    try g.note(layer, "self_attn", "attention", v[17], n, sub_y.width, .bf16, r);
                    var sparse: usize = 0;
                    for (plan.sparse[0..p.rows]) |flag| sparse += @intFromBool(flag != 0);
                    std.debug.print("QWEN4_SELECTION start={d} dense_rows={d} sparse_rows={d}\n", .{ p.start, p.rows - sparse, sparse });
                }
                if (g.in_prefill or n > 128) {
                    if (g.moe) |*m| {
                        m.outputGatePf(try g.encoder(), v[17].buffer, v[17].offset, sub_x, sub_y, g.rounding == .hf, 256);
                        g.prof.addLaunch(1);
                        r += n;
                        continue;
                    }
                }
                const pt: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = @intCast(sub_y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(sub_x.width), .gate_dim = 256 };
                const e_og = try g.encoder();
                try g.pointwise.?.encode(e_og, pt, .{ .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len }, try view(Pointwise.View, sub_x), raw(Pointwise.View, w.qn.buffer), try view(Pointwise.View, sub_y) });
                e_og.barrier();
                g.prof.addLaunch(1);
                r += n;
            }
        }
        /// Shared-growing-paged-KV QSA path (D26): uses the single startup-allocated KV backing
        /// pool + per-slot page-table row (`tf_page_offset`) with zero mid-pass allocations.
        fn indexedPaged(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            const k = &g.attention.?;
            const m = if (g.moe) |*mv| mv else return error.Qwen4PagedMetalKernelsUnavailable;
            const geom = k.geometry;
            const lo = state.kvLayerOffsets(layer);
            const backing = state.kvBacking();
            const pt_buf = state.kvTableBuffer();
            const pt_off = state.kvTableByteOffset();
            const page_bytes = state.kvPageBytes();
            const parts = @import("metal_attention_source.zig").parts;
            var r: usize = 0;
            while (r < x.rows) {
                const n = @min(qsa_plan_rows, x.rows - r);
                const sub_x = if (x.rows <= qsa_plan_rows) x else try x.subRows(r, n);
                const sub_y = if (x.rows <= qsa_plan_rows) y else try y.subRows(r, n);
                const p: @import("cuda_attention.zig").Call = .{ .rows = n, .start = state.base_pos + r, .capacity = state.layout.capacity, .eps = g.c.eps };
                const z = try @import("metal_attention.zig").sizes(geom, p);
                const plan = try @import("attention_plan.zig").Plan.init(geom, p);
                var v: [18]Attention.View = undefined;
                v[0] = try view(Attention.View, sub_x);
                v[1] = raw(Attention.View, w.qn.buffer);
                v[2] = raw(Attention.View, w.kn.buffer);
                v[3] = raw(Attention.View, w.iqn.buffer);
                v[4] = raw(Attention.View, w.ikn.buffer);
                v[5] = raw(Attention.View, g.rope.?);
                const mark = scratch.used;
                defer scratch.rewind(mark) catch unreachable;
                for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| {
                    const buffer = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                    v[i] = try view(Attention.View, buffer);
                }
                const e = try g.encoder();
                // 1. qwen4_attn_prep (Q, K, IQ + RoPE)
                e.setPipeline(k.pipes[0]);
                e.setBuffer(v[0].buffer, v[0].offset, 0);
                e.setBytes(std.mem.sliceAsBytes(plan.positions[0..p.rows]), 1);
                e.setBuffer(v[1].buffer, v[1].offset, 2);
                e.setBuffer(v[2].buffer, v[2].offset, 3);
                e.setBuffer(v[3].buffer, v[3].offset, 4);
                e.setBytes(std.mem.asBytes(&p.eps), 5);
                e.setBuffer(v[5].buffer, v[5].offset, 6);
                e.setBuffer(v[6].buffer, v[6].offset, 7);
                e.setBuffer(v[7].buffer, v[7].offset, 8);
                e.setBuffer(v[10].buffer, v[10].offset, 9);
                e.dispatchGroups(M.Size.of(1, geom.heads + geom.kv + geom.index_heads, p.rows), M.Size.of(256, 1, 1));
                e.barrier();
                // 2. Paged KV + raw index-K scatter into shared pool
                m.qsaStoreKvPaged(
                    e,
                    v[0].buffer,
                    v[0].offset,
                    v[7].buffer,
                    v[7].offset,
                    backing,
                    lo.key_off,
                    lo.value_off,
                    lo.index_off,
                    pt_buf,
                    pt_off,
                    page_bytes,
                    p.rows,
                    p.start,
                    geom.projectionWidth(),
                    geom.heads,
                    geom.kv,
                    geom.index_heads,
                    geom.index_dim,
                );
                // 3. Optional paged index key pooling (ratio raw index rows -> 1 pooled key)
                if (plan.pool_count > 0) {
                    m.qsaIdxPoolPaged(
                        e,
                        backing,
                        lo.index_off,
                        lo.pooled_off,
                        w.ikn.buffer,
                        g.rope.?,
                        pt_buf,
                        pt_off,
                        page_bytes,
                        plan.first_pool,
                        plan.pool_count,
                        geom.index_dim,
                        geom.ratio,
                        geom.rotary,
                        p.eps,
                    );
                }
                // 4 & 5. Indexer scores + top-k selection (bit-exact skip when all rows are dense)
                var any_sparse = false;
                for (0..p.rows) |sr| {
                    if (plan.sparse[sr] != 0) any_sparse = true;
                }
                if (any_sparse or g.trace != null) {
                    const shape = [_]i32{ @intCast(p.rows), @intCast(z.score_stride) };
                    m.qsaIdxScoresPaged(
                        e,
                        v[10].buffer,
                        v[10].offset,
                        backing,
                        lo.pooled_off,
                        plan.complete[0..p.rows],
                        v[13].buffer,
                        v[13].offset,
                        pt_buf,
                        pt_off,
                        page_bytes,
                        p.rows,
                        z.score_stride,
                        geom.index_heads,
                        geom.ratio,
                        geom.top,
                    );
                    e.setPipeline(k.pipes[3]);
                    e.setBuffer(v[13].buffer, v[13].offset, 0);
                    e.setBytes(std.mem.sliceAsBytes(&shape), 1);
                    e.setBytes(std.mem.sliceAsBytes(plan.complete[0..p.rows]), 2);
                    e.setBytes(std.mem.sliceAsBytes(plan.ends[0..p.rows]), 3);
                    e.setBuffer(v[14].buffer, v[14].offset, 4);
                    e.dispatchGroups(M.Size.of(p.rows, 1, 1), M.Size.of(1024, 1, 1));
                    e.barrier();
                }
                const idx_launches: u64 = if (any_sparse or g.trace != null) 2 else 0;
                // 6. Paged QSA attention split-parts + merge
                m.qsaAttnPartsPaged(
                    e,
                    v[6].buffer,
                    v[6].offset,
                    backing,
                    lo.key_off,
                    lo.value_off,
                    v[14].buffer,
                    v[14].offset,
                    plan.keys[0..p.rows],
                    plan.sparse[0..p.rows],
                    v[15].buffer,
                    v[15].offset,
                    v[16].buffer,
                    v[16].offset,
                    pt_buf,
                    pt_off,
                    page_bytes,
                    p.rows,
                    geom.heads,
                    geom.kv,
                    try geom.ids(),
                    parts,
                    0.0625,
                );
                e.setPipeline(k.pipes[5]);
                e.setBuffer(v[15].buffer, v[15].offset, 0);
                e.setBuffer(v[16].buffer, v[16].offset, 1);
                e.setBuffer(v[0].buffer, v[0].offset, 2);
                e.setBuffer(v[17].buffer, v[17].offset, 3);
                e.dispatchGroups(M.Size.of(1, geom.heads, p.rows), M.Size.of(256, 1, 1));
                e.barrier();
                g.prof.addLaunch(4 + idx_launches + @as(u64, @intFromBool(plan.pool_count > 0)));
                // 7. Output gate
                if (g.in_prefill or n > 128) {
                    m.outputGatePf(e, v[17].buffer, v[17].offset, sub_x, sub_y, g.rounding == .hf, 256);
                    g.prof.addLaunch(1);
                } else {
                    const pt: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = @intCast(sub_y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(sub_x.width), .gate_dim = 256 };
                    try g.pointwise.?.encode(e, pt, .{ .{ .buffer = v[17].buffer, .offset = v[17].offset, .len = v[17].len }, try view(Pointwise.View, sub_x), raw(Pointwise.View, w.qn.buffer), try view(Pointwise.View, sub_y) });
                    e.barrier();
                    g.prof.addLaunch(1);
                }
                r += n;
            }
        }
        /// Runs the per-layer lexical (PLE) gate, sliding-tail convolution, and tail capture on-device
        /// inside the active concurrent compute encoder (zero mid-layer blits when 16-byte aligned).
        pub fn ple(g: *Self, _: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const out_span = if (state.prefill_last_only) stateView(Ple.View, try state.row(0, l.ple)) else stateView(Ple.View, try state.rowSpan(l.ple));
            const stride: usize = if (state.prefill_last_only) 0 else state.layout.state_bytes;
            const views = [11]Ple.View{
                try view(Ple.View, projections), try view(Ple.View, h),      raw(Ple.View, w.key_norm.buffer), raw(Ple.View, w.query_norm.buffer), raw(Ple.View, w.conv_norm.buffer),
                try view(Ple.View, gated),       try view(Ple.View, normed), try view(Ple.View, cin),          raw(Ple.View, w.conv),              stateView(Ple.View, try state.current(l.ple)),
                out_span,
            };
            if (g.moe) |*m| {
                const launches = try g.lexical.?.encodeZeroBlit(try g.encoder(), m, h.rows, views, stride);
                if (launches > 0) {
                    g.prof.addLaunch(launches);
                    return;
                }
            }
            try g.lexical.?.encode(g.backend.commands.?, h.rows, views, stride);
            g.prof.addLaunch(2);
            g.prof.addBlit(if (state.prefill_last_only) 1 else h.rows);
        }
    };
}
