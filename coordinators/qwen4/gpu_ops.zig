// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! One dense forward adapter owns tensor layout on both native backends; no host arithmetic substitutes a layer.
const std = @import("std");
const graph = @import("hybrid_graph");
const cfg = @import("config.zig");
const arena_ = @import("arena.zig");
pub fn Ops(comptime G: type) type {
    const B = G.Storage;
    const Model = @import("model.zig").Model(B);
    const Scratch = arena_.Arena(B);
    return struct {
        const Self = @This();
        pub const Tensor = Scratch.Tensor;
        pub const HasDFlash2 = @hasDecl(G, "DFlash2Type");
        pub const DFlash2Ptr = if (HasDFlash2) ?*const G.DFlash2Type else ?*const void;
        const HasDirectBuf = @hasDecl(B.Buffer, "contents");
        const is_metal = @hasDecl(G, "kind") and G.kind == .metal;
        const is_cuda = @hasDecl(G, "kind") and G.kind == .cuda;
        const PendingWb = struct { h: Tensor, branch: Tensor, injection: Tensor };
        const PendingDown = struct { layer: usize, b: graph.Boundary, x: Tensor };
        const PendingUp = struct { layer: usize, b: graph.Boundary, low: Tensor };
        const PendingInj = struct { w: Model.Matrix, out: Tensor };
        const CachedInj = struct { layer: usize, boundary: graph.Boundary, tensor: Tensor };
        const DeferredHcUp = struct { layer: usize, boundary: graph.Boundary, low: Tensor };
        const EmbedTask = struct {
            src: []const u8,
            dst: []u8,
            tokens: []const u32,
            row_bytes: usize,
            r0: usize,
            r1: usize,
            fn run(ctx: *@This()) void {
                var r: usize = ctx.r0;
                while (r < ctx.r1) : (r += 1) {
                    const tok: usize = ctx.tokens[r];
                    @memcpy(ctx.dst[r * ctx.row_bytes ..][0..ctx.row_bytes], ctx.src[tok * ctx.row_bytes ..][0..ctx.row_bytes]);
                }
            }
        };
        pub const PlePrefetch = struct {
            const MaxWorkers = 16;
            const Ctx = struct {
                sp: *const @import("ple_offload.zig").SplitPleTable,
                ids: []const usize,
                out: []u16,
                heads: usize,
                width: usize,
                ple_dim: usize,
                r0: usize,
                r1: usize,
                failed: std.atomic.Value(bool) = .init(false),
            };
            layer: usize,
            rows: usize,
            ids: []usize,
            buf: []u16,
            dev_buf: if (HasDirectBuf) B.Buffer else void = if (HasDirectBuf) undefined else {},
            ctxs: [MaxWorkers]Ctx = undefined,
            threads: [MaxWorkers]?std.Thread = @splat(null),
            n_threads: usize = 0,
            joined: bool = false,

            fn worker(ctx: *Ctx) void {
                var r: usize = ctx.r0;
                while (r < ctx.r1) : (r += 1) {
                    const row_ids = ctx.ids[r * ctx.heads ..][0..ctx.heads];
                    for (row_ids, 0..) |id, j| {
                        const dst = ctx.out[r * ctx.ple_dim + j * ctx.width ..][0..ctx.width];
                        ctx.sp.lookup(id, dst) catch {
                            ctx.failed.store(true, .release);
                            return;
                        };
                    }
                }
            }

            pub fn join(self: *PlePrefetch) bool {
                if (!self.joined) {
                    for (0..self.n_threads) |i| {
                        if (self.threads[i]) |t| {
                            t.join();
                            self.threads[i] = null;
                        }
                    }
                    self.joined = true;
                }
                for (0..self.n_threads) |i| {
                    if (self.ctxs[i].failed.load(.acquire)) return false;
                }
                return true;
            }
        };
        const DecodePlePrefetch = struct {
            layer: usize,
            rows: usize,
            buf: if (HasDirectBuf) B.Buffer else void,
            off: usize,
            nbytes: usize,
            pool: *@import("ple_offload.zig").SplitPleTable.AsyncPool,
        };
        gpu: *G,
        model: *Model,
        scratch: *Scratch,
        host: std.mem.Allocator,
        problem: *cfg.Problem,
        hidden: ?Tensor = null,
        final_h: ?Tensor = null,
        dflash2: DFlash2Ptr = null,
        dflash2_prefill: bool = false,
        head_last_only: bool = false,
        ple_prefetch: ?*PlePrefetch = null,
        dec_ple_prefetch: ?DecodePlePrefetch = null,
        dec_ple_ids: [16 * 32]usize = undefined,
        deferred_rewind: bool = false,
        precomputed_hc_inj: ?Tensor = null,
        pending_hc_inj: ?PendingInj = null,
        pending_hc_down: ?PendingDown = null,
        pending_hc_up: ?PendingUp = null,
        layer_idx: usize = 0,
        layer_mark: usize = 0,
        pending_wb: ?PendingWb = null,
        cached_inj: ?CachedInj = null,
        cached_low_act: ?Tensor = null,
        deferred_hc_up: ?DeferredHcUp = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        trace_layer: ?usize = null,
        trace_scope: []const u8 = "",
        graph_embed: ?Tensor = null,
        graph_ple_buf: ?B.Buffer = null,
        graph_ple_base_off: usize = 0,
        graph_ple_stride: usize = 0,
        pub fn startPlePrefetch(o: *Self, history: []const u32, tokens: []const u32) void {
            if (comptime !is_metal) return;
            if (tokens.len < 32) return;
            const c = o.model.c;
            var ple_layer: ?usize = null;
            for (0..c.layers) |li| {
                if (o.model.layers[li].ple != null) {
                    ple_layer = li;
                    break;
                }
            }
            const li = ple_layer orelse return;
            const w = if (o.model.layers[li].ple) |*wp| wp else return;
            const sp = if (w.split) |*s| s else return;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            const pf = o.host.create(PlePrefetch) catch return;
            const ids = o.host.alloc(usize, tokens.len * heads) catch {
                o.host.destroy(pf);
                return;
            };
            const n_elems = tokens.len * c.ple_dim;
            var dev_buf: if (HasDirectBuf) B.Buffer else void = if (HasDirectBuf) undefined else {};
            const buf: []u16 = if (comptime HasDirectBuf) blk: {
                dev_buf = o.scratch.backend.allocate(n_elems * 2) catch {
                    o.host.free(ids);
                    o.host.destroy(pf);
                    return;
                };
                break :blk @alignCast(std.mem.bytesAsSlice(u16, dev_buf.contents()[0 .. n_elems * 2]));
            } else o.host.alloc(u16, n_elems) catch {
                o.host.free(ids);
                o.host.destroy(pf);
                return;
            };
            const tail = o.host.alloc(u32, c.ngram - 1) catch {
                if (comptime HasDirectBuf) o.scratch.backend.release(dev_buf) else o.host.free(buf);
                o.host.free(ids);
                o.host.destroy(pf);
                return;
            };
            defer o.host.free(tail);
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            for (tokens, 0..) |token, r| {
                w.policy.step(tail, token, ids[r * heads ..][0..heads]) catch {
                    if (comptime HasDirectBuf) o.scratch.backend.release(dev_buf) else o.host.free(buf);
                    o.host.free(ids);
                    o.host.destroy(pf);
                    return;
                };
            }
            const n_workers: usize = @min(PlePrefetch.MaxWorkers, @max(@as(usize, 1), tokens.len / 32));
            pf.* = .{ .layer = li, .rows = tokens.len, .ids = ids, .buf = buf, .dev_buf = dev_buf, .n_threads = n_workers };
            const chunk = (tokens.len + n_workers - 1) / n_workers;
            var spawned: usize = 0;
            for (0..n_workers) |wi| {
                const r0 = wi * chunk;
                const r1 = @min(r0 + chunk, tokens.len);
                if (r0 >= r1) break;
                pf.ctxs[spawned] = .{
                    .sp = sp,
                    .ids = ids,
                    .out = buf,
                    .heads = heads,
                    .width = width,
                    .ple_dim = c.ple_dim,
                    .r0 = r0,
                    .r1 = r1,
                };
                pf.threads[spawned] = std.Thread.spawn(.{}, PlePrefetch.worker, .{&pf.ctxs[spawned]}) catch blk: {
                    PlePrefetch.worker(&pf.ctxs[spawned]);
                    break :blk null;
                };
                spawned += 1;
            }
            pf.n_threads = spawned;
            o.ple_prefetch = pf;
        }
        pub fn startDecodePlePrefetch(o: *Self, items: anytype) void {
            if (comptime !(is_metal and HasDirectBuf and @hasDecl(G, "nextPleStage") and @hasDecl(G, "copyU4"))) return;
            const c = o.model.c;
            if (c.ple_count == 0 or (c.ple_dim & 7) != 0) return;
            const heads = (c.ngram - 1) * c.ngram_heads;
            if (heads == 0 or heads > 32 or c.ngram < 2 or c.ngram > 17) return;
            var total_rows: usize = 0;
            for (items) |it| total_rows += it.tokens.len;
            if (total_rows == 0 or total_rows > 16) return;
            var ple_layer: ?usize = null;
            for (0..c.layers) |li| {
                if (o.model.layers[li].ple != null) {
                    ple_layer = li;
                    break;
                }
            }
            const li = ple_layer orelse return;
            const w = if (o.model.layers[li].ple) |*wp| wp else return;
            const sp = if (w.split) |*s| s else return;
            const pool = sp.pool orelse return;
            const nbytes = total_rows * c.ple_dim * 2;
            var tail_buf: [16]u32 = undefined;
            const tail = tail_buf[0 .. c.ngram - 1];
            var row_idx: usize = 0;
            for (items) |it| {
                const hist = it.state.history();
                @memset(tail, @intCast(c.ple_eos));
                const kept = @min(tail.len, hist.len);
                @memcpy(tail[tail.len - kept ..], hist[hist.len - kept ..]);
                for (it.tokens) |tok| {
                    w.policy.step(tail, tok, o.dec_ple_ids[row_idx * heads ..][0..heads]) catch return;
                    row_idx += 1;
                }
            }
            const stage = o.gpu.nextPleStage(nbytes) orelse return;
            const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.bytes));
            pool.start(sp, o.dec_ple_ids[0 .. total_rows * heads], out_u16);
            o.dec_ple_prefetch = .{
                .layer = li,
                .rows = total_rows,
                .buf = stage.buffer,
                .off = stage.offset,
                .nbytes = nbytes,
                .pool = pool,
            };
        }
        pub fn deinitPlePrefetch(o: *Self) void {
            if (comptime !is_metal) return;
            if (o.dec_ple_prefetch) |dp| {
                dp.pool.wait() catch {};
                o.dec_ple_prefetch = null;
            }
            if (o.ple_prefetch) |pf| {
                _ = pf.join();
                if (comptime HasDirectBuf) {
                    o.scratch.backend.release(pf.dev_buf);
                } else {
                    o.host.free(pf.buf);
                }
                o.host.free(pf.ids);
                o.host.destroy(pf);
                o.ple_prefetch = null;
            }
        }
        inline fn canFuseHcMetal(o: *const Self) bool {
            if (comptime !(is_metal and @hasDecl(G, "hcWbNormInject") and @hasField(G, "in_prefill"))) return false;
            return o.trace == null and o.model.c.streams == 4;
        }
        inline fn canFuseHcCuda(o: *const Self) bool {
            if (comptime !(is_cuda and @hasDecl(G, "hcWbNormInject") and @hasDecl(G, "hcUpMix") and @hasField(G, "in_prefill"))) return false;
            return o.gpu.in_prefill and o.trace == null;
        }
        inline fn canFuseHcDec(o: *const Self) bool {
            if (comptime !(is_cuda and @hasDecl(G, "hcWbNormDec") and @hasDecl(G, "hcDownActInjDec") and @hasDecl(G, "hcUpMixDec") and @hasField(G, "in_prefill"))) return false;
            // A single 16-row verification window fits one tile. Several
            // streams can exceed that width. The projections already tile
            // internally, and writeback launches one block per row/stream.
            // Select the same reduction order for every decode batch.
            if (o.gpu.in_prefill or o.trace != null or !o.gpu.use_hc_fused or o.gpu.hc_wb_norm_dec_fn == null) return false;
            inline for (o.gpu.hc_down_act_inj_dec_r, o.gpu.hc_up_mix_dec_r) |down, up| {
                if (down == null or up == null) return false;
            }
            return true;
        }
        fn flushPendingWb(o: *Self) !void {
            if (o.pending_wb) |wb| {
                o.pending_wb = null;
                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                try o.gpu.writeback(wb.h, wb.branch, wb.injection, wb.h);
            }
            if (comptime is_metal) {
                if (o.deferred_rewind) {
                    o.deferred_rewind = false;
                    try o.scratch.rewind(o.layer_mark);
                }
            }
        }
        fn note(o: *Self, layer: ?usize, scope: []const u8, node: []const u8, x: Tensor) !void {
            const sink = o.trace orelse return;
            var buffer: [192]u8 = undefined;
            try sink.tensor(try @import("node_trace.zig").label(&buffer, layer, scope, node), x);
        }
        fn hcScope(b: graph.Boundary) []const u8 {
            return switch (b) {
                .readout => "model.hyper_connection_mixer",
                .attention => "attn_hyper_connection",
                .mlp => "mlp_hyper_connection",
            };
        }
        fn take(o: *Self, rows: usize, width: usize) !Tensor {
            return o.scratch.take(rows, width, .bf16);
        }
        pub fn project(o: *Self, matrix: Model.Matrix, x: Tensor) !Tensor {
            if (x.width != matrix.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const y = try o.take(x.rows, @intCast(matrix.params.n));
            try o.gpu.project(matrix, x, y);
            return y;
        }
        pub fn embed(o: *Self, tokens: []const u32, hidden: usize, streams: usize) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.embed_ple) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            const h = try o.take(tokens.len, hidden * streams);
            if (comptime is_metal) {
                // Fast GPU-ordered parallel BF16 embed ([rows, hidden] staging + GPU 4-stream broadcast)
                if (comptime HasDirectBuf and @hasDecl(G, "embedBroadcast")) {
                    if (tokens.len >= 32 and (hidden & 3) == 0) {
                        const recipe = o.model.weights.c.quant.of(o.model.embedding, o.problem) catch null;
                        if (recipe != null and recipe.?.format == .bf16) {
                            var kbuf: [320]u8 = undefined;
                            const wname = std.fmt.bufPrint(&kbuf, "{s}.weight", .{o.model.embedding}) catch null;
                            if (wname) |wn| {
                                if (o.model.weights.reader.get(wn)) |w| {
                                    if (w.rank == 2 and w.shape[1] == hidden) {
                                        for (tokens) |token| if (token >= w.shape[0]) return error.TokenOutOfRange;
                                        const row_bytes = hidden * 2;
                                        const src_buf = try o.scratch.backend.allocate(tokens.len * row_bytes);
                                        defer o.scratch.backend.release(src_buf);
                                        const dst_bytes = src_buf.contents()[0 .. tokens.len * row_bytes];
                                        const n_workers: usize = if (tokens.len >= 256) @min(@as(usize, 8), tokens.len / 64) else 1;
                                        if (n_workers <= 1) {
                                            var task: EmbedTask = .{ .src = w.bytes, .dst = dst_bytes, .tokens = tokens, .row_bytes = row_bytes, .r0 = 0, .r1 = tokens.len };
                                            EmbedTask.run(&task);
                                        } else {
                                            var tasks: [8]EmbedTask = undefined;
                                            var threads: [8]?std.Thread = @splat(null);
                                            const chunk = (tokens.len + n_workers - 1) / n_workers;
                                            var spawned: usize = 0;
                                            for (0..n_workers) |wi| {
                                                const r0 = wi * chunk;
                                                const r1 = @min(r0 + chunk, tokens.len);
                                                if (r0 >= r1) break;
                                                tasks[spawned] = .{ .src = w.bytes, .dst = dst_bytes, .tokens = tokens, .row_bytes = row_bytes, .r0 = r0, .r1 = r1 };
                                                if (wi + 1 == n_workers) {
                                                    EmbedTask.run(&tasks[spawned]);
                                                } else {
                                                    threads[spawned] = std.Thread.spawn(.{}, EmbedTask.run, .{&tasks[spawned]}) catch blk: {
                                                        EmbedTask.run(&tasks[spawned]);
                                                        break :blk null;
                                                    };
                                                }
                                                spawned += 1;
                                            }
                                            for (0..spawned) |wi| if (threads[wi]) |t| t.join();
                                        }
                                        try o.gpu.embedBroadcast(src_buf, 0, h);
                                        try o.note(null, "", "embed", h);
                                        o.hidden = h;
                                        o.layer_mark = o.scratch.used;
                                        return h;
                                    }
                                } else |_| {}
                            }
                        }
                    }
                }
                if (comptime @hasDecl(@TypeOf(h.buffer), "contents")) {
                    const direct_safe: bool = blk: {
                        if (comptime @hasField(@TypeOf(o.scratch.backend.*), "commands")) {
                            if (o.scratch.backend.commands) |cmds| {
                                try cmds.poll();
                                // embed() is the first op in graph.forward (o.hidden == null, o.layer_idx == 0);
                                // when no previous CB is in-flight (pending == 0) and no encoder is open on active,
                                // h.buffer has zero pending GPU readers/writers and direct CPU write is race-free.
                                break :blk cmds.pending.items.len == 0 and cmds.encoding == null and o.hidden == null and o.layer_idx == 0 and h.offset == 0;
                            }
                        }
                        break :blk false;
                    };
                    if (direct_safe) {
                        const raw_bytes = h.buffer.contents()[h.offset .. h.offset + tokens.len * streams * hidden * 2];
                        const dst_all: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_bytes));
                        for (tokens, 0..) |token, r| {
                            const dst0 = dst_all[r * streams * hidden ..][0..hidden];
                            try o.model.weights.lookup(o.model.embedding, token, dst0, o.problem);
                            for (1..streams) |s| @memcpy(dst_all[(r * streams + s) * hidden ..][0..hidden], dst0);
                        }
                        try o.note(null, "", "embed", h);
                        o.hidden = h;
                        o.layer_mark = o.scratch.used;
                        return h;
                    }
                }
                if (comptime HasDirectBuf and @hasDecl(G, "nextEmbedStage") and @hasDecl(G, "embedBroadcast")) {
                    if ((hidden & 3) == 0) {
                        const nbytes = tokens.len * hidden * 2;
                        if (o.gpu.nextEmbedStage(nbytes)) |stage| {
                            const dst_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.bytes));
                            for (tokens, 0..) |token, r| {
                                try o.model.weights.lookup(o.model.embedding, token, dst_u16[r * hidden ..][0..hidden], o.problem);
                            }
                            try o.gpu.embedBroadcast(stage.buffer, stage.offset, h);
                            try o.note(null, "", "embed", h);
                            o.hidden = h;
                            o.layer_mark = o.scratch.used;
                            return h;
                        }
                    }
                }
            }
            var fast_done = false;
            if (comptime !is_metal) {
                if (comptime @hasDecl(G, "broadcastStreams")) {
                    if (o.graph_embed) |ge| {
                        fast_done = try o.gpu.broadcastStreams(ge, h, streams);
                    }
                }
                if (comptime @hasDecl(B, "stageSlice") and @hasDecl(B, "writePinned") and @hasDecl(G, "broadcastStreams")) {
                    if (!fast_done and tokens.len >= 16 and (hidden & 7) == 0) {
                        if (try o.scratch.backend.stageSlice(u16, tokens.len * hidden, 0)) |staged| {
                            var kbuf: [320]u8 = undefined;
                            if (std.fmt.bufPrint(&kbuf, "{s}.weight", .{o.model.embedding})) |key| {
                                if (o.model.weights.reader.get(key)) |wt| {
                                    if (wt.dtype == .bf16 and wt.rank == 2 and wt.shape[1] == hidden) {
                                        const row_bytes = hidden * 2;
                                        const dst_bytes = std.mem.sliceAsBytes(staged);
                                        var ok = true;
                                        for (tokens, 0..) |token, r| {
                                            if (token >= wt.shape[0]) {
                                                ok = false;
                                                break;
                                            }
                                            @memcpy(dst_bytes[r * row_bytes ..][0..row_bytes], wt.bytes[@as(usize, token) * row_bytes ..][0..row_bytes]);
                                        }
                                        if (ok) {
                                            const tmp_mark = o.scratch.used;
                                            defer o.scratch.rewind(tmp_mark) catch unreachable;
                                            const tmp = try o.take(tokens.len, hidden);
                                            try o.scratch.backend.writePinned(tmp.buffer, tmp.offset, dst_bytes);
                                            fast_done = try o.gpu.broadcastStreams(tmp, h, streams);
                                        }
                                    }
                                } else |_| {}
                            } else |_| {}
                        }
                    }
                }
            }
            if (!fast_done) {
                const all = try o.host.alloc(u16, tokens.len * streams * hidden);
                defer o.host.free(all);
                for (tokens, 0..) |token, r| {
                    const dst0 = all[r * streams * hidden ..][0..hidden];
                    try o.model.weights.lookup(o.model.embedding, token, dst0, o.problem);
                    for (1..streams) |s| @memcpy(all[(r * streams + s) * hidden ..][0..hidden], dst0);
                }
                try o.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(all));
            }
            try o.note(null, "", "embed", h);
            o.hidden = h;
            o.layer_mark = o.scratch.used;
            return h;
        }
        fn hc(o: *Self, layer: usize, b: graph.Boundary) Model.Hc {
            return switch (b) {
                .readout => o.model.readout,
                .attention => o.model.layers[layer].attention,
                .mlp => o.model.layers[layer].mlp,
            };
        }
        pub fn hcNorm(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, hidden: usize, eps: f32) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            if (hidden != o.model.c.hidden or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            if (b == .readout) o.final_h = h;
            if (comptime is_metal and @hasDecl(G, "hcWbNormInject")) {
                if (o.canFuseHcMetal()) {
                    const norm_bytes = try std.math.mul(usize, try std.math.mul(usize, h.rows, h.width), 2);
                    const inj_bytes = try std.math.mul(usize, try std.math.mul(usize, h.rows, o.model.c.streams), 2);
                    if (o.deferred_rewind) {
                        if (o.pending_wb) |wb| {
                            const need_end = o.layer_mark + norm_bytes + inj_bytes + 512;
                            if (need_end > wb.branch.offset or need_end > wb.injection.offset) {
                                try o.flushPendingWb();
                            } else {
                                o.deferred_rewind = false;
                                try o.scratch.rewind(o.layer_mark);
                            }
                        } else {
                            o.deferred_rewind = false;
                            try o.scratch.rewind(o.layer_mark);
                        }
                    }
                    const wb = o.pending_wb;
                    o.pending_wb = null;
                    const out = try o.take(h.rows, h.width);
                    const hc_w = o.hc(layer, b);
                    const fuse_inj = (b != .readout) and (hc_w.inject != null) and (hc_w.inject.?.params.format == .bf16);
                    const defer_inj_to_down = fuse_inj and (!o.gpu.in_prefill or h.rows <= 16) and (h.width & 7) == 0 and hc_w.down.params.format == .bf16;
                    const inj_out: ?Tensor = if (fuse_inj) try o.take(h.rows, o.model.c.streams) else null;
                    try o.gpu.hcWbNormInject(
                        h,
                        if (wb) |w| w.branch else null,
                        if (wb) |w| w.injection else null,
                        hc_w.norm,
                        out,
                        if (fuse_inj and !defer_inj_to_down) hc_w.inject else null,
                        if (fuse_inj and !defer_inj_to_down) inj_out else null,
                        eps,
                    );
                    o.precomputed_hc_inj = inj_out;
                    o.pending_hc_inj = if (defer_inj_to_down) .{ .w = hc_w.inject.?, .out = inj_out.? } else null;
                    o.trace_layer = if (b == .readout) null else layer;
                    o.trace_scope = hcScope(b);
                    return out;
                }
            }
            if (comptime is_cuda and @hasDecl(G, "hcWbNormDec")) {
                if (o.canFuseHcDec() and o.model.c.hidden <= 4096 and (o.model.c.hidden & 7) == 0 and o.model.c.streams <= 8) {
                    const hc_w = o.hc(layer, b);
                    if (hc_w.norm.prepared) {
                        var wb_opt: ?PendingWb = null;
                        if (o.pending_wb) |wb| {
                            if (wb.h.offset == h.offset and wb.h.rows == h.rows and wb.h.width == h.width) {
                                wb_opt = wb;
                                o.pending_wb = null;
                            } else {
                                try o.flushPendingWb();
                            }
                        }
                        const out = try o.take(h.rows, h.width);
                        if (try o.gpu.hcWbNormDec(
                            h,
                            if (wb_opt) |wb| wb.branch else null,
                            if (wb_opt) |wb| wb.injection else null,
                            hc_w.norm,
                            out,
                            eps,
                        )) {
                            return out;
                        }
                        if (wb_opt) |wb| try o.gpu.writeback(wb.h, wb.branch, wb.injection, wb.h);
                    }
                }
            }
            if (comptime is_cuda and @hasDecl(G, "hcWbNormInject")) {
                if (o.canFuseHcCuda() and o.gpu.use_hc_fused and o.gpu.hc_wb_norm_inject_fn != null and o.model.c.hidden <= 4096 and (o.model.c.hidden & 7) == 0 and o.model.c.streams <= 8) {
                    const hc_w = o.hc(layer, b);
                    if (hc_w.norm.prepared) {
                        var wb_opt: ?PendingWb = null;
                        if (o.pending_wb) |wb| {
                            if (wb.h.offset == h.offset and wb.h.rows == h.rows and wb.h.width == h.width) {
                                wb_opt = wb;
                                o.pending_wb = null;
                            } else {
                                try o.flushPendingWb();
                            }
                        }
                        const want_inj = (hc_w.inject != null and hc_w.inject.?.params.format == .bf16);
                        const next_inj: ?Tensor = if (want_inj) try o.take(h.rows, o.model.c.streams) else null;
                        const out = try o.take(h.rows, h.width);
                        if (try o.gpu.hcWbNormInject(
                            h,
                            if (wb_opt) |wb| wb.branch else null,
                            if (wb_opt) |wb| wb.injection else null,
                            hc_w.norm,
                            if (want_inj) hc_w.inject else null,
                            out,
                            next_inj,
                            eps,
                            true,
                        )) {
                            if (next_inj) |ni| o.cached_inj = .{ .layer = layer, .boundary = b, .tensor = ni };
                            return out;
                        }
                        if (wb_opt) |wb| try o.gpu.writeback(wb.h, wb.branch, wb.injection, wb.h);
                    }
                }
            }
            try o.flushPendingWb();
            const sums = try o.scratch.take(h.rows, h.width / 256, .f32);
            const out = try o.take(h.rows, h.width);
            try o.gpu.hcNorm(o.hc(layer, b).norm, h, sums, out, eps);
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = hcScope(b);
            try o.note(o.trace_layer, o.trace_scope, "sums", sums);
            try o.note(o.trace_layer, o.trace_scope, "norm", out);
            return out;
        }
        pub fn hcProject(o: *Self, layer: usize, b: graph.Boundary, p: graph.Projection, x: Tensor) !Tensor {
            if (comptime is_cuda) {
                if (p == .down) {
                    if (comptime @hasDecl(G, "hcDownActInjDec")) {
                        if (o.canFuseHcDec() and (x.width & 7) == 0) {
                            const h = o.hc(layer, b);
                            const want_inj = (h.inject != null and h.inject.?.params.format == .bf16);
                            if (h.down.params.format == .bf16 and (h.inject == null or want_inj)) {
                                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
                                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                                const out_low = try o.take(x.rows, @intCast(h.down.params.n));
                                const out_inj: ?Tensor = if (want_inj) try o.take(x.rows, o.model.c.streams) else null;
                                if (try o.gpu.hcDownActInjDec(x, h.down, if (want_inj) h.inject else null, out_low, out_inj)) {
                                    o.cached_low_act = out_low;
                                    if (out_inj) |ni| o.cached_inj = .{ .layer = layer, .boundary = b, .tensor = ni };
                                    return out_low;
                                }
                            }
                        }
                    }
                }
                if (p == .inject) {
                    if (o.cached_inj) |ci| {
                        if (ci.layer == layer and ci.boundary == b) return ci.tensor;
                    }
                }
                if (p == .up) {
                    if (comptime @hasDecl(G, "hcUpMixDec")) {
                        if (o.canFuseHcDec() and o.model.c.lowrank == 256 and o.hc(layer, b).up.params.format == .bf16) {
                            o.deferred_hc_up = .{ .layer = layer, .boundary = b, .low = x };
                            return x;
                        }
                    }
                    if (comptime @hasDecl(G, "hcUpMix")) {
                        if (o.canFuseHcCuda() and o.gpu.use_hc_fused and o.gpu.hc_up_mix_fn != null and o.model.c.lowrank == 256 and (o.model.c.hidden & 7) == 0 and o.hc(layer, b).up.params.format == .bf16) {
                            o.deferred_hc_up = .{ .layer = layer, .boundary = b, .low = x };
                            return x;
                        }
                    }
                }
            }
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            const h = o.hc(layer, b);
            if (comptime is_metal) {
                if (o.canFuseHcMetal()) {
                    if (p == .inject) {
                        if (o.precomputed_hc_inj) |inj| return inj;
                    } else if (p == .down) {
                        if ((comptime @hasDecl(G, "hcDownAct")) and
                            h.down.params.format == .bf16 and
                            (x.width & 7) == 0 and
                            (!o.gpu.in_prefill or x.rows <= 16 or
                                ((comptime @hasDecl(G, "hasNax")) and o.gpu.hasNax() and (o.model.c.lowrank % 64) == 0 and (x.width % 64) == 0)))
                        {
                            o.pending_hc_down = .{ .layer = layer, .b = b, .x = x };
                            return x;
                        }
                    } else if (p == .up) {
                        if ((comptime @hasDecl(G, "hcUpMix")) and
                            h.up.params.format == .bf16 and
                            (x.width & 7) == 0 and
                            (!o.gpu.in_prefill or x.rows <= 16 or
                                ((comptime @hasDecl(G, "hasNax")) and o.gpu.hasNax() and (o.model.c.hidden % 128) == 0 and (x.width % 64) == 0)))
                        {
                            o.pending_hc_up = .{ .layer = layer, .b = b, .low = x };
                            return x;
                        }
                    }
                }
            }
            const out = try o.project(switch (p) {
                .down => h.down,
                .up => h.up,
                .inject => h.inject orelse return error.Qwen4InjectionMissing,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(if (b == .readout) null else layer, hcScope(b), if (p == .inject) "raw_inject" else @tagName(p), out);
            return out;
        }
        pub fn hcActivate(o: *Self, x: Tensor, streams: usize) !Tensor {
            if (comptime is_metal and @hasDecl(G, "hcDownAct")) {
                if (o.pending_hc_down) |pd| {
                    o.pending_hc_down = null;
                    const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
                    defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                    if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
                    const hc_w = o.hc(pd.layer, pd.b);
                    const out = try o.take(pd.x.rows, @intCast(hc_w.down.params.n));
                    const pinj = o.pending_hc_inj;
                    o.pending_hc_inj = null;
                    if (try o.gpu.hcDownAct(
                        hc_w.down,
                        pd.x,
                        out,
                        streams,
                        if (pinj) |pi| pi.w else null,
                        if (pinj) |pi| pi.out else null,
                    )) return out;
                    if (pinj) |pi| {
                        const raw_inj = try o.project(pi.w, pd.x);
                        try o.gpu.hcActivation(raw_inj, pi.out, streams, true);
                    }
                    const down = try o.project(hc_w.down, pd.x);
                    try o.gpu.hcActivation(down, out, streams, false);
                    return out;
                }
            }
            if (comptime is_cuda) {
                if (o.cached_low_act) |cla| {
                    if (cla.offset == x.offset) {
                        o.cached_low_act = null;
                        return x;
                    }
                }
            }
            return o.activate(x, streams, false);
        }
        pub fn hcInjection(o: *Self, x: Tensor, streams: usize) !Tensor {
            if (comptime is_metal) {
                if (o.precomputed_hc_inj) |inj| {
                    o.precomputed_hc_inj = null;
                    if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
                    return inj;
                }
            }
            if (comptime is_cuda) {
                if (o.cached_inj) |ci| {
                    if (ci.tensor.offset == x.offset) {
                        o.cached_inj = null;
                        return x;
                    }
                }
            }
            return o.activate(x, streams, true);
        }
        fn activate(o: *Self, x: Tensor, streams: usize, injection: bool) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
            const out = try o.take(x.rows, x.width);
            try o.gpu.hcActivation(x, out, streams, injection);
            try o.note(o.trace_layer, o.trace_scope, if (injection) "injection" else "low", out);
            return out;
        }
        pub fn hcMix(o: *Self, up: Tensor, normed: Tensor, streams: usize) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            if (comptime is_metal and @hasDecl(G, "hcUpMix")) {
                if (o.pending_hc_up) |pu| {
                    o.pending_hc_up = null;
                    if (streams != o.model.c.streams or pu.low.rows != normed.rows) return error.Qwen4HcGeometry;
                    const hc_w = o.hc(pu.layer, pu.b);
                    const out = try o.take(normed.rows, o.model.c.hidden);
                    if (try o.gpu.hcUpMix(hc_w.up, pu.low, normed, out, streams)) return out;
                    const up_real = try o.project(hc_w.up, pu.low);
                    const sums = try o.scratch.take(normed.rows, o.model.c.hidden / 32, .f32);
                    try o.gpu.hcMix(up_real, normed, out, sums);
                    return out;
                }
            }
            if (comptime is_cuda and @hasDecl(G, "hcUpMixDec")) {
                if (o.deferred_hc_up) |du| {
                    if (o.canFuseHcDec()) {
                        o.deferred_hc_up = null;
                        if (streams != o.model.c.streams or du.low.rows != normed.rows) return error.Qwen4HcGeometry;
                        const out = try o.take(normed.rows, o.model.c.hidden);
                        if (try o.gpu.hcUpMixDec(du.low, o.hc(du.layer, du.boundary).up, normed, out)) {
                            return out;
                        }
                        return error.Qwen4HcGeometry;
                    }
                }
            }
            if (comptime is_cuda and @hasDecl(G, "hcUpMix")) {
                if (o.deferred_hc_up) |du| {
                    o.deferred_hc_up = null;
                    if (streams != o.model.c.streams or du.low.rows != normed.rows) return error.Qwen4HcGeometry;
                    const out = try o.take(normed.rows, o.model.c.hidden);
                    if (try o.gpu.hcUpMix(du.low, o.hc(du.layer, du.boundary).up, normed, out)) {
                        return out;
                    }
                    return error.Qwen4HcGeometry;
                }
            }
            if (streams != o.model.c.streams or up.rows != normed.rows or up.width != normed.width) return error.Qwen4HcGeometry;
            const out = try o.take(up.rows, o.model.c.hidden);
            const sums = try o.scratch.take(up.rows, o.model.c.hidden / 32, .f32);
            try o.gpu.hcMix(up, normed, out, sums);
            try o.note(o.trace_layer, o.trace_scope, "mix", out);
            return out;
        }
        pub fn writeback(o: *Self, h: Tensor, branch: Tensor, injection: Tensor) !Tensor {
            if (comptime is_cuda and @hasDecl(G, "hcWbNormDec")) {
                if (o.canFuseHcDec() and o.model.c.hidden <= 4096 and (o.model.c.hidden & 7) == 0 and o.model.c.streams <= 8) {
                    try o.flushPendingWb();
                    o.pending_wb = .{ .h = h, .branch = branch, .injection = injection };
                    return h;
                }
            }
            if (comptime is_cuda and @hasDecl(G, "hcWbNormInject")) {
                if (o.canFuseHcCuda() and o.gpu.use_hc_fused and o.gpu.hc_wb_norm_inject_fn != null and o.model.c.hidden <= 4096 and (o.model.c.hidden & 7) == 0 and o.model.c.streams <= 8) {
                    try o.flushPendingWb();
                    o.pending_wb = .{ .h = h, .branch = branch, .injection = injection };
                    return h;
                }
            }
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.hc) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            if (comptime is_metal) {
                if (o.canFuseHcMetal()) {
                    try o.flushPendingWb();
                    o.pending_wb = .{ .h = h, .branch = branch, .injection = injection };
                    return h;
                }
            }
            // The residual is the only live input after its boundary, so this is the declared exact in-place view.
            try o.gpu.writeback(h, branch, injection, h);
            try o.note(o.trace_layer, o.trace_scope, "residual", h);
            return h;
        }
        pub fn denseProject(o: *Self, layer: usize, p: graph.Projection, x: Tensor) !Tensor {
            const d = o.model.layers[layer].dense;
            const out = try o.project(switch (p) {
                .gate => d.gate,
                .value => d.up,
                .output => d.down,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(layer, "mlp", if (p == .value) "up" else @tagName(p), out);
            return out;
        }
        pub fn swiglu(o: *Self, gate: Tensor, up: Tensor) !Tensor {
            if (gate.rows != up.rows or gate.width != up.width) return error.Qwen4DenseShape;
            const out = try o.take(gate.rows, gate.width);
            try o.gpu.swiglu(gate, up, out);
            try o.note(o.trace_layer, "mlp", "act", out);
            return out;
        }
        /// Different quantization recipes project separately; strided BF16 GEMV writes directly in decode/verify.
        pub fn pack(o: *Self, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.attn_pack) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            var width: usize = 0;
            for (matrices) |m| width = try std.math.add(usize, width, @intCast(m.params.n));
            const out = try o.take(x.rows, width);
            const mark = o.scratch.used;
            var col: usize = 0;
            var mi: usize = 0;
            var need_barrier = false;
            while (mi < matrices.len) {
                const m = matrices[mi];
                const n_w: usize = @intCast(m.params.n);
                if ((comptime @hasDecl(G, "projectSmallNPair")) and mi + 1 < matrices.len and
                    m.params.format == .bf16 and matrices[mi + 1].params.format == .bf16 and
                    n_w == @as(usize, @intCast(matrices[mi + 1].params.n)) and n_w <= 48)
                {
                    if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                    const ok = if (comptime @hasDecl(G, "projectSmallNPairNoBarrier"))
                        try o.gpu.projectSmallNPairNoBarrier(m, matrices[mi + 1], x, out, col)
                    else
                        try o.gpu.projectSmallNPair(m, matrices[mi + 1], x, out, col);
                    if (ok) {
                        if (comptime @hasDecl(G, "projectSmallNPairNoBarrier")) need_barrier = true;
                        col += n_w * 2;
                        mi += 2;
                        continue;
                    }
                }
                const direct_strided = comptime @hasDecl(G, "projectStrided");
                if (direct_strided and m.params.format == .bf16) {
                    if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                    if (comptime @hasDecl(G, "projectStridedNoBarrier")) {
                        try o.gpu.projectStridedNoBarrier(m, x, out, col);
                        need_barrier = true;
                    } else {
                        try o.gpu.projectStrided(m, x, out, col);
                    }
                    col += n_w;
                    mi += 1;
                    continue;
                }
                if (need_barrier) {
                    if (comptime @hasDecl(G, "barrier")) try o.gpu.barrier();
                    need_barrier = false;
                }
                const y = try o.project(m, x);
                if (comptime @hasDecl(G, "packSlice")) {
                    if (x.rows > 1) {
                        try o.gpu.packSlice(y, out, col);
                    } else {
                        try o.scratch.backend.copy(out.buffer, out.offset + col * 2, y.buffer, y.offset, y.width * 2);
                    }
                } else {
                    for (0..x.rows) |r| try o.scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                }
                col += y.width;
                try o.scratch.rewind(mark);
                mi += 1;
            }
            if (need_barrier) {
                if (comptime @hasDecl(G, "barrier")) try o.gpu.barrier();
            }
            return out;
        }
        pub fn delta(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            if (comptime HasDFlash2) {
                if (o.dflash2) |df| {
                    try df.tapAttnIn(o.gpu, layer, x.buffer, x.offset, x.rows, o.dflash2_prefill);
                }
            }
            const w = switch (o.model.layers[layer].mixer) {
                .linear => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = blk: {
                if (comptime @hasDecl(G, "hasPackedProj") and @hasDecl(G, "projectPacked")) {
                    if (o.gpu.hasPackedProj(layer)) {
                        const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.attn_pack) else {};
                        defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                        const width = @as(usize, @intCast(w.qkv.params.n)) + @as(usize, @intCast(w.z.params.n)) + @as(usize, @intCast(w.b.params.n)) + @as(usize, @intCast(w.a.params.n));
                        const packed_out = try o.take(x.rows, width);
                        if (try o.gpu.projectPacked(layer, x, packed_out)) break :blk packed_out;
                    }
                }
                break :blk try o.pack(x, &.{ w.qkv, w.z, w.b, w.a });
            };
            try o.note(layer, "linear_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.valueWidth());
            const sums = try o.scratch.take(x.rows, o.model.c.valueWidth() / 32, .f32);
            {
                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.gdn_core) else {};
                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments()) |seg| {
                        const n = seg.tokens.len;
                        if (comptime @hasDecl(G, "deltaScratch")) {
                            try o.gpu.deltaScratch(o.scratch, w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                        } else {
                            try o.gpu.delta(w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                        }
                        off += n;
                    }
                } else if (comptime @hasDecl(G, "deltaScratch")) {
                    try o.gpu.deltaScratch(o.scratch, w, state, layer, input, out, sums);
                } else {
                    try o.gpu.delta(w, state, layer, input, out, sums);
                }
            }
            try state.captured(layer);
            try o.note(layer, "linear_attn", "gated", out);
            const y = blk: {
                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.attn_pack) else {};
                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                break :blk try o.project(w.out, out);
            };
            try o.note(layer, "linear_attn", "output", y);
            return y;
        }
        pub fn indexed(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            if (comptime HasDFlash2) {
                if (o.dflash2) |df| {
                    try df.tapAttnIn(o.gpu, layer, x.buffer, x.offset, x.rows, o.dflash2_prefill);
                }
            }
            const w = switch (o.model.layers[layer].mixer) {
                .indexed => |w| w,
                else => return error.Qwen4LayerKind,
            };
            const input = blk: {
                if (comptime @hasDecl(G, "hasPackedProj") and @hasDecl(G, "projectPacked")) {
                    if (o.gpu.hasPackedProj(layer)) {
                        const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.attn_pack) else {};
                        defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                        const width = @as(usize, @intCast(w.q.params.n)) + @as(usize, @intCast(w.k.params.n)) + @as(usize, @intCast(w.v.params.n)) + @as(usize, @intCast(w.index.params.n));
                        const packed_out = try o.take(x.rows, width);
                        if (try o.gpu.projectPacked(layer, x, packed_out)) break :blk packed_out;
                    }
                }
                break :blk try o.pack(x, &.{ w.q, w.k, w.v, w.index });
            };
            try o.note(layer, "self_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.heads * o.model.c.head_dim);
            {
                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.qsa_core) else {};
                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments(), 0..) |seg, seg_i| {
                        if (comptime @hasField(G, "graph_seg_idx")) o.gpu.graph_seg_idx = seg_i;
                        const n = seg.tokens.len;
                        try o.gpu.indexed(o.scratch, w, seg.state, layer, try input.subRows(off, n), try out.subRows(off, n));
                        off += n;
                    }
                } else {
                    if (comptime @hasField(G, "graph_seg_idx")) o.gpu.graph_seg_idx = 0;
                    try o.gpu.indexed(o.scratch, w, state, layer, input, out);
                }
            }
            try state.captured(layer);
            try o.note(layer, "self_attn", "gated", out);
            const y = blk: {
                const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.attn_pack) else {};
                defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
                break :blk try o.project(w.out, out);
            };
            try o.note(layer, "self_attn", "output", y);
            return y;
        }
        pub fn ple(o: *Self, layer: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            try o.flushPendingWb();
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.embed_ple) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            // Early command-buffer split (Metal-only): kick off embed + Layers 0..1 on the GPU immediately so
            // they execute in parallel with PLE prefetch join + Layers 2..39 CPU encoding!
            if (comptime is_metal and @hasField(G, "in_prefill") and @hasField(G, "prof") and @hasDecl(G, "submit") and @hasDecl(G, "begin")) {
                if (o.gpu.in_prefill and !o.gpu.prof.active and tokens.len >= 512) {
                    try o.gpu.submit();
                    try o.gpu.begin();
                }
            }
            const w = o.model.layers[layer].ple orelse return error.Qwen4PleMissing;
            const c = o.model.c;
            const embedding: Tensor = if (comptime is_metal) blk: {
                const emb = try o.take(tokens.len, c.ple_dim);
                var used_prefetch = false;
                if (comptime HasDirectBuf and @hasDecl(G, "copyU4")) {
                    if (o.dec_ple_prefetch) |dp| {
                        if (dp.layer == layer and dp.rows == tokens.len) {
                            o.dec_ple_prefetch = null;
                            try dp.pool.wait();
                            try o.gpu.copyU4(dp.buf, dp.off, emb.buffer, emb.offset, dp.nbytes);
                            used_prefetch = true;
                        }
                    }
                }
                if (!used_prefetch) {
                    if (o.ple_prefetch) |pf| {
                        if (pf.layer == layer and pf.rows == tokens.len) {
                            const ok = pf.join();
                            if (ok) {
                                if (comptime HasDirectBuf) {
                                    try o.scratch.backend.copy(emb.buffer, emb.offset, pf.dev_buf, 0, tokens.len * c.ple_dim * 2);
                                } else {
                                    try o.scratch.backend.write(emb.buffer, emb.offset, std.mem.sliceAsBytes(pf.buf));
                                }
                                used_prefetch = true;
                            }
                            o.deinitPlePrefetch();
                        }
                    }
                }
                if (!used_prefetch) {
                    try o.lexicalAll(w, state, tokens, emb);
                }
                break :blk emb;
            } else if (o.graph_ple_buf) |gpb| blk: {
                var ple_idx: usize = 0;
                for (0..layer) |li| {
                    if (o.model.layers[li].ple != null) ple_idx += 1;
                }
                break :blk .{
                    .buffer = gpb,
                    .offset = o.graph_ple_base_off + ple_idx * o.graph_ple_stride,
                    .rows = tokens.len,
                    .width = c.ple_dim,
                    .kind = .bf16,
                };
            } else blk: {
                const emb = try o.take(tokens.len, c.ple_dim);
                if (@hasDecl(@TypeOf(state.*), "segments")) {
                    var off: usize = 0;
                    for (state.segments()) |seg| {
                        try o.lexicalRows(w, seg.state.history(), seg.tokens, emb, off);
                        off += seg.tokens.len;
                    }
                } else try o.lexicalRows(w, state.history(), tokens, emb, 0);
                break :blk emb;
            };
            try o.note(layer, "ple", "embedding", embedding);
            const projections = try o.pack(embedding, &.{ w.key, w.value });
            try o.note(layer, "ple", "projections", projections);
            const gated = try o.take(h.rows, h.width);
            const normed = try o.take(h.rows, h.width);
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    const n = seg.tokens.len;
                    const cin = try o.take(tail_rows + n, h.width);
                    try o.gpu.ple(o.scratch, w, seg.state, layer, try projections.subRows(off, n), try h.subRows(off, n), try gated.subRows(off, n), try normed.subRows(off, n), cin);
                    off += n;
                }
            } else {
                const cin = try o.take(tail_rows + h.rows, h.width);
                try o.gpu.ple(o.scratch, w, state, layer, projections, h, gated, normed, cin);
            }
            try o.note(layer, "ple", "gated", gated);
            try o.note(layer, "ple", "normed", normed);
            try o.note(layer, "ple", "residual", h);
            return h;
        }
        fn fillLexicalRows(
            o: *Self,
            w: Model.Ple,
            history: []const u32,
            tokens: []const u32,
            out_u16: []u16,
            ids: []usize,
            tail: []u32,
        ) !void {
            const c = o.model.c;
            const width = c.ple_dim / ids.len;
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            for (tokens, 0..) |token, r| {
                try w.policy.step(tail, token, ids);
                for (ids, 0..) |id, j| {
                    const dst = out_u16[r * c.ple_dim + j * width ..][0..width];
                    if (w.split) |*sp| {
                        try sp.lookup(id, dst);
                    } else {
                        try o.model.weights.lookup(w.table, id, dst, o.problem);
                    }
                }
            }
        }
        pub fn lookupLexicalInto(host: std.mem.Allocator, model: *Model, problem: *cfg.Problem, w: Model.Ple, history: []const u32, tokens: []const u32, all: []u16) !void {
            if (tokens.len == 0) return;
            const c = model.c;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            const tail = try host.alloc(u32, c.ngram - 1);
            defer host.free(tail);
            @memset(tail, @intCast(c.ple_eos));
            const kept = @min(tail.len, history.len);
            @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
            if (w.split) |*sp| {
                const all_ids = try host.alloc(usize, tokens.len * heads);
                defer host.free(all_ids);
                for (tokens, 0..) |token, r| {
                    try w.policy.step(tail, token, all_ids[r * heads ..][0..heads]);
                }
                try sp.lookupBatch(all_ids, all);
            } else {
                const ids = try host.alloc(usize, heads);
                defer host.free(ids);
                for (tokens, 0..) |token, r| {
                    try w.policy.step(tail, token, ids);
                    for (ids, 0..) |id, j| {
                        const dst = all[r * c.ple_dim + j * width ..][0..width];
                        try model.weights.lookup(w.table, id, dst, problem);
                    }
                }
            }
        }
        fn lexicalAll(o: *Self, w: Model.Ple, state: anytype, tokens: []const u32, embedding: Tensor) !void {
            const c = o.model.c;
            const total_rows: usize = if (@hasDecl(@TypeOf(state.*), "segments")) blk: {
                var n: usize = 0;
                for (state.segments()) |seg| n += seg.tokens.len;
                break :blk n;
            } else tokens.len;
            if (total_rows == 0) return;
            if (total_rows > embedding.rows) return error.Qwen4PleGeometry;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const ids = try o.host.alloc(usize, heads);
            defer o.host.free(ids);
            const tail = try o.host.alloc(u32, c.ngram - 1);
            defer o.host.free(tail);
            const nbytes = total_rows * c.ple_dim * 2;
            if (comptime HasDirectBuf and @hasDecl(G, "nextPleStage") and @hasDecl(G, "copyU4")) {
                if ((nbytes & 15) == 0 and (embedding.offset & 15) == 0) {
                    if (o.gpu.nextPleStage(nbytes)) |stage| {
                        const out_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, stage.bytes));
                        if (@hasDecl(@TypeOf(state.*), "segments")) {
                            var off: usize = 0;
                            for (state.segments()) |seg| {
                                try o.fillLexicalRows(w, seg.state.history(), seg.tokens, out_u16[off * c.ple_dim ..][0 .. seg.tokens.len * c.ple_dim], ids, tail);
                                off += seg.tokens.len;
                            }
                        } else {
                            try o.fillLexicalRows(w, state.history(), tokens, out_u16, ids, tail);
                        }
                        try o.gpu.copyU4(stage.buffer, stage.offset, embedding.buffer, embedding.offset, nbytes);
                        return;
                    }
                }
            }
            const all = try o.host.alloc(u16, total_rows * c.ple_dim);
            defer o.host.free(all);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    try o.fillLexicalRows(w, seg.state.history(), seg.tokens, all[off * c.ple_dim ..][0 .. seg.tokens.len * c.ple_dim], ids, tail);
                    off += seg.tokens.len;
                }
            } else {
                try o.fillLexicalRows(w, state.history(), tokens, all, ids, tail);
            }
            try o.scratch.backend.write(embedding.buffer, embedding.offset, std.mem.sliceAsBytes(all));
        }
        fn lexicalRows(o: *Self, w: Model.Ple, history: []const u32, tokens: []const u32, embedding: Tensor, offset: usize) !void {
            if (tokens.len == 0) return;
            const c = o.model.c;
            const pinned_all: ?[]u16 = if (comptime @hasDecl(B, "stageSlice") and @hasDecl(B, "writePinned"))
                (if (tokens.len >= 16) try o.scratch.backend.stageSlice(u16, tokens.len * c.ple_dim, 1) else null)
            else
                null;
            const heap_all: ?[]u16 = if (pinned_all == null) try o.host.alloc(u16, tokens.len * c.ple_dim) else null;
            defer if (heap_all) |ha| o.host.free(ha);
            const all = pinned_all orelse heap_all.?;
            try lookupLexicalInto(o.host, o.model, o.problem, w, history, tokens, all);
            if (comptime @hasDecl(B, "writePinned")) {
                if (pinned_all != null) {
                    try o.scratch.backend.writePinned(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(all));
                    return;
                }
            }
            try o.scratch.backend.write(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(all));
        }
        pub fn head(o: *Self, x: Tensor) !Tensor {
            const ptok = if (comptime @hasField(G, "prof")) o.gpu.prof.begin(.head) else {};
            defer if (comptime @hasField(G, "prof")) o.gpu.prof.end(ptok);
            try o.flushPendingWb();
            const inp = if (o.head_last_only and x.rows > 1) try x.subRows(x.rows - 1, 1) else x;
            const y = try o.project(o.model.head, inp);
            try o.note(null, "", "head", y);
            return y;
        }
        pub fn routed(o: *Self, layer: usize, x: Tensor) !Tensor {
            if (@hasDecl(G, "routed")) {
                const moe_w = o.model.layers[layer].moe orelse return error.Qwen4RoutedLayer;
                return o.gpu.routed(o.scratch, moe_w, layer, x);
            }
            return error.Qwen4RoutedLayer;
        }
        fn earlyDecodeSplitEnabled() bool {
            const Cache = struct {
                var state: std.atomic.Value(u8) = .init(0); // 0=unset, 1=disabled, 2=enabled
            };
            const v = Cache.state.load(.acquire);
            if (v != 0) return v == 2;
            const enabled = if (std.c.getenv("AFD_METAL_EARLY_SPLIT")) |raw| (raw[0] != '0') else true;
            Cache.state.store(if (enabled) 2 else 1, .release);
            return enabled;
        }
        /// Every boundary writes the persistent residual in place before temporary ranges can be reused.
        pub fn finishLayer(o: *Self, h: Tensor) !void {
            if (comptime is_cuda) {
                if (comptime @hasDecl(G, "stashPendingWb")) {
                    if (o.pending_wb) |wb| {
                        const next_layer = o.layer_idx + 1;
                        const df_needs_end_tap = if (comptime HasDFlash2) (if (o.dflash2) |df| df.tap_mode < 3 else false) else false;
                        const can_carry = (!df_needs_end_tap and o.trace == null and next_layer < o.model.c.layers and !o.model.c.ple[next_layer]);
                        if (can_carry) {
                            if (try o.gpu.stashPendingWb(wb.branch, wb.injection)) |st| {
                                o.pending_wb = .{ .h = wb.h, .branch = st.branch, .injection = st.injection };
                            } else {
                                try o.flushPendingWb();
                            }
                        } else {
                            try o.flushPendingWb();
                        }
                    }
                } else {
                    try o.flushPendingWb();
                }
                o.cached_inj = null;
                o.cached_low_act = null;
                o.deferred_hc_up = null;
                const live = o.hidden orelse return error.Qwen4ResidualMissing;
                if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
                if (comptime HasDFlash2) {
                    if (o.dflash2) |df| {
                        try df.tapLayer(o.gpu, o.layer_idx, h.buffer, h.offset, h.rows, o.dflash2_prefill);
                    }
                }
                o.layer_idx += 1;
                try o.scratch.rewind(o.layer_mark);
                return;
            }
            const live = o.hidden orelse return error.Qwen4ResidualMissing;
            if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
            var need_flush = false;
            if (comptime HasDFlash2) {
                if (o.dflash2) |df| {
                    if (df.tap_mode < 3) {
                        try o.flushPendingWb();
                        need_flush = true;
                    }
                    try df.tapLayer(o.gpu, o.layer_idx, h.buffer, h.offset, h.rows, o.dflash2_prefill);
                }
            }
            const next_layer = o.layer_idx + 1;
            if (next_layer < o.model.c.layers and o.model.c.ple[next_layer]) {
                try o.flushPendingWb();
                need_flush = true;
            }
            o.layer_idx = next_layer;
            if (o.pending_wb != null and !need_flush) {
                o.deferred_rewind = true;
            } else {
                o.deferred_rewind = false;
                try o.scratch.rewind(o.layer_mark);
            }
            // Early decode command-buffer split (Metal-only): kick off embed + Layers 0..1 immediately on GPU so
            // Layers 2..39 + head CPU encoding (~0.6-0.8 ms) runs in parallel with GPU execution!
            if (comptime is_metal and @hasField(G, "in_prefill") and @hasField(G, "prof") and @hasDecl(G, "submit") and @hasDecl(G, "begin")) {
                if (!o.gpu.in_prefill and !o.gpu.prof.active and next_layer == 2 and earlyDecodeSplitEnabled()) {
                    try o.gpu.submit();
                    try o.gpu.begin();
                }
            }
        }
    };
}
