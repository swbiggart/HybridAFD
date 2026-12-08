// SPDX-License-Identifier: Apache-2.0
//! Native Qwen4 Official MTP-1 Drafter for standalone Apple Silicon Metal 4 (`mtp.*`).
//!
//! Mirror of `cuda_mtp.zig`: runs the official 1-layer QSA + MoE MTP-1 drafter in Apple Silicon
//! unified memory, supporting batched `draftBatch`, prefill KV sync (`prefillChunk`), and exact
//! prompt-cache snapshots (`captureSnapshot` / `restoreSnapshot`) with bit-exact `MTP-1 ON == OFF`.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const layout_ = @import("state_layout.zig");
const metal_moe = @import("metal_moe.zig");
const cuda_mtp = @import("cuda_mtp.zig");

pub const envDisabled = cuda_mtp.envDisabled;
pub const isAvailable = cuda_mtp.isAvailable;
pub const kvLayout = cuda_mtp.kvLayout;
pub const totalExtraBytes = cuda_mtp.totalExtraBytes;
pub const snapshotPayloadBytes = cuda_mtp.snapshotPayloadBytes;

pub fn Mtp(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Moe = metal_moe.Moe(M);

    return struct {
        const Self = @This();

        pub const Slot = struct {
            kv_buf: M.Buffer,
            last_h: M.Buffer,
            layout: layout_.Layout,
            pos: usize = 0,
            pending_h_valid: bool = false,
            held_draft: ?u32 = null,

            pub fn reset(s: *Slot, b: *B) !void {
                _ = b;
                @memset(s.kv_buf.contents()[0..s.layout.kv_bytes], 0);
                s.pos = 0;
                s.pending_h_valid = false;
                s.held_draft = null;
            }

            pub fn deinit(s: *Slot) void {
                s.kv_buf.deinit();
                s.last_h.deinit();
                s.* = undefined;
            }
        };

        pub const StateView = struct {
            buf: M.Buffer,
            layout: layout_.Layout,
            base_pos: usize,

            pub fn kv(self: *const @This(), range: layout_.Range) !@import("state.zig").State(B).View {
                return .{ .buffer = self.buf, .offset = range.offset, .len = range.bytes };
            }
        };

        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        moe: *Moe,
        allocations: std.ArrayList(M.Buffer) = .empty,
        dummy: M.Buffer,
        argmax_out: M.Buffer,
        norm_e: M.Buffer,
        norm_h: M.Buffer,
        fc_e: Model.Matrix,
        fc_h: Model.Matrix,
        attn_hc: Model.Hc,
        attn: Model.Indexed,
        mlp_hc: Model.Hc,
        mlp_w: Model.MoeWeights,
        mlp_experts: Moe.LocalLayer,
        mixer: Model.Hc,

        fn putBuf(self: *Self, bytes: []const u8) !M.Buffer {
            const buf = try self.backend.upload(bytes);
            errdefer self.backend.release(buf);
            try self.allocations.append(self.a, buf);
            return buf;
        }

        fn loadNormBuf(self: *Self, reader: *Reader, key: []const u8, centered: bool) !M.Buffer {
            const t = try reader.get(key);
            const count = t.bytes.len / t.dtype.size();
            const widened = try self.a.alloc(f32, count);
            defer self.a.free(widened);
            for (widened, 0..) |*v, i| v.* = switch (t.dtype) {
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
                .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
                else => return error.Qwen4VectorStorage,
            };
            if (centered and self.c.norm_weights == .hf_gamma) {
                for (widened) |*v| v.* = 1.0 + v.*;
            }
            return self.putBuf(std.mem.sliceAsBytes(widened));
        }

        fn loadNorm(self: *Self, reader: *Reader, key: []const u8, centered: bool) !Model.Norm {
            const t = try reader.get(key);
            return .{
                .buffer = try self.loadNormBuf(reader, key, centered),
                .centered = centered and self.c.norm_weights == .hf_gamma,
                .prepared = true,
                .mid_bf16 = t.dtype == .bf16,
            };
        }

        fn loadMatrix(self: *Self, reader: *Reader, stem: []const u8, n: usize, k: usize) !Model.Matrix {
            var kbuf: [256]u8 = undefined;
            const key = try std.fmt.bufPrint(&kbuf, "{s}.weight", .{stem});
            const t = try reader.get(key);
            if (t.dtype != .bf16 or t.bytes.len != n * k * 2) return error.Qwen4MtpWeightShape;
            const wbuf = try self.putBuf(t.bytes);
            return .{
                .weight = wbuf,
                .scales = self.dummy,
                .biases = self.dummy,
                .params = .{
                    .rows = 1,
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .format = .bf16,
                    .group = 64,
                    .scale_kind = .bf16,
                    .global_scale = 1.0,
                },
            };
        }

        fn loadHc(self: *Self, reader: *Reader, stem: []const u8, inject: bool) !Model.Hc {
            const c = self.c;
            var kbuf: [256]u8 = undefined;
            const nk = try std.fmt.bufPrint(&kbuf, "{s}.hc_norm.weight", .{stem});
            const norm = try self.loadNorm(reader, nk, true);
            const dk = try std.fmt.bufPrint(&kbuf, "{s}.input_mix_weight_down", .{stem});
            const down = try self.loadMatrix(reader, dk, c.lowrank, c.wide());
            const uk = try std.fmt.bufPrint(&kbuf, "{s}.input_mix_weight_up", .{stem});
            const up = try self.loadMatrix(reader, uk, c.wide(), c.lowrank);
            const inj: ?Model.Matrix = if (inject) blk: {
                const ik = try std.fmt.bufPrint(&kbuf, "{s}.block_inject_weight", .{stem});
                break :blk try self.loadMatrix(reader, ik, c.streams, c.wide());
            } else null;
            return .{ .norm = norm, .down = down, .up = up, .inject = inj };
        }

        pub fn load(a: std.mem.Allocator, b: *B, reader: *Reader, c: *const cfg.Config, moe: *Moe) !Self {
            var self: Self = .{
                .a = a,
                .backend = b,
                .c = c,
                .moe = moe,
                .dummy = undefined,
                .argmax_out = undefined,
                .norm_e = undefined,
                .norm_h = undefined,
                .fc_e = undefined,
                .fc_h = undefined,
                .attn_hc = undefined,
                .attn = undefined,
                .mlp_hc = undefined,
                .mlp_w = undefined,
                .mlp_experts = undefined,
                .mixer = undefined,
            };
            errdefer {
                for (self.allocations.items) |buf| b.release(buf);
                self.allocations.deinit(a);
            }
            self.dummy = try self.putBuf(&.{ 0, 0, 0, 0 });
            const argmax_zeros: [128 * 4]u8 = @splat(0);
            self.argmax_out = try self.putBuf(&argmax_zeros);
            self.norm_e = try self.loadNormBuf(reader, "mtp.pre_fc_norm_embedding.weight", true);
            self.norm_h = try self.loadNormBuf(reader, "mtp.pre_fc_norm_hidden.weight", true);
            self.fc_e = try self.loadMatrix(reader, "mtp.fc_embedding", c.hidden, c.hidden);
            self.fc_h = try self.loadMatrix(reader, "mtp.fc_hidden", c.hidden, c.hidden);
            self.attn_hc = try self.loadHc(reader, "mtp.layers.0.attn_hyper_connection", true);
            self.attn = .{
                .q = try self.loadMatrix(reader, "mtp.layers.0.self_attn.q_proj", 2 * c.heads * c.head_dim, c.hidden),
                .k = try self.loadMatrix(reader, "mtp.layers.0.self_attn.k_proj", c.kv_heads * c.head_dim, c.hidden),
                .v = try self.loadMatrix(reader, "mtp.layers.0.self_attn.v_proj", c.kv_heads * c.head_dim, c.hidden),
                .out = try self.loadMatrix(reader, "mtp.layers.0.self_attn.o_proj", c.hidden, c.heads * c.head_dim),
                .index = try self.loadMatrix(reader, "mtp.layers.0.self_attn.indexer.index_qk_proj", (c.index_heads + 1) * c.index_dim, c.hidden),
                .qn = try self.loadNorm(reader, "mtp.layers.0.self_attn.q_norm.weight", true),
                .kn = try self.loadNorm(reader, "mtp.layers.0.self_attn.k_norm.weight", true),
                .iqn = try self.loadNorm(reader, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", true),
                .ikn = try self.loadNorm(reader, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", true),
            };
            self.mlp_hc = try self.loadHc(reader, "mtp.layers.0.mlp_hyper_connection", true);
            self.mlp_w = .{
                .gate = try self.loadMatrix(reader, "mtp.layers.0.mlp.gate", c.num_experts, c.hidden),
                .shared_gate_proj = try self.loadMatrix(reader, "mtp.layers.0.mlp.shared_expert.gate_proj", c.shared_intermediate, c.hidden),
                .shared_up_proj = try self.loadMatrix(reader, "mtp.layers.0.mlp.shared_expert.up_proj", c.shared_intermediate, c.hidden),
                .shared_down_proj = try self.loadMatrix(reader, "mtp.layers.0.mlp.shared_expert.down_proj", c.hidden, c.shared_intermediate),
                .shared_gate = try self.loadMatrix(reader, "mtp.layers.0.mlp.shared_expert_gate", 1, c.hidden),
            };
            self.mixer = try self.loadHc(reader, "mtp.hyper_connection_mixer", false);
            self.mlp_experts = try moe.loadMtpLayer(reader);
            std.log.info("qwen4_metal_mtp: loaded official MTP-1 drafter (QSA + {d} BF16 experts on Apple Silicon)", .{c.num_experts});
            return self;
        }

        pub fn deinit(self: *Self) void {
            self.moe.freeLocalLayer(&self.mlp_experts);
            for (self.allocations.items) |buf| self.backend.release(buf);
            self.allocations.deinit(self.a);
            self.* = undefined;
        }

        pub fn openSlot(self: *const Self, capacity: usize) !Slot {
            const kl = try kvLayout(self.c, capacity);
            const kv_buf = try self.backend.allocate(kl.kv_bytes);
            errdefer self.backend.release(kv_buf);
            const last_h = try self.backend.allocate(16 * self.c.wide() * 2);
            return .{ .kv_buf = kv_buf, .last_h = last_h, .layout = kl };
        }

        pub fn saveFinalH(self: *const Self, slot: *Slot, h_buf: M.Buffer, h_off: usize, rows: usize) !void {
            const row_bytes = self.c.wide() * 2;
            const keep_rows = @min(rows, 16);
            try self.backend.copy(slot.last_h, 0, h_buf, h_off, keep_rows * row_bytes);
            slot.pending_h_valid = true;
        }

        fn runRmsNorm(self: *const Self, gpu: anytype, x: Tensor, w: M.Buffer, out: Tensor) !void {
            const e = try gpu.encoder();
            const args: Moe.MtpArgs = .{ .rows = @intCast(x.rows), .width = @intCast(x.width), .streams = 1, .eps = self.c.eps };
            e.setPipeline(self.moe.mtp_rmsnorm);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w, 0, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of(x.rows, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        fn runAddStreams(self: *const Self, gpu: anytype, e_proj: Tensor, h_proj: Tensor, out: Tensor) !void {
            const wide = self.c.wide();
            const e = try gpu.encoder();
            const args: Moe.MtpArgs = .{ .rows = @intCast(e_proj.rows), .width = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .eps = 0 };
            e.setPipeline(self.moe.mtp_add_streams);
            e.setBuffer(e_proj.buffer, e_proj.offset, 0);
            e.setBuffer(h_proj.buffer, h_proj.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of((wide + 255) / 256, e_proj.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        fn hcReadout(self: *const Self, gpu: anytype, scratch: *Scratch, hc: Model.Hc, h: Tensor, want_inject: bool) !struct { mix: Tensor, inj: ?Tensor } {
            const c = self.c;
            const sums = try scratch.take(h.rows, h.width / 256, .f32);
            const normed = try scratch.take(h.rows, h.width, .bf16);
            try gpu.hcNorm(hc.norm, h, sums, normed, c.eps);
            const down = try scratch.take(h.rows, c.lowrank, .bf16);
            try gpu.project(hc.down, normed, down);
            const low = try scratch.take(h.rows, c.lowrank, .bf16);
            try gpu.hcActivation(down, low, c.streams, false);
            const up = try scratch.take(h.rows, h.width, .bf16);
            try gpu.project(hc.up, low, up);
            const mix = try scratch.take(h.rows, c.hidden, .bf16);
            const msums = try scratch.take(h.rows, c.hidden / 32, .f32);
            try gpu.hcMix(up, normed, mix, msums);
            const inj: ?Tensor = if (want_inject) blk: {
                const raw_inj = try scratch.take(h.rows, c.streams, .bf16);
                try gpu.project(hc.inject.?, normed, raw_inj);
                const act_inj = try scratch.take(h.rows, c.streams, .bf16);
                try gpu.hcActivation(raw_inj, act_inj, c.streams, true);
                break :blk act_inj;
            } else null;
            return .{ .mix = mix, .inj = inj };
        }

        fn packIndexed(gpu: anytype, scratch: *Scratch, w: Model.Indexed, x: Tensor) !Tensor {
            const mats = [_]Model.Matrix{ w.q, w.k, w.v, w.index };
            var width: usize = 0;
            for (mats) |m| width += @intCast(m.params.n);
            const out = try scratch.take(x.rows, width, .bf16);
            var col: usize = 0;
            for (mats) |m| {
                const n_w: usize = @intCast(m.params.n);
                try gpu.projectStrided(m, x, out, col);
                col += n_w;
            }
            return out;
        }

        fn runPairs(
            self: *const Self,
            gpu: anytype,
            model: *Model,
            scratch: *Scratch,
            slot: *Slot,
            h_in: Tensor,
            tokens: []const u32,
            score: bool,
            problem: *cfg.Problem,
        ) !?u32 {
            const m = tokens.len;
            if (m == 0) return null;
            const c = self.c;
            const mark0 = scratch.used;
            defer scratch.rewind(mark0) catch {};

            const emb_host = try self.a.alloc(u16, m * c.hidden);
            defer self.a.free(emb_host);
            for (tokens, 0..) |tok, r| {
                try model.weights.lookup(model.embedding, tok, emb_host[r * c.hidden ..][0..c.hidden], problem);
            }
            const emb_t = try scratch.take(m, c.hidden, .bf16);
            try self.backend.write(emb_t.buffer, emb_t.offset, std.mem.sliceAsBytes(emb_host));
            const emb_n = try scratch.take(m, c.hidden, .bf16);
            try self.runRmsNorm(gpu, emb_t, self.norm_e, emb_n);
            const e_proj = try scratch.take(m, c.hidden, .bf16);
            try gpu.project(self.fc_e, emb_n, e_proj);

            const h_n = try scratch.take(m, c.wide(), .bf16);
            try self.runRmsNorm(gpu, h_in, self.norm_h, h_n);
            const h_n_flat = Tensor{ .buffer = h_n.buffer, .offset = h_n.offset, .rows = m * c.streams, .width = c.hidden, .kind = .bf16 };
            const h_proj_flat = try scratch.take(m * c.streams, c.hidden, .bf16);
            try gpu.project(self.fc_h, h_n_flat, h_proj_flat);
            const h_proj = Tensor{ .buffer = h_proj_flat.buffer, .offset = h_proj_flat.offset, .rows = m, .width = c.wide(), .kind = .bf16 };

            const h = try scratch.take(m, c.wide(), .bf16);
            try self.runAddStreams(gpu, e_proj, h_proj, h);

            const mark_attn = scratch.used;
            const attn_ro = try self.hcReadout(gpu, scratch, self.attn_hc, h, true);
            const packed_qkv = try packIndexed(gpu, scratch, self.attn, attn_ro.mix);
            const attn_out = try scratch.take(m, c.heads * c.head_dim, .bf16);
            const view = StateView{ .buf = slot.kv_buf, .layout = slot.layout, .base_pos = slot.pos };
            try gpu.indexed(scratch, self.attn, &view, 0, packed_qkv, attn_out);
            slot.pos += m;

            if (!score) return null;

            const o_proj = try scratch.take(m, c.hidden, .bf16);
            try gpu.project(self.attn.out, attn_out, o_proj);
            try gpu.writeback(h, o_proj, attn_ro.inj.?, h);
            try scratch.rewind(mark_attn);

            const h_last = try h.subRows(m - 1, 1);
            const mlp_ro = try self.hcReadout(gpu, scratch, self.mlp_hc, h_last, true);
            const moe_y = try self.moe.runLocal(gpu, scratch, &self.mlp_experts, self.mlp_w, mlp_ro.mix);
            try gpu.writeback(h_last, moe_y, mlp_ro.inj.?, h_last);

            const mix_ro = try self.hcReadout(gpu, scratch, self.mixer, h_last, false);
            const logits = try scratch.take(1, c.vocab, .bf16);
            try gpu.project(model.head, mix_ro.mix, logits);

            const e = try gpu.encoder();
            const aargs: Moe.MtpArgs = .{ .rows = 1, .width = @intCast(c.vocab), .streams = 1, .eps = 0 };
            e.setPipeline(self.moe.mtp_argmax);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(self.argmax_out, 0, 1);
            e.setValue(aargs, 2);
            e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();

            try gpu.submit();
            try self.backend.drain();
            const tok = std.mem.readInt(u32, self.argmax_out.contents()[0..4], .little);
            try gpu.begin();
            return tok;
        }

        pub fn prefillChunk(
            self: *const Self,
            gpu: anytype,
            model: *Model,
            scratch: *Scratch,
            slot: *Slot,
            h_chunk: Tensor,
            tokens: []const u32,
            problem: *cfg.Problem,
        ) !void {
            const m = tokens.len;
            if (m == 0) return;
            const row_bytes = self.c.wide() * 2;
            const mark = scratch.used;
            defer scratch.rewind(mark) catch {};

            if (slot.pending_h_valid) {
                const h_pair = try scratch.take(m, self.c.wide(), .bf16);
                try self.backend.copy(h_pair.buffer, h_pair.offset, slot.last_h, 0, row_bytes);
                if (m > 1) {
                    try self.backend.copy(h_pair.buffer, h_pair.offset + row_bytes, h_chunk.buffer, h_chunk.offset, (m - 1) * row_bytes);
                }
                _ = try self.runPairs(gpu, model, scratch, slot, h_pair, tokens, false, problem);
            } else if (m > 1) {
                const h_pair = try h_chunk.subRows(0, m - 1);
                _ = try self.runPairs(gpu, model, scratch, slot, h_pair, tokens[1..], false, problem);
            }
            try self.backend.copy(slot.last_h, 0, h_chunk.buffer, h_chunk.offset + (m - 1) * row_bytes, row_bytes);
            slot.pending_h_valid = true;
        }

        pub const BatchItem = struct {
            slot: *Slot,
            kept_rows: ?[]const u32,
            follow: []const u32,
            score: bool,
        };

        pub fn draftBatch(
            self: *const Self,
            gpu: anytype,
            model: *Model,
            scratch: *Scratch,
            items: []const BatchItem,
            problem: *cfg.Problem,
        ) !void {
            var total_m: usize = 0;
            var n_score: usize = 0;
            for (items) |it| {
                it.slot.held_draft = null;
                if (it.follow.len == 0) continue;
                total_m += it.follow.len;
                if (it.score) n_score += 1;
            }
            if (total_m == 0) return;

            const c = self.c;
            const row_bytes = c.wide() * 2;
            try scratch.rewind(0);

            const h_in = try scratch.take(total_m, c.wide(), .bf16);
            const emb_host = try self.a.alloc(u16, total_m * c.hidden);
            defer self.a.free(emb_host);

            var off: usize = 0;
            for (items) |it| {
                const m = it.follow.len;
                if (m == 0) continue;
                if (it.kept_rows) |rows| {
                    if (rows.len != m) return error.Qwen4MtpDraftShape;
                    for (rows, 0..) |r_idx, i| {
                        if (r_idx >= 16) return error.Qwen4MtpDraftShape;
                        try self.backend.copy(h_in.buffer, h_in.offset + (off + i) * row_bytes, it.slot.last_h, @as(usize, r_idx) * row_bytes, row_bytes);
                    }
                } else {
                    if (m != 1 or !it.slot.pending_h_valid) return error.Qwen4MtpDraftShape;
                    try self.backend.copy(h_in.buffer, h_in.offset + off * row_bytes, it.slot.last_h, 0, row_bytes);
                }
                for (it.follow, 0..) |tok, i| {
                    try model.weights.lookup(model.embedding, tok, emb_host[(off + i) * c.hidden ..][0..c.hidden], problem);
                }
                off += m;
            }

            const emb_t = try scratch.take(total_m, c.hidden, .bf16);
            try self.backend.write(emb_t.buffer, emb_t.offset, std.mem.sliceAsBytes(emb_host));
            const emb_n = try scratch.take(total_m, c.hidden, .bf16);
            try self.runRmsNorm(gpu, emb_t, self.norm_e, emb_n);
            const e_proj = try scratch.take(total_m, c.hidden, .bf16);
            try gpu.project(self.fc_e, emb_n, e_proj);

            const h_n = try scratch.take(total_m, c.wide(), .bf16);
            try self.runRmsNorm(gpu, h_in, self.norm_h, h_n);
            const h_n_flat = Tensor{ .buffer = h_n.buffer, .offset = h_n.offset, .rows = total_m * c.streams, .width = c.hidden, .kind = .bf16 };
            const h_proj_flat = try scratch.take(total_m * c.streams, c.hidden, .bf16);
            try gpu.project(self.fc_h, h_n_flat, h_proj_flat);
            const h_proj = Tensor{ .buffer = h_proj_flat.buffer, .offset = h_proj_flat.offset, .rows = total_m, .width = c.wide(), .kind = .bf16 };

            const h = try scratch.take(total_m, c.wide(), .bf16);
            try self.runAddStreams(gpu, e_proj, h_proj, h);

            const attn_ro = try self.hcReadout(gpu, scratch, self.attn_hc, h, true);
            const packed_qkv = try packIndexed(gpu, scratch, self.attn, attn_ro.mix);
            const attn_w = c.heads * c.head_dim;
            const attn_out = try scratch.take(total_m, attn_w, .bf16);
            off = 0;
            for (items) |it| {
                const m = it.follow.len;
                if (m == 0) continue;
                const view = StateView{ .buf = it.slot.kv_buf, .layout = it.slot.layout, .base_pos = it.slot.pos };
                try gpu.indexed(scratch, self.attn, &view, 0, try packed_qkv.subRows(off, m), try attn_out.subRows(off, m));
                it.slot.pos += m;
                off += m;
            }

            if (n_score == 0) return;

            const h_sc = try scratch.take(n_score, c.wide(), .bf16);
            const attn_sc = try scratch.take(n_score, attn_w, .bf16);
            const inj_sc = try scratch.take(n_score, c.streams, .bf16);
            var score_slots: [128]*Slot = undefined;
            var si: usize = 0;
            off = 0;
            for (items) |it| {
                const m = it.follow.len;
                if (m == 0) continue;
                if (it.score) {
                    const last_r = off + m - 1;
                    try self.backend.copy(h_sc.buffer, h_sc.offset + si * row_bytes, h.buffer, h.offset + last_r * row_bytes, row_bytes);
                    try self.backend.copy(attn_sc.buffer, attn_sc.offset + si * attn_w * 2, attn_out.buffer, attn_out.offset + last_r * attn_w * 2, attn_w * 2);
                    try self.backend.copy(inj_sc.buffer, inj_sc.offset + si * c.streams * 2, attn_ro.inj.?.buffer, attn_ro.inj.?.offset + last_r * c.streams * 2, c.streams * 2);
                    score_slots[si] = it.slot;
                    si += 1;
                }
                off += m;
            }

            const o_proj = try scratch.take(n_score, c.hidden, .bf16);
            try gpu.project(self.attn.out, attn_sc, o_proj);
            try gpu.writeback(h_sc, o_proj, inj_sc, h_sc);

            const mlp_ro = try self.hcReadout(gpu, scratch, self.mlp_hc, h_sc, true);
            const moe_y = try self.moe.runLocal(gpu, scratch, &self.mlp_experts, self.mlp_w, mlp_ro.mix);
            try gpu.writeback(h_sc, moe_y, mlp_ro.inj.?, h_sc);

            const mix_ro = try self.hcReadout(gpu, scratch, self.mixer, h_sc, false);
            const logits = try scratch.take(n_score, c.vocab, .bf16);
            try gpu.project(model.head, mix_ro.mix, logits);

            const e = try gpu.encoder();
            const aargs: Moe.MtpArgs = .{ .rows = @intCast(n_score), .width = @intCast(c.vocab), .streams = 1, .eps = 0 };
            e.setPipeline(self.moe.mtp_argmax);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(self.argmax_out, 0, 1);
            e.setValue(aargs, 2);
            e.dispatchGroups(M.Size.of(n_score, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();

            try gpu.submit();
            try self.backend.drain();
            const raw = self.argmax_out.contents();
            for (0..n_score) |i| {
                score_slots[i].held_draft = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            }
            try gpu.begin();
        }

        pub fn draft(
            self: *const Self,
            gpu: anytype,
            model: *Model,
            scratch: *Scratch,
            slot: *Slot,
            kept_rows: ?[]const u32,
            follow: []const u32,
            score: bool,
            problem: *cfg.Problem,
        ) !void {
            const one = [_]BatchItem{.{ .slot = slot, .kept_rows = kept_rows, .follow = follow, .score = score }};
            return self.draftBatch(gpu, model, scratch, &one, problem);
        }

        pub fn captureSnapshot(self: *const Self, slot: *const Slot, dst: []u8, at: usize) !void {
            const mtp_pos = if (at > 0) at - 1 else 0;
            if (slot.pos != mtp_pos or !slot.pending_h_valid) return error.Qwen4SnapshotPhase;
            try self.backend.drain();
            const c = self.c;
            const l = slot.layout.layers[0];
            const kv_mem = slot.kv_buf.contents();
            var cur: usize = 0;
            const kv = mtp_pos * c.kv_heads * c.head_dim * 2;
            if (kv > 0) {
                @memcpy(dst[cur..][0..kv], kv_mem[l.key.offset..][0..kv]);
                cur += kv;
                @memcpy(dst[cur..][0..kv], kv_mem[l.value.offset..][0..kv]);
                cur += kv;
            }
            const idx = mtp_pos * c.index_dim * 2;
            if (idx > 0) {
                @memcpy(dst[cur..][0..idx], kv_mem[l.index.offset..][0..idx]);
                cur += idx;
            }
            const pool = (mtp_pos / c.index_ratio) * c.index_dim * 2;
            if (pool > 0) {
                @memcpy(dst[cur..][0..pool], kv_mem[l.pooled.offset..][0..pool]);
                cur += pool;
            }
            const last_h_row = c.wide() * 2;
            @memcpy(dst[cur..][0..last_h_row], slot.last_h.contents()[0..last_h_row]);
            cur += last_h_row;
            if (cur != dst.len) return error.Qwen4SnapshotLayout;
        }

        pub fn restoreSnapshot(self: *const Self, slot: *Slot, src: []const u8, at: usize) !void {
            const mtp_pos = if (at > 0) at - 1 else 0;
            try self.backend.drain();
            const c = self.c;
            const l = slot.layout.layers[0];
            const kv_mem = slot.kv_buf.contents();
            var cur: usize = 0;
            const kv = mtp_pos * c.kv_heads * c.head_dim * 2;
            if (kv > 0) {
                @memcpy(kv_mem[l.key.offset..][0..kv], src[cur..][0..kv]);
                cur += kv;
                @memcpy(kv_mem[l.value.offset..][0..kv], src[cur..][0..kv]);
                cur += kv;
            }
            const idx = mtp_pos * c.index_dim * 2;
            if (idx > 0) {
                @memcpy(kv_mem[l.index.offset..][0..idx], src[cur..][0..idx]);
                cur += idx;
            }
            const pool = (mtp_pos / c.index_ratio) * c.index_dim * 2;
            if (pool > 0) {
                @memcpy(kv_mem[l.pooled.offset..][0..pool], src[cur..][0..pool]);
                cur += pool;
            }
            const last_h_row = c.wide() * 2;
            @memcpy(slot.last_h.contents()[0..last_h_row], src[cur..][0..last_h_row]);
            cur += last_h_row;
            if (cur != src.len) return error.Qwen4SnapshotLayout;
            slot.pos = mtp_pos;
            slot.pending_h_valid = true;
            slot.held_draft = null;
        }
    };
}
