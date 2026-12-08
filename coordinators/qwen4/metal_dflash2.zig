// SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B DFlash2 Parallel Block-Diffusion Metal 4 Drafter (`--drafter <dir>`).
//!
//! Shares `DFlash2Config` and `parseConfig` with `cuda_dflash2.zig`; runs completely in Apple
//! Silicon unified memory with zero PCIe staging copies (`buf.contents()` direct access).
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const df_common = @import("cuda_dflash2.zig");

pub const BLOCK = df_common.BLOCK;
pub const MAX_DRAFTS = df_common.MAX_DRAFTS;
pub const LAYERS = df_common.LAYERS;
pub const NUM_TAPS = df_common.NUM_TAPS;
pub const D = df_common.D;
pub const FF = df_common.FF;
pub const QH = df_common.QH;
pub const KVH = df_common.KVH;
pub const HD = df_common.HD;
pub const KVW = df_common.KVW;
pub const QKV = df_common.QKV;
pub const WIN = df_common.WIN;
pub const GROUP = df_common.GROUP;
pub const GROUPS = df_common.GROUPS;
pub const RANK = df_common.RANK;
pub const TOPK = df_common.TOPK;
pub const CW = df_common.CW;
pub const CH = df_common.CH;
pub const CHUNK_COLS = df_common.CHUNK_COLS;
pub const SCALE = df_common.SCALE;
pub const MAX_S = df_common.MAX_S;
pub const MAX_M = df_common.MAX_M;
pub const MAX_MASKED = df_common.MAX_MASKED;
pub const MAX_CTX = df_common.MAX_CTX;
pub const PREFILL_TAPS_CAP: usize = @intCast(WIN);
pub const TAP_ROW_BYTES = df_common.TAP_ROW_BYTES;
comptime {
    std.debug.assert(PREFILL_TAPS_CAP >= MAX_CTX);
}
pub const RING_BYTES = df_common.RING_BYTES;

pub const DFlash2Config = df_common.DFlash2Config;
pub const parseConfig = df_common.parseConfig;
pub const totalExtraBytes = df_common.totalExtraBytes;
pub const snapshotPayloadBytes = df_common.snapshotPayloadBytes;

const DfArgs = extern struct {
    p0: u32 = 0,
    p1: u32 = 0,
    i0: i32 = 0,
    i1: i32 = 0,
    f0: f32 = 0.0,
    f1: f32 = 0.0,
};

pub fn DFlash2(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);

    const Ent = struct { off: u64, n: u64 };

    return struct {
        const Self = @This();

        pub const Slot = struct {
            slot_idx: u32,
            from: i64 = 0,
            v_step: u64 = 0,
            v_row0: usize = 0,
            v_rows: usize = 0,
            v_pos0: i64 = 0,
            held_drafts: [MAX_DRAFTS]u32 = @splat(0),
            held_count: usize = 0,

            pub fn reset(s: *Slot, _: *B) !void {
                s.from = 0;
                s.v_step = 0;
                s.v_row0 = 0;
                s.v_rows = 0;
                s.v_pos0 = 0;
                s.held_count = 0;
            }

            pub fn deinit(s: *Slot) void {
                s.* = undefined;
            }
        };

        pub const LayerW = struct {
            in_norm: M.Buffer,
            post_norm: M.Buffer,
            qn: M.Buffer,
            kn: M.Buffer,
            a_base: M.Buffer,
            m_base: M.Buffer,
            a_proj: Model.Matrix,
            m_proj: Model.Matrix,
            qkv: Model.Matrix,
            kv: Model.Matrix,
            o: Model.Matrix,
            gu: Model.Matrix,
            down: Model.Matrix,
        };

        pub const BatchItem = struct {
            slot: *Slot,
            pos: i64,
            n_kept: usize,
            anchor: u32,
            depth: usize,
        };

        a: std.mem.Allocator,
        backend: *B,
        cfg: DFlash2Config,
        target_vocab: usize,
        max_drafts: usize,
        tap_mode: i32,
        tap_shift: i32,
        log_rounds: u64,
        next_slot: u32 = 0,
        calls: u64 = 0,
        verifies: u64 = 0,
        lost: u64 = 0,

        allocations: std.ArrayList(M.Buffer) = .empty,
        dummy: M.Buffer,
        fc: Model.Matrix,
        hnorm: M.Buffer,
        norm: M.Buffer,
        hproj_w: M.Buffer,
        mask_emb: M.Buffer,
        layers: [LAYERS]LayerW = undefined,

        // Unified-memory selector codebooks (host-read).
        pred: []u16,
        succ: []u16,

        // Contiguous ring pool: [MAX_S][LAYERS][2][WIN][KVW] bf16.
        ring_pool: M.Buffer,
        taps_prefill: M.Buffer,
        taps_step: M.Buffer,
        cin: M.Buffer,
        c1: M.Buffer,
        ctx: M.Buffer,
        ckv: M.Buffer,
        cpos: M.Buffer,
        cslots: M.Buffer,

        anchors_emb: M.Buffer,
        x: M.Buffer,
        y: M.Buffer,
        y2: M.Buffer,
        dyn: M.Buffer,
        qkv: M.Buffer,
        q: M.Buffer,
        kb: M.Buffer,
        vb: M.Buffer,
        att: M.Buffer,
        a_buf: M.Buffer,
        gu: M.Buffer,
        act: M.Buffer,
        hn: M.Buffer,
        hn_masked: M.Buffer,
        g_out: M.Buffer,
        bpos: M.Buffer,
        bslots: M.Buffer,
        starts: M.Buffer,
        froms: M.Buffer,
        pm: M.Buffer,
        pl: M.Buffer,
        pacc: M.Buffer,
        pv: M.Buffer,
        pi: M.Buffer,
        tk: M.Buffer,

        // Metal pipelines compiled in metal_moe.lib.
        fn_tap: M.Pipeline,
        fn_rmsnorm: M.Pipeline,
        fn_ctx_kv: M.Pipeline,
        fn_block_qkv: M.Pipeline,
        fn_conv: M.Pipeline,
        fn_attn_part: M.Pipeline,
        fn_attn_merge: M.Pipeline,
        fn_swiglu: M.Pipeline,
        fn_fill_embed: M.Pipeline,
        fn_extract_masked: M.Pipeline,
        fn_hproj: M.Pipeline,
        fn_top16_part: M.Pipeline,
        fn_top16_merge: M.Pipeline,

        fn putBuf(self: *Self, bytes: []const u8) !M.Buffer {
            const buf = try self.backend.upload(bytes);
            errdefer self.backend.release(buf);
            try self.allocations.append(self.a, buf);
            return buf;
        }

        fn allocBuf(self: *Self, bytes: usize) !M.Buffer {
            const buf = try self.backend.allocate(bytes);
            errdefer self.backend.release(buf);
            try self.allocations.append(self.a, buf);
            return buf;
        }

        fn makeMatrix(self: *const Self, wbuf: M.Buffer, n: usize, k: usize) Model.Matrix {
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

        fn readTensor(a: std.mem.Allocator, io: std.Io, file: std.Io.File, ents: *const std.StringHashMap(Ent), name: []const u8, want_bytes: u64, tmp: *std.ArrayList(u8)) ![]const u8 {
            const e = ents.get(name) orelse return error.DrafterTensorMissing;
            if (e.n != want_bytes) return error.DrafterTensorShape;
            try tmp.resize(a, @intCast(e.n));
            if (try file.readPositionalAll(io, tmp.items, e.off) != e.n) return error.BadDrafterHeader;
            return tmp.items;
        }

        fn loadStacked(
            self: *Self,
            io: std.Io,
            file: std.Io.File,
            ents: *const std.StringHashMap(Ent),
            names: []const []const u8,
            rows: []const usize,
            k: usize,
            tmp: *std.ArrayList(u8),
        ) !Model.Matrix {
            var total_rows: usize = 0;
            for (rows) |r| total_rows += r;
            const buf = try self.allocBuf(total_rows * k * 2);
            const dst = buf.contents();
            var off: usize = 0;
            for (names, rows) |name, r| {
                const nb = r * k * 2;
                const bytes = try readTensor(self.a, io, file, ents, name, nb, tmp);
                @memcpy(dst[off..][0..nb], bytes);
                off += nb;
            }
            return self.makeMatrix(buf, total_rows, k);
        }

        pub fn load(
            a: std.mem.Allocator,
            io: std.Io,
            b: *B,
            dir: []const u8,
            target_model: *const Model,
            target_cfg: *const cfg.Config,
            lib: M.Library,
            depth_override: ?u32,
        ) !Self {
            const df_cfg = try parseConfig(a, io, dir);
            if (target_cfg.hidden != D or target_cfg.vocab < df_cfg.vocab_size) return error.UnsupportedDrafterGeometry;

            const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
            defer a.free(st_path);
            const file = try std.Io.Dir.cwd().openFile(io, st_path, .{});
            defer file.close(io);
            const fsize = try file.length(io);
            var lenb: [8]u8 = undefined;
            if (fsize < 8 or try file.readPositionalAll(io, &lenb, 0) != 8) return error.BadDrafterHeader;
            const hlen = core.safetensors.headerSize(std.mem.readInt(u64, &lenb, .little), fsize) catch return error.BadDrafterHeader;
            if (hlen > (1 << 20)) return error.BadDrafterHeader;

            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            const htext = try arena.allocator().alloc(u8, hlen);
            if (try file.readPositionalAll(io, htext, 8) != hlen) return error.BadDrafterHeader;

            const parsed = try core.safetensors.parseHeader(arena.allocator(), htext, std.math.cast(usize, fsize - 8 - hlen) orelse return error.BadDrafterHeader);
            var ents = std.StringHashMap(Ent).init(a);
            defer ents.deinit();
            for (parsed.keys(), parsed.values()) |name, e| {
                if (e.dtype != .bf16) return error.DrafterNotBf16;
                try ents.put(name, .{ .off = 8 + hlen + e.begin, .n = e.end - e.begin });
            }

            var self: Self = .{
                .a = a,
                .backend = b,
                .cfg = df_cfg,
                .target_vocab = target_cfg.vocab,
                .max_drafts = df_common.envMaxDrafts(depth_override),
                .tap_mode = df_common.envTapMode(),
                .tap_shift = df_common.envTapShift(),
                .log_rounds = df_common.envLogRounds(),
                .dummy = undefined,
                .fc = undefined,
                .hnorm = undefined,
                .norm = undefined,
                .hproj_w = undefined,
                .mask_emb = undefined,
                .pred = &.{},
                .succ = &.{},
                .ring_pool = undefined,
                .taps_prefill = undefined,
                .taps_step = undefined,
                .cin = undefined,
                .c1 = undefined,
                .ctx = undefined,
                .ckv = undefined,
                .cpos = undefined,
                .cslots = undefined,
                .anchors_emb = undefined,
                .x = undefined,
                .y = undefined,
                .y2 = undefined,
                .dyn = undefined,
                .qkv = undefined,
                .q = undefined,
                .kb = undefined,
                .vb = undefined,
                .att = undefined,
                .a_buf = undefined,
                .gu = undefined,
                .act = undefined,
                .hn = undefined,
                .hn_masked = undefined,
                .g_out = undefined,
                .bpos = undefined,
                .bslots = undefined,
                .starts = undefined,
                .froms = undefined,
                .pm = undefined,
                .pl = undefined,
                .pacc = undefined,
                .pv = undefined,
                .pi = undefined,
                .tk = undefined,
                .fn_tap = try M.Pipeline.init(b.device, lib, "q4_metal_df_tap", false),
                .fn_rmsnorm = try M.Pipeline.init(b.device, lib, "q4_metal_df_rmsnorm", false),
                .fn_ctx_kv = try M.Pipeline.init(b.device, lib, "q4_metal_df_ctx_kv", false),
                .fn_block_qkv = try M.Pipeline.init(b.device, lib, "q4_metal_df_block_qkv", false),
                .fn_conv = try M.Pipeline.init(b.device, lib, "q4_metal_df_conv", false),
                .fn_attn_part = try M.Pipeline.init(b.device, lib, "q4_metal_df_attn_part", false),
                .fn_attn_merge = try M.Pipeline.init(b.device, lib, "q4_metal_df_attn_merge", false),
                .fn_swiglu = try M.Pipeline.init(b.device, lib, "q4_metal_df_swiglu", false),
                .fn_fill_embed = try M.Pipeline.init(b.device, lib, "q4_metal_df_fill_block_embed", false),
                .fn_extract_masked = try M.Pipeline.init(b.device, lib, "q4_metal_df_extract_masked", false),
                .fn_hproj = try M.Pipeline.init(b.device, lib, "q4_metal_df_hproj_f32", false),
                .fn_top16_part = try M.Pipeline.init(b.device, lib, "q4_metal_df_top16_part", false),
                .fn_top16_merge = try M.Pipeline.init(b.device, lib, "q4_metal_df_top16_merge", false),
            };
            errdefer self.deinit();

            self.dummy = try self.allocBuf(256);

            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(a);

            const cb_elems = df_cfg.vocab_size * RANK;
            self.pred = try a.alloc(u16, cb_elems);
            self.succ = try a.alloc(u16, cb_elems);
            {
                const pb = try readTensor(a, io, file, &ents, "candidate_selector.predecessor_codebook", cb_elems * 2, &tmp);
                @memcpy(std.mem.sliceAsBytes(self.pred), pb);
                const sb = try readTensor(a, io, file, &ents, "candidate_selector.successor_codebook", cb_elems * 2, &tmp);
                @memcpy(std.mem.sliceAsBytes(self.succ), sb);
            }

            self.fc = try self.loadStacked(io, file, &ents, &.{"fc.weight"}, &.{D}, NUM_TAPS * D, &tmp);
            self.hnorm = try self.putBuf(try readTensor(a, io, file, &ents, "hidden_norm.weight", D * 2, &tmp));
            self.norm = try self.putBuf(try readTensor(a, io, file, &ents, "norm.weight", D * 2, &tmp));
            self.hproj_w = try self.putBuf(try readTensor(a, io, file, &ents, "candidate_selector.hidden_projection.weight", RANK * D * 2, &tmp));

            var mask_row: [D]u16 = undefined;
            var prob: cfg.Problem = .{};
            try target_model.weights.lookup(target_model.embedding, df_cfg.mask_token_id, &mask_row, &prob);
            self.mask_emb = try self.putBuf(std.mem.sliceAsBytes(&mask_row));

            var nb: [4][96]u8 = undefined;
            for (&self.layers, 0..) |*lw, i| {
                lw.in_norm = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.input_layernorm.weight", .{i}), D * 2, &tmp));
                lw.post_norm = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.post_attention_layernorm.weight", .{i}), D * 2, &tmp));
                lw.qn = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.self_attn.q_norm.weight", .{i}), HD * 2, &tmp));
                lw.kn = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.self_attn.k_norm.weight", .{i}), HD * 2, &tmp));
                lw.a_base = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.attention_conv.base_kernel", .{i}), 2 * 2 * D * 2, &tmp));
                lw.m_base = try self.putBuf(try readTensor(a, io, file, &ents, try std.fmt.bufPrint(&nb[0], "layers.{d}.mlp_conv.base_kernel", .{i}), 2 * 2 * D * 2, &tmp));

                lw.a_proj = try self.loadStacked(io, file, &ents, &.{try std.fmt.bufPrint(&nb[0], "layers.{d}.attention_conv.kernel_projection.weight", .{i})}, &.{4 * GROUPS}, D, &tmp);
                lw.m_proj = try self.loadStacked(io, file, &ents, &.{try std.fmt.bufPrint(&nb[0], "layers.{d}.mlp_conv.kernel_projection.weight", .{i})}, &.{4 * GROUPS}, D, &tmp);

                const qn = try std.fmt.bufPrint(&nb[0], "layers.{d}.self_attn.q_proj.weight", .{i});
                const kn = try std.fmt.bufPrint(&nb[1], "layers.{d}.self_attn.k_proj.weight", .{i});
                const vn = try std.fmt.bufPrint(&nb[2], "layers.{d}.self_attn.v_proj.weight", .{i});
                lw.qkv = try self.loadStacked(io, file, &ents, &.{ qn, kn, vn }, &.{ QH * HD, KVW, KVW }, D, &tmp);
                lw.kv = try self.loadStacked(io, file, &ents, &.{ kn, vn }, &.{ KVW, KVW }, D, &tmp);
                lw.o = try self.loadStacked(io, file, &ents, &.{try std.fmt.bufPrint(&nb[0], "layers.{d}.self_attn.o_proj.weight", .{i})}, &.{D}, QH * HD, &tmp);

                const gn = try std.fmt.bufPrint(&nb[0], "layers.{d}.mlp.gate_proj.weight", .{i});
                const un = try std.fmt.bufPrint(&nb[1], "layers.{d}.mlp.up_proj.weight", .{i});
                lw.gu = try self.loadStacked(io, file, &ents, &.{ gn, un }, &.{ FF, FF }, D, &tmp);
                lw.down = try self.loadStacked(io, file, &ents, &.{try std.fmt.bufPrint(&nb[0], "layers.{d}.mlp.down_proj.weight", .{i})}, &.{D}, FF, &tmp);
            }

            const chunks = (target_cfg.vocab + CHUNK_COLS - 1) / CHUNK_COLS;
            self.ring_pool = try self.allocBuf(MAX_S * @as(usize, @intCast(RING_BYTES)));
            @memset(self.ring_pool.contents()[0 .. MAX_S * @as(usize, @intCast(RING_BYTES))], 0);

            self.taps_prefill = try self.allocBuf(PREFILL_TAPS_CAP * TAP_ROW_BYTES);
            self.taps_step = try self.allocBuf(MAX_M * TAP_ROW_BYTES);
            self.cin = try self.allocBuf(MAX_CTX * TAP_ROW_BYTES);
            self.c1 = try self.allocBuf(PREFILL_TAPS_CAP * D * 2);
            self.ctx = try self.allocBuf(PREFILL_TAPS_CAP * D * 2);
            self.ckv = try self.allocBuf(PREFILL_TAPS_CAP * 2 * KVW * 2);
            self.cpos = try self.allocBuf(PREFILL_TAPS_CAP * 8);
            self.cslots = try self.allocBuf(PREFILL_TAPS_CAP * 4);

            self.anchors_emb = try self.allocBuf(MAX_S * D * 2);
            self.x = try self.allocBuf(MAX_M * D * 2);
            self.y = try self.allocBuf(MAX_M * D * 2);
            self.y2 = try self.allocBuf(MAX_M * D * 2);
            self.dyn = try self.allocBuf(MAX_M * 4 * GROUPS * 2);
            self.qkv = try self.allocBuf(MAX_M * QKV * 2);
            self.q = try self.allocBuf(MAX_M * QH * HD * 2);
            self.kb = try self.allocBuf(MAX_M * KVW * 2);
            self.vb = try self.allocBuf(MAX_M * KVW * 2);
            self.att = try self.allocBuf(MAX_M * QH * HD * 2);
            self.a_buf = try self.allocBuf(MAX_M * D * 2);
            self.gu = try self.allocBuf(MAX_M * 2 * FF * 2);
            self.act = try self.allocBuf(MAX_M * FF * 2);
            self.hn = try self.allocBuf(MAX_M * D * 2);
            self.hn_masked = try self.allocBuf(MAX_MASKED * D * 2);
            self.g_out = try self.allocBuf(MAX_MASKED * RANK * 4);
            self.bpos = try self.allocBuf(MAX_M * 4);
            self.bslots = try self.allocBuf(MAX_S * 4);
            self.starts = try self.allocBuf(MAX_S * 8);
            self.froms = try self.allocBuf(MAX_S * 8);
            self.pm = try self.allocBuf(MAX_M * QH * CH * 4);
            self.pl = try self.allocBuf(MAX_M * QH * CH * 4);
            self.pacc = try self.allocBuf(MAX_M * QH * CH * HD * 4);
            self.pv = try self.allocBuf(MAX_MASKED * chunks * TOPK * 4);
            self.pi = try self.allocBuf(MAX_MASKED * chunks * TOPK * 4);
            self.tk = try self.allocBuf(MAX_MASKED * CW * 4);

            std.log.info("qwen4_metal_dflash2: loaded DFlash2 drafter from {s} (layers={d}, block={d}, max_drafts={d})", .{ dir, LAYERS, BLOCK, self.max_drafts });
            return self;
        }

        pub fn deinit(self: *Self) void {
            for (self.allocations.items) |buf| self.backend.release(buf);
            self.allocations.deinit(self.a);
            if (self.pred.len > 0) self.a.free(self.pred);
            if (self.succ.len > 0) self.a.free(self.succ);
            self.fn_tap.deinit();
            self.fn_rmsnorm.deinit();
            self.fn_ctx_kv.deinit();
            self.fn_block_qkv.deinit();
            self.fn_conv.deinit();
            self.fn_attn_part.deinit();
            self.fn_attn_merge.deinit();
            self.fn_swiglu.deinit();
            self.fn_fill_embed.deinit();
            self.fn_extract_masked.deinit();
            self.fn_hproj.deinit();
            self.fn_top16_part.deinit();
            self.fn_top16_merge.deinit();
            self.* = undefined;
        }

        pub fn openSlot(self: *Self) !Slot {
            if (self.next_slot >= MAX_S) return error.TooManyStreams;
            const idx = self.next_slot;
            self.next_slot += 1;
            const rb: usize = @intCast(RING_BYTES);
            @memset(self.ring_pool.contents()[idx * rb ..][0..rb], 0);
            return .{ .slot_idx = idx };
        }

        pub fn tapSlotForLayer(self: *const Self, layer_idx: usize) ?i32 {
            const shifted: i64 = @as(i64, @intCast(layer_idx)) + @as(i64, self.tap_shift);
            for (self.cfg.target_layer_ids, 0..) |tl, idx| {
                if (@as(i64, @intCast(tl)) == shifted) return @intCast(idx);
            }
            return null;
        }

        pub fn tapAttnIn(self: *const Self, gpu: anytype, layer_idx: usize, x_buf: M.Buffer, x_off: usize, rows: usize, prefill: bool) !void {
            if (self.tap_mode < 3 or rows == 0) return;
            const adj: i64 = if (self.tap_mode == 3) -1 else 0;
            const shifted: i64 = @as(i64, @intCast(layer_idx)) + adj + @as(i64, self.tap_shift);
            var slot_i: ?i32 = null;
            for (self.cfg.target_layer_ids, 0..) |tl, idx| {
                if (@as(i64, @intCast(tl)) == shifted) {
                    slot_i = @intCast(idx);
                    break;
                }
            }
            const s = slot_i orelse return;
            const cap: usize = if (prefill) PREFILL_TAPS_CAP else MAX_M;
            if (!prefill and rows > cap) return error.DrafterContextTooWide;
            const keep: usize = if (prefill) @min(rows, cap) else rows;
            const src_row0: usize = rows - keep;
            const row_bytes: usize = D * 2;
            const src_off = try std.math.add(usize, x_off, try std.math.mul(usize, src_row0, row_bytes));
            const src_bytes = try std.math.mul(usize, keep, row_bytes);
            if (src_off > x_buf.length() or src_bytes > x_buf.length() - src_off) return error.DrafterContextTooWide;
            const out_buf = if (prefill) self.taps_prefill else self.taps_step;
            if (try std.math.mul(usize, keep, TAP_ROW_BYTES) > out_buf.length()) return error.DrafterContextTooWide;
            const e = try gpu.encoder();
            const a: DfArgs = .{ .i0 = s, .i1 = self.tap_mode };
            e.setPipeline(self.fn_tap);
            e.setBuffer(x_buf, src_off, 0);
            e.setBuffer(out_buf, 0, 1);
            e.setValue(a, 2);
            e.dispatchGroups(M.Size.of(keep, D / 1024, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn tapLayer(self: *const Self, gpu: anytype, layer_idx: usize, h_buf: M.Buffer, h_off: usize, rows: usize, prefill: bool) !void {
            if (self.tap_mode >= 3) return;
            const slot_i = self.tapSlotForLayer(layer_idx) orelse return;
            if (rows == 0) return;
            const cap: usize = if (prefill) PREFILL_TAPS_CAP else MAX_M;
            if (!prefill and rows > cap) return error.DrafterContextTooWide;
            const keep: usize = if (prefill) @min(rows, cap) else rows;
            const src_row0: usize = rows - keep;
            const row_bytes: usize = 4 * D * 2;
            const src_off = try std.math.add(usize, h_off, try std.math.mul(usize, src_row0, row_bytes));
            const src_bytes = try std.math.mul(usize, keep, row_bytes);
            if (src_off > h_buf.length() or src_bytes > h_buf.length() - src_off) return error.DrafterContextTooWide;
            const out_buf = if (prefill) self.taps_prefill else self.taps_step;
            if (try std.math.mul(usize, keep, TAP_ROW_BYTES) > out_buf.length()) return error.DrafterContextTooWide;
            const e = try gpu.encoder();
            const a: DfArgs = .{ .i0 = slot_i, .i1 = self.tap_mode };
            e.setPipeline(self.fn_tap);
            e.setBuffer(h_buf, src_off, 0);
            e.setBuffer(out_buf, 0, 1);
            e.setValue(a, 2);
            e.dispatchGroups(M.Size.of(keep, D / 1024, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        fn launchRmsNorm(self: *const Self, e: M.ComputeEncoder, x_buf: M.Buffer, w_buf: M.Buffer, out_buf: M.Buffer, rows: usize) void {
            const a: DfArgs = .{ .f0 = self.cfg.rms_norm_eps };
            e.setPipeline(self.fn_rmsnorm);
            e.setBuffer(x_buf, 0, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(out_buf, 0, 2);
            e.setValue(a, 3);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        fn launchConv(self: *const Self, e: M.ComputeEncoder, z_buf: M.Buffer, which: u32, base_buf: M.Buffer, out_buf: M.Buffer, add: bool, rows: usize) void {
            const a: DfArgs = .{ .p0 = which, .i0 = @intFromBool(add) };
            e.setPipeline(self.fn_conv);
            e.setBuffer(z_buf, 0, 0);
            e.setBuffer(self.dyn, 0, 1);
            e.setBuffer(base_buf, 0, 2);
            e.setBuffer(out_buf, 0, 3);
            e.setValue(a, 4);
            e.dispatchGroups(M.Size.of(rows, D / 1024, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        fn projectMat(gpu: anytype, mat: Model.Matrix, x_buf: M.Buffer, rows: usize, k: usize, y_buf: M.Buffer, n: usize) !void {
            const prev_pf = gpu.in_prefill;
            gpu.in_prefill = (rows >= 16);
            defer gpu.in_prefill = prev_pf;
            const xt: Scratch.Tensor = .{ .buffer = x_buf, .offset = 0, .rows = rows, .width = k, .kind = .bf16 };
            const yt: Scratch.Tensor = .{ .buffer = y_buf, .offset = 0, .rows = rows, .width = n, .kind = .bf16 };
            try gpu.project(mat, xt, yt);
        }

        fn ingestRows(self: *Self, gpu: anytype, in_buf: M.Buffer, n: usize) !void {
            if (n == 0) return;
            if (n > PREFILL_TAPS_CAP) return error.DrafterContextTooWide;
            if (try std.math.mul(usize, n, TAP_ROW_BYTES) > in_buf.length() or
                try std.math.mul(usize, n, D * 2) > self.c1.length() or
                try std.math.mul(usize, n, D * 2) > self.ctx.length() or
                try std.math.mul(usize, n, 2 * KVW * 2) > self.ckv.length() or
                try std.math.mul(usize, n, 8) > self.cpos.length() or
                try std.math.mul(usize, n, 4) > self.cslots.length())
            {
                return error.DrafterContextTooWide;
            }
            try projectMat(gpu, self.fc, in_buf, n, NUM_TAPS * D, self.c1, D);
            const e = try gpu.encoder();
            self.launchRmsNorm(e, self.c1, self.hnorm, self.ctx, n);

            for (self.layers, 0..) |lw, li| {
                try projectMat(gpu, lw.kv, self.ctx, n, D, self.ckv, 2 * KVW);
                const e2 = try gpu.encoder();
                const a: DfArgs = .{ .p0 = @intCast(li), .f0 = self.cfg.rms_norm_eps, .f1 = self.cfg.rope_theta };
                e2.setPipeline(self.fn_ctx_kv);
                e2.setBuffer(self.ckv, 0, 0);
                e2.setBuffer(lw.kn, 0, 1);
                e2.setBuffer(self.cpos, 0, 2);
                e2.setBuffer(self.cslots, 0, 3);
                e2.setBuffer(self.ring_pool, 0, 4);
                e2.setValue(a, 5);
                e2.dispatchGroups(M.Size.of(n, KVH, 1), M.Size.of(64, 1, 1));
                e2.barrier();
            }
        }

        pub fn ingestPrefill(self: *Self, gpu: anytype, slot: *Slot, pos0: usize, rows: usize) !void {
            if (rows == 0) return;
            const keep: usize = @min(rows, PREFILL_TAPS_CAP);
            const skip: usize = rows - keep;
            if (try std.math.mul(usize, keep, TAP_ROW_BYTES) > self.taps_prefill.length()) return error.DrafterContextTooWide;
            if (skip > 0) {
                const floor: i64 = @intCast(pos0 + skip);
                if (floor > slot.from) slot.from = floor;
            }
            var cpos_host: [PREFILL_TAPS_CAP]i64 = undefined;
            var csl_host: [PREFILL_TAPS_CAP]u32 = undefined;
            for (0..keep) |j| {
                cpos_host[j] = @intCast(pos0 + skip + j);
                csl_host[j] = slot.slot_idx;
            }
            try self.backend.write(self.cpos, 0, std.mem.sliceAsBytes(cpos_host[0..keep]));
            try self.backend.write(self.cslots, 0, std.mem.sliceAsBytes(csl_host[0..keep]));
            try self.ingestRows(gpu, self.taps_prefill, keep);
        }

        pub fn noteVerify(self: *Self, slot: *Slot, row0: usize, rows: usize, pos0: usize, first: bool) void {
            if (first) self.verifies += 1;
            slot.v_step = self.verifies;
            slot.v_row0 = row0;
            slot.v_rows = rows;
            slot.v_pos0 = @intCast(pos0);
        }

        fn bf(u: u16) f32 {
            return @bitCast(@as(u32, u) << 16);
        }

        fn selectStream(self: *const Self, cand: []const i32, gh: []const f32, stream_idx: usize, anchor: u32, n_steps: usize, out_drafts: *[MAX_DRAFTS]u32) void {
            var prev: usize = if (anchor < self.cfg.vocab_size) anchor else 0;
            const steps = @min(n_steps, MAX_DRAFTS);
            for (0..steps) |step| {
                const mr = stream_idx * MAX_DRAFTS + step;
                const blk = cand[mr * CW ..][0..CW];
                var best_id: u32 = @intCast(prev);
                var best_sc: f32 = -std.math.inf(f32);
                var found = false;

                const g = gh[mr * RANK ..][0..RANK];
                const P = self.pred[prev * RANK ..][0..RANK];
                var pg: [RANK]f32 = undefined;
                for (&pg, P, g) |*dst, p, gx| dst.* = bf(p) * gx;

                for (0..TOPK) |j| {
                    const raw_id = blk[j];
                    if (raw_id < 0 or raw_id >= @as(i32, @intCast(self.cfg.vocab_size))) continue;
                    const cid: usize = @intCast(raw_id);
                    const logit: f32 = @bitCast(blk[TOPK + j]);
                    const Sc = self.succ[cid * RANK ..][0..RANK];
                    var dot: f32 = 0.0;
                    for (pg, Sc) |pv_i, sv_i| dot += pv_i * bf(sv_i);
                    const sc = logit + dot;
                    if (!found or sc > best_sc) {
                        found = true;
                        best_sc = sc;
                        best_id = @intCast(cid);
                    }
                }
                out_drafts[step] = best_id;
                prev = best_id;
            }
        }

        pub fn draftBatch(self: *Self, gpu: anytype, model: *const Model, scratch: *Scratch, reqs: []const BatchItem, p: *cfg.Problem) !void {
            if (reqs.len == 0) return;
            if (reqs.len > MAX_S) return error.TooManyStreams;

            var cpos_host: [MAX_CTX]i64 = undefined;
            var csl_host: [MAX_CTX]u32 = undefined;
            var n_ing: usize = 0;
            for (reqs) |q| {
                if (q.n_kept == 0) continue;
                const s = q.slot;
                if (s.v_step != self.verifies or q.n_kept > s.v_rows or s.v_pos0 + @as(i64, @intCast(q.n_kept)) != q.pos) {
                    s.from = q.pos;
                    self.lost += 1;
                    continue;
                }
                if (n_ing + q.n_kept > MAX_CTX) return error.DrafterContextTooWide;
                try gpu.copyU4(self.taps_step, s.v_row0 * TAP_ROW_BYTES, self.cin, n_ing * TAP_ROW_BYTES, q.n_kept * TAP_ROW_BYTES);
                for (0..q.n_kept) |j| {
                    cpos_host[n_ing + j] = s.v_pos0 + @as(i64, @intCast(j));
                    csl_host[n_ing + j] = s.slot_idx;
                }
                n_ing += q.n_kept;
            }
            if (n_ing > 0) {
                const cpos_s: []i64 = @alignCast(std.mem.bytesAsSlice(i64, self.cpos.contents()[0 .. n_ing * 8]));
                const csl_s: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.cslots.contents()[0 .. n_ing * 4]));
                @memcpy(cpos_s, cpos_host[0..n_ing]);
                @memcpy(csl_s, csl_host[0..n_ing]);
                try self.ingestRows(gpu, self.cin, n_ing);
            }

            var active_idx: [MAX_S]usize = undefined;
            var S: usize = 0;
            for (reqs, 0..) |q, ri| {
                if (q.depth == 0) {
                    q.slot.held_count = 0;
                    continue;
                }
                active_idx[S] = ri;
                S += 1;
            }
            if (S == 0) return;

            const M_rows = S * BLOCK;
            const single_k = if (S == 1) @min(reqs[active_idx[0]].depth, self.max_drafts) else MAX_DRAFTS;
            const M_masked = if (S == 1) single_k else S * MAX_DRAFTS;

            const anc_s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, self.anchors_emb.contents()[0 .. S * D * 2]));
            const bpos_s: []i32 = @alignCast(std.mem.bytesAsSlice(i32, self.bpos.contents()[0 .. M_rows * 4]));
            const bsl_s: []u32 = @alignCast(std.mem.bytesAsSlice(u32, self.bslots.contents()[0 .. S * 4]));
            const st_s: []i64 = @alignCast(std.mem.bytesAsSlice(i64, self.starts.contents()[0 .. S * 8]));
            const fr_s: []i64 = @alignCast(std.mem.bytesAsSlice(i64, self.froms.contents()[0 .. S * 8]));
            for (0..S) |si| {
                const q = reqs[active_idx[si]];
                try model.weights.lookup(model.embedding, q.anchor, anc_s[si * D ..][0..D], p);
                bsl_s[si] = q.slot.slot_idx;
                st_s[si] = q.pos;
                fr_s[si] = q.slot.from;
                for (0..BLOCK) |t| bpos_s[si * BLOCK + t] = @intCast(q.pos + @as(i64, @intCast(t)));
            }

            {
                const e = try gpu.encoder();
                e.setPipeline(self.fn_fill_embed);
                e.setBuffer(self.anchors_emb, 0, 0);
                e.setBuffer(self.mask_emb, 0, 1);
                e.setBuffer(self.x, 0, 2);
                e.dispatchGroups(M.Size.of(M_rows, D / 1024, 1), M.Size.of(256, 1, 1));
                e.barrier();
            }

            for (self.layers, 0..) |lw, li| {
                const e0 = try gpu.encoder();
                self.launchRmsNorm(e0, self.x, lw.in_norm, self.y, M_rows);
                try projectMat(gpu, lw.a_proj, self.y, M_rows, D, self.dyn, 4 * GROUPS);
                const e1 = try gpu.encoder();
                self.launchConv(e1, self.y, 0, lw.a_base, self.y2, false, M_rows);
                try projectMat(gpu, lw.qkv, self.y2, M_rows, D, self.qkv, QKV);

                const e2 = try gpu.encoder();
                const qkv_a: DfArgs = .{ .f0 = self.cfg.rms_norm_eps, .f1 = self.cfg.rope_theta };
                e2.setPipeline(self.fn_block_qkv);
                e2.setBuffer(self.qkv, 0, 0);
                e2.setBuffer(lw.qn, 0, 1);
                e2.setBuffer(lw.kn, 0, 2);
                e2.setBuffer(self.bpos, 0, 3);
                e2.setBuffer(self.q, 0, 4);
                e2.setBuffer(self.kb, 0, 5);
                e2.setBuffer(self.vb, 0, 6);
                e2.setValue(qkv_a, 7);
                e2.dispatchGroups(M.Size.of(M_rows, QH + KVH, 1), M.Size.of(64, 1, 1));
                e2.barrier();

                const att_a: DfArgs = .{ .p0 = @intCast(li), .f0 = SCALE };
                e2.setPipeline(self.fn_attn_part);
                e2.setBuffer(self.q, 0, 0);
                e2.setBuffer(self.kb, 0, 1);
                e2.setBuffer(self.vb, 0, 2);
                e2.setBuffer(self.ring_pool, 0, 3);
                e2.setBuffer(self.bslots, 0, 4);
                e2.setBuffer(self.starts, 0, 5);
                e2.setBuffer(self.froms, 0, 6);
                e2.setBuffer(self.pm, 0, 7);
                e2.setBuffer(self.pl, 0, 8);
                e2.setBuffer(self.pacc, 0, 9);
                e2.setValue(att_a, 10);
                e2.dispatchGroups(M.Size.of(S, KVH, CH), M.Size.of(256, 1, 1));
                e2.barrier();

                e2.setPipeline(self.fn_attn_merge);
                e2.setBuffer(self.pm, 0, 0);
                e2.setBuffer(self.pl, 0, 1);
                e2.setBuffer(self.pacc, 0, 2);
                e2.setBuffer(self.att, 0, 3);
                e2.dispatchGroups(M.Size.of(M_rows, QH, 1), M.Size.of(HD, 1, 1));
                e2.barrier();

                try projectMat(gpu, lw.o, self.att, M_rows, QH * HD, self.a_buf, D);
                const e3 = try gpu.encoder();
                self.launchConv(e3, self.a_buf, 1, lw.a_base, self.x, true, M_rows);

                self.launchRmsNorm(e3, self.x, lw.post_norm, self.y, M_rows);
                try projectMat(gpu, lw.m_proj, self.y, M_rows, D, self.dyn, 4 * GROUPS);
                const e4 = try gpu.encoder();
                self.launchConv(e4, self.y, 0, lw.m_base, self.y2, false, M_rows);
                try projectMat(gpu, lw.gu, self.y2, M_rows, D, self.gu, 2 * FF);

                const e5 = try gpu.encoder();
                const sw_a: DfArgs = .{ .p0 = FF };
                e5.setPipeline(self.fn_swiglu);
                e5.setBuffer(self.gu, 0, 0);
                e5.setBuffer(self.act, 0, 1);
                e5.setValue(sw_a, 2);
                e5.dispatchGroups(M.Size.of(M_rows, (FF + 1023) / 1024, 1), M.Size.of(256, 1, 1));
                e5.barrier();

                try projectMat(gpu, lw.down, self.act, M_rows, FF, self.a_buf, D);
                const e6 = try gpu.encoder();
                self.launchConv(e6, self.a_buf, 1, lw.m_base, self.x, true, M_rows);
            }

            {
                const e = try gpu.encoder();
                self.launchRmsNorm(e, self.x, self.norm, self.hn, M_rows);
                e.setPipeline(self.fn_extract_masked);
                e.setBuffer(self.hn, 0, 0);
                e.setBuffer(self.hn_masked, 0, 1);
                e.dispatchGroups(M.Size.of(M_masked, D / 1024, 1), M.Size.of(256, 1, 1));
                e.barrier();
            }

            try scratch.rewind(0);
            const logits = try scratch.take(M_masked, self.target_vocab, .bf16);
            {
                const prev_pf = gpu.in_prefill;
                gpu.in_prefill = (M_masked >= 16);
                defer gpu.in_prefill = prev_pf;
                const hn_t: Scratch.Tensor = .{ .buffer = self.hn_masked, .offset = 0, .rows = M_masked, .width = D, .kind = .bf16 };
                try gpu.project(model.head, hn_t, logits);
            }

            const chunks = (self.target_vocab + CHUNK_COLS - 1) / CHUNK_COLS;
            {
                const e = try gpu.encoder();
                const pa: DfArgs = .{ .p0 = @intCast(self.target_vocab) };
                e.setPipeline(self.fn_top16_part);
                e.setBuffer(logits.buffer, logits.offset, 0);
                e.setBuffer(self.pv, 0, 1);
                e.setBuffer(self.pi, 0, 2);
                e.setValue(pa, 3);
                e.dispatchGroups(M.Size.of(M_masked, chunks, 1), M.Size.of(256, 1, 1));

                // Run hproj_f32 concurrently with top16_part (disjoint buffers)!
                e.setPipeline(self.fn_hproj);
                e.setBuffer(self.hn_masked, 0, 0);
                e.setBuffer(self.hproj_w, 0, 1);
                e.setBuffer(self.g_out, 0, 2);
                e.dispatchGroups(M.Size.of(M_masked, RANK / 4, 1), M.Size.of(128, 1, 1));
                e.barrier();

                const ma: DfArgs = .{ .p0 = @intCast(chunks) };
                e.setPipeline(self.fn_top16_merge);
                e.setBuffer(self.pv, 0, 0);
                e.setBuffer(self.pi, 0, 1);
                e.setBuffer(self.tk, 0, 2);
                e.setValue(ma, 3);
                e.dispatchGroups(M.Size.of(M_masked, 1, 1), M.Size.of(256, 1, 1));
                e.barrier();
            }

            // Submit & wait for GPU completion, then read unified-memory results directly (zero copy).
            try gpu.submit();
            try self.backend.drain();
            const cand_s: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, self.tk.contents()[0 .. M_masked * CW * 4]));
            const gh_s: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, self.g_out.contents()[0 .. M_masked * RANK * 4]));
            for (0..S) |si| {
                const q = reqs[active_idx[si]];
                const n_steps = @min(q.depth, self.max_drafts);
                self.selectStream(cand_s, gh_s, si, q.anchor, n_steps, &q.slot.held_drafts);
                q.slot.held_count = n_steps;
                if (self.calls < self.log_rounds) {
                    std.log.info("qwen4_metal_dflash2 round {d}: pos={d} kept={d} anchor={d} drafts={any}", .{ self.calls, q.pos, q.n_kept, q.anchor, q.slot.held_drafts[0..q.slot.held_count] });
                }
            }
            self.calls += 1;
        }

        pub fn captureSnapshot(self: *Self, slot: *const Slot, dst: []u8) !void {
            if (dst.len < snapshotPayloadBytes()) return error.Qwen4SnapshotShort;
            std.mem.writeInt(i64, dst[0..8], slot.from, .little);
            const rb: usize = @intCast(RING_BYTES);
            @memcpy(dst[8..][0..rb], self.ring_pool.contents()[slot.slot_idx * rb ..][0..rb]);
        }

        pub fn restoreSnapshot(self: *Self, slot: *Slot, src: []const u8) !void {
            if (src.len < snapshotPayloadBytes()) return error.Qwen4SnapshotShort;
            slot.from = std.mem.readInt(i64, src[0..8], .little);
            slot.v_rows = 0;
            slot.held_count = 0;
            const rb: usize = @intCast(RING_BYTES);
            @memcpy(self.ring_pool.contents()[slot.slot_idx * rb ..][0..rb], src[8..][0..rb]);
        }
    };
}
