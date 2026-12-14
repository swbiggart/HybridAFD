// SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B DFlash2 Parallel Block-Diffusion CUDA Drafter (`--drafter <dir>`).
//!
//! Config-driven implementation for `RadixArk/Qwen4-35B-A3B-Dflash2` (5-layer GQA sliding-window
//! 2048 block-diffusion drafter with 2-tap dynamic causal convolutions and rank-256 predecessor /
//! successor codebook path selector).
//!
//! Memory footprint:
//! - ~536 MiB BF16 GPU weights (shared target `embed_tokens` + `lm_head`, zero extra vocab tables)
//! - ~242 MiB Host RAM for `predecessor_codebook` & `successor_codebook` (0 VRAM)
//! - 10.0 MiB GPU KV ring per concurrent stream (constant even at 1M context!)
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");

pub const BLOCK: usize = 8;
pub const MAX_DRAFTS: usize = BLOCK - 1; // 7
pub const LAYERS: usize = 5;
pub const NUM_TAPS: usize = 5;
pub const D: usize = 2048;
pub const FF: usize = 6144;
pub const QH: usize = 16;
pub const KVH: usize = 2;
pub const HD: usize = 128;
pub const KVW: usize = KVH * HD; // 256
pub const QKV: usize = QH * HD + 2 * KVW; // 2560
pub const WIN: i64 = 2048;
pub const GROUP: usize = 16;
pub const GROUPS: usize = D / GROUP; // 128
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const CW: usize = 2 * TOPK; // 32 ints per row (16 ids + 16 f32 bits)
pub const CH: usize = 16;
pub const CHUNK_COLS: usize = 4096;
pub const SCALE: f32 = 0.08838834764831845; // 128^-0.5
pub const MAX_S: usize = 16;
pub const MAX_M: usize = MAX_S * BLOCK; // 128
pub const MAX_MASKED: usize = MAX_S * MAX_DRAFTS; // 112
pub const MAX_CTX: usize = 128;
pub const TAP_ROW_BYTES: usize = NUM_TAPS * D * 2;
pub const RING_BYTES: u64 = LAYERS * 2 * @as(u64, @intCast(WIN)) * KVW * 2; // 10 MiB

pub const DFlash2Config = struct {
    hidden_size: usize = D,
    intermediate_size: usize = FF,
    num_hidden_layers: usize = LAYERS,
    num_attention_heads: usize = QH,
    num_key_value_heads: usize = KVH,
    head_dim: usize = HD,
    sliding_window: usize = @intCast(WIN),
    block_size: usize = BLOCK,
    vocab_size: usize = 248320,
    mask_token_id: u32 = 248077,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000000.0,
    selector_rank: usize = RANK,
    selector_top_k: usize = TOPK,
    target_layer_ids: [NUM_TAPS]usize = .{ 19, 23, 27, 31, 35 },
};

pub fn envDrafterPath() ?[]const u8 {
    const raw = std.c.getenv("AFD_DRAFTER") orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

pub fn envMaxDrafts(override: ?u32) usize {
    if (override) |n| {
        if (n >= 1 and n <= MAX_DRAFTS) return @intCast(n);
    }
    if (std.c.getenv("AFD_DFLASH2_DEPTH")) |raw| {
        const s = std.mem.span(raw);
        if (std.fmt.parseInt(usize, s, 10)) |v| {
            if (v >= 1 and v <= MAX_DRAFTS) return v;
        } else |_| {}
    }
    return MAX_DRAFTS;
}

pub fn envTapMode() i32 {
    const raw = std.c.getenv("AFD_DFLASH2_TAP_MODE") orelse return 3;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "attn_in_next")) return 3;
    if (std.mem.eql(u8, s, "attn_in")) return 4;
    if (std.mem.eql(u8, s, "mean")) return 0;
    if (std.mem.eql(u8, s, "s0")) return 1;
    if (std.mem.eql(u8, s, "sum")) return 2;
    return 3;
}

pub fn envTapShift() i32 {
    const raw = std.c.getenv("AFD_DFLASH2_TAP_SHIFT") orelse return 0;
    return std.fmt.parseInt(i32, std.mem.span(raw), 10) catch 0;
}

pub fn envLogRounds() u64 {
    const raw = std.c.getenv("AFD_DFLASH2_LOG") orelse return 0;
    return std.fmt.parseInt(u64, std.mem.span(raw), 10) catch 0;
}

pub fn totalExtraBytes(streams: usize) u64 {
    return totalExtraBytesFor(.cuda, streams);
}

pub fn totalExtraBytesFor(backend: @import("native_admission.zig").Backend, streams: usize) u64 {
    // ~536 MiB BF16 drafter weights + ~28 MiB persistent working buffers + CUDA-only prefill tap buffer + 10 MiB/stream ring.
    const tap_bytes: u64 = if (backend == .cuda)
        @as(u64, @import("native_admission.zig").cudaPrefillPassRows()) * TAP_ROW_BYTES
    else
        0;
    const fixed_bytes: u64 = 576 * 1024 * 1024 + tap_bytes;
    return fixed_bytes + @as(u64, streams) * RING_BYTES;
}

pub fn snapshotPayloadBytes() usize {
    return 8 + @as(usize, @intCast(RING_BYTES));
}

pub fn parseConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8) !DFlash2Config {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.BadDrafterConfig,
    };

    var out: DFlash2Config = .{};
    if (root.get("hidden_size")) |v| if (v == .integer) {
        out.hidden_size = @intCast(v.integer);
    };
    if (root.get("intermediate_size")) |v| if (v == .integer) {
        out.intermediate_size = @intCast(v.integer);
    };
    if (root.get("num_hidden_layers")) |v| if (v == .integer) {
        out.num_hidden_layers = @intCast(v.integer);
    };
    if (root.get("num_attention_heads")) |v| if (v == .integer) {
        out.num_attention_heads = @intCast(v.integer);
    };
    if (root.get("num_key_value_heads")) |v| if (v == .integer) {
        out.num_key_value_heads = @intCast(v.integer);
    };
    if (root.get("head_dim")) |v| if (v == .integer) {
        out.head_dim = @intCast(v.integer);
    };
    if (root.get("sliding_window")) |v| if (v == .integer) {
        out.sliding_window = @intCast(v.integer);
    };
    if (root.get("block_size")) |v| if (v == .integer) {
        out.block_size = @intCast(v.integer);
    };
    if (root.get("vocab_size")) |v| if (v == .integer) {
        out.vocab_size = @intCast(v.integer);
    };
    if (root.get("rms_norm_eps")) |v| {
        out.rms_norm_eps = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => out.rms_norm_eps,
        };
    }
    if (root.get("rope_theta")) |v| {
        out.rope_theta = switch (v) {
            .float => @floatCast(v.float),
            .integer => @floatFromInt(v.integer),
            else => out.rope_theta,
        };
    }
    if (root.get("dflash_config")) |dv| if (dv == .object) {
        const dc = dv.object;
        if (dc.get("block_size")) |v| if (v == .integer) {
            out.block_size = @intCast(v.integer);
        };
        if (dc.get("mask_token_id")) |v| if (v == .integer) {
            out.mask_token_id = @intCast(v.integer);
        };
        if (dc.get("selector_rank")) |v| if (v == .integer) {
            out.selector_rank = @intCast(v.integer);
        };
        if (dc.get("selector_top_k")) |v| if (v == .integer) {
            out.selector_top_k = @intCast(v.integer);
        };
        if (dc.get("target_layer_ids")) |tv| if (tv == .array) {
            if (tv.array.items.len != NUM_TAPS) return error.BadDrafterConfig;
            for (tv.array.items, 0..) |item, i| {
                if (item != .integer) return error.BadDrafterConfig;
                out.target_layer_ids[i] = @intCast(item.integer);
            }
        };
    };

    if (out.hidden_size != D or out.intermediate_size != FF or out.num_hidden_layers != LAYERS or
        out.num_attention_heads != QH or out.num_key_value_heads != KVH or out.head_dim != HD or
        out.sliding_window != @as(usize, @intCast(WIN)) or out.block_size != BLOCK or
        out.selector_rank != RANK or out.selector_top_k != TOPK)
    {
        return error.UnsupportedDrafterGeometry;
    }
    return out;
}

pub fn DFlash2(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);

    const Ent = struct { off: u64, n: u64 };

    return struct {
        const Self = @This();

        pub const Slot = struct {
            ring: C.DeviceBuffer,
            from: i64 = 0,
            v_step: u64 = 0,
            v_row0: usize = 0,
            v_rows: usize = 0,
            v_pos0: i64 = 0,
            held_drafts: [MAX_DRAFTS]u32 = @splat(0),
            held_probs: [MAX_DRAFTS]f64 = @splat(0.0),
            held_target_k: u32 = 0,
            held_count: usize = 0,

            pub fn reset(s: *Slot, b: *B) !void {
                try b.zero(s.ring, 0, s.ring.len);
                s.from = 0;
                s.v_step = 0;
                s.v_row0 = 0;
                s.v_rows = 0;
                s.v_pos0 = 0;
                s.held_probs = @splat(0.0);
                s.held_target_k = 0;
                s.held_count = 0;
            }

            pub fn deinit(s: *Slot) void {
                s.ring.free();
                s.* = undefined;
            }
        };

        pub const LayerW = struct {
            in_norm: C.DeviceBuffer,
            post_norm: C.DeviceBuffer,
            qn: C.DeviceBuffer,
            kn: C.DeviceBuffer,
            a_base: C.DeviceBuffer,
            m_base: C.DeviceBuffer,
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
            slot_idx: u32 = 0,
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
        draft_graphs: [MAX_S]?C.graph.Exec = @splat(null),
        draft_graph_logits_ptr: [MAX_S]u64 = @splat(0),
        draft_graph_head_ptr: [MAX_S]u64 = @splat(0),
        draft_graph_warmed: [MAX_S]bool = @splat(false),
        draft_graph_disabled: [MAX_S]bool = @splat(false),
        tap_mode: i32,
        tap_shift: i32,
        log_rounds: u64,
        calls: u64 = 0,
        verifies: u64 = 0,
        lost: u64 = 0,

        allocations: std.ArrayList(C.DeviceBuffer) = .empty,
        dummy: C.DeviceBuffer,
        fc: Model.Matrix,
        hnorm: C.DeviceBuffer,
        norm: C.DeviceBuffer,
        hproj_w: C.DeviceBuffer,
        mask_emb: C.DeviceBuffer,
        layers: [LAYERS]LayerW = undefined,

        // Host codebooks: [vocab_size, 256] BF16 (0 GPU VRAM).
        pred: []u16,
        succ: []u16,

        // Persistent device tap buffers + working scratch.
        max_prefill_rows: usize,
        taps_prefill: C.DeviceBuffer,
        taps_step: C.DeviceBuffer,
        cin: C.DeviceBuffer,
        c1: C.DeviceBuffer,
        ctx: C.DeviceBuffer,
        ckv: C.DeviceBuffer,
        cpos: C.DeviceBuffer,
        crings: C.DeviceBuffer,

        anchors_emb: C.DeviceBuffer,
        x: C.DeviceBuffer,
        y: C.DeviceBuffer,
        y2: C.DeviceBuffer,
        dyn: C.DeviceBuffer,
        qkv: C.DeviceBuffer,
        q: C.DeviceBuffer,
        kb: C.DeviceBuffer,
        vb: C.DeviceBuffer,
        att: C.DeviceBuffer,
        a_buf: C.DeviceBuffer,
        gu: C.DeviceBuffer,
        act: C.DeviceBuffer,
        hn: C.DeviceBuffer,
        hn_masked: C.DeviceBuffer,
        g_out: C.DeviceBuffer,
        bpos: C.DeviceBuffer,
        rings: C.DeviceBuffer,
        starts: C.DeviceBuffer,
        froms: C.DeviceBuffer,
        pm: C.DeviceBuffer,
        pl: C.DeviceBuffer,
        pacc: C.DeviceBuffer,
        pv: C.DeviceBuffer,
        pi: C.DeviceBuffer,
        tk: C.DeviceBuffer,

        // Host staging buffers.
        h_cpos: [MAX_CTX]i64 = undefined,
        h_crings: [MAX_CTX]u64 = undefined,
        h_bpos: [MAX_M]i32 = undefined,
        h_rings: [MAX_S]u64 = undefined,
        h_starts: [MAX_S]i64 = undefined,
        h_froms: [MAX_S]i64 = undefined,
        h_anchors: [MAX_S * D]u16 = undefined,
        h_cand: [MAX_MASKED * CW]i32 = undefined,
        h_gh: [MAX_MASKED * RANK]f32 = undefined,

        // CUDA kernel handles from qwen4_afd fatbin.
        fn_tap: C.Function,
        fn_rmsnorm: C.Function,
        fn_ctx_kv: C.Function,
        fn_block_qkv: C.Function,
        fn_conv: C.Function,
        fn_attn_part: C.Function,
        fn_attn_merge: C.Function,
        fn_swiglu: C.Function,
        fn_fill_embed: C.Function,
        fn_extract_masked: C.Function,
        fn_hproj: C.Function,
        fn_top16_part: C.Function,
        fn_top16_merge: C.Function,

        fn putBuf(self: *Self, bytes: []const u8) !C.DeviceBuffer {
            const buf = try self.backend.upload(bytes);
            errdefer self.backend.release(buf);
            try self.allocations.append(self.a, buf);
            return buf;
        }

        fn allocBuf(self: *Self, bytes: usize) !C.DeviceBuffer {
            const buf = try self.backend.allocate(bytes);
            errdefer self.backend.release(buf);
            try self.allocations.append(self.a, buf);
            return buf;
        }

        fn makeMatrix(self: *const Self, wbuf: C.DeviceBuffer, n: usize, k: usize) Model.Matrix {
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
            const e = ents.get(name) orelse {
                std.log.err("qwen4_dflash2: missing tensor {s}", .{name});
                return error.DrafterTensorMissing;
            };
            if (e.n != want_bytes) {
                std.log.err("qwen4_dflash2: {s} has {d} bytes, expected {d}", .{ name, e.n, want_bytes });
                return error.DrafterTensorShape;
            }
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
            var stacked = try self.a.alloc(u8, total_rows * k * 2);
            defer self.a.free(stacked);
            var off: usize = 0;
            for (names, rows) |name, r| {
                const nb = r * k * 2;
                const bytes = try readTensor(self.a, io, file, ents, name, nb, tmp);
                @memcpy(stacked[off..][0..nb], bytes);
                off += nb;
            }
            const buf = try self.putBuf(stacked);
            return self.makeMatrix(buf, total_rows, k);
        }

        pub fn load(
            a: std.mem.Allocator,
            io: std.Io,
            b: *B,
            dir: []const u8,
            target_model: *const Model,
            target_cfg: *const cfg.Config,
            afd_mod: C.Module,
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
                .max_drafts = envMaxDrafts(depth_override),
                .tap_mode = envTapMode(),
                .tap_shift = envTapShift(),
                .log_rounds = envLogRounds(),
                .dummy = undefined,
                .fc = undefined,
                .hnorm = undefined,
                .norm = undefined,
                .hproj_w = undefined,
                .mask_emb = undefined,
                .pred = &.{},
                .succ = &.{},
                .max_prefill_rows = @max(MAX_CTX, @import("native_admission.zig").cudaPrefillPassRows()),
                .taps_prefill = undefined,
                .taps_step = undefined,
                .cin = undefined,
                .c1 = undefined,
                .ctx = undefined,
                .ckv = undefined,
                .cpos = undefined,
                .crings = undefined,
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
                .rings = undefined,
                .starts = undefined,
                .froms = undefined,
                .pm = undefined,
                .pl = undefined,
                .pacc = undefined,
                .pv = undefined,
                .pi = undefined,
                .tk = undefined,
                .fn_tap = try afd_mod.function("qwen4_df_tap"),
                .fn_rmsnorm = try afd_mod.function("qwen4_df_rmsnorm"),
                .fn_ctx_kv = try afd_mod.function("qwen4_df_ctx_kv"),
                .fn_block_qkv = try afd_mod.function("qwen4_df_block_qkv"),
                .fn_conv = try afd_mod.function("qwen4_df_conv"),
                .fn_attn_part = try afd_mod.function("qwen4_df_attn_part"),
                .fn_attn_merge = try afd_mod.function("qwen4_df_attn_merge"),
                .fn_swiglu = try afd_mod.function("qwen4_df_swiglu"),
                .fn_fill_embed = try afd_mod.function("qwen4_df_fill_block_embed"),
                .fn_extract_masked = try afd_mod.function("qwen4_df_extract_masked"),
                .fn_hproj = try afd_mod.function("qwen4_df_hproj_f32"),
                .fn_top16_part = try afd_mod.function("qwen4_df_top16_part"),
                .fn_top16_merge = try afd_mod.function("qwen4_df_top16_merge"),
            };
            errdefer self.deinit();

            self.dummy = try self.allocBuf(256);

            var tmp: std.ArrayList(u8) = .empty;
            defer tmp.deinit(a);

            // Load host-RAM selector codebooks (0 VRAM).
            const cb_elems = df_cfg.vocab_size * RANK;
            self.pred = try a.alloc(u16, cb_elems);
            self.succ = try a.alloc(u16, cb_elems);
            {
                const pb = try readTensor(a, io, file, &ents, "candidate_selector.predecessor_codebook", cb_elems * 2, &tmp);
                @memcpy(std.mem.sliceAsBytes(self.pred), pb);
                const sb = try readTensor(a, io, file, &ents, "candidate_selector.successor_codebook", cb_elems * 2, &tmp);
                @memcpy(std.mem.sliceAsBytes(self.succ), sb);
            }

            // Global weights.
            self.fc = try self.loadStacked(io, file, &ents, &.{"fc.weight"}, &.{D}, NUM_TAPS * D, &tmp);
            self.hnorm = try self.putBuf(try readTensor(a, io, file, &ents, "hidden_norm.weight", D * 2, &tmp));
            self.norm = try self.putBuf(try readTensor(a, io, file, &ents, "norm.weight", D * 2, &tmp));
            self.hproj_w = try self.putBuf(try readTensor(a, io, file, &ents, "candidate_selector.hidden_projection.weight", RANK * D * 2, &tmp));

            // Cache <|MASK|> token embedding on GPU (4 KiB).
            var mask_row: [D]u16 = undefined;
            var prob: cfg.Problem = .{};
            try target_model.weights.lookup(target_model.embedding, df_cfg.mask_token_id, &mask_row, &prob);
            self.mask_emb = try self.putBuf(std.mem.sliceAsBytes(&mask_row));

            // Per-layer weights.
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

            // Working device buffers (~28 MiB + prefill tap buffer).
            const chunks = (target_cfg.vocab + CHUNK_COLS - 1) / CHUNK_COLS;
            self.taps_prefill = try self.allocBuf(self.max_prefill_rows * TAP_ROW_BYTES);
            self.taps_step = try self.allocBuf(MAX_M * TAP_ROW_BYTES);
            self.cin = try self.allocBuf(MAX_CTX * TAP_ROW_BYTES);
            self.c1 = try self.allocBuf(MAX_CTX * D * 2);
            self.ctx = try self.allocBuf(MAX_CTX * D * 2);
            self.ckv = try self.allocBuf(MAX_CTX * 2 * KVW * 2);
            self.cpos = try self.allocBuf(MAX_CTX * 8);
            self.crings = try self.allocBuf(MAX_CTX * 8);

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
            self.rings = try self.allocBuf(MAX_S * 8);
            self.starts = try self.allocBuf(MAX_S * 8);
            self.froms = try self.allocBuf(MAX_S * 8);
            self.pm = try self.allocBuf(MAX_M * QH * CH * 4);
            self.pl = try self.allocBuf(MAX_M * QH * CH * 4);
            self.pacc = try self.allocBuf(MAX_M * QH * CH * HD * 4);
            self.pv = try self.allocBuf(MAX_MASKED * chunks * TOPK * 4);
            self.pi = try self.allocBuf(MAX_MASKED * chunks * TOPK * 4);
            self.tk = try self.allocBuf(MAX_MASKED * CW * 4);

            std.log.info(
                "qwen4_dflash2: loaded DFlash2 drafter from {s} (layers={d}, block={d}, max_drafts={d}, win={d}, taps={any}, mode={d}, shift={d})",
                .{ dir, LAYERS, BLOCK, self.max_drafts, WIN, df_cfg.target_layer_ids, self.tap_mode, self.tap_shift },
            );
            return self;
        }

        pub fn deinit(self: *Self) void {
            for (&self.draft_graphs) |*og| {
                if (og.*) |*gexec| {
                    gexec.deinit();
                    og.* = null;
                }
            }
            for (self.allocations.items) |buf| self.backend.release(buf);
            self.allocations.deinit(self.a);
            if (self.pred.len > 0) self.a.free(self.pred);
            if (self.succ.len > 0) self.a.free(self.succ);
            self.* = undefined;
        }

        pub fn openSlot(self: *Self) !Slot {
            var ring = try C.DeviceBuffer.alloc(self.backend.driver, RING_BYTES);
            errdefer ring.free();
            try self.backend.zero(ring, 0, ring.len);
            return .{ .ring = ring };
        }

        pub fn tapSlotForLayer(self: *const Self, layer_idx: usize) ?i32 {
            const shifted: i64 = @as(i64, @intCast(layer_idx)) + @as(i64, self.tap_shift);
            for (self.cfg.target_layer_ids, 0..) |tl, idx| {
                if (@as(i64, @intCast(tl)) == shifted) return @intCast(idx);
            }
            return null;
        }

        /// Called at the start of attention (`delta`/`indexed`) on single-stream `attention.mixed` [rows, D].
        /// Active for `tap_mode == 3` (`attn_in_next`: layer == tl + 1) and `tap_mode == 4` (`attn_in`: layer == tl).
        pub fn tapAttnIn(self: *const Self, _: anytype, layer_idx: usize, x_buf: C.DeviceBuffer, x_off: usize, rows: usize, prefill: bool) !void {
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
            const out_ptr = if (prefill) self.taps_prefill.ptr else self.taps_step.ptr;
            var args: C.Args = .{};
            args.add(@as(u64, x_buf.ptr + x_off));
            args.add(@as(u64, out_ptr));
            args.add(s);
            args.add(self.tap_mode);
            try C.launch.launch(
                self.fn_tap,
                .{ .grid = .{ .x = @intCast(rows), .y = D / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                self.backend.stream,
                &args,
            );
        }

        /// Called at the end of each target layer in `gpu_ops.finishLayer` (active only for 4-stream residual modes 0..2).
        pub fn tapLayer(self: *const Self, _: anytype, layer_idx: usize, h_buf: C.DeviceBuffer, h_off: usize, rows: usize, prefill: bool) !void {
            if (self.tap_mode >= 3) return;
            const slot_i = self.tapSlotForLayer(layer_idx) orelse return;
            if (rows == 0) return;
            const out_ptr = if (prefill) self.taps_prefill.ptr else self.taps_step.ptr;
            var args: C.Args = .{};
            args.add(@as(u64, h_buf.ptr + h_off));
            args.add(@as(u64, out_ptr));
            args.add(slot_i);
            args.add(self.tap_mode);
            try C.launch.launch(
                self.fn_tap,
                .{ .grid = .{ .x = @intCast(rows), .y = D / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                self.backend.stream,
                &args,
            );
        }

        fn launchRmsNorm(self: *const Self, x_ptr: u64, w_ptr: u64, out_ptr: u64, rows: usize) !void {
            var args: C.Args = .{};
            args.add(x_ptr);
            args.add(w_ptr);
            args.add(out_ptr);
            args.add(self.cfg.rms_norm_eps);
            try C.launch.launch(
                self.fn_rmsnorm,
                .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                self.backend.stream,
                &args,
            );
        }

        fn launchConv(self: *const Self, z_ptr: u64, which: i32, base_ptr: u64, out_ptr: u64, add: bool, rows: usize) !void {
            var args: C.Args = .{};
            args.add(z_ptr);
            args.add(@as(u64, self.dyn.ptr));
            args.add(which);
            args.add(base_ptr);
            args.add(out_ptr);
            args.add(@as(i32, @intFromBool(add)));
            try C.launch.launch(
                self.fn_conv,
                .{ .grid = .{ .x = @intCast(rows), .y = D / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                self.backend.stream,
                &args,
            );
        }

        fn projectMat(gpu: anytype, mat: Model.Matrix, x_buf: C.DeviceBuffer, rows: usize, k: usize, y_buf: C.DeviceBuffer, n: usize) !void {
            const prev_pf = gpu.in_prefill;
            gpu.in_prefill = (rows >= 16);
            defer gpu.in_prefill = prev_pf;
            const xt: Scratch.Tensor = .{ .buffer = x_buf, .offset = 0, .rows = rows, .width = k, .kind = .bf16 };
            const yt: Scratch.Tensor = .{ .buffer = y_buf, .offset = 0, .rows = rows, .width = n, .kind = .bf16 };
            try gpu.project(mat, xt, yt);
        }

        fn ingestRows(self: *Self, gpu: anytype, n: usize) !void {
            if (n == 0) return;
            try self.backend.write(self.cpos, 0, std.mem.sliceAsBytes(self.h_cpos[0..n]));
            try self.backend.write(self.crings, 0, std.mem.sliceAsBytes(self.h_crings[0..n]));

            try projectMat(gpu, self.fc, self.cin, n, NUM_TAPS * D, self.c1, D);
            try self.launchRmsNorm(self.c1.ptr, self.hnorm.ptr, self.ctx.ptr, n);

            for (self.layers, 0..) |lw, li| {
                try projectMat(gpu, lw.kv, self.ctx, n, D, self.ckv, 2 * KVW);
                var args: C.Args = .{};
                args.add(@as(u64, self.ckv.ptr));
                args.add(@as(u64, lw.kn.ptr));
                args.add(@as(u64, self.cpos.ptr));
                args.add(@as(u64, self.crings.ptr));
                args.add(@as(i32, @intCast(li)));
                args.add(self.cfg.rms_norm_eps);
                args.add(self.cfg.rope_theta);
                try C.launch.launch(
                    self.fn_ctx_kv,
                    .{ .grid = .{ .x = @intCast(n), .y = KVH, .z = 1 }, .block = .{ .x = 64, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &args,
                );
            }
        }

        /// Ingest a prefill chunk's tapped rows (pos0 .. pos0+rows-1) into slot's sliding-window ring.
        /// Since the ring capacity is WIN=2048, skip overwritten prefix rows when rows > WIN (bit-identical ring state).
        pub fn ingestPrefill(self: *Self, gpu: anytype, slot: *Slot, pos0: usize, rows: usize) !void {
            if (rows == 0) return;
            if (rows > self.max_prefill_rows) return error.DrafterContextTooWide;
            const win_u: usize = @intCast(WIN);
            var off: usize = if (rows > win_u) rows - win_u else 0;
            while (off < rows) {
                const n = @min(MAX_CTX, rows - off);
                try self.backend.copy(self.cin, 0, self.taps_prefill, off * TAP_ROW_BYTES, n * TAP_ROW_BYTES);
                for (0..n) |j| {
                    self.h_cpos[j] = @intCast(pos0 + off + j);
                    self.h_crings[j] = slot.ring.ptr;
                }
                try self.ingestRows(gpu, n);
                off += n;
            }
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

        fn selectStream(self: *const Self, stream_idx: usize, anchor: u32, out_drafts: *[MAX_DRAFTS]u32, out_conf: *[MAX_DRAFTS]f32) void {
            var prev: usize = if (anchor < self.cfg.vocab_size) anchor else 0;
            for (0..MAX_DRAFTS) |step| {
                const mr = stream_idx * MAX_DRAFTS + step;
                const blk = self.h_cand[mr * CW ..][0..CW];
                var best_id: u32 = @intCast(prev);
                var best_sc: f32 = -std.math.inf(f32);
                var found = false;
                var cand_scores: [TOPK]f32 = undefined;
                var n_valid: usize = 0;

                const g = self.h_gh[mr * RANK ..][0..RANK];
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
                    cand_scores[n_valid] = sc;
                    n_valid += 1;
                    if (!found or sc > best_sc) {
                        found = true;
                        best_sc = sc;
                        best_id = @intCast(cid);
                    }
                }
                var conf: f32 = 0.5;
                if (found and n_valid > 0) {
                    var sum_exp: f32 = 0.0;
                    for (cand_scores[0..n_valid]) |sc| {
                        sum_exp += @exp(sc - best_sc);
                    }
                    if (sum_exp > 0.0 and std.math.isFinite(sum_exp)) {
                        conf = std.math.clamp(1.0 / sum_exp, 0.01, 0.995);
                    }
                }
                out_drafts[step] = best_id;
                out_conf[step] = conf;
                prev = best_id;
            }
        }

        fn encodeDraftBody(self: *Self, gpu: anytype, model: *const Model, logits: Scratch.Tensor, S: usize) !void {
            const M = S * BLOCK;
            const M_masked = S * MAX_DRAFTS;
            // Fill x[S*8, D] on GPU (t=0 anchor, t=1..7 mask).
            {
                var args: C.Args = .{};
                args.add(@as(u64, self.anchors_emb.ptr));
                args.add(@as(u64, self.mask_emb.ptr));
                args.add(@as(u64, self.x.ptr));
                try C.launch.launch(
                    self.fn_fill_embed,
                    .{ .grid = .{ .x = @intCast(M), .y = D / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &args,
                );
            }

            // 4. Five DFlash2 layers.
            for (self.layers, 0..) |lw, li| {
                // Attention block wrapped in 2-tap dynamic causal conv.
                try self.launchRmsNorm(self.x.ptr, lw.in_norm.ptr, self.y.ptr, M);
                try projectMat(gpu, lw.a_proj, self.y, M, D, self.dyn, 4 * GROUPS);
                try self.launchConv(self.y.ptr, 0, lw.a_base.ptr, self.y2.ptr, false, M);
                try projectMat(gpu, lw.qkv, self.y2, M, D, self.qkv, QKV);
                {
                    var args: C.Args = .{};
                    args.add(@as(u64, self.qkv.ptr));
                    args.add(@as(u64, lw.qn.ptr));
                    args.add(@as(u64, lw.kn.ptr));
                    args.add(@as(u64, self.bpos.ptr));
                    args.add(self.cfg.rms_norm_eps);
                    args.add(self.cfg.rope_theta);
                    args.add(@as(u64, self.q.ptr));
                    args.add(@as(u64, self.kb.ptr));
                    args.add(@as(u64, self.vb.ptr));
                    try C.launch.launch(
                        self.fn_block_qkv,
                        .{ .grid = .{ .x = @intCast(M), .y = QH + KVH, .z = 1 }, .block = .{ .x = 64, .y = 1, .z = 1 } },
                        self.backend.stream,
                        &args,
                    );
                }
                {
                    var args: C.Args = .{};
                    args.add(@as(u64, self.q.ptr));
                    args.add(@as(u64, self.kb.ptr));
                    args.add(@as(u64, self.vb.ptr));
                    args.add(@as(u64, self.rings.ptr));
                    args.add(@as(u64, self.starts.ptr));
                    args.add(@as(u64, self.froms.ptr));
                    args.add(@as(i32, @intCast(li)));
                    args.add(SCALE);
                    args.add(@as(u64, self.pm.ptr));
                    args.add(@as(u64, self.pl.ptr));
                    args.add(@as(u64, self.pacc.ptr));
                    try C.launch.launch(
                        self.fn_attn_part,
                        .{ .grid = .{ .x = @intCast(S), .y = KVH, .z = CH }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                        self.backend.stream,
                        &args,
                    );
                    var margs: C.Args = .{};
                    margs.add(@as(u64, self.pm.ptr));
                    margs.add(@as(u64, self.pl.ptr));
                    margs.add(@as(u64, self.pacc.ptr));
                    margs.add(@as(u64, self.att.ptr));
                    try C.launch.launch(
                        self.fn_attn_merge,
                        .{ .grid = .{ .x = @intCast(M), .y = QH, .z = 1 }, .block = .{ .x = HD, .y = 1, .z = 1 } },
                        self.backend.stream,
                        &margs,
                    );
                }
                try projectMat(gpu, lw.o, self.att, M, QH * HD, self.a_buf, D);
                try self.launchConv(self.a_buf.ptr, 1, lw.a_base.ptr + 2 * D * 2, self.x.ptr, true, M);

                // MLP block wrapped in 2-tap dynamic causal conv.
                try self.launchRmsNorm(self.x.ptr, lw.post_norm.ptr, self.y.ptr, M);
                try projectMat(gpu, lw.m_proj, self.y, M, D, self.dyn, 4 * GROUPS);
                try self.launchConv(self.y.ptr, 0, lw.m_base.ptr, self.y2.ptr, false, M);
                try projectMat(gpu, lw.gu, self.y2, M, D, self.gu, 2 * FF);
                {
                    var args: C.Args = .{};
                    args.add(@as(u64, self.gu.ptr));
                    args.add(@as(u64, self.act.ptr));
                    args.add(@as(i32, @intCast(FF)));
                    try C.launch.launch(
                        self.fn_swiglu,
                        .{ .grid = .{ .x = @intCast(M), .y = (FF + 1023) / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                        self.backend.stream,
                        &args,
                    );
                }
                try projectMat(gpu, lw.down, self.act, M, FF, self.a_buf, D);
                try self.launchConv(self.a_buf.ptr, 1, lw.m_base.ptr + 2 * D * 2, self.x.ptr, true, M);
            }

            // 5. Final norm -> extract only 7*S masked rows -> shared lm_head -> top16 + selector hproj.
            try self.launchRmsNorm(self.x.ptr, self.norm.ptr, self.hn.ptr, M);
            {
                var args: C.Args = .{};
                args.add(@as(u64, self.hn.ptr));
                args.add(@as(u64, self.hn_masked.ptr));
                try C.launch.launch(
                    self.fn_extract_masked,
                    .{ .grid = .{ .x = @intCast(M_masked), .y = D / 1024, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &args,
                );
            }

            {
                const prev_pf = gpu.in_prefill;
                gpu.in_prefill = (M_masked >= 16);
                defer gpu.in_prefill = prev_pf;
                const hn_t: Scratch.Tensor = .{ .buffer = self.hn_masked, .offset = 0, .rows = M_masked, .width = D, .kind = .bf16 };
                try gpu.project(model.head, hn_t, logits);
            }

            const chunks = (self.target_vocab + CHUNK_COLS - 1) / CHUNK_COLS;
            {
                var p_args: C.Args = .{};
                p_args.add(@as(u64, logits.buffer.ptr + logits.offset));
                p_args.add(@as(i32, @intCast(self.target_vocab)));
                p_args.add(@as(u64, self.pv.ptr));
                p_args.add(@as(u64, self.pi.ptr));
                try C.launch.launch(
                    self.fn_top16_part,
                    .{ .grid = .{ .x = @intCast(M_masked), .y = @intCast(chunks), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &p_args,
                );
                var m_args: C.Args = .{};
                m_args.add(@as(u64, self.pv.ptr));
                m_args.add(@as(u64, self.pi.ptr));
                m_args.add(@as(i32, @intCast(chunks)));
                m_args.add(@as(u64, self.tk.ptr));
                try C.launch.launch(
                    self.fn_top16_merge,
                    .{ .grid = .{ .x = @intCast(M_masked), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &m_args,
                );
            }
            {
                var h_args: C.Args = .{};
                h_args.add(@as(u64, self.hn_masked.ptr));
                h_args.add(@as(u64, self.hproj_w.ptr));
                h_args.add(@as(u64, self.g_out.ptr));
                try C.launch.launch(
                    self.fn_hproj,
                    .{ .grid = .{ .x = @intCast(M_masked), .y = RANK / 4, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } },
                    self.backend.stream,
                    &h_args,
                );
            }
        }

        /// Absorb kept verify rows into each slot's ring and run ONE batched 5-layer DFlash2 block pass.
        pub fn draftBatch(self: *Self, gpu: anytype, model: *const Model, scratch: *Scratch, reqs: []const BatchItem, p: *cfg.Problem) !void {
            if (reqs.len == 0) return;
            if (reqs.len > MAX_S) return error.TooManyStreams;

            // 1. Ingest kept verify rows for streams that verified in the latest step.
            var n_ing: usize = 0;
            for (reqs) |q| {
                if (q.n_kept == 0) continue;
                const s = q.slot;
                if (s.v_step != self.verifies or q.n_kept > s.v_rows or s.v_pos0 + @as(i64, @intCast(q.n_kept)) != q.pos) {
                    s.from = q.pos;
                    self.lost += 1;
                    continue;
                }
                try self.backend.copy(self.cin, n_ing * TAP_ROW_BYTES, self.taps_step, s.v_row0 * TAP_ROW_BYTES, q.n_kept * TAP_ROW_BYTES);
                for (0..q.n_kept) |j| {
                    self.h_cpos[n_ing + j] = s.v_pos0 + @as(i64, @intCast(j));
                    self.h_crings[n_ing + j] = s.ring.ptr;
                }
                n_ing += q.n_kept;
            }
            if (n_ing > 0) try self.ingestRows(gpu, n_ing);

            // 2. Collect streams requesting >= 1 draft token.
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

            const M = S * BLOCK;
            const M_masked = S * MAX_DRAFTS;

            // 3. Look up S anchor embeddings (host -> GPU) & build block tables.
            for (0..S) |si| {
                const q = reqs[active_idx[si]];
                try model.weights.lookup(model.embedding, q.anchor, self.h_anchors[si * D ..][0..D], p);
                self.h_rings[si] = q.slot.ring.ptr;
                self.h_starts[si] = q.pos;
                self.h_froms[si] = q.slot.from;
                for (0..BLOCK) |t| {
                    self.h_bpos[si * BLOCK + t] = @intCast(q.pos + @as(i64, @intCast(t)));
                }
            }
            try self.backend.writeDirect(self.anchors_emb, 0, std.mem.sliceAsBytes(self.h_anchors[0 .. S * D]));
            try self.backend.writeDirect(self.bpos, 0, std.mem.sliceAsBytes(self.h_bpos[0..M]));
            try self.backend.writeDirect(self.rings, 0, std.mem.sliceAsBytes(self.h_rings[0..S]));
            try self.backend.writeDirect(self.starts, 0, std.mem.sliceAsBytes(self.h_starts[0..S]));
            try self.backend.writeDirect(self.froms, 0, std.mem.sliceAsBytes(self.h_froms[0..S]));

            try scratch.rewind(0);
            const logits = try scratch.take(M_masked, self.target_vocab, .bf16);
            const logits_ptr = logits.buffer.ptr + logits.offset;

            // 4-5. Execute 5-layer DFlash2 body + lm_head + top16 + hproj (CUDA Graph for S=1..MAX_S).
            // For S >= 2 (M >= 16), run one eager pass first so cuBLASLt heuristic plans are cached
            // outside stream capture before capturing `draft_graphs[S - 1]`.
            const gi = S - 1;
            const use_df_graph = S >= 1 and S <= MAX_S and gpu.use_cuda_graphs and !gpu.prof.active and !self.draft_graph_disabled[gi];
            if (use_df_graph and (S == 1 or self.draft_graph_warmed[gi])) {
                if (self.draft_graphs[gi] != null and
                    self.draft_graph_logits_ptr[gi] == logits_ptr and
                    self.draft_graph_head_ptr[gi] == model.head.weight.ptr)
                {
                    try self.draft_graphs[gi].?.launchOn(self.backend.stream);
                } else {
                    if (self.draft_graphs[gi]) |*old_g| {
                        try self.backend.drain();
                        old_g.deinit();
                        self.draft_graphs[gi] = null;
                    }
                    const cap_ok: bool = cap_blk: {
                        C.graph.beginCapture(self.backend.stream, .thread_local) catch |err| {
                            std.log.warn("qwen4_dflash2: CUDA graph beginCapture failed for S={d} ({s}); using eager", .{ S, @errorName(err) });
                            break :cap_blk false;
                        };
                        var capturing = true;
                        errdefer if (capturing) {
                            if (C.graph.endCapture(self.backend.stream)) |cg_abort| {
                                var cg_mut = cg_abort;
                                cg_mut.deinit();
                            } else |_| {}
                        };
                        self.encodeDraftBody(gpu, model, logits, S) catch |err| {
                            std.log.warn("qwen4_dflash2: CUDA graph encode failed for S={d} ({s}); using eager", .{ S, @errorName(err) });
                            if (C.graph.endCapture(self.backend.stream)) |cg_abort| {
                                var cg_mut = cg_abort;
                                cg_mut.deinit();
                            } else |_| {}
                            capturing = false;
                            break :cap_blk false;
                        };
                        var cg = C.graph.endCapture(self.backend.stream) catch |err| {
                            capturing = false;
                            std.log.warn("qwen4_dflash2: CUDA graph endCapture failed for S={d} ({s}); using eager", .{ S, @errorName(err) });
                            break :cap_blk false;
                        };
                        capturing = false;
                        defer cg.deinit();
                        var exec = cg.instantiate() catch |err| {
                            std.log.warn("qwen4_dflash2: CUDA graph instantiate failed for S={d} ({s}); using eager", .{ S, @errorName(err) });
                            break :cap_blk false;
                        };
                        errdefer exec.deinit();
                        exec.upload(self.backend.stream) catch |err| {
                            exec.deinit();
                            std.log.warn("qwen4_dflash2: CUDA graph upload failed for S={d} ({s}); using eager", .{ S, @errorName(err) });
                            break :cap_blk false;
                        };
                        try exec.launchOn(self.backend.stream);
                        self.draft_graphs[gi] = exec;
                        self.draft_graph_logits_ptr[gi] = logits_ptr;
                        self.draft_graph_head_ptr[gi] = model.head.weight.ptr;
                        break :cap_blk true;
                    };
                    if (!cap_ok) {
                        self.draft_graph_disabled[gi] = true;
                        try self.encodeDraftBody(gpu, model, logits, S);
                    }
                }
            } else {
                try self.encodeDraftBody(gpu, model, logits, S);
                if (S >= 2 and S <= MAX_S) self.draft_graph_warmed[gi] = true;
            }

            // 6. Download compact top-16 + hproj (~112 KiB max) and run host codebook path selector.
            try self.backend.readInto(std.mem.sliceAsBytes(self.h_cand[0 .. M_masked * CW]), self.tk, 0);
            try self.backend.readInto(std.mem.sliceAsBytes(self.h_gh[0 .. M_masked * RANK]), self.g_out, 0);
            try self.backend.drain();

            for (0..S) |si| {
                const q = reqs[active_idx[si]];
                var raw_conf: [MAX_DRAFTS]f32 = @splat(0.5);
                self.selectStream(si, q.anchor, &q.slot.held_drafts, &raw_conf);
                const avail = @min(q.depth, self.max_drafts);
                q.slot.held_target_k = @intCast(avail);
                q.slot.held_count = avail;
                var run: f64 = 1.0;
                for (0..MAX_DRAFTS) |j| {
                    if (j < avail) {
                        const c_f: f64 = raw_conf[j];
                        const p_j = if (std.math.isFinite(c_f) and c_f >= 0.0 and c_f <= 1.0) c_f else 0.5;
                        run *= std.math.clamp(p_j, 0.05, 0.995);
                        q.slot.held_probs[j] = run;
                    } else {
                        q.slot.held_probs[j] = 0.0;
                    }
                }
                if (self.calls < self.log_rounds) {
                    std.log.info(
                        "qwen4_dflash2 round {d}: pos={d} kept={d} anchor={d} avail={d} drafts={any}",
                        .{ self.calls, q.pos, q.n_kept, q.anchor, avail, q.slot.held_drafts[0..avail] },
                    );
                }
            }
            self.calls += 1;
        }

        pub fn captureSnapshot(self: *Self, slot: *const Slot, dst: []u8) !void {
            if (dst.len < snapshotPayloadBytes()) return error.Qwen4SnapshotShort;
            std.mem.writeInt(i64, dst[0..8], slot.from, .little);
            try self.backend.readInto(dst[8..][0..@intCast(RING_BYTES)], slot.ring, 0);
            try self.backend.drain();
        }

        pub fn restoreSnapshot(self: *Self, slot: *Slot, src: []const u8) !void {
            if (src.len < snapshotPayloadBytes()) return error.Qwen4SnapshotShort;
            slot.from = std.mem.readInt(i64, src[0..8], .little);
            slot.v_rows = 0;
            slot.held_probs = @splat(0.0);
            slot.held_target_k = 0;
            slot.held_count = 0;
            try self.backend.writeDirect(slot.ring, 0, src[8..][0..@intCast(RING_BYTES)]);
            try self.backend.drain();
        }
    };
}
