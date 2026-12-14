// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Native geometry and a conservative whole-path budget are proved before a device allocation or kernel load.
const std = @import("std");
const cfg = @import("config.zig");
const qsa = @import("cuda_attention.zig");
pub const Backend = enum { metal, cuda };
pub const min_prefill_rows: usize = 128;
pub const max_prefill_rows: usize = 4096;
const metal_nax_large_budget: u64 = @as(u64, 52) << 30;

/// Prefill pass row budget: env-overridable via `AFD_PREFILL_PASS_ROWS` (128..4096; rounded to a
/// multiple of 64 on Metal to align with C=64 WY-NAX GDN chunks).
/// Defaults to 4096 on Metal 4 NAX with >=52 GiB memory budget (saturates 256E top-8 grouped MoE
/// L2 weight reuse), 512 on non-NAX or <=48 GB Macs, and 128 on CUDA.
pub fn prefillPassRowsFor(backend: Backend, has_nax: bool, budget: u64) usize {
    const default_rows: usize = if (backend == .metal)
        (if (has_nax and budget >= metal_nax_large_budget) @as(usize, 4096) else @as(usize, 512))
    else
        128;
    const raw = std.c.getenv("AFD_PREFILL_PASS_ROWS") orelse return default_rows;
    const parsed = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return default_rows;
    const clamped = std.math.clamp(parsed, min_prefill_rows, max_prefill_rows);
    return if (backend == .metal) @max(min_prefill_rows, (clamped / 64) * 64) else clamped;
}

pub fn prefillPassRows(backend: Backend) usize {
    return prefillPassRowsFor(backend, true, std.math.maxInt(u64));
}
pub fn check(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !qsa.Geometry {
    if (c.streams < 2 or c.streams > 8) return p.reject("hc_count");
    if (c.hidden == 0 or c.hidden % 256 != 0 or c.hidden % 4 != 0 or c.hidden > std.math.maxInt(i32) / (128 * c.streams)) return p.reject("hidden_size");
    if (c.key_dim != 128) return p.reject("linear_key_head_dim");
    if (c.value_dim != 128) return p.reject("linear_value_head_dim");
    if (c.value_heads == 0 or c.value_heads % 2 != 0) return p.reject("linear_num_value_heads");
    if (c.conv != 4) return p.reject("linear_conv_kernel_dim");
    const g = try qsa.Geometry.of(c, p);
    if (backend == .metal and g.top > 512) return p.reject("indexer_budget");
    if (g.top > std.math.maxInt(i32) / (2 * 1024)) return p.reject("indexer_budget");
    if (c.ple_count > 0) {
        const tail = std.math.mul(usize, c.ple_conv - 1, c.ngram) catch return p.reject("ple_conv_kernel_size");
        if (tail > std.math.maxInt(i32) / c.wide()) return p.reject("ple_conv_kernel_size");
    }
    return g;
}
pub const max_cuda_prefill_rows: usize = 4096;
pub const default_cuda_prefill_rows: usize = 4096;
pub const cuda_gdn_chunk_rows: usize = 64;

pub fn cudaGdnChunkEnabled() bool {
    const env_val = std.c.getenv("AFD_GDN_CHUNK") orelse return true;
    const s = std.mem.span(env_val);
    return !(s.len > 0 and s[0] == '0');
}

pub fn alignCudaPrefillPassRows(raw: usize, align_64: bool) usize {
    const min_rows: usize = if (align_64) cuda_gdn_chunk_rows else 128;
    const clamped = std.math.clamp(raw, min_rows, max_cuda_prefill_rows);
    return if (align_64) (clamped / cuda_gdn_chunk_rows) * cuda_gdn_chunk_rows else clamped;
}

pub fn stepDownCudaPrefillPassRows(cur: usize, align_64: bool) usize {
    const min_rows: usize = if (align_64) cuda_gdn_chunk_rows else 128;
    if (cur <= min_rows) return min_rows;
    const half = cur / 2;
    return @max(min_rows, if (align_64) (half / cuda_gdn_chunk_rows) * cuda_gdn_chunk_rows else half);
}

pub fn cudaPrefillPassRows() usize {
    const align_64 = cudaGdnChunkEnabled();
    if (std.c.getenv("AFD_PREFILL_PASS_ROWS")) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0) {
            if (std.fmt.parseInt(usize, s, 10)) |v| {
                return alignCudaPrefillPassRows(v, align_64);
            } else |_| {}
        }
    }
    return default_cuda_prefill_rows;
}

pub const Options = struct { capacity: usize, window: usize = 16, streams: usize = 1, budget: u64, has_nax: bool = true, config_digest: ?[32]u8 = null, drafter: ?[]const u8 = null, mtp_drafts: ?u32 = null };
pub const Plan = struct {
    rows: usize,
    prefill_rows: usize = 128,
    scratch: usize,
    /// Per-slot O(1) recurrent/conv/PLE state bytes (or full legacy state bytes when `kv_pool_pages == 0`).
    state: usize,
    last_logits: usize,
    auxiliary: usize,
    weights: u64,
    device: u64,
    /// D26 startup-allocated shared growing KV page pool parameters (`0` if model has no indexed_attention layers).
    kv_pool_pages: usize = 0,
    kv_page_tokens: u32 = 256,
    kv_page_bytes: usize = 0,
    kv_pool_bytes: u64 = 0,
    kv_table_bytes: u64 = 0,

    fn align256(n: usize) !usize {
        return (try std.math.add(usize, n, 255)) & ~@as(usize, 255);
    }

    pub fn pagedKvGeometry(c: *const cfg.Config, capacity: usize, streams: usize) !struct {
        page_tokens: u32,
        page_bytes: usize,
        pages_per_window: usize,
        max_pages_all: usize,
        table_bytes: u64,
    } {
        const pt_usize: usize = if (@as(usize, 256) >= c.index_ratio and @as(usize, 256) % c.index_ratio == 0) 256 else c.index_ratio;
        const pooled_per_page = pt_usize / c.index_ratio;
        const key_row_bytes = try std.math.mul(usize, try std.math.mul(usize, c.kv_heads, c.head_dim), 2);
        const index_row_bytes = try std.math.mul(usize, c.index_dim, 2);
        var cursor: usize = 0;
        for (0..c.layers) |i| {
            if (c.kinds[i] != .indexed_attention) continue;
            const k_bytes = try std.math.mul(usize, pt_usize, key_row_bytes);
            const i_bytes = try std.math.mul(usize, pt_usize, index_row_bytes);
            const p_bytes = try std.math.mul(usize, pooled_per_page, index_row_bytes);
            cursor = try std.math.add(usize, try align256(cursor), k_bytes);
            cursor = try std.math.add(usize, try align256(cursor), k_bytes);
            cursor = try std.math.add(usize, try align256(cursor), i_bytes);
            cursor = try std.math.add(usize, try align256(cursor), p_bytes);
        }
        const page_bytes = if (cursor > 0) try align256(cursor) else 0;
        const pages_per_window = if (page_bytes > 0) (capacity + pt_usize - 1) / pt_usize else 0;
        const max_pages_all = try std.math.mul(usize, streams, pages_per_window);
        const table_bytes: u64 = if (page_bytes > 0)
            try std.math.mul(u64, max_pages_all, @sizeOf(u32))
        else
            0;
        return .{
            .page_tokens = @intCast(pt_usize),
            .page_bytes = page_bytes,
            .pages_per_window = pages_per_window,
            .max_pages_all = max_pages_all,
            .table_bytes = table_bytes,
        };
    }
    fn metalScratchBytesFor(c: *const cfg.Config, g: qsa.Geometry, o: Options, rows: usize) !usize {
        // Temporary tensors are bounded for one layer; finishLayer reuses them only after its residual write.
        // Prefill computes lm_head on the final row only (1 x vocab), while decode/verify stays <= 128 rows.
        // Monotonic floor at 128 rows guarantees `rows > 128` never allocates less scratch than `rows == 128`.
        const wide_rows = @max(try std.math.mul(usize, rows, 24), @as(usize, 128) * 64);
        var scratch_elems = try std.math.mul(usize, c.wide(), wide_rows);
        const side_rows = @max(try std.math.mul(usize, rows, 4), @as(usize, 128) * 8);
        for ([_]usize{ c.intermediate, c.lowrank, c.ple_dim, c.valueWidth(), c.convWidth(), g.projectionWidth() }) |n| {
            scratch_elems = try std.math.add(usize, scratch_elems, try std.math.mul(usize, n, side_rows));
        }
        var scratch = try std.math.mul(usize, scratch_elems, 2);
        const vocab_rows: usize = @min(rows, @as(usize, 128));
        scratch = try std.math.add(usize, scratch, try std.math.mul(usize, try std.math.mul(usize, vocab_rows, c.vocab), 2));
        if (c.is_moe) {
            const moe_cols = c.topk * (c.moe_intermediate + c.hidden) + c.hidden * 4 + c.num_experts + c.topk * 8;
            scratch = try std.math.add(usize, scratch, try std.math.mul(usize, try std.math.mul(usize, rows, moe_cols), 2) + 4 * 1024 * 1024);
        }
        if (c.ple_count > 0) {
            const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
            const count = try std.math.mul(usize, try std.math.mul(usize, @min(o.streams, rows), tail), c.wide());
            scratch = try std.math.add(usize, scratch, try std.math.mul(usize, count, 2));
        }
        const qsa_rows = @min(@as(usize, 128), o.capacity);
        const call: qsa.Call = .{ .rows = qsa_rows, .start = 0, .capacity = o.capacity, .eps = c.eps };
        const z = try @import("metal_attention.zig").sizes(g, call);
        for ([_]usize{ 6, 7, 10, 13, 14, 15, 16, 17 }) |i| scratch = try std.math.add(usize, scratch, try std.math.add(usize, z.bytes[i], 15));
        return scratch;
    }
    fn gdnWyScratchBytesFor(c: *const cfg.Config, backend: Backend, o: Options, rows: usize) !usize {
        if (backend != .metal or !o.has_nax) return 0;
        const has_linear = for (c.kinds[0..c.layers]) |lk| {
            if (lk == .linear_attention) break true;
        } else false;
        if (!has_linear) return 0;
        const n_chunks = (rows + 63) / 64;
        const nv = c.value_heads;
        const blk_128 = try std.math.mul(usize, try std.math.mul(usize, nv, n_chunks), 64 * 128 * 2);
        const blk_64 = try std.math.mul(usize, try std.math.mul(usize, nv, n_chunks), 64 * 64 * 2);
        const gend_b = std.mem.alignForward(usize, try std.math.mul(usize, try std.math.mul(usize, nv, n_chunks), 4), 256);
        const yraw_b = std.mem.alignForward(usize, try std.math.mul(usize, try std.math.mul(usize, rows, nv), 128 * 2), 256);
        return try std.math.add(usize, try std.math.add(usize, try std.math.mul(usize, blk_128, 6), blk_64), try std.math.add(usize, gend_b, yraw_b));
    }
    pub fn make(c: *const cfg.Config, backend: Backend, weights: u64, o: Options, p: *cfg.Problem) !Plan {
        const g = try check(c, backend, p);
        if (o.capacity == 0 or o.capacity > c.context or o.capacity > std.math.maxInt(i32)) return p.reject("--context");
        if (o.window == 0 or o.window > 16) return p.reject("--window");
        if (o.streams == 0 or o.streams > 128) return p.reject("--parallel");
        const layout = try @import("state_layout.zig").Layout.of(c, o.capacity);
        const kv_geom = try pagedKvGeometry(c, o.capacity, o.streams);
        const use_paged_kv = kv_geom.page_bytes > 0;
        // D26: Each slot holds ONLY its O(1) recurrent/conv/PLE frames; attention KV is pooled across slots.
        const state = if (use_paged_kv)
            @max(@as(usize, 16), try std.math.mul(usize, o.window + 2, layout.state_bytes))
        else
            try layout.deviceBytes(o.window);
        const logits = try std.math.mul(usize, c.vocab, 2);
        const slots = try std.math.add(u64, try std.math.mul(u64, o.streams, try std.math.add(usize, state, logits)), kv_geom.table_bytes);
        const min_kv_pool_bytes: u64 = if (use_paged_kv)
            try std.math.mul(u64, kv_geom.pages_per_window, kv_geom.page_bytes)
        else
            0;
        const indexed = for (c.kinds[0..c.layers]) |kind| {
            if (kind == .indexed_attention) break true;
        } else false;
        const rope_aux: usize = if (indexed) try std.math.mul(usize, 3 + c.rotary / 2, 4) else 0;

        if (backend == .metal) {
            const req_rows = prefillPassRowsFor(backend, o.has_nax, o.budget);
            const raw_rows: usize = @max(min_prefill_rows, @min(req_rows, o.capacity));
            var rows: usize = @max(min_prefill_rows, (raw_rows / 64) * 64);
            var auxiliary: usize = try std.math.add(usize, rope_aux, try gdnWyScratchBytesFor(c, backend, o, rows));
            var scratch = try metalScratchBytesFor(c, g, o, rows);
            var fixed_total = try std.math.add(u64, auxiliary, try std.math.add(u64, weights, try std.math.add(u64, scratch, slots)));
            while (fixed_total +| min_kv_pool_bytes > o.budget and rows > min_prefill_rows) {
                rows = @max(min_prefill_rows, ((rows / 2) / 64) * 64);
                auxiliary = try std.math.add(usize, rope_aux, try gdnWyScratchBytesFor(c, backend, o, rows));
                scratch = try metalScratchBytesFor(c, g, o, rows);
                fixed_total = try std.math.add(u64, auxiliary, try std.math.add(u64, weights, try std.math.add(u64, scratch, slots)));
            }
            if (fixed_total > o.budget or o.budget - fixed_total < min_kv_pool_bytes) return error.Qwen4PathDoesNotFit;
            const pool_pages: usize = if (use_paged_kv)
                @min(kv_geom.max_pages_all, @as(usize, @intCast((o.budget - fixed_total) / kv_geom.page_bytes)))
            else
                0;
            const pool_bytes: u64 = @as(u64, pool_pages) * kv_geom.page_bytes;
            return .{
                .rows = rows,
                .prefill_rows = rows,
                .scratch = scratch,
                .state = state,
                .last_logits = logits,
                .auxiliary = auxiliary,
                .weights = weights,
                .device = fixed_total + pool_bytes,
                .kv_pool_pages = pool_pages,
                .kv_page_tokens = kv_geom.page_tokens,
                .kv_page_bytes = kv_geom.page_bytes,
                .kv_pool_bytes = pool_bytes,
                .kv_table_bytes = kv_geom.table_bytes,
            };
        }

        // CUDA: support large prefill passes (default 4096 via AFD_PREFILL_PASS_ROWS) with tight per-layer scratch
        // accounting (prefill uses last-row-only lm_head, <=1024-row indexedFast QSA, and MTP-1 prefill) and
        // automatic step-down on tight VRAM.
        const rows: usize = 128;
        const auxiliary: usize = rope_aux;
        var columns = try std.math.mul(usize, c.wide(), 64);
        for ([_]usize{ c.intermediate, c.lowrank, c.ple_dim, c.valueWidth(), c.convWidth(), g.projectionWidth() }) |n| columns = try std.math.add(usize, columns, try std.math.mul(usize, n, 8));
        columns = try std.math.add(usize, columns, c.vocab);
        const base_128_scratch = blk: {
            var s = try std.math.mul(usize, try std.math.mul(usize, rows, columns), 2);
            if (c.is_moe) {
                const moe_cols = c.topk * (c.moe_intermediate + c.hidden) + c.hidden * 4 + c.num_experts + c.topk * 8;
                // Account for Split-K FP8 decode partial buffer `part_up` (4 * rows * topk * 2 * I * f32).
                const needs_fp8_part = c.moe_fp8 or (@import("cuda_afd.zig").envLocalFp8WeightsDir() != null);
                const part_up_bytes: usize = if (needs_fp8_part)
                    try std.math.mul(usize, try std.math.mul(usize, rows, c.topk), try std.math.mul(usize, c.moe_intermediate, 32))
                else
                    0;
                s = try std.math.add(usize, s, try std.math.mul(usize, try std.math.mul(usize, rows, moe_cols), 2) + part_up_bytes + 2 * 1024 * 1024);
            }
            if (c.ple_count > 0) {
                const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
                const count = try std.math.mul(usize, try std.math.mul(usize, @min(o.streams, rows), tail), c.wide());
                s = try std.math.add(usize, s, try std.math.mul(usize, count, 2));
            }
            break :blk s;
        };
        const qsa_rows = @min(@as(usize, 128), o.capacity);
        const call: qsa.Call = .{ .rows = qsa_rows, .start = 0, .capacity = o.capacity, .eps = c.eps };
        const qsa_scratch: usize = blk: {
            var q: usize = 0;
            const z = try qsa.sizes(g, call);
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| q = try std.math.add(usize, q, try std.math.add(usize, z.bytes[i], 15));
            break :blk q;
        };
        var pf_cols = try std.math.mul(usize, c.wide(), 16);
        for ([_]usize{ c.intermediate, c.lowrank, c.ple_dim, c.valueWidth(), c.convWidth(), g.projectionWidth() }) |n| {
            pf_cols = try std.math.add(usize, pf_cols, try std.math.mul(usize, n, 2));
        }
        // Reserve room for chunked WY GDN prefill intermediates (Q/K/V/M/T/Kt/Vt/Kh/W/U/Y + gates)
        const gdn_wy_cols: usize = c.key_heads * 128 * 4 + c.value_heads * 128 * 10 + c.value_heads * 6;
        pf_cols = try std.math.add(usize, pf_cols, gdn_wy_cols);
        if (c.is_moe) {
            const moe_cols = c.topk * (c.moe_intermediate + c.hidden) + c.hidden * 4 + c.num_experts + c.topk * 12;
            pf_cols = try std.math.add(usize, pf_cols, moe_cols);
        }
        // Explicit scratch margin for indexedFast (up to 4096-row Q_all + BQ=4 union + 1024-row tiled scores/dot_buf)
        // and MTP-1 4096-row prefill chunk intermediates.
        const qsa_fast_tile_scratch: usize = blk: {
            if (!indexed) break :blk 0;
            const fast_rows = @min(@as(usize, 1024), o.capacity);
            const max_blocks = @max(@as(usize, 1), o.capacity / g.ratio);
            const sc_stride = @min(max_blocks, @as(usize, 36864));
            const iq_bytes = try std.math.mul(usize, fast_rows, g.index_heads * g.index_dim * 2);
            const sc_bytes = try std.math.mul(usize, fast_rows, @max(sc_stride, 1) * 4);
            const dot_bytes = try std.math.mul(usize, try std.math.mul(usize, fast_rows, g.index_heads), @min(max_blocks, @as(usize, 2048)) * 4);
            const ids_bytes = try std.math.mul(usize, fast_rows, (try g.ids()) * 4);
            break :blk try std.math.add(usize, iq_bytes + ids_bytes, try std.math.add(usize, sc_bytes, dot_bytes));
        };
        const vocab_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, c.vocab), 2);
        const ple_tail_bytes: usize = if (c.ple_count > 0) blk: {
            const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
            break :blk try std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, @min(o.streams, rows), tail), c.wide()), 2);
        } else 0;
        const base_total_scratch = try std.math.add(usize, base_128_scratch, qsa_scratch);

        const align_64 = cudaGdnChunkEnabled();
        const min_pf_rows: usize = if (align_64) cuda_gdn_chunk_rows else 128;
        var pf_rows: usize = cudaPrefillPassRows();
        while (true) {
            const gdn_pad_extra: usize = std.mem.alignForward(usize, pf_rows, cuda_gdn_chunk_rows) - pf_rows;
            const gdn_pad_bytes = try std.math.mul(usize, try std.math.mul(usize, gdn_pad_extra, gdn_wy_cols), 2);
            const pf_layer_bytes = try std.math.add(usize, try std.math.mul(usize, try std.math.mul(usize, pf_rows, pf_cols), 2), gdn_pad_bytes);
            const mtp_pf_bytes = try std.math.mul(usize, pf_rows, c.hidden * 16);
            const qsa_all_q_union: usize = if (indexed)
                try std.math.add(usize, try std.math.mul(usize, pf_rows, g.heads * 256 * 2), try std.math.mul(usize, (pf_rows + 3) / 4, (4 * g.top + 4) * 5))
            else
                0;
            const pf_qsa = @max(qsa_scratch, try std.math.add(usize, qsa_fast_tile_scratch, qsa_all_q_union));
            const pf_scratch = try std.math.add(usize, try std.math.add(usize, @max(pf_layer_bytes, mtp_pf_bytes), vocab_bytes), try std.math.add(usize, ple_tail_bytes, try std.math.add(usize, pf_qsa, 16 * 1024 * 1024)));
            const scratch = @max(base_total_scratch, pf_scratch);
            const fixed_total = try std.math.add(u64, auxiliary, try std.math.add(u64, weights, try std.math.add(u64, scratch, slots)));
            if (fixed_total <= o.budget and o.budget - fixed_total >= min_kv_pool_bytes) {
                const pool_pages: usize = if (use_paged_kv)
                    @min(kv_geom.max_pages_all, @as(usize, @intCast((o.budget - fixed_total) / kv_geom.page_bytes)))
                else
                    0;
                const pool_bytes: u64 = @as(u64, pool_pages) * kv_geom.page_bytes;
                return .{
                    .rows = rows,
                    .prefill_rows = pf_rows,
                    .scratch = scratch,
                    .state = state,
                    .last_logits = logits,
                    .auxiliary = auxiliary,
                    .weights = weights,
                    .device = fixed_total + pool_bytes,
                    .kv_pool_pages = pool_pages,
                    .kv_page_tokens = kv_geom.page_tokens,
                    .kv_page_bytes = kv_geom.page_bytes,
                    .kv_pool_bytes = pool_bytes,
                    .kv_table_bytes = kv_geom.table_bytes,
                };
            }
            if (pf_rows <= min_pf_rows) return error.Qwen4PathDoesNotFit;
            pf_rows = stepDownCudaPrefillPassRows(pf_rows, align_64);
        }
    }
};

test "Qwen4 native admission: named geometry refusals and the complete device path precede allocation" {
    const t = std.testing;
    const a = t.allocator;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    try t.expectError(error.UnsupportedQwen4, check(&c, .cuda, &p));
    try t.expectEqualStrings("hidden_size", p.name());
    c.hidden = 256;
    c.key_dim = 128;
    c.value_dim = 128;
    c.head_dim = 256;
    c.index_dim = 128;
    c.rotary = 64;
    _ = try check(&c, .cuda, &p);
    _ = try check(&c, .metal, &p);
    const options: Options = .{ .capacity = 32, .streams = 3, .budget = std.math.maxInt(u64) };
    const plan = try Plan.make(&c, .metal, 12345, options, &p);
    try t.expectEqual(@as(usize, 128), plan.rows);
    try t.expect(plan.device > plan.weights + plan.scratch + plan.state);
    var short = options;
    short.budget = plan.device - 1;
    try t.expectError(error.Qwen4PathDoesNotFit, Plan.make(&c, .metal, 12345, short, &p));
    short.budget = plan.device;
    try t.expectEqual(plan, try Plan.make(&c, .metal, 12345, short, &p));
    short.window = 17;
    try t.expectError(error.UnsupportedQwen4, Plan.make(&c, .metal, 0, short, &p));
    try t.expectEqualStrings("--window", p.name());
    // 48 GB non-NAX Mac stays <= 512 rows, and Metal rows stay multiple of 64.
    try t.expectEqual(@as(usize, 512), prefillPassRowsFor(.metal, false, @as(u64, 48) << 30));
    try t.expectEqual(@as(usize, 512), prefillPassRowsFor(.metal, true, @as(u64, 48) << 30));
    c.context = 8192;
    const p128 = try Plan.make(&c, .metal, 0, .{ .capacity = 128, .budget = std.math.maxInt(u64) }, &p);
    const p256 = try Plan.make(&c, .metal, 0, .{ .capacity = 256, .budget = std.math.maxInt(u64) }, &p);
    try t.expect(p256.scratch >= p128.scratch);
    try t.expectEqual(@as(usize, 0), p256.rows % 64);
    c.lowrank = 1 << 20;
    const large = try Plan.make(&c, .metal, 0, options, &p);
    try t.expect(large.scratch > large.rows * c.lowrank * 8);
}
