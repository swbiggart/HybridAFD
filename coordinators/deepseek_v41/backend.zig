// SPDX-License-Identifier: Apache-2.0
//! DeepSeek-V4.1 Hybrid AFD backend (serve_lanes.Model, iface.Target, iface.Pass) over libdsv41_hybrid_afd.so.
const std = @import("std");
const host = @import("dsv41");
const c = @import("c_abi.zig");
const dspark_adaptive = @import("dspark_adaptive.zig");
const stats_http = @import("stats_http.zig");

const serve_lanes = host.serve_lanes;
const iface = host.iface;
const api = host.api;
const lanes = host.lanes;
const Allocator = std.mem.Allocator;

const MAX_ROWS: usize = c.AFD_API_MAX_ROWS;
const MAX_SLOTS: usize = c.AFD_API_MAX_SLOTS;
const CAND_K: usize = c.AFD_API_DSPARK_CAND;

const SlotState = struct {
    len: u64 = 0,
    base: u64 = 0,
    resumed: u64 = 0,
    last_taps_rows: u32 = 0,
    last_from_prefill: u32 = 0,
    hist: std.ArrayList(u32) = .empty,
    first_mask: std.ArrayList(u32) = .empty,
};

pub const Options = struct {
    ckpt_dir: []const u8,
    peer_host: []const u8,
    peer_port: u16 = 29950,
    transport: u16 = 0,
    mtu: u32 = 1500,
    local_layers: u32 = 20,
    tp_size: u16 = 2,
    slots: u32 = 8,
    max_context: u32 = 131072,
    pingpong: u32 = 1,
    intra_pingpong: u32 = 1,
    drafts: bool = true,
    prefill_compress: u32 = 1,
    dspark_block: u32 = dspark_adaptive.DEFAULT_BLOCK,
    dspark_policy: dspark_adaptive.Policy = .adaptive,
    dspark_min_k: u32 = 1,
    prefix_cache_bytes: u64 = 32 * (@as(u64, 1) << 30),
    stats_port: u16 = 28131,
    stats_bind_lan: bool = false,
    link_topology: u32 = c.AFD_LINK_SINGLE_10GBE,
    peer1_host: []const u8 = "",
    peer1_port: u16 = 0,
    nic0_iface: []const u8 = "",
    nic0_src_ip: []const u8 = "",
    nic1_iface: []const u8 = "",
    nic1_src_ip: []const u8 = "",
};

pub const Backend = struct {
    gpa: Allocator,
    opt: Options,
    eng: *anyopaque,
    dims: c.AfdModelDims,
    vocab: usize,
    hidden: usize,
    slots: []SlotState,
    // Adaptive 7-position DSpark controller (owned by LaneHost thread) + lock-free /afd_stats counters
    dspark_ctrl: dspark_adaptive.Controller,
    dspark_proposals_ctr: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    dspark_sum_k_ctr: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    dspark_last_k_ctr: std.atomic.Value(u32) = std.atomic.Value(u32).init(dspark_adaptive.DEFAULT_BLOCK),
    dspark_rounds_ctr: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    dspark_sum_acc_ctr: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    // Scratch buffers (single LaneHost thread owns all Target/Pass calls)
    win_logits: []f32,
    masked_row: []f32,
    pick_vals: []f64,
    pick_ids: []u64,
    failed: bool = false,
    // Background stats HTTP server (/afd_stats, /afd_reset_stats)
    stats_stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stats_fd: std.posix.fd_t = -1,
    stats_thread: ?std.Thread = null,

    pub fn open(gpa: Allocator, opt: Options) !*Backend {
        const b = try gpa.create(Backend);
        errdefer gpa.destroy(b);

        const ckpt_z = try gpa.dupeSentinel(u8, opt.ckpt_dir, 0);
        defer gpa.free(ckpt_z);
        const peer_z = try gpa.dupeSentinel(u8, opt.peer_host, 0);
        defer gpa.free(peer_z);
        const peer1_z: ?[:0]u8 = if (opt.peer1_host.len > 0) try gpa.dupeSentinel(u8, opt.peer1_host, 0) else null;
        defer if (peer1_z) |s| gpa.free(s);
        const nic0_if_z: ?[:0]u8 = if (opt.nic0_iface.len > 0) try gpa.dupeSentinel(u8, opt.nic0_iface, 0) else null;
        defer if (nic0_if_z) |s| gpa.free(s);
        const nic0_ip_z: ?[:0]u8 = if (opt.nic0_src_ip.len > 0) try gpa.dupeSentinel(u8, opt.nic0_src_ip, 0) else null;
        defer if (nic0_ip_z) |s| gpa.free(s);
        const nic1_if_z: ?[:0]u8 = if (opt.nic1_iface.len > 0) try gpa.dupeSentinel(u8, opt.nic1_iface, 0) else null;
        defer if (nic1_if_z) |s| gpa.free(s);
        const nic1_ip_z: ?[:0]u8 = if (opt.nic1_src_ip.len > 0) try gpa.dupeSentinel(u8, opt.nic1_src_ip, 0) else null;
        defer if (nic1_ip_z) |s| gpa.free(s);

        const dspark_block = std.math.clamp(opt.dspark_block, 1, dspark_adaptive.MAX_BLOCK);
        var cfg: c.AfdConfig = .{
            .ckpt_dir = ckpt_z.ptr,
            .peer_host = peer_z.ptr,
            .peer_port = opt.peer_port,
            .transport = opt.transport,
            .mtu = opt.mtu,
            .local_layers = opt.local_layers,
            .max_slots = opt.slots,
            .max_context = opt.max_context,
            .pingpong = opt.pingpong,
            .intra_pingpong = opt.intra_pingpong,
            .use_dspark = if (opt.drafts) 1 else 0,
            .prefill_compress = opt.prefill_compress,
            .dspark_block = dspark_block,
            .prefix_cache_bytes = opt.prefix_cache_bytes,
            .link_topology = opt.link_topology,
            .peer1_port = opt.peer1_port,
            .tp_size = opt.tp_size,
            .peer1_host = if (peer1_z) |s| s.ptr else null,
            .nic0_iface = if (nic0_if_z) |s| s.ptr else null,
            .nic0_src_ip = if (nic0_ip_z) |s| s.ptr else null,
            .nic1_iface = if (nic1_if_z) |s| s.ptr else null,
            .nic1_src_ip = if (nic1_ip_z) |s| s.ptr else null,
        };

        const eng = c.afd_init(&cfg) orelse return error.AfdInitFailed;
        errdefer c.afd_shutdown(eng);

        var dims: c.AfdModelDims = std.mem.zeroes(c.AfdModelDims);
        if (c.afd_get_model_dims(eng, &dims) != 0 or dims.vocab == 0 or dims.hidden == 0) {
            return error.AfdModelDimsFailed;
        }
        const vocab: usize = dims.vocab;
        const hidden: usize = dims.hidden;

        const slots = try gpa.alloc(SlotState, opt.slots);
        errdefer gpa.free(slots);
        for (slots) |*s| s.* = .{};

        const win_logits = try gpa.alloc(f32, MAX_ROWS * vocab);
        errdefer gpa.free(win_logits);
        const masked_row = try gpa.alloc(f32, vocab);
        errdefer gpa.free(masked_row);
        const pick_vals = try gpa.alloc(f64, vocab);
        errdefer gpa.free(pick_vals);
        const pick_ids = try gpa.alloc(u64, vocab);
        errdefer gpa.free(pick_ids);
        for (pick_ids, 0..) |*id, i| id.* = i;

        var opt_clean = opt;
        opt_clean.dspark_block = dspark_block;
        const ctrl = dspark_adaptive.Controller.init(.{
            .policy = opt.dspark_policy,
            .max_k = dspark_block,
            .min_k = opt.dspark_min_k,
        });

        b.* = .{
            .gpa = gpa,
            .opt = opt_clean,
            .eng = eng,
            .dims = dims,
            .vocab = vocab,
            .hidden = hidden,
            .slots = slots,
            .dspark_ctrl = ctrl,
            .dspark_last_k_ctr = std.atomic.Value(u32).init(ctrl.last_target_k),
            .win_logits = win_logits,
            .masked_row = masked_row,
            .pick_vals = pick_vals,
            .pick_ids = pick_ids,
        };

        if (opt.stats_port > 0) {
            b.startStatsServer();
        }
        return b;
    }

    pub fn model(b: *Backend) serve_lanes.Model {
        const shape: host.dspark.Shape = .{
            .block = b.opt.dspark_block,
            .noise = 128799,
            .window = 128,
            .rank = 256,
            .hidden = 5120,
            .candidates = CAND_K,
        };
        return .{
            .ptr = b,
            .name = "dsv41-hybrid-afd",
            .slots = b.opt.slots,
            .limit = b.opt.max_context,
            .world = if (b.opt.tp_size == 1) 1 else 2,
            .prefill_step = 4096,
            .forward_rows = MAX_ROWS,
            .shape = shape,
            .target = targetFn,
            .pass = passFn,
            .calibrate = calibrate,
            .memory = .{ .ctx = b, .read = memoryFn },
            .health = .{ .ctx = b, .read = healthyFn },
            .close = closeFn,
            .calib = if (host.calib_env.Knobs.fromEnv().file) |f| .{ .file = f } else .{ .mode = "measure" },
        };
    }

    fn self(ptr: *anyopaque) *Backend {
        return @ptrCast(@alignCast(ptr));
    }

    fn targetFn(ptr: *anyopaque) iface.Target {
        return .{
            .ptr = ptr,
            .vtable = &.{
                .prefill = prefill,
                .window = window,
                .keep = keep,
                .taps = taps,
                .release = release,
                .resumed = resumedFn,
                .first_mask = firstMaskFn,
            },
        };
    }

    fn passFn(ptr: *anyopaque) ?iface.Pass {
        const b = self(ptr);
        if (!b.opt.drafts) return null;
        return .{
            .ptr = ptr,
            .vtable = &.{
                .ingest = dsparkIngest,
                .propose = dsparkPropose,
                .reset = dsparkReset,
                .markov = dsparkMarkov,
            },
        };
    }

    fn calibrate(ptr: *anyopaque, gpa: Allocator, _: std.Io, _: []const u8, _: host.calib_env.Knobs, _: host.calib_env.Shape) anyerror!host.calib_lanes.Boot {
        const b = self(ptr);
        const n_rows: usize = 64;
        const verify = try gpa.alloc(f64, n_rows);
        errdefer gpa.free(verify);
        // HybridAFD Blackwell + M5 Ultra verify latency model (replaces Mac-only 42/117 ms default
        // so TensorFold's cost-depth planner prices drafts accurately across C=1..16).
        const base_ms: f64 = if (b.opt.tp_size == 1) 24.0 else 17.5;
        const slope_ms: f64 = if (b.opt.tp_size == 1) 0.70 else 0.55;
        for (verify, 0..) |*v, idx| {
            v.* = base_ms + slope_ms * @as(f64, @floatFromInt(idx));
        }
        return .{
            .costs = .{
                .verify = verify,
                .draft = if (b.opt.tp_size == 1) 2.40 else 1.75,
                .slot = 0.10,
            },
            .path = null,
        };
    }

    fn memoryFn(ctx: ?*anyopaque, _: bool) ?api.Memory {
        const b = self(ctx.?);
        var hi: c.AfdHealthInfo = std.mem.zeroes(c.AfdHealthInfo);
        if (c.afd_health(b.eng, &hi) != 0) return null;
        return .{
            .active = hi.gpu_vram_used_bytes[0] + hi.gpu_vram_used_bytes[1],
            .cache = hi.snapshot_bytes,
            .peak = hi.gpu_vram_peak_bytes[0] + hi.gpu_vram_peak_bytes[1],
            .limit = hi.gpu_vram_total_bytes[0] + hi.gpu_vram_total_bytes[1],
        };
    }

    fn healthyFn(ctx: *anyopaque) bool {
        const b = self(ctx);
        if (b.failed) return false;
        var hi: c.AfdHealthInfo = std.mem.zeroes(c.AfdHealthInfo);
        if (c.afd_health(b.eng, &hi) != 0) return false;
        return hi.ok != 0;
    }

    fn closeFn(ptr: *anyopaque) void {
        const b = self(ptr);
        b.stopStatsServer();
        c.afd_shutdown(b.eng);
        for (b.slots) |*s| {
            s.hist.deinit(b.gpa);
            s.first_mask.deinit(b.gpa);
        }
        b.gpa.free(b.slots);
        b.gpa.free(b.win_logits);
        b.gpa.free(b.masked_row);
        b.gpa.free(b.pick_vals);
        b.gpa.free(b.pick_ids);
        b.gpa.destroy(b);
    }

    // ---- Target VTable ----

    fn firstMaskFn(ptr: *anyopaque, slot: u32, bits: []const u32) void {
        const b = self(ptr);
        if (slot >= b.slots.len) return;
        const s = &b.slots[slot];
        s.first_mask.clearRetainingCapacity();
        if (bits.len > 0) {
            s.first_mask.appendSlice(b.gpa, bits) catch {};
        }
    }

    fn resumedFn(ptr: *anyopaque, slot: u32) u64 {
        const b = self(ptr);
        if (slot >= b.slots.len) return 0;
        return b.slots[slot].resumed;
    }

    fn prefill(ptr: *anyopaque, slot: u32, ids: []const u32, sampling: ?lanes.Sampling, draw: u64) anyerror!u32 {
        const b = self(ptr);
        if (slot >= b.slots.len or ids.len == 0) return error.BadOptions;
        var resumed_len: u32 = 0;
        var taps_rows: u32 = 0;
        const rc = c.afd_prefill(
            b.eng,
            slot,
            ids.ptr,
            @intCast(ids.len),
            &resumed_len,
            &taps_rows,
            b.win_logits.ptr,
        );
        if (rc != 0) {
            b.failed = true;
            return error.AfdPrefillFailed;
        }
        const s = &b.slots[slot];
        s.resumed = resumed_len;
        s.last_taps_rows = taps_rows;
        s.last_from_prefill = 1;
        s.len = ids.len;
        s.base = ids.len;
        s.hist.clearRetainingCapacity();
        try s.hist.appendSlice(b.gpa, ids);

        const row = b.applyMaskIfNeeded(b.win_logits[0..b.vocab], s.first_mask.items);
        s.first_mask.clearRetainingCapacity();
        return b.choose(row, draw, sampling);
    }

    fn prefillMany(ptr: *anyopaque, asks: []const iface.PromptAsk, firsts: []u32) anyerror!bool {
        const b = self(ptr);
        if (asks.len == 0 or asks.len > MAX_SLOTS or firsts.len < asks.len) return false;
        for (asks) |a| {
            if (a.slot >= b.slots.len or a.ids.len == 0 or a.ids.len > MAX_ROWS) return false;
        }
        var idx: usize = 0;
        while (idx < asks.len) {
            var batch_rows: usize = 0;
            var end: usize = idx;
            while (end < asks.len and batch_rows + asks[end].ids.len <= MAX_ROWS) {
                batch_rows += asks[end].ids.len;
                end += 1;
            }
            const count = end - idx;
            if (count == 1) {
                const a = asks[idx];
                firsts[idx] = try prefill(ptr, a.slot, a.ids, a.sampling, a.draw);
                idx = end;
                continue;
            }
            var slot_ids: [MAX_SLOTS]u32 = undefined;
            var ids_ptrs: [MAX_SLOTS][*]const u32 = undefined;
            var lens: [MAX_SLOTS]u32 = undefined;
            for (asks[idx..end], 0..) |a, j| {
                slot_ids[j] = a.slot;
                ids_ptrs[j] = a.ids.ptr;
                lens[j] = @intCast(a.ids.len);
            }
            const rc = c.afd_prefill_many(b.eng, &slot_ids, &ids_ptrs, &lens, @intCast(count), b.win_logits.ptr);
            if (rc == 1) {
                for (asks[idx..end], idx..) |a, gi| {
                    firsts[gi] = try prefill(ptr, a.slot, a.ids, a.sampling, a.draw);
                }
                idx = end;
                continue;
            }
            if (rc != 0) {
                b.failed = true;
                return error.AfdPrefillFailed;
            }
            for (asks[idx..end], 0..) |a, j| {
                const s = &b.slots[a.slot];
                s.resumed = 0;
                s.last_taps_rows = @intCast(a.ids.len);
                s.last_from_prefill = 1;
                s.len = a.ids.len;
                s.base = a.ids.len;
                s.hist.clearRetainingCapacity();
                try s.hist.appendSlice(b.gpa, a.ids);
                const raw = b.win_logits[j * b.vocab ..][0..b.vocab];
                const row = b.applyMaskIfNeeded(raw, s.first_mask.items);
                s.first_mask.clearRetainingCapacity();
                firsts[idx + j] = try b.choose(row, a.draw, a.sampling);
            }
            idx = end;
        }
        return true;
    }

    fn window(ptr: *anyopaque, segments: []const iface.Segment, choices: [][]u32) anyerror!void {
        const b = self(ptr);
        if (segments.len == 0 or segments.len > MAX_SLOTS or choices.len != segments.len) return error.BadOptions;

        var afd_segs: [MAX_SLOTS]c.AfdSegIn = undefined;
        var total_rows: usize = 0;
        for (segments, 0..) |g, i| {
            if (g.slot >= b.slots.len or g.tokens.len == 0) return error.BadOptions;
            total_rows += g.tokens.len;
            if (total_rows > MAX_ROWS) return error.TooManyRows;
            const s = &b.slots[g.slot];
            var lb: [3]u32 = .{ 0, 0, 0 };
            const avail: usize = @min(@as(usize, @intCast(g.start)), s.hist.items.len);
            const lb_len: usize = @min(avail, 3);
            for (0..lb_len) |k| {
                lb[k] = s.hist.items[avail - lb_len + k];
            }
            afd_segs[i] = .{
                .slot_id = g.slot,
                .pos_start = @intCast(g.start),
                .n_tokens = @intCast(g.tokens.len),
                .rewind_base = 0,
                .rewind_kept = 0xFFFFFFFF,
                .lookback_len = @intCast(lb_len),
                .lookback = lb,
                .tokens = g.tokens.ptr,
            };
        }

        const rc = c.afd_window(b.eng, &afd_segs, @intCast(segments.len), b.win_logits.ptr);
        if (rc != 0) {
            b.failed = true;
            return error.AfdWindowFailed;
        }

        const mask_words = (b.vocab + 31) / 32;
        var row_off: usize = 0;
        for (segments, choices) |g, ch| {
            const s = &b.slots[g.slot];
            for (0..g.tokens.len) |r| {
                const raw = b.win_logits[(row_off + r) * b.vocab ..][0..b.vocab];
                const mask_slice: []const u32 = if (g.masks.len >= (r + 1) * mask_words)
                    g.masks[r * mask_words ..][0..mask_words]
                else
                    &.{};
                const row = b.applyMaskIfNeeded(raw, mask_slice);
                ch[r] = try b.choose(row, g.draws[r], g.sampling);
            }
            row_off += g.tokens.len;
            s.base = g.start;
            s.len = g.start + g.tokens.len;
            s.last_taps_rows = @intCast(g.tokens.len);
            s.last_from_prefill = 0;
            const start_u: usize = @intCast(g.start);
            if (s.hist.items.len > start_u) s.hist.items.len = start_u;
            try s.hist.appendSlice(b.gpa, g.tokens);
            if (g.tokens.len > 1) {
                const verified_k: u32 = @intCast(g.tokens.len - 1);
                var acc: u32 = 0;
                while (acc < verified_k and g.tokens[acc + 1] == ch[acc]) : (acc += 1) {}
                b.dspark_ctrl.recordWindow(g.slot, verified_k);
                const prev_rounds = b.dspark_ctrl.total_rounds;
                const prev_acc = b.dspark_ctrl.sum_accepted;
                b.dspark_ctrl.observeKeep(g.slot, acc + 1);
                if (b.dspark_ctrl.total_rounds > prev_rounds) {
                    _ = b.dspark_rounds_ctr.fetchAdd(1, .monotonic);
                    _ = b.dspark_sum_acc_ctr.fetchAdd(b.dspark_ctrl.sum_accepted - prev_acc, .monotonic);
                }
            }
        }
    }

    fn keep(ptr: *anyopaque, slot: u32, path: []const u32) anyerror!void {
        const b = self(ptr);
        if (slot >= b.slots.len) return error.BadOptions;
        const s = &b.slots[slot];
        const rc = c.afd_slot_keep(b.eng, slot, @intCast(s.base), @intCast(path.len));
        if (rc != 0) {
            b.failed = true;
            return error.AfdKeepFailed;
        }
        const base_u: usize = @intCast(s.base);
        if (base_u + path.len <= s.hist.items.len) {
            // Reorder if non-prefix path (trees), else just truncate
            var is_prefix = true;
            for (path, 0..) |p, idx| {
                if (p != idx) {
                    is_prefix = false;
                    break;
                }
            }
            if (!is_prefix) {
                var tmp: [MAX_ROWS]u32 = undefined;
                for (path, 0..) |p, idx| tmp[idx] = s.hist.items[base_u + p];
                @memcpy(s.hist.items[base_u .. base_u + path.len], tmp[0..path.len]);
            }
            s.hist.items.len = base_u + path.len;
        }
        s.len = s.base + path.len;
        const prev_rounds = b.dspark_ctrl.total_rounds;
        const prev_acc = b.dspark_ctrl.sum_accepted;
        b.dspark_ctrl.observeKeep(slot, @intCast(path.len));
        if (b.dspark_ctrl.total_rounds > prev_rounds) {
            _ = b.dspark_rounds_ctr.fetchAdd(1, .monotonic);
            _ = b.dspark_sum_acc_ctr.fetchAdd(b.dspark_ctrl.sum_accepted - prev_acc, .monotonic);
        }
    }

    fn taps(ptr: *anyopaque, slot: u32) iface.Taps {
        const b = self(ptr);
        if (slot >= b.slots.len) return .{ .address = 0, .rows = 0, .stride = 3 * 5120 };
        const s = &b.slots[slot];
        const addr: u64 = (@as(u64, s.last_from_prefill) << 32) | @as(u64, slot);
        return .{ .address = addr, .rows = s.last_taps_rows, .stride = 3 * 5120 };
    }

    fn release(ptr: *anyopaque, slot: u32) void {
        const b = self(ptr);
        if (slot >= b.slots.len) return;
        _ = c.afd_slot_release(b.eng, slot);
        const s = &b.slots[slot];
        s.hist.clearRetainingCapacity();
        s.first_mask.clearRetainingCapacity();
        s.len = 0;
        s.base = 0;
        s.resumed = 0;
        s.last_taps_rows = 0;
        b.dspark_ctrl.resetSlot(slot);
    }

    // ---- Pass VTable (DSpark on 2x RTX PRO 6000 GDDR7) ----

    fn dsparkIngest(ptr: *anyopaque, slot: u32, start: u64, t: iface.Taps, rows: []const u32) anyerror!void {
        const b = self(ptr);
        if (rows.len == 0) return;
        const from_pf: c_int = @intCast((t.address >> 32) & 1);
        // Group contiguous runs (typically 1 single run!)
        var i: usize = 0;
        while (i < rows.len) {
            var j = i + 1;
            while (j < rows.len and rows[j] == rows[j - 1] + 1) : (j += 1) {}
            const run_len: u32 = @intCast(j - i);
            const rc = c.afd_dspark_ingest(b.eng, slot, start + i, rows[i], run_len, from_pf);
            if (rc != 0) return error.AfdDsparkIngestFailed;
            i = j;
        }
    }

    fn dsparkPropose(ptr: *anyopaque, asks: []const iface.Ask, out: []iface.Proposal) anyerror!void {
        const b = self(ptr);
        if (asks.len == 0 or asks.len > MAX_SLOTS or out.len != asks.len) return error.BadOptions;
        const block_n: u32 = @intCast(out[0].drafts.len);
        if (block_n == 0 or block_n > 16) return error.BadOptions;

        var afd_asks: [MAX_SLOTS]c.AfdDsparkAsk = undefined;
        var need_cands = false;
        for (asks, out, 0..) |a, o, j| {
            const is_filtered = a.params.sampled and (a.params.top_k > 0 or a.params.top_p < 1.0 or a.params.min_p > 0.0);
            const want_c = is_filtered or (o.cand != null and o.base != null);
            if (want_c) need_cands = true;
            afd_asks[j] = .{
                .slot_id = a.slot,
                .anchor = a.anchor,
                .start_pos = a.start,
                .seed = a.params.seed,
                .pos0 = a.params.pos0,
                .temperature = @floatCast(a.params.temperature),
                .top_p = @floatCast(a.params.top_p),
                .min_p = @floatCast(a.params.min_p),
                .top_k = a.params.top_k,
                .sampled = if (a.params.sampled) 1 else 0,
                .need_cands = if (is_filtered) 2 else if (want_c) 1 else 0,
            };
        }

        var eff_block: u32 = block_n;
        if (b.dspark_ctrl.cfg.policy == .adaptive) {
            var max_k: u32 = 1;
            for (asks) |a| {
                const k = b.dspark_ctrl.chooseTargetK(a.slot, block_n);
                if (k > max_k) max_k = k;
            }
            const batch_cap: u32 = if (asks.len >= 12) 4 else if (asks.len >= 6) 5 else block_n;
            eff_block = @min(block_n, @min(max_k, batch_cap));
        }

        var drafts_buf: [MAX_SLOTS * 16]u32 = undefined;
        var conf_buf: [MAX_SLOTS * 16]f32 = undefined;
        var cand_buf: ?[]i32 = null;
        var base_buf: ?[]f32 = null;
        defer if (cand_buf) |buf| b.gpa.free(buf);
        defer if (base_buf) |buf| b.gpa.free(buf);
        if (need_cands) {
            cand_buf = try b.gpa.alloc(i32, asks.len * eff_block * CAND_K);
            base_buf = try b.gpa.alloc(f32, asks.len * eff_block * CAND_K);
        }

        const rc = c.afd_dspark_propose(
            b.eng,
            &afd_asks,
            @intCast(asks.len),
            eff_block,
            &drafts_buf,
            &conf_buf,
            if (cand_buf) |buf| buf.ptr else null,
            if (base_buf) |buf| buf.ptr else null,
        );
        if (rc != 0) return error.AfdDsparkProposeFailed;

        const mk_opt = dsparkMarkov(ptr);
        for (asks, out, 0..) |a, *o, j| {
            const is_filtered = a.params.sampled and (a.params.top_k > 0 or a.params.top_p < 1.0 or a.params.min_p > 0.0);
            if (is_filtered and mk_opt != null and cand_buf != null and base_buf != null) {
                const off = j * eff_block * CAND_K;
                const cd = cand_buf.?[off .. off + eff_block * CAND_K];
                const cv = base_buf.?[off .. off + eff_block * CAND_K];
                var arena = std.heap.ArenaAllocator.init(b.gpa);
                defer arena.deinit();
                try host.dspark.chain(arena.allocator(), mk_opt.?, cd, cv, CAND_K, a.anchor, a.params, null, o.drafts[0..eff_block], o.conf[0..eff_block]);
                // Exact confidence from GPU markov_hid_kernel (passed back in conf_buf when need_cands == 2)
                var prev = a.anchor;
                for (0..eff_block) |i| {
                    o.conf[i] = mk_opt.?.confidenceAfter(conf_buf[j * eff_block + i], 5120, prev);
                    prev = o.drafts[i];
                }
            } else {
                @memcpy(o.drafts[0..eff_block], drafts_buf[j * eff_block ..][0..eff_block]);
                @memcpy(o.conf[0..eff_block], conf_buf[j * eff_block ..][0..eff_block]);
            }
            if (eff_block < block_n) {
                @memset(o.drafts[eff_block..block_n], 0);
                @memset(o.conf[eff_block..block_n], 0.0);
            }
            const target_k = b.dspark_ctrl.applyToProposal(a.slot, o.conf[0..eff_block]);
            _ = b.dspark_proposals_ctr.fetchAdd(1, .monotonic);
            _ = b.dspark_sum_k_ctr.fetchAdd(target_k, .monotonic);
            b.dspark_last_k_ctr.store(target_k, .monotonic);
            if (o.cand) |oc| if (cand_buf) |cb| {
                const n = @min(oc.len, eff_block * CAND_K);
                @memcpy(oc[0..n], cb[j * eff_block * CAND_K ..][0..n]);
                if (n < oc.len) @memset(oc[n..], 0);
            };
            if (o.base) |ob| if (base_buf) |bb| {
                const n = @min(ob.len, eff_block * CAND_K);
                @memcpy(ob[0..n], bb[j * eff_block * CAND_K ..][0..n]);
                if (n < ob.len) @memset(ob[n..], 0.0);
            };
        }
    }

    fn dsparkReset(ptr: *anyopaque, slot: u32) void {
        const b = self(ptr);
        c.afd_dspark_reset(b.eng, slot);
        b.dspark_ctrl.resetSlot(slot);
    }

    fn dsparkMarkov(ptr: *anyopaque) ?host.dspark.Markov {
        const b = self(ptr);
        const w1 = c.afd_dspark_markov_w1(b.eng) orelse return null;
        const w2 = c.afd_dspark_markov_w2(b.eng) orelse return null;
        const cw = c.afd_dspark_conf_w(b.eng);
        return .{
            .w1 = w1[0 .. b.vocab * 256],
            .w2 = w2[0 .. b.vocab * 256],
            .rank = 256,
            .conf = if (cw) |p| p[0 .. b.hidden + 256] else null,
        };
    }

    // ---- Exact Sampling & Optional Oracle Logits Dump (1:1 with metal/pick.zig) ----

    fn applyMaskIfNeeded(b: *Backend, raw: []const f32, mask: []const u32) []const f32 {
        if (mask.len == 0) return raw;
        const dst = b.masked_row[0..raw.len];
        for (raw, 0..) |v, idx| {
            const word = idx >> 5;
            const bit: u5 = @intCast(idx & 31);
            const ok = word < mask.len and ((mask[word] >> bit) & 1) != 0;
            dst[idx] = if (ok) v else -std.math.inf(f32);
        }
        return dst;
    }

    fn choose(b: *Backend, row: []const f32, draw: u64, smp: ?lanes.Sampling) !u32 {
        const out: u32 = blk: {
            const s = smp orelse break :blk argmax(row);
            if (s.temperature <= 0) break :blk argmax(row);
            const vals = b.pick_vals[0..row.len];
            for (vals, row) |*v, x| v.* = x;
            break :blk @intCast(try lanes.sampling.choose(b.gpa, vals, b.pick_ids[0..row.len], draw, s));
        };
        if (std.c.getenv("TF_DSV41_DUMP_LOGITS")) |path_z| dumpTopLogprobs(path_z, row, out);
        return out;
    }

    fn argmax(row: []const f32) u32 {
        const L = 16;
        const V = @Vector(L, f32);
        var top: V = @splat(-std.math.inf(f32));
        var nan = false;
        var i: usize = 0;
        while (i + L <= row.len) : (i += L) {
            const v: V = row[i..][0..L].*;
            nan = nan or @reduce(.Or, v != v);
            top = @max(top, v);
        }
        var m = @reduce(.Max, top);
        for (row[i..]) |x| {
            nan = nan or x != x;
            m = @max(m, x);
        }
        if (nan) return scan(row);
        var j: usize = 0;
        while (j + L <= row.len) : (j += L) {
            const v: V = row[j..][0..L].*;
            if (@reduce(.Or, v == @as(V, @splat(m)))) break;
        }
        while (j < row.len) : (j += 1) if (row[j] == m) return @intCast(j);
        return 0;
    }

    fn scan(row: []const f32) u32 {
        var best: usize = 0;
        for (row, 0..) |x, i| if (x > row[best]) {
            best = i;
        };
        return @intCast(best);
    }

    fn dumpTopLogprobs(path_z: [*:0]const u8, row: []const f32, chosen: u32) void {
        const K = 20;
        var max_v: f64 = -std.math.inf(f64);
        var top_val: [K]f32 = @splat(-std.math.inf(f32));
        var top_idx: [K]u32 = @splat(0);
        for (row, 0..) |x, i| {
            const xf: f64 = @floatCast(x);
            if (xf > max_v) max_v = xf;
            if (x > top_val[K - 1]) {
                var p: usize = K - 1;
                while (p > 0 and x > top_val[p - 1]) : (p -= 1) {
                    top_val[p] = top_val[p - 1];
                    top_idx[p] = top_idx[p - 1];
                }
                top_val[p] = x;
                top_idx[p] = @intCast(i);
            }
        }
        var sum_exp: f64 = 0.0;
        for (row) |x| {
            const d: f64 = @as(f64, @floatCast(x)) - max_v;
            if (d > -80.0) sum_exp += @exp(d);
        }
        const lse = max_v + @log(sum_exp);
        const fd = std.c.open(path_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return;
        defer _ = std.c.close(fd);
        var buf: [2048]u8 = undefined;
        var pos: usize = 0;
        const hdr = std.fmt.bufPrint(buf[pos..], "{{\"chosen\":{d},\"top\":[", .{chosen}) catch return;
        pos += hdr.len;
        for (0..K) |k| {
            const lp: f64 = @as(f64, @floatCast(top_val[k])) - lse;
            const item = std.fmt.bufPrint(buf[pos..], "{s}[{d},{d:.7}]", .{ if (k > 0) "," else "", top_idx[k], lp }) catch return;
            pos += item.len;
        }
        const tail = std.fmt.bufPrint(buf[pos..], "]}}\n", .{}) catch return;
        pos += tail.len;
        var off: usize = 0;
        while (off < pos) {
            const n = std.c.write(fd, buf[off..pos].ptr, pos - off);
            if (n <= 0) break;
            off += @intCast(n);
        }
    }

    // ---- Lightweight Telemetry HTTP Sidecar (127.0.0.1:28131 by default; 0.0.0.0 only with HYBRIDAFD_API_KEY + AFD_STATS_BIND_LAN=1) ----

    fn hasValidApiKey(header_block: []const u8) bool {
        const raw = std.c.getenv("HYBRIDAFD_API_KEY") orelse return false;
        return stats_http.hasValidApiKey(header_block, std.mem.span(raw));
    }

    fn startStatsServer(b: *Backend) void {
        const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (fd < 0) return;
        var one: c_int = 1;
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, &one, @sizeOf(c_int));
        var tv: std.c.timeval = .{ .sec = 0, .usec = 200_000 };
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
        var sa: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
        sa.family = std.c.AF.INET;
        sa.port = std.mem.nativeToBig(u16, b.opt.stats_port);
        const api_key: ?[]const u8 = if (std.c.getenv("HYBRIDAFD_API_KEY")) |p| std.mem.span(p) else null;
        const require_key = if (api_key) |k| k.len > 0 else false;
        // Bind to 0.0.0.0 ONLY when BOTH a non-empty HYBRIDAFD_API_KEY and explicit LAN opt-in
        // (AFD_STATS_BIND_LAN=1, set by serve/docker only when the API host is non-loopback) are present.
        // Otherwise bind strictly to loopback (127.0.0.1).
        const bind_lan = stats_http.shouldBindLan(api_key, if (b.opt.stats_bind_lan) "1" else "0");
        sa.addr = if (bind_lan) 0 else std.mem.nativeToBig(u32, 0x7f000001);
        if (std.c.bind(fd, @ptrCast(&sa), @sizeOf(std.c.sockaddr.in)) != 0 or std.c.listen(fd, 8) != 0) {
            _ = std.c.close(fd);
            return;
        }
        b.stats_fd = fd;
        b.stats_thread = std.Thread.spawn(.{}, statsLoop, .{b}) catch {
            _ = std.c.close(fd);
            b.stats_fd = -1;
            return;
        };
        const bind_str: []const u8 = if (bind_lan) "0.0.0.0" else "127.0.0.1";
        std.log.info("dsv41 hybrid-afd stats sidecar listening on {s}:{d} (/afd_stats, auth={s})", .{
            bind_str,
            b.opt.stats_port,
            if (require_key) "bearer" else "loopback-only",
        });
    }

    fn stopStatsServer(b: *Backend) void {
        b.stats_stop.store(true, .release);
        if (b.stats_fd >= 0) {
            _ = std.c.shutdown(b.stats_fd, std.c.SHUT.RDWR);
        }
        if (b.stats_thread) |th| {
            th.join();
            b.stats_thread = null;
        }
        if (b.stats_fd >= 0) {
            _ = std.c.close(b.stats_fd);
            b.stats_fd = -1;
        }
    }

    fn statsLoop(b: *Backend) void {
        var req_buf: [4096]u8 = undefined;
        var body_buf: [4096]u8 = undefined;
        var resp_buf: [4608]u8 = undefined;
        const require_key = if (std.c.getenv("HYBRIDAFD_API_KEY")) |p| std.mem.span(p).len > 0 else false;
        const fp8_env_on = blk: {
            if (std.c.getenv("AFD_FP8_WIRE")) |p| {
                const s = std.mem.span(p);
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
            }
            if (std.c.getenv("HYBRIDAFD_WIRE_FP8")) |p| {
                const s = std.mem.span(p);
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) break :blk true;
            }
            break :blk false;
        };
        while (!b.stats_stop.load(.acquire)) {
            var peer: std.c.sockaddr.in = undefined;
            var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
            const cfd = std.c.accept(b.stats_fd, @ptrCast(&peer), &peer_len);
            if (cfd < 0) continue;
            defer _ = std.c.close(cfd);
            const peer_is_loopback = (std.mem.bigToNative(u32, peer.addr) >> 24) == 127;
            // Tight per-read timeout + bounded read count prevents an idle peer from stalling telemetry.
            var tv: std.c.timeval = .{ .sec = 0, .usec = 150_000 };
            _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
            var used: usize = 0;
            var reads: usize = 0;
            while (used < req_buf.len and reads < 4) : (reads += 1) {
                const n = std.c.read(cfd, req_buf[used..].ptr, req_buf.len - used);
                if (n <= 0) break;
                used += @intCast(n);
                if (std.mem.indexOf(u8, req_buf[0..used], "\r\n\r\n") != null) break;
            }
            if (used == 0) continue;
            const req = req_buf[0..used];
            const hdr_block = stats_http.extractHeaderBlock(req, req_buf.len) catch |err| {
                switch (err) {
                    error.HeadersTooLarge => {
                        const body_431 = "{\"error\":\"headers_too_large\"}\n";
                        const r431 = std.fmt.bufPrint(
                            &resp_buf,
                            "HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                            .{ body_431.len, body_431 },
                        ) catch continue;
                        _ = std.c.write(cfd, r431.ptr, r431.len);
                    },
                    error.BadRequest => {
                        const body_400 = "{\"error\":\"bad_request\"}\n";
                        const r400 = std.fmt.bufPrint(
                            &resp_buf,
                            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                            .{ body_400.len, body_400 },
                        ) catch continue;
                        _ = std.c.write(cfd, r400.ptr, r400.len);
                    },
                }
                continue;
            };
            const parsed = stats_http.parseRequestLine(hdr_block);
            const path = parsed.path;
            const unauth_body = "{\"error\":\"unauthorized\"}\n";
            if ((!peer_is_loopback or require_key) and !hasValidApiKey(hdr_block)) {
                const unauth = std.fmt.bufPrint(
                    &resp_buf,
                    "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ unauth_body.len, unauth_body },
                ) catch continue;
                _ = std.c.write(cfd, unauth.ptr, unauth.len);
                continue;
            }
            if (!require_key and stats_http.hasNonLoopbackHostHeader(hdr_block)) {
                const forb_host = "{\"error\":\"forbidden_host\"}\n";
                const forb_h = std.fmt.bufPrint(
                    &resp_buf,
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ forb_host.len, forb_host },
                ) catch continue;
                _ = std.c.write(cfd, forb_h.ptr, forb_h.len);
                continue;
            }
            const is_post = std.mem.eql(u8, parsed.method, "POST");
            if (is_post and stats_http.hasOriginHeader(hdr_block)) {
                const forb_body = "{\"error\":\"forbidden_origin\"}\n";
                const forb = std.fmt.bufPrint(
                    &resp_buf,
                    "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ forb_body.len, forb_body },
                ) catch continue;
                _ = std.c.write(cfd, forb.ptr, forb.len);
                continue;
            }
            const body: []const u8 = if (std.mem.eql(u8, path, "/afd_reset_stats")) blk: {
                if (!std.mem.eql(u8, parsed.method, "POST")) {
                    const mna_body = "{\"error\":\"method_not_allowed\"}\n";
                    const mna = std.fmt.bufPrint(
                        &resp_buf,
                        "HTTP/1.1 405 Method Not Allowed\r\nAllow: POST\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                        .{ mna_body.len, mna_body },
                    ) catch continue;
                    _ = std.c.write(cfd, mna.ptr, mna.len);
                    continue;
                }
                c.afd_reset_stats(b.eng);
                b.dspark_proposals_ctr.store(0, .monotonic);
                b.dspark_sum_k_ctr.store(0, .monotonic);
                b.dspark_rounds_ctr.store(0, .monotonic);
                b.dspark_sum_acc_ctr.store(0, .monotonic);
                break :blk "{\"ok\":true}\n";
            } else if (std.mem.eql(u8, path, "/afd_config")) blk: {
                if (!std.mem.eql(u8, parsed.method, "POST")) {
                    const mna_body = "{\"error\":\"method_not_allowed\"}\n";
                    const mna = std.fmt.bufPrint(
                        &resp_buf,
                        "HTTP/1.1 405 Method Not Allowed\r\nAllow: POST\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                        .{ mna_body.len, mna_body },
                    ) catch continue;
                    _ = std.c.write(cfd, mna.ptr, mna.len);
                    continue;
                }
                const pp = stats_http.parseQueryInt(parsed.query, "pingpong=");
                const ipp = stats_http.parseQueryInt(parsed.query, "intra_pingpong=");
                _ = c.afd_set_runtime_opts(b.eng, 0, pp, ipp);
                break :blk "{\"ok\":true}\n";
            } else if (std.mem.eql(u8, path, "/afd_stats") or std.mem.eql(u8, path, "/health")) blk: {
                var hi: c.AfdHealthInfo = std.mem.zeroes(c.AfdHealthInfo);
                _ = c.afd_health(b.eng, &hi);
                const wdiv: f64 = if (hi.window_calls > 0) @floatFromInt(hi.window_calls) else 1.0;
                const avg_rtt: f64 = @as(f64, @floatFromInt(hi.us_wire_rtt)) / wdiv;
                const avg_gpu: f64 = @as(f64, @floatFromInt(hi.us_mac_gpu)) / wdiv;
                const fp8_on = fp8_env_on or (hi.fp8_wire_calls > 0);
                const p1 = std.fmt.bufPrint(
                    &body_buf,
                    "{{" ++
                        "\"ok\":{d},\"stats_schema\":1,\"model\":\"deepseek-v41-flash\",\"total_layers\":{d},\"local_layers\":{d},\"max_slots\":{d},\"max_context\":{d}," ++
                        "\"transport\":{d},\"pingpong\":{d},\"intra_pingpong\":{d},\"active_snapshots\":{d}," ++
                        "\"gpu_alloc_bytes\":[{d},{d}],\"gpu_vram_used_bytes\":[{d},{d}]," ++
                        "\"gpu_vram_peak_bytes\":[{d},{d}],\"gpu_vram_total_bytes\":[{d},{d}]," ++
                        "\"host_rss_bytes\":{d},\"host_hwm_bytes\":{d},\"engram_bytes\":{d},\"snapshot_bytes\":{d}," ++
                        "\"mac_worker_pid\":{d},\"mac_start_layer\":{d},\"mac_simulate_256gb\":{d},",
                    .{
                        hi.ok,                      b.dims.layers,             hi.local_layers,           hi.max_slots,
                        hi.max_context,             hi.transport,              hi.pingpong,               hi.intra_pingpong,
                        hi.active_snapshots,        hi.gpu_alloc_bytes[0],     hi.gpu_alloc_bytes[1],     hi.gpu_vram_used_bytes[0],
                        hi.gpu_vram_used_bytes[1],  hi.gpu_vram_peak_bytes[0], hi.gpu_vram_peak_bytes[1], hi.gpu_vram_total_bytes[0],
                        hi.gpu_vram_total_bytes[1], hi.host_rss_bytes,         hi.host_hwm_bytes,         hi.engram_bytes,
                        hi.snapshot_bytes,          hi.mac_worker_pid,         hi.mac_start_layer,        hi.mac_simulate_256gb,
                    },
                ) catch break :blk "{\"ok\":0}\n";
                const dp_props = b.dspark_proposals_ctr.load(.monotonic);
                const dp_sum_k = b.dspark_sum_k_ctr.load(.monotonic);
                const dp_last_k = b.dspark_last_k_ctr.load(.monotonic);
                const dp_rounds = b.dspark_rounds_ctr.load(.monotonic);
                const dp_sum_acc = b.dspark_sum_acc_ctr.load(.monotonic);
                const dp_avg_k: f64 = if (dp_props > 0) @as(f64, @floatFromInt(dp_sum_k)) / @as(f64, @floatFromInt(dp_props)) else @floatFromInt(dp_last_k);
                const dp_avg_acc: f64 = if (dp_rounds > 0) @as(f64, @floatFromInt(dp_sum_acc)) / @as(f64, @floatFromInt(dp_rounds)) else 0.0;
                const topo_str: []const u8 = if (b.opt.link_topology == c.AFD_LINK_DUAL_10GBE_STRIPED) "dual_10gbe_striped" else "single_10gbe";
                const p2 = std.fmt.bufPrint(
                    body_buf[p1.len..],
                    "\"mac_metal_active_bytes\":{d},\"mac_metal_peak_bytes\":{d},\"mac_metal_limit_bytes\":{d}," ++
                        "\"mac_phys_cur_bytes\":{d},\"mac_phys_peak_bytes\":{d}," ++
                        "\"mac_reserve_overflows\":{d},\"mac_max_mid_pass_growth\":{d}," ++
                        "\"window_calls\":{d},\"window_rows\":{d},\"pingpong_calls\":{d}," ++
                        "\"prefill_calls\":{d},\"dspark_calls\":{d}," ++
                        "\"us_engram\":{d},\"us_l0_to_k\":{d},\"us_upper_total\":{d},\"us_rtx_upper_only\":{d}," ++
                        "\"us_mac_gpu\":{d},\"us_mac_wall\":{d},\"us_wire_rtt\":{d},\"us_lm_head\":{d},\"us_dspark\":{d}," ++
                        "\"avg_decode_wire_rtt_us\":{d:.1},\"avg_decode_mac_gpu_us\":{d:.1}," ++
                        "\"us_prefill_lower\":{d},\"us_prefill_upper_rtx\":{d},\"us_prefill_mac_rpc\":{d}," ++
                        "\"wire_bytes_tx\":{d},\"wire_bytes_rx\":{d}," ++
                        "\"fp8_wire_enabled\":{},\"fp8_wire_calls\":{d},\"us_overlap_saved\":{d},\"overlap_hidden_ratio\":{d:.4},",
                    .{
                        hi.mac_metal_active_bytes,  hi.mac_metal_peak_bytes, hi.mac_metal_limit_bytes,
                        hi.mac_phys_cur_bytes,      hi.mac_phys_peak_bytes,  hi.mac_reserve_overflows,
                        hi.mac_max_mid_pass_growth, hi.window_calls,         hi.window_rows,
                        hi.pingpong_calls,          hi.prefill_calls,        hi.dspark_calls,
                        hi.us_engram,               hi.us_l0_to_k,           hi.us_upper_total,
                        hi.us_rtx_upper_only,       hi.us_mac_gpu,           hi.us_mac_wall,
                        hi.us_wire_rtt,             hi.us_lm_head,           hi.us_dspark,
                        avg_rtt,                    avg_gpu,                 hi.us_prefill_lower,
                        hi.us_prefill_upper_rtx,    hi.us_prefill_mac_rpc,   hi.wire_bytes_tx,
                        hi.wire_bytes_rx,           fp8_on,                  hi.fp8_wire_calls,
                        hi.us_overlap_saved,        hi.overlap_hidden_ratio,
                    },
                ) catch break :blk "{\"ok\":0}\n";
                const p3 = std.fmt.bufPrint(
                    body_buf[p1.len + p2.len ..],
                    "\"link_topology\":\"{s}\",\"dspark_block\":{d},\"dspark_policy\":\"{s}\"," ++
                        "\"dspark_avg_target_k\":{d:.2},\"dspark_last_target_k\":{d},\"dspark_avg_accepted\":{d:.2}" ++
                        "}}\n",
                    .{
                        topo_str, b.opt.dspark_block, b.opt.dspark_policy.name(),
                        dp_avg_k, dp_last_k,          dp_avg_acc,
                    },
                ) catch break :blk "{\"ok\":0}\n";
                break :blk body_buf[0 .. p1.len + p2.len + p3.len];
            } else {
                const nf_body = "{\"error\":\"not_found\"}\n";
                const not_found = std.fmt.bufPrint(
                    &resp_buf,
                    "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ nf_body.len, nf_body },
                ) catch continue;
                _ = std.c.write(cfd, not_found.ptr, not_found.len);
                continue;
            };
            const resp = std.fmt.bufPrint(&resp_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body }) catch continue;
            var off: usize = 0;
            while (off < resp.len) {
                const w = std.c.write(cfd, resp[off..].ptr, resp.len - off);
                if (w <= 0) break;
                off += @intCast(w);
            }
        }
    }
};
