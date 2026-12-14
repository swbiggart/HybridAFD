// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! The shared lane core schedules native forwards; this adapter owns only stable stream slots and draw handles.
const std = @import("std");
const cfg = @import("config.zig");
const adaptive_draft = @import("afd_common").adaptive_draft;
// Voluntary next-turn work is allowed to extend a retained prefix. A flush
// can finish while the server is still tokenizing the previous reply. Never
// let that stale job replay the prompt from zero and repopulate an empty cache.
fn yieldBackground(background: bool, filled: usize, waiting: bool) bool {
    return background and (filled == 0 or waiting);
}

test "paged prefill yields orphaned next-turn work without blocking foreground requests" {
    try std.testing.expect(yieldBackground(true, 0, false));
    try std.testing.expect(yieldBackground(true, 64, true));
    try std.testing.expect(!yieldBackground(true, 64, false));
    try std.testing.expect(!yieldBackground(false, 0, false));
    try std.testing.expect(!yieldBackground(false, 64, true));
}

pub fn Adapter(comptime E: type, comptime D: type, comptime L: type) type {
    const be = L.backend;
    const B = E.Storage;
    return struct {
        const Self = @This();
        pub const Stream = L.Stream;
        pub const Snap = @import("snapshot.zig").Snapshot(B);
        pub const Lane = struct { stream: ?*L.Stream = null, slot: ?*E.Slot = null, filled: usize = 0, handle: u64 = 0, value: ?u32 = null };
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        lanes: []Lane,
        next_handle: u64 = 1,
        key: [32]u8,
        df_ctrl: adaptive_draft.Controller,
        pub fn init(a: std.mem.Allocator, e: *E, d: *D) !Self {
            return initWithPolicy(a, e, d, .adaptive, null);
        }
        pub fn initWithPolicy(a: std.mem.Allocator, e: *E, d: *D, df_policy: adaptive_draft.Policy, slope_override: ?f64) !Self {
            const lanes = try a.alloc(Lane, e.o.streams);
            @memset(lanes, .{});
            var h: std.crypto.hash.sha2.Sha256 = .init(.{});
            h.update("qwen4-bf16-hf-v1\x00");
            h.update(e.config_text);
            const max_k: u32 = if ((comptime E.HasDFlash2) and e.dflash2 != null)
                @intCast(e.dflash2.?.max_drafts)
            else
                adaptive_draft.DEFAULT_BLOCK;
            const is_bf16 = !e.c.moe_fp8;
            // Calibrated to Metal 4 per-row MoE verify weight delta / base step weight
            // (BF16: +2.01 GB / 6.78 GB ≈ 0.28; FP8-B128: +1.01 GB / 5.78 GB ≈ 0.16)
            // and Blackwell CUDA Graph row-cost slope (0.085 base + 0.030 ramp above 32K).
            const default_slope: f64 = if (comptime E.Gpu.kind == .metal)
                (if (is_bf16) 0.28 else 0.16)
            else
                0.085;
            const default_ctx_add: f64 = if (comptime E.Gpu.kind == .metal) 0.0 else 0.030;
            const min_k: u32 = blk: {
                if (std.c.getenv("AFD_DFLASH_MIN_K")) |raw| {
                    if (std.fmt.parseInt(u32, std.mem.span(raw), 10)) |v| {
                        break :blk std.math.clamp(v, 1, max_k);
                    } else |_| {}
                }
                break :blk 1;
            };
            const df_ctrl = adaptive_draft.Controller.init(.{
                .policy = df_policy,
                .max_k = max_k,
                .min_k = min_k,
                .row_cost_slope = slope_override orelse default_slope,
                .long_ctx_slope_add = default_ctx_add,
                .long_ctx_threshold = 32768,
            });
            return .{ .a = a, .e = e, .d = d, .lanes = lanes, .key = h.finalResult(), .df_ctrl = df_ctrl };
        }
        pub fn deinitDrained(l: *Self) void {
            l.a.free(l.lanes);
            l.* = undefined;
        }
        pub fn trimRule(l: *Self) L.trim.Trim {
            return .{ .ptr = l, .vtable = &.{ .choose = trimChoose, .commit = trimCommit } };
        }
        fn laneIndex(l: *const Self, s: *L.Stream) ?u32 {
            for (l.lanes, 0..) |lane, i| if (lane.stream == s) return @intCast(i);
            return null;
        }
        fn batchMaxVerifyRows() u32 {
            if (std.c.getenv("AFD_DFLASH_BATCH_MAX_ROWS")) |raw| {
                if (std.fmt.parseInt(u32, std.mem.span(raw), 10)) |v| {
                    return std.math.clamp(v, 8, 64);
                } else |_| {}
            }
            return 16;
        }
        fn trimChoose(p: *anyopaque, windows: []const L.trim.Window, _: bool, _: std.mem.Allocator, out: []L.trim.Choice) !void {
            const l = self(p);
            const qwen4_afd = @import("cuda_afd.zig");
            const use_batch_consensus = (comptime E.Gpu.kind == .cuda) and windows.len >= 2 and l.e.gpu.allMoeLocal();
            if (use_batch_consensus) {
                var n_drafted: u32 = 0;
                for (windows) |w| {
                    if (w.drafted and w.rows > 1) n_drafted += 1;
                }
                if (n_drafted >= 2) {
                    var min_avail: u32 = std.math.maxInt(u32);
                    var sum_k: u32 = 0;
                    for (windows) |w| {
                        if (!w.drafted or w.rows <= 1) continue;
                        const avail: u32 = w.rows - 1;
                        const slot_idx: u32 = l.laneIndex(w.stream) orelse @intCast(adaptive_draft.MAX_SLOTS);
                        const ctx_len: usize = if (slot_idx < l.lanes.len) (if (l.lanes[slot_idx].slot) |sl| sl.state.pos else 0) else 0;
                        const k_i = l.df_ctrl.chooseAndRecordCtx(slot_idx, avail, ctx_len);
                        min_avail = @min(min_avail, avail);
                        sum_k += k_i;
                    }
                    const max_rows = batchMaxVerifyRows();
                    const max_k_budget: u32 = @max(@as(u32, 1), (max_rows / n_drafted) -| 1);
                    const cap_k: u32 = @min(min_avail, max_k_budget);
                    const avg_k: u32 = (sum_k + n_drafted / 2) / n_drafted;
                    const k_raw: u32 = @min(avg_k, cap_k);
                    // Snap down into {1, 3, cap_k} so C=2/4/8 batches hit <= 3 CUDA Graph shapes
                    // without ever exceeding k_raw.
                    const k_batch: u32 = if (cap_k <= 1)
                        1
                    else if (k_raw >= cap_k)
                        cap_k
                    else if (k_raw >= 3)
                        3
                    else
                        1;
                    for (windows, out) |w, *choice| {
                        if (!w.drafted or w.rows <= 1) {
                            choice.* = .{ .count = if (w.rows > 1) w.rows - 1 else 0 };
                            continue;
                        }
                        const slot_idx: u32 = l.laneIndex(w.stream) orelse @intCast(adaptive_draft.MAX_SLOTS);
                        l.df_ctrl.recordWindow(slot_idx, k_batch);
                        choice.* = .{ .count = k_batch };
                        _ = qwen4_afd.global_stats.dflash_proposals.fetchAdd(1, .monotonic);
                        _ = qwen4_afd.global_stats.dflash_sum_k.fetchAdd(k_batch, .monotonic);
                        qwen4_afd.global_stats.dflash_last_k.store(k_batch, .release);
                    }
                    return;
                }
            }
            for (windows, out) |w, *choice| {
                if (!w.drafted or w.rows <= 1) {
                    choice.* = .{ .count = if (w.rows > 1) w.rows - 1 else 0 };
                    continue;
                }
                const avail: u32 = w.rows - 1;
                const slot_idx: u32 = l.laneIndex(w.stream) orelse @intCast(adaptive_draft.MAX_SLOTS);
                const ctx_len: usize = if (slot_idx < l.lanes.len) (if (l.lanes[slot_idx].slot) |sl| sl.state.pos else 0) else 0;
                const k = l.df_ctrl.chooseAndRecordCtx(slot_idx, avail, ctx_len);
                choice.* = .{ .count = k };
                _ = qwen4_afd.global_stats.dflash_proposals.fetchAdd(1, .monotonic);
                _ = qwen4_afd.global_stats.dflash_sum_k.fetchAdd(k, .monotonic);
                qwen4_afd.global_stats.dflash_last_k.store(k, .release);
            }
        }
        fn trimCommit(p: *anyopaque, c: L.trim.Commit) !void {
            const l = self(p);
            if (!c.drafted) return;
            const slot_idx: u32 = l.laneIndex(c.stream) orelse return;
            l.df_ctrl.observeKeep(slot_idx, @intCast(c.path.len));
            const qwen4_afd = @import("cuda_afd.zig");
            _ = qwen4_afd.global_stats.dflash_rounds.fetchAdd(1, .monotonic);
        }
        pub fn facts(l: *const Self) L.Model {
            const has_df = (comptime E.HasDFlash2) and l.e.dflash2 != null;
            const has_mtp = (comptime E.HasMtp) and l.e.mtp != null;
            const has_spec = has_df or has_mtp;
            const df_priors: []const f64 = &.{ 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60 };
            // Measured Qwen4-35B-A3B DFlash2 cost curves:
            // Metal 4 (one=9.5ms + 0.9ms/row lone; one=12.0ms + 0.65ms/row shared) vs
            // CUDA Graph (base ~5.5ms + 0.60ms/row).
            const df_win_costs: []const L.config.Cost = if (comptime E.Gpu.kind == .metal) &.{
                .{ .width = 1, .ms = 9.5 },
                .{ .width = 2, .ms = 10.4 },
                .{ .width = 3, .ms = 11.3 },
                .{ .width = 4, .ms = 12.2 },
                .{ .width = 5, .ms = 13.1 },
                .{ .width = 6, .ms = 14.0 },
                .{ .width = 7, .ms = 14.9 },
                .{ .width = 8, .ms = 15.8 },
            } else &.{
                .{ .width = 1, .ms = 5.5 },
                .{ .width = 2, .ms = 6.1 },
                .{ .width = 3, .ms = 6.7 },
                .{ .width = 4, .ms = 7.3 },
                .{ .width = 5, .ms = 7.9 },
                .{ .width = 6, .ms = 8.5 },
                .{ .width = 7, .ms = 9.1 },
                .{ .width = 8, .ms = 9.7 },
            };
            const df_shared_costs: []const L.config.Cost = if (comptime E.Gpu.kind == .metal) &.{
                .{ .width = 1, .ms = 12.0 },
                .{ .width = 8, .ms = 16.5 },
                .{ .width = 16, .ms = 21.7 },
                .{ .width = 32, .ms = 32.1 },
                .{ .width = 64, .ms = 52.9 },
            } else &.{
                .{ .width = 1, .ms = 5.5 },
                .{ .width = 8, .ms = 9.7 },
                .{ .width = 16, .ms = 14.5 },
                .{ .width = 32, .ms = 24.0 },
                .{ .width = 64, .ms = 43.0 },
            };
            const df_step_ms: f64 = if (comptime E.Gpu.kind == .metal) 1.6 else 1.0;
            const n_drafts: u32 = if (has_df)
                @intCast(if (comptime E.HasDFlash2) l.e.dflash2.?.max_drafts else 1)
            else
                1;
            return .{
                .exact_width = @intCast(l.e.o.window),
                .hidden_rows = true,
                .batch_rows = @intCast(@min(l.e.plan.rows, @as(usize, 128))),
                .max_streams = @intCast(l.lanes.len),
                .streams_exact = true,
                .copy_drafts = true,
                .mtp = has_spec,
                .speculate = has_spec,
                .speculate_early = false,
                .fixed_draft_block = has_df,
                .learn_row_costs = false,
                .allocate_shared_drafts = false,
                .draft_probabilities = has_df,
                .plain_guard = false,
                .draft_streams = has_df,
                .drafts = n_drafts,
                .window_costs = if (has_df) df_win_costs else &.{},
                .shared_costs = if (has_df) df_shared_costs else &.{},
                .mtp_step_ms = if (has_df) df_step_ms / @as(f64, @floatFromInt(@max(n_drafts, 1))) else 2.0,
                .shared_step_ms = if (has_df) @as(f64, 0.0) else null,
                .draft_prior = if (has_df) df_priors[0..n_drafts] else if (has_mtp) &.{0.80} else &.{},
            };
        }
        pub fn backend(l: *Self) be.Backend {
            return .{ .ptr = l, .vtable = &.{ .prefill = prefill, .prefill_step = step, .cancel_prefill = cancelPrefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .probabilities = probabilities, .release = release, .reports_fill = true } };
        }
        fn probabilities(p: *anyopaque, s: *L.Stream, out: []f64) !bool {
            if (comptime !E.HasDFlash2) return false;
            if (comptime !@hasField(E.DFlash2Type.Slot, "held_probs")) return false;
            const l = self(p);
            if (l.e.dflash2 == null) return false;
            const lane = l.find(s) catch return false;
            const slot = lane.slot orelse return false;
            const dfs = slot.dflash2 orelse return false;
            if (dfs.held_count == 0 or out.len == 0) return false;
            for (out, 0..) |*dst, j| {
                dst.* = if (j < dfs.held_probs.len) dfs.held_probs[j] else 0.0;
            }
            return true;
        }
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        pub fn find(l: *Self, s: *L.Stream) !*Lane {
            for (l.lanes) |*lane| if (lane.stream == s) return lane;
            return error.Qwen4ForeignStream;
        }
        pub fn last(l: *Self, lane: *Lane) E.Tensor {
            return .{ .buffer = lane.slot.?.last, .offset = 0, .rows = 1, .width = l.e.c.vocab, .kind = .bf16 };
        }
        pub fn acquire(l: *Self, s: *L.Stream) !*Lane {
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (s.prompt_len == 0 or s.prompt_len > l.e.o.capacity or s.max_new > l.e.o.capacity - s.prompt_len) return error.Qwen4Context;
            if (s.images.len > 0 or s.embedding != null) return error.Qwen4TextOnly;
            if (s.logprobs != null or s.prompt_logprobs != null) return error.Qwen4LogprobsUnsupported;
            for (s.prompt()) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
            for (l.lanes, 0..) |*lane, li| if (lane.stream == null) {
                const slot = try l.e.lease();
                l.df_ctrl.resetSlot(@intCast(li));
                lane.* = .{ .stream = s, .slot = slot };
                if (s.reuse.saved) |ptr| {
                    const snap: *Snap = @ptrCast(@alignCast(ptr));
                    l.restore(lane, snap) catch |err| {
                        if (!l.e.healthy()) return err;
                        s.reuse_failed = true;
                        s.reuse_error = err;
                        try slot.state.reset();
                        slot.has_logits = false;
                    };
                }
                lane.filled = slot.state.pos;
                s.cached = @intCast(lane.filled);
                s.fill_at.store(@intCast(lane.filled), .release);
                return lane;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn restore(l: *Self, lane: *Lane, snap: *Snap) !void {
            const slot = lane.slot.?;
            const s = lane.stream.?;
            try snap.admitRestore(&slot.state, l.key);
            if (!snap.last_valid or snap.at != s.reuse.at or snap.at > s.prompt_len or !std.mem.eql(u32, snap.tokens, s.prompt()[0..snap.at])) return error.Qwen4SnapshotPrefix;
            // Pin `snap`, zero-copy adopt its retained pages, and allocate ONLY its single optional tail
            // page BEFORE entering the fatal GPU command-buffer boundary (never self-reclaiming `snap`).
            try snap.preparePagedRestore(&slot.state);
            errdefer {
                snap.paged_prepared = false;
                if (slot.state.paged) |pb| pb.pool.releaseSlot(pb.slot);
            }
            try l.e.gpu.begin();
            var keep_healthy_on_err = false;
            errdefer {
                if (!keep_healthy_on_err) l.e.fail();
                slot.state.poison();
                l.e.gpu.discard();
            }
            snap.restoreWithLogits(&slot.state, l.key, l.last(lane)) catch |err| {
                if (err == error.LaneMemory or err == error.Qwen4SnapshotPhase) keep_healthy_on_err = true;
                return err;
            };
            try l.e.gpu.submit();
            try l.e.backend.drain();
            if (comptime E.HasDFlash2) {
                if (l.e.dflash2) |*df| {
                    if (slot.dflash2) |*dfs| {
                        if (snap.mtp_buf.len > 0) try df.restoreSnapshot(dfs, snap.mtp_buf);
                    }
                }
            }
            if (comptime E.HasMtp) {
                if (l.e.mtp) |*m| {
                    if (slot.mtp) |*ms| {
                        if (snap.mtp_buf.len > 0) try m.restoreSnapshot(ms, snap.mtp_buf, snap.at);
                    }
                }
            }
            slot.has_logits = true;
            l.e.syncKvTelemetry();
        }
        fn prefill(p: *anyopaque, s: *L.Stream) !void {
            while (!try step(p, s, 0)) {}
        }
        /// One prompt-pass chunk of the engine's own window. `_: u32` keeps that window's grid.
        fn step(p: *anyopaque, s: *L.Stream, _: u32) !bool {
            const l = self(p);
            const lane = l.find(s) catch try l.acquire(s);
            if (s.isCancelled()) {
                s.keepInterruptedPrefill(@intCast(lane.filled));
                return error.Cancelled;
            }
            if (lane.filled == s.prompt_len) return true;
            if (comptime E.Gpu.kind == .metal) {
                // LaneHost installs a yield hook only on background warm passes.
                if (yieldBackground(s.yield_check != null, lane.filled, s.yields())) {
                    s.keepInterruptedPrefill(@intCast(lane.filled));
                    return error.Yielded;
                }
            }
            const step_rows: usize = l.e.plan.prefill_rows;
            var end = @min(s.prompt_len, lane.filled + step_rows);
            for (s.chunks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            for (s.reuse.marks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            var problem: cfg.Problem = .{};
            try l.e.forwardPrefill(.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end] }, &problem);
            try l.e.keep(lane.slot.?, end - lane.filled);
            l.e.backend.drain() catch |err| {
                l.e.fail();
                return err;
            };
            if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, end - lane.filled);
            lane.filled = end;
            s.fill_at.store(@intCast(end), .release);
            for (s.reuse.marks) |cut| if (cut == end) {
                if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
                break;
            };
            return end == s.prompt_len;
        }
        fn cancelPrefill(p: *anyopaque, s: *L.Stream) !void {
            const l = self(p);
            const lane = try l.find(s);
            s.keepInterruptedPrefill(@intCast(lane.filled));
        }
        fn allocateHandle(l: *Self, lane: *Lane) !u64 {
            if (l.next_handle == std.math.maxInt(u64)) return error.Qwen4DrawHandleExhausted;
            lane.handle = l.next_handle;
            l.next_handle += 1;
            lane.value = null;
            return lane.handle;
        }
        fn outputOffset(l: *Self, lane: *Lane) usize {
            return (l.d.rows + (@intFromPtr(lane) - @intFromPtr(l.lanes.ptr)) / @sizeOf(Lane)) * 4;
        }
        fn first(p: *anyopaque, s: *L.Stream, pos: u64) !u64 {
            return firstMasked(p, s, pos, &.{});
        }
        fn firstMasked(p: *anyopaque, s: *L.Stream, pos: u64, bits: []const u32) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (!slot.has_logits or slot.state.pos != s.prompt_len or pos != s.prompt_len) return error.Qwen4FirstPosition;
            try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, s.sampling, bits);
            const handle = try l.allocateHandle(lane);
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                l.e.gpu.discard();
            }
            try l.e.scratch.rewind(0);
            const x = try l.e.scratch.take(1, l.e.c.vocab, .bf16);
            try l.e.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
            try l.d.draw(x, l.outputOffset(lane), &.{pos}, s.sampling, bits);
            try l.e.gpu.submit();
            return handle;
        }
        fn queue(p: *anyopaque, s: *L.Stream, feed: be.Feed, pos: u64) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const value = switch (feed) {
                .value => |v| v,
                .handle => |h| try read(p, h),
            };
            const tokens = [_]u32{value};
            var problem: cfg.Problem = .{};
            if (pos != lane.slot.?.state.pos + 1) return error.Qwen4DrawPosition;
            const handle = try l.allocateHandle(lane);
            const Draw = struct {
                l: *Self,
                lane: *Lane,
                position: u64,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    try c.l.d.draw(x, c.l.outputOffset(c.lane), &.{c.position}, c.lane.stream.?.sampling, &.{});
                }
            };
            try l.e.forward(&.{.{ .state = &lane.slot.?.state, .tokens = &tokens }}, Draw{ .l = l, .lane = lane, .position = pos }, &problem);
            try l.e.keep(lane.slot.?, 1);
            return handle;
        }
        fn read(p: *anyopaque, h: u64) !u32 {
            const l = self(p);
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            for (l.lanes) |*lane| if (lane.stream != null and lane.handle == h and h != 0) {
                if (lane.value) |v| return v;
                var out: [1]u32 = undefined;
                l.d.read(l.outputOffset(lane), &out) catch |err| {
                    l.e.fail();
                    return err;
                };
                lane.value = out[0];
                return out[0];
            };
            return error.Qwen4StaleDrawHandle;
        }
        fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
            const l = self(p);
            if (windows.len == 0 or windows.len != out.len or windows.len > l.lanes.len) return error.Qwen4VerifyShape;
            var segments: [128]E.Segment = undefined;
            var tokens: [128]u32 = undefined;
            var count: usize = 0;
            for (windows, out, 0..) |w, result, i| {
                const lane = try l.find(w.stream);
                const n = w.rows();
                for (windows[0..i]) |prior| if (prior.stream == w.stream) return error.Qwen4DuplicateStream;
                const state = &lane.slot.?.state;
                if (state.phase != .ready and state.phase != .verified) return error.Qwen4StatePhase;
                if (n > state.layout.capacity - state.pos) return error.Qwen4StateCapacity;
                if (w.pending >= l.e.c.vocab) return error.TokenOutOfRange;
                for (w.tokens) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
                const max_held: u32 = if ((comptime E.HasDFlash2) and l.e.dflash2 != null) adaptive_draft.MAX_BLOCK else 1;
                if (w.held > max_held or w.early) return error.Qwen4NoDraftHead;
                if (w.held > 0 and w.tokens.len > 0) return error.Qwen4VerifyShape;
                if (n > l.e.o.window or n > tokens.len - count or w.positions.len != n or result.sampled.len != n or result.drafts.len != @as(usize, w.held) + w.tokens.len or result.rows.len != 0) return error.Qwen4VerifyShape;
                if (w.parents) |parents| {
                    if (parents.len != n) return error.Qwen4VerifyShape;
                    for (parents, 0..) |parent, r| if (parent != @as(i32, @intCast(r)) - 1) return error.Qwen4TreeUnsupported;
                }
                for (w.positions, 0..) |pos, r| if (pos != lane.slot.?.state.pos + r + 1) return error.Qwen4DrawPosition;
                try @import("draw_inputs.zig").check(l.e.c.vocab, w.positions, w.stream.sampling, w.masks);
                tokens[count] = w.pending;
                if (w.held > 0) {
                    if ((comptime E.HasDFlash2) and l.e.dflash2 != null) {
                        const dfs = if (lane.slot.?.dflash2) |s| s else return error.Qwen4NoDraftHead;
                        if (w.held > dfs.held_count) return error.Qwen4NoDraftHead;
                        @memcpy(tokens[count + 1 ..][0..w.held], dfs.held_drafts[0..w.held]);
                    } else if (comptime E.HasMtp) {
                        if (w.held != 1) return error.Qwen4NoDraftHead;
                        const hd = if (lane.slot.?.mtp) |ms| (ms.held_draft orelse return error.Qwen4NoDraftHead) else return error.Qwen4NoDraftHead;
                        tokens[count + 1] = hd;
                    } else {
                        return error.Qwen4NoDraftHead;
                    }
                } else {
                    @memcpy(tokens[count + 1 ..][0..w.tokens.len], w.tokens);
                }
                segments[i] = .{ .state = &lane.slot.?.state, .tokens = tokens[count..][0..n] };
                count += n;
            }
            const Draw = struct {
                l: *Self,
                windows: []const be.Window,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    var off: usize = 0;
                    for (c.windows) |w| {
                        try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, w.masks);
                        off += w.rows();
                    }
                }
            };
            // A lone fully accepted window needs no keep callback; settle it before reusing its saved row frames.
            for (segments[0..windows.len]) |seg| if (seg.state.phase == .verified) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
            var problem: cfg.Problem = .{};
            try l.e.forward(segments[0..windows.len], Draw{ .l = l, .windows = windows }, &problem);
            var sampled: [128]u32 = undefined;
            l.d.read(0, sampled[0..count]) catch |err| {
                l.e.fail();
                return err;
            };
            var off: usize = 0;
            for (windows, out) |w, result| {
                @memcpy(result.sampled, sampled[off..][0..w.rows()]);
                if (w.held > 0) {
                    @memcpy(result.drafts[0..w.held], tokens[off + 1 ..][0..w.held]);
                    const qwen4_afd = @import("cuda_afd.zig");
                    _ = qwen4_afd.global_stats.draft_tokens_proposed.fetchAdd(w.held, .monotonic);
                    var acc: u64 = 0;
                    for (0..w.held) |di| {
                        if (result.sampled[di] == result.drafts[di]) {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                    if (acc > 0) _ = qwen4_afd.global_stats.draft_tokens_accepted.fetchAdd(acc, .monotonic);
                } else {
                    @memcpy(result.drafts, w.tokens);
                }
                off += w.rows();
            }
        }
        fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
            const l = self(p);
            if (windows.len != paths.len) return error.Qwen4VerifyShape;
            for (windows, paths) |w, path| {
                if (path.len > w.rows()) return error.Qwen4KeepPath;
                for (path, 0..) |row, i| if (row != i) return error.Qwen4KeepPath;
                _ = try l.find(w.stream);
            }
            for (windows, paths) |w, path| try l.e.keep((try l.find(w.stream)).slot.?, path.len);
        }
        fn draft(p: *anyopaque, requests: []const be.DraftRequest) !void {
            const l = self(p);
            if (requests.len == 0) return;
            if ((comptime E.HasDFlash2) and l.e.dflash2 != null) {
                var df_batch: [16]E.DFlash2DraftReq = undefined;
                var n_df: usize = 0;
                for (requests) |r| {
                    if (r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                    const lane = try l.find(r.stream);
                    const slot = lane.slot.?;
                    if (r.first) |feed| {
                        const tok = switch (feed) {
                            .value => |v| v,
                            .handle => |h| try read(p, h),
                        };
                        const pos_i: i64 = @intCast(if (r.position > 0) r.position - 1 else slot.state.pos);
                        df_batch[n_df] = .{ .slot = slot, .pos = pos_i, .n_kept = 0, .anchor = tok, .depth = r.depth };
                    } else {
                        const n_kept: usize = if (r.rows) |rows| rows.len else 0;
                        const anchor: u32 = if (r.follow.len > 0) r.follow[r.follow.len - 1] else 0;
                        const pos_i: i64 = @intCast(if (r.position > 0) r.position - 1 else slot.state.pos);
                        df_batch[n_df] = .{ .slot = slot, .pos = pos_i, .n_kept = n_kept, .anchor = anchor, .depth = r.depth };
                    }
                    n_df += 1;
                    if (n_df == df_batch.len) {
                        var problem: cfg.Problem = .{};
                        try l.e.draftDFlash2Batch(df_batch[0..n_df], &problem);
                        n_df = 0;
                    }
                }
                if (n_df > 0) {
                    var problem: cfg.Problem = .{};
                    try l.e.draftDFlash2Batch(df_batch[0..n_df], &problem);
                }
                return;
            }
            var batch: [128]E.MtpDraftReq = undefined;
            var singles: [128][1]u32 = undefined;
            var n: usize = 0;
            for (requests) |r| {
                if (r.lanes != null or r.early) return error.Qwen4NoDraftHead;
                if (!((comptime E.HasMtp) and l.e.mtp != null)) {
                    if (r.depth != 0) return error.Qwen4NoDraftHead;
                    continue;
                }
                const lane = try l.find(r.stream);
                if (r.first) |feed| {
                    const tok = switch (feed) {
                        .value => |v| v,
                        .handle => |h| try read(p, h),
                    };
                    singles[n] = .{tok};
                    batch[n] = .{ .slot = lane.slot.?, .kept_rows = null, .follow = &singles[n], .score = r.depth > 0 };
                } else {
                    batch[n] = .{ .slot = lane.slot.?, .kept_rows = r.rows, .follow = r.follow, .score = r.depth > 0 };
                }
                n += 1;
            }
            if (n > 0) {
                var problem: cfg.Problem = .{};
                try l.e.draftMtpBatch(batch[0..n], &problem);
            }
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const l = self(p);
            const lane = l.find(s) catch return;
            l.e.release(lane.slot.?) catch {
                l.e.fail();
            };
            lane.* = .{};
        }
    };
}
