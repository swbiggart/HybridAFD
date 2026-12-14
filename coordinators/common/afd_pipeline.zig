// SPDX-License-Identifier: Apache-2.0
//! Shared Two-Lane GPU-Attn / Mac-MoE Interleave Scheduler (`H5` / `D28`).
//!
//! Strictly backend-agnostic: zero `@import("cuda")`, zero `@import("metal")`,
//! zero model-family tokens, zero hardcoded model dimensions, and ZERO wire protocol changes
//! (uses existing `mb_id 0..1` sockets and `AFD_CAP_PINGPONG` capability bit).
//!
//! Replaces per-model fake split-half loops and serial lane-0 dispatch with a single verified
//! two-lane state machine supporting:
//!   - `submitLane` / `awaitLane` with fail-closed race & leak detection
//!   - `stepInterleaved`: true cross-layer GPU-Attn(`mb^1`) / Mac-MoE(`mb`) ping-pong interleave
//!   - `stepLayerTwoLane`: true intra-layer per-lane D2H/shared/H2D overlap behind Mac RPCs
//!   - Clean runtime toggle `TF_AFD_PINGPONG=0|1` + `TF_AFD_PINGPONG_MIN_ROWS` + `AFD_CAP_PINGPONG`
const std = @import("std");
const afd_client = @import("afd_client.zig");
const stats_http = @import("stats_http.zig");

pub const PipelineError = error{
    LaneAlreadyInFlight,
    LaneNotInFlight,
    PipelineLeakInFlight,
    InvalidLanePartition,
};

pub const LaneState = enum(u8) {
    idle = 0,
    rpc_in_flight = 1,
};

/// Contiguous row range owned by one microbatch lane (`mb_id in {0, 1}`).
pub const LaneRange = struct {
    lane: u1 = 0,
    row0: usize = 0,
    rows: usize = 0,

    pub fn end(self: LaneRange) usize {
        return self.row0 + self.rows;
    }

    pub fn isEmpty(self: LaneRange) bool {
        return self.rows == 0;
    }
};

pub const DEFAULT_PINGPONG_MIN_ROWS: usize = 2;
pub const DEFAULT_AFD3_PINGPONG_MIN_ROWS: usize = 16;

pub const PipelineConfig = struct {
    enabled: bool = true,
    min_rows: usize = DEFAULT_PINGPONG_MIN_ROWS,
    worker_cap_flags: u32 = afd_client.AFD_CAP_PINGPONG,

    pub fn fromEnv(worker_cap_flags: u32) PipelineConfig {
        return fromEnvWithDefault(worker_cap_flags, DEFAULT_PINGPONG_MIN_ROWS);
    }

    pub fn fromEnvWithDefault(worker_cap_flags: u32, default_min_rows: usize) PipelineConfig {
        return .{
            .enabled = envPingPongEnabled(),
            .min_rows = envMinRowsWithDefault(default_min_rows),
            .worker_cap_flags = worker_cap_flags,
        };
    }

    pub fn workerSupportsPingPong(self: PipelineConfig) bool {
        return (self.worker_cap_flags & afd_client.AFD_CAP_PINGPONG) != 0;
    }

    pub fn canInterleave(
        self: PipelineConfig,
        total_rows: usize,
        is_prefill: bool,
        fp8_wire: bool,
    ) bool {
        if (!self.enabled or !self.workerSupportsPingPong()) return false;
        const floor_rows = @max(@as(usize, 2), self.min_rows);
        if (total_rows < floor_rows) return false;
        if (is_prefill and fp8_wire and total_rows < 2 * afd_client.AFD_FP8_WIRE_MIN_ROWS) return false;
        return true;
    }
};

pub fn parseEnvBool(raw: ?[]const u8, default_val: bool) bool {
    const s_raw = raw orelse return default_val;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return default_val;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) {
        return false;
    }
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) {
        return true;
    }
    return default_val;
}

pub fn envPingPongEnabled() bool {
    return if (std.c.getenv("TF_AFD_PINGPONG")) |p| parseEnvBool(std.mem.span(p), true) else true;
}

pub fn parseMinRows(raw: ?[]const u8, default_min_rows: usize) usize {
    const fallback = @max(@as(usize, 2), default_min_rows);
    const s_raw = raw orelse return fallback;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return fallback;
    const parsed = std.fmt.parseInt(usize, s, 10) catch return fallback;
    return @max(@as(usize, 2), parsed);
}

pub fn envMinRowsWithDefault(default_min_rows: usize) usize {
    const raw: ?[]const u8 = if (std.c.getenv("TF_AFD_PINGPONG_MIN_ROWS")) |p| std.mem.span(p) else null;
    return parseMinRows(raw, default_min_rows);
}

pub fn envMinRows() usize {
    return envMinRowsWithDefault(DEFAULT_PINGPONG_MIN_ROWS);
}

/// Partition `total_rows` across lane 0 and lane 1.
/// When disabled or below `min_rows`, all rows stay on lane 0 (serial path).
pub fn splitRows(total_rows: usize, min_rows: usize, enabled: bool) [2]LaneRange {
    if (!enabled or total_rows < @max(@as(usize, 2), min_rows)) {
        return .{
            .{ .lane = 0, .row0 = 0, .rows = total_rows },
            .{ .lane = 1, .row0 = total_rows, .rows = 0 },
        };
    }
    const half = total_rows / 2;
    const rem = total_rows - half;
    return .{
        .{ .lane = 0, .row0 = 0, .rows = half },
        .{ .lane = 1, .row0 = half, .rows = rem },
    };
}

/// Segment-boundary-aware partition for multi-slot batches (`C >= 2`), falling back to
/// balanced row split when there is only a single drafted segment (`B >= 2`).
pub fn splitSegments(seg_rows: []const usize, min_rows: usize, enabled: bool) [2]LaneRange {
    var total: usize = 0;
    for (seg_rows) |r| total += r;
    if (!enabled or total < @max(@as(usize, 2), min_rows)) {
        return splitRows(total, min_rows, false);
    }
    if (seg_rows.len < 2) {
        return splitRows(total, min_rows, true);
    }
    // Choose segment cut closest to half of total rows, keeping both lanes non-empty.
    const target = total / 2;
    var acc: usize = 0;
    var best_cut: usize = seg_rows[0];
    var best_diff: usize = std.math.maxInt(usize);
    for (seg_rows[0 .. seg_rows.len - 1]) |r| {
        acc += r;
        if (acc == 0 or acc >= total) continue;
        const diff = if (acc >= target) acc - target else target - acc;
        if (diff < best_diff) {
            best_diff = diff;
            best_cut = acc;
        }
    }
    if (best_cut == 0 or best_cut >= total) {
        return splitRows(total, min_rows, true);
    }
    return .{
        .{ .lane = 0, .row0 = 0, .rows = best_cut },
        .{ .lane = 1, .row0 = best_cut, .rows = total - best_cut },
    };
}

pub const StepSummary = struct {
    interleaved: bool = false,
    layers_run: usize = 0,
    rpcs_completed: usize = 0,
    overlap_transitions: usize = 0,
};

/// Generic two-lane pipeline state machine parameterized by the pending RPC token type.
pub fn TwoLanePipeline(comptime Pending: type) type {
    return struct {
        const Self = @This();

        const Slot = struct {
            state: LaneState = .idle,
            layer: usize = 0,
            pending: ?Pending = null,
        };

        lanes: [2]Slot = .{ .{}, .{} },
        enabled: bool = true,
        submitted_count: u64 = 0,
        completed_count: u64 = 0,
        interleaved_steps: u64 = 0,
        serial_steps: u64 = 0,
        overlap_transitions: u64 = 0,

        pub fn init(enabled: bool) Self {
            return .{ .enabled = enabled };
        }

        pub fn isIdle(self: *const Self, mb: u1) bool {
            return self.lanes[mb].state == .idle;
        }

        pub fn inFlightLayer(self: *const Self, mb: u1) ?usize {
            return if (self.lanes[mb].state == .rpc_in_flight) self.lanes[mb].layer else null;
        }

        /// Submit an async Mac MoE RPC on lane `mb`. Fails closed if `mb` is already in flight.
        pub fn submitLane(self: *Self, mb: u1, layer: usize, token: Pending) PipelineError!void {
            if (self.lanes[mb].state != .idle) return error.LaneAlreadyInFlight;
            self.lanes[mb] = .{
                .state = .rpc_in_flight,
                .layer = layer,
                .pending = token,
            };
            self.submitted_count += 1;
        }

        /// Await and retire the in-flight RPC on lane `mb`. Fails closed if `mb` is idle.
        pub fn awaitLane(self: *Self, mb: u1) PipelineError!Pending {
            if (self.lanes[mb].state != .rpc_in_flight) return error.LaneNotInFlight;
            const tok = self.lanes[mb].pending orelse return error.LaneNotInFlight;
            self.lanes[mb] = .{};
            self.completed_count += 1;
            return tok;
        }

        /// Verify neither lane has an unawaited RPC at step completion.
        pub fn assertAllIdle(self: *const Self) PipelineError!void {
            if (self.lanes[0].state != .idle or self.lanes[1].state != .idle) {
                return error.PipelineLeakInFlight;
            }
        }

        /// Clear both lanes after an error unwind.
        pub fn reset(self: *Self) void {
            self.lanes = .{ .{}, .{} };
        }

        /// True cross-layer two-lane ping-pong schedule across `layers[0..M]`:
        /// overlaps GPU attention + router of lane `mb^1` while Mac MoE executes for lane `mb`!
        ///
        /// `hooks` must provide:
        ///   - `fn gpuAttnRoute(h, layer: usize, lane: LaneRange) !void`
        ///   - `fn sendMoe(h, layer: usize, lane: LaneRange) !Pending`
        ///   - `fn gpuShared(h, layer: usize, lane: LaneRange) !void`
        ///   - `fn recvMoe(h, layer: usize, lane: LaneRange, tok: Pending) !void`
        ///   - `fn gpuCombinePost(h, layer: usize, lane: LaneRange) !void`
        pub fn stepInterleaved(
            self: *Self,
            layers: []const usize,
            lane_ranges: [2]LaneRange,
            hooks: anytype,
            stats_sink: ?*stats_http.GlobalStats,
        ) !StepSummary {
            if (layers.len == 0 or lane_ranges[0].isEmpty()) return .{};
            try self.assertAllIdle();
            errdefer self.reset();

            const use_two_lane = self.enabled and !lane_ranges[1].isEmpty();
            if (!use_two_lane) {
                var rpcs: usize = 0;
                for (layers) |layer| {
                    try hooks.gpuAttnRoute(layer, lane_ranges[0]);
                    const tok = try hooks.sendMoe(layer, lane_ranges[0]);
                    try self.submitLane(0, layer, tok);
                    try hooks.gpuShared(layer, lane_ranges[0]);
                    const done_tok = try self.awaitLane(0);
                    try hooks.recvMoe(layer, lane_ranges[0], done_tok);
                    try hooks.gpuCombinePost(layer, lane_ranges[0]);
                    rpcs += 1;
                }
                try self.assertAllIdle();
                self.serial_steps += 1;
                return .{
                    .interleaved = false,
                    .layers_run = layers.len,
                    .rpcs_completed = rpcs,
                    .overlap_transitions = 0,
                };
            }

            // Two-lane ping-pong prologue on first remote layer
            const l0 = layers[0];
            var rpcs: usize = 0;
            var overlaps: usize = 0;

            try hooks.gpuAttnRoute(l0, lane_ranges[0]);
            const tok0 = try hooks.sendMoe(l0, lane_ranges[0]);
            try self.submitLane(0, l0, tok0);

            // Overlap lane 0 shared expert + lane 1 GPU attention/router while Mac computes lane 0 MoE!
            try hooks.gpuShared(l0, lane_ranges[0]);
            try hooks.gpuAttnRoute(l0, lane_ranges[1]);
            overlaps += 1;

            const tok1 = try hooks.sendMoe(l0, lane_ranges[1]);
            try self.submitLane(1, l0, tok1);
            try hooks.gpuShared(l0, lane_ranges[1]);

            // Steady-state cross-layer interleave: recv(mb, l) -> combine(mb, l) -> attn_route(mb, l+1) -> send(mb, l+1)
            // while Mac simultaneously executes lane `mb^1`!
            var idx: usize = 0;
            while (idx + 1 < layers.len) : (idx += 1) {
                const cur_layer = layers[idx];
                const next_layer = layers[idx + 1];
                inline for ([_]u1{ 0, 1 }) |mb| {
                    const done_tok = try self.awaitLane(mb);
                    try hooks.recvMoe(cur_layer, lane_ranges[mb], done_tok);
                    rpcs += 1;
                    try hooks.gpuCombinePost(cur_layer, lane_ranges[mb]);
                    try hooks.gpuAttnRoute(next_layer, lane_ranges[mb]);
                    overlaps += 1;
                    const next_tok = try hooks.sendMoe(next_layer, lane_ranges[mb]);
                    try self.submitLane(mb, next_layer, next_tok);
                    try hooks.gpuShared(next_layer, lane_ranges[mb]);
                }
            }

            // Epilogue: drain both lanes on the last remote layer
            const l_last = layers[layers.len - 1];
            inline for ([_]u1{ 0, 1 }) |mb| {
                const done_tok = try self.awaitLane(mb);
                try hooks.recvMoe(l_last, lane_ranges[mb], done_tok);
                rpcs += 1;
                try hooks.gpuCombinePost(l_last, lane_ranges[mb]);
            }

            try self.assertAllIdle();
            self.interleaved_steps += 1;
            self.overlap_transitions += overlaps;
            if (stats_sink) |s| {
                _ = s.pingpong_calls.fetchAdd(1, .monotonic);
            }
            return .{
                .interleaved = true,
                .layers_run = layers.len,
                .rpcs_completed = rpcs,
                .overlap_transitions = overlaps,
            };
        }

        /// Single-layer two-lane pipelined MoE execution (used inside per-layer remote MoE hooks):
        /// overlaps lane 1 D2H prep + lane 0 shared expert behind lane 0 Mac RPC, and overlaps
        /// lane 0 H2D/combine + lane 1 shared expert behind lane 1 Mac RPC!
        ///
        /// `hooks` must provide:
        ///   - `fn gpuPrepLane(h, layer: usize, lane: LaneRange) !void`
        ///   - `fn sendMoe(h, layer: usize, lane: LaneRange) !Pending`
        ///   - `fn gpuShared(h, layer: usize, lane: LaneRange) !void`
        ///   - `fn recvMoe(h, layer: usize, lane: LaneRange, tok: Pending) !void`
        ///   - `fn gpuFinishLane(h, layer: usize, lane: LaneRange) !void`
        pub fn stepLayerTwoLane(
            self: *Self,
            layer: usize,
            lane_ranges: [2]LaneRange,
            hooks: anytype,
            stats_sink: ?*stats_http.GlobalStats,
        ) !StepSummary {
            if (lane_ranges[0].isEmpty()) return .{};
            try self.assertAllIdle();
            errdefer {
                // Drain any in-flight lane RPC so TCP sockets never stay desynced on mid-step error!
                // Prefer optional `drainMoe` hook when provided so aborted drains do not pollute stats.
                for (0..2) |li| {
                    if (self.lanes[li].state == .rpc_in_flight) {
                        if (self.lanes[li].pending) |tok| {
                            if (@hasDecl(@TypeOf(hooks.*), "drainMoe")) {
                                hooks.drainMoe(layer, lane_ranges[li], tok) catch {};
                            } else {
                                hooks.recvMoe(layer, lane_ranges[li], tok) catch {};
                            }
                        }
                    }
                }
                self.reset();
            }

            const use_two_lane = self.enabled and !lane_ranges[1].isEmpty();
            if (!use_two_lane) {
                try hooks.gpuPrepLane(layer, lane_ranges[0]);
                const tok0 = try hooks.sendMoe(layer, lane_ranges[0]);
                try self.submitLane(0, layer, tok0);
                try hooks.gpuShared(layer, lane_ranges[0]);
                const done0 = try self.awaitLane(0);
                try hooks.recvMoe(layer, lane_ranges[0], done0);
                try hooks.gpuFinishLane(layer, lane_ranges[0]);
                try self.assertAllIdle();
                self.serial_steps += 1;
                return .{
                    .interleaved = false,
                    .layers_run = 1,
                    .rpcs_completed = 1,
                    .overlap_transitions = 0,
                };
            }

            // Lane 0 preps & fires first so Mac starts computing immediately while GPU preps lane 1!
            try hooks.gpuPrepLane(layer, lane_ranges[0]);
            const tok0 = try hooks.sendMoe(layer, lane_ranges[0]);
            try self.submitLane(0, layer, tok0);

            // Overlap lane 1 D2H prep + lane 0 shared expert behind lane 0 Mac MoE RPC
            try hooks.gpuPrepLane(layer, lane_ranges[1]);
            const tok1 = try hooks.sendMoe(layer, lane_ranges[1]);
            try self.submitLane(1, layer, tok1);
            try hooks.gpuShared(layer, lane_ranges[0]);

            // Drain lane 0 while Mac executes lane 1, overlapping lane 0 H2D/finish + lane 1 shared!
            const done0 = try self.awaitLane(0);
            try hooks.recvMoe(layer, lane_ranges[0], done0);
            try hooks.gpuFinishLane(layer, lane_ranges[0]);
            try hooks.gpuShared(layer, lane_ranges[1]);

            const done1 = try self.awaitLane(1);
            try hooks.recvMoe(layer, lane_ranges[1], done1);
            try hooks.gpuFinishLane(layer, lane_ranges[1]);

            try self.assertAllIdle();
            self.interleaved_steps += 1;
            self.overlap_transitions += 2;
            if (stats_sink) |s| {
                _ = s.pingpong_calls.fetchAdd(1, .monotonic);
            }
            return .{
                .interleaved = true,
                .layers_run = 1,
                .rpcs_completed = 2,
                .overlap_transitions = 2,
            };
        }
    };
}

// ============================================================================
// Unit Tests (`zig test coordinators/common/afd_pipeline.zig`)
// ============================================================================

const TraceOp = enum {
    attn_route,
    send,
    shared,
    recv,
    combine,
    prep,
    finish,
};

const TraceEvent = struct {
    op: TraceOp,
    layer: usize,
    lane: u1,
    other_in_flight: bool,
};

test "TwoLanePipeline stepInterleaved verifies exact DS41 overlap ordering and zero races" {
    const MockTok = struct { layer: usize, lane: u1 };
    var pipe = TwoLanePipeline(MockTok).init(true);
    var st: stats_http.GlobalStats = .{};

    var trace_buf: [128]TraceEvent = undefined;
    var trace_len: usize = 0;

    const Hooks = struct {
        p: *TwoLanePipeline(MockTok),
        buf: *[128]TraceEvent,
        len: *usize,

        fn record(self: *@This(), op: TraceOp, layer: usize, lane: u1) void {
            const other: u1 = lane ^ 1;
            self.buf[self.len.*] = .{
                .op = op,
                .layer = layer,
                .lane = lane,
                .other_in_flight = !self.p.isIdle(other),
            };
            self.len.* += 1;
        }

        pub fn gpuAttnRoute(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.attn_route, layer, lane.lane);
        }
        pub fn sendMoe(self: *@This(), layer: usize, lane: LaneRange) !MockTok {
            self.record(.send, layer, lane.lane);
            return .{ .layer = layer, .lane = lane.lane };
        }
        pub fn gpuShared(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.shared, layer, lane.lane);
        }
        pub fn recvMoe(self: *@This(), layer: usize, lane: LaneRange, tok: MockTok) !void {
            try std.testing.expectEqual(layer, tok.layer);
            try std.testing.expectEqual(lane.lane, tok.lane);
            self.record(.recv, layer, lane.lane);
        }
        pub fn gpuCombinePost(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.combine, layer, lane.lane);
        }
    };

    var hooks: Hooks = .{ .p = &pipe, .buf = &trace_buf, .len = &trace_len };
    const layers = [_]usize{ 20, 21, 22 };
    const ranges = splitRows(8, 2, true);
    try std.testing.expectEqual(@as(usize, 4), ranges[0].rows);
    try std.testing.expectEqual(@as(usize, 4), ranges[1].rows);

    const summary = try pipe.stepInterleaved(&layers, ranges, &hooks, &st);
    try std.testing.expect(summary.interleaved);
    try std.testing.expectEqual(@as(usize, 3), summary.layers_run);
    try std.testing.expectEqual(@as(usize, 6), summary.rpcs_completed);
    try std.testing.expectEqual(@as(usize, 5), summary.overlap_transitions);
    try std.testing.expectEqual(@as(u64, 1), st.pingpong_calls.load(.acquire));
    try pipe.assertAllIdle();

    // Verify TRUE GPU-Attn(mb^1) / Mac-MoE(mb) overlap happened on every non-prologue attention!
    const evs = trace_buf[0..trace_len];
    var overlapped_attns: usize = 0;
    for (evs) |ev| {
        if (ev.op == .attn_route and ev.other_in_flight) overlapped_attns += 1;
    }
    // Prologue lane 1 + (2 steady-state layers * 2 lanes) = 5 overlapped GPU attention executions!
    try std.testing.expectEqual(@as(usize, 5), overlapped_attns);

    // Exact prologue sequence check:
    // attn(20,0) -> send(20,0) -> shared(20,0) -> attn(20,1)[lane0 in flight!] -> send(20,1) -> shared(20,1)
    try std.testing.expectEqual(TraceOp.attn_route, evs[0].op);
    try std.testing.expectEqual(@as(u1, 0), evs[0].lane);
    try std.testing.expectEqual(TraceOp.send, evs[1].op);
    try std.testing.expectEqual(TraceOp.shared, evs[2].op);
    try std.testing.expectEqual(TraceOp.attn_route, evs[3].op);
    try std.testing.expectEqual(@as(u1, 1), evs[3].lane);
    try std.testing.expect(evs[3].other_in_flight);
    try std.testing.expectEqual(TraceOp.send, evs[4].op);
    try std.testing.expectEqual(@as(u1, 1), evs[4].lane);
}

test "TwoLanePipeline enforces fail-closed lane race and leak guards" {
    var pipe = TwoLanePipeline(u32).init(true);

    // Double-submit on lane 0 fails closed with LaneAlreadyInFlight
    try pipe.submitLane(0, 10, 100);
    try std.testing.expectError(error.LaneAlreadyInFlight, pipe.submitLane(0, 11, 101));
    try std.testing.expectError(error.PipelineLeakInFlight, pipe.assertAllIdle());

    // Awaiting idle lane 1 fails closed with LaneNotInFlight
    try std.testing.expectError(error.LaneNotInFlight, pipe.awaitLane(1));

    // Lane 1 can be submitted concurrently while lane 0 is in flight
    try pipe.submitLane(1, 10, 200);
    try std.testing.expectEqual(@as(u32, 100), try pipe.awaitLane(0));
    try std.testing.expectEqual(@as(u32, 200), try pipe.awaitLane(1));
    try pipe.assertAllIdle();
}

test "TwoLanePipeline stepLayerTwoLane overlaps prep(1) behind rpc(0) and finish(0) behind rpc(1)" {
    var pipe = TwoLanePipeline(u32).init(true);
    var trace_buf: [32]TraceEvent = undefined;
    var trace_len: usize = 0;

    const Hooks = struct {
        p: *TwoLanePipeline(u32),
        buf: *[32]TraceEvent,
        len: *usize,

        fn record(self: *@This(), op: TraceOp, layer: usize, lane: u1) void {
            const other: u1 = lane ^ 1;
            self.buf[self.len.*] = .{
                .op = op,
                .layer = layer,
                .lane = lane,
                .other_in_flight = !self.p.isIdle(other),
            };
            self.len.* += 1;
        }

        pub fn gpuPrepLane(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.prep, layer, lane.lane);
        }
        pub fn sendMoe(self: *@This(), layer: usize, lane: LaneRange) !u32 {
            self.record(.send, layer, lane.lane);
            return @intCast(layer * 10 + lane.lane);
        }
        pub fn gpuShared(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.shared, layer, lane.lane);
        }
        pub fn recvMoe(self: *@This(), layer: usize, lane: LaneRange, tok: u32) !void {
            try std.testing.expectEqual(@as(u32, @intCast(layer * 10 + lane.lane)), tok);
            self.record(.recv, layer, lane.lane);
        }
        pub fn gpuFinishLane(self: *@This(), layer: usize, lane: LaneRange) !void {
            self.record(.finish, layer, lane.lane);
        }
    };

    var hooks: Hooks = .{ .p = &pipe, .buf = &trace_buf, .len = &trace_len };
    const ranges = splitSegments(&.{ 3, 2, 3 }, 2, true);
    try std.testing.expectEqual(@as(usize, 3), ranges[0].rows);
    try std.testing.expectEqual(@as(usize, 5), ranges[1].rows);
    const even_ranges = splitSegments(&.{ 2, 2, 4 }, 2, true);
    try std.testing.expectEqual(@as(usize, 4), even_ranges[0].rows);
    try std.testing.expectEqual(@as(usize, 4), even_ranges[1].rows);

    const summary = try pipe.stepLayerTwoLane(14, ranges, &hooks, null);
    try std.testing.expect(summary.interleaved);
    try std.testing.expectEqual(@as(usize, 2), summary.rpcs_completed);

    // Verify lane 1 prep ran while lane 0 was in flight, AND lane 0 finish ran while lane 1 was in flight!
    const evs = trace_buf[0..trace_len];
    var prep1_overlapped = false;
    var finish0_overlapped = false;
    for (evs) |ev| {
        if (ev.op == .prep and ev.lane == 1 and ev.other_in_flight) prep1_overlapped = true;
        if (ev.op == .finish and ev.lane == 0 and ev.other_in_flight) finish0_overlapped = true;
    }
    try std.testing.expect(prep1_overlapped);
    try std.testing.expect(finish0_overlapped);

    // Serial fallback when TF_AFD_PINGPONG disabled or worker lacks AFD_CAP_PINGPONG
    const cfg_no_cap: PipelineConfig = .{ .enabled = true, .min_rows = 2, .worker_cap_flags = afd_client.AFD_CAP_NONE };
    try std.testing.expect(!cfg_no_cap.canInterleave(8, false, false));
    const cfg_off: PipelineConfig = .{ .enabled = false, .min_rows = 2, .worker_cap_flags = afd_client.AFD_CAP_PINGPONG };
    try std.testing.expect(!cfg_off.canInterleave(8, false, false));
    const cfg_ok: PipelineConfig = .{ .enabled = true, .min_rows = 2, .worker_cap_flags = afd_client.AFD_CAP_PINGPONG };
    try std.testing.expect(cfg_ok.canInterleave(4, false, false));
    try std.testing.expect(!cfg_ok.canInterleave(1, false, false));
}

test "parseMinRows reconciles explicit family defaults and clamps values below 2" {
    try std.testing.expectEqual(@as(usize, 2), parseMinRows(null, DEFAULT_PINGPONG_MIN_ROWS));
    try std.testing.expectEqual(@as(usize, 16), parseMinRows(null, DEFAULT_AFD3_PINGPONG_MIN_ROWS));
    try std.testing.expectEqual(@as(usize, 64), parseMinRows(null, 64));
    try std.testing.expectEqual(@as(usize, 2), parseMinRows(null, 0));
    try std.testing.expectEqual(@as(usize, 16), parseMinRows("   ", 16));
    try std.testing.expectEqual(@as(usize, 16), parseMinRows("not-a-number", 16));
    try std.testing.expectEqual(@as(usize, 2), parseMinRows("1", 16));
    try std.testing.expectEqual(@as(usize, 8), parseMinRows(" 8 \n", 16));
    try std.testing.expectEqual(@as(usize, 32), parseMinRows("32", 2));
}
