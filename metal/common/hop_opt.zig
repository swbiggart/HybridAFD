// SPDX-License-Identifier: Apache-2.0
//! Shared H0/H2 Metal worker hop-latency instrumentation and host-side wait/recv
//! optimizations (Class E, 100% bit-identical, zero shader or CUDA changes):
//!   1. Lock-free per-phase hop timing counters exported via `AFD_OP_WORKER_INFO`.
//!   2. Bounded spin-then-block Metal completion wait (`waitCmdSpinThenBlock`).
//!   3. Adaptive `MSG_DONTWAIT` spin-recv with 24-byte `WireHdr + MoeReqMeta`
//!      coalescing and idle-safe pre-arm disarming (`ConnReader`).
const std = @import("std");
const builtin = @import("builtin");
const common_stats = @import("stats.zig");

const nowNs = common_stats.nowNs;

/// Submission order on one physical queue, under its submit mutex. A pair
/// A(l), B(l) is followed by A(l+1), and B(l), A(l+1) by B(l+1).
/// The lane that sends the latest reply need not have submitted last.
pub const DecodeOrder = struct {
    pub const Step = struct {
        lane: u32,
        layer: u32,
        rows: u32,
    };
    prior: ?Step = null,
    latest: ?Step = null,

    pub fn submitted(self: *DecodeOrder, step: Step) void {
        self.prior = self.latest;
        self.latest = step;
    }

    /// Return the *previous* command for the predicted lane. The caller
    /// checks its next layer and holds that arena until encoding finishes.
    pub fn predict(self: DecodeOrder, reply: Step, sibling_free: bool) ?Step {
        const a = self.prior orelse return null;
        const b = self.latest orelse return null;
        if (!std.meta.eql(reply, a) and !std.meta.eql(reply, b)) return null;
        if (a.lane == b.lane) {
            if (b.lane != 0 or b.rows != a.rows or b.layer != a.layer + 1) return null;
            return b;
        }
        if (b.layer != a.layer + a.lane) return null;
        if (a.lane != reply.lane and !sibling_free) return null;
        return a;
    }
};

test "single queue predicts the next submission despite out of order replies" {
    var order: DecodeOrder = .{};
    for (0..112) |i| {
        const lane: u32 = @intCast(i & 1);
        const step = DecodeOrder.Step{ .lane = lane, .layer = @intCast(8 + i / 2), .rows = 2 + lane };
        order.submitted(step);
        if (i == 0) {
            try std.testing.expect(order.predict(step, true) == null);
            continue;
        }
        // Serialized A then B. Never wait for an arena already in use.
        try std.testing.expect(order.predict(step, false) == null);
        const p = order.predict(step, true).?;
        try std.testing.expectEqual(lane ^ 1, p.lane);
        try std.testing.expectEqual(2 + p.lane, p.rows);
        try std.testing.expectEqual(8 + (i + 1) / 2, p.layer + 1);
        // A replied after B submitted. The caller still owns A.
        try std.testing.expectEqual(p, order.predict(order.prior.?, false).?);
    }
    order = .{};
    const one = DecodeOrder.Step{ .lane = 0, .layer = 10, .rows = 3 };
    order.submitted(one);
    var two = one;
    two.layer += 1;
    order.submitted(two);
    try std.testing.expectEqual(two, order.predict(two, false).?);
    var gap = two;
    gap.layer += 2;
    order.submitted(gap);
    try std.testing.expect(order.predict(gap, true) == null);
    try std.testing.expect(order.predict(one, true) == null);
    var changed = gap;
    changed.layer += 1;
    changed.rows = 1;
    order.submitted(changed);
    try std.testing.expect(order.predict(changed, true) == null);
    changed.lane = 1;
    changed.layer += 1;
    order.submitted(changed);
    try std.testing.expect(order.predict(changed, true) == null);
}

/// A normalized direct decode uses four indirect dispatches. Store all dimensions
/// together so a miss cancels the two normalization passes as well as both
/// matrix products. Each lane owns its buffer until completion, even when
/// the two lanes share a command queue.
pub const NormalizedDispatch = struct {
    rows: u32,
    partial: bool,
    up: u32,
    down: u32,
    slots: u32,
    combine: u32,

    pub fn matches(self: NormalizedDispatch, rows: u32, partial: bool) bool {
        return self.rows == rows and self.partial == partial;
    }

    pub fn issue(self: NormalizedDispatch, ctrl: anytype) void {
        ctrl.ind_gu = .{ self.up, self.slots, 1 };
        ctrl.ind_dc = .{ self.down, self.slots, 1 };
        ctrl.ind_norm = .{ 1, self.slots, 1 };
        ctrl.ind_comb = .{ self.combine, self.rows, 1 };
    }

    pub fn cancel(ctrl: anytype) void {
        ctrl.ind_gu = .{ 0, 0, 0 };
        ctrl.ind_dc = .{ 0, 0, 0 };
        ctrl.ind_norm = .{ 0, 0, 0 };
        ctrl.ind_comb = .{ 0, 0, 0 };
    }
};

test "Normalized prearm requires the predicted width and output type and cancels every dispatch" {
    const Grid = [3]u32;
    const Ctrl = struct { ind_gu: Grid, ind_dc: Grid, ind_norm: Grid, ind_comb: Grid };
    for (1..5) |i| {
        const rows: u32 = @intCast(i);
        for ([_]bool{ true, false }) |partial| {
            const plan = NormalizedDispatch{ .rows = rows, .partial = partial, .up = 512, .down = 1024, .slots = rows * 8, .combine = 32 };
            for (0..17) |n| {
                try std.testing.expectEqual(n == i, plan.matches(@intCast(n), partial));
                try std.testing.expect(!plan.matches(@intCast(n), !partial));
            }
            var ctrl: Ctrl = undefined;
            plan.issue(&ctrl);
            try std.testing.expectEqual(Grid{ 512, 8 * rows, 1 }, ctrl.ind_gu);
            try std.testing.expectEqual(Grid{ 1024, 8 * rows, 1 }, ctrl.ind_dc);
            try std.testing.expectEqual(Grid{ 1, 8 * rows, 1 }, ctrl.ind_norm);
            try std.testing.expectEqual(Grid{ 32, rows, 1 }, ctrl.ind_comb);
            NormalizedDispatch.cancel(&ctrl);
            try std.testing.expectEqual(std.mem.zeroes(Ctrl), ctrl);
        }
    }
}

/// At boot, a Metal 4 command needs to bind inline constants at least once
/// per physical slot. A gated command can consume a slot without doing so.
/// Walk in submission order up to the last missing page, including wraparound.
pub const ConstantPageWarmup = struct {
    missing: usize = 0,
    commands: usize = 0,

    pub fn plan(queue: anytype) ConstantPageWarmup {
        var result = ConstantPageWarmup{};
        for (0..queue.slots.len) |i| {
            const slot = &queue.slots[(queue.next + i) % queue.slots.len];
            if (slot.pages[0] == null) {
                result.missing += 1;
                result.commands = i + 1;
            }
        }
        return result;
    }
};

test "constant page warmup covers holes and short queues within one rotation" {
    const Slot = struct { pages: [1]?u8 = .{null} };
    const Queue = struct { next: usize, slots: [64]Slot = @splat(.{}) };
    // Five ordinary commands per layer and a buffer-only rehearsal per arena.
    // With one queue a second arena can wrap without filling the first hole.
    for ([_]usize{ 1, 2 }) |queues| {
        for (1..20) |layers| {
            for (0..64) |start| {
                var rings = [2]Queue{ .{ .next = start }, .{ .next = start } };
                for (0..2) |arena| {
                    const q = &rings[arena % queues];
                    for (0..5 * layers) |_| {
                        q.slots[q.next].pages[0] = 1;
                        q.next = (q.next + 1) % q.slots.len;
                    }
                    q.next = (q.next + 1) % q.slots.len;
                }
                for (rings[0..queues]) |*q| {
                    const p = ConstantPageWarmup.plan(q);
                    if (queues == 1 and (layers == 7 or layers == 8))
                        try std.testing.expectEqual(@as(usize, 1), p.missing);
                    if (layers >= 13) try std.testing.expectEqual(@as(usize, 0), p.commands);
                    try std.testing.expect(p.commands <= q.slots.len);
                    for (0..p.commands) |i| {
                        if (i + 1 == p.commands) try std.testing.expect(q.slots[q.next].pages[0] == null);
                        q.slots[q.next].pages[0] = 1;
                        q.next = (q.next + 1) % q.slots.len;
                    }
                    for (&q.slots) |*slot| try std.testing.expect(slot.pages[0] != null);
                    try std.testing.expectEqual(ConstantPageWarmup{}, ConstantPageWarmup.plan(q));
                }
            }
        }
    }
}

const c_net = struct {
    pub const MSG_DONTWAIT: c_int = if (builtin.os.tag == .macos) 0x80 else 0x40;
    pub const POLLIN: i16 = 0x0001;

    pub const PollFd = extern struct {
        fd: c_int,
        events: i16,
        revents: i16,
    };

    extern "c" fn readv(fd: c_int, iov: [*]const std.posix.iovec, iovcnt: c_int) isize;
    extern "c" fn poll(fds: [*]PollFd, nfds: c_uint, timeout_ms: c_int) c_int;
};

/// Atomic per-phase worker hop counters (H0 telemetry + H2 hit/miss observability).
pub const HopTimingStats = struct {
    decode_hops: std.atomic.Value(u64) = .init(0),
    recv_hdr_ns: std.atomic.Value(u64) = .init(0),
    recv_body_ns: std.atomic.Value(u64) = .init(0),
    encode_ns: std.atomic.Value(u64) = .init(0),
    wait_ns: std.atomic.Value(u64) = .init(0),
    send_ns: std.atomic.Value(u64) = .init(0),
    spin_wait_hits: std.atomic.Value(u64) = .init(0),
    spin_wait_fallbacks: std.atomic.Value(u64) = .init(0),
    spin_recv_hits: std.atomic.Value(u64) = .init(0),
    coalesced_hdr_meta_hits: std.atomic.Value(u64) = .init(0),
    prearm_hits: std.atomic.Value(u64) = .init(0),
    prearm_misses: std.atomic.Value(u64) = .init(0),
    prearm_disarms: std.atomic.Value(u64) = .init(0),
    queue_wait_samples: std.atomic.Value(u64) = .init(0),
    queue_wait_ns: std.atomic.Value(u64) = .init(0),
    inflight_rpc_samples: std.atomic.Value(u64) = .init(0),
    inflight_rpc_sum: std.atomic.Value(u64) = .init(0),
    max_inflight_rpcs: std.atomic.Value(u64) = .init(0),
    rdma_hops: std.atomic.Value(u64) = .init(0),
    rdma_rtt_us_sum: std.atomic.Value(u64) = .init(0),

    pub const Snapshot = struct {
        decode_hops: u64,
        recv_hdr_avg_us: f64,
        recv_body_avg_us: f64,
        encode_avg_us: f64,
        wait_avg_us: f64,
        send_avg_us: f64,
        spin_wait_hits: u64,
        spin_wait_fallbacks: u64,
        spin_recv_hits: u64,
        coalesced_hdr_meta_hits: u64,
        prearm_hits: u64,
        prearm_misses: u64,
        prearm_disarms: u64,
        avg_queue_wait_us: ?f64,
        avg_inflight_rpcs: ?f64,
        max_inflight_rpcs: u64,
        rdma_hops: u64,
        rdma_rtt_us: ?f64,
    };

    pub fn recordDecodeHop(
        self: *HopTimingStats,
        recv_hdr: u64,
        recv_body: u64,
        encode: u64,
        wait: u64,
        send: u64,
    ) void {
        _ = self.decode_hops.fetchAdd(1, .monotonic);
        _ = self.recv_hdr_ns.fetchAdd(recv_hdr, .monotonic);
        _ = self.recv_body_ns.fetchAdd(recv_body, .monotonic);
        _ = self.encode_ns.fetchAdd(encode, .monotonic);
        _ = self.wait_ns.fetchAdd(wait, .monotonic);
        _ = self.send_ns.fetchAdd(send, .monotonic);
    }

    pub fn recordQueueWait(self: *HopTimingStats, wait_ns: u64, gpu_exec_us: u32) void {
        const gpu_ns = @as(u64, gpu_exec_us) * 1000;
        _ = self.queue_wait_samples.fetchAdd(1, .monotonic);
        _ = self.queue_wait_ns.fetchAdd(wait_ns -| gpu_ns, .monotonic);
    }

    pub fn recordInflight(self: *HopTimingStats, depth: u32) void {
        _ = self.inflight_rpc_samples.fetchAdd(1, .monotonic);
        _ = self.inflight_rpc_sum.fetchAdd(depth, .monotonic);
        _ = self.max_inflight_rpcs.fetchMax(depth, .monotonic);
    }

    pub fn recordRdmaRtt(self: *HopTimingStats, rtt_us: u32) void {
        _ = self.rdma_hops.fetchAdd(1, .monotonic);
        _ = self.rdma_rtt_us_sum.fetchAdd(rtt_us, .monotonic);
    }

    pub fn reset(self: *HopTimingStats) void {
        self.decode_hops.store(0, .monotonic);
        self.recv_hdr_ns.store(0, .monotonic);
        self.recv_body_ns.store(0, .monotonic);
        self.encode_ns.store(0, .monotonic);
        self.wait_ns.store(0, .monotonic);
        self.send_ns.store(0, .monotonic);
        self.spin_wait_hits.store(0, .monotonic);
        self.spin_wait_fallbacks.store(0, .monotonic);
        self.spin_recv_hits.store(0, .monotonic);
        self.coalesced_hdr_meta_hits.store(0, .monotonic);
        self.prearm_hits.store(0, .monotonic);
        self.prearm_misses.store(0, .monotonic);
        self.prearm_disarms.store(0, .monotonic);
        self.queue_wait_samples.store(0, .monotonic);
        self.queue_wait_ns.store(0, .monotonic);
        self.inflight_rpc_samples.store(0, .monotonic);
        self.inflight_rpc_sum.store(0, .monotonic);
        self.max_inflight_rpcs.store(0, .monotonic);
        self.rdma_hops.store(0, .monotonic);
        self.rdma_rtt_us_sum.store(0, .monotonic);
    }

    pub fn snapshot(self: *const HopTimingStats) Snapshot {
        const hops = self.decode_hops.load(.monotonic);
        const denom: f64 = if (hops > 0) @as(f64, @floatFromInt(hops)) * 1000.0 else 1.0;
        const q_samples = self.queue_wait_samples.load(.monotonic);
        const in_samples = self.inflight_rpc_samples.load(.monotonic);
        const r_hops = self.rdma_hops.load(.monotonic);
        return .{
            .decode_hops = hops,
            .recv_hdr_avg_us = if (hops > 0) @as(f64, @floatFromInt(self.recv_hdr_ns.load(.monotonic))) / denom else 0.0,
            .recv_body_avg_us = if (hops > 0) @as(f64, @floatFromInt(self.recv_body_ns.load(.monotonic))) / denom else 0.0,
            .encode_avg_us = if (hops > 0) @as(f64, @floatFromInt(self.encode_ns.load(.monotonic))) / denom else 0.0,
            .wait_avg_us = if (hops > 0) @as(f64, @floatFromInt(self.wait_ns.load(.monotonic))) / denom else 0.0,
            .send_avg_us = if (hops > 0) @as(f64, @floatFromInt(self.send_ns.load(.monotonic))) / denom else 0.0,
            .spin_wait_hits = self.spin_wait_hits.load(.monotonic),
            .spin_wait_fallbacks = self.spin_wait_fallbacks.load(.monotonic),
            .spin_recv_hits = self.spin_recv_hits.load(.monotonic),
            .coalesced_hdr_meta_hits = self.coalesced_hdr_meta_hits.load(.monotonic),
            .prearm_hits = self.prearm_hits.load(.monotonic),
            .prearm_misses = self.prearm_misses.load(.monotonic),
            .prearm_disarms = self.prearm_disarms.load(.monotonic),
            .avg_queue_wait_us = if (q_samples > 0)
                @as(f64, @floatFromInt(self.queue_wait_ns.load(.monotonic))) / (@as(f64, @floatFromInt(q_samples)) * 1000.0)
            else
                null,
            .avg_inflight_rpcs = if (in_samples > 0)
                @as(f64, @floatFromInt(self.inflight_rpc_sum.load(.monotonic))) / @as(f64, @floatFromInt(in_samples))
            else
                null,
            .max_inflight_rpcs = self.max_inflight_rpcs.load(.monotonic),
            .rdma_hops = r_hops,
            .rdma_rtt_us = if (r_hops > 0)
                @as(f64, @floatFromInt(self.rdma_rtt_us_sum.load(.monotonic))) / @as(f64, @floatFromInt(r_hops))
            else
                null,
        };
    }

    fn fmtOptF64(buf: []u8, val: ?f64) []const u8 {
        const v = val orelse return "null";
        return std.fmt.bufPrint(buf, "{d:.2}", .{v}) catch "null";
    }

    pub fn formatJsonFragment(self: *const HopTimingStats, out: []u8) []const u8 {
        const s = self.snapshot();
        var qw_buf: [32]u8 = undefined;
        var inf_buf: [32]u8 = undefined;
        var rdma_buf: [32]u8 = undefined;
        return std.fmt.bufPrint(
            out,
            ",\"hop_timing\":{{\"decode_hops\":{d},\"recv_hdr_avg_us\":{d:.2},\"recv_body_avg_us\":{d:.2},\"encode_avg_us\":{d:.2},\"wait_avg_us\":{d:.2},\"send_avg_us\":{d:.2},\"spin_wait_hits\":{d},\"spin_wait_fallbacks\":{d},\"spin_recv_hits\":{d},\"coalesced_hdr_meta_hits\":{d},\"prearm_hits\":{d},\"prearm_misses\":{d},\"prearm_disarms\":{d},\"avg_queue_wait_us\":{s},\"avg_inflight_rpcs\":{s},\"max_inflight_rpcs\":{d},\"rdma_hops\":{d},\"rdma_rtt_us\":{s}}}",
            .{
                s.decode_hops,
                s.recv_hdr_avg_us,
                s.recv_body_avg_us,
                s.encode_avg_us,
                s.wait_avg_us,
                s.send_avg_us,
                s.spin_wait_hits,
                s.spin_wait_fallbacks,
                s.spin_recv_hits,
                s.coalesced_hdr_meta_hits,
                s.prearm_hits,
                s.prearm_misses,
                s.prearm_disarms,
                fmtOptF64(&qw_buf, s.avg_queue_wait_us),
                fmtOptF64(&inf_buf, s.avg_inflight_rpcs),
                s.max_inflight_rpcs,
                s.rdma_hops,
                fmtOptF64(&rdma_buf, s.rdma_rtt_us),
            },
        ) catch "";
    }
};

/// Bounded spin-then-block wait for any Metal CommandBuffer duck-typed with
/// `.status()` returning an enum containing `.completed` / `.@"error"` and `.wait()`.
/// Always finishes with `cmd.wait()` (immediate no-op on `signaledValue >= v` plus
/// safe retired-buffer drain in Metal 4). Returns elapsed nanoseconds spent waiting.
pub fn waitCmdSpinThenBlock(cmd: anytype, spin_budget_us: u32, stats: ?*HopTimingStats) u64 {
    const t0 = nowNs();
    if (spin_budget_us > 0) {
        const deadline = t0 + @as(u64, spin_budget_us) * 1000;
        var spins: u32 = 0;
        while (true) {
            const st = cmd.status();
            if (st == .completed or st == .@"error") {
                if (stats) |s| _ = s.spin_wait_hits.fetchAdd(1, .monotonic);
                cmd.wait();
                return nowNs() -| t0;
            }
            spins +%= 1;
            if ((spins & 63) == 0 and nowNs() >= deadline) {
                if (stats) |s| _ = s.spin_wait_fallbacks.fetchAdd(1, .monotonic);
                break;
            }
            std.atomic.spinLoopHint();
        }
    }
    cmd.wait();
    return nowNs() -| t0;
}

/// Finish a single-command clock guard (positive-period idle ticks and boot warmup).
pub fn finishClockGuard(cmd: anytype, period_us: u32) void {
    if (period_us == 0) {
        _ = waitCmdSpinThenBlock(cmd, 250, null);
    } else {
        cmd.wait();
    }
}

/// Under an explicit no-gap, no-sleep guard, a scheduler yield on every
/// poll can miss the short gap between decode RPCs. Poll once per busy
/// interval, then yield as usual during long requests. A second RPC that
/// starts before we observe the gap does not renew the spin budget.
pub const ClockGuardPoll = struct {
    deadline_ns: ?u64 = null,

    pub fn busy(self: *ClockGuardPoll, now: u64, budget_us: u32) bool {
        if (self.deadline_ns == null) {
            self.deadline_ns = now +| @as(u64, @min(budget_us, 600)) * 1000;
        }
        return now < self.deadline_ns.?;
    }

    pub fn idle(self: *ClockGuardPoll) void {
        self.deadline_ns = null;
    }
};

pub const ClockGuardDefaults = struct {
    groups: u32,
    iters: u32,
    period_us: u32,
};

/// Select chip-appropriate default keep-hot parameters so every Apple Silicon
/// tier targets a ~100 us pulse: dual-die Ultra GPUs need two-deep zero-period
/// 1024x1024 bursts (~97 us, >90% duty) to hold P13 across ~15-20 ms host gaps,
/// while smaller Pro/Max GPUs already achieve ~104-116 us pulses and full clock
/// retention with 512x512 at 50 us period without head-of-line RPC queueing.
pub fn defaultClockGuard(chip_slug: []const u8) ClockGuardDefaults {
    if (std.mem.indexOf(u8, chip_slug, "_ultra") != null) {
        return .{ .groups = 1024, .iters = 1024, .period_us = 0 };
    }
    return .{ .groups = 512, .iters = 512, .period_us = 50 };
}

test "defaultClockGuard scales keep-hot defaults to Ultra vs non-Ultra chips" {
    try std.testing.expectEqual(ClockGuardDefaults{ .groups = 1024, .iters = 1024, .period_us = 0 }, defaultClockGuard("apple_m5_ultra"));
    try std.testing.expectEqual(ClockGuardDefaults{ .groups = 1024, .iters = 1024, .period_us = 0 }, defaultClockGuard("apple_m3_ultra"));
    try std.testing.expectEqual(ClockGuardDefaults{ .groups = 512, .iters = 512, .period_us = 50 }, defaultClockGuard("apple_m5_max"));
    try std.testing.expectEqual(ClockGuardDefaults{ .groups = 512, .iters = 512, .period_us = 50 }, defaultClockGuard("apple_m4_pro"));
    try std.testing.expectEqual(ClockGuardDefaults{ .groups = 512, .iters = 512, .period_us = 50 }, defaultClockGuard(""));
}

/// Maintain at most two in-flight keep-hot command buffers while `shouldContinue(ctx)`
/// holds (zero-period mode). Pipelining eliminates the ~170 us host wait bubble between
/// serial command buffers so small (~97 us on M5 Ultra) dispatches sustain >90% GPU duty
/// during idle gaps. Immediately stops submitting and drains the remaining command buffer
/// on RPC arrival, stop, window expiry, or GPU error. Returns false if any retire failed.
pub fn runClockGuardPipeline(
    comptime Cmd: type,
    ctx: anytype,
    comptime submitFn: fn (@TypeOf(ctx)) Cmd,
    comptime retireFn: fn (@TypeOf(ctx), Cmd) bool,
    comptime shouldContinueFn: fn (@TypeOf(ctx)) bool,
) bool {
    var prev = submitFn(ctx);
    var all_ok = true;
    while (shouldContinueFn(ctx)) {
        const next = submitFn(ctx);
        const ok = retireFn(ctx, prev);
        prev = next;
        if (!ok) {
            all_ok = false;
            break;
        }
    }
    if (!retireFn(ctx, prev)) all_ok = false;
    return all_ok;
}

test "clock guard pipeline keeps at most two commands in flight and drains in FIFO order" {
    const Mock = struct {
        in_flight: usize = 0,
        max_in_flight: usize = 0,
        submitted: usize = 0,
        retired: usize = 0,
        fifo_ok: bool = true,
        allow_steps: usize = 4,
        fail_on_retire: ?usize = null,

        fn submit(self: *@This()) usize {
            self.submitted += 1;
            self.in_flight += 1;
            if (self.in_flight > self.max_in_flight) self.max_in_flight = self.in_flight;
            return self.submitted;
        }

        fn retire(self: *@This(), id: usize) bool {
            self.in_flight -= 1;
            self.retired += 1;
            if (id != self.retired) self.fifo_ok = false;
            return if (self.fail_on_retire) |bad| id != bad else true;
        }

        fn shouldContinue(self: *@This()) bool {
            if (self.allow_steps == 0) return false;
            self.allow_steps -= 1;
            return true;
        }
    };

    // Normal idle burst: 1 initial + 4 pipelined = 5 submitted, max 2 in flight, strict FIFO.
    var m = Mock{ .allow_steps = 4 };
    try std.testing.expect(runClockGuardPipeline(usize, &m, Mock.submit, Mock.retire, Mock.shouldContinue));
    try std.testing.expectEqual(@as(usize, 5), m.submitted);
    try std.testing.expectEqual(@as(usize, 5), m.retired);
    try std.testing.expectEqual(@as(usize, 0), m.in_flight);
    try std.testing.expectEqual(@as(usize, 2), m.max_in_flight);
    try std.testing.expect(m.fifo_ok);

    // Immediate RPC arrival before second submit: 1 submitted, drained cleanly.
    var m0 = Mock{ .allow_steps = 0 };
    try std.testing.expect(runClockGuardPipeline(usize, &m0, Mock.submit, Mock.retire, Mock.shouldContinue));
    try std.testing.expectEqual(@as(usize, 1), m0.submitted);
    try std.testing.expectEqual(@as(usize, 1), m0.retired);
    try std.testing.expectEqual(@as(usize, 0), m0.in_flight);
    try std.testing.expectEqual(@as(usize, 1), m0.max_in_flight);
    try std.testing.expect(m0.fifo_ok);

    // GPU error on command #2 stops submitting, drains command #3, and reports failure.
    var merr = Mock{ .allow_steps = 10, .fail_on_retire = 2 };
    try std.testing.expect(!runClockGuardPipeline(usize, &merr, Mock.submit, Mock.retire, Mock.shouldContinue));
    try std.testing.expectEqual(@as(usize, 3), merr.submitted);
    try std.testing.expectEqual(@as(usize, 3), merr.retired);
    try std.testing.expectEqual(@as(usize, 0), merr.in_flight);
    try std.testing.expectEqual(@as(usize, 2), merr.max_in_flight);
    try std.testing.expect(merr.fifo_ok);

    // Failing final retire also reports failure.
    var mlast = Mock{ .allow_steps = 0, .fail_on_retire = 1 };
    try std.testing.expect(!runClockGuardPipeline(usize, &mlast, Mock.submit, Mock.retire, Mock.shouldContinue));
    try std.testing.expectEqual(@as(usize, 1), mlast.retired);
    try std.testing.expect(mlast.fifo_ok);
}

test "clock guard bounds active polling across consecutive RPCs" {
    var poll = ClockGuardPoll{};
    try std.testing.expect(!poll.busy(100, 0));
    poll.idle();
    try std.testing.expect(poll.busy(200, 1));
    try std.testing.expect(poll.busy(1199, 1));
    try std.testing.expect(!poll.busy(1200, 1));
    try std.testing.expect(!poll.busy(1201, 600));
    poll.idle();
    try std.testing.expect(poll.busy(2000, 5000));
    try std.testing.expect(!poll.busy(602000, 5000));
}

/// Per-connection buffered socket reader that coalesces `WireHdr` (16B) + `MoeReqMeta` (8B)
/// into a single `recv()` syscall, performs bounded `MSG_DONTWAIT` adaptive spin-recv during
/// an active decode window, and automatically disarms pre-armed GPU command buffers on idle.
pub const ConnReader = struct {
    fd: c_int,
    buf: [24]u8 = undefined,
    pos: usize = 0,
    len: usize = 0,

    pub fn init(fd: c_int) ConnReader {
        return .{ .fd = fd };
    }

    pub fn bufferedLen(self: *const ConnReader) usize {
        return self.len - self.pos;
    }

    fn takeBuffered(self: *ConnReader, dst: []u8) usize {
        const avail = self.len - self.pos;
        if (avail == 0 or dst.len == 0) return 0;
        const n = @min(avail, dst.len);
        @memcpy(dst[0..n], self.buf[self.pos .. self.pos + n]);
        self.pos += n;
        if (self.pos == self.len) {
            self.pos = 0;
            self.len = 0;
        }
        return n;
    }

    /// Receive a 16-byte wire header while opportunistically prefetching up to 8 more bytes
    /// (coalescing `MoeReqMeta` into the same syscall on `AFD_OP_MOE_REQ`).
    /// When `authed` and `nowNs() - last_rpc_ns <= active_window_ns`, performs bounded
    /// `MSG_DONTWAIT` spinning for up to `spin_recv_us` microseconds before blocking.
    /// If `disarm_ctx` reports an active pre-armed GPU command buffer, uses `poll(5 ms)`
    /// before blocking so an idle link always disarms within 5 ms.
    pub fn recvHdrAdaptive(
        self: *ConnReader,
        dst: []u8,
        authed: bool,
        auth_deadline_ns: ?u64,
        stop: *const std.atomic.Value(bool),
        last_rpc_ns: u64,
        spin_recv_us: u32,
        active_window_ns: u64,
        stats: ?*HopTimingStats,
        disarm_ctx: anytype,
    ) !void {
        std.debug.assert(dst.len <= self.buf.len);
        var off = self.takeBuffered(dst);
        if (off == dst.len) return;

        // Compact remaining bytes (none here since takeBuffered emptied buf when off < dst.len)
        self.pos = 0;
        self.len = 0;

        // First attempt: if in active decode window, try bounded MSG_DONTWAIT spin-recv into self.buf
        const t_start = nowNs();
        const in_active_window = authed and spin_recv_us > 0 and last_rpc_ns > 0 and (t_start -| last_rpc_ns) <= active_window_ns;
        if (in_active_window) {
            const spin_deadline = t_start + @as(u64, spin_recv_us) * 1000;
            var iter: u32 = 0;
            while (off < dst.len) {
                const want_total = if (off == 0) self.buf.len else (dst.len - off);
                const target_ptr: [*]u8 = if (off == 0) @ptrCast(&self.buf) else (dst.ptr + off);
                const n = std.c.recv(self.fd, target_ptr, want_total, c_net.MSG_DONTWAIT);
                if (n > 0) {
                    const got: usize = @intCast(n);
                    if (off == 0) {
                        const take = @min(got, dst.len);
                        @memcpy(dst[0..take], self.buf[0..take]);
                        off = take;
                        if (got > dst.len) {
                            self.pos = dst.len;
                            self.len = got;
                        }
                    } else {
                        off += got;
                    }
                    if (off == dst.len) {
                        if (stats) |s| _ = s.spin_recv_hits.fetchAdd(1, .monotonic);
                        return;
                    }
                    continue;
                }
                if (n == 0) return error.SocketClosed;
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR)) continue;
                if (err == @backingInt(std.c.E.AGAIN)) {
                    iter +%= 1;
                    if ((iter & 31) == 0 and nowNs() >= spin_deadline) break;
                    inline for (0..8) |_| std.atomic.spinLoopHint();
                    continue;
                }
                return error.SocketReadFailed;
            }
        }

        // Blocking fallback (with 5 ms poll disarm guard if any GPU command buffer is pre-armed)
        while (off < dst.len) {
            if (!authed) {
                if (auth_deadline_ns) |dl| {
                    if (nowNs() >= dl) return error.AuthDeadlineExceeded;
                }
            }
            if (authed and off == 0 and @TypeOf(disarm_ctx) != @TypeOf(null)) {
                if (disarm_ctx.hasArmed()) {
                    var pfd: [1]c_net.PollFd = .{.{ .fd = self.fd, .events = c_net.POLLIN, .revents = 0 }};
                    const pr = c_net.poll(&pfd, 1, 5);
                    if (pr == 0) {
                        disarm_ctx.disarmStale(5_000_000);
                        if (stop.load(.acquire)) return error.SocketClosed;
                        continue;
                    }
                    if (pr < 0) {
                        if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                        disarm_ctx.disarmStale(5_000_000);
                        return error.SocketReadFailed;
                    }
                }
            }
            const want_total = if (off == 0) self.buf.len else (dst.len - off);
            const target_ptr: [*]u8 = if (off == 0) @ptrCast(&self.buf) else (dst.ptr + off);
            const n = std.c.recv(self.fd, target_ptr, want_total, 0);
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR)) continue;
                if (authed and off == 0 and err == @backingInt(std.c.E.AGAIN) and !stop.load(.acquire)) continue;
                return error.SocketReadFailed;
            }
            if (n == 0) return error.SocketClosed;
            const got: usize = @intCast(n);
            if (off == 0) {
                const take = @min(got, dst.len);
                @memcpy(dst[0..take], self.buf[0..take]);
                off = take;
                if (got > dst.len) {
                    self.pos = dst.len;
                    self.len = got;
                }
            } else {
                off += got;
            }
        }
    }

    /// Receive exactly `dst.len` bytes, consuming any coalesced prefetch bytes first.
    /// Returns true if the entire `dst` was satisfied from the coalesced prefetch buffer (0 syscalls).
    pub fn recvExact(self: *ConnReader, dst: []u8) !bool {
        var off = self.takeBuffered(dst);
        if (off == dst.len) return true;
        while (off < dst.len) {
            const n = std.c.recv(self.fd, dst.ptr + off, dst.len - off, 0);
            if (n < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.SocketReadFailed;
            }
            if (n == 0) return error.SocketClosed;
            off += @intCast(n);
        }
        return false;
    }

    pub fn recvExactDeadline(self: *ConnReader, dst: []u8, deadline_ns: ?u64) !void {
        var off = self.takeBuffered(dst);
        while (off < dst.len) {
            if (deadline_ns) |dl| {
                if (nowNs() >= dl) return error.AuthDeadlineExceeded;
            }
            const n = std.c.recv(self.fd, dst.ptr + off, dst.len - off, 0);
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR)) continue;
                return error.SocketReadFailed;
            }
            if (n == 0) return error.SocketClosed;
            off += @intCast(n);
        }
    }

    pub fn readv3All(self: *ConnReader, a: []u8, b: []u8, c_slice: []u8) !void {
        const a_used = self.takeBuffered(a);
        const b_used = self.takeBuffered(b);
        const c_used = self.takeBuffered(c_slice);
        var iov: [3]std.posix.iovec = .{
            .{ .base = a.ptr + a_used, .len = a.len - a_used },
            .{ .base = b.ptr + b_used, .len = b.len - b_used },
            .{ .base = c_slice.ptr + c_used, .len = c_slice.len - c_used },
        };
        var idx: usize = 0;
        while (idx < 3) {
            while (idx < 3 and iov[idx].len == 0) : (idx += 1) {}
            if (idx >= 3) break;
            const n = c_net.readv(self.fd, @ptrCast(&iov[idx]), @intCast(3 - idx));
            if (n < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                return error.SocketReadFailed;
            }
            if (n == 0) return error.SocketClosed;
            var rem: usize = @intCast(n);
            while (idx < 3 and rem > 0) {
                if (rem >= iov[idx].len) {
                    rem -= iov[idx].len;
                    iov[idx].len = 0;
                    idx += 1;
                } else {
                    iov[idx].base += rem;
                    iov[idx].len -= rem;
                    rem = 0;
                }
            }
        }
    }
};

// ============================================================================
// Unit Tests
// ============================================================================
test "clock guard polls only at zero period and drains every dispatch once" {
    const Job = struct {
        const Status = enum { committed, completed, @"error" };
        polls: usize = 0,
        waits: usize = 0,
        result: Status,
        pub fn status(self: *@This()) Status {
            self.polls += 1;
            return self.result;
        }
        pub fn wait(self: *@This()) void {
            self.waits += 1;
        }
    };
    for ([_]Job.Status{ .completed, .@"error", .committed }) |state| {
        for ([_]u32{ 0, 1, 50 }) |period| {
            var job = Job{ .result = state };
            finishClockGuard(&job, period);
            try std.testing.expectEqual(period == 0, job.polls > 0);
            try std.testing.expectEqual(@as(usize, 1), job.waits);
        }
    }
}

test "waitCmdSpinThenBlock completes via spin and records hit" {
    const MockCmd = struct {
        polls: u32 = 0,
        waited: bool = false,
        const Status = enum { committed, completed, @"error" };
        pub fn status(self: *@This()) Status {
            self.polls += 1;
            return if (self.polls >= 3) .completed else .committed;
        }
        pub fn wait(self: *@This()) void {
            self.waited = true;
        }
    };
    var cmd: MockCmd = .{};
    var stats: HopTimingStats = .{};
    _ = waitCmdSpinThenBlock(&cmd, 500, &stats);
    try std.testing.expectEqual(@as(u32, 3), cmd.polls);
    try std.testing.expect(cmd.waited);
    try std.testing.expectEqual(@as(u64, 1), stats.spin_wait_hits.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 0), stats.spin_wait_fallbacks.load(.monotonic));
}

test "ConnReader coalesces 24-byte hdr+meta, handles 16-byte control ops, and triggers idle disarm" {
    var sv: [2]c_int = undefined;
    const rc = std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv);
    try std.testing.expectEqual(@as(c_int, 0), rc);
    defer {
        _ = std.c.close(sv[0]);
        _ = std.c.close(sv[1]);
    }

    var reader = ConnReader.init(sv[0]);
    var stop = std.atomic.Value(bool).init(false);
    var stats: HopTimingStats = .{};

    // Case 1: Coalesced 16B hdr + 8B meta + 12B body (3x4B)
    var pkt1: [36]u8 = undefined;
    for (&pkt1, 0..) |*b, i| b.* = @intCast(i + 1);
    _ = std.c.send(sv[1], &pkt1, pkt1.len, 0);

    var hdr1: [16]u8 = undefined;
    var meta1: [8]u8 = undefined;
    try reader.recvHdrAdaptive(&hdr1, true, null, &stop, nowNs(), 500, 50_000_000, &stats, null);
    const coalesced = try reader.recvExact(&meta1);
    try std.testing.expect(coalesced);
    try std.testing.expectEqualSlices(u8, pkt1[0..16], &hdr1);
    try std.testing.expectEqualSlices(u8, pkt1[16..24], &meta1);
    var a: [4]u8 = undefined;
    var b: [4]u8 = undefined;
    var c_s: [4]u8 = undefined;
    try reader.readv3All(&a, &b, &c_s);
    try std.testing.expectEqualSlices(u8, pkt1[24..28], &a);
    try std.testing.expectEqualSlices(u8, pkt1[28..32], &b);
    try std.testing.expectEqualSlices(u8, pkt1[32..36], &c_s);

    // Case 2: 16B control op (0 payload) followed immediately by another 16B op with 12B payload
    var ctrl1: [16]u8 = @splat(0xAA);
    var ctrl2: [28]u8 = undefined;
    @memset(ctrl2[0..16], 0xBB);
    for (ctrl2[16..28], 0..) |*x, i| x.* = @intCast(0xC0 + i);
    _ = std.c.send(sv[1], &ctrl1, ctrl1.len, 0);
    _ = std.c.send(sv[1], &ctrl2, ctrl2.len, 0);

    var h_c1: [16]u8 = undefined;
    var h_c2: [16]u8 = undefined;
    var p_c2: [12]u8 = undefined;
    try reader.recvHdrAdaptive(&h_c1, true, null, &stop, nowNs(), 200, 50_000_000, &stats, null);
    try std.testing.expectEqualSlices(u8, &ctrl1, &h_c1);
    try reader.recvHdrAdaptive(&h_c2, true, null, &stop, nowNs(), 200, 50_000_000, &stats, null);
    try std.testing.expectEqualSlices(u8, ctrl2[0..16], &h_c2);
    _ = try reader.recvExact(&p_c2);
    try std.testing.expectEqualSlices(u8, ctrl2[16..28], &p_c2);

    // Case 3: Idle disarm fires when armed and peer pauses
    const DisarmSpy = struct {
        armed: bool = true,
        disarmed_count: u32 = 0,
        last_max_age_ns: u64 = 0,
        pub fn hasArmed(self: *@This()) bool {
            return self.armed;
        }
        pub fn disarmStale(self: *@This(), max_age_ns: u64) void {
            self.armed = false;
            self.disarmed_count += 1;
            self.last_max_age_ns = max_age_ns;
        }
    };
    var spy: DisarmSpy = .{};
    // Send after 20 ms on a helper thread so poll(5ms) fires disarmStale first, then recv succeeds
    const sender = try std.Thread.spawn(.{}, struct {
        fn run(fd: c_int) void {
            const t: std.c.timespec = .{ .sec = 0, .nsec = 25_000_000 };
            _ = std.c.nanosleep(&t, null);
            var msg: [16]u8 = @splat(0x55);
            _ = std.c.send(fd, &msg, msg.len, 0);
        }
    }.run, .{sv[1]});
    var h_idle: [16]u8 = undefined;
    try reader.recvHdrAdaptive(&h_idle, true, null, &stop, 0, 0, 50_000_000, &stats, &spy);
    sender.join();
    try std.testing.expectEqual(@as(u32, 1), spy.disarmed_count);
    try std.testing.expectEqual(@as(u64, 5_000_000), spy.last_max_age_ns);
    try std.testing.expect(!spy.armed);
    try std.testing.expectEqual(@as(u8, 0x55), h_idle[0]);
}

test "HopTimingStats tracks queue_wait, inflight RPC depth, and EP=2 RDMA RTT cleanly" {
    var st: HopTimingStats = .{};
    st.recordDecodeHop(10_000, 20_000, 5_000, 300_000, 15_000);
    // Hop 1: 300 us wait vs 250 us Metal GPU exec -> 50 us queue wait
    st.recordQueueWait(300_000, 250);
    // Hop 2: gpu_exec_us > wait_ns saturates safely at 0 (no underflow)
    st.recordQueueWait(200_000, 220);
    // Concurrent in-flight RPC samples: 1, 2, 2 -> avg = 5/3 = 1.67, max = 2
    st.recordInflight(1);
    st.recordInflight(2);
    st.recordInflight(2);
    // EP=2 FP32 RDMA roundtrip samples: 35 us, 45 us -> avg = 40.0 us
    st.recordRdmaRtt(35);
    st.recordRdmaRtt(45);

    const snap = st.snapshot();
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), snap.avg_queue_wait_us.?, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0 / 3.0), snap.avg_inflight_rpcs.?, 0.01);
    try std.testing.expectEqual(@as(u64, 2), snap.max_inflight_rpcs);
    try std.testing.expectEqual(@as(u64, 2), snap.rdma_hops);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), snap.rdma_rtt_us.?, 0.01);

    var frag_buf: [1024]u8 = undefined;
    const frag = st.formatJsonFragment(&frag_buf);
    const wrapped = try std.fmt.allocPrint(std.testing.allocator, "{{\"ok\":true{s}}}", .{frag});
    defer std.testing.allocator.free(wrapped);
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, wrapped, .{});
    defer parsed.deinit();
    const ht = parsed.value.object.get("hop_timing").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), ht.get("avg_queue_wait_us").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 1.67), ht.get("avg_inflight_rpcs").?.float, 0.02);
    try std.testing.expectEqual(@as(i64, 2), ht.get("max_inflight_rpcs").?.integer);
    try std.testing.expectEqual(@as(i64, 2), ht.get("rdma_hops").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), ht.get("rdma_rtt_us").?.float, 0.01);

    st.reset();
    const z = st.snapshot();
    try std.testing.expect(z.avg_queue_wait_us == null);
    try std.testing.expect(z.avg_inflight_rpcs == null);
    try std.testing.expectEqual(@as(u64, 0), z.max_inflight_rpcs);
    try std.testing.expectEqual(@as(u64, 0), z.rdma_hops);
    try std.testing.expect(z.rdma_rtt_us == null);

    // After reset (0 samples / EP=1), JSON emits null rather than misleading 0.00
    const frag0 = st.formatJsonFragment(&frag_buf);
    const wrapped0 = try std.fmt.allocPrint(std.testing.allocator, "{{\"ok\":true{s}}}", .{frag0});
    defer std.testing.allocator.free(wrapped0);
    const parsed0 = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, wrapped0, .{});
    defer parsed0.deinit();
    const ht0 = parsed0.value.object.get("hop_timing").?.object;
    try std.testing.expect(ht0.get("avg_queue_wait_us").? == .null);
    try std.testing.expect(ht0.get("avg_inflight_rpcs").? == .null);
    try std.testing.expect(ht0.get("rdma_rtt_us").? == .null);
}
