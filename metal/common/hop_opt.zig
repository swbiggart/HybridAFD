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
    }

    pub fn snapshot(self: *const HopTimingStats) Snapshot {
        const hops = self.decode_hops.load(.monotonic);
        const denom: f64 = if (hops > 0) @as(f64, @floatFromInt(hops)) * 1000.0 else 1.0;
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
        };
    }

    pub fn formatJsonFragment(self: *const HopTimingStats, out: []u8) []const u8 {
        const s = self.snapshot();
        return std.fmt.bufPrint(
            out,
            ",\"hop_timing\":{{\"decode_hops\":{d},\"recv_hdr_avg_us\":{d:.2},\"recv_body_avg_us\":{d:.2},\"encode_avg_us\":{d:.2},\"wait_avg_us\":{d:.2},\"send_avg_us\":{d:.2},\"spin_wait_hits\":{d},\"spin_wait_fallbacks\":{d},\"spin_recv_hits\":{d},\"coalesced_hdr_meta_hits\":{d},\"prearm_hits\":{d},\"prearm_misses\":{d},\"prearm_disarms\":{d}}}",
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
