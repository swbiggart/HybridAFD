// SPDX-License-Identifier: Apache-2.0
//! POSIX TCP Socket, Bench Probe & Tuning Digest Wire Helpers for `afd_moe_worker`.
const std = @import("std");
const tuning_loader = @import("../tuning_loader.zig");
const common_wire = @import("../common/wire.zig");
const common_auth = @import("../common/auth.zig");
const common_stats = @import("../common/stats.zig");
const common_hop = @import("../common/hop_opt.zig");

const Allocator = std.mem.Allocator;
const TuningConfig = tuning_loader.TuningConfig;
const WireHdr = common_wire.WireHdr;
const BenchProbeReq = common_wire.BenchProbeReq;
const BenchProbeResp = common_wire.BenchProbeResp;
const nowNs = common_stats.nowNs;

const AFD_STATUS_OK = common_wire.AFD_STATUS_OK;
const AFD_STATUS_UNAUTHORIZED = common_wire.AFD_STATUS_UNAUTHORIZED;
const AFD_STATUS_INVALID_REQ = common_wire.AFD_STATUS_INVALID_REQ;
const AFD_STATUS_INTERNAL_ERR = common_wire.AFD_STATUS_INTERNAL_ERR;
const AFD_STATUS_BUSY = common_wire.AFD_STATUS_BUSY;
const AFD_MAX_CTRL_PAYLOAD = common_wire.AFD_MAX_CTRL_PAYLOAD;
const AFD_MAX_BENCH_PROBE_BYTES = common_wire.AFD_MAX_BENCH_PROBE_BYTES;
const AFD_BENCH_PROBE_ECHO_RTT = common_wire.AFD_BENCH_PROBE_ECHO_RTT;
const AFD_BENCH_PROBE_UPLINK_SINK = common_wire.AFD_BENCH_PROBE_UPLINK_SINK;
const AFD_BENCH_PROBE_DOWNLINK_SRC = common_wire.AFD_BENCH_PROBE_DOWNLINK_SRC;
const AFD_BENCH_PROBE_BIDIR_ECHO = common_wire.AFD_BENCH_PROBE_BIDIR_ECHO;
const AFD_BENCH_PROBE_FLAG_TOUCH = common_wire.AFD_BENCH_PROBE_FLAG_TOUCH;

pub const MAX_CONCURRENT_CONNS: u32 = 16;

extern "c" fn readv(fd: c_int, iov: [*]const std.posix.iovec, iovcnt: c_int) isize;

// ============================================================================
// Security & ReleaseFast Bounds-Safety Helpers
// ============================================================================
pub const constantTimeTokenEql = common_auth.constantTimeTokenEql;

pub fn elapsedUsU32(start_ns: u64) u32 {
    const now = nowNs();
    const us = if (now > start_ns) (now - start_ns) / 1000 else 0;
    return @intCast(@min(us, std.math.maxInt(u32)));
}

// ============================================================================
// POSIX Socket Helpers (TCP only)
// ============================================================================
pub fn sendAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.send(fd, data.ptr + off, data.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

pub fn writev3All(fd: c_int, a: []const u8, b: []const u8, c_slice: []const u8) !void {
    var iov: [3]std.posix.iovec_const = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
    };
    var idx: usize = 0;
    while (idx < 3) {
        while (idx < 3 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 3) break;
        const n = std.c.writev(fd, @ptrCast(&iov[idx]), @intCast(3 - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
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

pub fn writev4All(fd: c_int, a: []const u8, b: []const u8, c_slice: []const u8, d_slice: []const u8) !void {
    var iov: [4]std.posix.iovec_const = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
        .{ .base = d_slice.ptr, .len = d_slice.len },
    };
    var idx: usize = 0;
    while (idx < 4) {
        while (idx < 4 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 4) break;
        const n = std.c.writev(fd, @ptrCast(&iov[idx]), @intCast(4 - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketWriteFailed;
        }
        if (n == 0) return error.SocketClosed;
        var rem: usize = @intCast(n);
        while (idx < 4 and rem > 0) {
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

pub fn recvAll(fd: c_int, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

pub fn readv3All(fd: c_int, a: []u8, b: []u8, c_slice: []u8) !void {
    var iov: [3]std.posix.iovec = .{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
    };
    var idx: usize = 0;
    while (idx < 3) {
        while (idx < 3 and iov[idx].len == 0) : (idx += 1) {}
        if (idx >= 3) break;
        const n = readv(fd, @ptrCast(&iov[idx]), @intCast(3 - idx));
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

pub fn recvAllDeadline(fd: c_int, dst: []u8, deadline_ns: ?u64) !void {
    var off: usize = 0;
    while (off < dst.len) {
        if (deadline_ns) |dl| {
            if (nowNs() >= dl) return error.AuthDeadlineExceeded;
        }
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

pub fn recvHdrIdleAware(fd: c_int, dst: []u8, authed: bool, auth_deadline_ns: ?u64, stop: *const std.atomic.Value(bool)) !void {
    var off: usize = 0;
    while (off < dst.len) {
        if (!authed) {
            if (auth_deadline_ns) |dl| {
                if (nowNs() >= dl) return error.AuthDeadlineExceeded;
            }
        }
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            const err = std.c._errno().*;
            if (err == @backingInt(std.c.E.INTR)) continue;
            // Allow authenticated persistent connections to sit idle between prompts,
            // while enforcing hard SO_RCVTIMEO and absolute deadline on unauthenticated sockets.
            if (authed and off == 0 and err == @backingInt(std.c.E.AGAIN) and !stop.load(.acquire)) continue;
            return error.SocketReadFailed;
        }
        if (n == 0) return error.SocketClosed;
        off += @intCast(n);
    }
}

pub fn drainExactReader(reader: *common_hop.ConnReader, n_bytes: usize) !void {
    var sink: [16384]u8 = undefined;
    var rem = n_bytes;
    while (rem > 0) {
        const take = @min(rem, sink.len);
        _ = try reader.recvExact(sink[0..take]);
        rem -= take;
    }
}

pub fn sendBenchProbeStatus(fd: c_int, reply_magic: u32, seq_id: u32, status: u32) !void {
    const resp: BenchProbeResp = .{
        .status = status,
        .rx_bytes = 0,
        .worker_recv_ns = 0,
    };
    const rh: WireHdr = .{
        .magic = reply_magic,
        .op = common_wire.AFD_OP_BENCH_PROBE,
        .flags = 0,
        .seq_id = seq_id,
        .payload_len = @sizeOf(BenchProbeResp),
    };
    try sendAll(fd, std.mem.asBytes(&rh));
    try sendAll(fd, std.mem.asBytes(&resp));
}

/// Shared `common_wire.AFD_OP_BENCH_PROBE` handler for both live Metal workers and `--probe-only` daemons.
/// Enforces: post-auth, zero `--unsafe-no-auth` amplification (`AFD_STATUS_UNAUTHORIZED`),
/// 4 MiB frame cap (`AFD_STATUS_INVALID_REQ`), `active_rpcs > 0 || idle < 5s` live-traffic
/// guard (`AFD_STATUS_BUSY`), and single-buffer atomic try-lock (`AFD_STATUS_BUSY`).
pub fn handleBenchProbeOp(
    reader: *common_hop.ConnReader,
    reply_magic: u32,
    hdr: WireHdr,
    has_auth_token: bool,
    active_rpcs: *const std.atomic.Value(u32),
    last_rpc_ns: *const std.atomic.Value(u64),
    probe_busy: *std.atomic.Value(bool),
    probe_scratch: []u8,
) !void {
    const fd = reader.fd;
    const max_frame_payload: u32 = @sizeOf(BenchProbeReq) + AFD_MAX_BENCH_PROBE_BYTES;
    if (hdr.payload_len < @sizeOf(BenchProbeReq) or hdr.payload_len > max_frame_payload) {
        if (hdr.payload_len > 0 and hdr.payload_len <= AFD_MAX_CTRL_PAYLOAD) {
            drainExactReader(reader, hdr.payload_len) catch {};
        }
        sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_INVALID_REQ) catch {};
        return error.BenchProbeFramingViolation;
    }

    const t_recv0 = nowNs();
    var req: BenchProbeReq = undefined;
    _ = try reader.recvExact(std.mem.asBytes(&req));
    const trailing_bytes: usize = hdr.payload_len - @sizeOf(BenchProbeReq);

    if (req.tx_bytes > AFD_MAX_BENCH_PROBE_BYTES or trailing_bytes != req.tx_bytes) {
        // Drain up to max_frame_payload if already bounded, then reject and close framing violation
        sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_INVALID_REQ) catch {};
        return error.BenchProbeFramingViolation;
    }

    if (req.probe_kind > AFD_BENCH_PROBE_BIDIR_ECHO or
        req.rx_bytes > AFD_MAX_BENCH_PROBE_BYTES or
        (req.flags & ~@as(u32, AFD_BENCH_PROBE_FLAG_TOUCH)) != 0)
    {
        if (req.tx_bytes > 0) try drainExactReader(reader, req.tx_bytes);
        try sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_INVALID_REQ);
        return;
    }

    // Never allow amplification under --unsafe-no-auth (auth_token == null)
    if (!has_auth_token) {
        if (req.tx_bytes > 0) try drainExactReader(reader, req.tx_bytes);
        try sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_UNAUTHORIZED);
        return;
    }

    // Live-traffic idle guard (active_rpcs > 0 or within 5s of last_rpc_ns)
    if (!common_wire.isBenchProbeIdle(active_rpcs.load(.acquire), last_rpc_ns.load(.acquire), nowNs())) {
        if (req.tx_bytes > 0) try drainExactReader(reader, req.tx_bytes);
        try sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_BUSY);
        return;
    }

    // Atomic single-buffer try-lock (zero per-connection heap growth)
    if (probe_busy.cmpxchgStrong(false, true, .acq_rel, .acquire) != null) {
        if (req.tx_bytes > 0) try drainExactReader(reader, req.tx_bytes);
        try sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_BUSY);
        return;
    }
    defer probe_busy.store(false, .release);

    if (probe_scratch.len < AFD_MAX_BENCH_PROBE_BYTES) {
        if (req.tx_bytes > 0) try drainExactReader(reader, req.tx_bytes);
        try sendBenchProbeStatus(fd, reply_magic, hdr.seq_id, AFD_STATUS_INTERNAL_ERR);
        return;
    }

    if (req.tx_bytes > 0) {
        _ = try reader.recvExact(probe_scratch[0..req.tx_bytes]);
    }

    const resp_rx: u32 = switch (req.probe_kind) {
        AFD_BENCH_PROBE_UPLINK_SINK => 0,
        AFD_BENCH_PROBE_ECHO_RTT, AFD_BENCH_PROBE_DOWNLINK_SRC, AFD_BENCH_PROBE_BIDIR_ECHO => req.rx_bytes,
        else => 0,
    };

    const touch = (req.flags & AFD_BENCH_PROBE_FLAG_TOUCH) != 0;
    if (resp_rx > req.tx_bytes) {
        const fill: u8 = if (touch) 0xA5 else 0x00;
        @memset(probe_scratch[req.tx_bytes..resp_rx], fill);
    } else if (touch and req.tx_bytes > 0 and req.probe_kind == AFD_BENCH_PROBE_UPLINK_SINK) {
        var acc: u8 = 0;
        var off: usize = 0;
        while (off < req.tx_bytes) : (off += 4096) {
            acc ^= probe_scratch[off];
        }
        std.mem.doNotOptimizeAway(&acc);
    }

    const recv_ns: u64 = nowNs() -| t_recv0;
    const resp: BenchProbeResp = .{
        .status = AFD_STATUS_OK,
        .rx_bytes = resp_rx,
        .worker_recv_ns = recv_ns,
    };
    const rh: WireHdr = .{
        .magic = reply_magic,
        .op = common_wire.AFD_OP_BENCH_PROBE,
        .flags = 0,
        .seq_id = hdr.seq_id,
        .payload_len = @sizeOf(BenchProbeResp) + resp_rx,
    };
    if (resp_rx > 0) {
        try writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&resp), probe_scratch[0..resp_rx]);
    } else {
        try sendAll(fd, std.mem.asBytes(&rh));
        try sendAll(fd, std.mem.asBytes(&resp));
    }
}

/// Shared selector-scoped `common_wire.AFD_OP_TUNING_DIGEST` handler.
pub fn handleTuningDigestOp(
    a: Allocator,
    reader: *common_hop.ConnReader,
    reply_magic: u32,
    hdr: WireHdr,
    rx_buf: *std.ArrayList(u8),
    explicit_tuning_path: ?[]const u8,
    host_info: *const common_stats.HostTelemetry,
    fallback_dram_floor: f64,
) !void {
    const fd = reader.fd;
    if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) {
        const rh_err: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
        sendAll(fd, std.mem.asBytes(&rh_err)) catch {};
        return error.PayloadTooLarge;
    }
    if (hdr.payload_len > 0) {
        try rx_buf.resize(a, hdr.payload_len);
        _ = try reader.recvExact(rx_buf.items[0..hdr.payload_len]);
    }
    const raw_sel = if (hdr.payload_len > 0) rx_buf.items[0..hdr.payload_len] else "";
    const sel = common_wire.parseTuningDigestSelector(raw_sel) catch {
        const rh_err: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
        try sendAll(fd, std.mem.asBytes(&rh_err));
        return;
    };

    const file_content = TuningConfig.lookupTuningFileForQuant(
        a,
        explicit_tuning_path,
        host_info.chipSlug(),
        host_info.gpu_cores,
        sel.quant,
    );
    defer if (file_content) |fc| a.free(fc);

    var jbuf: [16384]u8 = undefined;
    const json_bytes = TuningConfig.buildTuningDigestJson(
        file_content,
        sel.quant,
        sel.shape,
        host_info.chipSlug(),
        host_info.gpu_cores,
        fallback_dram_floor,
        &jbuf,
    );
    const rh: WireHdr = .{
        .magic = reply_magic,
        .op = common_wire.AFD_OP_TUNING_DIGEST,
        .flags = 0,
        .seq_id = hdr.seq_id,
        .payload_len = @intCast(json_bytes.len),
    };
    try sendAll(fd, std.mem.asBytes(&rh));
    try sendAll(fd, json_bytes);
}
