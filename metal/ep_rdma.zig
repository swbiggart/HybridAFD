// SPDX-License-Identifier: Apache-2.0
//! Expert-Parallel (EP=2) over striped Apple Thunderbolt 5 RDMA (`tb5_rdma.c`)
//! or hardened 3-lane plain TCP fallback (`TcpEpFabric`), plus bit-exact SIMD
//! FP32 partial-sum -> BF16 round-to-nearest-even reduction.
const std = @import("std");
const builtin = @import("builtin");

pub const MAX_DEVS: usize = 4;
pub const MAX_LANES: usize = 3;
pub const LANE_DEC0: u32 = 0;
pub const LANE_DEC1: u32 = 1;
pub const LANE_PREFILL: u32 = 2;

pub const EP_WIRE_MAGIC: u32 = 0x45503252; // "EP2R"
pub const EP_OP_MOE_DECODE: u16 = 1;
pub const EP_OP_MOE_PREFILL: u16 = 2;
pub const EP_OP_ECHO_PROBE: u16 = 3;

pub const EP_REQ_FLAG_NONE: u16 = 0x0000;
pub const EP_REQ_FLAG_WTS_PRESCALED: u16 = 0x0001;

pub const EP_RESP_FLAG_NONE: u16 = 0x0000;
pub const EP_RESP_FLAG_ALL_ZERO: u16 = 0x0001;

pub const TB5_MAX_MSG_BYTES: u32 = 128 * 1024 * 1024;

pub const TCP_EP_MAGIC: u32 = 0x45503254; // "EP2T"
pub const TCP_EP_VERSION: u32 = 1;
pub const TCP_FRAME_MAGIC: u32 = 0x45503246; // "EP2F"
const TCP_START_CHUNK_BYTES: usize = 1024 * 1024; // 1 MiB eager sendStart (100% of decode; overlaps prefill)

pub const EpTransportMode = enum {
    auto,
    rdma,
    tcp,

    pub fn parse(s: []const u8) !EpTransportMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "rdma")) return .rdma;
        if (std.mem.eql(u8, s, "tcp")) return .tcp;
        return error.InvalidEpTransport;
    }

    pub fn name(self: EpTransportMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .rdma => "rdma",
            .tcp => "tcp",
        };
    }
};

pub fn parseRdmaGid(s: []const u8) !i32 {
    if (std.mem.eql(u8, s, "auto")) return -1;
    const v = std.fmt.parseInt(u32, s, 10) catch return error.InvalidRdmaGid;
    if (v > 255) return error.InvalidRdmaGid;
    return @intCast(v);
}

pub const EpReqHdr = extern struct {
    magic: u32 align(1) = EP_WIRE_MAGIC,
    seq_id: u32 align(1),
    op: u16 align(1),
    flags: u16 align(1),
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
    reserved: u32 align(1) = 0,
};

pub const EpRespHdr = extern struct {
    magic: u32 align(1) = EP_WIRE_MAGIC,
    seq_id: u32 align(1),
    status: u32 align(1),
    flags: u16 align(1),
    reserved: u16 align(1) = 0,
    peer_gpu_us: u32 align(1),
    peer_wall_us: u32 align(1),
};

comptime {
    if (@sizeOf(EpReqHdr) != 24) @compileError("EpReqHdr must be 24 bytes");
    if (@sizeOf(EpRespHdr) != 24) @compileError("EpRespHdr must be 24 bytes");
}

pub const Tb5Iov = extern struct {
    base: ?*anyopaque,
    len: usize,
};

pub const Tb5ModelCompat = extern struct {
    hidden: u32 = 0,
    inter: u32 = 0,
    experts: u32 = 0,
    topk: u32 = 0,
    start_layer: u32 = 0,
    num_layers: u32 = 0,
    compat_flags: u32 = 0,
    reserved: u32 = 0,
    remote_mask_lo: u64 = 0,
    remote_mask_hi: u64 = 0,
};

pub const Tb5Config = extern struct {
    is_rank0: u32,
    num_devs: u32,
    dev_names: [MAX_DEVS]?[*:0]const u8,
    bind_ip: ?[*:0]const u8,
    peer_ip: ?[*:0]const u8,
    allowed_peer_ip: ?[*:0]const u8 = null,
    port: u16,
    auth_token: ?[*]const u8,
    auth_token_len: u32,
    timeout_ms: u32,
    gid_index: i32 = -1,
    compat: Tb5ModelCompat = .{},
};

pub const Tb5Fabric = opaque {};

pub const Tb5SendState = extern struct {
    lane: u32 = 0,
    msg_id: u32 = 0,
    total_bytes: u32 = 0,
    total_chunks: u32 = 0,
    next_chunk: u32 = 0,
    chunks_per_dev: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    sent_on_dev: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    credits: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    send_inflight: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    need_acks: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    got_acks: [MAX_DEVS]u32 = .{ 0, 0, 0, 0 },
    iovs: [8]Tb5Iov = @splat(.{ .base = null, .len = 0 }),
    niov: u32 = 0,
    active: u32 = 0,
};

pub extern "c" fn tb5_rdma_available() c_int;
pub extern "c" fn tb5_check_devices(dev_names: [*]const ?[*:0]const u8, num_devs: u32, err_buf: [*]u8, err_cap: usize) c_int;
pub extern "c" fn tb5_check_devices_gid(dev_names: [*]const ?[*:0]const u8, num_devs: u32, gid_index: i32, err_buf: [*]u8, err_cap: usize) c_int;
pub extern "c" fn tb5_fabric_open(cfg: *const Tb5Config, out_fab: *?*Tb5Fabric, err_buf: [*]u8, err_cap: usize) c_int;
pub extern "c" fn tb5_fabric_close(fab: ?*Tb5Fabric) void;
pub extern "c" fn tb5_fabric_mark_dead(fab: ?*Tb5Fabric) void;
pub extern "c" fn tb5_fabric_num_devs(fab: ?*const Tb5Fabric) u32;
pub extern "c" fn tb5_fabric_num_lanes(fab: ?*const Tb5Fabric) u32;
pub extern "c" fn tb5_fabric_peer_alive(fab: ?*Tb5Fabric) c_int;
pub extern "c" fn tb5_send_start(fab: *Tb5Fabric, lane: u32, iovs: [*]const Tb5Iov, niov: u32, st: *Tb5SendState) c_int;
pub extern "c" fn tb5_send_finish(fab: *Tb5Fabric, st: *Tb5SendState) c_int;
pub extern "c" fn tb5_send_iov(fab: *Tb5Fabric, lane: u32, iovs: [*]const Tb5Iov, niov: u32) c_int;
pub extern "c" fn tb5_recv_iov(fab: *Tb5Fabric, lane: u32, iovs: [*]const Tb5Iov, niov: u32, out_bytes: ?*u32, idle_wait: c_int) c_int;

// ============================================================================
// Hardened 3-Lane Plain TCP EP=2 Transport Backend
// ============================================================================
extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
extern "c" fn readv(fd: c_int, iov: [*]const std.posix.iovec, iovcnt: c_int) isize;
extern "c" fn getpid() c_int;

const SO_NOSIGPIPE_DARWIN: u32 = 0x1022;

const TcpBootHello = extern struct {
    magic: u32 align(1) = TCP_EP_MAGIC,
    version: u32 align(1) = TCP_EP_VERSION,
    lane_id: u32 align(1),
    num_lanes: u32 align(1),
    token_len: u32 align(1),
    session_id: u32 align(1),
    compat: Tb5ModelCompat,
};

const TcpBootResp = extern struct {
    status: u32 align(1), // 0 = OK, 1 = UNAUTHORIZED, 2 = LANE/SESSION MISMATCH, 3 = MODEL/COMPAT MISMATCH
    num_lanes: u32 align(1),
};

const TcpFrameHdr = extern struct {
    magic: u32 align(1) = TCP_FRAME_MAGIC,
    lane: u32 align(1),
    msg_id: u32 align(1),
    payload_bytes: u32 align(1),
};

comptime {
    if (@sizeOf(TcpBootResp) != 8) @compileError("TcpBootResp must be 8 bytes");
    if (@sizeOf(TcpFrameHdr) != 16) @compileError("TcpFrameHdr must be 16 bytes");
}

fn setErrMsg(err_buf: []u8, comptime fmt: []const u8, args: anytype) void {
    if (err_buf.len == 0) return;
    @memset(err_buf, 0);
    const written = std.fmt.bufPrint(err_buf[0 .. err_buf.len - 1], fmt, args) catch err_buf[0 .. err_buf.len - 1];
    err_buf[written.len] = 0;
}

fn isAgainErr(err: c_int) bool {
    if (err == @backingInt(std.c.E.AGAIN)) return true;
    if (@hasField(std.c.E, "WOULDBLOCK") and err == @backingInt(std.c.E.WOULDBLOCK)) return true;
    return false;
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn ctTokenEq(a: []const u8, b: []const u8) bool {
    if (a.len == 0 and b.len == 0) return true;
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |ca, cb| diff |= ca ^ cb;
    return diff == 0;
}

fn compatEqual(a: Tb5ModelCompat, b: Tb5ModelCompat) bool {
    return a.hidden == b.hidden and
        a.inter == b.inter and
        a.experts == b.experts and
        a.topk == b.topk and
        a.start_layer == b.start_layer and
        a.num_layers == b.num_layers and
        a.compat_flags == b.compat_flags and
        a.remote_mask_lo == b.remote_mask_lo and
        a.remote_mask_hi == b.remote_mask_hi;
}

fn applyTcpSockOpts(fd: c_int, timeout_ms: u32, large_bufs: bool) void {
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &one, @sizeOf(c_int));
    if (builtin.os.tag == .macos) {
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, SO_NOSIGPIPE_DARWIN, &one, @sizeOf(c_int));
    }
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.KEEPALIVE, &one, @sizeOf(c_int));
    if (large_bufs) {
        var bsz: c_int = 4 * 1024 * 1024;
        if (std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int)) != 0) {
            bsz = 1024 * 1024;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int));
        }
        bsz = 4 * 1024 * 1024;
        if (std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int)) != 0) {
            bsz = 1024 * 1024;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int));
        }
    }
    const sec: c_long = @intCast(timeout_ms / 1000);
    const usec: c_int = @intCast((timeout_ms % 1000) * 1000);
    var tv: std.c.timeval = .{ .sec = sec, .usec = usec };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv, @sizeOf(std.c.timeval));
}

fn sendAllFd(fd: c_int, buf: []const u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.send(fd, buf.ptr + off, buf.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn recvAllFd(fd: c_int, buf: []u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.recv(fd, buf.ptr + off, buf.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn pollFdDeadline(fd: c_int, events: i16, deadline_ns: u64, peer_dead: *const std.atomic.Value(bool)) enum { ready, dead, timeout, err } {
    while (true) {
        if (peer_dead.load(.acquire)) return .dead;
        const now = nowNs();
        if (now >= deadline_ns) return .timeout;
        const rem_ms_u64 = @max(@as(u64, 1), (deadline_ns - now) / std.time.ns_per_ms);
        const wait_ms: c_int = @intCast(@min(rem_ms_u64, 250));
        var pfd = [1]std.posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const pr = std.c.poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return .err;
        }
        if (pr == 0) continue;
        if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.NVAL)) != 0) return .err;
        if ((pfd[0].revents & events) != 0) return .ready;
        if ((pfd[0].revents & std.c.POLL.HUP) != 0) return .ready; // let recv/send observe EOF/EPIPE cleanly
    }
}

pub const TcpListener = struct {
    fd: c_int,
    port: u16,

    pub fn bind(bind_ip: [*:0]const u8, port: u16, err_buf: []u8) !TcpListener {
        const ip_slice = std.mem.span(bind_ip);
        if (ip_slice.len == 0) {
            setErrMsg(err_buf, "Rank 1 requires an explicit non-empty --rdma-bind IPv4 address", .{});
            return error.InvalidBindIp;
        }
        var addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
        if (@hasField(std.c.sockaddr.in, "len")) {
            addr.len = @sizeOf(std.c.sockaddr.in);
        }
        addr.family = std.c.AF.INET;
        addr.port = std.mem.nativeToBig(u16, port);
        if (inet_pton(std.c.AF.INET, bind_ip, &addr.addr) != 1) {
            setErrMsg(err_buf, "invalid TCP EP bind_ip '{s}'", .{ip_slice});
            return error.InvalidBindIp;
        }
        const lfd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (lfd < 0) {
            setErrMsg(err_buf, "TCP EP socket() failed", .{});
            return error.SocketFailed;
        }
        errdefer _ = std.c.close(lfd);
        var one: c_int = 1;
        _ = std.c.setsockopt(lfd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, &one, @sizeOf(c_int));
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) {
            setErrMsg(err_buf, "TCP EP bind({s}:{d}) failed", .{ ip_slice, port });
            return error.BindFailed;
        }
        if (std.c.listen(lfd, 16) != 0) {
            setErrMsg(err_buf, "TCP EP listen() failed", .{});
            return error.ListenFailed;
        }
        var bound: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
        var bound_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        var actual_port = port;
        if (std.c.getsockname(lfd, @ptrCast(&bound), &bound_len) == 0) {
            actual_port = std.mem.bigToNative(u16, bound.port);
        }
        return .{ .fd = lfd, .port = actual_port };
    }

    pub fn close(self: *TcpListener) void {
        if (self.fd >= 0) {
            _ = std.c.close(self.fd);
            self.fd = -1;
        }
    }
};

fn tcpConnectOnceBounded(addr: *const std.c.sockaddr.in, timeout_ms: c_int) c_int {
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return -1;
    const orig_flags = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
    if (orig_flags < 0) {
        _ = std.c.close(fd);
        return -1;
    }
    const nonblock_bit: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    if (std.c.fcntl(fd, std.c.F.SETFL, orig_flags | nonblock_bit) < 0) {
        _ = std.c.close(fd);
        return -1;
    }
    const rc = std.c.connect(fd, @ptrCast(addr), @sizeOf(std.c.sockaddr.in));
    if (rc < 0 and std.c._errno().* != @backingInt(std.c.E.INPROGRESS)) {
        _ = std.c.close(fd);
        return -1;
    }
    if (rc < 0) {
        var pfd = [1]std.posix.pollfd{.{ .fd = fd, .events = std.c.POLL.OUT, .revents = 0 }};
        const pr = std.c.poll(&pfd, 1, timeout_ms);
        if (pr <= 0) {
            _ = std.c.close(fd);
            return -1;
        }
        var so_err: c_int = 0;
        var slen: std.c.socklen_t = @sizeOf(c_int);
        if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.ERROR, &so_err, &slen) < 0 or so_err != 0) {
            _ = std.c.close(fd);
            return -1;
        }
    }
    if (std.c.fcntl(fd, std.c.F.SETFL, orig_flags) < 0) {
        _ = std.c.close(fd);
        return -1;
    }
    return fd;
}

fn tcpConnectRetry(host_z: [*:0]const u8, port: u16, wall_timeout_ms: u64, err_buf: []u8) c_int {
    const host_s = std.mem.span(host_z);
    if (host_s.len == 0) {
        setErrMsg(err_buf, "Rank 0 requires a non-empty --rdma-peer host/IP", .{});
        return -1;
    }
    var addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
    if (@hasField(std.c.sockaddr.in, "len")) {
        addr.len = @sizeOf(std.c.sockaddr.in);
    }
    addr.family = std.c.AF.INET;
    addr.port = std.mem.nativeToBig(u16, port);
    if (inet_pton(std.c.AF.INET, host_z, &addr.addr) != 1) {
        // Fallback to getaddrinfo for DNS hostnames (e.g. peer hostname / localhost)
        var hints: std.c.addrinfo = std.mem.zeroes(std.c.addrinfo);
        hints.family = std.c.AF.INET;
        hints.socktype = std.c.SOCK.STREAM;
        var port_buf: [16:0]u8 = @splat(0);
        _ = std.fmt.bufPrint(&port_buf, "{d}", .{port}) catch {};
        var res: ?*std.c.addrinfo = null;
        if (@backingInt(std.c.getaddrinfo(host_z, &port_buf, &hints, &res)) != 0 or res == null) {
            setErrMsg(err_buf, "TCP EP resolve({s}:{d}) failed", .{ host_s, port });
            return -1;
        }
        defer std.c.freeaddrinfo(res.?);
        const ai_addr: *const std.c.sockaddr.in = @ptrCast(@alignCast(res.?.addr.?));
        addr = ai_addr.*;
    }

    const deadline = nowNs() + wall_timeout_ms * std.time.ns_per_ms;
    while (nowNs() < deadline) {
        const rem_ms = (deadline - nowNs()) / std.time.ns_per_ms;
        const attempt_ms: c_int = @intCast(@max(@as(u64, 1), @min(rem_ms, 1000)));
        const fd = tcpConnectOnceBounded(&addr, attempt_ms);
        if (fd >= 0) {
            applyTcpSockOpts(fd, 2000, false); // strict 2s pre-auth timeout
            return fd;
        }
        if (nowNs() >= deadline) break;
        var ts = std.c.timespec{ .sec = 0, .nsec = 50_000_000 }; // 50 ms backoff
        _ = std.c.nanosleep(&ts, null);
    }
    setErrMsg(err_buf, "TCP EP connect({s}:{d}) timed out", .{ host_s, port });
    return -1;
}

pub const TcpSendState = struct {
    lane: u32 = 0,
    msg_id: u32 = 0,
    total_bytes: u32 = 0,
    bytes_sent: usize = 0,
    iovs: [8]Tb5Iov = @splat(.{ .base = null, .len = 0 }),
    niov: u32 = 0,
    active: bool = false,
};

pub const TcpEpFabric = struct {
    a: std.mem.Allocator,
    fds: [MAX_LANES]c_int = .{ -1, -1, -1 },
    num_lanes: u32 = MAX_LANES,
    timeout_ms: u32 = 15000,
    peer_dead: std.atomic.Value(bool) = .init(false),
    lane_tx_msg_id: [MAX_LANES]u32 = .{ 0, 0, 0 },

    fn closeSockets(self: *TcpEpFabric) void {
        for (&self.fds) |*f| {
            if (f.* >= 0) {
                _ = std.c.close(f.*);
                f.* = -1;
            }
        }
    }

    pub fn close(self: *TcpEpFabric) void {
        self.markDead();
        self.closeSockets();
        const alloc = self.a;
        alloc.destroy(self);
    }

    pub fn markDead(self: *TcpEpFabric) void {
        self.peer_dead.store(true, .release);
        for (self.fds) |fd| {
            if (fd >= 0) {
                _ = std.c.shutdown(fd, std.c.SHUT.RDWR);
            }
        }
    }

    pub fn isPeerDead(self: *const TcpEpFabric) bool {
        return self.peer_dead.load(.acquire);
    }

    pub fn numDevs(_: *const TcpEpFabric) u32 {
        return 1;
    }

    pub fn numLanes(self: *const TcpEpFabric) u32 {
        return self.num_lanes;
    }

    pub fn peerAlive(self: *TcpEpFabric) bool {
        if (self.isPeerDead()) return false;
        for (0..self.num_lanes) |li| {
            const fd = self.fds[li];
            if (fd < 0) return false;
            var pfd = [1]std.posix.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
            const r = std.c.poll(&pfd, 1, 0);
            if (r > 0) {
                if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.HUP | std.c.POLL.NVAL)) != 0) {
                    self.markDead();
                    return false;
                }
                if ((pfd[0].revents & std.c.POLL.IN) != 0) {
                    var b: u8 = 0;
                    const n = std.c.recv(fd, &b, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
                    if (n == 0) {
                        self.markDead();
                        return false;
                    }
                    if (n < 0) {
                        if (!isAgainErr(std.c._errno().*)) {
                            self.markDead();
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }

    /// Open a 3-lane TCP EP=2 fabric using an existing bound listener on Rank 1
    /// (closes the listener before returning).
    pub fn openWithListener(a: std.mem.Allocator, listener: *TcpListener, cfg: *const Tb5Config, err_buf: []u8) !*TcpEpFabric {
        defer listener.close();
        var allowed_addr: ?u32 = null;
        if (cfg.allowed_peer_ip) |ap| {
            const ap_s = std.mem.span(ap);
            if (ap_s.len > 0) {
                var tmp: u32 = 0;
                if (inet_pton(std.c.AF.INET, ap, &tmp) != 1) {
                    setErrMsg(err_buf, "invalid allowed_peer_ip '{s}'", .{ap_s});
                    return error.InvalidAllowPeer;
                }
                allowed_addr = tmp;
            }
        }

        const fab = try a.create(TcpEpFabric);
        fab.* = .{
            .a = a,
            .num_lanes = MAX_LANES,
            .timeout_ms = if (cfg.timeout_ms != 0) cfg.timeout_ms else 15000,
        };
        errdefer fab.close();

        const expected_tok: []const u8 = if (cfg.auth_token != null and cfg.auth_token_len > 0)
            cfg.auth_token.?[0..cfg.auth_token_len]
        else
            &.{};

        var accepted: u32 = 0;
        var active_session: ?u32 = null;
        while (accepted < MAX_LANES) {
            var peer: std.c.sockaddr.in = undefined;
            var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
            const cfd = std.c.accept(listener.fd, @ptrCast(&peer), &peer_len);
            if (cfd < 0) {
                if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                setErrMsg(err_buf, "TCP EP bootstrap accept() failed", .{});
                return error.AcceptFailed;
            }
            if (allowed_addr) |want| {
                if (peer.addr != want) {
                    std.log.warn("ep_tcp: ignored bootstrap connect from disallowed peer", .{});
                    _ = std.c.close(cfd);
                    continue;
                }
            }
            applyTcpSockOpts(cfd, 2000, false); // strict 2s pre-auth read timeout

            var hi: TcpBootHello = undefined;
            if (!recvAllFd(cfd, std.mem.asBytes(&hi)) or
                hi.magic != TCP_EP_MAGIC or
                hi.version != TCP_EP_VERSION or
                hi.token_len > 256 or
                hi.lane_id >= MAX_LANES or
                hi.num_lanes != MAX_LANES)
            {
                std.log.warn("ep_tcp: ignored malformed/probe bootstrap connection (continuing to listen)", .{});
                _ = std.c.close(cfd);
                continue;
            }
            var tok_buf: [256]u8 = @splat(0);
            if (hi.token_len > 0 and !recvAllFd(cfd, tok_buf[0..hi.token_len])) {
                std.log.warn("ep_tcp: ignored truncated bootstrap token (continuing to listen)", .{});
                _ = std.c.close(cfd);
                continue;
            }
            const got_tok = tok_buf[0..hi.token_len];
            if (!ctTokenEq(expected_tok, got_tok)) {
                var resp: TcpBootResp = .{ .status = 1, .num_lanes = 0 };
                _ = sendAllFd(cfd, std.mem.asBytes(&resp));
                std.log.warn("ep_tcp: rejected unauthorized bootstrap attempt (continuing to listen)", .{});
                _ = std.c.close(cfd);
                continue;
            }
            if (!compatEqual(hi.compat, cfg.compat)) {
                var resp: TcpBootResp = .{ .status = 3, .num_lanes = 0 };
                _ = sendAllFd(cfd, std.mem.asBytes(&resp));
                _ = std.c.close(cfd);
                setErrMsg(err_buf, "TCP EP Rank 0 model/layer/kernel config mismatch (peer H={d} E={d} start={d} layers={d} flags=0x{x} vs local H={d} E={d} start={d} layers={d} flags=0x{x})", .{
                    hi.compat.hidden,
                    hi.compat.experts,
                    hi.compat.start_layer,
                    hi.compat.num_layers,
                    hi.compat.compat_flags,
                    cfg.compat.hidden,
                    cfg.compat.experts,
                    cfg.compat.start_layer,
                    cfg.compat.num_layers,
                    cfg.compat.compat_flags,
                });
                return error.ModelCompatMismatch;
            }
            if (active_session) |sid| {
                if (hi.session_id != sid) {
                    if (hi.lane_id == 0) {
                        // A new authenticated Rank 0 session is retrying; reset any partial prior session.
                        fab.closeSockets();
                        accepted = 0;
                        active_session = hi.session_id;
                    } else {
                        var resp: TcpBootResp = .{ .status = 2, .num_lanes = 0 };
                        _ = sendAllFd(cfd, std.mem.asBytes(&resp));
                        _ = std.c.close(cfd);
                        continue;
                    }
                } else if (fab.fds[hi.lane_id] >= 0) {
                    var resp: TcpBootResp = .{ .status = 2, .num_lanes = 0 };
                    _ = sendAllFd(cfd, std.mem.asBytes(&resp));
                    _ = std.c.close(cfd);
                    continue;
                }
            } else {
                active_session = hi.session_id;
            }

            applyTcpSockOpts(cfd, fab.timeout_ms, true);
            var resp: TcpBootResp = .{ .status = 0, .num_lanes = MAX_LANES };
            if (!sendAllFd(cfd, std.mem.asBytes(&resp))) {
                _ = std.c.close(cfd);
                setErrMsg(err_buf, "TCP EP failed sending bootstrap response on lane {d}", .{hi.lane_id});
                return error.HandshakeFailed;
            }
            fab.fds[hi.lane_id] = cfd;
            accepted += 1;
        }
        return fab;
    }

    pub fn open(a: std.mem.Allocator, cfg: *const Tb5Config, err_buf: []u8) !*TcpEpFabric {
        const timeout_ms: u32 = if (cfg.timeout_ms != 0) cfg.timeout_ms else 15000;
        if (cfg.is_rank0 == 0) {
            const bind_ip = cfg.bind_ip orelse {
                setErrMsg(err_buf, "Rank 1 requires an explicit non-empty --rdma-bind IPv4 address", .{});
                return error.InvalidBindIp;
            };
            var listener = try TcpListener.bind(bind_ip, cfg.port, err_buf);
            return openWithListener(a, &listener, cfg, err_buf);
        }

        // Rank 0: connect all 3 lanes to Rank 1 with shared session_id
        const peer_ip = cfg.peer_ip orelse {
            setErrMsg(err_buf, "Rank 0 requires a non-empty --rdma-peer host/IP", .{});
            return error.InvalidPeerIp;
        };
        const fab = try a.create(TcpEpFabric);
        fab.* = .{
            .a = a,
            .num_lanes = MAX_LANES,
            .timeout_ms = timeout_ms,
        };
        errdefer fab.close();

        const sid_raw: u32 = @truncate(nowNs() ^ (@as(u64, @intCast(@max(getpid(), 1))) << 17));
        const session_id: u32 = if (sid_raw == 0) 1 else sid_raw;
        const tok_slice: []const u8 = if (cfg.auth_token != null and cfg.auth_token_len > 0)
            cfg.auth_token.?[0..cfg.auth_token_len]
        else
            &.{};

        for (0..MAX_LANES) |li| {
            const wall_ms: u64 = if (li == 0) @max(@as(u64, timeout_ms), 15000) else @max(@as(u64, timeout_ms), 5000);
            const fd = tcpConnectRetry(peer_ip, cfg.port, wall_ms, err_buf);
            if (fd < 0) return error.ConnectFailed;
            fab.fds[li] = fd;

            var hi: TcpBootHello = .{
                .lane_id = @intCast(li),
                .num_lanes = MAX_LANES,
                .token_len = @intCast(tok_slice.len),
                .session_id = session_id,
                .compat = cfg.compat,
            };
            if (!sendAllFd(fd, std.mem.asBytes(&hi)) or
                (tok_slice.len > 0 and !sendAllFd(fd, tok_slice)))
            {
                setErrMsg(err_buf, "TCP EP bootstrap hello send failed on lane {d}", .{li});
                return error.HandshakeFailed;
            }
            var resp: TcpBootResp = undefined;
            if (!recvAllFd(fd, std.mem.asBytes(&resp))) {
                setErrMsg(err_buf, "TCP EP bootstrap hello response failed on lane {d} (check --allow-peer and shared --token)", .{li});
                return error.HandshakeFailed;
            }
            if (resp.status == 1) {
                setErrMsg(err_buf, "TCP EP peer rejected shared-secret auth token", .{});
                return error.Unauthorized;
            }
            if (resp.status == 3) {
                setErrMsg(err_buf, "TCP EP peer model/layer/kernel config mismatch (verify identical checkpoint, --start-layer, and env flags on both Macs)", .{});
                return error.ModelCompatMismatch;
            }
            if (resp.status != 0 or resp.num_lanes != MAX_LANES) {
                setErrMsg(err_buf, "TCP EP peer handshake rejected (status={d}, lanes={d})", .{ resp.status, resp.num_lanes });
                return error.HandshakeFailed;
            }
            applyTcpSockOpts(fd, timeout_ms, true);
        }
        return fab;
    }

    fn writeSpan(
        self: *TcpEpFabric,
        fd: c_int,
        hdr_opt: ?*const TcpFrameHdr,
        iovs: []const Tb5Iov,
        payload_start: usize,
        payload_end: usize,
        deadline_ns: u64,
    ) c_int {
        // Build up to 9 iovecs (optional 16B header + up to 8 payload segments)
        var vecs: [9]std.posix.iovec_const = undefined;
        var nv: usize = 0;
        if (hdr_opt) |h| {
            vecs[nv] = .{ .base = @ptrCast(h), .len = @sizeOf(TcpFrameHdr) };
            nv += 1;
        }
        var skip: usize = payload_start;
        var rem: usize = payload_end - payload_start;
        for (iovs) |iv| {
            if (rem == 0) break;
            if (skip >= iv.len) {
                skip -= iv.len;
                continue;
            }
            const avail = iv.len - skip;
            const take = @min(avail, rem);
            const base_ptr: [*]const u8 = @ptrCast(iv.base.?);
            vecs[nv] = .{ .base = base_ptr + skip, .len = take };
            nv += 1;
            skip = 0;
            rem -= take;
        }

        var idx: usize = 0;
        while (idx < nv) {
            if (self.isPeerDead()) return -32;
            const n = std.c.writev(fd, @ptrCast(&vecs[idx]), @intCast(nv - idx));
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR)) continue;
                if (isAgainErr(err)) {
                    switch (pollFdDeadline(fd, std.c.POLL.OUT, deadline_ns, &self.peer_dead)) {
                        .ready => continue,
                        .dead => return -32,
                        .timeout => {
                            self.markDead();
                            return -60; // ETIMEDOUT
                        },
                        .err => {
                            self.markDead();
                            return -5; // EIO
                        },
                    }
                }
                self.markDead();
                return -5;
            }
            if (n == 0) {
                self.markDead();
                return -32;
            }
            var adv: usize = @intCast(n);
            while (idx < nv and adv >= vecs[idx].len) {
                adv -= vecs[idx].len;
                idx += 1;
            }
            if (idx < nv and adv > 0) {
                vecs[idx].base += adv;
                vecs[idx].len -= adv;
            }
        }
        return 0;
    }

    pub fn sendStart(self: *TcpEpFabric, lane: u32, iovs: []const Tb5Iov, st: *TcpSendState) c_int {
        if (lane >= self.num_lanes or iovs.len == 0 or iovs.len > 8) return -22; // EINVAL
        if (self.isPeerDead()) return -32; // EPIPE
        var total: usize = 0;
        for (iovs) |iv| total += iv.len;
        if (total == 0 or total > TB5_MAX_MSG_BYTES) return -22;

        self.lane_tx_msg_id[lane] +%= 1;
        if (self.lane_tx_msg_id[lane] == 0) self.lane_tx_msg_id[lane] = 1;
        const msg_id = self.lane_tx_msg_id[lane];

        st.* = .{
            .lane = lane,
            .msg_id = msg_id,
            .total_bytes = @intCast(total),
            .bytes_sent = 0,
            .niov = @intCast(iovs.len),
            .active = true,
        };
        for (iovs, 0..) |iv, i| st.iovs[i] = iv;

        const hdr: TcpFrameHdr = .{
            .lane = lane,
            .msg_id = msg_id,
            .payload_bytes = @intCast(total),
        };
        const first_end = @min(total, TCP_START_CHUNK_BYTES);
        const deadline = nowNs() + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
        const rc = self.writeSpan(self.fds[lane], &hdr, st.iovs[0..st.niov], 0, first_end, deadline);
        if (rc != 0) {
            st.active = false;
            return rc;
        }
        st.bytes_sent = first_end;
        return 0;
    }

    pub fn sendFinish(self: *TcpEpFabric, st: *TcpSendState) c_int {
        if (!st.active) return -22;
        defer st.active = false;
        if (st.bytes_sent >= st.total_bytes) return 0;
        const deadline = nowNs() + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
        const rc = self.writeSpan(self.fds[st.lane], null, st.iovs[0..st.niov], st.bytes_sent, st.total_bytes, deadline);
        if (rc == 0) st.bytes_sent = st.total_bytes;
        return rc;
    }

    pub fn sendIov(self: *TcpEpFabric, lane: u32, iovs: []const Tb5Iov) c_int {
        var st: TcpSendState = .{};
        const rc = self.sendStart(lane, iovs, &st);
        if (rc != 0) return rc;
        return self.sendFinish(&st);
    }

    fn readExactDeadline(self: *TcpEpFabric, fd: c_int, dst: []u8, deadline_ns: u64) c_int {
        var off: usize = 0;
        while (off < dst.len) {
            switch (pollFdDeadline(fd, std.c.POLL.IN, deadline_ns, &self.peer_dead)) {
                .ready => {},
                .dead => return -32,
                .timeout => {
                    self.markDead();
                    return -60;
                },
                .err => {
                    self.markDead();
                    return -5;
                },
            }
            const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR) or isAgainErr(err)) continue;
                self.markDead();
                return -5;
            }
            if (n == 0) {
                self.markDead();
                return -32;
            }
            off += @intCast(n);
        }
        return 0;
    }

    pub fn recvIov(self: *TcpEpFabric, lane: u32, iovs: []const Tb5Iov, out_bytes: ?*u32, idle_wait: bool) c_int {
        if (lane >= self.num_lanes or iovs.len == 0 or iovs.len > 8) return -22;
        if (self.isPeerDead()) return if (idle_wait) 1 else -32;

        const fd = self.fds[lane];
        var cap_bytes: usize = 0;
        for (iovs) |iv| cap_bytes += iv.len;

        var hdr: TcpFrameHdr = undefined;
        const hdr_bytes = std.mem.asBytes(&hdr);

        if (idle_wait) {
            // Wait indefinitely for the first byte while waking periodically to detect peer EOF / markDead.
            var got_first: usize = 0;
            while (got_first == 0) {
                if (self.isPeerDead()) return 1;
                var pfd = [1]std.posix.pollfd{.{ .fd = fd, .events = std.c.POLL.IN, .revents = 0 }};
                const pr = std.c.poll(&pfd, 1, 200);
                if (pr < 0) {
                    if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                    self.markDead();
                    return -5;
                }
                if (pr == 0) continue;
                if ((pfd[0].revents & (std.c.POLL.ERR | std.c.POLL.NVAL)) != 0) {
                    self.markDead();
                    return 1;
                }
                const n = std.c.recv(fd, hdr_bytes.ptr, hdr_bytes.len, 0);
                if (n < 0) {
                    const err = std.c._errno().*;
                    if (err == @backingInt(std.c.E.INTR) or isAgainErr(err)) continue;
                    self.markDead();
                    return 1;
                }
                if (n == 0) {
                    self.markDead();
                    return 1; // clean peer disconnect
                }
                got_first = @intCast(n);
            }
            if (got_first < hdr_bytes.len) {
                const hdr_deadline = nowNs() + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
                const rc = self.readExactDeadline(fd, hdr_bytes[got_first..], hdr_deadline);
                if (rc != 0) return rc;
            }
        } else {
            const deadline = nowNs() + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
            const rc = self.readExactDeadline(fd, hdr_bytes, deadline);
            if (rc != 0) return rc;
        }

        if (hdr.magic != TCP_FRAME_MAGIC or hdr.lane != lane) {
            std.log.err("ep_tcp: bad frame header magic=0x{x} lane={d}!={d}", .{ hdr.magic, hdr.lane, lane });
            self.markDead();
            return -71; // EPROTO
        }
        if (hdr.payload_bytes == 0 or hdr.payload_bytes > cap_bytes or hdr.payload_bytes > TB5_MAX_MSG_BYTES) {
            std.log.err("ep_tcp: bad payload_bytes={d} (cap={d})", .{ hdr.payload_bytes, cap_bytes });
            self.markDead();
            return -90; // EMSGSIZE
        }

        // Read exact payload_bytes directly into caller iovs via readv
        var vecs: [8]std.posix.iovec = undefined;
        var nv: usize = 0;
        var rem: usize = hdr.payload_bytes;
        for (iovs) |iv| {
            if (rem == 0) break;
            if (iv.len == 0) continue;
            const take = @min(iv.len, rem);
            vecs[nv] = .{ .base = @ptrCast(iv.base.?), .len = take };
            nv += 1;
            rem -= take;
        }

        const payload_deadline = nowNs() + @as(u64, self.timeout_ms) * std.time.ns_per_ms;
        var idx: usize = 0;
        while (idx < nv) {
            switch (pollFdDeadline(fd, std.c.POLL.IN, payload_deadline, &self.peer_dead)) {
                .ready => {},
                .dead => return -32,
                .timeout => {
                    self.markDead();
                    return -60;
                },
                .err => {
                    self.markDead();
                    return -5;
                },
            }
            const n = readv(fd, @ptrCast(&vecs[idx]), @intCast(nv - idx));
            if (n < 0) {
                const err = std.c._errno().*;
                if (err == @backingInt(std.c.E.INTR) or isAgainErr(err)) continue;
                self.markDead();
                return -5;
            }
            if (n == 0) {
                self.markDead();
                return -32;
            }
            var adv: usize = @intCast(n);
            while (idx < nv and adv >= vecs[idx].len) {
                adv -= vecs[idx].len;
                idx += 1;
            }
            if (idx < nv and adv > 0) {
                vecs[idx].base += adv;
                vecs[idx].len -= adv;
            }
        }
        if (out_bytes) |ob| ob.* = hdr.payload_bytes;
        return 0;
    }
};

// ============================================================================
// Unified EP=2 Fabric Handle (TB5 RDMA or Hardened 3-Lane TCP)
// ============================================================================
pub const EpSendState = struct {
    rdma: Tb5SendState = .{},
    tcp: TcpSendState = .{},
};

pub const EpFabric = union(enum) {
    rdma: *Tb5Fabric,
    tcp: *TcpEpFabric,

    pub fn openTcp(a: std.mem.Allocator, cfg: *const Tb5Config, err_buf: []u8) !EpFabric {
        return .{ .tcp = try TcpEpFabric.open(a, cfg, err_buf) };
    }

    pub fn openRdma(cfg: *const Tb5Config, err_buf: []u8) !EpFabric {
        var fab: ?*Tb5Fabric = null;
        const rc = tb5_fabric_open(cfg, &fab, err_buf.ptr, err_buf.len);
        if (rc != 0 or fab == null) return error.RdmaInitFailed;
        return .{ .rdma = fab.? };
    }

    pub fn open(a: std.mem.Allocator, mode: EpTransportMode, cfg: *const Tb5Config, err_buf: []u8) !EpFabric {
        return switch (mode) {
            .tcp => openTcp(a, cfg, err_buf),
            .rdma => openRdma(cfg, err_buf),
            .auto => blk: {
                if (tb5_rdma_available() != 0 and cfg.num_devs > 0) {
                    var chk_err: [256]u8 = @splat(0);
                    if (tb5_check_devices_gid(&cfg.dev_names, cfg.num_devs, cfg.gid_index, &chk_err, chk_err.len) == 0) {
                        break :blk try openRdma(cfg, err_buf);
                    }
                    std.log.warn("ep_transport=auto: TB5 RDMA unavailable ({s}); falling back to plain TCP EP=2", .{
                        std.mem.sliceTo(&chk_err, 0),
                    });
                } else {
                    std.log.warn("ep_transport=auto: Apple librdma unavailable; falling back to plain TCP EP=2", .{});
                }
                break :blk try openTcp(a, cfg, err_buf);
            },
        };
    }

    pub fn close(self: EpFabric) void {
        switch (self) {
            .rdma => |f| tb5_fabric_close(f),
            .tcp => |f| f.close(),
        }
    }

    pub fn markDead(self: EpFabric) void {
        switch (self) {
            .rdma => |f| tb5_fabric_mark_dead(f),
            .tcp => |f| f.markDead(),
        }
    }

    pub fn numDevs(self: EpFabric) u32 {
        return switch (self) {
            .rdma => |f| tb5_fabric_num_devs(f),
            .tcp => |f| f.numDevs(),
        };
    }

    pub fn numLanes(self: EpFabric) u32 {
        return switch (self) {
            .rdma => |f| tb5_fabric_num_lanes(f),
            .tcp => |f| f.numLanes(),
        };
    }

    pub fn peerAlive(self: EpFabric) bool {
        return switch (self) {
            .rdma => |f| tb5_fabric_peer_alive(f) != 0,
            .tcp => |f| f.peerAlive(),
        };
    }

    pub fn transportName(self: EpFabric) []const u8 {
        return switch (self) {
            .rdma => "rdma",
            .tcp => "tcp",
        };
    }

    pub fn sendStart(self: EpFabric, lane: u32, iovs: []const Tb5Iov, st: *EpSendState) c_int {
        return switch (self) {
            .rdma => |f| tb5_send_start(f, lane, iovs.ptr, @intCast(iovs.len), &st.rdma),
            .tcp => |f| f.sendStart(lane, iovs, &st.tcp),
        };
    }

    pub fn sendFinish(self: EpFabric, st: *EpSendState) c_int {
        return switch (self) {
            .rdma => |f| tb5_send_finish(f, &st.rdma),
            .tcp => |f| f.sendFinish(&st.tcp),
        };
    }

    pub fn sendIov(self: EpFabric, lane: u32, iovs: []const Tb5Iov) c_int {
        return switch (self) {
            .rdma => |f| tb5_send_iov(f, lane, iovs.ptr, @intCast(iovs.len)),
            .tcp => |f| f.sendIov(lane, iovs),
        };
    }

    pub fn recvIov(self: EpFabric, lane: u32, iovs: []const Tb5Iov, out_bytes: ?*u32, idle_wait: bool) c_int {
        return switch (self) {
            .rdma => |f| tb5_recv_iov(f, lane, iovs.ptr, @intCast(iovs.len), out_bytes, if (idle_wait) 1 else 0),
            .tcp => |f| f.recvIov(lane, iovs, out_bytes, idle_wait),
        };
    }
};

/// Canonical EP expert-range and 8-group binary tree partition for DS41 Metal kernels.
///
/// Single-Mac (`ep_world == 1`) reduces 8 groups of `E/8` experts in a binary tree:
///   `bfloat( ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7)) )`
///
/// EP=2 splits cleanly at the root of that exact binary tree:
///   - Rank 0 (`[0, E/2)`): `grp_start = 0, grp_count = 4` -> FP32 `((p0+p1)+(p2+p3))`
///   - Rank 1 (`[E/2, E)`): `grp_start = 4, grp_count = 4` -> FP32 `((p4+p5)+(p6+p7))`
///   - Final combine on Rank 0: `bf16_rne(y0_f32 + y1_f32)` -> mathematically 0-ULP bit-exact!
pub const EpPartition = struct {
    world: u32,
    rank: u32,
    first: u32,
    last: u32,
    per_group: u32,
    grp_start: u32,
    grp_count: u32,

    pub fn init(num_experts: u32, ep_world: u32, ep_rank: u32) !EpPartition {
        if (ep_world != 1 and ep_world != 2) return error.InvalidEpWorld;
        if (ep_rank >= ep_world) return error.InvalidEpRank;
        if (num_experts == 0) return error.UnsupportedExpertCount;
        if (ep_world == 1) {
            return .{
                .world = 1,
                .rank = 0,
                .first = 0,
                .last = num_experts,
                .per_group = if (num_experts >= 8) num_experts / 8 else 1,
                .grp_start = 0,
                .grp_count = 8,
            };
        }
        if ((num_experts % 8) != 0) return error.UnsupportedExpertCount;
        const per_group = num_experts / 8;
        const half = num_experts / 2;
        return .{
            .world = 2,
            .rank = ep_rank,
            .first = if (ep_rank == 0) 0 else half,
            .last = if (ep_rank == 0) half else num_experts,
            .per_group = per_group,
            .grp_start = if (ep_rank == 0) 0 else 4,
            .grp_count = 4,
        };
    }

    pub inline fn ownsExpert(self: EpPartition, eid: u32) bool {
        return eid >= self.first and eid < self.last;
    }

    pub inline fn count(self: EpPartition) u32 {
        return self.last - self.first;
    }

    /// True when this rank should wire only its local expert subset into per-layer arenas
    /// instead of mapping full unsharded safetensors shards (~69.2 GiB/Mac for DS41 EP=2).
    pub inline fn usesShardedArenas(self: EpPartition) bool {
        return self.world > 1;
    }

    /// Compute exact per-rank routed-expert byte footprint across `num_layers` layers
    /// given the per-expert packed byte size (MXFP4 w1+s1+w3+s3+w2+s2).
    pub inline fn wiredExpertBytes(self: EpPartition, per_expert_bytes: u64, num_layers: u32) u64 {
        return per_expert_bytes * @as(u64, self.count()) * @as(u64, num_layers);
    }
};

/// Returns true if any expert ID in `ids[0..n]` falls in `[first, last)`.
pub fn hasOwnedExpert(ids: [*]const u32, n: usize, first: u32, last: u32) bool {
    for (0..n) |i| {
        const e = ids[i];
        if (e >= first and e < last) return true;
    }
    return false;
}

/// Scalar bit-exact IEEE-754 FP32 -> BF16 round-to-nearest-even (matches Metal `bfloat(float)`).
pub inline fn bf16RoundScalar(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if ((b & 0x7fff_ffff) > 0x7f80_0000) return 0x7fc0;
    return @truncate((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

/// Bit-exact SIMD FP32+FP32 -> BF16 round-to-nearest-even reducer:
/// `dst[i] = bf16_rne(a[i] + b[i])`.
pub fn reduceF32PairToBf16(a: [*]const f32, b: [*]const f32, dst: [*]u16, n: usize) void {
    const VF = @Vector(8, f32);
    const VU = @Vector(8, u32);
    const VU16 = @Vector(8, u16);
    const mask_abs: VU = @splat(0x7fff_ffff);
    const inf_bits: VU = @splat(0x7f80_0000);
    const round_base: VU = @splat(0x0000_7fff);
    const one_u32: VU = @splat(1);
    const shift16: @Vector(8, u5) = @splat(16);
    const qnan_u16: VU16 = @splat(0x7fc0);

    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const va: VF = a[i..][0..8].*;
        const vb: VF = b[i..][0..8].*;
        const sum: VF = va + vb;
        const bits: VU = @bitCast(sum);
        const is_nan = (bits & mask_abs) > inf_bits;
        const lsb = (bits >> shift16) & one_u32;
        const rounded: VU = (bits +% round_base +% lsb) >> shift16;
        const trunc: VU16 = @truncate(rounded);
        dst[i..][0..8].* = @select(u16, is_nan, qnan_u16, trunc);
    }
    while (i < n) : (i += 1) {
        dst[i] = bf16RoundScalar(a[i] + b[i]);
    }
}

/// Bit-exact SIMD FP32 -> BF16 round-to-nearest-even converter (used when peer partial is all-zero).
pub fn convertF32ToBf16(a: [*]const f32, dst: [*]u16, n: usize) void {
    const VF = @Vector(8, f32);
    const VU = @Vector(8, u32);
    const VU16 = @Vector(8, u16);
    const mask_abs: VU = @splat(0x7fff_ffff);
    const inf_bits: VU = @splat(0x7f80_0000);
    const round_base: VU = @splat(0x0000_7fff);
    const one_u32: VU = @splat(1);
    const shift16: @Vector(8, u5) = @splat(16);
    const qnan_u16: VU16 = @splat(0x7fc0);

    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const va: VF = a[i..][0..8].*;
        const bits: VU = @bitCast(va);
        const is_nan = (bits & mask_abs) > inf_bits;
        const lsb = (bits >> shift16) & one_u32;
        const rounded: VU = (bits +% round_base +% lsb) >> shift16;
        const trunc: VU16 = @truncate(rounded);
        dst[i..][0..8].* = @select(u16, is_nan, qnan_u16, trunc);
    }
    while (i < n) : (i += 1) {
        dst[i] = bf16RoundScalar(a[i]);
    }
}

pub const ParsedDevs = struct {
    names: [MAX_DEVS][64:0]u8 = @splat(@splat(0)),
    count: u32 = 0,

    pub fn parseCsv(csv: []const u8) !ParsedDevs {
        var out: ParsedDevs = .{};
        var it = std.mem.splitScalar(u8, csv, ',');
        while (it.next()) |raw| {
            const tok = std.mem.trim(u8, raw, " \t\r\n");
            if (tok.len == 0) continue;
            if (out.count >= MAX_DEVS) return error.TooManyRdmaDevs;
            if (tok.len >= 63) return error.RdmaDevNameTooLong;
            for (0..out.count) |prev| {
                if (std.mem.eql(u8, std.mem.sliceTo(&out.names[prev], 0), tok)) {
                    return error.DuplicateRdmaDevice;
                }
            }
            @memcpy(out.names[out.count][0..tok.len], tok);
            out.names[out.count][tok.len] = 0;
            out.count += 1;
        }
        if (out.count == 0) return error.NoRdmaDevs;
        return out;
    }

    pub fn cPtrs(self: *const ParsedDevs) [MAX_DEVS]?[*:0]const u8 {
        var ptrs: [MAX_DEVS]?[*:0]const u8 = .{ null, null, null, null };
        for (0..self.count) |i| {
            ptrs[i] = @ptrCast(&self.names[i]);
        }
        return ptrs;
    }
};

// ============================================================================
// Unit Tests (Debug & ReleaseFast)
// ============================================================================
test "EpPartition splits 384 experts across canonical 8-group binary tree" {
    const p1 = try EpPartition.init(384, 1, 0);
    try std.testing.expectEqual(@as(u32, 0), p1.first);
    try std.testing.expectEqual(@as(u32, 384), p1.last);
    try std.testing.expectEqual(@as(u32, 48), p1.per_group);
    try std.testing.expectEqual(@as(u32, 0), p1.grp_start);
    try std.testing.expectEqual(@as(u32, 8), p1.grp_count);

    const r0 = try EpPartition.init(384, 2, 0);
    try std.testing.expectEqual(@as(u32, 0), r0.first);
    try std.testing.expectEqual(@as(u32, 192), r0.last);
    try std.testing.expectEqual(@as(u32, 0), r0.grp_start);
    try std.testing.expectEqual(@as(u32, 4), r0.grp_count);
    try std.testing.expect(r0.ownsExpert(0));
    try std.testing.expect(r0.ownsExpert(191));
    try std.testing.expect(!r0.ownsExpert(192));

    const r1 = try EpPartition.init(384, 2, 1);
    try std.testing.expectEqual(@as(u32, 192), r1.first);
    try std.testing.expectEqual(@as(u32, 384), r1.last);
    try std.testing.expectEqual(@as(u32, 4), r1.grp_start);
    try std.testing.expectEqual(@as(u32, 4), r1.grp_count);
    try std.testing.expect(!r1.ownsExpert(191));
    try std.testing.expect(r1.ownsExpert(192));
    try std.testing.expect(r1.ownsExpert(383));

    try std.testing.expectError(error.InvalidEpWorld, EpPartition.init(384, 3, 0));
    try std.testing.expectError(error.InvalidEpRank, EpPartition.init(384, 2, 2));

    // World=1 accepts non-multiple-of-8 expert counts; World=2 rejects them
    const p_non8 = try EpPartition.init(10, 1, 0);
    try std.testing.expectEqual(@as(u32, 10), p_non8.last);
    try std.testing.expectError(error.UnsupportedExpertCount, EpPartition.init(10, 2, 0));
}

test "reduceF32PairToBf16 and convertF32ToBf16 match scalar RNE bit-for-bit on all edge cases" {
    const special_u32 = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x3f80_0000, // 1.0
        0x3f80_8000, // tie to even -> 0x3f80
        0x3f81_8000, // tie to even -> 0x3f82
        0xbf80_8000, // -tie to even -> 0xbf80
        0xbf81_8000, // -tie to even -> 0xbf82
        0x3f80_8001, // just above half -> 0x3f81
        0x7f7f_ffff, // max finite -> +inf in bf16
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0001, // qNaN
        0x7f80_0001, // sNaN
        0x0000_0001, // smallest subnormal
        0x3d4c_cccd, // 0.05
        0xc2f6_e979, // -123.456
        0x449a_522b, // 1234.5678
    };
    var a: [special_u32.len]f32 = undefined;
    var b: [special_u32.len]f32 = undefined;
    for (special_u32, 0..) |bits, i| {
        a[i] = @bitCast(bits);
        b[i] = if (i % 3 == 0) 0.0 else if (i % 3 == 1) @as(f32, 0.125) else @as(f32, -0.375);
    }

    var out_pair: [special_u32.len]u16 = undefined;
    var out_single: [special_u32.len]u16 = undefined;
    reduceF32PairToBf16(&a, &b, &out_pair, special_u32.len);
    convertF32ToBf16(&a, &out_single, special_u32.len);

    for (0..special_u32.len) |i| {
        try std.testing.expectEqual(bf16RoundScalar(a[i] + b[i]), out_pair[i]);
        try std.testing.expectEqual(bf16RoundScalar(a[i]), out_single[i]);
    }

    // Verify exact tie-to-even values explicitly
    try std.testing.expectEqual(@as(u16, 0x3f80), out_single[3]);
    try std.testing.expectEqual(@as(u16, 0x3f82), out_single[4]);
    try std.testing.expectEqual(@as(u16, 0xbf80), out_single[5]);
    try std.testing.expectEqual(@as(u16, 0xbf82), out_single[6]);
    try std.testing.expectEqual(@as(u16, 0x3f81), out_single[7]);
    try std.testing.expectEqual(@as(u16, 0x7f80), out_single[8]);
    try std.testing.expectEqual(@as(u16, 0x7fc0), out_single[11]);
    try std.testing.expectEqual(@as(u16, 0x7fc0), out_single[12]);
}

test "ParsedDevs parses 1 to 4 TB5 RDMA devices" {
    const d1 = try ParsedDevs.parseCsv("rdma_en2");
    try std.testing.expectEqual(@as(u32, 1), d1.count);
    try std.testing.expectEqualStrings("rdma_en2", std.mem.sliceTo(&d1.names[0], 0));

    const d4 = try ParsedDevs.parseCsv("rdma_en2, rdma_en13, rdma_en3, rdma_en4");
    try std.testing.expectEqual(@as(u32, 4), d4.count);
    try std.testing.expectEqualStrings("rdma_en13", std.mem.sliceTo(&d4.names[1], 0));
    try std.testing.expectEqualStrings("rdma_en4", std.mem.sliceTo(&d4.names[3], 0));

    try std.testing.expectError(error.TooManyRdmaDevs, ParsedDevs.parseCsv("a,b,c,d,e"));
    try std.testing.expectError(error.NoRdmaDevs, ParsedDevs.parseCsv(" , "));
    try std.testing.expectError(error.DuplicateRdmaDevice, ParsedDevs.parseCsv("rdma_en2, rdma_en13, rdma_en2"));
}

test "EpTransportMode and parseRdmaGid parse valid and reject invalid values" {
    try std.testing.expectEqual(EpTransportMode.auto, try EpTransportMode.parse("auto"));
    try std.testing.expectEqual(EpTransportMode.rdma, try EpTransportMode.parse("rdma"));
    try std.testing.expectEqual(EpTransportMode.tcp, try EpTransportMode.parse("tcp"));
    try std.testing.expectError(error.InvalidEpTransport, EpTransportMode.parse("udp"));

    try std.testing.expectEqual(@as(i32, -1), try parseRdmaGid("auto"));
    try std.testing.expectEqual(@as(i32, 0), try parseRdmaGid("0"));
    try std.testing.expectEqual(@as(i32, 2), try parseRdmaGid("2"));
    try std.testing.expectEqual(@as(i32, 255), try parseRdmaGid("255"));
    try std.testing.expectError(error.InvalidRdmaGid, parseRdmaGid("-1"));
    try std.testing.expectError(error.InvalidRdmaGid, parseRdmaGid("256"));
    try std.testing.expectError(error.InvalidRdmaGid, parseRdmaGid("foo"));
}

test "hasOwnedExpert detects empty vs active rank slices" {
    const ids_r0 = [_]u32{ 0, 10, 45, 99, 150, 191 };
    const ids_r1 = [_]u32{ 192, 200, 250, 300, 350, 383 };
    const ids_mix = [_]u32{ 5, 192, 10, 20, 30, 40 };
    try std.testing.expect(hasOwnedExpert(&ids_r0, ids_r0.len, 0, 192));
    try std.testing.expect(!hasOwnedExpert(&ids_r0, ids_r0.len, 192, 384));
    try std.testing.expect(!hasOwnedExpert(&ids_r1, ids_r1.len, 0, 192));
    try std.testing.expect(hasOwnedExpert(&ids_r1, ids_r1.len, 192, 384));
    try std.testing.expect(hasOwnedExpert(&ids_mix, ids_mix.len, 0, 192));
    try std.testing.expect(hasOwnedExpert(&ids_mix, ids_mix.len, 192, 384));
}

test "EP=2 per-rank memory sharding splits 384 experts cleanly to ~69 GiB/Mac" {
    const r0 = try EpPartition.init(384, 2, 0);
    const r1 = try EpPartition.init(384, 2, 1);
    const solo = try EpPartition.init(384, 1, 0);

    try std.testing.expect(r0.usesShardedArenas());
    try std.testing.expect(r1.usesShardedArenas());
    try std.testing.expect(!solo.usesShardedArenas());
    try std.testing.expectEqual(@as(u32, 192), r0.count());
    try std.testing.expectEqual(@as(u32, 192), r1.count());

    // Exact disjoint coverage of [0..384)
    for (0..384) |e| {
        const eid: u32 = @intCast(e);
        const o0 = r0.ownsExpert(eid);
        const o1 = r1.ownsExpert(eid);
        try std.testing.expect(o0 != o1);
        try std.testing.expectEqual(eid < 192, o0);
    }

    // DS41 MXFP4 per-expert footprint: H=5120, I=2304, 3 matrices (w1,w3,w2) * (0.5 + 1/32) bytes/elem
    const per_mat: u64 = 5120 * 2304 / 2 + 5120 * 2304 / 32;
    const per_expert: u64 = 3 * per_mat;
    const b_solo = solo.wiredExpertBytes(per_expert, 20);
    const b_r0 = r0.wiredExpertBytes(per_expert, 20);
    const b_r1 = r1.wiredExpertBytes(per_expert, 20);
    try std.testing.expectEqual(b_r0, b_r1);
    try std.testing.expectEqual(b_solo, b_r0 + b_r1);

    const gib_r0 = @as(f64, @floatFromInt(b_r0)) / @as(f64, 1 << 30);
    // ~67.2-69.5 GiB per Mac (fits inside 128 GB Mac Studio 104 GiB wired cap!)
    try std.testing.expect(gib_r0 > 65.0 and gib_r0 < 72.0);
}

test "TcpEpFabric loopback handshake validates token auth and compat strictly" {
    const a = std.testing.allocator;
    const good_tok = "hybridafd-ep2-secret-token";
    const bad_tok = "hybridafd-ep2-wrong-token!";
    const base_compat: Tb5ModelCompat = .{
        .hidden = 5120,
        .inter = 2304,
        .experts = 384,
        .topk = 6,
        .start_layer = 20,
        .num_layers = 20,
        .compat_flags = 0x0021_0003,
        .remote_mask_lo = 0xFFFF_F000_0000_0000,
        .remote_mask_hi = 0,
    };

    // 1. Bad token is rejected; Rank 1 stays alive and subsequently accepts valid token!
    {
        var l_err: [256]u8 = @splat(0);
        var listener = try TcpListener.bind("127.0.0.1", 0, &l_err);
        const port = listener.port;

        const ServerCtx = struct {
            listener: *TcpListener,
            cfg: Tb5Config,
            fab: ?*TcpEpFabric = null,
            failed: bool = false,
            fn run(self: *@This()) void {
                var e: [256]u8 = @splat(0);
                self.fab = TcpEpFabric.openWithListener(std.testing.allocator, self.listener, &self.cfg, &e) catch {
                    self.failed = true;
                    return;
                };
            }
        };

        var sctx: ServerCtx = .{
            .listener = &listener,
            .cfg = .{
                .is_rank0 = 0,
                .num_devs = 0,
                .dev_names = .{ null, null, null, null },
                .bind_ip = "127.0.0.1",
                .peer_ip = null,
                .port = port,
                .auth_token = good_tok.ptr,
                .auth_token_len = good_tok.len,
                .timeout_ms = 5000,
                .compat = base_compat,
            },
        };
        const st = try std.Thread.spawn(.{}, ServerCtx.run, .{&sctx});

        // First attempt with wrong token -> must fail with error.Unauthorized
        var bad_err: [256]u8 = @splat(0);
        const bad_cfg: Tb5Config = .{
            .is_rank0 = 1,
            .num_devs = 0,
            .dev_names = .{ null, null, null, null },
            .bind_ip = null,
            .peer_ip = "127.0.0.1",
            .port = port,
            .auth_token = bad_tok.ptr,
            .auth_token_len = bad_tok.len,
            .timeout_ms = 5000,
            .compat = base_compat,
        };
        try std.testing.expectError(error.Unauthorized, TcpEpFabric.open(a, &bad_cfg, &bad_err));

        // Second attempt with correct token -> must succeed on all 3 lanes!
        var ok_err: [256]u8 = @splat(0);
        const ok_cfg: Tb5Config = .{
            .is_rank0 = 1,
            .num_devs = 0,
            .dev_names = .{ null, null, null, null },
            .bind_ip = null,
            .peer_ip = "127.0.0.1",
            .port = port,
            .auth_token = good_tok.ptr,
            .auth_token_len = good_tok.len,
            .timeout_ms = 5000,
            .compat = base_compat,
        };
        const r0 = try TcpEpFabric.open(a, &ok_cfg, &ok_err);
        defer r0.close();
        st.join();
        try std.testing.expect(!sctx.failed);
        const r1 = sctx.fab.?;
        defer r1.close();

        try std.testing.expectEqual(@as(u32, 1), r0.numDevs());
        try std.testing.expectEqual(@as(u32, MAX_LANES), r0.numLanes());
        try std.testing.expectEqual(@as(u32, MAX_LANES), r1.numLanes());
        try std.testing.expect(r0.peerAlive());
        try std.testing.expect(r1.peerAlive());
    }

    // 2. Model compatibility mismatch fails closed on both ranks
    {
        var l_err: [256]u8 = @splat(0);
        var listener = try TcpListener.bind("127.0.0.1", 0, &l_err);
        const port = listener.port;

        const ServerCompatCtx = struct {
            listener: *TcpListener,
            cfg: Tb5Config,
            got_mismatch: bool = false,
            fn run(self: *@This()) void {
                var e: [256]u8 = @splat(0);
                _ = TcpEpFabric.openWithListener(std.testing.allocator, self.listener, &self.cfg, &e) catch |err| {
                    self.got_mismatch = (err == error.ModelCompatMismatch);
                    return;
                };
            }
        };

        var sctx: ServerCompatCtx = .{
            .listener = &listener,
            .cfg = .{
                .is_rank0 = 0,
                .num_devs = 0,
                .dev_names = .{ null, null, null, null },
                .bind_ip = "127.0.0.1",
                .peer_ip = null,
                .port = port,
                .auth_token = good_tok.ptr,
                .auth_token_len = good_tok.len,
                .timeout_ms = 5000,
                .compat = base_compat,
            },
        };
        const st = try std.Thread.spawn(.{}, ServerCompatCtx.run, .{&sctx});

        var wrong_compat = base_compat;
        wrong_compat.start_layer = 21;
        var c_err: [256]u8 = @splat(0);
        const c_cfg: Tb5Config = .{
            .is_rank0 = 1,
            .num_devs = 0,
            .dev_names = .{ null, null, null, null },
            .bind_ip = null,
            .peer_ip = "127.0.0.1",
            .port = port,
            .auth_token = good_tok.ptr,
            .auth_token_len = good_tok.len,
            .timeout_ms = 5000,
            .compat = wrong_compat,
        };
        try std.testing.expectError(error.ModelCompatMismatch, TcpEpFabric.open(a, &c_cfg, &c_err));
        st.join();
        try std.testing.expect(sctx.got_mismatch);
    }
}

test "TcpEpFabric loopback decode and prefill round-trip with 0-ULP BF16 parity" {
    const a = std.testing.allocator;
    const tok = "ep2-roundtrip-tok";
    const compat: Tb5ModelCompat = .{
        .hidden = 256,
        .inter = 128,
        .experts = 16,
        .topk = 2,
        .start_layer = 20,
        .num_layers = 20,
        .compat_flags = 3,
    };

    var l_err: [256]u8 = @splat(0);
    var listener = try TcpListener.bind("127.0.0.1", 0, &l_err);
    const port = listener.port;

    const PeerCtx = struct {
        listener: *TcpListener,
        cfg: Tb5Config,
        fab: ?*TcpEpFabric = null,
        ok: bool = false,

        fn run(self: *@This()) void {
            var e: [256]u8 = @splat(0);
            const fab = TcpEpFabric.openWithListener(std.testing.allocator, self.listener, &self.cfg, &e) catch return;
            self.fab = fab;

            // Handle 1 decode RPC on LANE_DEC0 (4 rows x 256 hidden) and 1 large prefill RPC on LANE_PREFILL (> 1 MiB!)
            // 1) Decode lane 0
            {
                const n_rows: usize = 4;
                const hidden: usize = 256;
                const elems = n_rows * hidden;
                const rx_buf = std.testing.allocator.alloc(u8, @sizeOf(EpReqHdr) + elems * 2) catch return;
                defer std.testing.allocator.free(rx_buf);
                const rx_iovs = [1]Tb5Iov{.{ .base = rx_buf.ptr, .len = rx_buf.len }};
                var got_b: u32 = 0;
                if (fab.recvIov(LANE_DEC0, &rx_iovs, &got_b, true) != 0) return;
                const req = std.mem.bytesToValue(EpReqHdr, rx_buf[0..@sizeOf(EpReqHdr)]);
                if (req.magic != EP_WIRE_MAGIC or req.op != EP_OP_MOE_DECODE or req.n_rows != n_rows) return;

                const y1 = std.testing.allocator.alloc(f32, elems) catch return;
                defer std.testing.allocator.free(y1);
                const x_u16: [*]const u16 = @ptrCast(@alignCast(rx_buf.ptr + @sizeOf(EpReqHdr)));
                for (0..elems) |i| {
                    // Deterministic peer partial f32 derived from input BF16 bits
                    y1[i] = @as(f32, @floatFromInt(x_u16[i] & 0xFF)) * 0.03125 - 1.25;
                }
                var resp: EpRespHdr = .{
                    .seq_id = req.seq_id,
                    .status = 0,
                    .flags = EP_RESP_FLAG_NONE,
                    .peer_gpu_us = 42,
                    .peer_wall_us = 55,
                };
                const tx_iovs = [2]Tb5Iov{
                    .{ .base = &resp, .len = @sizeOf(EpRespHdr) },
                    .{ .base = y1.ptr, .len = elems * 4 },
                };
                if (fab.sendIov(LANE_DEC0, &tx_iovs) != 0) return;
            }

            // 2) Prefill lane 2 (> 1 MiB payload to exercise sendStart + sendFinish streaming!)
            {
                const n_rows: usize = 256;
                const hidden: usize = 2560; // 256 * 2560 * 2 = 1,310,720 bytes (> 1 MiB!)
                const elems = n_rows * hidden;
                const rx_buf = std.testing.allocator.alloc(u8, @sizeOf(EpReqHdr) + elems * 2) catch return;
                defer std.testing.allocator.free(rx_buf);
                const rx_iovs = [1]Tb5Iov{.{ .base = rx_buf.ptr, .len = rx_buf.len }};
                var got_b: u32 = 0;
                if (fab.recvIov(LANE_PREFILL, &rx_iovs, &got_b, true) != 0) return;
                const req = std.mem.bytesToValue(EpReqHdr, rx_buf[0..@sizeOf(EpReqHdr)]);
                if (req.magic != EP_WIRE_MAGIC or req.op != EP_OP_MOE_PREFILL or req.n_rows != n_rows) return;

                const y1 = std.testing.allocator.alloc(f32, elems) catch return;
                defer std.testing.allocator.free(y1);
                const x_u16: [*]const u16 = @ptrCast(@alignCast(rx_buf.ptr + @sizeOf(EpReqHdr)));
                for (0..elems) |i| {
                    y1[i] = @as(f32, @floatFromInt(x_u16[i] & 0x7F)) * 0.0625 + 0.375;
                }
                var resp: EpRespHdr = .{
                    .seq_id = req.seq_id,
                    .status = 0,
                    .flags = EP_RESP_FLAG_NONE,
                    .peer_gpu_us = 310,
                    .peer_wall_us = 350,
                };
                const tx_iovs = [2]Tb5Iov{
                    .{ .base = &resp, .len = @sizeOf(EpRespHdr) },
                    .{ .base = y1.ptr, .len = elems * 4 },
                };
                if (fab.sendIov(LANE_PREFILL, &tx_iovs) != 0) return;
            }

            // Wait for clean EOF from Rank 0 close()
            var eof_buf: [64]u8 = undefined;
            const eof_iov = [1]Tb5Iov{.{ .base = &eof_buf, .len = eof_buf.len }};
            var ob: u32 = 0;
            const eof_rc = fab.recvIov(LANE_DEC1, &eof_iov, &ob, true);
            self.ok = (eof_rc == 1);
        }
    };

    var pctx: PeerCtx = .{
        .listener = &listener,
        .cfg = .{
            .is_rank0 = 0,
            .num_devs = 0,
            .dev_names = .{ null, null, null, null },
            .bind_ip = "127.0.0.1",
            .peer_ip = null,
            .port = port,
            .auth_token = tok.ptr,
            .auth_token_len = tok.len,
            .timeout_ms = 5000,
            .compat = compat,
        },
    };
    const pt = try std.Thread.spawn(.{}, PeerCtx.run, .{&pctx});

    var c_err: [256]u8 = @splat(0);
    const c_cfg: Tb5Config = .{
        .is_rank0 = 1,
        .num_devs = 0,
        .dev_names = .{ null, null, null, null },
        .bind_ip = null,
        .peer_ip = "127.0.0.1",
        .port = port,
        .auth_token = tok.ptr,
        .auth_token_len = tok.len,
        .timeout_ms = 5000,
        .compat = compat,
    };
    const fab = try TcpEpFabric.open(a, &c_cfg, &c_err);
    try std.testing.expectEqual(@as(u32, 1), fab.numDevs());
    try std.testing.expectEqual(@as(u32, MAX_LANES), fab.numLanes());

    // 1) Decode round-trip + 0-ULP BF16 parity check
    {
        const n_rows: usize = 4;
        const hidden: usize = 256;
        const elems = n_rows * hidden;
        const x = try a.alloc(u16, elems);
        defer a.free(x);
        const y0 = try a.alloc(f32, elems);
        defer a.free(y0);
        const y1 = try a.alloc(f32, elems);
        defer a.free(y1);
        const y_bf16 = try a.alloc(u16, elems);
        defer a.free(y_bf16);
        for (0..elems) |i| {
            x[i] = @intCast((i * 17 + 3) & 0xFFFF);
            y0[i] = @as(f32, @floatFromInt(i % 29)) * 0.125 - 0.5;
        }

        var req: EpReqHdr = .{
            .seq_id = 7,
            .op = EP_OP_MOE_DECODE,
            .flags = EP_REQ_FLAG_NONE,
            .layer_id = 20,
            .mb_id = 0,
            .n_rows = n_rows,
        };
        const tx_iovs = [2]Tb5Iov{
            .{ .base = &req, .len = @sizeOf(EpReqHdr) },
            .{ .base = x.ptr, .len = elems * 2 },
        };
        var st: TcpSendState = .{};
        try std.testing.expectEqual(@as(c_int, 0), fab.sendStart(LANE_DEC0, &tx_iovs, &st));
        try std.testing.expectEqual(@as(c_int, 0), fab.sendFinish(&st));

        var resp: EpRespHdr = undefined;
        const rx_iovs = [2]Tb5Iov{
            .{ .base = &resp, .len = @sizeOf(EpRespHdr) },
            .{ .base = y1.ptr, .len = elems * 4 },
        };
        var got_b: u32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), fab.recvIov(LANE_DEC0, &rx_iovs, &got_b, false));
        try std.testing.expectEqual(@as(u32, @sizeOf(EpRespHdr) + elems * 4), got_b);
        try std.testing.expectEqual(@as(u32, 7), resp.seq_id);
        try std.testing.expectEqual(@as(u32, 0), resp.status);
        try std.testing.expectEqual(@as(u32, 42), resp.peer_gpu_us);

        reduceF32PairToBf16(y0.ptr, y1.ptr, y_bf16.ptr, elems);
        for (0..elems) |i| {
            const expected_y1: f32 = @as(f32, @floatFromInt(x[i] & 0xFF)) * 0.03125 - 1.25;
            try std.testing.expectEqual(bf16RoundScalar(y0[i] + expected_y1), y_bf16[i]);
        }
    }

    // 2) Prefill round-trip (> 1 MiB) + 0-ULP BF16 parity check
    {
        const n_rows: usize = 256;
        const hidden: usize = 2560;
        const elems = n_rows * hidden;
        const x = try a.alloc(u16, elems);
        defer a.free(x);
        const y0 = try a.alloc(f32, elems);
        defer a.free(y0);
        const y1 = try a.alloc(f32, elems);
        defer a.free(y1);
        const y_bf16 = try a.alloc(u16, elems);
        defer a.free(y_bf16);
        for (0..elems) |i| {
            x[i] = @intCast((i * 31 + 11) & 0xFFFF);
            y0[i] = @as(f32, @floatFromInt(i % 19)) * 0.0625 - 0.75;
        }

        var req: EpReqHdr = .{
            .seq_id = 8,
            .op = EP_OP_MOE_PREFILL,
            .flags = EP_REQ_FLAG_WTS_PRESCALED,
            .layer_id = 25,
            .mb_id = 0,
            .n_rows = n_rows,
        };
        const tx_iovs = [2]Tb5Iov{
            .{ .base = &req, .len = @sizeOf(EpReqHdr) },
            .{ .base = x.ptr, .len = elems * 2 },
        };
        var st: TcpSendState = .{};
        try std.testing.expectEqual(@as(c_int, 0), fab.sendStart(LANE_PREFILL, &tx_iovs, &st));
        // Confirm streaming split happened (> 1 MiB payload -> sendStart sent first 1 MiB, sendFinish sends rest)
        try std.testing.expect(st.bytes_sent < st.total_bytes);
        try std.testing.expectEqual(@as(c_int, 0), fab.sendFinish(&st));

        var resp: EpRespHdr = undefined;
        const rx_iovs = [2]Tb5Iov{
            .{ .base = &resp, .len = @sizeOf(EpRespHdr) },
            .{ .base = y1.ptr, .len = elems * 4 },
        };
        var got_b: u32 = 0;
        try std.testing.expectEqual(@as(c_int, 0), fab.recvIov(LANE_PREFILL, &rx_iovs, &got_b, false));
        try std.testing.expectEqual(@as(u32, @sizeOf(EpRespHdr) + elems * 4), got_b);
        try std.testing.expectEqual(@as(u32, 8), resp.seq_id);
        try std.testing.expectEqual(@as(u32, 310), resp.peer_gpu_us);

        reduceF32PairToBf16(y0.ptr, y1.ptr, y_bf16.ptr, elems);
        for (0..elems) |i| {
            const expected_y1: f32 = @as(f32, @floatFromInt(x[i] & 0x7F)) * 0.0625 + 0.375;
            try std.testing.expectEqual(bf16RoundScalar(y0[i] + expected_y1), y_bf16[i]);
        }
    }

    // Close Rank 0 so Rank 1 observes clean EOF on idle_wait
    fab.close();
    pt.join();
    try std.testing.expect(pctx.ok);
    if (pctx.fab) |rfab| rfab.close();
}
