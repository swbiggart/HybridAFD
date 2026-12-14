// SPDX-License-Identifier: Apache-2.0
//! Weightless `--probe-only` Daemon (0 GiB Model Memory, Zero Metal Pipelines).
//! Role: `performance` (never loads weights or touches inference numerics).
const std = @import("std");
const tuning_loader = @import("../tuning_loader.zig");
const common_wire = @import("../common/wire.zig");
const common_stats = @import("../common/stats.zig");
const common_hop = @import("../common/hop_opt.zig");
const net_io = @import("net_io.zig");

const Allocator = std.mem.Allocator;
const TuningConfig = tuning_loader.TuningConfig;
const WireHdr = common_wire.WireHdr;
const HelloResp = common_wire.HelloResp;
const ModelInfoResp = common_wire.ModelInfoResp;
const nowNs = common_stats.nowNs;

const AFD_WIRE_MAGIC = common_wire.AFD_WIRE_MAGIC;
const AFD3_WIRE_MAGIC = common_wire.AFD3_WIRE_MAGIC;
const AFD_STATUS_OK = common_wire.AFD_STATUS_OK;
const AFD_STATUS_UNAUTHORIZED = common_wire.AFD_STATUS_UNAUTHORIZED;
const AFD_HELLO_MAX_TOKEN_LEN = common_wire.AFD_HELLO_MAX_TOKEN_LEN;
const AFD_MAX_CTRL_PAYLOAD = common_wire.AFD_MAX_CTRL_PAYLOAD;
const AFD_MAX_BENCH_PROBE_BYTES = common_wire.AFD_MAX_BENCH_PROBE_BYTES;
const AFD_CAP_WORKER_INFO = common_wire.AFD_CAP_WORKER_INFO;
const AFD_CAP_AUTH_REQUIRED = common_wire.AFD_CAP_AUTH_REQUIRED;
const AFD_CAP_BENCH_PROBE = common_wire.AFD_CAP_BENCH_PROBE;
const AFD_CAP_TUNING_DIGEST = common_wire.AFD_CAP_TUNING_DIGEST;
const AFD_CAP_PROBE_ONLY = common_wire.AFD_CAP_PROBE_ONLY;
const SO_NOSIGPIPE = common_wire.SO_NOSIGPIPE;
const MAX_CONCURRENT_CONNS: u32 = net_io.MAX_CONCURRENT_CONNS;

const constantTimeTokenEql = net_io.constantTimeTokenEql;
const sendAll = net_io.sendAll;
const recvAll = net_io.recvAll;
const recvAllDeadline = net_io.recvAllDeadline;
const recvHdrIdleAware = net_io.recvHdrIdleAware;
const drainExactReader = net_io.drainExactReader;
const handleBenchProbeOp = net_io.handleBenchProbeOp;
const handleTuningDigestOp = net_io.handleTuningDigestOp;

// ============================================================================
// Weightless `--probe-only` Daemon (0 GiB Model Memory, Zero Metal Pipelines)
// ============================================================================
pub const ProbeDaemon = struct {
    a: Allocator,
    auth_token: ?[]const u8 = null,
    explicit_tuning_path: ?[]const u8 = null,
    host_telemetry: common_stats.HostTelemetry,
    fallback_dram_floor: f64 = 0.0,
    probe_scratch: []u8,
    probe_busy: std.atomic.Value(bool) = .init(false),
    active_rpcs: std.atomic.Value(u32) = .init(0),
    last_rpc_ns: std.atomic.Value(u64) = .init(0),
    active_conns: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),

    pub fn init(a: Allocator, token: ?[]const u8, tuning_path: ?[]const u8) !*ProbeDaemon {
        const d = try a.create(ProbeDaemon);
        errdefer a.destroy(d);
        const scratch = try a.alloc(u8, AFD_MAX_BENCH_PROBE_BYTES);
        errdefer a.free(scratch);
        @memset(scratch, 0x5A);
        const ht = common_stats.HostTelemetry.collectStatic();
        const dram_floor = TuningConfig.detectFallbackDramFloor(a, ht.chipSlug(), ht.gpu_cores);
        d.* = .{
            .a = a,
            .auth_token = token,
            .explicit_tuning_path = tuning_path,
            .host_telemetry = ht,
            .fallback_dram_floor = dram_floor,
            .probe_scratch = scratch,
        };
        return d;
    }

    pub fn buildModelInfo(d: *const ProbeDaemon) ModelInfoResp {
        var caps: u32 = AFD_CAP_WORKER_INFO | AFD_CAP_TUNING_DIGEST | AFD_CAP_PROBE_ONLY;
        if (d.auth_token != null) caps |= AFD_CAP_AUTH_REQUIRED | AFD_CAP_BENCH_PROBE;
        return .{
            .hidden_dim = 0,
            .inter_dim = 0,
            .num_experts = 0,
            .topk = 0,
            .total_layers = 0,
            .fp4_mode = 0,
            .cap_flags = caps,
            .wire_version = common_wire.AFD_PROTO_VERSION,
        };
    }

    pub fn buildWorkerInfoJson(d: *const ProbeDaemon, fd: c_int, buf: []u8) []const u8 {
        const nic = common_stats.resolveConnNicInfo(fd, &d.host_telemetry);
        const wired_limit_mb = common_stats.readWiredLimitMb();
        const swap_used_mb = common_stats.readSwapUsedMb();
        const low_power_mode = common_stats.readLowPowerMode();
        var nic_iface_esc_buf: [192]u8 = undefined;
        var nic_media_esc_buf: [320]u8 = undefined;
        const nic_iface_esc = common_stats.jsonEscapeBuf(nic.iface(), &nic_iface_esc_buf);
        const nic_media_esc = common_stats.jsonEscapeBuf(nic.media(), &nic_media_esc_buf);
        return std.fmt.bufPrint(
            buf,
            "{{\"probe_only\":true,\"chip_slug\":\"{s}\",\"sku_id\":\"{s}\",\"gpu_cores\":{d},\"total_ram_gib\":{d:.2},\"usable_wired_gib\":{d:.2},\"mac_wired_gib\":0.000,\"wired_limit_mb\":{d},\"swap_used_mb\":{d:.2},\"low_power_mode\":{},\"dram_floor_GB_s\":{d:.4},\"tuning_sha256\":\"\",\"nic_iface\":\"{s}\",\"nic_media\":\"{s}\",\"nic_mtu\":{d},\"nic_link_Gbps\":{d:.2},\"supported_quants\":[\"mxfp4\",\"nvfp4\",\"fp8\",\"bf16\"],\"tuning_loaded\":false,\"num_remote_layers\":0,\"hidden\":0,\"inter\":0,\"experts\":0,\"topk\":0,\"ep_world\":1,\"ep_rank\":0,\"ep_transport\":\"none\",\"ep_peer_rtt_p50_us\":null,\"ep_peer_bw_GB_s\":null}}",
            .{
                d.host_telemetry.chipSlug(),
                d.host_telemetry.skuId(),
                d.host_telemetry.gpu_cores,
                d.host_telemetry.total_ram_gib,
                d.host_telemetry.usable_wired_gib,
                wired_limit_mb,
                swap_used_mb,
                low_power_mode,
                d.fallback_dram_floor,
                nic_iface_esc,
                nic_media_esc,
                nic.mtu,
                nic.link_gbps,
            },
        ) catch "{}";
    }
};

pub fn handleProbeConn(d: *ProbeDaemon, fd: c_int) void {
    defer {
        _ = std.c.close(fd);
        _ = d.active_conns.fetchSub(1, .acq_rel);
    }
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
    var bsz: c_int = 4 * 1024 * 1024;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int));
    var tv_auth: std.c.timeval = .{ .sec = 2, .usec = 0 };
    var tv_io: std.c.timeval = .{ .sec = 30, .usec = 0 };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_auth, @sizeOf(std.c.timeval));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv_io, @sizeOf(std.c.timeval));

    var rx_buf: std.ArrayList(u8) = .empty;
    defer rx_buf.deinit(d.a);

    var authed: bool = (d.auth_token == null);
    const auth_deadline_ns: ?u64 = if (authed) null else (nowNs() + 3 * std.time.ns_per_s);
    if (authed) {
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
    }

    while (!d.stop.load(.acquire)) {
        var hdr: WireHdr = undefined;
        recvHdrIdleAware(fd, std.mem.asBytes(&hdr), authed, auth_deadline_ns, &d.stop) catch break;
        if (hdr.magic != AFD_WIRE_MAGIC and hdr.magic != AFD3_WIRE_MAGIC) {
            std.log.err("afd_moe_worker(probe-only): bad wire magic 0x{x}", .{hdr.magic});
            break;
        }
        const reply_magic = hdr.magic;

        if (hdr.op == common_wire.AFD_OP_HELLO) {
            if (hdr.payload_len > AFD_HELLO_MAX_TOKEN_LEN) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(d.a, hdr.payload_len) catch break;
                recvAllDeadline(fd, rx_buf.items[0..hdr.payload_len], if (authed) null else auth_deadline_ns) catch break;
            }
            const got_tok = if (hdr.payload_len > 0) rx_buf.items[0..hdr.payload_len] else "";
            const ok = if (d.auth_token) |exp| constantTimeTokenEql(exp, got_tok) else true;
            const resp: HelloResp = .{
                .status = if (ok) AFD_STATUS_OK else AFD_STATUS_UNAUTHORIZED,
                .wire_version = common_wire.AFD_PROTO_VERSION,
            };
            const rh: WireHdr = .{
                .magic = reply_magic,
                .op = common_wire.AFD_OP_HELLO,
                .flags = 0,
                .seq_id = hdr.seq_id,
                .payload_len = @sizeOf(HelloResp),
            };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&resp)) catch break;
            if (!ok) break;
            authed = true;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
            continue;
        }

        if (!authed) {
            std.log.warn("afd_moe_worker(probe-only): rejected unauthenticated op={d} before common_wire.AFD_OP_HELLO", .{hdr.op});
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
            sendAll(fd, std.mem.asBytes(&rh)) catch {};
            break;
        }

        if (hdr.op == common_wire.AFD_OP_PING) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(d.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_PING, .flags = 0, .seq_id = hdr.seq_id, .payload_len = hdr.payload_len };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            if (hdr.payload_len > 0) sendAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
        } else if (hdr.op == common_wire.AFD_OP_MODEL_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(d.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            const info = d.buildModelInfo();
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_MODEL_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(ModelInfoResp) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&info)) catch break;
        } else if (hdr.op == common_wire.AFD_OP_WORKER_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(d.a, hdr.payload_len) catch break;
                recvAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
            }
            var jbuf: [4096]u8 = undefined;
            const json_bytes = d.buildWorkerInfoJson(fd, &jbuf);
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_WORKER_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @intCast(json_bytes.len) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, json_bytes) catch break;
        } else if (hdr.op == common_wire.AFD_OP_BENCH_PROBE) {
            var p_reader = common_hop.ConnReader.init(fd);
            handleBenchProbeOp(
                &p_reader,
                reply_magic,
                hdr,
                d.auth_token != null,
                &d.active_rpcs,
                &d.last_rpc_ns,
                &d.probe_busy,
                d.probe_scratch,
            ) catch break;
        } else if (hdr.op == common_wire.AFD_OP_TUNING_DIGEST) {
            var p_reader = common_hop.ConnReader.init(fd);
            handleTuningDigestOp(
                d.a,
                &p_reader,
                reply_magic,
                hdr,
                &rx_buf,
                d.explicit_tuning_path,
                &d.host_telemetry,
                d.fallback_dram_floor,
            ) catch break;
        } else {
            // Probe-only mode rejects MOE_REQ and all inference/other ops cleanly
            std.log.warn("afd_moe_worker(probe-only): rejecting unsupported op={d} in --probe-only mode", .{hdr.op});
            const rh_err: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
            sendAll(fd, std.mem.asBytes(&rh_err)) catch {};
            break;
        }
    }
}

pub fn probeAcceptLoop(d: *ProbeDaemon, lfd: c_int, allowed_peer_addr: ?u32) void {
    while (!d.stop.load(.acquire)) {
        var peer: std.c.sockaddr.in = undefined;
        var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        const cfd = std.c.accept(lfd, @ptrCast(&peer), &peer_len);
        if (cfd < 0) {
            var backoff = std.c.timespec{ .sec = 0, .nsec = 10_000_000 };
            _ = std.c.nanosleep(&backoff, null);
            continue;
        }
        if (allowed_peer_addr) |want_addr| {
            if (peer.addr != want_addr) {
                std.log.warn("afd_moe_worker(probe-only): rejected connection from disallowed peer", .{});
                _ = std.c.close(cfd);
                continue;
            }
        }
        const prev_conns = d.active_conns.fetchAdd(1, .acq_rel);
        if (prev_conns >= MAX_CONCURRENT_CONNS) {
            _ = d.active_conns.fetchSub(1, .acq_rel);
            _ = std.c.close(cfd);
            continue;
        }
        const t = std.Thread.spawn(.{}, handleProbeConn, .{ d, cfd }) catch {
            _ = d.active_conns.fetchSub(1, .acq_rel);
            _ = std.c.close(cfd);
            continue;
        };
        t.detach();
    }
}
