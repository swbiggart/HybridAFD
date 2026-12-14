// SPDX-License-Identifier: Apache-2.0
//! Hardened JSON Field Parsers & Lightweight `AFD_OP_WORKER_INFO` Telemetry Poller.
//!
//! Pure telemetry/observability module split out of `afd_client.zig` (role: `performance`,
//! never invalidates numerics or accuracy fingerprints).
const std = @import("std");
const stats_http = @import("stats_http.zig");
const afd_client = @import("afd_client.zig");

pub fn parseJsonFloatField(json: []const u8, key: []const u8) ?f64 {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, needle) orelse return null;
    var i = pos + needle.len;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t')) : (i += 1) {}
    if (i >= json.len or json[i] == 'n') return null;
    const start = i;
    while (i < json.len and (json[i] == '-' or json[i] == '+' or json[i] == '.' or json[i] == 'e' or json[i] == 'E' or (json[i] >= '0' and json[i] <= '9'))) : (i += 1) {}
    if (i == start) return null;
    return std.fmt.parseFloat(f64, json[start..i]) catch null;
}

pub fn parseJsonIntField(json: []const u8, key: []const u8) ?i64 {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, needle) orelse return null;
    var i = pos + needle.len;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t')) : (i += 1) {}
    if (i >= json.len or json[i] == 'n') return null;
    const start = i;
    if (json[i] == '-') i += 1;
    while (i < json.len and json[i] >= '0' and json[i] <= '9') : (i += 1) {}
    if (i == start or (i == start + 1 and json[start] == '-')) return null;
    return std.fmt.parseInt(i64, json[start..i], 10) catch null;
}

pub fn parseJsonBoolField(json: []const u8, key: []const u8) ?bool {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, needle) orelse return null;
    var i = pos + needle.len;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t')) : (i += 1) {}
    if (std.mem.startsWith(u8, json[i..], "true")) return true;
    if (std.mem.startsWith(u8, json[i..], "false")) return false;
    return null;
}

pub fn parseJsonHexStringField(json: []const u8, key: []const u8, out: []u8) usize {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return 0;
    const pos = std.mem.indexOf(u8, json, needle) orelse return 0;
    var i = pos + needle.len;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t')) : (i += 1) {}
    if (i >= json.len or json[i] != '"') return 0;
    i += 1;
    var n: usize = 0;
    while (i < json.len and json[i] != '"' and n < out.len) : (i += 1) {
        const ch = json[i];
        if ((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F')) {
            out[n] = ch;
            n += 1;
        } else break;
    }
    return n;
}

/// Safely convert a non-negative finite float to a scaled `i64`, clamping before `@intFromFloat`
/// so extreme/malformed worker telemetry floats can never trigger UB or overflow.
pub fn safeFloatToScaledI64(val: f64, scale: f64, max_scaled: f64) ?i64 {
    if (!std.math.isFinite(val) or val < 0.0) return null;
    const scaled = @round(val * scale);
    if (!std.math.isFinite(scaled) or scaled < 0.0) return null;
    const clamped = @min(scaled, max_scaled);
    return @intFromFloat(clamped);
}

pub const WorkerInfoSnapshot = struct {
    swap_used_mb_x100: ?i64 = null,
    mac_wired_gib_x1000: ?i64 = null,
    wired_limit_mb: ?i64 = null,
    low_power_mode: ?i32 = null,
    avg_queue_wait_us_x100: ?i64 = null,
    avg_inflight_rpcs_x100: ?i64 = null,
    rdma_rtt_us_x100: ?i64 = null,
    tuning_sha_buf: [64]u8 = @splat(0),
    tuning_sha_len: usize = 0,
};

pub fn parseWorkerInfoJson(json: []const u8) WorkerInfoSnapshot {
    var out: WorkerInfoSnapshot = .{};
    if (parseJsonFloatField(json, "swap_used_mb")) |v| {
        out.swap_used_mb_x100 = safeFloatToScaledI64(v, 100.0, 1.0e15);
    }
    if (parseJsonFloatField(json, "mac_wired_gib")) |v| {
        out.mac_wired_gib_x1000 = safeFloatToScaledI64(v, 1000.0, 1.0e15);
    }
    if (parseJsonIntField(json, "wired_limit_mb")) |v| {
        if (v >= 0) out.wired_limit_mb = v;
    }
    if (parseJsonBoolField(json, "low_power_mode")) |v| {
        out.low_power_mode = if (v) 1 else 0;
    }
    if (parseJsonFloatField(json, "avg_queue_wait_us")) |v| {
        out.avg_queue_wait_us_x100 = safeFloatToScaledI64(v, 100.0, 1.0e15);
    }
    if (parseJsonFloatField(json, "avg_inflight_rpcs")) |v| {
        out.avg_inflight_rpcs_x100 = safeFloatToScaledI64(v, 100.0, 1.0e15);
    }
    if (parseJsonFloatField(json, "rdma_rtt_us")) |v| {
        out.rdma_rtt_us_x100 = safeFloatToScaledI64(v, 100.0, 1.0e15);
    }
    out.tuning_sha_len = parseJsonHexStringField(json, "tuning_sha256", &out.tuning_sha_buf);
    return out;
}

pub fn applyWorkerInfoToStats(stats: *stats_http.GlobalStats, snap: WorkerInfoSnapshot) void {
    if (snap.swap_used_mb_x100) |v| stats.worker_swap_used_mb_x100.store(v, .release);
    if (snap.mac_wired_gib_x1000) |v| stats.worker_mac_wired_gib_x1000.store(v, .release);
    if (snap.wired_limit_mb) |v| stats.worker_wired_limit_mb.store(v, .release);
    if (snap.low_power_mode) |v| stats.worker_low_power_mode.store(v, .release);
    stats.worker_avg_queue_wait_us_x100.store(snap.avg_queue_wait_us_x100 orelse -1, .release);
    stats.worker_avg_inflight_rpcs_x100.store(snap.avg_inflight_rpcs_x100 orelse -1, .release);
    stats.worker_rdma_rtt_us_x100.store(snap.rdma_rtt_us_x100 orelse -1, .release);
    if (snap.tuning_sha_len > 0) {
        @memcpy(stats.worker_tuning_sha_buf[0..snap.tuning_sha_len], snap.tuning_sha_buf[0..snap.tuning_sha_len]);
        stats.worker_tuning_sha_len.store(snap.tuning_sha_len, .release);
    }
}

/// Lightweight persistent control-socket poller for `AFD_OP_WORKER_INFO` telemetry.
/// Checks `seq_id` strictly and closes/reconnects its socket on timeout or protocol desync.
pub const WorkerTelemetry = struct {
    magic: u32 = afd_client.AFD_WIRE_MAGIC,
    auth_token: ?[]const u8 = null,
    use_env_auth: bool = true,
    ctrl_fd: c_int = -1,
    seq: u32 = 1,
    swap_used_mb_x100: i64 = -1,
    mac_wired_gib_x1000: i64 = -1,
    wired_limit_mb: i64 = -1,
    low_power_mode: i32 = -1,
    avg_queue_wait_us_x100: i64 = -1,
    avg_inflight_rpcs_x100: i64 = -1,
    rdma_rtt_us_x100: i64 = -1,
    tuning_sha_buf: [64]u8 = @splat(0),
    tuning_sha_len: usize = 0,

    pub fn closeFd(self: *WorkerTelemetry) void {
        if (self.ctrl_fd >= 0) {
            _ = std.c.close(self.ctrl_fd);
            self.ctrl_fd = -1;
        }
    }

    pub fn connect(self: *WorkerTelemetry, host_ip: []const u8, port: u16) !void {
        if (self.ctrl_fd >= 0) return;
        self.ctrl_fd = try afd_client.connectSocket(host_ip, port, .{
            .magic = self.magic,
            .auth_token = self.auth_token,
            .use_env_auth = self.use_env_auth,
            .retries = 1,
            .buf_bytes = 0,
            .busy_poll_us = 0,
            .timeout_sec = 1,
            .timeout_usec = 500_000,
        });
    }

    pub fn poll(self: *WorkerTelemetry, host_ip: []const u8, port: u16) void {
        self.pollOnce(host_ip, port) catch {
            self.closeFd();
        };
    }

    pub fn pollOnce(self: *WorkerTelemetry, host_ip: []const u8, port: u16) !void {
        try self.connect(host_ip, port);
        errdefer self.closeFd();
        const seq = self.seq;
        self.seq +%= 1;
        const h: afd_client.WireHdr = .{
            .magic = self.magic,
            .op = afd_client.AFD_OP_WORKER_INFO,
            .flags = 0,
            .seq_id = seq,
            .payload_len = 0,
        };
        try afd_client.sendAll(self.ctrl_fd, std.mem.asBytes(&h));
        var rh: afd_client.WireHdr = undefined;
        try afd_client.readAll(self.ctrl_fd, std.mem.asBytes(&rh));
        if (rh.magic != self.magic or rh.op != afd_client.AFD_OP_WORKER_INFO or rh.seq_id != seq or rh.payload_len == 0 or rh.payload_len > 8192) {
            return error.BadWorkerInfo;
        }
        var jbuf: [8192]u8 = undefined;
        const json = jbuf[0..rh.payload_len];
        try afd_client.readAll(self.ctrl_fd, json);
        const snap = parseWorkerInfoJson(json);
        if (snap.swap_used_mb_x100) |v| self.swap_used_mb_x100 = v;
        if (snap.mac_wired_gib_x1000) |v| self.mac_wired_gib_x1000 = v;
        if (snap.wired_limit_mb) |v| self.wired_limit_mb = v;
        if (snap.low_power_mode) |v| self.low_power_mode = v;
        self.avg_queue_wait_us_x100 = snap.avg_queue_wait_us_x100 orelse -1;
        self.avg_inflight_rpcs_x100 = snap.avg_inflight_rpcs_x100 orelse -1;
        self.rdma_rtt_us_x100 = snap.rdma_rtt_us_x100 orelse -1;
        if (snap.tuning_sha_len > 0) {
            @memcpy(self.tuning_sha_buf[0..snap.tuning_sha_len], snap.tuning_sha_buf[0..snap.tuning_sha_len]);
            self.tuning_sha_len = snap.tuning_sha_len;
        }
    }

    pub fn formatJson(self: *const WorkerTelemetry, buf: []u8, fallback_phys_peak_bytes: u64) []const u8 {
        const mac_wired_gib: f64 = if (self.mac_wired_gib_x1000 >= 0)
            @as(f64, @floatFromInt(self.mac_wired_gib_x1000)) / 1000.0
        else
            @as(f64, @floatFromInt(fallback_phys_peak_bytes)) / (1024.0 * 1024.0 * 1024.0);
        return stats_http.formatWorkerInfoJsonEx(
            buf,
            mac_wired_gib,
            self.swap_used_mb_x100,
            self.low_power_mode,
            self.wired_limit_mb,
            self.tuning_sha_buf[0..self.tuning_sha_len],
            .{
                .avg_queue_wait_us_x100 = self.avg_queue_wait_us_x100,
                .avg_inflight_rpcs_x100 = self.avg_inflight_rpcs_x100,
                .rdma_rtt_us_x100 = self.rdma_rtt_us_x100,
            },
        );
    }
};
