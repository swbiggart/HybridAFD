// SPDX-License-Identifier: Apache-2.0
//! Host timing, environment parsing, alignment, macOS `proc_pid_rusage` physical
//! memory footprint, host silicon telemetry, and per-connection NIC metadata helpers
//! for HybridAFD Metal workers.
const std = @import("std");
const builtin = @import("builtin");

/// Metal 4 timestamp counters use device ticks. A zero entry is invalidated
/// or unwritten. Never substitute feedback from a previous decode.
pub fn decodeTimestampUs(start: u64, end: u64, frequency: u64) !u32 {
    if (start == 0 or end <= start or frequency == 0) return error.InvalidDecodeTimestamp;
    const us = @as(f64, @floatFromInt(end - start)) * 1_000_000.0 / @as(f64, @floatFromInt(frequency));
    if (us >= 60_000_000.0) return error.InvalidDecodeTimestamp;
    return @max(@as(u32, 1), @as(u32, @intFromFloat(us + 0.5)));
}

/// A start stamp from before a gate release cannot belong to this request.
/// Include tick rounding and the independent host/device clock tolerance.
pub fn checkDecodeInterval(us: u32, host_ns: u64) !void {
    const host_us = host_ns / 1000;
    if (us == 0 or us > host_us + host_us / 20 + 2) return error.DecodeTimestampOutsideRequest;
}

test "decode span cannot include a prior command or queue gate" {
    try checkDecodeInterval(288, 350_000);
    try checkDecodeInterval(107, 100_000);
    try std.testing.expectError(error.DecodeTimestampOutsideRequest, checkDecodeInterval(108, 100_000));
    try std.testing.expectError(error.DecodeTimestampOutsideRequest, checkDecodeInterval(400, 350_000));
    try std.testing.expectError(error.DecodeTimestampOutsideRequest, checkDecodeInterval(0, 350_000));
}

test "decode GPU counters use only the current interval" {
    const base = std.math.maxInt(u64) - 10_000;
    try std.testing.expectEqual(@as(u32, 151), try decodeTimestampUs(base, base + 3612, 24_000_000));
    try std.testing.expectEqual(@as(u32, 1), try decodeTimestampUs(1, 2, 24_000_000));
    for ([_][3]u64{ .{ 0, 5, 1 }, .{ 1, 1, 1 }, .{ 2, 1, 1 }, .{ 1, 2, 0 }, .{ 1, 61, 1 } }) |v|
        try std.testing.expectError(error.InvalidDecodeTimestamp, decodeTimestampUs(v[0], v[1], v[2]));
}

pub const RUsageV4 = extern struct {
    uuid: [16]u8,
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
    child_user_time: u64,
    child_system_time: u64,
    child_pkg_idle_wkups: u64,
    child_interrupt_wkups: u64,
    child_pageins: u64,
    child_elapsed_abstime: u64,
    diskio_bytesread: u64,
    diskio_byteswritten: u64,
    cpu_time_qos_default: u64,
    cpu_time_qos_maintenance: u64,
    cpu_time_qos_background: u64,
    cpu_time_qos_utility: u64,
    cpu_time_qos_legacy: u64,
    cpu_time_qos_user_initiated: u64,
    cpu_time_qos_user_interactive: u64,
    billed_system_time: u64,
    serviced_system_time: u64,
    logical_writes: u64,
    lifetime_max_phys_footprint: u64,
    instructions: u64,
    cycles: u64,
    billed_energy: u64,
    serviced_energy: u64,
    interval_max_phys_footprint: u64,
    runnable_time: u64,
};

extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;
extern "c" fn getpid() c_int;

pub const PhysFootprint = struct {
    cur: u64,
    peak: u64,
};

pub fn readPhys() PhysFootprint {
    var info: RUsageV4 = undefined;
    if (proc_pid_rusage(getpid(), 4, &info) != 0) return .{ .cur = 0, .peak = 0 };
    return .{ .cur = info.phys_footprint, .peak = info.lifetime_max_phys_footprint };
}

/// Worker limits are in bytes. A custom cap and the simulated Studio flag
/// both enable enforcement, but only the latter identifies the simulated tier.
pub const WorkerLimits = struct {
    const gib: u64 = 1 << 30;
    active: bool,
    metal: u64,
    physical: u64,

    pub fn init(sim256: bool, value: ?[]const u8, ram_gib: f64, wired_mb: i64) !WorkerLimits {
        var metal: u64 = 215 * gib;
        if (value) |s| {
            if (s.len == 0 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[s.len - 1])) return error.InvalidMetalLimit;
            for (s) |ch| if (!std.ascii.isDigit(ch) and ch != '.') return error.InvalidMetalLimit;
            const limit = std.fmt.parseFloat(f64, s) catch return error.InvalidMetalLimit;
            if (!std.math.isFinite(limit) or limit < 1 or limit > 440) return error.InvalidMetalLimit;
            metal = @intFromFloat(limit * gib);
        }
        if (!sim256 and value == null) return .{ .active = false, .metal = metal, .physical = 220 * gib };
        if (wired_mb != 0 or !std.math.isFinite(ram_gib) or ram_gib <= 0) return error.InvalidMacMemoryProfile;
        if (metal > 215 * gib) {
            // mac_512gb is a native profile. Never extend the 256 GB simulation,
            // grant this budget on a smaller device, or assume a failed sysctl succeeded.
            if (sim256 or ram_gib < 512) return error.InvalidMacMemoryProfile;
            return .{ .active = true, .metal = metal, .physical = metal };
        }
        // Only the historical 256 GB tier has a separate 5 GiB process allowance.
        const physical = if (metal == 215 * gib) 220 * gib else metal;
        if (ram_gib * gib < @as(f64, @floatFromInt(physical))) return error.InvalidMacMemoryProfile;
        return .{ .active = true, .metal = metal, .physical = physical };
    }

    pub fn checkPhysical(limit: u64, phys: PhysFootprint) !void {
        if (phys.cur == 0 or phys.peak == 0) return error.MissingPhysicalFootprint;
        if (@max(phys.cur, phys.peak) > limit) return error.WorkerPhysicalCapExceeded;
    }
};

test "worker physical cap follows explicit native 512 GB profile only" {
    const L = WorkerLimits;
    const base = try L.init(false, null, 512, 0);
    try std.testing.expect(!base.active);
    const sim = try L.init(true, null, 512, 0);
    try std.testing.expect(sim.active and sim.metal == 215 * L.gib and sim.physical == 220 * L.gib);
    const small = try L.init(false, "37.4", 48, 0);
    try std.testing.expect(small.active and small.metal == 40157944217);
    try std.testing.expectEqual(small.metal, small.physical);
    const dual = try L.init(false, "78", 512, 0);
    try std.testing.expectEqual(@as(u64, 78) * L.gib, dual.physical);
    try std.testing.expectError(error.WorkerPhysicalCapExceeded, L.checkPhysical(dual.physical, .{ .cur = 1, .peak = 78 * L.gib + 1 }));
    try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(false, "78", 48, 0));
    try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(true, null, 128, 0));
    try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(false, "37.4", 48, -1));
    try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(false, "78", 96, 8192));
    const native = try L.init(false, "440", 512, 0);
    try std.testing.expect(native.active and native.metal == 440 * L.gib and native.physical == native.metal);
    for ([_]f64{ 0, 256, 511, std.math.nan(f64) }) |ram| try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(false, "440", ram, 0));
    for ([_]i64{ -1, 1, 8192 }) |mb| try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(false, "440", 512, mb));
    try std.testing.expectError(error.InvalidMacMemoryProfile, L.init(true, "440", 512, 0));
    for ([_][]const u8{ "", "0", "-1", "440.01", "37G", "1.2.3", "1e3", "nan", "inf" }) |bad|
        try std.testing.expectError(error.InvalidMetalLimit, L.init(false, bad, 512, 0));
    try L.checkPhysical(native.physical, .{ .cur = 223 * L.gib, .peak = native.physical });
    try std.testing.expectError(error.WorkerPhysicalCapExceeded, L.checkPhysical(sim.physical, .{ .cur = 1, .peak = sim.physical + 1 }));
    try std.testing.expectError(error.MissingPhysicalFootprint, L.checkPhysical(sim.physical, .{ .cur = 0, .peak = 0 }));
}

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn envU32(name: [*:0]const u8, default: u32) u32 {
    const ev = std.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u32, std.mem.span(ev), 10) catch default;
}

pub fn envBool(name: [*:0]const u8, default: bool) bool {
    const ev = std.c.getenv(name) orelse return default;
    const s = std.mem.span(ev);
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    return default;
}

pub fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

// ============================================================================
// Host Telemetry & Per-Connection NIC Metadata (macOS, zero Metal GPU calls)
// ============================================================================
const macos_c = struct {
    extern "c" fn sysctlbyname(
        name: [*:0]const u8,
        oldp: ?*anyopaque,
        oldlenp: *usize,
        newp: ?*const anyopaque,
        newlen: usize,
    ) c_int;
    extern "c" fn popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*std.c.FILE;
    extern "c" fn pclose(stream: *std.c.FILE) c_int;
    extern "c" fn getifaddrs(ifap: *?*IfAddrs) c_int;
    extern "c" fn freeifaddrs(ifa: ?*IfAddrs) void;

    const IfAddrs = extern struct {
        ifa_next: ?*IfAddrs,
        ifa_name: ?[*:0]u8,
        ifa_flags: c_uint,
        ifa_addr: ?*std.c.sockaddr,
        ifa_netmask: ?*std.c.sockaddr,
        ifa_dstaddr: ?*std.c.sockaddr,
        ifa_data: ?*anyopaque,
    };

    const XswUsage = extern struct {
        xsu_total: u64,
        xsu_avail: u64,
        xsu_used: u64,
        xsu_pagesize: u32,
        xsu_encrypted: c_int,
    };
};

fn runCmdBounded(cmd: [*:0]const u8, out_buf: []u8) []const u8 {
    if (comptime builtin.os.tag != .macos) return "";
    const fp = macos_c.popen(cmd, "r") orelse return "";
    defer _ = macos_c.pclose(fp);
    var total: usize = 0;
    while (total < out_buf.len) {
        const n = std.c.fread(out_buf.ptr + total, 1, out_buf.len - total, fp);
        if (n == 0) break;
        total += n;
    }
    return out_buf[0..total];
}

pub fn macWiredCapGib(mac_ram_gib: f64) f64 {
    if (mac_ram_gib >= 500.0) return 440.0;
    if (mac_ram_gib >= 250.0) return 215.0;
    if (mac_ram_gib >= 190.0) return 162.0;
    if (mac_ram_gib >= 120.0) return 104.0;
    if (mac_ram_gib >= 90.0) return 78.0;
    if (mac_ram_gib >= 60.0) return 50.0;
    const raw = @round(mac_ram_gib * 0.78 * 10.0) / 10.0;
    return @max(16.0, raw);
}

pub fn detectChipSlug(out: []u8) []const u8 {
    if (comptime builtin.os.tag != .macos) {
        const fb = "apple_silicon";
        const n = @min(fb.len, out.len);
        @memcpy(out[0..n], fb[0..n]);
        return out[0..n];
    }
    var raw: [128]u8 = @splat(0);
    var sz: usize = raw.len - 1;
    if (macos_c.sysctlbyname("machdep.cpu.brand_string", &raw, &sz, null, 0) != 0 or sz == 0) {
        const fb = "apple_silicon";
        const n = @min(fb.len, out.len);
        @memcpy(out[0..n], fb[0..n]);
        return out[0..n];
    }
    var len: usize = 0;
    var prev_us = true;
    for (raw[0..sz]) |c| {
        if (c == 0) break;
        const lower: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        const is_alnum = (lower >= 'a' and lower <= 'z') or (lower >= '0' and lower <= '9');
        if (is_alnum) {
            if (len < out.len) {
                out[len] = lower;
                len += 1;
            }
            prev_us = false;
        } else if (!prev_us and len < out.len) {
            out[len] = '_';
            len += 1;
            prev_us = true;
        }
    }
    while (len > 0 and out[len - 1] == '_') len -= 1;
    if (len == 0) {
        const fb = "apple_silicon";
        const n = @min(fb.len, out.len);
        @memcpy(out[0..n], fb[0..n]);
        return out[0..n];
    }
    return out[0..len];
}

pub fn readTotalRamGib() f64 {
    if (comptime builtin.os.tag != .macos) return 0.0;
    var mem: u64 = 0;
    var sz: usize = @sizeOf(u64);
    if (macos_c.sysctlbyname("hw.memsize", &mem, &sz, null, 0) != 0) return 0.0;
    return @as(f64, @floatFromInt(mem)) / @as(f64, @floatFromInt(@as(u64, 1) << 30));
}

pub fn readWiredLimitMb() i64 {
    if (comptime builtin.os.tag != .macos) return -1;
    var val64: i64 = 0;
    var sz: usize = @sizeOf(i64);
    if (macos_c.sysctlbyname("iogpu.wired_limit_mb", &val64, &sz, null, 0) == 0) {
        if (sz == 4) {
            const val32: i32 = @truncate(val64);
            return @as(i64, val32);
        }
        return val64;
    }
    var val32: i32 = 0;
    var sz32: usize = @sizeOf(i32);
    if (macos_c.sysctlbyname("iogpu.wired_limit_mb", &val32, &sz32, null, 0) == 0) {
        return @as(i64, val32);
    }
    return -1;
}

pub fn readSwapUsedMb() f64 {
    if (comptime builtin.os.tag != .macos) return 0.0;
    var xsw: macos_c.XswUsage = std.mem.zeroes(macos_c.XswUsage);
    var sz: usize = @sizeOf(macos_c.XswUsage);
    if (macos_c.sysctlbyname("vm.swapusage", &xsw, &sz, null, 0) != 0) return 0.0;
    return @as(f64, @floatFromInt(xsw.xsu_used)) / (1024.0 * 1024.0);
}

pub fn parseGpuCoreCountFromIoreg(text: []const u8) u32 {
    const pat = "\"gpu-core-count\"";
    const pos = std.mem.indexOf(u8, text, pat) orelse return 0;
    var i = pos + pat.len;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t' or text[i] == '=')) : (i += 1) {}
    const start = i;
    while (i < text.len and text[i] >= '0' and text[i] <= '9') : (i += 1) {}
    if (i == start) return 0;
    return std.fmt.parseInt(u32, text[start..i], 10) catch 0;
}

pub fn readGpuCores() u32 {
    if (comptime builtin.os.tag != .macos) return 0;
    var buf: [128 * 1024]u8 = undefined;
    const out = runCmdBounded("/usr/sbin/ioreg -rc AGXAccelerator 2>/dev/null", &buf);
    return parseGpuCoreCountFromIoreg(out);
}

pub fn parseLowPowerModeFromPmset(text: []const u8) bool {
    const pat = "lowpowermode";
    const pos = std.mem.indexOf(u8, text, pat) orelse return false;
    var i = pos + pat.len;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
    return i < text.len and text[i] == '1';
}

pub fn readLowPowerMode() bool {
    if (comptime builtin.os.tag != .macos) return false;
    var buf: [2048]u8 = undefined;
    const out = runCmdBounded("/usr/bin/pmset -g 2>/dev/null", &buf);
    return parseLowPowerModeFromPmset(out);
}

pub const HostTelemetry = struct {
    chip_slug_buf: [64]u8 = @splat(0),
    chip_slug_len: usize = 0,
    sku_id_buf: [80]u8 = @splat(0),
    sku_id_len: usize = 0,
    gpu_cores: u32 = 0,
    total_ram_gib: f64 = 0.0,
    usable_wired_gib: f64 = 0.0,
    wifi_iface_buf: [32]u8 = @splat(0),
    wifi_iface_len: usize = 0,
    tb_bridge_iface_buf: [32]u8 = @splat(0),
    tb_bridge_iface_len: usize = 0,

    pub fn chipSlug(self: *const HostTelemetry) []const u8 {
        return self.chip_slug_buf[0..self.chip_slug_len];
    }

    pub fn skuId(self: *const HostTelemetry) []const u8 {
        return self.sku_id_buf[0..self.sku_id_len];
    }

    pub fn wifiIface(self: *const HostTelemetry) []const u8 {
        return self.wifi_iface_buf[0..self.wifi_iface_len];
    }

    pub fn tbBridgeIface(self: *const HostTelemetry) []const u8 {
        return self.tb_bridge_iface_buf[0..self.tb_bridge_iface_len];
    }

    pub fn collectStatic() HostTelemetry {
        var h: HostTelemetry = .{};
        const slug = detectChipSlug(&h.chip_slug_buf);
        h.chip_slug_len = slug.len;
        h.gpu_cores = readGpuCores();
        if (h.gpu_cores > 0) {
            const sku = std.fmt.bufPrint(&h.sku_id_buf, "{s}_{d}c", .{ slug, h.gpu_cores }) catch slug;
            h.sku_id_len = sku.len;
        } else {
            @memcpy(h.sku_id_buf[0..slug.len], slug);
            h.sku_id_len = slug.len;
        }
        h.total_ram_gib = readTotalRamGib();
        h.usable_wired_gib = if (h.total_ram_gib > 0.0) macWiredCapGib(h.total_ram_gib) else 0.0;

        if (comptime builtin.os.tag == .macos) {
            var hp_buf: [8192]u8 = undefined;
            const hp = runCmdBounded("/usr/sbin/networksetup -listallhardwareports 2>/dev/null", &hp_buf);
            parseHardwarePorts(hp, &h);
        }
        return h;
    }

    fn parseHardwarePorts(text: []const u8, h: *HostTelemetry) void {
        var cur_port: []const u8 = "";
        var it = std.mem.splitScalar(u8, text, '\n');
        while (it.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (std.mem.startsWith(u8, line, "Hardware Port:")) {
                cur_port = std.mem.trim(u8, line["Hardware Port:".len..], " \t");
            } else if (std.mem.startsWith(u8, line, "Device:")) {
                const dev = std.mem.trim(u8, line["Device:".len..], " \t");
                if (std.mem.eql(u8, cur_port, "Wi-Fi") or std.mem.eql(u8, cur_port, "AirPort")) {
                    const n = @min(dev.len, h.wifi_iface_buf.len);
                    @memcpy(h.wifi_iface_buf[0..n], dev[0..n]);
                    h.wifi_iface_len = n;
                } else if (std.mem.indexOf(u8, cur_port, "Thunderbolt Bridge") != null) {
                    const n = @min(dev.len, h.tb_bridge_iface_buf.len);
                    @memcpy(h.tb_bridge_iface_buf[0..n], dev[0..n]);
                    h.tb_bridge_iface_len = n;
                }
            }
        }
    }
};

pub const NicInfo = struct {
    iface_buf: [32]u8 = @splat(0),
    iface_len: usize = 0,
    media_buf: [48]u8 = @splat(0),
    media_len: usize = 0,
    mtu: u32 = 0,
    link_gbps: f64 = 0.0,

    pub fn iface(self: *const NicInfo) []const u8 {
        return if (self.iface_len > 0) self.iface_buf[0..self.iface_len] else "unknown";
    }

    pub fn media(self: *const NicInfo) []const u8 {
        return if (self.media_len > 0) self.media_buf[0..self.media_len] else "unknown";
    }

    fn setIface(self: *NicInfo, s: []const u8) void {
        const n = @min(s.len, self.iface_buf.len);
        @memcpy(self.iface_buf[0..n], s[0..n]);
        self.iface_len = n;
    }

    fn setMedia(self: *NicInfo, s: []const u8) void {
        const n = @min(s.len, self.media_buf.len);
        @memcpy(self.media_buf[0..n], s[0..n]);
        self.media_len = n;
    }
};

fn isSafeIfaceName(name: []const u8) bool {
    if (name.len == 0 or name.len > 31) return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c == '-' or c == '.';
        if (!ok) return false;
    }
    return true;
}

/// Escape `input` as a JSON string body (without surrounding quotes) into `out`.
/// Truncates cleanly without emitting partial escape sequences if `out` is full.
pub fn jsonEscapeBuf(input: []const u8, out: []u8) []const u8 {
    const hex = "0123456789abcdef";
    var w: usize = 0;
    for (input) |c| {
        switch (c) {
            '"', '\\' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = c;
                w += 2;
            },
            '\x08' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = 'b';
                w += 2;
            },
            '\x0c' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = 'f';
                w += 2;
            },
            '\n' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = 'n';
                w += 2;
            },
            '\r' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = 'r';
                w += 2;
            },
            '\t' => {
                if (w + 2 > out.len) break;
                out[w] = '\\';
                out[w + 1] = 't';
                w += 2;
            },
            else => {
                if (c < 0x20) {
                    if (w + 6 > out.len) break;
                    out[w] = '\\';
                    out[w + 1] = 'u';
                    out[w + 2] = '0';
                    out[w + 3] = '0';
                    out[w + 4] = hex[c >> 4];
                    out[w + 5] = hex[c & 0x0f];
                    w += 6;
                } else {
                    if (w + 1 > out.len) break;
                    out[w] = c;
                    w += 1;
                }
            },
        }
    }
    return out[0..w];
}

pub fn parseLinkGbpsFromMedia(media: []const u8) f64 {
    if (std.mem.indexOf(u8, media, "80G") != null or
        std.mem.indexOf(u8, media, "80g") != null or
        std.mem.indexOf(u8, media, "80 Gbps") != null or
        std.mem.indexOf(u8, media, "80.00 Gbps") != null or
        std.mem.indexOf(u8, media, "Thunderbolt 5") != null or
        std.mem.indexOf(u8, media, "TB5") != null) return 80.0;
    if (std.mem.indexOf(u8, media, "40G") != null or std.mem.indexOf(u8, media, "40g") != null) return 40.0;
    if (std.mem.indexOf(u8, media, "25G") != null) return 25.0;
    if (std.mem.indexOf(u8, media, "10G") != null or std.mem.indexOf(u8, media, "10000") != null) return 10.0;
    if (std.mem.indexOf(u8, media, "5000") != null or std.mem.indexOf(u8, media, "5G") != null) return 5.0;
    if (std.mem.indexOf(u8, media, "2500") != null or std.mem.indexOf(u8, media, "2.5G") != null) return 2.5;
    if (std.mem.indexOf(u8, media, "1000") != null) return 1.0;
    if (std.mem.indexOf(u8, media, "100base") != null or std.mem.indexOf(u8, media, "100Base") != null) return 0.1;
    if (std.mem.indexOf(u8, media, "10base") != null or std.mem.indexOf(u8, media, "10Base") != null) return 0.01;
    return 0.0;
}

/// Parse `link rate: <N> Gbps|Mbps|Kbps` from macOS `/sbin/ifconfig -v <iface>`.
pub fn parseLinkRateFromIfconfig(text: []const u8) f64 {
    const pat = "link rate:";
    const pos = std.mem.indexOf(u8, text, pat) orelse return 0.0;
    const line_end = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
    const rest = std.mem.trim(u8, text[pos + pat.len .. line_end], " \t\r");
    var i: usize = 0;
    while (i < rest.len and ((rest[i] >= '0' and rest[i] <= '9') or rest[i] == '.')) : (i += 1) {}
    if (i == 0) return 0.0;
    const val = std.fmt.parseFloat(f64, rest[0..i]) catch return 0.0;
    if (val <= 0.0) return 0.0;
    const unit = std.mem.trim(u8, rest[i..], " \t");
    if (std.mem.startsWith(u8, unit, "Gbps") or std.mem.startsWith(u8, unit, "Gb/s")) return val;
    if (std.mem.startsWith(u8, unit, "Mbps") or std.mem.startsWith(u8, unit, "Mb/s")) return val / 1000.0;
    if (std.mem.startsWith(u8, unit, "Kbps") or std.mem.startsWith(u8, unit, "Kb/s")) return val / 1_000_000.0;
    return 0.0;
}

/// Extract up to `max_members` safe interface names from `member: <iface> ...` lines in `ifconfig bridge*`.
pub fn parseBridgeMembers(text: []const u8, out_names: *[8][32]u8, out_lens: *[8]usize) usize {
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw_line| {
        if (count >= out_names.len) break;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, "member:")) continue;
        const after = std.mem.trim(u8, line["member:".len..], " \t");
        var end: usize = 0;
        while (end < after.len and after[end] != ' ' and after[end] != '\t') : (end += 1) {}
        const name = after[0..end];
        if (!isSafeIfaceName(name)) continue;
        @memcpy(out_names[count][0..name.len], name);
        out_lens[count] = name.len;
        count += 1;
    }
    return count;
}

pub fn parseIfconfigIntoNicInfo(text: []const u8, out: *NicInfo) void {
    // Parse "mtu <N>"
    if (std.mem.indexOf(u8, text, " mtu ")) |mpos| {
        var i = mpos + 5;
        const start = i;
        while (i < text.len and text[i] >= '0' and text[i] <= '9') : (i += 1) {}
        if (i > start) {
            out.mtu = std.fmt.parseInt(u32, text[start..i], 10) catch out.mtu;
        }
    }
    // Parse "media: autoselect (10Gbase-T <full-duplex>)" or "media: autoselect"
    if (std.mem.indexOf(u8, text, "media:")) |pos| {
        const line_end = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
        const mline = text[pos + "media:".len .. line_end];
        if (std.mem.indexOfScalar(u8, mline, '(')) |lp| {
            const rp = std.mem.indexOfScalarPos(u8, mline, lp + 1, ')') orelse mline.len;
            var inner = std.mem.trim(u8, mline[lp + 1 .. rp], " \t");
            // Strip trailing "<full-duplex>" etc. for concise media token
            if (std.mem.indexOfScalar(u8, inner, '<')) |lt| {
                inner = std.mem.trim(u8, inner[0..lt], " \t");
            }
            if (inner.len > 0 and !std.mem.eql(u8, inner, "none")) {
                out.setMedia(inner);
                out.link_gbps = parseLinkGbpsFromMedia(inner);
            }
        }
    }
    // Parse verbose macOS `type: IP over Thunderbolt` when media had no parenthesized token
    if (out.media_len == 0 and std.mem.indexOf(u8, text, "type: IP over Thunderbolt") != null) {
        out.setMedia("Thunderbolt");
    }
    // Parse verbose macOS `link rate: 80.00 Gbps` (detects TB5 80 Gbps, TB4 40 Gbps, 10GbE, etc.)
    const lr = parseLinkRateFromIfconfig(text);
    if (lr > 0.0 and (out.link_gbps == 0.0 or lr > out.link_gbps)) {
        out.link_gbps = lr;
    }
}

/// Resolve per-connection NIC metadata from the accepted socket's local IP via
/// `getsockname(fd)` -> `getifaddrs()` -> `/sbin/ifconfig -v <iface>` (never a static bind string!).
pub fn resolveConnNicInfo(fd: c_int, host: *const HostTelemetry) NicInfo {
    var out: NicInfo = .{};
    if (comptime builtin.os.tag != .macos) {
        out.setIface("unknown");
        out.setMedia("unknown");
        return out;
    }

    var sa: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
    var sa_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
    if (std.c.getsockname(fd, @ptrCast(&sa), &sa_len) != 0) {
        out.setIface("unknown");
        out.setMedia("unknown");
        return out;
    }
    if (sa.family != std.c.AF.INET) {
        out.setIface("unknown");
        out.setMedia("unknown");
        return out;
    }

    var ifap: ?*macos_c.IfAddrs = null;
    if (macos_c.getifaddrs(&ifap) == 0) {
        defer macos_c.freeifaddrs(ifap);
        var cur = ifap;
        while (cur) |ifa| : (cur = ifa.ifa_next) {
            const addr_ptr = ifa.ifa_addr orelse continue;
            if (addr_ptr.family != std.c.AF.INET) continue;
            const sin: *const std.c.sockaddr.in = @ptrCast(@alignCast(addr_ptr));
            if (sin.addr == sa.addr) {
                if (ifa.ifa_name) |cname| {
                    out.setIface(std.mem.span(cname));
                    break;
                }
            }
        }
    }

    if (out.iface_len == 0) {
        // Loopback fallback when 127.0.0.1
        if (sa.addr == std.mem.nativeToBig(u32, 0x7F000001)) {
            out.setIface("lo0");
        } else {
            out.setIface("unknown");
            out.setMedia("unknown");
            return out;
        }
    }

    const ifname = out.iface();
    if (std.mem.startsWith(u8, ifname, "lo")) {
        out.setMedia("loopback");
        out.link_gbps = 0.0;
    } else if (host.wifiIface().len > 0 and std.mem.eql(u8, ifname, host.wifiIface())) {
        out.setMedia("Wi-Fi");
    } else if ((host.tbBridgeIface().len > 0 and std.mem.eql(u8, ifname, host.tbBridgeIface())) or std.mem.startsWith(u8, ifname, "bridge")) {
        out.setMedia("Thunderbolt");
    }

    if (isSafeIfaceName(ifname)) {
        var cmd_buf: [80:0]u8 = @splat(0);
        if (std.fmt.bufPrint(&cmd_buf, "/sbin/ifconfig -v {s} 2>/dev/null", .{ifname})) |cmd_slice| {
            cmd_buf[cmd_slice.len] = 0;
            const c_cmd: [*:0]const u8 = @ptrCast(&cmd_buf);
            var if_buf: [8192]u8 = undefined;
            const txt = runCmdBounded(c_cmd, &if_buf);
            const prev_media_is_wifi = std.mem.eql(u8, out.media(), "Wi-Fi");
            const prev_media_is_lo = std.mem.eql(u8, out.media(), "loopback");
            const prev_media_is_tb = std.mem.eql(u8, out.media(), "Thunderbolt");
            parseIfconfigIntoNicInfo(txt, &out);
            if (prev_media_is_wifi and out.link_gbps == 0.0) {
                out.setMedia("Wi-Fi");
            } else if (prev_media_is_lo) {
                out.setMedia("loopback");
                out.link_gbps = 0.0;
            } else if (prev_media_is_tb) {
                if (out.link_gbps == 0.0) {
                    const direct_tb = parseLinkGbpsFromMedia(txt);
                    if (direct_tb > 0.0) {
                        out.link_gbps = direct_tb;
                    } else {
                        // Inspect bridge members via `ifconfig -v <member>` to detect TB5 (80 Gbps) vs TB4 (40 Gbps)
                        var members: [8][32]u8 = undefined;
                        var mlens: [8]usize = @splat(0);
                        const n_members = parseBridgeMembers(txt, &members, &mlens);
                        var max_gbps: f64 = 0.0;
                        for (0..n_members) |mi| {
                            const mname = members[mi][0..mlens[mi]];
                            var mcmd_buf: [80:0]u8 = @splat(0);
                            if (std.fmt.bufPrint(&mcmd_buf, "/sbin/ifconfig -v {s} 2>/dev/null", .{mname})) |mslice| {
                                mcmd_buf[mslice.len] = 0;
                                const mc_cmd: [*:0]const u8 = @ptrCast(&mcmd_buf);
                                var m_buf: [4096]u8 = undefined;
                                const mtxt = runCmdBounded(mc_cmd, &m_buf);
                                const mr = parseLinkRateFromIfconfig(mtxt);
                                if (mr > max_gbps) max_gbps = mr;
                                const mm = parseLinkGbpsFromMedia(mtxt);
                                if (mm > max_gbps) max_gbps = mm;
                            } else |_| {}
                        }
                        out.link_gbps = if (max_gbps > 0.0) max_gbps else 40.0;
                    }
                }
                if (out.media_len == 0 or std.mem.eql(u8, out.media(), "unknown")) {
                    out.setMedia("Thunderbolt");
                }
            }
        } else |_| {}
    }
    if (std.mem.eql(u8, out.media(), "Thunderbolt") and out.link_gbps == 0.0) {
        out.link_gbps = 40.0;
    }
    if (out.media_len == 0) out.setMedia("unknown");
    return out;
}

test "host telemetry parsers and mac wired cap match CLI contract" {
    try std.testing.expectEqual(@as(f64, 440.0), macWiredCapGib(512.0));
    try std.testing.expectEqual(@as(f64, 215.0), macWiredCapGib(256.0));
    try std.testing.expectEqual(@as(f64, 104.0), macWiredCapGib(128.0));
    try std.testing.expectEqual(@as(f64, 78.0), macWiredCapGib(96.0));
    try std.testing.expectEqual(@as(f64, 50.0), macWiredCapGib(64.0));
    try std.testing.expectEqual(@as(u32, 80), parseGpuCoreCountFromIoreg("  |   \"gpu-core-count\" = 80\n"));
    try std.testing.expect(!parseLowPowerModeFromPmset(" lowpowermode         0\n"));
    try std.testing.expect(parseLowPowerModeFromPmset(" lowpowermode         1\n"));

    var nic: NicInfo = .{};
    parseIfconfigIntoNicInfo(
        "en0: flags=8863<UP> mtu 1500\n\tmedia: autoselect (10Gbase-T <full-duplex>)\n\tlink rate: 10.00 Gbps\n",
        &nic,
    );
    try std.testing.expectEqual(@as(u32, 1500), nic.mtu);
    try std.testing.expectEqualStrings("10Gbase-T", nic.media());
    try std.testing.expectEqual(@as(f64, 10.0), nic.link_gbps);

    // Thunderbolt 5 (80 Gbps) standalone interface via `ifconfig -v`
    var tb5_nic: NicInfo = .{};
    parseIfconfigIntoNicInfo(
        "en2: flags=8863<UP> mtu 1500\n\tmedia: autoselect <full-duplex>\n\ttype: IP over Thunderbolt\n\tlink rate: 80.00 Gbps\n",
        &tb5_nic,
    );
    try std.testing.expectEqualStrings("Thunderbolt", tb5_nic.media());
    try std.testing.expectEqual(@as(f64, 80.0), tb5_nic.link_gbps);

    // Thunderbolt 5 media string & bridge member parsing
    try std.testing.expectEqual(@as(f64, 80.0), parseLinkGbpsFromMedia("Thunderbolt 5 (80G)"));
    try std.testing.expectEqual(@as(f64, 80.0), parseLinkGbpsFromMedia("TB5"));
    try std.testing.expectEqual(@as(f64, 2.5), parseLinkRateFromIfconfig("\tlink rate: 2500.00 Mbps\n"));
    var members: [8][32]u8 = undefined;
    var mlens: [8]usize = @splat(0);
    const nm = parseBridgeMembers(
        "bridge0: flags=8863<UP> mtu 1500\n\tmember: en13 flags=3<LEARNING,DISCOVER>\n\tmember: en3 flags=3<LEARNING,DISCOVER>\n",
        &members,
        &mlens,
    );
    try std.testing.expectEqual(@as(usize, 2), nm);
    try std.testing.expectEqualStrings("en13", members[0][0..mlens[0]]);
    try std.testing.expectEqualStrings("en3", members[1][0..mlens[1]]);

    // JSON escaping for untrusted NIC/media strings
    var esc_buf: [64]u8 = undefined;
    const escaped = jsonEscapeBuf("en0\"\\a\nb\tc\x01", &esc_buf);
    try std.testing.expectEqualStrings("en0\\\"\\\\a\\nb\\tc\\u0001", escaped);
    var tiny_buf: [5]u8 = undefined;
    const trunc = jsonEscapeBuf("ab\"cd", &tiny_buf);
    try std.testing.expectEqualStrings("ab\\\"c", trunc);
}
