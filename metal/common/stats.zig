// SPDX-License-Identifier: Apache-2.0
//! Host timing, environment parsing, alignment, and macOS `proc_pid_rusage`
//! physical memory footprint telemetry helpers for HybridAFD Metal workers.
const std = @import("std");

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
