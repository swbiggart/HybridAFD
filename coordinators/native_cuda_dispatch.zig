// SPDX-License-Identifier: Apache-2.0
//! External CUDA native engine dispatch wrapper plugging HybridAFD coordinators into TensorFold's server.
const std = @import("std");
const api = @import("engine_api");
const tf_native = @import("tf_native_cuda");
const qwen4 = @import("qwen4");
const stats_reg = @import("afd_stats_registry");
const Allocator = std.mem.Allocator;

pub const records = tf_native.records;
pub const backends = tf_native.backends;
pub const serves = tf_native.serves;
pub const kernel_sms = tf_native.kernel_sms;
pub const listGpus = tf_native.listGpus;
pub const chip = tf_native.chip;
pub const deviceName = tf_native.deviceName;
pub const p2p = tf_native.p2p;
pub const kernelSupport = tf_native.kernelSupport;
pub const budget = tf_native.budget;
pub const follow = tf_native.follow;

fn findFormats(comptime model_type: []const u8) []const []const u8 {
    for (tf_native.families) |f| {
        if (std.mem.eql(u8, f.model_type, model_type)) return f.formats;
    }
    return &.{};
}

pub const families: []const api.Family = blk: {
    const base = tf_native.families;
    const extra = [_]api.Family{
        .{ .model_type = "qwen4_moe", .formats = qwen4.family.native_host.formats },
        .{ .model_type = "qwen4_moe_text", .formats = qwen4.family.native_host.formats },
        .{ .model_type = "glm5_next_text", .formats = findFormats("glm5_next") },
    };
    var out: [base.len + extra.len]api.Family = undefined;
    for (base, 0..) |f, i| out[i] = f;
    for (extra, 0..) |f, i| out[base.len + i] = f;
    const done = out;
    break :blk &done;
};

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    api.afd_stats_fn = stats_reg.formatStatsJson;
    api.afd_reset_stats_fn = stats_reg.resetStats;
    if (std.mem.eql(u8, o.model_type, "qwen4_moe") or std.mem.eql(u8, o.model_type, "qwen4_moe_text")) {
        var o2 = o;
        o2.model_type = "qwen4";
        return tf_native.open(a, gpa, io, o2, problem);
    }
    if (std.mem.eql(u8, o.model_type, "glm5_next_text")) {
        var o2 = o;
        o2.model_type = "glm5_next";
        return tf_native.open(a, gpa, io, o2, problem);
    }
    return tf_native.open(a, gpa, io, o, problem);
}
