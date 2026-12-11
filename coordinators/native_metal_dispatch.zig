// SPDX-License-Identifier: Apache-2.0
//! External Metal native engine dispatch wrapper plugging HybridAFD coordinators into TensorFold's server.
const std = @import("std");
const api = @import("engine_api");
const tf_native = @import("tf_native_metal");
const qwen4 = @import("qwen4");
const Allocator = std.mem.Allocator;

pub const backends = tf_native.backends;
pub const metal4 = tf_native.metal4;
pub const load_share_percent = tf_native.load_share_percent;
pub const serves = tf_native.serves;
pub const chip = tf_native.chip;
pub const deviceName = tf_native.deviceName;
pub const Qwen27Budget = tf_native.Qwen27Budget;
pub const qwen27_margin = tf_native.qwen27_margin;
pub const qwen27Budget = tf_native.qwen27Budget;

// Gated by release packaging so public exports without the nemotron / minimax_m3
// Metal NVFP4 overlays do not advertise modelopt-nvfp4 / modelopt-mixed formats.
const advertise_nemotron_nvfp4 = true;
const advertise_minimax_nvfp4 = true;
const extra_nvfp4_formats: []const []const u8 = &.{ "modelopt-nvfp4", "modelopt-mixed" };

fn extendFormats(comptime base: []const []const u8) []const []const u8 {
    return comptime blk: {
        var out: [base.len + extra_nvfp4_formats.len][]const u8 = undefined;
        for (base, 0..) |f, i| out[i] = f;
        for (extra_nvfp4_formats, 0..) |f, i| out[base.len + i] = f;
        const done = out;
        break :blk &done;
    };
}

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
    for (base, 0..) |f, i| {
        if ((advertise_nemotron_nvfp4 and std.mem.eql(u8, f.model_type, "nemotron_h")) or
            (advertise_minimax_nvfp4 and std.mem.eql(u8, f.model_type, "minimax_m3_vl")))
        {
            out[i] = .{ .model_type = f.model_type, .formats = extendFormats(f.formats) };
        } else {
            out[i] = f;
        }
    }
    for (extra, 0..) |f, i| out[base.len + i] = f;
    const done = out;
    break :blk &done;
};

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text") or std.mem.eql(u8, o.model_type, "qwen4_moe") or std.mem.eql(u8, o.model_type, "qwen4_moe_text")) {
        const qwen4_afd = qwen4.family.cuda_afd;
        api.afd_stats_fn = qwen4_afd.formatStatsJson;
        api.afd_reset_stats_fn = qwen4_afd.resetStats;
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
