// SPDX-License-Identifier: Apache-2.0
//! Dynamic zlib/zstd wire compression helpers for HybridAFD Metal workers.
const std = @import("std");

pub const RTLD_NOW: c_int = 2;

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;

pub const ZlibCompress2Fn = *const fn ([*]u8, *c_ulong, [*]const u8, c_ulong, c_int) callconv(.c) c_int;
pub const ZlibCompressBoundFn = *const fn (c_ulong) callconv(.c) c_ulong;

pub const ZlibApi = struct {
    compress2: ?ZlibCompress2Fn = null,
    compressBound: ?ZlibCompressBoundFn = null,

    pub fn load() ZlibApi {
        const h = dlopen("/usr/lib/libz.1.dylib", RTLD_NOW) orelse dlopen("libz.dylib", RTLD_NOW) orelse return .{};
        const c2 = dlsym(h, "compress2") orelse return .{};
        const cb = dlsym(h, "compressBound") orelse return .{};
        return .{
            .compress2 = @ptrCast(@alignCast(c2)),
            .compressBound = @ptrCast(@alignCast(cb)),
        };
    }
};
