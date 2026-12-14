// SPDX-License-Identifier: Apache-2.0
//! Runtime-Dimensioned Wire Codecs (BF16 SIMD Shuffle + Zstd/Zlib + Opt-In FP8).
//!
//! Pure backend-agnostic codec module split out of `afd_client.zig`.
//! Zero model-family tokens, zero hardcoded dimensions, zero GPU/Metal imports.
const std = @import("std");
const builtin = @import("builtin");

pub const AFD_FP8_WIRE_MIN_ROWS: u32 = 33;
pub const MAX_COMP_THREADS: usize = 8;

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;
const RTLD_NOW: c_int = 2;

pub const ZstdCompressFn = *const fn ([*]u8, usize, [*]const u8, usize, c_int) callconv(.c) usize;
pub const ZstdIsErrFn = *const fn (usize) callconv(.c) c_uint;
pub const ZlibUncompressFn = *const fn ([*]u8, *c_ulong, [*]const u8, c_ulong) callconv(.c) c_int;

pub const CodecApi = struct {
    zstd_compress: ?ZstdCompressFn = null,
    zstd_is_err: ?ZstdIsErrFn = null,
    zlib_uncompress: ?ZlibUncompressFn = null,

    pub fn load() CodecApi {
        var api: CodecApi = .{};
        const zstd_handle: ?*anyopaque = if (comptime builtin.os.tag == .macos)
            dlopen("libzstd.1.dylib", RTLD_NOW) orelse
                dlopen("/opt/homebrew/lib/libzstd.1.dylib", RTLD_NOW) orelse
                dlopen("/usr/local/lib/libzstd.1.dylib", RTLD_NOW)
        else
            dlopen("libzstd.so.1", RTLD_NOW) orelse
                dlopen("/usr/lib/x86_64-linux-gnu/libzstd.so.1", RTLD_NOW) orelse
                dlopen("/lib/x86_64-linux-gnu/libzstd.so.1", RTLD_NOW) orelse
                dlopen("/lib/aarch64-linux-gnu/libzstd.so.1", RTLD_NOW) orelse
                dlopen("/usr/lib/aarch64-linux-gnu/libzstd.so.1", RTLD_NOW);
        if (zstd_handle) |zh| {
            if (dlsym(zh, "ZSTD_compress")) |p| api.zstd_compress = @ptrCast(@alignCast(p));
            if (dlsym(zh, "ZSTD_isError")) |p| api.zstd_is_err = @ptrCast(@alignCast(p));
        }

        const zlib_handle: ?*anyopaque = if (comptime builtin.os.tag == .macos)
            dlopen("libz.1.dylib", RTLD_NOW) orelse
                dlopen("/usr/lib/libz.1.dylib", RTLD_NOW)
        else
            dlopen("libz.so.1", RTLD_NOW) orelse
                dlopen("/usr/lib/x86_64-linux-gnu/libz.so.1", RTLD_NOW) orelse
                dlopen("/lib/x86_64-linux-gnu/libz.so.1", RTLD_NOW) orelse
                dlopen("/lib/aarch64-linux-gnu/libz.so.1", RTLD_NOW) orelse
                dlopen("/usr/lib/aarch64-linux-gnu/libz.so.1", RTLD_NOW);
        if (zlib_handle) |lh| {
            if (dlsym(lh, "uncompress")) |p| api.zlib_uncompress = @ptrCast(@alignCast(p));
        }
        return api;
    }
};

pub inline fn fp8WireAllowed(is_prefill: bool, fp8_wire: bool, n_rows: u32) bool {
    return is_prefill and fp8_wire and n_rows >= AFD_FP8_WIRE_MIN_ROWS;
}

pub inline fn shuffleBf16(src_bytes: []const u8, hi: []u8, lo: []u8) void {
    const n = hi.len;
    const V = @Vector(16, u8);
    const mask_lo: [16]i32 = .{ 0, 2, 4, 6, 8, 10, 12, 14, -1, -3, -5, -7, -9, -11, -13, -15 };
    const mask_hi: [16]i32 = .{ 1, 3, 5, 7, 9, 11, 13, 15, -2, -4, -6, -8, -10, -12, -14, -16 };
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a: V = src_bytes[2 * i ..][0..16].*;
        const b: V = src_bytes[2 * i + 16 ..][0..16].*;
        lo[i..][0..16].* = @shuffle(u8, a, b, mask_lo);
        hi[i..][0..16].* = @shuffle(u8, a, b, mask_hi);
    }
    const src_u16: [*]align(1) const u16 = @ptrCast(src_bytes.ptr);
    while (i < n) : (i += 1) {
        const v = src_u16[i];
        hi[i] = @truncate(v >> 8);
        lo[i] = @truncate(v & 0xFF);
    }
}

pub inline fn unshuffleBf16(hi: []const u8, lo: []const u8, dst_bytes: []u8) void {
    const n = hi.len;
    const V = @Vector(16, u8);
    const mask_lo: [16]i32 = .{ 0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8 };
    const mask_hi: [16]i32 = .{ 8, -9, 9, -10, 10, -11, 11, -12, 12, -13, 13, -14, 14, -15, 15, -16 };
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const lo_v: V = lo[i..][0..16].*;
        const hi_v: V = hi[i..][0..16].*;
        dst_bytes[2 * i ..][0..16].* = @shuffle(u8, lo_v, hi_v, mask_lo);
        dst_bytes[2 * i + 16 ..][0..16].* = @shuffle(u8, lo_v, hi_v, mask_hi);
    }
    const dst_u16: [*]align(1) u16 = @ptrCast(dst_bytes.ptr);
    while (i < n) : (i += 1) {
        dst_u16[i] = (@as(u16, hi[i]) << 8) | @as(u16, lo[i]);
    }
}

pub const TxCompTask = struct {
    zstd_compress: ZstdCompressFn,
    zstd_is_err: ZstdIsErrFn,
    src_bytes: [*]const u8,
    shuf: []u8,
    out: []u8,
    row_offset: u32,
    row_count: u32,
    hidden: usize,
    comp_len: usize = 0,
    failed: bool = false,

    pub fn run(self: *TxCompTask) void {
        const bf_cnt = @as(usize, self.row_count) * self.hidden;
        const raw_b = bf_cnt * 2;
        if (raw_b > self.shuf.len or self.out.len == 0) {
            self.failed = true;
            return;
        }
        const src_off = @as(usize, self.row_offset) * self.hidden * 2;
        shuffleBf16(self.src_bytes[src_off .. src_off + raw_b], self.shuf[0..bf_cnt], self.shuf[bf_cnt .. 2 * bf_cnt]);
        const csz = self.zstd_compress(self.out.ptr, self.out.len, self.shuf.ptr, raw_b, 1);
        if (self.zstd_is_err(csz) != 0) {
            self.failed = true;
            return;
        }
        self.comp_len = csz;
    }
};

pub const RxDecompTask = struct {
    zlib_uncompress: ZlibUncompressFn,
    comp: []const u8,
    raw_buf: []u8,
    raw_bytes: usize,
    row_offset: u32,
    row_count: u32,
    hidden: usize,
    dst_bytes: [*]u8,
    failed: bool = false,

    pub fn run(self: *RxDecompTask) void {
        var dlen: c_ulong = @intCast(self.raw_bytes);
        const rc = self.zlib_uncompress(self.raw_buf.ptr, &dlen, self.comp.ptr, @intCast(self.comp.len));
        if (rc != 0 or dlen != self.raw_bytes) {
            self.failed = true;
            return;
        }
        const cnt = @as(usize, self.row_count) * self.hidden;
        const out_off = @as(usize, self.row_offset) * self.hidden * 2;
        unshuffleBf16(self.raw_buf[0..cnt], self.raw_buf[cnt .. 2 * cnt], self.dst_bytes[out_off .. out_off + cnt * 2]);
    }
};

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF + lsb)) >> 16);
}

pub inline fn f32ToE4m3fn(x: f32) u8 {
    if (std.math.isNan(x) or std.math.isInf(x) or x == 0.0) return 0;
    const neg = std.math.signbit(x);
    const a = @abs(x);
    if (a >= 448.0) return if (neg) 0xFE else 0x7E;
    var mag: u32 = 0;
    if (a < 0.015625) {
        const q: u32 = @intFromFloat(@round(a * 512.0));
        mag = @min(8, q);
    } else {
        var bits: u32 = @bitCast(a);
        bits +%= 0x0007FFFF +% ((bits >> 20) & 1);
        const exp: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 120;
        const mant: u32 = (bits >> 20) & 0x07;
        if (exp <= 0) {
            mag = 0;
        } else if (exp >= 15) {
            mag = if (exp == 15 and mant <= 6) ((15 << 3) | mant) else 0x7E;
        } else {
            mag = (@as(u32, @intCast(exp)) << 3) | mant;
        }
    }
    if (mag == 0) return 0;
    return @truncate(if (neg) (mag | 0x80) else mag);
}

pub const E4M3_LUT: [256]f32 = blk: {
    @setEvalBranchQuota(20000);
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        const mag: u32 = c & 0x7F;
        if (mag == 0x7F or mag == 0) {
            lut[i] = 0.0;
        } else {
            const exp: i32 = @intCast((mag >> 3) & 0xF);
            const mant: f32 = @floatFromInt(mag & 0x7);
            var val: f32 = undefined;
            if (exp == 0) {
                val = mant / 512.0;
            } else {
                val = (1.0 + mant / 8.0) * std.math.ldexp(@as(f32, 1.0), exp - 7);
            }
            lut[i] = if ((c & 0x80) != 0) -val else val;
        }
    }
    break :blk lut;
};

const Fp8QuantTask = struct {
    src: [*]const u16,
    scales: [*]f32,
    dst: [*]u8,
    hidden: usize,
    r0: usize,
    r1: usize,

    fn run(self: *const Fp8QuantTask) void {
        const h = self.hidden;
        for (self.r0..self.r1) |r| {
            const row = self.src + r * h;
            var amax: f32 = 0.0;
            for (0..h) |ci| {
                const v = bf16ToF32(row[ci]);
                if (std.math.isFinite(v)) {
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
            }
            const sc: f32 = if (amax > 1e-30) (amax / 448.0) else 1.0;
            const inv: f32 = if (amax > 1e-30) (448.0 / amax) else 0.0;
            self.scales[r] = sc;
            const out = self.dst + r * h;
            if (amax > 1e-30) {
                for (0..h) |ci| {
                    out[ci] = f32ToE4m3fn(bf16ToF32(row[ci]) * inv);
                }
            } else {
                @memset(out[0..h], 0);
            }
        }
    }
};

const Fp8DequantTask = struct {
    scales: [*]const f32,
    src: [*]const u8,
    dst: [*]u16,
    hidden: usize,
    r0: usize,
    r1: usize,

    fn run(self: *const Fp8DequantTask) void {
        const h = self.hidden;
        for (self.r0..self.r1) |r| {
            const sc_raw = self.scales[r];
            const sc: f32 = if (std.math.isFinite(sc_raw)) sc_raw else 0.0;
            const inp = self.src + r * h;
            const out = self.dst + r * h;
            for (0..h) |ci| {
                out[ci] = f32ToBf16(E4M3_LUT[inp[ci]] * sc);
            }
        }
    }
};

pub fn quantizeBf16RowsToFp8(src: [*]const u16, scales: [*]f32, dst: [*]u8, n_rows: usize, hidden: usize) void {
    const nth: usize = if (n_rows >= 64) @min(MAX_COMP_THREADS, n_rows / 16) else 1;
    var qtasks: [MAX_COMP_THREADS]Fp8QuantTask = undefined;
    var ths: [MAX_COMP_THREADS]?std.Thread = @splat(null);
    const rpt = n_rows / nth;
    const rem = n_rows % nth;
    var rcur: usize = 0;
    for (0..nth) |ti| {
        const take = rpt + @as(usize, if (ti < rem) 1 else 0);
        qtasks[ti] = .{ .src = src, .scales = scales, .dst = dst, .hidden = hidden, .r0 = rcur, .r1 = rcur + take };
        rcur += take;
        if (nth > 1 and ti + 1 < nth) {
            ths[ti] = std.Thread.spawn(.{}, Fp8QuantTask.run, .{&qtasks[ti]}) catch null;
        }
    }
    for (0..nth) |ti| if (ths[ti] == null) qtasks[ti].run();
    for (0..nth) |ti| if (ths[ti]) |th| th.join();
}

pub fn dequantizeFp8RowsToBf16(scales: [*]const f32, src: [*]const u8, dst: [*]u16, n_rows: usize, hidden: usize) void {
    const nth: usize = if (n_rows >= 64) @min(MAX_COMP_THREADS, n_rows / 16) else 1;
    var dtasks: [MAX_COMP_THREADS]Fp8DequantTask = undefined;
    var ths: [MAX_COMP_THREADS]?std.Thread = @splat(null);
    const rpt = n_rows / nth;
    const rem = n_rows % nth;
    var rcur: usize = 0;
    for (0..nth) |ti| {
        const take = rpt + @as(usize, if (ti < rem) 1 else 0);
        dtasks[ti] = .{ .scales = scales, .src = src, .dst = dst, .hidden = hidden, .r0 = rcur, .r1 = rcur + take };
        rcur += take;
        if (nth > 1 and ti + 1 < nth) {
            ths[ti] = std.Thread.spawn(.{}, Fp8DequantTask.run, .{&dtasks[ti]}) catch null;
        }
    }
    for (0..nth) |ti| if (ths[ti] == null) dtasks[ti].run();
    for (0..nth) |ti| if (ths[ti]) |th| th.join();
}
