// SPDX-License-Identifier: Apache-2.0
//! Preallocated Decode & Prefill Metal 4 Arenas + BF16 Byte-Shuffle / Zstd-Zlib Task Helpers.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const tuning_loader = @import("../tuning_loader.zig");
const wire_safety = @import("../wire_safety.zig");
const common_zstd = @import("../common/zstd_bounded.zig");
const common_stats = @import("../common/stats.zig");
const pso_spec = @import("../common/pso_spec.zig");

const ex = pkg.pipelines.experts;
const xm = pkg.pipelines.xmma;
const RuntimeModelDims = tuning_loader.RuntimeModelDims;
const GroupedTile = pso_spec.GroupedTile;
const ZlibApi = common_zstd.ZlibApi;
const nowNs = common_stats.nowNs;
const align256 = common_stats.align256;

pub const MAX_DECODE_ROWS: u32 = 128;
pub const MAX_PREFILL_ROWS: u32 = 2688;

// ============================================================================
// Preallocated Decode Microbatch Arena (up to 128 rows) & Prefill Arena (up to 2688 rows)
// ============================================================================
/// One heap per decode arena. The shared-event completion wait makes both
/// stamps CPU-visible, even if command feedback is still in flight. Stamps
/// bracket only the encoder work, after the pre-armed queue's gate.
pub const DecodeTimer = struct {
    const objc = mtl.objc;
    const range = mtl.types.Range{ .location = 0, .length = 2 };

    heap: objc.Id,
    frequency: u64,

    pub fn init(device: mtl.Device) !DecodeTimer {
        const kind: isize = 1; // MTL4CounterHeapTypeTimestamp
        const frequency = objc.msg(u64, device.id, "queryTimestampFrequency", .{});
        if (frequency == 0 or objc.msg(usize, device.id, "sizeOfCounterHeapEntry:", .{kind}) != @sizeOf(u64))
            return error.UnsupportedDecodeTimer;
        const desc = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTL4CounterHeapDescriptor"), "alloc", .{}), "init", .{});
        defer objc.release(desc);
        objc.msg(void, desc, "setType:", .{kind});
        objc.msg(void, desc, "setCount:", .{range.length});
        var err: ?objc.Id = null;
        const heap = objc.msg(?objc.Id, device.id, "newCounterHeapWithDescriptor:error:", .{ desc, &err }) orelse {
            std.log.err("Metal decode timer: {s}", .{objc.errorText(err)});
            return error.DecodeTimerUnavailable;
        };
        return .{ .heap = heap, .frequency = frequency };
    }

    pub fn stamp(t: DecodeTimer, e: mtl.ComputeEncoder, index: usize) void {
        if (index == 0) objc.msg(void, t.heap, "invalidateCounterRange:", .{range});
        objc.msg(void, e.id, "writeTimestampWithGranularity:intoHeap:atIndex:", .{ @as(isize, 1), t.heap, index });
    }

    pub fn elapsedUs(t: DecodeTimer, start_ns: u64) !u32 {
        const data = objc.msg(?objc.Id, t.heap, "resolveCounterRange:", .{range}) orelse return error.MissingDecodeTimestamp;
        if (objc.msg(usize, data, "length", .{}) != 2 * @sizeOf(u64)) return error.InvalidDecodeTimestamp;
        const ticks: [*]align(1) const u64 = @ptrCast(objc.msg([*]const u8, data, "bytes", .{}));
        const us = try common_stats.decodeTimestampUs(ticks[0], ticks[1], t.frequency);
        try common_stats.checkDecodeInterval(us, nowNs() -| start_ns);
        return us;
    }
};

pub const DecodeArena = struct {
    timer: ?DecodeTimer = null,
    buf: mtl.Buffer,
    x: ex.Ref,
    y: ex.Ref,
    y_f32: ex.Ref,
    ids: ex.Ref,
    wts: ex.Ref,
    ones: ex.Ref,
    xq: ex.Ref,
    xqs: ex.Ref,
    slots: ex.Ref,
    nslots: ex.Ref,
    pairs: ex.Ref,
    where: ex.Ref,
    act: ex.Ref,
    eout: ex.Ref,
    // Lock-free per-MB single-pass NAX (xmma) scratch (~5.2 MiB per MB)
    xtiles: ex.Ref,
    xcodes: ex.Ref,
    xscales: ex.Ref,
    xdq: ex.Ref,
    // Per-MB grouped-by-expert decode staging (~24 KiB per MB)
    grp_tiles: ex.Ref,
    grp_slots: ex.Ref,
    slot_rstd: ex.Ref,
    total_bytes: usize,

    pub fn init(device: mtl.Device, dims: RuntimeModelDims, ep_world: u32) !DecodeArena {
        const call: ex.Call = .{ .rows = MAX_DECODE_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts, .topk = dims.topk };
        const eb = ex.bytes(call);
        const xmb = xm.bytes(.{ .rows = MAX_DECODE_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts }, true);
        const npairs: usize = @as(usize, MAX_DECODE_ROWS) * dims.topk;
        const max_grp_tiles: usize = npairs + dims.experts;

        var off: usize = 0;
        const x_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const y_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const y_f32_off = off;
        if (ep_world > 1) {
            off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 4);
        }
        const ids_off = off;
        off = align256(off + npairs * 4);
        const wts_off = off;
        off = align256(off + npairs * 4);
        const ones_off = off;
        off = align256(off + npairs * 4);
        const xq_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * dims.hidden * 2);
        const xqs_off = off;
        off = align256(off + @as(usize, MAX_DECODE_ROWS) * (dims.hidden / 32) * 4);
        const slots_off = off;
        off = align256(off + eb[0]);
        const nslots_off = off;
        off = align256(off + @max(eb[1], 64));
        const pairs_off = off;
        off = align256(off + eb[2]);
        const where_off = off;
        off = align256(off + eb[3]);
        const act_off = off;
        off = align256(off + @max(@max(eb[4], xmb[3]), npairs * dims.inter * 2));
        const eout_off = off;
        off = align256(off + @max(@max(eb[5], xmb[4]), npairs * dims.hidden * 2));
        const xtiles_off = off;
        off = align256(off + xmb[0]);
        const xcodes_off = off;
        off = align256(off + xmb[1]);
        const xscales_off = off;
        off = align256(off + xmb[2]);
        const xdq_off = off;
        off = align256(off + xmb[5]);
        const grp_tiles_off = off;
        off = align256(off + max_grp_tiles * @sizeOf(GroupedTile));
        const grp_slots_off = off;
        off = align256(off + npairs * 4);
        const slot_rstd_off = off;
        off = align256(off + npairs * 4);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const ones_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ones_off));
        for (0..npairs) |i| ones_ptr[i] = 1.0;

        return .{
            .buf = buf,
            .x = .{ .buf = buf, .off = x_off },
            .y = .{ .buf = buf, .off = y_off },
            .y_f32 = .{ .buf = buf, .off = y_f32_off },
            .ids = .{ .buf = buf, .off = ids_off },
            .wts = .{ .buf = buf, .off = wts_off },
            .ones = .{ .buf = buf, .off = ones_off },
            .xq = .{ .buf = buf, .off = xq_off },
            .xqs = .{ .buf = buf, .off = xqs_off },
            .slots = .{ .buf = buf, .off = slots_off },
            .nslots = .{ .buf = buf, .off = nslots_off },
            .pairs = .{ .buf = buf, .off = pairs_off },
            .where = .{ .buf = buf, .off = where_off },
            .act = .{ .buf = buf, .off = act_off },
            .eout = .{ .buf = buf, .off = eout_off },
            .xtiles = .{ .buf = buf, .off = xtiles_off },
            .xcodes = .{ .buf = buf, .off = xcodes_off },
            .xscales = .{ .buf = buf, .off = xscales_off },
            .xdq = .{ .buf = buf, .off = xdq_off },
            .grp_tiles = .{ .buf = buf, .off = grp_tiles_off },
            .grp_slots = .{ .buf = buf, .off = grp_slots_off },
            .slot_rstd = .{ .buf = buf, .off = slot_rstd_off },
            .total_bytes = off,
        };
    }

    pub fn deinit(a: *DecodeArena) void {
        if (a.timer) |t| mtl.objc.release(t.heap);
        a.buf.deinit();
    }
};

pub const PrefillArena = struct {
    buf: mtl.Buffer,
    // Dual zero-copy I/O banks (bank[0..1]) so nc=2 raw 10GbE sockets overlap TCP readv/writev 100% with GPU!
    x: [2]ex.Ref,
    y: [2]ex.Ref,
    y_f32: [2]ex.Ref,
    ids: [2]ex.Ref,
    wts: [2]ex.Ref,
    // FP8 E4M3FN prefill wire staging banks (n_rows >= 33 only!)
    fp8_in_scales: [2]ex.Ref,
    fp8_in_data: [2]ex.Ref,
    fp8_out_scales: [2]ex.Ref,
    fp8_out_data: [2]ex.Ref,
    // Grouped-by-expert Metal 4 prefill staging
    grp_tiles: ex.Ref,
    grp_slots: ex.Ref,
    slot_rstd: ex.Ref,
    ts_ones: ex.Ref,
    ones: ex.Ref,
    slots: ex.Ref,
    nslots: ex.Ref,
    pairs: ex.Ref,
    where: ex.Ref,
    xtiles: ex.Ref,
    xcodes: ex.Ref,
    xscales: ex.Ref,
    act: ex.Ref,
    eout: ex.Ref,
    xdq: ex.Ref,
    total_bytes: usize,

    pub fn init(device: mtl.Device, dims: RuntimeModelDims, ep_world: u32) !PrefillArena {
        const xmb = xm.bytes(.{ .rows = MAX_PREFILL_ROWS, .k = dims.hidden, .n = dims.inter, .experts = dims.experts }, true);
        const npairs: usize = @as(usize, MAX_PREFILL_ROWS) * dims.topk;
        const max_grp_tiles: usize = npairs + dims.experts;

        var off: usize = 0;
        var x_off: [2]usize = undefined;
        var y_off: [2]usize = undefined;
        var y_f32_off: [2]usize = undefined;
        var ids_off: [2]usize = undefined;
        var wts_off: [2]usize = undefined;
        var fp8_is_off: [2]usize = undefined;
        var fp8_id_off: [2]usize = undefined;
        var fp8_os_off: [2]usize = undefined;
        var fp8_od_off: [2]usize = undefined;
        for (0..2) |bk| {
            x_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 2);
            y_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 2);
            y_f32_off[bk] = off;
            if (ep_world > 1) {
                off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden * 4);
            }
            ids_off[bk] = off;
            off = align256(off + npairs * 4);
            wts_off[bk] = off;
            off = align256(off + npairs * 4);
            fp8_is_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * 4);
            fp8_id_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
            fp8_os_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * 4);
            fp8_od_off[bk] = off;
            off = align256(off + @as(usize, MAX_PREFILL_ROWS) * dims.hidden);
        }
        const grp_tiles_off = off;
        off = align256(off + max_grp_tiles * @sizeOf(GroupedTile));
        const grp_slots_off = off;
        off = align256(off + npairs * 4);
        const slot_rstd_off = off;
        off = align256(off + npairs * 4);
        const ts_ones_off = off;
        off = align256(off + @as(usize, dims.experts) * 4);
        const ones_off = off;
        off = align256(off + npairs * 4);
        const slots_off = off;
        off = align256(off + 12 * npairs);
        const nslots_off = off;
        off = align256(off + 64);
        const pairs_off = off;
        off = align256(off + 4 * npairs);
        const where_off = off;
        off = align256(off + 4 * npairs);
        const xtiles_off = off;
        off = align256(off + xmb[0]);
        const xcodes_off = off;
        off = align256(off + xmb[1]);
        const xscales_off = off;
        off = align256(off + xmb[2]);
        const act_off = off;
        off = align256(off + @max(xmb[3], npairs * dims.inter * 2));
        const eout_off = off;
        off = align256(off + @max(xmb[4], npairs * dims.hidden * 2));
        const xdq_off = off;
        off = align256(off + xmb[5]);

        const buf = try device.buffer(off, mtl.ResourceOptions.shared);
        @memset(buf.contents()[0..off], 0);
        const ones_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ones_off));
        for (0..npairs) |i| ones_ptr[i] = 1.0;
        const ts_ptr: [*]f32 = @ptrCast(@alignCast(buf.contents() + ts_ones_off));
        for (0..dims.experts) |i| ts_ptr[i] = 1.0;

        return .{
            .buf = buf,
            .x = .{ .{ .buf = buf, .off = x_off[0] }, .{ .buf = buf, .off = x_off[1] } },
            .y = .{ .{ .buf = buf, .off = y_off[0] }, .{ .buf = buf, .off = y_off[1] } },
            .y_f32 = .{ .{ .buf = buf, .off = y_f32_off[0] }, .{ .buf = buf, .off = y_f32_off[1] } },
            .ids = .{ .{ .buf = buf, .off = ids_off[0] }, .{ .buf = buf, .off = ids_off[1] } },
            .wts = .{ .{ .buf = buf, .off = wts_off[0] }, .{ .buf = buf, .off = wts_off[1] } },
            .fp8_in_scales = .{ .{ .buf = buf, .off = fp8_is_off[0] }, .{ .buf = buf, .off = fp8_is_off[1] } },
            .fp8_in_data = .{ .{ .buf = buf, .off = fp8_id_off[0] }, .{ .buf = buf, .off = fp8_id_off[1] } },
            .fp8_out_scales = .{ .{ .buf = buf, .off = fp8_os_off[0] }, .{ .buf = buf, .off = fp8_os_off[1] } },
            .fp8_out_data = .{ .{ .buf = buf, .off = fp8_od_off[0] }, .{ .buf = buf, .off = fp8_od_off[1] } },
            .grp_tiles = .{ .buf = buf, .off = grp_tiles_off },
            .grp_slots = .{ .buf = buf, .off = grp_slots_off },
            .slot_rstd = .{ .buf = buf, .off = slot_rstd_off },
            .ts_ones = .{ .buf = buf, .off = ts_ones_off },
            .ones = .{ .buf = buf, .off = ones_off },
            .slots = .{ .buf = buf, .off = slots_off },
            .nslots = .{ .buf = buf, .off = nslots_off },
            .pairs = .{ .buf = buf, .off = pairs_off },
            .where = .{ .buf = buf, .off = where_off },
            .xtiles = .{ .buf = buf, .off = xtiles_off },
            .xcodes = .{ .buf = buf, .off = xcodes_off },
            .xscales = .{ .buf = buf, .off = xscales_off },
            .act = .{ .buf = buf, .off = act_off },
            .eout = .{ .buf = buf, .off = eout_off },
            .xdq = .{ .buf = buf, .off = xdq_off },
            .total_bytes = off,
        };
    }

    pub fn deinit(a: *PrefillArena) void {
        a.buf.deinit();
    }
};

// ============================================================================
// Lossless BF16 Byte-Shuffle + Zstd Decompress / Zlib Compress Helpers
// ============================================================================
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

pub fn zstdDecodeInto(compressed: []const u8, dst_buf: []u8, expected_raw: usize) ![]const u8 {
    return wire_safety.zstdDecodeIntoBounded(compressed, dst_buf, expected_raw);
}

pub const DecompTask = struct {
    comp: []const u8,
    scratch: []u8,
    raw_bytes: usize,
    row_offset: u32,
    row_count: u32,
    hidden: u32,
    dst: [*]u8,
    failed: bool = false,

    pub fn run(self: *DecompTask) void {
        const raw = zstdDecodeInto(self.comp, self.scratch, self.raw_bytes) catch {
            self.failed = true;
            return;
        };
        const bf_cnt = @as(usize, self.row_count) * self.hidden;
        const dst_off = @as(usize, self.row_offset) * self.hidden * 2;
        unshuffleBf16(raw[0..bf_cnt], raw[bf_cnt .. 2 * bf_cnt], self.dst[dst_off .. dst_off + bf_cnt * 2]);
    }
};

pub const CompTask = struct {
    zlib: ZlibApi,
    src: [*]const u8,
    shuf: []u8,
    out: []u8,
    row_offset: u32,
    row_count: u32,
    hidden: u32,
    comp_len: usize = 0,
    failed: bool = false,

    pub fn run(self: *CompTask) void {
        const bf_cnt = @as(usize, self.row_count) * self.hidden;
        const raw_b = bf_cnt * 2;
        const src_off = @as(usize, self.row_offset) * raw_b / self.row_count;
        shuffleBf16(self.src[src_off .. src_off + raw_b], self.shuf[0..bf_cnt], self.shuf[bf_cnt .. 2 * bf_cnt]);
        var dst_len: c_ulong = @intCast(self.out.len);
        const rc = self.zlib.compress2.?(self.out.ptr, &dst_len, self.shuf.ptr, @intCast(raw_b), 1);
        if (rc != 0) {
            self.failed = true;
            return;
        }
        self.comp_len = @intCast(dst_len);
    }
};
