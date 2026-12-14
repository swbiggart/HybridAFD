// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Weight placement over one CUDA driver and the same stream that owns this engine's inference commands.
const std = @import("std");
pub fn Backend(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const Buffer = cuda.DeviceBuffer;
        const page_blocks: usize = 128;
        const stage_slots: usize = 4;
        const stage_slot_bytes: usize = 16 * 1024 * 1024;
        const stage_total_bytes: usize = stage_slot_bytes * stage_slots;
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        context: ?*const cuda.Context = null,
        stage_buf: ?cuda.HostBuffer = null,
        stage_events: [stage_slots]?cuda.Event = @splat(null),
        stage_pending: [stage_slots]bool = @splat(false),
        stage_cursor: usize = 0,
        page_compare: ?cuda.Function = null,
        page_flags: ?Buffer = null,
        stage_last_slot: usize = 0,
        /// Every entry can run on a different lane worker; copy-source custody uses this same current context.
        pub fn enter(self: *Self) !void {
            const context = self.context orelse return error.Qwen4ContextMissing;
            if (context.d != self.driver or self.stream.d != self.driver) return error.Qwen4DeviceContext;
            try context.makeCurrent();
        }
        pub fn freeDeviceBytes(self: *Self) u64 {
            self.enter() catch return 0;
            var free: usize = 0;
            var total: usize = 0;
            if (self.driver.api.cuMemGetInfo_v2(&free, &total) != 0) return 0;
            var free_u64: u64 = @intCast(free);
            if (std.c.getenv("AFD_SIM_VRAM_GIB")) |raw| {
                const s = std.mem.span(raw);
                if (s.len > 0) {
                    if (std.fmt.parseFloat(f64, s)) |gib| {
                        if (std.math.isFinite(gib) and gib > 0.0 and gib <= 4096.0) {
                            const cap_bytes: u64 = @intFromFloat(gib * 1073741824.0);
                            const used: u64 = @as(u64, @intCast(total)) -| free_u64;
                            const sim_free: u64 = cap_bytes -| used;
                            free_u64 = @min(free_u64, sim_free);
                        }
                    } else |_| {}
                }
            }
            return free_u64;
        }
        /// Called at open, never during prefill.
        pub fn preparePageCheck(self: *Self, compare: cuda.Function) !void {
            if (self.page_flags != null) return error.Qwen4DeviceContext;
            self.page_flags = try self.allocate(page_blocks);
            self.page_compare = compare;
        }
        /// Only a token-hash hit on a different physical page reaches this
        /// branch. Order the comparison after KV writers on the same stream.
        pub fn equalKvPages(self: *Self, arena: Buffer, first: usize, second: usize, bytes: usize) !bool {
            const compare = self.page_compare orelse return false;
            const flags = self.page_flags orelse return false;
            if (bytes == 0 or (first | second | bytes) % 16 != 0 or
                first > arena.len or bytes > arena.len - first or
                second > arena.len or bytes > arena.len - second) return error.Qwen4StateRange;
            try self.enter();
            if (arena.d != self.driver or flags.d != self.driver) return error.Qwen4DeviceContext;
            var args: cuda.Args = .{};
            args.add(try arena.at(first));
            args.add(try arena.at(second));
            args.add(@as(u64, @intCast(bytes / 16)));
            args.add(try flags.at(0));
            try cuda.launch.launch(compare, .{ .grid = .{ .x = page_blocks }, .block = .{ .x = 256 } }, self.stream, &args);
            try self.drain();
            var changed: [page_blocks]u8 = undefined;
            try flags.download(0, &changed);
            return std.mem.allEqual(u8, &changed, 0);
        }
        pub fn freeStage(self: *Self) void {
            self.page_compare = null;
            if (self.page_flags) |*flags| {
                flags.free();
                self.page_flags = null;
            }
            for (&self.stage_events) |*ev| {
                if (ev.*) |*e| {
                    e.deinit();
                    ev.* = null;
                }
            }
            if (self.stage_buf) |*sb| {
                sb.free();
                self.stage_buf = null;
            }
            self.stage_pending = @splat(false);
            self.stage_cursor = 0;
            self.stage_last_slot = 0;
        }
        fn ensureStage(self: *Self) ?[]align(16) u8 {
            if (self.stage_buf) |sb| return sb.bytes;
            const sb = cuda.HostBuffer.alloc(self.driver, stage_total_bytes) catch return null;
            self.stage_buf = sb;
            for (&self.stage_events) |*ev| {
                ev.* = cuda.Event.init(self.driver, false) catch null;
            }
            return sb.bytes;
        }
        fn waitSlot(self: *Self, slot: usize) !void {
            if (!self.stage_pending[slot]) return;
            if (self.stage_events[slot]) |ev| {
                try ev.synchronize();
            } else {
                try self.stream.synchronize();
            }
            self.stage_pending[slot] = false;
        }
        /// Returns a reusable pinned host slice from a 4-slot x 16 MiB ring (per-slot non-timing event wait,
        /// eliminating mid-prefill stream drain stalls across embed + all 4 PLE layers).
        pub fn stageSlice(self: *Self, comptime T: type, count: usize, slot_hint: u1) !?[]T {
            _ = slot_hint;
            const bytes_need = count * @sizeOf(T);
            if (bytes_need == 0 or bytes_need > stage_slot_bytes) return null;
            try self.enter();
            const buf = self.ensureStage() orelse return null;
            const slot = self.stage_cursor % stage_slots;
            self.stage_cursor +%= 1;
            try self.waitSlot(slot);
            self.stage_last_slot = slot;
            const base = buf[slot * stage_slot_bytes ..][0..bytes_need];
            const typed: [*]T = @ptrCast(@alignCast(base.ptr));
            self.stage_pending[slot] = true;
            return typed[0..count];
        }
        /// Direct async H2D from memory already inside our pinned staging ring (50 GB/s PCIe, zero copy_source overhead).
        pub fn writePinned(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > to.len or bytes.len > to.len - offset) return error.Qwen4StateRange;
            if (bytes.len == 0) return;
            try self.driver.check(self.driver.api.cuMemcpyHtoDAsync_v2(try to.at(offset), bytes.ptr, bytes.len, self.stream.handle), "qwen4 pinned upload");
            const slot = self.stage_last_slot;
            if (slot < stage_slots) {
                if (self.stage_events[slot]) |ev| {
                    try ev.record(self.stream);
                }
                self.stage_pending[slot] = true;
            }
        }
        fn parallelCopy(dst: []u8, src: []const u8) void {
            if (dst.len < 4 * 1024 * 1024) {
                @memcpy(dst, src);
                return;
            }
            const Worker = struct {
                fn run(d: []u8, s: []const u8) void {
                    @memcpy(d, s);
                }
            };
            const n_threads: usize = @min(@as(usize, 8), dst.len / (2 * 1024 * 1024));
            if (n_threads <= 1) {
                @memcpy(dst, src);
                return;
            }
            var threads: [8]?std.Thread = @splat(null);
            const per = (dst.len + n_threads - 1) / n_threads;
            for (0..n_threads) |t| {
                const start = t * per;
                if (start >= dst.len) break;
                const end = @min(dst.len, start + per);
                threads[t] = std.Thread.spawn(.{}, Worker.run, .{ dst[start..end], src[start..end] }) catch null;
                if (threads[t] == null) @memcpy(dst[start..end], src[start..end]);
            }
            for (threads) |mt| if (mt) |th| th.join();
        }
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        pub fn allocate(self: *Self, n: usize) !Buffer {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            return Buffer.alloc(self.driver, n);
        }
        pub fn zero(self: *Self, b: Buffer, offset: usize, n: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or b.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or n > b.len - offset) return error.Qwen4StateRange;
            if (n == 0) return;
            try self.driver.check(self.driver.api.cuMemsetD8Async(try b.at(offset), 0, n, self.stream.handle), "qwen4 state zero");
        }
        pub fn copy(self: *Self, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver or from.d != self.driver) return error.Qwen4DeviceContext;
            if (to_offset > to.len or n > to.len - to_offset or from_offset > from.len or n > from.len - from_offset) return error.Qwen4StateRange;
            if (n == 0) return;
            try self.driver.check(self.driver.api.cuMemcpyDtoDAsync_v2(try to.at(to_offset), try from.at(from_offset), n, self.stream.handle), "qwen4 state copy");
        }
        pub fn upload(self: *Self, bytes: []const u8) !Buffer {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            return Buffer.fromHost(self.driver, bytes);
        }
        /// The shared copy-source owner retains a pinned copy until this inference stream finishes reading it.
        pub fn write(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver) return error.Qwen4DeviceContext;
            try to.uploadAsync(offset, bytes, self.stream.handle);
        }
        /// Direct async host->device copy (pinned double-buffered for >=64 KiB snapshots).
        pub fn writeDirect(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.enter();
            if (self.stream.d != self.driver or to.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > to.len or bytes.len > to.len - offset) return error.Qwen4StateRange;
            if (bytes.len == 0) return;
            if (bytes.len >= 64 * 1024) {
                if (self.ensureStage()) |buf| {
                    try self.waitSlot(0);
                    try self.waitSlot(1);
                    var pos: usize = 0;
                    var half: usize = 0;
                    while (pos < bytes.len) {
                        const n = @min(stage_slot_bytes, bytes.len - pos);
                        const dst_stage = buf[half * stage_slot_bytes ..][0..n];
                        parallelCopy(dst_stage, bytes[pos..][0..n]);
                        if (pos > 0) try self.stream.synchronize();
                        try self.driver.check(self.driver.api.cuMemcpyHtoDAsync_v2(try to.at(offset + pos), dst_stage.ptr, n, self.stream.handle), "qwen4 snapshot restore");
                        pos += n;
                        half ^= 1;
                    }
                    try self.stream.synchronize();
                    return;
                }
            }
            try self.driver.check(self.driver.api.cuMemcpyHtoDAsync_v2(try to.at(offset), bytes.ptr, bytes.len, self.stream.handle), "qwen4 snapshot restore");
        }
        /// Direct async device->host copy (pinned double-buffered + parallel host copy for >=64 KiB snapshots).
        pub fn readInto(self: *Self, out: []u8, from: Buffer, offset: usize) !void {
            try self.enter();
            if (self.stream.d != self.driver or from.d != self.driver) return error.Qwen4DeviceContext;
            if (offset > from.len or out.len > from.len - offset) return error.Qwen4StateRange;
            if (out.len == 0) return;
            if (out.len >= 64 * 1024) {
                if (self.ensureStage()) |buf| {
                    try self.waitSlot(0);
                    try self.waitSlot(1);
                    const first_n = @min(stage_slot_bytes, out.len);
                    try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(buf.ptr, try from.at(offset), first_n, self.stream.handle), "qwen4 snapshot save");
                    try self.stream.synchronize();
                    var pos: usize = 0;
                    var cur_n: usize = first_n;
                    var half: usize = 0;
                    while (pos < out.len) {
                        const next_pos = pos + cur_n;
                        const next_n = if (next_pos < out.len) @min(stage_slot_bytes, out.len - next_pos) else 0;
                        if (next_n > 0) {
                            const next_stage = buf[(half ^ 1) * stage_slot_bytes ..][0..next_n];
                            try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(next_stage.ptr, try from.at(offset + next_pos), next_n, self.stream.handle), "qwen4 snapshot save");
                        }
                        const cur_stage = buf[half * stage_slot_bytes ..][0..cur_n];
                        parallelCopy(out[pos..][0..cur_n], cur_stage);
                        if (next_n > 0) try self.stream.synchronize();
                        pos = next_pos;
                        cur_n = next_n;
                        half ^= 1;
                    }
                    return;
                }
            }
            try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(out.ptr, try from.at(offset), out.len, self.stream.handle), "qwen4 snapshot save");
        }
        pub fn release(_: *Self, buffer: Buffer) void {
            // The owner releases only after its entry/drain proved this thread's context and completion.
            var owned = buffer;
            owned.free();
        }
        pub fn drain(self: *Self) !void {
            try self.enter();
            if (self.stream.d != self.driver) return error.Qwen4DeviceContext;
            try self.stream.synchronize();
            self.stage_pending = @splat(false);
        }
    };
}
