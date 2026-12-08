// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Prompt states pack only the kept prefix and complete QSA blocks; all copies stay on the owning inference queue.
const std = @import("std");
const cfg = @import("config.zig");
const state_ = @import("state.zig");
pub fn Snapshot(comptime B: type) type {
    return struct {
        const Self = @This();
        const State = state_.State(B);
        pub const host_backed = @hasDecl(B, "readInto") and @hasDecl(B, "writeDirect");
        const Storage = if (host_backed) union(enum) { device: B.Buffer, host: []u8 } else B.Buffer;
        const vram_safety_margin: u64 = 4 * 1024 * 1024 * 1024;
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        key: [32]u8,
        buffer: Storage,
        mtp_buf: []u8 = &.{},
        tokens: []u32,
        at: usize,
        bytes: usize,
        payload_bytes: usize,
        charged: u64,
        ready: bool = false,
        last_valid: bool = false,
        retained_next: ?*Self = null,
        fn forceHostSnapshot() bool {
            const env_val = std.c.getenv("AFD_SNAPSHOT_HOST") orelse return false;
            const s = std.mem.span(env_val);
            return s.len > 0 and s[0] != '0';
        }
        pub fn deviceBytes(s: *const State) !usize {
            return std.math.add(usize, (try s.layout.savedBytes(s.c, s.pos)) - s.layout.history_bytes, try std.math.mul(usize, s.c.vocab, 2));
        }
        pub fn charge(s: *const State) !u64 {
            return std.math.add(u64, try B.allocationBytes(try deviceBytes(s)), try std.math.add(u64, @sizeOf(Self), try std.math.mul(u64, s.pos, 4)));
        }
        /// Open queues no work. A failed capture leaves this owner available for close or a successful drain retry.
        pub fn open(a: std.mem.Allocator, s: *const State, key: [32]u8, budget: u64) !Self {
            if (s.phase != .ready) return error.Qwen4SnapshotPhase;
            const charged = try charge(s);
            if (charged > budget) return error.Qwen4SnapshotBudget;
            const tokens = try a.dupe(u32, s.history());
            errdefer a.free(tokens);
            const n = try deviceBytes(s);
            const storage: Storage = if (comptime host_backed) blk: {
                if (!forceHostSnapshot() and @hasDecl(B, "freeDeviceBytes")) {
                    if (s.backend.freeDeviceBytes() >= @as(u64, n) + vram_safety_margin) {
                        if (s.backend.allocate(n)) |dev_buf| {
                            break :blk .{ .device = dev_buf };
                        } else |_| {}
                    }
                }
                break :blk .{ .host = try a.alloc(u8, n) };
            } else try s.backend.allocate(n);
            return .{ .a = a, .backend = s.backend, .c = s.c, .key = key, .buffer = storage, .tokens = tokens, .at = s.pos, .bytes = n, .payload_bytes = n - s.c.vocab * 2, .charged = charged };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        pub fn deinitDrained(s: *Self) void {
            if (s.mtp_buf.len > 0) s.a.free(s.mtp_buf);
            if (comptime host_backed) {
                switch (s.buffer) {
                    .device => |dev_buf| s.backend.release(dev_buf),
                    .host => |host_buf| s.a.free(host_buf),
                }
            } else {
                s.backend.release(s.buffer);
            }
            s.a.free(s.tokens);
            s.* = undefined;
        }
        fn valid(s: *const Self, state: *const State, key: [32]u8) !void {
            if (s.backend != state.backend or s.c != state.c or !std.mem.eql(u8, &s.key, &key)) return error.Qwen4SnapshotIdentity;
            if (s.at > state.layout.capacity) return error.Qwen4SnapshotCapacity;
        }
        fn piece(s: *Self, state: *State, offset: usize, n: usize, cursor: *usize, save: bool) !void {
            if (n == 0) return;
            if (cursor.* > s.bytes or n > s.bytes - cursor.*) return error.Qwen4SnapshotLayout;
            if (comptime host_backed) {
                switch (s.buffer) {
                    .device => |dev_buf| {
                        if (save) try s.backend.copy(dev_buf, cursor.*, state.buffer, offset, n) else try s.backend.copy(state.buffer, offset, dev_buf, cursor.*, n);
                    },
                    .host => |host_buf| {
                        if (save) try s.backend.readInto(host_buf[cursor.*..][0..n], state.buffer, offset) else try s.backend.writeDirect(state.buffer, offset, host_buf[cursor.*..][0..n]);
                    },
                }
            } else {
                if (save) try s.backend.copy(s.buffer, cursor.*, state.buffer, offset, n) else try s.backend.copy(state.buffer, offset, s.buffer, cursor.*, n);
            }
            cursor.* += n;
        }
        fn move(s: *Self, state: *State, save: bool) !void {
            var cursor: usize = 0;
            const state_off = state.layout.kv_bytes + (if (save) state.cur_frame else 0) * state.layout.state_bytes;
            try s.piece(state, state_off, state.layout.state_bytes, &cursor, save);
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.key.bytes == 0) continue;
                const kv = s.at * s.c.kv_heads * s.c.head_dim * 2;
                try s.piece(state, layer.key.offset, kv, &cursor, save);
                try s.piece(state, layer.value.offset, kv, &cursor, save);
                try s.piece(state, layer.index.offset, s.at * s.c.index_dim * 2, &cursor, save);
                try s.piece(state, layer.pooled.offset, s.at / s.c.index_ratio * s.c.index_dim * 2, &cursor, save);
            }
            if (cursor != s.payload_bytes) return error.Qwen4SnapshotLayout;
        }
        pub fn capture(s: *Self, state: *State, key: [32]u8) !void {
            try s.valid(state, key);
            if (state.phase != .ready or state.pos != s.at or !std.mem.eql(u32, s.tokens, state.history())) return error.Qwen4SnapshotPhase;
            s.ready = false;
            s.last_valid = false;
            try s.move(state, true);
            s.ready = true;
        }
        /// Keeping the final logits allows a fully cached prompt to draw its first token without replaying a row.
        pub fn captureWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            if (last.kind != .bf16 or last.rows != 1 or last.width != s.c.vocab) return error.Qwen4SnapshotLogits;
            try s.capture(state, key);
            s.ready = false;
            if (comptime host_backed) {
                switch (s.buffer) {
                    .device => |dev_buf| try s.backend.copy(dev_buf, s.payload_bytes, last.buffer, last.offset, s.c.vocab * 2),
                    .host => |host_buf| try s.backend.readInto(host_buf[s.payload_bytes..][0 .. s.c.vocab * 2], last.buffer, last.offset),
                }
            } else {
                try s.backend.copy(s.buffer, s.payload_bytes, last.buffer, last.offset, s.c.vocab * 2);
            }
            s.last_valid = true;
            s.ready = true;
        }
        pub fn admitRestore(s: *const Self, state: *const State, key: [32]u8) !void {
            try s.valid(state, key);
            if (!s.ready or (state.phase != .ready and state.phase != .empty)) return error.Qwen4SnapshotPhase;
        }
        pub fn restore(s: *Self, state: *State, key: [32]u8) !void {
            try s.admitRestore(state, key);
            state.poison();
            try s.move(state, false);
            if (comptime host_backed) {
                if (s.buffer == .host) try s.backend.drain();
            }
            @memcpy(state.tokens[0..s.at], s.tokens);
            state.pos = s.at;
            state.base_pos = s.at;
            state.rows = 0;
            state.cur_frame = 0;
            state.row_base = 1;
            state.prefill_last_only = false;
            state.base_valid = false;
            state.phase = .ready;
        }
        pub fn restoreWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            try s.admitRestore(state, key);
            if (!s.last_valid or last.kind != .bf16 or last.rows != 1 or last.width != s.c.vocab) return error.Qwen4SnapshotLogits;
            errdefer state.poison();
            try s.restore(state, key);
            if (comptime host_backed) {
                switch (s.buffer) {
                    .device => |dev_buf| try s.backend.copy(last.buffer, last.offset, dev_buf, s.payload_bytes, s.c.vocab * 2),
                    .host => |host_buf| {
                        try s.backend.writeDirect(last.buffer, last.offset, host_buf[s.payload_bytes..][0 .. s.c.vocab * 2]);
                        try s.backend.drain();
                    },
                }
            } else {
                try s.backend.copy(last.buffer, last.offset, s.buffer, s.payload_bytes, s.c.vocab * 2);
            }
        }
    };
}
