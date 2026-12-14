// SPDX-License-Identifier: Apache-2.0
//! Rank-local NVMe row cache. Cold prompt rows are gathered in parallel.
//! All cache mutations remain serial and follow the input order.
const std = @import("std");
const ep = @import("../engram_fp8.zig");
const gather = @import("engram_gather.zig");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const Node = std.DoublyLinkedList.Node;

pub const OpenSpec = struct {
    path: []const u8,
    base_offset: u64 = ep.header_bytes,
    lo: u64,
    len: u64,
    row_bytes: u32,
};

const Entry = struct {
    node: Node = .{},
    slot: usize,
    row_id: u64,

    fn from(node: *Node) *Entry {
        return @fieldParentPtr("node", node);
    }
};

const Table = struct {
    file: Io.File,
    base_offset: u64,
    lo: u64,
    len: u64,
    rb: usize,
    buf: []u8,
    entries: []Entry,
    used: usize = 0,
    evictions: usize = 0,
    map: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    lru: std.DoublyLinkedList = .{},

    fn init(gpa: Allocator, io: Io, spec: OpenSpec, capacity: u32) !Table {
        if (spec.len == 0 or spec.row_bytes == 0) return error.BadEngramRows;
        const limit = try std.math.add(u64, spec.lo, spec.len);
        _ = try std.math.add(u64, spec.base_offset, try std.math.mul(u64, limit, spec.row_bytes));
        const slots = @max(capacity, 1);
        const entries = try gpa.alloc(Entry, slots);
        errdefer gpa.free(entries);
        const storage = try gpa.alloc(u8, try std.math.mul(usize, slots, spec.row_bytes));
        errdefer gpa.free(storage);
        return .{
            .entries = entries,
            .buf = storage,
            .file = try Io.Dir.cwd().openFile(io, spec.path, .{}),
            .base_offset = spec.base_offset,
            .rb = spec.row_bytes,
            .lo = spec.lo,
            .len = spec.len,
        };
    }

    fn deinit(t: *Table, gpa: Allocator, io: Io) void {
        t.file.close(io);
        t.map.deinit(gpa);
        gpa.free(t.buf);
        gpa.free(t.entries);
    }

    fn row(t: *Table, slot: usize) []u8 {
        return t.buf[slot * t.rb ..][0..t.rb];
    }

    // The slot is not evicted until its replacement has been read completely.
    fn consume(t: *Table, io: Io, id: u64, dst: []u8, ready: bool) !void {
        if (t.map.get(id)) |slot| {
            const node = &t.entries[slot].node;
            if (node != t.lru.first) {
                t.lru.remove(node);
                t.lru.prepend(node);
            }
            if (!ready) @memcpy(dst, t.row(slot));
            return;
        }
        if (!ready) {
            const offset = t.base_offset + id * t.rb;
            if (try t.file.readPositionalAll(io, dst, offset) != dst.len) return error.ShortRead;
        }
        const slot = if (t.used == t.entries.len) blk: {
            const old = Entry.from(t.lru.popLast().?);
            const removed = t.map.remove(old.row_id);
            std.debug.assert(removed);
            // Keep probe chains bounded under churn without changing slot or LRU order.
            // Clearing tombstones in place neither allocates nor moves cached rows.
            t.evictions += 1;
            if (t.evictions >= @max(1, t.entries.len / 4)) {
                t.map.rehash(std.hash_map.AutoContext(u64){});
                t.evictions = 0;
            }
            break :blk old.slot;
        } else blk: {
            t.used += 1;
            break :blk t.used - 1;
        };
        @memcpy(t.row(slot), dst);
        t.entries[slot] = .{ .slot = slot, .row_id = id };
        t.lru.prepend(&t.entries[slot].node);
        t.map.putAssumeCapacityNoClobber(id, slot);
    }
};

pub const Rows = struct {
    tables: []Table,
    io: Io,
    gpa: Allocator,
    batch: gather.Batch,

    pub fn open(gpa: Allocator, io: Io, specs: []const OpenSpec, cache_rows: u32) !*Rows {
        const self = try gpa.create(Rows);
        errdefer gpa.destroy(self);
        const tables = try gpa.alloc(Table, specs.len);
        errdefer gpa.free(tables);
        var initialized: usize = 0;
        errdefer for (tables[0..initialized]) |*t| t.deinit(gpa, io);
        for (tables, specs) |*t, spec| {
            t.* = try Table.init(gpa, io, spec, cache_rows);
            initialized += 1;
        }
        self.* = .{ .tables = tables, .gpa = gpa, .io = io, .batch = try gather.Batch.init(gpa) };
        return self;
    }

    pub fn close(r: *Rows) void {
        const gpa = r.gpa;
        r.batch.deinit(gpa);
        for (r.tables) |*t| t.deinit(gpa, r.io);
        gpa.free(r.tables);
        gpa.destroy(r);
    }

    // No borrowed prompt buffer or pending I/O may outlive the call to rawRows.
    pub fn issue(_: *Rows, _: usize, _: []const i64) !void {}

    pub fn rawRows(r: *Rows, li: usize, idx: []const i64, out: []u8) !void {
        if (li >= r.tables.len) return error.BadEngramRows;
        const t = &r.tables[li];
        if (out.len != try std.math.mul(usize, idx.len, t.rb)) return error.BadEngramRows;
        for (idx) |id| {
            if (id < 0) return error.BadEngramRows;
            const u: u64 = @intCast(id);
            if (u < t.lo or u - t.lo >= t.len) return error.BadEngramRows;
        }
        var start: usize = 0;
        while (start < idx.len) {
            const n = @min(gather.capacity, idx.len - start);
            const ids = idx[start..][0..n];
            const dst = out[start * t.rb ..][0 .. n * t.rb];
            const ready = n >= gather.threshold;
            if (ready) try r.batch.fill(r.io, t, ids, dst);
            const size = @min(t.entries.len, t.used + n);
            try t.map.ensureTotalCapacity(r.gpa, @intCast(size));
            for (ids, 0..) |id, i| try t.consume(r.io, @intCast(id), dst[i * t.rb ..][0..t.rb], ready);
            start += n;
        }
    }
};
