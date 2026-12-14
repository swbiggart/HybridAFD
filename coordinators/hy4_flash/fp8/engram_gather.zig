//! Bounded positional reads for Hy4 prompt rows. Disk workers write distinct
//! output rows. Only the caller touches the row cache, in original input order.
const std = @import("std");
const Io = std.Io;

// Four thousand prompt positions across sixteen heads. Larger calls are
// partitioned by the caller, never by changing the model's prefill width.
pub const capacity = 4096 * 16;
pub const threshold = 256;
const max_readers = 16;

const Task = struct {
    file: Io.File,
    io: Io,
    base: u64,
    bytes: usize,
    ids: []const i64,
    positions: []const usize,
    out: []u8,
    failure: ?anyerror = null,

    fn run(t: *Task) void {
        t.read() catch |err| {
            t.failure = err;
        };
    }

    fn read(t: *const Task) !void {
        for (t.positions) |i| {
            const off = try std.math.add(u64, t.base, try std.math.mul(u64, @intCast(t.ids[i]), t.bytes));
            const dst = t.out[i * t.bytes ..][0..t.bytes];
            if (try t.file.readPositionalAll(t.io, dst, off) != t.bytes) return error.ShortRead;
        }
    }
};

pub const Batch = struct {
    first: std.AutoHashMapUnmanaged(u64, usize) = .empty,
    missing: []usize,

    pub fn init(gpa: std.mem.Allocator) !Batch {
        var b = Batch{ .missing = try gpa.alloc(usize, capacity) };
        errdefer b.deinit(gpa);
        try b.first.ensureTotalCapacity(gpa, capacity);
        return b;
    }

    pub fn deinit(b: *Batch, gpa: std.mem.Allocator) void {
        b.first.deinit(gpa);
        gpa.free(b.missing);
        b.* = undefined;
    }

    pub fn fill(b: *Batch, io: Io, t: anytype, ids: []const i64, out: []u8) !void {
        if (ids.len > capacity or t.rb == 0 or out.len != try std.math.mul(usize, ids.len, t.rb))
            return error.BadEngramRows;
        b.first.clearRetainingCapacity();
        var misses: usize = 0;
        // Snapshot hits before replay can evict any of them. Record only the
        // first cold occurrence of each row. Duplicate copies wait for join.
        for (ids, 0..) |raw, i| {
            if (raw < 0) return error.BadEngramRows;
            const id: u64 = @intCast(raw);
            if (id < t.lo or id - t.lo >= t.len) return error.BadEngramRows;
            if (t.map.get(id)) |slot| {
                @memcpy(out[i * t.rb ..][0..t.rb], t.buf[slot * t.rb ..][0..t.rb]);
                continue;
            }
            const first = b.first.getOrPutAssumeCapacity(id);
            if (first.found_existing) continue;
            first.value_ptr.* = i;
            b.missing[misses] = i;
            misses += 1;
        }
        if (misses == 0) return;
        const n = @min(max_readers, (misses + 63) / 64);
        var tasks: [max_readers]Task = undefined;
        var threads: [max_readers - 1]?std.Thread = undefined;
        for (0..n) |k| {
            tasks[k] = .{
                .file = t.file,
                .io = io,
                .base = t.base_offset,
                .bytes = t.rb,
                .ids = ids,
                .positions = b.missing[misses * k / n .. misses * (k + 1) / n],
                .out = out,
            };
            if (k + 1 == n) {
                tasks[k].run();
            } else {
                // Linux reserves executable TLS inside the thread stack. The
                // complete server needs more space than a small reader alone.
                threads[k] = std.Thread.spawn(.{}, Task.run, .{&tasks[k]}) catch null;
                if (threads[k] == null) tasks[k].run();
            }
        }
        for (threads[0 .. n - 1]) |thread| if (thread) |th| th.join();
        for (tasks[0..n]) |task| if (task.failure) |err| return err;
        for (ids, 0..) |raw, i| {
            const j = b.first.get(@intCast(raw)) orelse continue;
            if (j != i) @memcpy(out[i * t.rb ..][0..t.rb], out[j * t.rb ..][0..t.rb]);
        }
    }
};
