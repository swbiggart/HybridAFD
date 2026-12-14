// SPDX-License-Identifier: Apache-2.0
//! Split-Shard L2 PLE Offload (`auto | rtx_ram | nvme`) for Qwen4-35B-A3B (FP8 & BF16).
//!
//! Keeps the 128-shard PLE n-gram embedding table (`20.5 GiB` FP8 / `41.0 GiB` BF16)
//! 100% off GPU VRAM, supporting:
//!   - `rtx_ram`: zero-copy mmap host RAM lookup (`MADV_RANDOM`) when host RAM suffices
//!   - `nvme`: positional `pread` directly via the already-open safetensors shard fds
//!     with `MADV_DONTNEED` so RTX host RAM stays `<= 8 GiB`
//!   - `auto`: selects `rtx_ram` when `/proc/meminfo` `MemAvailable >= max(64 GiB, 1.5 * ple_bytes)`,
//!     else falls back to `nvme` automatically.
const std = @import("std");
const builtin = @import("builtin");
const Reader = @import("reader.zig").Reader;
const quant = @import("core").quant;
const afd = @import("cuda_afd.zig");

pub const Mode = enum(u32) {
    rtx_ram = 0,
    nvme = 1,
};

extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;
extern "c" fn pthread_mutex_init(m: *std.c.pthread_mutex_t, attr: ?*const anyopaque) c_int;
extern "c" fn pthread_mutex_destroy(m: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_lock(m: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_mutex_unlock(m: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_init(c: *std.c.pthread_cond_t, attr: ?*const anyopaque) c_int;
extern "c" fn pthread_cond_destroy(c: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_wait(c: *std.c.pthread_cond_t, m: *std.c.pthread_mutex_t) c_int;
extern "c" fn pthread_cond_signal(c: *std.c.pthread_cond_t) c_int;
extern "c" fn pthread_cond_broadcast(c: *std.c.pthread_cond_t) c_int;

pub fn pinMacInteractiveQos() void {
    if (comptime builtin.os.tag == .macos) {
        const MacQos = struct {
            extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;
            threadlocal var pinned: bool = false;
        };
        if (!MacQos.pinned) {
            MacQos.pinned = true;
            _ = MacQos.pthread_set_qos_class_self_np(0x21, 0); // QOS_CLASS_USER_INTERACTIVE
        }
    }
}

const PlePool = struct {
    const bg_workers: usize = 15; // + calling thread = 16 total threads
    state: std.atomic.Value(u8) = .init(0), // 0=uninit, 1=initing, 2=ready, 3=failed
    call_mu: std.c.pthread_mutex_t = undefined,
    mu: std.c.pthread_mutex_t = undefined,
    cv_work: std.c.pthread_cond_t = undefined,
    cv_done: std.c.pthread_cond_t = undefined,
    gen: u64 = 0,
    done: usize = 0,
    active_bg: usize = 0,
    spawned_bg: usize = 0,
    tbl: ?*const SplitPleTable = null,
    ids: []const usize = &.{},
    out: []u16 = &.{},
    total_threads: usize = 1,

    fn ensure(self: *PlePool) bool {
        const st = self.state.load(.acquire);
        if (st == 2) return true;
        if (st == 3) return false;
        if (self.state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            _ = pthread_mutex_init(&self.call_mu, null);
            _ = pthread_mutex_init(&self.mu, null);
            _ = pthread_cond_init(&self.cv_work, null);
            _ = pthread_cond_init(&self.cv_done, null);
            var spawned: usize = 0;
            for (0..bg_workers) |wi| {
                if (std.Thread.spawn(.{}, workerMain, .{ self, wi + 1 })) |th| {
                    th.detach();
                    spawned += 1;
                } else |_| break;
            }
            if (spawned == 0) {
                self.state.store(3, .release);
                return false;
            }
            self.spawned_bg = spawned;
            self.state.store(2, .release);
            return true;
        }
        while (self.state.load(.acquire) == 1) std.atomic.spinLoopHint();
        return self.state.load(.acquire) == 2;
    }

    fn runSlice(tbl: *const SplitPleTable, ids: []const usize, dst_all: []u16) void {
        const w = tbl.width;
        const elem_b: usize = if (tbl.is_fp8) 1 else 2;
        const row_b = w * elem_b;
        const pf_dist: usize = 8;
        for (ids, 0..) |id, idx| {
            if (idx + pf_dist < ids.len) {
                if (tbl.shardAndOff(ids[idx + pf_dist])) |pf| {
                    @prefetch(pf.sh.bytes.ptr + pf.off, .{ .rw = .read, .locality = 0, .cache = .data });
                } else |_| {}
            }
            const loc = tbl.shardAndOff(id) catch unreachable;
            const dst = dst_all[idx * w ..][0..w];
            if (tbl.is_fp8) {
                const src = loc.sh.bytes[loc.off .. loc.off + w];
                for (dst, src) |*d, code| d.* = tbl.lut[code];
            } else {
                const src = loc.sh.bytes[loc.off .. loc.off + row_b];
                for (dst, 0..) |*d, j| d.* = std.mem.readInt(u16, src[2 * j ..][0..2], .little);
            }
        }
    }

    fn workerMain(self: *PlePool, tid: usize) void {
        var my_gen: u64 = 0;
        while (true) {
            _ = pthread_mutex_lock(&self.mu);
            while (self.gen == my_gen) {
                _ = pthread_cond_wait(&self.cv_work, &self.mu);
            }
            my_gen = self.gen;
            const tbl = self.tbl;
            const ids = self.ids;
            const out = self.out;
            const n_threads = self.total_threads;
            _ = pthread_mutex_unlock(&self.mu);

            if (tid < n_threads) {
                if (tbl) |t| {
                    const n_lookups = ids.len;
                    const per = (n_lookups + n_threads - 1) / n_threads;
                    const s0 = tid * per;
                    if (s0 < n_lookups) {
                        const s1 = @min(n_lookups, s0 + per);
                        runSlice(t, ids[s0..s1], out[s0 * t.width .. s1 * t.width]);
                    }
                }
                _ = pthread_mutex_lock(&self.mu);
                self.done += 1;
                if (self.done >= self.active_bg) {
                    _ = pthread_cond_signal(&self.cv_done);
                }
                _ = pthread_mutex_unlock(&self.mu);
            }
        }
    }

    fn dispatch(self: *PlePool, tbl: *const SplitPleTable, all_ids: []const usize, out_all: []u16, n_threads: usize) void {
        _ = pthread_mutex_lock(&self.call_mu);
        defer _ = pthread_mutex_unlock(&self.call_mu);

        const active = @min(n_threads, self.spawned_bg + 1);
        _ = pthread_mutex_lock(&self.mu);
        self.tbl = tbl;
        self.ids = all_ids;
        self.out = out_all;
        self.total_threads = active;
        self.active_bg = active - 1;
        self.done = 0;
        self.gen += 1;
        _ = pthread_cond_broadcast(&self.cv_work);
        _ = pthread_mutex_unlock(&self.mu);

        // Slice 0 executes on the calling thread directly.
        const n_lookups = all_ids.len;
        const per = (n_lookups + active - 1) / active;
        const s1 = @min(n_lookups, per);
        runSlice(tbl, all_ids[0..s1], out_all[0 .. s1 * tbl.width]);

        if (active > 1) {
            _ = pthread_mutex_lock(&self.mu);
            while (self.done < self.active_bg) {
                _ = pthread_cond_wait(&self.cv_done, &self.mu);
            }
            _ = pthread_mutex_unlock(&self.mu);
        }
    }
};

var g_ple_pool: PlePool = .{};

fn readMemAvailableBytes() u64 {
    if (comptime builtin.os.tag == .macos) {
        var memsize: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (sysctlbyname("hw.memsize", &memsize, &len, null, 0) != 0) return 0;
        if (std.c.getenv("TF_AFD_METAL_LIMIT_GIB")) |raw| {
            if (std.fmt.parseFloat(f64, std.mem.span(raw))) |gib| {
                if (std.math.isFinite(gib) and gib > 0) {
                    const cap_bytes: u64 = @intFromFloat(gib * 1073741824.0);
                    if (cap_bytes < memsize) memsize = cap_bytes;
                }
            } else |_| {}
        }
        return memsize;
    }
    const fp = std.c.fopen("/proc/meminfo", "rb") orelse return 0;
    defer _ = std.c.fclose(fp);
    var buf: [4096]u8 = undefined;
    const n = std.c.fread(&buf, 1, buf.len, fp);
    if (n == 0) return 0;
    const text = buf[0..n];
    const needle = "MemAvailable:";
    const pos = std.mem.indexOf(u8, text, needle) orelse return 0;
    var i = pos + needle.len;
    while (i < text.len and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
    const start = i;
    while (i < text.len and text[i] >= '0' and text[i] <= '9') : (i += 1) {}
    const kb = std.fmt.parseInt(u64, text[start..i], 10) catch return 0;
    return kb * 1024;
}

pub fn resolveMode(ple_bytes: u64) !Mode {
    if (std.c.getenv("AFD_PLE_OFFLOAD")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) {
            if (std.mem.eql(u8, s, "nvme")) return .nvme;
            if (std.mem.eql(u8, s, "rtx_ram") or std.mem.eql(u8, s, "ram") or std.mem.eql(u8, s, "host_ram")) return .rtx_ram;
            if (!std.mem.eql(u8, s, "auto")) return error.InvalidPleOffloadMode;
        }
    }
    const avail = readMemAvailableBytes();
    if (comptime builtin.os.tag == .macos) {
        // Unified-memory defense-in-depth: weights (~2x ple_bytes) + PLE + 12 GiB OS/KV margin.
        // 64 GB FP8 (50G cap / 64G raw) -> nvme, 96 GB FP8 (78G cap / 96G raw) -> ram,
        // 128 GB BF16 (104G cap / 128G raw) -> nvme, 256 GB+ BF16 -> ram.
        const active_weights = ple_bytes * 2;
        const margin: u64 = @as(u64, 12) << 30;
        const needed = active_weights + ple_bytes + margin;
        if (avail >= @max(@as(u64, 72) << 30, needed)) return .rtx_ram;
        return .nvme;
    }
    const floor: u64 = @max(@as(u64, 64) << 30, ple_bytes + (ple_bytes >> 1));
    if (avail >= floor) return .rtx_ram;
    return .nvme;
}

pub const Shard = struct {
    bytes: []const u8,
    rows: usize,
    fd: c_int = -1,
    file_off: i64 = 0,
};

pub const SplitPleTable = struct {
    pub const AsyncPool = struct {
        const NumWorkers = 4;
        const WorkerArg = struct { pool: *AsyncPool, wi: usize };
        a: std.mem.Allocator,
        mutex: std.c.pthread_mutex_t = undefined,
        cv_work: std.c.pthread_cond_t = undefined,
        cv_done: std.c.pthread_cond_t = undefined,
        threads: [NumWorkers]?std.Thread = @splat(null),
        n_threads: usize = 0,
        stop: bool = false,
        gen: u64 = 0,
        pending: usize = 0,
        sp: ?*const SplitPleTable = null,
        ids: []const usize = &.{},
        out: []u16 = &.{},
        failed: std.atomic.Value(bool) = .init(false),
        active: bool = false,
        worker_args: [NumWorkers]WorkerArg = undefined,

        fn workerMain(arg: *WorkerArg) void {
            pinMacInteractiveQos();
            const p = arg.pool;
            const wi = arg.wi;
            var seen_gen: u64 = 0;
            while (true) {
                _ = pthread_mutex_lock(&p.mutex);
                while (!p.stop and p.gen == seen_gen) {
                    _ = pthread_cond_wait(&p.cv_work, &p.mutex);
                }
                if (p.stop) {
                    _ = pthread_mutex_unlock(&p.mutex);
                    return;
                }
                seen_gen = p.gen;
                const sp = p.sp.?;
                const ids = p.ids;
                const out = p.out;
                const nw = p.n_threads;
                _ = pthread_mutex_unlock(&p.mutex);

                const chunk = (ids.len + nw - 1) / nw;
                const idx0 = wi * chunk;
                const idx1 = @min(idx0 + chunk, ids.len);
                var idx = idx0;
                while (idx < idx1) : (idx += 1) {
                    sp.lookup(ids[idx], out[idx * sp.width ..][0..sp.width]) catch {
                        p.failed.store(true, .release);
                        break;
                    };
                }

                _ = pthread_mutex_lock(&p.mutex);
                p.pending -= 1;
                if (p.pending == 0) _ = pthread_cond_signal(&p.cv_done);
                _ = pthread_mutex_unlock(&p.mutex);
            }
        }

        pub fn init(a: std.mem.Allocator) !*AsyncPool {
            const p = try a.create(AsyncPool);
            p.* = .{ .a = a };
            if (pthread_mutex_init(&p.mutex, null) != 0) {
                a.destroy(p);
                return error.SystemResources;
            }
            if (pthread_cond_init(&p.cv_work, null) != 0) {
                _ = pthread_mutex_destroy(&p.mutex);
                a.destroy(p);
                return error.SystemResources;
            }
            if (pthread_cond_init(&p.cv_done, null) != 0) {
                _ = pthread_cond_destroy(&p.cv_work);
                _ = pthread_mutex_destroy(&p.mutex);
                a.destroy(p);
                return error.SystemResources;
            }
            var spawned: usize = 0;
            for (0..NumWorkers) |wi| {
                p.worker_args[wi] = .{ .pool = p, .wi = wi };
                if (std.Thread.spawn(.{}, workerMain, .{&p.worker_args[wi]})) |t| {
                    p.threads[spawned] = t;
                    spawned += 1;
                } else |_| break;
            }
            p.n_threads = spawned;
            return p;
        }

        pub fn deinit(p: *AsyncPool) void {
            p.wait() catch {};
            _ = pthread_mutex_lock(&p.mutex);
            p.stop = true;
            _ = pthread_cond_broadcast(&p.cv_work);
            _ = pthread_mutex_unlock(&p.mutex);
            for (0..p.n_threads) |wi| {
                if (p.threads[wi]) |t| t.join();
            }
            _ = pthread_cond_destroy(&p.cv_done);
            _ = pthread_cond_destroy(&p.cv_work);
            _ = pthread_mutex_destroy(&p.mutex);
            const a = p.a;
            a.destroy(p);
        }

        pub fn start(p: *AsyncPool, sp: *const SplitPleTable, ids: []const usize, out: []u16) void {
            if (p.n_threads == 0 or ids.len < 4) {
                p.failed.store(false, .release);
                for (ids, 0..) |id, idx| {
                    sp.lookup(id, out[idx * sp.width ..][0..sp.width]) catch {
                        p.failed.store(true, .release);
                        break;
                    };
                }
                p.active = false;
                return;
            }
            _ = pthread_mutex_lock(&p.mutex);
            p.sp = sp;
            p.ids = ids;
            p.out = out;
            p.failed.store(false, .release);
            p.pending = p.n_threads;
            p.gen += 1;
            p.active = true;
            _ = pthread_cond_broadcast(&p.cv_work);
            _ = pthread_mutex_unlock(&p.mutex);
        }

        pub fn wait(p: *AsyncPool) !void {
            if (p.active) {
                _ = pthread_mutex_lock(&p.mutex);
                while (p.pending > 0) {
                    _ = pthread_cond_wait(&p.cv_done, &p.mutex);
                }
                p.active = false;
                _ = pthread_mutex_unlock(&p.mutex);
            }
            if (p.failed.load(.acquire)) return error.Qwen4PlePreadFailed;
        }
    };

    a: std.mem.Allocator,
    shards: []Shard,
    starts: []usize,
    width: usize,
    is_fp8: bool,
    lut: [256]u16 = @splat(0),
    mode: Mode,
    total_bytes: u64,
    pool: ?*AsyncPool = null,

    pub fn open(a: std.mem.Allocator, reader: *Reader, stem: []const u8, parts: usize, width: usize) !SplitPleTable {
        const shards = try a.alloc(Shard, parts);
        errdefer a.free(shards);
        const starts = try a.alloc(usize, parts + 1);
        errdefer a.free(starts);

        var total_rows: usize = 0;
        var total_bytes: u64 = 0;
        var is_fp8: bool = false;
        var key_buf: [320]u8 = undefined;

        for (0..parts) |i| {
            const k = try std.fmt.bufPrint(&key_buf, "{s}.shard_{d}.weight", .{ stem, i });
            const t = try reader.get(k);
            if (t.rank != 2 or t.shape[1] != width) return error.Qwen4PleShardShape;
            if (i == 0) {
                is_fp8 = (t.dtype == .f8_e4m3);
                if (!is_fp8 and t.dtype != .bf16) return error.Qwen4PleShardDtype;
            } else {
                const expected_dtype: @TypeOf(t.dtype) = if (is_fp8) .f8_e4m3 else .bf16;
                if (t.dtype != expected_dtype) return error.Qwen4PleShardDtype;
            }
            const elem_b: usize = if (is_fp8) 1 else 2;
            const exp_bytes = try std.math.mul(usize, try std.math.mul(usize, t.shape[0], width), elem_b);
            if (t.bytes.len != exp_bytes) return error.Qwen4PleShardShape;
            starts[i] = total_rows;
            total_rows += t.shape[0];
            total_bytes += t.bytes.len;
            shards[i] = .{ .bytes = t.bytes, .rows = t.shape[0] };
        }
        starts[parts] = total_rows;

        var lut: [256]u16 = @splat(0);
        if (is_fp8) {
            const sk = try std.fmt.bufPrint(&key_buf, "{s}.weight_scale", .{stem});
            const st_t = try reader.get(sk);
            const scale: f32 = switch (st_t.dtype) {
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, st_t.bytes[0..2], .little)) << 16),
                .f16 => @as(f16, @bitCast(std.mem.readInt(u16, st_t.bytes[0..2], .little))),
                .f32 => @bitCast(std.mem.readInt(u32, st_t.bytes[0..4], .little)),
                else => return error.Qwen4PleScaleDtype,
            };
            for (&lut, 0..) |*dst, code| {
                const v: f32 = @floatCast(quant.fp8.e4m3(@intCast(code)));
                dst.* = quant.convert.bf16(v * scale);
            }
        }

        const mode = try resolveMode(total_bytes);
        for (0..parts) |i| {
            const k = try std.fmt.bufPrint(&key_buf, "{s}.shard_{d}.weight", .{ stem, i });
            for (reader.checkpoint.files.items) |*file| {
                if (file.names.get(k)) |ent| {
                    if (mode == .nvme) {
                        shards[i].fd = file.file.handle;
                        shards[i].file_off = @intCast(file.data + ent.begin);
                        if (comptime builtin.os.tag == .linux) {
                            if (file.map.section != null) {
                                const page = std.heap.pageSize();
                                const lo = std.mem.alignForward(usize, @intFromPtr(shards[i].bytes.ptr), page);
                                const hi = std.mem.alignBackward(usize, @intFromPtr(shards[i].bytes.ptr) + shards[i].bytes.len, page);
                                if (hi > lo) {
                                    _ = std.os.linux.madvise(@ptrFromInt(lo), hi - lo, std.os.linux.MADV.DONTNEED);
                                }
                            }
                        }
                    } else {
                        file.adviseRandom(shards[i].bytes);
                        if (comptime builtin.os.tag == .linux) {
                            if (file.map.section != null) {
                                const page = std.heap.pageSize();
                                const lo = std.mem.alignBackward(usize, @intFromPtr(shards[i].bytes.ptr), page);
                                const hi = std.mem.alignForward(usize, @intFromPtr(shards[i].bytes.ptr) + shards[i].bytes.len, page);
                                if (hi > lo) {
                                    _ = std.os.linux.madvise(@ptrFromInt(lo), hi - lo, std.os.linux.MADV.WILLNEED);
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }

        // WILLNEED can overlap file readahead with uploads. Install the CPU
        // mappings only after the transient checkpoint mappings have retired.
        afd.global_stats.ple_mode.store(@backingInt(mode), .release);
        afd.global_stats.ple_bytes.store(total_bytes, .release);
        std.log.info("qwen4_ple: split-shard PLE ready ({d} shards, {d} rows x {d}, {s}, {d:.2} GiB, mode={s})", .{
            parts,
            total_rows,
            width,
            if (is_fp8) "fp8" else "bf16",
            @as(f64, @floatFromInt(total_bytes)) / @as(f64, 1 << 30),
            if (mode == .nvme) "nvme" else "rtx_ram",
        });

        return .{
            .a = a,
            .shards = shards,
            .starts = starts,
            .width = width,
            .is_fp8 = is_fp8,
            .lut = lut,
            .mode = mode,
            .total_bytes = total_bytes,
            .pool = if (comptime builtin.os.tag == .macos) AsyncPool.init(a) catch null else null,
        };
    }

    /// CPU lookup tables stay live after load_cache.release. Faulting them
    /// during open overlaps the entire table with the expert upload and lets
    /// memory pressure evict those same pages before the first request.
    pub fn prepareLookups(self: *const SplitPleTable) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.mode != .rtx_ram or self.shards.len == 0) return;
        prefaultShards(self.shards);
        std.log.info("qwen4_ple: touched {d} bytes after checkpoint release", .{self.total_bytes});
    }

    fn prefaultShards(shards: []const Shard) void {
        const Worker = struct {
            fn run(sl: []const Shard) void {
                const page = std.heap.pageSize();
                var sink: u8 = 0;
                for (sl) |sh| {
                    var off: usize = 0;
                    while (off < sh.bytes.len) : (off += page) {
                        sink ^= @as(*const volatile u8, @ptrCast(&sh.bytes[off])).*;
                    }
                    // A tensor can start midway through a file page.
                    if (sh.bytes.len != 0) sink ^= @as(*const volatile u8, @ptrCast(&sh.bytes[sh.bytes.len - 1])).*;
                }
                std.mem.doNotOptimizeAway(sink);
            }
        };
        const n_threads: usize = @min(@as(usize, 16), shards.len);
        if (n_threads <= 1) {
            Worker.run(shards);
            return;
        }
        var threads: [16]?std.Thread = @splat(null);
        const per = (shards.len + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const s0 = t * per;
            if (s0 >= shards.len) break;
            const s1 = @min(shards.len, s0 + per);
            threads[t] = std.Thread.spawn(.{}, Worker.run, .{shards[s0..s1]}) catch null;
            if (threads[t] == null) Worker.run(shards[s0..s1]);
        }
        for (threads) |mt| if (mt) |th| th.join();
    }

    pub fn deinit(self: *SplitPleTable) void {
        if (self.pool) |p| p.deinit();
        self.a.free(self.shards);
        self.a.free(self.starts);
        self.* = undefined;
    }

    inline fn shardAndOff(self: *const SplitPleTable, row_id: usize) !struct { sh: Shard, off: usize } {
        const total = self.starts[self.shards.len];
        if (row_id >= total) return error.TokenOutOfRange;
        var lo: usize = 0;
        const shard0_rows = if (self.shards.len > 0) self.shards[0].rows else 0;
        const guess = if (shard0_rows > 0) row_id / shard0_rows else 0;
        if (guess < self.shards.len and self.starts[guess] <= row_id and row_id < self.starts[guess + 1]) {
            lo = guess;
        } else {
            var hi: usize = self.shards.len;
            while (lo + 1 < hi) {
                const mid = (lo + hi) / 2;
                if (self.starts[mid] <= row_id) lo = mid else hi = mid;
            }
        }
        const sh = self.shards[lo];
        const local = row_id - self.starts[lo];
        const elem_bytes: usize = if (self.is_fp8) 1 else 2;
        return .{ .sh = sh, .off = local * self.width * elem_bytes };
    }

    /// Parallel batch lookup for large prefill chunks in `rtx_ram` mode with software prefetching.
    pub fn lookupBatch(self: *const SplitPleTable, all_ids: []const usize, out_all: []u16) !void {
        const n_lookups = all_ids.len;
        if (n_lookups == 0) return;
        if (out_all.len != n_lookups * self.width) return error.Qwen4LookupShape;
        if (self.mode != .rtx_ram or n_lookups < 512) {
            for (all_ids, 0..) |id, idx| {
                try self.lookup(id, out_all[idx * self.width ..][0..self.width]);
            }
            return;
        }
        // Validate all row_ids upfront so worker threads cannot fail.
        const total = self.starts[self.shards.len];
        for (all_ids) |id| if (id >= total) return error.TokenOutOfRange;

        const n_threads: usize = @min(@as(usize, 16), (n_lookups + 255) / 256);
        if (n_threads > 1 and g_ple_pool.ensure()) {
            g_ple_pool.dispatch(self, all_ids, out_all, n_threads);
            return;
        }
        PlePool.runSlice(self, all_ids, out_all);
    }

    pub fn lookup(self: *const SplitPleTable, row_id: usize, out: []u16) !void {
        if (out.len != self.width) return error.Qwen4LookupShape;
        const total = self.starts[self.shards.len];
        if (row_id >= total) return error.TokenOutOfRange;
        var lo: usize = 0;
        const shard0_rows = if (self.shards.len > 0) self.shards[0].rows else 0;
        const guess = if (shard0_rows > 0) row_id / shard0_rows else 0;
        if (guess < self.shards.len and self.starts[guess] <= row_id and row_id < self.starts[guess + 1]) {
            lo = guess;
        } else {
            var hi: usize = self.shards.len;
            while (lo + 1 < hi) {
                const mid = (lo + hi) / 2;
                if (self.starts[mid] <= row_id) lo = mid else hi = mid;
            }
        }
        const sh = self.shards[lo];
        const local = row_id - self.starts[lo];
        const elem_bytes: usize = if (self.is_fp8) 1 else 2;
        const row_bytes = self.width * elem_bytes;
        const off = local * row_bytes;

        if (self.mode == .nvme and sh.fd >= 0) {
            var tmp: [512]u8 = undefined;
            if (row_bytes > tmp.len) return error.Qwen4LookupShape;
            var got: usize = 0;
            const base_off = sh.file_off + @as(i64, @intCast(off));
            while (got < row_bytes) {
                const n = pread(sh.fd, tmp[got..].ptr, row_bytes - got, base_off + @as(i64, @intCast(got)));
                if (n < 0) {
                    if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
                    return error.Qwen4PlePreadFailed;
                }
                if (n == 0) return error.Qwen4PlePreadFailed;
                got += @intCast(n);
            }
            if (self.is_fp8) {
                for (out, 0..) |*dst, j| dst.* = self.lut[tmp[j]];
            } else {
                for (out, 0..) |*dst, j| dst.* = std.mem.readInt(u16, tmp[2 * j ..][0..2], .little);
            }
            return;
        }

        if (self.is_fp8) {
            const src = sh.bytes[off .. off + self.width];
            for (out, src) |*dst, code| dst.* = self.lut[code];
        } else {
            const src = sh.bytes[off .. off + row_bytes];
            if (comptime @import("builtin").cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(out), src);
            } else {
                for (out, 0..) |*dst, j| dst.* = std.mem.readInt(u16, src[2 * j ..][0..2], .little);
            }
        }
    }
};
