// SPDX-License-Identifier: Apache-2.0
//! Opt-in non-invasive CUDA event-pair profiler for Qwen4 decode & prefill (`AFD_PROFILE_CUDA=1`).
//!
//! Zero overhead when disabled (env var unset). When enabled, records lightweight GPU stream
//! events around each phase (no mid-layer stream synchronizations, preserving remote shared-expert
//! overlap) and aggregates GPU + host microseconds by row bucket (`1`, `2..4`, `5..16`, `17+`)
//! after `submit()` drains.
const std = @import("std");

pub const Phase = enum(usize) {
    embed_ple = 0,
    hc = 1,
    attn_pack = 2,
    gdn_core = 3,
    qsa_core = 4,
    moe_local = 5,
    moe_remote_d2h = 6,
    moe_remote_net_sh = 7,
    moe_remote_h2d = 8,
    head = 9,
    mtp = 10,
    moe_shared = 11,
    count = 12,
};

pub const NUM_PHASES: usize = 12;

pub const PHASE_NAMES = [NUM_PHASES][]const u8{
    "embed_ple",
    "hc",
    "attn_pack",
    "gdn_core",
    "qsa_core",
    "moe_local",
    "moe_rem_d2h",
    "moe_rem_net",
    "moe_rem_h2d",
    "head",
    "mtp",
    "moe_shared",
};

pub const BUCKET_NAMES = [4][]const u8{ "B=1", "B=2..4", "B=5..16", "B>=17" };

pub fn rowBucket(rows: usize) usize {
    if (rows <= 1) return 0;
    if (rows <= 4) return 1;
    if (rows <= 16) return 2;
    return 3;
}

pub fn enabled() bool {
    const v = std.c.getenv("AFD_PROFILE_CUDA") orelse return false;
    const s = std.mem.span(v);
    return s.len > 0 and s[0] != '0';
}

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn Profiler(comptime C: type) type {
    const MAX_SLOTS: usize = 4096;
    const Event = C.abi.Event;
    const Slot = struct {
        phase: Phase,
        start: Event,
        end: Event,
    };
    const BucketAgg = struct {
        steps: u64 = 0,
        wall_us: u64 = 0,
        gpu_us: [NUM_PHASES]f64 = @splat(0.0),
        host_us: [NUM_PHASES]u64 = @splat(0),
        calls: [NUM_PHASES]u64 = @splat(0),
    };
    return struct {
        const Self = @This();
        active: bool = false,
        driver: *const C.Driver = undefined,
        stream: C.Stream = undefined,
        ev_start: [MAX_SLOTS]Event = undefined,
        ev_end: [MAX_SLOTS]Event = undefined,
        ev_created: usize = 0,
        used: usize = 0,
        step_dropped: usize = 0,
        overflow_warned: bool = false,
        slots: [MAX_SLOTS]Slot = undefined,
        step_t0_ns: u64 = 0,
        step_rows: usize = 0,
        step_prefill: bool = false,
        last_bucket: usize = 0,
        step_host_us: [NUM_PHASES]u64 = @splat(0),
        step_calls: [NUM_PHASES]u64 = @splat(0),
        buckets: [4]BucketAgg = @splat(.{}),

        pub fn init(driver: *const C.Driver, stream: C.Stream) Self {
            var self: Self = .{ .active = enabled(), .driver = driver, .stream = stream };
            if (!self.active) return self;
            var i: usize = 0;
            while (i < MAX_SLOTS) : (i += 1) {
                if (driver.api.cuEventCreate(&self.ev_start[i], 0) != 0) break;
                if (driver.api.cuEventCreate(&self.ev_end[i], 0) != 0) {
                    _ = driver.api.cuEventDestroy_v2(self.ev_start[i]);
                    break;
                }
                self.ev_created = i + 1;
            }
            std.log.info("qwen4_prof: enabled (created {d} CUDA event pairs)", .{self.ev_created});
            return self;
        }

        pub fn deinit(self: *Self) void {
            if (!self.active) return;
            for (0..self.ev_created) |i| {
                _ = self.driver.api.cuEventDestroy_v2(self.ev_start[i]);
                _ = self.driver.api.cuEventDestroy_v2(self.ev_end[i]);
            }
            self.ev_created = 0;
            self.active = false;
        }

        pub fn beginStep(self: *Self, rows: usize, prefill: bool) void {
            if (!self.active) return;
            self.used = 0;
            self.step_dropped = 0;
            self.step_rows = rows;
            self.step_prefill = prefill;
            self.step_host_us = @splat(0);
            self.step_calls = @splat(0);
            self.step_t0_ns = nowNs();
        }

        pub const Token = struct {
            idx: ?usize,
            phase: Phase,
            t0_ns: u64,
        };

        pub inline fn begin(self: *Self, phase: Phase) Token {
            if (!self.active) return .{ .idx = null, .phase = phase, .t0_ns = 0 };
            const t0 = nowNs();
            var idx: ?usize = null;
            if (self.used < self.ev_created) {
                const i = self.used;
                self.used += 1;
                self.slots[i] = .{ .phase = phase, .start = self.ev_start[i], .end = self.ev_end[i] };
                _ = self.driver.api.cuEventRecord(self.ev_start[i], self.stream.handle);
                idx = i;
            } else {
                self.step_dropped += 1;
            }
            return .{ .idx = idx, .phase = phase, .t0_ns = t0 };
        }

        pub inline fn end(self: *Self, tok: Token) void {
            if (!self.active) return;
            if (tok.idx) |i| {
                _ = self.driver.api.cuEventRecord(self.slots[i].end, self.stream.handle);
            }
            const dt_us = (nowNs() -| tok.t0_ns) / 1000;
            const pi = @backingInt(tok.phase);
            self.step_host_us[pi] += dt_us;
            self.step_calls[pi] += 1;
        }

        pub fn addHostOnly(self: *Self, phase: Phase, dt_us: u64) void {
            if (!self.active) return;
            const pi = @backingInt(phase);
            if (phase == .mtp) {
                self.buckets[self.last_bucket].host_us[pi] += dt_us;
                self.buckets[self.last_bucket].calls[pi] += 1;
            } else {
                self.step_host_us[pi] += dt_us;
                self.step_calls[pi] += 1;
            }
        }

        /// Call right after `submit()` so all recorded events are complete (synchronizes stream ONLY when profiling).
        pub fn endStep(self: *Self) void {
            if (!self.active) return;
            self.stream.synchronize() catch {};
            const wall_us = (nowNs() -| self.step_t0_ns) / 1000;
            const bi = rowBucket(self.step_rows);
            self.last_bucket = bi;
            var b = &self.buckets[bi];
            b.steps += 1;
            b.wall_us += wall_us;
            var step_gpu_us: [NUM_PHASES]f64 = @splat(0.0);
            for (0..self.used) |i| {
                var ms: f32 = 0.0;
                if (self.driver.api.cuEventElapsedTime(&ms, self.slots[i].start, self.slots[i].end) == 0) {
                    const us = @as(f64, ms) * 1000.0;
                    const pi = @backingInt(self.slots[i].phase);
                    b.gpu_us[pi] += us;
                    step_gpu_us[pi] += us;
                }
            }
            for (0..NUM_PHASES) |pi| {
                b.host_us[pi] += self.step_host_us[pi];
                b.calls[pi] += self.step_calls[pi];
            }
            if (self.step_dropped > 0 and !self.overflow_warned) {
                self.overflow_warned = true;
                std.log.warn("qwen4_prof: CUDA event slot cap reached ({d} slots; dropped {d} events in step rows={d})", .{ self.ev_created, self.step_dropped, self.step_rows });
            }
            if (self.step_rows >= 256) {
                var s_gpu: f64 = 0.0;
                for (step_gpu_us) |g| s_gpu += g;
                std.log.info(
                    "qwen4_prof_step[rows={d}]: wall={d:.2}ms gpu_sum={d:.2}ms ({d:.1}us/tok) | hc={d:.2} pack={d:.2} gdn={d:.2} qsa={d:.2} moe_loc={d:.2} head={d:.2} ple={d:.2}/{d:.2} (gpu/host ms)",
                    .{
                        self.step_rows,
                        @as(f64, @floatFromInt(wall_us)) / 1000.0,
                        s_gpu / 1000.0,
                        @as(f64, @floatFromInt(wall_us)) / @as(f64, @floatFromInt(self.step_rows)),
                        step_gpu_us[@backingInt(Phase.hc)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.attn_pack)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.gdn_core)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.qsa_core)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.moe_local)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.head)] / 1000.0,
                        step_gpu_us[@backingInt(Phase.embed_ple)] / 1000.0,
                        @as(f64, @floatFromInt(self.step_host_us[@backingInt(Phase.embed_ple)])) / 1000.0,
                    },
                );
            }
            if (b.steps == 1 or b.steps == 4 or b.steps == 8 or b.steps == 16 or (b.steps > 16 and (b.steps % 64) == 0)) {
                const denom: f64 = @floatFromInt(b.steps);
                var sum_gpu: f64 = 0.0;
                for (b.gpu_us) |g| sum_gpu += g;
                std.log.info(
                    "qwen4_prof[{s} rows={d} n={d}]: wall={d:.2}ms gpu_sum={d:.2}ms | hc={d:.2}/{d:.2} pack={d:.2}/{d:.2} gdn={d:.2}/{d:.2} qsa={d:.2}/{d:.2} moe_loc={d:.2}/{d:.2} rem(d2h={d:.2} net={d:.2} h2d={d:.2}) head={d:.2} ple={d:.2}/{d:.2} mtp={d:.2} (gpu/host ms)",
                    .{
                        BUCKET_NAMES[bi],
                        self.step_rows,
                        b.steps,
                        @as(f64, @floatFromInt(b.wall_us)) / denom / 1000.0,
                        sum_gpu / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.hc)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.hc)])) / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.attn_pack)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.attn_pack)])) / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.gdn_core)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.gdn_core)])) / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.qsa_core)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.qsa_core)])) / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.moe_local)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_local)])) / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_remote_d2h)])) / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_remote_net_sh)])) / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_remote_h2d)])) / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.head)] / denom / 1000.0,
                        b.gpu_us[@backingInt(Phase.embed_ple)] / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.embed_ple)])) / denom / 1000.0,
                        @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.mtp)])) / denom / 1000.0,
                    },
                );
            }
        }
    };
}

pub fn metalEnabled() bool {
    const v = std.c.getenv("AFD_PROFILE_METAL") orelse return false;
    const s = std.mem.span(v);
    return s.len > 0 and s[0] != '0';
}

/// Opt-in non-invasive Metal stage-boundary GPU timestamp & launch-count profiler (`AFD_PROFILE_METAL=1`).
/// Zero overhead when disabled (env var unset). Uses MTLCounterSampleBuffer + MTLComputePassDescriptor
/// on the single step command buffer (no CB splits) with two-point hardware clock calibration.
pub fn MetalProfiler(comptime M: type) type {
    const MAX_SLOTS: usize = 2048;
    const BucketAgg = struct {
        steps: u64 = 0,
        wall_us: u64 = 0,
        encode_us: u64 = 0,
        cb_gpu_us: f64 = 0.0,
        gpu_us: [NUM_PHASES]f64 = @splat(0.0),
        host_us: [NUM_PHASES]u64 = @splat(0),
        calls: [NUM_PHASES]u64 = @splat(0),
        launches: [NUM_PHASES]u64 = @splat(0),
        blits: u64 = 0,
    };
    return struct {
        const Self = @This();
        active: bool = false,
        device: M.Device = undefined,
        commands: ?*M.CommandSession = null,
        samples: ?M.counters.SampleBuffer = null,
        pass: ?M.counters.ComputePass = null,
        clk0: M.counters.ClockSample = .{},
        step_cb: ?M.CommandBuffer = null,
        used: usize = 0,
        slot_phase: [MAX_SLOTS]Phase = undefined,
        depth: usize = 0,
        cur_phase: Phase = .hc,
        step_t0_ns: u64 = 0,
        step_rows: usize = 0,
        step_prefill: bool = false,
        last_bucket: usize = 0,
        step_host_us: [NUM_PHASES]u64 = @splat(0),
        step_calls: [NUM_PHASES]u64 = @splat(0),
        step_launches: [NUM_PHASES]u64 = @splat(0),
        step_blits: u64 = 0,
        buckets: [4]BucketAgg = @splat(.{}),

        pub fn init(device: M.Device, commands: ?*M.CommandSession) Self {
            var self: Self = .{ .active = metalEnabled(), .device = device, .commands = commands };
            if (!self.active) return self;
            self.samples = M.counters.SampleBuffer.init(device, MAX_SLOTS * 2) catch |err| {
                std.log.warn("qwen4_metal_prof: counter sample buffer init failed ({s}); disabling", .{@errorName(err)});
                self.active = false;
                return self;
            };
            self.pass = M.counters.ComputePass.init() catch |err| {
                std.log.warn("qwen4_metal_prof: compute pass descriptor init failed ({s}); disabling", .{@errorName(err)});
                if (self.samples) |sb| sb.deinit();
                self.samples = null;
                self.active = false;
                return self;
            };
            self.clk0 = M.counters.sampleClocks(device);
            std.log.info("qwen4_metal_prof: enabled (MTLCounterSampleBuffer slots={d})", .{MAX_SLOTS});
            return self;
        }

        pub fn deinit(self: *Self) void {
            if (!self.active) return;
            if (self.step_cb) |cb| cb.release();
            self.step_cb = null;
            if (self.pass) |p| p.deinit();
            self.pass = null;
            if (self.samples) |sb| sb.deinit();
            self.samples = null;
            self.active = false;
        }

        pub fn beginStep(self: *Self, rows: usize, prefill: bool) void {
            if (!self.active) return;
            if (self.step_cb) |cb| cb.release();
            self.step_cb = null;
            if (self.commands) |s| {
                if (s.active) |cb| self.step_cb = cb.retain();
            }
            self.used = 0;
            self.depth = 0;
            self.step_rows = rows;
            self.step_prefill = prefill;
            self.step_host_us = @splat(0);
            self.step_calls = @splat(0);
            self.step_launches = @splat(0);
            self.step_blits = 0;
            self.step_t0_ns = nowNs();
        }

        pub inline fn addLaunch(self: *Self, count: u64) void {
            if (!self.active) return;
            if (self.depth > 0) {
                self.step_launches[@backingInt(self.cur_phase)] += count;
            }
        }

        pub inline fn addBlit(self: *Self, count: u64) void {
            if (!self.active) return;
            self.step_blits += count;
        }

        fn closeEncoding(s: *M.CommandSession) void {
            if (s.encoding) |enc| {
                enc.end();
                s.encoding = null;
            }
        }

        pub fn ensureTimedEncoder(self: *Self) !M.ComputeEncoder {
            const s = self.commands orelse return error.Qwen4CommandSessionMissing;
            if (!self.active) return s.encoder();
            if (s.encoding) |enc| return enc;
            const cb = s.active orelse return error.MetalCommandMissing;
            if (self.depth > 0 and self.used < MAX_SLOTS) {
                if (self.pass) |pass| {
                    if (self.samples) |sb| {
                        const idx = self.used;
                        self.used += 1;
                        self.slot_phase[idx] = self.cur_phase;
                        const enc = try pass.compute(cb, sb, idx * 2, idx * 2 + 1);
                        s.encoding = enc;
                        return enc;
                    }
                }
            }
            return s.encoder();
        }

        pub const Token = struct {
            nested: bool,
            phase: Phase,
            t0_ns: u64,
        };

        pub inline fn begin(self: *Self, phase: Phase) Token {
            if (!self.active) return .{ .nested = false, .phase = phase, .t0_ns = 0 };
            if (self.depth > 0) {
                self.depth += 1;
                return .{ .nested = true, .phase = phase, .t0_ns = 0 };
            }
            if (self.commands) |s| closeEncoding(s);
            self.cur_phase = phase;
            self.depth = 1;
            // Open a timed compute encoder immediately only for phases whose helpers call
            // session.encoder() directly (QSA attention, GDN). Defer .embed_ple and .hc so
            // deferred HC ops (pending_hc_down/up/wb) never emit empty timestamped passes.
            if (phase != .embed_ple and phase != .hc) {
                _ = self.ensureTimedEncoder() catch {};
            }
            return .{ .nested = false, .phase = phase, .t0_ns = nowNs() };
        }

        pub inline fn end(self: *Self, tok: Token) void {
            if (!self.active) return;
            if (tok.nested) {
                if (self.depth > 0) self.depth -= 1;
                return;
            }
            if (self.commands) |s| closeEncoding(s);
            const dt_us = (nowNs() -| tok.t0_ns) / 1000;
            const pi = @backingInt(tok.phase);
            self.step_host_us[pi] += dt_us;
            self.step_calls[pi] += 1;
            self.depth = 0;
        }

        pub fn addHostOnly(self: *Self, phase: Phase, dt_us: u64) void {
            if (!self.active) return;
            const pi = @backingInt(phase);
            if (phase == .mtp) {
                self.buckets[self.last_bucket].host_us[pi] += dt_us;
                self.buckets[self.last_bucket].calls[pi] += 1;
            } else {
                self.step_host_us[pi] += dt_us;
                self.step_calls[pi] += 1;
            }
        }

        pub fn endStep(self: *Self) void {
            if (!self.active) return;
            const encode_us = (nowNs() -| self.step_t0_ns) / 1000;
            var cb_gpu_us: f64 = 0.0;
            if (self.step_cb) |cb| {
                cb.wait();
                const gs = cb.gpuSeconds();
                if (gs > 0.0) cb_gpu_us = gs * 1e6;
                cb.release();
                self.step_cb = null;
            }
            if (self.commands) |s| s.drain() catch {};
            const wall_us = (nowNs() -| self.step_t0_ns) / 1000;

            const bi = rowBucket(self.step_rows);
            self.last_bucket = bi;
            var b = &self.buckets[bi];
            b.steps += 1;
            b.wall_us += wall_us;
            b.encode_us += encode_us;
            b.cb_gpu_us += cb_gpu_us;
            b.blits += self.step_blits;

            const clk1 = M.counters.sampleClocks(self.device);
            var ns_per_tick: f64 = 1000.0 / 24.0;
            if (clk1.gpu > self.clk0.gpu and clk1.cpu > self.clk0.cpu) {
                ns_per_tick = @as(f64, @floatFromInt(clk1.cpu - self.clk0.cpu)) /
                    @as(f64, @floatFromInt(clk1.gpu - self.clk0.gpu));
            }
            if (self.used > 0) {
                if (self.samples) |sb| {
                    if (sb.resolveCompleted(self.used * 2)) |res| {
                        defer res.deinit();
                        const vals = res.values();
                        for (0..self.used) |i| {
                            const t0 = vals[i * 2].timestamp;
                            const t1 = vals[i * 2 + 1].timestamp;
                            if (t0 != M.counters.error_value and t1 != M.counters.error_value and t1 >= t0) {
                                const dt_us = (@as(f64, @floatFromInt(t1 - t0)) * ns_per_tick) / 1000.0;
                                b.gpu_us[@backingInt(self.slot_phase[i])] += dt_us;
                            }
                        }
                    } else |_| {}
                }
            }
            for (0..NUM_PHASES) |pi| {
                b.host_us[pi] += self.step_host_us[pi];
                b.calls[pi] += self.step_calls[pi];
                b.launches[pi] += self.step_launches[pi];
            }

            if (b.steps == 1 or b.steps == 4 or b.steps == 8 or b.steps == 16 or (b.steps > 16 and (b.steps % 32) == 0)) {
                const denom: f64 = @floatFromInt(b.steps);
                var sum_gpu: f64 = 0.0;
                var total_launches: u64 = 0;
                for (0..NUM_PHASES) |pi| {
                    sum_gpu += b.gpu_us[pi];
                    total_launches += b.launches[pi];
                }
                const wall_ms = @as(f64, @floatFromInt(b.wall_us)) / denom / 1000.0;
                const enc_ms = @as(f64, @floatFromInt(b.encode_us)) / denom / 1000.0;
                const cb_ms = b.cb_gpu_us / denom / 1000.0;
                const gsum_ms = sum_gpu / denom / 1000.0;
                const closure_cb_pct = if (cb_ms > 0.0) (100.0 * gsum_ms / cb_ms) else 0.0;
                const closure_wall_pct = if (wall_ms > 0.0) (100.0 * gsum_ms / wall_ms) else 0.0;
                var jbuf: [2048]u8 = undefined;
                var pos: usize = 0;
                if (std.fmt.bufPrint(jbuf[pos..], "{{\"bucket\":\"{s}\",\"rows\":{d},\"prefill\":{s},\"steps\":{d},\"wall_ms\":{d:.4},\"encode_ms\":{d:.4},\"cb_gpu_ms\":{d:.4},\"gpu_sum_ms\":{d:.4},\"closure_cb_pct\":{d:.2},\"closure_wall_pct\":{d:.2},\"launches\":{d:.1},\"blits\":{d:.1},", .{
                    BUCKET_NAMES[bi],
                    self.step_rows,
                    if (self.step_prefill) "true" else "false",
                    b.steps,
                    wall_ms,
                    enc_ms,
                    cb_ms,
                    gsum_ms,
                    closure_cb_pct,
                    closure_wall_pct,
                    @as(f64, @floatFromInt(total_launches)) / denom,
                    @as(f64, @floatFromInt(b.blits)) / denom,
                })) |s1| {
                    pos += s1.len;
                } else |_| {}
                if (std.fmt.bufPrint(jbuf[pos..], "\"gpu_ms\":{{\"embed_ple\":{d:.4},\"hc\":{d:.4},\"attn_pack\":{d:.4},\"gdn_core\":{d:.4},\"qsa_core\":{d:.4},\"moe_routed\":{d:.4},\"moe_shared\":{d:.4},\"head\":{d:.4}}},", .{
                    b.gpu_us[@backingInt(Phase.embed_ple)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.hc)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.attn_pack)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.gdn_core)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.qsa_core)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.moe_local)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.moe_shared)] / denom / 1000.0,
                    b.gpu_us[@backingInt(Phase.head)] / denom / 1000.0,
                })) |s2| {
                    pos += s2.len;
                } else |_| {}
                if (std.fmt.bufPrint(jbuf[pos..], "\"host_ms\":{{\"embed_ple\":{d:.4},\"hc\":{d:.4},\"attn_pack\":{d:.4},\"gdn_core\":{d:.4},\"qsa_core\":{d:.4},\"moe_routed\":{d:.4},\"moe_shared\":{d:.4},\"head\":{d:.4},\"mtp\":{d:.4}}},", .{
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.embed_ple)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.hc)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.attn_pack)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.gdn_core)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.qsa_core)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_local)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.moe_shared)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.head)])) / denom / 1000.0,
                    @as(f64, @floatFromInt(b.host_us[@backingInt(Phase.mtp)])) / denom / 1000.0,
                })) |s3| {
                    pos += s3.len;
                } else |_| {}
                if (std.fmt.bufPrint(jbuf[pos..], "\"phase_launches\":{{\"embed_ple\":{d:.1},\"hc\":{d:.1},\"attn_pack\":{d:.1},\"gdn_core\":{d:.1},\"qsa_core\":{d:.1},\"moe_routed\":{d:.1},\"moe_shared\":{d:.1},\"head\":{d:.1}}}}}", .{
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.embed_ple)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.hc)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.attn_pack)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.gdn_core)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.qsa_core)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.moe_local)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.moe_shared)])) / denom,
                    @as(f64, @floatFromInt(b.launches[@backingInt(Phase.head)])) / denom,
                })) |s4| {
                    pos += s4.len;
                } else |_| {}
                std.log.info("qwen4_metal_prof_json={s}", .{jbuf[0..pos]});
            }
        }
    };
}
