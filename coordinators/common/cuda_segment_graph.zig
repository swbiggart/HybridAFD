// SPDX-License-Identifier: Apache-2.0
//! Shared Inter-RPC CUDA Segment Graph Cache (`H4` / `D28`, `D26` fixed-pointer safe).
//!
//! Strictly backend-agnostic: zero `@import("cuda")`, zero `@import("metal")`,
//! zero model-family tokens, and zero hardcoded model dimensions.
//!
//! Provides:
//!   - Fixed-capacity inline cache keyed by `(layer_id, seg_kind, batch_bucket, lane_id, shape_hash)`
//!     with ZERO mid-pass heap allocations.
//!   - D26 fixed-pointer invariant verification (`PointerSignature`): any drift in KV page-pool
//!     base, page-table base, scratch base, or IO buffer pointer automatically invalidates and
//!     destroys the stale graph executable before re-capturing.
//!   - Explicit capture / hit / miss / replay / invalidation / eviction / failure counters wired
//!     directly into `stats_http.GlobalStats` (`/afd_stats`).
//!   - Runtime toggles `AFD_CUDA_SEGMENT_GRAPHS=0|1` and `AFD_CUDA_PDL=0|1`.
const std = @import("std");
const stats_http = @import("stats_http.zig");

/// CUDA 13.5 runtime version threshold (`CUDART_VERSION >= 13050`).
/// Keeps CUDA 13.3.1 compatibility while allowing gated CUDA 13.5+ paths.
pub const CUDA_135_MIN_VERSION: u32 = 13050;

pub fn supportsCuda135(cudart_version: u32) bool {
    return cudart_version >= CUDA_135_MIN_VERSION;
}

/// Read an env flag that defaults to `default_val` ("0" or "false" disables; "1" or "true" enables).
pub fn parseEnvFlag(raw: ?[]const u8, default_val: bool) bool {
    const s_raw = raw orelse return default_val;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return default_val;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) {
        return false;
    }
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on")) {
        return true;
    }
    return default_val;
}

pub fn envSegmentGraphsEnabled() bool {
    const base_graphs = if (std.c.getenv("AFD_CUDA_GRAPHS")) |p| parseEnvFlag(std.mem.span(p), true) else true;
    if (!base_graphs) return false;
    return if (std.c.getenv("AFD_CUDA_SEGMENT_GRAPHS")) |p| parseEnvFlag(std.mem.span(p), true) else true;
}

pub fn envPdlEnabled() bool {
    return if (std.c.getenv("AFD_CUDA_PDL")) |p| parseEnvFlag(std.mem.span(p), true) else true;
}

/// Canonical inter-RPC CUDA segment kinds along a HybridAFD layer boundary.
pub const SegmentKind = enum(u8) {
    /// Attention + HC/norm + router + D2H staging before Mac MoE RPC.
    attn_router = 0,
    /// GPU shared expert overlapped with in-flight Mac MoE RPC.
    shared_expert = 1,
    /// H2D routed result + weighted combine + residual post-norm after Mac MoE RPC.
    combine_post = 2,
    /// Whole local GPU layer (layers `< K`).
    local_layer = 3,
    /// Whole-model decode graph (`allMoeLocal()` fast path).
    full_decode = 4,
    /// Final norm + lm_head + drafter tap capture.
    head_tail = 5,
    /// Router-only + D2H pack micro-segment (when attention runs separately).
    router_pack = 6,
    /// Custom family-specific segment.
    custom = 7,
};

/// Map decode/verify row count to a compact canonical bucket (`1..16` exact, power-of-2 above).
pub fn batchBucket(rows: usize) u16 {
    if (rows == 0) return 0;
    if (rows <= 16) return @intCast(rows);
    if (rows <= 32) return 32;
    if (rows <= 64) return 64;
    if (rows <= 128) return 128;
    if (rows <= 256) return 256;
    if (rows <= 512) return 512;
    return @intCast(@min(rows, std.math.maxInt(u16)));
}

/// Canonical cache key `(layer_id, seg_kind, batch_bucket, lane_id, shape_hash)`.
pub const SegmentKey = struct {
    layer_id: u16 = 0,
    seg_kind: SegmentKind = .attn_router,
    batch_bucket: u16 = 1,
    lane_id: u8 = 0,
    shape_hash: u64 = 0,

    pub fn eql(a: SegmentKey, b: SegmentKey) bool {
        return a.layer_id == b.layer_id and
            a.seg_kind == b.seg_kind and
            a.batch_bucket == b.batch_bucket and
            a.lane_id == b.lane_id and
            a.shape_hash == b.shape_hash;
    }

    pub fn hash(self: SegmentKey) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const fields = [_]u64{
            @as(u64, self.layer_id),
            @as(u64, @backingInt(self.seg_kind)),
            @as(u64, self.batch_bucket),
            @as(u64, self.lane_id),
            self.shape_hash,
        };
        for (fields) |v| {
            h ^= v;
            h *%= 0x100000001b3;
        }
        return h;
    }
};

/// Fixed-pointer invariant signature (`D26` shared paged KV + fixed scratch arena compatible).
/// All pointers captured inside a CUDA segment graph MUST remain identical on replay;
/// only integer page-table entries / token positions / buffer contents change per step.
pub const PointerSignature = struct {
    pool_base: u64 = 0,
    page_table_base: u64 = 0,
    scratch_base: u64 = 0,
    io_base: u64 = 0,
    extra_base: u64 = 0,

    pub fn eql(a: PointerSignature, b: PointerSignature) bool {
        return a.pool_base == b.pool_base and
            a.page_table_base == b.page_table_base and
            a.scratch_base == b.scratch_base and
            a.io_base == b.io_base and
            a.extra_base == b.extra_base;
    }

    pub fn fingerprint(self: PointerSignature) u64 {
        var h: u64 = 0x9e3779b97f4a7c15;
        inline for (.{ self.pool_base, self.page_table_base, self.scratch_base, self.io_base, self.extra_base }) |p| {
            h ^= p +% 0x9e3779b97f4a7c15 +% (h << 6) +% (h >> 2);
        }
        return h;
    }

    pub fn fromPtrs(p0: u64, p1: u64, p2: u64, p3: u64, p4: u64) PointerSignature {
        return .{
            .pool_base = p0,
            .page_table_base = p1,
            .scratch_base = p2,
            .io_base = p3,
            .extra_base = p4,
        };
    }
};

pub const CacheCounters = struct {
    captures: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    replays: u64 = 0,
    invalidations: u64 = 0,
    evictions: u64 = 0,
    capture_failures: u64 = 0,
};

pub const RunOutcome = enum {
    replayed,
    captured,
    eager,
    fallback_eager,
};

/// Fixed-capacity inline CUDA segment graph cache parameterized on `Exec` (e.g. `cuda.graph.Exec`).
/// Guarantees ZERO mid-pass allocations after initialization.
pub fn SegmentGraphCache(comptime Exec: type, comptime capacity: usize) type {
    comptime {
        if (capacity == 0) @compileError("SegmentGraphCache capacity must be > 0");
    }
    return struct {
        const Self = @This();

        pub const Entry = struct {
            used: bool = false,
            key: SegmentKey = .{},
            ptr_sig: PointerSignature = .{},
            exec: Exec = undefined,
            meta_u64: u64 = 0,
            lru: u64 = 0,
        };

        entries: [capacity]Entry = @splat(.{}),
        lru_clock: u64 = 0,
        active_count: usize = 0,
        enabled: bool = true,
        pdl_enabled: bool = false,
        counters: CacheCounters = .{},
        stats_sink: ?*stats_http.GlobalStats = null,

        pub fn init(enabled: bool, pdl_enabled: bool, stats_sink: ?*stats_http.GlobalStats) Self {
            if (stats_sink) |s| {
                s.setSegmentGraphState(enabled, pdl_enabled);
            }
            return .{
                .enabled = enabled,
                .pdl_enabled = pdl_enabled,
                .stats_sink = stats_sink,
            };
        }

        pub fn bindStats(self: *Self, sink: ?*stats_http.GlobalStats) void {
            self.stats_sink = sink;
            if (sink) |s| {
                s.setSegmentGraphState(self.enabled, self.pdl_enabled);
            }
        }

        pub fn setEnabled(self: *Self, enabled: bool) void {
            self.enabled = enabled;
            if (self.stats_sink) |s| {
                s.setSegmentGraphState(enabled, self.pdl_enabled);
            }
        }

        pub fn setPdlEnabled(self: *Self, pdl_enabled: bool) void {
            self.pdl_enabled = pdl_enabled;
            if (self.stats_sink) |s| {
                s.setSegmentGraphState(self.enabled, pdl_enabled);
            }
        }

        /// Look up `(key, ptr_sig)`.
        /// - Key match + `ptr_sig` match: increments `hits`, updates LRU, returns entry.
        /// - Key match + `ptr_sig` mismatch: destroys stale exec, increments `invalidations` + `misses`, returns `null`.
        /// - Key miss: increments `misses`, returns `null`.
        pub fn lookup(
            self: *Self,
            key: SegmentKey,
            ptr_sig: PointerSignature,
            destroy_ctx: anytype,
            comptime destroy_fn: fn (@TypeOf(destroy_ctx), *Exec) void,
        ) ?*Entry {
            for (&self.entries) |*ent| {
                if (!ent.used or !ent.key.eql(key)) continue;
                if (ent.ptr_sig.eql(ptr_sig)) {
                    self.lru_clock +%= 1;
                    ent.lru = self.lru_clock;
                    self.counters.hits += 1;
                    if (self.stats_sink) |s| s.recordSegmentGraphHit();
                    return ent;
                }
                // Fixed-pointer invariant changed (e.g., D26 buffer reallocation or scratch shift):
                // fail closed by destroying stale graph executable and forcing clean re-capture.
                destroy_fn(destroy_ctx, &ent.exec);
                ent.used = false;
                ent.lru = 0;
                if (self.active_count > 0) self.active_count -= 1;
                self.counters.invalidations += 1;
                self.counters.misses += 1;
                if (self.stats_sink) |s| {
                    s.recordSegmentGraphInvalidation();
                    s.recordSegmentGraphMiss();
                }
                return null;
            }
            self.counters.misses += 1;
            if (self.stats_sink) |s| s.recordSegmentGraphMiss();
            return null;
        }

        /// Insert a newly captured executable graph into the fixed-capacity cache (LRU eviction if full).
        pub fn insert(
            self: *Self,
            key: SegmentKey,
            ptr_sig: PointerSignature,
            exec: Exec,
            meta_u64: u64,
            destroy_ctx: anytype,
            comptime destroy_fn: fn (@TypeOf(destroy_ctx), *Exec) void,
        ) *Entry {
            var victim: usize = 0;
            var best_lru: u64 = std.math.maxInt(u64);
            var found_exact = false;
            var found_empty = false;

            for (&self.entries, 0..) |*ent, i| {
                if (ent.used and ent.key.eql(key)) {
                    victim = i;
                    found_exact = true;
                    break;
                }
                if (!ent.used and !found_empty) {
                    victim = i;
                    found_empty = true;
                } else if (!found_empty and ent.lru < best_lru) {
                    best_lru = ent.lru;
                    victim = i;
                }
            }

            if (self.entries[victim].used) {
                destroy_fn(destroy_ctx, &self.entries[victim].exec);
                if (!found_exact) {
                    self.counters.evictions += 1;
                    if (self.stats_sink) |s| s.recordSegmentGraphEviction();
                }
            } else {
                self.active_count += 1;
            }

            self.lru_clock +%= 1;
            self.entries[victim] = .{
                .used = true,
                .key = key,
                .ptr_sig = ptr_sig,
                .exec = exec,
                .meta_u64 = meta_u64,
                .lru = self.lru_clock,
            };
            self.counters.captures += 1;
            if (self.stats_sink) |s| s.recordSegmentGraphCapture();
            return &self.entries[victim];
        }

        pub fn recordReplay(self: *Self) void {
            self.counters.replays += 1;
            if (self.stats_sink) |s| s.recordSegmentGraphReplay();
        }

        pub fn recordCaptureFailure(self: *Self) void {
            self.counters.capture_failures += 1;
            if (self.stats_sink) |s| s.recordSegmentGraphCaptureFailure();
        }

        /// Invalidate every entry whose D26 KV pool or page-table base differs from the current pointers.
        pub fn invalidateOnPoolDrift(
            self: *Self,
            pool_base: u64,
            page_table_base: u64,
            destroy_ctx: anytype,
            comptime destroy_fn: fn (@TypeOf(destroy_ctx), *Exec) void,
        ) usize {
            var count: usize = 0;
            for (&self.entries) |*ent| {
                if (!ent.used) continue;
                if (ent.ptr_sig.pool_base != pool_base or ent.ptr_sig.page_table_base != page_table_base) {
                    destroy_fn(destroy_ctx, &ent.exec);
                    ent.used = false;
                    ent.lru = 0;
                    if (self.active_count > 0) self.active_count -= 1;
                    self.counters.invalidations += 1;
                    if (self.stats_sink) |s| s.recordSegmentGraphInvalidation();
                    count += 1;
                }
            }
            return count;
        }

        /// Invalidate all entries belonging to `layer_id`.
        pub fn invalidateLayer(
            self: *Self,
            layer_id: u16,
            destroy_ctx: anytype,
            comptime destroy_fn: fn (@TypeOf(destroy_ctx), *Exec) void,
        ) usize {
            var count: usize = 0;
            for (&self.entries) |*ent| {
                if (!ent.used or ent.key.layer_id != layer_id) continue;
                destroy_fn(destroy_ctx, &ent.exec);
                ent.used = false;
                ent.lru = 0;
                if (self.active_count > 0) self.active_count -= 1;
                self.counters.invalidations += 1;
                if (self.stats_sink) |s| s.recordSegmentGraphInvalidation();
                count += 1;
            }
            return count;
        }

        /// Destroy every cached graph executable (used on engine shutdown or explicit cache reset).
        pub fn clear(
            self: *Self,
            destroy_ctx: anytype,
            comptime destroy_fn: fn (@TypeOf(destroy_ctx), *Exec) void,
        ) void {
            for (&self.entries) |*ent| {
                if (ent.used) {
                    destroy_fn(destroy_ctx, &ent.exec);
                    ent.used = false;
                    ent.lru = 0;
                }
            }
            self.active_count = 0;
        }

        /// Execute `body` via cached replay, capture+upload+replay, or clean eager fallback.
        ///
        /// `backend` must provide:
        ///   - `fn beginCapture(b) !void`
        ///   - `fn endCaptureInstantiateUpload(b) !Exec`
        ///   - `fn abortCapture(b) void`
        ///   - `fn launchExec(b, exec: Exec) !void`
        ///   - `fn destroyExec(b, exec: *Exec) void`
        ///
        /// `body` must provide:
        ///   - `fn run(body) !void`
        pub fn runOrCapture(
            self: *Self,
            key: SegmentKey,
            ptr_sig: PointerSignature,
            meta_u64: u64,
            backend: anytype,
            body: anytype,
        ) !RunOutcome {
            if (!self.enabled) {
                try body.run();
                return .eager;
            }
            const DestroyHelper = struct {
                fn destroy(b: @TypeOf(backend), e: *Exec) void {
                    b.destroyExec(e);
                }
            };
            if (self.lookup(key, ptr_sig, backend, DestroyHelper.destroy)) |ent| {
                try backend.launchExec(ent.exec);
                self.recordReplay();
                return .replayed;
            }

            // Cache miss (or invalidated pointer): capture segment, instantiate, upload, and launch.
            backend.beginCapture() catch {
                self.recordCaptureFailure();
                try body.run();
                return .fallback_eager;
            };
            var capturing = true;
            defer if (capturing) backend.abortCapture();

            body.run() catch {
                capturing = false;
                backend.abortCapture();
                self.recordCaptureFailure();
                try body.run();
                return .fallback_eager;
            };

            capturing = false;
            var exec = backend.endCaptureInstantiateUpload() catch {
                self.recordCaptureFailure();
                try body.run();
                return .fallback_eager;
            };
            var owned = true;
            errdefer if (owned) backend.destroyExec(&exec);

            try backend.launchExec(exec);
            _ = self.insert(key, ptr_sig, exec, meta_u64, backend, DestroyHelper.destroy);
            owned = false;
            self.recordReplay();
            return .captured;
        }
    };
}

// ============================================================================
// Unit Tests (`zig test -lc coordinators/common/cuda_segment_graph.zig`)
// ============================================================================

const MockExec = struct {
    id: u64,
    destroyed: bool = false,
};

const MockBackend = struct {
    next_id: u64 = 1,
    begins: usize = 0,
    ends: usize = 0,
    aborts: usize = 0,
    launches: usize = 0,
    destroys: usize = 0,
    fail_next_capture: bool = false,
    fail_next_end: bool = false,
    in_capture: bool = false,

    pub fn beginCapture(self: *MockBackend) !void {
        if (self.fail_next_capture) {
            self.fail_next_capture = false;
            return error.CaptureNotSupported;
        }
        self.begins += 1;
        self.in_capture = true;
    }

    pub fn endCaptureInstantiateUpload(self: *MockBackend) !MockExec {
        self.in_capture = false;
        if (self.fail_next_end) {
            self.fail_next_end = false;
            return error.InstantiateFailed;
        }
        self.ends += 1;
        const id = self.next_id;
        self.next_id += 1;
        return .{ .id = id };
    }

    pub fn abortCapture(self: *MockBackend) void {
        self.in_capture = false;
        self.aborts += 1;
    }

    pub fn launchExec(self: *MockBackend, _: MockExec) !void {
        self.launches += 1;
    }

    pub fn destroyExec(self: *MockBackend, e: *MockExec) void {
        e.destroyed = true;
        self.destroys += 1;
    }
};

test "SegmentGraphCache key caching, hit/miss/replay accounting, and LRU eviction" {
    var st: stats_http.GlobalStats = .{};
    var cache = SegmentGraphCache(MockExec, 3).init(true, true, &st);
    var backend: MockBackend = .{};

    var body_runs: usize = 0;
    const Body = struct {
        runs: *usize,
        pub fn run(self: @This()) !void {
            self.runs.* += 1;
        }
    };
    const body: Body = .{ .runs = &body_runs };
    const sig = PointerSignature.fromPtrs(0x1000, 0x2000, 0x3000, 0x4000, 0);

    const k0: SegmentKey = .{ .layer_id = 12, .seg_kind = .attn_router, .batch_bucket = batchBucket(1), .lane_id = 0 };
    const k1: SegmentKey = .{ .layer_id = 12, .seg_kind = .shared_expert, .batch_bucket = batchBucket(1), .lane_id = 0 };
    const k2: SegmentKey = .{ .layer_id = 12, .seg_kind = .combine_post, .batch_bucket = batchBucket(1), .lane_id = 0 };
    const k3: SegmentKey = .{ .layer_id = 13, .seg_kind = .attn_router, .batch_bucket = batchBucket(4), .lane_id = 1 };

    // First call on k0 -> miss + capture + replay
    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(k0, sig, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 1), cache.counters.captures);
    try std.testing.expectEqual(@as(u64, 1), cache.counters.misses);
    try std.testing.expectEqual(@as(u64, 0), cache.counters.hits);
    try std.testing.expectEqual(@as(u64, 1), cache.counters.replays);
    try std.testing.expectEqual(@as(usize, 1), body_runs);

    // Second call on k0 with identical pointers -> hit + replay (body NOT re-run)
    try std.testing.expectEqual(RunOutcome.replayed, try cache.runOrCapture(k0, sig, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 1), cache.counters.captures);
    try std.testing.expectEqual(@as(u64, 1), cache.counters.hits);
    try std.testing.expectEqual(@as(u64, 2), cache.counters.replays);
    try std.testing.expectEqual(@as(usize, 1), body_runs);

    // Fill cache to capacity (3), then touch k0 so k1 is LRU, then insert k3 -> evicts k1
    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(k1, sig, 0, &backend, body));
    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(k2, sig, 0, &backend, body));
    try std.testing.expectEqual(RunOutcome.replayed, try cache.runOrCapture(k0, sig, 0, &backend, body));
    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(k3, sig, 0, &backend, body));

    try std.testing.expectEqual(@as(usize, 3), cache.active_count);
    try std.testing.expectEqual(@as(u64, 1), cache.counters.evictions);
    try std.testing.expectEqual(@as(usize, 1), backend.destroys);

    // Verify GlobalStats sink mirrored all counters accurately
    try std.testing.expectEqual(true, st.seg_graph_enabled.load(.acquire));
    try std.testing.expectEqual(true, st.seg_graph_pdl_enabled.load(.acquire));
    try std.testing.expectEqual(cache.counters.captures, st.seg_graph_captures.load(.acquire));
    try std.testing.expectEqual(cache.counters.hits, st.seg_graph_hits.load(.acquire));
    try std.testing.expectEqual(cache.counters.misses, st.seg_graph_misses.load(.acquire));
    try std.testing.expectEqual(cache.counters.replays, st.seg_graph_replays.load(.acquire));
    try std.testing.expectEqual(cache.counters.evictions, st.seg_graph_evictions.load(.acquire));

    const DestroyHelper = struct {
        fn destroy(b: *MockBackend, e: *MockExec) void {
            b.destroyExec(e);
        }
    };
    cache.clear(&backend, DestroyHelper.destroy);
    try std.testing.expectEqual(@as(usize, 0), cache.active_count);
    try std.testing.expectEqual(@as(usize, 4), backend.destroys);
}

test "SegmentGraphCache invalidates and re-captures on D26 pointer signature change" {
    var st: stats_http.GlobalStats = .{};
    var cache = SegmentGraphCache(MockExec, 8).init(true, false, &st);
    var backend: MockBackend = .{};
    var runs: usize = 0;
    const Body = struct {
        runs: *usize,
        pub fn run(self: @This()) !void {
            self.runs.* += 1;
        }
    };
    const body: Body = .{ .runs = &runs };

    const key: SegmentKey = .{ .layer_id = 20, .seg_kind = .attn_router, .batch_bucket = 4, .lane_id = 0 };
    const sig_a = PointerSignature.fromPtrs(0xAAA0, 0xBBB0, 0xCCC0, 0xDDD0, 0);
    const sig_b = PointerSignature.fromPtrs(0xAAA0, 0xBBB8, 0xCCC0, 0xDDD0, 0); // page_table_base shifted

    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(key, sig_a, 0, &backend, body));
    try std.testing.expectEqual(RunOutcome.replayed, try cache.runOrCapture(key, sig_a, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 0), cache.counters.invalidations);

    // Pointer drift -> destroys old exec, invalidates, re-captures cleanly
    try std.testing.expectEqual(RunOutcome.captured, try cache.runOrCapture(key, sig_b, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 1), cache.counters.invalidations);
    try std.testing.expectEqual(@as(u64, 1), st.seg_graph_invalidations.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), backend.destroys);
    try std.testing.expectEqual(@as(usize, 2), runs);

    // Subsequent call with sig_b hits cleanly
    try std.testing.expectEqual(RunOutcome.replayed, try cache.runOrCapture(key, sig_b, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 2), cache.counters.hits);

    // Bulk pool drift sweep invalidates stale pool entries
    const DestroyHelper = struct {
        fn destroy(b: *MockBackend, e: *MockExec) void {
            b.destroyExec(e);
        }
    };
    const swept = cache.invalidateOnPoolDrift(0xFFFF, 0xBBB8, &backend, DestroyHelper.destroy);
    try std.testing.expectEqual(@as(usize, 1), swept);
    try std.testing.expectEqual(@as(usize, 0), cache.active_count);
    try std.testing.expectEqual(@as(u64, 2), cache.counters.invalidations);
}

test "SegmentGraphCache falls back cleanly to eager on capture failure or when disabled" {
    var cache = SegmentGraphCache(MockExec, 4).init(true, false, null);
    var backend: MockBackend = .{ .fail_next_end = true };
    var runs: usize = 0;
    const Body = struct {
        runs: *usize,
        pub fn run(self: @This()) !void {
            self.runs.* += 1;
        }
    };
    const body: Body = .{ .runs = &runs };
    const key: SegmentKey = .{ .layer_id = 5, .seg_kind = .combine_post, .batch_bucket = 2 };
    const sig = PointerSignature.fromPtrs(1, 2, 3, 4, 5);

    // Capture end failure falls back to eager body execution cleanly
    try std.testing.expectEqual(RunOutcome.fallback_eager, try cache.runOrCapture(key, sig, 0, &backend, body));
    try std.testing.expectEqual(@as(u64, 1), cache.counters.capture_failures);
    try std.testing.expectEqual(@as(usize, 0), cache.active_count);
    // Body ran once during capture recording and once on eager fallback
    try std.testing.expectEqual(@as(usize, 2), runs);

    // Disabled cache skips capture entirely
    cache.setEnabled(false);
    try std.testing.expectEqual(RunOutcome.eager, try cache.runOrCapture(key, sig, 0, &backend, body));
    try std.testing.expectEqual(@as(usize, 3), runs);

    // CUDA 13.3.1 vs 13.5 version check helper
    try std.testing.expect(!supportsCuda135(13031));
    try std.testing.expect(supportsCuda135(13050));
}
