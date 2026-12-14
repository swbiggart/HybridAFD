// SPDX-License-Identifier: Apache-2.0
//! Host-only unit tests for `afd_client.zig`, `afd_codec.zig`, `afd_worker_info.zig`, and `afd3_session.zig`.
//! Excluded from production fingerprints via `KERNEL_DEP_TEST_ALLOWLIST`.
const std = @import("std");
const builtin = @import("builtin");
const stats_http = @import("stats_http.zig");
const afd_pipeline = @import("afd_pipeline.zig");
const afd_client = @import("afd_client.zig");
const afd_codec = @import("afd_codec.zig");
const afd_worker_info = @import("afd_worker_info.zig");
const afd3_session = @import("afd3_session.zig");

test "wire ABI struct sizes match proto/afd_protocol.h" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(afd_client.WireHdr));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(afd_client.HelloResp));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(afd_client.ModelInfoResp));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(afd_client.MoeReqMeta));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(afd_client.DualStripeMeta));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(afd_client.MoeRespMeta));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(afd_client.CompHdr));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(afd_client.CompBlock));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(afd_client.HealthResp));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(afd_client.Afd2HealthResp));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(afd_client.Afd3HealthResp));
}

test "SIMD BF16 shuffle/unshuffle is bit-exact lossless across aligned and tail lengths" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 7, 16, 33, 264, 768 }) |n| {
        const src = try a.alloc(u16, n);
        defer a.free(src);
        const dst = try a.alloc(u16, n);
        defer a.free(dst);
        const hi = try a.alloc(u8, n);
        defer a.free(hi);
        const lo = try a.alloc(u8, n);
        defer a.free(lo);
        for (src, 0..) |*v, i| v.* = @truncate((i * 2654435761) ^ 0x3F80);
        afd_codec.shuffleBf16(std.mem.sliceAsBytes(src), hi, lo);
        afd_codec.unshuffleBf16(hi, lo, std.mem.sliceAsBytes(dst));
        try std.testing.expectEqualSlices(u16, src, dst);
    }
}

test "FP8 wire threshold strictly enforces is_prefill and n_rows >= 33" {
    try std.testing.expect(!afd_codec.fp8WireAllowed(false, true, 64));
    try std.testing.expect(!afd_codec.fp8WireAllowed(true, false, 64));
    try std.testing.expect(!afd_codec.fp8WireAllowed(true, true, 32));
    try std.testing.expect(afd_codec.fp8WireAllowed(true, true, 33));
}

test "safeFloatToScaledI64 clamps extreme floats and rejects NaN/Inf/negative" {
    try std.testing.expectEqual(@as(?i64, null), afd_worker_info.safeFloatToScaledI64(std.math.nan(f64), 100.0, 1.0e15));
    try std.testing.expectEqual(@as(?i64, null), afd_worker_info.safeFloatToScaledI64(std.math.inf(f64), 100.0, 1.0e15));
    try std.testing.expectEqual(@as(?i64, null), afd_worker_info.safeFloatToScaledI64(-1.0, 100.0, 1.0e15));
    try std.testing.expectEqual(@as(?i64, 12345), afd_worker_info.safeFloatToScaledI64(123.45, 100.0, 1.0e15));
    try std.testing.expectEqual(@as(?i64, 1_000_000_000_000_000), afd_worker_info.safeFloatToScaledI64(1.0e30, 100.0, 1.0e15));
}

test "parseWorkerInfoJson handles valid, null, and extreme fields safely" {
    const raw =
        \\{"swap_used_mb": 12.5, "mac_wired_gib": 1.0e40, "wired_limit_mb": 0, "low_power_mode": false, "tuning_sha256": "deadbeef01234567"}
    ;
    const snap = afd_worker_info.parseWorkerInfoJson(raw);
    try std.testing.expectEqual(@as(?i64, 1250), snap.swap_used_mb_x100);
    try std.testing.expectEqual(@as(?i64, 1_000_000_000_000_000), snap.mac_wired_gib_x1000);
    try std.testing.expectEqual(@as(?i64, 0), snap.wired_limit_mb);
    try std.testing.expectEqual(@as(?i32, 0), snap.low_power_mode);
    try std.testing.expectEqualStrings("deadbeef01234567", snap.tuning_sha_buf[0..snap.tuning_sha_len]);
}

test "AFD3 admits only caller-verified dual-quant sessions over lossless lanes and u128 masks" {
    const Dummy = struct {
        fn ok(_: *const anyopaque, _: *const [112]u8, _: u32, _: u32) anyerror!void {}
    };
    var dummy: u8 = 0;
    const bit87: u128 = @as(u128, 1) << 87;
    const all88: u128 = (@as(u128, 1) << 88) - 1;
    var cfg: afd3_session.Afd3SessionConfig = .{
        .tag = "test-afd3",
        .hidden = 1024,
        .inter = 2688,
        .experts = 512,
        .topk = 22,
        .local_quant = afd_client.AFD_QUANT_FP8_PER_TENSOR,
        .total_layers = 88,
        .local_mask = all88 ^ bit87,
        .remote_mask = bit87,
    };
    const requested = try afd_client.resolveRemoteQuantPolicy(cfg.local_quant, "nvfp4");
    try std.testing.expectError(error.ExpertContractRequired, afd3_session.validateAfd3Admission(cfg, requested, false));
    cfg.contract_verifier = .{ .ctx = &dummy, .verify_fn = Dummy.ok };
    try std.testing.expectError(error.IncompatibleExpertContract, afd3_session.validateAfd3Admission(cfg, requested, false));
    cfg.dual_quant_admitted = true;
    try afd3_session.validateAfd3Admission(cfg, requested, false);
    try std.testing.expectError(error.IncompatibleExpertContract, afd3_session.validateAfd3Admission(cfg, requested, true));
    cfg.local_mask |= bit87;
    try std.testing.expectError(error.AfdLayerMismatch, afd3_session.validateAfd3Admission(cfg, requested, false));
}

test "Afd3Session openFromEnv returns null when remote_mask is empty and runChunkedMoe compiles" {
    var st = stats_http.GlobalStats.initWithDefaults(.{});
    const res = try afd3_session.Afd3Session.openFromEnv(std.testing.allocator, .{
        .tag = "test-afd",
        .inter = 8,
        .experts = 4,
        .local_quant = afd_client.AFD_QUANT_FP8B128,
        .hidden = 16,
        .topk = 2,
        .total_layers = 4,
        .local_mask = 0xF,
        .remote_mask = 0,
    }, &st);
    try std.testing.expect(res == null);

    var slot: afd3_session.Afd3SessionSlot = .{};
    const json = try slot.formatStatsJson(std.testing.allocator, &st, .{
        .style = .standard,
        .model_name = "test-model",
        .drafter_label = "none",
        .include_local_mask = true,
    });
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"active\":false") != null);

    // Force semantic analysis of `Afd3Session.runChunkedMoe` (including i32->u8 wire pointer cast).
    const Dummy = struct {
        called: bool = false,
        fn run(self: *@This()) !void {
            self.called = true;
        }
    };
    var dummy: Dummy = .{};
    var fake_sess: afd3_session.Afd3Session = .{
        .a = std.testing.allocator,
        .inner = undefined,
        .local_mask = 0,
        .total_layers = 1,
        .hidden = 4,
        .topk = 2,
        .pingpong = false,
        .pingpong_min_rows = 2,
        .overlap_shared = false,
        .fp8_wire = false,
    };
    var ids = [_]i32{ 0, 1 };
    var wts = [_]f32{ 0.5, 0.5 };
    var x = [_]u16{ 0, 0, 0, 0 };
    var y = [_]u16{ 0, 0, 0, 0 };
    try fake_sess.runChunkedMoe(&st, 0, 0, false, &ids, &wts, &x, &y, &dummy, Dummy.run);
    try std.testing.expect(dummy.called);
}

test "parseLayerMask supports hex, ranges, and rejects out-of-range or malformed specs" {
    try std.testing.expectEqual(@as(u128, 0), try afd_client.parseLayerMask("", 48));
    try std.testing.expectEqual(@as(u128, 0xf3ffc0), try afd_client.parseLayerMask("0xf3ffc0", 24));
    try std.testing.expectEqual(@as(u128, 0xf3ffc0), try afd_client.parseLayerMask("6-17,20-23", 24));
    const small_mask = try afd_client.parseLayerMask("0-5,40-47", 48);
    try std.testing.expect(afd_client.isLocalLayer(0, small_mask));
    try std.testing.expect(afd_client.isLocalLayer(5, small_mask));
    try std.testing.expect(!afd_client.isLocalLayer(6, small_mask));
    try std.testing.expect(!afd_client.isLocalLayer(39, small_mask));
    try std.testing.expect(afd_client.isLocalLayer(40, small_mask));
    try std.testing.expect(afd_client.isLocalLayer(47, small_mask));
    try std.testing.expectEqual(@as(u128, 0x0000_ff00_0000_003f), small_mask);
    // High bit (>63) works cleanly in u128
    const hi_mask = try afd_client.parseLayerMask("0-1,64-65", 70);
    try std.testing.expect(afd_client.isLocalLayer(64, hi_mask));
    try std.testing.expect(afd_client.isLocalLayer(65, hi_mask));
    try std.testing.expect(!afd_client.isLocalLayer(66, hi_mask));
    // Prefix merge
    const merged = try afd_client.combinePrefixAndMask(48, 4, try afd_client.parseLayerMask("40-47", 48));
    try std.testing.expectEqual(@as(u128, 0x0000_ff00_0000_000f), merged);
    // Out-of-range / malformed fail closed
    try std.testing.expectError(error.LayerMaskOutOfRange, afd_client.parseLayerMask("0x1000000", 24));
    try std.testing.expectError(error.LayerMaskOutOfRange, afd_client.parseLayerMask("24", 24));
    try std.testing.expectError(error.LayerMaskOutOfRange, afd_client.parseLayerMask("10-5", 24));
    try std.testing.expectError(error.InvalidLayerMask, afd_client.parseLayerMask("0x", 24));
    try std.testing.expectError(error.InvalidLayerMask, afd_client.parseLayerMask("6,,7", 24));
}

test "runChunkedMoeWithPipeline converges onto stepLayerTwoLane with clean errdefer drain and zero +480 guesses" {
    const MockTok = struct {
        mb: usize,
        layer: u16,
        n_rows: u32,
    };
    const MockTransport = struct {
        send_count: usize = 0,
        recv_count: usize = 0,
        lanes_seen: [4]usize = @splat(0),
        sent_rows: [4]u32 = @splat(0),
        first_id: [4]i32 = @splat(0),
        fail_on_send_mb: ?usize = null,

        pub fn sendMoe(
            self: *@This(),
            mb_id: usize,
            layer_id: u16,
            n_rows: u32,
            ids_ptr: [*]const u8,
            _: [*]const f32,
            _: [*]const u16,
            _: bool,
            _: ?*stats_http.GlobalStats,
        ) !MockTok {
            if (self.fail_on_send_mb) |fmb| {
                if (mb_id == fmb) return error.MockSendFailed;
            }
            if (self.send_count >= self.lanes_seen.len or n_rows > 2048) return error.BadChunk;
            self.lanes_seen[self.send_count] = mb_id;
            self.sent_rows[self.send_count] = n_rows;
            self.first_id[self.send_count] = @as(*const i32, @ptrCast(@alignCast(ids_ptr))).*;
            self.send_count += 1;
            return .{ .mb = mb_id, .layer = layer_id, .n_rows = n_rows };
        }

        pub fn recvMoe(self: *@This(), tok: MockTok, y_dst: [*]u16, stats_opt: ?*stats_http.GlobalStats) !afd_client.MoeRespMeta {
            self.recv_count += 1;
            const fill: u16 = @intCast(0x1000 + tok.mb * 0x100 + tok.layer);
            for (0..@as(usize, tok.n_rows) * 4) |i| y_dst[i] = fill;
            if (stats_opt) |st| {
                st.recordRpc(tok.n_rows, false, 300, 120, 150, 180);
            }
            return .{
                .layer_id = tok.layer,
                .mb_id = @intCast(tok.mb),
                .n_rows = tok.n_rows,
                .status = 0,
                .mac_gpu_us = 150,
                .mac_wall_us = 180,
            };
        }
    };

    const SharedCtx = struct {
        calls: usize = 0,
        fn run(ctx: *@This()) anyerror!void {
            ctx.calls += 1;
        }
    };

    const rows: usize = 16;
    const h: usize = 4;
    const tk: usize = 2;
    var ids: [rows * tk]i32 = @splat(1);
    var wts: [rows * tk]f32 = @splat(0.5);
    var x: [rows * h]u16 = @splat(0x3f80);
    var y: [rows * h]u16 = @splat(0);

    // 1. Two-lane path: rows=16 >= min_rows=16 -> splits 8+8 across mb 0 and mb 1
    var tr: MockTransport = .{};
    var st: stats_http.GlobalStats = .{};
    var sh: SharedCtx = .{};
    try afd3_session.runChunkedMoeWithPipeline(
        MockTok,
        &tr,
        .{ .enabled = true, .min_rows = 16, .worker_cap_flags = afd_client.AFD_CAP_PINGPONG },
        h,
        tk,
        true,
        false,
        &st,
        22,
        rows,
        false,
        &ids,
        &wts,
        &x,
        &y,
        &sh,
        SharedCtx.run,
    );
    try std.testing.expectEqual(@as(usize, 2), tr.send_count);
    try std.testing.expectEqual(@as(usize, 2), tr.recv_count);
    try std.testing.expectEqual(@as(usize, 0), tr.lanes_seen[0]);
    try std.testing.expectEqual(@as(usize, 1), tr.lanes_seen[1]);
    try std.testing.expectEqual(@as(usize, 1), sh.calls);
    try std.testing.expectEqual(@as(u64, 1), st.pingpong_calls.load(.acquire));
    try std.testing.expectEqual(@as(u16, 0x1016), y[0]);
    try std.testing.expectEqual(@as(u16, 0x1116), y[8 * h]);

    // The long prompt uses the same row limit as the single-lane path.
    // Include the next tail to check offsets after both responses are drained.
    {
        const n = 4097;
        var ii: [n * tk]i32 = undefined;
        for (0..n) |i| @memset(ii[i * tk ..][0..tk], @intCast(i));
        var ww: [n * tk]f32 = @splat(0.5);
        var xx: [n * h]u16 = @splat(0x3f80);
        var yy: [n * h]u16 = @splat(0);
        const cfg: afd_pipeline.PipelineConfig = .{ .enabled = true, .min_rows = 32, .worker_cap_flags = afd_client.AFD_CAP_PINGPONG };
        var wide: MockTransport = .{};
        var shared: SharedCtx = .{};
        var stats: stats_http.GlobalStats = .{};
        try afd3_session.runChunkedMoeWithPipeline(MockTok, &wide, cfg, h, tk, true, false, &stats, 22, n, true, &ii, &ww, &xx, &yy, &shared, SharedCtx.run);
        try std.testing.expectEqual(@as(usize, 3), wide.recv_count);
        try std.testing.expectEqual([4]usize{ 0, 1, 0, 0 }, wide.lanes_seen);
        try std.testing.expectEqual([4]u32{ 2048, 2048, 1, 0 }, wide.sent_rows);
        try std.testing.expectEqual([4]i32{ 0, 2048, 4096, 0 }, wide.first_id);
        try std.testing.expectEqual(@as(usize, 1), shared.calls);
        try std.testing.expectEqual(@as(u64, 1), stats.pingpong_calls.load(.acquire));
        for (yy, 0..) |value, j| {
            const lane1 = j / h >= 2048 and j / h < 4096;
            try std.testing.expectEqual(@as(u16, if (lane1) 0x1116 else 0x1016), value);
        }
        const Fallback = enum { no_cap, threshold, disabled, fp8, decode };
        for ([_]Fallback{ .no_cap, .threshold, .disabled, .fp8, .decode }) |mode| {
            var opt = cfg;
            switch (mode) {
                .no_cap => opt.worker_cap_flags = afd_client.AFD_CAP_NONE,
                .threshold => opt.min_rows = 4096,
                .disabled => opt.enabled = false,
                .fp8, .decode => {},
            }
            var ctl: MockTransport = .{};
            var cs: SharedCtx = .{};
            try afd3_session.runChunkedMoeWithPipeline(MockTok, &ctl, opt, h, tk, false, mode == .fp8, null, 22, 4096, mode != .decode, &ii, &ww, &xx, &yy, &cs, SharedCtx.run);
            const expected: [4]u32 = switch (mode) {
                .no_cap, .threshold, .disabled => .{ 2048, 2048, 0, 0 },
                .fp8, .decode => .{ 1024, 1024, 1024, 1024 },
            };
            try std.testing.expectEqual(expected, ctl.sent_rows);
            try std.testing.expectEqual(ctl.send_count, ctl.recv_count);
            try std.testing.expectEqual(@as(usize, 1), cs.calls);
        }
    }

    // 2. Serial fallback when worker lacks AFD_CAP_PINGPONG
    var tr_ser: MockTransport = .{};
    var st_ser: stats_http.GlobalStats = .{};
    var sh_ser: SharedCtx = .{};
    try afd3_session.runChunkedMoeWithPipeline(
        MockTok,
        &tr_ser,
        .{ .enabled = true, .min_rows = 2, .worker_cap_flags = afd_client.AFD_CAP_NONE },
        h,
        tk,
        true,
        false,
        &st_ser,
        23,
        rows,
        false,
        &ids,
        &wts,
        &x,
        &y,
        &sh_ser,
        SharedCtx.run,
    );
    try std.testing.expectEqual(@as(usize, 1), tr_ser.send_count);
    try std.testing.expectEqual(@as(usize, 1), tr_ser.recv_count);
    try std.testing.expectEqual(@as(u64, 0), st_ser.pingpong_calls.load(.acquire));

    // 3. errdefer drain: failing lane 1 sendMoe drains already-sent lane 0 RPC cleanly without polluting GlobalStats
    var tr_err: MockTransport = .{ .fail_on_send_mb = 1 };
    var st_err: stats_http.GlobalStats = .{};
    var sh_err: SharedCtx = .{};
    try std.testing.expectError(
        error.MockSendFailed,
        afd3_session.runChunkedMoeWithPipeline(
            MockTok,
            &tr_err,
            .{ .enabled = true, .min_rows = 2, .worker_cap_flags = afd_client.AFD_CAP_PINGPONG },
            h,
            tk,
            true,
            false,
            &st_err,
            24,
            rows,
            false,
            &ids,
            &wts,
            &x,
            &y,
            &sh_err,
            SharedCtx.run,
        ),
    );
    try std.testing.expectEqual(@as(usize, 1), tr_err.send_count);
    try std.testing.expectEqual(@as(usize, 1), tr_err.recv_count);
    try std.testing.expectEqual(@as(u64, 0), st_err.rpc_calls.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), st_err.total_recv_blocked_us.load(.acquire));
}

test "parseWorkerInfoJson extracts Mac concurrency and EP=2 RDMA RTT telemetry" {
    const sample =
        \\{"mac_wired_gib":112.500,"swap_used_mb":0.00,"wired_limit_mb":0,"low_power_mode":false,"tuning_sha256":"deadbeef","avg_queue_wait_us":14.25,"avg_inflight_rpcs":1.75,"rdma_rtt_us":42.50}
    ;
    const snap = afd_worker_info.parseWorkerInfoJson(sample);
    try std.testing.expectEqual(@as(?i64, 1425), snap.avg_queue_wait_us_x100);
    try std.testing.expectEqual(@as(?i64, 175), snap.avg_inflight_rpcs_x100);
    try std.testing.expectEqual(@as(?i64, 4250), snap.rdma_rtt_us_x100);

    var st: stats_http.GlobalStats = .{};
    afd_worker_info.applyWorkerInfoToStats(&st, snap);
    try std.testing.expectEqual(@as(i64, 1425), st.worker_avg_queue_wait_us_x100.load(.acquire));
    try std.testing.expectEqual(@as(i64, 175), st.worker_avg_inflight_rpcs_x100.load(.acquire));
    try std.testing.expectEqual(@as(i64, 4250), st.worker_rdma_rtt_us_x100.load(.acquire));

    // A post-reset worker reporting nulls clears stale concurrency/RDMA values.
    const reset_sample =
        \\{"mac_wired_gib":112.500,"swap_used_mb":0.00,"wired_limit_mb":0,"low_power_mode":false,"avg_queue_wait_us":null,"avg_inflight_rpcs":null,"rdma_rtt_us":null}
    ;
    afd_worker_info.applyWorkerInfoToStats(&st, afd_worker_info.parseWorkerInfoJson(reset_sample));
    try std.testing.expectEqual(@as(i64, -1), st.worker_avg_queue_wait_us_x100.load(.acquire));
    try std.testing.expectEqual(@as(i64, -1), st.worker_avg_inflight_rpcs_x100.load(.acquire));
    try std.testing.expectEqual(@as(i64, -1), st.worker_rdma_rtt_us_x100.load(.acquire));

    // WorkerTelemetry.formatJson surfaces populated fields and falls back to phys peak bytes.
    var wt: afd_worker_info.WorkerTelemetry = .{
        .swap_used_mb_x100 = 0,
        .mac_wired_gib_x1000 = -1,
        .wired_limit_mb = 0,
        .low_power_mode = 0,
        .avg_queue_wait_us_x100 = 1425,
        .avg_inflight_rpcs_x100 = 175,
        .rdma_rtt_us_x100 = 4250,
    };
    @memcpy(wt.tuning_sha_buf[0..8], "deadbeef");
    wt.tuning_sha_len = 8;
    var wi_buf: [512]u8 = undefined;
    const wi = wt.formatJson(&wi_buf, 64 * (1024 * 1024 * 1024));
    try std.testing.expect(std.mem.indexOf(u8, wi, "\"mac_wired_gib\":64.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, wi, "\"avg_queue_wait_us\":14.25") != null);
    try std.testing.expect(std.mem.indexOf(u8, wi, "\"avg_inflight_rpcs\":1.75") != null);
    try std.testing.expect(std.mem.indexOf(u8, wi, "\"rdma_rtt_us\":42.50") != null);
}

test "resolveRemoteQuantPolicy enforces explicit opt-in dual-quant and fails closed" {
    try std.testing.expectEqualStrings("mxfp4", afd_client.quantModeName(afd_client.AFD_QUANT_MXFP4));
    try std.testing.expectEqualStrings("nvfp4", afd_client.quantModeName(afd_client.AFD_QUANT_NVFP4));
    try std.testing.expectEqualStrings("fp8", afd_client.quantModeName(afd_client.AFD_QUANT_FP8B128));
    try std.testing.expectEqualStrings("bf16", afd_client.quantModeName(afd_client.AFD_QUANT_BF16));
    try std.testing.expectEqualStrings("fp8_pt", afd_client.quantModeName(afd_client.AFD_QUANT_FP8_PER_TENSOR));
    try std.testing.expectEqualStrings("unknown", afd_client.quantModeName(99));

    const def_bf16 = try afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, null);
    try std.testing.expectEqual(afd_client.AFD_QUANT_BF16, def_bf16.local_quant);
    try std.testing.expectEqual(afd_client.AFD_QUANT_BF16, def_bf16.expected_remote_quant);
    try std.testing.expectEqual(false, def_bf16.dual_quant);

    const def_empty = try afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, "   ");
    try std.testing.expectEqual(afd_client.AFD_QUANT_BF16, def_empty.expected_remote_quant);
    try std.testing.expectEqual(false, def_empty.dual_quant);

    const dual_fp8 = try afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, "fp8");
    try std.testing.expectEqual(afd_client.AFD_QUANT_BF16, dual_fp8.local_quant);
    try std.testing.expectEqual(afd_client.AFD_QUANT_FP8B128, dual_fp8.expected_remote_quant);
    try std.testing.expectEqual(true, dual_fp8.dual_quant);

    const dual_alias = try afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, " FP8B128 ");
    try std.testing.expectEqual(afd_client.AFD_QUANT_FP8B128, dual_alias.expected_remote_quant);
    try std.testing.expectEqual(true, dual_alias.dual_quant);

    const same_explicit = try afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_FP8B128, "fp8");
    try std.testing.expectEqual(afd_client.AFD_QUANT_FP8B128, same_explicit.expected_remote_quant);
    try std.testing.expectEqual(false, same_explicit.dual_quant);

    try std.testing.expectError(error.InvalidRemoteQuant, afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, "int4"));
    try std.testing.expectError(error.InvalidRemoteQuant, afd_client.resolveRemoteQuantPolicy(afd_client.AFD_QUANT_BF16, "any"));
}

test "both inference sockets must match the authenticated contract before inference" {
    if (builtin.os.tag != .linux and builtin.os.tag != .macos) return error.SkipZigTest;
    const info: afd_client.ModelInfoResp = .{
        .hidden_dim = 2048,
        .inter_dim = 512,
        .num_experts = 256,
        .topk = 8,
        .total_layers = 40,
        .fp4_mode = afd_client.AFD_QUANT_FP8B128,
        .cap_flags = afd_client.AFD_CAP_EXPERT_CONTRACT | afd_client.AFD_CAP_AUTH_REQUIRED,
        .wire_version = afd_client.AFD_PROTO_VERSION,
    };
    var expected_peer: [112]u8 = @splat(0);
    std.mem.writeInt(u32, expected_peer[0..4], 1, .little); // version
    std.mem.writeInt(u32, expected_peer[8..12], info.fp4_mode, .little); // quant
    @memset(expected_peer[48..80], 42); // tokenizer_sha256
    @memset(expected_peer[80..112], 93); // routers_sha256
    const ExactCheck = struct {
        want: [112]u8,
        fn verify(ctx: *const anyopaque, peer: *const [112]u8, peer_quant: u32, flags: u32) anyerror!void {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            if (flags != afd_client.AFD_FLAG_WTS_PRESCALED or peer_quant != afd_client.AFD_QUANT_FP8B128) return error.IncompatibleExpertContract;
            if (!std.mem.eql(u8, &self.want, peer)) return error.IncompatibleExpertContract;
        }
    };
    const exact_ctx: ExactCheck = .{ .want = expected_peer };
    const verifier: afd_client.ContractVerifier = .{ .ctx = &exact_ctx, .verify_fn = ExactCheck.verify };

    const Case = enum { valid, wrong_quant, wrong_tokenizer, wrong_router, wrong_seq, wrong_flags, missing_auth, lossy };
    for (std.enums.values(Case)) |case| {
        var pairs: [2][2]c_int = undefined;
        try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pairs[0]));
        defer for (pairs[0]) |fd| {
            _ = std.c.close(fd);
        };
        try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pairs[1]));
        defer for (pairs[1]) |fd| {
            _ = std.c.close(fd);
        };
        var client: afd_client.Client = .{
            .a = std.testing.allocator,
            .magic = afd_client.AFD3_WIRE_MAGIC,
            .port = 1,
            .fds = .{ pairs[0][0], pairs[1][0] },
            .hidden = 2048,
            .topk = 8,
            .wts_prescaled = true,
            .prefill_compress = false,
            .fp8_wire = case == .lossy,
            .compress_min_rows = 32,
            .pingpong = true,
            .pingpong_min_rows = 64,
            .overlap_shared = true,
        };
        var expected = info;
        if (case == .missing_auth) expected.cap_flags &= ~afd_client.AFD_CAP_AUTH_REQUIRED;
        for (pairs, 0..) |pair, i| {
            var model = expected;
            var peer = expected_peer;
            var hdr: afd_client.WireHdr = .{
                .magic = client.magic,
                .op = afd_client.AFD_OP_MODEL_INFO,
                .flags = 0,
                .seq_id = @intCast(1 + 2 * i),
                .payload_len = @sizeOf(afd_client.ModelInfoResp),
            };
            if (i == 1 and case == .wrong_quant) model.fp4_mode = afd_client.AFD_QUANT_BF16;
            try afd_client.sendAll(pair[1], std.mem.asBytes(&hdr));
            try afd_client.sendAll(pair[1], std.mem.asBytes(&model));
            hdr.op = afd_client.AFD_OP_EXPERT_CONTRACT;
            hdr.seq_id += 1;
            hdr.payload_len = 112;
            if (i == 1) switch (case) {
                .wrong_tokenizer => peer[79] ^= 1,
                .wrong_router => peer[80] ^= 1,
                .wrong_seq => hdr.seq_id += 1,
                .wrong_flags => hdr.flags = afd_client.AFD_FLAG_WTS_PRESCALED,
                else => {},
            };
            try afd_client.sendAll(pair[1], std.mem.asBytes(&hdr));
            try afd_client.sendAll(pair[1], &peer);
            _ = std.c.shutdown(pair[1], std.c.SHUT.WR);
        }
        const result = client.checkInferenceLanes(expected, verifier);
        switch (case) {
            .valid => {
                try result;
                for (pairs) |pair| {
                    _ = std.c.shutdown(pair[0], std.c.SHUT.WR);
                    var requests: [2]afd_client.WireHdr = undefined;
                    try afd_client.readAll(pair[1], std.mem.asBytes(&requests));
                    try std.testing.expectEqual(afd_client.AFD_OP_MODEL_INFO, requests[0].op);
                    try std.testing.expectEqual(afd_client.AFD_OP_EXPERT_CONTRACT, requests[1].op);
                }
            },
            .wrong_quant => try std.testing.expectError(error.AfdLaneMismatch, result),
            .wrong_tokenizer, .wrong_router => try std.testing.expectError(error.IncompatibleExpertContract, result),
            .wrong_seq, .wrong_flags => try std.testing.expectError(error.AfdProtocolError, result),
            .missing_auth, .lossy => try std.testing.expectError(error.ExpertContractRequired, result),
        }
    }
}
