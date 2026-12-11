// SPDX-License-Identifier: Apache-2.0
//! HybridAFD helper routines for Nemotron-3-Super-120B-A12B-NVFP4 remote LatentMoE offload.
const std = @import("std");
const cuda = @import("cuda");
const afd_mod = @import("cuda_afd.zig");
const afd_pipe = afd_mod.pipeline;
const state = @import("cuda_state.zig");
const worker = @import("cuda_worker.zig");

/// Remote Mac Metal routed LatentMoE offload with shared two-lane AFD pipeline (`afd_pipeline.zig`).
pub fn runRemote(
    f: anytype,
    lt: anytype,
    scratch: anytype,
    sh: u64,
    rows: usize,
    own: usize,
    sharedRowsFn: anytype,
) !void {
    const c = f.c;
    const b = f.b;
    const o = f.ops;
    const st = f.afd orelse return error.AfdNotConnected;
    const client = st.client;

    const pick_ptr: [*]const i32 = @ptrCast(@alignCast(st.hpick.bytes.ptr));
    const ids_ptr: [*]i32 = @ptrCast(@alignCast(st.hids.bytes.ptr));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(st.hwts.bytes.ptr));
    const x_ptr: [*]const u16 = @ptrCast(@alignCast(st.hx.bytes.ptr));
    const y_ptr: [*]u16 = @ptrCast(@alignCast(st.hy.bytes.ptr));

    const max_chunk: usize = 2048;
    const pipe_cfg = client.pipelineConfig();
    var shared_launched = false;
    var off: usize = 0;
    while (off < rows) {
        const chunk = @min(max_chunk, rows - off);
        const is_pf = (rows > state.windowRows(c)) or (chunk > 128);
        const can_pp = pipe_cfg.canInterleave(chunk, is_pf, client.fp8_wire);
        const ranges = afd_pipe.splitRows(chunk, pipe_cfg.min_rows, can_pp);
        var pipe = afd_pipe.TwoLanePipeline(afd_mod.PendingRpc).init(can_pp);

        const Hooks = struct {
            fwd: @TypeOf(f),
            layer_t: @TypeOf(lt),
            sc: @TypeOf(scratch),
            sh_ptr: u64,
            total_rows: usize,
            own_shares: usize,
            chunk_off: usize,
            is_prefill: bool,
            shared_done: *bool,
            client_ptr: @TypeOf(client),
            st_ptr: @TypeOf(st),
            p_ptr: [*]const i32,
            i_ptr: [*]i32,
            w_ptr: [*]const f32,
            x_p: [*]const u16,
            y_p: [*]u16,

            pub fn gpuPrepLane(h: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                const abs_row = h.chunk_off + lane.row0;
                const lat_elems = lane.rows * h.fwd.c.latent;
                const x_off_b = abs_row * h.fwd.c.latent * 2;
                const x_b = lat_elems * 2;
                const pick_off_b = abs_row * h.fwd.c.top_k * h.own_shares * 4;
                const pick_b = lane.rows * h.fwd.c.top_k * h.own_shares * 4;
                const wts_off_b = abs_row * h.fwd.c.top_k * 4;
                const wts_b = lane.rows * h.fwd.c.top_k * 4;
                try h.fwd.ops.download(h.st_ptr.hx.bytes[x_off_b..][0..x_b], h.fwd.b.lat + x_off_b);
                try h.fwd.ops.download(h.st_ptr.hpick.bytes[pick_off_b..][0..pick_b], h.fwd.b.pick + pick_off_b);
                try h.fwd.ops.download(h.st_ptr.hwts.bytes[wts_off_b..][0..wts_b], h.fwd.b.wts + wts_off_b);
                try h.fwd.ops.s.synchronize();
                const p_start = abs_row * h.fwd.c.top_k;
                const p_cnt = lane.rows * h.fwd.c.top_k;
                for (p_start..p_start + p_cnt) |pi| {
                    h.i_ptr[pi] = h.p_ptr[pi * h.own_shares];
                }
            }

            pub fn sendMoe(h: *@This(), layer_id: usize, lane: afd_pipe.LaneRange) !afd_mod.PendingRpc {
                const abs_row = h.chunk_off + lane.row0;
                return h.client_ptr.sendMoe(
                    lane.lane,
                    @intCast(layer_id),
                    @intCast(lane.rows),
                    h.i_ptr + abs_row * h.fwd.c.top_k,
                    h.w_ptr + abs_row * h.fwd.c.top_k,
                    h.x_p + abs_row * h.fwd.c.latent,
                    h.is_prefill,
                );
            }

            pub fn gpuShared(h: *@This(), _: usize, _: afd_pipe.LaneRange) !void {
                if (!h.shared_done.* and h.client_ptr.overlap_shared) {
                    try sharedRowsFn(h.fwd.ops, h.layer_t.t, h.sc, h.fwd.b.y, h.total_rows, h.own_shares, h.fwd.c, h.sh_ptr);
                    h.shared_done.* = true;
                }
            }

            pub fn recvMoe(h: *@This(), _: usize, lane: afd_pipe.LaneRange, tok: afd_mod.PendingRpc) !void {
                const abs_row = h.chunk_off + lane.row0;
                _ = try h.client_ptr.recvMoe(tok, h.y_p + abs_row * h.fwd.c.latent);
            }

            pub fn gpuFinishLane(h: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                const abs_row = h.chunk_off + lane.row0;
                const y_off_b = abs_row * h.fwd.c.latent * 2;
                const y_b = lane.rows * h.fwd.c.latent * 2;
                try h.fwd.ops.upload(h.fwd.b.comb + y_off_b, h.st_ptr.hy.bytes[y_off_b..][0..y_b]);
            }
        };

        var hooks: Hooks = .{
            .fwd = f,
            .layer_t = lt,
            .sc = scratch,
            .sh_ptr = sh,
            .total_rows = rows,
            .own_shares = own,
            .chunk_off = off,
            .is_prefill = is_pf,
            .shared_done = &shared_launched,
            .client_ptr = client,
            .st_ptr = st,
            .p_ptr = pick_ptr,
            .i_ptr = ids_ptr,
            .w_ptr = wts_ptr,
            .x_p = x_ptr,
            .y_p = y_ptr,
        };
        _ = try pipe.stepLayerTwoLane(lt.id, ranges, &hooks, &afd_mod.global_stats);
        off += chunk;
    }
    if (!shared_launched) {
        try sharedRowsFn(o, lt.t, scratch, b.y, rows, own, c, sh);
    }
    try f.mark(.experts_down);
    if (f.tp != null) {
        try worker.receive(f, rows);
    }
}

inline fn bf16ToF32Local(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn f32ToE2m1(x: f32) u8 {
    const neg = std.math.signbit(x);
    const a = @abs(x);
    const mag: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
    if (mag == 0) return 0;
    return if (neg) (mag | 0x8) else mag;
}

inline fn f32ToE4m3fnLocal(x: f32) u8 {
    if (std.math.isNan(x) or std.math.isInf(x) or x <= 0.0) return 0;
    if (x >= 448.0) return 0x7E;
    if (x < 0.015625) {
        const q: u32 = @intFromFloat(@round(x * 512.0));
        return @truncate(@min(8, q));
    }
    var bits: u32 = @bitCast(x);
    bits +%= 0x0007FFFF +% ((bits >> 20) & 1);
    const exp: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 120;
    const mant: u32 = (bits >> 20) & 0x07;
    if (exp <= 0) return 0;
    if (exp >= 15) return if (exp == 15 and mant <= 6) @truncate((15 << 3) | mant) else 0x7E;
    return @truncate((@as(u32, @intCast(exp)) << 3) | mant);
}

const E4M3_POS_LUT: [128]f32 = blk: {
    @setEvalBranchQuota(10000);
    var lut: [128]f32 = undefined;
    for (0..128) |i| {
        if (i == 0 or i == 0x7F) {
            lut[i] = 0.0;
        } else {
            const exp: i32 = @intCast((i >> 3) & 0xF);
            const mant: f32 = @floatFromInt(i & 0x7);
            lut[i] = if (exp == 0) (mant / 512.0) else (1.0 + mant / 8.0) * std.math.ldexp(@as(f32, 1.0), exp - 7);
        }
    }
    break :blk lut;
};

/// On-the-fly BF16 [n, k] -> NVFP4 (E2M1 codes [n, k/2], E4M3FN block scales [n, k/16]) + fp32 global scale.
/// Used when loading unmodified official Nemotron-3-Super checkpoints whose MTP routed experts are stored in BF16.
pub fn quantizeBf16ToNvfp4(src_bf16: []const u8, codes: []u8, blocks: []u8, n: usize, k: usize) f32 {
    const src_u16: [*]align(1) const u16 = @ptrCast(src_bf16.ptr);
    const total = n * k;
    var global_amax: f32 = 0.0;
    for (0..total) |i| {
        const v = bf16ToF32Local(src_u16[i]);
        if (std.math.isFinite(v)) {
            const av = @abs(v);
            if (av > global_amax) global_amax = av;
        }
    }
    const g_scale: f32 = if (global_amax > 1e-30) (global_amax / (6.0 * 448.0)) else 1.0;
    const inv_g_6: f32 = if (global_amax > 1e-30) (448.0 / global_amax) else 0.0;
    const n_blks_per_row = k / 16;
    for (0..n) |r| {
        const row_in = src_u16 + r * k;
        const row_codes = codes[r * (k / 2) ..][0 .. k / 2];
        const row_blocks = blocks[r * n_blks_per_row ..][0..n_blks_per_row];
        for (0..n_blks_per_row) |bi| {
            var vals: [16]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..16) |j| {
                const v = bf16ToF32Local(row_in[bi * 16 + j]);
                const fv = if (std.math.isFinite(v)) v else 0.0;
                vals[j] = fv;
                const av = @abs(fv);
                if (av > amax) amax = av;
            }
            const sc_byte = f32ToE4m3fnLocal(amax * inv_g_6);
            row_blocks[bi] = sc_byte;
            const eff_scale = E4M3_POS_LUT[sc_byte & 0x7F] * g_scale;
            const inv_eff: f32 = if (eff_scale > 1e-30) (1.0 / eff_scale) else 0.0;
            for (0..8) |t| {
                const c0 = f32ToE2m1(vals[2 * t] * inv_eff);
                const c1 = f32ToE2m1(vals[2 * t + 1] * inv_eff);
                row_codes[bi * 8 + t] = c0 | (c1 << 4);
            }
        }
    }
    return g_scale;
}
