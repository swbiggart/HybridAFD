// SPDX-License-Identifier: Apache-2.0
//! Hop-Latency Pre-Arm Gate, Adaptive Spin-Wait/Recv Budgets & Speculative Decode Command Encoding.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const common_stats = @import("../common/stats.zig");
const common_hop = @import("../common/hop_opt.zig");
const pso_spec = @import("../common/pso_spec.zig");
const arenas = @import("arenas.zig");

const ex = pkg.pipelines.experts;
const FusedArgs = pso_spec.FusedArgs;
const GroupedArgs = pso_spec.GroupedArgs;
const nowNs = common_stats.nowNs;
const MAX_DECODE_ROWS = arenas.MAX_DECODE_ROWS;

pub fn gpuBucket(n_rows: u32) usize {
    if (n_rows <= 1) return 0;
    if (n_rows <= 4) return 1;
    if (n_rows <= 16) return 2;
    return 3;
}

pub const PrearmPath = enum(u8) {
    none = 0,
    ptrs_direct = 1,
    ptrs_grouped = 2,
    tuned = 3,
    ptrs_normalized = 4,
};

pub const PrearmCtrl = extern struct {
    gargs: GroupedArgs align(64) = std.mem.zeroes(GroupedArgs),
    fargs: FusedArgs align(64) = std.mem.zeroes(FusedArgs),
    ind_gu: [3]u32 align(16) = .{ 0, 0, 0 },
    ind_dc: [3]u32 align(16) = .{ 0, 0, 0 },
    ind_comb: [3]u32 align(16) = .{ 0, 0, 0 },
    ind_norm: [3]u32 align(16) = .{ 0, 0, 0 },
};

pub const ArmedDecode = struct {
    active: bool = false,
    path: PrearmPath = .none,
    ergo: ?common_hop.NormalizedDispatch = null,
    layer_id: u32 = 0,
    mb: u32 = 0,
    gu_pipe_id: usize = 0,
    dc_pipe_id: usize = 0,
    gu_tg_mem: usize = 0,
    dc_tg_mem: usize = 0,
    gu_tg_threads: u32 = 0,
    dc_tg_threads: u32 = 0,
    armed_at_ns: u64 = 0,
    gate_tick: u64 = 0,
    cmd: mtl.CommandBuffer = undefined,
};

pub fn hasArmed(w: anytype) bool {
    return w.queue_armed[0].load(.acquire) or w.queue_armed[1].load(.acquire);
}

/// Disarm any pre-armed command buffer on `qi` (caller MUST hold `w.submit_mu[qi]`).
/// Writes `{0, 0, 0}` indirect dispatch grids so the GPU executes zero threadgroups (100% no-op).
pub fn disarmQueueLocked(w: anytype, qi: usize, is_miss: bool) void {
    if (!w.armed[qi].active) return;
    const armed = w.armed[qi];
    // A previously signalled command may still be reading the other
    // lane's arguments. Never cancel or populate that buffer here.
    const ctrl = w.prearmCtrl(if (armed.path == .ptrs_normalized) armed.mb else qi);
    common_hop.NormalizedDispatch.cancel(ctrl);
    w.gate_ev[qi].set(armed.gate_tick);
    _ = common_hop.waitCmdSpinThenBlock(armed.cmd, w.spin_wait_us, null);
    w.armed[qi].active = false;
    w.setQueueArmed(qi, false);
    if (is_miss) {
        _ = w.hop_stats.prearm_misses.fetchAdd(1, .monotonic);
    } else {
        _ = w.hop_stats.prearm_disarms.fetchAdd(1, .monotonic);
    }
}

/// Disarm only queues whose pre-armed command buffer has sat unconsumed for >= `max_age_ns`.
/// Prevents an idle sibling connection from disarming another connection's live decode pre-arm.
pub fn disarmStale(w: anytype, max_age_ns: u64) void {
    const n_q: usize = if (w.dual_queue) 2 else 1;
    const now = nowNs();
    for (0..n_q) |qi| {
        if (!w.queue_armed[qi].load(.acquire)) continue;
        w.submit_mu[qi].lockUncancelable(w.io);
        if (w.armed[qi].active and (now -| w.armed[qi].armed_at_ns) >= max_age_ns) {
            w.disarmQueueLocked(qi, false);
        }
        w.submit_mu[qi].unlock(w.io);
    }
}

pub fn disarmAll(w: anytype) void {
    const n_q: usize = if (w.dual_queue) 2 else 1;
    for (0..n_q) |qi| {
        w.submit_mu[qi].lockUncancelable(w.io);
        w.disarmQueueLocked(qi, false);
        w.submit_mu[qi].unlock(w.io);
    }
}

/// The request required no local GPU work. Retire its pending gate
/// before reusing the arena and forget the interrupted sequence.
pub fn skipNormalizedLane(w: anytype, lane: u32) void {
    if (!w.normalizedPrearm(1)) return;
    w.submit_mu[0].lockUncancelable(w.io);
    defer w.submit_mu[0].unlock(w.io);
    w.normalized_order = .{};
    if (w.armed[0].active and w.armed[0].mb == lane) w.disarmQueueLocked(0, true);
}

pub fn nextRemoteLayer(w: anytype, layer_id: u32) ?u32 {
    if (w.layers.len == 0) return null;
    var l: usize = (layer_id + 1) % w.layers.len;
    var steps: usize = 0;
    while (steps < w.layers.len) : (steps += 1) {
        if (w.layers[l] != null) return @intCast(l);
        l = (l + 1) % w.layers.len;
    }
    return null;
}

const MULTI_LANE_WINDOW_NS: u64 = 250_000_000;

pub fn isMultiLaneActive(w: anytype) bool {
    const ts = w.last_multi_mb_ns.load(.acquire);
    return ts > 0 and (nowNs() -| ts) <= MULTI_LANE_WINDOW_NS;
}

/// Adaptive H2 spin-wait budget: full budget on fast single-lane hops, 0 under
/// concurrent multi-lane ping-pong or slow large-payload GPU buckets (> spin_wait_us + 200 us)
/// to avoid CPU/driver contention during high-concurrency waves.
pub fn effectiveSpinWaitUs(w: anytype, n_rows: u32) u32 {
    if (w.spin_wait_us == 0) return 0;
    if (w.isMultiLaneActive()) return 0;
    const hw_us = w.last_hw_gpu_us[gpuBucket(n_rows)].load(.acquire);
    if (hw_us > w.spin_wait_us + 200) return 0;
    return w.spin_wait_us;
}

/// Adaptive H2 spin-recv budget: full budget on fast single-lane hops, 0 under
/// concurrent multi-lane ping-pong or slow GPU buckets so MSG_DONTWAIT polling never
/// contends with sibling socket threads moving large payloads.
pub fn effectiveSpinRecvUs(w: anytype) u32 {
    if (w.spin_recv_us == 0) return 0;
    if (w.isMultiLaneActive()) return 0;
    const last_rows = w.last_decode_rows_global.load(.acquire);
    const hw_us = w.last_hw_gpu_us[gpuBucket(last_rows)].load(.acquire);
    if (w.spin_wait_us > 0 and hw_us > w.spin_wait_us + 200) return 0;
    return w.spin_recv_us;
}

pub fn normalizedPrearm(w: anytype, rows: u32) bool {
    return w.prearm_enabled and !w.dual_queue and !w.dual_10gbe_striped and
        w.fp4_mode == .mxfp4 and w.dims.no_gate and w.dims.expert_output_rms_norm and
        w.ptrs_dec_ds_pipes != null and rows >= 1 and rows <= 4 and rows < w.ptrs_grp_min_rows;
}

/// Live callers hold the replying arena. Never wait for the sibling
/// arena. An idle sibling is eligible only if it submitted the earlier
/// of two consecutive commands and the order predicts that lane next.
pub fn prepareDecode(w: anytype, from_layer: u32, from_lane: u32, from_rows: u32, comptime origin: enum { rehearsal, reply }) void {
    if (!w.prearm_enabled or from_rows == 0 or from_rows > MAX_DECODE_ROWS) return;
    const ergo = w.normalizedPrearm(from_rows);
    if (!ergo and (w.ep.world > 1 or w.dims.expert_output_rms_norm or
        (!w.dual_queue and w.isMultiLaneActive()))) return;
    if (from_rows > 4 and w.spin_wait_us > 0 and w.last_hw_gpu_us[gpuBucket(from_rows)].load(.acquire) > w.spin_wait_us + 200) return;
    const qi = w.queueIdx(from_lane);
    const sibling = (from_lane & 1) ^ 1;
    const sibling_free = origin == .reply and ergo and w.mb_mu[sibling].tryLock();
    defer if (sibling_free) w.mb_mu[sibling].unlock(w.io);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    w.submit_mu[qi].lockUncancelable(w.io);
    defer w.submit_mu[qi].unlock(w.io);
    if (w.armed[qi].active) return;
    const reply = common_hop.DecodeOrder.Step{ .lane = from_lane & 1, .layer = from_layer, .rows = from_rows };
    const target = if (ergo and origin == .reply)
        w.normalized_order.predict(reply, sibling_free) orelse return
    else
        reply;
    const mb = target.lane;
    const n_rows = target.rows;
    const layer_id = target.layer;
    if (ergo and origin == .reply and !w.normalized_rehearsed[mb]) return;
    const next_l = w.nextRemoteLayer(layer_id) orelse return;
    const layer = &(w.layers[next_l] orelse return);
    if (layer.is_mxfp8) return;
    if (ergo and (next_l <= layer_id or layer.ptrs == null)) return;
    const ar = &w.decode_arenas[mb & 1];

    // The submit lock serializes gates. The arena lock (held by the
    // caller through GPU completion) serializes argument buffer reuse.
    const ctrl_buf = w.prearm_ctrl_buf[if (ergo) mb & 1 else qi];
    const gargs_off: usize = @offsetOf(PrearmCtrl, "gargs");
    const fargs_off: usize = @offsetOf(PrearmCtrl, "fargs");
    const ind_gu_off: usize = @offsetOf(PrearmCtrl, "ind_gu");
    const ind_dc_off: usize = @offsetOf(PrearmCtrl, "ind_dc");
    const ind_comb_off: usize = @offsetOf(PrearmCtrl, "ind_comb");

    if (layer.ptrs) |ptrs_buf| {
        const use_grouped = n_rows >= w.ptrs_grp_min_rows;
        const cmd = w.queues[qi].commandBuffer();
        const tick = w.gate_tick[qi] + 1;
        w.gate_tick[qi] = tick;
        cmd.waitFor(w.gate_ev[qi], tick);
        const e = cmd.compute(.serial);
        if (ar.timer) |t| t.stamp(e, 0);
        ex.use(e, layer.backing());
        if (use_grouped) {
            e.setPipeline(w.ptrs_grp_gu_pipe);
            e.setBuffer(ar.x.buf, ar.x.off, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
            e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
            e.setBuffer(ar.act.buf, ar.act.off, 4);
            e.setBuffer(ctrl_buf, gargs_off, 5);
            e.dispatchIndirect(ctrl_buf, ind_gu_off, mtl.Size.of(128, 1, 1));

            e.setPipeline(w.ptrs_grp_dn_pipe);
            e.setBuffer(ar.act.buf, ar.act.off, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(ar.grp_tiles.buf, ar.grp_tiles.off, 2);
            e.setBuffer(ar.grp_slots.buf, ar.grp_slots.off, 3);
            e.setBuffer(ar.eout.buf, ar.eout.off, 4);
            e.setBuffer(ctrl_buf, gargs_off, 5);
            e.dispatchIndirect(ctrl_buf, ind_dc_off, mtl.Size.of(128, 1, 1));

            e.setPipeline(w.grp_comb_pipe);
            e.setBuffer(ar.eout.buf, ar.eout.off, 0);
            e.setBuffer(ar.ids.buf, ar.ids.off, 1);
            e.setBuffer(ar.wts.buf, ar.wts.off, 2);
            e.setBuffer(ar.y.buf, ar.y.off, 3);
            e.setBuffer(ctrl_buf, fargs_off, 4);
            e.dispatchIndirect(ctrl_buf, ind_comb_off, mtl.Size.of(256, 1, 1));

            if (ar.timer) |t| t.stamp(e, 1);
            e.end();
            cmd.commit();
            w.armed[qi] = .{
                .active = true,
                .path = .ptrs_grouped,
                .layer_id = next_l,
                .mb = mb & 1,
                .armed_at_ns = nowNs(),
                .gate_tick = tick,
                .cmd = cmd,
            };
            w.setQueueArmed(qi, true);
        } else {
            const npairs: u32 = n_rows * w.dims.topk;
            const gu = w.ptrs_dec_gu_pipes.select(n_rows);
            const dc = w.ptrs_dec_dc_pipes.select(n_rows);
            const gu_l = pso_spec.gateUpDecodeLaunch(w.fp4_mode.codecSpec(), gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, w.dims.inter, npairs);
            const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);

            e.setPipeline(gu.pipe);
            e.setBuffer(ar.x.buf, ar.x.off, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(ar.ids.buf, ar.ids.off, 2);
            e.setBuffer(ar.act.buf, ar.act.off, 3);
            e.setBuffer(ctrl_buf, gargs_off, 4);
            if (gu_l.tg_mem_bytes > 0) e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
            e.dispatchIndirect(ctrl_buf, ind_gu_off, mtl.Size.of(gu_l.tg_threads, 1, 1));

            if (ergo) {
                const partial = w.ep.world > 1;
                const ds = w.ptrs_dec_ds_pipes.?.select(n_rows);
                const ds_l = pso_spec.gateUpDecodeLaunch(.mxfp4, ds.cfg.sg_per_tg, ds.cfg.rps, ds.cfg.stage_x, w.dims.hidden, npairs);
                e.setPipeline(ds.pipe);
                e.setBuffer(ar.act.buf, ar.act.off, 0);
                e.setBuffer(ptrs_buf, 0, 1);
                e.setBuffer(ar.ids.buf, ar.ids.off, 2);
                e.setBuffer(ar.eout.buf, ar.eout.off, 3);
                e.setBuffer(ctrl_buf, gargs_off, 4);
                if (ds_l.tg_mem_bytes > 0) e.setThreadgroupMemory(ds_l.tg_mem_bytes, 0);
                e.dispatchIndirect(ctrl_buf, ind_dc_off, mtl.Size.of(ds_l.tg_threads, 1, 1));
                w.encodeCombine(e, layer, ar.eout, ar.slot_rstd, ar.ids, ar.wts, if (partial) ar.y_f32 else ar.y, std.mem.zeroes(FusedArgs), n_rows, partial, ctrl_buf);
                if (ar.timer) |t| t.stamp(e, 1);
                e.end();
                cmd.commit();
                w.armed[qi] = .{
                    .active = true,
                    .path = .ptrs_normalized,
                    .ergo = .{
                        .rows = n_rows,
                        .partial = partial,
                        .up = gu_l.grid_x,
                        .down = ds_l.grid_x,
                        .slots = npairs,
                        .combine = (w.dims.hidden + 255) / 256,
                    },
                    .layer_id = next_l,
                    .mb = mb & 1,
                    .armed_at_ns = nowNs(),
                    .gate_tick = tick,
                    .cmd = cmd,
                };
                w.setQueueArmed(qi, true);
                return;
            }

            e.setPipeline(dc.pipe);
            e.setBuffer(ar.act.buf, ar.act.off, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(ar.ids.buf, ar.ids.off, 2);
            e.setBuffer(ar.wts.buf, ar.wts.off, 3);
            e.setBuffer(ar.y.buf, ar.y.off, 4);
            e.setBuffer(ctrl_buf, gargs_off, 5);
            if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
            e.dispatchIndirect(ctrl_buf, ind_dc_off, mtl.Size.of(dc_l.tg_threads, 1, 1));

            if (ar.timer) |t| t.stamp(e, 1);
            e.end();
            cmd.commit();
            w.armed[qi] = .{
                .active = true,
                .path = .ptrs_direct,
                .layer_id = next_l,
                .mb = mb & 1,
                .gu_pipe_id = @intFromPtr(gu.pipe.id),
                .dc_pipe_id = @intFromPtr(dc.pipe.id),
                .gu_tg_mem = gu_l.tg_mem_bytes,
                .dc_tg_mem = dc_l.tg_mem_bytes,
                .gu_tg_threads = gu_l.tg_threads,
                .dc_tg_threads = dc_l.tg_threads,
                .armed_at_ns = nowNs(),
                .gate_tick = tick,
                .cmd = cmd,
            };
            w.setQueueArmed(qi, true);
        }
        return;
    }

    if (w.tuned_decode and !(w.xmma_decode and n_rows >= w.nax_min_rows)) {
        if (layer.contig) |contig| {
            const gu = w.tuned_gu_pipes.select(n_rows);
            const dc = w.tuned_dc_pipes.select(n_rows);
            const gu_l = pso_spec.gateUpDecodeLaunch(w.fp4_mode.codecSpec(), gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, w.dims.inter, n_rows * w.dims.topk);
            const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, w.dims.hidden, w.dims.topk, n_rows);

            const cmd = w.queues[qi].commandBuffer();
            const tick = w.gate_tick[qi] + 1;
            w.gate_tick[qi] = tick;
            cmd.waitFor(w.gate_ev[qi], tick);
            const e = cmd.compute(.serial);
            if (ar.timer) |t| t.stamp(e, 0);
            ex.use(e, layer.backing());

            e.setPipeline(gu.pipe);
            e.setBuffer(ar.x.buf, ar.x.off, 0);
            e.setBuffer(contig.wg_buf, contig.wg_off, 1);
            e.setBuffer(contig.sg_buf, contig.sg_off, 2);
            e.setBuffer(contig.wu_buf, contig.wu_off, 3);
            e.setBuffer(contig.su_buf, contig.su_off, 4);
            e.setBuffer(ar.ids.buf, ar.ids.off, 5);
            e.setBuffer(ar.act.buf, ar.act.off, 6);
            e.setBuffer(ctrl_buf, fargs_off, 7);
            if (gu_l.tg_mem_bytes > 0) e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
            e.dispatchIndirect(ctrl_buf, ind_gu_off, mtl.Size.of(gu_l.tg_threads, 1, 1));

            e.setPipeline(dc.pipe);
            e.setBuffer(ar.act.buf, ar.act.off, 0);
            e.setBuffer(contig.wd_buf, contig.wd_off, 1);
            e.setBuffer(contig.sd_buf, contig.sd_off, 2);
            e.setBuffer(ar.ids.buf, ar.ids.off, 3);
            e.setBuffer(ar.wts.buf, ar.wts.off, 4);
            e.setBuffer(ar.y.buf, ar.y.off, 5);
            e.setBuffer(ctrl_buf, fargs_off, 6);
            if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
            e.dispatchIndirect(ctrl_buf, ind_dc_off, mtl.Size.of(dc_l.tg_threads, 1, 1));

            if (ar.timer) |t| t.stamp(e, 1);
            e.end();
            cmd.commit();
            w.armed[qi] = .{
                .active = true,
                .path = .tuned,
                .layer_id = next_l,
                .mb = mb & 1,
                .gu_pipe_id = @intFromPtr(gu.pipe.id),
                .dc_pipe_id = @intFromPtr(dc.pipe.id),
                .gu_tg_mem = gu_l.tg_mem_bytes,
                .dc_tg_mem = dc_l.tg_mem_bytes,
                .gu_tg_threads = gu_l.tg_threads,
                .dc_tg_threads = dc_l.tg_threads,
                .armed_at_ns = nowNs(),
                .gate_tick = tick,
                .cmd = cmd,
            };
            w.setQueueArmed(qi, true);
        }
    }
}
