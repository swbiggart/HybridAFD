// SPDX-License-Identifier: Apache-2.0
//! EP=2 Rank-1 Peer Lane Worker & Startup RDMA/TCP Echo Probe.
const std = @import("std");
const wire_safety = @import("../wire_safety.zig");
const ep_rdma = @import("../ep_rdma.zig");
const common_stats = @import("../common/stats.zig");
const arenas = @import("arenas.zig");
const net_io = @import("net_io.zig");

const nowNs = common_stats.nowNs;
const elapsedUsU32 = net_io.elapsedUsU32;
const MAX_DECODE_ROWS = arenas.MAX_DECODE_ROWS;
const MAX_PREFILL_ROWS = arenas.MAX_PREFILL_ROWS;
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

pub fn runEpPeerLane(w: anytype, lane: u32) void {
    _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const fab = w.ep_fab orelse return;
    defer if (w.normalizedPrearm(1)) w.disarmAll();
    const is_pf_capable = (lane == ep_rdma.LANE_PREFILL) or (w.rdma_lanes < 3 and lane == ep_rdma.LANE_DEC0);
    const max_rows: usize = if (is_pf_capable) MAX_PREFILL_ROWS else MAX_DECODE_ROWS;
    const max_bytes: usize = @sizeOf(ep_rdma.EpReqHdr) +
        max_rows * @as(usize, w.dims.topk) * 8 +
        max_rows * @as(usize, w.dims.hidden) * 2;
    const rx_buf = w.a.alloc(u8, max_bytes) catch {
        std.log.err("afd_moe_worker: EP peer lane {d} alloc failed ({d}B)", .{ lane, max_bytes });
        w.ep_peer_fatal.store(true, .release);
        w.stop.store(true, .release);
        fab.markDead();
        return;
    };
    defer w.a.free(rx_buf);

    std.log.info("afd_moe_worker: EP=2 peer lane {d} ({s}) serving E=[{d}..{d}) (max_rows={d})", .{
        lane,
        fab.transportName(),
        w.ep.first,
        w.ep.last,
        max_rows,
    });

    while (!w.stop.load(.acquire)) {
        const rx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = rx_buf.ptr, .len = rx_buf.len }};
        var got_bytes: u32 = 0;
        const rc = fab.recvIov(lane, &rx_iovs, &got_bytes, true);
        if (rc == 1) {
            std.log.info("afd_moe_worker: EP=2 peer lane {d} detected Rank 0 disconnect; shutting down", .{lane});
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }
        if (rc < 0) {
            std.log.err("afd_moe_worker: EP=2 peer lane {d} recvIov ({s}) error rc={d}", .{ lane, fab.transportName(), rc });
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }
        if (got_bytes < @sizeOf(ep_rdma.EpReqHdr)) {
            std.log.err("afd_moe_worker: EP=2 peer lane {d} truncated req ({d}B)", .{ lane, got_bytes });
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }

        const wall_t0 = nowNs();
        _ = w.active_rpcs.fetchAdd(1, .acq_rel);
        defer {
            w.last_rpc_ns.store(nowNs(), .release);
            _ = w.active_rpcs.fetchSub(1, .acq_rel);
        }

        const req = std.mem.bytesToValue(ep_rdma.EpReqHdr, rx_buf[0..@sizeOf(ep_rdma.EpReqHdr)]);
        if (req.magic != ep_rdma.EP_WIRE_MAGIC) {
            std.log.err("afd_moe_worker: EP=2 peer bad magic 0x{x}", .{req.magic});
            w.ep_peer_fatal.store(true, .release);
            w.stop.store(true, .release);
            fab.markDead();
            break;
        }

        // Quick EP=2 startup echo probe from Rank 0 (for WORKER_INFO ep_peer_rtt_p50_us / ep_peer_bw_GB_s)
        if (req.op == ep_rdma.EP_OP_ECHO_PROBE) {
            const payload_len: usize = @as(usize, got_bytes) - @sizeOf(ep_rdma.EpReqHdr);
            var echo_resp: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = 0,
                .flags = ep_rdma.EP_RESP_FLAG_NONE,
                .peer_gpu_us = 0,
                .peer_wall_us = elapsedUsU32(wall_t0),
            };
            const send_rc = if (payload_len > 0) blk: {
                const tx_echo = [2]ep_rdma.Tb5Iov{
                    .{ .base = &echo_resp, .len = @sizeOf(ep_rdma.EpRespHdr) },
                    .{ .base = rx_buf.ptr + @sizeOf(ep_rdma.EpReqHdr), .len = payload_len },
                };
                break :blk fab.sendIov(lane, &tx_echo);
            } else blk: {
                const tx_echo = [1]ep_rdma.Tb5Iov{.{ .base = &echo_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                break :blk fab.sendIov(lane, &tx_echo);
            };
            if (send_rc != 0) {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            continue;
        }

        const layer_id: u32 = req.layer_id;
        const n_rows: u32 = req.n_rows;
        const wts_prescaled = (req.flags & ep_rdma.EP_REQ_FLAG_WTS_PRESCALED) != 0;
        const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
        const ids_b: usize = n_pairs * 4;
        const wts_b: usize = ids_b;
        const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
        const x_b: usize = total_elems * 2;
        const expected_b: usize = @sizeOf(ep_rdma.EpReqHdr) + ids_b + wts_b + x_b;

        // Enforce per-op row caps strictly (never allow > MAX_DECODE_ROWS into the 128-row decode arena)
        // and immediately reply status=2 on unknown op instead of stalling Rank 0 until timeout.
        const op_max_rows: usize = switch (req.op) {
            ep_rdma.EP_OP_MOE_DECODE => MAX_DECODE_ROWS,
            ep_rdma.EP_OP_MOE_PREFILL => if (is_pf_capable) MAX_PREFILL_ROWS else 0,
            else => 0,
        };

        if (op_max_rows == 0 or n_rows == 0 or n_rows > op_max_rows or layer_id >= w.layers.len or w.layers[layer_id] == null or got_bytes != expected_b) {
            std.log.warn("afd_moe_worker: EP=2 peer lane {d} rejected invalid req op={d} layer={d} rows={d} (max={d}) bytes={d}!=exp {d}", .{
                lane,
                req.op,
                layer_id,
                n_rows,
                op_max_rows,
                got_bytes,
                expected_b,
            });
            var err_resp: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = 2,
                .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = 0,
                .peer_wall_us = elapsedUsU32(wall_t0),
            };
            const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
            if (fab.sendIov(lane, &tx_err) != 0) {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            continue;
        }

        const off_ids = @sizeOf(ep_rdma.EpReqHdr);
        const off_wts = off_ids + ids_b;
        const off_x = off_wts + wts_b;

        if (req.op == ep_rdma.EP_OP_MOE_DECODE) {
            const mb: u32 = lane & 1;
            w.mb_mu[mb].lockUncancelable(w.io);
            defer w.mb_mu[mb].unlock(w.io);
            const ar = &w.decode_arenas[mb];
            const base = ar.buf.contents();
            @memcpy(base[ar.ids.off .. ar.ids.off + ids_b], rx_buf[off_ids .. off_ids + ids_b]);
            @memcpy(base[ar.wts.off .. ar.wts.off + wts_b], rx_buf[off_wts .. off_wts + wts_b]);
            @memcpy(base[ar.x.off .. ar.x.off + x_b], rx_buf[off_x .. off_x + x_b]);
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
            wire_safety.validateExpertIds(ids_ptr, n_pairs, w.dims.experts) catch {
                var err_resp: ep_rdma.EpRespHdr = .{ .seq_id = req.seq_id, .status = 2, .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO, .peer_gpu_us = 0, .peer_wall_us = elapsedUsU32(wall_t0) };
                const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                _ = fab.sendIov(lane, &tx_err);
                continue;
            };

            const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
            const before_metal = w.device.allocated();
            var gpu_us: u32 = 0;
            var status: u32 = 0;
            if (has_local) {
                gpu_us = w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, true) catch |err| blk: {
                    std.log.err("afd_moe_worker: EP peer decode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                    status = 3;
                    break :blk 0;
                };
            }
            const wall_us: u32 = elapsedUsU32(wall_t0);
            var resp_hdr: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = status,
                .flags = if (has_local and status == 0) ep_rdma.EP_RESP_FLAG_NONE else ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = gpu_us,
                .peer_wall_us = wall_us,
            };
            const send_rc = if (has_local and status == 0) blk: {
                const tx_iovs = [2]ep_rdma.Tb5Iov{
                    .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
                    .{ .base = base + ar.y_f32.off, .len = total_elems * 4 },
                };
                break :blk fab.sendIov(lane, &tx_iovs);
            } else blk: {
                const tx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                break :blk fab.sendIov(lane, &tx_iovs);
            };
            if (send_rc != 0) {
                std.log.err("afd_moe_worker: EP peer lane {d} send resp failed rc={d}", .{ lane, send_rc });
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            if (status == 0) w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            };
            if (status != 0 or !has_local) w.skipNormalizedLane(mb);
            if (status == 0 and has_local and w.normalizedPrearm(n_rows)) w.prepareDecode(layer_id, mb, n_rows, .reply);
        } else if (req.op == ep_rdma.EP_OP_MOE_PREFILL) {
            w.prefill_mu.lockUncancelable(w.io);
            defer w.prefill_mu.unlock(w.io);
            const pa = &w.prefill_arena;
            const base = pa.buf.contents();
            const bk: usize = 0;
            @memcpy(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], rx_buf[off_ids .. off_ids + ids_b]);
            @memcpy(base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf[off_wts .. off_wts + wts_b]);
            @memcpy(base[pa.x[bk].off .. pa.x[bk].off + x_b], rx_buf[off_x .. off_x + x_b]);
            const ids_ptr: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
            wire_safety.validateExpertIds(ids_ptr, n_pairs, w.dims.experts) catch {
                var err_resp: ep_rdma.EpRespHdr = .{ .seq_id = req.seq_id, .status = 2, .flags = ep_rdma.EP_RESP_FLAG_ALL_ZERO, .peer_gpu_us = 0, .peer_wall_us = elapsedUsU32(wall_t0) };
                const tx_err = [1]ep_rdma.Tb5Iov{.{ .base = &err_resp, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                _ = fab.sendIov(lane, &tx_err);
                continue;
            };

            const has_local = ep_rdma.hasOwnedExpert(ids_ptr, n_pairs, w.ep.first, w.ep.last);
            const before_metal = w.device.allocated();
            var gpu_us: u32 = 0;
            var status: u32 = 0;
            if (has_local) {
                gpu_us = w.execPrefillLocal(layer_id, bk, n_rows, false, wts_prescaled, true) catch |err| blk: {
                    std.log.err("afd_moe_worker: EP peer prefill L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                    status = 3;
                    break :blk 0;
                };
            }
            const wall_us: u32 = elapsedUsU32(wall_t0);
            var resp_hdr: ep_rdma.EpRespHdr = .{
                .seq_id = req.seq_id,
                .status = status,
                .flags = if (has_local and status == 0) ep_rdma.EP_RESP_FLAG_NONE else ep_rdma.EP_RESP_FLAG_ALL_ZERO,
                .peer_gpu_us = gpu_us,
                .peer_wall_us = wall_us,
            };
            const send_rc = if (has_local and status == 0) blk: {
                const tx_iovs = [2]ep_rdma.Tb5Iov{
                    .{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) },
                    .{ .base = base + pa.y_f32[bk].off, .len = total_elems * 4 },
                };
                break :blk fab.sendIov(lane, &tx_iovs);
            } else blk: {
                const tx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = &resp_hdr, .len = @sizeOf(ep_rdma.EpRespHdr) }};
                break :blk fab.sendIov(lane, &tx_iovs);
            };
            if (send_rc != 0) {
                std.log.err("afd_moe_worker: EP peer prefill lane {d} send resp failed rc={d}", .{ lane, send_rc });
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            }
            if (status == 0) w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch {
                w.ep_peer_fatal.store(true, .release);
                w.stop.store(true, .release);
                fab.markDead();
                break;
            };
        }
    }
}

/// Quick 10-iteration EP=2 Rank 0 -> Rank 1 echo probe over TB5 RDMA / TCP fabric
/// to populate `ep_peer_rtt_p50_us` and `ep_peer_bw_GB_s` in `AFD_OP_WORKER_INFO`.
pub fn runEpStartupEchoProbe(w: anytype) void {
    const fab = w.ep_fab orelse return;
    const lane: u32 = ep_rdma.LANE_DEC0;
    const rtt_bytes: usize = 4096;
    const bw_bytes: usize = 65536;
    const buf = w.a.alloc(u8, bw_bytes) catch return;
    defer w.a.free(buf);
    @memset(buf, 0x5A);
    const rx = w.a.alloc(u8, @sizeOf(ep_rdma.EpRespHdr) + bw_bytes) catch return;
    defer w.a.free(rx);

    var rtts: [10]f64 = undefined;
    for (0..10) |i| {
        const seq = w.ep_seq.fetchAdd(1, .acq_rel);
        var req: ep_rdma.EpReqHdr = .{
            .seq_id = seq,
            .op = ep_rdma.EP_OP_ECHO_PROBE,
            .flags = 0,
            .layer_id = 0,
            .mb_id = 0,
            .n_rows = 0,
        };
        const tx_iovs = [2]ep_rdma.Tb5Iov{
            .{ .base = &req, .len = @sizeOf(ep_rdma.EpReqHdr) },
            .{ .base = buf.ptr, .len = rtt_bytes },
        };
        const rx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = rx.ptr, .len = @sizeOf(ep_rdma.EpRespHdr) + rtt_bytes }};
        const t0 = nowNs();
        if (fab.sendIov(lane, &tx_iovs) != 0) return;
        var got: u32 = 0;
        if (fab.recvIov(lane, &rx_iovs, &got, false) != 0) return;
        const dt_ns = nowNs() -| t0;
        if (got != @sizeOf(ep_rdma.EpRespHdr) + rtt_bytes) return;
        rtts[i] = @as(f64, @floatFromInt(dt_ns)) / 1000.0;
    }
    std.mem.sort(f64, &rtts, {}, std.sort.asc(f64));
    const p50_us = 0.5 * (rtts[4] + rtts[5]);

    const t_bw0 = nowNs();
    for (0..10) |_| {
        const seq = w.ep_seq.fetchAdd(1, .acq_rel);
        var req: ep_rdma.EpReqHdr = .{
            .seq_id = seq,
            .op = ep_rdma.EP_OP_ECHO_PROBE,
            .flags = 0,
            .layer_id = 0,
            .mb_id = 0,
            .n_rows = 0,
        };
        const tx_iovs = [2]ep_rdma.Tb5Iov{
            .{ .base = &req, .len = @sizeOf(ep_rdma.EpReqHdr) },
            .{ .base = buf.ptr, .len = bw_bytes },
        };
        const rx_iovs = [1]ep_rdma.Tb5Iov{.{ .base = rx.ptr, .len = @sizeOf(ep_rdma.EpRespHdr) + bw_bytes }};
        if (fab.sendIov(lane, &tx_iovs) != 0) return;
        var got: u32 = 0;
        if (fab.recvIov(lane, &rx_iovs, &got, false) != 0) return;
        if (got != @sizeOf(ep_rdma.EpRespHdr) + bw_bytes) return;
    }
    const bw_ns = nowNs() -| t_bw0;
    const bw_gb_s: f64 = if (bw_ns > 0)
        (@as(f64, @floatFromInt(10 * 2 * bw_bytes)) / @as(f64, @floatFromInt(bw_ns)))
    else
        0.0;

    w.ep_peer_rtt_p50_us = p50_us;
    w.ep_peer_bw_GB_s = bw_gb_s;
    std.log.info("afd_moe_worker: EP=2 peer echo probe OK ({s}: rtt_p50={d:.1} us, bw={d:.3} GB/s)", .{
        w.ep_transport_name,
        p50_us,
        bw_gb_s,
    });
}
