// SPDX-License-Identifier: Apache-2.0
//! TCP Connection Dispatch & Accept Loop for `afd_moe_worker`.
const std = @import("std");
const wire_safety = @import("../wire_safety.zig");
const ep_rdma = @import("../ep_rdma.zig");
const expert_contract = @import("expert_contract");
const common_wire = @import("../common/wire.zig");
const common_stats = @import("../common/stats.zig");
const common_hop = @import("../common/hop_opt.zig");
const arenas = @import("arenas.zig");
const net_io = @import("net_io.zig");

const WireHdr = common_wire.WireHdr;
const HelloResp = common_wire.HelloResp;
const HealthResp = common_wire.HealthResp;
const Afd3HealthResp = common_wire.Afd3HealthResp;
const ModelInfoResp = common_wire.ModelInfoResp;
const MoeReqMeta = common_wire.MoeReqMeta;
const MoeRespMeta = common_wire.MoeRespMeta;
const nowNs = common_stats.nowNs;

const AFD_WIRE_MAGIC = common_wire.AFD_WIRE_MAGIC;
const AFD3_WIRE_MAGIC = common_wire.AFD3_WIRE_MAGIC;
const AFD_STATUS_OK = common_wire.AFD_STATUS_OK;
const AFD_STATUS_UNAUTHORIZED = common_wire.AFD_STATUS_UNAUTHORIZED;
const AFD_FLAG_ZSTD_SHUFFLE = common_wire.AFD_FLAG_ZSTD_SHUFFLE;
const AFD_FLAG_PREFILL = common_wire.AFD_FLAG_PREFILL;
const AFD_FLAG_ZLIB_SHUFFLE = common_wire.AFD_FLAG_ZLIB_SHUFFLE;
const AFD_FLAG_FP8_WIRE = common_wire.AFD_FLAG_FP8_WIRE;
const AFD_FLAG_WTS_PRESCALED = common_wire.AFD_FLAG_WTS_PRESCALED;
const AFD_FLAG_DUAL_STRIPED = common_wire.AFD_FLAG_DUAL_STRIPED;
const AFD_FLAG_PARTIAL_ALL_ZERO = common_wire.AFD_FLAG_PARTIAL_ALL_ZERO;
const AFD_FP8_WIRE_MIN_ROWS = common_wire.AFD_FP8_WIRE_MIN_ROWS;
const AFD_HELLO_MAX_TOKEN_LEN = common_wire.AFD_HELLO_MAX_TOKEN_LEN;
const AFD_MAX_CTRL_PAYLOAD = common_wire.AFD_MAX_CTRL_PAYLOAD;
const AFD_CAP_AUTH_REQUIRED = common_wire.AFD_CAP_AUTH_REQUIRED;
const AFD_CAP_BENCH_PROBE = common_wire.AFD_CAP_BENCH_PROBE;
const SO_NOSIGPIPE = common_wire.SO_NOSIGPIPE;

const MAX_DECODE_ROWS = arenas.MAX_DECODE_ROWS;
const MAX_PREFILL_ROWS = arenas.MAX_PREFILL_ROWS;
const MAX_CONCURRENT_CONNS: u32 = net_io.MAX_CONCURRENT_CONNS;
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

const constantTimeTokenEql = net_io.constantTimeTokenEql;
const elapsedUsU32 = net_io.elapsedUsU32;
const sendAll = net_io.sendAll;
const writev3All = net_io.writev3All;
const writev4All = net_io.writev4All;
const recvAll = net_io.recvAll;
const readv3All = net_io.readv3All;
const recvAllDeadline = net_io.recvAllDeadline;
const recvHdrIdleAware = net_io.recvHdrIdleAware;
const drainExactReader = net_io.drainExactReader;
const handleBenchProbeOp = net_io.handleBenchProbeOp;
const handleTuningDigestOp = net_io.handleTuningDigestOp;

extern "c" fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) c_int;

pub fn handleTcpConn(w: anytype, fd: c_int) void {
    defer {
        w.disarmAll();
        _ = std.c.close(fd);
        _ = w.active_conns.fetchSub(1, .acq_rel);
    }
    // H6: elevate RPC thread QoS to USER_INTERACTIVE to prevent macOS P-core scheduling jitter
    _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    var one: c_int = 1;
    _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
    var bsz: c_int = 8 * 1024 * 1024;
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int));
    var tv_auth: std.c.timeval = .{ .sec = 2, .usec = 0 };
    var tv_io: std.c.timeval = .{ .sec = 30, .usec = 0 };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_auth, @sizeOf(std.c.timeval));
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv_io, @sizeOf(std.c.timeval));

    var rx_buf: std.ArrayList(u8) = .empty;
    defer rx_buf.deinit(w.a);
    var tx_comp: std.ArrayList(u8) = .empty;
    defer tx_comp.deinit(w.a);
    // Per-connection host staging for prefill so TCP recv+zstd & zlib+send overlap across sockets!
    var pf_ids_stage: std.ArrayList(u8) = .empty;
    defer pf_ids_stage.deinit(w.a);
    var pf_wts_stage: std.ArrayList(u8) = .empty;
    defer pf_wts_stage.deinit(w.a);
    var pf_x_stage: std.ArrayList(u8) = .empty;
    defer pf_x_stage.deinit(w.a);
    var pf_y_stage: std.ArrayList(u8) = .empty;
    defer pf_y_stage.deinit(w.a);

    var authed: bool = (w.auth_token == null);
    const auth_deadline_ns: ?u64 = if (authed) null else (nowNs() + 3 * std.time.ns_per_s);
    if (authed) {
        _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
    }
    var reader = common_hop.ConnReader.init(fd);

    while (!w.stop.load(.acquire)) {
        var hdr: WireHdr = undefined;
        const t_hdr0 = nowNs();
        reader.recvHdrAdaptive(
            std.mem.asBytes(&hdr),
            authed,
            auth_deadline_ns,
            &w.stop,
            w.last_rpc_ns.load(.acquire),
            w.effectiveSpinRecvUs(),
            w.spin_recv_window_ns,
            &w.hop_stats,
            w,
        ) catch break;
        const t_hdr1 = nowNs();
        if (hdr.magic != AFD_WIRE_MAGIC and hdr.magic != AFD3_WIRE_MAGIC) {
            std.log.err("afd_moe_worker: bad wire magic 0x{x}", .{hdr.magic});
            break;
        }
        const reply_magic = hdr.magic;

        if (hdr.op == common_wire.AFD_OP_HELLO) {
            if (hdr.payload_len > AFD_HELLO_MAX_TOKEN_LEN) {
                std.log.err("afd_moe_worker: common_wire.AFD_OP_HELLO token too long ({d}B)", .{hdr.payload_len});
                break;
            }
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                reader.recvExactDeadline(rx_buf.items[0..hdr.payload_len], if (authed) null else auth_deadline_ns) catch break;
            }
            const got_tok = if (hdr.payload_len > 0) rx_buf.items[0..hdr.payload_len] else "";
            const ok = if (w.auth_token) |exp| constantTimeTokenEql(exp, got_tok) else true;
            const resp: HelloResp = .{
                .status = if (ok) AFD_STATUS_OK else AFD_STATUS_UNAUTHORIZED,
                .wire_version = common_wire.AFD_PROTO_VERSION,
            };
            const rh: WireHdr = .{
                .magic = reply_magic,
                .op = common_wire.AFD_OP_HELLO,
                .flags = 0,
                .seq_id = hdr.seq_id,
                .payload_len = @sizeOf(HelloResp),
            };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&resp)) catch break;
            if (!ok) {
                std.log.warn("afd_moe_worker: rejected client with invalid common_wire.AFD_OP_HELLO token", .{});
                break;
            }
            authed = true;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv_io, @sizeOf(std.c.timeval));
            continue;
        }

        if (!authed) {
            std.log.warn("afd_moe_worker: rejected unauthenticated op={d} before common_wire.AFD_OP_HELLO", .{hdr.op});
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
            sendAll(fd, std.mem.asBytes(&rh)) catch {};
            break;
        }

        if (hdr.op == common_wire.AFD_OP_HEALTH) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                _ = reader.recvExact(rx_buf.items[0..hdr.payload_len]) catch break;
            }
            if (reply_magic == AFD3_WIRE_MAGIC) {
                const resp3 = w.buildAfd3Health();
                const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_HEALTH, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(Afd3HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp3)) catch break;
            } else {
                const resp = w.buildHealth();
                const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_HEALTH, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp)) catch break;
            }
        } else if (hdr.op == common_wire.AFD_OP_PING) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                _ = reader.recvExact(rx_buf.items[0..hdr.payload_len]) catch break;
            }
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_PING, .flags = 0, .seq_id = hdr.seq_id, .payload_len = hdr.payload_len };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            if (hdr.payload_len > 0) sendAll(fd, rx_buf.items[0..hdr.payload_len]) catch break;
        } else if (hdr.op == common_wire.AFD_OP_RESET_STATS) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                _ = reader.recvExact(rx_buf.items[0..hdr.payload_len]) catch break;
            }
            w.resetStats();
            if (reply_magic == AFD3_WIRE_MAGIC) {
                const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_RESET_STATS, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
            } else {
                const resp = w.buildHealth();
                const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_RESET_STATS, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(HealthResp) };
                sendAll(fd, std.mem.asBytes(&rh)) catch break;
                sendAll(fd, std.mem.asBytes(&resp)) catch break;
            }
        } else if (hdr.op == common_wire.AFD_OP_MODEL_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                _ = reader.recvExact(rx_buf.items[0..hdr.payload_len]) catch break;
            }
            var info = w.buildModelInfo();
            if (w.auth_token != null) info.cap_flags |= AFD_CAP_AUTH_REQUIRED | AFD_CAP_BENCH_PROBE;
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_MODEL_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(ModelInfoResp) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, std.mem.asBytes(&info)) catch break;
        } else if (hdr.op == common_wire.AFD_OP_EXPERT_CONTRACT) {
            if (hdr.payload_len != 0 or hdr.flags != 0 or reply_magic != AFD3_WIRE_MAGIC) break;
            const proof = w.expert_proof orelse break;
            const reply: WireHdr = .{ .magic = reply_magic, .op = hdr.op, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @sizeOf(expert_contract.Evidence) };
            sendAll(fd, std.mem.asBytes(&reply)) catch break;
            sendAll(fd, std.mem.asBytes(&proof)) catch break;
        } else if (hdr.op == common_wire.AFD_OP_WORKER_INFO) {
            if (hdr.payload_len > AFD_MAX_CTRL_PAYLOAD) break;
            if (hdr.payload_len > 0) {
                rx_buf.resize(w.a, hdr.payload_len) catch break;
                _ = reader.recvExact(rx_buf.items[0..hdr.payload_len]) catch break;
            }
            var jbuf: [8192]u8 = undefined;
            const json_bytes = w.buildWorkerInfoJson(fd, &jbuf);
            const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_WORKER_INFO, .flags = 0, .seq_id = hdr.seq_id, .payload_len = @intCast(json_bytes.len) };
            sendAll(fd, std.mem.asBytes(&rh)) catch break;
            sendAll(fd, json_bytes) catch break;
        } else if (hdr.op == common_wire.AFD_OP_BENCH_PROBE) {
            handleBenchProbeOp(
                &reader,
                reply_magic,
                hdr,
                w.auth_token != null,
                &w.active_rpcs,
                &w.last_rpc_ns,
                &w.probe_busy,
                w.probe_scratch,
            ) catch break;
        } else if (hdr.op == common_wire.AFD_OP_TUNING_DIGEST) {
            handleTuningDigestOp(
                w.a,
                &reader,
                reply_magic,
                hdr,
                &rx_buf,
                w.explicit_tuning_path,
                &w.host_telemetry,
                if (w.tuning.dramFloorGbps() > 0.0) w.tuning.dramFloorGbps() else w.fallback_dram_floor,
            ) catch break;
        } else if (hdr.op == common_wire.AFD_OP_MOE_REQ) {
            const is_dual_flag = (hdr.flags & AFD_FLAG_DUAL_STRIPED) != 0;
            if (w.dual_10gbe_striped) {
                if (w.ep.world != 2 or !is_dual_flag or (hdr.flags & AFD_FLAG_FP8_WIRE) != 0) {
                    std.log.err("afd_moe_worker: rejecting MOE_REQ in dual_10gbe_striped mode (rank={d}, flags=0x{x})", .{ w.ep.rank, hdr.flags });
                    const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
            } else {
                if (w.ep.world == 2 and w.ep.rank != 0) {
                    std.log.err("afd_moe_worker: rejecting common_wire.AFD_OP_MOE_REQ on EP Rank {d} (connect coordinator to Rank 0)", .{w.ep.rank});
                    const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
                if (is_dual_flag) {
                    std.log.err("afd_moe_worker: rejecting AFD_FLAG_DUAL_STRIPED in single_10gbe mode", .{});
                    const rh: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh)) catch {};
                    break;
                }
            }
            const wall_t0 = nowNs();
            const inflight_depth = w.active_rpcs.fetchAdd(1, .acq_rel) + 1;
            w.hop_stats.recordInflight(inflight_depth);
            defer {
                w.last_rpc_ns.store(nowNs(), .release);
                _ = w.active_rpcs.fetchSub(1, .acq_rel);
            }
            if (hdr.payload_len < @sizeOf(MoeReqMeta)) break;
            var meta: MoeReqMeta = undefined;
            const coalesced_meta = reader.recvExact(std.mem.asBytes(&meta)) catch break;
            if (coalesced_meta) {
                _ = w.hop_stats.coalesced_hdr_meta_hits.fetchAdd(1, .monotonic);
            }
            const rem_len: usize = hdr.payload_len - @sizeOf(MoeReqMeta);
            const n_rows = meta.n_rows;
            const layer_id: u32 = meta.layer_id;

            if (meta.mb_id >= 2 or layer_id >= w.layers.len or w.layers[layer_id] == null or n_rows == 0 or n_rows > MAX_PREFILL_ROWS) {
                std.log.err("afd_moe_worker: invalid MOE_REQ layer={d} mb={d} rows={d}", .{ layer_id, meta.mb_id, n_rows });
                break;
            }
            const mb: u32 = meta.mb_id;
            if (mb != 0) {
                w.last_multi_mb_ns.store(nowNs(), .release);
            }
            if (n_rows <= MAX_DECODE_ROWS) {
                w.last_decode_rows_global.store(n_rows, .release);
            }

            const n_pairs: usize = @as(usize, n_rows) * w.dims.topk;
            const ids_b: usize = n_pairs * 4;
            const wts_b: usize = ids_b;
            const total_elems: usize = @as(usize, n_rows) * w.dims.hidden;
            const x_raw_b: usize = total_elems * 2;
            const is_zstd = (hdr.flags & AFD_FLAG_ZSTD_SHUFFLE) != 0;
            const is_prefill_flag = (hdr.flags & AFD_FLAG_PREFILL) != 0;
            const is_fp8_wire = (hdr.flags & AFD_FLAG_FP8_WIRE) != 0;
            const wts_prescaled = (hdr.flags & AFD_FLAG_WTS_PRESCALED) != 0;
            if (is_fp8_wire and n_rows < AFD_FP8_WIRE_MIN_ROWS) {
                std.log.err("afd_moe_worker: AFD_FLAG_FP8_WIRE forbidden for decode n_rows={d} (< {d})", .{ n_rows, AFD_FP8_WIRE_MIN_ROWS });
                break;
            }
            if (rem_len < ids_b + wts_b) {
                std.log.err("afd_moe_worker: truncated MOE_REQ payload rem_len={d} < {d}", .{ rem_len, ids_b + wts_b });
                break;
            }
            if (w.dual_10gbe_striped) {
                // Enforce strict per-op row cap: decode (!AFD_FLAG_PREFILL) strictly <= MAX_DECODE_ROWS
                if (!is_prefill_flag and n_rows > MAX_DECODE_ROWS) {
                    std.log.err("afd_moe_worker: dual_10gbe_striped decode row cap exceeded rows={d} > {d}", .{ n_rows, MAX_DECODE_ROWS });
                    const rh_err: WireHdr = .{ .magic = reply_magic, .op = common_wire.AFD_OP_ERR, .flags = 0, .seq_id = hdr.seq_id, .payload_len = 0 };
                    sendAll(fd, std.mem.asBytes(&rh_err)) catch {};
                    break;
                }
                const use_prefill_path = is_prefill_flag or (n_rows > MAX_DECODE_ROWS);
                const y_f32_b: usize = total_elems * 4;
                if (!use_prefill_path) {
                    const t_lk0 = nowNs();
                    w.mb_mu[mb].lockUncancelable(w.io);
                    w.mb_lock_wait_ns[mb] = nowNs() -| t_lk0;
                    defer {
                        w.mb_lock_wait_ns[mb] = 0;
                        w.mb_mu[mb].unlock(w.io);
                    }
                    const ar = &w.decode_arenas[mb];
                    const base = ar.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        reader.readv3All(base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + ar.x.off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        reader.readv3All(base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], base[ar.x.off .. ar.x.off + x_raw_b]) catch break;
                    }
                    const dec_ids: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
                    wire_safety.validateExpertIds(dec_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in dual_10gbe decode MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    const has_local = ep_rdma.hasOwnedExpert(dec_ids, n_pairs, w.ep.first, w.ep.last);
                    const before_metal = w.device.allocated();
                    const gpu_us: u32 = if (has_local)
                        w.execDecodeLocal(layer_id, mb, n_rows, wts_prescaled, true) catch |err| {
                            std.log.err("afd_moe_worker: dual_10gbe decode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                            break;
                        }
                    else
                        0;
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const resp_flags: u16 = AFD_FLAG_DUAL_STRIPED | (if (!has_local) AFD_FLAG_PARTIAL_ALL_ZERO else 0);
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = common_wire.AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + (if (has_local) y_f32_b else 0)),
                    };
                    if (has_local) {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[ar.y_f32.off .. ar.y_f32.off + y_f32_b]) catch break;
                    } else {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), &.{}) catch break;
                    }
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                } else {
                    const bk: usize = mb;
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + pa.x[bk].off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    }
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in dual_10gbe prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    const has_local = ep_rdma.hasOwnedExpert(pf_ids, n_pairs, w.ep.first, w.ep.last);
                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    if (has_local) {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefillLocal(layer_id, bk, n_rows, false, wts_prescaled, true) catch |err| {
                            std.log.err("afd_moe_worker: dual_10gbe prefill L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                            break;
                        };
                    } else {
                        before_metal = w.device.allocated();
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const resp_flags: u16 = AFD_FLAG_DUAL_STRIPED | (if (!has_local) AFD_FLAG_PARTIAL_ALL_ZERO else 0);
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = common_wire.AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + (if (has_local) y_f32_b else 0)),
                    };
                    if (has_local) {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[pa.y_f32[bk].off .. pa.y_f32[bk].off + y_f32_b]) catch break;
                    } else {
                        writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), &.{}) catch break;
                    }
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                }
                continue;
            }
            const want_prefill = if (w.fp4_mode == .fp8b128 or w.fp4_mode == .bf16)
                (is_prefill_flag or (n_rows > MAX_DECODE_ROWS))
            else
                (is_fp8_wire or (n_rows > MAX_DECODE_ROWS) or
                    (w.grouped_prefill and n_rows >= AFD_FP8_WIRE_MIN_ROWS));

            if (!want_prefill) {
                // Fast zero-copy direct readv into Metal shared decode arena for this microbatch!
                // Decode (n_rows <= 32) is ALWAYS raw BF16 bit-exact!
                if (n_rows > MAX_DECODE_ROWS) break;
                const t_body0 = nowNs();
                var t_exec0: u64 = 0;
                var t_send0: u64 = 0;
                var t_send1: u64 = 0;
                {
                    const t_lk0 = nowNs();
                    w.mb_mu[mb].lockUncancelable(w.io);
                    w.mb_lock_wait_ns[mb] = nowNs() -| t_lk0;
                    defer {
                        w.mb_lock_wait_ns[mb] = 0;
                        w.mb_mu[mb].unlock(w.io);
                    }
                    const ar = &w.decode_arenas[mb];
                    const base = ar.buf.contents();
                    if (is_zstd) {
                        const comp_len = rem_len - ids_b - wts_b;
                        if (comp_len == 0 or comp_len > x_raw_b + 65536) {
                            std.log.err("afd_moe_worker: bad zstd comp_len={d} (x_raw_b={d})", .{ comp_len, x_raw_b });
                            break;
                        }
                        rx_buf.resize(w.a, comp_len) catch |err| {
                            std.log.err("afd_moe_worker: rx_buf resize failed: {s}", .{@errorName(err)});
                            break;
                        };
                        reader.readv3All(base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], rx_buf.items[0..comp_len]) catch |err| {
                            std.log.err("afd_moe_worker: decode zstd readv3All failed: {s}", .{@errorName(err)});
                            break;
                        };
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + ar.x.off) catch |err| {
                            std.log.err("afd_moe_worker: decode decompressZstdRows failed: {s}", .{@errorName(err)});
                            break;
                        };
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) {
                            std.log.err("afd_moe_worker: decode rem_len={d} != expected {d}", .{ rem_len, ids_b + wts_b + x_raw_b });
                            break;
                        }
                        reader.readv3All(base[ar.ids.off .. ar.ids.off + ids_b], base[ar.wts.off .. ar.wts.off + wts_b], base[ar.x.off .. ar.x.off + x_raw_b]) catch |err| {
                            std.log.err("afd_moe_worker: decode readv3All failed: {s}", .{@errorName(err)});
                            break;
                        };
                    }
                    const dec_ids: [*]const u32 = @ptrCast(@alignCast(base + ar.ids.off));
                    wire_safety.validateExpertIds(dec_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in decode MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };

                    t_exec0 = nowNs();
                    const before_metal = w.device.allocated();
                    const gpu_us = w.execDecode(layer_id, mb, n_rows, wts_prescaled) catch |err| {
                        std.log.err("afd_moe_worker: execDecode L{d} rows={d} failed: {s}", .{ layer_id, n_rows, @errorName(err) });
                        break;
                    };
                    t_send0 = nowNs();
                    const wall_us: u32 = elapsedUsU32(wall_t0);

                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = common_wire.AFD_OP_MOE_RESP,
                        .flags = 0,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + x_raw_b),
                    };
                    writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[ar.y.off .. ar.y.off + x_raw_b]) catch break;
                    t_send1 = nowNs();
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                    // Keep the arena locked until pre-arming has invalidated the
                    // old stamps. Another lane may already have the next request.
                    w.prepareDecode(layer_id, mb, n_rows, .reply);
                }
                w.hop_stats.recordDecodeHop(
                    t_hdr1 -| t_hdr0,
                    t_exec0 -| t_body0,
                    0,
                    t_send0 -| t_exec0,
                    t_send1 -| t_send0,
                );
            } else if (is_fp8_wire) {
                // Opt-in prefill-only FP8 E4M3FN wire path (n_rows >= 33, lossy)
                const bk: usize = mb;
                const sc_b: usize = @as(usize, n_rows) * 4;
                const q_b: usize = @as(usize, n_rows) * w.dims.hidden;
                if (rem_len != ids_b + wts_b + sc_b + q_b) break;
                w.pf_bank_mu[bk].lockUncancelable(w.io);
                defer w.pf_bank_mu[bk].unlock(w.io);
                const pa = &w.prefill_arena;
                const base = pa.buf.contents();
                reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.fp8_in_scales[bk].off .. pa.fp8_in_scales[bk].off + sc_b]) catch break;
                _ = reader.recvExact(base[pa.fp8_in_data[bk].off .. pa.fp8_in_data[bk].off + q_b]) catch break;
                const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                    std.log.err("afd_moe_worker: out-of-range expert id in fp8 prefill MOE_REQ (experts={d})", .{w.dims.experts});
                    break;
                };

                var before_metal: u64 = 0;
                var gpu_us: u32 = 0;
                {
                    w.prefill_mu.lockUncancelable(w.io);
                    defer w.prefill_mu.unlock(w.io);
                    before_metal = w.device.allocated();
                    gpu_us = w.execPrefill(layer_id, bk, n_rows, true, wts_prescaled) catch break;
                }
                const wall_us: u32 = elapsedUsU32(wall_t0);
                const rmeta: MoeRespMeta = .{
                    .layer_id = meta.layer_id,
                    .mb_id = meta.mb_id,
                    .n_rows = n_rows,
                    .status = 0,
                    .mac_gpu_us = gpu_us,
                    .mac_wall_us = wall_us,
                };
                const rh: WireHdr = .{
                    .magic = reply_magic,
                    .op = common_wire.AFD_OP_MOE_RESP,
                    .flags = AFD_FLAG_FP8_WIRE,
                    .seq_id = hdr.seq_id,
                    .payload_len = @intCast(@sizeOf(MoeRespMeta) + sc_b + q_b),
                };
                writev4All(
                    fd,
                    std.mem.asBytes(&rh),
                    std.mem.asBytes(&rmeta),
                    base[pa.fp8_out_scales[bk].off .. pa.fp8_out_scales[bk].off + sc_b],
                    base[pa.fp8_out_data[bk].off .. pa.fp8_out_data[bk].off + q_b],
                ) catch break;
                w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
            } else {
                const want_zlib = ((hdr.flags & AFD_FLAG_ZLIB_SHUFFLE) != 0) and (n_rows >= 256);
                const bk: usize = mb;
                if (!is_zstd and !want_zlib) {
                    if (rem_len != ids_b + wts_b + x_raw_b) break;
                    // Zero-copy dual-bank raw BF16 prefill (default)
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in raw prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };
                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefill(layer_id, bk, n_rows, false, wts_prescaled) catch break;
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = common_wire.AFD_OP_MOE_RESP,
                        .flags = 0,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + x_raw_b),
                    };
                    writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), base[pa.y[bk].off .. pa.y[bk].off + x_raw_b]) catch break;
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                } else {
                    // Lossless compressed prefill path (2.5 GbE)
                    w.pf_bank_mu[bk].lockUncancelable(w.io);
                    defer w.pf_bank_mu[bk].unlock(w.io);
                    const pa = &w.prefill_arena;
                    const base = pa.buf.contents();
                    if (is_zstd) {
                        const comp_len = wire_safety.computeCompLen(rem_len, ids_b + wts_b, x_raw_b + 65536) catch break;
                        rx_buf.resize(w.a, comp_len) catch break;
                        reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], rx_buf.items[0..comp_len]) catch break;
                        w.decompressZstdRows(mb, rx_buf.items[0..comp_len], n_rows, base + pa.x[bk].off) catch break;
                    } else {
                        if (rem_len != ids_b + wts_b + x_raw_b) break;
                        reader.readv3All(base[pa.ids[bk].off .. pa.ids[bk].off + ids_b], base[pa.wts[bk].off .. pa.wts[bk].off + wts_b], base[pa.x[bk].off .. pa.x[bk].off + x_raw_b]) catch break;
                    }
                    const pf_ids: [*]const u32 = @ptrCast(@alignCast(base + pa.ids[bk].off));
                    wire_safety.validateExpertIds(pf_ids, n_pairs, w.dims.experts) catch {
                        std.log.err("afd_moe_worker: out-of-range expert id in zstd prefill MOE_REQ (experts={d})", .{w.dims.experts});
                        break;
                    };

                    var before_metal: u64 = 0;
                    var gpu_us: u32 = 0;
                    {
                        w.prefill_mu.lockUncancelable(w.io);
                        defer w.prefill_mu.unlock(w.io);
                        before_metal = w.device.allocated();
                        gpu_us = w.execPrefill(layer_id, bk, n_rows, false, wts_prescaled) catch break;
                    }
                    const wall_us: u32 = elapsedUsU32(wall_t0);

                    var resp_flags: u16 = 0;
                    var y_slice: []const u8 = base[pa.y[bk].off .. pa.y[bk].off + x_raw_b];
                    if (want_zlib) {
                        if (w.compressZlibRows(mb, base + pa.y[bk].off, n_rows, &tx_comp) catch false) {
                            resp_flags = AFD_FLAG_ZLIB_SHUFFLE;
                            y_slice = tx_comp.items;
                        }
                    }
                    const rmeta: MoeRespMeta = .{
                        .layer_id = meta.layer_id,
                        .mb_id = meta.mb_id,
                        .n_rows = n_rows,
                        .status = 0,
                        .mac_gpu_us = gpu_us,
                        .mac_wall_us = wall_us,
                    };
                    const rh: WireHdr = .{
                        .magic = reply_magic,
                        .op = common_wire.AFD_OP_MOE_RESP,
                        .flags = resp_flags,
                        .seq_id = hdr.seq_id,
                        .payload_len = @intCast(@sizeOf(MoeRespMeta) + y_slice.len),
                    };
                    writev3All(fd, std.mem.asBytes(&rh), std.mem.asBytes(&rmeta), y_slice) catch break;
                    w.recordPass(before_metal, n_rows, gpu_us, wall_us) catch break;
                }
            }
        } else {
            std.log.err("afd_moe_worker: unknown op {d}", .{hdr.op});
            break;
        }
    }
}

/// Rank 1 (EP=2 peer) per-lane service loop (TB5 RDMA or plain TCP).
pub fn TcpAcceptArgs(comptime W: type) type {
    return struct {
        w: *W,
        lfd: c_int,
        allowed_peer_addr: ?u32,
    };
}

pub fn tcpAcceptLoop(args: anytype) void {
    const w = args.w;
    while (!w.stop.load(.acquire)) {
        var peer: std.c.sockaddr.in = undefined;
        var peer_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
        const cfd = std.c.accept(args.lfd, @ptrCast(&peer), &peer_len);
        if (cfd < 0) {
            var backoff = std.c.timespec{ .sec = 0, .nsec = 10_000_000 }; // 10 ms backoff on transient accept error
            _ = std.c.nanosleep(&backoff, null);
            continue;
        }
        if (args.allowed_peer_addr) |want_addr| {
            if (peer.addr != want_addr) {
                std.log.warn("afd_moe_worker: rejected connection from disallowed peer", .{});
                _ = std.c.close(cfd);
                continue;
            }
        }
        const prev_conns = w.active_conns.fetchAdd(1, .acq_rel);
        if (prev_conns >= MAX_CONCURRENT_CONNS) {
            _ = w.active_conns.fetchSub(1, .acq_rel);
            std.log.warn("afd_moe_worker: max concurrent connections ({d}) reached; rejecting peer", .{MAX_CONCURRENT_CONNS});
            _ = std.c.close(cfd);
            continue;
        }
        const t = std.Thread.spawn(.{}, handleTcpConn, .{ w, cfd }) catch {
            _ = w.active_conns.fetchSub(1, .acq_rel);
            _ = std.c.close(cfd);
            continue;
        };
        t.detach();
    }
}
