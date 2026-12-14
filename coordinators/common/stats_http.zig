// SPDX-License-Identifier: Apache-2.0
//! Canonical HTTP/1.1 telemetry sidecar security, lock-free `/afd_stats` counters,
//! portable host-RSS / GPU-VRAM probes, and backward-compatible JSON serializers.
//!
//! Strictly backend-agnostic: zero `@import("cuda")`, zero `@import("metal")`,
//! zero model-family tokens, and zero hardcoded model dimensions.
const std = @import("std");
const builtin = @import("builtin");

pub const HeaderBlockError = error{
    HeadersTooLarge,
    BadRequest,
};

pub const RequestLine = struct {
    method: []const u8,
    path: []const u8,
    query: []const u8,
};

/// Return true ONLY when both a non-empty API key and explicit `AFD_STATS_BIND_LAN` opt-in
/// (`"1"` or `"true"`) are present. Always fails closed to loopback (`false`) without a key.
pub fn shouldBindLan(api_key: ?[]const u8, bind_lan_env: ?[]const u8) bool {
    const key = api_key orelse return false;
    if (key.len == 0) return false;
    const raw = bind_lan_env orelse return false;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true");
}

/// Validate that the buffered HTTP/1.x request contains a complete `\r\n\r\n` header block
/// with no bare CR/LF bytes inside any line, returning the slice up to (excluding) `\r\n\r\n`.
/// Rejects truncated requests (`HeadersTooLarge` when buffer filled) and LF-only/incomplete
/// requests (`BadRequest`) so header-based Host, Origin, and Authorization guards never fail open.
pub fn extractHeaderBlock(req: []const u8, buf_cap: usize) HeaderBlockError![]const u8 {
    const hdr_end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse {
        if (req.len >= buf_cap) return error.HeadersTooLarge;
        return error.BadRequest;
    };
    const block = req[0..hdr_end];
    if (block.len == 0) return error.BadRequest;
    // Reject bare '\r' or '\n' not part of a '\r\n' delimiter.
    var it = std.mem.splitSequence(u8, block, "\r\n");
    while (it.next()) |line| {
        if (std.mem.indexOfAny(u8, line, "\r\n") != null) return error.BadRequest;
    }
    return block;
}

/// Constant-time Bearer token check over a validated CRLF header block.
pub fn hasValidApiKey(header_block: []const u8, expected_key: []const u8) bool {
    if (expected_key.len == 0) return false;
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return false; // skip request line
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return false; // reject obs-fold
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        // RFC 9112: no whitespace permitted between field-name and colon.
        if (!std.ascii.eqlIgnoreCase(line[0..colon], "authorization")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len < 7 or !std.ascii.eqlIgnoreCase(val[0..6], "bearer")) continue;
        if (val[6] != ' ' and val[6] != '\t') continue;
        const got = std.mem.trim(u8, val[6..], " \t");
        if (got.len != expected_key.len) continue;
        var diff: u8 = 0;
        for (got, expected_key) |a, k| diff |= a ^ k;
        if (diff == 0) return true;
    }
    return false;
}

/// Return true (forbidden) if any `Origin` header is present or any header line is malformed/obs-fold.
pub fn hasOriginHeader(header_block: []const u8) bool {
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return true;
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return true;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return true;
        const trimmed_name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(trimmed_name, "origin")) return true;
    }
    return false;
}

/// Fail-closed IPv4 loopback Host check for unauthenticated local sidecar requests.
/// Returns `true` (reject with 403) unless there is exactly one well-formed `Host:` header
/// whose host (after stripping optional `:port` and at most one trailing dot) is
/// `localhost` or `127.0.0.1`, with no obs-fold, whitespace-before-colon, or duplicate `Host`.
pub fn hasNonLoopbackHostHeader(header_block: []const u8) bool {
    var it = std.mem.splitSequence(u8, header_block, "\r\n");
    _ = it.next() orelse return true;
    var host_count: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) break;
        if (line[0] == ' ' or line[0] == '\t') return true; // obs-fold
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return true;
        const raw_name = line[0..colon];
        const trimmed_name = std.mem.trim(u8, raw_name, " \t");
        if (!std.ascii.eqlIgnoreCase(trimmed_name, "host")) continue;
        // Reject whitespace before colon (e.g. "Host : evil.example").
        if (raw_name.len != 4) return true;
        host_count += 1;
        if (host_count > 1) return true; // reject duplicate Host headers

        const raw_val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (raw_val.len == 0) return true;

        var hdr_host = raw_val;
        if (std.mem.indexOfScalar(u8, raw_val, ':')) |pcolon| {
            hdr_host = raw_val[0..pcolon];
            const port_s = raw_val[pcolon + 1 ..];
            if (port_s.len == 0 or port_s.len > 5) return true;
            for (port_s) |ch| {
                if (!std.ascii.isDigit(ch)) return true;
            }
            const port_val = std.fmt.parseInt(u32, port_s, 10) catch return true;
            if (port_val == 0 or port_val > 65535) return true;
        }
        // Strip at most one trailing dot (FQDN form: `localhost.`, `127.0.0.1.`).
        if (hdr_host.len > 0 and hdr_host[hdr_host.len - 1] == '.') {
            hdr_host = hdr_host[0 .. hdr_host.len - 1];
        }
        if (!(std.ascii.eqlIgnoreCase(hdr_host, "localhost") or
            std.mem.eql(u8, hdr_host, "127.0.0.1")))
        {
            return true;
        }
    }
    return host_count != 1;
}

pub fn parseRequestLine(header_block: []const u8) RequestLine {
    const line_end = std.mem.indexOf(u8, header_block, "\r\n") orelse header_block.len;
    const line = header_block[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, line, ' ') orelse return .{ .method = "", .path = "", .query = "" };
    const method = line[0..sp1];
    const rest = std.mem.trimStart(u8, line[sp1 + 1 ..], " ");
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    const target = rest[0..sp2];
    if (std.mem.indexOfScalar(u8, target, '?')) |q| {
        return .{ .method = method, .path = target[0..q], .query = target[q + 1 ..] };
    }
    return .{ .method = method, .path = target, .query = "" };
}

pub fn parseQueryInt(query: []const u8, key: []const u8) c_int {
    var it = std.mem.splitScalar(u8, query, '&');
    while (it.next()) |pair| {
        if (std.mem.startsWith(u8, pair, key)) {
            const rest = pair[key.len..];
            if (rest.len == 0) return -1;
            return std.fmt.parseInt(c_int, rest, 10) catch -1;
        }
    }
    return -1;
}

pub const AfdRoute = enum {
    stats,
    reset_stats,
    config,
    not_found,
};

pub fn routeAfdPath(path: []const u8) AfdRoute {
    if (std.mem.eql(u8, path, "/afd_stats") or std.mem.eql(u8, path, "/health")) return .stats;
    if (std.mem.eql(u8, path, "/afd_reset_stats")) return .reset_stats;
    if (std.mem.eql(u8, path, "/afd_config")) return .config;
    return .not_found;
}

pub const SCHEDULE_FAMILY_STAGGERED_CABI: []const u8 = "staggered_2mb_cabi";
pub const SCHEDULE_FAMILY_TWO_LANE: []const u8 = "two_lane_intra_layer";
/// Uncensored telemetry distinguishes separated shared-expert,
/// excluded hidden mb0 lm_head, uncensored recv-blocked, and schedule_family telemetry
/// from legacy v0.3.0 receipts (`telemetry_version` absent / 1).
pub const TELEMETRY_VERSION: u32 = 2;

pub const CAbiStatsMeta = struct {
    model_type: []const u8,
    model_name: ?[]const u8 = null,
    total_layers: u32 = 0,
    link_topology: []const u8,
    schedule_family: []const u8 = SCHEDULE_FAMILY_STAGGERED_CABI,
    fp8_env_on: bool = false,
    drafter_label: []const u8 = "dspark",
    dspark_block: u32 = 0,
    dspark_policy: []const u8 = "adaptive",
    dspark_proposals: u64 = 0,
    dspark_sum_k: u64 = 0,
    dspark_last_k: u32 = 0,
    dspark_rounds: u64 = 0,
    dspark_sum_acc: u64 = 0,
    worker_info_json: ?[]const u8 = null,
};

fn quantName(id: u32) []const u8 {
    return switch (id) {
        0 => "mxfp4",
        1 => "nvfp4",
        2 => "fp8",
        3 => "bf16",
        else => "unknown",
    };
}

fn quantFields(buf: *[192]u8, local: u32, remote: u32) []const u8 {
    const dual = local != remote;
    return std.fmt.bufPrint(buf, "\"quant\":\"{s}\",\"local_quant\":\"{s}\",\"remote_quant\":\"{s}\",\"dual_quant\":{},\"experimental\":{}", .{
        quantName(local), quantName(local), quantName(remote), dual, dual,
    }) catch unreachable;
}

/// Format C-ABI engine health counters + adaptive drafter telemetry into `body_buf`.
/// Accepts any `*const AfdHealthInfo` struct matching `cuda/afd_engine_api.h`.
pub fn formatCAbiStatsJson(body_buf: []u8, hi: anytype, meta: CAbiStatsMeta) []const u8 {
    const HealthT = @TypeOf(hi.*);
    const wdiv: f64 = if (hi.window_calls > 0) @floatFromInt(hi.window_calls) else 1.0;
    const avg_rtt: f64 = @as(f64, @floatFromInt(hi.us_wire_rtt)) / wdiv;
    const avg_gpu: f64 = @as(f64, @floatFromInt(hi.us_mac_gpu)) / wdiv;
    const us_shared: u64 = if (@hasField(HealthT, "us_coord_shared_expert")) hi.us_coord_shared_expert else 0;
    const us_recv_blk: u64 = if (@hasField(HealthT, "us_recv_blocked")) hi.us_recv_blocked else 0;
    const wrb: [5]u64 = if (@hasField(HealthT, "window_row_buckets")) hi.window_row_buckets else .{ 0, 0, 0, 0, 0 };
    const fp8_on = meta.fp8_env_on or (hi.fp8_wire_calls > 0);

    var quant_buf: [192]u8 = undefined;
    const quant_id = if (@hasField(HealthT, "fp4_mode")) hi.fp4_mode else 0;
    const quant_part = quantFields(&quant_buf, quant_id, quant_id);
    var opt_hdr_buf: [512]u8 = undefined;
    var opt_hdr_len: usize = 0;
    {
        const s = std.fmt.bufPrint(opt_hdr_buf[opt_hdr_len..], "\"telemetry_version\":{d},{s},", .{ TELEMETRY_VERSION, quant_part }) catch unreachable;
        opt_hdr_len += s.len;
    }
    if (meta.model_name) |mn| {
        const s = std.fmt.bufPrint(opt_hdr_buf[opt_hdr_len..], "\"model\":\"{s}\",", .{mn}) catch "";
        opt_hdr_len += s.len;
    }
    if (meta.total_layers > 0) {
        const s = std.fmt.bufPrint(opt_hdr_buf[opt_hdr_len..], "\"total_layers\":{d},", .{meta.total_layers}) catch "";
        opt_hdr_len += s.len;
    }
    const opt_hdr = opt_hdr_buf[0..opt_hdr_len];

    const p1 = std.fmt.bufPrint(
        body_buf,
        "{{" ++
            "\"ok\":{d},\"stats_schema\":2,\"schedule_family\":\"{s}\",\"model_type\":\"{s}\",{s}\"local_layers\":{d},\"max_slots\":{d},\"max_context\":{d}," ++
            "\"transport\":{d},\"pingpong\":{d},\"intra_pingpong\":{d},\"active_snapshots\":{d}," ++
            "\"gpu_alloc_bytes\":[{d},{d}],\"gpu_vram_used_bytes\":[{d},{d}]," ++
            "\"gpu_vram_peak_bytes\":[{d},{d}],\"gpu_vram_total_bytes\":[{d},{d}]," ++
            "\"host_rss_bytes\":{d},\"host_hwm_bytes\":{d},\"engram_bytes\":{d},\"snapshot_bytes\":{d}," ++
            "\"mac_worker_pid\":{d},\"mac_start_layer\":{d},\"mac_simulate_256gb\":{d},",
        .{
            hi.ok,                     meta.schedule_family,       meta.model_type,            opt_hdr,
            hi.local_layers,           hi.max_slots,               hi.max_context,             hi.transport,
            hi.pingpong,               hi.intra_pingpong,          hi.active_snapshots,        hi.gpu_alloc_bytes[0],
            hi.gpu_alloc_bytes[1],     hi.gpu_vram_used_bytes[0],  hi.gpu_vram_used_bytes[1],  hi.gpu_vram_peak_bytes[0],
            hi.gpu_vram_peak_bytes[1], hi.gpu_vram_total_bytes[0], hi.gpu_vram_total_bytes[1], hi.host_rss_bytes,
            hi.host_hwm_bytes,         hi.engram_bytes,            hi.snapshot_bytes,          hi.mac_worker_pid,
            hi.mac_start_layer,        hi.mac_simulate_256gb,
        },
    ) catch return "{\"ok\":0}\n";
    const dp_avg_k: f64 = if (meta.dspark_proposals > 0)
        @as(f64, @floatFromInt(meta.dspark_sum_k)) / @as(f64, @floatFromInt(meta.dspark_proposals))
    else
        @floatFromInt(meta.dspark_last_k);
    const dp_avg_acc: f64 = if (meta.dspark_rounds > 0)
        @as(f64, @floatFromInt(meta.dspark_sum_acc)) / @as(f64, @floatFromInt(meta.dspark_rounds))
    else
        0.0;
    const p2 = std.fmt.bufPrint(
        body_buf[p1.len..],
        "\"mac_metal_active_bytes\":{d},\"mac_metal_peak_bytes\":{d},\"mac_metal_limit_bytes\":{d}," ++
            "\"mac_phys_cur_bytes\":{d},\"mac_phys_peak_bytes\":{d}," ++
            "\"mac_reserve_overflows\":{d},\"mac_max_mid_pass_growth\":{d}," ++
            "\"window_calls\":{d},\"window_rows\":{d},\"pingpong_calls\":{d}," ++
            "\"prefill_calls\":{d},\"dspark_calls\":{d}," ++
            "\"us_engram\":{d},\"us_l0_to_k\":{d},\"us_upper_total\":{d},\"us_rtx_upper_only\":{d}," ++
            "\"us_coord_shared_expert\":{d},\"us_mac_gpu\":{d},\"us_mac_wall\":{d},\"us_wire_rtt\":{d}," ++
            "\"us_recv_blocked\":{d},\"us_lm_head\":{d},\"us_dspark\":{d}," ++
            "\"avg_decode_wire_rtt_us\":{d:.1},\"avg_decode_mac_gpu_us\":{d:.1},",
        .{
            hi.mac_metal_active_bytes,  hi.mac_metal_peak_bytes, hi.mac_metal_limit_bytes,
            hi.mac_phys_cur_bytes,      hi.mac_phys_peak_bytes,  hi.mac_reserve_overflows,
            hi.mac_max_mid_pass_growth, hi.window_calls,         hi.window_rows,
            hi.pingpong_calls,          hi.prefill_calls,        hi.dspark_calls,
            hi.us_engram,               hi.us_l0_to_k,           hi.us_upper_total,
            hi.us_rtx_upper_only,       us_shared,               hi.us_mac_gpu,
            hi.us_mac_wall,             hi.us_wire_rtt,          us_recv_blk,
            hi.us_lm_head,              hi.us_dspark,            avg_rtt,
            avg_gpu,
        },
    ) catch return "{\"ok\":0}\n";
    const drafter_active = meta.dspark_block > 0;
    const drafter_mode_str: []const u8 = if (drafter_active) meta.drafter_label else "none";
    var acc_rate_buf: [32]u8 = undefined;
    const acc_rate_json: []const u8 = if (drafter_active and meta.dspark_rounds > 0 and meta.dspark_sum_k > 0)
        (std.fmt.bufPrint(&acc_rate_buf, "{d:.4}", .{std.math.clamp(@as(f64, @floatFromInt(meta.dspark_sum_acc)) / @as(f64, @floatFromInt(meta.dspark_sum_k)), 0.0, 1.0)}) catch "null")
    else
        "null";
    var wi_part_buf: [512]u8 = undefined;
    const wi_part: []const u8 = if (meta.worker_info_json) |wj|
        (std.fmt.bufPrint(&wi_part_buf, ",\"worker_info\":{s}", .{wj}) catch "")
    else
        "";
    var wrb_buf: [192]u8 = undefined;
    const wrb_json = std.fmt.bufPrint(
        &wrb_buf,
        "{{\"b1\":{d},\"b2_3\":{d},\"b4_7\":{d},\"b8_15\":{d},\"b16p\":{d}}}",
        .{ wrb[0], wrb[1], wrb[2], wrb[3], wrb[4] },
    ) catch "{\"b1\":0,\"b2_3\":0,\"b4_7\":0,\"b8_15\":0,\"b16p\":0}";
    const p3 = std.fmt.bufPrint(
        body_buf[p1.len + p2.len ..],
        "\"us_prefill_lower\":{d},\"us_prefill_upper_rtx\":{d},\"us_prefill_mac_rpc\":{d}," ++
            "\"wire_bytes_tx\":{d},\"wire_bytes_rx\":{d}," ++
            "\"fp8_wire_enabled\":{},\"fp8_wire_calls\":{d},\"us_overlap_saved\":{d},\"overlap_hidden_ratio\":{d:.4}," ++
            "\"link_topology\":\"{s}\",\"dspark_block\":{d},\"dspark_policy\":\"{s}\"," ++
            "\"dspark_avg_target_k\":{d:.2},\"dspark_last_target_k\":{d},\"dspark_avg_accepted\":{d:.2}," ++
            "\"gpu_power_w\":null,\"gpu_throttle_reasons\":null," ++
            "\"drafter_mode\":\"{s}\",\"drafter_accept_rate\":{s},\"window_row_buckets\":{s}{s}" ++
            "}}\n",
        .{
            hi.us_prefill_lower, hi.us_prefill_upper_rtx, hi.us_prefill_mac_rpc,
            hi.wire_bytes_tx,    hi.wire_bytes_rx,        fp8_on,
            hi.fp8_wire_calls,   hi.us_overlap_saved,     hi.overlap_hidden_ratio,
            meta.link_topology,  meta.dspark_block,       meta.dspark_policy,
            dp_avg_k,            meta.dspark_last_k,      dp_avg_acc,
            drafter_mode_str,    acc_rate_json,           wrb_json,
            wi_part,
        },
    ) catch return "{\"ok\":0}\n";
    return body_buf[0 .. p1.len + p2.len + p3.len];
}

/// Write a complete HTTP/1.1 JSON response to `fd`, retrying short writes and EINTR.
/// `extra_headers` is either empty or ends with `\r\n` (e.g. `"Allow: POST\r\n"`).
pub fn writeJsonResponse(fd: c_int, status_line: []const u8, extra_headers: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\n{s}Content-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status_line, extra_headers, body.len },
    ) catch return;
    writeAllFd(fd, hdr);
    writeAllFd(fd, body);
}

fn writeAllFd(fd: c_int, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const w = std.c.write(fd, data[off..].ptr, data.len - off);
        if (w < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return;
        }
        if (w == 0) return;
        off += @intCast(w);
    }
}

// ============================================================================
// Portable Host RSS & GPU VRAM Telemetry Probes
// ============================================================================

const CuMemGetInfoFn = *const fn (*usize, *usize) callconv(.c) c_int;
var cached_cu_mem_info_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=ready, 2=unavailable, 3=loading
var cached_cu_mem_info_fn: ?CuMemGetInfoFn = null;

/// Query current GPU VRAM used bytes via `libcuda.so.1` on Linux; returns 0 on macOS or without CUDA.
pub fn queryGpuVramUsedBytes() u64 {
    if (comptime builtin.os.tag != .linux) return 0;
    const st = cached_cu_mem_info_state.load(.acquire);
    if (st == 2 or st == 3) return 0;
    if (st == 0) {
        // Only one caller publishes the non-atomic function pointer. A racing
        // HTTP reader can return the previous peak until the next poll.
        if (cached_cu_mem_info_state.cmpxchgStrong(0, 3, .acq_rel, .acquire) != null) return 0;
        if (std.DynLib.open("libcuda.so.1")) |lib_val| {
            var lib = lib_val;
            if (lib.lookup(CuMemGetInfoFn, "cuMemGetInfo_v2")) |f| {
                cached_cu_mem_info_fn = f;
                cached_cu_mem_info_state.store(1, .release);
            } else {
                lib.close();
                cached_cu_mem_info_state.store(2, .release);
                return 0;
            }
        } else |_| {
            cached_cu_mem_info_state.store(2, .release);
            return 0;
        }
    }
    const f = cached_cu_mem_info_fn orelse return 0;
    var free_b: usize = 0;
    var total_b: usize = 0;
    if (f(&free_b, &total_b) != 0 or total_b < free_b) return 0;
    return @intCast(total_b - free_b);
}

/// Read current process resident set size (bytes) from `/proc/self/status` on Linux; returns 0 elsewhere.
pub fn readProcVmRssBytes() u64 {
    if (comptime builtin.os.tag != .linux) return 0;
    const fp = std.c.fopen("/proc/self/status", "rb") orelse return 0;
    defer _ = std.c.fclose(fp);
    var buf: [4096]u8 = undefined;
    const n = std.c.fread(&buf, 1, buf.len, fp);
    const txt = buf[0..n];
    const idx = std.mem.indexOf(u8, txt, "VmRSS:") orelse return 0;
    var i = idx + 6;
    while (i < txt.len and (txt[i] == ' ' or txt[i] == '\t')) : (i += 1) {}
    const start = i;
    while (i < txt.len and txt[i] >= '0' and txt[i] <= '9') : (i += 1) {}
    if (i == start) return 0;
    const kb = std.fmt.parseInt(u64, txt[start..i], 10) catch return 0;
    return kb * 1024;
}

// ============================================================================
// Unified Lock-Free `/afd_stats` Telemetry Store & Declarative Serializer
// ============================================================================

pub const RowBucketStats = struct {
    calls: std.atomic.Value(u64) = .init(0),
    rows: std.atomic.Value(u64) = .init(0),
    net_us: std.atomic.Value(u64) = .init(0),
    mac_gpu_us: std.atomic.Value(u64) = .init(0),
    mac_wall_us: std.atomic.Value(u64) = .init(0),
};

pub fn rowBucketIndex(n_rows: usize) usize {
    if (n_rows <= 1) return 0;
    if (n_rows <= 4) return 1;
    if (n_rows <= 16) return 2;
    return 3;
}

pub const MacHealthSnapshot = struct {
    status: u32 = 0,
    num_remote_layers: u32 = 0,
    metal_active_bytes: u64 = 0,
    metal_peak_bytes: u64 = 0,
    phys_cur_bytes: u64 = 0,
    phys_peak_bytes: u64 = 0,
    reserve_overflows: u64 = 0,
    max_mid_pass_growth: u64 = 0,
    moe_calls: u64 = 0,
};

pub const GlobalStatsDefaults = struct {
    local_layers: u32 = 0,
    port: u16 = 29950,
    quant_mode: u32 = 0,
    prefill_compress_enabled: bool = false,
};

pub const GlobalStats = struct {
    active: std.atomic.Value(bool) = .init(false),
    local_mask: std.atomic.Value(u64) = .init(0),
    local_mask_hi: std.atomic.Value(u64) = .init(0),
    local_layers: std.atomic.Value(u32) = .init(0),
    remote_layers: std.atomic.Value(u32) = .init(0),
    start_layer: std.atomic.Value(u32) = .init(0),
    quant_mode: std.atomic.Value(u32) = .init(0),
    remote_quant_mode: std.atomic.Value(u32) = .init(0xFFFF_FFFF),
    dual_quant: std.atomic.Value(bool) = .init(false),
    execution_topology: std.atomic.Value(u32) = .init(0), // 0=split, 1=standalone_gpu, 2=standalone_mac
    active_drafter: std.atomic.Value(u32) = .init(0), // 0=none, 1=mtp1, 2=dflash2
    ple_mode: std.atomic.Value(u32) = .init(0), // 0=rtx_ram, 1=nvme
    ple_bytes: std.atomic.Value(u64) = .init(0),

    rpc_calls: std.atomic.Value(u64) = .init(0),
    rpc_rows: std.atomic.Value(u64) = .init(0),
    decode_rpc_calls: std.atomic.Value(u64) = .init(0),
    prefill_rpc_calls: std.atomic.Value(u64) = .init(0),
    pingpong_calls: std.atomic.Value(u64) = .init(0),
    fp8_wire_calls: std.atomic.Value(u64) = .init(0),

    total_net_us: std.atomic.Value(u64) = .init(0),
    total_wire_rtt_us: std.atomic.Value(u64) = .init(0),
    total_recv_blocked_us: std.atomic.Value(u64) = .init(0),
    total_mac_gpu_us: std.atomic.Value(u64) = .init(0),
    total_mac_wall_us: std.atomic.Value(u64) = .init(0),
    total_prefill_rtt_us: std.atomic.Value(u64) = .init(0),
    total_prefill_mac_gpu_us: std.atomic.Value(u64) = .init(0),
    total_prefill_mac_wall_us: std.atomic.Value(u64) = .init(0),
    total_tx_bytes: std.atomic.Value(u64) = .init(0),
    total_rx_bytes: std.atomic.Value(u64) = .init(0),
    buckets: [4]RowBucketStats = .{ .{}, .{}, .{}, .{} },

    mac_metal_active_bytes: std.atomic.Value(u64) = .init(0),
    mac_metal_peak_bytes: std.atomic.Value(u64) = .init(0),
    mac_phys_cur_bytes: std.atomic.Value(u64) = .init(0),
    mac_phys_peak_bytes: std.atomic.Value(u64) = .init(0),
    mac_reserve_overflows: std.atomic.Value(u64) = .init(0),
    mac_max_mid_pass_growth: std.atomic.Value(u64) = .init(0),

    host_buf: [64]u8 = @splat(0),
    host_len: std.atomic.Value(usize) = .init(0),
    port: std.atomic.Value(u16) = .init(29950),
    pingpong_enabled: std.atomic.Value(bool) = .init(true),
    overlap_shared_enabled: std.atomic.Value(bool) = .init(true),
    prefill_compress_enabled: std.atomic.Value(bool) = .init(false),
    fp8_wire_enabled: std.atomic.Value(bool) = .init(false),
    simulate_32gb: std.atomic.Value(bool) = .init(false),

    gpu_vram_peak_bytes: std.atomic.Value(u64) = .init(0),
    drafter_enabled: std.atomic.Value(bool) = .init(false),
    drafter_accept_x10000: std.atomic.Value(u32) = .init(0),
    drafter_proposals: std.atomic.Value(u64) = .init(0),
    drafter_accepted: std.atomic.Value(u64) = .init(0),
    draft_tokens_proposed: std.atomic.Value(u64) = .init(0),
    draft_tokens_accepted: std.atomic.Value(u64) = .init(0),
    dflash_policy: std.atomic.Value(u32) = .init(0), // 0=adaptive, 1=fixed
    dflash_proposals: std.atomic.Value(u64) = .init(0),
    dflash_sum_k: std.atomic.Value(u64) = .init(0),
    dflash_last_k: std.atomic.Value(u32) = .init(0),
    dflash_rounds: std.atomic.Value(u64) = .init(0),

    cuda_tuning_loaded: std.atomic.Value(bool) = .init(false),
    cuda_gemv_bf16_nw: std.atomic.Value(u32) = .init(4),

    // Shared Inter-RPC CUDA Segment Graph counters (H4 / D28)
    seg_graph_enabled: std.atomic.Value(bool) = .init(false),
    seg_graph_pdl_enabled: std.atomic.Value(bool) = .init(false),
    seg_graph_captures: std.atomic.Value(u64) = .init(0),
    seg_graph_hits: std.atomic.Value(u64) = .init(0),
    seg_graph_misses: std.atomic.Value(u64) = .init(0),
    seg_graph_replays: std.atomic.Value(u64) = .init(0),
    seg_graph_invalidations: std.atomic.Value(u64) = .init(0),
    seg_graph_evictions: std.atomic.Value(u64) = .init(0),
    seg_graph_capture_failures: std.atomic.Value(u64) = .init(0),

    worker_swap_used_mb_x100: std.atomic.Value(i64) = .init(-1),
    worker_mac_wired_gib_x1000: std.atomic.Value(i64) = .init(-1),
    worker_wired_limit_mb: std.atomic.Value(i64) = .init(-1),
    worker_low_power_mode: std.atomic.Value(i32) = .init(-1),
    worker_avg_queue_wait_us_x100: std.atomic.Value(i64) = .init(-1),
    worker_avg_inflight_rpcs_x100: std.atomic.Value(i64) = .init(-1),
    worker_rdma_rtt_us_x100: std.atomic.Value(i64) = .init(-1),
    worker_tuning_sha_buf: [64]u8 = @splat(0),
    worker_tuning_sha_len: std.atomic.Value(usize) = .init(0),

    kv_pages_used: std.atomic.Value(u64) = .init(0),
    kv_pages_total: std.atomic.Value(u64) = .init(0),
    kv_prefix_shared_pages: std.atomic.Value(u64) = .init(0),

    pub fn setKvPoolStats(self: *GlobalStats, used: u64, total: u64, prefix_shared: u64) void {
        self.kv_pages_used.store(used, .release);
        self.kv_pages_total.store(total, .release);
        self.kv_prefix_shared_pages.store(prefix_shared, .release);
    }

    pub fn initWithDefaults(defaults: GlobalStatsDefaults) GlobalStats {
        return .{
            .local_layers = .init(defaults.local_layers),
            .port = .init(defaults.port),
            .quant_mode = .init(defaults.quant_mode),
            .prefill_compress_enabled = .init(defaults.prefill_compress_enabled),
        };
    }

    pub fn setHost(self: *GlobalStats, host: []const u8, port: u16) void {
        const copy_len = @min(host.len, self.host_buf.len);
        @memcpy(self.host_buf[0..copy_len], host[0..copy_len]);
        self.host_len.store(copy_len, .release);
        self.port.store(port, .monotonic);
    }

    pub fn setLocalLayerMask(self: *GlobalStats, mask: u128) void {
        self.local_mask.store(@truncate(mask), .release);
        self.local_mask_hi.store(@truncate(mask >> 64), .release);
    }

    pub fn sampleGpuVramPeak(self: *GlobalStats) u64 {
        const used = queryGpuVramUsedBytes();
        if (used > 0) {
            var cur = self.gpu_vram_peak_bytes.load(.monotonic);
            while (used > cur) {
                if (self.gpu_vram_peak_bytes.cmpxchgWeak(cur, used, .release, .monotonic)) |prev| {
                    cur = prev;
                } else {
                    return used;
                }
            }
            return cur;
        }
        return self.gpu_vram_peak_bytes.load(.acquire);
    }

    pub fn setDrafterEnabled(self: *GlobalStats, enabled: bool) void {
        self.drafter_enabled.store(enabled, .release);
    }

    pub fn recordDraftRound(self: *GlobalStats, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        _ = self.draft_tokens_proposed.fetchAdd(proposed, .monotonic);
        _ = self.draft_tokens_accepted.fetchAdd(@min(accepted, proposed), .monotonic);
    }

    pub fn recordDrafterStep(self: *GlobalStats, accepted: bool) void {
        const p = self.drafter_proposals.fetchAdd(1, .monotonic) + 1;
        const a = if (accepted) self.drafter_accepted.fetchAdd(1, .monotonic) + 1 else self.drafter_accepted.load(.monotonic);
        const rate_x10000: u32 = @intCast(@min(@as(u64, 10000), (a * 10000) / @max(@as(u64, 1), p)));
        self.drafter_accept_x10000.store(rate_x10000, .release);
    }

    pub fn setCudaTuningState(self: *GlobalStats, loaded: bool, gemv_bf16_nw: u32) void {
        self.cuda_tuning_loaded.store(loaded, .release);
        self.cuda_gemv_bf16_nw.store(gemv_bf16_nw, .release);
    }

    pub fn setSegmentGraphState(self: *GlobalStats, enabled: bool, pdl_enabled: bool) void {
        self.seg_graph_enabled.store(enabled, .release);
        self.seg_graph_pdl_enabled.store(pdl_enabled, .release);
    }

    pub fn recordSegmentGraphCapture(self: *GlobalStats) void {
        _ = self.seg_graph_captures.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphHit(self: *GlobalStats) void {
        _ = self.seg_graph_hits.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphMiss(self: *GlobalStats) void {
        _ = self.seg_graph_misses.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphReplay(self: *GlobalStats) void {
        _ = self.seg_graph_replays.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphInvalidation(self: *GlobalStats) void {
        _ = self.seg_graph_invalidations.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphEviction(self: *GlobalStats) void {
        _ = self.seg_graph_evictions.fetchAdd(1, .monotonic);
    }

    pub fn recordSegmentGraphCaptureFailure(self: *GlobalStats) void {
        _ = self.seg_graph_capture_failures.fetchAdd(1, .monotonic);
    }

    pub fn recordRpc(
        self: *GlobalStats,
        n_rows: usize,
        is_prefill: bool,
        rtt_us: u64,
        net_us: u64,
        mac_gpu_us: u32,
        mac_wall_us: u32,
    ) void {
        // CUDA contexts are thread-local. HTTP stats pollers need not have a
        // context, so refresh the startup sample on the actual compute path.
        const index = self.rpc_calls.fetchAdd(1, .acq_rel);
        if (index % 2048 == 0) _ = self.sampleGpuVramPeak();
        _ = self.rpc_rows.fetchAdd(n_rows, .acq_rel);
        _ = self.total_net_us.fetchAdd(net_us, .acq_rel);
        if (is_prefill) {
            _ = self.prefill_rpc_calls.fetchAdd(1, .monotonic);
            _ = self.total_prefill_rtt_us.fetchAdd(rtt_us, .monotonic);
            _ = self.total_prefill_mac_gpu_us.fetchAdd(mac_gpu_us, .monotonic);
            _ = self.total_prefill_mac_wall_us.fetchAdd(mac_wall_us, .monotonic);
        } else {
            _ = self.decode_rpc_calls.fetchAdd(1, .monotonic);
            _ = self.total_wire_rtt_us.fetchAdd(rtt_us, .monotonic);
            _ = self.total_mac_gpu_us.fetchAdd(mac_gpu_us, .acq_rel);
            _ = self.total_mac_wall_us.fetchAdd(mac_wall_us, .acq_rel);
        }
        const bi = rowBucketIndex(n_rows);
        _ = self.buckets[bi].calls.fetchAdd(1, .acq_rel);
        _ = self.buckets[bi].rows.fetchAdd(n_rows, .acq_rel);
        _ = self.buckets[bi].net_us.fetchAdd(net_us, .acq_rel);
        _ = self.buckets[bi].mac_gpu_us.fetchAdd(mac_gpu_us, .acq_rel);
        _ = self.buckets[bi].mac_wall_us.fetchAdd(mac_wall_us, .acq_rel);
    }

    pub fn resetCounters(self: *GlobalStats) void {
        self.rpc_calls.store(0, .release);
        self.rpc_rows.store(0, .release);
        self.decode_rpc_calls.store(0, .release);
        self.prefill_rpc_calls.store(0, .release);
        self.pingpong_calls.store(0, .release);
        self.fp8_wire_calls.store(0, .release);
        self.total_net_us.store(0, .release);
        self.total_wire_rtt_us.store(0, .release);
        self.total_recv_blocked_us.store(0, .release);
        self.total_mac_gpu_us.store(0, .release);
        self.total_mac_wall_us.store(0, .release);
        self.total_prefill_rtt_us.store(0, .release);
        self.total_prefill_mac_gpu_us.store(0, .release);
        self.total_prefill_mac_wall_us.store(0, .release);
        self.total_tx_bytes.store(0, .release);
        self.total_rx_bytes.store(0, .release);
        self.draft_tokens_proposed.store(0, .release);
        self.draft_tokens_accepted.store(0, .release);
        self.dflash_proposals.store(0, .release);
        self.dflash_sum_k.store(0, .release);
        self.dflash_last_k.store(0, .release);
        self.dflash_rounds.store(0, .release);
        self.seg_graph_captures.store(0, .release);
        self.seg_graph_hits.store(0, .release);
        self.seg_graph_misses.store(0, .release);
        self.seg_graph_replays.store(0, .release);
        self.seg_graph_invalidations.store(0, .release);
        self.seg_graph_evictions.store(0, .release);
        self.seg_graph_capture_failures.store(0, .release);
        for (&self.buckets) |*bk| {
            bk.calls.store(0, .release);
            bk.rows.store(0, .release);
            bk.net_us.store(0, .release);
            bk.mac_gpu_us.store(0, .release);
            bk.mac_wall_us.store(0, .release);
        }
    }
};

pub const StatsStyle = enum {
    standard,
    bucketed,
};

pub const StatsFormatSpec = struct {
    style: StatsStyle = .standard,
    schedule_family: []const u8 = SCHEDULE_FAMILY_TWO_LANE,
    model_name: []const u8 = "",
    family_name: []const u8 = "",
    drafter_label: []const u8 = "none",
    include_local_mask: bool = false,
    include_start_layer: bool = false,
    include_prefill_compress: bool = false,
    include_simulate_32gb: bool = false,
    include_host_vram_drafter_worker: bool = true,
};

fn bucketAvg(sum: u64, cnt: u64) f64 {
    return if (cnt > 0) @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(cnt)) else 0.0;
}

pub const WorkerInfoExtra = struct {
    avg_queue_wait_us_x100: i64 = -1,
    avg_inflight_rpcs_x100: i64 = -1,
    rdma_rtt_us_x100: i64 = -1,
};

fn formatOptionalX100(buf: []u8, raw: i64) []const u8 {
    if (raw < 0) return "null";
    return std.fmt.bufPrint(buf, "{d:.2}", .{@as(f64, @floatFromInt(raw)) / 100.0}) catch "null";
}

/// Format the canonical `worker_info` JSON object used across all `/afd_stats` serializers.
pub fn formatWorkerInfoJson(
    buf: []u8,
    mac_wired_gib: f64,
    swap_used_mb_x100: i64,
    low_power_mode: i32,
    wired_limit_mb: i64,
    tuning_sha: []const u8,
) []const u8 {
    return formatWorkerInfoJsonEx(buf, mac_wired_gib, swap_used_mb_x100, low_power_mode, wired_limit_mb, tuning_sha, .{});
}

/// Extended `worker_info` formatter including Mac concurrency (`avg_queue_wait_us`,
/// `avg_inflight_rpcs`) and EP=2 FP32 `rdma_rtt_us` telemetry when available.
pub fn formatWorkerInfoJsonEx(
    buf: []u8,
    mac_wired_gib: f64,
    swap_used_mb_x100: i64,
    low_power_mode: i32,
    wired_limit_mb: i64,
    tuning_sha: []const u8,
    extra: WorkerInfoExtra,
) []const u8 {
    var swap_buf: [32]u8 = undefined;
    const swap_json = formatOptionalX100(&swap_buf, swap_used_mb_x100);
    var wl_buf: [32]u8 = undefined;
    const wl_json: []const u8 = if (wired_limit_mb >= 0)
        (std.fmt.bufPrint(&wl_buf, "{d}", .{wired_limit_mb}) catch "null")
    else
        "null";
    const lpm_json: []const u8 = if (low_power_mode < 0) "null" else (if (low_power_mode != 0) "true" else "false");
    var qw_buf: [32]u8 = undefined;
    const qw_json = formatOptionalX100(&qw_buf, extra.avg_queue_wait_us_x100);
    var inf_buf: [32]u8 = undefined;
    const inf_json = formatOptionalX100(&inf_buf, extra.avg_inflight_rpcs_x100);
    var rdma_buf: [32]u8 = undefined;
    const rdma_json = formatOptionalX100(&rdma_buf, extra.rdma_rtt_us_x100);
    return std.fmt.bufPrint(
        buf,
        "{{\"mac_wired_gib\":{d:.3},\"swap_used_mb\":{s},\"low_power_mode\":{s},\"wired_limit_mb\":{s},\"tuning_sha256\":\"{s}\",\"avg_queue_wait_us\":{s},\"avg_inflight_rpcs\":{s},\"rdma_rtt_us\":{s}}}",
        .{ mac_wired_gib, swap_json, lpm_json, wl_json, tuning_sha, qw_json, inf_json, rdma_json },
    ) catch "{}";
}

/// Format the canonical `row_buckets` JSON object (`b1`, `b2_4`, `b5_16`, `b17p`) shared by
/// both `.bucketed` and `.standard` Zig `/afd_stats` serializers.
pub fn formatRowBucketsJson(buf: []u8, s: *const GlobalStats) []const u8 {
    var b_calls: [4]u64 = undefined;
    var b_net: [4]f64 = undefined;
    var b_gpu: [4]f64 = undefined;
    var b_wall: [4]f64 = undefined;
    for (&s.buckets, 0..) |*bk, i| {
        const bc = bk.calls.load(.acquire);
        b_calls[i] = bc;
        b_net[i] = bucketAvg(bk.net_us.load(.acquire), bc);
        b_gpu[i] = bucketAvg(bk.mac_gpu_us.load(.acquire), bc);
        b_wall[i] = bucketAvg(bk.mac_wall_us.load(.acquire), bc);
    }
    return std.fmt.bufPrint(
        buf,
        "{{\"b1\":{{\"calls\":{d},\"net_us\":{d:.2},\"mac_gpu_us\":{d:.2},\"mac_wall_us\":{d:.2}}},\"b2_4\":{{\"calls\":{d},\"net_us\":{d:.2},\"mac_gpu_us\":{d:.2},\"mac_wall_us\":{d:.2}}},\"b5_16\":{{\"calls\":{d},\"net_us\":{d:.2},\"mac_gpu_us\":{d:.2},\"mac_wall_us\":{d:.2}}},\"b17p\":{{\"calls\":{d},\"net_us\":{d:.2},\"mac_gpu_us\":{d:.2},\"mac_wall_us\":{d:.2}}}}}",
        .{
            b_calls[0], b_net[0], b_gpu[0], b_wall[0],
            b_calls[1], b_net[1], b_gpu[1], b_wall[1],
            b_calls[2], b_net[2], b_gpu[2], b_wall[2],
            b_calls[3], b_net[3], b_gpu[3], b_wall[3],
        },
    ) catch "{}";
}

/// Format the canonical `cuda_segment_graphs` JSON object for `/afd_stats`.
pub fn formatSegmentGraphJson(buf: []u8, s: *const GlobalStats) []const u8 {
    return std.fmt.bufPrint(
        buf,
        "{{\"enabled\":{},\"pdl_enabled\":{},\"captures\":{d},\"hits\":{d},\"misses\":{d},\"replays\":{d},\"invalidations\":{d},\"evictions\":{d},\"capture_failures\":{d}}}",
        .{
            s.seg_graph_enabled.load(.acquire),
            s.seg_graph_pdl_enabled.load(.acquire),
            s.seg_graph_captures.load(.acquire),
            s.seg_graph_hits.load(.acquire),
            s.seg_graph_misses.load(.acquire),
            s.seg_graph_replays.load(.acquire),
            s.seg_graph_invalidations.load(.acquire),
            s.seg_graph_evictions.load(.acquire),
            s.seg_graph_capture_failures.load(.acquire),
        },
    ) catch "{}";
}

/// Canonical `/afd_stats` JSON serializer preserving 100% backward-compatible schemas.
pub fn formatStatsJson(
    a: std.mem.Allocator,
    s: *GlobalStats,
    spec: StatsFormatSpec,
    mac_health: ?MacHealthSnapshot,
) ![]u8 {
    const host_rss = readProcVmRssBytes();
    const vram_peak = s.sampleGpuVramPeak();
    const sha_len = @min(s.worker_tuning_sha_len.load(.acquire), s.worker_tuning_sha_buf.len);
    const tuning_sha = s.worker_tuning_sha_buf[0..sha_len];
    const swap_raw = s.worker_swap_used_mb_x100.load(.acquire);
    const wl_raw = s.worker_wired_limit_mb.load(.acquire);
    const lpm_raw = s.worker_low_power_mode.load(.acquire);
    const worker_extra: WorkerInfoExtra = .{
        .avg_queue_wait_us_x100 = s.worker_avg_queue_wait_us_x100.load(.acquire),
        .avg_inflight_rpcs_x100 = s.worker_avg_inflight_rpcs_x100.load(.acquire),
        .rdma_rtt_us_x100 = s.worker_rdma_rtt_us_x100.load(.acquire),
    };
    var buckets_buf: [640]u8 = undefined;
    const buckets_json = formatRowBucketsJson(&buckets_buf, s);

    var quant_buf: [192]u8 = undefined;
    const local_quant = s.quant_mode.load(.acquire);
    const remote_quant = s.remote_quant_mode.load(.acquire);
    const quant_part = quantFields(&quant_buf, local_quant, if (remote_quant == 0xFFFF_FFFF) local_quant else remote_quant);
    if (spec.style == .bucketed) {
        const calls = s.rpc_calls.load(.acquire);
        const rows = s.rpc_rows.load(.acquire);
        const net_us = s.total_net_us.load(.acquire);
        const gpu_us = s.total_mac_gpu_us.load(.acquire) + s.total_prefill_mac_gpu_us.load(.acquire);
        const wall_us = s.total_mac_wall_us.load(.acquire) + s.total_prefill_mac_wall_us.load(.acquire);
        const health = mac_health orelse MacHealthSnapshot{};
        const ple_str: []const u8 = if (s.ple_mode.load(.acquire) == 1) "nvme" else "rtx_ram";
        const topo_str: []const u8 = switch (s.execution_topology.load(.acquire)) {
            1 => "standalone_gpu",
            2 => "standalone_mac",
            else => "split",
        };
        const active_drafter_id = s.active_drafter.load(.acquire);
        const drafter_str: []const u8 = switch (active_drafter_id) {
            1 => "mtp1",
            2 => "dflash2",
            else => "none",
        };
        const drafter_mode: []const u8 = switch (active_drafter_id) {
            1 => "mtp1",
            2 => "dflash2",
            else => if (s.drafter_enabled.load(.acquire)) "mtp1" else "none",
        };
        const draft_proposed = s.draft_tokens_proposed.load(.acquire);
        const draft_accepted = s.draft_tokens_accepted.load(.acquire);
        const dflash_policy_str: []const u8 = if (s.dflash_policy.load(.acquire) == 1) "fixed" else "adaptive";
        const dflash_props = s.dflash_proposals.load(.acquire);
        const dflash_sum_k = s.dflash_sum_k.load(.acquire);
        const dflash_last_k = s.dflash_last_k.load(.acquire);
        const dflash_rounds = s.dflash_rounds.load(.acquire);
        const dflash_avg_k: f64 = if (dflash_props > 0)
            @as(f64, @floatFromInt(dflash_sum_k)) / @as(f64, @floatFromInt(dflash_props))
        else
            @as(f64, @floatFromInt(dflash_last_k));
        const acc_x = s.drafter_accept_x10000.load(.acquire);
        var acc_buf: [32]u8 = undefined;
        const acc_json: []const u8 = if (acc_x > 0)
            (std.fmt.bufPrint(&acc_buf, "{d:.4}", .{@as(f64, @floatFromInt(acc_x)) / 10000.0}) catch "null")
        else if (draft_proposed > 0)
            (std.fmt.bufPrint(&acc_buf, "{d:.4}", .{@as(f64, @floatFromInt(draft_accepted)) / @as(f64, @floatFromInt(draft_proposed))}) catch "null")
        else
            "null";

        const mac_wired_raw = s.worker_mac_wired_gib_x1000.load(.acquire);
        const phys_peak_b = if (health.phys_peak_bytes > 0) health.phys_peak_bytes else s.mac_phys_peak_bytes.load(.acquire);
        const mac_wired_gib: f64 = if (mac_wired_raw >= 0)
            @as(f64, @floatFromInt(mac_wired_raw)) / 1000.0
        else
            @as(f64, @floatFromInt(phys_peak_b)) / (1024.0 * 1024.0 * 1024.0);
        var worker_info_buf: [384]u8 = undefined;
        const worker_info_json = formatWorkerInfoJsonEx(&worker_info_buf, mac_wired_gib, swap_raw, lpm_raw, wl_raw, tuning_sha, worker_extra);

        const health_json = try std.fmt.allocPrint(
            a,
            "{{\"status\":{d},\"num_remote_layers\":{d},\"metal_active_bytes\":{d},\"metal_peak_bytes\":{d},\"phys_cur_bytes\":{d},\"phys_peak_bytes\":{d},\"reserve_overflows\":{d},\"max_mid_pass_growth\":{d},\"moe_calls\":{d}}}",
            .{
                health.status,
                health.num_remote_layers,
                health.metal_active_bytes,
                health.metal_peak_bytes,
                health.phys_cur_bytes,
                health.phys_peak_bytes,
                health.reserve_overflows,
                health.max_mid_pass_growth,
                health.moe_calls,
            },
        );
        defer a.free(health_json);

        var seg_graph_buf: [256]u8 = undefined;
        const seg_graph_json = formatSegmentGraphJson(&seg_graph_buf, s);
        var kv_part_buf: [128]u8 = undefined;
        const kv_part = std.fmt.bufPrint(
            &kv_part_buf,
            "\"kv_pages_used\":{d},\"kv_pages_total\":{d},\"kv_prefix_shared_pages\":{d},",
            .{
                s.kv_pages_used.load(.acquire),
                s.kv_pages_total.load(.acquire),
                s.kv_prefix_shared_pages.load(.acquire),
            },
        ) catch "";

        const active_val = s.active.load(.acquire);
        var hdr_part_buf: [512]u8 = undefined;
        const hdr_part = std.fmt.bufPrint(
            &hdr_part_buf,
            "\"stats_schema\":1,\"telemetry_version\":{d},\"schedule_family\":\"{s}\",\"active\":{},\"family\":\"{s}\",",
            .{ TELEMETRY_VERSION, spec.schedule_family, active_val, spec.family_name },
        ) catch (if (active_val) "\"stats_schema\":1,\"telemetry_version\":2,\"active\":true,\"family\":\"\"," else "\"stats_schema\":1,\"telemetry_version\":2,\"active\":false,\"family\":\"\",");

        return std.fmt.allocPrint(
            a,
            "{{{s}\"execution_topology\":\"{s}\",\"active_drafter\":\"{s}\",\"draft_tokens_proposed\":{d},\"draft_tokens_accepted\":{d},\"dflash_policy\":\"{s}\",\"dflash_avg_k\":{d:.2},\"dflash_last_k\":{d},\"dflash_rounds\":{d},{s},\"local_layers\":{d},\"remote_layers\":{d},\"local_layer_mask\":\"0x{x}\",\"ple_offload\":\"{s}\",\"ple_bytes\":{d},\"gpu_vram_peak_bytes\":{d},\"host_rss_bytes\":{d},\"gpu_power_w\":null,\"gpu_throttle_reasons\":null,\"drafter_mode\":\"{s}\",\"drafter_accept_rate\":{s},\"cuda_tuning_loaded\":{},\"cuda_gemv_bf16_nw\":{d},\"cuda_segment_graphs\":{s},{s}\"calls\":{d},\"rows\":{d},\"avg_net_us\":{d:.2},\"avg_mac_gpu_us\":{d:.2},\"avg_mac_wall_us\":{d:.2},\"row_buckets\":{s},\"worker_info\":{s},\"mac_health\":{s}}}",
            .{
                hdr_part,
                topo_str,
                drafter_str,
                draft_proposed,
                draft_accepted,
                dflash_policy_str,
                dflash_avg_k,
                dflash_last_k,
                dflash_rounds,
                quant_part,
                s.local_layers.load(.acquire),
                s.remote_layers.load(.acquire),
                s.local_mask.load(.acquire),
                ple_str,
                s.ple_bytes.load(.acquire),
                vram_peak,
                host_rss,
                drafter_mode,
                acc_json,
                s.cuda_tuning_loaded.load(.acquire),
                s.cuda_gemv_bf16_nw.load(.acquire),
                seg_graph_json,
                kv_part,
                calls,
                rows,
                bucketAvg(net_us, calls),
                bucketAvg(gpu_us, calls),
                bucketAvg(wall_us, calls),
                buckets_json,
                worker_info_json,
                health_json,
            },
        );
    }

    // Standard schema (used by mask-split, prefix-split, and compact-prefix coordinators).
    const calls = s.rpc_calls.load(.monotonic);
    const dec_calls = s.decode_rpc_calls.load(.monotonic);
    const rtt_us = s.total_wire_rtt_us.load(.monotonic);
    const gpu_us = s.total_mac_gpu_us.load(.monotonic);
    const wall_us = s.total_mac_wall_us.load(.monotonic);
    const hlen = @min(s.host_len.load(.acquire), s.host_buf.len);
    const host = s.host_buf[0..hlen];
    const div: f64 = if (dec_calls > 0) @floatFromInt(dec_calls) else 1.0;

    var split_buf: [128]u8 = undefined;
    const split_prefix: []const u8 = if (spec.include_local_mask) blk: {
        const lo = s.local_mask.load(.acquire);
        const hi = s.local_mask_hi.load(.acquire);
        break :blk std.fmt.bufPrint(
            &split_buf,
            "\"local_mask\":\"0x{x}\",\"local_layer_mask_lo\":\"0x{x}\",\"local_layer_mask_hi\":\"0x{x}\",",
            .{ lo, lo, hi },
        ) catch "";
    } else if (spec.include_start_layer)
        (std.fmt.bufPrint(&split_buf, "\"start_layer\":{d},", .{s.start_layer.load(.monotonic)}) catch "")
    else
        "";

    var host_vram_drafter_buf: [320]u8 = undefined;
    const host_vram_drafter_part: []const u8 = if (spec.include_host_vram_drafter_worker) blk: {
        const drafter_on = s.drafter_enabled.load(.acquire);
        const drafter_mode_str: []const u8 = if (drafter_on) spec.drafter_label else "none";
        const draft_proposed = s.draft_tokens_proposed.load(.monotonic);
        const draft_accepted = s.draft_tokens_accepted.load(.monotonic);
        var acc_buf: [32]u8 = undefined;
        const acc_json: []const u8 = if (drafter_on and draft_proposed > 0)
            (std.fmt.bufPrint(&acc_buf, "{d:.4}", .{@as(f64, @floatFromInt(draft_accepted)) / @as(f64, @floatFromInt(draft_proposed))}) catch "null")
        else
            "null";
        break :blk std.fmt.bufPrint(
            &host_vram_drafter_buf,
            "\"gpu_vram_peak_bytes\":{d},\"host_rss_bytes\":{d},\"gpu_power_w\":null,\"gpu_throttle_reasons\":null,\"drafter_mode\":\"{s}\",\"drafter_accept_rate\":{s},\"draft_tokens_proposed\":{d},\"draft_tokens_accepted\":{d},",
            .{ vram_peak, host_rss, drafter_mode_str, acc_json, draft_proposed, draft_accepted },
        ) catch "";
    } else "";

    var comp_buf: [48]u8 = undefined;
    const comp_part: []const u8 = if (spec.include_prefill_compress)
        (std.fmt.bufPrint(&comp_buf, "\"prefill_compress_enabled\":{},", .{s.prefill_compress_enabled.load(.monotonic)}) catch "")
    else
        "";

    var sim32_buf: [48]u8 = undefined;
    const sim32_part: []const u8 = if (spec.include_simulate_32gb)
        (std.fmt.bufPrint(&sim32_buf, "\"simulate_32gb\":{},", .{s.simulate_32gb.load(.monotonic)}) catch "")
    else
        "";

    var worker_suffix_buf: [448]u8 = undefined;
    const worker_suffix: []const u8 = if (spec.include_host_vram_drafter_worker) blk: {
        const mac_wired_raw = s.worker_mac_wired_gib_x1000.load(.acquire);
        const mac_wired_gib: f64 = if (mac_wired_raw >= 0)
            @as(f64, @floatFromInt(mac_wired_raw)) / 1000.0
        else
            @as(f64, @floatFromInt(s.mac_phys_cur_bytes.load(.monotonic))) / (1024.0 * 1024.0 * 1024.0);
        var wi_buf: [384]u8 = undefined;
        const wi = formatWorkerInfoJsonEx(&wi_buf, mac_wired_gib, swap_raw, lpm_raw, wl_raw, tuning_sha, worker_extra);
        break :blk std.fmt.bufPrint(&worker_suffix_buf, ",\"worker_info\":{s}", .{wi}) catch "";
    } else "";

    var seg_graph_std_buf: [256]u8 = undefined;
    const seg_graph_std_json = formatSegmentGraphJson(&seg_graph_std_buf, s);
    var kv_part_buf: [128]u8 = undefined;
    const kv_part = std.fmt.bufPrint(
        &kv_part_buf,
        "\"kv_pages_used\":{d},\"kv_pages_total\":{d},\"kv_prefix_shared_pages\":{d},",
        .{
            s.kv_pages_used.load(.acquire),
            s.kv_pages_total.load(.acquire),
            s.kv_prefix_shared_pages.load(.acquire),
        },
    ) catch "";
    var wire_part_buf: [128]u8 = undefined;
    const wire_part = std.fmt.bufPrint(
        &wire_part_buf,
        "\"avg_decode_wire_rtt_us\":{d:.1},\"avg_decode_recv_blocked_us\":{d:.1},",
        .{
            @as(f64, @floatFromInt(rtt_us)) / div,
            @as(f64, @floatFromInt(s.total_recv_blocked_us.load(.monotonic))) / div,
        },
    ) catch "";

    const std_active = s.active.load(.acquire);
    var std_hdr_buf: [512]u8 = undefined;
    const std_hdr = std.fmt.bufPrint(
        &std_hdr_buf,
        "\"stats_schema\":1,\"telemetry_version\":{d},\"schedule_family\":\"{s}\",\"active\":{},\"model\":\"{s}\",{s},",
        .{ TELEMETRY_VERSION, spec.schedule_family, std_active, spec.model_name, quant_part },
    ) catch (if (std_active) "\"stats_schema\":1,\"telemetry_version\":2,\"active\":true,\"model\":\"\"," else "\"stats_schema\":1,\"telemetry_version\":2,\"active\":false,\"model\":\"\",");

    return std.fmt.allocPrint(
        a,
        "{{{s}{s}\"local_layers\":{d},\"remote_layers\":{d},\"remote_host\":\"{s}\",\"remote_port\":{d},{s}\"pingpong_enabled\":{},\"overlap_shared_enabled\":{},{s}\"fp8_wire_enabled\":{},\"fp8_wire_calls\":{d},{s}\"cuda_segment_graphs\":{s},{s}\"rpc_calls\":{d},\"decode_rpc_calls\":{d},\"prefill_rpc_calls\":{d},\"pingpong_calls\":{d},\"rpc_rows\":{d},{s}\"avg_decode_mac_gpu_us\":{d:.1},\"avg_decode_mac_wall_us\":{d:.1},\"tx_bytes\":{d},\"rx_bytes\":{d},\"mac_metal_active_bytes\":{d},\"mac_metal_peak_bytes\":{d},\"mac_phys_cur_bytes\":{d},\"mac_reserve_overflows\":{d},\"mac_max_mid_pass_growth\":{d},\"row_buckets\":{s}{s}}}",
        .{
            std_hdr,
            split_prefix,
            s.local_layers.load(.monotonic),
            s.remote_layers.load(.monotonic),
            host,
            s.port.load(.monotonic),
            host_vram_drafter_part,
            s.pingpong_enabled.load(.monotonic),
            s.overlap_shared_enabled.load(.monotonic),
            comp_part,
            s.fp8_wire_enabled.load(.monotonic),
            s.fp8_wire_calls.load(.monotonic),
            sim32_part,
            seg_graph_std_json,
            kv_part,
            calls,
            dec_calls,
            s.prefill_rpc_calls.load(.monotonic),
            s.pingpong_calls.load(.monotonic),
            s.rpc_rows.load(.monotonic),
            wire_part,
            @as(f64, @floatFromInt(gpu_us)) / div,
            @as(f64, @floatFromInt(wall_us)) / div,
            s.total_tx_bytes.load(.monotonic),
            s.total_rx_bytes.load(.monotonic),
            s.mac_metal_active_bytes.load(.monotonic),
            s.mac_metal_peak_bytes.load(.monotonic),
            s.mac_phys_cur_bytes.load(.monotonic),
            s.mac_reserve_overflows.load(.monotonic),
            s.mac_max_mid_pass_growth.load(.monotonic),
            buckets_json,
            worker_suffix,
        },
    );
}

// ============================================================================
// Unit Tests (`zig test -lc coordinators/common/stats_http.zig`)
// ============================================================================

test "shouldBindLan requires both non-empty API key and explicit LAN opt-in" {
    try std.testing.expect(!shouldBindLan(null, null));
    try std.testing.expect(!shouldBindLan("", "1"));
    try std.testing.expect(!shouldBindLan("secret", null));
    try std.testing.expect(!shouldBindLan("secret", ""));
    try std.testing.expect(!shouldBindLan("secret", "0"));
    try std.testing.expect(!shouldBindLan("secret", "false"));
    try std.testing.expect(shouldBindLan("secret", "1"));
    try std.testing.expect(shouldBindLan("secret", "true"));
    try std.testing.expect(shouldBindLan("secret", "TRUE"));
}

test "extractHeaderBlock rejects truncated, LF-only, and bare-CR requests" {
    const ok = try extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\n\r\n", 4096);
    try std.testing.expectEqualStrings("GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131", ok);

    var big: [4096]u8 = undefined;
    @memset(&big, 'A');
    @memcpy(big[0..16], "GET /afd_stats?x");
    try std.testing.expectError(error.HeadersTooLarge, extractHeaderBlock(&big, big.len));

    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\nHost: evil.example\n\n", 4096),
    );
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\nHost: evil.example\r\n\r\n", 4096),
    );
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\rHost: evil.example\r\n\r\n", 4096),
    );
    try std.testing.expectError(
        error.BadRequest,
        extractHeaderBlock("GET /afd_stats HTTP/1.1\r\nHost: localhost\r\n", 4096),
    );
}

test "hasNonLoopbackHostHeader enforces strict single IPv4 loopback Host" {
    const allowed = [_][]const u8{
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1",
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: 127.0.0.1.:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost",
        "GET /afd_stats HTTP/1.1\r\nHost: LOCALHOST:28131",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost.:28131",
    };
    for (allowed) |req| {
        try std.testing.expect(!hasNonLoopbackHostHeader(req));
    }

    const rejected = [_][]const u8{
        "GET /afd_stats HTTP/1.1\r\nHost: evil.example",
        "GET /afd_stats HTTP/1.1\r\nHost: evil.example:28131",
        "GET /afd_stats HTTP/1.1\r\nAccept: */*",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost\r\nHost: evil.example",
        "GET /afd_stats HTTP/1.1\r\nHost : localhost",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost\r\n evil.example",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost..",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:0",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:99999",
        "GET /afd_stats HTTP/1.1\r\nHost: localhost:abc",
        "GET /afd_stats HTTP/1.1\r\nHost: [::1]:28131",
    };
    for (rejected) |req| {
        try std.testing.expect(hasNonLoopbackHostHeader(req));
    }
}

test "hasOriginHeader catches Origin, whitespace-before-colon, and obs-fold" {
    try std.testing.expect(!hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\nOrigin: http://evil.example"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\nOrigin : http://evil.example"));
    try std.testing.expect(hasOriginHeader("POST /afd_reset_stats HTTP/1.1\r\nHost: 127.0.0.1:28131\r\n obs-fold"));
}

test "hasValidApiKey verifies exact constant-time Bearer token" {
    const req_ok = "GET /afd_stats HTTP/1.1\r\nHost: 192.0.2.10:28131\r\nAuthorization: Bearer top-secret-key";
    try std.testing.expect(hasValidApiKey(req_ok, "top-secret-key"));
    try std.testing.expect(!hasValidApiKey(req_ok, "top-secret-keY"));
    try std.testing.expect(!hasValidApiKey(req_ok, ""));
    try std.testing.expect(!hasValidApiKey(
        "GET /afd_stats HTTP/1.1\r\nHost: 192.0.2.10:28131\r\nAuthorization : Bearer top-secret-key",
        "top-secret-key",
    ));
}

test "formatStatsJson emits valid JSON across standard and bucketed specs" {
    const a = std.testing.allocator;
    var st: GlobalStats = .{};
    st.active.store(true, .release);
    st.local_layers.store(3, .release);
    st.remote_layers.store(2, .release);
    st.local_mask.store(0x7, .release);
    st.start_layer.store(3, .release);
    st.setHost("127.0.0.1", 29950);
    st.setDrafterEnabled(true);
    st.recordDraftRound(10, 7);
    st.setKvPoolStats(18, 64, 6);
    st.recordRpc(1, false, 420, 120, 210, 300);

    const s_mask = try formatStatsJson(a, &st, .{
        .style = .standard,
        .model_name = "Synthetic-Mask",
        .drafter_label = "draft",
        .include_local_mask = true,
        .include_prefill_compress = true,
    }, null);
    defer a.free(s_mask);
    const p1 = try std.json.parseFromSlice(std.json.Value, a, s_mask, .{});
    defer p1.deinit();
    try std.testing.expectEqual(@as(i64, 1), p1.value.object.get("stats_schema").?.integer);
    try std.testing.expect(!p1.value.object.get("experimental").?.bool);
    try std.testing.expectEqualStrings("0x7", p1.value.object.get("local_mask").?.string);
    try std.testing.expectEqual(@as(i64, 18), p1.value.object.get("kv_pages_used").?.integer);
    try std.testing.expectEqual(@as(i64, 64), p1.value.object.get("kv_pages_total").?.integer);
    try std.testing.expectEqual(@as(i64, 6), p1.value.object.get("kv_prefix_shared_pages").?.integer);

    const s_bucket = try formatStatsJson(a, &st, .{
        .style = .bucketed,
        .family_name = "synthetic_moe",
    }, .{ .status = 0, .num_remote_layers = 2, .moe_calls = 1 });
    defer a.free(s_bucket);
    const p2 = try std.json.parseFromSlice(std.json.Value, a, s_bucket, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("synthetic_moe", p2.value.object.get("family").?.string);
    try std.testing.expect(p2.value.object.get("row_buckets") != null);
    try std.testing.expect(p2.value.object.get("mac_health") != null);
    try std.testing.expectEqual(@as(i64, 18), p2.value.object.get("kv_pages_used").?.integer);
    try std.testing.expectEqual(@as(i64, 64), p2.value.object.get("kv_pages_total").?.integer);
    try std.testing.expectEqual(@as(i64, 6), p2.value.object.get("kv_prefix_shared_pages").?.integer);
    try std.testing.expectEqual(false, p2.value.object.get("dual_quant").?.bool);
    try std.testing.expect(!p2.value.object.get("experimental").?.bool);

    // Explicit dual-quant telemetry (CUDA BF16 + Mac FP8)
    st.quant_mode.store(3, .release);
    st.remote_quant_mode.store(2, .release);
    st.dual_quant.store(true, .release);
    const s_dual = try formatStatsJson(a, &st, .{
        .style = .bucketed,
        .family_name = "synthetic_moe",
    }, .{ .status = 0, .num_remote_layers = 2, .moe_calls = 1 });
    defer a.free(s_dual);
    const p3 = try std.json.parseFromSlice(std.json.Value, a, s_dual, .{});
    defer p3.deinit();
    try std.testing.expectEqualStrings("bf16", p3.value.object.get("quant").?.string);
    try std.testing.expectEqualStrings("bf16", p3.value.object.get("local_quant").?.string);
    try std.testing.expectEqualStrings("fp8", p3.value.object.get("remote_quant").?.string);
    try std.testing.expectEqual(true, p3.value.object.get("dual_quant").?.bool);
    try std.testing.expect(p3.value.object.get("experimental").?.bool);
}

test "GlobalStats.initWithDefaults preserves never-initialized /afd_stats fields" {
    const a = std.testing.allocator;
    var st = GlobalStats.initWithDefaults(.{
        .local_layers = 17,
        .port = 29951,
        .quant_mode = 2,
        .prefill_compress_enabled = true,
    });
    const out = try formatStatsJson(a, &st, .{
        .style = .standard,
        .model_name = "Synthetic-Uninit",
        .include_prefill_compress = true,
        .include_simulate_32gb = true,
        .include_host_vram_drafter_worker = false,
    }, null);
    defer a.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(false, parsed.value.object.get("active").?.bool);
    try std.testing.expectEqual(@as(i64, 17), parsed.value.object.get("local_layers").?.integer);
    try std.testing.expectEqual(@as(i64, 29951), parsed.value.object.get("remote_port").?.integer);
    try std.testing.expectEqual(true, parsed.value.object.get("prefill_compress_enabled").?.bool);
    try std.testing.expect(parsed.value.object.get("worker_info") == null);
}

test "routeAfdPath and formatCAbiStatsJson handle all sidecar routes and valid JSON" {
    try std.testing.expectEqual(AfdRoute.stats, routeAfdPath("/afd_stats"));
    try std.testing.expectEqual(AfdRoute.stats, routeAfdPath("/health"));
    try std.testing.expectEqual(AfdRoute.reset_stats, routeAfdPath("/afd_reset_stats"));
    try std.testing.expectEqual(AfdRoute.config, routeAfdPath("/afd_config"));
    try std.testing.expectEqual(AfdRoute.not_found, routeAfdPath("/unknown"));

    const MockHealth = struct {
        ok: u32 = 1,
        local_layers: u32 = 9,
        max_slots: u32 = 8,
        max_context: u32 = 1048576,
        transport: u32 = 0,
        pingpong: u32 = 1,
        intra_pingpong: u32 = 1,
        active_snapshots: u32 = 2,
        gpu_alloc_bytes: [2]u64 = .{ 1000, 2000 },
        gpu_vram_used_bytes: [2]u64 = .{ 3000, 4000 },
        gpu_vram_peak_bytes: [2]u64 = .{ 5000, 6000 },
        gpu_vram_total_bytes: [2]u64 = .{ 7000, 8000 },
        host_rss_bytes: u64 = 9000,
        host_hwm_bytes: u64 = 10000,
        engram_bytes: u64 = 0,
        snapshot_bytes: u64 = 11000,
        mac_worker_pid: u32 = 42,
        mac_start_layer: u32 = 9,
        mac_simulate_256gb: u32 = 0,
        mac_metal_active_bytes: u64 = 12000,
        mac_metal_peak_bytes: u64 = 13000,
        mac_metal_limit_bytes: u64 = 14000,
        mac_phys_cur_bytes: u64 = 15000,
        mac_phys_peak_bytes: u64 = 16000,
        mac_reserve_overflows: u64 = 0,
        mac_max_mid_pass_growth: u64 = 0,
        window_calls: u64 = 10,
        window_rows: u64 = 40,
        pingpong_calls: u64 = 5,
        prefill_calls: u64 = 2,
        dspark_calls: u64 = 8,
        us_engram: u64 = 0,
        us_l0_to_k: u64 = 100,
        us_upper_total: u64 = 200,
        us_rtx_upper_only: u64 = 50,
        us_mac_gpu: u64 = 300,
        us_mac_wall: u64 = 350,
        us_wire_rtt: u64 = 400,
        us_lm_head: u64 = 60,
        us_dspark: u64 = 70,
        us_prefill_lower: u64 = 80,
        us_prefill_upper_rtx: u64 = 90,
        us_prefill_mac_rpc: u64 = 110,
        wire_bytes_tx: u64 = 1234,
        wire_bytes_rx: u64 = 5678,
        fp8_wire_calls: u64 = 0,
        us_overlap_saved: u64 = 120,
        overlap_hidden_ratio: f64 = 0.5,
    };
    const hi: MockHealth = .{};
    var buf: [4096]u8 = undefined;
    const out = formatCAbiStatsJson(&buf, &hi, .{
        .model_type = "synthetic",
        .link_topology = "single_10gbe",
        .dspark_block = 8,
        .dspark_proposals = 4,
        .dspark_sum_k = 24,
        .dspark_last_k = 6,
        .dspark_rounds = 4,
        .dspark_sum_acc = 16,
    });
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 2), parsed.value.object.get("stats_schema").?.integer);
    try std.testing.expect(!parsed.value.object.get("experimental").?.bool);
    try std.testing.expectEqualStrings(SCHEDULE_FAMILY_STAGGERED_CABI, parsed.value.object.get("schedule_family").?.string);
    try std.testing.expectEqualStrings("synthetic", parsed.value.object.get("model_type").?.string);
    try std.testing.expectEqual(@as(i64, 8), parsed.value.object.get("dspark_block").?.integer);
    try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("us_coord_shared_expert").?.integer);
    try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("us_recv_blocked").?.integer);
}

test "standard /afd_stats serializer emits row_buckets, schedule_family, recv_blocked, and extended worker_info" {
    const a = std.testing.allocator;
    var st: GlobalStats = .{};
    st.active.store(true, .release);
    st.setHost("192.0.2.20", 29950);
    st.local_layers.store(20, .monotonic);
    st.remote_layers.store(20, .monotonic);
    st.recordRpc(1, false, 400, 120, 260, 280);
    st.recordRpc(4, false, 600, 150, 410, 450);
    st.recordRpc(8, false, 900, 200, 650, 700);
    st.recordRpc(32, true, 2400, 400, 1800, 2000);
    _ = st.total_recv_blocked_us.fetchAdd(900, .monotonic);
    st.worker_avg_queue_wait_us_x100.store(1850, .release);
    st.worker_avg_inflight_rpcs_x100.store(160, .release);
    st.worker_rdma_rtt_us_x100.store(3925, .release);

    const out = try formatStatsJson(a, &st, .{
        .style = .standard,
        .model_name = "Synthetic-Standard",
        .drafter_label = "dspark",
        .include_local_mask = true,
        .include_host_vram_drafter_worker = true,
    }, null);
    defer a.free(out);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, out, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(@as(i64, TELEMETRY_VERSION), obj.get("telemetry_version").?.integer);
    try std.testing.expectEqualStrings(SCHEDULE_FAMILY_TWO_LANE, obj.get("schedule_family").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 300.0), obj.get("avg_decode_recv_blocked_us").?.float, 0.2);

    const rb = obj.get("row_buckets").?.object;
    try std.testing.expectEqual(@as(i64, 1), rb.get("b1").?.object.get("calls").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 260.0), rb.get("b1").?.object.get("mac_gpu_us").?.float, 0.01);
    try std.testing.expectEqual(@as(i64, 1), rb.get("b2_4").?.object.get("calls").?.integer);
    try std.testing.expectEqual(@as(i64, 1), rb.get("b5_16").?.object.get("calls").?.integer);
    try std.testing.expectEqual(@as(i64, 1), rb.get("b17p").?.object.get("calls").?.integer);

    const wi = obj.get("worker_info").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 18.5), wi.get("avg_queue_wait_us").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 1.6), wi.get("avg_inflight_rpcs").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 39.25), wi.get("rdma_rtt_us").?.float, 0.01);

    // Bucketed serializer also declares schedule_family and telemetry_version uniformly
    const b_out = try formatStatsJson(a, &st, .{ .style = .bucketed, .family_name = "synthetic_bucketed" }, null);
    defer a.free(b_out);
    const b_parsed = try std.json.parseFromSlice(std.json.Value, a, b_out, .{});
    defer b_parsed.deinit();
    try std.testing.expectEqual(@as(i64, TELEMETRY_VERSION), b_parsed.value.object.get("telemetry_version").?.integer);
    try std.testing.expectEqualStrings(SCHEDULE_FAMILY_TWO_LANE, b_parsed.value.object.get("schedule_family").?.string);
}

test "formatCAbiStatsJson preserves C-ABI schema fields and uncensored timers" {
    const CAbiHealth = struct {
        ok: u32 = 1,
        local_layers: u32 = 20,
        max_slots: u32 = 8,
        max_context: u32 = 131072,
        transport: u32 = 0,
        pingpong: u32 = 1,
        intra_pingpong: u32 = 1,
        active_snapshots: u32 = 1,
        gpu_alloc_bytes: [2]u64 = .{ 100, 200 },
        gpu_vram_used_bytes: [2]u64 = .{ 300, 400 },
        gpu_vram_peak_bytes: [2]u64 = .{ 500, 600 },
        gpu_vram_total_bytes: [2]u64 = .{ 700, 800 },
        host_rss_bytes: u64 = 900,
        host_hwm_bytes: u64 = 1000,
        engram_bytes: u64 = 2000,
        snapshot_bytes: u64 = 3000,
        mac_worker_pid: u32 = 777,
        mac_start_layer: u32 = 20,
        mac_simulate_256gb: u32 = 0,
        mac_metal_active_bytes: u64 = 4000,
        mac_metal_peak_bytes: u64 = 5000,
        mac_metal_limit_bytes: u64 = 6000,
        mac_phys_cur_bytes: u64 = 7000,
        mac_phys_peak_bytes: u64 = 8000,
        mac_reserve_overflows: u64 = 0,
        mac_max_mid_pass_growth: u64 = 0,
        window_calls: u64 = 10,
        window_rows: u64 = 50,
        pingpong_calls: u64 = 10,
        prefill_calls: u64 = 1,
        dspark_calls: u64 = 10,
        us_engram: u64 = 50,
        us_l0_to_k: u64 = 5000,
        us_upper_total: u64 = 16000,
        us_rtx_upper_only: u64 = 4200,
        us_coord_shared_expert: u64 = 1300,
        us_mac_gpu: u64 = 14000,
        us_mac_wall: u64 = 15000,
        us_wire_rtt: u64 = 19000,
        us_recv_blocked: u64 = 11500,
        us_lm_head: u64 = 700,
        us_dspark: u64 = 600,
        us_prefill_lower: u64 = 0,
        us_prefill_upper_rtx: u64 = 0,
        us_prefill_mac_rpc: u64 = 0,
        wire_bytes_tx: u64 = 10000,
        wire_bytes_rx: u64 = 10000,
        fp8_wire_calls: u64 = 0,
        us_overlap_saved: u64 = 4500,
        overlap_hidden_ratio: f64 = 0.3,
        window_row_buckets: [5]u64 = .{ 1, 2, 4, 3, 5 },
    };
    const hi: CAbiHealth = .{};
    var wi_buf: [384]u8 = undefined;
    const wi = formatWorkerInfoJsonEx(&wi_buf, 128.5, 0, 0, 0, "abc123", .{
        .avg_queue_wait_us_x100 = 2250,
        .avg_inflight_rpcs_x100 = 185,
        .rdma_rtt_us_x100 = 3800,
    });
    var body_buf: [8192]u8 = undefined;
    const out = formatCAbiStatsJson(&body_buf, &hi, .{
        .model_type = "synthetic_cabi",
        .model_name = "synthetic-cabi-model",
        .total_layers = 40,
        .link_topology = "single_10gbe",
        .schedule_family = SCHEDULE_FAMILY_STAGGERED_CABI,
        .dspark_block = 7,
        .dspark_policy = "adaptive",
        .dspark_proposals = 10,
        .dspark_sum_k = 60,
        .dspark_last_k = 6,
        .dspark_rounds = 10,
        .dspark_sum_acc = 45,
        .worker_info_json = wi,
    });
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, out, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 2), obj.get("stats_schema").?.integer);
    try std.testing.expectEqual(@as(i64, TELEMETRY_VERSION), obj.get("telemetry_version").?.integer);
    try std.testing.expectEqualStrings(SCHEDULE_FAMILY_STAGGERED_CABI, obj.get("schedule_family").?.string);
    try std.testing.expectEqualStrings("synthetic-cabi-model", obj.get("model").?.string);
    try std.testing.expectEqualStrings("synthetic_cabi", obj.get("model_type").?.string);
    try std.testing.expectEqual(@as(i64, 40), obj.get("total_layers").?.integer);
    try std.testing.expectEqual(@as(i64, 1300), obj.get("us_coord_shared_expert").?.integer);
    try std.testing.expectEqual(@as(i64, 11500), obj.get("us_recv_blocked").?.integer);
    try std.testing.expectEqual(@as(i64, 4200), obj.get("us_rtx_upper_only").?.integer);
    try std.testing.expectEqual(@as(i64, 16000), obj.get("us_upper_total").?.integer);
    try std.testing.expectEqual(@as(i64, 700), obj.get("us_lm_head").?.integer);
    try std.testing.expectEqual(@as(i64, 4500), obj.get("us_overlap_saved").?.integer);
    try std.testing.expectEqualStrings("dspark", obj.get("drafter_mode").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), obj.get("drafter_accept_rate").?.float, 0.001);
    try std.testing.expect(obj.get("gpu_power_w").? == .null);
    try std.testing.expect(obj.get("gpu_throttle_reasons").? == .null);
    const wi_obj = obj.get("worker_info").?.object;
    try std.testing.expectApproxEqAbs(@as(f64, 22.5), wi_obj.get("avg_queue_wait_us").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 1.85), wi_obj.get("avg_inflight_rpcs").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 38.0), wi_obj.get("rdma_rtt_us").?.float, 0.01);
    const wrb_obj = obj.get("window_row_buckets").?.object;
    try std.testing.expectEqual(@as(i64, 1), wrb_obj.get("b1").?.integer);
    try std.testing.expectEqual(@as(i64, 2), wrb_obj.get("b2_3").?.integer);
    try std.testing.expectEqual(@as(i64, 4), wrb_obj.get("b4_7").?.integer);
    try std.testing.expectEqual(@as(i64, 3), wrb_obj.get("b8_15").?.integer);
    try std.testing.expectEqual(@as(i64, 5), wrb_obj.get("b16p").?.integer);
}
