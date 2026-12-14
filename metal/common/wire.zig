// SPDX-License-Identifier: Apache-2.0
//! Shared wire protocol constants, packed headers, and exact TCP framing helpers
//! for HybridAFD Apple Silicon Metal 4 workers (`shared_wire`).
const std = @import("std");

pub const AFD_PROTO_VERSION: u32 = 1;
pub const AFD_WIRE_MAGIC: u32 = 0x41464431; // "AFD1" (universal FP4/MXFP4)
pub const AFD2_WIRE_MAGIC: u32 = 0x41464432; // "AFD2" (affine quantized)
pub const AFD3_WIRE_MAGIC: u32 = 0x41464433; // "AFD3" (extended EP/FP4)

pub const AFD_OP_HEALTH: u16 = 1;
pub const AFD_OP_MOE_REQ: u16 = 2;
pub const AFD_OP_MOE_RESP: u16 = 3;
pub const AFD_OP_PING: u16 = 4;
pub const AFD_OP_RESET_STATS: u16 = 5;
pub const AFD_OP_MODEL_INFO: u16 = 6;
pub const AFD_OP_WORKER_INFO: u16 = 7;
pub const AFD_OP_HELLO: u16 = 8;
pub const AFD_OP_BENCH_PROBE: u16 = 9;
pub const AFD_OP_TUNING_DIGEST: u16 = 10;
pub const AFD_OP_EXPERT_CONTRACT: u16 = 11;
pub const AFD_OP_ERR: u16 = 0xFFFF;

pub const AFD_STATUS_OK: u32 = 0;
pub const AFD_STATUS_UNAUTHORIZED: u32 = 1;
pub const AFD_STATUS_INVALID_REQ: u32 = 2;
pub const AFD_STATUS_INTERNAL_ERR: u32 = 3;
pub const AFD_STATUS_BUSY: u32 = 4;

pub const AFD_FLAG_NONE: u16 = 0x0000;
pub const AFD_FLAG_ZSTD_SHUFFLE: u16 = 0x0001;
pub const AFD_FLAG_PREFILL: u16 = 0x0002;
pub const AFD_FLAG_ZLIB_SHUFFLE: u16 = 0x0004;
pub const AFD_FLAG_FP8_WIRE: u16 = 0x0008;
pub const AFD_FLAG_WTS_PRESCALED: u16 = 0x0010;
pub const AFD_FLAG_DUAL_STRIPED: u16 = 0x0020;
pub const AFD_FLAG_DUAL_BROADCAST: u16 = 0x0040;
pub const AFD_FLAG_PARTIAL_ALL_ZERO: u16 = 0x0080;

pub const AFD_QUANT_MXFP4: u32 = 0;
pub const AFD_QUANT_NVFP4: u32 = 1;
pub const AFD_QUANT_FP8B128: u32 = 2;
pub const AFD_QUANT_BF16: u32 = 3;
pub const AFD_QUANT_FP8_PER_TENSOR: u32 = 4;

pub const AFD_FP8_WIRE_MIN_ROWS: u32 = 33;
pub const AFD_HELLO_MAX_TOKEN_LEN: usize = 256;
pub const AFD_MAX_CTRL_PAYLOAD: usize = 65536;
pub const AFD_MAX_BENCH_PROBE_BYTES: u32 = 4 * 1024 * 1024;
pub const AFD_PROBE_IDLE_WINDOW_NS: u64 = 5_000_000_000;
pub const AFD_TUNING_DIGEST_MAX_REQ_LEN: usize = 256;

pub const AFD_CAP_NONE: u32 = 0;
pub const AFD_CAP_FP8_WIRE: u32 = 1 << 0;
pub const AFD_CAP_GROUPED_PREFILL: u32 = 1 << 1;
pub const AFD_CAP_PINGPONG: u32 = 1 << 2;
pub const AFD_CAP_WORKER_INFO: u32 = 1 << 3;
pub const AFD_CAP_AUTH_REQUIRED: u32 = 1 << 4;
pub const AFD_CAP_DUAL_STRIPED: u32 = 1 << 5;
pub const AFD_CAP_BENCH_PROBE: u32 = 1 << 6;
pub const AFD_CAP_TUNING_DIGEST: u32 = 1 << 7;
pub const AFD_CAP_EXPERT_CONTRACT: u32 = 1 << 9;
pub const AFD_CAP_PROBE_ONLY: u32 = 1 << 8;

pub const AFD_BENCH_PROBE_ECHO_RTT: u32 = 0;
pub const AFD_BENCH_PROBE_UPLINK_SINK: u32 = 1;
pub const AFD_BENCH_PROBE_DOWNLINK_SRC: u32 = 2;
pub const AFD_BENCH_PROBE_BIDIR_ECHO: u32 = 3;
pub const AFD_BENCH_PROBE_FLAG_TOUCH: u32 = 1 << 0;

pub const SO_NOSIGPIPE: u32 = 0x1022;

pub const WireHdr = extern struct {
    magic: u32 align(1),
    op: u16 align(1),
    flags: u16 align(1),
    seq_id: u32 align(1),
    payload_len: u32 align(1),
};

pub const MoeReqMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
};

pub const MoeRespMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
    status: u32 align(1),
    mac_gpu_us: u32 align(1),
    mac_wall_us: u32 align(1),
};

pub const HealthResp = extern struct {
    status: u32 align(1),
    start_layer: u32 align(1),
    num_layers: u32 align(1),
    max_microbatches: u32 align(1),
    max_decode_rows: u32 align(1),
    max_prefill_rows: u32 align(1),
    simulate_256gb: u32 align(1),
    worker_pid: u32 align(1),
    metal_active_bytes: u64 align(1),
    metal_peak_bytes: u64 align(1),
    metal_limit_bytes: u64 align(1),
    phys_cur_bytes: u64 align(1),
    phys_peak_bytes: u64 align(1),
    phys_limit_bytes: u64 align(1),
    scratch_arena_bytes: u64 align(1),
    reserve_cap_bytes: u64 align(1),
    moe_calls: u64 align(1),
    moe_rows_total: u64 align(1),
    reserve_overflows: u64 align(1),
    max_mid_pass_growth: u64 align(1),
    total_gpu_us: u64 align(1),
    total_wall_us: u64 align(1),
};

pub const Afd3HealthResp = extern struct {
    status: u32 align(1),
    num_remote_layers: u32 align(1),
    max_microbatches: u32 align(1),
    max_decode_rows: u32 align(1),
    max_prefill_rows: u32 align(1),
    worker_pid: u32 align(1),
    remote_mask: u64 align(1),
    metal_active_bytes: u64 align(1),
    metal_peak_bytes: u64 align(1),
    metal_limit_bytes: u64 align(1),
    phys_cur_bytes: u64 align(1),
    phys_peak_bytes: u64 align(1),
    phys_limit_bytes: u64 align(1),
    scratch_arena_bytes: u64 align(1),
    reserve_cap_bytes: u64 align(1),
    moe_calls: u64 align(1),
    moe_rows_total: u64 align(1),
    reserve_overflows: u64 align(1),
    max_mid_pass_growth: u64 align(1),
    total_gpu_us: u64 align(1),
    total_wall_us: u64 align(1),
};

pub const HelloResp = extern struct {
    status: u32 align(1),
    wire_version: u32 align(1),
};

pub const ModelInfoResp = extern struct {
    hidden_dim: u32 align(1),
    inter_dim: u32 align(1),
    num_experts: u32 align(1),
    topk: u32 align(1),
    total_layers: u32 align(1),
    fp4_mode: u32 align(1),
    cap_flags: u32 align(1),
    wire_version: u32 align(1),
};

pub const BenchProbeReq = extern struct {
    probe_kind: u32 align(1),
    tx_bytes: u32 align(1),
    rx_bytes: u32 align(1),
    flags: u32 align(1),
};

pub const BenchProbeResp = extern struct {
    status: u32 align(1),
    rx_bytes: u32 align(1),
    worker_recv_ns: u64 align(1),
};

comptime {
    if (@sizeOf(BenchProbeReq) != 16) @compileError("BenchProbeReq must be 16 bytes");
    if (@sizeOf(BenchProbeResp) != 16) @compileError("BenchProbeResp must be 16 bytes");
}

pub fn validateBenchProbeReq(frame_payload_len: u32, req: BenchProbeReq) !void {
    if (req.probe_kind > AFD_BENCH_PROBE_BIDIR_ECHO) return error.InvalidProbeKind;
    if (req.tx_bytes > AFD_MAX_BENCH_PROBE_BYTES) return error.TxBytesExceeded;
    if (req.rx_bytes > AFD_MAX_BENCH_PROBE_BYTES) return error.RxBytesExceeded;
    const expected_len: u64 = @as(u64, @sizeOf(BenchProbeReq)) + @as(u64, req.tx_bytes);
    if (@as(u64, frame_payload_len) != expected_len) return error.FrameLengthMismatch;
}

pub fn isBenchProbeIdle(active_rpcs: u32, last_rpc_ns: u64, now_ns: u64) bool {
    if (active_rpcs > 0) return false;
    if (last_rpc_ns == 0) return true;
    const elapsed = if (now_ns >= last_rpc_ns) now_ns - last_rpc_ns else 0;
    return elapsed >= AFD_PROBE_IDLE_WINDOW_NS;
}

pub fn isSafeSelectorIdent(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    for (s) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

pub const TuningDigestSelector = struct {
    quant: []const u8,
    shape: []const u8,
};

fn parseSimpleJsonStringField(raw: []const u8, key: []const u8) ?[]const u8 {
    var pat_buf: [32]u8 = undefined;
    if (key.len + 2 > pat_buf.len) return null;
    pat_buf[0] = '"';
    @memcpy(pat_buf[1 .. 1 + key.len], key);
    pat_buf[1 + key.len] = '"';
    const pat = pat_buf[0 .. key.len + 2];
    const k = std.mem.indexOf(u8, raw, pat) orelse return null;
    var i = k + pat.len;
    while (i < raw.len and (raw[i] == ' ' or raw[i] == '\t' or raw[i] == '\r' or raw[i] == '\n')) : (i += 1) {}
    if (i >= raw.len or raw[i] != ':') return null;
    i += 1;
    while (i < raw.len and (raw[i] == ' ' or raw[i] == '\t' or raw[i] == '\r' or raw[i] == '\n')) : (i += 1) {}
    if (i >= raw.len or raw[i] != '"') return null;
    const start = i + 1;
    i = start;
    while (i < raw.len and raw[i] != '"') : (i += 1) {
        if (raw[i] == '\\' or raw[i] < 0x20) return null;
    }
    if (i >= raw.len) return null;
    return raw[start..i];
}

pub fn parseTuningDigestSelector(raw: []const u8) !TuningDigestSelector {
    if (raw.len == 0 or raw.len > AFD_TUNING_DIGEST_MAX_REQ_LEN) return error.InvalidSelectorLen;
    var trimmed = raw;
    while (trimmed.len > 0 and (trimmed[0] == ' ' or trimmed[0] == '\t' or trimmed[0] == '\r' or trimmed[0] == '\n')) : (trimmed = trimmed[1..]) {}
    while (trimmed.len > 0 and (trimmed[trimmed.len - 1] == ' ' or trimmed[trimmed.len - 1] == '\t' or trimmed[trimmed.len - 1] == '\r' or trimmed[trimmed.len - 1] == '\n')) : (trimmed = trimmed[0 .. trimmed.len - 1]) {}
    if (trimmed.len < 2 or trimmed[0] != '{' or trimmed[trimmed.len - 1] != '}') return error.InvalidSelectorJson;
    const quant = parseSimpleJsonStringField(trimmed, "quant") orelse return error.MissingQuant;
    const shape = parseSimpleJsonStringField(trimmed, "shape") orelse return error.MissingShape;
    if (!isSafeSelectorIdent(quant)) return error.InvalidQuantIdent;
    if (!isSafeSelectorIdent(shape)) return error.InvalidShapeIdent;
    return .{ .quant = quant, .shape = shape };
}

pub fn readExact(fd: c_int, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const n = std.c.read(fd, dst[off..].ptr, dst.len - off);
        if (n == 0) return error.EndOfStream;
        if (n < 0) {
            const err = std.c.errno(n);
            if (err == .INTR) continue;
            return error.ReadFailed;
        }
        off += @intCast(n);
    }
}

pub fn writeAll(fd: c_int, src: []const u8) !void {
    var off: usize = 0;
    while (off < src.len) {
        const n = std.c.write(fd, src[off..].ptr, src.len - off);
        if (n <= 0) {
            const err = std.c.errno(n);
            if (err == .INTR) continue;
            return error.WriteFailed;
        }
        off += @intCast(n);
    }
}

test "wire struct sizes match proto/afd_protocol.h ABI" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(WireHdr));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeReqMeta));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(MoeRespMeta));
    try std.testing.expectEqual(@as(usize, 144), @sizeOf(HealthResp));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(HelloResp));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(ModelInfoResp));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BenchProbeReq));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BenchProbeResp));
}

test "bench probe validation, idle window, and tuning digest selector safety" {
    try validateBenchProbeReq(16 + 4096, .{
        .probe_kind = AFD_BENCH_PROBE_BIDIR_ECHO,
        .tx_bytes = 4096,
        .rx_bytes = 4096,
        .flags = AFD_BENCH_PROBE_FLAG_TOUCH,
    });
    try validateBenchProbeReq(16 + AFD_MAX_BENCH_PROBE_BYTES, .{
        .probe_kind = AFD_BENCH_PROBE_UPLINK_SINK,
        .tx_bytes = AFD_MAX_BENCH_PROBE_BYTES,
        .rx_bytes = 0,
        .flags = 0,
    });
    try std.testing.expectError(error.InvalidProbeKind, validateBenchProbeReq(16, .{
        .probe_kind = 4,
        .tx_bytes = 0,
        .rx_bytes = 0,
        .flags = 0,
    }));
    try std.testing.expectError(error.TxBytesExceeded, validateBenchProbeReq(16 + AFD_MAX_BENCH_PROBE_BYTES + 1, .{
        .probe_kind = 1,
        .tx_bytes = AFD_MAX_BENCH_PROBE_BYTES + 1,
        .rx_bytes = 0,
        .flags = 0,
    }));
    try std.testing.expectError(error.RxBytesExceeded, validateBenchProbeReq(16, .{
        .probe_kind = 2,
        .tx_bytes = 0,
        .rx_bytes = AFD_MAX_BENCH_PROBE_BYTES + 1,
        .flags = 0,
    }));
    try std.testing.expectError(error.FrameLengthMismatch, validateBenchProbeReq(16 + 100, .{
        .probe_kind = 0,
        .tx_bytes = 64,
        .rx_bytes = 64,
        .flags = 0,
    }));

    try std.testing.expect(isBenchProbeIdle(0, 0, 1000));
    try std.testing.expect(!isBenchProbeIdle(1, 0, 10_000_000_000));
    try std.testing.expect(!isBenchProbeIdle(0, 10_000_000_000, 14_999_999_999));
    try std.testing.expect(isBenchProbeIdle(0, 10_000_000_000, 15_000_000_000));

    const sel = try parseTuningDigestSelector("{\"quant\":\"mxfp4\",\"shape\":\"dsv41\"}");
    try std.testing.expectEqualStrings("mxfp4", sel.quant);
    try std.testing.expectEqualStrings("dsv41", sel.shape);
    try std.testing.expectError(error.InvalidQuantIdent, parseTuningDigestSelector("{\"quant\":\"../etc\",\"shape\":\"dsv41\"}"));
    try std.testing.expectError(error.InvalidShapeIdent, parseTuningDigestSelector("{\"quant\":\"mxfp4\",\"shape\":\"a/b\"}"));
    try std.testing.expectError(error.MissingShape, parseTuningDigestSelector("{\"quant\":\"mxfp4\"}"));
}
