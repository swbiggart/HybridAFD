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
pub const AFD_OP_ERR: u16 = 0xFFFF;

pub const AFD_STATUS_OK: u32 = 0;
pub const AFD_STATUS_UNAUTHORIZED: u32 = 1;

pub const AFD_FLAG_NONE: u16 = 0x0000;
pub const AFD_FLAG_ZSTD_SHUFFLE: u16 = 0x0001;
pub const AFD_FLAG_PREFILL: u16 = 0x0002;
pub const AFD_FLAG_ZLIB_SHUFFLE: u16 = 0x0004;
pub const AFD_FLAG_FP8_WIRE: u16 = 0x0008;
pub const AFD_FLAG_WTS_PRESCALED: u16 = 0x0010;
pub const AFD_FLAG_DUAL_STRIPED: u16 = 0x0020;
pub const AFD_FLAG_PARTIAL_ALL_ZERO: u16 = 0x0080;

pub const AFD_QUANT_MXFP4: u32 = 0;
pub const AFD_QUANT_NVFP4: u32 = 1;
pub const AFD_QUANT_FP8B128: u32 = 2;

pub const AFD_FP8_WIRE_MIN_ROWS: u32 = 33;
pub const AFD_HELLO_MAX_TOKEN_LEN: usize = 256;
pub const AFD_MAX_CTRL_PAYLOAD: usize = 65536;

pub const AFD_CAP_FP8_WIRE: u32 = 1 << 0;
pub const AFD_CAP_GROUPED_PREFILL: u32 = 1 << 1;
pub const AFD_CAP_PINGPONG: u32 = 1 << 2;
pub const AFD_CAP_WORKER_INFO: u32 = 1 << 3;
pub const AFD_CAP_AUTH_REQUIRED: u32 = 1 << 4;
pub const AFD_CAP_DUAL_STRIPED: u32 = 1 << 5;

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
}
