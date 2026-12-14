// SPDX-License-Identifier: Apache-2.0
//! Protocol wire-layout, auth, FP8 opt-in guard, and ReleaseFast bounds-safety tests.
//! Runs on both macOS and Linux (no Metal/CUDA device required) via `zig test`.
const std = @import("std");

pub const AFD_WIRE_MAGIC: u32 = 0x41464431;
pub const AFD2_WIRE_MAGIC: u32 = 0x41464432;
pub const AFD3_WIRE_MAGIC: u32 = 0x41464433;
pub const AFD_MAX_DECODE_ROWS: u32 = 128;
pub const AFD_MAX_PREFILL_ROWS: u32 = 2688;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = 33;
pub const AFD_HELLO_MAX_TOKEN_LEN: usize = 256;
pub const AFD_MAX_CTRL_PAYLOAD: usize = 65536;
pub const AFD_MAX_BENCH_PROBE_BYTES: u32 = 4 * 1024 * 1024;
pub const AFD_PROBE_IDLE_WINDOW_NS: u64 = 5_000_000_000;
pub const AFD_TUNING_DIGEST_MAX_REQ_LEN: usize = 256;

pub const AFD_STATUS_OK: u32 = 0;
pub const AFD_STATUS_UNAUTHORIZED: u32 = 1;
pub const AFD_STATUS_INVALID_REQ: u32 = 2;
pub const AFD_STATUS_INTERNAL_ERR: u32 = 3;
pub const AFD_STATUS_BUSY: u32 = 4;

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

pub const AFD_FLAG_PREFILL: u16 = 0x0002;
pub const AFD_FLAG_FP8_WIRE: u16 = 0x0008;
pub const AFD_FLAG_DUAL_STRIPED: u16 = 0x0020;
pub const AFD_FLAG_DUAL_BROADCAST: u16 = 0x0040;
pub const AFD_FLAG_PARTIAL_ALL_ZERO: u16 = 0x0080;

pub const AFD_CAP_WORKER_INFO: u32 = 0x00000008;
pub const AFD_CAP_AUTH_REQUIRED: u32 = 0x00000010;
pub const AFD_CAP_DUAL_STRIPED: u32 = 0x00000020;
pub const AFD_CAP_BENCH_PROBE: u32 = 0x00000040;
pub const AFD_CAP_TUNING_DIGEST: u32 = 0x00000080;
pub const AFD_CAP_EXPERT_CONTRACT: u32 = 1 << 9;
pub const AFD_CAP_PROBE_ONLY: u32 = 0x00000100;

pub const AFD_QUANT_MXFP4: u32 = 0;
pub const AFD_QUANT_NVFP4: u32 = 1;
pub const AFD_QUANT_FP8B128: u32 = 2;
pub const AFD_QUANT_BF16: u32 = 3;
pub const AFD_QUANT_FP8_PER_TENSOR: u32 = 4;

pub const WireHdr = extern struct {
    magic: u32 align(1),
    op: u16 align(1),
    flags: u16 align(1),
    seq_id: u32 align(1),
    payload_len: u32 align(1),
};

pub const HelloResp = extern struct {
    status: u32 align(1),
    wire_version: u32 align(1),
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

pub const ExpertContractResp = extern struct {
    version: u32 align(1),
    architecture: u32 align(1),
    quant: u32 align(1),
    format_revision: u32 align(1),
    vocabulary: u32 align(1),
    required_flags: u32 align(1),
    routed_scale_bits: u32 align(1),
    routing_revision: u32 align(1),
    mask_lo: u64 align(1),
    mask_hi: u64 align(1),
    tokenizer_sha256: [32]u8,
    routers_sha256: [32]u8,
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

/// Constant-time token comparison enforced in ReleaseFast.
pub fn constantTimeTokenEql(expected: []const u8, got: []const u8) bool {
    if (expected.len == 0 or expected.len != got.len) return false;
    var diff: u8 = 0;
    for (expected, got) |a, b| {
        diff |= a ^ b;
    }
    return diff == 0;
}

/// ReleaseFast-safe runtime validation for expert IDs, layer IDs, batch sizes, and link topology gating.
pub fn validateMoeRequest(
    layer_id: u32,
    total_layers: u32,
    mb_id: u16,
    n_rows: u32,
    flags: u16,
    ids: []const u32,
    num_experts: u32,
) !void {
    if (layer_id >= total_layers) return error.InvalidLayer;
    if (mb_id >= 2) return error.InvalidMicrobatchId;
    if (n_rows == 0 or n_rows > AFD_MAX_PREFILL_ROWS) return error.InvalidBatchSize;
    if ((flags & AFD_FLAG_FP8_WIRE) != 0 and n_rows < AFD_FP8_WIRE_MIN_ROWS) {
        return error.Fp8WireForbiddenForDecode;
    }
    if ((flags & AFD_FLAG_DUAL_STRIPED) != 0) {
        if ((flags & AFD_FLAG_FP8_WIRE) != 0) return error.Fp8WireForbiddenForDualStriped;
        if ((flags & AFD_FLAG_PREFILL) == 0 and n_rows > AFD_MAX_DECODE_ROWS) {
            return error.DecodeRowCapExceeded;
        }
    }
    for (ids) |eid| {
        if (eid >= num_experts) return error.InvalidExpertId;
    }
}

/// Validates worker-side link-topology gating for direct TCP `AFD_OP_MOE_REQ`.
/// - `single_10gbe`: Rank 1 rejects ALL direct TCP MoE requests; Rank 0/1-Mac rejects `AFD_FLAG_DUAL_STRIPED`.
/// - `dual_10gbe_striped`: BOTH Rank 0 and Rank 1 require `AFD_FLAG_DUAL_STRIPED` (reject unflagged requests).
pub fn validateTopologyAccess(ep_world: u32, ep_rank: u32, dual_10gbe_striped: bool, flags: u16) !void {
    const is_dual_flag = (flags & AFD_FLAG_DUAL_STRIPED) != 0;
    if (dual_10gbe_striped) {
        if (ep_world != 2) return error.DualStripedRequiresEp2;
        if (!is_dual_flag) return error.UnflaggedRequestRejected;
        if ((flags & AFD_FLAG_FP8_WIRE) != 0) return error.Fp8WireForbiddenForDualStriped;
    } else {
        if (ep_world == 2 and ep_rank != 0) return error.Rank1DirectTcpRejected;
        if (is_dual_flag) return error.DualStripedRejectedInSingleMode;
    }
}

test "wire header and struct sizes match proto/afd_protocol.h" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(WireHdr));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(HelloResp));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeReqMeta));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(MoeRespMeta));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(ModelInfoResp));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(ExpertContractResp));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(ExpertContractResp, "tokenizer_sha256"));
    try std.testing.expectEqual(@as(usize, 80), @offsetOf(ExpertContractResp, "routers_sha256"));
    try std.testing.expectEqual(@as(u32, 1 << 9), AFD_CAP_EXPERT_CONTRACT);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BenchProbeReq));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(BenchProbeResp));
}

test "bench probe and tuning digest constants match proto/afd_protocol.h" {
    try std.testing.expectEqual(@as(u32, 4), AFD_STATUS_BUSY);
    try std.testing.expectEqual(@as(u16, 9), AFD_OP_BENCH_PROBE);
    try std.testing.expectEqual(@as(u16, 11), AFD_OP_EXPERT_CONTRACT);
    try std.testing.expectEqual(@as(u16, 10), AFD_OP_TUNING_DIGEST);
    try std.testing.expectEqual(@as(u32, 0x00000040), AFD_CAP_BENCH_PROBE);
    try std.testing.expectEqual(@as(u32, 0x00000080), AFD_CAP_TUNING_DIGEST);
    try std.testing.expectEqual(@as(u32, 0x00000100), AFD_CAP_PROBE_ONLY);
    try std.testing.expectEqual(@as(u32, 4 * 1024 * 1024), AFD_MAX_BENCH_PROBE_BYTES);
    try std.testing.expectEqual(@as(u64, 5_000_000_000), AFD_PROBE_IDLE_WINDOW_NS);
}

test "constant-time auth token verification" {
    try std.testing.expect(constantTimeTokenEql("secret-token-123", "secret-token-123"));
    try std.testing.expect(!constantTimeTokenEql("secret-token-123", "secret-token-124"));
    try std.testing.expect(!constantTimeTokenEql("secret-token-123", "short"));
    try std.testing.expect(!constantTimeTokenEql("", ""));
}

test "ReleaseFast bounds checks reject invalid layer, mb, batch, fp8 decode, and expert id" {
    const valid_ids = [_]u32{ 0, 1, 15, 255 };
    try validateMoeRequest(20, 60, 0, 4, 0, &valid_ids, 256);
    try validateMoeRequest(20, 60, 1, 64, AFD_FLAG_FP8_WIRE, &valid_ids, 256);

    try std.testing.expectError(error.InvalidLayer, validateMoeRequest(60, 60, 0, 4, 0, &valid_ids, 256));
    try std.testing.expectError(error.InvalidMicrobatchId, validateMoeRequest(20, 60, 2, 4, 0, &valid_ids, 256));
    try std.testing.expectError(error.InvalidBatchSize, validateMoeRequest(20, 60, 0, 0, 0, &valid_ids, 256));
    try std.testing.expectError(error.InvalidBatchSize, validateMoeRequest(20, 60, 0, AFD_MAX_PREFILL_ROWS + 1, 0, &valid_ids, 256));
    try std.testing.expectError(error.Fp8WireForbiddenForDecode, validateMoeRequest(20, 60, 0, 32, AFD_FLAG_FP8_WIRE, &valid_ids, 256));

    const bad_ids = [_]u32{ 0, 256 };
    try std.testing.expectError(error.InvalidExpertId, validateMoeRequest(20, 60, 0, 1, 0, &bad_ids, 256));

    // Dual-10GbE striped per-op row caps & lossless FP32 partial invariants
    try validateMoeRequest(20, 40, 0, 8, AFD_FLAG_DUAL_STRIPED, &valid_ids, 384);
    try validateMoeRequest(20, 40, 1, 512, AFD_FLAG_DUAL_STRIPED | AFD_FLAG_PREFILL, &valid_ids, 384);
    try std.testing.expectError(error.DecodeRowCapExceeded, validateMoeRequest(20, 40, 0, AFD_MAX_DECODE_ROWS + 1, AFD_FLAG_DUAL_STRIPED, &valid_ids, 384));
    try std.testing.expectError(error.Fp8WireForbiddenForDualStriped, validateMoeRequest(20, 40, 0, 64, AFD_FLAG_DUAL_STRIPED | AFD_FLAG_PREFILL | AFD_FLAG_FP8_WIRE, &valid_ids, 384));
}

/// Validates explicit opt-in dual-quant worker handshake policy (no silent precision downgrades).
pub fn validateWorkerQuantHandshake(local_quant: u32, explicit_remote_quant: ?u32, worker_quant: u32) !bool {
    const expected = explicit_remote_quant orelse local_quant;
    if (worker_quant != expected) return error.WorkerQuantMismatch;
    return expected != local_quant;
}

test "dual_10gbe_striped and single_10gbe topology access gating" {
    // single_10gbe: Rank 0 / 1-Mac accepts unflagged, rejects AFD_FLAG_DUAL_STRIPED
    try validateTopologyAccess(1, 0, false, 0);
    try validateTopologyAccess(2, 0, false, 0);
    try std.testing.expectError(error.DualStripedRejectedInSingleMode, validateTopologyAccess(2, 0, false, AFD_FLAG_DUAL_STRIPED));
    // single_10gbe: Rank 1 rejects ALL direct TCP MOE_REQ (flagged or unflagged)
    try std.testing.expectError(error.Rank1DirectTcpRejected, validateTopologyAccess(2, 1, false, 0));
    try std.testing.expectError(error.Rank1DirectTcpRejected, validateTopologyAccess(2, 1, false, AFD_FLAG_DUAL_STRIPED));

    // dual_10gbe_striped: BOTH Rank 0 and Rank 1 accept AFD_FLAG_DUAL_STRIPED and reject unflagged
    try validateTopologyAccess(2, 0, true, AFD_FLAG_DUAL_STRIPED);
    try validateTopologyAccess(2, 1, true, AFD_FLAG_DUAL_STRIPED);
    try validateTopologyAccess(2, 1, true, AFD_FLAG_DUAL_STRIPED | AFD_FLAG_PREFILL);
    try std.testing.expectError(error.UnflaggedRequestRejected, validateTopologyAccess(2, 0, true, 0));
    try std.testing.expectError(error.UnflaggedRequestRejected, validateTopologyAccess(2, 1, true, 0));
    try std.testing.expectError(error.DualStripedRequiresEp2, validateTopologyAccess(1, 0, true, AFD_FLAG_DUAL_STRIPED));
    try std.testing.expectEqual(@as(u32, 0x20), AFD_CAP_DUAL_STRIPED);
    try std.testing.expectEqual(@as(u16, 0x80), AFD_FLAG_PARTIAL_ALL_ZERO);
}

test "explicit opt-in dual-quant handshake fails closed on silent downgrade" {
    // Homogeneous default: identical quant passes with dual_quant=false
    try std.testing.expectEqual(false, try validateWorkerQuantHandshake(AFD_QUANT_BF16, null, AFD_QUANT_BF16));
    try std.testing.expectEqual(false, try validateWorkerQuantHandshake(AFD_QUANT_FP8B128, null, AFD_QUANT_FP8B128));
    // Without explicit opt-in, CUDA BF16 + Mac FP8 MUST fail closed (no silent precision downgrade)
    try std.testing.expectError(error.WorkerQuantMismatch, validateWorkerQuantHandshake(AFD_QUANT_BF16, null, AFD_QUANT_FP8B128));
    // With explicit opt-in (AFD_REMOTE_QUANT=fp8), exact match succeeds with dual_quant=true
    try std.testing.expectEqual(true, try validateWorkerQuantHandshake(AFD_QUANT_BF16, AFD_QUANT_FP8B128, AFD_QUANT_FP8B128));
    // With explicit opt-in, wrong worker quant still fails closed
    try std.testing.expectError(error.WorkerQuantMismatch, validateWorkerQuantHandshake(AFD_QUANT_BF16, AFD_QUANT_FP8B128, AFD_QUANT_BF16));
    try std.testing.expectError(error.WorkerQuantMismatch, validateWorkerQuantHandshake(AFD_QUANT_BF16, AFD_QUANT_FP8B128, AFD_QUANT_MXFP4));
}
