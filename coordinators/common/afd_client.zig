// SPDX-License-Identifier: Apache-2.0
//! Canonical Backend-Agnostic HybridAFD Binary TCP Client (`proto/afd_protocol.h`).
//!
//! Strictly backend-agnostic: zero `@import("cuda")`, zero `@import("metal")`,
//! zero model-family tokens, and zero hardcoded model dimensions.
//!
//! Features:
//!   - Canonical wire ABI matching `proto/afd_protocol.h` 1:1 with `comptime` `@sizeOf` checks
//!   - Portable Linux + macOS socket/auth helpers (`TCP_NODELAY`, Linux `TCP_QUICKACK`/
//!     `SO_BUSY_POLL`/`SO_BINDTODEVICE`/`MSG_NOSIGNAL`, macOS `SO_NOSIGPIPE`, `AFD_OP_HELLO`)
//!   - Runtime-dimensioned decode flat-TX fast path, prefill opt-in FP8 E4M3FN codec
//!     (strictly `is_prefill and fp8_wire and n_rows >= 33`), and lossless BF16 SIMD
//!     byte-shuffle + `dlopen` `libzstd`/`libz` multi-block prefill compression
//!   - Hardened control-socket RPCs (verifying `seq_id`, closing/reconnecting on timeout/desync,
//!     and clamping finite floats before `@intFromFloat`)
const std = @import("std");
const builtin = @import("builtin");
const stats_http = @import("stats_http.zig");
const afd_codec = @import("afd_codec.zig");
const afd_worker_info = @import("afd_worker_info.zig");

pub const ZstdCompressFn = afd_codec.ZstdCompressFn;
pub const ZstdIsErrFn = afd_codec.ZstdIsErrFn;
pub const ZlibUncompressFn = afd_codec.ZlibUncompressFn;
pub const CodecApi = afd_codec.CodecApi;
pub const fp8WireAllowed = afd_codec.fp8WireAllowed;
pub const shuffleBf16 = afd_codec.shuffleBf16;
pub const unshuffleBf16 = afd_codec.unshuffleBf16;
pub const TxCompTask = afd_codec.TxCompTask;
pub const RxDecompTask = afd_codec.RxDecompTask;
pub const bf16ToF32 = afd_codec.bf16ToF32;
pub const f32ToBf16 = afd_codec.f32ToBf16;
pub const f32ToE4m3fn = afd_codec.f32ToE4m3fn;
pub const E4M3_LUT = afd_codec.E4M3_LUT;
pub const quantizeBf16RowsToFp8 = afd_codec.quantizeBf16RowsToFp8;
pub const dequantizeFp8RowsToBf16 = afd_codec.dequantizeFp8RowsToBf16;

pub const parseJsonFloatField = afd_worker_info.parseJsonFloatField;
pub const parseJsonIntField = afd_worker_info.parseJsonIntField;
pub const parseJsonBoolField = afd_worker_info.parseJsonBoolField;
pub const parseJsonHexStringField = afd_worker_info.parseJsonHexStringField;
pub const safeFloatToScaledI64 = afd_worker_info.safeFloatToScaledI64;
pub const WorkerInfoSnapshot = afd_worker_info.WorkerInfoSnapshot;
pub const parseWorkerInfoJson = afd_worker_info.parseWorkerInfoJson;
pub const applyWorkerInfoToStats = afd_worker_info.applyWorkerInfoToStats;
pub const WorkerTelemetry = afd_worker_info.WorkerTelemetry;

/// Parse an unsigned 64-bit integer JSON field (used by `queryWorkerRemoteMask128`
/// admission checks; kept in numerics-role `afd_client.zig` rather than telemetry).
pub fn parseJsonU64Field(json: []const u8, key: []const u8) ?u64 {
    var needle_buf: [64]u8 = undefined;
    const needle = std.fmt.bufPrint(&needle_buf, "\"{s}\":", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, needle) orelse return null;
    var i = pos + needle.len;
    while (i < json.len and (json[i] == ' ' or json[i] == '\t')) : (i += 1) {}
    const start = i;
    while (i < json.len and json[i] >= '0' and json[i] <= '9') : (i += 1) {}
    if (i == start) return null;
    return std.fmt.parseInt(u64, json[start..i], 10) catch null;
}

// ============================================================================
// Canonical Wire ABI Constants (1:1 with proto/afd_protocol.h)
// ============================================================================

pub const AFD_PROTO_VERSION: u32 = 1;
pub const AFD_WIRE_MAGIC: u32 = 0x41464431; // "AFD1"
pub const AFD2_WIRE_MAGIC: u32 = 0x41464432; // "AFD2"
pub const AFD3_WIRE_MAGIC: u32 = 0x41464433; // "AFD3"
pub const AFD_DEFAULT_PORT: u16 = 29950;
pub const AFD_MAX_DECODE_ROWS: u32 = 128;
pub const AFD_MAX_PREFILL_ROWS: u32 = 2688;
pub const AFD_HELLO_MAX_TOKEN_LEN: u32 = 256;
pub const AFD_MAX_CTRL_PAYLOAD: u32 = 65536;
pub const AFD_MAX_BENCH_PROBE_BYTES: u32 = 4 * 1024 * 1024;
pub const AFD_PROBE_IDLE_WINDOW_NS: u64 = 5_000_000_000;
pub const AFD_FP8_WIRE_MIN_ROWS: u32 = afd_codec.AFD_FP8_WIRE_MIN_ROWS;
pub const MAX_COMP_THREADS: usize = afd_codec.MAX_COMP_THREADS;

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

pub const AFD_CAP_NONE: u32 = 0x0000_0000;
pub const AFD_CAP_FP8_WIRE: u32 = 0x0000_0001;
pub const AFD_CAP_GROUPED_PREFILL: u32 = 0x0000_0002;
pub const AFD_CAP_PINGPONG: u32 = 0x0000_0004;
pub const AFD_CAP_WORKER_INFO: u32 = 0x0000_0008;
pub const AFD_CAP_AUTH_REQUIRED: u32 = 0x0000_0010;
pub const AFD_CAP_DUAL_STRIPED: u32 = 0x0000_0020;
pub const AFD_CAP_BENCH_PROBE: u32 = 0x0000_0040;
pub const AFD_CAP_TUNING_DIGEST: u32 = 0x0000_0080;
pub const AFD_CAP_EXPERT_CONTRACT: u32 = 1 << 9;
pub const AFD_CAP_PROBE_ONLY: u32 = 0x0000_0100;

pub const AFD_QUANT_MXFP4: u32 = 0;
pub const AFD_QUANT_NVFP4: u32 = 1;
pub const AFD_QUANT_FP8B128: u32 = 2;
pub const AFD_QUANT_BF16: u32 = 3;
pub const AFD_QUANT_FP8_PER_TENSOR: u32 = 4;

/// Opaque callback injected by dual-quant coordinators to verify the 112-byte
/// `AFD_OP_EXPERT_CONTRACT` payload on every inference lane without coupling
/// non-dual-quant coordinators to `expert_contract.zig`.
pub const ContractVerifier = struct {
    ctx: *const anyopaque,
    verify_fn: *const fn (ctx: *const anyopaque, peer_bytes: *const [112]u8, peer_quant: u32, flags: u32) anyerror!void,
};

/// Standard catalog families admit one quantization. Experimental pairs must
/// also complete the authenticated contract exchange on each actual data lane.
pub fn requireModel(mi: ModelInfoResp, hidden: usize, inter: usize, experts: usize, topk: usize, layers: usize, quant: u32) !void {
    if (mi.wire_version != AFD_PROTO_VERSION or mi.cap_flags & AFD_CAP_PROBE_ONLY != 0)
        return error.AfdProtocolError;
    if (hidden == 0 or inter == 0 or experts == 0 or topk == 0 or topk > experts or layers == 0 or
        mi.hidden_dim != hidden or mi.inter_dim != inter or mi.num_experts != experts or
        mi.topk != topk or mi.total_layers != layers or mi.fp4_mode != quant or quant > AFD_QUANT_FP8_PER_TENSOR)
        return error.AfdModelMismatch;
}

pub fn requireHomogeneous(mi: ModelInfoResp, hidden: usize, inter: usize, experts: usize, topk: usize, layers: usize, quant: u32) !void {
    const policy = try resolveRemoteQuantFromEnv(quant);
    if (policy.dual_quant) return error.UnsupportedDualQuantFamily;
    try requireModel(mi, hidden, inter, experts, topk, layers, quant);
}

pub const RemoteQuantPolicy = struct {
    local_quant: u32,
    expected_remote_quant: u32,
    dual_quant: bool,
};

/// Human-readable canonical slug for `AFD_QUANT_*` wire IDs.
pub fn quantModeName(mode: u32) []const u8 {
    return switch (mode) {
        AFD_QUANT_MXFP4 => "mxfp4",
        AFD_QUANT_NVFP4 => "nvfp4",
        AFD_QUANT_FP8B128 => "fp8",
        AFD_QUANT_BF16 => "bf16",
        AFD_QUANT_FP8_PER_TENSOR => "fp8_pt",
        else => "unknown",
    };
}

/// Fail-closed parser for explicit `AFD_REMOTE_QUANT` / `--remote-quant` opt-in values.
pub fn parseQuantModeStrict(raw: []const u8) !u32 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "mxfp4")) return AFD_QUANT_MXFP4;
    if (std.ascii.eqlIgnoreCase(s, "nvfp4")) return AFD_QUANT_NVFP4;
    if (std.ascii.eqlIgnoreCase(s, "fp8") or std.ascii.eqlIgnoreCase(s, "fp8b128") or std.ascii.eqlIgnoreCase(s, "fp8-block128")) return AFD_QUANT_FP8B128;
    if (std.ascii.eqlIgnoreCase(s, "bf16")) return AFD_QUANT_BF16;
    if (std.ascii.eqlIgnoreCase(s, "fp8_pt") or std.ascii.eqlIgnoreCase(s, "fp8-per-tensor") or std.ascii.eqlIgnoreCase(s, "fp8_per_tensor")) return AFD_QUANT_FP8_PER_TENSOR;
    return error.InvalidRemoteQuant;
}

/// Resolve the expected remote worker quantization mode.
/// - Without explicit opt-in (`env_override == null` or empty), the remote worker MUST match `local_quant`
///   (fail-closed: never silently downgrades precision).
/// - With explicit opt-in (`AFD_REMOTE_QUANT`), parses strictly and enforces an exact match against the
///   explicitly requested remote quant.
pub fn resolveRemoteQuantPolicy(local_quant: u32, env_override: ?[]const u8) !RemoteQuantPolicy {
    if (env_override) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0) {
            const remote = try parseQuantModeStrict(s);
            return .{
                .local_quant = local_quant,
                .expected_remote_quant = remote,
                .dual_quant = (remote != local_quant),
            };
        }
    }
    return .{
        .local_quant = local_quant,
        .expected_remote_quant = local_quant,
        .dual_quant = false,
    };
}

/// Read `AFD_REMOTE_QUANT` from the environment and resolve the fail-closed dual-quant policy.
pub fn resolveRemoteQuantFromEnv(local_quant: u32) !RemoteQuantPolicy {
    if (std.c.getenv("AFD_REMOTE_QUANT")) |p| {
        return resolveRemoteQuantPolicy(local_quant, std.mem.span(p));
    }
    return resolveRemoteQuantPolicy(local_quant, null);
}

// ============================================================================
// Packed Wire Structs (1:1 with proto/afd_protocol.h)
// ============================================================================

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

pub const ModelInfoResp = extern struct {
    hidden_dim: u32 align(1) = 0,
    inter_dim: u32 align(1) = 0,
    num_experts: u32 align(1) = 0,
    topk: u32 align(1) = 0,
    total_layers: u32 align(1) = 0,
    fp4_mode: u32 align(1) = 0,
    cap_flags: u32 align(1) = 0,
    wire_version: u32 align(1) = 0,
};

pub const MoeReqMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
};

pub const DualStripeMeta = extern struct {
    total_rows: u32 align(1),
    row_offset: u32 align(1),
};

pub const MoeRespMeta = extern struct {
    layer_id: u16 align(1),
    mb_id: u16 align(1),
    n_rows: u32 align(1),
    status: u32 align(1),
    mac_gpu_us: u32 align(1),
    mac_wall_us: u32 align(1),
};

pub const CompHdr = extern struct {
    num_blocks: u32 align(1),
    total_rows: u32 align(1),
};

pub const CompBlock = extern struct {
    row_offset: u32 align(1),
    row_count: u32 align(1),
    raw_bytes: u32 align(1),
    comp_bytes: u32 align(1),
};

/// Fixed 144-byte AFD1 health response (`<8I14Q`).
pub const HealthResp = extern struct {
    status: u32 align(1) = 0,
    start_layer: u32 align(1) = 0,
    num_layers: u32 align(1) = 0,
    max_microbatches: u32 align(1) = 0,
    max_decode_rows: u32 align(1) = 0,
    max_prefill_rows: u32 align(1) = 0,
    simulate_256gb: u32 align(1) = 0,
    worker_pid: u32 align(1) = 0,
    metal_active_bytes: u64 align(1) = 0,
    metal_peak_bytes: u64 align(1) = 0,
    metal_limit_bytes: u64 align(1) = 0,
    phys_cur_bytes: u64 align(1) = 0,
    phys_peak_bytes: u64 align(1) = 0,
    phys_limit_bytes: u64 align(1) = 0,
    scratch_arena_bytes: u64 align(1) = 0,
    reserve_cap_bytes: u64 align(1) = 0,
    moe_calls: u64 align(1) = 0,
    moe_rows_total: u64 align(1) = 0,
    reserve_overflows: u64 align(1) = 0,
    max_mid_pass_growth: u64 align(1) = 0,
    total_gpu_us: u64 align(1) = 0,
    total_wall_us: u64 align(1) = 0,
};

/// Fixed 144-byte AFD2 health response (affine workers).
pub const Afd2HealthResp = extern struct {
    status: u32 align(1) = 0,
    role: u32 align(1) = 0,
    active_layers: u32 align(1) = 0,
    total_experts_loaded: u32 align(1) = 0,
    max_microbatches: u32 align(1) = 0,
    max_decode_rows: u32 align(1) = 0,
    max_prefill_rows: u32 align(1) = 0,
    worker_pid: u32 align(1) = 0,
    spec_hash: u64 align(1) = 0,
    metal_active_bytes: u64 align(1) = 0,
    metal_peak_bytes: u64 align(1) = 0,
    metal_limit_bytes: u64 align(1) = 0,
    phys_cur_bytes: u64 align(1) = 0,
    phys_peak_bytes: u64 align(1) = 0,
    scratch_arena_bytes: u64 align(1) = 0,
    reserve_cap_bytes: u64 align(1) = 0,
    moe_calls: u64 align(1) = 0,
    moe_rows_total: u64 align(1) = 0,
    reserve_overflows: u64 align(1) = 0,
    max_mid_pass_growth: u64 align(1) = 0,
    total_gpu_us: u64 align(1) = 0,
    total_wall_us: u64 align(1) = 0,
};

/// Fixed 144-byte AFD3 health response (bitmask workers).
pub const Afd3HealthResp = extern struct {
    status: u32 align(1) = 0,
    num_remote_layers: u32 align(1) = 0,
    max_microbatches: u32 align(1) = 0,
    max_decode_rows: u32 align(1) = 0,
    max_prefill_rows: u32 align(1) = 0,
    worker_pid: u32 align(1) = 0,
    remote_mask: u64 align(1) = 0,
    metal_active_bytes: u64 align(1) = 0,
    metal_peak_bytes: u64 align(1) = 0,
    metal_limit_bytes: u64 align(1) = 0,
    phys_cur_bytes: u64 align(1) = 0,
    phys_peak_bytes: u64 align(1) = 0,
    phys_limit_bytes: u64 align(1) = 0,
    scratch_arena_bytes: u64 align(1) = 0,
    reserve_cap_bytes: u64 align(1) = 0,
    moe_calls: u64 align(1) = 0,
    moe_rows_total: u64 align(1) = 0,
    reserve_overflows: u64 align(1) = 0,
    max_mid_pass_growth: u64 align(1) = 0,
    total_gpu_us: u64 align(1) = 0,
    total_wall_us: u64 align(1) = 0,
};

comptime {
    if (@sizeOf(WireHdr) != 16) @compileError("WireHdr must be 16 bytes");
    if (@sizeOf(HelloResp) != 8) @compileError("HelloResp must be 8 bytes");
    if (@sizeOf(ModelInfoResp) != 32) @compileError("ModelInfoResp must be 32 bytes");
    if (@sizeOf(MoeReqMeta) != 8) @compileError("MoeReqMeta must be 8 bytes");
    if (@sizeOf(DualStripeMeta) != 8) @compileError("DualStripeMeta must be 8 bytes");
    if (@sizeOf(MoeRespMeta) != 20) @compileError("MoeRespMeta must be 20 bytes");
    if (@sizeOf(CompHdr) != 8) @compileError("CompHdr must be 8 bytes");
    if (@sizeOf(CompBlock) != 16) @compileError("CompBlock must be 16 bytes");
    if (@sizeOf(HealthResp) != 144) @compileError("HealthResp must be 144 bytes");
    if (@sizeOf(Afd2HealthResp) != 144) @compileError("Afd2HealthResp must be 144 bytes");
    if (@sizeOf(Afd3HealthResp) != 144) @compileError("Afd3HealthResp must be 144 bytes");
}

// ============================================================================
// Portable C Externs, Environment & Time Helpers
// ============================================================================

extern "c" fn inet_pton(af: c_int, src: [*:0]const u8, dst: *anyopaque) c_int;
extern "c" fn writev(fd: c_int, iov: [*]const std.posix.iovec_const, iovcnt: c_int) isize;
extern "c" fn readv(fd: c_int, iov: [*]const std.posix.iovec, iovcnt: c_int) isize;

pub const LINUX_TCP_QUICKACK: u32 = 12;
pub const LINUX_SO_BINDTODEVICE: u32 = 25;
pub const LINUX_SO_BUSY_POLL: u32 = 46;
pub const LINUX_MSG_NOSIGNAL: u32 = 0x4000;
pub const DARWIN_SO_NOSIGPIPE: u32 = 0x1022;

var busy_poll_warned: std.atomic.Value(bool) = .init(false);

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn envU32(name: [*:0]const u8, default: u32) u32 {
    const ev = std.c.getenv(name) orelse return default;
    const s = std.mem.trim(u8, std.mem.span(ev), " \t\r\n");
    if (s.len == 0) return default;
    return std.fmt.parseInt(u32, s, 10) catch default;
}

pub fn envBool(name: [*:0]const u8, default: bool) bool {
    const ev = std.c.getenv(name) orelse return default;
    const s = std.mem.trim(u8, std.mem.span(ev), " \t\r\n");
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return default;
}

pub fn envStr(name: [*:0]const u8, default: []const u8) []const u8 {
    const ev = std.c.getenv(name) orelse return default;
    const s = std.mem.span(ev);
    return if (s.len > 0) s else default;
}

pub fn authToken() ?[]const u8 {
    if (std.c.getenv("HYBRIDAFD_TOKEN")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return s;
    }
    if (std.c.getenv("AFD_TOKEN")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return s;
    }
    return null;
}

pub const HostPort = struct {
    host: []const u8,
    port: u16,
};

pub fn parseHostPort(spec: []const u8, default_port: u16) !HostPort {
    if (spec.len == 0) return error.AfdBadWorkerSpec;
    if (std.mem.lastIndexOfScalar(u8, spec, ':')) |colon| {
        const host = spec[0..colon];
        if (host.len == 0) return error.AfdBadWorkerSpec;
        const port = std.fmt.parseInt(u16, spec[colon + 1 ..], 10) catch return error.AfdBadWorkerSpec;
        return .{ .host = host, .port = port };
    }
    return .{ .host = spec, .port = default_port };
}

pub fn parseIpv4(ip: []const u8) !u32 {
    if (ip.len == 0 or ip.len >= 64) return error.InvalidRemoteIp;
    var z: [64:0]u8 = @splat(0);
    @memcpy(z[0..ip.len], ip);
    var out: u32 = 0;
    if (inet_pton(std.c.AF.INET, &z, &out) != 1) return error.InvalidRemoteIp;
    return out;
}

/// Maximum number of transformer layers supported by 128-bit placement bitmasks.
pub const MAX_LAYER_MASK_LAYERS: u32 = 128;

/// Parse a non-contiguous 128-bit local-layer mask string.
/// Accepts either:
///   - Hex bitmask: `0x3ffc0` (L6..17) or `0xf3ffc0` (L6..17 + L20..23)
///   - Comma-separated indices/inclusive ranges: `6-17,20-23` or `0-5,40-47`
/// Rejects out-of-range layer indices and malformed tokens (fail closed).
pub fn parseLayerMask(spec: []const u8, num_layers: u32) !u128 {
    if (num_layers > MAX_LAYER_MASK_LAYERS) return error.InvalidLayerMask;
    const trimmed = std.mem.trim(u8, spec, " \t\r\n");
    if (trimmed.len == 0) return 0;

    const valid_bits: u128 = if (num_layers == 0)
        0
    else if (num_layers == MAX_LAYER_MASK_LAYERS)
        std.math.maxInt(u128)
    else
        (@as(u128, 1) << @intCast(num_layers)) - 1;

    if (std.mem.startsWith(u8, trimmed, "0x") or std.mem.startsWith(u8, trimmed, "0X")) {
        if (trimmed.len <= 2) return error.InvalidLayerMask;
        const raw = std.fmt.parseInt(u128, trimmed[2..], 16) catch return error.InvalidLayerMask;
        if ((raw & ~valid_bits) != 0) return error.LayerMaskOutOfRange;
        return raw;
    }

    var mask: u128 = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t\r\n");
        if (tok.len == 0) return error.InvalidLayerMask;
        if (std.mem.indexOfScalar(u8, tok, '-')) |dash| {
            const lo_s = std.mem.trim(u8, tok[0..dash], " \t");
            const hi_s = std.mem.trim(u8, tok[dash + 1 ..], " \t");
            if (lo_s.len == 0 or hi_s.len == 0) return error.InvalidLayerMask;
            const lo = std.fmt.parseInt(u32, lo_s, 10) catch return error.InvalidLayerMask;
            const hi = std.fmt.parseInt(u32, hi_s, 10) catch return error.InvalidLayerMask;
            if (lo > hi or hi >= num_layers) return error.LayerMaskOutOfRange;
            var i: u32 = lo;
            while (i <= hi) : (i += 1) {
                mask |= (@as(u128, 1) << @intCast(i));
            }
        } else {
            const idx = std.fmt.parseInt(u32, tok, 10) catch return error.InvalidLayerMask;
            if (idx >= num_layers) return error.LayerMaskOutOfRange;
            mask |= (@as(u128, 1) << @intCast(idx));
        }
    }
    return mask;
}

/// Merge an optional prefix count (`0..prefix_k-1`) with an explicit `u128` layer mask.
pub fn combinePrefixAndMask(num_layers: u32, prefix_k: u32, explicit_mask: u128) !u128 {
    if (num_layers > MAX_LAYER_MASK_LAYERS) return error.InvalidLayerMask;
    const valid_bits: u128 = if (num_layers == 0)
        0
    else if (num_layers == MAX_LAYER_MASK_LAYERS)
        std.math.maxInt(u128)
    else
        (@as(u128, 1) << @intCast(num_layers)) - 1;
    if ((explicit_mask & ~valid_bits) != 0) return error.LayerMaskOutOfRange;
    var mask: u128 = explicit_mask;
    const clamped_k = @min(prefix_k, num_layers);
    for (0..clamped_k) |i| {
        mask |= (@as(u128, 1) << @intCast(i));
    }
    return mask;
}

/// Read `TF_AFD_LOCAL_LAYERS` + `TF_AFD_LOCAL_LAYER_MASK` from process environment into a `u128` mask.
pub fn configuredLocalLayerMaskFromEnv(num_layers: u32) !u128 {
    const prefix_k = envU32("TF_AFD_LOCAL_LAYERS", 0);
    var explicit: u128 = 0;
    if (std.c.getenv("TF_AFD_LOCAL_LAYER_MASK")) |ev| {
        const s = std.mem.trim(u8, std.mem.span(ev), " \t\r\n");
        if (s.len > 0) explicit = try parseLayerMask(s, num_layers);
    }
    return combinePrefixAndMask(num_layers, prefix_k, explicit);
}

pub inline fn isLocalLayer(layer_id: usize, local_mask: u128) bool {
    if (layer_id >= MAX_LAYER_MASK_LAYERS) return true;
    return ((local_mask >> @intCast(layer_id)) & 1) != 0;
}

// ============================================================================
// Portable Socket I/O & AFD_OP_HELLO Auth Layer
// ============================================================================

pub const SocketOptions = struct {
    magic: u32 = AFD_WIRE_MAGIC,
    auth_token: ?[]const u8 = null,
    use_env_auth: bool = true,
    retries: usize = 1,
    retry_sleep_ns: u64 = 200_000_000,
    buf_bytes: c_int = 4 * 1024 * 1024,
    busy_poll_us: c_int = 50,
    timeout_sec: i64 = 120,
    timeout_usec: i64 = 0,
    ifname: []const u8 = "",
    src_ip: []const u8 = "",
    warn_busy_poll: bool = false,
};

pub inline fn rearmQuickAck(fd: c_int) void {
    if (comptime builtin.os.tag == .linux) {
        const one: c_int = 1;
        _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, LINUX_TCP_QUICKACK, &one, @sizeOf(c_int));
    }
}

pub fn sendAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const flags: u32 = if (comptime builtin.os.tag == .linux) LINUX_MSG_NOSIGNAL else 0;
        const n = std.c.send(fd, data.ptr + off, data.len - off, flags);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.AfdSendFailed;
        }
        if (n == 0) return error.AfdPeerClosed;
        off += @intCast(n);
    }
}

pub fn readAll(fd: c_int, dst: []u8) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const n = std.c.recv(fd, dst.ptr + off, dst.len - off, 0);
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.AfdRecvFailed;
        }
        if (n == 0) return error.AfdPeerClosed;
        off += @intCast(n);
        rearmQuickAck(fd);
    }
}

pub fn writevAll(fd: c_int, iovs: []std.posix.iovec_const) !void {
    var idx: usize = 0;
    while (idx < iovs.len) {
        while (idx < iovs.len and iovs[idx].len == 0) : (idx += 1) {}
        if (idx >= iovs.len) break;
        const n = writev(fd, @ptrCast(&iovs[idx]), @intCast(iovs.len - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.AfdSendFailed;
        }
        if (n == 0) return error.AfdPeerClosed;
        var rem: usize = @intCast(n);
        while (idx < iovs.len and rem > 0) {
            if (rem >= iovs[idx].len) {
                rem -= iovs[idx].len;
                iovs[idx].len = 0;
                idx += 1;
            } else {
                iovs[idx].base += rem;
                iovs[idx].len -= rem;
                rem = 0;
            }
        }
    }
}

pub fn readvAll(fd: c_int, iovs: []std.posix.iovec) !void {
    var idx: usize = 0;
    while (idx < iovs.len) {
        while (idx < iovs.len and iovs[idx].len == 0) : (idx += 1) {}
        if (idx >= iovs.len) break;
        const n = readv(fd, @ptrCast(&iovs[idx]), @intCast(iovs.len - idx));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.AfdRecvFailed;
        }
        if (n == 0) return error.AfdPeerClosed;
        var rem: usize = @intCast(n);
        while (idx < iovs.len and rem > 0) {
            if (rem >= iovs[idx].len) {
                rem -= iovs[idx].len;
                iovs[idx].len = 0;
                idx += 1;
            } else {
                iovs[idx].base += rem;
                iovs[idx].len -= rem;
                rem = 0;
            }
        }
        rearmQuickAck(fd);
    }
}

pub fn writevSlices(fd: c_int, slices: []const []const u8) !void {
    var iovs: [16]std.posix.iovec_const = undefined;
    if (slices.len > iovs.len) return error.AfdInvalidRequest;
    for (slices, 0..) |s, i| {
        iovs[i] = .{ .base = s.ptr, .len = s.len };
    }
    try writevAll(fd, iovs[0..slices.len]);
}

pub fn readv3(fd: c_int, a: []u8, b: []u8, c_slice: []u8) !void {
    var iovs = [3]std.posix.iovec{
        .{ .base = a.ptr, .len = a.len },
        .{ .base = b.ptr, .len = b.len },
        .{ .base = c_slice.ptr, .len = c_slice.len },
    };
    try readvAll(fd, &iovs);
}

pub fn authenticateSocket(fd: c_int, magic: u32, tok: []const u8) !void {
    if (tok.len > AFD_HELLO_MAX_TOKEN_LEN) return error.AfdAuthFailed;
    const h: WireHdr = .{
        .magic = magic,
        .op = AFD_OP_HELLO,
        .flags = 0,
        .seq_id = 0,
        .payload_len = @intCast(tok.len),
    };
    try sendAll(fd, std.mem.asBytes(&h));
    if (tok.len > 0) try sendAll(fd, tok);
    var rh: WireHdr = undefined;
    try readAll(fd, std.mem.asBytes(&rh));
    if (rh.magic != magic or rh.op != AFD_OP_HELLO or rh.flags != 0 or rh.seq_id != 0 or rh.payload_len != @sizeOf(HelloResp)) {
        return error.AfdAuthFailed;
    }
    var resp: HelloResp = undefined;
    try readAll(fd, std.mem.asBytes(&resp));
    if (resp.status != AFD_STATUS_OK or resp.wire_version != AFD_PROTO_VERSION) return error.AfdAuthFailed;
}

pub fn connectSocket(host_ip: []const u8, port: u16, opts: SocketOptions) !c_int {
    var dst_addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
    if (@hasField(std.c.sockaddr.in, "len")) dst_addr.len = @sizeOf(std.c.sockaddr.in);
    dst_addr.family = std.c.AF.INET;
    dst_addr.port = std.mem.nativeToBig(u16, port);
    dst_addr.addr = try parseIpv4(host_ip);

    const eff_tok: ?[]const u8 = if (opts.auth_token) |t|
        (if (t.len > 0) t else null)
    else if (opts.use_env_auth)
        authToken()
    else
        null;

    const max_attempts = @max(@as(usize, 1), opts.retries);
    var attempt: usize = 0;
    while (attempt < max_attempts) : (attempt += 1) {
        const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (fd < 0) return error.AfdSocketCreate;

        var one: c_int = 1;
        _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, &one, @sizeOf(c_int));
        if (comptime builtin.os.tag == .macos) {
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, DARWIN_SO_NOSIGPIPE, &one, @sizeOf(c_int));
        } else if (comptime builtin.os.tag == .linux) {
            _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, LINUX_TCP_QUICKACK, &one, @sizeOf(c_int));
            if (opts.busy_poll_us > 0) {
                var bp: c_int = opts.busy_poll_us;
                if (std.c.setsockopt(fd, std.c.SOL.SOCKET, LINUX_SO_BUSY_POLL, &bp, @sizeOf(c_int)) != 0 and opts.warn_busy_poll) {
                    if (!busy_poll_warned.swap(true, .acq_rel)) {
                        std.log.info("afd_client: SO_BUSY_POLL={d}us unavailable (errno={d}); continuing", .{ bp, std.c._errno().* });
                    }
                }
            }
            if (opts.ifname.len > 0) {
                var ifbuf: [32:0]u8 = @splat(0);
                if (opts.ifname.len >= ifbuf.len) {
                    _ = std.c.close(fd);
                    return error.InvalidIfname;
                }
                @memcpy(ifbuf[0..opts.ifname.len], opts.ifname);
                if (std.c.setsockopt(fd, std.c.SOL.SOCKET, LINUX_SO_BINDTODEVICE, &ifbuf, @intCast(opts.ifname.len + 1)) != 0) {
                    _ = std.c.close(fd);
                    return error.BindToDeviceFailed;
                }
            }
        }
        if (opts.buf_bytes > 0) {
            var bsz: c_int = opts.buf_bytes;
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDBUF, &bsz, @sizeOf(c_int));
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVBUF, &bsz, @sizeOf(c_int));
        }
        if (opts.timeout_sec > 0 or opts.timeout_usec > 0) {
            var tv = std.c.timeval{ .sec = @intCast(opts.timeout_sec), .usec = @intCast(opts.timeout_usec) };
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &tv, @sizeOf(std.c.timeval));
        }
        if (opts.src_ip.len > 0) {
            var src_addr: std.c.sockaddr.in = std.mem.zeroes(std.c.sockaddr.in);
            if (@hasField(std.c.sockaddr.in, "len")) src_addr.len = @sizeOf(std.c.sockaddr.in);
            src_addr.family = std.c.AF.INET;
            src_addr.port = 0;
            src_addr.addr = parseIpv4(opts.src_ip) catch |err| {
                _ = std.c.close(fd);
                return err;
            };
            if (std.c.bind(fd, @ptrCast(&src_addr), @sizeOf(std.c.sockaddr.in)) != 0) {
                _ = std.c.close(fd);
                return error.BindSrcIpFailed;
            }
        }

        if (std.c.connect(fd, @ptrCast(&dst_addr), @sizeOf(std.c.sockaddr.in)) == 0) {
            if (eff_tok) |tok| {
                authenticateSocket(fd, opts.magic, tok) catch |err| {
                    _ = std.c.close(fd);
                    return err;
                };
            }
            return fd;
        }
        _ = std.c.close(fd);
        if (attempt + 1 < max_attempts and opts.retry_sleep_ns > 0) {
            var ts = std.c.timespec{
                .sec = @intCast(opts.retry_sleep_ns / std.time.ns_per_s),
                .nsec = @intCast(opts.retry_sleep_ns % std.time.ns_per_s),
            };
            _ = std.c.nanosleep(&ts, null);
        }
    }
    return error.AfdConnectFailed;
}

// ============================================================================
// Parameterized Backend-Agnostic Dual-Socket AFD Client
// ============================================================================

pub const PendingRpc = struct {
    mb: usize,
    seq_id: u32,
    n_rows: u32,
    layer_id: u16,
    is_prefill: bool,
    t_send_ns: u64,
};

pub const ClientConfig = struct {
    host: []const u8,
    port: u16 = AFD_DEFAULT_PORT,
    magic: u32 = AFD_WIRE_MAGIC,
    hidden: usize,
    topk: usize,
    open_ctrl_socket: bool = true,
    auth_token: ?[]const u8 = null,
    use_env_auth: bool = true,
    wts_prescaled: bool = false,
    pingpong: bool = true,
    pingpong_min_rows: usize = 2,
    overlap_shared: bool = true,
    prefill_compress: bool = false,
    fp8_wire: bool = false,
    compress_min_rows: usize = 128,
    max_prefill_buf_rows: usize = 2048,
    tx_flat_bytes: usize = 512 * 1024,
    socket_buf_bytes: c_int = 8 * 1024 * 1024,
    busy_poll_us: c_int = 200,
    connect_retries: usize = 15,
    io_timeout_sec: i64 = 120,
    ctrl_timeout_sec: i64 = 2,
    ctrl_timeout_usec: i64 = 0,
    load_codec: bool = false,
    warn_busy_poll: bool = false,
};

pub const Client = struct {
    a: std.mem.Allocator,
    magic: u32,
    host_buf: [64]u8 = @splat(0),
    host_len: usize = 0,
    port: u16,
    auth_buf: [AFD_HELLO_MAX_TOKEN_LEN]u8 = @splat(0),
    auth_len: usize = 0,
    has_explicit_auth: bool = false,
    use_env_auth: bool = true,
    open_ctrl_socket: bool = true,
    ctrl_timeout_sec: i64 = 2,
    ctrl_timeout_usec: i64 = 0,
    fds: [2]c_int = .{ -1, -1 },
    ctrl_fd: c_int = -1,
    ctrl_mu: std.atomic.Mutex = .unlocked,
    has_worker_info: bool = false,
    seq: std.atomic.Value(u32) = .init(1),
    hidden: usize,
    topk: usize,
    wts_prescaled: bool,
    pingpong: bool,
    pingpong_min_rows: usize,
    overlap_shared: bool,
    prefill_compress: bool,
    fp8_wire: bool,
    compress_min_rows: usize,
    codec: CodecApi = .{},
    tx_shuf: [2][]u8 = .{ &.{}, &.{} },
    tx_comp: [2][]u8 = .{ &.{}, &.{} },
    rx_comp: [2][]u8 = .{ &.{}, &.{} },
    rx_raw: [2][]u8 = .{ &.{}, &.{} },
    tx_flat: [2][]u8 = .{ &.{}, &.{} },

    pub fn open(a: std.mem.Allocator, cfg: ClientConfig) !*Client {
        if (cfg.host.len == 0 or cfg.host.len >= 64) return error.InvalidRemoteIp;
        if (cfg.hidden == 0 or cfg.topk == 0) return error.AfdInvalidConfig;
        if (cfg.auth_token) |t| {
            if (t.len > AFD_HELLO_MAX_TOKEN_LEN) return error.AfdAuthFailed;
        }

        const c = try a.create(Client);
        errdefer a.destroy(c);

        const sock_opts: SocketOptions = .{
            .magic = cfg.magic,
            .auth_token = cfg.auth_token,
            .use_env_auth = cfg.use_env_auth,
            .retries = cfg.connect_retries,
            .buf_bytes = cfg.socket_buf_bytes,
            .busy_poll_us = cfg.busy_poll_us,
            .timeout_sec = cfg.io_timeout_sec,
            .warn_busy_poll = cfg.warn_busy_poll,
        };

        const fd0 = try connectSocket(cfg.host, cfg.port, sock_opts);
        errdefer _ = std.c.close(fd0);
        const fd1 = try connectSocket(cfg.host, cfg.port, sock_opts);
        errdefer _ = std.c.close(fd1);

        var ctrl_fd: c_int = -1;
        if (cfg.open_ctrl_socket) {
            ctrl_fd = try connectSocket(cfg.host, cfg.port, .{
                .magic = cfg.magic,
                .auth_token = cfg.auth_token,
                .use_env_auth = cfg.use_env_auth,
                .retries = cfg.connect_retries,
                .buf_bytes = cfg.socket_buf_bytes,
                .busy_poll_us = 0,
                .timeout_sec = cfg.ctrl_timeout_sec,
                .timeout_usec = cfg.ctrl_timeout_usec,
            });
        }
        errdefer if (ctrl_fd >= 0) {
            _ = std.c.close(ctrl_fd);
        };

        c.* = .{
            .a = a,
            .magic = cfg.magic,
            .port = cfg.port,
            .use_env_auth = cfg.use_env_auth,
            .open_ctrl_socket = cfg.open_ctrl_socket,
            .ctrl_timeout_sec = cfg.ctrl_timeout_sec,
            .ctrl_timeout_usec = cfg.ctrl_timeout_usec,
            .fds = .{ fd0, fd1 },
            .ctrl_fd = ctrl_fd,
            .hidden = cfg.hidden,
            .topk = cfg.topk,
            .wts_prescaled = cfg.wts_prescaled,
            .pingpong = cfg.pingpong,
            .pingpong_min_rows = cfg.pingpong_min_rows,
            .overlap_shared = cfg.overlap_shared,
            .prefill_compress = cfg.prefill_compress,
            .fp8_wire = cfg.fp8_wire,
            .compress_min_rows = cfg.compress_min_rows,
            .codec = if (cfg.load_codec) CodecApi.load() else .{},
        };
        @memcpy(c.host_buf[0..cfg.host.len], cfg.host);
        c.host_len = cfg.host.len;
        if (cfg.auth_token) |t| {
            @memcpy(c.auth_buf[0..t.len], t);
            c.auth_len = t.len;
            c.has_explicit_auth = true;
        }

        errdefer c.freeBuffers();
        const need_zstd_bufs = cfg.max_prefill_buf_rows > 0 and cfg.load_codec;
        const need_comp_bufs = cfg.max_prefill_buf_rows > 0 and (cfg.load_codec or cfg.fp8_wire);
        const comp_cap: usize = if (need_zstd_bufs)
            cfg.max_prefill_buf_rows * cfg.hidden * 2 + 1048576
        else if (need_comp_bufs)
            cfg.max_prefill_buf_rows * (cfg.hidden + 4) + 1048576
        else
            0;
        for (0..2) |i| {
            if (need_zstd_bufs) {
                c.tx_shuf[i] = try a.alloc(u8, comp_cap);
                c.rx_raw[i] = try a.alloc(u8, comp_cap);
            }
            if (need_comp_bufs) {
                c.tx_comp[i] = try a.alloc(u8, comp_cap);
                c.rx_comp[i] = try a.alloc(u8, comp_cap);
            }
            if (cfg.tx_flat_bytes > 0) {
                c.tx_flat[i] = try a.alloc(u8, cfg.tx_flat_bytes);
            }
        }
        return c;
    }

    fn freeBuffers(c: *Client) void {
        for (0..2) |i| {
            if (c.tx_shuf[i].len > 0) c.a.free(c.tx_shuf[i]);
            if (c.tx_comp[i].len > 0) c.a.free(c.tx_comp[i]);
            if (c.rx_comp[i].len > 0) c.a.free(c.rx_comp[i]);
            if (c.rx_raw[i].len > 0) c.a.free(c.rx_raw[i]);
            if (c.tx_flat[i].len > 0) c.a.free(c.tx_flat[i]);
            c.tx_shuf[i] = &.{};
            c.tx_comp[i] = &.{};
            c.rx_comp[i] = &.{};
            c.rx_raw[i] = &.{};
            c.tx_flat[i] = &.{};
        }
    }

    pub fn deinit(c: *Client) void {
        if (c.ctrl_fd >= 0) {
            _ = std.c.close(c.ctrl_fd);
            c.ctrl_fd = -1;
        }
        for (&c.fds) |*fd| {
            if (fd.* >= 0) {
                _ = std.c.close(fd.*);
                fd.* = -1;
            }
        }
        c.freeBuffers();
        c.a.destroy(c);
    }

    fn lockCtrl(c: *Client) void {
        while (!c.ctrl_mu.tryLock()) std.Thread.yield() catch {};
    }

    fn closeCtrlLocked(c: *Client) void {
        if (c.ctrl_fd >= 0) {
            _ = std.c.close(c.ctrl_fd);
            c.ctrl_fd = -1;
        }
    }

    fn ensureCtrlFdLocked(c: *Client) !c_int {
        if (!c.open_ctrl_socket) {
            if (c.fds[0] < 0) return error.AfdNotConnected;
            return c.fds[0];
        }
        if (c.ctrl_fd >= 0) return c.ctrl_fd;
        if (c.host_len == 0) return error.InvalidRemoteIp;
        const fd = try connectSocket(c.host_buf[0..c.host_len], c.port, .{
            .magic = c.magic,
            .auth_token = if (c.has_explicit_auth) c.auth_buf[0..c.auth_len] else null,
            .use_env_auth = c.use_env_auth,
            .retries = 1,
            .buf_bytes = 0,
            .busy_poll_us = 0,
            .timeout_sec = c.ctrl_timeout_sec,
            .timeout_usec = c.ctrl_timeout_usec,
        });
        c.ctrl_fd = fd;
        return fd;
    }

    fn ctrlRpcFixedLocked(c: *Client, op: u16, out_bytes: []u8) !void {
        const fd = try c.ensureCtrlFdLocked();
        errdefer if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
        try c.fixedRpc(fd, op, out_bytes);
    }

    fn fixedRpc(c: *Client, fd: c_int, op: u16, out_bytes: []u8) !void {
        const seq = c.seq.fetchAdd(1, .acq_rel);
        const h: WireHdr = .{
            .magic = c.magic,
            .op = op,
            .flags = 0,
            .seq_id = seq,
            .payload_len = 0,
        };
        try sendAll(fd, std.mem.asBytes(&h));
        var rh: WireHdr = undefined;
        try readAll(fd, std.mem.asBytes(&rh));
        if (rh.magic != c.magic or rh.op != op or rh.flags != 0 or rh.seq_id != seq or rh.payload_len != out_bytes.len) {
            return error.AfdProtocolError;
        }
        if (out_bytes.len > 0) {
            try readAll(fd, out_bytes);
        }
    }

    pub fn queryHealthRaw(c: *Client) ![144]u8 {
        c.lockCtrl();
        defer c.ctrl_mu.unlock();
        var raw: [144]u8 = undefined;
        try c.ctrlRpcFixedLocked(AFD_OP_HEALTH, &raw);
        return raw;
    }

    pub fn queryHealth(c: *Client) !HealthResp {
        const raw = try c.queryHealthRaw();
        return std.mem.bytesToValue(HealthResp, &raw);
    }

    pub fn queryHealthAfd2(c: *Client) !Afd2HealthResp {
        const raw = try c.queryHealthRaw();
        return std.mem.bytesToValue(Afd2HealthResp, &raw);
    }

    pub fn queryHealthAfd3(c: *Client) !Afd3HealthResp {
        const raw = try c.queryHealthRaw();
        return std.mem.bytesToValue(Afd3HealthResp, &raw);
    }

    pub fn queryModelInfo(c: *Client) !ModelInfoResp {
        c.lockCtrl();
        defer c.ctrl_mu.unlock();
        var raw: [@sizeOf(ModelInfoResp)]u8 = undefined;
        try c.ctrlRpcFixedLocked(AFD_OP_MODEL_INFO, &raw);
        return std.mem.bytesToValue(ModelInfoResp, &raw);
    }

    /// Admission only, before either inference socket is handed to the scheduler.
    pub fn checkInferenceLanes(c: *Client, expected: ModelInfoResp, verifier: ?ContractVerifier) !void {
        for (c.fds) |fd| {
            var mi: ModelInfoResp = undefined;
            try c.fixedRpc(fd, AFD_OP_MODEL_INFO, std.mem.asBytes(&mi));
            if (!std.meta.eql(expected, mi)) return error.AfdLaneMismatch;
            if (verifier) |v| {
                if (mi.cap_flags & AFD_CAP_EXPERT_CONTRACT == 0 or mi.cap_flags & AFD_CAP_AUTH_REQUIRED == 0 or c.fp8_wire) return error.ExpertContractRequired;
                var peer: [112]u8 = undefined;
                try c.fixedRpc(fd, AFD_OP_EXPERT_CONTRACT, &peer);
                try v.verify_fn(v.ctx, &peer, mi.fp4_mode, if (c.wts_prescaled) AFD_FLAG_WTS_PRESCALED else 0);
            }
        }
    }

    pub fn sendResetStats(c: *Client) !void {
        c.lockCtrl();
        defer c.ctrl_mu.unlock();
        const fd = try c.ensureCtrlFdLocked();
        errdefer if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
        const seq = c.seq.fetchAdd(1, .acq_rel);
        const h: WireHdr = .{
            .magic = c.magic,
            .op = AFD_OP_RESET_STATS,
            .flags = 0,
            .seq_id = seq,
            .payload_len = 0,
        };
        try sendAll(fd, std.mem.asBytes(&h));
        var rh: WireHdr = undefined;
        try readAll(fd, std.mem.asBytes(&rh));
        if (rh.magic != c.magic or rh.op != AFD_OP_RESET_STATS or rh.seq_id != seq) {
            return error.AfdProtocolError;
        }
        if (c.magic == AFD3_WIRE_MAGIC) {
            if (rh.payload_len != 0) return error.AfdProtocolError;
        } else if (rh.payload_len == @sizeOf(HealthResp)) {
            var raw: [@sizeOf(HealthResp)]u8 = undefined;
            try readAll(fd, &raw);
            if (std.mem.readInt(u32, raw[0..4], .little) != AFD_STATUS_OK) return error.AfdWorkerError;
        } else if (rh.payload_len != 0) {
            return error.AfdProtocolError;
        }
    }

    pub fn refreshWorkerInfo(c: *Client, stats: *stats_http.GlobalStats) void {
        if (!c.has_worker_info) return;
        c.lockCtrl();
        defer c.ctrl_mu.unlock();
        const fd = c.ensureCtrlFdLocked() catch return;
        const seq = c.seq.fetchAdd(1, .acq_rel);
        const h: WireHdr = .{
            .magic = c.magic,
            .op = AFD_OP_WORKER_INFO,
            .flags = 0,
            .seq_id = seq,
            .payload_len = 0,
        };
        sendAll(fd, std.mem.asBytes(&h)) catch {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return;
        };
        var rh: WireHdr = undefined;
        readAll(fd, std.mem.asBytes(&rh)) catch {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return;
        };
        if (rh.magic != c.magic or rh.op != AFD_OP_WORKER_INFO or rh.seq_id != seq or rh.payload_len == 0 or rh.payload_len > 8192) {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return;
        }
        var jbuf: [8192]u8 = undefined;
        const json = jbuf[0..rh.payload_len];
        readAll(fd, json) catch {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return;
        };
        applyWorkerInfoToStats(stats, parseWorkerInfoJson(json));
    }

    pub fn queryWorkerRemoteMask128(c: *Client) !u128 {
        if (!c.has_worker_info) return error.AfdProtocolError;
        c.lockCtrl();
        defer c.ctrl_mu.unlock();
        const fd = try c.ensureCtrlFdLocked();
        const seq = c.seq.fetchAdd(1, .acq_rel);
        const h: WireHdr = .{
            .magic = c.magic,
            .op = AFD_OP_WORKER_INFO,
            .flags = 0,
            .seq_id = seq,
            .payload_len = 0,
        };
        sendAll(fd, std.mem.asBytes(&h)) catch |err| {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return err;
        };
        var rh: WireHdr = undefined;
        readAll(fd, std.mem.asBytes(&rh)) catch |err| {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return err;
        };
        if (rh.magic != c.magic or rh.op != AFD_OP_WORKER_INFO or rh.seq_id != seq or rh.payload_len == 0 or rh.payload_len > 8192) {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return error.AfdProtocolError;
        }
        var jbuf: [8192]u8 = undefined;
        const json = jbuf[0..rh.payload_len];
        readAll(fd, json) catch |err| {
            if (c.open_ctrl_socket and fd == c.ctrl_fd) c.closeCtrlLocked();
            return err;
        };
        const lo = parseJsonU64Field(json, "remote_mask_lo") orelse return error.AfdProtocolError;
        const hi = parseJsonU64Field(json, "remote_mask_hi") orelse return error.AfdProtocolError;
        return (@as(u128, hi) << 64) | @as(u128, lo);
    }

    pub fn refreshTelemetry(c: *Client, stats: *stats_http.GlobalStats) void {
        if (c.magic == AFD3_WIRE_MAGIC) {
            if (c.queryHealthAfd3()) |hr| {
                stats.mac_metal_active_bytes.store(hr.metal_active_bytes, .monotonic);
                stats.mac_metal_peak_bytes.store(hr.metal_peak_bytes, .monotonic);
                stats.mac_phys_cur_bytes.store(hr.phys_cur_bytes, .monotonic);
                stats.mac_phys_peak_bytes.store(hr.phys_peak_bytes, .monotonic);
                stats.mac_reserve_overflows.store(hr.reserve_overflows, .monotonic);
                stats.mac_max_mid_pass_growth.store(hr.max_mid_pass_growth, .monotonic);
            } else |_| {}
        } else if (c.magic == AFD2_WIRE_MAGIC) {
            if (c.queryHealthAfd2()) |hr| {
                stats.mac_metal_active_bytes.store(hr.metal_active_bytes, .monotonic);
                stats.mac_metal_peak_bytes.store(hr.metal_peak_bytes, .monotonic);
                stats.mac_phys_cur_bytes.store(hr.phys_cur_bytes, .monotonic);
                stats.mac_phys_peak_bytes.store(hr.phys_peak_bytes, .monotonic);
                stats.mac_reserve_overflows.store(hr.reserve_overflows, .monotonic);
                stats.mac_max_mid_pass_growth.store(hr.max_mid_pass_growth, .monotonic);
            } else |_| {}
        } else {
            if (c.queryHealth()) |hr| {
                stats.mac_metal_active_bytes.store(hr.metal_active_bytes, .monotonic);
                stats.mac_metal_peak_bytes.store(hr.metal_peak_bytes, .monotonic);
                stats.mac_phys_cur_bytes.store(hr.phys_cur_bytes, .monotonic);
                stats.mac_phys_peak_bytes.store(hr.phys_peak_bytes, .monotonic);
                stats.mac_reserve_overflows.store(hr.reserve_overflows, .monotonic);
                stats.mac_max_mid_pass_growth.store(hr.max_mid_pass_growth, .monotonic);
            } else |_| {}
        }
        c.refreshWorkerInfo(stats);
    }

    pub fn sendMoe(
        c: *Client,
        mb_id: usize,
        layer_id: u16,
        n_rows: u32,
        ids_raw: [*]const u8,
        wts: [*]const f32,
        x_bf16: [*]const u16,
        is_prefill: bool,
        stats: ?*stats_http.GlobalStats,
    ) !PendingRpc {
        if (n_rows == 0 or n_rows > AFD_MAX_PREFILL_ROWS) return error.AfdInvalidRequest;
        const mb = mb_id & 1;
        const seq = c.seq.fetchAdd(1, .acq_rel);
        const ids_b = @as(usize, n_rows) * c.topk * 4;
        const wts_b = @as(usize, n_rows) * c.topk * 4;
        const x_b = @as(usize, n_rows) * c.hidden * 2;

        var flags: u16 = if (c.wts_prescaled) AFD_FLAG_WTS_PRESCALED else AFD_FLAG_NONE;
        if (is_prefill) flags |= AFD_FLAG_PREFILL;
        const do_fp8 = fp8WireAllowed(is_prefill, c.fp8_wire, n_rows) and c.tx_comp[mb].len >= @as(usize, n_rows) * (4 + c.hidden);
        const do_zstd = !do_fp8 and is_prefill and c.prefill_compress and n_rows >= c.compress_min_rows and
            c.codec.zstd_compress != null and c.codec.zstd_is_err != null and
            c.tx_shuf[mb].len > 0 and c.tx_comp[mb].len > 0;
        if (do_fp8) flags |= AFD_FLAG_FP8_WIRE;
        if (do_zstd) flags |= AFD_FLAG_ZSTD_SHUFFLE;
        if (!do_fp8 and is_prefill and c.prefill_compress and n_rows >= c.compress_min_rows and
            c.codec.zlib_uncompress != null and c.rx_comp[mb].len > 0 and c.rx_raw[mb].len > 0)
        {
            flags |= AFD_FLAG_ZLIB_SHUFFLE;
        }

        const meta: MoeReqMeta = .{ .layer_id = layer_id, .mb_id = @intCast(mb), .n_rows = n_rows };
        const t0 = nowNs();

        if (do_fp8) {
            const sc_b: usize = @as(usize, n_rows) * 4;
            const q_b: usize = @as(usize, n_rows) * c.hidden;
            const sc_ptr: [*]f32 = @ptrCast(@alignCast(c.tx_comp[mb].ptr));
            const q_ptr: [*]u8 = c.tx_comp[mb].ptr + sc_b;
            quantizeBf16RowsToFp8(x_bf16, sc_ptr, q_ptr, n_rows, c.hidden);

            const payload_len: usize = @sizeOf(MoeReqMeta) + ids_b + wts_b + sc_b + q_b;
            const hdr: WireHdr = .{
                .magic = c.magic,
                .op = AFD_OP_MOE_REQ,
                .flags = flags,
                .seq_id = seq,
                .payload_len = @intCast(payload_len),
            };
            var iov = [_]std.posix.iovec_const{
                .{ .base = @ptrCast(&hdr), .len = @sizeOf(WireHdr) },
                .{ .base = @ptrCast(&meta), .len = @sizeOf(MoeReqMeta) },
                .{ .base = ids_raw, .len = ids_b },
                .{ .base = @ptrCast(wts), .len = wts_b },
                .{ .base = c.tx_comp[mb].ptr, .len = sc_b + q_b },
            };
            if (stats) |st| {
                _ = st.total_tx_bytes.fetchAdd(@sizeOf(WireHdr) + payload_len, .monotonic);
                _ = st.fp8_wire_calls.fetchAdd(1, .monotonic);
            }
            try writevAll(c.fds[mb], &iov);
        } else if (!do_zstd) {
            const payload_len: usize = @sizeOf(MoeReqMeta) + ids_b + wts_b + x_b;
            const total_len: usize = @sizeOf(WireHdr) + payload_len;
            const hdr: WireHdr = .{
                .magic = c.magic,
                .op = AFD_OP_MOE_REQ,
                .flags = flags,
                .seq_id = seq,
                .payload_len = @intCast(payload_len),
            };
            if (stats) |st| {
                _ = st.total_tx_bytes.fetchAdd(total_len, .monotonic);
            }
            if (total_len <= c.tx_flat[mb].len) {
                var off: usize = 0;
                @memcpy(c.tx_flat[mb][off..][0..@sizeOf(WireHdr)], std.mem.asBytes(&hdr));
                off += @sizeOf(WireHdr);
                @memcpy(c.tx_flat[mb][off..][0..@sizeOf(MoeReqMeta)], std.mem.asBytes(&meta));
                off += @sizeOf(MoeReqMeta);
                @memcpy(c.tx_flat[mb][off..][0..ids_b], ids_raw[0..ids_b]);
                off += ids_b;
                @memcpy(c.tx_flat[mb][off..][0..wts_b], @as([*]const u8, @ptrCast(wts))[0..wts_b]);
                off += wts_b;
                @memcpy(c.tx_flat[mb][off..][0..x_b], @as([*]const u8, @ptrCast(x_bf16))[0..x_b]);
                try sendAll(c.fds[mb], c.tx_flat[mb][0..total_len]);
            } else {
                var iov = [_]std.posix.iovec_const{
                    .{ .base = @ptrCast(&hdr), .len = @sizeOf(WireHdr) },
                    .{ .base = @ptrCast(&meta), .len = @sizeOf(MoeReqMeta) },
                    .{ .base = ids_raw, .len = ids_b },
                    .{ .base = @ptrCast(wts), .len = wts_b },
                    .{ .base = @ptrCast(x_bf16), .len = x_b },
                };
                try writevAll(c.fds[mb], &iov);
            }
        } else {
            const nblks: usize = @min(MAX_COMP_THREADS, @max(1, (n_rows + 127) / 128));
            const base_rows = n_rows / @as(u32, @intCast(nblks));
            const extra = n_rows % @as(u32, @intCast(nblks));
            const shuf_stride = c.tx_shuf[mb].len / MAX_COMP_THREADS;
            const comp_stride = c.tx_comp[mb].len / MAX_COMP_THREADS;
            const src_bytes: [*]const u8 = @ptrCast(x_bf16);

            var tasks: [MAX_COMP_THREADS]TxCompTask = undefined;
            var ths: [MAX_COMP_THREADS]?std.Thread = @splat(null);
            var roff: u32 = 0;
            for (0..nblks) |bi| {
                const rcnt = base_rows + @as(u32, if (bi < extra) 1 else 0);
                tasks[bi] = .{
                    .zstd_compress = c.codec.zstd_compress.?,
                    .zstd_is_err = c.codec.zstd_is_err.?,
                    .src_bytes = src_bytes,
                    .shuf = c.tx_shuf[mb][bi * shuf_stride ..][0..shuf_stride],
                    .out = c.tx_comp[mb][bi * comp_stride ..][0..comp_stride],
                    .row_offset = roff,
                    .row_count = rcnt,
                    .hidden = c.hidden,
                };
                roff += rcnt;
                if (nblks > 1 and bi + 1 < nblks) {
                    ths[bi] = std.Thread.spawn(.{}, TxCompTask.run, .{&tasks[bi]}) catch null;
                }
            }
            for (0..nblks) |bi| if (ths[bi] == null) tasks[bi].run();
            for (&ths) |*slot| {
                if (slot.*) |th| {
                    th.join();
                    slot.* = null;
                }
            }
            var total_comp: usize = 0;
            var blks: [MAX_COMP_THREADS]CompBlock = undefined;
            for (0..nblks) |bi| {
                if (tasks[bi].failed) return error.AfdZstdFailed;
                blks[bi] = .{
                    .row_offset = tasks[bi].row_offset,
                    .row_count = tasks[bi].row_count,
                    .raw_bytes = @intCast(@as(usize, tasks[bi].row_count) * c.hidden * 2),
                    .comp_bytes = @intCast(tasks[bi].comp_len),
                };
                total_comp += tasks[bi].comp_len;
            }
            const ch: CompHdr = .{ .num_blocks = @intCast(nblks), .total_rows = n_rows };
            const hdr: WireHdr = .{
                .magic = c.magic,
                .op = AFD_OP_MOE_REQ,
                .flags = flags,
                .seq_id = seq,
                .payload_len = @intCast(@sizeOf(MoeReqMeta) + ids_b + wts_b + @sizeOf(CompHdr) + nblks * @sizeOf(CompBlock) + total_comp),
            };
            var iov: [6 + MAX_COMP_THREADS]std.posix.iovec_const = undefined;
            iov[0] = .{ .base = @ptrCast(&hdr), .len = @sizeOf(WireHdr) };
            iov[1] = .{ .base = @ptrCast(&meta), .len = @sizeOf(MoeReqMeta) };
            iov[2] = .{ .base = ids_raw, .len = ids_b };
            iov[3] = .{ .base = @ptrCast(wts), .len = wts_b };
            iov[4] = .{ .base = @ptrCast(&ch), .len = @sizeOf(CompHdr) };
            iov[5] = .{ .base = @ptrCast(&blks[0]), .len = nblks * @sizeOf(CompBlock) };
            for (0..nblks) |bi| {
                iov[6 + bi] = .{ .base = tasks[bi].out.ptr, .len = tasks[bi].comp_len };
            }
            if (stats) |st| {
                _ = st.total_tx_bytes.fetchAdd(@sizeOf(WireHdr) + @as(u64, hdr.payload_len), .monotonic);
            }
            try writevAll(c.fds[mb], iov[0 .. 6 + nblks]);
        }

        return .{
            .mb = mb,
            .seq_id = seq,
            .n_rows = n_rows,
            .layer_id = layer_id,
            .is_prefill = is_prefill,
            .t_send_ns = t0,
        };
    }

    pub fn recvMoe(
        c: *Client,
        p: PendingRpc,
        y_bf16_dst: [*]u16,
        stats: ?*stats_http.GlobalStats,
    ) !MoeRespMeta {
        const t_recv_enter_ns = nowNs();
        const mb = p.mb;
        const y_b = @as(usize, p.n_rows) * c.hidden * 2;
        const dst_bytes: [*]u8 = @ptrCast(y_bf16_dst);
        var rh: WireHdr = undefined;
        var rmeta: MoeRespMeta = undefined;

        if (!p.is_prefill) {
            var riov = [_]std.posix.iovec{
                .{ .base = @ptrCast(&rh), .len = @sizeOf(WireHdr) },
                .{ .base = @ptrCast(&rmeta), .len = @sizeOf(MoeRespMeta) },
                .{ .base = dst_bytes, .len = y_b },
            };
            try readvAll(c.fds[mb], &riov);
            if (rh.magic != c.magic or rh.op != AFD_OP_MOE_RESP or rh.seq_id != p.seq_id or (rh.flags & AFD_FLAG_FP8_WIRE) != 0 or rh.payload_len != @sizeOf(MoeRespMeta) + y_b) {
                return error.AfdBadResp;
            }
            if (rmeta.status != 0 or rmeta.n_rows != p.n_rows or rmeta.layer_id != p.layer_id) {
                return error.AfdWorkerError;
            }
            if (stats) |st| {
                _ = st.total_rx_bytes.fetchAdd(@sizeOf(WireHdr) + @as(u64, rh.payload_len), .monotonic);
            }
        } else {
            try readAll(c.fds[mb], std.mem.asBytes(&rh));
            if (rh.magic != c.magic or rh.op != AFD_OP_MOE_RESP or rh.seq_id != p.seq_id) {
                return error.AfdBadResp;
            }
            try readAll(c.fds[mb], std.mem.asBytes(&rmeta));
            if (rmeta.status != 0 or rmeta.n_rows != p.n_rows or rmeta.layer_id != p.layer_id) {
                return error.AfdWorkerError;
            }
            if (rh.payload_len < @sizeOf(MoeRespMeta)) return error.AfdBadResp;
            const body_len: usize = rh.payload_len - @sizeOf(MoeRespMeta);
            if (stats) |st| {
                _ = st.total_rx_bytes.fetchAdd(@sizeOf(WireHdr) + @as(u64, rh.payload_len), .monotonic);
            }

            if ((rh.flags & AFD_FLAG_FP8_WIRE) != 0) {
                if (!fp8WireAllowed(p.is_prefill, c.fp8_wire, p.n_rows)) return error.AfdBadResp;
                const sc_b: usize = @as(usize, p.n_rows) * 4;
                const q_b: usize = @as(usize, p.n_rows) * c.hidden;
                if (body_len != sc_b + q_b or body_len > c.rx_comp[mb].len) return error.AfdRespLenMismatch;
                try readAll(c.fds[mb], c.rx_comp[mb][0..body_len]);
                const sc_ptr: [*]const f32 = @ptrCast(@alignCast(c.rx_comp[mb].ptr));
                const q_ptr: [*]const u8 = c.rx_comp[mb].ptr + sc_b;
                dequantizeFp8RowsToBf16(sc_ptr, q_ptr, y_bf16_dst, p.n_rows, c.hidden);
            } else if ((rh.flags & AFD_FLAG_ZLIB_SHUFFLE) != 0) {
                const zlib_fn = c.codec.zlib_uncompress orelse return error.AfdNoZlib;
                if (body_len < @sizeOf(CompHdr) or body_len > c.rx_comp[mb].len or c.rx_raw[mb].len == 0) {
                    return error.AfdRespLenMismatch;
                }
                try readAll(c.fds[mb], c.rx_comp[mb][0..body_len]);
                const ch: CompHdr = std.mem.bytesToValue(CompHdr, c.rx_comp[mb][0..@sizeOf(CompHdr)]);
                if (ch.num_blocks == 0 or ch.num_blocks > MAX_COMP_THREADS or ch.total_rows != p.n_rows) {
                    return error.AfdBadCompHdr;
                }
                const descs_off: usize = @sizeOf(CompHdr);
                const descs_end: usize = descs_off + @as(usize, ch.num_blocks) * @sizeOf(CompBlock);
                if (descs_end > body_len) return error.AfdBadCompHdr;
                var data_off: usize = descs_end;
                const raw_stride = c.rx_raw[mb].len / MAX_COMP_THREADS;
                var parsed_blks: [MAX_COMP_THREADS]CompBlock = undefined;
                var blk_offs: [MAX_COMP_THREADS]usize = undefined;
                var covered_rows: usize = 0;
                for (0..ch.num_blocks) |bi| {
                    const blk = std.mem.bytesToValue(CompBlock, c.rx_comp[mb][descs_off + bi * @sizeOf(CompBlock) ..][0..@sizeOf(CompBlock)]);
                    if (blk.row_count == 0) return error.AfdBadCompHdr;
                    const r0: usize = blk.row_offset;
                    const rc: usize = blk.row_count;
                    if (r0 > @as(usize, p.n_rows) or rc > @as(usize, p.n_rows) - r0) return error.AfdBadCompHdr;
                    const expect_raw: usize = rc * c.hidden * 2;
                    if (@as(usize, blk.raw_bytes) != expect_raw or expect_raw > raw_stride) return error.AfdBadCompHdr;
                    if (@as(usize, blk.comp_bytes) > body_len - data_off) return error.AfdBadCompHdr;
                    for (0..bi) |bj| {
                        const o0: usize = parsed_blks[bj].row_offset;
                        const o1: usize = o0 + @as(usize, parsed_blks[bj].row_count);
                        if (r0 < o1 and o0 < r0 + rc) return error.AfdBadCompHdr;
                    }
                    parsed_blks[bi] = blk;
                    blk_offs[bi] = data_off;
                    data_off += blk.comp_bytes;
                    covered_rows += rc;
                }
                if (covered_rows != @as(usize, p.n_rows) or data_off != body_len) return error.AfdBadCompHdr;
                var tasks: [MAX_COMP_THREADS]RxDecompTask = undefined;
                var ths: [MAX_COMP_THREADS]?std.Thread = @splat(null);
                for (0..ch.num_blocks) |bi| {
                    const blk = parsed_blks[bi];
                    tasks[bi] = .{
                        .zlib_uncompress = zlib_fn,
                        .comp = c.rx_comp[mb][blk_offs[bi] .. blk_offs[bi] + blk.comp_bytes],
                        .raw_buf = c.rx_raw[mb][bi * raw_stride ..][0..raw_stride],
                        .raw_bytes = blk.raw_bytes,
                        .row_offset = blk.row_offset,
                        .row_count = blk.row_count,
                        .hidden = c.hidden,
                        .dst_bytes = dst_bytes,
                    };
                    if (ch.num_blocks > 1 and bi + 1 < ch.num_blocks) {
                        ths[bi] = std.Thread.spawn(.{}, RxDecompTask.run, .{&tasks[bi]}) catch null;
                    }
                }
                for (0..ch.num_blocks) |bi| if (ths[bi] == null) tasks[bi].run();
                for (&ths) |*slot| {
                    if (slot.*) |th| {
                        th.join();
                        slot.* = null;
                    }
                }
                for (0..ch.num_blocks) |bi| {
                    if (tasks[bi].failed) return error.AfdZlibFailed;
                }
            } else {
                if (body_len != y_b) return error.AfdRespLenMismatch;
                try readAll(c.fds[mb], dst_bytes[0..y_b]);
            }
        }

        if (stats) |st| {
            const t_done_ns = nowNs();
            const elapsed_us = (t_done_ns -| p.t_send_ns) / 1000;
            const recv_blocked_us = (t_done_ns -| t_recv_enter_ns) / 1000;
            const net_us = if (elapsed_us > rmeta.mac_wall_us) elapsed_us - rmeta.mac_wall_us else 0;
            if (!p.is_prefill) {
                _ = st.total_recv_blocked_us.fetchAdd(recv_blocked_us, .monotonic);
            }
            st.recordRpc(p.n_rows, p.is_prefill, elapsed_us, net_us, rmeta.mac_gpu_us, rmeta.mac_wall_us);
        }
        return rmeta;
    }
};
