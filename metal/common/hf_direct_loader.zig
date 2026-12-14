// SPDX-License-Identifier: Apache-2.0
//! Unified Zero-Conversion Direct Official Hugging Face MoE Checkpoint Loader.
//!
//! Supports all four Official HF "Big 4" MoE checkpoint formats directly into
//! contiguous 256-byte-aligned Metal shared weight arenas without conversion or
//! checkpoint repacking:
//!   - `bf16`  : Unquantized 16-bit BF16 weights (e.g. Qwen4-35B-A3B BF16)
//!   - `fp8`   : FP8-B128 (`F8_E4M3` weights + 2D 128x128 `F32`/`BF16->F32` block scales)
//!   - `mxfp4` : MXFP4 (`I8`/`U8` packed E2M1 nibbles + 1D g32 `F8_E8M0`/`U8` scales)
//!   - `nvfp4` : NVFP4 (`U8`/`I8` packed E2M1 nibbles + 1D g16 `F8_E4M3`/`U8` block scales
//!               + optional FP32 `weight_scale_2` global tensor scales; gated or `no_gate`)
//!
//! Engineering & Safety Guarantees:
//!   1. Zero Page-Cache Bloat (0.00 MB macOS swap): NEVER mmaps official HF shards.
//!      Opens shard FDs with `F_NOCACHE` on macOS and performs multithreaded (1..8 threads)
//!      chunked positional `pread` (default 16 MiB chunks) directly into destination arenas.
//!   2. Strict Fail-Closed Safetensors & Index Probe: rejects path traversal in
//!      `model.safetensors.index.json`, bounded 8-byte LE header length checks, exact
//!      dtype/shape/offset/bounds validation, and explicit quant-mode verification.
//!   3. Flexible Official Layouts: supports stacked fused `gate_up_proj`, per-expert fused
//!      `{e}.gate_up_proj`, per-expert split `{gate_proj|w1}` + `{up_proj|w3}` +
//!      `{down_proj|w2}`, `no_gate` MoEs (e.g. Nemotron-3-Super), pre-sliced Qwen4 mac
//!      dirs, layer subset / bitmask loading (`K` / `layer_mask`), and EP expert ranges.
const std = @import("std");
const builtin = @import("builtin");

pub const MAX_HEADER_BYTES: u64 = 100_000_000;
pub const MAX_INDEX_BYTES: usize = 256 * 1024 * 1024;
pub const MIN_CHUNK_BYTES: usize = 4096;
pub const DEFAULT_CHUNK_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;
pub const DEFAULT_LOAD_THREADS: u32 = 4;
pub const MAX_LOAD_THREADS: u32 = 8;
pub const MAX_MASK_LAYERS: u32 = 128;
pub const MAX_RANK: usize = 5;

pub const QuantKind = enum {
    bf16,
    fp8,
    mxfp4,
    nvfp4,

    pub fn slug(self: QuantKind) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .fp8 => "fp8",
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
        };
    }
};

pub const Layout = enum {
    pre_sliced,
    official_bf16_fused,
    official_bf16_split,
    official_fp8_fused,
    official_fp8_split,
    official_mxfp4_fused,
    official_mxfp4_split,
    official_nvfp4_fused,
    official_nvfp4_split,

    pub fn isOfficial(self: Layout) bool {
        return self != .pre_sliced;
    }

    pub fn isFused(self: Layout) bool {
        return switch (self) {
            .official_bf16_fused,
            .official_fp8_fused,
            .official_mxfp4_fused,
            .official_nvfp4_fused,
            => true,
            else => false,
        };
    }

    pub fn quant(self: Layout) ?QuantKind {
        return switch (self) {
            .pre_sliced => null,
            .official_bf16_fused, .official_bf16_split => .bf16,
            .official_fp8_fused, .official_fp8_split => .fp8,
            .official_mxfp4_fused, .official_mxfp4_split => .mxfp4,
            .official_nvfp4_fused, .official_nvfp4_split => .nvfp4,
        };
    }
};

/// Exact DType enum matching TensorFold `core.safetensors.DType` tag names so
/// `detectLayout` and `readLayer` accept both `HfPack` and `host.pack.Pack`.
pub const DType = enum {
    bool,
    u8,
    i8,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,

    pub fn size(self: DType) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    pub fn parse(text: []const u8) ?DType {
        const pairs = .{
            .{ "BOOL", DType.bool },
            .{ "U8", DType.u8 },
            .{ "I8", DType.i8 },
            .{ "U16", DType.u16 },
            .{ "I16", DType.i16 },
            .{ "F16", DType.f16 },
            .{ "BF16", DType.bf16 },
            .{ "U32", DType.u32 },
            .{ "I32", DType.i32 },
            .{ "F32", DType.f32 },
            .{ "U64", DType.u64 },
            .{ "I64", DType.i64 },
            .{ "F64", DType.f64 },
            .{ "F8_E4M3", DType.f8_e4m3 },
            .{ "F8_E5M2", DType.f8_e5m2 },
            .{ "F8_E8M0", DType.f8_e8m0 },
        };
        inline for (pairs) |p| {
            if (std.mem.eql(u8, text, p[0])) return p[1];
        }
        return null;
    }
};

pub const TensorInfo = struct {
    file: u32,
    dtype: DType,
    rank: u8,
    shape: [MAX_RANK]usize,
    start: u64,
    nbytes: u64,

    pub fn dims(self: *const TensorInfo) []const usize {
        return self.shape[0..self.rank];
    }
};

pub const Dims = struct {
    experts: u32,
    hidden: u32,
    inter: u32,
    no_gate: bool = false,
};

pub const ExpertRange = struct {
    first: u32 = 0,
    last: u32 = 0, // 0 => full [0..dims.experts)

    pub fn resolve(self: ExpertRange, total_experts: u32) !struct { first: u32, last: u32, count: u32 } {
        const hi = if (self.last == 0) total_experts else self.last;
        if (self.first >= hi or hi > total_experts) return error.InvalidExpertRange;
        return .{ .first = self.first, .last = hi, .count = hi - self.first };
    }
};

pub const LayerSelection = struct {
    start_layer: u32 = 0,
    num_layers: u32,
    /// Optional explicit bitmask of REMOTE layers to load (bit L == 1 => load layer L).
    /// When null, loads layers `[start_layer .. num_layers)`.
    remote_layer_mask: ?u128 = null,

    pub fn fromLocalLayers(num_layers: u32, local_layers: u32) LayerSelection {
        return .{
            .start_layer = @min(local_layers, num_layers),
            .num_layers = num_layers,
            .remote_layer_mask = null,
        };
    }

    /// Build a remote layer selection from a GPU `local_layer_mask` (bit L == 1 => kept on GPU).
    /// Fails closed when `num_layers == 0` or `num_layers > MAX_MASK_LAYERS` (128).
    pub fn fromLocalLayerMaskChecked(num_layers: u32, local_mask: u128) !LayerSelection {
        if (num_layers == 0) return error.InvalidModelDims;
        if (num_layers > MAX_MASK_LAYERS) return error.LayerCountExceedsMaskCap;
        const all_mask: u128 = if (num_layers == 128)
            std.math.maxInt(u128)
        else
            (@as(u128, 1) << @intCast(num_layers)) - 1;
        return .{
            .start_layer = 0,
            .num_layers = num_layers,
            .remote_layer_mask = all_mask & ~local_mask,
        };
    }

    /// Build a remote layer selection from a GPU `local_layer_mask` (bit L == 1 => kept on GPU).
    pub fn fromLocalLayerMask(num_layers: u32, local_mask: u128) LayerSelection {
        const all_mask: u128 = if (num_layers >= 128)
            std.math.maxInt(u128)
        else
            (@as(u128, 1) << @intCast(num_layers)) - 1;
        return .{
            .start_layer = 0,
            .num_layers = num_layers,
            .remote_layer_mask = all_mask & ~local_mask,
        };
    }

    pub fn includes(self: LayerSelection, layer: u32) bool {
        if (layer >= self.num_layers) return false;
        if (self.remote_layer_mask) |mask| {
            if (layer >= 128) return false;
            return ((mask >> @intCast(layer)) & 1) != 0;
        }
        return layer >= self.start_layer;
    }

    pub fn firstSelected(self: LayerSelection) ?u32 {
        var l: u32 = 0;
        while (l < self.num_layers) : (l += 1) {
            if (self.includes(l)) return l;
        }
        return null;
    }

    pub fn countSelected(self: LayerSelection) u32 {
        var n: u32 = 0;
        var l: u32 = 0;
        while (l < self.num_layers) : (l += 1) {
            if (self.includes(l)) n += 1;
        }
        return n;
    }
};

/// Lock-free startup load progress snapshot (`bytes_loaded / bytes_total`, `elapsed_ms`).
pub const LoadProgressSnapshot = struct {
    bytes_loaded: u64,
    bytes_total: u64,
    elapsed_ms: u64,
    active: bool,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Thread-safe atomic startup weight-loading counter (strictly startup-only; zero hot-path use).
pub const LoadProgress = struct {
    bytes_loaded: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    bytes_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    start_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    elapsed_ms: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    active: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(total_bytes: u64) LoadProgress {
        return .{
            .bytes_loaded = std.atomic.Value(u64).init(0),
            .bytes_total = std.atomic.Value(u64).init(total_bytes),
            .start_ns = std.atomic.Value(u64).init(0),
            .elapsed_ms = std.atomic.Value(u64).init(0),
            .active = std.atomic.Value(bool).init(false),
        };
    }

    pub fn begin(self: *LoadProgress, total_bytes: u64) void {
        self.bytes_loaded.store(0, .release);
        self.bytes_total.store(total_bytes, .release);
        self.elapsed_ms.store(0, .release);
        self.start_ns.store(monotonicNs(), .release);
        self.active.store(true, .release);
    }

    pub fn addTotal(self: *LoadProgress, nbytes: u64) void {
        _ = self.bytes_total.fetchAdd(nbytes, .acq_rel);
    }

    pub fn addLoaded(self: *LoadProgress, nbytes: u64) void {
        _ = self.bytes_loaded.fetchAdd(nbytes, .acq_rel);
    }

    pub fn finish(self: *LoadProgress) void {
        if (!self.active.load(.acquire)) return;
        const t0 = self.start_ns.load(.acquire);
        if (t0 > 0) {
            const dt = monotonicNs() -| t0;
            self.elapsed_ms.store(if (dt > 0) @max(@as(u64, 1), dt / std.time.ns_per_ms) else 0, .release);
        }
        self.active.store(false, .release);
    }

    pub fn snapshot(self: *const LoadProgress) LoadProgressSnapshot {
        const act = self.active.load(.acquire);
        const el: u64 = if (act) blk: {
            const t0 = self.start_ns.load(.acquire);
            break :blk if (t0 > 0) (monotonicNs() -| t0) / std.time.ns_per_ms else 0;
        } else self.elapsed_ms.load(.acquire);
        return .{
            .bytes_loaded = self.bytes_loaded.load(.acquire),
            .bytes_total = self.bytes_total.load(.acquire),
            .elapsed_ms = el,
            .active = act,
        };
    }
};

pub const LoadOptions = struct {
    num_threads: u32 = DEFAULT_LOAD_THREADS,
    chunk_bytes: usize = DEFAULT_CHUNK_BYTES,
    ep: ExpertRange = .{},
    progress: ?*LoadProgress = null,

    pub fn validate(self: LoadOptions) !void {
        if (self.num_threads == 0 or self.num_threads > MAX_LOAD_THREADS) {
            return error.InvalidThreadCount;
        }
        if (self.chunk_bytes < MIN_CHUNK_BYTES or self.chunk_bytes > MAX_CHUNK_BYTES) {
            return error.InvalidChunkSize;
        }
    }
};

/// Required per-codec divisibility for `hidden` and `inter` dimensions.
/// Enforces exact codec block alignment rather than a blanket `% 8` check.
pub fn requiredDimAlignment(quant: QuantKind) u32 {
    return switch (quant) {
        .bf16 => 8,
        .nvfp4 => 16,
        .mxfp4 => 32,
        .fp8 => 128,
    };
}

/// Validate non-zero MoE dimensions and exact per-codec alignment (`BF16 % 8`,
/// `NVFP4 % 16`, `MXFP4 % 32`, `FP8-B128 % 128`).
pub fn validateDims(quant: QuantKind, dims: Dims) !void {
    if (dims.experts == 0 or dims.hidden == 0 or dims.inter == 0) {
        return error.InvalidModelDims;
    }
    const req = requiredDimAlignment(quant);
    if ((dims.hidden % req) != 0 or (dims.inter % req) != 0) {
        return error.UnalignedDimension;
    }
}

fn checkedMulUsize(a_val: usize, b_val: usize) !usize {
    return std.math.mul(usize, a_val, b_val) catch return error.IntegerOverflow;
}

fn checkedAddUsize(a_val: usize, b_val: usize) !usize {
    return std.math.add(usize, a_val, b_val) catch return error.IntegerOverflow;
}

fn checkedMulU64(a_val: u64, b_val: u64) !u64 {
    return std.math.mul(u64, a_val, b_val) catch return error.IntegerOverflow;
}

fn checkedAddU64(a_val: u64, b_val: u64) !u64 {
    return std.math.add(u64, a_val, b_val) catch return error.IntegerOverflow;
}

pub const LayerSlices = struct {
    wg: []u8,
    sg: []u8,
    wu: []u8,
    su: []u8,
    wd: []u8,
    sd: []u8,
    /// Optional per-expert FP32 global scales (NVFP4 `weight_scale_2`; defaults to 1.0 when absent).
    s2_g: ?[]f32 = null,
    s2_u: ?[]f32 = null,
    s2_d: ?[]f32 = null,
};

pub const LayerBytePlan = struct {
    wg_off: usize,
    wg_len: usize,
    sg_off: usize,
    sg_len: usize,
    wu_off: usize,
    wu_len: usize,
    su_off: usize,
    su_len: usize,
    wd_off: usize,
    wd_len: usize,
    sd_off: usize,
    sd_len: usize,
    gu_w_stride: usize,
    gu_s_stride: usize,
    dn_w_stride: usize,
    dn_s_stride: usize,
    owned_experts: u32,
    total_bytes: usize,

    /// The decoder subtracts e_start before indexing this rank-local table.
    pub fn populateDecodePtrs(plan: LayerBytePlan, dst_ptrs: anytype, arena_gpu: u64, no_gate: bool, need_scale: bool) !void {
        if (dst_ptrs.len != plan.owned_experts) return error.InvalidExpertRange;
        for (dst_ptrs, 0..) |*row, le| {
            row.* = .{
                .wg = if (no_gate) 0 else arena_gpu + plan.wg_off + le * plan.gu_w_stride,
                .sg = if (!need_scale or no_gate) 0 else arena_gpu + plan.sg_off + le * plan.gu_s_stride,
                .wu = arena_gpu + plan.wu_off + le * plan.gu_w_stride,
                .su = if (!need_scale) 0 else arena_gpu + plan.su_off + le * plan.gu_s_stride,
                .wd = arena_gpu + plan.wd_off + le * plan.dn_w_stride,
                .sd = if (!need_scale) 0 else arena_gpu + plan.sd_off + le * plan.dn_s_stride,
                .s2_g = 1.0,
                .s2_u = 1.0,
                .s2_d = 1.0,
            };
        }
    }

    pub fn payloadBytes(self: LayerBytePlan) u64 {
        return @as(u64, self.wg_len + self.sg_len + self.wu_len + self.su_len + self.wd_len + self.sd_len);
    }

    pub fn bindSlices(
        self: LayerBytePlan,
        arena: []u8,
        s2_g: ?[]f32,
        s2_u: ?[]f32,
        s2_d: ?[]f32,
    ) LayerSlices {
        return .{
            .wg = if (self.wg_len > 0) arena[self.wg_off .. self.wg_off + self.wg_len] else &.{},
            .sg = if (self.sg_len > 0) arena[self.sg_off .. self.sg_off + self.sg_len] else &.{},
            .wu = if (self.wu_len > 0) arena[self.wu_off .. self.wu_off + self.wu_len] else &.{},
            .su = if (self.su_len > 0) arena[self.su_off .. self.su_off + self.su_len] else &.{},
            .wd = if (self.wd_len > 0) arena[self.wd_off .. self.wd_off + self.wd_len] else &.{},
            .sd = if (self.sd_len > 0) arena[self.sd_off .. self.sd_off + self.sd_len] else &.{},
            .s2_g = s2_g,
            .s2_u = s2_u,
            .s2_d = s2_d,
        };
    }
};

// ============================================================================
// POSIX F_NOCACHE Positional I/O Primitives (zero mmap, zero page-cache bloat)
// ============================================================================

const F_NOCACHE: c_int = 48; // macOS <sys/fcntl.h>
const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;

extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;

/// Explicitly enable `F_NOCACHE` on macOS and fail closed if `fcntl` returns an error.
pub fn setNoCacheFd(fd: c_int) !void {
    if (comptime builtin.os.tag == .macos) {
        if (fcntl(fd, F_NOCACHE, @as(c_int, 1)) < 0) {
            return error.FNoCacheFailed;
        }
    }
}

fn openNoCache(path_z: [*:0]const u8) !c_int {
    while (true) {
        const fd = open(path_z, O_RDONLY);
        if (fd >= 0) {
            errdefer _ = close(fd);
            try setNoCacheFd(fd);
            return fd;
        }
        switch (std.c.errno(fd)) {
            .INTR => continue,
            .NOENT, .NOTDIR => return error.FileNotFound,
            .ACCES, .PERM => return error.AccessDenied,
            .MFILE, .NFILE, .NOMEM => return error.SystemResources,
            .ISDIR => return error.IsDir,
            .NAMETOOLONG => return error.NameTooLong,
            else => return error.OpenFailed,
        }
    }
}

fn fileSizeFd(fd: c_int) !u64 {
    const end = lseek(fd, 0, SEEK_END);
    if (end < 0) return error.IoReadFailed;
    return @intCast(end);
}

/// Positional read-all with EINTR retry and short-read loop.
pub fn preadAll(fd: c_int, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off_u64 = try checkedAddU64(file_off, done);
        const off_i64 = std.math.cast(i64, off_u64) orelse return error.IntegerOverflow;
        const rc = pread(fd, dst.ptr + done, dst.len - done, off_i64);
        if (rc < 0) {
            const err = std.posix.errno(rc);
            if (err == .INTR) continue;
            return error.IoReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

/// Positional read in bounded chunks (default 16 MiB) keeping syscalls bounded & cache-clean.
/// Fails closed on chunk sizes outside `[MIN_CHUNK_BYTES, MAX_CHUNK_BYTES]`.
pub fn preadChunked(fd: c_int, dst: []u8, file_off: u64, chunk_bytes: usize) !void {
    if (chunk_bytes < MIN_CHUNK_BYTES or chunk_bytes > MAX_CHUNK_BYTES) {
        return error.InvalidChunkSize;
    }
    var done: usize = 0;
    while (done < dst.len) {
        const take = @min(chunk_bytes, dst.len - done);
        const cur_off = try checkedAddU64(file_off, done);
        try preadAll(fd, dst[done .. done + take], cur_off);
        done += take;
    }
}

// ============================================================================
// Standalone Fail-Closed Safetensors Directory & Index Reader (`HfPack`)
// ============================================================================

/// Reject empty strings, path separators, NUL bytes, `.`, and `..` in shard filenames.
pub fn validateSafeShardName(name: []const u8) !void {
    if (name.len == 0) return error.InvalidShardPath;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.InvalidShardPath;
    for (name) |ch| {
        if (ch == '/' or ch == '\\' or ch == 0) return error.InvalidShardPath;
    }
    if (std.mem.indexOf(u8, name, "..") != null) return error.InvalidShardPath;
}

fn jsonAsU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        else => null,
    };
}

fn lessStr(_: void, lhs: []const u8, rhs: []const u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

pub const HfPack = struct {
    arena: std.heap.ArenaAllocator,
    dir: []const u8 = "",
    missing: u32 = 0,
    files: std.ArrayList([]const u8) = .empty,
    names: std.StringArrayHashMapUnmanaged(TensorInfo) = .empty,
    owner: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) HfPack {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *HfPack) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Open a Hugging Face checkpoint directory fail-closed via `model.safetensors.index.json`
    /// (if present) or `*.safetensors` scan. Reads ONLY safetensors headers using `F_NOCACHE`
    /// positional `pread` (never mmaps shard weights).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !HfPack {
        var p = init(gpa);
        errdefer p.deinit();
        const a = p.arena.allocator();
        p.dir = try a.dupe(u8, dir);

        const cwd = std.Io.Dir.cwd();
        var shards: std.ArrayList([]const u8) = .empty;

        const index_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (cwd.readFileAlloc(io, index_path, a, .limited(MAX_INDEX_BYTES))) |text| {
            try p.useIndex(text);
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            var it = p.owner.valueIterator();
            while (it.next()) |f| {
                const gop = try seen.getOrPut(a, f.*);
                if (!gop.found_existing) {
                    try shards.append(a, f.*);
                }
            }
        } else |err| switch (err) {
            error.FileNotFound => {
                var d = try cwd.openDir(io, dir, .{ .iterate = true });
                defer d.close(io);
                var it = d.iterate();
                while (try it.next(io)) |ent| {
                    if (std.mem.endsWith(u8, ent.name, ".safetensors")) {
                        try validateSafeShardName(ent.name);
                        try shards.append(a, try a.dupe(u8, ent.name));
                    }
                }
            },
            else => return err,
        }

        if (shards.items.len == 0) return error.NoSafetensors;
        std.mem.sort([]const u8, shards.items, {}, lessStr);

        for (shards.items) |shard_name| {
            try validateSafeShardName(shard_name);
            const full_path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, shard_name }, 0);
            const fd = openNoCache(full_path.ptr) catch |err| switch (err) {
                error.FileNotFound => {
                    p.missing += 1;
                    continue;
                },
                else => return err,
            };
            defer _ = close(fd);

            const fsize = try fileSizeFd(fd);
            if (fsize < 8) return error.BadSafetensors;
            var head: [8]u8 = undefined;
            try preadAll(fd, &head, 0);
            const hlen = std.mem.readInt(u64, &head, .little);
            if (hlen == 0 or hlen > MAX_HEADER_BYTES or hlen > fsize - 8) {
                return error.BadSafetensors;
            }
            const hlen_usize = std.math.cast(usize, hlen) orelse return error.BadSafetensors;
            const hdr_json = try a.alloc(u8, hlen_usize);
            try preadAll(fd, hdr_json, 8);
            try p.addHeader(shard_name, hdr_json, fsize - 8 - hlen);
        }

        return p;
    }

    pub fn useIndex(self: *HfPack, json_text: []const u8) !void {
        const a = self.arena.allocator();
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, json_text, .{}) catch {
            return error.BadIndex;
        };
        if (parsed != .object) return error.BadIndex;
        const wm_val = parsed.object.get("weight_map") orelse return error.BadIndex;
        if (wm_val != .object) return error.BadIndex;
        if (self.files.items.len != 0 or self.owner.count() != 0 or wm_val.object.count() == 0) {
            return error.BadIndex;
        }
        var chk = wm_val.object.iterator();
        while (chk.next()) |e| {
            if (e.value_ptr.* != .string) return error.BadIndex;
            try validateSafeShardName(e.value_ptr.string);
        }
        try self.owner.ensureTotalCapacity(a, @intCast(wm_val.object.count()));
        var it = wm_val.object.iterator();
        while (it.next()) |e| {
            self.owner.putAssumeCapacity(e.key_ptr.*, e.value_ptr.string);
        }
    }

    pub fn addHeader(self: *HfPack, file_name: []const u8, hdr_json: []const u8, data_len: u64) !void {
        try validateSafeShardName(file_name);
        if (hdr_json.len == 0 or hdr_json.len > MAX_HEADER_BYTES) return error.BadSafetensors;
        const a = self.arena.allocator();
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, hdr_json, .{}) catch {
            return error.BadSafetensors;
        };
        if (parsed != .object) return error.BadSafetensors;

        const file_id: u32 = @intCast(self.files.items.len);
        const file_copy = try a.dupe(u8, file_name);
        const data_base: u64 = std.math.add(u64, 8, @as(u64, @intCast(hdr_json.len))) catch {
            return error.BadSafetensors;
        };

        // Pass 1: strict validation into temporary buffer before mutating pack state
        const PendingEntry = struct { key: []const u8, info: TensorInfo };
        var pending: std.ArrayList(PendingEntry) = .empty;
        defer pending.deinit(a);
        var chk = parsed.object.iterator();
        while (chk.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            if (self.owner.count() > 0) {
                const own = self.owner.get(kv.key_ptr.*) orelse continue;
                if (!std.mem.eql(u8, own, file_name)) continue;
            }
            if (self.names.contains(kv.key_ptr.*)) return error.DuplicateTensor;
            const info = try parseTensorEntry(kv.value_ptr.*, data_base, data_len, file_id);
            try pending.append(a, .{ .key = kv.key_ptr.*, .info = info });
        }

        // Pass 2: atomic commit
        try self.files.append(a, file_copy);
        try self.names.ensureUnusedCapacity(a, pending.items.len);
        for (pending.items) |ent| {
            const gop = self.names.getOrPutAssumeCapacity(ent.key);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = ent.info;
        }
    }

    pub fn get(self: *const HfPack, name: []const u8) ?TensorInfo {
        return self.names.get(name);
    }
};

fn parseTensorEntry(val: std.json.Value, data_base: u64, data_len: u64, file_id: u32) !TensorInfo {
    if (val != .object) return error.BadSafetensors;
    const obj = val.object;
    const dtype_val = obj.get("dtype") orelse return error.BadSafetensors;
    if (dtype_val != .string) return error.BadSafetensors;
    const dtype = DType.parse(dtype_val.string) orelse return error.UnsupportedDType;

    const shape_val = obj.get("shape") orelse return error.BadSafetensors;
    if (shape_val != .array) return error.BadSafetensors;
    if (shape_val.array.items.len > MAX_RANK) return error.RankTooHigh;

    var shape: [MAX_RANK]usize = @splat(1);
    var elem_count: u64 = 1;
    for (shape_val.array.items, 0..) |dv, idx| {
        const d_u64 = jsonAsU64(dv) orelse return error.BadSafetensors;
        const d_usize = std.math.cast(usize, d_u64) orelse return error.IntegerOverflow;
        shape[idx] = d_usize;
        elem_count = try checkedMulU64(elem_count, d_u64);
    }
    const expected_bytes = try checkedMulU64(elem_count, @as(u64, dtype.size()));

    const offs_val = obj.get("data_offsets") orelse return error.BadSafetensors;
    if (offs_val != .array or offs_val.array.items.len != 2) return error.BadSafetensors;
    const begin = jsonAsU64(offs_val.array.items[0]) orelse return error.BadSafetensors;
    const end = jsonAsU64(offs_val.array.items[1]) orelse return error.BadSafetensors;
    if (end < begin or end > data_len) return error.BadSafetensors;
    const nbytes = end - begin;
    if (nbytes != expected_bytes) return error.BadSafetensors;
    const start = try checkedAddU64(data_base, begin);
    const abs_end = try checkedAddU64(start, nbytes);
    _ = std.math.cast(i64, abs_end) orelse return error.IntegerOverflow;

    return .{
        .file = file_id,
        .dtype = dtype,
        .rank = @intCast(shape_val.array.items.len),
        .shape = shape,
        .start = start,
        .nbytes = nbytes,
    };
}

// ============================================================================
// Prefix Discovery, Layout Probe & Arena Byte Planning
// ============================================================================

const EXPERT_PREFIX_FMTS = [_][]const u8{
    "model.language_model.layers.{d}.mlp.experts",
    "language_model.model.layers.{d}.mlp.experts",
    "model.layers.{d}.mlp.experts",
    "layers.{d}.ffn.experts",
    "model.layers.{d}.ffn.experts",
    "language_model.model.layers.{d}.block_sparse_moe.experts",
    "model.layers.{d}.block_sparse_moe.experts",
    "backbone.layers.{d}.mixer.experts",
    "model.layers.{d}.moe.experts",
    "model.layers.{d}.feed_forward.experts",
};

const FUSED_GU_NAMES = [_][]const u8{
    "gate_up_proj",
    "gate_up_proj.weight",
    "gate_up_proj_blocks",
};

const FUSED_DN_NAMES = [_][]const u8{
    "down_proj",
    "down_proj.weight",
    "down_proj_blocks",
};

const FUSED_GU_SCALE_NAMES = [_][]const u8{
    "gate_up_proj_scale_inv",
    "gate_up_proj.weight_scale_inv",
    "gate_up_proj_scales",
    "gate_up_proj_scale",
    "gate_up_proj.weight_scale",
    "gate_up_proj.scale",
};

const FUSED_DN_SCALE_NAMES = [_][]const u8{
    "down_proj_scale_inv",
    "down_proj.weight_scale_inv",
    "down_proj_scales",
    "down_proj_scale",
    "down_proj.weight_scale",
    "down_proj.scale",
};

const FUSED_GU_SCALE2_NAMES = [_][]const u8{
    "gate_up_proj.weight_scale_2",
    "gate_up_proj_scale_2",
};

const FUSED_DN_SCALE2_NAMES = [_][]const u8{
    "down_proj.weight_scale_2",
    "down_proj_scale_2",
};

fn formatExpertPrefix(buf: []u8, fmt_idx: usize, layer: u32) ![]const u8 {
    return switch (fmt_idx) {
        0 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[0], .{layer}),
        1 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[1], .{layer}),
        2 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[2], .{layer}),
        3 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[3], .{layer}),
        4 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[4], .{layer}),
        5 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[5], .{layer}),
        6 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[6], .{layer}),
        7 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[7], .{layer}),
        8 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[8], .{layer}),
        9 => std.fmt.bufPrint(buf, EXPERT_PREFIX_FMTS[9], .{layer}),
        else => error.UnsupportedCheckpointLayout,
    };
}

fn packGet(pack: anytype, key: []const u8) ?@TypeOf(pack.names.get(key).?) {
    return pack.names.get(key);
}

fn dtypeIsBf16(dt: anytype) bool {
    return dt == .bf16;
}

fn dtypeIsF8E4m3(dt: anytype) bool {
    return dt == .f8_e4m3;
}

fn dtypeIsF8E8m0(dt: anytype) bool {
    return @hasField(@TypeOf(dt), "f8_e8m0") and dt == .f8_e8m0;
}

fn dtypeIsI8(dt: anytype) bool {
    return @hasField(@TypeOf(dt), "i8") and dt == .i8;
}

fn dtypeIsU8(dt: anytype) bool {
    return @hasField(@TypeOf(dt), "u8") and dt == .u8;
}

fn dtypeIsF32(dt: anytype) bool {
    return dt == .f32;
}

fn dtypeMatchesWeight(dt: anytype, quant: QuantKind) bool {
    return switch (quant) {
        .bf16 => dtypeIsBf16(dt),
        .fp8 => dtypeIsF8E4m3(dt),
        .mxfp4 => dtypeIsI8(dt) or dtypeIsU8(dt),
        .nvfp4 => dtypeIsU8(dt) or dtypeIsI8(dt),
    };
}

fn dtypeMatchesScale(dt: anytype, quant: QuantKind) bool {
    return switch (quant) {
        .bf16 => false,
        .fp8 => dtypeIsF32(dt) or dtypeIsBf16(dt),
        .mxfp4 => dtypeIsF8E8m0(dt) or dtypeIsU8(dt),
        .nvfp4 => dtypeIsF8E4m3(dt) or dtypeIsU8(dt),
    };
}

fn lookupFirstOf(pack: anytype, prefix: []const u8, candidates: []const []const u8, kbuf: []u8) ?@TypeOf(pack.names.get("").?) {
    for (candidates) |suffix| {
        const k = std.fmt.bufPrint(kbuf, "{s}.{s}", .{ prefix, suffix }) catch continue;
        if (pack.names.get(k)) |info| return info;
    }
    return null;
}

fn lookupPerExpert(
    pack: anytype,
    prefix: []const u8,
    e: u32,
    role_names: []const []const u8,
    kind_names: []const []const u8,
    kbuf: []u8,
) ?@TypeOf(pack.names.get("").?) {
    for (role_names) |rn| {
        for (kind_names) |kn| {
            const k = std.fmt.bufPrint(kbuf, "{s}.{d}.{s}.{s}", .{ prefix, e, rn, kn }) catch continue;
            if (pack.names.get(k)) |info| return info;
        }
    }
    return null;
}

const PrefixProbe = struct {
    fmt_idx: usize,
    is_stacked_fused: bool,
    is_per_expert_fused: bool,
};

fn findExpertPrefix(pack: anytype, layer: u32, no_gate: bool, probe_expert: u32) ?PrefixProbe {
    var pbuf: [160]u8 = undefined;
    var kbuf: [256]u8 = undefined;
    for (0..EXPERT_PREFIX_FMTS.len) |fi| {
        const pre = formatExpertPrefix(&pbuf, fi, layer) catch continue;
        if (!no_gate and lookupFirstOf(pack, pre, &FUSED_GU_NAMES, &kbuf) != null) {
            return .{ .fmt_idx = fi, .is_stacked_fused = true, .is_per_expert_fused = false };
        }
        if (!no_gate and lookupPerExpert(pack, pre, probe_expert, &.{"gate_up_proj"}, &.{"weight"}, &kbuf) != null) {
            return .{ .fmt_idx = fi, .is_stacked_fused = false, .is_per_expert_fused = true };
        }
        const probe_roles: []const []const u8 = if (no_gate)
            &.{ "up_proj", "w3" }
        else
            &.{ "gate_proj", "w1", "up_proj", "w3" };
        if (lookupPerExpert(pack, pre, probe_expert, probe_roles, &.{"weight"}, &kbuf) != null) {
            return .{ .fmt_idx = fi, .is_stacked_fused = false, .is_per_expert_fused = false };
        }
    }
    return null;
}

/// Returns true if the checkpoint contains non-expert backbone tensors (e.g., embeddings,
/// lm_head, or attention norms) indicating an unmodified full official HF checkpoint
/// where full-shard `mmap` would bloat Mac unified memory.
pub fn hasNonExpertTensors(pack: anytype) bool {
    const markers = [_][]const u8{
        "lm_head.weight",
        "head.weight",
        "embed.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "backbone.embeddings.weight",
        "language_model.model.embed_tokens.weight",
    };
    for (markers) |m| {
        if (pack.names.get(m) != null) return true;
    }
    return false;
}

fn weightInDim(quant: QuantKind, logical_in: usize) usize {
    return switch (quant) {
        .bf16, .fp8 => logical_in,
        .mxfp4, .nvfp4 => logical_in / 2,
    };
}

fn scaleDims2D(quant: QuantKind, out_dim: usize, in_dim: usize) struct { rows: usize, cols: usize } {
    return switch (quant) {
        .bf16 => .{ .rows = 0, .cols = 0 },
        .fp8 => .{ .rows = out_dim / 128, .cols = in_dim / 128 },
        .mxfp4 => .{ .rows = out_dim, .cols = in_dim / 32 },
        .nvfp4 => .{ .rows = out_dim, .cols = in_dim / 16 },
    };
}

fn expectShape2D(info: anytype, out_dim: usize, in_dim: usize) !void {
    const s = info.dims();
    if (s.len != 2) return error.UnexpectedExpertTensorShape;
    if (s[0] == out_dim and s[1] == in_dim) return;
    if (out_dim != in_dim and s[0] == in_dim and s[1] == out_dim) {
        return error.TransposedExpertTensor;
    }
    return error.UnexpectedExpertTensorShape;
}

fn expectShape3D(info: anytype, e_dim: usize, out_dim: usize, in_dim: usize) !void {
    const s = info.dims();
    if (s.len != 3) return error.UnexpectedExpertTensorShape;
    if (s[0] == e_dim and s[1] == out_dim and s[2] == in_dim) return;
    if (s[0] == e_dim and out_dim != in_dim and s[1] == in_dim and s[2] == out_dim) {
        return error.TransposedExpertTensor;
    }
    return error.UnexpectedExpertTensorShape;
}

fn expectGateUpWeightShape(info: anytype, quant: QuantKind, dims: Dims, is_stacked: bool) !void {
    const two_i = try checkedMulUsize(2, dims.inter);
    const in_w = weightInDim(quant, dims.hidden);
    const s = info.dims();
    if (is_stacked) {
        expectShape3D(info, dims.experts, two_i, in_w) catch |err| {
            // Also classify FP4 `[E, H, I]` (packed along transposed 2*I axis) as TransposedExpertTensor
            if ((quant == .mxfp4 or quant == .nvfp4) and s.len == 3 and
                s[0] == dims.experts and s[1] == dims.hidden and s[2] == dims.inter)
            {
                return error.TransposedExpertTensor;
            }
            return err;
        };
    } else {
        expectShape2D(info, two_i, in_w) catch |err| {
            if ((quant == .mxfp4 or quant == .nvfp4) and s.len == 2 and
                s[0] == dims.hidden and s[1] == dims.inter)
            {
                return error.TransposedExpertTensor;
            }
            return err;
        };
    }
}

fn expectGateUpScaleShape(info: anytype, quant: QuantKind, dims: Dims, is_stacked: bool) !void {
    const two_i = try checkedMulUsize(2, dims.inter);
    const sd = scaleDims2D(quant, two_i, dims.hidden);
    if (is_stacked) {
        try expectShape3D(info, dims.experts, sd.rows, sd.cols);
    } else {
        try expectShape2D(info, sd.rows, sd.cols);
    }
}

fn expectProjWeightShape(info: anytype, quant: QuantKind, out_dim: usize, in_dim: usize, stacked_e: ?usize) !void {
    const in_w = weightInDim(quant, in_dim);
    if (stacked_e) |e| {
        try expectShape3D(info, e, out_dim, in_w);
    } else {
        try expectShape2D(info, out_dim, in_w);
    }
}

fn expectProjScaleShape(info: anytype, quant: QuantKind, out_dim: usize, in_dim: usize, stacked_e: ?usize) !void {
    const sd = scaleDims2D(quant, out_dim, in_dim);
    if (stacked_e) |e| {
        try expectShape3D(info, e, sd.rows, sd.cols);
    } else {
        try expectShape2D(info, sd.rows, sd.cols);
    }
}

fn expectPerExpertScale2Shape(info: anytype) !void {
    const s = info.dims();
    if (s.len == 0) return;
    if (s.len == 1 and s[0] == 1) return;
    return error.UnexpectedExpertTensorShape;
}

fn expectStackedScale2Shape(info: anytype, e_total: usize) !void {
    const s = info.dims();
    if (s.len == 0) return;
    if (s.len == 1 and (s[0] == 1 or s[0] == e_total)) return;
    if (s.len == 2 and s[0] == e_total and s[1] == 1) return;
    return error.UnexpectedExpertTensorShape;
}

/// Legacy helper for callers that do not pass model `dims` at probe time (`qwen4_hf_loader.detectLayout`).
/// Still validates dtype and scale dtype fail-closed; exact shape checks run in `readLayer`.
pub fn detectLayoutUncheckedDims(
    pack: anytype,
    layer: u32,
    num_layers: u32,
    quant: QuantKind,
) !Layout {
    return detectLayoutImpl(pack, layer, num_layers, quant, .{ .experts = 1, .hidden = 128, .inter = 128 }, false, 0);
}

/// Explicit fail-closed layout probe across all Official HF Big 4 formats + pre-sliced Mac dirs.
/// Validates per-codec dimension alignment, weight dtype, scale dtype, and exact tensor shapes
/// against requested `quant` and `dims` with zero silent fallback.
pub fn detectLayout(
    pack: anytype,
    layer: u32,
    num_layers: u32,
    quant: QuantKind,
    dims: Dims,
) !Layout {
    return detectLayoutForRange(pack, layer, num_layers, quant, dims, .{});
}

/// A rank-local checkpoint may have no tensors at all for the other rank.
/// Shape checks on stacked tensors still use the global expert count.
pub fn detectLayoutForRange(
    pack: anytype,
    layer: u32,
    num_layers: u32,
    quant: QuantKind,
    dims: Dims,
    ep: ExpertRange,
) !Layout {
    try validateDims(quant, dims);
    const er = try ep.resolve(dims.experts);
    return detectLayoutImpl(pack, layer, num_layers, quant, dims, true, er.first);
}

fn detectLayoutImpl(
    pack: anytype,
    layer: u32,
    num_layers: u32,
    quant: QuantKind,
    dims: Dims,
    check_shapes: bool,
    probe_expert: u32,
) !Layout {
    if (layer >= num_layers) return error.NoRemoteMoeLayers;
    var kbuf: [256]u8 = undefined;

    // 1. Pre-sliced `prepare_qwen4.py --role mac` stacked layout (`layers.{L}.w1_weight` / `w3_weight`)
    const pre_w_key = try std.fmt.bufPrint(&kbuf, "layers.{d}.{s}", .{ layer, if (dims.no_gate) "w3_weight" else "w1_weight" });
    if (pack.names.get(pre_w_key)) |wi| {
        if (!dtypeMatchesWeight(wi.dtype, quant)) return error.QuantModeMismatch;
        if (check_shapes) {
            try expectProjWeightShape(&wi, quant, dims.inter, dims.hidden, dims.experts);
        }
        return .pre_sliced;
    }

    // 2. Official HF expert layouts across all known prefixes
    if (findExpertPrefix(pack, layer, dims.no_gate, probe_expert)) |probe| {
        var pbuf: [160]u8 = undefined;
        const pre = try formatExpertPrefix(&pbuf, probe.fmt_idx, layer);

        if (probe.is_stacked_fused) {
            const gu_w = lookupFirstOf(pack, pre, &FUSED_GU_NAMES, &kbuf) orelse return error.MissingExpertTensor;
            if (!dtypeMatchesWeight(gu_w.dtype, quant)) return error.QuantModeMismatch;
            if (check_shapes) {
                try expectGateUpWeightShape(&gu_w, quant, dims, true);
            }
            if (quant != .bf16) {
                const gu_s = lookupFirstOf(pack, pre, &FUSED_GU_SCALE_NAMES, &kbuf) orelse return error.QuantModeMismatch;
                if (!dtypeMatchesScale(gu_s.dtype, quant)) return error.QuantModeMismatch;
                // Disambiguate MXFP4 (g32) vs NVFP4 (g16) when both use U8 scales by exact scale byte count
                if (check_shapes and (quant == .mxfp4 or quant == .nvfp4)) {
                    const g: u64 = if (quant == .nvfp4) 16 else 32;
                    const e2 = try checkedMulU64(@as(u64, dims.experts), 2);
                    const e2i = try checkedMulU64(e2, @as(u64, dims.inter));
                    const want_s = try checkedMulU64(e2i, @as(u64, dims.hidden) / g);
                    if (gu_s.nbytes != want_s) return error.QuantModeMismatch;
                }
                if (check_shapes) {
                    try expectGateUpScaleShape(&gu_s, quant, dims, true);
                }
            } else {
                // BF16 must not carry quant scales
                if (lookupFirstOf(pack, pre, &FUSED_GU_SCALE_NAMES, &kbuf) != null) return error.QuantModeMismatch;
            }
            return switch (quant) {
                .bf16 => .official_bf16_fused,
                .fp8 => .official_fp8_fused,
                .mxfp4 => .official_mxfp4_fused,
                .nvfp4 => .official_nvfp4_fused,
            };
        }

        // Per-expert fused or split
        const sample_w = if (probe.is_per_expert_fused)
            lookupPerExpert(pack, pre, probe_expert, &.{"gate_up_proj"}, &.{"weight"}, &kbuf)
        else
            lookupPerExpert(pack, pre, probe_expert, if (dims.no_gate) &.{ "up_proj", "w3" } else &.{ "gate_proj", "w1" }, &.{"weight"}, &kbuf);
        const wi = sample_w orelse return error.MissingExpertTensor;
        if (!dtypeMatchesWeight(wi.dtype, quant)) return error.QuantModeMismatch;
        if (check_shapes) {
            if (probe.is_per_expert_fused) {
                try expectGateUpWeightShape(&wi, quant, dims, false);
            } else {
                try expectProjWeightShape(&wi, quant, dims.inter, dims.hidden, null);
            }
        }

        const scale_kinds: []const []const u8 = switch (quant) {
            .bf16 => &.{},
            .fp8 => &.{ "weight_scale_inv", "weight_scale" },
            .mxfp4 => &.{ "scale", "weight_scale" },
            .nvfp4 => &.{ "weight_scale", "scale" },
        };
        if (quant != .bf16) {
            const sample_s = if (probe.is_per_expert_fused)
                lookupPerExpert(pack, pre, probe_expert, &.{"gate_up_proj"}, scale_kinds, &kbuf)
            else
                lookupPerExpert(pack, pre, probe_expert, if (dims.no_gate) &.{ "up_proj", "w3" } else &.{ "gate_proj", "w1" }, scale_kinds, &kbuf);
            const si = sample_s orelse return error.QuantModeMismatch;
            if (!dtypeMatchesScale(si.dtype, quant)) return error.QuantModeMismatch;
            if (check_shapes and (quant == .mxfp4 or quant == .nvfp4)) {
                const g: u64 = if (quant == .nvfp4) 16 else 32;
                const row_mult: u64 = if (probe.is_per_expert_fused) 2 else 1;
                const rows = try checkedMulU64(row_mult, @as(u64, dims.inter));
                const want_s = try checkedMulU64(rows, @as(u64, dims.hidden) / g);
                if (si.nbytes != want_s) return error.QuantModeMismatch;
            }
            if (check_shapes) {
                if (probe.is_per_expert_fused) {
                    try expectGateUpScaleShape(&si, quant, dims, false);
                } else {
                    try expectProjScaleShape(&si, quant, dims.inter, dims.hidden, null);
                }
            }
        }

        return switch (quant) {
            .bf16 => if (probe.is_per_expert_fused) .official_bf16_fused else .official_bf16_split,
            .fp8 => if (probe.is_per_expert_fused) .official_fp8_fused else .official_fp8_split,
            .mxfp4 => if (probe.is_per_expert_fused) .official_mxfp4_fused else .official_mxfp4_split,
            .nvfp4 => if (probe.is_per_expert_fused) .official_nvfp4_fused else .official_nvfp4_split,
        };
    }

    if (pack.missing > 0) {
        if (!builtin.is_test) {
            std.log.err("hf_direct_loader: layer {d} tensors not found and {d} shard(s) listed in model.safetensors.index.json are missing on disk", .{ layer, pack.missing });
        }
        return error.MissingCheckpointShards;
    }
    if (!builtin.is_test) {
        std.log.err("hf_direct_loader: unrecognized checkpoint layout at layer {d} for quant={s}", .{ layer, quant.slug() });
    }
    return error.UnsupportedCheckpointLayout;
}

fn align256Checked(n: usize) !usize {
    const added = try checkedAddUsize(n, 255);
    return added & ~@as(usize, 255);
}

/// Compute exact 256-byte-aligned Metal shared arena offsets for one routed-MoE layer.
/// Uses checked integer arithmetic throughout and enforces strict per-codec alignment.
pub fn planLayerBytes(quant: QuantKind, dims: Dims, ep: ExpertRange) !LayerBytePlan {
    try validateDims(quant, dims);
    const E_total = dims.experts;
    const H: usize = dims.hidden;
    const I: usize = dims.inter;
    const er = try ep.resolve(E_total);
    const E: usize = er.count;

    var gu_w_stride: usize = 0;
    var gu_s_stride: usize = 0;
    var dn_w_stride: usize = 0;
    var dn_s_stride: usize = 0;

    switch (quant) {
        .bf16 => {
            const ih = try checkedMulUsize(I, H);
            gu_w_stride = try checkedMulUsize(ih, 2);
            dn_w_stride = gu_w_stride;
        },
        .fp8 => {
            gu_w_stride = try checkedMulUsize(I, H);
            const blocks = try checkedMulUsize(I / 128, H / 128);
            gu_s_stride = try checkedMulUsize(blocks, 4);
            dn_w_stride = gu_w_stride;
            dn_s_stride = gu_s_stride;
        },
        .mxfp4 => {
            gu_w_stride = try checkedMulUsize(I, H / 2);
            gu_s_stride = try checkedMulUsize(I, H / 32);
            dn_w_stride = try checkedMulUsize(H, I / 2);
            dn_s_stride = try checkedMulUsize(H, I / 32);
        },
        .nvfp4 => {
            gu_w_stride = try checkedMulUsize(I, H / 2);
            gu_s_stride = try checkedMulUsize(I, H / 16);
            dn_w_stride = try checkedMulUsize(H, I / 2);
            dn_s_stride = try checkedMulUsize(H, I / 16);
        },
    }

    const has_gate = !dims.no_gate;
    const wg_len = if (has_gate) try checkedMulUsize(E, gu_w_stride) else 0;
    const sg_len = if (has_gate) try checkedMulUsize(E, gu_s_stride) else 0;
    const wu_len = try checkedMulUsize(E, gu_w_stride);
    const su_len = try checkedMulUsize(E, gu_s_stride);
    const wd_len = try checkedMulUsize(E, dn_w_stride);
    const sd_len = try checkedMulUsize(E, dn_s_stride);

    var cur: usize = 0;
    const wg_off = cur;
    if (wg_len > 0) cur = try align256Checked(try checkedAddUsize(cur, wg_len));
    const sg_off = cur;
    if (sg_len > 0) cur = try align256Checked(try checkedAddUsize(cur, sg_len));
    const wu_off = cur;
    if (wu_len > 0) cur = try align256Checked(try checkedAddUsize(cur, wu_len));
    const su_off = cur;
    if (su_len > 0) cur = try align256Checked(try checkedAddUsize(cur, su_len));
    const wd_off = cur;
    if (wd_len > 0) cur = try align256Checked(try checkedAddUsize(cur, wd_len));
    const sd_off = cur;
    if (sd_len > 0) cur = try align256Checked(try checkedAddUsize(cur, sd_len));

    return .{
        .wg_off = wg_off,
        .wg_len = wg_len,
        .sg_off = sg_off,
        .sg_len = sg_len,
        .wu_off = wu_off,
        .wu_len = wu_len,
        .su_off = su_off,
        .su_len = su_len,
        .wd_off = wd_off,
        .wd_len = wd_len,
        .sd_off = sd_off,
        .sd_len = sd_len,
        .gu_w_stride = gu_w_stride,
        .gu_s_stride = gu_s_stride,
        .dn_w_stride = dn_w_stride,
        .dn_s_stride = dn_s_stride,
        .owned_experts = er.count,
        .total_bytes = @max(cur, 256),
    };
}

// ============================================================================
// Multithreaded Chunked F_NOCACHE Read Engine
// ============================================================================

const ReadOp = enum {
    copy,
    bf16_to_f32,
    scalar_f32_broadcast,
    array_f32,
};

const ReadTask = struct {
    file: u32,
    start: u64,
    nbytes: usize,
    dst_ptr: [*]u8,
    dst_len: usize,
    op: ReadOp,
};

fn lessReadTask(_: void, lhs: ReadTask, rhs: ReadTask) bool {
    if (lhs.file != rhs.file) return lhs.file < rhs.file;
    return lhs.start < rhs.start;
}

const SharedFdTable = struct {
    a: std.mem.Allocator,
    fds: []?c_int,

    fn initOpenNeeded(
        a: std.mem.Allocator,
        dir: []const u8,
        files: []const []const u8,
        tasks: []const ReadTask,
    ) !SharedFdTable {
        const fds = try a.alloc(?c_int, files.len);
        @memset(fds, null);
        errdefer {
            for (fds) |opt| {
                if (opt) |fd| _ = close(fd);
            }
            a.free(fds);
        }
        var path_buf: [2048]u8 = undefined;
        for (tasks) |t| {
            if (t.file >= fds.len) return error.BadShardIndex;
            if (fds[t.file] != null) continue;
            const rel = files[t.file];
            try validateSafeShardName(rel);
            const path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ dir, rel });
            path_buf[path.len] = 0;
            fds[t.file] = try openNoCache(@ptrCast(path.ptr));
        }
        return .{ .a = a, .fds = fds };
    }

    fn deinit(self: *SharedFdTable) void {
        for (self.fds) |opt| {
            if (opt) |fd| _ = close(fd);
        }
        self.a.free(self.fds);
    }
};

const WorkerCtx = struct {
    fds: []const ?c_int,
    tasks: []const ReadTask,
    chunk_bytes: usize,
    next_idx: std.atomic.Value(usize),
    err_code: std.atomic.Value(u8), // 0=ok, 1=IoReadFailed, 2=UnexpectedEof, 3=BadShardIndex, 4=OutOfMemory
    progress: ?*LoadProgress = null,
};

fn executeSingleTask(fd: c_int, t: ReadTask, chunk_bytes: usize, bf16_buf: *std.ArrayList(u8), a: std.mem.Allocator) !void {
    switch (t.op) {
        .copy => {
            try preadChunked(fd, t.dst_ptr[0..t.dst_len], t.start, chunk_bytes);
        },
        .bf16_to_f32 => {
            try bf16_buf.resize(a, t.nbytes);
            try preadChunked(fd, bf16_buf.items, t.start, chunk_bytes);
            const elems = t.nbytes / 2;
            const out_f32 = t.dst_ptr[0..t.dst_len];
            for (0..elems) |i| {
                const raw_u16 = std.mem.readInt(u16, bf16_buf.items[2 * i ..][0..2], .little);
                const bits_u32: u32 = @as(u32, raw_u16) << 16;
                std.mem.writeInt(u32, out_f32[4 * i ..][0..4], bits_u32, .little);
            }
        },
        .scalar_f32_broadcast => {
            var raw: [4]u8 = undefined;
            try preadAll(fd, &raw, t.start);
            const elems = t.dst_len / 4;
            for (0..elems) |i| {
                @memcpy(t.dst_ptr[4 * i ..][0..4], &raw);
            }
        },
        .array_f32 => {
            try preadChunked(fd, t.dst_ptr[0..t.dst_len], t.start, chunk_bytes);
        },
    }
}

fn encodeWorkerError(err: anyerror) u8 {
    return switch (err) {
        error.UnexpectedEof => 2,
        error.BadShardIndex => 3,
        error.OutOfMemory => 4,
        else => 1,
    };
}

fn decodeWorkerError(code: u8) anyerror!void {
    return switch (code) {
        0 => {},
        2 => error.UnexpectedEof,
        3 => error.BadShardIndex,
        4 => error.OutOfMemory,
        else => error.IoReadFailed,
    };
}

fn readerWorkerMain(ctx: *WorkerCtx) void {
    const a = std.heap.page_allocator;
    var bf16_tmp: std.ArrayList(u8) = .empty;
    defer bf16_tmp.deinit(a);
    while (true) {
        if (ctx.err_code.load(.acquire) != 0) return;
        const idx = ctx.next_idx.fetchAdd(1, .monotonic);
        if (idx >= ctx.tasks.len) return;
        const t = ctx.tasks[idx];
        const fd = ctx.fds[t.file] orelse {
            _ = ctx.err_code.cmpxchgStrong(0, 3, .acq_rel, .acquire);
            return;
        };
        executeSingleTask(fd, t, ctx.chunk_bytes, &bf16_tmp, a) catch |err| {
            _ = ctx.err_code.cmpxchgStrong(0, encodeWorkerError(err), .acq_rel, .acquire);
            return;
        };
        if (ctx.progress) |p| {
            p.addLoaded(@as(u64, t.dst_len));
        }
    }
}

fn appendChunkedCopyTasks(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    file: u32,
    start: u64,
    dst: []u8,
    chunk_bytes: usize,
) !void {
    if (chunk_bytes < MIN_CHUNK_BYTES or chunk_bytes > MAX_CHUNK_BYTES) {
        return error.InvalidChunkSize;
    }
    if (dst.len == 0) return;
    var off: usize = 0;
    while (off < dst.len) {
        const take = @min(chunk_bytes, dst.len - off);
        const task_start = try checkedAddU64(start, off);
        _ = try checkedAddU64(task_start, take);
        try tasks.append(a, .{
            .file = file,
            .start = task_start,
            .nbytes = take,
            .dst_ptr = dst.ptr + off,
            .dst_len = take,
            .op = .copy,
        });
        off += take;
    }
}

fn executeTasksParallel(
    a: std.mem.Allocator,
    dir: []const u8,
    files: []const []const u8,
    tasks: []ReadTask,
    opts: LoadOptions,
    planned_bytes: u64,
) !void {
    try opts.validate();
    if (tasks.len == 0) return;
    std.mem.sort(ReadTask, tasks, {}, lessReadTask);

    var fds = try SharedFdTable.initOpenNeeded(a, dir, files, tasks);
    defer fds.deinit();

    const n_threads: usize = @min(@as(usize, opts.num_threads), tasks.len);

    var started_progress = false;
    if (opts.progress) |p| {
        var task_total: u64 = 0;
        for (tasks) |t| task_total += @as(u64, t.dst_len);
        started_progress = !p.active.swap(true, .acq_rel);
        if (started_progress) {
            // Guard per-readLayer resets when caller never called `begin()`: preserve
            // the initial start_ns / elapsed_ms across layers and grow bytes_total so
            // bytes_loaded never exceeds bytes_total.
            if (p.start_ns.load(.acquire) == 0) {
                p.elapsed_ms.store(0, .release);
                p.start_ns.store(monotonicNs(), .release);
            }
            const loaded_so_far = p.bytes_loaded.load(.acquire);
            const cur_total = p.bytes_total.load(.acquire);
            if (cur_total == 0) {
                p.addTotal(task_total);
            } else if (loaded_so_far + task_total > cur_total) {
                p.addTotal((loaded_so_far + task_total) - cur_total);
            }
        } else if (planned_bytes > 0 and task_total > planned_bytes) {
            p.addTotal(task_total - planned_bytes);
        }
    }
    defer if (started_progress) {
        if (opts.progress) |p| p.finish();
    };

    var ctx: WorkerCtx = .{
        .fds = fds.fds,
        .tasks = tasks,
        .chunk_bytes = opts.chunk_bytes,
        .next_idx = std.atomic.Value(usize).init(0),
        .err_code = std.atomic.Value(u8).init(0),
        .progress = opts.progress,
    };

    if (n_threads <= 1) {
        readerWorkerMain(&ctx);
        return decodeWorkerError(ctx.err_code.load(.acquire));
    }

    var handles: [MAX_LOAD_THREADS]std.Thread = undefined;
    var spawned: usize = 0;
    // Run 1 worker on calling thread + (n_threads - 1) background threads
    while (spawned < n_threads - 1) : (spawned += 1) {
        handles[spawned] = std.Thread.spawn(.{}, readerWorkerMain, .{&ctx}) catch break;
    }
    readerWorkerMain(&ctx);
    for (handles[0..spawned]) |h| h.join();

    return decodeWorkerError(ctx.err_code.load(.acquire));
}

// ============================================================================
// Unified Layer Reader (BF16 / FP8-B128 / MXFP4 / NVFP4; Fused / Split / Pre-Sliced)
// ============================================================================

fn initOptionalScale2(dst: LayerSlices, owned_experts: usize) !void {
    if (dst.s2_g) |s| {
        if (s.len != owned_experts) return error.UnexpectedExpertTensorShape;
        @memset(s, 1.0);
    }
    if (dst.s2_u) |s| {
        if (s.len != owned_experts) return error.UnexpectedExpertTensorShape;
        @memset(s, 1.0);
    }
    if (dst.s2_d) |s| {
        if (s.len != owned_experts) return error.UnexpectedExpertTensorShape;
        @memset(s, 1.0);
    }
}

/// Read one routed-MoE layer from an official HF (or pre-sliced) checkpoint directly into
/// caller-provided Metal shared arena slices using multithreaded `F_NOCACHE` chunked `pread`.
pub fn readLayer(
    a: std.mem.Allocator,
    pack: anytype,
    layout: Layout,
    quant: QuantKind,
    layer: u32,
    dims: Dims,
    dst: LayerSlices,
    opts: LoadOptions,
) !void {
    try opts.validate();
    try validateDims(quant, dims);
    if (layout.quant()) |lq| {
        if (lq != quant) return error.QuantModeMismatch;
    }
    const er = try opts.ep.resolve(dims.experts);
    const plan = try planLayerBytes(quant, dims, opts.ep);
    if (dst.wg.len != plan.wg_len or dst.sg.len != plan.sg_len or
        dst.wu.len != plan.wu_len or dst.su.len != plan.su_len or
        dst.wd.len != plan.wd_len or dst.sd.len != plan.sd_len)
    {
        return error.UnexpectedExpertTensorShape;
    }
    try initOptionalScale2(dst, er.count);

    var tasks: std.ArrayList(ReadTask) = .empty;
    defer tasks.deinit(a);

    const chunk = opts.chunk_bytes;

    if (layout == .pre_sliced) {
        try collectPreSlicedTasks(a, &tasks, pack, quant, layer, dims, er.first, er.count, plan, dst, chunk);
        return executeTasksParallel(a, pack.dir, pack.files.items, tasks.items, opts, plan.payloadBytes());
    }

    const probe = findExpertPrefix(pack, layer, dims.no_gate, er.first) orelse {
        if (pack.missing > 0) return error.MissingCheckpointShards;
        return error.MissingExpertTensor;
    };
    var pbuf: [160]u8 = undefined;
    const pre = try formatExpertPrefix(&pbuf, probe.fmt_idx, layer);

    if (probe.is_stacked_fused) {
        if (dims.no_gate) return error.UnsupportedCheckpointLayout;
        try collectStackedFusedTasks(a, &tasks, pack, pre, quant, dims, er.first, er.count, plan, dst, chunk);
    } else if (probe.is_per_expert_fused) {
        if (dims.no_gate) return error.UnsupportedCheckpointLayout;
        try collectPerExpertFusedTasks(a, &tasks, pack, pre, quant, dims, er.first, er.count, plan, dst, chunk);
    } else {
        try collectPerExpertSplitTasks(a, &tasks, pack, pre, quant, dims, er.first, er.count, plan, dst, chunk);
    }

    return executeTasksParallel(a, pack.dir, pack.files.items, tasks.items, opts, plan.payloadBytes());
}

fn collectPreSlicedTasks(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    pack: anytype,
    quant: QuantKind,
    layer: u32,
    dims: Dims,
    ep_first: u32,
    ep_count: u32,
    plan: LayerBytePlan,
    dst: LayerSlices,
    chunk: usize,
) !void {
    const E_total: u64 = dims.experts;
    var kbuf: [128]u8 = undefined;

    const RoleSpec = struct {
        w_key: []const u8,
        s_key: []const u8,
        w_dst: []u8,
        s_dst: []u8,
        w_stride: usize,
        s_stride: usize,
        out_dim: usize,
        in_dim: usize,
        skip: bool,
    };
    const specs = [3]RoleSpec{
        .{ .w_key = "w1_weight", .s_key = "w1_scale", .w_dst = dst.wg, .s_dst = dst.sg, .w_stride = plan.gu_w_stride, .s_stride = plan.gu_s_stride, .out_dim = dims.inter, .in_dim = dims.hidden, .skip = dims.no_gate },
        .{ .w_key = "w3_weight", .s_key = "w3_scale", .w_dst = dst.wu, .s_dst = dst.su, .w_stride = plan.gu_w_stride, .s_stride = plan.gu_s_stride, .out_dim = dims.inter, .in_dim = dims.hidden, .skip = false },
        .{ .w_key = "w2_weight", .s_key = "w2_scale", .w_dst = dst.wd, .s_dst = dst.sd, .w_stride = plan.dn_w_stride, .s_stride = plan.dn_s_stride, .out_dim = dims.hidden, .in_dim = dims.inter, .skip = false },
    };

    for (specs) |sp| {
        if (sp.skip) continue;
        const wk = try std.fmt.bufPrint(&kbuf, "layers.{d}.{s}", .{ layer, sp.w_key });
        const wi = pack.names.get(wk) orelse return error.MissingExpertTensor;
        if (!dtypeMatchesWeight(wi.dtype, quant)) return error.QuantModeMismatch;
        try expectProjWeightShape(&wi, quant, sp.out_dim, sp.in_dim, dims.experts);
        const exp_w_bytes = try checkedMulU64(E_total, @as(u64, sp.w_stride));
        if (wi.nbytes != exp_w_bytes) return error.UnexpectedExpertTensorShape;
        const w_off_bytes = try checkedMulU64(@as(u64, ep_first), @as(u64, sp.w_stride));
        const w_start = try checkedAddU64(wi.start, w_off_bytes);
        const w_len = try checkedMulUsize(@as(usize, ep_count), sp.w_stride);
        try appendChunkedCopyTasks(a, tasks, wi.file, w_start, sp.w_dst[0..w_len], chunk);

        if (sp.s_stride > 0) {
            const sk = try std.fmt.bufPrint(&kbuf, "layers.{d}.{s}", .{ layer, sp.s_key });
            const si = pack.names.get(sk) orelse return error.MissingExpertTensor;
            if (!dtypeMatchesScale(si.dtype, quant)) return error.QuantModeMismatch;
            try expectProjScaleShape(&si, quant, sp.out_dim, sp.in_dim, dims.experts);
            const is_bf16_scale = (quant == .fp8 and dtypeIsBf16(si.dtype));
            const file_stride: usize = if (is_bf16_scale) sp.s_stride / 2 else sp.s_stride;
            const exp_s_bytes = try checkedMulU64(E_total, @as(u64, file_stride));
            if (si.nbytes != exp_s_bytes) return error.UnexpectedExpertTensorShape;
            const s_off_bytes = try checkedMulU64(@as(u64, ep_first), @as(u64, file_stride));
            const s_start = try checkedAddU64(si.start, s_off_bytes);
            const s_dst_len = try checkedMulUsize(@as(usize, ep_count), sp.s_stride);
            if (is_bf16_scale) {
                const s_file_len = try checkedMulUsize(@as(usize, ep_count), file_stride);
                try tasks.append(a, .{
                    .file = si.file,
                    .start = s_start,
                    .nbytes = s_file_len,
                    .dst_ptr = sp.s_dst.ptr,
                    .dst_len = s_dst_len,
                    .op = .bf16_to_f32,
                });
            } else {
                try appendChunkedCopyTasks(a, tasks, si.file, s_start, sp.s_dst[0..s_dst_len], chunk);
            }
        }
    }
}

fn collectStackedFusedTasks(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    pack: anytype,
    pre: []const u8,
    quant: QuantKind,
    dims: Dims,
    ep_first: u32,
    ep_count: u32,
    plan: LayerBytePlan,
    dst: LayerSlices,
    chunk: usize,
) !void {
    const E_total: u64 = dims.experts;
    var kbuf: [256]u8 = undefined;

    const gu_w = lookupFirstOf(pack, pre, &FUSED_GU_NAMES, &kbuf) orelse return error.MissingExpertTensor;
    const dn_w = lookupFirstOf(pack, pre, &FUSED_DN_NAMES, &kbuf) orelse return error.MissingExpertTensor;
    if (!dtypeMatchesWeight(gu_w.dtype, quant) or !dtypeMatchesWeight(dn_w.dtype, quant)) {
        return error.QuantModeMismatch;
    }
    try expectGateUpWeightShape(&gu_w, quant, dims, true);
    try expectProjWeightShape(&dn_w, quant, dims.hidden, dims.inter, dims.experts);

    const gu_pair_w = try checkedMulU64(2, @as(u64, plan.gu_w_stride));
    const exp_gu_total = try checkedMulU64(E_total, gu_pair_w);
    const exp_dn_total = try checkedMulU64(E_total, @as(u64, plan.dn_w_stride));
    if (gu_w.nbytes != exp_gu_total or dn_w.nbytes != exp_dn_total) {
        return error.UnexpectedExpertTensorShape;
    }

    // De-interleave [E_total, 2*I, ...] into contiguous wg[0..ep_count) and wu[0..ep_count)
    for (0..ep_count) |local_e| {
        const global_e: u64 = @as(u64, ep_first) + @as(u64, local_e);
        const e_off = try checkedMulU64(global_e, gu_pair_w);
        const base = try checkedAddU64(gu_w.start, e_off);
        const wu_start = try checkedAddU64(base, @as(u64, plan.gu_w_stride));
        const dst_off = try checkedMulUsize(local_e, plan.gu_w_stride);
        try appendChunkedCopyTasks(a, tasks, gu_w.file, base, dst.wg[dst_off..][0..plan.gu_w_stride], chunk);
        try appendChunkedCopyTasks(a, tasks, gu_w.file, wu_start, dst.wu[dst_off..][0..plan.gu_w_stride], chunk);
    }

    // Sequential chunked read of down_proj [ep_first..ep_first+ep_count)
    const dn_off = try checkedMulU64(@as(u64, ep_first), @as(u64, plan.dn_w_stride));
    const dn_start = try checkedAddU64(dn_w.start, dn_off);
    try appendChunkedCopyTasks(a, tasks, dn_w.file, dn_start, dst.wd, chunk);

    if (quant != .bf16) {
        const gu_s = lookupFirstOf(pack, pre, &FUSED_GU_SCALE_NAMES, &kbuf) orelse return error.MissingExpertTensor;
        const dn_s = lookupFirstOf(pack, pre, &FUSED_DN_SCALE_NAMES, &kbuf) orelse return error.MissingExpertTensor;
        if (!dtypeMatchesScale(gu_s.dtype, quant) or !dtypeMatchesScale(dn_s.dtype, quant)) {
            return error.QuantModeMismatch;
        }
        try expectGateUpScaleShape(&gu_s, quant, dims, true);
        try expectProjScaleShape(&dn_s, quant, dims.hidden, dims.inter, dims.experts);

        const gu_bf16 = (quant == .fp8 and dtypeIsBf16(gu_s.dtype));
        const dn_bf16 = (quant == .fp8 and dtypeIsBf16(dn_s.dtype));
        const gu_s_file_stride: usize = if (gu_bf16) plan.gu_s_stride / 2 else plan.gu_s_stride;
        const dn_s_file_stride: usize = if (dn_bf16) plan.dn_s_stride / 2 else plan.dn_s_stride;

        const gu_pair_s = try checkedMulU64(2, @as(u64, gu_s_file_stride));
        const exp_gu_s = try checkedMulU64(E_total, gu_pair_s);
        const exp_dn_s = try checkedMulU64(E_total, @as(u64, dn_s_file_stride));
        if (gu_s.nbytes != exp_gu_s or dn_s.nbytes != exp_dn_s) {
            return error.UnexpectedExpertTensorShape;
        }

        for (0..ep_count) |local_e| {
            const global_e: u64 = @as(u64, ep_first) + @as(u64, local_e);
            const e_off = try checkedMulU64(global_e, gu_pair_s);
            const base = try checkedAddU64(gu_s.start, e_off);
            const su_start = try checkedAddU64(base, @as(u64, gu_s_file_stride));
            const dst_off = try checkedMulUsize(local_e, plan.gu_s_stride);
            if (gu_bf16) {
                try tasks.append(a, .{
                    .file = gu_s.file,
                    .start = base,
                    .nbytes = gu_s_file_stride,
                    .dst_ptr = dst.sg.ptr + dst_off,
                    .dst_len = plan.gu_s_stride,
                    .op = .bf16_to_f32,
                });
                try tasks.append(a, .{
                    .file = gu_s.file,
                    .start = su_start,
                    .nbytes = gu_s_file_stride,
                    .dst_ptr = dst.su.ptr + dst_off,
                    .dst_len = plan.gu_s_stride,
                    .op = .bf16_to_f32,
                });
            } else {
                try appendChunkedCopyTasks(a, tasks, gu_s.file, base, dst.sg[dst_off..][0..plan.gu_s_stride], chunk);
                try appendChunkedCopyTasks(a, tasks, gu_s.file, su_start, dst.su[dst_off..][0..plan.gu_s_stride], chunk);
            }
        }

        const dn_s_off = try checkedMulU64(@as(u64, ep_first), @as(u64, dn_s_file_stride));
        const dn_s_start = try checkedAddU64(dn_s.start, dn_s_off);
        if (dn_bf16) {
            const dn_s_file_len = try checkedMulUsize(@as(usize, ep_count), dn_s_file_stride);
            try tasks.append(a, .{
                .file = dn_s.file,
                .start = dn_s_start,
                .nbytes = dn_s_file_len,
                .dst_ptr = dst.sd.ptr,
                .dst_len = dst.sd.len,
                .op = .bf16_to_f32,
            });
        } else {
            try appendChunkedCopyTasks(a, tasks, dn_s.file, dn_s_start, dst.sd, chunk);
        }
    }

    if (quant == .nvfp4) {
        if (lookupFirstOf(pack, pre, &FUSED_GU_SCALE2_NAMES, &kbuf)) |s2_gu| {
            try queueStackedScale2(a, tasks, s2_gu, E_total, ep_first, ep_count, dst.s2_g);
            try queueStackedScale2(a, tasks, s2_gu, E_total, ep_first, ep_count, dst.s2_u);
        }
        if (lookupFirstOf(pack, pre, &FUSED_DN_SCALE2_NAMES, &kbuf)) |s2_dn| {
            try queueStackedScale2(a, tasks, s2_dn, E_total, ep_first, ep_count, dst.s2_d);
        }
    }
}

fn queueStackedScale2(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    info: anytype,
    e_total: u64,
    ep_first: u32,
    ep_count: u32,
    dst_opt: ?[]f32,
) !void {
    const dst_f32 = dst_opt orelse return error.MissingScale2Destination;
    if (!dtypeIsF32(info.dtype)) return error.QuantModeMismatch;
    const e_usize = std.math.cast(usize, e_total) orelse return error.IntegerOverflow;
    try expectStackedScale2Shape(&info, e_usize);
    const dst_bytes = try checkedMulUsize(dst_f32.len, 4);
    const exp_arr_bytes = try checkedMulU64(e_total, 4);
    if (info.nbytes == 4) {
        try tasks.append(a, .{
            .file = info.file,
            .start = info.start,
            .nbytes = 4,
            .dst_ptr = std.mem.sliceAsBytes(dst_f32).ptr,
            .dst_len = dst_bytes,
            .op = .scalar_f32_broadcast,
        });
    } else if (info.nbytes == exp_arr_bytes) {
        const s2_off = try checkedMulU64(@as(u64, ep_first), 4);
        const s2_start = try checkedAddU64(info.start, s2_off);
        const s2_len = try checkedMulUsize(@as(usize, ep_count), 4);
        try tasks.append(a, .{
            .file = info.file,
            .start = s2_start,
            .nbytes = s2_len,
            .dst_ptr = std.mem.sliceAsBytes(dst_f32).ptr,
            .dst_len = dst_bytes,
            .op = .array_f32,
        });
    } else {
        return error.UnexpectedExpertTensorShape;
    }
}

fn collectPerExpertFusedTasks(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    pack: anytype,
    pre: []const u8,
    quant: QuantKind,
    dims: Dims,
    ep_first: u32,
    ep_count: u32,
    plan: LayerBytePlan,
    dst: LayerSlices,
    chunk: usize,
) !void {
    const scale_kinds: []const []const u8 = switch (quant) {
        .bf16 => &.{},
        .fp8 => &.{ "weight_scale_inv", "weight_scale" },
        .mxfp4 => &.{ "scale", "weight_scale" },
        .nvfp4 => &.{ "weight_scale", "scale" },
    };
    var kbuf: [256]u8 = undefined;
    const exp_gu_bytes = try checkedMulU64(2, @as(u64, plan.gu_w_stride));

    for (0..ep_count) |local_e| {
        const e: u32 = ep_first + @as(u32, @intCast(local_e));
        const gu_w = lookupPerExpert(pack, pre, e, &.{"gate_up_proj"}, &.{"weight"}, &kbuf) orelse return error.MissingExpertTensor;
        const dn_w = lookupPerExpert(pack, pre, e, &.{ "down_proj", "w2" }, &.{"weight"}, &kbuf) orelse return error.MissingExpertTensor;
        if (!dtypeMatchesWeight(gu_w.dtype, quant) or !dtypeMatchesWeight(dn_w.dtype, quant)) {
            return error.QuantModeMismatch;
        }
        try expectGateUpWeightShape(&gu_w, quant, dims, false);
        try expectProjWeightShape(&dn_w, quant, dims.hidden, dims.inter, null);
        if (gu_w.nbytes != exp_gu_bytes or dn_w.nbytes != @as(u64, plan.dn_w_stride)) {
            return error.UnexpectedExpertTensorShape;
        }
        const gu_dst_off = try checkedMulUsize(local_e, plan.gu_w_stride);
        const dn_dst_off = try checkedMulUsize(local_e, plan.dn_w_stride);
        const wu_start = try checkedAddU64(gu_w.start, @as(u64, plan.gu_w_stride));
        try appendChunkedCopyTasks(a, tasks, gu_w.file, gu_w.start, dst.wg[gu_dst_off..][0..plan.gu_w_stride], chunk);
        try appendChunkedCopyTasks(a, tasks, gu_w.file, wu_start, dst.wu[gu_dst_off..][0..plan.gu_w_stride], chunk);
        try appendChunkedCopyTasks(a, tasks, dn_w.file, dn_w.start, dst.wd[dn_dst_off..][0..plan.dn_w_stride], chunk);

        if (quant != .bf16) {
            const gu_s = lookupPerExpert(pack, pre, e, &.{"gate_up_proj"}, scale_kinds, &kbuf) orelse return error.MissingExpertTensor;
            const dn_s = lookupPerExpert(pack, pre, e, &.{ "down_proj", "w2" }, scale_kinds, &kbuf) orelse return error.MissingExpertTensor;
            if (!dtypeMatchesScale(gu_s.dtype, quant) or !dtypeMatchesScale(dn_s.dtype, quant)) {
                return error.QuantModeMismatch;
            }
            try expectGateUpScaleShape(&gu_s, quant, dims, false);
            try expectProjScaleShape(&dn_s, quant, dims.hidden, dims.inter, null);
            const gu_bf16 = (quant == .fp8 and dtypeIsBf16(gu_s.dtype));
            const dn_bf16 = (quant == .fp8 and dtypeIsBf16(dn_s.dtype));
            const gu_file_s: usize = if (gu_bf16) plan.gu_s_stride / 2 else plan.gu_s_stride;
            const dn_file_s: usize = if (dn_bf16) plan.dn_s_stride / 2 else plan.dn_s_stride;
            const exp_gu_s_bytes = try checkedMulU64(2, @as(u64, gu_file_s));
            if (gu_s.nbytes != exp_gu_s_bytes or dn_s.nbytes != @as(u64, dn_file_s)) {
                return error.UnexpectedExpertTensorShape;
            }
            const gu_s_off = try checkedMulUsize(local_e, plan.gu_s_stride);
            const dn_s_off = try checkedMulUsize(local_e, plan.dn_s_stride);
            const su_start = try checkedAddU64(gu_s.start, @as(u64, gu_file_s));
            if (gu_bf16) {
                try tasks.append(a, .{
                    .file = gu_s.file,
                    .start = gu_s.start,
                    .nbytes = gu_file_s,
                    .dst_ptr = dst.sg.ptr + gu_s_off,
                    .dst_len = plan.gu_s_stride,
                    .op = .bf16_to_f32,
                });
                try tasks.append(a, .{
                    .file = gu_s.file,
                    .start = su_start,
                    .nbytes = gu_file_s,
                    .dst_ptr = dst.su.ptr + gu_s_off,
                    .dst_len = plan.gu_s_stride,
                    .op = .bf16_to_f32,
                });
            } else {
                try appendChunkedCopyTasks(a, tasks, gu_s.file, gu_s.start, dst.sg[gu_s_off..][0..plan.gu_s_stride], chunk);
                try appendChunkedCopyTasks(a, tasks, gu_s.file, su_start, dst.su[gu_s_off..][0..plan.gu_s_stride], chunk);
            }
            if (dn_bf16) {
                try tasks.append(a, .{
                    .file = dn_s.file,
                    .start = dn_s.start,
                    .nbytes = dn_file_s,
                    .dst_ptr = dst.sd.ptr + dn_s_off,
                    .dst_len = plan.dn_s_stride,
                    .op = .bf16_to_f32,
                });
            } else {
                try appendChunkedCopyTasks(a, tasks, dn_s.file, dn_s.start, dst.sd[dn_s_off..][0..plan.dn_s_stride], chunk);
            }
        }

        if (quant == .nvfp4) {
            if (lookupPerExpert(pack, pre, e, &.{"gate_up_proj"}, &.{"weight_scale_2"}, &kbuf)) |s2_gu| {
                if (!dtypeIsF32(s2_gu.dtype) or s2_gu.nbytes != 4) return error.UnexpectedExpertTensorShape;
                try expectPerExpertScale2Shape(&s2_gu);
                const sg2 = dst.s2_g orelse return error.MissingScale2Destination;
                const su2 = dst.s2_u orelse return error.MissingScale2Destination;
                try tasks.append(a, .{
                    .file = s2_gu.file,
                    .start = s2_gu.start,
                    .nbytes = 4,
                    .dst_ptr = std.mem.sliceAsBytes(sg2[local_e .. local_e + 1]).ptr,
                    .dst_len = 4,
                    .op = .array_f32,
                });
                try tasks.append(a, .{
                    .file = s2_gu.file,
                    .start = s2_gu.start,
                    .nbytes = 4,
                    .dst_ptr = std.mem.sliceAsBytes(su2[local_e .. local_e + 1]).ptr,
                    .dst_len = 4,
                    .op = .array_f32,
                });
            }
            if (lookupPerExpert(pack, pre, e, &.{ "down_proj", "w2" }, &.{"weight_scale_2"}, &kbuf)) |s2_dn| {
                if (!dtypeIsF32(s2_dn.dtype) or s2_dn.nbytes != 4) return error.UnexpectedExpertTensorShape;
                try expectPerExpertScale2Shape(&s2_dn);
                const sd2 = dst.s2_d orelse return error.MissingScale2Destination;
                try tasks.append(a, .{
                    .file = s2_dn.file,
                    .start = s2_dn.start,
                    .nbytes = 4,
                    .dst_ptr = std.mem.sliceAsBytes(sd2[local_e .. local_e + 1]).ptr,
                    .dst_len = 4,
                    .op = .array_f32,
                });
            }
        }
    }
}

fn collectPerExpertSplitTasks(
    a: std.mem.Allocator,
    tasks: *std.ArrayList(ReadTask),
    pack: anytype,
    pre: []const u8,
    quant: QuantKind,
    dims: Dims,
    ep_first: u32,
    ep_count: u32,
    plan: LayerBytePlan,
    dst: LayerSlices,
    chunk: usize,
) !void {
    const scale_kinds: []const []const u8 = switch (quant) {
        .bf16 => &.{},
        .fp8 => &.{ "weight_scale_inv", "weight_scale" },
        .mxfp4 => &.{ "scale", "weight_scale" },
        .nvfp4 => &.{ "weight_scale", "scale" },
    };
    const RoleDef = struct {
        names: []const []const u8,
        w_dst: []u8,
        s_dst: []u8,
        s2_dst: ?[]f32,
        w_stride: usize,
        s_stride: usize,
        out_dim: usize,
        in_dim: usize,
        skip: bool,
    };
    const roles = [3]RoleDef{
        .{ .names = &.{ "gate_proj", "w1" }, .w_dst = dst.wg, .s_dst = dst.sg, .s2_dst = dst.s2_g, .w_stride = plan.gu_w_stride, .s_stride = plan.gu_s_stride, .out_dim = dims.inter, .in_dim = dims.hidden, .skip = dims.no_gate },
        .{ .names = &.{ "up_proj", "w3" }, .w_dst = dst.wu, .s_dst = dst.su, .s2_dst = dst.s2_u, .w_stride = plan.gu_w_stride, .s_stride = plan.gu_s_stride, .out_dim = dims.inter, .in_dim = dims.hidden, .skip = false },
        .{ .names = &.{ "down_proj", "w2" }, .w_dst = dst.wd, .s_dst = dst.sd, .s2_dst = dst.s2_d, .w_stride = plan.dn_w_stride, .s_stride = plan.dn_s_stride, .out_dim = dims.hidden, .in_dim = dims.inter, .skip = false },
    };

    var kbuf: [256]u8 = undefined;
    for (0..ep_count) |local_e| {
        const e: u32 = ep_first + @as(u32, @intCast(local_e));
        for (roles) |r| {
            if (r.skip) continue;
            const wi = lookupPerExpert(pack, pre, e, r.names, &.{"weight"}, &kbuf) orelse return error.MissingExpertTensor;
            if (!dtypeMatchesWeight(wi.dtype, quant)) return error.QuantModeMismatch;
            try expectProjWeightShape(&wi, quant, r.out_dim, r.in_dim, null);
            if (wi.nbytes != @as(u64, r.w_stride)) return error.UnexpectedExpertTensorShape;
            const w_off = try checkedMulUsize(local_e, r.w_stride);
            try appendChunkedCopyTasks(a, tasks, wi.file, wi.start, r.w_dst[w_off..][0..r.w_stride], chunk);

            if (quant != .bf16) {
                const si = lookupPerExpert(pack, pre, e, r.names, scale_kinds, &kbuf) orelse return error.MissingExpertTensor;
                if (!dtypeMatchesScale(si.dtype, quant)) return error.QuantModeMismatch;
                try expectProjScaleShape(&si, quant, r.out_dim, r.in_dim, null);
                const is_bf16_scale = (quant == .fp8 and dtypeIsBf16(si.dtype));
                const want_bytes: u64 = if (is_bf16_scale) r.s_stride / 2 else r.s_stride;
                if (si.nbytes != want_bytes) return error.UnexpectedExpertTensorShape;
                const s_off = try checkedMulUsize(local_e, r.s_stride);
                if (is_bf16_scale) {
                    try tasks.append(a, .{
                        .file = si.file,
                        .start = si.start,
                        .nbytes = @intCast(want_bytes),
                        .dst_ptr = r.s_dst.ptr + s_off,
                        .dst_len = r.s_stride,
                        .op = .bf16_to_f32,
                    });
                } else {
                    try appendChunkedCopyTasks(a, tasks, si.file, si.start, r.s_dst[s_off..][0..r.s_stride], chunk);
                }
            }

            if (quant == .nvfp4) {
                if (lookupPerExpert(pack, pre, e, r.names, &.{"weight_scale_2"}, &kbuf)) |s2_info| {
                    const s2_arr = r.s2_dst orelse return error.MissingScale2Destination;
                    if (!dtypeIsF32(s2_info.dtype) or s2_info.nbytes != 4) return error.UnexpectedExpertTensorShape;
                    try expectPerExpertScale2Shape(&s2_info);
                    try tasks.append(a, .{
                        .file = s2_info.file,
                        .start = s2_info.start,
                        .nbytes = 4,
                        .dst_ptr = std.mem.sliceAsBytes(s2_arr[local_e .. local_e + 1]).ptr,
                        .dst_len = 4,
                        .op = .array_f32,
                    });
                }
            }
        }
    }
}

/// Deterministic SHA-256 over arena tensor slices `(wg, sg, wu, su, wd, sd)` (and optional `s2` f32s).
pub fn sha256LayerSlices(slices: LayerSlices) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(slices.wg);
    h.update(slices.sg);
    h.update(slices.wu);
    h.update(slices.su);
    h.update(slices.wd);
    h.update(slices.sd);
    if (slices.s2_g) |s| h.update(std.mem.sliceAsBytes(s));
    if (slices.s2_u) |s| h.update(std.mem.sliceAsBytes(s));
    if (slices.s2_d) |s| h.update(std.mem.sliceAsBytes(s));
    var dig: [32]u8 = undefined;
    h.final(&dig);
    return std.fmt.bytesToHex(dig, .lower);
}

// ============================================================================
// Standalone CI Unit Tests (zero Metal/GPU dependencies, Debug + ReleaseFast)
// ============================================================================

const TestTensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeSyntheticSafetensors(
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    filename: []const u8,
    tensors: []const TestTensorSpec,
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var cur: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(a, ',');
        const start = cur;
        const end = cur + t.data.len;
        cur = end;
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ start, end });
    }
    try hdr.append(a, '}');

    var file_bytes: std.ArrayList(u8) = .empty;
    defer file_bytes.deinit(a);
    try file_bytes.ensureTotalCapacity(a, 8 + hdr.items.len + cur);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(hdr.items.len), .little);
    try file_bytes.appendSlice(a, &len_le);
    try file_bytes.appendSlice(a, hdr.items);
    for (tensors) |t| try file_bytes.appendSlice(a, t.data);

    try dir.writeFile(io, .{ .sub_path = filename, .data = file_bytes.items });
}

fn writeSyntheticIndex(
    a: std.mem.Allocator,
    dir: std.Io.Dir,
    io: std.Io,
    entries: []const struct { key: []const u8, shard: []const u8 },
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"metadata\":{\"total_size\":0},\"weight_map\":{");
    for (entries, 0..) |e, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "\"{s}\":\"{s}\"", .{ e.key, e.shard });
    }
    try buf.appendSlice(a, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = buf.items });
}

test "hf_direct_loader: BF16 fused & split parity, multithread determinism, and fail-closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dims: Dims = .{ .experts = 4, .hidden = 256, .inter = 128 };
    const one_gu = @as(usize, dims.inter) * dims.hidden * 2;
    const one_dn = @as(usize, dims.hidden) * dims.inter * 2;

    var prng = std.Random.DefaultPrng.init(0xBF16_2026);
    const rng = prng.random();
    const raw_gu = try a.alloc(u8, dims.experts * 2 * one_gu);
    defer a.free(raw_gu);
    const raw_dn = try a.alloc(u8, dims.experts * one_dn);
    defer a.free(raw_dn);
    rng.bytes(raw_gu);
    rng.bytes(raw_dn);

    const exp_wg = try a.alloc(u8, dims.experts * one_gu);
    defer a.free(exp_wg);
    const exp_wu = try a.alloc(u8, dims.experts * one_gu);
    defer a.free(exp_wu);
    for (0..dims.experts) |e| {
        @memcpy(exp_wg[e * one_gu ..][0..one_gu], raw_gu[e * 2 * one_gu ..][0..one_gu]);
        @memcpy(exp_wu[e * one_gu ..][0..one_gu], raw_gu[e * 2 * one_gu + one_gu ..][0..one_gu]);
    }
    const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = &.{}, .wu = exp_wu, .su = &.{}, .wd = raw_dn, .sd = &.{} });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    // Multi-shard: gate_up in shard 1, down_proj in shard 2
    try writeSyntheticSafetensors(a, tmp.dir, io, "model-00001-of-00002.safetensors", &.{
        .{ .name = "model.language_model.layers.5.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 4, 256, 256 }, .data = raw_gu },
    });
    try writeSyntheticSafetensors(a, tmp.dir, io, "model-00002-of-00002.safetensors", &.{
        .{ .name = "model.language_model.layers.5.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 4, 256, 128 }, .data = raw_dn },
    });
    try writeSyntheticIndex(a, tmp.dir, io, &.{
        .{ .key = "model.language_model.layers.5.mlp.experts.gate_up_proj", .shard = "model-00001-of-00002.safetensors" },
        .{ .key = "model.language_model.layers.5.mlp.experts.down_proj", .shard = "model-00002-of-00002.safetensors" },
    });

    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();

    // Fail-closed on wrong quant mode
    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 5, 40, .fp8, dims));
    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 5, 40, .mxfp4, dims));
    const layout = try detectLayout(&pack, 5, 40, .bf16, dims);
    try std.testing.expectEqual(Layout.official_bf16_fused, layout);

    const plan = try planLayerBytes(.bf16, dims, .{});
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const slices = plan.bindSlices(arena, null, null, null);

    // Verify 1 thread vs 4 threads vs 8 threads with small 8 KiB chunking produce identical SHA-256
    for ([_]u32{ 1, 4, 8 }) |nt| {
        @memset(arena, 0xCC);
        try readLayer(a, &pack, layout, .bf16, 5, dims, slices, .{ .num_threads = nt, .chunk_bytes = 8192 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }

    // EP=2 expert range [2..4) parity check
    const ep: ExpertRange = .{ .first = 2, .last = 4 };
    const ep_plan = try planLayerBytes(.bf16, dims, ep);
    const ep_arena = try a.alloc(u8, ep_plan.total_bytes);
    defer a.free(ep_arena);
    const ep_slices = ep_plan.bindSlices(ep_arena, null, null, null);
    try readLayer(a, &pack, layout, .bf16, 5, dims, ep_slices, .{ .num_threads = 4, .ep = ep });
    const exp_ep_sha = sha256LayerSlices(.{
        .wg = exp_wg[2 * one_gu .. 4 * one_gu],
        .sg = &.{},
        .wu = exp_wu[2 * one_gu .. 4 * one_gu],
        .su = &.{},
        .wd = raw_dn[2 * one_dn .. 4 * one_dn],
        .sd = &.{},
    });
    const got_ep_sha = sha256LayerSlices(ep_slices);
    try std.testing.expectEqualStrings(&exp_ep_sha, &got_ep_sha);
}

test "hf_direct_loader: FP8-B128 split (with BF16->F32 scale widening) matches SHA-256" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dims: Dims = .{ .experts = 4, .hidden = 256, .inter = 128 };
    const one_w: usize = 128 * 256;
    const s_elems: usize = (128 / 128) * (256 / 128);
    const one_s_f32: usize = s_elems * 4;
    const one_s_bf16: usize = s_elems * 2;

    var prng = std.Random.DefaultPrng.init(0xF8B1_2826);
    const rng = prng.random();
    const exp_wg = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wg);
    const exp_wu = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wu);
    const exp_wd = try a.alloc(u8, dims.experts * one_w);
    defer a.free(exp_wd);
    const raw_sg_bf16 = try a.alloc(u8, dims.experts * one_s_bf16);
    defer a.free(raw_sg_bf16);
    const exp_sg = try a.alloc(u8, dims.experts * one_s_f32);
    defer a.free(exp_sg);
    const exp_su = try a.alloc(u8, dims.experts * one_s_f32);
    defer a.free(exp_su);
    const exp_sd = try a.alloc(u8, dims.experts * one_s_f32);
    defer a.free(exp_sd);
    for ([_][]u8{ exp_wg, exp_wu, exp_wd, raw_sg_bf16, exp_su, exp_sd }) |b| rng.bytes(b);
    // Compute exact expected BF16->F32 widened sg
    for (0..dims.experts * s_elems) |i| {
        const u16v = std.mem.readInt(u16, raw_sg_bf16[2 * i ..][0..2], .little);
        std.mem.writeInt(u32, exp_sg[4 * i ..][0..4], @as(u32, u16v) << 16, .little);
    }
    const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = exp_sg, .wu = exp_wu, .su = exp_su, .wd = exp_wd, .sd = exp_sd });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    var specs: std.ArrayList(TestTensorSpec) = .empty;
    defer specs.deinit(a);
    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |n| a.free(n);
        owned_names.deinit(a);
    }

    for (0..dims.experts) |e| {
        const k_gw = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.gate_proj.weight", .{e});
        const k_gs = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.gate_proj.weight_scale_inv", .{e});
        const k_uw = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.up_proj.weight", .{e});
        const k_us = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.up_proj.weight_scale_inv", .{e});
        const k_dw = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.down_proj.weight", .{e});
        const k_ds = try std.fmt.allocPrint(a, "model.language_model.layers.9.mlp.experts.{d}.down_proj.weight_scale_inv", .{e});
        try owned_names.appendSlice(a, &.{ k_gw, k_gs, k_uw, k_us, k_dw, k_ds });

        try specs.appendSlice(a, &.{
            .{ .name = k_gw, .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = exp_wg[e * one_w ..][0..one_w] },
            .{ .name = k_gs, .dtype = "BF16", .shape = &.{ 1, 2 }, .data = raw_sg_bf16[e * one_s_bf16 ..][0..one_s_bf16] },
            .{ .name = k_uw, .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = exp_wu[e * one_w ..][0..one_w] },
            .{ .name = k_us, .dtype = "F32", .shape = &.{ 1, 2 }, .data = exp_su[e * one_s_f32 ..][0..one_s_f32] },
            .{ .name = k_dw, .dtype = "F8_E4M3", .shape = &.{ 256, 128 }, .data = exp_wd[e * one_w ..][0..one_w] },
            .{ .name = k_ds, .dtype = "F32", .shape = &.{ 2, 1 }, .data = exp_sd[e * one_s_f32 ..][0..one_s_f32] },
        });
    }
    try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", specs.items);

    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();

    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 9, 40, .bf16, dims));
    const layout = try detectLayout(&pack, 9, 40, .fp8, dims);
    try std.testing.expectEqual(Layout.official_fp8_split, layout);

    const plan = try planLayerBytes(.fp8, dims, .{});
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const slices = plan.bindSlices(arena, null, null, null);
    var lp: LoadProgress = .{};
    lp.begin(plan.payloadBytes());
    try readLayer(a, &pack, layout, .fp8, 9, dims, slices, .{ .num_threads = 6, .progress = &lp });
    lp.finish();
    const lps = lp.snapshot();
    try std.testing.expectEqual(lps.bytes_total, lps.bytes_loaded);
    try std.testing.expectEqual(plan.payloadBytes(), lps.bytes_loaded);
    try std.testing.expect(lps.elapsed_ms >= 1);
    const got_sha = sha256LayerSlices(slices);
    try std.testing.expectEqualStrings(&exp_sha, &got_sha);
}

test "hf_direct_loader: MXFP4 g32 split & fused SHA-256 parity and quant disambiguation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dims: Dims = .{ .experts = 4, .hidden = 128, .inter = 64 };
    const plan = try planLayerBytes(.mxfp4, dims, .{});

    var prng = std.Random.DefaultPrng.init(0x4F4D_3232);
    const rng = prng.random();
    const exp_wg = try a.alloc(u8, plan.wg_len);
    defer a.free(exp_wg);
    const exp_sg = try a.alloc(u8, plan.sg_len);
    defer a.free(exp_sg);
    const exp_wu = try a.alloc(u8, plan.wu_len);
    defer a.free(exp_wu);
    const exp_su = try a.alloc(u8, plan.su_len);
    defer a.free(exp_su);
    const exp_wd = try a.alloc(u8, plan.wd_len);
    defer a.free(exp_wd);
    const exp_sd = try a.alloc(u8, plan.sd_len);
    defer a.free(exp_sd);
    for ([_][]u8{ exp_wg, exp_sg, exp_wu, exp_su, exp_wd, exp_sd }) |b| rng.bytes(b);
    const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = exp_sg, .wu = exp_wu, .su = exp_su, .wd = exp_wd, .sd = exp_sd });

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    // DeepSeek-V4.1-Flash style: layers.{L}.ffn.experts.{e}.{w1,w3,w2}.{weight(I8),scale(F8_E8M0)}
    var specs: std.ArrayList(TestTensorSpec) = .empty;
    defer specs.deinit(a);
    var owned_names: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_names.items) |n| a.free(n);
        owned_names.deinit(a);
    }

    for (0..dims.experts) |e| {
        const k1w = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w1.weight", .{e});
        const k1s = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w1.scale", .{e});
        const k3w = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w3.weight", .{e});
        const k3s = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w3.scale", .{e});
        const k2w = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w2.weight", .{e});
        const k2s = try std.fmt.allocPrint(a, "layers.24.ffn.experts.{d}.w2.scale", .{e});
        try owned_names.appendSlice(a, &.{ k1w, k1s, k3w, k3s, k2w, k2s });

        try specs.appendSlice(a, &.{
            .{ .name = k1w, .dtype = "I8", .shape = &.{ 64, 64 }, .data = exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
            .{ .name = k1s, .dtype = "F8_E8M0", .shape = &.{ 64, 4 }, .data = exp_sg[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
            .{ .name = k3w, .dtype = "I8", .shape = &.{ 64, 64 }, .data = exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
            .{ .name = k3s, .dtype = "F8_E8M0", .shape = &.{ 64, 4 }, .data = exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
            .{ .name = k2w, .dtype = "I8", .shape = &.{ 128, 32 }, .data = exp_wd[e * plan.dn_w_stride ..][0..plan.dn_w_stride] },
            .{ .name = k2s, .dtype = "F8_E8M0", .shape = &.{ 128, 2 }, .data = exp_sd[e * plan.dn_s_stride ..][0..plan.dn_s_stride] },
        });
    }
    try writeSyntheticSafetensors(a, tmp.dir, io, "model-layer-24.safetensors", specs.items);

    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();

    // Must fail closed when probed as NVFP4 (wrong scale dtype & g16 vs g32 size)
    try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 24, 61, .nvfp4, dims));
    const layout = try detectLayout(&pack, 24, 61, .mxfp4, dims);
    try std.testing.expectEqual(Layout.official_mxfp4_split, layout);

    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const slices = plan.bindSlices(arena, null, null, null);
    try readLayer(a, &pack, layout, .mxfp4, 24, dims, slices, .{ .num_threads = 4 });
    const got_sha = sha256LayerSlices(slices);
    try std.testing.expectEqualStrings(&exp_sha, &got_sha);
}

test "hf_direct_loader: NVFP4 g16 split (gated + no_gate) with weight_scale_2 SHA-256 parity" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Gated MiniMax-M3 style NVFP4
    {
        const dims: Dims = .{ .experts = 3, .hidden = 128, .inter = 64, .no_gate = false };
        const plan = try planLayerBytes(.nvfp4, dims, .{});
        var prng = std.Random.DefaultPrng.init(0x4E56_1616);
        const rng = prng.random();
        const exp_wg = try a.alloc(u8, plan.wg_len);
        defer a.free(exp_wg);
        const exp_sg = try a.alloc(u8, plan.sg_len);
        defer a.free(exp_sg);
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        const exp_wd = try a.alloc(u8, plan.wd_len);
        defer a.free(exp_wd);
        const exp_sd = try a.alloc(u8, plan.sd_len);
        defer a.free(exp_sd);
        for ([_][]u8{ exp_wg, exp_sg, exp_wu, exp_su, exp_wd, exp_sd }) |b| rng.bytes(b);
        var exp_s2g = [_]f32{ 0.25, 0.5, 0.75 };
        var exp_s2u = [_]f32{ 1.25, 1.5, 1.75 };
        var exp_s2d = [_]f32{ 2.25, 2.5, 2.75 };
        const exp_sha = sha256LayerSlices(.{
            .wg = exp_wg,
            .sg = exp_sg,
            .wu = exp_wu,
            .su = exp_su,
            .wd = exp_wd,
            .sd = exp_sd,
            .s2_g = &exp_s2g,
            .s2_u = &exp_s2u,
            .s2_d = &exp_s2d,
        });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        var specs: std.ArrayList(TestTensorSpec) = .empty;
        defer specs.deinit(a);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |n| a.free(n);
            owned_names.deinit(a);
        }
        var s2_raw: [9][4]u8 = undefined;
        for (0..dims.experts) |e| {
            std.mem.writeInt(u32, &s2_raw[e * 3 + 0], @bitCast(exp_s2g[e]), .little);
            std.mem.writeInt(u32, &s2_raw[e * 3 + 1], @bitCast(exp_s2u[e]), .little);
            std.mem.writeInt(u32, &s2_raw[e * 3 + 2], @bitCast(exp_s2d[e]), .little);

            const base = try std.fmt.allocPrint(a, "language_model.model.layers.4.block_sparse_moe.experts.{d}", .{e});
            defer a.free(base);
            const names_e = [_][]u8{
                try std.fmt.allocPrint(a, "{s}.w1.weight", .{base}),
                try std.fmt.allocPrint(a, "{s}.w1.weight_scale", .{base}),
                try std.fmt.allocPrint(a, "{s}.w1.weight_scale_2", .{base}),
                try std.fmt.allocPrint(a, "{s}.w3.weight", .{base}),
                try std.fmt.allocPrint(a, "{s}.w3.weight_scale", .{base}),
                try std.fmt.allocPrint(a, "{s}.w3.weight_scale_2", .{base}),
                try std.fmt.allocPrint(a, "{s}.w2.weight", .{base}),
                try std.fmt.allocPrint(a, "{s}.w2.weight_scale", .{base}),
                try std.fmt.allocPrint(a, "{s}.w2.weight_scale_2", .{base}),
            };
            try owned_names.appendSlice(a, &names_e);
            try specs.appendSlice(a, &.{
                .{ .name = names_e[0], .dtype = "U8", .shape = &.{ 64, 64 }, .data = exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = names_e[1], .dtype = "F8_E4M3", .shape = &.{ 64, 8 }, .data = exp_sg[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = names_e[2], .dtype = "F32", .shape = &.{}, .data = &s2_raw[e * 3 + 0] },
                .{ .name = names_e[3], .dtype = "U8", .shape = &.{ 64, 64 }, .data = exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = names_e[4], .dtype = "F8_E4M3", .shape = &.{ 64, 8 }, .data = exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = names_e[5], .dtype = "F32", .shape = &.{}, .data = &s2_raw[e * 3 + 1] },
                .{ .name = names_e[6], .dtype = "U8", .shape = &.{ 128, 32 }, .data = exp_wd[e * plan.dn_w_stride ..][0..plan.dn_w_stride] },
                .{ .name = names_e[7], .dtype = "F8_E4M3", .shape = &.{ 128, 4 }, .data = exp_sd[e * plan.dn_s_stride ..][0..plan.dn_s_stride] },
                .{ .name = names_e[8], .dtype = "F32", .shape = &.{}, .data = &s2_raw[e * 3 + 2] },
            });
        }
        try writeSyntheticSafetensors(a, tmp.dir, io, "model-00001-of-00001.safetensors", specs.items);

        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        try std.testing.expectError(error.QuantModeMismatch, detectLayout(&pack, 4, 62, .mxfp4, dims));
        const layout = try detectLayout(&pack, 4, 62, .nvfp4, dims);
        try std.testing.expectEqual(Layout.official_nvfp4_split, layout);

        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        var got_s2g: [3]f32 = undefined;
        var got_s2u: [3]f32 = undefined;
        var got_s2d: [3]f32 = undefined;
        const slices = plan.bindSlices(arena, &got_s2g, &got_s2u, &got_s2d);
        var lp: LoadProgress = .{};
        lp.begin(plan.payloadBytes());
        try readLayer(a, &pack, layout, .nvfp4, 4, dims, slices, .{ .num_threads = 4, .progress = &lp });
        lp.finish();
        const lps = lp.snapshot();
        try std.testing.expectEqual(lps.bytes_total, lps.bytes_loaded);
        try std.testing.expectEqual(plan.payloadBytes() + 36, lps.bytes_loaded);
        try std.testing.expect(lps.elapsed_ms >= 1);
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }

    // 2. Non-gated Nemotron-3-Super style NVFP4 (`no_gate = true`)
    {
        const dims: Dims = .{ .experts = 2, .hidden = 128, .inter = 64, .no_gate = true };
        const plan = try planLayerBytes(.nvfp4, dims, .{});
        try std.testing.expectEqual(@as(usize, 0), plan.wg_len);
        try std.testing.expectEqual(@as(usize, 0), plan.sg_len);

        var prng = std.Random.DefaultPrng.init(0xAE30_7700);
        const rng = prng.random();
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        const exp_wd = try a.alloc(u8, plan.wd_len);
        defer a.free(exp_wd);
        const exp_sd = try a.alloc(u8, plan.sd_len);
        defer a.free(exp_sd);
        for ([_][]u8{ exp_wu, exp_su, exp_wd, exp_sd }) |b| rng.bytes(b);

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "backbone.layers.1.mixer.experts.0.up_proj.weight", .dtype = "U8", .shape = &.{ 64, 64 }, .data = exp_wu[0..plan.gu_w_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.0.up_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 64, 8 }, .data = exp_su[0..plan.gu_s_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.0.down_proj.weight", .dtype = "U8", .shape = &.{ 128, 32 }, .data = exp_wd[0..plan.dn_w_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.0.down_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 4 }, .data = exp_sd[0..plan.dn_s_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.1.up_proj.weight", .dtype = "U8", .shape = &.{ 64, 64 }, .data = exp_wu[plan.gu_w_stride..][0..plan.gu_w_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.1.up_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 64, 8 }, .data = exp_su[plan.gu_s_stride..][0..plan.gu_s_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.1.down_proj.weight", .dtype = "U8", .shape = &.{ 128, 32 }, .data = exp_wd[plan.dn_w_stride..][0..plan.dn_w_stride] },
            .{ .name = "backbone.layers.1.mixer.experts.1.down_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 4 }, .data = exp_sd[plan.dn_s_stride..][0..plan.dn_s_stride] },
        });

        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 1, 52, .nvfp4, dims);
        try std.testing.expectEqual(Layout.official_nvfp4_split, layout);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        var s2u: [2]f32 = undefined;
        var s2d: [2]f32 = undefined;
        const slices = plan.bindSlices(arena, null, &s2u, &s2d);
        try readLayer(a, &pack, layout, .nvfp4, 1, dims, slices, .{ .num_threads = 2 });
        // Default weight_scale_2 = 1.0 when absent
        try std.testing.expectEqual(@as(f32, 1.0), s2u[0]);
        try std.testing.expectEqual(@as(f32, 1.0), s2d[1]);
        try std.testing.expectEqualSlices(u8, exp_wu, slices.wu);
        try std.testing.expectEqualSlices(u8, exp_sd, slices.sd);
    }
}

test "hf_direct_loader: layer selection mask and fail-closed security rejections" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // LayerSelection tests (prefix K and local_layer_mask inversion)
    const sel_k = LayerSelection.fromLocalLayers(40, 20);
    try std.testing.expect(!sel_k.includes(0));
    try std.testing.expect(!sel_k.includes(19));
    try std.testing.expect(sel_k.includes(20));
    try std.testing.expect(sel_k.includes(39));
    try std.testing.expect(!sel_k.includes(40));
    try std.testing.expectEqual(@as(?u32, 20), sel_k.firstSelected());
    try std.testing.expectEqual(@as(u32, 20), sel_k.countSelected());

    const sel_mask = LayerSelection.fromLocalLayerMask(8, 0b0000_1011); // local = {0,1,3} -> remote = {2,4,5,6,7}
    try std.testing.expect(!sel_mask.includes(0));
    try std.testing.expect(!sel_mask.includes(1));
    try std.testing.expect(sel_mask.includes(2));
    try std.testing.expect(!sel_mask.includes(3));
    try std.testing.expect(sel_mask.includes(4));
    try std.testing.expectEqual(@as(?u32, 2), sel_mask.firstSelected());
    try std.testing.expectEqual(@as(u32, 5), sel_mask.countSelected());

    // Path traversal rejection in model.safetensors.index.json
    const bad_paths = [_][]const u8{
        "../secret.safetensors",
        "/etc/passwd",
        "subdir/model.safetensors",
        "foo\\bar.safetensors",
        "..",
        ".",
        "",
    };
    for (bad_paths) |bp| {
        try std.testing.expectError(error.InvalidShardPath, validateSafeShardName(bp));
    }

    // Index with path traversal rejected on HfPack.open
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);
        try writeSyntheticIndex(a, tmp.dir, io, &.{
            .{ .key = "model.layers.0.mlp.experts.gate_up_proj", .shard = "../escape.safetensors" },
        });
        try std.testing.expectError(error.InvalidShardPath, HfPack.open(a, io, dir_path));
    }

    // Truncated safetensors file rejected (< 8 bytes and header length > file size)
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);
        try tmp.dir.writeFile(io, .{ .sub_path = "broken.safetensors", .data = "1234" });
        try std.testing.expectError(error.BadSafetensors, HfPack.open(a, io, dir_path));

        var bad_hdr: [12]u8 = undefined;
        std.mem.writeInt(u64, bad_hdr[0..8], 999_999, .little);
        @memcpy(bad_hdr[8..12], "{}  ");
        try tmp.dir.writeFile(io, .{ .sub_path = "broken.safetensors", .data = &bad_hdr });
        try std.testing.expectError(error.BadSafetensors, HfPack.open(a, io, dir_path));
    }

    // Out-of-bounds data_offsets / mismatched shape byte count rejected
    {
        var pack = HfPack.init(a);
        defer pack.deinit();
        const bad_oob = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
        try std.testing.expectError(error.BadSafetensors, pack.addHeader("a.safetensors", bad_oob, 16));
        const bad_size = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,16]}}";
        try std.testing.expectError(error.BadSafetensors, pack.addHeader("a.safetensors", bad_size, 64));

        // Duplicate tensor across shards rejected
        const valid_hdr = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
        try pack.addHeader("a.safetensors", valid_hdr, 32);
        try std.testing.expectError(error.DuplicateTensor, pack.addHeader("b.safetensors", valid_hdr, 32));

        // Missing shard vs unknown layout
        try std.testing.expectError(error.UnsupportedCheckpointLayout, detectLayout(&pack, 0, 8, .bf16, .{ .experts = 2, .hidden = 64, .inter = 32 }));
        pack.missing = 2;
        try std.testing.expectError(error.MissingCheckpointShards, detectLayout(&pack, 0, 8, .bf16, .{ .experts = 2, .hidden = 64, .inter = 32 }));
    }
}

test "hf_direct_loader: stacked fused MXFP4 and per-expert fused NVFP4 parity" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dims: Dims = .{ .experts = 2, .hidden = 128, .inter = 64 };

    // 1. Stacked fused MXFP4
    {
        const plan = try planLayerBytes(.mxfp4, dims, .{});
        var prng = std.Random.DefaultPrng.init(0x574C_4D58);
        const rng = prng.random();
        const raw_gu_w = try a.alloc(u8, dims.experts * 2 * plan.gu_w_stride);
        defer a.free(raw_gu_w);
        const raw_gu_s = try a.alloc(u8, dims.experts * 2 * plan.gu_s_stride);
        defer a.free(raw_gu_s);
        const raw_dn_w = try a.alloc(u8, plan.wd_len);
        defer a.free(raw_dn_w);
        const raw_dn_s = try a.alloc(u8, plan.sd_len);
        defer a.free(raw_dn_s);
        for ([_][]u8{ raw_gu_w, raw_gu_s, raw_dn_w, raw_dn_s }) |b| rng.bytes(b);

        const exp_wg = try a.alloc(u8, plan.wg_len);
        defer a.free(exp_wg);
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_sg = try a.alloc(u8, plan.sg_len);
        defer a.free(exp_sg);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        for (0..dims.experts) |e| {
            @memcpy(exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu_w[e * 2 * plan.gu_w_stride ..][0..plan.gu_w_stride]);
            @memcpy(exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu_w[e * 2 * plan.gu_w_stride + plan.gu_w_stride ..][0..plan.gu_w_stride]);
            @memcpy(exp_sg[e * plan.gu_s_stride ..][0..plan.gu_s_stride], raw_gu_s[e * 2 * plan.gu_s_stride ..][0..plan.gu_s_stride]);
            @memcpy(exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride], raw_gu_s[e * 2 * plan.gu_s_stride + plan.gu_s_stride ..][0..plan.gu_s_stride]);
        }
        const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = exp_sg, .wu = exp_wu, .su = exp_su, .wd = raw_dn_w, .sd = raw_dn_s });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        var dummy_embed: [16]u8 = @splat(0);
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.embed_tokens.weight", .dtype = "BF16", .shape = &.{ 2, 4 }, .data = &dummy_embed },
            .{ .name = "model.layers.3.mlp.experts.gate_up_proj", .dtype = "U8", .shape = &.{ 2, 128, 64 }, .data = raw_gu_w },
            .{ .name = "model.layers.3.mlp.experts.gate_up_proj_scales", .dtype = "F8_E8M0", .shape = &.{ 2, 128, 4 }, .data = raw_gu_s },
            .{ .name = "model.layers.3.mlp.experts.down_proj", .dtype = "U8", .shape = &.{ 2, 128, 32 }, .data = raw_dn_w },
            .{ .name = "model.layers.3.mlp.experts.down_proj_scales", .dtype = "F8_E8M0", .shape = &.{ 2, 128, 2 }, .data = raw_dn_s },
        });

        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();
        try std.testing.expect(hasNonExpertTensors(&pack));
        const layout = try detectLayout(&pack, 3, 16, .mxfp4, dims);
        try std.testing.expectEqual(Layout.official_mxfp4_fused, layout);

        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .mxfp4, 3, dims, slices, .{ .num_threads = 4 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }

    // 2. Per-expert fused NVFP4 (`{e}.gate_up_proj.weight`)
    {
        const plan = try planLayerBytes(.nvfp4, dims, .{});
        var prng = std.Random.DefaultPrng.init(0x5045_4E56);
        const rng = prng.random();
        const raw_gu_w = try a.alloc(u8, dims.experts * 2 * plan.gu_w_stride);
        defer a.free(raw_gu_w);
        const raw_gu_s = try a.alloc(u8, dims.experts * 2 * plan.gu_s_stride);
        defer a.free(raw_gu_s);
        const raw_dn_w = try a.alloc(u8, plan.wd_len);
        defer a.free(raw_dn_w);
        const raw_dn_s = try a.alloc(u8, plan.sd_len);
        defer a.free(raw_dn_s);
        for ([_][]u8{ raw_gu_w, raw_gu_s, raw_dn_w, raw_dn_s }) |b| rng.bytes(b);
        var exp_s2gu = [_]f32{ 0.5, 1.5 };
        var exp_s2dn = [_]f32{ 2.0, 3.0 };
        var s2_bytes: [4][4]u8 = undefined;
        std.mem.writeInt(u32, &s2_bytes[0], @bitCast(exp_s2gu[0]), .little);
        std.mem.writeInt(u32, &s2_bytes[1], @bitCast(exp_s2dn[0]), .little);
        std.mem.writeInt(u32, &s2_bytes[2], @bitCast(exp_s2gu[1]), .little);
        std.mem.writeInt(u32, &s2_bytes[3], @bitCast(exp_s2dn[1]), .little);

        const exp_wg = try a.alloc(u8, plan.wg_len);
        defer a.free(exp_wg);
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_sg = try a.alloc(u8, plan.sg_len);
        defer a.free(exp_sg);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        for (0..dims.experts) |e| {
            @memcpy(exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu_w[e * 2 * plan.gu_w_stride ..][0..plan.gu_w_stride]);
            @memcpy(exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu_w[e * 2 * plan.gu_w_stride + plan.gu_w_stride ..][0..plan.gu_w_stride]);
            @memcpy(exp_sg[e * plan.gu_s_stride ..][0..plan.gu_s_stride], raw_gu_s[e * 2 * plan.gu_s_stride ..][0..plan.gu_s_stride]);
            @memcpy(exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride], raw_gu_s[e * 2 * plan.gu_s_stride + plan.gu_s_stride ..][0..plan.gu_s_stride]);
        }
        const exp_sha = sha256LayerSlices(.{
            .wg = exp_wg,
            .sg = exp_sg,
            .wu = exp_wu,
            .su = exp_su,
            .wd = raw_dn_w,
            .sd = raw_dn_s,
            .s2_g = &exp_s2gu,
            .s2_u = &exp_s2gu,
            .s2_d = &exp_s2dn,
        });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.7.mlp.experts.0.gate_up_proj.weight", .dtype = "U8", .shape = &.{ 128, 64 }, .data = raw_gu_w[0 .. 2 * plan.gu_w_stride] },
            .{ .name = "model.layers.7.mlp.experts.0.gate_up_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 8 }, .data = raw_gu_s[0 .. 2 * plan.gu_s_stride] },
            .{ .name = "model.layers.7.mlp.experts.0.gate_up_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2_bytes[0] },
            .{ .name = "model.layers.7.mlp.experts.0.down_proj.weight", .dtype = "U8", .shape = &.{ 128, 32 }, .data = raw_dn_w[0..plan.dn_w_stride] },
            .{ .name = "model.layers.7.mlp.experts.0.down_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 4 }, .data = raw_dn_s[0..plan.dn_s_stride] },
            .{ .name = "model.layers.7.mlp.experts.0.down_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2_bytes[1] },
            .{ .name = "model.layers.7.mlp.experts.1.gate_up_proj.weight", .dtype = "U8", .shape = &.{ 128, 64 }, .data = raw_gu_w[2 * plan.gu_w_stride ..][0 .. 2 * plan.gu_w_stride] },
            .{ .name = "model.layers.7.mlp.experts.1.gate_up_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 8 }, .data = raw_gu_s[2 * plan.gu_s_stride ..][0 .. 2 * plan.gu_s_stride] },
            .{ .name = "model.layers.7.mlp.experts.1.gate_up_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2_bytes[2] },
            .{ .name = "model.layers.7.mlp.experts.1.down_proj.weight", .dtype = "U8", .shape = &.{ 128, 32 }, .data = raw_dn_w[plan.dn_w_stride..][0..plan.dn_w_stride] },
            .{ .name = "model.layers.7.mlp.experts.1.down_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 128, 4 }, .data = raw_dn_s[plan.dn_s_stride..][0..plan.dn_s_stride] },
            .{ .name = "model.layers.7.mlp.experts.1.down_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2_bytes[3] },
        });

        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();
        try std.testing.expect(!hasNonExpertTensors(&pack));
        const layout = try detectLayout(&pack, 7, 16, .nvfp4, dims);
        try std.testing.expectEqual(Layout.official_nvfp4_fused, layout);

        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        var s2g: [2]f32 = undefined;
        var s2u: [2]f32 = undefined;
        var s2d: [2]f32 = undefined;
        const slices = plan.bindSlices(arena, &s2g, &s2u, &s2d);
        try readLayer(a, &pack, layout, .nvfp4, 7, dims, slices, .{ .num_threads = 4 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }
}

test "hf_direct_loader: Rule 10 per-codec alignment, zero dims, overflow, caps, and F_NOCACHE guards" {
    const a = std.testing.allocator;

    // 1. Per-codec alignment guards (NOT blanket % 8!)
    // FP8-B128 requires % 128 (H=120 is divisible by 8, 16, 24 — must still be rejected!)
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.fp8, .{ .experts = 4, .hidden = 120, .inter = 128 }, .{}));
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.fp8, .{ .experts = 4, .hidden = 128, .inter = 120 }, .{}));
    // MXFP4 requires % 32 (H=24 is divisible by 8 — must be rejected!)
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.mxfp4, .{ .experts = 4, .hidden = 24, .inter = 32 }, .{}));
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.mxfp4, .{ .experts = 4, .hidden = 32, .inter = 16 }, .{}));
    // NVFP4 requires % 16 (H=8 is divisible by 8 — must be rejected!)
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.nvfp4, .{ .experts = 4, .hidden = 8, .inter = 16 }, .{}));
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.nvfp4, .{ .experts = 4, .hidden = 16, .inter = 8 }, .{}));
    // BF16 requires % 8 (H=4 must be rejected!)
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.bf16, .{ .experts = 4, .hidden = 4, .inter = 8 }, .{}));
    try std.testing.expectError(error.UnalignedDimension, planLayerBytes(.bf16, .{ .experts = 4, .hidden = 8, .inter = 4 }, .{}));

    // Exact codec multiples succeed
    _ = try planLayerBytes(.bf16, .{ .experts = 2, .hidden = 8, .inter = 8 }, .{});
    _ = try planLayerBytes(.nvfp4, .{ .experts = 2, .hidden = 16, .inter = 16 }, .{});
    _ = try planLayerBytes(.mxfp4, .{ .experts = 2, .hidden = 32, .inter = 32 }, .{});
    _ = try planLayerBytes(.fp8, .{ .experts = 2, .hidden = 128, .inter = 128 }, .{});

    // 2. Zero dimensions rejected cleanly
    try std.testing.expectError(error.InvalidModelDims, planLayerBytes(.bf16, .{ .experts = 0, .hidden = 128, .inter = 128 }, .{}));
    try std.testing.expectError(error.InvalidModelDims, planLayerBytes(.bf16, .{ .experts = 4, .hidden = 0, .inter = 128 }, .{}));
    try std.testing.expectError(error.InvalidModelDims, planLayerBytes(.bf16, .{ .experts = 4, .hidden = 128, .inter = 0 }, .{}));

    // 3. Invalid chunk sizes / thread counts / >128 layer mask cap rejected cleanly
    const bad_opts = [_]LoadOptions{
        .{ .num_threads = 0, .chunk_bytes = DEFAULT_CHUNK_BYTES },
        .{ .num_threads = MAX_LOAD_THREADS + 1, .chunk_bytes = DEFAULT_CHUNK_BYTES },
        .{ .num_threads = 129, .chunk_bytes = DEFAULT_CHUNK_BYTES },
    };
    for (bad_opts) |o| {
        try std.testing.expectError(error.InvalidThreadCount, o.validate());
    }
    const bad_chunks = [_]usize{ 0, 1, MIN_CHUNK_BYTES - 1, MAX_CHUNK_BYTES + 1 };
    for (bad_chunks) |cb| {
        const o: LoadOptions = .{ .num_threads = 1, .chunk_bytes = cb };
        try std.testing.expectError(error.InvalidChunkSize, o.validate());
        var dummy: [16]u8 = undefined;
        try std.testing.expectError(error.InvalidChunkSize, preadChunked(-1, &dummy, 0, cb));
    }
    try std.testing.expectError(error.InvalidModelDims, LayerSelection.fromLocalLayerMaskChecked(0, 0));
    try std.testing.expectError(error.LayerCountExceedsMaskCap, LayerSelection.fromLocalLayerMaskChecked(129, 0));
    const ok_128 = try LayerSelection.fromLocalLayerMaskChecked(128, 0);
    try std.testing.expectEqual(@as(u32, 128), ok_128.countSelected());

    // 4. Checked integer overflow rejections (planLayerBytes + safetensors header parsing)
    try std.testing.expectError(error.IntegerOverflow, planLayerBytes(.bf16, .{
        .experts = 4_000_000,
        .hidden = 4_000_000,
        .inter = 4_000_000,
    }, .{}));
    try std.testing.expectError(error.IntegerOverflow, align256Checked(std.math.maxInt(usize) - 10));
    {
        var pack = HfPack.init(a);
        defer pack.deinit();
        // Shape element product overflows u64
        const ovf_shape = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4294967296,4294967296,2],\"data_offsets\":[0,32]}}";
        try std.testing.expectError(error.IntegerOverflow, pack.addHeader("ovf.safetensors", ovf_shape, 1024));
        // data_offsets that fit i64 individually but overflow i64 once data_base is added (pread offset limit)
        const ovf_off = "{\"t\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[9223372036854775800,9223372036854775801]}}";
        try std.testing.expectError(error.IntegerOverflow, pack.addHeader("ovf2.safetensors", ovf_off, std.math.maxInt(u64)));
    }

    // 5. F_NOCACHE return-code check fails closed on invalid FD on macOS
    if (comptime builtin.os.tag == .macos) {
        try std.testing.expectError(error.FNoCacheFailed, setNoCacheFd(-1));
    }
}

test "hf_direct_loader: Rule 10 transposed gate_up_proj, down_proj, and scale shape rejections" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    // Pick H != 2*I so transposed [H, 2*I] has identical byte count to [2*I, H] but swapped dims!
    const dims: Dims = .{ .experts = 2, .hidden = 256, .inter = 256 }; // 2*I = 512 != H = 256
    const gu_bytes = @as(usize, dims.experts) * 2 * dims.inter * dims.hidden * 2;
    const dn_bytes = @as(usize, dims.experts) * dims.hidden * dims.inter * 2;
    const zero_gu = try a.alloc(u8, gu_bytes);
    defer a.free(zero_gu);
    @memset(zero_gu, 0);
    const zero_dn = try a.alloc(u8, dn_bytes);
    defer a.free(zero_dn);
    @memset(zero_dn, 0);

    // 1. Stacked fused BF16 with transposed gate_up_proj [E, H, 2*I] instead of [E, 2*I, H]
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.0.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 2, 256, 512 }, .data = zero_gu },
            .{ .name = "model.layers.0.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 2, 256, 256 }, .data = zero_dn },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        try std.testing.expectError(error.TransposedExpertTensor, detectLayout(&pack, 0, 4, .bf16, dims));
        const plan = try planLayerBytes(.bf16, dims, .{});
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try std.testing.expectError(error.TransposedExpertTensor, readLayer(a, &pack, .official_bf16_fused, .bf16, 0, dims, slices, .{}));
    }

    // 2. Per-expert fused BF16 with transposed gate_up_proj [H, 2*I] instead of [2*I, H]
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        const one_gu = 2 * @as(usize, dims.inter) * dims.hidden * 2;
        const one_dn = @as(usize, dims.hidden) * dims.inter * 2;
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.1.mlp.experts.0.gate_up_proj.weight", .dtype = "BF16", .shape = &.{ 256, 512 }, .data = zero_gu[0..one_gu] },
            .{ .name = "model.layers.1.mlp.experts.0.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 256 }, .data = zero_dn[0..one_dn] },
            .{ .name = "model.layers.1.mlp.experts.1.gate_up_proj.weight", .dtype = "BF16", .shape = &.{ 256, 512 }, .data = zero_gu[one_gu..][0..one_gu] },
            .{ .name = "model.layers.1.mlp.experts.1.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 256 }, .data = zero_dn[one_dn..][0..one_dn] },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        try std.testing.expectError(error.TransposedExpertTensor, detectLayout(&pack, 1, 4, .bf16, dims));
        const plan = try planLayerBytes(.bf16, dims, .{});
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try std.testing.expectError(error.TransposedExpertTensor, readLayer(a, &pack, .official_bf16_fused, .bf16, 1, dims, slices, .{}));
    }

    // 3. Split FP8-B128 with valid gate/up [128, 256] but transposed down_proj [128, 256] instead of [256, 128]
    {
        const fdims: Dims = .{ .experts = 1, .hidden = 256, .inter = 128 };
        const plan = try planLayerBytes(.fp8, fdims, .{});
        const wbuf = try a.alloc(u8, plan.gu_w_stride);
        defer a.free(wbuf);
        @memset(wbuf, 0);
        const sbuf = try a.alloc(u8, plan.gu_s_stride);
        defer a.free(sbuf);
        @memset(sbuf, 0);

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.2.mlp.experts.0.gate_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = wbuf },
            .{ .name = "model.layers.2.mlp.experts.0.gate_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = sbuf },
            .{ .name = "model.layers.2.mlp.experts.0.up_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = wbuf },
            .{ .name = "model.layers.2.mlp.experts.0.up_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = sbuf },
            .{ .name = "model.layers.2.mlp.experts.0.down_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = wbuf },
            .{ .name = "model.layers.2.mlp.experts.0.down_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 2, 1 }, .data = sbuf },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 2, 4, .fp8, fdims);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try std.testing.expectError(error.TransposedExpertTensor, readLayer(a, &pack, layout, .fp8, 2, fdims, slices, .{}));
    }

    // 4. Stacked fused MXFP4 with transposed gate_up_proj [E, H, I] instead of [E, 2*I, H/2]
    {
        const mdims: Dims = .{ .experts = 2, .hidden = 384, .inter = 768 };
        const plan = try planLayerBytes(.mxfp4, mdims, .{});
        const raw_gu_w = try a.alloc(u8, mdims.experts * 2 * plan.gu_w_stride);
        defer a.free(raw_gu_w);
        @memset(raw_gu_w, 0);
        const raw_gu_s = try a.alloc(u8, mdims.experts * 2 * plan.gu_s_stride);
        defer a.free(raw_gu_s);
        @memset(raw_gu_s, 0);
        const raw_dn_w = try a.alloc(u8, plan.wd_len);
        defer a.free(raw_dn_w);
        @memset(raw_dn_w, 0);
        const raw_dn_s = try a.alloc(u8, plan.sd_len);
        defer a.free(raw_dn_s);
        @memset(raw_dn_s, 0);

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        // Byte count matches (2 * 384 * 768 == 2 * 1536 * 192), but shape is transposed!
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.0.mlp.experts.gate_up_proj", .dtype = "U8", .shape = &.{ 2, 384, 768 }, .data = raw_gu_w },
            .{ .name = "model.layers.0.mlp.experts.gate_up_proj_scales", .dtype = "F8_E8M0", .shape = &.{ 2, 1536, 12 }, .data = raw_gu_s },
            .{ .name = "model.layers.0.mlp.experts.down_proj", .dtype = "U8", .shape = &.{ 2, 384, 384 }, .data = raw_dn_w },
            .{ .name = "model.layers.0.mlp.experts.down_proj_scales", .dtype = "F8_E8M0", .shape = &.{ 2, 384, 24 }, .data = raw_dn_s },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();
        try std.testing.expectError(error.TransposedExpertTensor, detectLayout(&pack, 0, 4, .mxfp4, mdims));
    }
}

test "hf_direct_loader: Rule 10 non-production arbitrary synthetic configs (H=384/I=768/E=12 & H=512/I=1024/E=16)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Synthetic Config A: H=384, I=768, E=12 (topk=3), fused BF16 (no_gate=false) + split NVFP4 (no_gate=true)
    {
        const dims_gated: Dims = .{ .experts = 12, .hidden = 384, .inter = 768, .no_gate = false };
        const plan = try planLayerBytes(.bf16, dims_gated, .{});
        var prng = std.Random.DefaultPrng.init(0x384_768_12);
        const rng = prng.random();

        const raw_gu = try a.alloc(u8, dims_gated.experts * 2 * plan.gu_w_stride);
        defer a.free(raw_gu);
        const raw_dn = try a.alloc(u8, plan.wd_len);
        defer a.free(raw_dn);
        rng.bytes(raw_gu);
        rng.bytes(raw_dn);

        const exp_wg = try a.alloc(u8, plan.wg_len);
        defer a.free(exp_wg);
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        for (0..dims_gated.experts) |e| {
            @memcpy(exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu[e * 2 * plan.gu_w_stride ..][0..plan.gu_w_stride]);
            @memcpy(exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride], raw_gu[e * 2 * plan.gu_w_stride + plan.gu_w_stride ..][0..plan.gu_w_stride]);
        }
        const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = &.{}, .wu = exp_wu, .su = &.{}, .wd = raw_dn, .sd = &.{} });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
            .{ .name = "model.layers.3.mlp.experts.gate_up_proj", .dtype = "BF16", .shape = &.{ 12, 1536, 384 }, .data = raw_gu },
            .{ .name = "model.layers.3.mlp.experts.down_proj", .dtype = "BF16", .shape = &.{ 12, 384, 768 }, .data = raw_dn },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 3, 10, .bf16, dims_gated);
        try std.testing.expectEqual(Layout.official_bf16_fused, layout);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .bf16, 3, dims_gated, slices, .{ .num_threads = 4, .chunk_bytes = 16384 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }
    {
        const dims_ng: Dims = .{ .experts = 12, .hidden = 384, .inter = 768, .no_gate = true };
        const plan = try planLayerBytes(.nvfp4, dims_ng, .{});
        try std.testing.expectEqual(@as(usize, 0), plan.wg_len);
        var prng = std.Random.DefaultPrng.init(0x384_768_01);
        const rng = prng.random();
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        const exp_wd = try a.alloc(u8, plan.wd_len);
        defer a.free(exp_wd);
        const exp_sd = try a.alloc(u8, plan.sd_len);
        defer a.free(exp_sd);
        for ([_][]u8{ exp_wu, exp_su, exp_wd, exp_sd }) |b| rng.bytes(b);
        var exp_s2u: [12]f32 = @splat(1.0);
        var exp_s2d: [12]f32 = @splat(1.0);
        const exp_sha = sha256LayerSlices(.{ .wg = &.{}, .sg = &.{}, .wu = exp_wu, .su = exp_su, .wd = exp_wd, .sd = exp_sd, .s2_u = &exp_s2u, .s2_d = &exp_s2d });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        var specs: std.ArrayList(TestTensorSpec) = .empty;
        defer specs.deinit(a);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |n| a.free(n);
            owned_names.deinit(a);
        }
        for (0..dims_ng.experts) |e| {
            const kuw = try std.fmt.allocPrint(a, "backbone.layers.2.mixer.experts.{d}.up_proj.weight", .{e});
            const kus = try std.fmt.allocPrint(a, "backbone.layers.2.mixer.experts.{d}.up_proj.weight_scale", .{e});
            const kdw = try std.fmt.allocPrint(a, "backbone.layers.2.mixer.experts.{d}.down_proj.weight", .{e});
            const kds = try std.fmt.allocPrint(a, "backbone.layers.2.mixer.experts.{d}.down_proj.weight_scale", .{e});
            try owned_names.appendSlice(a, &.{ kuw, kus, kdw, kds });
            try specs.appendSlice(a, &.{
                .{ .name = kuw, .dtype = "U8", .shape = &.{ 768, 192 }, .data = exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = kus, .dtype = "F8_E4M3", .shape = &.{ 768, 24 }, .data = exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = kdw, .dtype = "U8", .shape = &.{ 384, 384 }, .data = exp_wd[e * plan.dn_w_stride ..][0..plan.dn_w_stride] },
                .{ .name = kds, .dtype = "F8_E4M3", .shape = &.{ 384, 48 }, .data = exp_sd[e * plan.dn_s_stride ..][0..plan.dn_s_stride] },
            });
        }
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", specs.items);
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 2, 10, .nvfp4, dims_ng);
        try std.testing.expectEqual(Layout.official_nvfp4_split, layout);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        var got_s2u: [12]f32 = undefined;
        var got_s2d: [12]f32 = undefined;
        const slices = plan.bindSlices(arena, null, &got_s2u, &got_s2d);
        try readLayer(a, &pack, layout, .nvfp4, 2, dims_ng, slices, .{ .num_threads = 4, .chunk_bytes = 8192 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }

    // Synthetic Config B: H=512, I=1024, E=16 (topk=4), split MXFP4 (no_gate=false) + split BF16 (no_gate=true)
    {
        const dims_mx: Dims = .{ .experts = 16, .hidden = 512, .inter = 1024, .no_gate = false };
        const plan = try planLayerBytes(.mxfp4, dims_mx, .{});
        var prng = std.Random.DefaultPrng.init(0x512_1024_16);
        const rng = prng.random();
        const exp_wg = try a.alloc(u8, plan.wg_len);
        defer a.free(exp_wg);
        const exp_sg = try a.alloc(u8, plan.sg_len);
        defer a.free(exp_sg);
        const exp_wu = try a.alloc(u8, plan.wu_len);
        defer a.free(exp_wu);
        const exp_su = try a.alloc(u8, plan.su_len);
        defer a.free(exp_su);
        const exp_wd = try a.alloc(u8, plan.wd_len);
        defer a.free(exp_wd);
        const exp_sd = try a.alloc(u8, plan.sd_len);
        defer a.free(exp_sd);
        for ([_][]u8{ exp_wg, exp_sg, exp_wu, exp_su, exp_wd, exp_sd }) |b| rng.bytes(b);
        const exp_sha = sha256LayerSlices(.{ .wg = exp_wg, .sg = exp_sg, .wu = exp_wu, .su = exp_su, .wd = exp_wd, .sd = exp_sd });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        var specs: std.ArrayList(TestTensorSpec) = .empty;
        defer specs.deinit(a);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |n| a.free(n);
            owned_names.deinit(a);
        }
        for (0..dims_mx.experts) |e| {
            const k1w = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w1.weight", .{e});
            const k1s = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w1.scale", .{e});
            const k3w = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w3.weight", .{e});
            const k3s = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w3.scale", .{e});
            const k2w = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w2.weight", .{e});
            const k2s = try std.fmt.allocPrint(a, "model.layers.6.moe.experts.{d}.w2.scale", .{e});
            try owned_names.appendSlice(a, &.{ k1w, k1s, k3w, k3s, k2w, k2s });
            try specs.appendSlice(a, &.{
                .{ .name = k1w, .dtype = "I8", .shape = &.{ 1024, 256 }, .data = exp_wg[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = k1s, .dtype = "F8_E8M0", .shape = &.{ 1024, 16 }, .data = exp_sg[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = k3w, .dtype = "I8", .shape = &.{ 1024, 256 }, .data = exp_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = k3s, .dtype = "F8_E8M0", .shape = &.{ 1024, 16 }, .data = exp_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = k2w, .dtype = "I8", .shape = &.{ 512, 512 }, .data = exp_wd[e * plan.dn_w_stride ..][0..plan.dn_w_stride] },
                .{ .name = k2s, .dtype = "F8_E8M0", .shape = &.{ 512, 32 }, .data = exp_sd[e * plan.dn_s_stride ..][0..plan.dn_s_stride] },
            });
        }
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", specs.items);
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 6, 12, .mxfp4, dims_mx);
        try std.testing.expectEqual(Layout.official_mxfp4_split, layout);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .mxfp4, 6, dims_mx, slices, .{ .num_threads = 4, .chunk_bytes = 16384 });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }
    {
        // H=512, I=1024, E=16, no_gate=true, split FP8-B128
        const dims_fp8_ng: Dims = .{ .experts = 16, .hidden = 512, .inter = 1024, .no_gate = true };
        const plan = try planLayerBytes(.fp8, dims_fp8_ng, .{ .first = 4, .last = 12 });
        try std.testing.expectEqual(@as(u32, 8), plan.owned_experts);
        var prng = std.Random.DefaultPrng.init(0x512_1024_F8);
        const rng = prng.random();
        const full_wu = try a.alloc(u8, dims_fp8_ng.experts * plan.gu_w_stride);
        defer a.free(full_wu);
        const full_su = try a.alloc(u8, dims_fp8_ng.experts * plan.gu_s_stride);
        defer a.free(full_su);
        const full_wd = try a.alloc(u8, dims_fp8_ng.experts * plan.dn_w_stride);
        defer a.free(full_wd);
        const full_sd = try a.alloc(u8, dims_fp8_ng.experts * plan.dn_s_stride);
        defer a.free(full_sd);
        for ([_][]u8{ full_wu, full_su, full_wd, full_sd }) |b| rng.bytes(b);
        const exp_sha = sha256LayerSlices(.{
            .wg = &.{},
            .sg = &.{},
            .wu = full_wu[4 * plan.gu_w_stride .. 12 * plan.gu_w_stride],
            .su = full_su[4 * plan.gu_s_stride .. 12 * plan.gu_s_stride],
            .wd = full_wd[4 * plan.dn_w_stride .. 12 * plan.dn_w_stride],
            .sd = full_sd[4 * plan.dn_s_stride .. 12 * plan.dn_s_stride],
        });

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(dir_path);

        var specs: std.ArrayList(TestTensorSpec) = .empty;
        defer specs.deinit(a);
        var owned_names: std.ArrayList([]u8) = .empty;
        defer {
            for (owned_names.items) |n| a.free(n);
            owned_names.deinit(a);
        }
        for (0..dims_fp8_ng.experts) |e| {
            const kuw = try std.fmt.allocPrint(a, "model.layers.1.feed_forward.experts.{d}.up_proj.weight", .{e});
            const kus = try std.fmt.allocPrint(a, "model.layers.1.feed_forward.experts.{d}.up_proj.weight_scale_inv", .{e});
            const kdw = try std.fmt.allocPrint(a, "model.layers.1.feed_forward.experts.{d}.down_proj.weight", .{e});
            const kds = try std.fmt.allocPrint(a, "model.layers.1.feed_forward.experts.{d}.down_proj.weight_scale_inv", .{e});
            try owned_names.appendSlice(a, &.{ kuw, kus, kdw, kds });
            try specs.appendSlice(a, &.{
                .{ .name = kuw, .dtype = "F8_E4M3", .shape = &.{ 1024, 512 }, .data = full_wu[e * plan.gu_w_stride ..][0..plan.gu_w_stride] },
                .{ .name = kus, .dtype = "F32", .shape = &.{ 8, 4 }, .data = full_su[e * plan.gu_s_stride ..][0..plan.gu_s_stride] },
                .{ .name = kdw, .dtype = "F8_E4M3", .shape = &.{ 512, 1024 }, .data = full_wd[e * plan.dn_w_stride ..][0..plan.dn_w_stride] },
                .{ .name = kds, .dtype = "F32", .shape = &.{ 4, 8 }, .data = full_sd[e * plan.dn_s_stride ..][0..plan.dn_s_stride] },
            });
        }
        try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", specs.items);
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();

        const layout = try detectLayout(&pack, 1, 12, .fp8, dims_fp8_ng);
        try std.testing.expectEqual(Layout.official_fp8_split, layout);
        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .fp8, 1, dims_fp8_ng, slices, .{
            .num_threads = 4,
            .chunk_bytes = 16384,
            .ep = .{ .first = 4, .last = 12 },
        });
        const got_sha = sha256LayerSlices(slices);
        try std.testing.expectEqualStrings(&exp_sha, &got_sha);
    }
}

extern "c" fn chmod(path: [*:0]const u8, mode: c_uint) c_int;
extern "c" fn geteuid() c_uint;

test "hf_direct_loader: P2-1/P2-2/P2-3 unchecked dims, null scale2 error, distinct open errors" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    // P2-1 & P2-2: NVFP4 split pack with non-1x128x128 dims (E=1, H=256, I=64) + weight_scale_2
    const dims: Dims = .{ .experts = 1, .hidden = 256, .inter = 64 };
    const plan = try planLayerBytes(.nvfp4, dims, .{});
    const gu_w = try a.alloc(u8, plan.gu_w_stride);
    defer a.free(gu_w);
    @memset(gu_w, 0x11);
    const gu_s = try a.alloc(u8, plan.gu_s_stride);
    defer a.free(gu_s);
    @memset(gu_s, 0x38);
    const dn_w = try a.alloc(u8, plan.dn_w_stride);
    defer a.free(dn_w);
    @memset(dn_w, 0x22);
    const dn_s = try a.alloc(u8, plan.dn_s_stride);
    defer a.free(dn_s);
    @memset(dn_s, 0x38);
    var s2b: [4]u8 = undefined;
    std.mem.writeInt(u32, &s2b, @bitCast(@as(f32, 0.5)), .little);

    try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
        .{ .name = "model.layers.0.mlp.experts.0.gate_proj.weight", .dtype = "U8", .shape = &.{ 64, 128 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 64, 16 }, .data = gu_s },
        .{ .name = "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2b },
        .{ .name = "model.layers.0.mlp.experts.0.up_proj.weight", .dtype = "U8", .shape = &.{ 64, 128 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.0.up_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 64, 16 }, .data = gu_s },
        .{ .name = "model.layers.0.mlp.experts.0.up_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2b },
        .{ .name = "model.layers.0.mlp.experts.0.down_proj.weight", .dtype = "U8", .shape = &.{ 256, 32 }, .data = dn_w },
        .{ .name = "model.layers.0.mlp.experts.0.down_proj.weight_scale", .dtype = "F8_E4M3", .shape = &.{ 256, 4 }, .data = dn_s },
        .{ .name = "model.layers.0.mlp.experts.0.down_proj.weight_scale_2", .dtype = "F32", .shape = &.{}, .data = &s2b },
    });
    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();

    // P2-1: detectLayoutUncheckedDims skips dummy-dims scale-nbytes check
    const layout = try detectLayoutUncheckedDims(&pack, 0, 4, .nvfp4);
    try std.testing.expectEqual(Layout.official_nvfp4_split, layout);

    // P2-2: null s2 slices when weight_scale_2 exists MUST fail closed
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    try std.testing.expectError(
        error.MissingScale2Destination,
        readLayer(a, &pack, layout, .nvfp4, 0, dims, plan.bindSlices(arena, null, null, null), .{ .num_threads = 2, .chunk_bytes = 4096 }),
    );

    // P2-3: openNoCache preserves FileNotFound vs AccessDenied
    const missing_z = try std.fmt.allocPrintSentinel(a, "{s}/missing.safetensors", .{dir_path}, 0);
    defer a.free(missing_z);
    try std.testing.expectError(error.FileNotFound, openNoCache(missing_z.ptr));
    if (geteuid() != 0) {
        try tmp.dir.writeFile(io, .{ .sub_path = "denied.safetensors", .data = "12345678" });
        const unrd_z = try std.fmt.allocPrintSentinel(a, "{s}/denied.safetensors", .{dir_path}, 0);
        defer a.free(unrd_z);
        try std.testing.expectEqual(@as(c_int, 0), chmod(unrd_z.ptr, 0));
        defer _ = chmod(unrd_z.ptr, 0o600);
        try std.testing.expectError(error.AccessDenied, openNoCache(unrd_z.ptr));
    }
}

test "hf_direct_loader: Caveat 1a LoadProgress tracks 0 -> bytes_total monotonically" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    const dims: Dims = .{ .hidden = 256, .inter = 128, .experts = 2 };
    const plan = try planLayerBytes(.bf16, dims, .{});
    const gu_w = try a.alloc(u8, plan.gu_w_stride);
    defer a.free(gu_w);
    @memset(gu_w, 0x3c);
    const dn_w = try a.alloc(u8, plan.dn_w_stride);
    defer a.free(dn_w);
    @memset(dn_w, 0x3e);

    try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
        .{ .name = "model.layers.0.mlp.experts.0.gate_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.0.up_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.0.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 128 }, .data = dn_w },
        .{ .name = "model.layers.0.mlp.experts.1.gate_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.1.up_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = gu_w },
        .{ .name = "model.layers.0.mlp.experts.1.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 128 }, .data = dn_w },
    });
    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();
    const layout = try detectLayout(&pack, 0, 1, .bf16, dims);
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);

    // 1. Implicit single-layer progress (0 -> bytes_total, active false on completion)
    var prog1: LoadProgress = .{};
    const s0 = prog1.snapshot();
    try std.testing.expectEqual(@as(u64, 0), s0.bytes_loaded);
    try std.testing.expectEqual(@as(u64, 0), s0.bytes_total);
    try std.testing.expectEqual(@as(u64, 0), s0.elapsed_ms);
    try std.testing.expect(!s0.active);

    try readLayer(a, &pack, layout, .bf16, 0, dims, plan.bindSlices(arena, null, null, null), .{
        .num_threads = 4,
        .chunk_bytes = 4096,
        .progress = &prog1,
    });
    const s1 = prog1.snapshot();
    const expected_layer_bytes: u64 = plan.payloadBytes();
    try std.testing.expectEqual(expected_layer_bytes, s1.bytes_total);
    try std.testing.expectEqual(expected_layer_bytes, s1.bytes_loaded);
    try std.testing.expect(s1.elapsed_ms >= 1);
    try std.testing.expect(!s1.active);

    // 2. Pre-seeded multi-layer progress (monotonic across 2 calls -> exact 2x total)
    var prog2: LoadProgress = .{};
    prog2.begin(expected_layer_bytes * 2);
    try std.testing.expect(prog2.snapshot().active);
    try readLayer(a, &pack, layout, .bf16, 0, dims, plan.bindSlices(arena, null, null, null), .{
        .num_threads = 2,
        .chunk_bytes = 4096,
        .progress = &prog2,
    });
    const smid = prog2.snapshot();
    try std.testing.expect(smid.active);
    try std.testing.expectEqual(expected_layer_bytes, smid.bytes_loaded);
    try std.testing.expectEqual(expected_layer_bytes * 2, smid.bytes_total);

    try readLayer(a, &pack, layout, .bf16, 0, dims, plan.bindSlices(arena, null, null, null), .{
        .num_threads = 4,
        .chunk_bytes = 4096,
        .progress = &prog2,
    });
    prog2.finish();
    const send = prog2.snapshot();
    try std.testing.expect(!send.active);
    try std.testing.expectEqual(expected_layer_bytes * 2, send.bytes_loaded);
    try std.testing.expectEqual(expected_layer_bytes * 2, send.bytes_total);
    try std.testing.expect(send.elapsed_ms >= 1);
}

test "hf_direct_loader: Hy4-flash-FP8 stacked fused BF16-scale and GLM-5.3-Flash split FP8-B128 exact parity" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. tencent/Hy4-flash-FP8 layout:
    //    model.layers.{L}.mlp.experts.{gate_up_proj, down_proj} (F8_E4M3)
    //    model.layers.{L}.mlp.experts.{gate_up_proj_scale_inv, down_proj_scale_inv} (BF16 -> F32)
    //    LatentMoE dims: hidden == inter == 128 (scaled down from 1536), E = 2
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);

        const dims: Dims = .{ .experts = 2, .hidden = 128, .inter = 128 };
        const plan = try planLayerBytes(.fp8, dims, .{});
        const gu_w = try a.alloc(u8, 2 * 256 * 128);
        defer a.free(gu_w);
        for (gu_w, 0..) |*b, idx| b.* = @truncate((idx * 17 + 3) & 0x7E);
        const dn_w = try a.alloc(u8, 2 * 128 * 128);
        defer a.free(dn_w);
        for (dn_w, 0..) |*b, idx| b.* = @truncate((idx * 11 + 5) & 0x7E);

        // BF16 scales: [E=2, 2*(128/128)=2, 128/128=1] = 4 bf16 values; down [2, 1, 1] = 2 bf16 values
        const bf16_gu = [_]u16{ 0x3F80, 0x4000, 0x3FC0, 0x4040 }; // 1.0, 2.0, 1.5, 3.0
        const bf16_dn = [_]u16{ 0x3F00, 0x4080 }; // 0.5, 4.0

        try writeSyntheticSafetensors(a, tmp.dir, io, "model-00001-of-00001.safetensors", &.{
            .{ .name = "model.layers.1.mlp.experts.gate_up_proj", .dtype = "F8_E4M3", .shape = &.{ 2, 256, 128 }, .data = gu_w },
            .{ .name = "model.layers.1.mlp.experts.gate_up_proj_scale_inv", .dtype = "BF16", .shape = &.{ 2, 2, 1 }, .data = std.mem.sliceAsBytes(&bf16_gu) },
            .{ .name = "model.layers.1.mlp.experts.down_proj", .dtype = "F8_E4M3", .shape = &.{ 2, 128, 128 }, .data = dn_w },
            .{ .name = "model.layers.1.mlp.experts.down_proj_scale_inv", .dtype = "BF16", .shape = &.{ 2, 1, 1 }, .data = std.mem.sliceAsBytes(&bf16_dn) },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();
        const layout = try detectLayout(&pack, 1, 42, .fp8, dims);
        try std.testing.expectEqual(Layout.official_fp8_fused, layout);

        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .fp8, 1, dims, slices, .{ .num_threads = 2, .chunk_bytes = 4096 });

        // Verify de-interleaved wg/wu weights and widened BF16->F32 scales
        try std.testing.expectEqualSlices(u8, gu_w[0..16384], slices.wg[0..16384]);
        try std.testing.expectEqualSlices(u8, gu_w[16384..32768], slices.wu[0..16384]);
        try std.testing.expectEqualSlices(u8, gu_w[32768..49152], slices.wg[16384..32768]);
        try std.testing.expectEqualSlices(u8, gu_w[49152..65536], slices.wu[16384..32768]);
        try std.testing.expectEqualSlices(u8, dn_w, slices.wd);
        const sg_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, slices.sg));
        const su_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, slices.su));
        const sd_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, slices.sd));
        try std.testing.expectEqual(@as(f32, 1.0), sg_f32[0]);
        try std.testing.expectEqual(@as(f32, 1.5), sg_f32[1]);
        try std.testing.expectEqual(@as(f32, 2.0), su_f32[0]);
        try std.testing.expectEqual(@as(f32, 3.0), su_f32[1]);
        try std.testing.expectEqual(@as(f32, 0.5), sd_f32[0]);
        try std.testing.expectEqual(@as(f32, 4.0), sd_f32[1]);
    }

    // 2. zai-org/GLM-5.3-Flash layout:
    //    model.language_model.layers.{L}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.{weight,weight_scale_inv}
    //    F8_E4M3 weights + F32 2D [out/128, in/128] scales
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir_path);

        const dims: Dims = .{ .experts = 2, .hidden = 256, .inter = 128 };
        const plan = try planLayerBytes(.fp8, dims, .{});
        const gate_w = try a.alloc(u8, 128 * 256);
        defer a.free(gate_w);
        @memset(gate_w, 0x22);
        const up_w = try a.alloc(u8, 128 * 256);
        defer a.free(up_w);
        @memset(up_w, 0x33);
        const down_w = try a.alloc(u8, 256 * 128);
        defer a.free(down_w);
        @memset(down_w, 0x44);
        const s_gu = [_]f32{ 0.25, 0.5 };
        const s_dn = [_]f32{ 0.75, 1.25 };

        try writeSyntheticSafetensors(a, tmp.dir, io, "model-00001-of-00001.safetensors", &.{
            .{ .name = "model.language_model.layers.3.mlp.experts.0.gate_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = gate_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = std.mem.sliceAsBytes(&s_gu) },
            .{ .name = "model.language_model.layers.3.mlp.experts.0.up_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = up_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.0.up_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = std.mem.sliceAsBytes(&s_gu) },
            .{ .name = "model.language_model.layers.3.mlp.experts.0.down_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 256, 128 }, .data = down_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.0.down_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 2, 1 }, .data = std.mem.sliceAsBytes(&s_dn) },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.gate_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = gate_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.gate_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = std.mem.sliceAsBytes(&s_gu) },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.up_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 }, .data = up_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.up_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 1, 2 }, .data = std.mem.sliceAsBytes(&s_gu) },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.down_proj.weight", .dtype = "F8_E4M3", .shape = &.{ 256, 128 }, .data = down_w },
            .{ .name = "model.language_model.layers.3.mlp.experts.1.down_proj.weight_scale_inv", .dtype = "F32", .shape = &.{ 2, 1 }, .data = std.mem.sliceAsBytes(&s_dn) },
        });
        var pack = try HfPack.open(a, io, dir_path);
        defer pack.deinit();
        const layout = try detectLayout(&pack, 3, 45, .fp8, dims);
        try std.testing.expectEqual(Layout.official_fp8_split, layout);

        const arena = try a.alloc(u8, plan.total_bytes);
        defer a.free(arena);
        const slices = plan.bindSlices(arena, null, null, null);
        try readLayer(a, &pack, layout, .fp8, 3, dims, slices, .{ .num_threads = 2, .chunk_bytes = 4096 });
        try std.testing.expectEqualSlices(u8, gate_w, slices.wg[0..gate_w.len]);
        try std.testing.expectEqualSlices(u8, up_w, slices.wu[0..up_w.len]);
        try std.testing.expectEqualSlices(u8, down_w, slices.wd[0..down_w.len]);
        const sd_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, slices.sd));
        try std.testing.expectEqual(@as(f32, 0.75), sd_f32[0]);
        try std.testing.expectEqual(@as(f32, 1.25), sd_f32[1]);
    }
}

test "EP=2 rank one probes, loads and indexes only its own split BF16 experts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const dims: Dims = .{ .experts = 4, .hidden = 256, .inter = 128 };
    const ep: ExpertRange = .{ .first = 2, .last = 4 };
    const one: usize = dims.hidden * dims.inter * 2;
    const raw = try a.alloc(u8, one * 6);
    defer a.free(raw);
    var prng = std.Random.DefaultPrng.init(0xF16_2026);
    prng.random().bytes(raw);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir_path);

    try writeSyntheticSafetensors(a, tmp.dir, io, "model.safetensors", &.{
        .{ .name = "model.language_model.layers.5.mlp.experts.2.gate_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = raw[0..one] },
        .{ .name = "model.language_model.layers.5.mlp.experts.3.gate_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = raw[one .. 2 * one] },
        .{ .name = "model.language_model.layers.5.mlp.experts.2.up_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = raw[2 * one .. 3 * one] },
        .{ .name = "model.language_model.layers.5.mlp.experts.3.up_proj.weight", .dtype = "BF16", .shape = &.{ 128, 256 }, .data = raw[3 * one .. 4 * one] },
        .{ .name = "model.language_model.layers.5.mlp.experts.2.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 128 }, .data = raw[4 * one .. 5 * one] },
        .{ .name = "model.language_model.layers.5.mlp.experts.3.down_proj.weight", .dtype = "BF16", .shape = &.{ 256, 128 }, .data = raw[5 * one ..] },
    });
    var pack = try HfPack.open(a, io, dir_path);
    defer pack.deinit();
    try std.testing.expectError(error.UnsupportedCheckpointLayout, detectLayout(&pack, 5, 45, .bf16, dims));
    try std.testing.expectError(error.InvalidExpertRange, detectLayoutForRange(&pack, 5, 45, .bf16, dims, .{ .first = 4 }));
    try std.testing.expectError(error.QuantModeMismatch, detectLayoutForRange(&pack, 5, 45, .fp8, dims, ep));
    const layout = try detectLayoutForRange(&pack, 5, 45, .bf16, dims, ep);
    try std.testing.expectEqual(Layout.official_bf16_split, layout);
    const plan = try planLayerBytes(.bf16, dims, ep);
    const arena = try a.alloc(u8, plan.total_bytes);
    defer a.free(arena);
    const dst = plan.bindSlices(arena, null, null, null);
    try readLayer(a, &pack, layout, .bf16, 5, dims, dst, .{ .ep = ep, .num_threads = 2 });
    try std.testing.expectEqualSlices(u8, raw[0 .. 2 * one], dst.wg);
    try std.testing.expectEqualSlices(u8, raw[2 * one .. 4 * one], dst.wu);
    try std.testing.expectEqualSlices(u8, raw[4 * one ..], dst.wd);
    const base: u64 = 0x2_0000_0000;
    var table: [4]@import("pso_spec.zig").Fp4ExpertPtrs = undefined;
    try std.testing.expectError(error.InvalidExpertRange, plan.populateDecodePtrs(&table, base, false, false));
    try plan.populateDecodePtrs(table[0..2], base, false, false);
    for (table[0..2], 0..) |ptrs, i| {
        try std.testing.expectEqual(base + plan.wg_off + i * one, ptrs.wg);
        try std.testing.expectEqual(base + plan.wu_off + i * one, ptrs.wu);
        try std.testing.expectEqual(base + plan.wd_off + i * one, ptrs.wd);
        try std.testing.expectEqual(0, ptrs.sg | ptrs.su | ptrs.sd);
    }
}
