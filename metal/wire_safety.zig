// SPDX-License-Identifier: Apache-2.0
//! Shared wire-frame validation and bounded zstd decompression for HybridAFD Metal workers.
//!
//! Imported directly by BOTH `metal/afd_moe_worker.zig` and `metal/affine_moe_worker.zig` so
//! compressed-request bounds checks and overflow-safe decompression have one single source of
//! truth, verified in both Debug and `-OReleaseFast` builds with zero `unreachable` / UB paths.
const std = @import("std");

pub const MAX_COMP_THREADS: usize = 8;
/// Zig's std.compress.zstd.Decompress checks for a full block (128 KiB) of unused
/// output capacity before decoding any block containing sequences.
pub const ZSTD_BLOCK_HEADROOM: usize = std.compress.zstd.block_size_max;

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

pub const ValidatedCompBlock = struct {
    comp: []const u8,
    row_offset: u32,
    row_count: u32,
    raw_bytes: usize,
};

pub const ValidatedCompPlan = struct {
    num_blocks: usize,
    blocks: [MAX_COMP_THREADS]ValidatedCompBlock,
};

/// Reject any routed expert id >= `num_experts` before dispatching Metal kernels.
pub fn validateExpertIds(ids_ptr: [*]const u32, count: usize, num_experts: u32) !void {
    for (0..count) |i| {
        if (ids_ptr[i] >= num_experts) return error.InvalidExpertId;
    }
}

/// Compute compressed payload byte length safely, rejecting unsigned underflow,
/// zero-length payloads, and payloads exceeding `max_comp_len`.
pub fn computeCompLen(payload_len: usize, header_bytes: usize, max_comp_len: usize) !usize {
    if (payload_len < header_bytes) return error.InvalidCompressedPayload;
    const comp_len = payload_len - header_bytes;
    if (comp_len == 0 or comp_len > max_comp_len) return error.InvalidCompressedPayload;
    return comp_len;
}

/// Validate a multi-block compressed activation payload (`CompHdr + CompBlock[N] + data`)
/// against `n_rows`, `hidden` (BF16 = 2 bytes/elem), and per-block `scratch_cap`.
/// Prevents out-of-bounds reads on `payload`, out-of-bounds writes into `dst`, and integer
/// underflow/overflow even in `-OReleaseFast`.
pub fn validateCompressedBlocks(
    payload: []const u8,
    n_rows: u32,
    hidden: u32,
    scratch_cap: usize,
) !ValidatedCompPlan {
    if (payload.len < @sizeOf(CompHdr)) return error.InvalidCompressedPayload;
    const ch = std.mem.bytesToValue(CompHdr, payload[0..@sizeOf(CompHdr)]);
    if (ch.num_blocks == 0 or ch.num_blocks > MAX_COMP_THREADS or ch.total_rows != n_rows) {
        return error.InvalidCompressedPayload;
    }

    const descs_off: usize = @sizeOf(CompHdr);
    const descs_len: usize = @as(usize, ch.num_blocks) * @sizeOf(CompBlock);
    if (payload.len < descs_off + descs_len) return error.InvalidCompressedPayload;

    var plan: ValidatedCompPlan = .{
        .num_blocks = ch.num_blocks,
        .blocks = undefined,
    };
    var data_off: usize = descs_off + descs_len;
    const hidden_u64: u64 = hidden;
    var expected_row: u32 = 0;

    for (0..ch.num_blocks) |bi| {
        const desc_pos = descs_off + bi * @sizeOf(CompBlock);
        const b = std.mem.bytesToValue(CompBlock, payload[desc_pos..][0..@sizeOf(CompBlock)]);

        if (b.row_count == 0) return error.InvalidBlockDescriptor;
        // Enforce disjoint, strictly contiguous, full row coverage [0..n_rows)
        // so parallel block writers cannot race and gaps cannot leave stale output.
        if (b.row_offset != expected_row) return error.InvalidBlockDescriptor;
        if (b.row_count > n_rows - b.row_offset) return error.InvalidBlockDescriptor;
        expected_row += b.row_count;

        const expected_raw_u64: u64 = @as(u64, b.row_count) * hidden_u64 * 2;
        if (@as(u64, b.raw_bytes) != expected_raw_u64) return error.InvalidBlockDescriptor;
        if (expected_raw_u64 > scratch_cap) return error.OutputOverflow;

        if (data_off > payload.len) return error.InvalidCompressedPayload;
        const comp_bytes: usize = b.comp_bytes;
        if (comp_bytes == 0 or comp_bytes > payload.len - data_off) return error.InvalidCompressedPayload;

        plan.blocks[bi] = .{
            .comp = payload[data_off .. data_off + comp_bytes],
            .row_offset = b.row_offset,
            .row_count = b.row_count,
            .raw_bytes = @intCast(expected_raw_u64),
        };
        data_off += comp_bytes;
    }

    if (expected_row != n_rows) return error.InvalidBlockDescriptor;
    if (data_off != payload.len) return error.InvalidCompressedPayload;

    return plan;
}

/// Bounded writer that rejects any write past `dst_buf.len` with `error.WriteFailed`
/// (and sets `overflowed = true`) — zero `unreachableDrain` / UB in `-OReleaseFast`.
const BoundedSink = struct {
    writer: std.Io.Writer,
    overflowed: bool = false,

    fn init(dst_buf: []u8) BoundedSink {
        return .{
            .writer = .{
                .buffer = dst_buf,
                .end = 0,
                .vtable = &.{
                    .drain = drainOverflow,
                    .rebase = rebaseOverflow,
                },
            },
            .overflowed = false,
        };
    }

    fn drainOverflow(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        _ = data;
        _ = splat;
        const self: *BoundedSink = @fieldParentPtr("writer", w);
        self.overflowed = true;
        return error.WriteFailed;
    }

    fn rebaseOverflow(w: *std.Io.Writer, preserve: usize, capacity: usize) std.Io.Writer.Error!void {
        _ = preserve;
        _ = capacity;
        const self: *BoundedSink = @fieldParentPtr("writer", w);
        self.overflowed = true;
        return error.WriteFailed;
    }
};

/// Decompress a zstd frame into `dst_buf`, requiring exact decoded length `expected_raw`.
/// Sizes the bounded sink to `@min(dst_buf.len, expected_raw + ZSTD_BLOCK_HEADROOM)` so
/// Zig's `std.compress.zstd.Decompress` has the 128 KiB block headroom it demands before
/// decoding compressed blocks with sequences, while rejecting any stream that emits more
/// than `expected_raw` bytes with `error.OutputOverflow` — zero `unreachable` / UB.
pub fn zstdDecodeIntoBounded(compressed: []const u8, dst_buf: []u8, expected_raw: usize) ![]const u8 {
    if (expected_raw > dst_buf.len) return error.OutputOverflow;
    const sink_cap = @min(dst_buf.len, expected_raw +| ZSTD_BLOCK_HEADROOM);
    var in_r: std.Io.Reader = .fixed(compressed);
    var sink = BoundedSink.init(dst_buf[0..sink_cap]);
    var zs: std.compress.zstd.Decompress = .init(&in_r, &.{}, .{ .window_len = 4 * 1024 * 1024 });
    const got = zs.reader.streamRemaining(&sink.writer) catch {
        if (sink.overflowed) return error.OutputOverflow;
        return error.ZstdDecodeFailed;
    };
    if (sink.overflowed or got > expected_raw or sink.writer.end > expected_raw) return error.OutputOverflow;
    if (got != expected_raw or sink.writer.end != expected_raw) return error.ZstdSizeMismatch;
    return dst_buf[0..expected_raw];
}

// ============================================================================
// Unit Tests (run in BOTH Debug and -OReleaseFast via Gate 4!)
// ============================================================================
fn buildRawZstdFrame9(comptime content: []const u8) [9 + content.len]u8 {
    comptime {
        if (content.len > 255) @compileError("test helper expects content.len <= 255");
    }
    var out: [9 + content.len]u8 = undefined;
    // Magic 0xFD2FB528 LE
    out[0] = 0x28;
    out[1] = 0xB5;
    out[2] = 0x2F;
    out[3] = 0xFD;
    // FHD: Single_Segment_Flag=1 (0x20), no checksum, FCS_Flag=0 -> 1-byte Frame_Content_Size
    out[4] = 0x20;
    out[5] = @intCast(content.len);
    // Block header: Last_Block=1, Block_Type=0 (Raw), Block_Size=content.len
    const bh: u24 = (@as(u24, @intCast(content.len)) << 3) | 1;
    out[6] = @truncate(bh);
    out[7] = @truncate(bh >> 8);
    out[8] = @truncate(bh >> 16);
    @memcpy(out[9..], content);
    return out;
}

test "computeCompLen guards unsigned underflow and zero/oversized lengths" {
    try std.testing.expectError(error.InvalidCompressedPayload, computeCompLen(10, 64, 1024));
    try std.testing.expectError(error.InvalidCompressedPayload, computeCompLen(64, 64, 1024));
    try std.testing.expectError(error.InvalidCompressedPayload, computeCompLen(2000, 64, 1024));
    try std.testing.expectEqual(@as(usize, 100), try computeCompLen(164, 64, 1024));
}

test "validateCompressedBlocks rejects OOB row_offset/row_count, bad raw_bytes, scratch overflow, and bad comp_bytes" {
    const hidden: u32 = 8; // 16 bytes per row
    const n_rows: u32 = 4;
    const scratch_cap: usize = 64;

    const makePayload = struct {
        fn build(buf: []u8, hdr: CompHdr, blk: CompBlock, comp_len: usize) []const u8 {
            const h_sz = @sizeOf(CompHdr);
            const b_sz = @sizeOf(CompBlock);
            @memcpy(buf[0..h_sz], std.mem.asBytes(&hdr));
            @memcpy(buf[h_sz .. h_sz + b_sz], std.mem.asBytes(&blk));
            @memset(buf[h_sz + b_sz .. h_sz + b_sz + comp_len], 0xAA);
            return buf[0 .. h_sz + b_sz + comp_len];
        }
    }.build;

    var buf: [256]u8 = undefined;

    // 1. Valid block succeeds
    const ok_p = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0,
        .row_count = 4,
        .raw_bytes = 4 * hidden * 2,
        .comp_bytes = 12,
    }, 12);
    const plan = try validateCompressedBlocks(ok_p, n_rows, hidden, scratch_cap);
    try std.testing.expectEqual(@as(usize, 1), plan.num_blocks);
    try std.testing.expectEqual(@as(usize, 64), plan.blocks[0].raw_bytes);

    // 2. row_offset + row_count > n_rows (including u32 wraparound)
    const oob_row = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 3,
        .row_count = 2,
        .raw_bytes = 2 * hidden * 2,
        .comp_bytes = 12,
    }, 12);
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(oob_row, n_rows, hidden, scratch_cap));

    const wrap_row = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0xFFFF_FFFE,
        .row_count = 4,
        .raw_bytes = 4 * hidden * 2,
        .comp_bytes = 12,
    }, 12);
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(wrap_row, n_rows, hidden, scratch_cap));

    // 3. row_count == 0 rejected
    const zero_row = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0,
        .row_count = 0,
        .raw_bytes = 0,
        .comp_bytes = 12,
    }, 12);
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(zero_row, n_rows, hidden, scratch_cap));

    // 4. raw_bytes != row_count * hidden * 2 rejected
    const bad_raw = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0,
        .row_count = 2,
        .raw_bytes = 2 * hidden * 2 + 2,
        .comp_bytes = 12,
    }, 12);
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(bad_raw, n_rows, hidden, scratch_cap));

    // 5. raw_bytes > scratch_cap rejected with OutputOverflow
    const big_raw = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0,
        .row_count = 4,
        .raw_bytes = 4 * hidden * 2,
        .comp_bytes = 12,
    }, 12);
    try std.testing.expectError(error.OutputOverflow, validateCompressedBlocks(big_raw, n_rows, hidden, 32));

    // 6. data_off + comp_bytes > payload.len rejected
    const oob_comp = makePayload(&buf, .{ .num_blocks = 1, .total_rows = n_rows }, .{
        .row_offset = 0,
        .row_count = 4,
        .raw_bytes = 4 * hidden * 2,
        .comp_bytes = 999,
    }, 12);
    try std.testing.expectError(error.InvalidCompressedPayload, validateCompressedBlocks(oob_comp, n_rows, hidden, scratch_cap));
}

test "zstdDecodeIntoBounded decodes valid frame and returns OutputOverflow without UB on oversized stream" {
    const raw_msg = "0123456789ABCDEF0123456789ABCDEF"; // 32 bytes
    const frame = buildRawZstdFrame9(raw_msg);

    // Exact buffer succeeds
    var ok_buf: [32]u8 = undefined;
    const decoded = try zstdDecodeIntoBounded(&frame, &ok_buf, 32);
    try std.testing.expectEqualStrings(raw_msg, decoded);

    // Oversized zstd output (frame expands to 32 bytes, caller only expects/provides 16) -> OutputOverflow (NO UB/panic!)
    var small_buf: [16]u8 = undefined;
    try std.testing.expectError(error.OutputOverflow, zstdDecodeIntoBounded(&frame, &small_buf, 16));

    // Expected larger than dst_buf -> OutputOverflow
    try std.testing.expectError(error.OutputOverflow, zstdDecodeIntoBounded(&frame, &small_buf, 32));
}

test "validateCompressedBlocks rejects overlapping blocks, gaps, and incomplete coverage" {
    const hidden: u32 = 8; // 16 bytes per row
    const n_rows: u32 = 4;
    const scratch_cap: usize = 64;

    const make2 = struct {
        fn build(buf: []u8, b0: CompBlock, b1: CompBlock) []const u8 {
            const h_sz = @sizeOf(CompHdr);
            const b_sz = @sizeOf(CompBlock);
            const hdr: CompHdr = .{ .num_blocks = 2, .total_rows = n_rows };
            @memcpy(buf[0..h_sz], std.mem.asBytes(&hdr));
            @memcpy(buf[h_sz .. h_sz + b_sz], std.mem.asBytes(&b0));
            @memcpy(buf[h_sz + b_sz .. h_sz + 2 * b_sz], std.mem.asBytes(&b1));
            const total_comp = @as(usize, b0.comp_bytes) + @as(usize, b1.comp_bytes);
            @memset(buf[h_sz + 2 * b_sz .. h_sz + 2 * b_sz + total_comp], 0x55);
            return buf[0 .. h_sz + 2 * b_sz + total_comp];
        }
    }.build;

    var buf: [256]u8 = undefined;

    // Disjoint contiguous [0..2) + [2..4) succeeds
    const ok2 = make2(&buf, .{ .row_offset = 0, .row_count = 2, .raw_bytes = 32, .comp_bytes = 8 }, .{ .row_offset = 2, .row_count = 2, .raw_bytes = 32, .comp_bytes = 8 });
    const plan = try validateCompressedBlocks(ok2, n_rows, hidden, scratch_cap);
    try std.testing.expectEqual(@as(usize, 2), plan.num_blocks);

    // Overlapping [0..3) + [1..4) rejected
    const overlap = make2(&buf, .{ .row_offset = 0, .row_count = 3, .raw_bytes = 48, .comp_bytes = 8 }, .{ .row_offset = 1, .row_count = 3, .raw_bytes = 48, .comp_bytes = 8 });
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(overlap, n_rows, hidden, scratch_cap));

    // Gap [0..1) + [2..4) rejected
    const gap = make2(&buf, .{ .row_offset = 0, .row_count = 1, .raw_bytes = 16, .comp_bytes = 8 }, .{ .row_offset = 2, .row_count = 2, .raw_bytes = 32, .comp_bytes = 8 });
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(gap, n_rows, hidden, scratch_cap));

    // Incomplete coverage [0..1) + [1..3) (total 3 != 4) rejected
    const short_cov = make2(&buf, .{ .row_offset = 0, .row_count = 1, .raw_bytes = 16, .comp_bytes = 8 }, .{ .row_offset = 1, .row_count = 2, .raw_bytes = 32, .comp_bytes = 8 });
    try std.testing.expectError(error.InvalidBlockDescriptor, validateCompressedBlocks(short_cov, n_rows, hidden, scratch_cap));
}

fn hexDecodeComptime(comptime hex: []const u8) [hex.len / 2]u8 {
    comptime {
        if (hex.len % 2 != 0) @compileError("hex length must be even");
    }
    var out: [hex.len / 2]u8 = undefined;
    for (0..out.len) |i| {
        out[i] = (hexNibble(hex[2 * i]) << 4) | hexNibble(hex[2 * i + 1]);
    }
    return out;
}

fn hexNibble(c: u8) u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => unreachable,
    };
}

test "zstdDecodeIntoBounded decodes real libzstd compressed-block 50-row vector and multi-block >128KiB vector" {
    // 1. Real libzstd level-1 compressed block (Block_Type=2 with sequences):
    //    50 rows x 16 bytes = 800 bytes BF16-shuffled with last 2 rows repeating row 47.
    const vec1_comp = hexDecodeComptime(
        "28b52ffd602002050f0054183fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f" ++
            "3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f" ++
            "3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f3fbfbf3f" ++
            "3fbfbf3f3fbfbf3f3fbfbf3f000b16212c37424d07121d28333e49540e19242f" ++
            "3a45505b15202b36414c57621c27323d48535e69232e39444f5a65702a35404b" ++
            "56616c77313c47525d68737e38434e59646f7a853f4a55606b76818c46515c67" ++
            "727d88934d58636e79848f9a545f6a75808b96a15b66717c87929da8626d7883" ++
            "8e99a4af69747f8a95a0abb6707b86919ca7b2bd77828d98a3aeb9c47e89949f" ++
            "aab5c0cb85909ba6b1bcc7d28c97a2adb8c3ced9939ea9b4bfcad5e09aa5b0bb" ++
            "c6d1dce7a1acb7c2cdd8e3eea8b3bec9d4dfeaf5afbac5d0dbe6f1fcb6c1ccd7" ++
            "e2edf803bdc8d3dee9f4ff0ac4cfdae5f0fb0611cbd6e1ecf7020d18d2dde8f3" ++
            "fe09141fd9e4effa05101b26e0ebf6010c17222de7f2fd08131e2934eef9040f" ++
            "1a25303bf5fc030a11181f262d343b42493e20e085360343906f6659f2659625" ++
            "5f6659e6cbac642183239b0a0f3cb081071e78e081071e78e0030f3cf0c0030f" ++
            "3cb081071e78e081071e7860030f3cf0c0030f3cb081071e78e081071e786003" ++
            "0f3cf0c003c3811b3616",
    );
    var expected1: [800]u8 = undefined;
    for (0..48) |r| {
        for (0..8) |j| {
            expected1[r * 8 + j] = if (((r + j) & 1) == 0) 0x3F else 0xBF;
            expected1[400 + r * 8 + j] = @truncate(r * 7 + j * 11);
        }
    }
    for (48..50) |r| {
        @memcpy(expected1[r * 8 .. (r + 1) * 8], expected1[47 * 8 .. 48 * 8]);
        @memcpy(expected1[400 + r * 8 .. 400 + (r + 1) * 8], expected1[400 + 47 * 8 .. 400 + 48 * 8]);
    }

    const scratch1 = try std.testing.allocator.alloc(u8, 800 + ZSTD_BLOCK_HEADROOM);
    defer std.testing.allocator.free(scratch1);
    const dec1 = try zstdDecodeIntoBounded(&vec1_comp, scratch1, 800);
    try std.testing.expectEqualSlices(u8, &expected1, dec1);

    // Caller expecting fewer bytes than decoded must receive OutputOverflow (even with 128KiB headroom!)
    try std.testing.expectError(error.OutputOverflow, zstdDecodeIntoBounded(&vec1_comp, scratch1, 400));

    // 2. Real libzstd multi-block (>128 KiB) frame: 140,000 bytes (2 blocks: 131,072 + 8,928)
    const vec2_comp = hexDecodeComptime(
        "28b52ffda0e022020054010004020724415e7b98b5d2ef0c294663809dbad7f4" ++
            "112e4b6885a2bfdcf91633506d8a0100e8fe1fb97a0245000008070100dc8207" ++
            "42",
    );
    const scratch2 = try std.testing.allocator.alloc(u8, 140000 + ZSTD_BLOCK_HEADROOM);
    defer std.testing.allocator.free(scratch2);
    const dec2 = try zstdDecodeIntoBounded(&vec2_comp, scratch2, 140000);
    try std.testing.expectEqual(@as(usize, 140000), dec2.len);
    for (0..140000) |i| {
        const want: u8 = @truncate((i % 32) * 29 + 7);
        try std.testing.expectEqual(want, dec2[i]);
    }
    try std.testing.expectError(error.OutputOverflow, zstdDecodeIntoBounded(&vec2_comp, scratch2, 100000));
}

test "validateExpertIds rejects out-of-range expert ids" {
    const ok_ids = [_]u32{ 0, 1, 127, 255 };
    try validateExpertIds(&ok_ids, ok_ids.len, 256);
    const bad_ids = [_]u32{ 0, 256, 1 };
    try std.testing.expectError(error.InvalidExpertId, validateExpertIds(&bad_ids, bad_ids.len, 256));
    const max_ids = [_]u32{0xFFFF_FFFF};
    try std.testing.expectError(error.InvalidExpertId, validateExpertIds(&max_ids, max_ids.len, 384));
}
