// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! A rank's MiniMax-M3.1-Flash CUDA memory: D26 shared growing paged KV pool, sequences' caches, and forward buffers.

const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const kv_pool_mod = @import("core").kv_pool;
const kv_paged = @import("afd_common").kv_paged;

/// Rows one stream's verify window takes at most (the pending token and its drafts).
pub const window_rows = 32;
/// Rows a shared forward takes at most (several streams' windows).
pub const batch_rows = 32;
/// Rows a prompt chunk takes at most: each expert's weights are read once a chunk.
pub const prompt_rows = 2048;
/// Tokens per physical KV page (exact match to MiniMax-M3 index block `c.block = 128` and `2 * snap_grid`).
pub const page_tokens: u32 = 128;

/// Sub-allocations of one device allocation, 256-byte aligned like the driver's own.
const Arena = struct {
    buf: cuda.DeviceBuffer,
    used: usize = 0,

    fn take(a: *Arena, bytes: usize) u64 {
        const at = std.mem.alignForward(usize, a.used, 256);
        a.used = at + bytes;
        std.debug.assert(a.used <= a.buf.len);
        return a.buf.ptr + at;
    }
};

fn arenaBytes(sizes: []const usize) usize {
    var total: usize = 0;
    for (sizes) |n| total += std.mem.alignForward(usize, n, 256);
    return @max(total, 256);
}

/// Allocates `sizes` (bytes) in one zeroed device buffer and hands out each field's address in order.
fn arena(d: *const cuda.Driver, sizes: []const usize, out: []u64) !Arena {
    var a: Arena = .{ .buf = try cuda.DeviceBuffer.alloc(d, arenaBytes(sizes)) };
    errdefer a.buf.free();
    try a.buf.fill8(0, null);
    for (sizes, out) |n, *p| p.* = a.take(n);
    return a;
}

/// Slots of a layer's caches for `capacity` positions: whole index blocks.
pub fn slots(c: *const cfg.Config, capacity: usize) usize {
    return std.mem.alignForward(usize, capacity, c.block);
}

/// Bytes one position takes in one layer on this rank: its key and value heads and the shared index key, bf16.
pub fn rowBytes(c: *const cfg.Config, kv_heads: usize) usize {
    return (2 * kv_heads * c.head_dim + c.index_dim) * 2;
}

/// Bytes a stream of `capacity` positions holds on this rank.
pub fn cacheBytes(c: *const cfg.Config, kv_heads: usize, capacity: usize) usize {
    return arenaBytes(&.{@as(usize, c.layers) * slots(c, capacity) * rowBytes(c, kv_heads)});
}

/// Byte offsets of every layer's K, V, and index-K slabs inside a single 128-token physical page.
/// Each 128-token slab is an exact multiple of 32 KiB (256-byte aligned with zero padding waste).
pub const PagedKvLayout = struct {
    k_off: [cfg.max_layers]usize = @splat(0),
    v_off: [cfg.max_layers]usize = @splat(0),
    ik_off: [cfg.max_layers]usize = @splat(0),
    layers: usize = 0,
    kv_heads: usize = 0,
    page_tokens: u32 = page_tokens,
    page_bytes: usize = 0,

    pub fn of(c: *const cfg.Config, kv_heads: usize) PagedKvLayout {
        var out: PagedKvLayout = .{
            .layers = c.layers,
            .kv_heads = kv_heads,
            .page_tokens = page_tokens,
        };
        const kv_slab: usize = @as(usize, page_tokens) * kv_heads * c.head_dim * 2;
        const ik_slab: usize = @as(usize, page_tokens) * c.index_dim * 2;
        var off: usize = 0;
        for (0..c.layers) |l| {
            off = std.mem.alignForward(usize, off, 256);
            out.k_off[l] = off;
            off += kv_slab;
            off = std.mem.alignForward(usize, off, 256);
            out.v_off[l] = off;
            off += kv_slab;
            off = std.mem.alignForward(usize, off, 256);
            out.ik_off[l] = off;
            off += ik_slab;
        }
        out.page_bytes = std.mem.alignForward(usize, off, 256);
        return out;
    }

    pub fn pagesFor(self: *const PagedKvLayout, tokens: usize) usize {
        if (tokens == 0) return 0;
        return std.math.divCeil(usize, tokens, self.page_tokens) catch unreachable;
    }

    pub fn pageElemStride(self: *const PagedKvLayout) usize {
        return self.page_bytes / 2;
    }
};

/// Declarative TensorFold `kv_pool.Layout` for MiniMax-M3.1-Flash so `native/cuda.zig` plans
/// pooled concurrency across all concurrent streams instead of reserving full-context slabs per slot.
pub fn kvLayout(c: *const cfg.Config, kv_heads: usize, capacity: usize, fixed_bytes: u64) kv_pool_mod.Layout {
    const kvl = PagedKvLayout.of(c, kv_heads);
    const max_pages = kvl.pagesFor(slots(c, capacity));
    return .{
        .fixed_bytes = fixed_bytes + @as(u64, max_pages) * @sizeOf(u32),
        .token_bytes = @intCast(kvl.page_bytes / kvl.page_tokens),
        .page_tokens = kvl.page_tokens,
        .snap_bytes = 0,
        .full_layers = c.layers,
    };
}

/// CUDA pool backend adapter for `afd_common.kv_paged.SharedPool`:
/// allocates fixed device buffers ONCE at startup and performs stream-ordered page-table uploads
/// and device-to-device Copy-on-Write page clones without mid-pass allocations.
pub const CudaPoolBackend = struct {
    pub const Buffer = cuda.DeviceBuffer;
    d: *const cuda.Driver,
    stream: cuda.Stream,

    pub fn allocate(self: *CudaPoolBackend, bytes: usize) !Buffer {
        var buf = try cuda.DeviceBuffer.alloc(self.d, @max(bytes, 256));
        errdefer buf.free();
        try buf.fill8(0, null);
        return buf;
    }

    pub fn release(_: *CudaPoolBackend, buf: Buffer) void {
        var owned = buf;
        owned.free();
    }

    pub fn copy(self: *CudaPoolBackend, dst: Buffer, dst_off: usize, src: Buffer, src_off: usize, bytes: usize) !void {
        try self.d.check(
            self.d.api.cuMemcpyDtoDAsync_v2(dst.ptr + dst_off, src.ptr + src_off, bytes, self.stream.handle),
            "mm3 paged kv CoW copy",
        );
    }

    pub fn writeTable(self: *CudaPoolBackend, table_buf: Buffer, entry_offset: usize, ids: []const u32) !void {
        if (ids.len == 0) return;
        const dst_ptr = table_buf.ptr + entry_offset * @sizeOf(u32);
        try cuda.copy_source.enqueue(self.d, dst_ptr, std.mem.sliceAsBytes(ids), self.stream);
    }

    pub fn bufferId(buf: Buffer) u64 {
        return buf.ptr;
    }
};

/// Startup-allocated shared growing KV page pool for MiniMax-M3.1-Flash (CUDA).
/// Owns ONE fixed backing KV arena and ONE fixed per-slot page-table buffer for the server's lifetime.
pub const KvPool = struct {
    const CorePool = kv_paged.SharedPool(kv_pool_mod, CudaPoolBackend);
    pub const Telemetry = kv_paged.Telemetry;

    gpa: std.mem.Allocator,
    pb: *CudaPoolBackend,
    kv_layout: PagedKvLayout,
    core: *CorePool,

    pub fn init(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        stream: cuda.Stream,
        c: *const cfg.Config,
        kv_heads: usize,
        max_slots: usize,
        capacity: usize,
        total_pages: usize,
    ) !*KvPool {
        const kvl = PagedKvLayout.of(c, kv_heads);
        const max_pages = kvl.pagesFor(slots(c, capacity));
        const pb = try gpa.create(CudaPoolBackend);
        errdefer gpa.destroy(pb);
        pb.* = .{ .d = d, .stream = stream };

        const core = try CorePool.init(gpa, pb, .{
            .page_tokens = kvl.page_tokens,
            .page_bytes = @intCast(kvl.page_bytes),
            .max_slots = max_slots,
            .max_pages_per_slot = max_pages,
            .total_pages = total_pages,
        });
        errdefer core.deinit();

        const self = try gpa.create(KvPool);
        self.* = .{ .gpa = gpa, .pb = pb, .kv_layout = kvl, .core = core };
        return self;
    }

    pub fn deinit(self: *KvPool) void {
        const gpa = self.gpa;
        self.core.deinit();
        gpa.destroy(self.pb);
        gpa.destroy(self);
    }

    pub fn backingPtr(self: *const KvPool) u64 {
        return self.core.backing.ptr;
    }

    pub fn tablesPtr(self: *const KvPool) u64 {
        return self.core.page_tables.ptr;
    }

    pub fn slotTablePtr(self: *const KvPool, slot: usize) u64 {
        return self.core.page_tables.ptr + self.core.slotTableByteOffset(slot);
    }

    pub fn pageBytes(self: *const KvPool) usize {
        return self.kv_layout.page_bytes;
    }

    pub fn pageElemStride(self: *const KvPool) usize {
        return self.kv_layout.pageElemStride();
    }

    pub fn pageTokens(self: *const KvPool) u32 {
        return self.kv_layout.page_tokens;
    }

    pub fn maxPages(self: *const KvPool) usize {
        return self.core.cfg.max_pages_per_slot;
    }

    pub fn maxSlots(self: *const KvPool) usize {
        return self.core.cfg.max_slots;
    }

    pub fn ensureWritable(self: *KvPool, slot: usize, start_pos: usize, end_pos: usize) !void {
        try self.core.ensureWritableRange(slot, start_pos, end_pos);
    }

    pub fn trimSlot(self: *KvPool, slot: usize, kept_tokens: usize) void {
        self.core.trimSlot(slot, kept_tokens);
    }

    pub fn shareCompleted(self: *KvPool, slot: usize, tokens: []const u32) !usize {
        return self.core.shareCompletedPages(slot, tokens);
    }

    pub fn adoptPrefix(self: *KvPool, slot: usize, tokens: []const u32) !usize {
        return self.core.adoptPrefix(slot, tokens);
    }

    pub fn adoptRetainedPages(self: *KvPool, slot: usize, page_ids: []const u32) !void {
        try self.core.adoptRetainedPages(slot, page_ids);
    }

    pub fn retainPage(self: *KvPool, page_id: u32) void {
        self.core.retainPage(page_id);
    }

    pub fn releasePage(self: *KvPool, page_id: u32) void {
        self.core.releasePage(page_id);
    }

    pub fn releaseSlot(self: *KvPool, slot: usize) void {
        self.core.releaseSlot(slot);
    }

    pub fn slotPageIds(self: *const KvPool, slot: usize) []const u32 {
        return self.core.slotPageIds(slot);
    }

    pub fn telemetry(self: *const KvPool) Telemetry {
        return self.core.telemetry();
    }

    pub fn rawPool(self: *KvPool) *kv_pool_mod.Pool {
        return &self.core.pool;
    }
};

/// One stream's caches: either bound to the startup-allocated shared growing paged `KvPool`
/// (D26 default: zero per-slot KV slab, fixed backing + page-table pointers) or legacy contiguous slab.
pub const State = struct {
    pub const PagedBinding = struct {
        pool: *KvPool,
        slot: usize,
    };

    arena: ?Arena = null,
    layer_at: []u64 = &.{},
    paged: ?PagedBinding = null,
    kv_heads: usize,
    capacity: usize,
    pos: usize = 0,
    pending: usize = 0, // rows the last forward wrote past pos (committed by keep)
    gpa: std.mem.Allocator,

    /// Bind a stream slot to the shared growing paged KV pool (zero per-slot KV slab allocation).
    pub fn initPaged(gpa: std.mem.Allocator, pool: *KvPool, pool_slot: usize, kv_heads: usize, capacity: usize) State {
        return .{
            .arena = null,
            .layer_at = &.{},
            .paged = .{ .pool = pool, .slot = pool_slot },
            .kv_heads = kv_heads,
            .capacity = capacity,
            .gpa = gpa,
        };
    }

    /// Legacy contiguous per-stream KV allocation (retained for standalone/unit-test callers).
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, c: *const cfg.Config, kv_heads: usize, capacity: usize) !State {
        const per = slots(c, capacity) * rowBytes(c, kv_heads);
        var at: [1]u64 = undefined;
        var a = try arena(d, &.{@as(usize, c.layers) * per}, &at);
        errdefer a.buf.free();
        const layer_at = try gpa.alloc(u64, c.layers);
        for (layer_at, 0..) |*l, i| l.* = at[0] + i * per;
        return .{ .arena = a, .layer_at = layer_at, .paged = null, .kv_heads = kv_heads, .capacity = capacity, .gpa = gpa };
    }

    pub fn deinit(st: *State) void {
        if (st.paged) |pb| {
            pb.pool.releaseSlot(pb.slot);
        }
        if (st.layer_at.len > 0) st.gpa.free(st.layer_at);
        if (st.arena) |*a| a.buf.free();
        st.* = undefined;
    }

    pub fn isPaged(st: *const State) bool {
        return st.paged != null;
    }

    pub fn keys(st: *const State, l: usize) u64 {
        if (st.paged) |pb| return pb.pool.backingPtr() + pb.pool.kv_layout.k_off[l];
        return st.layer_at[l];
    }

    pub fn values(st: *const State, c: *const cfg.Config, l: usize) u64 {
        if (st.paged) |pb| return pb.pool.backingPtr() + pb.pool.kv_layout.v_off[l];
        return st.layer_at[l] + slots(c, st.capacity) * st.kv_heads * c.head_dim * 2;
    }

    pub fn indexKeys(st: *const State, c: *const cfg.Config, l: usize) u64 {
        if (st.paged) |pb| return pb.pool.backingPtr() + pb.pool.kv_layout.ik_off[l];
        return st.layer_at[l] + slots(c, st.capacity) * st.kv_heads * c.head_dim * 2 * 2;
    }

    pub fn kvPageTablePtr(st: *const State) u64 {
        const pb = st.paged.?;
        return pb.pool.slotTablePtr(pb.slot);
    }

    pub fn kvPageBytes(st: *const State) usize {
        return st.paged.?.pool.pageBytes();
    }

    pub fn kvPageElemStride(st: *const State) usize {
        return st.paged.?.pool.pageElemStride();
    }

    pub fn kvPageTokens(st: *const State) u32 {
        return st.paged.?.pool.pageTokens();
    }

    pub fn kvMaxPages(st: *const State) usize {
        return st.paged.?.pool.maxPages();
    }

    pub fn pageIdAt(st: *const State, page_idx: usize) u32 {
        const pb = st.paged.?;
        return pb.pool.slotPageIds(pb.slot)[page_idx];
    }

    pub fn ensureWritable(st: *State, start_pos: usize, end_pos: usize) !void {
        if (st.paged) |pb| try pb.pool.ensureWritable(pb.slot, start_pos, end_pos);
    }

    pub fn trimToPos(st: *State) void {
        if (st.paged) |pb| pb.pool.trimSlot(pb.slot, st.pos);
    }

    pub fn shareCompleted(st: *State, tokens: []const u32) !usize {
        if (st.paged) |pb| return pb.pool.shareCompleted(pb.slot, tokens);
        return 0;
    }

    pub fn adoptRetainedPages(st: *State, page_ids: []const u32) !void {
        if (st.paged) |pb| try pb.pool.adoptRetainedPages(pb.slot, page_ids);
    }

    /// A fresh sequence: releases any leased pages back to the shared pool (ref-counted) and resets length.
    pub fn reset(st: *State) void {
        if (st.paged) |pb| pb.pool.releaseSlot(pb.slot);
        st.pos = 0;
        st.pending = 0;
    }
};

/// The names of a Buffers' fields that live in its arena, in allocation order.
const fields = [_][]const u8{ "ids", "resid", "x", "qkv", "q", "iq", "o", "gathered", "gu", "act", "sy", "logits32", "pick", "wts", "members", "items", "counts", "rank", "hist", "eact", "ey", "part", "scores", "sel", "bits", "fnormed", "logits", "top_v", "top_i", "taps" };

/// What a forward of up to `rows` rows writes; `prefill` buffers take prompt chunks (the last row's logits only).
pub const Buffers = struct {
    arena: Arena,
    rows: usize,
    prefill: bool,
    context: usize,
    ids: u64 = 0, // i32 [rows]
    resid: u64 = 0, // fp32 [rows][hidden], bf16 values: the residual
    x: u64 = 0, // bf16 [rows][hidden]: the normed rows
    qkv: u64 = 0, // bf16 [rows][q] then [rows][k], [rows][v], [rows][index q | index k] of this rank (Forward.projections)
    q: u64 = 0, // bf16 [rows][hq][128] normed and rotated
    iq: u64 = 0, // bf16 [rows][hi][128]
    o: u64 = 0, // bf16 [rows][hq * 128]: the attention output
    gathered: u64 = 0, // fp32 [world][rows][2][hidden]: every rank's partial of a site (attention: one slot a row)
    gu: u64 = 0, // bf16 [rows][widest intermediate share] gate then up (dspark/'s: [rows][gate | up])
    act: u64 = 0, // bf16 [rows][widest intermediate share]
    sy: u64 = 0, // fp32 [rows][hidden]: the shared expert's partial
    logits32: u64 = 0, // fp32 [rows][experts]: the router's
    pick: u64 = 0, // i32 [rows][topk]
    wts: u64 = 0, // fp32 [rows][topk]
    members: u64 = 0, // the routed plan (grouped.zig)
    items: u64 = 0,
    counts: u64 = 0,
    rank: u64 = 0,
    hist: u64 = 0,
    eact: u64 = 0, // bf16 [rows * topk][expert share]: each pick's activation
    ey: u64 = 0, // fp32 [rows * topk][hidden]: each pick's down rows
    part: u64 = 0, // the lane matmul's split-K partials
    scores: u64 = 0, // fp32 [rows][hi][blocks of the context]
    sel: u64 = 0, // i32 [rows][hi][topk_blocks]
    bits: u64 = 0, // u32 [rows][hi][words]: a prompt chunk's selections
    fnormed: u64 = 0, // bf16 [rows][hidden]: the final norm's rows
    logits: u64 = 0, // bf16 [rows][this rank's vocabulary]
    top_v: u64 = 0, // fp32 [rows]: each row's greedy pick on this rank, value and id
    top_i: u64 = 0,
    taps: u64 = 0, // bf16 [rows][5][hidden]: a drafter's tapped residual rows (16 bytes without one)
    max_items: usize = 0,

    /// Buffers for `rows` rows over `context` positions on `world` ranks; `extra`: a drafter's linears, for partials.
    pub fn init(d: *const cuda.Driver, w: *const weights.Weights, rows: usize, prefill: bool, context: usize, world: usize, lane: *const cuda.qmmf.Lane, extra: []const weights.Mx, taps_count: usize) !Buffers {
        const c = &w.config;
        const s = w.share;
        const h: usize = c.hidden;
        const hq = s.queries(c).len();
        const hk = s.kv.len();
        const hi = hk;
        const topk: usize = c.topk;
        const pairs = rows * topk;
        const tile: usize = if (prefill) 64 else 16;
        const max_items = cuda.grouped.maxItems(pairs, c.experts, tile);
        const inter = @max(s.dense.len(), s.shared.len());
        const nb = c.blocks(context);
        const words = std.math.divCeil(usize, nb, 32) catch unreachable;
        const qkv_rows = (hq + 2 * hk) * c.head_dim + (hi + 1) * c.index_dim;
        var part: usize = @import("cuda_afd_helpers.zig").partBytes(lane, rows, w);
        for (extra) |x| part = @max(part, lane.partBytes(rows, x));
        const sizes = [fields.len]usize{
            rows * 4,                    rows * h * 4,               rows * h * 2,             rows * qkv_rows * 2,                               rows * hq * c.head_dim * 2,
            rows * hi * c.index_dim * 2, rows * hq * c.head_dim * 2, world * rows * 2 * h * 4, rows * 2 * inter * 2,                              rows * inter * 2,
            rows * h * 4,                rows * c.experts * 4,       pairs * 4,                pairs * 4,                                         pairs * 4,
            max_items * 3 * 4 + 16,      16,                         pairs * 4 + 16,           (c.experts + 1) * 4 * ((pairs + 1023) / 1024 + 1), pairs * s.moe.len() * 2,
            pairs * h * 4,               part,                       rows * hi * nb * 4,       rows * hi * c.topk_blocks * 4,                     rows * hi * words * 4,
            rows * h * 2,                rows * s.vocab.len() * 2,   rows * 4,                 rows * 4,                                          if (taps_count > 0) rows * taps_count * h * 2 else 16,
        };
        var ptrs: [fields.len]u64 = undefined;
        var a = try arena(d, &sizes, &ptrs);
        errdefer a.buf.free();
        var b: Buffers = .{ .arena = a, .rows = rows, .prefill = prefill, .context = context, .max_items = max_items };
        inline for (fields, 0..) |f, i| @field(b, f) = ptrs[i];
        return b;
    }

    pub fn deinit(b: *Buffers) void {
        b.arena.buf.free();
        b.* = undefined;
    }

    /// The routed plan the grouped kernels read.
    pub fn plan(b: *const Buffers) cuda.grouped.Plan {
        return .{ .members = b.members, .items = b.items, .counts = b.counts, .rank = b.rank, .hist = b.hist };
    }

    /// Bitmap words of a row's selected blocks over `context`.
    pub fn selWords(b: *const Buffers, c: *const cfg.Config) usize {
        return std.math.divCeil(usize, c.blocks(b.context), 32) catch unreachable;
    }
};

test "a position's bytes in a layer on a rank with two key heads, slots by whole blocks, the cache's bytes" {
    const c = cfg.Config{};
    try std.testing.expectEqual(@as(usize, (2 * 2 * 128 + 128) * 2), rowBytes(&c, 2));
    try std.testing.expectEqual(@as(usize, 256), slots(&c, 129));
    try std.testing.expectEqual(@as(usize, 60 * 128 * 1280), cacheBytes(&c, 2, 100));
    try std.testing.expectEqual(fields.len, @typeInfo(Buffers).@"struct".field_names.len - 5);
}
