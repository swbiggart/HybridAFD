// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! One stream owns its O(1) GDN/PLE recurrent frames while attention KV caches live in a
//! startup-allocated shared growing paged pool (`kv_pool.zig` + `tf_common::Pg` / `kv_pages.h`)
//! with copy-on-write prefix page sharing (`Seg.share`) and fixed device base pointers.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
const kv_pool_mod = @import("afd_kv_owner").kv_pool;
const kv_paged = @import("afd_common").kv_paged;

/// Default tokens per KV page (matches `kernels/metal/core/kv_pages.h` `TF_PAGE_TOKENS = 256`).
pub const default_page_tokens: u32 = 256;

/// Intra-page byte offsets for one `indexed_attention` layer inside a single physical KV page.
pub const PagedLayerOffsets = struct {
    valid: bool = false,
    key_off: usize = 0,
    value_off: usize = 0,
    index_off: usize = 0,
    pooled_off: usize = 0,
    key_bytes: usize = 0,
    value_bytes: usize = 0,
    index_bytes: usize = 0,
    pooled_bytes: usize = 0,
};

/// Checked layout of one physical KV page across all `indexed_attention` layers of a Qwen4 model.
/// All regions inside a page are 256-byte aligned so CUDA/Metal vectorized loads stay aligned.
pub const PagedKvLayout = struct {
    layers: [cfg.max_layers]PagedLayerOffsets = @splat(.{}),
    indexed_count: usize = 0,
    page_tokens: u32 = default_page_tokens,
    ratio: usize = 4,
    pooled_per_page: usize = 64,
    page_bytes: usize = 0,
    key_row_bytes: usize = 0,
    index_row_bytes: usize = 0,

    fn align256(n: usize) !usize {
        return (try std.math.add(usize, n, 255)) & ~@as(usize, 255);
    }

    pub fn of(c: *const cfg.Config) !PagedKvLayout {
        if (c.index_ratio == 0 or default_page_tokens % c.index_ratio != 0) return error.UnsupportedPagedIndexRatio;
        const pt_usize: usize = default_page_tokens;
        const pt: u32 = @intCast(pt_usize);
        const pooled_per_page = pt_usize / c.index_ratio;
        const key_row_bytes = try std.math.mul(usize, try std.math.mul(usize, c.kv_heads, c.head_dim), 2);
        const index_row_bytes = try std.math.mul(usize, c.index_dim, 2);

        var out: PagedKvLayout = .{
            .page_tokens = pt,
            .ratio = c.index_ratio,
            .pooled_per_page = pooled_per_page,
            .key_row_bytes = key_row_bytes,
            .index_row_bytes = index_row_bytes,
        };
        var cursor: usize = 0;
        for (0..c.layers) |i| {
            if (c.kinds[i] != .indexed_attention) continue;
            const k_bytes = try std.math.mul(usize, pt_usize, key_row_bytes);
            const i_bytes = try std.math.mul(usize, pt_usize, index_row_bytes);
            const p_bytes = try std.math.mul(usize, pooled_per_page, index_row_bytes);
            const k_off = try align256(cursor);
            cursor = try std.math.add(usize, k_off, k_bytes);
            const v_off = try align256(cursor);
            cursor = try std.math.add(usize, v_off, k_bytes);
            const idx_off = try align256(cursor);
            cursor = try std.math.add(usize, idx_off, i_bytes);
            const pool_off = try align256(cursor);
            cursor = try std.math.add(usize, pool_off, p_bytes);
            out.layers[i] = .{
                .valid = true,
                .key_off = k_off,
                .value_off = v_off,
                .index_off = idx_off,
                .pooled_off = pool_off,
                .key_bytes = k_bytes,
                .value_bytes = k_bytes,
                .index_bytes = i_bytes,
                .pooled_bytes = p_bytes,
            };
            out.indexed_count += 1;
        }
        out.page_bytes = if (cursor > 0) try align256(cursor) else 0;
        return out;
    }

    pub fn pagesFor(self: PagedKvLayout, tokens: usize) usize {
        if (tokens == 0) return 0;
        const pt: usize = self.page_tokens;
        return (tokens + pt - 1) / pt;
    }

    pub fn tokenBytes(self: PagedKvLayout) u64 {
        return if (self.page_tokens == 0) 0 else @as(u64, self.page_bytes) / self.page_tokens;
    }
};

/// Backend adapter connecting Qwen4's storage backend `B` (CUDA, Metal, or host test mock)
/// to `afd_common.kv_paged.SharedPool`.
pub fn PoolBackend(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const Buffer = B.Buffer;
        inner: *B,

        pub fn allocate(self: *Self, bytes: usize) !Buffer {
            return self.inner.allocate(bytes);
        }

        pub fn release(self: *Self, buf: Buffer) void {
            self.inner.release(buf);
        }

        pub fn copy(self: *Self, dst: Buffer, dst_off: usize, src: Buffer, src_off: usize, bytes: usize) !void {
            try self.inner.copy(dst, dst_off, src, src_off, bytes);
        }

        /// The same history can be materialized by one-row decode, a draft
        /// window or a bulk prefill. Those reductions need not round alike.
        /// State.keep drains Metal writers before sharing a completed page.
        pub fn canRemapPage(self: *Self, backing: Buffer, current: usize, canonical: usize, len: usize) !bool {
            if (comptime @hasDecl(Buffer, "contents")) {
                const data = backing.contents();
                return std.mem.eql(u8, data[current..][0..len], data[canonical..][0..len]);
            }
            if (comptime @hasDecl(B, "equalKvPages")) {
                return self.inner.equalKvPages(backing, current, canonical, len);
            }
            // An opaque allocation without a comparison primitive keeps its
            // own page. Snapshots still retain full pages by identity.
            return false;
        }

        pub fn writeTable(self: *Self, table_buf: Buffer, entry_offset: usize, ids: []const u32) !void {
            if (ids.len == 0) return;
            const byte_off = entry_offset * @sizeOf(u32);
            const raw = std.mem.sliceAsBytes(ids);
            if (comptime @hasDecl(Buffer, "contents")) {
                // Apple Silicon unified shared buffer: direct CPU store, zero command encoder overhead.
                @memcpy(table_buf.contents()[byte_off .. byte_off + raw.len], raw);
            } else if (comptime @hasDecl(B, "write")) {
                // CUDA stream-ordered async H2D copy into fixed startup-allocated device table buffer.
                try self.inner.write(table_buf, byte_off, raw);
            } else {
                // Host slice test backend (`[]align(16) u8`).
                @memcpy(table_buf[byte_off .. byte_off + raw.len], raw);
            }
        }

        pub fn bufferId(buf: Buffer) u64 {
            if (comptime @typeInfo(Buffer) == .@"struct" and @hasField(Buffer, "ptr")) {
                return @intCast(buf.ptr);
            } else if (comptime @typeInfo(Buffer) == .@"struct" and @hasDecl(Buffer, "gpuAddress")) {
                return buf.gpuAddress();
            } else {
                return @intFromPtr(buf.ptr);
            }
        }
    };
}

/// Startup-allocated shared growing KV page pool for Qwen4 (CUDA & Metal).
/// Owns ONE backing KV arena buffer and ONE per-slot page-table buffer (both fixed pointers for life).
pub fn KvPool(comptime B: type) type {
    const PB = PoolBackend(B);
    const CorePool = kv_paged.SharedPool(kv_pool_mod, PB);
    return struct {
        const Self = @This();
        pub const Telemetry = kv_paged.Telemetry;
        pub const ExternalHolder = CorePool.ExternalHolder;
        a: std.mem.Allocator,
        pb: *PB,
        kv_layout: PagedKvLayout,
        core: *CorePool,

        pub fn init(
            a: std.mem.Allocator,
            backend: *B,
            c: *const cfg.Config,
            max_slots: usize,
            max_capacity: usize,
            total_pages: usize,
        ) !*Self {
            const kvl = try PagedKvLayout.of(c);
            if (kvl.indexed_count == 0 or kvl.page_bytes == 0) return error.NoIndexedAttentionLayers;
            const max_pages = kvl.pagesFor(max_capacity);
            const pb = try a.create(PB);
            errdefer a.destroy(pb);
            pb.* = .{ .inner = backend };

            const core = try CorePool.init(a, pb, .{
                .page_tokens = kvl.page_tokens,
                .page_bytes = kvl.page_bytes,
                .max_slots = max_slots,
                .max_pages_per_slot = max_pages,
                .total_pages = total_pages,
            });
            errdefer core.deinit();

            const self = try a.create(Self);
            self.* = .{ .a = a, .pb = pb, .kv_layout = kvl, .core = core };
            return self;
        }

        pub fn deinit(self: *Self) void {
            const a = self.a;
            self.core.deinit();
            a.destroy(self.pb);
            self.* = undefined;
            a.destroy(self);
        }

        pub fn backingBuffer(self: *const Self) B.Buffer {
            return self.core.backing;
        }

        pub fn tablesBuffer(self: *const Self) B.Buffer {
            return self.core.page_tables;
        }

        pub fn backingAddr(self: *const Self) u64 {
            return self.core.backing_addr;
        }

        pub fn tablesAddr(self: *const Self) u64 {
            return self.core.tables_addr;
        }

        pub fn slotTableByteOffset(self: *const Self, slot: usize) usize {
            return self.core.slotTableByteOffset(slot);
        }

        pub fn pageBytes(self: *const Self) usize {
            return self.kv_layout.page_bytes;
        }

        /// Inter-page stride in BF16 elements (for `tf_common::Pg.page`).
        pub fn pageElemStride(self: *const Self) usize {
            return self.kv_layout.page_bytes / 2;
        }

        pub fn pageTokens(self: *const Self) u32 {
            return self.kv_layout.page_tokens;
        }

        pub fn maxPagesPerSlot(self: *const Self) usize {
            return self.core.cfg.max_pages_per_slot;
        }

        pub fn layerOffsets(self: *const Self, layer: usize) PagedLayerOffsets {
            return self.kv_layout.layers[layer];
        }

        pub fn slotPageIds(self: *const Self, slot: usize) []const u32 {
            return self.core.slotPageIds(slot);
        }

        pub fn ensureCovered(self: *Self, slot: usize, target_tokens: usize) !void {
            try self.core.ensureCovered(slot, target_tokens);
        }

        pub fn ensureWritable(self: *Self, slot: usize, start_pos: usize, end_pos: usize) !void {
            try self.core.ensureWritableRange(slot, start_pos, end_pos);
        }

        pub fn adoptPrefix(self: *Self, slot: usize, tokens: []const u32) !usize {
            return self.core.adoptPrefix(slot, tokens);
        }

        pub fn shareCompleted(self: *Self, slot: usize, tokens: []const u32) !usize {
            return self.core.shareCompletedPages(slot, tokens);
        }

        pub fn trim(self: *Self, slot: usize, kept_tokens: usize) void {
            self.core.trimSlot(slot, kept_tokens);
        }

        pub fn releaseSlot(self: *Self, slot: usize) void {
            self.core.releaseSlot(slot);
        }

        pub fn retainPage(self: *Self, page_id: u32) void {
            self.core.pool.retain(page_id);
        }

        pub fn releasePage(self: *Self, page_id: u32) void {
            self.core.pool.release(page_id);
        }

        pub fn registerExternalHolder(self: *Self, node: *ExternalHolder) void {
            self.core.registerExternalHolder(node);
        }

        pub fn unregisterExternalHolder(self: *Self, node: *ExternalHolder) void {
            self.core.unregisterExternalHolder(node);
        }

        /// Adopt externally retained page IDs (e.g. from a prompt snapshot) at the head of `slot`.
        pub fn adoptRetainedPages(self: *Self, slot: usize, retained_ids: []const u32) !void {
            try self.core.adoptRetainedPages(slot, retained_ids);
        }

        pub fn assertFixedPointers(self: *const Self) void {
            self.core.assertFixedPointers();
        }

        pub fn telemetry(self: *const Self) Telemetry {
            return self.core.telemetry();
        }
    };
}

pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const KvPoolType = KvPool(B);
        pub const PagedBinding = struct {
            pool: *KvPoolType,
            slot: usize,
        };
        const use_ring = @hasDecl(B.Buffer, "contents");
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
        const Phase = enum { empty, ready, working, verified, poisoned };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        /// Byte offset inside `buffer` where the `(window + 2)` O(1) recurrent/conv/PLE frames begin.
        /// `0` when attention KV lives in the shared `KvPool`, or `layout.kv_bytes` in legacy contiguous mode.
        recurrent_offset: usize,
        /// Optional binding to the startup-allocated shared growing paged KV pool (D26 default).
        paged: ?PagedBinding = null,
        tokens: []u32,
        window: usize,
        bytes: usize,
        pos: usize = 0,
        base_pos: usize = 0,
        rows: usize = 0,
        cur_frame: usize = 0,
        row_base: usize = if (use_ring) 1 else 2,
        prefill_last_only: bool = false,
        phase: Phase = .empty,
        base_valid: bool = false,
        recorded: [cfg.max_layers]bool = @splat(false),

        /// Open a stream backed by the shared growing paged KV pool: allocates ONLY its O(1)
        /// recurrent/conv/PLE frames (`(window + 2) * state_bytes`), keeping attention KV in `pool`.
        pub fn openPaged(
            a: std.mem.Allocator,
            backend: *B,
            c: *const cfg.Config,
            pool: *KvPoolType,
            pool_slot: usize,
            capacity: usize,
            window: usize,
            budget: u64,
        ) !Self {
            if (window == 0 or window > 128) return error.Qwen4Window;
            const layout = try layout_.Layout.of(c, capacity);
            const n = @max(@as(usize, 16), try std.math.mul(usize, window + 2, layout.state_bytes));
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            return .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = try backend.allocate(n),
                .recurrent_offset = 0,
                .paged = .{ .pool = pool, .slot = pool_slot },
                .tokens = tokens,
                .window = window,
                .bytes = n,
            };
        }

        /// Legacy standalone/contiguous open (retained for unit tests without a shared pool).
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            const layout = try layout_.Layout.of(c, capacity);
            const n = try layout.deviceBytes(window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            return .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = try backend.allocate(n),
                .recurrent_offset = layout.kv_bytes,
                .paged = null,
                .tokens = tokens,
                .window = window,
                .bytes = n,
            };
        }

        pub fn isPaged(s: *const Self) bool {
            return s.paged != null;
        }

        pub fn kvBacking(s: *const Self) B.Buffer {
            return s.paged.?.pool.backingBuffer();
        }

        pub fn kvTableBuffer(s: *const Self) B.Buffer {
            return s.paged.?.pool.tablesBuffer();
        }

        pub fn kvTableByteOffset(s: *const Self) usize {
            const pb = s.paged.?;
            return pb.pool.slotTableByteOffset(pb.slot);
        }

        pub fn kvPageBytes(s: *const Self) usize {
            return s.paged.?.pool.pageBytes();
        }

        pub fn kvPageElemStride(s: *const Self) usize {
            return s.paged.?.pool.pageElemStride();
        }

        pub fn kvPageTokens(s: *const Self) u32 {
            return s.paged.?.pool.pageTokens();
        }

        pub fn kvMaxPages(s: *const Self) usize {
            return s.paged.?.pool.maxPagesPerSlot();
        }

        pub fn kvLayerOffsets(s: *const Self, layer: usize) PagedLayerOffsets {
            return s.paged.?.pool.layerOffsets(layer);
        }

        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }

        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            if (s.paged) |pb| pb.pool.releaseSlot(pb.slot);
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }

        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }

        pub fn reset(s: *Self) !void {
            s.poison();
            if (s.paged) |pb| pb.pool.releaseSlot(pb.slot);
            try s.backend.zero(s.buffer, 0, s.bytes);
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.cur_frame = 0;
            s.row_base = if (use_ring) 1 else 2;
            s.prefill_last_only = false;
            s.base_valid = false;
            s.phase = .ready;
        }

        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }

        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }

        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            if (slot > s.window + 1 or range.offset > s.layout.state_bytes or range.bytes > s.layout.state_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.recurrent_offset + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }

        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.cur_frame, range);
        }

        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(if (!use_ring or s.prefill_last_only) 1 else s.cur_frame, range);
        }

        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
            const slot = if (s.prefill_last_only) s.row_base else s.row_base + index;
            return s.frame(slot, range);
        }

        /// One layer's outputs occupy the same range in each complete kept frame, separated by the frame stride.
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            var out = try s.row(0, range);
            out.len = try std.math.add(usize, try std.math.mul(usize, s.rows - 1, s.layout.state_bytes), range.bytes);
            if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }

        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (s.paged != null) return error.Qwen4PagedKvRequiresPool;
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }

        pub fn canBegin(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > s.window or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }

        pub fn canBeginPrefill(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > @import("native_admission.zig").max_prefill_rows or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }

        pub fn begin(s: *Self, rows: usize) !void {
            try s.canBegin(rows);
            if (s.paged) |pb| {
                try pb.pool.ensureWritable(pb.slot, s.pos, s.pos + rows);
            }
            s.base_valid = false;
            s.poison();
            if (comptime use_ring) {
                // Zero-copy ring frame selection: `current()` is strictly read-only during decode/verify
                // forward passes, so any contiguous slice `[row_base .. row_base + rows)` disjoint from
                // `cur_frame` commits/aborts with 0 bytes copied! Only when `rows > (window + 1)/2` and
                // `cur_frame` sits in the middle of the ring do we relocate `cur_frame -> 0` once.
                if (s.cur_frame >= rows) {
                    s.row_base = 0;
                } else if (s.cur_frame + rows <= s.window + 1) {
                    s.row_base = s.cur_frame + 1;
                } else {
                    try s.backend.copy(s.buffer, s.recurrent_offset, s.buffer, s.recurrent_offset + s.cur_frame * s.layout.state_bytes, s.layout.state_bytes);
                    s.cur_frame = 0;
                    s.row_base = 1;
                }
            } else {
                // Fixed-frame mode for CUDA Graphs: keep `current()` at frame 0 and `row(i)` at frame `2 + i`
                // so captured CUDA Graph device pointers remain invariant across decode steps.
                try s.backend.copy(s.buffer, s.recurrent_offset + s.layout.state_bytes, s.buffer, s.recurrent_offset, s.layout.state_bytes);
                s.cur_frame = 0;
                s.row_base = 2;
            }
            s.base_pos = s.pos;
            s.rows = rows;
            s.prefill_last_only = false;
            s.base_valid = true;
            s.recorded = @splat(false);
            s.phase = .working;
        }

        pub fn beginPrefill(s: *Self, rows: usize) !void {
            try s.canBeginPrefill(rows);
            if (s.paged) |pb| {
                try pb.pool.ensureWritable(pb.slot, s.pos, s.pos + rows);
            }
            s.base_valid = false;
            s.poison();
            if (s.cur_frame != 0) {
                try s.backend.copy(s.buffer, s.recurrent_offset, s.buffer, s.recurrent_offset + s.cur_frame * s.layout.state_bytes, s.layout.state_bytes);
                s.cur_frame = 0;
            }
            try s.backend.copy(s.buffer, s.recurrent_offset + s.layout.state_bytes, s.buffer, s.recurrent_offset, s.layout.state_bytes);
            s.row_base = 2;
            s.base_pos = s.pos;
            s.rows = rows;
            s.prefill_last_only = true;
            s.base_valid = true;
            s.recorded = @splat(false);
            s.phase = .working;
        }

        pub fn admit(s: *const Self, rows: usize) !void {
            if (s.phase != .working or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }

        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (s.phase != .working or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
            s.recorded[layer] = true;
        }

        pub fn advanced(s: *Self, tokens: []const u32) !void {
            try s.admit(tokens.len);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if ((layer.conv.bytes != 0 or layer.ple.bytes != 0) and !s.recorded[i]) return error.Qwen4StateMissingRow;
            }
            for (tokens) |token| if (token >= s.c.vocab) return error.TokenOutOfRange;
            @memcpy(s.tokens[s.base_pos..][0..tokens.len], tokens);
            s.pos = s.base_pos + tokens.len;
            s.phase = .verified;
        }

        /// The shared lane verifier passes a prefix count; no discarded row's recurrent state is replayed or reused.
        pub fn keep(s: *Self, count: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            if (s.prefill_last_only and count != 0 and count != s.rows) return error.Qwen4StatePhase;
            if (comptime use_ring) {
                if (s.prefill_last_only) {
                    s.cur_frame = if (count == 0) 1 else s.row_base;
                } else if (count > 0) {
                    s.cur_frame = s.row_base + count - 1;
                }
            } else {
                const source = if (count == 0) @as(usize, 1) else if (s.prefill_last_only) @as(usize, 2) else count + 1;
                s.poison();
                try s.backend.copy(s.buffer, s.recurrent_offset, s.buffer, s.recurrent_offset + source * s.layout.state_bytes, s.layout.state_bytes);
                s.cur_frame = 0;
                s.row_base = 2;
            }
            s.pos = s.base_pos + count;
            if (s.paged) |pb| {
                // Metal publishes table entries through a CPU pointer. A duplicate
                // full page may be remapped to an older shared page below. Retire
                // its writer first, or it can write through the new mapping and
                // overwrite a snapshot. CUDA table copies are stream ordered.
                if (comptime use_ring) {
                    if (s.pos / pb.pool.kv_layout.page_tokens > pb.pool.core.slot_shared_pages[pb.slot]) {
                        s.backend.drain() catch |err| {
                            s.poison();
                            return err;
                        };
                    }
                }
                pb.pool.trim(pb.slot, s.pos);
                _ = try pb.pool.shareCompleted(pb.slot, s.history());
            }
            s.rows = 0;
            s.prefill_last_only = false;
            s.base_valid = false;
            s.phase = .ready;
        }

        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            if (comptime use_ring) {
                if (s.prefill_last_only) {
                    s.cur_frame = 1;
                }
            } else {
                s.poison();
                try s.backend.copy(s.buffer, s.recurrent_offset, s.buffer, s.recurrent_offset + s.layout.state_bytes, s.layout.state_bytes);
                s.cur_frame = 0;
                s.row_base = 2;
            }
            s.pos = s.base_pos;
            if (s.paged) |pb| pb.pool.trim(pb.slot, s.pos);
            s.rows = 0;
            s.prefill_last_only = false;
            s.base_valid = false;
            s.phase = .ready;
        }
    };
}
