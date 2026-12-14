// SPDX-License-Identifier: Apache-2.0
//! D26 Shared Growing Paged KV Pool + Zero-Copy Prefix Page Sharing (`Seg.share`) & Copy-on-Write.
//!
//! Wraps TensorFold's core `kv_pool.zig` (`Pool`, `Lease`, `Layout`, `Table`, `Reclaim`) directly
//! without duplicating pool accounting, enforcing all D26 invariants:
//!   1. Backing KV page arena and per-slot page-table device buffers are allocated ONCE at startup
//!      (fixed base pointers invariant across growth, eviction, prefix sharing, and stream reuse).
//!   2. Zero mid-pass device or host allocations (leases and prefix index pre-reserved at startup).
//!   3. Copy-on-write (`ensureWritableRange`) protects shared prefix pages (`holders > 1`) from
//!      in-place mutation.
//!   4. Reference-counted release + automatic LRU reclamation (`kv_pool.Reclaim`) of idle prefix pages.
//!   5. Live telemetry (`kv_pages_used`, `kv_pages_total`, `kv_prefix_shared_pages`) for `/afd_stats`.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Telemetry = struct {
    pages_used: u64 = 0,
    pages_total: u64 = 0,
    prefix_shared_pages: u64 = 0,
    leased_pages: u64 = 0,
    kept_pages: u64 = 0,
    free_pages: u64 = 0,
    mid_pass_allocs: u64 = 0,
    cow_copies: u64 = 0,
    prefix_hits: u64 = 0,
    evictions: u64 = 0,
};

/// Deterministic chained prefix hash for one full KV page of `page_tokens` token IDs.
/// Chaining `parent_hash` guarantees two streams only share page `i` if ALL tokens
/// `[0 .. (i + 1) * page_tokens)` match identically.
pub fn pagePrefixHash(parent_hash: u64, page_tokens: []const u32) u64 {
    var h = std.hash.Wyhash.init(parent_hash ^ 0x9e3779b97f4a7c15);
    h.update(std.mem.sliceAsBytes(page_tokens));
    const out = h.final();
    return if (out == 0) 1 else out;
}

/// Shared growing paged KV pool parameterized over TensorFold's `kv_pool` module and storage backend `B`.
///
/// Required backend `B` interface:
/// - `pub const Buffer`: device or host buffer handle
/// - `pub fn allocate(b: *B, bytes: usize) anyerror!B.Buffer`
/// - `pub fn release(b: *B, buf: B.Buffer) void`
/// - `pub fn copy(b: *B, dst: B.Buffer, dst_off: usize, src: B.Buffer, src_off: usize, bytes: usize) anyerror!void`
/// - `pub fn writeTable(b: *B, table_buf: B.Buffer, entry_offset: usize, ids: []const u32) anyerror!void`
/// - `pub fn bufferId(buf: B.Buffer) u64` (returns stable base pointer / GPU address for invariance checks)
pub fn SharedPool(comptime kv: type, comptime B: type) type {
    return struct {
        const Self = @This();

        pub const PrefixEntry = struct {
            hash: u64 = 0,
            page_id: u32 = 0,
            lru_tick: u64 = 0,
            active: bool = false,
        };

        /// Intrusive zero-allocation FIFO node for external retained-page holders (e.g. prompt snapshots).
        /// When the pool exhausts free + idle prefix pages, oldest external holders are reclaimed cleanly.
        pub const ExternalHolder = struct {
            ctx: *anyopaque,
            reclaim: *const fn (*anyopaque) void,
            prev: ?*ExternalHolder = null,
            next: ?*ExternalHolder = null,
            linked: bool = false,
        };

        pub const Config = struct {
            page_tokens: u32,
            page_bytes: u64,
            max_slots: usize,
            max_pages_per_slot: usize,
            total_pages: usize,
        };

        gpa: Allocator,
        backend: *B,
        cfg: Config,
        pool: kv.Pool,
        backing: B.Buffer,
        backing_addr: u64,
        page_tables: B.Buffer,
        tables_addr: u64,
        host_tables: []u32,
        leases: []kv.Lease,
        /// Per-slot count of leading full pages already deduplicated/registered with `prefix_entries`.
        slot_shared_pages: []usize,
        /// Per-slot running prefix hash at `slot_shared_pages[slot]` boundary.
        slot_prefix_hash: []u64,
        /// Fixed-size prefix page registry (one slot per physical page_id -> zero mid-pass allocs!).
        prefix_by_page: []PrefixEntry,
        /// Hash -> page_id map pre-reserved to `total_pages` at startup (zero mid-pass allocs!).
        prefix_map: std.AutoHashMapUnmanaged(u64, u32) = .empty,
        /// Reusable scratch buffer for prefix adoption (sized `max_pages_per_slot` at startup).
        adopt_scratch: []u32,
        /// Intrusive FIFO list of external retained-page holders (oldest at head, newest at tail).
        ext_head: ?*ExternalHolder = null,
        ext_tail: ?*ExternalHolder = null,
        lru_clock: u64 = 0,
        mid_pass_allocs: u64 = 0,
        cow_copies: u64 = 0,
        prefix_hits: u64 = 0,
        evictions: u64 = 0,

        const TableCtx = struct {
            self: *Self,
            slot: usize,
        };

        pub fn init(gpa: Allocator, backend: *B, c: Config) !*Self {
            if (c.page_tokens == 0 or c.page_bytes == 0 or c.max_slots == 0 or c.max_pages_per_slot == 0 or c.total_pages == 0) {
                return error.InvalidKvPoolConfig;
            }
            const backing_bytes = try std.math.mul(usize, c.total_pages, @intCast(c.page_bytes));
            const total_table_entries = try std.math.mul(usize, c.max_slots, c.max_pages_per_slot);
            const table_bytes = try std.math.mul(usize, total_table_entries, @sizeOf(u32));

            const self = try gpa.create(Self);
            errdefer gpa.destroy(self);

            var pool = try kv.Pool.init(gpa, c.total_pages, c.page_bytes);
            errdefer pool.deinit();

            const backing = try backend.allocate(backing_bytes);
            errdefer backend.release(backing);

            const page_tables = try backend.allocate(table_bytes);
            errdefer backend.release(page_tables);

            const host_tables = try gpa.alloc(u32, total_table_entries);
            errdefer gpa.free(host_tables);
            @memset(host_tables, 0);

            const leases = try gpa.alloc(kv.Lease, c.max_slots);
            errdefer gpa.free(leases);
            @memset(leases, .{});
            var reserved_leases: usize = 0;
            errdefer for (leases[0..reserved_leases]) |*l| l.ids.deinit(gpa);
            for (leases) |*l| {
                try l.ids.ensureTotalCapacity(gpa, c.max_pages_per_slot);
                reserved_leases += 1;
            }

            const slot_shared_pages = try gpa.alloc(usize, c.max_slots);
            errdefer gpa.free(slot_shared_pages);
            @memset(slot_shared_pages, 0);

            const slot_prefix_hash = try gpa.alloc(u64, c.max_slots);
            errdefer gpa.free(slot_prefix_hash);
            @memset(slot_prefix_hash, 0);

            const prefix_by_page = try gpa.alloc(PrefixEntry, c.total_pages);
            errdefer gpa.free(prefix_by_page);
            @memset(prefix_by_page, .{});

            var prefix_map: std.AutoHashMapUnmanaged(u64, u32) = .empty;
            errdefer prefix_map.deinit(gpa);
            // Pre-reserve enough capacity so inserting up to `total_pages` entries never allocates mid-pass.
            try prefix_map.ensureTotalCapacity(gpa, @intCast(c.total_pages));

            const adopt_scratch = try gpa.alloc(u32, c.max_pages_per_slot);
            errdefer gpa.free(adopt_scratch);

            self.* = .{
                .gpa = gpa,
                .backend = backend,
                .cfg = c,
                .pool = pool,
                .backing = backing,
                .backing_addr = B.bufferId(backing),
                .page_tables = page_tables,
                .tables_addr = B.bufferId(page_tables),
                .host_tables = host_tables,
                .leases = leases,
                .slot_shared_pages = slot_shared_pages,
                .slot_prefix_hash = slot_prefix_hash,
                .prefix_by_page = prefix_by_page,
                .prefix_map = prefix_map,
                .adopt_scratch = adopt_scratch,
            };
            // Join our LRU prefix-page evictor onto TensorFold's core kv_pool.Pool reclaim chain.
            try self.pool.joinReclaim(.{ .ctx = self, .call = reclaimCallback });
            return self;
        }

        pub fn deinit(self: *Self) void {
            self.pool.leaveReclaim(self);
            // Release all prefix-retained holds first.
            for (self.prefix_by_page) |*e| {
                if (e.active) {
                    e.active = false;
                    self.pool.release(e.page_id);
                }
            }
            for (self.leases) |*l| self.pool.finish(l);
            self.gpa.free(self.adopt_scratch);
            self.prefix_map.deinit(self.gpa);
            self.gpa.free(self.prefix_by_page);
            self.gpa.free(self.slot_prefix_hash);
            self.gpa.free(self.slot_shared_pages);
            self.gpa.free(self.leases);
            self.gpa.free(self.host_tables);
            self.backend.release(self.page_tables);
            self.backend.release(self.backing);
            self.pool.deinit();
            const gpa = self.gpa;
            self.* = undefined;
            gpa.destroy(self);
        }

        /// Invariant guard: backing pool and page-table device pointers NEVER move after startup,
        /// and zero mid-pass device allocations occur (required for H4 CUDA segment graph capture).
        pub fn assertFixedPointers(self: *const Self) void {
            std.debug.assert(B.bufferId(self.backing) == self.backing_addr);
            std.debug.assert(B.bufferId(self.page_tables) == self.tables_addr);
            std.debug.assert(self.mid_pass_allocs == 0);
        }

        /// Fixed byte offset of slot `slot`'s page-table row inside `self.page_tables`.
        pub fn slotTableByteOffset(self: *const Self, slot: usize) usize {
            std.debug.assert(slot < self.cfg.max_slots);
            return slot * self.cfg.max_pages_per_slot * @sizeOf(u32);
        }

        /// Fixed entry index of slot `slot`'s page-table row inside `self.page_tables`.
        pub fn slotTableEntryOffset(self: *const Self, slot: usize) usize {
            std.debug.assert(slot < self.cfg.max_slots);
            return slot * self.cfg.max_pages_per_slot;
        }

        /// Host mirror of slot `slot`'s currently mapped physical page IDs.
        pub fn slotPageIds(self: *const Self, slot: usize) []const u32 {
            return self.leases[slot].ids.items;
        }

        /// Number of pages required to cover `tokens` positions.
        pub fn pagesForTokens(self: *const Self, tokens: usize) usize {
            if (tokens == 0) return 0;
            const pt: usize = self.cfg.page_tokens;
            return (tokens + pt - 1) / pt;
        }

        /// Physical byte offset of `page_id` inside `self.backing`.
        pub fn pageByteOffset(self: *const Self, page_id: u32) usize {
            return @as(usize, page_id) * @as(usize, @intCast(self.cfg.page_bytes));
        }

        fn writeTableFn(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const tc: *TableCtx = @ptrCast(@alignCast(ctx));
            const self = tc.self;
            if (ids.len > self.cfg.max_pages_per_slot) return error.PastPageTable;
            if (from >= ids.len) return;
            const base = self.slotTableEntryOffset(tc.slot);
            @memcpy(self.host_tables[base + from .. base + ids.len], ids[from..]);
            try self.backend.writeTable(self.page_tables, base + from, ids[from..]);
        }

        pub fn registerExternalHolder(self: *Self, node: *ExternalHolder) void {
            if (node.linked) return;
            node.prev = self.ext_tail;
            node.next = null;
            if (self.ext_tail) |t| {
                t.next = node;
            } else {
                self.ext_head = node;
            }
            self.ext_tail = node;
            node.linked = true;
        }

        pub fn unregisterExternalHolder(self: *Self, node: *ExternalHolder) void {
            if (!node.linked) return;
            if (node.prev) |p| {
                p.next = node.next;
            } else {
                self.ext_head = node.next;
            }
            if (node.next) |n| {
                n.prev = node.prev;
            } else {
                self.ext_tail = node.prev;
            }
            node.prev = null;
            node.next = null;
            node.linked = false;
        }

        /// Reclaim idle prefix-cached pages (`refs == 1 and leased == 0`) in LRU order until `need`
        /// pages are available in `pool`, then reclaim oldest external holders (snapshots) if still short.
        fn reclaimIdlePages(self: *Self, need: usize) usize {
            var freed: usize = 0;
            while (self.pool.available() < need) {
                var victim_idx: ?usize = null;
                var oldest_tick: u64 = std.math.maxInt(u64);
                for (self.prefix_by_page, 0..) |e, idx| {
                    if (!e.active) continue;
                    // Only evict idle pages held exclusively by the prefix cache (no active lease).
                    if (self.pool.refs[e.page_id] == 1 and self.pool.leased[e.page_id] == 0) {
                        if (e.lru_tick < oldest_tick) {
                            oldest_tick = e.lru_tick;
                            victim_idx = idx;
                        }
                    }
                }
                if (victim_idx) |vi| {
                    const entry = &self.prefix_by_page[vi];
                    _ = self.prefix_map.remove(entry.hash);
                    const pid = entry.page_id;
                    entry.* = .{};
                    self.pool.release(pid);
                    self.evictions += 1;
                    freed += 1;
                    continue;
                }
                // Prefix cache had no evictable idle pages left: reclaim oldest external holder (snapshot).
                const ext = self.ext_head orelse break;
                const before_avail = self.pool.available();
                self.unregisterExternalHolder(ext);
                ext.reclaim(ext.ctx);
                const after_avail = self.pool.available();
                if (after_avail > before_avail) {
                    const delta = after_avail - before_avail;
                    self.evictions += delta;
                    freed += delta;
                }
            }
            return freed;
        }

        /// Reclaim callback invoked automatically by `kv_pool.Pool.promise` when free pages are exhausted.
        /// Matches `kv_pool.Reclaim.call`: returns `true` iff at least `need` pages are now available.
        fn reclaimCallback(ctx: *anyopaque, need: usize) bool {
            const self: *Self = @ptrCast(@alignCast(ctx));
            _ = self.reclaimIdlePages(need);
            return self.pool.available() >= need;
        }

        /// Grow slot `slot`'s page table to cover `target_tokens` rows.
        /// Allocates only the delta pages from the shared pool (triggering LRU prefix eviction if needed)
        /// and uploads only the newly added integer page IDs into the fixed `page_tables` buffer.
        pub fn ensureCovered(self: *Self, slot: usize, target_tokens: usize) !void {
            if (slot >= self.cfg.max_slots) return error.InvalidKvSlot;
            const need_pages = self.pagesForTokens(target_tokens);
            if (need_pages > self.cfg.max_pages_per_slot) return error.PastPageTable;
            const lease = &self.leases[slot];
            if (lease.ids.items.len < need_pages) {
                const missing = need_pages - lease.ids.items.len;
                if (lease.promised < missing) {
                    try self.pool.promise(lease, missing - lease.promised);
                }
                var tc: TableCtx = .{ .self = self, .slot = slot };
                try self.pool.cover(lease, need_pages, .{ .ctx = &tc, .write = writeTableFn });
            }
            self.assertFixedPointers();
        }

        /// Ensure slot `slot` holds private, writable pages for writing token range `[start_pos, end_pos)`.
        /// Any mapped page in that range with `holders(id) > 1` (shared prefix page) is Copy-on-Written
        /// into a fresh private page BEFORE returning, preserving bit-exact isolation for all other readers.
        pub fn ensureWritableRange(self: *Self, slot: usize, start_pos: usize, end_pos: usize) !void {
            if (end_pos <= start_pos) return;
            try self.ensureCovered(slot, end_pos);
            const pt: usize = self.cfg.page_tokens;
            const first_page = start_pos / pt;
            const last_page = (end_pos - 1) / pt;
            const lease = &self.leases[slot];
            for (first_page..last_page + 1) |pi| {
                const old_id = lease.ids.items[pi];
                if (self.pool.holders(old_id) > 1) {
                    try self.cowPage(slot, pi);
                }
            }
            if (self.slot_shared_pages[slot] > first_page) {
                self.slot_shared_pages[slot] = first_page;
                // Always invalidate cached running hash on rollback so `shareCompletedPages`
                // reconstructs the exact prefix chain up to `first_page`.
                self.slot_prefix_hash[slot] = 0;
            }
            self.assertFixedPointers();
        }

        /// Copy-on-Write page `page_idx` of `slot` into a fresh private page.
        pub fn cowPage(self: *Self, slot: usize, page_idx: usize) !void {
            const lease = &self.leases[slot];
            if (page_idx >= lease.ids.items.len) return error.PastPageTable;
            const old_id = lease.ids.items[page_idx];
            if (self.pool.holders(old_id) <= 1) return;

            if (lease.promised == 0) {
                try self.pool.promise(lease, 1);
            }
            // Note: `lease.ids` was pre-reserved to `max_pages_per_slot`; if the lease is currently
            // at full `max_pages_per_slot`, temporarily free the last slot or take directly from pool.
            // To guarantee ZERO host reallocation even when `lease.ids.len == max_pages_per_slot`,
            // take via `hold` on 1 page and transfer ownership cleanly, OR pop+swap if at capacity.
            const new_id: u32 = blk: {
                if (lease.ids.items.len < lease.ids.capacity) {
                    const id = try self.pool.take(lease);
                    _ = lease.ids.pop();
                    break :blk id;
                } else {
                    // Temporarily unpromise 1 and claim 1 via `hold`, then transition hold -> lease.
                    // Wait: we can swap `old_id` out first AFTER copying into a `hold` page!
                    var one: [1]u32 = undefined;
                    self.pool.unpromise(lease);
                    if (!self.pool.hold(&one)) return error.LaneMemory;
                    // `one[0]` has refs=1, leased=0; retain+share swaps it into `lease` and releases the temp hold.
                    const id = one[0];
                    errdefer self.pool.release(id);
                    try self.backend.copy(
                        self.backing,
                        self.pageByteOffset(id),
                        self.backing,
                        self.pageByteOffset(old_id),
                        @intCast(self.cfg.page_bytes),
                    );
                    const base = self.slotTableEntryOffset(slot);
                    try self.backend.writeTable(self.page_tables, base + page_idx, &.{id});
                    self.host_tables[base + page_idx] = id;
                    self.pool.share(lease, page_idx, id);
                    self.pool.release(id); // drop temporary non-lease hold -> refs=1, leased=1
                    self.cow_copies += 1;
                    self.assertFixedPointers();
                    return;
                }
            };
            errdefer self.pool.unlease(new_id);

            try self.backend.copy(
                self.backing,
                self.pageByteOffset(new_id),
                self.backing,
                self.pageByteOffset(old_id),
                @intCast(self.cfg.page_bytes),
            );
            const base = self.slotTableEntryOffset(slot);
            try self.backend.writeTable(self.page_tables, base + page_idx, &.{new_id});
            self.host_tables[base + page_idx] = new_id;
            lease.ids.items[page_idx] = new_id;
            self.pool.unlease(old_id);
            self.cow_copies += 1;
            self.assertFixedPointers();
        }

        /// Zero-copy prefix adoption (`Seg.share` on stream open):
        /// Matches the longest chain of full `page_tokens` pages in `tokens` against the shared
        /// prefix registry, adopts those page IDs directly into `slot`'s lease & device page table,
        /// and returns the number of adopted full pages (covering `adopted * page_tokens` tokens).
        pub fn adoptPrefix(self: *Self, slot: usize, tokens: []const u32) !usize {
            if (slot >= self.cfg.max_slots) return error.InvalidKvSlot;
            const lease = &self.leases[slot];
            if (lease.ids.items.len != 0) return error.SlotNotEmpty;

            const pt: usize = self.cfg.page_tokens;
            const full_pages = @min(tokens.len / pt, self.cfg.max_pages_per_slot);
            var h: u64 = 0;
            var matched: usize = 0;
            while (matched < full_pages) : (matched += 1) {
                const page_toks = tokens[matched * pt ..][0..pt];
                h = pagePrefixHash(h, page_toks);
                const pid = self.prefix_map.get(h) orelse break;
                const entry = &self.prefix_by_page[pid];
                if (!entry.active or entry.hash != h) break;
                self.lru_clock += 1;
                entry.lru_tick = self.lru_clock;
                self.pool.retain(pid);
                self.adopt_scratch[matched] = pid;
            }
            if (matched == 0) return 0;

            const adopted = self.adopt_scratch[0..matched];
            var adopted_into_lease = false;
            errdefer {
                if (adopted_into_lease) {
                    self.releaseSlot(slot);
                } else {
                    for (adopted) |pid| self.pool.release(pid);
                }
            }
            try self.pool.adopt(lease, adopted);
            adopted_into_lease = true;
            const base = self.slotTableEntryOffset(slot);
            try self.backend.writeTable(self.page_tables, base, adopted);
            @memcpy(self.host_tables[base .. base + matched], adopted);
            self.slot_shared_pages[slot] = matched;
            self.slot_prefix_hash[slot] = h;
            self.prefix_hits += matched;
            self.assertFixedPointers();
            return matched;
        }

        /// Register/deduplicate all newly completed full pages of `slot` into the shared prefix registry.
        /// If another stream already holds an identical prefix page, swaps `slot`'s page table entry to
        /// the canonical shared page (`kv_pool.Pool.share` / `Seg.share`) and frees the duplicate page.
        pub fn shareCompletedPages(self: *Self, slot: usize, tokens: []const u32) !usize {
            if (slot >= self.cfg.max_slots) return error.InvalidKvSlot;
            const pt: usize = self.cfg.page_tokens;
            const lease = &self.leases[slot];
            const full_pages = @min(tokens.len / pt, lease.ids.items.len);
            if (full_pages <= self.slot_shared_pages[slot]) return 0;

            // Reconstruct prefix hash up to `slot_shared_pages[slot]` if invalidated by rollback/CoW.
            var h: u64 = self.slot_prefix_hash[slot];
            if (self.slot_shared_pages[slot] > 0 and h == 0) {
                for (0..self.slot_shared_pages[slot]) |pi| {
                    h = pagePrefixHash(h, tokens[pi * pt ..][0..pt]);
                }
            }

            var newly_shared: usize = 0;
            var pi: usize = self.slot_shared_pages[slot];
            while (pi < full_pages) : (pi += 1) {
                h = pagePrefixHash(h, tokens[pi * pt ..][0..pt]);
                const cur_id = lease.ids.items[pi];
                if (self.prefix_map.get(h)) |canon_id| {
                    // An equal token prefix only identifies a candidate. A backend
                    // may veto replacement when KV bytes differ. Its private page
                    // stays leased and can still be retained by an exact snapshot.
                    if (comptime @hasDecl(B, "canRemapPage")) {
                        if (cur_id != canon_id and !try self.backend.canRemapPage(
                            self.backing,
                            self.pageByteOffset(cur_id),
                            self.pageByteOffset(canon_id),
                            @intCast(self.cfg.page_bytes),
                        )) continue;
                    }
                    self.lru_clock += 1;
                    self.prefix_by_page[canon_id].lru_tick = self.lru_clock;
                    if (cur_id != canon_id) {
                        const base = self.slotTableEntryOffset(slot);
                        self.host_tables[base + pi] = canon_id;
                        try self.backend.writeTable(self.page_tables, base + pi, &.{canon_id});
                        self.pool.share(lease, pi, canon_id);
                        self.prefix_hits += 1;
                    }
                    newly_shared += 1;
                } else if (!self.prefix_by_page[cur_id].active) {
                    // Retain this page in the shared prefix registry (zero copy, zero allocation!).
                    self.pool.retain(cur_id);
                    self.lru_clock += 1;
                    self.prefix_by_page[cur_id] = .{
                        .hash = h,
                        .page_id = cur_id,
                        .lru_tick = self.lru_clock,
                        .active = true,
                    };
                    self.prefix_map.putAssumeCapacity(h, cur_id);
                    newly_shared += 1;
                }
            }
            self.slot_shared_pages[slot] = full_pages;
            self.slot_prefix_hash[slot] = h;
            self.assertFixedPointers();
            return newly_shared;
        }

        /// Trim pages beyond `kept_tokens` (e.g., after speculative verify rejection) and return
        /// excess promised pages back to the shared pool so other streams can use them immediately.
        pub fn trimSlot(self: *Self, slot: usize, kept_tokens: usize) void {
            if (slot >= self.cfg.max_slots) return;
            const keep_pages = self.pagesForTokens(kept_tokens);
            const lease = &self.leases[slot];
            if (lease.ids.items.len > keep_pages) {
                self.pool.trim(lease, keep_pages);
            }
            self.pool.unpromise(lease);
            if (self.slot_shared_pages[slot] > keep_pages) {
                self.slot_shared_pages[slot] = keep_pages;
                self.slot_prefix_hash[slot] = 0;
            }
        }

        /// Release all pages leased by `slot` (reference-counted: private pages return immediately
        /// to the free stack; shared prefix pages decrement refcount without disturbing other readers).
        /// Retains the pre-reserved `lease.ids` slice capacity so subsequent reuse allocates 0 bytes.
        pub fn releaseSlot(self: *Self, slot: usize) void {
            if (slot >= self.cfg.max_slots) return;
            const lease = &self.leases[slot];
            self.pool.enter();
            defer self.pool.leave();
            self.pool.unpromise(lease);
            for (lease.ids.items) |id| {
                if (id != kv.retirement.none) self.pool.unlease(id);
            }
            lease.ids.clearRetainingCapacity();
            self.slot_shared_pages[slot] = 0;
            self.slot_prefix_hash[slot] = 0;
        }

        /// Increment reference count on an active physical page (e.g. for zero-copy prompt snapshots).
        pub fn retainPage(self: *Self, page_id: u32) void {
            self.pool.retain(page_id);
        }

        /// Decrement reference count on an externally retained physical page.
        pub fn releasePage(self: *Self, page_id: u32) void {
            self.pool.release(page_id);
        }

        /// Adopt externally retained page IDs (e.g. from a warm snapshot) at the head of `slot`
        /// with zero KV copies and zero mid-pass allocations.
        pub fn adoptRetainedPages(self: *Self, slot: usize, retained_ids: []const u32) !void {
            if (slot >= self.cfg.max_slots) return error.InvalidKvSlot;
            if (retained_ids.len > self.cfg.max_pages_per_slot) return error.PastPageTable;
            self.releaseSlot(slot);
            if (retained_ids.len == 0) return;
            for (retained_ids) |pid| self.pool.retain(pid);
            var adopted_into_lease = false;
            errdefer {
                if (adopted_into_lease) {
                    self.releaseSlot(slot);
                } else {
                    for (retained_ids) |pid| self.pool.release(pid);
                }
            }
            try self.pool.adopt(&self.leases[slot], retained_ids);
            adopted_into_lease = true;
            const base = self.slotTableEntryOffset(slot);
            try self.backend.writeTable(self.page_tables, base, retained_ids);
            @memcpy(self.host_tables[base .. base + retained_ids.len], retained_ids);
            self.slot_shared_pages[slot] = retained_ids.len;
            self.slot_prefix_hash[slot] = 0;
            self.assertFixedPointers();
        }

        /// Evict all idle prefix-cached pages (useful for clean shutdown or explicit cache flush).
        pub fn flushIdlePrefixPages(self: *Self) usize {
            return self.reclaimIdlePages(self.cfg.total_pages);
        }

        /// Live pool telemetry for `/afd_stats`.
        pub fn telemetry(self: *const Self) Telemetry {
            const c = self.pool.census();
            var shared: u64 = 0;
            for (self.pool.refs, self.pool.leased) |r, l| {
                // Count pages shared across >=2 streams OR retained in the prefix-share cache.
                if (r > 1 or r > l) shared += 1;
            }
            return .{
                .pages_used = @intCast(c.total - c.free),
                .pages_total = @intCast(c.total),
                .prefix_shared_pages = shared,
                .leased_pages = @intCast(c.leased),
                .kept_pages = @intCast(c.kept),
                .free_pages = @intCast(c.free),
                .mid_pass_allocs = self.mid_pass_allocs,
                .cow_copies = self.cow_copies,
                .prefix_hits = self.prefix_hits,
                .evictions = self.evictions,
            };
        }
    };
}
