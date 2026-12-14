// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! The native forward owner borrows one backend; the shared lane core decides scheduling and accepted prefixes.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const graph = @import("graph.zig");
pub fn Engine(comptime G: type) type {
    const B = G.Storage;
    const Placed = @import("device_weights.zig").Placed(B);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const State = @import("state.zig").State(B);
    const Batch = @import("batch_state.zig").Batch(State);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const Gpu = G;
        pub const HasMtp = @hasDecl(G, "MtpType");
        pub const MtpType = if (HasMtp) G.MtpType else struct {
            pub const Slot = void;
        };
        pub const HasDFlash2 = @hasDecl(G, "DFlash2Type");
        pub const DFlash2Type = if (HasDFlash2) G.DFlash2Type else struct {
            pub const Slot = void;
            pub const BatchItem = void;
        };
        pub const Segment = Batch.Segment;
        pub const Tensor = Scratch.Tensor;
        pub const Slot = struct { state: State, last: B.Buffer, mtp: ?MtpType.Slot = null, dflash2: ?DFlash2Type.Slot = null, leased: bool = false, has_logits: bool = false };
        const Stage = enum { empty, text, config, reader, weights, model, gpu, scratch, kv_pool, slots };
        a: std.mem.Allocator,
        backend: *B,
        o: admission.Options,
        stage: Stage = .empty,
        config_text: []u8 = undefined,
        c: cfg.Config = undefined,
        reader: @import("reader.zig").Reader = undefined,
        weights: Placed = undefined,
        model: Model = undefined,
        gpu: G = undefined,
        mtp: ?MtpType = null,
        dflash2: ?DFlash2Type = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        scratch: Scratch = undefined,
        kv_pool: ?*State.KvPoolType = null,
        plan: admission.Plan = undefined,
        slots: []Slot = undefined,
        created: usize = 0,
        failed: std.atomic.Value(bool) = .init(false),

        pub fn syncKvTelemetry(e: *const Self) void {
            if (e.kv_pool) |kp| {
                const t = kp.telemetry();
                @import("cuda_afd.zig").global_stats.setKvPoolStats(t.pages_used, t.pages_total, t.prefix_shared_pages);
            }
        }
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, b: *B, o: admission.Options, p: *cfg.Problem, loader: anytype) !*Self {
            // A supplied backend may not transfer pending work into a new engine's cold teardown path.
            try b.drain();
            const e = try a.create(Self);
            e.* = .{ .a = a, .backend = b, .o = o };
            errdefer {
                e.drop();
                a.destroy(e);
            }
            const path = try std.fs.path.join(a, &.{ dir, "config.json" });
            defer a.free(path);
            e.config_text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            e.stage = .text;
            if (o.config_digest) |expected| {
                var actual: [32]u8 = undefined;
                std.crypto.hash.sha2.Sha256.hash(e.config_text, &actual, .{});
                if (!std.mem.eql(u8, &expected, &actual)) return p.reject("config.json changed during admission");
            }
            e.c = try cfg.parse(a, e.config_text, p);
            e.stage = .config;
            _ = try admission.check(&e.c, G.kind, p);
            e.reader = try @import("reader.zig").Reader.open(a, io, dir, &e.c, p);
            e.stage = .reader;
            const base_bytes = try Placed.measure(a, &e.reader, &e.c, p);
            const moe_bytes = @import("cuda_moe_afd.zig").totalLocalExpertBytes(&e.c);
            const raw_weights = try std.math.add(u64, base_bytes, moe_bytes);
            const drafter_dir = o.drafter orelse @import("cuda_dflash2.zig").envDrafterPath();
            var load_dflash2 = false;
            var load_mtp = false;
            if (drafter_dir != null) {
                if (comptime !HasDFlash2) {
                    std.log.err("qwen4_dflash2: explicit --drafter/AFD_DRAFTER requested on backend without DFlash2 support", .{});
                    return error.Qwen4DrafterAdmissionFailed;
                } else if (!e.c.is_moe) {
                    std.log.err("qwen4_dflash2: explicit --drafter/AFD_DRAFTER requires a Qwen4-MoE checkpoint", .{});
                    return error.Qwen4DrafterAdmissionFailed;
                } else {
                    const df_extra = @import("cuda_dflash2.zig").totalExtraBytesFor(G.kind, o.streams);
                    if (admission.Plan.make(&e.c, G.kind, raw_weights + df_extra, o, p)) |df_plan| {
                        e.plan = df_plan;
                        load_dflash2 = true;
                    } else |_| {
                        std.log.err("qwen4_dflash2: explicit --drafter/AFD_DRAFTER does not fit (needs +{d:.2} GiB beyond current cap); failing closed", .{@as(f64, @floatFromInt(df_extra)) / 1073741824.0});
                        return error.Qwen4DrafterAdmissionFailed;
                    }
                }
            }
            if (!load_dflash2 and (comptime HasMtp)) {
                if (@import("cuda_mtp.zig").isAvailable(&e.reader, &e.c)) {
                    const mtp_extra = @import("cuda_mtp.zig").totalExtraBytes(&e.c, o.capacity, o.streams);
                    if (admission.Plan.make(&e.c, G.kind, raw_weights + mtp_extra, o, p)) |mtp_plan| {
                        e.plan = mtp_plan;
                        load_mtp = true;
                    } else |_| {
                        std.log.info("qwen4_mtp: skipping MTP-1 (needs +{d:.2} GiB VRAM beyond current cap)", .{@as(f64, @floatFromInt(mtp_extra)) / 1073741824.0});
                    }
                }
            }
            if (!load_dflash2 and !load_mtp) {
                e.plan = try admission.Plan.make(&e.c, G.kind, raw_weights, o, p);
            }
            std.log.info("qwen4_engine: admitted plan rows={d} scratch={d:.1} MiB aux={d:.1} MiB streams={d}", .{
                e.plan.rows,
                @as(f64, @floatFromInt(e.plan.scratch)) / 1048576.0,
                @as(f64, @floatFromInt(e.plan.auxiliary)) / 1048576.0,
                o.streams,
            });
            e.weights = try Placed.open(a, b, &e.reader, &e.c, e.plan.weights, p);
            e.stage = .weights;
            e.model = try Model.init(a, &e.weights, p);
            e.stage = .model;
            e.gpu = try loader.load(a, b, &e.c, p);
            e.stage = .gpu;
            if ((@hasDecl(G, "loadMoe") or @hasDecl(G, "loadMoeWithContract")) and e.c.is_moe) {
                if (comptime @hasDecl(G, "loadMoeWithContract"))
                    try e.gpu.loadMoeWithContract(a, io, dir, e.config_text, &e.reader)
                else
                    try e.gpu.loadMoe(a, &e.reader);
            }
            if (comptime HasDFlash2) {
                if (load_dflash2) {
                    e.dflash2 = try e.gpu.loadDFlash2(a, io, drafter_dir.?, &e.model, o.mtp_drafts);
                }
            }
            if (comptime HasMtp) {
                if (load_mtp) {
                    e.mtp = try e.gpu.loadMtp(a, &e.reader);
                }
            }
            if (G.kind == .cuda) {
                @import("load_cache.zig").release(&e.reader.checkpoint, &e.model);
                for (e.model.layers) |*layer| {
                    if (layer.ple) |*ple| {
                        if (ple.split) |*table| table.prepareLookups();
                    }
                }
            }
            e.scratch = try Scratch.open(b, e.plan.scratch, e.plan.scratch);
            e.stage = .scratch;
            // Build fused pack projections BEFORE allocating the greedy D26 KV page pool so
            // `--no-drafts`, MTP-1, and DFlash2 all share the exact same fused projection state
            // (preserving 1M-context ON == OFF bit-exact parity) without starving fused packs.
            var packed_bytes: u64 = 0;
            if (comptime @hasDecl(G, "prepareFusedPack")) {
                var draft_reserve: u64 = 0;
                if (comptime HasMtp) {
                    const mtp_mod = @import("cuda_mtp.zig");
                    if (!load_mtp and mtp_mod.hasWeights(&e.reader, &e.c)) {
                        const mtp_extra = mtp_mod.totalExtraBytes(&e.c, o.capacity, o.streams);
                        const loaded_extra: u64 = if (load_dflash2) @import("cuda_dflash2.zig").totalExtraBytesFor(G.kind, o.streams) else 0;
                        draft_reserve = mtp_extra -| loaded_extra;
                    }
                }
                e.gpu.prepareFusedPack(&e.model, draft_reserve);
                if (comptime @hasDecl(G, "packedProjBytes")) {
                    packed_bytes = e.gpu.packedProjBytes();
                }
            }
            // D26: Allocate ONE shared growing KV page pool + ONE fixed page-table buffer at startup.
            if (e.plan.kv_pool_pages > 0) {
                const page_b: u64 = @max(@as(u64, 1), @as(u64, e.plan.kv_page_bytes));
                const trim_pages: usize = @intCast((packed_bytes + page_b - 1) / page_b);
                const min_pages: usize = @max(@as(usize, 1), (o.capacity + e.plan.kv_page_tokens - 1) / e.plan.kv_page_tokens);
                const pool_pages: usize = if (e.plan.kv_pool_pages > trim_pages + min_pages)
                    e.plan.kv_pool_pages - trim_pages
                else
                    @max(@min(e.plan.kv_pool_pages, min_pages), e.plan.kv_pool_pages -| trim_pages);
                e.plan.kv_pool_pages = pool_pages;
                e.plan.kv_pool_bytes = @as(u64, pool_pages) * e.plan.kv_page_bytes;
                e.kv_pool = try State.KvPoolType.init(a, b, &e.c, o.streams, o.capacity, pool_pages);
                e.stage = .kv_pool;
                std.log.info("qwen4_kv_pool: startup pool pages={d} ({d} tok/page, {d:.2} GiB backing, {d:.1} KiB tables, {d} slots, fixed base pointers)", .{
                    e.plan.kv_pool_pages,
                    e.plan.kv_page_tokens,
                    @as(f64, @floatFromInt(e.plan.kv_pool_bytes)) / 1073741824.0,
                    @as(f64, @floatFromInt(e.plan.kv_table_bytes)) / 1024.0,
                    o.streams,
                });
                e.syncKvTelemetry();
            }
            e.slots = try a.alloc(Slot, o.streams);
            e.stage = .slots;
            for (e.slots, 0..) |*slot, slot_idx| {
                var state = if (e.kv_pool) |kp|
                    try State.openPaged(a, b, &e.c, kp, slot_idx, o.capacity, o.window, e.plan.state)
                else
                    try State.open(a, b, &e.c, o.capacity, o.window, e.plan.state);
                const last = b.allocate(e.plan.last_logits) catch |err| {
                    state.deinitDrained();
                    return err;
                };
                var mtp_slot: ?MtpType.Slot = null;
                if (comptime HasMtp) {
                    if (e.mtp) |*m| {
                        mtp_slot = m.openSlot(o.capacity) catch |err| {
                            b.release(last);
                            state.deinitDrained();
                            return err;
                        };
                    }
                }
                var df_slot: ?DFlash2Type.Slot = null;
                if (comptime HasDFlash2) {
                    if (e.dflash2) |*df| {
                        df_slot = df.openSlot() catch |err| {
                            if (comptime HasMtp) {
                                if (mtp_slot) |*ms| ms.deinit();
                            }
                            b.release(last);
                            state.deinitDrained();
                            return err;
                        };
                    }
                }
                slot.* = .{ .state = state, .last = last, .mtp = mtp_slot, .dflash2 = df_slot };
                e.created += 1;
            }
            return e;
        }
        fn atLeast(e: *const Self, stage: Stage) bool {
            return @backingInt(e.stage) >= @backingInt(stage);
        }
        /// Cold construction queues no inference; normal teardown proves completion before entering here.
        fn drop(e: *Self) void {
            if (e.stage == .slots) {
                for (e.slots[0..e.created]) |*slot| {
                    if (comptime HasDFlash2) {
                        if (slot.dflash2) |*dfs| dfs.deinit();
                    }
                    if (comptime HasMtp) {
                        if (slot.mtp) |*ms| ms.deinit();
                    }
                    e.backend.release(slot.last);
                    slot.state.deinitDrained();
                }
                e.a.free(e.slots);
            }
            if (e.kv_pool) |kp| {
                kp.deinit();
                e.kv_pool = null;
            }
            if (comptime HasDFlash2) {
                if (e.dflash2) |*df| df.deinit();
            }
            if (comptime HasMtp) {
                if (e.mtp) |*m| m.deinit();
            }
            if (e.atLeast(.scratch)) e.backend.release(e.scratch.buffer);
            if (e.atLeast(.gpu)) e.gpu.deinitDrained();
            if (e.atLeast(.model)) e.model.deinit();
            if (e.atLeast(.weights)) e.weights.deinitDrained();
            if (e.atLeast(.reader)) e.reader.close();
            if (e.atLeast(.config)) e.c.deinit();
            if (e.atLeast(.text)) e.a.free(e.config_text);
        }
        pub fn healthy(e: *const Self) bool {
            return !e.failed.load(.acquire);
        }
        pub fn fail(e: *Self) void {
            e.failed.store(true, .release);
        }
        pub fn close(e: *Self) !void {
            try e.backend.drain();
            const a = e.a;
            e.drop();
            a.destroy(e);
        }
        pub fn lease(e: *Self) !*Slot {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            for (e.slots) |*slot| if (!slot.leased) {
                slot.leased = true;
                slot.has_logits = false;
                slot.state.reset() catch |err| {
                    e.fail();
                    return err;
                };
                if (comptime HasMtp) {
                    if (slot.mtp) |*ms| ms.reset(e.backend) catch |err| {
                        e.fail();
                        return err;
                    };
                }
                if (comptime HasDFlash2) {
                    if (slot.dflash2) |*dfs| {
                        dfs.reset(e.backend) catch |err| {
                            e.fail();
                            return err;
                        };
                        if (e.dflash2) |*df| {
                            if (comptime @hasField(@TypeOf(df.*), "ctrl")) {
                                df.ctrl.resetSlot(e.slotIndex(slot));
                            }
                        }
                    }
                }
                return slot;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn slotIndex(e: *const Self, slot: *const Slot) u32 {
            return @intCast((@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot));
        }
        pub const slotOf = own;
        fn own(e: *Self, state: *State) !*Slot {
            for (e.slots) |*slot| if (&slot.state == state and slot.leased) return slot;
            return error.Qwen4ForeignStream;
        }
        /// The callback queues draws of all verification rows before scratch can serve another shared round.
        pub fn forward(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem) !void {
            return e.forwardInner(items, after, p, false);
        }
        pub fn forwardPrefill(e: *Self, item: Segment, p: *cfg.Problem) !void {
            return e.forwardInner(&.{item}, NoDraw{}, p, true);
        }
        fn forwardInner(e: *Self, items: []const Segment, after: anytype, p: *cfg.Problem, prefill: bool) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            var batch: Batch = .{ .items = items, .prefill = prefill };
            const count = try batch.count();
            if (e.trace != null and prefill and count > e.plan.rows) return error.Qwen4BatchRows;
            const max_rows = if (prefill) e.plan.prefill_rows else e.plan.rows;
            if (count > max_rows) return error.Qwen4BatchRows;
            for (items) |item| {
                _ = try e.own(item.state);
                if (prefill) try item.state.canBeginPrefill(item.tokens.len) else try item.state.canBegin(item.tokens.len);
                for (item.tokens) |token| if (token >= e.c.vocab) return error.TokenOutOfRange;
            }
            const tokens = try e.a.alloc(u32, count);
            defer e.a.free(tokens);
            var off: usize = 0;
            for (items) |item| {
                @memcpy(tokens[off..][0..item.tokens.len], item.tokens);
                off += item.tokens.len;
            }
            var ls: [cfg.max_layers]graph.Layer = undefined;
            const geometry = try graph.geometry(&e.c, try graph.layers(&e.c, &ls));
            if (prefill) {
                if (comptime @hasDecl(G, "ensureGdnWyScratch")) {
                    try e.gpu.ensureGdnWyScratch(count);
                }
            }
            // D26: reserve/CoW paged KV before entering the fatal GPU command-buffer boundary so
            // `error.LaneMemory` returns cleanly to the caller without failing the engine.
            for (items) |item| {
                if (item.state.paged) |pb| {
                    try pb.pool.ensureWritable(pb.slot, item.state.pos, item.state.pos + item.tokens.len);
                }
            }
            e.gpu.begin() catch |err| {
                e.fail();
                return err;
            };
            errdefer {
                e.fail();
                batch.poison();
                for (items) |item| item.state.base_valid = false;
                e.gpu.discard();
            }
            if (comptime @hasField(G, "in_prefill")) {
                e.gpu.in_prefill = prefill;
            }
            defer if (comptime @hasField(G, "in_prefill")) {
                e.gpu.in_prefill = false;
            };
            if (comptime @hasField(G, "prof")) e.gpu.prof.beginStep(count, prefill);
            try e.scratch.rewind(0);
            if (prefill) try batch.beginPrefill() else try batch.begin();
            e.syncKvTelemetry();
            const OpsType = @import("gpu_ops.zig").Ops(G);
            if (comptime G.kind == .cuda and @hasDecl(G, "ensureGraphBuffers") and @hasDecl(G, "canCaptureDecodeGraph") and @hasDecl(G, "CudaApi")) {
                const can_graph = !prefill and e.trace == null and !e.gpu.prof.active and
                    count <= G.max_graph_rows and items.len <= G.max_graph_items and
                    e.gpu.canCaptureDecodeGraph(&e.c);
                if (can_graph) {
                    const Cuda = G.CudaApi;
                    const afd_stats = @import("cuda_afd.zig");
                    var gkey: G.GraphKey = .{
                        .n_items = @intCast(items.len),
                        .has_dflash2 = (comptime HasDFlash2) and e.dflash2 != null,
                        .has_mtp = (comptime HasMtp) and e.mtp != null,
                    };
                    for (items, 0..) |item, i| {
                        const slot = try e.own(item.state);
                        const slot_idx = (@intFromPtr(slot) - @intFromPtr(e.slots.ptr)) / @sizeOf(Slot);
                        gkey.slot_idx[i] = @intCast(slot_idx);
                        gkey.rows[i] = @intCast(item.tokens.len);
                    }
                    const stage_ready = blk: {
                        e.gpu.ensureGraphBuffers() catch |err| {
                            std.log.warn("qwen4_afd: CUDA graph buffer alloc failed ({s}); falling back to eager", .{@errorName(err)});
                            e.gpu.use_cuda_graphs = false;
                            afd_stats.setCudaGraphEnabled(false);
                            break :blk false;
                        };
                        break :blk true;
                    };
                    if (stage_ready) {
                        try e.gpu.graphStageWait();
                        const hb = e.gpu.graph_host_buf.?.bytes;
                        const pos_slice: [*]i32 = @ptrCast(@alignCast(hb.ptr));
                        for (items, 0..) |item, i| {
                            pos_slice[i] = @intCast(item.state.base_pos);
                        }
                        const emb_u16: [*]u16 = @ptrCast(@alignCast(hb.ptr + e.gpu.graph_embed_off));
                        for (tokens, 0..) |tok, r| {
                            try e.model.weights.lookup(e.model.embedding, tok, emb_u16[r * e.c.hidden ..][0..e.c.hidden], p);
                        }
                        var ple_idx: usize = 0;
                        for (0..e.c.layers) |li| {
                            if (e.model.layers[li].ple) |ple_w| {
                                const ple_u16: [*]u16 = @ptrCast(@alignCast(hb.ptr + e.gpu.graph_ple_off + ple_idx * e.gpu.graph_ple_stride));
                                var row_off: usize = 0;
                                for (items) |item| {
                                    try OpsType.lookupLexicalInto(
                                        e.a,
                                        &e.model,
                                        p,
                                        ple_w,
                                        item.state.history(),
                                        item.tokens,
                                        ple_u16[row_off * e.c.ple_dim ..][0 .. item.tokens.len * e.c.ple_dim],
                                    );
                                    row_off += item.tokens.len;
                                }
                                ple_idx += 1;
                            }
                        }
                        const total_stage_bytes = e.gpu.graph_ple_off + ple_idx * e.gpu.graph_ple_stride;
                        try e.gpu.graphStageUpload(total_stage_bytes);

                        if (e.gpu.findGraph(gkey)) |ent| {
                            try ent.exec.launchOn(e.gpu.backend.stream);
                            afd_stats.recordCudaGraphHit();
                            for (0..e.c.layers) |li| try batch.captured(li);
                            try batch.advanced(tokens);
                            off = 0;
                            for (items, 0..) |item, item_idx| {
                                const slot = try e.own(item.state);
                                if (comptime HasDFlash2) {
                                    if (e.dflash2) |*df| {
                                        if (slot.dflash2) |*dfs| {
                                            df.noteVerify(dfs, off, item.tokens.len, item.state.base_pos, item_idx == 0);
                                        }
                                    }
                                }
                                if (comptime HasMtp) {
                                    if (e.mtp != null) {
                                        if (slot.mtp) |*ms| {
                                            ms.pending_h_valid = true;
                                        }
                                    }
                                }
                                off += item.tokens.len;
                            }
                            try after.encode(&e.gpu, ent.logits, items);
                            try e.gpu.submit();
                            for (items) |item| (try e.own(item.state)).has_logits = true;
                            return;
                        }

                        // Graph cache MISS: for multi-stream batches, wait until a shape repeats once before paying
                        // full 40-layer capture+upload cost so transient tail shapes run eager with zero stall.
                        if (items.len == 1 or e.gpu.shouldCaptureGraph(gkey)) {
                            const Captured = struct { exec: Cuda.graph.Exec, logits: Tensor };
                            var saved_mtp_pending: [G.max_graph_items]bool = @splat(false);
                            if (comptime HasMtp) {
                                for (items, 0..) |item, i| {
                                    const slot = try e.own(item.state);
                                    if (slot.mtp) |ms| saved_mtp_pending[i] = ms.pending_h_valid;
                                }
                            } else {
                                _ = &saved_mtp_pending;
                            }
                            const captured: ?Captured = capture_blk: {
                                const db = e.gpu.graph_dev_buf.?;
                                e.gpu.graph_pos_ptr = db.at(0) catch |err| {
                                    std.log.warn("qwen4_afd: CUDA graph capture setup failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                e.gpu.graph_seg_idx = 0;
                                defer {
                                    e.gpu.graph_pos_ptr = 0;
                                    e.gpu.graph_seg_idx = 0;
                                }
                                var g_ops: OpsType = .{
                                    .gpu = &e.gpu,
                                    .model = &e.model,
                                    .scratch = &e.scratch,
                                    .host = e.a,
                                    .problem = p,
                                    .trace = null,
                                    .dflash2 = if (comptime HasDFlash2) (if (e.dflash2) |*df| df else null) else null,
                                    .dflash2_prefill = false,
                                    .head_last_only = false,
                                    .graph_embed = .{
                                        .buffer = db,
                                        .offset = e.gpu.graph_embed_off,
                                        .rows = count,
                                        .width = e.c.hidden,
                                        .kind = .bf16,
                                    },
                                    .graph_ple_buf = if (e.c.ple_count > 0) db else null,
                                    .graph_ple_base_off = e.gpu.graph_ple_off,
                                    .graph_ple_stride = e.gpu.graph_ple_stride,
                                };
                                Cuda.graph.beginCapture(e.gpu.backend.stream, .thread_local) catch |err| {
                                    std.log.warn("qwen4_afd: CUDA graph beginCapture failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                var capturing = true;
                                defer if (capturing) {
                                    if (Cuda.graph.endCapture(e.gpu.backend.stream)) |cg_abort| {
                                        var cg_mut = cg_abort;
                                        cg_mut.deinit();
                                    } else |_| {}
                                };
                                const g_logits = graph.forward(&g_ops, geometry, &batch, tokens) catch |err| {
                                    std.log.warn("qwen4_afd: CUDA graph forward capture failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                off = 0;
                                for (items) |item| {
                                    const slot = e.own(item.state) catch |err| {
                                        std.log.warn("qwen4_afd: CUDA graph slot lookup failed ({s}); falling back to eager", .{@errorName(err)});
                                        break :capture_blk null;
                                    };
                                    const row = off + item.tokens.len - 1;
                                    e.backend.copy(slot.last, 0, g_logits.buffer, g_logits.offset + row * e.c.vocab * 2, e.plan.last_logits) catch |err| {
                                        std.log.warn("qwen4_afd: CUDA graph last-logits copy capture failed ({s}); falling back to eager", .{@errorName(err)});
                                        break :capture_blk null;
                                    };
                                    if (comptime HasMtp) {
                                        if (e.mtp) |*m| {
                                            if (slot.mtp) |*ms| {
                                                if (g_ops.final_h) |fh| {
                                                    const sub = fh.subRows(off, item.tokens.len) catch |err| {
                                                        std.log.warn("qwen4_afd: CUDA graph MTP slice failed ({s}); falling back to eager", .{@errorName(err)});
                                                        break :capture_blk null;
                                                    };
                                                    m.saveFinalH(ms, sub.buffer, sub.offset, item.tokens.len) catch |err| {
                                                        std.log.warn("qwen4_afd: CUDA graph MTP saveFinalH capture failed ({s}); falling back to eager", .{@errorName(err)});
                                                        break :capture_blk null;
                                                    };
                                                }
                                            }
                                        }
                                    }
                                    off += item.tokens.len;
                                }
                                capturing = false;
                                var cg = Cuda.graph.endCapture(e.gpu.backend.stream) catch |err| {
                                    std.log.warn("qwen4_afd: CUDA graph endCapture failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                defer cg.deinit();
                                var exec = cg.instantiate() catch |err| {
                                    std.log.warn("qwen4_afd: CUDA graph instantiate failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                exec.upload(e.gpu.backend.stream) catch |err| {
                                    exec.deinit();
                                    std.log.warn("qwen4_afd: CUDA graph upload failed ({s}); falling back to eager", .{@errorName(err)});
                                    break :capture_blk null;
                                };
                                break :capture_blk .{ .exec = exec, .logits = g_logits };
                            };

                            if (captured) |cap| {
                                var exec = cap.exec;
                                var exec_owned = true;
                                errdefer if (exec_owned) exec.deinit();
                                try exec.launchOn(e.gpu.backend.stream);
                                _ = e.gpu.insertGraph(gkey, exec, cap.logits);
                                exec_owned = false;
                                afd_stats.recordCudaGraphCapture();
                                if (comptime HasDFlash2) {
                                    if (e.dflash2) |*df| {
                                        off = 0;
                                        for (items, 0..) |item, item_idx| {
                                            const slot = try e.own(item.state);
                                            if (slot.dflash2) |*dfs| {
                                                df.noteVerify(dfs, off, item.tokens.len, item.state.base_pos, item_idx == 0);
                                            }
                                            off += item.tokens.len;
                                        }
                                    }
                                }
                                try after.encode(&e.gpu, cap.logits, items);
                                try e.gpu.submit();
                                for (items) |item| (try e.own(item.state)).has_logits = true;
                                return;
                            }

                            // Capture/instantiate/upload failed cleanly: zero GPU kernels executed during capture.
                            // Roll back host-side scratch/state/MTP bookkeeping and disable graphs before falling through to eager.
                            e.gpu.use_cuda_graphs = false;
                            afd_stats.setCudaGraphEnabled(false);
                            try e.scratch.rewind(0);
                            for (items, 0..) |item, i| {
                                item.state.pos = item.state.base_pos;
                                item.state.recorded = @splat(false);
                                item.state.phase = .working;
                                if (comptime HasMtp) {
                                    const slot = try e.own(item.state);
                                    if (slot.mtp) |*ms| ms.pending_h_valid = saved_mtp_pending[i];
                                }
                            }
                        }
                    }
                }
            }
            const head_last_only = prefill and e.trace == null and items.len == 1;
            var ops: OpsType = .{
                .gpu = &e.gpu,
                .model = &e.model,
                .scratch = &e.scratch,
                .host = e.a,
                .problem = p,
                .trace = e.trace,
                .dflash2 = if (comptime HasDFlash2) (if (e.dflash2) |*df| df else null) else null,
                .dflash2_prefill = prefill,
                .head_last_only = head_last_only,
            };
            defer ops.deinitPlePrefetch();
            if (prefill and items.len == 1 and e.c.ple_count > 0) {
                ops.startPlePrefetch(items[0].state.history(), items[0].tokens);
            } else if (!prefill and e.c.ple_count > 0) {
                ops.startDecodePlePrefetch(items);
            }
            const logits = try graph.forward(&ops, geometry, &batch, tokens);
            off = 0;
            for (items, 0..) |item, item_idx| {
                const slot = try e.own(item.state);
                const row = if (head_last_only and logits.rows == 1) @as(usize, 0) else off + item.tokens.len - 1;
                if ((comptime @hasDecl(G, "copyU4NoBarrier")) and (e.plan.last_logits & 15) == 0) {
                    try e.gpu.copyU4NoBarrier(logits.buffer, logits.offset + row * e.c.vocab * 2, slot.last, 0, e.plan.last_logits);
                } else if ((comptime @hasDecl(G, "copyU4")) and (e.plan.last_logits & 15) == 0) {
                    try e.gpu.copyU4(logits.buffer, logits.offset + row * e.c.vocab * 2, slot.last, 0, e.plan.last_logits);
                } else {
                    try e.backend.copy(slot.last, 0, logits.buffer, logits.offset + row * e.c.vocab * 2, e.plan.last_logits);
                }
                if (comptime HasDFlash2) {
                    if (e.dflash2) |*df| {
                        if (slot.dflash2) |*dfs| {
                            if (prefill) {
                                try df.ingestPrefill(&e.gpu, dfs, item.state.base_pos, item.tokens.len);
                            } else {
                                df.noteVerify(dfs, off, item.tokens.len, item.state.base_pos, item_idx == 0);
                            }
                        }
                    }
                }
                if (comptime HasMtp) {
                    if (e.mtp) |*m| {
                        if (slot.mtp) |*ms| {
                            if (ops.final_h) |fh| {
                                if (prefill) {
                                    try m.prefillChunk(&e.gpu, &e.model, &e.scratch, ms, try fh.subRows(off, item.tokens.len), item.tokens, p);
                                } else {
                                    const sub = try fh.subRows(off, item.tokens.len);
                                    try m.saveFinalH(ms, sub.buffer, sub.offset, item.tokens.len);
                                }
                            }
                        }
                    }
                }
                off += item.tokens.len;
            }
            try after.encode(&e.gpu, logits, items);
            try e.gpu.submit();
            if (comptime @hasDecl(G, "maybeDumpLogits")) {
                if (items.len == 1) e.gpu.maybeDumpLogits((try e.own(items[0].state)).last, e.c.vocab, count, prefill);
            }
            if (comptime @hasField(G, "prof")) e.gpu.prof.endStep();
            for (items) |item| (try e.own(item.state)).has_logits = true;
        }
        pub const MtpDraftReq = struct {
            slot: *Slot,
            kept_rows: ?[]const u32,
            follow: []const u32,
            score: bool,
        };
        pub const DFlash2DraftReq = struct {
            slot: *Slot,
            pos: i64,
            n_kept: usize,
            anchor: u32,
            depth: usize,
        };
        pub fn draftDFlash2Batch(e: *Self, reqs: []const DFlash2DraftReq, p: *cfg.Problem) !void {
            if (comptime HasDFlash2) {
                if (e.dflash2) |*df| {
                    var items: [16]DFlash2Type.BatchItem = undefined;
                    var n: usize = 0;
                    for (reqs) |r| {
                        if (r.slot.dflash2) |*dfs| {
                            if (n < items.len) {
                                if (comptime @hasField(@TypeOf(df.*).BatchItem, "slot_idx")) {
                                    items[n] = .{ .slot = dfs, .slot_idx = e.slotIndex(r.slot), .pos = r.pos, .n_kept = r.n_kept, .anchor = r.anchor, .depth = r.depth };
                                } else {
                                    items[n] = .{ .slot = dfs, .pos = r.pos, .n_kept = r.n_kept, .anchor = r.anchor, .depth = r.depth };
                                }
                                n += 1;
                            }
                        }
                    }
                    if (n == 0) return;
                    const t0 = if (comptime @hasField(G, "prof")) (if (e.gpu.prof.active) @import("cuda_prof.zig").nowNs() else 0) else 0;
                    try e.gpu.begin();
                    errdefer e.gpu.discard();
                    try df.draftBatch(&e.gpu, &e.model, &e.scratch, items[0..n], p);
                    if (comptime @hasDecl(G, "submitIfActive")) {
                        try e.gpu.submitIfActive();
                    } else {
                        try e.gpu.submit();
                    }
                    if (comptime @hasField(G, "prof")) {
                        if (e.gpu.prof.active) e.gpu.prof.addHostOnly(.mtp, (@import("cuda_prof.zig").nowNs() -| t0) / 1000);
                    }
                }
            }
        }
        pub fn draftMtpBatch(e: *Self, reqs: []const MtpDraftReq, p: *cfg.Problem) !void {
            if (comptime HasMtp) {
                if (e.mtp) |*m| {
                    var items: [128]MtpType.BatchItem = undefined;
                    var n: usize = 0;
                    for (reqs) |r| {
                        if (r.slot.mtp) |*ms| {
                            if (n < items.len) {
                                items[n] = .{ .slot = ms, .kept_rows = r.kept_rows, .follow = r.follow, .score = r.score };
                                n += 1;
                            }
                        }
                    }
                    if (n == 0) return;
                    const t0 = if (comptime @hasField(G, "prof")) (if (e.gpu.prof.active) @import("cuda_prof.zig").nowNs() else 0) else 0;
                    try e.gpu.begin();
                    errdefer e.gpu.discard();
                    try m.draftBatch(&e.gpu, &e.model, &e.scratch, items[0..n], p);
                    try e.gpu.submit();
                    if (comptime @hasField(G, "prof")) {
                        if (e.gpu.prof.active) e.gpu.prof.addHostOnly(.mtp, (@import("cuda_prof.zig").nowNs() -| t0) / 1000);
                    }
                }
            }
        }
        pub fn draftMtp(e: *Self, slot: *Slot, kept_rows: ?[]const u32, follow: []const u32, score: bool, p: *cfg.Problem) !void {
            if (comptime HasMtp) {
                if (e.mtp) |*m| {
                    if (slot.mtp) |*ms| {
                        const t0 = if (comptime @hasField(G, "prof")) (if (e.gpu.prof.active) @import("cuda_prof.zig").nowNs() else 0) else 0;
                        try e.gpu.begin();
                        errdefer e.gpu.discard();
                        try m.draft(&e.gpu, &e.model, &e.scratch, ms, kept_rows, follow, score, p);
                        try e.gpu.submit();
                        if (comptime @hasField(G, "prof")) {
                            if (e.gpu.prof.active) e.gpu.prof.addHostOnly(.mtp, (@import("cuda_prof.zig").nowNs() -| t0) / 1000);
                        }
                    }
                }
            }
        }
        pub fn keep(e: *Self, slot: *Slot, count: usize) !void {
            if (!e.healthy()) return error.Qwen4EngineFailed;
            _ = try e.own(&slot.state);
            const all = count == slot.state.rows;
            slot.state.keep(count) catch |err| {
                e.fail();
                return err;
            };
            e.syncKvTelemetry();
            if (!all) slot.has_logits = false;
        }
        /// Releasing a stream retains its stable allocation for another request; teardown alone frees device storage.
        pub fn release(e: *Self, slot: *Slot) !void {
            _ = try e.own(&slot.state);
            if (slot.state.rows != 0) try e.keep(slot, 0);
            if (slot.state.paged) |pb| pb.pool.releaseSlot(pb.slot);
            if (comptime HasDFlash2) {
                if (e.dflash2) |*df| {
                    if (comptime @hasField(@TypeOf(df.*), "ctrl")) {
                        df.ctrl.resetSlot(e.slotIndex(slot));
                    }
                }
            }
            slot.leased = false;
            slot.has_logits = false;
            e.syncKvTelemetry();
        }
        pub const NoDraw = struct {
            pub fn encode(_: @This(), _: *G, _: Tensor, _: []const Segment) !void {}
        };
    };
}
