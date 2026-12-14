// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! Both device factories serve one native forward owner through the existing lane host and prompt-cache store.
const std = @import("std");
const cfg = @import("config.zig");
const adaptive_draft = @import("afd_common").adaptive_draft;
pub const formats: []const []const u8 = &.{ "bf16", "fp8-block128", "mlx-q4g32", "mlx-q4g64", "mlx-q4g128", "mlx-q8g32", "mlx-q8g64", "mlx-q8g128", "modelopt-fp8", "modelopt-nvfp4" };

const PolicyOpts = struct {
    dflash_policy: ?adaptive_draft.Policy = null,
    dflash_slope: ?f64 = null,
};

fn parsePolicy(raw: []const u8) ?PolicyOpts {
    var out: PolicyOpts = .{};
    if (raw.len == 0) return out;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |item_raw| {
        const item = std.mem.trim(u8, item_raw, " \t\r\n");
        if (item.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, item, '=') orelse return null;
        const key = std.mem.trim(u8, item[0..eq], " \t");
        const val = std.mem.trim(u8, item[eq + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(key, "dflash_policy") or std.ascii.eqlIgnoreCase(key, "dflash-policy")) {
            out.dflash_policy = adaptive_draft.Policy.parseStrict(val) orelse return null;
        } else if (std.ascii.eqlIgnoreCase(key, "dflash_slope") or std.ascii.eqlIgnoreCase(key, "dflash-slope")) {
            const f = std.fmt.parseFloat(f64, val) catch return null;
            if (!std.math.isFinite(f) or f < 0.005 or f > 1.5) return null;
            out.dflash_slope = f;
        } else {
            return null;
        }
    }
    return out;
}

fn resolveDFlashPolicy(policy_str: []const u8) struct { policy: adaptive_draft.Policy, slope: ?f64 } {
    const parsed = parsePolicy(policy_str) orelse PolicyOpts{};
    const policy: adaptive_draft.Policy = parsed.dflash_policy orelse blk: {
        if (std.c.getenv("AFD_DFLASH_POLICY")) |raw| {
            const s = std.mem.span(raw);
            if (s.len > 0) break :blk adaptive_draft.Policy.parse(s);
        }
        break :blk .adaptive;
    };
    const slope: ?f64 = parsed.dflash_slope orelse blk: {
        if (std.c.getenv("AFD_DFLASH_SLOPE")) |raw| {
            if (std.fmt.parseFloat(f64, std.mem.span(raw))) |f| {
                if (std.math.isFinite(f) and f >= 0.005 and f <= 1.5) break :blk f;
            } else |_| {}
        }
        break :blk null;
    };
    return .{ .policy = policy, .slope = slope };
}

pub fn refusal(o: anytype) ?[]const u8 {
    if (o.tp != 1 or o.rank != 0) return "Qwen4: --tp and --rank need the single-device path (1 and 0)";
    if (o.vision != null) return "Qwen4: --vision needs a published dense image schema";
    if (o.kv8) return "Qwen4: --kv-cache fp8 is unsupported; the exact cache stores bf16";
    if (o.prompt_int8) return "Qwen4: --prompt-precision int8 is unsupported; activations stay bf16";
    if (o.precision) |p| if (p != .full) return "Qwen4: --precision checkpoint is unsupported; use full for bf16 activations";
    if (o.mtp_confidence != null) return "Qwen4: --mtp-confidence is unsupported";
    if (o.slide) return "Qwen4: --slide is unsupported";
    if (o.learn != null or o.learn_conversations) return "Qwen4: --learn and --learn-conversations are unsupported";
    if (o.recall or o.record != null) return "Qwen4: --recall and --record are unsupported";
    if (o.speed_up != null) return "Qwen4: --speed-up is unsupported";
    if (o.policy.len != 0 and parsePolicy(o.policy) == null) return "Qwen4: --policy supports only dflash_policy=adaptive|fixed and dflash_slope=<0.005..1.5>";
    if (o.segments) |n| if (n != 1) return "Qwen4: --segments must be 1; shared windows already pack independent streams";
    if (o.keep) |n| if (n < 0) return "Qwen4: --checkpoint-slots must be nonnegative";
    if (o.lanes == 0 or o.lanes > 128) return "Qwen4: --parallel must be 1 through 128";
    if (o.prompt_cache_gib) |g| if (!std.math.isFinite(g) or g < 0 or g >= 0x1p34) return "Qwen4: --prompt-cache-gib must be a finite nonnegative budget";
    return null;
}
pub fn Host(comptime P: type, comptime Api: type, comptime L: type) type {
    const E = P.Engine;
    const D = P.Drawer;
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        p: ?*P = null,
        e: ?*E = null,
        d: D = undefined,
        adapter: A = undefined,
        hooks: Hooks = undefined,
        store: Api.prompt_cache.Store = undefined,
        config: L.Config = undefined,
        clock: L.backend.WallClock = undefined,
        core: L.Engine = undefined,
        host: Api.LaneHost = undefined,
        drawer_ready: bool = false,
        adapter_ready: bool = false,
        store_ready: bool = false,
        config_ready: bool = false,
        core_ready: bool = false,
        started: bool = false,
        next: ?*Self = null,
        var retained: ?*Self = null;
        var mutex: std.atomic.Mutex = .unlocked;
        fn lock() void {
            while (!mutex.tryLock()) std.Thread.yield() catch {};
        }
        fn retain(h: *Self) void {
            lock();
            defer mutex.unlock();
            h.next = retained;
            retained = h;
        }
        /// A failed completion keeps the entire parent chain, and blocks a new load until recovery proves it idle.
        pub fn recover() bool {
            lock();
            defer mutex.unlock();
            var at = retained;
            retained = null;
            while (at) |h| {
                at = h.next;
                h.next = null;
                h.finish() catch {
                    h.next = retained;
                    retained = h;
                };
            }
            return retained == null;
        }
        pub fn open(a: std.mem.Allocator, io: std.Io, o: Api.Open, p: *cfg.Problem) !Api.Opened {
            if (!recover()) return error.Qwen4RetainedOwner;
            const h = try a.create(Self);
            h.* = .{ .a = a };
            errdefer h.finish() catch {
                retain(h);
            };
            const path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
            defer a.free(path);
            const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
            defer a.free(text);
            var c = try cfg.parse(a, text, p);
            defer c.deinit();
            const cap = if (o.context) |n| (if (n < 0) return p.reject("--context") else if (n == 0) c.context else std.math.cast(usize, n) orelse return p.reject("--context")) else c.context;
            _ = try @import("native_admission.zig").check(&c, E.Gpu.kind, p);
            h.p = try P.open(a, io, o);
            const platform = h.p.?;
            var room = try platform.room(a, io);
            if (comptime E.Gpu.kind == .metal or E.Gpu.kind == .cuda) {
                const var_name = if (comptime E.Gpu.kind == .metal) "TF_AFD_METAL_LIMIT_GIB" else "AFD_SIM_VRAM_GIB";
                if (std.c.getenv(var_name)) |raw| {
                    const text_limit = std.mem.span(raw);
                    if (text_limit.len == 0 or !std.ascii.isDigit(text_limit[0]) or !std.ascii.isDigit(text_limit[text_limit.len - 1])) return error.InvalidMemoryLimit;
                    for (text_limit) |ch| if (!std.ascii.isDigit(ch) and ch != '.') return error.InvalidMemoryLimit;
                    const gib = std.fmt.parseFloat(f64, text_limit) catch return error.InvalidMemoryLimit;
                    if (!std.math.isFinite(gib) or gib <= 0 or gib >= 0x1p34) return error.InvalidMemoryLimit;
                    const cap_bytes: u64 = @intFromFloat(gib * 1073741824.0);
                    if (cap_bytes == 0) return error.InvalidMemoryLimit;
                    if (cap_bytes < room) {
                        std.log.info("qwen4_{s}: enforcing {s}={d:.2} GiB cap (physical room={d:.2} GiB)", .{ @tagName(E.Gpu.kind), var_name, gib, @as(f64, @floatFromInt(room)) / 1073741824.0 });
                        room = cap_bytes;
                    }
                }
            }
            const host_cache = comptime A.Snap.host_backed;
            const cache: u64 = if (o.prompt_cache_gib) |g| @intFromFloat(g * 0x1p30) else if (host_cache) @as(u64, 6) << 30 else @min(@as(u64, 8) << 30, room / 10);
            const gpu_cache: u64 = if (host_cache) 0 else cache;
            if (gpu_cache > room) return error.Qwen4PathDoesNotFit;
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
            const has_nax: bool = blk: {
                if (comptime E.Gpu.kind == .metal and @hasField(@TypeOf(platform.storage), "device")) {
                    const disable_nax = if (std.c.getenv("HYBRIDAFD_DISABLE_NAX")) |v| (v[0] != 0 and v[0] != '0') else false;
                    break :blk platform.storage.device.tensorUnits() and platform.storage.device.hasMetal4() and !disable_nax;
                }
                break :blk true;
            };
            var streams: usize = o.lanes;
            while (streams > 0) : (streams -= 1) {
                const rows: usize = 128;
                const draw = try D.bytes(c.vocab, rows, streams);
                if (draw > room - gpu_cache) {
                    if (o.lanes_fixed) return error.Qwen4PathDoesNotFit;
                    continue;
                }
                const options: @import("native_admission.zig").Options = .{ .capacity = cap, .window = 16, .streams = streams, .budget = room - gpu_cache - draw, .has_nax = has_nax, .config_digest = digest, .drafter = o.drafter, .mtp_drafts = if (o.mtp_drafts) |n| @intCast(n) else null };
                h.e = E.open(a, io, o.dir, &platform.storage, options, p, platform.loader()) catch |err| {
                    if (err == error.Qwen4PathDoesNotFit and !o.lanes_fixed) continue;
                    return err;
                };
                break;
            }
            const e = h.e orelse return error.Qwen4PathDoesNotFit;
            h.d = try platform.drawer(a, e.c.vocab, @min(e.plan.rows, @as(usize, 128)), e.o.streams);
            h.drawer_ready = true;
            const df_cfg = resolveDFlashPolicy(o.policy);
            h.adapter = try A.initWithPolicy(a, e, &h.d, df_cfg.policy, df_cfg.slope);
            h.adapter_ready = true;
            h.hooks = .{ .adapter = &h.adapter };
            const prefill_step: u32 = @intCast(e.plan.prefill_rows);
            const chunked_gdn = if (comptime E.Gpu.kind == .cuda) e.gpu.use_gdn_chunk else false;
            const planned_grid_64 = (comptime E.Gpu.kind == .metal) or chunked_gdn;
            const cache_rules: Api.prompt_cache.Rules = if (planned_grid_64) .{
                .lookahead = 0,
                .planned = true,
                .grid = @intCast(@import("native_admission.zig").cuda_gdn_chunk_rows),
                .chunk = prefill_step,
                .warm = .on,
                .warm_usable = true,
                .tail = true,
            } else .{
                .lookahead = 0,
                .chunk = prefill_step,
                .warm = .on,
            };
            h.store = Api.prompt_cache.Store.init(a, h.hooks.snapshots(), cache_rules, cache);
            h.store_ready = true;
            if (o.keep) |n| h.store.most = @intCast(n);
            var facts = h.adapter.facts();
            facts.copy_drafts = o.drafts;
            if (!o.drafts) {
                facts.mtp = false;
                facts.speculate = false;
            }
            const effective_drafter: u32 = if (!o.drafts or !facts.mtp)
                0
            else if ((comptime E.HasDFlash2) and e.dflash2 != null)
                2
            else if ((comptime E.HasMtp) and e.mtp != null)
                1
            else
                0;
            const qwen4_afd = @import("cuda_afd.zig");
            if (comptime E.Gpu.kind == .cuda) _ = qwen4_afd.sampleGpuVramPeak();
            qwen4_afd.global_stats.active_drafter.store(effective_drafter, .release);
            qwen4_afd.global_stats.draft_tokens_proposed.store(0, .release);
            qwen4_afd.global_stats.draft_tokens_accepted.store(0, .release);
            qwen4_afd.global_stats.dflash_policy.store(@backingInt(df_cfg.policy), .release);
            qwen4_afd.global_stats.dflash_proposals.store(0, .release);
            qwen4_afd.global_stats.dflash_sum_k.store(0, .release);
            qwen4_afd.global_stats.dflash_last_k.store(0, .release);
            qwen4_afd.global_stats.dflash_rounds.store(0, .release);
            qwen4_afd.setDFlashMaxK(if (effective_drafter == 2) h.adapter.df_ctrl.cfg.max_k else 0);
            h.config = try L.Config.init(a, facts, @intCast(e.o.window), @intCast(e.o.window - 1));
            h.config_ready = true;
            h.clock = .{ .io = io };
            h.core = L.Engine.init(a, &h.config, h.adapter.backend(), h.clock.clock());
            if (effective_drafter == 2) {
                h.core.trim = h.adapter.trimRule();
                std.log.info("qwen4_dflash2: policy={s} slope={d:.3} max_k={d}", .{
                    df_cfg.policy.name(),
                    h.adapter.df_ctrl.cfg.row_cost_slope,
                    h.adapter.df_ctrl.cfg.max_k,
                });
            }
            h.core_ready = true;
            var state = e.slots[0].state;
            state.pos = 1;
            h.host = Api.LaneHost.init(a, io, &h.core, .{ .name = "qwen4", .lanes = @intCast(e.o.streams), .context_window = @intCast(cap), .structures = true, .prefill_step = if (chunked_gdn) 0 else prefill_step, .prompt_cache = cache > 0, .warm_turns = cache > 0, .plain_only = !o.drafts, .prompt_cache_capacity = .{ .budget_bytes = cache, .minimum_state_bytes = try A.Snap.charge(&state) }, .policy = "Qwen4 dense, stored weights with bf16 activations" });
            h.host.health = .{ .ctx = h, .read = healthy };
            h.host.explain = .{ .ctx = h, .text = explain };
            h.host.cache = if (cache > 0) &h.store else null;
            // A CUDA background restore can block a newly arrived request
            // before its first yield point. Use the lane host's interruptible
            // quiet window, as the other CUDA families do. Keep the existing
            // chunk boundaries and the Metal cache policy.
            if (cache > 0 and E.Gpu.kind == .cuda) h.host.warm_quiet = 150 * std.time.ns_per_ms;
            try h.host.start();
            h.started = true;
            return .{ .engine = h.host.engine(), .ctx = h, .close = close, .halt = halt };
        }
        fn healthy(p: *anyopaque) bool {
            const h: *Self = @ptrCast(@alignCast(p));
            return h.e.?.healthy() and h.p.?.healthy();
        }
        fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
            return switch (err) {
                error.Qwen4Context => "the prompt and reply exceed --context",
                error.Qwen4TextOnly => "Qwen4 serves text only",
                error.Qwen4LogprobsUnsupported => "Qwen4 logprobs are not available",
                error.Qwen4EngineFailed => "Qwen4 stopped after a device failure; restart the engine",
                error.Qwen4DrafterAdmissionFailed => "Qwen4 explicit --drafter could not be admitted within the memory budget",
                else => null,
            };
        }
        fn halt(p: *anyopaque, why: []const u8) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.host.halt(why);
        }
        fn close(p: *anyopaque) void {
            const h: *Self = @ptrCast(@alignCast(p));
            h.finish() catch {
                retain(h);
            };
        }
        fn finish(h: *Self) !void {
            if (h.started) {
                h.host.stop();
                h.started = false;
            }
            if (h.p) |p| try p.storage.drain();
            if (h.core_ready) {
                h.core.deinit();
                h.core_ready = false;
            }
            if (h.config_ready) {
                h.config.deinit(h.a);
                h.config_ready = false;
            }
            if (h.store_ready) {
                h.store.deinit();
                h.store_ready = false;
            }
            if (h.p) |p| try p.storage.drain();
            if (h.adapter_ready) {
                h.hooks.reclaimDrained();
                h.adapter.deinitDrained();
                h.adapter_ready = false;
            }
            if (h.drawer_ready) {
                h.d.deinitDrained();
                h.drawer_ready = false;
            }
            if (h.e) |e| {
                try e.close();
                h.e = null;
            }
            if (h.p) |p| {
                try p.close();
                h.p = null;
            }
            const a = h.a;
            a.destroy(h);
        }
    };
}
