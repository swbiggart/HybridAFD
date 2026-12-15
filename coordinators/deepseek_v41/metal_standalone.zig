// SPDX-License-Identifier: Apache-2.0
//! Native Apple Silicon Metal 4 standalone server entry point for DeepSeek-V4.1-Flash.
//! Wraps `dsv41_metal` (Metal 4 / NAX tensor units, disk-backed Engram + RAM LRU cache,
//! DSpark-7 speculative decoding, prompt cache, and 32-layer BF16 ViT vision tower)
//! directly inside `hybridafd-dsv41-mac-server`.
const std = @import("std");
const api = @import("engine_api");
const afd_common = @import("afd_common");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const mtl = @import("metal");

const serve_lanes = host.serve_lanes;
const Allocator = std.mem.Allocator;

pub const backends: []const []const u8 = &.{"metal"};
pub const metal4 = true;
pub const families: []const api.Family = &.{.{ .model_type = "deepseek_v41", .formats = &.{"fp8"}, .raw_text = false }};

pub fn chip(_: Allocator) ?[]const u8 {
    return "Apple Silicon Metal 4 (Standalone)";
}

fn envStr(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn envBool(name: [*:0]const u8, fallback: bool) bool {
    const s_raw = envStr(name) orelse return fallback;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return fallback;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return fallback;
}

fn envOptU64(name: [*:0]const u8) ?u64 {
    const s_raw = envStr(name) orelse return null;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return null;
    return std.fmt.parseInt(u64, s, 10) catch null;
}

const StatsState = struct {
    mu: std.atomic.Mutex = .unlocked,
    active: bool = false,
    metal_srv: ?*pkg.serve.Metal = null,
    model_buf: [128]u8 = undefined,
    model_len: usize = 0,
    local_layers: u32 = 40,
    slots: u32 = 1,
    drafts: bool = true,
    vision: bool = false,
    dspark_block: u32 = pkg.boot.default_block,
    engram_hits_base: u64 = 0,
    engram_misses_base: u64 = 0,
};

var g_stats: StatsState = .{};

const StandaloneMetalStats = struct {
    active: bool = false,
    model_name: []const u8 = "",
    local_quant: []const u8 = "mxfp4",
    remote_quant: []const u8 = "mxfp4",
    local_layers: u32 = 0,
    total_layers: u32 = 0,
    max_slots: u32 = 1,
    drafter_mode: []const u8 = "off",
    dspark_block: u32 = 0,
    vision_enabled: bool = false,
    metal_allocated_bytes: u64 = 0,
    metal_max_working_set_bytes: u64 = 0,
    engram_cache_hits: u64 = 0,
    engram_cache_misses: u64 = 0,
};

fn formatStandaloneMetalStatsJson(a: Allocator, s: StandaloneMetalStats) ![]u8 {
    if (!s.active) {
        return a.dupe(u8, "{\"stats_schema\":1,\"active\":false,\"execution_topology\":\"standalone_mac\"}");
    }
    return std.fmt.allocPrint(
        a,
        "{{\"stats_schema\":1,\"telemetry_version\":{d},\"active\":true,\"execution_topology\":\"standalone_mac\"," ++
            "\"model\":\"{s}\",\"local_quant\":\"{s}\",\"remote_quant\":\"{s}\"," ++
            "\"local_layers\":{d},\"remote_layers\":0,\"total_layers\":{d},\"max_slots\":{d}," ++
            "\"drafter_mode\":\"{s}\",\"dspark_block\":{d},\"vision_enabled\":{}," ++
            "\"metal_allocated_bytes\":{d},\"metal_max_working_set_bytes\":{d}," ++
            "\"engram_cache_hits\":{d},\"engram_cache_misses\":{d}}}",
        .{
            afd_common.stats_http.TELEMETRY_VERSION, s.model_name,   s.local_quant,           s.remote_quant,
            s.local_layers,                          s.total_layers, s.max_slots,             s.drafter_mode,
            s.dspark_block,                          s.vision_enabled, s.metal_allocated_bytes, s.metal_max_working_set_bytes,
            s.engram_cache_hits,                     s.engram_cache_misses,
        },
    );
}

fn formatStatsJson(a: Allocator) ![]u8 {
    while (!g_stats.mu.tryLock()) std.atomic.spinLoopHint();
    defer g_stats.mu.unlock();
    if (!g_stats.active) {
        return formatStandaloneMetalStatsJson(a, .{ .active = false });
    }
    var metal_alloc: u64 = 0;
    var metal_max: u64 = 0;
    var engram_hits: u64 = 0;
    var engram_misses: u64 = 0;
    if (g_stats.metal_srv) |m| {
        metal_alloc = m.parts.env.device.allocated();
        metal_max = m.parts.env.device.maxWorkingSet();
        if (m.parts.env.lookup) |eng| {
            if (eng.stats) |st| {
                engram_hits = st.hits -| g_stats.engram_hits_base;
                engram_misses = st.misses -| g_stats.engram_misses_base;
            }
        }
    }
    const model_name: []const u8 = if (g_stats.model_len > 0) g_stats.model_buf[0..g_stats.model_len] else "deepseek-v41";
    return formatStandaloneMetalStatsJson(a, .{
        .active = true,
        .model_name = model_name,
        .local_quant = "mxfp4",
        .remote_quant = "mxfp4",
        .local_layers = g_stats.local_layers,
        .total_layers = g_stats.local_layers,
        .max_slots = g_stats.slots,
        .drafter_mode = if (g_stats.drafts) "dspark" else "off",
        .dspark_block = g_stats.dspark_block,
        .vision_enabled = g_stats.vision,
        .metal_allocated_bytes = metal_alloc,
        .metal_max_working_set_bytes = metal_max,
        .engram_cache_hits = engram_hits,
        .engram_cache_misses = engram_misses,
    });
}

fn resetStats() void {
    while (!g_stats.mu.tryLock()) std.atomic.spinLoopHint();
    defer g_stats.mu.unlock();
    if (g_stats.metal_srv) |m| {
        if (m.parts.env.lookup) |eng| {
            if (eng.stats) |st| {
                g_stats.engram_hits_base = st.hits;
                g_stats.engram_misses_base = st.misses;
            }
        }
    }
}

fn closeServed(ptr: *anyopaque) void {
    while (!g_stats.mu.tryLock()) std.atomic.spinLoopHint();
    g_stats.active = false;
    g_stats.metal_srv = null;
    g_stats.mu.unlock();
    serve_lanes.Served.close(ptr);
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (!std.mem.eql(u8, o.model_type, "deepseek_v41")) {
        problem.* = try std.fmt.allocPrint(a, "this HybridAFD Metal standalone build serves deepseek_v41 checkpoints only, not {s}", .{o.model_type});
        return null;
    }

    const steps = serve_lanes.stepsFor(o.decode_share) catch |e| {
        problem.* = switch (e) {
            error.BadDecodeShare => try std.fmt.allocPrint(a, "--decode-share {d}: expected a share from 0 to under 1", .{o.decode_share.?}),
            else => try std.fmt.allocPrint(a, "invalid TF_DSV41_PREFILL_PIECES ({s})", .{@errorName(e)}),
        };
        return null;
    };

    const drafts_enabled = o.drafts and !envBool("AFD_NO_MTP", false) and !envBool("TF_AFD_NO_MTP", false);
    const engram_dir = envStr("TF_DSV41_ENGRAM_DIR") orelse envStr("AFD_ENGRAM_DIR");
    const opts: pkg.boot.Options = .{
        .slots = @max(1, @min(o.lanes, 16)),
        .context = if (o.context) |c| @intCast(@max(c, 1)) else null,
        .drafts = drafts_enabled,
        .cache_bytes = if (o.prompt_cache_gib) |g| @intFromFloat(@max(g, 0) * (1 << 30)) else 8 << 30,
        .vision = o.vision != null,
        .image_tokens = if (o.vision) |v| v.image_tokens else 4096,
        .max_images = if (o.vision) |v| v.max_images else 4,
        .small = envBool("TF_DSV41_SMALL", false),
        .engram_dir = engram_dir,
        .steps = steps,
        .decode_share = o.decode_share,
        .round_prof = envBool("TF_DSV41_ROUND_PROF", false),
        .pool_tokens = envOptU64("TF_DSV41_POOL_TOKENS"),
    };

    std.log.info(
        "dsv41 metal standalone opening: dir={s} slots={d} ctx={any} drafts={} vision={} engram_dir={s}",
        .{ o.dir, opts.slots, opts.context, opts.drafts, opts.vision, opts.engram_dir orelse "(auto)" },
    );

    const m = pkg.boot.Boot.open(gpa, io, o.dir, opts) catch |e| {
        problem.* = try std.fmt.allocPrint(a, "DeepSeek-V4.1 Metal standalone engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
    const s = serve_lanes.Served.open(gpa, io, m.model(), o.dir, o.context) catch |e| {
        m.model().close(m);
        problem.* = try std.fmt.allocPrint(a, "DeepSeek-V4.1 Metal standalone engine cannot start lanes ({s})", .{@errorName(e)});
        return null;
    };

    while (!g_stats.mu.tryLock()) std.atomic.spinLoopHint();
    g_stats.active = true;
    g_stats.metal_srv = m;
    {
        const raw_name = std.fs.path.basename(std.mem.trimEnd(u8, o.dir, "/"));
        var n: usize = 0;
        for (raw_name) |ch| {
            if (n >= g_stats.model_buf.len) break;
            if ((ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9') or ch == '-' or ch == '_' or ch == '.') {
                g_stats.model_buf[n] = ch;
                n += 1;
            }
        }
        g_stats.model_len = n;
    }
    g_stats.local_layers = m.parts.env.c.layers;
    g_stats.slots = opts.slots;
    g_stats.drafts = opts.drafts and m.dp != null;
    g_stats.vision = m.parts.env.vision != null;
    g_stats.dspark_block = m.parts.env.c.dspark_block;
    g_stats.mu.unlock();

    api.afd_stats_fn = formatStatsJson;
    api.afd_reset_stats_fn = resetStats;

    return .{ .engine = s.engine(), .close = closeServed, .ctx = s, .halt = serve_lanes.Served.halt };
}
