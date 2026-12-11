//! GLM-5.3-Flash's routed NVFP4 / FP8-B128 experts on CUDA: grouped.Router, experts.Grouped.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

/// Pairs an item holds on a decode plan (tensorfold.cuda.experts.TILE).
pub const tile = 16;
/// Pairs an item holds on a prompt plan (experts.py STAGED_TILE, experts.promptTile).
pub const staged_tile = 64;
pub const pair_tile = 128;
pub const maxItems = cuda.grouped.maxItems;

pub const Which = enum(u2) { gate_up, down_f32, down };

/// Upstream's NVFP4 experts, optional block-32 csf0_v1 experts, and optional FP8-B128 (`fp8g`) experts.
pub const Kernels = struct {
    nvfp4: cuda.experts.Nvfp4Experts,
    b32: ?cuda.experts32.Nvfp4b32Experts, // loaded for a csf0_v1 checkpoint alone (wantsBlock32)
    fp8: ?cuda.experts.Fp8Experts = null, // loaded for official HF FP8-B128 (`zai-org/GLM-5.3-Flash`)
    router: cuda.grouped.Router,
    wide_tile: bool = false, // TF_GLM_WIDE_EXPERT_TILE: matching 64-pair down on factored decode windows
    fact: u64 = 0, // bit r - 1: a decode window of r rows on NVFP4's factored tiles (the same bits); load timing picks them by width (cuda_lane_costs)

    /// Whether a decode window of `rows` runs on the factored tiles; past 64 rows, as 64 do.
    pub fn factored(ks: *const Kernels, rows: usize) bool {
        const r = @min(rows, 64);
        return r > 0 and (ks.fact >> @intCast(r - 1)) & 1 != 0;
    }

    /// `plans`: the loaded experts module (its plan kernels); `block32`: block 32's image too, for these values.
    pub fn load(d: *const cuda.Driver, plans: cuda.Module, sms: u32, block32: ?cuda.experts32.Values) !Kernels {
        const wide_tile = try wideExpertTile();
        var nvfp4 = try cuda.experts.Nvfp4Experts.load(d, sms);
        errdefer nvfp4.unload();
        var b32: ?cuda.experts32.Nvfp4b32Experts = if (block32) |v| try cuda.experts32.Nvfp4b32Experts.load(d, sms, v) else null;
        errdefer if (b32) |*x| x.unload();
        const fp8: ?cuda.experts.Fp8Experts = cuda.experts.Fp8Experts.load(d, sms) catch null;
        return .{ .nvfp4 = nvfp4, .b32 = b32, .fp8 = fp8, .router = try cuda.grouped.Router.resolve(plans), .wide_tile = wide_tile };
    }

    pub fn unload(k: *Kernels) void {
        if (k.fp8) |*f| f.unload();
        k.nvfp4.unload();
        if (k.b32) |*x| x.unload();
    }
};

/// The values config.json's csf0_v1 modules read their codes as, E2M1's or NVFP4_NZ5's; null when it declares none.
pub fn wantsBlock32(gpa: std.mem.Allocator, config_json: []const u8) !?cuda.experts32.Values {
    var why: core.modelopt.Why = .{};
    var recipes = try core.modelopt.admitRecipes(gpa, config_json, &why);
    defer recipes.deinit();
    const e2m1 = recipes.has(.nvfp4_csf0);
    if (e2m1 and recipes.has(.nvfp4_nz5)) return error.UnsupportedQuant; // formats.admit names it at the entry
    return if (recipes.has(.nvfp4_nz5)) .nz5 else if (e2m1) .e2m1 else null;
}

/// A grouped plan: the router's arrays, the slots a row holds, the experts; `fact`: decode rows on prompt-sized items.
pub const Plan = struct { route: cuda.grouped.Plan, slots: usize, experts: usize, prompt: bool, fact: bool = false };

/// experts.route: `pairs` picks (i32) grouped by expert into the plan's items, 16 pairs a decode item, 64 a prompt one.
pub fn route(ks: *const Kernels, stream: cuda.Stream, picks: u64, pairs: usize, p: Plan) !void {
    return ks.router.route(stream, picks, pairs, p.experts, if (p.prompt or p.fact) staged_tile else tile, p.route);
}

/// nvx/fp8g.gate_up / down (prompt_* on a prompt plan): `x` rows -> `out` bf16 SwiGLU, fp32 or bf16; `skip` untouched.
pub fn run(ks: *const Kernels, stream: cuda.Stream, which: Which, l: cuda.experts.Layer, plan: Plan, x: u64, x_stride: usize, rows: usize, out: u64, skip: i32) !void {
    const g: cuda.experts.Grouped = .{
        .nvfp4 = &ks.nvfp4,
        .nvfp4_csf0 = if (ks.b32) |*b| b else null,
        .fp8g = if (ks.fp8) |*f| f else null,
    };
    const epi: cuda.experts.Epi = switch (which) {
        .gate_up => .up,
        .down_f32 => .down_f32,
        .down => .down_bf16,
    };
    const in: cuda.experts.Rows = .{ .x = x, .stride = x_stride, .slots = plan.slots };
    const pairs = rows * plan.slots;
    if (plan.prompt) return g.prompt(stream, epi, in, l, plan.route, out, maxItems(pairs, plan.experts, staged_tile), pairs, staged_tile, skip);
    if (plan.fact) {
        if (ks.wide_tile and rows > tile and epi == .down_f32 and l.format == .nvfp4)
            return cuda.experts.Nvfp4Experts.runFact(&ks.nvfp4, stream, epi, in, l, plan.route, out, maxItems(pairs, plan.experts, staged_tile), skip);
        // Gate-up keeps its factored tile; other down calls retain the original waves.
        if (epi == .up and !l.relu2) return cuda.experts.Nvfp4Experts.runFact(&ks.nvfp4, stream, epi, in, l, plan.route, out, maxItems(pairs, plan.experts, staged_tile), skip);
        return cuda.experts_waves.run(&ks.nvfp4, stream, epi, in, l, plan.route, out, maxItems(pairs, plan.experts, tile), skip);
    }
    return g.decode(stream, epi, in, l, plan.route, out, maxItems(pairs, plan.experts, tile), pairs, tile, skip);
}

/// Two prompt chunks on one grouped plan: separate routers' picks, 128-pair items, separate activations and slot rows.
pub fn runPair(ks: *const Kernels, stream: cuda.Stream, l: cuda.experts.Layer, plan: Plan, picks: u64, x_a: u64, x_b: u64, x_stride: usize, rows_a: usize, rows_b: usize, eact_a: u64, eact_b: u64, ey_a: u64, ey_b: u64, skip: i32) !void {
    if (!plan.prompt or plan.fact or l.format != .nvfp4) return error.BadPair;
    const split = rows_a * plan.slots;
    const pairs = split + rows_b * plan.slots;
    try ks.router.route(stream, picks, pairs, plan.experts, pair_tile, plan.route);
    const items = maxItems(pairs, plan.experts, pair_tile);
    const up_a: cuda.experts.Rows = .{ .x = x_a, .stride = x_stride, .slots = plan.slots };
    const up_b: cuda.experts.Rows = .{ .x = x_b, .stride = x_stride, .slots = plan.slots };
    try cuda.pair_experts.run(&ks.nvfp4, stream, .up, up_a, up_b, l, plan.route, eact_a, eact_b, split, items, skip);
    const down_a: cuda.experts.Rows = .{ .x = eact_a, .stride = l.width };
    const down_b: cuda.experts.Rows = .{ .x = eact_b, .stride = l.width };
    try cuda.pair_experts.run(&ks.nvfp4, stream, .down_bf16, down_a, down_b, l, plan.route, ey_a, ey_b, split, items, skip);
}

/// Read once before expert modules load; every rank's startup also validates the shared GLM scope.
pub fn wideExpertTile() !bool {
    return @import("sys").environment.read(bool, "TF_GLM_WIDE_EXPERT_TILE", false);
}
