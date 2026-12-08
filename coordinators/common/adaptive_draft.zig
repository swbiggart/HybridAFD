// SPDX-License-Identifier: Apache-2.0
//! Shared Adaptive Speculative Drafter Controller (`afd_common.adaptive_draft`).
//!
//! Used by both DeepSeek-V4.1-Flash DSpark (block=7) and Qwen4 Metal/CUDA DFlash2
//! (block=7, extensible up to `MAX_BLOCK = 16`). Tracks a rolling per-position
//! conditional acceptance EMA per active stream slot (`pos_ema[0..MAX_BLOCK]`)
//! from exact verification outcomes (`observeKeep` / `observe`), and chooses the
//! optimal draft verification depth `k in [min_k..max_k]` maximizing expected
//! committed tokens per normalized verification cost:
//!
//!   E(k) = 1 + sum_{j=0..k-1} prod_{m=0..j} pos_ema[m]
//!   score(k) = E(k) / (1 + row_cost_slope * k)
//!
//! High-acceptance domains (code/JSON) converge cleanly to `max_k`; low-acceptance
//! prose shrinks cleanly to `k = 2..3` (avoiding wasted verification rows), with
//! fast bidirectional domain-switch recovery and 100% lossless target verification.
const std = @import("std");

pub const MAX_BLOCK: u32 = 16;
pub const DEFAULT_BLOCK: u32 = 7;
pub const MAX_SLOTS: usize = 128;

pub const Policy = enum(u8) {
    adaptive = 0,
    fixed = 1,

    pub fn name(self: Policy) []const u8 {
        return switch (self) {
            .adaptive => "adaptive",
            .fixed => "fixed",
        };
    }

    pub fn parse(raw: []const u8) Policy {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "fixed") or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off")) {
            return .fixed;
        }
        return .adaptive;
    }

    pub fn parseStrict(raw: []const u8) ?Policy {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "adaptive") or std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on")) {
            return .adaptive;
        }
        if (std.ascii.eqlIgnoreCase(s, "fixed") or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off")) {
            return .fixed;
        }
        return null;
    }
};

pub const Config = struct {
    policy: Policy = .adaptive,
    max_k: u32 = DEFAULT_BLOCK,
    min_k: u32 = 1,
    ema_alpha: f64 = 0.14,
    fast_drop_alpha: f64 = 0.30,
    row_cost_slope: f64 = 0.055,
    long_ctx_slope_add: f64 = 0.0,
    long_ctx_threshold: usize = 32768,
    probe_streak_threshold: u32 = 2,

    pub fn sanitized(self: Config) Config {
        var c = self;
        c.max_k = std.math.clamp(c.max_k, 1, MAX_BLOCK);
        c.min_k = std.math.clamp(c.min_k, 1, c.max_k);
        if (!std.math.isFinite(c.ema_alpha) or c.ema_alpha <= 0.0 or c.ema_alpha > 1.0) c.ema_alpha = 0.14;
        if (!std.math.isFinite(c.fast_drop_alpha) or c.fast_drop_alpha <= 0.0 or c.fast_drop_alpha > 1.0) c.fast_drop_alpha = 0.30;
        if (!std.math.isFinite(c.row_cost_slope) or c.row_cost_slope < 0.005 or c.row_cost_slope > 1.5) c.row_cost_slope = 0.055;
        if (!std.math.isFinite(c.long_ctx_slope_add) or c.long_ctx_slope_add < 0.0 or c.long_ctx_slope_add > 0.5) c.long_ctx_slope_add = 0.0;
        if (c.probe_streak_threshold == 0) c.probe_streak_threshold = 1;
        return c;
    }
};

const PRIOR_EMA = [MAX_BLOCK]f64{
    0.78, 0.72, 0.66, 0.60, 0.54, 0.48, 0.42, 0.36,
    0.32, 0.28, 0.25, 0.22, 0.19, 0.17, 0.15, 0.13,
};

pub const SlotState = struct {
    pos_ema: [MAX_BLOCK]f64 = PRIOR_EMA,
    pos_obs: [MAX_BLOCK]u64 = @splat(0),
    last_verified_k: u32 = 0,
    last_target_k: u32 = 5,
    full_accept_streak: u32 = 0,
    low_accept_streak: u32 = 0,
    rounds: u64 = 0,

    pub fn reset(self: *SlotState, default_k: u32) void {
        self.* = .{
            .pos_ema = PRIOR_EMA,
            .pos_obs = @splat(0),
            .last_verified_k = 0,
            .last_target_k = std.math.clamp(default_k, 1, MAX_BLOCK),
            .full_accept_streak = 0,
            .low_accept_streak = 0,
            .rounds = 0,
        };
    }
};

pub const Snapshot = struct {
    policy: Policy,
    max_k: u32,
    min_k: u32,
    total_proposals: u64,
    total_rounds: u64,
    avg_target_k: f64,
    avg_accepted: f64,
    last_target_k: u32,
    pos_ema: [MAX_BLOCK]f64,
};

pub const Controller = struct {
    cfg: Config,
    slots: [MAX_SLOTS]SlotState = undefined,
    total_proposals: u64 = 0,
    sum_target_k: u64 = 0,
    total_rounds: u64 = 0,
    sum_accepted: u64 = 0,
    last_target_k: u32 = DEFAULT_BLOCK,
    global_pos_ema: [MAX_BLOCK]f64 = PRIOR_EMA,

    pub fn init(cfg: Config) Controller {
        const clean = cfg.sanitized();
        var ctrl: Controller = .{
            .cfg = clean,
            .last_target_k = if (clean.policy == .fixed) clean.max_k else @min(clean.max_k, 5),
        };
        for (&ctrl.slots) |*st| {
            st.reset(ctrl.last_target_k);
        }
        return ctrl;
    }

    pub fn resetSlot(self: *Controller, slot: u32) void {
        if (slot >= MAX_SLOTS) return;
        const init_k = if (self.cfg.policy == .fixed) self.cfg.max_k else @min(self.cfg.max_k, 5);
        self.slots[slot].reset(init_k);
    }

    pub fn resetStats(self: *Controller) void {
        self.total_proposals = 0;
        self.sum_target_k = 0;
        self.total_rounds = 0;
        self.sum_accepted = 0;
    }

    /// Compute expected committed tokens E(k) = 1 + sum_{j=0..k-1} prod_{m=0..j} p[m].
    pub fn expectedTokens(pos_ema: *const [MAX_BLOCK]f64, k: u32) f64 {
        const n = @min(k, MAX_BLOCK);
        var run: f64 = 1.0;
        var e: f64 = 1.0;
        for (0..n) |j| {
            const p = std.math.clamp(pos_ema[j], 0.0, 0.995);
            run *= p;
            e += run;
        }
        return e;
    }

    /// Context-aware effective row-cost slope: stays equal to `row_cost_slope` when
    /// `long_ctx_slope_add == 0.0` (DS41 / Metal) or `ctx_len <= long_ctx_threshold`, and
    /// ramps linearly by `long_ctx_slope_add` over the next 96K tokens (e.g., 32K -> 128K on CUDA).
    pub fn effectiveSlope(self: *const Controller, ctx_len: usize) f64 {
        if (ctx_len <= self.cfg.long_ctx_threshold or self.cfg.long_ctx_slope_add <= 0.0) return self.cfg.row_cost_slope;
        const span = @as(f64, @floatFromInt(ctx_len - self.cfg.long_ctx_threshold)) / 98304.0;
        return self.cfg.row_cost_slope + self.cfg.long_ctx_slope_add * @min(span, 1.0);
    }

    /// Convenience accessor returning the optimal draft verification length for `slot`
    /// capped at `self.cfg.max_k`.
    pub fn targetK(self: *const Controller, slot: u32) u32 {
        return self.chooseTargetK(slot, self.cfg.max_k);
    }

    /// Choose optimal draft verification length `k in [min_k..min(max_k, block_n)]` for `slot`.
    pub fn chooseTargetK(self: *const Controller, slot: u32, block_n: u32) u32 {
        return self.chooseTargetKCtx(slot, block_n, 0);
    }

    /// Context-aware variant of `chooseTargetK` using `effectiveSlope(ctx_len)`.
    pub fn chooseTargetKCtx(self: *const Controller, slot: u32, block_n: u32, ctx_len: usize) u32 {
        const hi = @min(self.cfg.max_k, @min(block_n, MAX_BLOCK));
        if (hi == 0) return 0;
        if (self.cfg.policy == .fixed) return hi;

        const lo = @min(self.cfg.min_k, hi);
        const pos_ema: *const [MAX_BLOCK]f64 = if (slot < MAX_SLOTS)
            &self.slots[slot].pos_ema
        else
            &self.global_pos_ema;
        const slope = self.effectiveSlope(ctx_len);

        var best_k: u32 = lo;
        var best_score: f64 = -std.math.inf(f64);
        var k: u32 = lo;
        while (k <= hi) : (k += 1) {
            const e = expectedTokens(pos_ema, k);
            const cost = 1.0 + slope * @as(f64, @floatFromInt(k));
            const score = e / cost;
            // Tie-break strictly in favor of smaller k to avoid redundant verification rows.
            if (score > best_score + 1e-9) {
                best_score = score;
                best_k = k;
            }
        }

        // Upward exploration probe after consecutive full-chain accepts in a genuinely high-acceptance
        // regime (pos_ema[0] >= 0.65) so prose->code switches smoothly climb back to max_k without
        // causing spurious upward spikes during low-acceptance prose.
        if (slot < MAX_SLOTS) {
            const st = &self.slots[slot];
            if (st.full_accept_streak >= self.cfg.probe_streak_threshold and best_k < hi and st.pos_ema[0] >= 0.65) {
                best_k = @min(hi, @max(best_k + 1, @min(hi, st.last_target_k + 1)));
            }
        }
        return std.math.clamp(best_k, lo, hi);
    }

    /// Choose optimal `target_k` for `slot`, update proposal statistics, and record the
    /// verified window width so the subsequent `observeKeep` updates the exact slot EMA.
    pub fn chooseAndRecord(self: *Controller, slot: u32, block_n: u32) u32 {
        return self.chooseAndRecordCtx(slot, block_n, 0);
    }

    /// Context-aware variant of `chooseAndRecord`.
    pub fn chooseAndRecordCtx(self: *Controller, slot: u32, block_n: u32, ctx_len: usize) u32 {
        const target_k = self.chooseTargetKCtx(slot, block_n, ctx_len);
        if (target_k == 0) return 0;
        self.total_proposals += 1;
        self.sum_target_k += target_k;
        self.last_target_k = target_k;
        if (slot < MAX_SLOTS) {
            self.slots[slot].last_target_k = target_k;
            self.slots[slot].last_verified_k = target_k;
        }
        return target_k;
    }

    /// Shape a proposal's confidence slice `[0..block_n]` according to the active policy.
    ///
    /// - In `fixed` mode: returns `min(max_k, block_n)` and leaves `conf` untouched.
    /// - In `adaptive` mode: blends per-position confidence with rolling acceptance EMA for
    ///   positions `< target_k` and zeroes `conf[target_k..]` so downstream cost-based depth
    ///   selection (`serve_lanes`) strictly caps verified drafts at `target_k` while keeping
    ///   target verification 100% exact.
    pub fn applyToProposal(self: *Controller, slot: u32, conf: []f32) u32 {
        return self.applyToProposalCtx(slot, conf, 0);
    }

    /// Context-aware variant of `applyToProposal`.
    pub fn applyToProposalCtx(self: *Controller, slot: u32, conf: []f32, ctx_len: usize) u32 {
        const block_n: u32 = @intCast(@min(conf.len, MAX_BLOCK));
        if (block_n == 0) return 0;
        const target_k = self.chooseTargetKCtx(slot, block_n, ctx_len);

        self.total_proposals += 1;
        self.sum_target_k += target_k;
        self.last_target_k = target_k;
        if (slot < MAX_SLOTS) {
            self.slots[slot].last_target_k = target_k;
        }

        if (self.cfg.policy == .fixed) {
            return target_k;
        }

        const pos_ema: *const [MAX_BLOCK]f64 = if (slot < MAX_SLOTS)
            &self.slots[slot].pos_ema
        else
            &self.global_pos_ema;

        for (0..block_n) |j| {
            if (j < target_k) {
                const raw_f = @as(f64, conf[j]);
                const raw = if (std.math.isFinite(raw_f) and raw_f >= 0.0 and raw_f <= 1.0) raw_f else pos_ema[j];
                const blended = 0.5 * raw + 0.5 * pos_ema[j];
                conf[j] = @floatCast(std.math.clamp(blended, 0.05, 0.995));
            } else {
                conf[j] = 0.0;
            }
        }
        return target_k;
    }

    /// Record how many draft positions (`window_rows - 1`) were submitted to target verification.
    pub fn recordWindow(self: *Controller, slot: u32, verified_k: u32) void {
        if (slot >= MAX_SLOTS) return;
        self.slots[slot].last_verified_k = @min(verified_k, MAX_BLOCK);
    }

    /// Convenience one-shot observation combining `recordWindow(slot, proposed_k)` and
    /// `observeKeep(slot, accepted_k + 1)`.
    pub fn observe(self: *Controller, slot: u32, proposed_k: u32, accepted_k: u32) void {
        if (proposed_k == 0) return;
        self.recordWindow(slot, proposed_k);
        self.observeKeep(slot, @min(accepted_k, proposed_k) + 1);
    }

    /// Observe exact target verification result (`kept_rows = 1 + accepted_drafts`) for `slot`.
    pub fn observeKeep(self: *Controller, slot: u32, kept_rows: u32) void {
        if (slot >= MAX_SLOTS) return;
        var st = &self.slots[slot];
        const verified_k = st.last_verified_k;
        st.last_verified_k = 0;
        if (verified_k == 0 or kept_rows == 0) return;

        const accepted: u32 = @min(kept_rows - 1, verified_k);
        st.rounds += 1;
        self.total_rounds += 1;
        self.sum_accepted += accepted;

        if (accepted == verified_k) {
            st.full_accept_streak +|= 1;
            st.low_accept_streak = 0;
        } else {
            st.full_accept_streak = 0;
            if (accepted <= 1) {
                st.low_accept_streak +|= 1;
            } else {
                st.low_accept_streak = 0;
            }
        }

        const alpha = if (st.low_accept_streak >= 3 and st.last_target_k >= 5) self.cfg.fast_drop_alpha else self.cfg.ema_alpha;

        // Every position strictly before `accepted` was reached and accepted (obs = 1.0).
        var j: u32 = 0;
        while (j < accepted) : (j += 1) {
            st.pos_ema[j] = std.math.clamp((1.0 - alpha) * st.pos_ema[j] + alpha * 1.0, 0.01, 0.99);
            st.pos_obs[j] += 1;
            self.global_pos_ema[j] = (1.0 - 0.1) * self.global_pos_ema[j] + 0.1 * st.pos_ema[j];
        }

        // First rejected position (if any) was reached and rejected (obs = 0.0).
        if (accepted < verified_k) {
            st.pos_ema[accepted] = std.math.clamp((1.0 - alpha) * st.pos_ema[accepted] + alpha * 0.0, 0.01, 0.99);
            st.pos_obs[accepted] += 1;
            self.global_pos_ema[accepted] = (1.0 - 0.1) * self.global_pos_ema[accepted] + 0.1 * st.pos_ema[accepted];
        }

        // Domain-switch tail tracking:
        // 1) Upward: on full-chain acceptance with strong prefix acceptance (>= 0.68), gently lift
        //    unreached tail positions toward prefix rate so prose->code switches recover cleanly to max_k.
        if (accepted == verified_k and verified_k < self.cfg.max_k) {
            var sum_pref: f64 = 0.0;
            for (0..verified_k) |p| sum_pref += st.pos_ema[p];
            const pref_mean = sum_pref / @as(f64, @floatFromInt(verified_k));
            if (pref_mean >= 0.68) {
                var decay: f64 = 0.96;
                var u: u32 = verified_k;
                while (u < self.cfg.max_k) : (u += 1) {
                    const target = std.math.clamp(pref_mean * decay, 0.05, 0.95);
                    if (target > st.pos_ema[u]) {
                        st.pos_ema[u] = 0.72 * st.pos_ema[u] + 0.28 * target;
                    }
                    decay *= 0.96;
                }
            }
        }
        // 2) Downward: only pull unreached tail positions down when a large gap (> 0.25) signals
        //    a domain drop from a previously high-acceptance code block (avoids steady-state bias).
        if (accepted < verified_k and accepted + 1 < self.cfg.max_k) {
            const anchor_p = st.pos_ema[accepted];
            const pull: f64 = if (st.low_accept_streak >= 2) 0.25 else 0.10;
            var u: u32 = accepted + 1;
            while (u < self.cfg.max_k) : (u += 1) {
                if (st.pos_ema[u] > anchor_p + 0.25) {
                    st.pos_ema[u] = std.math.clamp((1.0 - pull) * st.pos_ema[u] + pull * anchor_p, 0.01, 0.99);
                }
            }
        }
    }

    pub fn snapshot(self: *const Controller) Snapshot {
        const avg_k: f64 = if (self.total_proposals > 0)
            @as(f64, @floatFromInt(self.sum_target_k)) / @as(f64, @floatFromInt(self.total_proposals))
        else
            @as(f64, @floatFromInt(self.last_target_k));
        const avg_acc: f64 = if (self.total_rounds > 0)
            @as(f64, @floatFromInt(self.sum_accepted)) / @as(f64, @floatFromInt(self.total_rounds))
        else
            0.0;
        return .{
            .policy = self.cfg.policy,
            .max_k = self.cfg.max_k,
            .min_k = self.cfg.min_k,
            .total_proposals = self.total_proposals,
            .total_rounds = self.total_rounds,
            .avg_target_k = avg_k,
            .avg_accepted = avg_acc,
            .last_target_k = self.last_target_k,
            .pos_ema = self.global_pos_ema,
        };
    }
};

// ============================================================================
// Deterministic Unit Tests (`zig build test-common`)
// ============================================================================

const SimResult = struct {
    last_k: u32,
    tail_avg_k: f64,
};

fn simulateDomain(ctrl: *Controller, slot: u32, rounds: usize, accept_prob: f64, seed: u64) SimResult {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var last_k: u32 = 0;
    const tail_start = rounds / 2;
    var tail_sum: u64 = 0;
    var tail_cnt: u64 = 0;
    for (0..rounds) |r| {
        var conf = [_]f32{ 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45 };
        const k = ctrl.applyToProposal(slot, &conf);
        last_k = k;
        if (r >= tail_start) {
            tail_sum += k;
            tail_cnt += 1;
        }
        ctrl.recordWindow(slot, k);
        var acc: u32 = 0;
        while (acc < k) : (acc += 1) {
            if (rng.float(f64) < accept_prob) continue;
            break;
        }
        ctrl.observeKeep(slot, acc + 1);
    }
    return .{
        .last_k = last_k,
        .tail_avg_k = if (tail_cnt > 0) @as(f64, @floatFromInt(tail_sum)) / @as(f64, @floatFromInt(tail_cnt)) else 0.0,
    };
}

test "high-acceptance code converges to k=7 and zeroes nothing within block=7" {
    var ctrl = Controller.init(.{ .policy = .adaptive, .max_k = 7, .min_k = 1 });
    const res = simulateDomain(&ctrl, 0, 60, 0.90, 0xC0DE_0001);
    try std.testing.expect(res.tail_avg_k >= 6.8);

    var conf = [_]f32{ 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85 };
    const k = ctrl.applyToProposal(0, &conf);
    try std.testing.expectEqual(@as(u32, 7), k);
    for (conf) |c| {
        try std.testing.expect(c >= 0.05 and c <= 0.995);
    }
}

test "low-acceptance prose shrinks cleanly to k=2..3 and zeroes tail confidences" {
    var ctrl = Controller.init(.{ .policy = .adaptive, .max_k = 7, .min_k = 1 });
    const res = simulateDomain(&ctrl, 0, 80, 0.48, 0x905E_0002);
    try std.testing.expect(res.tail_avg_k >= 2.0 and res.tail_avg_k <= 3.3);

    var conf = [_]f32{ 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30 };
    const k = ctrl.applyToProposal(0, &conf);
    try std.testing.expect(k >= 2 and k <= 3);
    for (0..k) |j| {
        try std.testing.expect(conf[j] >= 0.05);
    }
    for (k..conf.len) |j| {
        try std.testing.expectEqual(@as(f32, 0.0), conf[j]);
    }
}

test "very-low acceptance shrinks cleanly toward k=1..2" {
    var ctrl = Controller.init(.{ .policy = .adaptive, .max_k = 7, .min_k = 1 });
    const res = simulateDomain(&ctrl, 2, 60, 0.15, 0xBAD0_0003);
    try std.testing.expect(res.tail_avg_k >= 1.0 and res.tail_avg_k <= 1.8);
    try std.testing.expect(res.last_k >= 1 and res.last_k <= 2);
}

test "domain switch recovers cleanly: code (7) -> prose (2..3) -> code (7)" {
    var ctrl = Controller.init(.{ .policy = .adaptive, .max_k = 7, .min_k = 1 });

    // Phase 1: Code -> opens to 7
    const r_code1 = simulateDomain(&ctrl, 1, 50, 0.92, 0x1111_2222);
    try std.testing.expectEqual(@as(u32, 7), r_code1.last_k);
    try std.testing.expect(r_code1.tail_avg_k >= 6.8);

    // Phase 2: Sudden switch to low-acceptance prose -> shrinks to 2..3
    const r_prose = simulateDomain(&ctrl, 1, 60, 0.46, 0x3333_4444);
    try std.testing.expect(r_prose.tail_avg_k >= 2.0 and r_prose.tail_avg_k <= 3.3);
    try std.testing.expect(r_prose.last_k >= 2 and r_prose.last_k <= 3);

    // Phase 3: Sudden switch back to code -> recovers back to 7
    const r_code2 = simulateDomain(&ctrl, 1, 50, 0.93, 0x5555_6666);
    try std.testing.expectEqual(@as(u32, 7), r_code2.last_k);
    try std.testing.expect(r_code2.tail_avg_k >= 6.5);
}

test "MAX_BLOCK=16 supports deep block drafters via chooseAndRecord and observe" {
    var ctrl = Controller.init(.{ .policy = .adaptive, .max_k = 15, .min_k = 1, .row_cost_slope = 0.04 });
    var prng = std.Random.DefaultPrng.init(0xD00D_1616);
    const rng = prng.random();
    for (0..80) |_| {
        const k = ctrl.chooseAndRecord(0, 15);
        var acc: u32 = 0;
        while (acc < k) : (acc += 1) {
            if (rng.float(f64) < 0.95) continue;
            break;
        }
        ctrl.observeKeep(0, acc + 1);
    }
    try std.testing.expect(ctrl.targetK(0) >= 12);

    // Convenience observe() path shrinks on low acceptance
    for (0..60) |_| {
        const k = ctrl.targetK(3);
        ctrl.observe(3, k, 0);
    }
    try std.testing.expectEqual(@as(u32, 1), ctrl.targetK(3));
}

test "fixed policy preserves exact block size and leaves raw confidences untouched" {
    var ctrl = Controller.init(.{ .policy = .fixed, .max_k = 5, .min_k = 1 });
    const res = simulateDomain(&ctrl, 0, 20, 0.10, 0xF1ED_0005);
    try std.testing.expectEqual(@as(u32, 5), res.last_k);

    var conf = [_]f32{ 0.11, 0.22, 0.33, 0.44, 0.55 };
    const k = ctrl.applyToProposal(0, &conf);
    try std.testing.expectEqual(@as(u32, 5), k);
    try std.testing.expectEqual(@as(f32, 0.11), conf[0]);
    try std.testing.expectEqual(@as(f32, 0.55), conf[4]);
}

test "bounds safety on out-of-range slots, invalid configs, NaN conf, and degenerate keeps" {
    const ctrl = Controller.init(.{
        .policy = .adaptive,
        .max_k = 99, // clamped to MAX_BLOCK (16)
        .min_k = 42, // clamped to max_k
        .ema_alpha = -1.0,
        .row_cost_slope = std.math.nan(f64),
    });
    try std.testing.expectEqual(MAX_BLOCK, ctrl.cfg.max_k);
    try std.testing.expectEqual(MAX_BLOCK, ctrl.cfg.min_k);

    var ctrl2 = Controller.init(.{ .policy = .adaptive, .max_k = 7, .min_k = 1 });
    // Empty slice
    var empty: [0]f32 = .{};
    try std.testing.expectEqual(@as(u32, 0), ctrl2.applyToProposal(0, &empty));

    // Out-of-range slot and NaN/Inf/negative confidences
    var weird = [_]f32{ std.math.nan(f32), -2.0, std.math.inf(f32), 0.5, 0.5, 0.5, 0.5 };
    const k_oob = ctrl2.applyToProposal(999, &weird);
    try std.testing.expect(k_oob >= 1 and k_oob <= 7);
    for (0..k_oob) |j| {
        try std.testing.expect(std.math.isFinite(weird[j]) and weird[j] >= 0.05);
    }

    // Degenerate keeps (0 rows, rows > verified_k + 1, unobserved keep)
    ctrl2.observeKeep(0, 0);
    ctrl2.recordWindow(0, 3);
    ctrl2.observeKeep(0, 99);
    ctrl2.observeKeep(999, 4);
    ctrl2.resetSlot(0);
    ctrl2.resetSlot(999);
    try std.testing.expectEqual(@as(u64, 0), ctrl2.slots[0].rounds);
}

test "policy parser handles adaptive, fixed, and case variants" {
    try std.testing.expectEqual(Policy.adaptive, Policy.parse("adaptive"));
    try std.testing.expectEqual(Policy.adaptive, Policy.parse("ADAPTIVE"));
    try std.testing.expectEqual(Policy.fixed, Policy.parse("fixed"));
    try std.testing.expectEqual(Policy.fixed, Policy.parse("FIXED"));
    try std.testing.expectEqual(Policy.fixed, Policy.parse("0"));
    try std.testing.expectEqual(Policy.fixed, Policy.parse("off"));
    try std.testing.expectEqual(@as(?Policy, .adaptive), Policy.parseStrict("adaptive"));
    try std.testing.expectEqual(@as(?Policy, .fixed), Policy.parseStrict("fixed"));
    try std.testing.expectEqual(@as(?Policy, null), Policy.parseStrict("invalid"));
}

test "context-aware slope ramps smoothly above threshold and MAX_SLOTS supports 128 streams" {
    var ctrl = Controller.init(.{
        .policy = .adaptive,
        .max_k = 7,
        .min_k = 1,
        .row_cost_slope = 0.085,
        .long_ctx_slope_add = 0.030,
        .long_ctx_threshold = 32768,
    });
    try std.testing.expectEqual(@as(usize, 128), MAX_SLOTS);
    try std.testing.expectApproxEqAbs(@as(f64, 0.085), ctrl.effectiveSlope(1024), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.085), ctrl.effectiveSlope(32768), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.115), ctrl.effectiveSlope(131072), 1e-9);
    try std.testing.expect(ctrl.effectiveSlope(131072) > ctrl.effectiveSlope(1024));

    // Slot 127 (high-index stream) tracks independent state without falling back to global.
    var prng = std.Random.DefaultPrng.init(0xDF20_0003);
    const rng = prng.random();
    var short_sum: u64 = 0;
    var long_sum: u64 = 0;
    for (0..80) |r| {
        const ks = ctrl.chooseAndRecordCtx(0, 7, 1024);
        const kl = ctrl.chooseAndRecordCtx(127, 7, 131072);
        if (r >= 40) {
            short_sum += ks;
            long_sum += kl;
        }
        var acc_s: u32 = 0;
        var acc_l: u32 = 0;
        for (0..7) |step| {
            const pass = rng.float(f64) < 0.62;
            if (step < ks and acc_s == step and pass) acc_s += 1;
            if (step < kl and acc_l == step and pass) acc_l += 1;
        }
        ctrl.observeKeep(0, acc_s + 1);
        ctrl.observeKeep(127, acc_l + 1);
    }
    try std.testing.expect(long_sum <= short_sum);
    try std.testing.expectEqual(@as(u64, 80), ctrl.slots[127].rounds);
}
