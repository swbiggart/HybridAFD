// SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B MoE + HybridAFD CUDA execution engine (FP8 Block-128 & Lossless BF16).
//!
//! - Places ONLY local layers' routed experts (`AFD_LOCAL_LAYERS` / `AFD_LOCAL_LAYER_MASK`) in VRAM.
//! - Remote layers allocate 0 bytes of routed-expert VRAM and dispatch to the Apple Silicon Metal 4
//!   worker over AFD3 TCP while overlapping GPU BF16 shared_expert compute in parallel.
//! - Uses exact FP32 FMA weighted combine -> BF16 rounding matching Metal 4 `down_combine` for
//!   deterministic within-split exact parity (Copy-Drafter ON==OFF, NVMe==RAM PLE, cold==warm);
//!   cross-split CUDA Tensor Core `mma.sync` vs Metal `simd_sum` differs by ~0.5 ULP on FP32 dot trees.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const afd = @import("cuda_afd.zig");
const afd_pipe = afd.pipeline;
const prof = @import("cuda_prof.zig");
const seg_graph = @import("afd_common").cuda_segment_graph;

pub fn fp8ExpertBytesPerLayer(c: *const cfg.Config) u64 {
    if (!c.is_moe) return 0;
    const e: u64 = c.num_experts;
    const h: u64 = c.hidden;
    const inter: u64 = c.moe_intermediate;
    // up: 2 * E * inter * hidden bytes; down: E * hidden * inter bytes; scales: 3 * E * (inter/128)*(hidden/128) * 4
    const w_bytes = 3 * e * inter * h;
    const s_bytes = 3 * e * (inter / 128) * (h / 128) * 4;
    return w_bytes + s_bytes + 4096;
}

pub fn bf16ExpertBytesPerLayer(c: *const cfg.Config) u64 {
    if (!c.is_moe) return 0;
    const e: u64 = c.num_experts;
    const h: u64 = c.hidden;
    const inter: u64 = c.moe_intermediate;
    // bf16: up = 2 * E * inter * hidden * 2; down = E * hidden * inter * 2
    return 3 * e * inter * h * 2 + 4096;
}

pub fn localExpertBytesPerLayer(c: *const cfg.Config) u64 {
    return if (c.moe_fp8) fp8ExpertBytesPerLayer(c) else bf16ExpertBytesPerLayer(c);
}

pub fn totalLocalExpertBytes(c: *const cfg.Config) u64 {
    if (!c.is_moe) return 0;
    const has_worker = afd.envWorkerSpec() != null;
    const has_local_fp8 = (!c.moe_fp8) and (!has_worker) and (afd.envLocalFp8WeightsDir() != null);
    const mask = afd.parseLocalMask(c.layers, has_worker or has_local_fp8);
    var local_count: u64 = 0;
    var other_count: u64 = 0;
    for (0..c.layers) |li| {
        if (((mask >> @intCast(li)) & 1) != 0) local_count += 1 else other_count += 1;
    }
    if (has_local_fp8) {
        return local_count * bf16ExpertBytesPerLayer(c) + other_count * fp8ExpertBytesPerLayer(c);
    }
    return local_count * localExpertBytesPerLayer(c);
}

pub fn Moe(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Fx = C.experts.Fp8Experts;
    const BaseBx = C.experts.Bf16Experts;
    const Bx = struct {
        base: BaseBx,
        swiglu_mod: C.Module,
        swiglu_fns: [2]C.Function,
        swiglu_resident: usize,
        pack_pair_fn: C.Function,

        pub fn load(d: *const C.Driver, sms: usize) !@This() {
            var base = try BaseBx.load(d, sms);
            errdefer base.unload();
            const fb = @import("qwen4_fatbins").qwen4_bf16_experts_swiglu;
            if (fb.len == 0) return error.BuiltWithoutKernels;
            var swiglu_mod = try C.Module.load(d, fb);
            errdefer swiglu_mod.unload();
            const f0 = try swiglu_mod.function("tf_bf16_experts_swiglu");
            const f1 = try swiglu_mod.function("tf_bf16_experts_prompt_swiglu");
            const res = @max(1, try f0.occupancy(BaseBx.warps * 32, 0)) * sms;
            return .{
                .base = base,
                .swiglu_mod = swiglu_mod,
                .swiglu_fns = .{ f0, f1 },
                .swiglu_resident = res,
                .pack_pair_fn = try swiglu_mod.function("tf_bf16_experts_pack_pair"),
            };
        }

        pub fn unload(self: *@This()) void {
            self.swiglu_mod.unload();
            self.base.unload();
        }

        pub fn bytes(count: usize, n: usize, k: usize) usize {
            return BaseBx.bytes(count, n, k);
        }

        pub fn pairBytes(count: usize, n: usize, k: usize) usize {
            return 2 * BaseBx.bytes(count, n, k);
        }

        pub fn pack(self: *const @This(), s: C.Stream, src: u64, from: BaseBx.Source, dst: u64, count: usize, n: usize, k: usize) !void {
            return self.base.pack(s, src, from, dst, count, n, k);
        }

        pub fn packPair(self: *const @This(), s: C.Stream, src: u64, from: BaseBx.Source, dst: u64, count: usize, n: usize, k: usize, mi: usize) !void {
            if (n % BaseBx.cols != 0 or k % 32 != 0) return error.UnexpectedShape;
            const per = BaseBx.bytes(1, n, k) / 16;
            var a: C.Args = .{};
            a.add(src);
            a.add(@as(i64, @intCast(from.stride)));
            for ([_]usize{ from.ld, from.n0, from.k0, @intFromBool(from.in_out), n, k, mi }) |v| a.add(@as(i32, @intCast(v)));
            a.add(dst);
            try C.launch.launch(self.pack_pair_fn, .{ .grid = .{ .x = @intCast((per + 255) / 256), .y = @intCast(count), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
        }

        pub fn run(self: *const @This(), s: C.Stream, prompt: bool, epi: C.experts.Epi, in: C.experts.Rows, l: C.experts.Layer, p: C.grouped.Plan, out: u64, items: usize, skip: i32) !void {
            if (l.limit != 0) return error.OptionNotBuilt;
            if (epi == .up and l.swiglu) {
                if (l.relu2) return error.OptionNotBuilt;
                if (l.width % 32 != 0 or l.dims % 32 != 0) return error.UnexpectedShape;
                const kg = l.dims / 32;
                const nb = l.width / BaseBx.cols;
                const units = items * nb;
                const grid = if (prompt) (units + BaseBx.warps - 1) / BaseBx.warps else @min((units + BaseBx.warps - 1) / BaseBx.warps, self.swiglu_resident);
                if (grid < 1) return;
                var a: C.Args = .{};
                a.add(in.x);
                a.add(@as(i32, @intCast(in.stride)));
                a.add(@as(i32, @intCast(in.slots)));
                a.add(l.up);
                a.add(@as(i32, @intCast(kg)));
                a.add(@as(i32, @intCast(nb)));
                for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
                a.add(@as(i32, @intCast(l.width)));
                a.add(skip);
                return C.launch.launch(self.swiglu_fns[@intFromBool(prompt)], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = BaseBx.warps * 32, .y = 1, .z = 1 } }, s, &a);
            }
            if (epi == .up) {
                return self.base.run(s, prompt, epi, in, l, p, out, items, skip);
            }
            var l_down = l;
            if (l.swiglu) {
                if (l.relu2) return error.OptionNotBuilt;
                l_down.relu2 = true;
                l_down.swiglu = false;
            }
            return self.base.run(s, prompt, epi, in, l_down, p, out, items, skip);
        }
    };
    const Router = C.grouped.Router;

    return struct {
        const Self = @This();

        pub const LocalLayer = struct {
            up: C.DeviceBuffer,
            down: C.DeviceBuffer,
            up_scale: ?C.DeviceBuffer = null,
            down_scale: ?C.DeviceBuffer = null,
            layer_desc: C.experts.Layer,
        };

        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        local_mask: u64,
        local_layers: []?LocalLayer,
        plan_mod: C.Module,
        router: Router,
        fp8_ex: ?Fx = null,
        fp8_fast_mod: ?C.Module = null,
        fp8_fast_mod_owned: bool = false,
        fp8_prompt_up_fn: ?C.Function = null,
        fp8_prompt_down_fn: ?C.Function = null,
        fp8_prompt_up_res: usize = 0,
        fp8_prompt_down_res: usize = 0,
        fp8_dec_up_sk4_fn: ?C.Function = null,
        fp8_dec_up_red_fn: ?C.Function = null,
        fp8_dec_up_fused_fn: ?C.Function = null,
        fp8_dec_down_sk_fn: ?C.Function = null,
        router_sh_dec_r: [5]?C.Function = @splat(null),
        bf16_ex: ?Bx = null,
        sh_stream: ?C.Stream = null,
        ev_fork: ?C.Event = null,
        ev_join: ?C.Event = null,
        route_fn: C.Function,
        combine_fn: C.Function,
        add_shared_fn: C.Function,
        combine_add_shared_fn: ?C.Function = null,
        invert_members_fn: ?C.Function = null,
        combine_add_shared_ranked_fn: ?C.Function = null,
        pack_remote_fn: ?C.Function = null,
        client: ?*afd.Client = null,
        // Preallocated pinned host + device staging buffers for remote AFD layers
        max_remote_rows: usize = 0,
        pinned_host: ?*anyopaque = null,
        dev_pack: ?C.DeviceBuffer = null,
        host_pack_bytes: []u8 = &.{},
        host_y: []u16 = &.{},

        pub fn load(
            a: std.mem.Allocator,
            b: *B,
            reader: *Reader,
            c: *const cfg.Config,
            hc_mod: C.Module,
            shared_fast_mod: ?C.Module,
            io: std.Io,
            dir: []const u8,
            config_text: []const u8,
        ) !Self {
            if (c.num_experts == 0 or c.num_experts > 512 or c.topk == 0 or c.topk > 16 or c.topk > c.num_experts) {
                return error.Qwen4MoeUnsupportedGeometry;
            }
            const worker_spec = afd.envWorkerSpec();
            const has_worker = worker_spec != null;
            const local_fp8_dir = afd.envLocalFp8WeightsDir();
            const has_local_fp8 = local_fp8_dir != null;
            if (has_local_fp8 and has_worker) {
                std.log.err("qwen4_moe: AFD_LOCAL_FP8_WEIGHTS_DIR cannot be combined with AFD_WORKER", .{});
                return error.InvalidLocalDualQuantConfig;
            }
            if (has_local_fp8 and c.moe_fp8) {
                std.log.err("qwen4_moe: AFD_LOCAL_FP8_WEIGHTS_DIR requires a primary BF16 checkpoint", .{});
                return error.InvalidLocalDualQuantConfig;
            }
            const local_mask = try afd.parseLocalMaskStrict(c.layers, has_worker or has_local_fp8);
            const full_mask: u64 = if (c.layers >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(c.layers)) - 1;
            const other_mask: u64 = full_mask & ~local_mask;

            var local_cnt: u32 = 0;
            var other_cnt: u32 = 0;
            for (0..c.layers) |li| {
                if (((local_mask >> @intCast(li)) & 1) != 0) local_cnt += 1 else other_cnt += 1;
            }
            const remote_cnt: u32 = if (has_local_fp8) 0 else other_cnt;
            const remote_mask: u64 = if (has_local_fp8) 0 else other_mask;
            if (has_local_fp8 and (local_cnt == 0 or other_cnt == 0)) {
                std.log.err("qwen4_moe: local BF16+FP8 sandwich requires 1..{d} BF16 layers (got bf16={d}, fp8={d})", .{ c.layers - 1, local_cnt, other_cnt });
                return error.InvalidLocalDualQuantConfig;
            }
            if (remote_cnt > 0 and !has_worker) {
                std.log.err("qwen4_moe: remote layers ({d}) requested without AFD_WORKER", .{remote_cnt});
                return error.AfdWorkerRequired;
            }

            const local_quant: u32 = if (c.moe_fp8) afd.AFD_QUANT_FP8B128 else afd.AFD_QUANT_BF16;
            const rq = try afd.resolveRemoteQuantFromEnv(local_quant);
            if (!has_local_fp8 and remote_cnt == 0 and rq.dual_quant) {
                std.log.err(
                    "qwen4_moe: AFD_REMOTE_QUANT={s} requested dual-quant against local {s}, but remote_layers=0",
                    .{ afd.quantModeName(rq.expected_remote_quant), afd.quantModeName(local_quant) },
                );
                return error.DualQuantRequiresRemoteLayers;
            }
            if (has_local_fp8) {
                if (std.c.getenv("AFD_REMOTE_QUANT")) |raw_rq| {
                    const trimmed = std.mem.trim(u8, std.mem.span(raw_rq), " \t\r\n");
                    if (trimmed.len > 0 and rq.expected_remote_quant != afd.AFD_QUANT_FP8B128) {
                        std.log.err("qwen4_moe: AFD_LOCAL_FP8_WEIGHTS_DIR only supports secondary quant fp8 (got {s})", .{afd.quantModeName(rq.expected_remote_quant)});
                        return error.UnsupportedDualQuantPair;
                    }
                }
            }
            if (rq.dual_quant and rq.expected_remote_quant != afd.AFD_QUANT_BF16 and rq.expected_remote_quant != afd.AFD_QUANT_FP8B128)
                return error.UnsupportedDualQuantPair;
            const ec = @import("afd_common").expert_contract;
            const proof = if (!has_local_fp8 and rq.dual_quant) try ec.coordinatorWithSpec(
                a,
                io,
                dir,
                config_text,
                reader,
                afd.qwen4Spec(),
                local_quant,
                remote_mask,
            ) else null;
            const effective_remote_quant: u32 = if (has_local_fp8)
                afd.AFD_QUANT_FP8B128
            else if (remote_cnt > 0)
                rq.expected_remote_quant
            else
                local_quant;
            afd.global_stats.active.store(true, .release);
            afd.global_stats.local_layers.store(local_cnt, .release);
            afd.global_stats.remote_layers.store(remote_cnt, .release);
            afd.global_stats.local_mask.store(local_mask, .release);
            afd.global_stats.quant_mode.store(local_quant, .release);
            afd.global_stats.remote_quant_mode.store(effective_remote_quant, .release);
            afd.global_stats.dual_quant.store(has_local_fp8 or (remote_cnt > 0 and rq.dual_quant), .release);
            afd.global_stats.execution_topology.store(if (remote_cnt > 0) 0 else 1, .release);

            var plan_mod = try C.Module.load(b.driver, C.kernels.experts);
            errdefer plan_mod.unload();
            const router = try Router.resolve(plan_mod);

            var sms_i: c_int = 128;
            if (b.context) |ctx| {
                try b.driver.check(b.driver.api.cuDeviceGetAttribute(&sms_i, .multiprocessor_count, ctx.device), "cuDeviceGetAttribute");
            }
            const sms: usize = @intCast(@max(1, sms_i));
            var fp8_ex: ?Fx = null;
            var fp8_fast_mod: ?C.Module = null;
            var fp8_fast_mod_owned: bool = false;
            var fp8_prompt_up_fn: ?C.Function = null;
            var fp8_prompt_down_fn: ?C.Function = null;
            var fp8_prompt_up_res: usize = 0;
            var fp8_prompt_down_res: usize = 0;
            var fp8_dec_up_sk4_fn: ?C.Function = null;
            var fp8_dec_up_red_fn: ?C.Function = null;
            var fp8_dec_up_fused_fn: ?C.Function = null;
            var fp8_dec_down_sk_fn: ?C.Function = null;
            var router_sh_dec_r: [5]?C.Function = @splat(null);
            var bf16_ex: ?Bx = null;
            var sh_stream: ?C.Stream = null;
            var ev_fork: ?C.Event = null;
            var ev_join: ?C.Event = null;
            errdefer {
                if (ev_join) |*e| e.deinit();
                if (ev_fork) |*e| e.deinit();
                if (sh_stream) |*s| s.deinit();
                if (fp8_fast_mod_owned) if (fp8_fast_mod) |*m| m.unload();
                if (fp8_ex) |*f| f.unload();
                if (bf16_ex) |*bf| bf.unload();
            }
            const need_fp8_kernels = (local_cnt > 0 and c.moe_fp8) or has_local_fp8;
            const need_bf16_kernels = local_cnt > 0 and !c.moe_fp8;
            if (need_fp8_kernels or need_bf16_kernels) {
                if (need_fp8_kernels) {
                    fp8_ex = try Fx.load(b.driver, sms);
                    if (shared_fast_mod) |m| {
                        fp8_fast_mod = m;
                        fp8_fast_mod_owned = false;
                    } else {
                        const fb = @import("qwen4_fatbins").qwen4_bf16_experts_swiglu;
                        if (fb.len > 0) {
                            if (C.Module.load(b.driver, fb)) |m| {
                                fp8_fast_mod = m;
                                fp8_fast_mod_owned = true;
                            } else |err| {
                                std.log.warn("qwen4_moe: qwen4_bf16_experts_swiglu fatbin load failed ({s}); falling back to upstream FP8 experts", .{@errorName(err)});
                            }
                        }
                    }
                    if (fp8_fast_mod) |m| {
                        fp8_prompt_up_fn = m.function("qwen4_fp8_prompt_up") catch null;
                        fp8_prompt_down_fn = m.function("qwen4_fp8_prompt_down") catch null;
                        fp8_dec_up_sk4_fn = m.function("qwen4_fp8_decode_up_sk4") catch null;
                        fp8_dec_up_red_fn = m.function("qwen4_fp8_decode_up_reduce_swiglu") catch null;
                        fp8_dec_up_fused_fn = m.function("qwen4_fp8_decode_up_fused") catch null;
                        fp8_dec_down_sk_fn = m.function("qwen4_fp8_decode_down_sk") catch null;
                        router_sh_dec_r = .{
                            m.function("qwen4_moe_router_sh_r1") catch null,
                            m.function("qwen4_moe_router_sh_r2") catch null,
                            m.function("qwen4_moe_router_sh_r4") catch null,
                            m.function("qwen4_moe_router_sh_r8") catch null,
                            m.function("qwen4_moe_router_sh_r16") catch null,
                        };
                        if (fp8_prompt_up_fn) |f| {
                            fp8_prompt_up_res = @max(1, f.occupancy(128, 0) catch 3) * sms;
                        }
                        if (fp8_prompt_down_fn) |f| {
                            fp8_prompt_down_res = @max(1, f.occupancy(128, 0) catch 3) * sms;
                        }
                        if (fp8_prompt_up_fn != null and fp8_prompt_down_fn != null) {
                            std.log.info("qwen4_moe: sm_120a FP8 experts enabled (prompt occ_up={d}/SM occ_dn={d}/SM, decode_sk={} decode_fused={} router_sh={})", .{
                                fp8_prompt_up_res / sms,
                                fp8_prompt_down_res / sms,
                                fp8_dec_up_sk4_fn != null and fp8_dec_up_red_fn != null and fp8_dec_down_sk_fn != null,
                                fp8_dec_up_fused_fn != null,
                                router_sh_dec_r[0] != null,
                            });
                        }
                    }
                }
                if (need_bf16_kernels) {
                    bf16_ex = try Bx.load(b.driver, sms);
                }
                if (C.Stream.init(b.driver, true)) |ss| {
                    if (C.Event.init(b.driver, false)) |ef| {
                        if (C.Event.init(b.driver, false)) |ej| {
                            sh_stream = ss;
                            ev_fork = ef;
                            ev_join = ej;
                        } else |_| {
                            var ef_m = ef;
                            ef_m.deinit();
                            var ss_m = ss;
                            ss_m.deinit();
                        }
                    } else |_| {
                        var ss_m = ss;
                        ss_m.deinit();
                    }
                } else |_| {}
            }

            const route_fn = try hc_mod.function("qwen4_moe_route");
            const combine_fn = try hc_mod.function("qwen4_moe_combine_bf16");
            const add_shared_fn = try hc_mod.function("qwen4_moe_add_shared");
            const combine_add_shared_fn = hc_mod.function("qwen4_moe_combine_add_shared_vec") catch null;
            const invert_members_fn = hc_mod.function("qwen4_invert_members") catch null;
            const combine_add_shared_ranked_fn = hc_mod.function("qwen4_moe_combine_add_shared_ranked") catch null;

            const local_layers = try a.alloc(?LocalLayer, c.layers);
            @memset(local_layers, null);
            errdefer {
                for (local_layers) |*opt| if (opt.*) |*ll| {
                    ll.up.free();
                    ll.down.free();
                    if (ll.up_scale) |*us| us.free();
                    if (ll.down_scale) |*ds| ds.free();
                };
                a.free(local_layers);
            }

            const pre = reader.namespace.prefix();
            if (has_local_fp8) {
                const fp8_dir = local_fp8_dir.?;
                const fp8_cfg_path = try std.fs.path.join(a, &.{ fp8_dir, "config.json" });
                defer a.free(fp8_cfg_path);
                const fp8_cfg_text = try std.Io.Dir.cwd().readFileAlloc(io, fp8_cfg_path, a, .limited(1 << 24));
                defer a.free(fp8_cfg_text);
                var fp8_prob: cfg.Problem = .{};
                var fp8_cfg = try cfg.parse(a, fp8_cfg_text, &fp8_prob);
                defer fp8_cfg.deinit();
                if (!fp8_cfg.is_moe or !fp8_cfg.moe_fp8 or
                    fp8_cfg.layers != c.layers or fp8_cfg.hidden != c.hidden or
                    fp8_cfg.num_experts != c.num_experts or fp8_cfg.topk != c.topk or
                    fp8_cfg.moe_intermediate != c.moe_intermediate)
                {
                    std.log.err("qwen4_moe: secondary FP8 checkpoint geometry/quant mismatch in {s}", .{fp8_dir});
                    return error.SecondaryCheckpointMismatch;
                }
                var fp8_reader = try Reader.open(a, io, fp8_dir, &fp8_cfg, &fp8_prob);
                defer fp8_reader.close();

                // Fail-closed expert_contract check: verify tokenizer.json and all 40 BF16 routers match bit-for-bit.
                const bf16_ev = try ec.coordinatorWithSpec(a, io, dir, config_text, reader, afd.qwen4Spec(), afd.AFD_QUANT_BF16, other_mask);
                const fp8_ev = try ec.coordinatorWithSpec(a, io, fp8_dir, fp8_cfg_text, &fp8_reader, afd.qwen4Spec(), afd.AFD_QUANT_FP8B128, other_mask);
                if (!std.mem.eql(u8, &bf16_ev.tokenizer_sha256, &fp8_ev.tokenizer_sha256) or
                    !std.mem.eql(u8, &bf16_ev.routers_sha256, &fp8_ev.routers_sha256))
                {
                    std.log.err("qwen4_moe: local BF16+FP8 expert_contract mismatch between {s} and {s}", .{ dir, fp8_dir });
                    return error.SecondaryContractMismatch;
                }
                const fp8_pre = fp8_reader.namespace.prefix();
                std.log.info(
                    "qwen4_moe: LOCAL SINGLE-GPU BF16+FP8 SANDWICH (bf16={d}, fp8={d}, mask=0x{x}, contract=VERIFIED)",
                    .{ local_cnt, other_cnt, local_mask },
                );
                for (0..c.layers) |li| {
                    if (((local_mask >> @intCast(li)) & 1) != 0) {
                        local_layers[li] = try loadBf16Layer(b, &(bf16_ex.?), reader, pre, li, c);
                    } else {
                        local_layers[li] = try loadFp8Layer(a, b, &fp8_reader, fp8_pre, li, &fp8_cfg);
                    }
                }
            } else if (local_cnt > 0) {
                std.log.info("qwen4_moe: loading {d}/{d} local {s} expert layers onto GPU (remote={d}, mask=0x{x})...", .{
                    local_cnt,
                    c.layers,
                    if (c.moe_fp8) "FP8" else "BF16",
                    remote_cnt,
                    local_mask,
                });
                for (0..c.layers) |li| {
                    if (((local_mask >> @intCast(li)) & 1) == 0) continue;
                    local_layers[li] = if (c.moe_fp8)
                        try loadFp8Layer(a, b, reader, pre, li, c)
                    else
                        try loadBf16Layer(b, &(bf16_ex.?), reader, pre, li, c);
                }
            } else {
                std.log.info("qwen4_moe: K=0 all-remote mode (0 bytes routed experts in VRAM, 40 layers on Mac)", .{});
            }

            var client_ptr: ?*afd.Client = null;
            var max_remote_rows: usize = 0;
            var pinned_host: ?*anyopaque = null;
            var dev_pack: ?C.DeviceBuffer = null;
            var host_pack_bytes: []u8 = &.{};
            var host_y: []u16 = &.{};
            const pack_remote_fn = hc_mod.function("qwen4_pack_remote_req") catch null;
            if (remote_cnt > 0) {
                const cp = try a.create(afd.Client);
                errdefer a.destroy(cp);
                cp.* = try afd.Client.open(
                    worker_spec.?,
                    c.hidden,
                    c.moe_intermediate,
                    c.num_experts,
                    c.topk,
                    c.layers,
                    local_quant,
                    rq.expected_remote_quant,
                    remote_mask,
                    proof,
                );
                cp.registerGlobal();
                client_ptr = cp;

                max_remote_rows = @min(@import("native_admission.zig").cudaPrefillPassRows(), @as(usize, @import("afd_common").afd_client.AFD_MAX_PREFILL_ROWS));
                const pack_cap = (max_remote_rows * c.topk * 8 + max_remote_rows * c.hidden * 2 + 255) & ~@as(usize, 255);
                const y_cap = (max_remote_rows * c.hidden * 2 + 255) & ~@as(usize, 255);
                var raw_ptr: ?*anyopaque = null;
                try b.driver.check(b.driver.api.cuMemHostAlloc(&raw_ptr, pack_cap + y_cap, 0), "qwen4_moe cuMemHostAlloc");
                errdefer if (raw_ptr) |rp| {
                    _ = b.driver.api.cuMemFreeHost(rp);
                };
                pinned_host = raw_ptr;
                const base_u8: [*]u8 = @ptrCast(raw_ptr.?);
                host_pack_bytes = base_u8[0..pack_cap];
                const y_ptr: [*]u16 = @ptrCast(@alignCast(base_u8 + pack_cap));
                host_y = y_ptr[0 .. max_remote_rows * c.hidden];
                dev_pack = try C.DeviceBuffer.alloc(b.driver, pack_cap);
            }

            return .{
                .a = a,
                .backend = b,
                .c = c,
                .local_mask = local_mask,
                .local_layers = local_layers,
                .plan_mod = plan_mod,
                .router = router,
                .fp8_ex = fp8_ex,
                .fp8_fast_mod = fp8_fast_mod,
                .fp8_fast_mod_owned = fp8_fast_mod_owned,
                .fp8_prompt_up_fn = fp8_prompt_up_fn,
                .fp8_prompt_down_fn = fp8_prompt_down_fn,
                .fp8_prompt_up_res = fp8_prompt_up_res,
                .fp8_prompt_down_res = fp8_prompt_down_res,
                .fp8_dec_up_sk4_fn = fp8_dec_up_sk4_fn,
                .fp8_dec_up_red_fn = fp8_dec_up_red_fn,
                .fp8_dec_up_fused_fn = fp8_dec_up_fused_fn,
                .fp8_dec_down_sk_fn = fp8_dec_down_sk_fn,
                .router_sh_dec_r = router_sh_dec_r,
                .bf16_ex = bf16_ex,
                .sh_stream = sh_stream,
                .ev_fork = ev_fork,
                .ev_join = ev_join,
                .route_fn = route_fn,
                .combine_fn = combine_fn,
                .add_shared_fn = add_shared_fn,
                .combine_add_shared_fn = combine_add_shared_fn,
                .invert_members_fn = invert_members_fn,
                .combine_add_shared_ranked_fn = combine_add_shared_ranked_fn,
                .pack_remote_fn = pack_remote_fn,
                .client = client_ptr,
                .max_remote_rows = max_remote_rows,
                .pinned_host = pinned_host,
                .dev_pack = dev_pack,
                .host_pack_bytes = host_pack_bytes,
                .host_y = host_y,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.client) |cp| {
                cp.close();
                self.a.destroy(cp);
            }
            if (self.dev_pack) |*dp| dp.free();
            if (self.pinned_host) |rp| _ = self.backend.driver.api.cuMemFreeHost(rp);
            for (self.local_layers) |*opt| if (opt.*) |*ll| {
                ll.up.free();
                ll.down.free();
                if (ll.up_scale) |*us| us.free();
                if (ll.down_scale) |*ds| ds.free();
            };
            self.a.free(self.local_layers);
            if (self.ev_join) |*e| e.deinit();
            if (self.ev_fork) |*e| e.deinit();
            if (self.sh_stream) |*s| s.deinit();
            if (self.fp8_fast_mod_owned) if (self.fp8_fast_mod) |*m| m.unload();
            if (self.fp8_ex) |*f| f.unload();
            if (self.bf16_ex) |*bf| bf.unload();
            self.plan_mod.unload();
            afd.global_stats.active.store(false, .release);
        }

        fn loadFp8Layer(a: std.mem.Allocator, b: *B, reader: *Reader, pre: []const u8, li: usize, c: *const cfg.Config) !LocalLayer {
            const E = c.num_experts;
            const H = c.hidden;
            const I = c.moe_intermediate;
            const one_up_words = (I * H) / 2;
            const one_dn_words = (H * I) / 4;
            const blk_per_mat = (I / 128) * (H / 128);
            const one_up_sc = 2 * blk_per_mat;
            const one_dn_sc = blk_per_mat;

            var up = try C.DeviceBuffer.alloc(b.driver, E * one_up_words * 4);
            errdefer up.free();
            var down = try C.DeviceBuffer.alloc(b.driver, E * one_dn_words * 4);
            errdefer down.free();

            const up_words = try a.alloc(u32, one_up_words);
            defer a.free(up_words);
            const dn_words = try a.alloc(u32, one_dn_words);
            defer a.free(dn_words);
            const up_sc_all = try a.alloc(f32, E * one_up_sc);
            defer a.free(up_sc_all);
            const dn_sc_all = try a.alloc(f32, E * one_dn_sc);
            defer a.free(dn_sc_all);

            const exp_w_bytes = I * H;
            var kbuf: [256]u8 = undefined;
            for (0..E) |e| {
                const gw = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight", .{ pre, li, e }));
                const gs = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.gate_proj.weight_scale_inv", .{ pre, li, e }));
                const uw = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight", .{ pre, li, e }));
                const us = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.up_proj.weight_scale_inv", .{ pre, li, e }));
                const dw = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight", .{ pre, li, e }));
                const ds = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.{d}.down_proj.weight_scale_inv", .{ pre, li, e }));

                if (gw.dtype != .f8_e4m3 or uw.dtype != .f8_e4m3 or dw.dtype != .f8_e4m3) return error.Qwen4MoeWeightDtype;
                if (gw.bytes.len != exp_w_bytes or uw.bytes.len != exp_w_bytes or dw.bytes.len != exp_w_bytes) return error.Qwen4MoeWeightShape;

                try Fx.packGateUp(a, up_words, gw.bytes, uw.bytes, I, H);
                Fx.packOne(dn_words, dw.bytes, H, I);
                try copyScaleF32(gs.bytes, gs.dtype, up_sc_all[e * one_up_sc ..][0..blk_per_mat]);
                try copyScaleF32(us.bytes, us.dtype, up_sc_all[e * one_up_sc + blk_per_mat ..][0..blk_per_mat]);
                try copyScaleF32(ds.bytes, ds.dtype, dn_sc_all[e * one_dn_sc ..][0..blk_per_mat]);

                try up.upload(e * one_up_words * 4, std.mem.sliceAsBytes(up_words));
                try down.upload(e * one_dn_words * 4, std.mem.sliceAsBytes(dn_words));
            }
            var up_scale = try C.DeviceBuffer.fromHost(b.driver, std.mem.sliceAsBytes(up_sc_all));
            errdefer up_scale.free();
            var down_scale = try C.DeviceBuffer.fromHost(b.driver, std.mem.sliceAsBytes(dn_sc_all));
            errdefer down_scale.free();

            return .{
                .up = up,
                .down = down,
                .up_scale = up_scale,
                .down_scale = down_scale,
                .layer_desc = .{
                    .format = .fp8g,
                    .up = up.ptr,
                    .down = down.ptr,
                    .up_scale = up_scale.ptr,
                    .down_scale = down_scale.ptr,
                    .width = I,
                    .dims = H,
                    .experts = E,
                    .limit = 0.0,
                },
            };
        }

        fn copyScaleF32(src: []const u8, dtype: @import("core").safetensors.DType, dst: []f32) !void {
            if (dtype == .f32) {
                if (src.len != dst.len * 4) return error.Qwen4MoeScaleShape;
                for (dst, 0..) |*d, i| d.* = @bitCast(std.mem.readInt(u32, src[4 * i ..][0..4], .little));
            } else if (dtype == .bf16) {
                if (src.len != dst.len * 2) return error.Qwen4MoeScaleShape;
                for (dst, 0..) |*d, i| d.* = @bitCast(@as(u32, std.mem.readInt(u16, src[2 * i ..][0..2], .little)) << 16);
            } else {
                return error.Qwen4MoeScaleDtype;
            }
        }

        fn loadBf16Layer(b: *B, bx: *const Bx, reader: *Reader, pre: []const u8, li: usize, c: *const cfg.Config) !LocalLayer {
            const E = c.num_experts;
            const H = c.hidden;
            const I = c.moe_intermediate;
            var kbuf: [256]u8 = undefined;
            const gu = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.gate_up_proj", .{ pre, li }));
            const dn = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.down_proj", .{ pre, li }));
            if (gu.dtype != .bf16 or dn.dtype != .bf16) return error.Qwen4MoeWeightDtype;
            if (gu.bytes.len != E * 2 * I * H * 2 or dn.bytes.len != E * H * I * 2) return error.Qwen4MoeWeightShape;

            // Upload raw BF16 weights to a temporary buffer and pack on GPU into MMA fragment blocks.
            var up_dst = try C.DeviceBuffer.alloc(b.driver, Bx.pairBytes(E, I, H));
            errdefer up_dst.free();
            var dn_dst = try C.DeviceBuffer.alloc(b.driver, Bx.bytes(E, H, I));
            errdefer dn_dst.free();

            {
                var tmp_gu = try C.DeviceBuffer.fromHost(b.driver, gu.bytes);
                defer tmp_gu.free();
                // gate is rows [0..I) of each [2*I, H] expert; up is rows [I..2*I)
                try bx.packPair(b.stream, tmp_gu.ptr, .{ .stride = 2 * I * H, .ld = H, .n0 = 0, .k0 = 0, .in_out = false }, up_dst.ptr, E, I, H, 0);
                try bx.packPair(b.stream, tmp_gu.ptr, .{ .stride = 2 * I * H, .ld = H, .n0 = I, .k0 = 0, .in_out = false }, up_dst.ptr, E, I, H, 1);
                try b.stream.synchronize();
            }
            {
                var tmp_dn = try C.DeviceBuffer.fromHost(b.driver, dn.bytes);
                defer tmp_dn.free();
                try bx.pack(b.stream, tmp_dn.ptr, .{ .stride = H * I, .ld = I, .n0 = 0, .k0 = 0, .in_out = false }, dn_dst.ptr, E, H, I);
                try b.stream.synchronize();
            }

            return .{
                .up = up_dst,
                .down = dn_dst,
                .layer_desc = .{
                    .format = .bf16,
                    .up = up_dst.ptr,
                    .down = dn_dst.ptr,
                    .width = I,
                    .dims = H,
                    .experts = E,
                    .relu2 = false,
                    .swiglu = true,
                    .limit = 0.0,
                },
            };
        }

        pub fn loadMtpLayer(self: *Self, reader: *Reader) !LocalLayer {
            var sms_i: c_int = 128;
            if (self.backend.context) |ctx| {
                try self.backend.driver.check(self.backend.driver.api.cuDeviceGetAttribute(&sms_i, .multiprocessor_count, ctx.device), "cuDeviceGetAttribute");
            }
            const sms: usize = @intCast(@max(1, sms_i));
            if (self.c.moe_fp8) {
                if (self.fp8_ex == null) self.fp8_ex = try Fx.load(self.backend.driver, sms);
                return loadFp8Layer(self.a, self.backend, reader, "mtp.", 0, self.c);
            } else {
                if (self.bf16_ex == null) self.bf16_ex = try Bx.load(self.backend.driver, sms);
                return loadBf16Layer(self.backend, &(self.bf16_ex.?), reader, "mtp.", 0, self.c);
            }
        }

        pub fn freeLocalLayer(ll: *LocalLayer) void {
            ll.up.free();
            ll.down.free();
            if (ll.up_scale) |*us| us.free();
            if (ll.down_scale) |*ds| ds.free();
        }

        pub fn run(
            self: *Self,
            gpu: anytype,
            scratch: *Scratch,
            moe_w: anytype,
            layer: usize,
            x: Tensor,
        ) !Tensor {
            return self.runWithLocal(gpu, scratch, moe_w, if (self.local_layers[layer]) |*ll| ll else null, layer, x);
        }

        pub fn runLocal(
            self: *Self,
            gpu: anytype,
            scratch: *Scratch,
            ll: *const LocalLayer,
            moe_w: anytype,
            x: Tensor,
        ) !Tensor {
            return self.runWithLocal(gpu, scratch, moe_w, ll, 0, x);
        }

        fn runWithLocal(
            self: *Self,
            gpu: anytype,
            scratch: *Scratch,
            moe_w: anytype,
            local_ll: ?*const LocalLayer,
            layer: usize,
            x: Tensor,
        ) !Tensor {
            const rows = x.rows;
            const H = self.c.hidden;
            const I = self.c.moe_intermediate;
            const E = self.c.num_experts;
            const K = self.c.topk;
            const pairs = rows * K;

            const mark = scratch.used;
            const r_ptok = if (local_ll != null) gpu.prof.begin(.moe_local) else prof.Profiler(C).Token{ .idx = null, .phase = .moe_local, .t0_ns = 0 };
            // 1. Router projection: [rows, H] -> [rows, E] BF16
            // In local decode/verify (rows <= 16), fuse router + shared_gate_proj + shared_up_proj + swiglu + shared_gate
            // into ONE 769-CTA kernel (5 launches -> 1 launch, 100% SM saturation, 1x X read!).
            const logits = try scratch.take(rows, E, .bf16);
            const y_routed = try scratch.take(rows, H, .bf16);
            const y_shared = try scratch.take(rows, H, .bf16);
            const sh_gate = try scratch.take(rows, 1, .bf16);
            const sh_inter: usize = @intCast(moe_w.shared_gate_proj.params.n);
            const remote_can_pp = (local_ll == null and self.client != null and
                self.client.?.pipelineConfig().canInterleave(rows, gpu.in_prefill, false));
            const use_hybrid_seg_graph = (local_ll == null and !gpu.in_prefill and rows <= 16 and
                !remote_can_pp and rows <= self.max_remote_rows and !gpu.prof.active and
                (@hasDecl(@TypeOf(gpu.*), "canCaptureHybridSegmentGraphs") and gpu.canCaptureHybridSegmentGraphs(self.c)));

            if (use_hybrid_seg_graph) {
                // H4 Inter-RPC CUDA Segment Graphs for hybrid AFD decode (allMoeLocal() == false):
                // Captures & replays 3 fixed-pointer segments around the Mac MoE RPC:
                //   1) router_pack   : router GEMV + top-K route + pack_remote + async D2H
                //   2) shared_expert : shared_gate + gate_proj + up_proj + swiglu + down_proj (overlapped with Mac RPC)
                //   3) combine_post  : async H2D y_routed + add_shared_fn
                const client = self.client orelse return error.AfdWorkerRequired;
                const ids_t = try scratch.take(rows, K, .f32);
                const wts_t = try scratch.take(rows, K, .f32);
                const sg = try scratch.take(rows, sh_inter, .bf16);
                const su = try scratch.take(rows, sh_inter, .bf16);
                const sa = try scratch.take(rows, sh_inter, .bf16);
                const y_out = try scratch.take(rows, H, .bf16);

                const ids_bytes = pairs * 4;
                const wts_bytes = pairs * 4;
                const x_bytes = rows * H * 2;
                const total_pack = ids_bytes + wts_bytes + x_bytes;
                if (total_pack > self.host_pack_bytes.len or rows * H > self.host_y.len) return error.Qwen4MoeRemoteRowOverflow;

                const ids_h: []u32 = @as([*]u32, @ptrCast(@alignCast(self.host_pack_bytes.ptr)))[0..pairs];
                const wts_h: []f32 = @as([*]f32, @ptrCast(@alignCast(self.host_pack_bytes.ptr + ids_bytes)))[0..pairs];
                const x_h: []u16 = @as([*]u16, @ptrCast(@alignCast(self.host_pack_bytes.ptr + ids_bytes + wts_bytes)))[0 .. rows * H];
                const y_h = self.host_y[0 .. rows * H];

                var sb = gpu.segGraphBackend();
                const bucket = seg_graph.batchBucket(rows);

                // Segment 1: Router + Route + Pack + D2H
                {
                    const RouterPackBody = struct {
                        moe_self: *Self,
                        g: @TypeOf(gpu),
                        mw: @TypeOf(moe_w),
                        x_t: Tensor,
                        logits_t: Tensor,
                        ids_dev: Tensor,
                        wts_dev: Tensor,
                        ids_host: []u32,
                        wts_host: []f32,
                        x_host: []u16,
                        n_rows: usize,
                        n_pairs: usize,
                        n_h: usize,
                        n_e: usize,
                        n_k: usize,
                        pack_bytes: usize,
                        ids_b: usize,
                        wts_b: usize,
                        x_b: usize,
                        pub fn run(b: @This()) !void {
                            try b.g.project(b.mw.gate, b.x_t, b.logits_t);
                            {
                                var ra: C.Args = .{};
                                ra.add(b.logits_t.buffer.ptr + b.logits_t.offset);
                                ra.add(b.ids_dev.buffer.ptr + b.ids_dev.offset);
                                ra.add(b.wts_dev.buffer.ptr + b.wts_dev.offset);
                                ra.add(@as(c_int, @intCast(b.n_rows)));
                                ra.add(@as(c_int, @intCast(b.n_e)));
                                ra.add(@as(c_int, @intCast(b.n_k)));
                                try C.launch.launch(b.moe_self.route_fn, .{ .grid = .{ .x = @intCast(b.n_rows) }, .block = .{ .x = 256 } }, b.moe_self.backend.stream, &ra);
                            }
                            if (b.moe_self.pack_remote_fn != null and b.moe_self.dev_pack != null) {
                                const dp = b.moe_self.dev_pack.?;
                                var pa: C.Args = .{};
                                pa.add(b.ids_dev.buffer.ptr + b.ids_dev.offset);
                                pa.add(b.wts_dev.buffer.ptr + b.wts_dev.offset);
                                pa.add(b.x_t.buffer.ptr + b.x_t.offset);
                                pa.add(dp.ptr);
                                pa.add(@as(c_int, @intCast(b.n_pairs)));
                                pa.add(@as(c_int, @intCast(b.n_rows * b.n_h)));
                                const tot_u32 = (b.pack_bytes + 3) / 4;
                                try C.launch.launch(b.moe_self.pack_remote_fn.?, .{ .grid = .{ .x = @intCast((tot_u32 + 255) / 256) }, .block = .{ .x = 256 } }, b.moe_self.backend.stream, &pa);
                                try b.moe_self.backend.driver.check(
                                    b.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(b.moe_self.host_pack_bytes.ptr, dp.ptr, b.pack_bytes, b.moe_self.backend.stream.handle),
                                    "qwen4_moe seg pack d2h",
                                );
                            } else {
                                try b.moe_self.backend.driver.check(
                                    b.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(b.ids_host).ptr, b.ids_dev.buffer.ptr + b.ids_dev.offset, b.ids_b, b.moe_self.backend.stream.handle),
                                    "qwen4_moe seg ids d2h",
                                );
                                try b.moe_self.backend.driver.check(
                                    b.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(b.wts_host).ptr, b.wts_dev.buffer.ptr + b.wts_dev.offset, b.wts_b, b.moe_self.backend.stream.handle),
                                    "qwen4_moe seg wts d2h",
                                );
                                try b.moe_self.backend.driver.check(
                                    b.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(b.x_host).ptr, b.x_t.buffer.ptr + b.x_t.offset, b.x_b, b.moe_self.backend.stream.handle),
                                    "qwen4_moe seg x d2h",
                                );
                            }
                        }
                    };
                    const key1: seg_graph.SegmentKey = .{
                        .layer_id = @intCast(layer),
                        .seg_kind = .router_pack,
                        .batch_bucket = bucket,
                        .lane_id = 0,
                    };
                    const sig1 = seg_graph.PointerSignature.fromPtrs(
                        x.buffer.ptr + x.offset,
                        logits.buffer.ptr + logits.offset,
                        ids_t.buffer.ptr + ids_t.offset,
                        wts_t.buffer.ptr + wts_t.offset,
                        if (self.dev_pack) |dp| dp.ptr else @intFromPtr(self.host_pack_bytes.ptr),
                    );
                    _ = try gpu.seg_graphs.runOrCapture(key1, sig1, 0, &sb, RouterPackBody{
                        .moe_self = self,
                        .g = gpu,
                        .mw = moe_w,
                        .x_t = x,
                        .logits_t = logits,
                        .ids_dev = ids_t,
                        .wts_dev = wts_t,
                        .ids_host = ids_h,
                        .wts_host = wts_h,
                        .x_host = x_h,
                        .n_rows = rows,
                        .n_pairs = pairs,
                        .n_h = H,
                        .n_e = E,
                        .n_k = K,
                        .pack_bytes = total_pack,
                        .ids_b = ids_bytes,
                        .wts_b = wts_bytes,
                        .x_b = x_bytes,
                    });
                }
                try self.backend.stream.synchronize();

                // Fire non-blocking Mac MoE RPC (drain response on mid-step GPU error so socket stays synced)
                try client.sendMoe(layer, 0, rows, false, ids_h, wts_h, x_h);
                var lane0_pending = true;
                errdefer if (lane0_pending) {
                    client.recvMoe(0, rows, y_h) catch {};
                };

                // Segment 2: Overlapped GPU Shared Expert while Mac executes routed MoE
                {
                    const SharedBody = struct {
                        g: @TypeOf(gpu),
                        mw: @TypeOf(moe_w),
                        x_t: Tensor,
                        y_sh: Tensor,
                        sh_g: Tensor,
                        sg_t: Tensor,
                        su_t: Tensor,
                        sa_t: Tensor,
                        pub fn run(b: @This()) !void {
                            try runSharedExpertPrealloc(b.g, b.mw, b.x_t, b.y_sh, b.sh_g, b.sg_t, b.su_t, b.sa_t);
                        }
                    };
                    const key2: seg_graph.SegmentKey = .{
                        .layer_id = @intCast(layer),
                        .seg_kind = .shared_expert,
                        .batch_bucket = bucket,
                        .lane_id = 0,
                    };
                    const sig2 = seg_graph.PointerSignature.fromPtrs(
                        x.buffer.ptr + x.offset,
                        y_shared.buffer.ptr + y_shared.offset,
                        sh_gate.buffer.ptr + sh_gate.offset,
                        sg.buffer.ptr + sg.offset,
                        moe_w.shared_gate.weight.ptr,
                    );
                    _ = try gpu.seg_graphs.runOrCapture(key2, sig2, 0, &sb, SharedBody{
                        .g = gpu,
                        .mw = moe_w,
                        .x_t = x,
                        .y_sh = y_shared,
                        .sh_g = sh_gate,
                        .sg_t = sg,
                        .su_t = su,
                        .sa_t = sa,
                    });
                }

                // Receive BF16 routed output from Mac
                lane0_pending = false;
                try client.recvMoe(0, rows, y_h);

                // Segment 3: H2D routed output + fused sigmoid-gated shared add
                {
                    const CombineBody = struct {
                        moe_self: *Self,
                        y_rt: Tensor,
                        y_sh: Tensor,
                        sh_g: Tensor,
                        y_o: Tensor,
                        y_host: []u16,
                        x_b: usize,
                        n_rows: usize,
                        n_h: usize,
                        pub fn run(b: @This()) !void {
                            try b.moe_self.backend.driver.check(
                                b.moe_self.backend.driver.api.cuMemcpyHtoDAsync_v2(b.y_rt.buffer.ptr + b.y_rt.offset, std.mem.sliceAsBytes(b.y_host).ptr, b.x_b, b.moe_self.backend.stream.handle),
                                "qwen4_moe seg y h2d",
                            );
                            var ca: C.Args = .{};
                            ca.add(b.y_rt.buffer.ptr + b.y_rt.offset);
                            ca.add(b.y_sh.buffer.ptr + b.y_sh.offset);
                            ca.add(b.sh_g.buffer.ptr + b.sh_g.offset);
                            ca.add(b.y_o.buffer.ptr + b.y_o.offset);
                            ca.add(@as(c_int, @intCast(b.n_rows)));
                            ca.add(@as(c_int, @intCast(b.n_h)));
                            try C.launch.launch(b.moe_self.add_shared_fn, .{ .grid = .{ .x = @intCast((b.n_h + 255) / 256), .y = @intCast(b.n_rows) }, .block = .{ .x = 256 } }, b.moe_self.backend.stream, &ca);
                        }
                    };
                    const key3: seg_graph.SegmentKey = .{
                        .layer_id = @intCast(layer),
                        .seg_kind = .combine_post,
                        .batch_bucket = bucket,
                        .lane_id = 0,
                    };
                    const sig3 = seg_graph.PointerSignature.fromPtrs(
                        y_routed.buffer.ptr + y_routed.offset,
                        y_shared.buffer.ptr + y_shared.offset,
                        sh_gate.buffer.ptr + sh_gate.offset,
                        y_out.buffer.ptr + y_out.offset,
                        @intFromPtr(y_h.ptr),
                    );
                    _ = try gpu.seg_graphs.runOrCapture(key3, sig3, 0, &sb, CombineBody{
                        .moe_self = self,
                        .y_rt = y_routed,
                        .y_sh = y_shared,
                        .sh_g = sh_gate,
                        .y_o = y_out,
                        .y_host = y_h,
                        .x_b = x_bytes,
                        .n_rows = rows,
                        .n_h = H,
                    });
                }
                _ = mark;
                return y_out;
            }
            const fused_router_sh_ok = (local_ll != null and !gpu.in_prefill and (H & 7) == 0 and
                self.router_sh_dec_r[4] != null and
                moe_w.gate.params.format == .bf16 and moe_w.shared_gate_proj.params.format == .bf16 and
                moe_w.shared_up_proj.params.format == .bf16 and moe_w.shared_gate.params.format == .bf16);
            var sh_act_fused: ?Tensor = null;
            if (fused_router_sh_ok) {
                const sa = try scratch.take(rows, sh_inter, .bf16);
                sh_act_fused = sa;
                var r0: usize = 0;
                while (r0 < rows) : (r0 += 16) {
                    const chunk = @min(@as(usize, 16), rows - r0);
                    const dec_r_idx: usize = if (chunk == 1) 0 else if (chunk == 2) 1 else if (chunk <= 4) 2 else if (chunk <= 8) 3 else 4;
                    const rsh_fn = self.router_sh_dec_r[dec_r_idx] orelse self.router_sh_dec_r[4].?;
                    var a: C.Args = .{};
                    a.add(x.buffer.ptr + x.offset + r0 * H * 2);
                    a.add(moe_w.gate.weight.ptr);
                    a.add(moe_w.shared_gate_proj.weight.ptr);
                    a.add(moe_w.shared_up_proj.weight.ptr);
                    a.add(moe_w.shared_gate.weight.ptr);
                    a.add(logits.buffer.ptr + logits.offset + r0 * E * 2);
                    a.add(sa.buffer.ptr + sa.offset + r0 * sh_inter * 2);
                    a.add(sh_gate.buffer.ptr + sh_gate.offset + r0 * 2);
                    a.add(@as(c_int, @intCast(chunk)));
                    a.add(@as(c_int, @intCast(H)));
                    a.add(@as(c_int, @intCast(E)));
                    a.add(@as(c_int, @intCast(sh_inter)));
                    try C.launch.launch(rsh_fn, .{
                        .grid = .{ .x = @intCast(E + sh_inter + 1) },
                        .block = .{ .x = 256 },
                    }, self.backend.stream, &a);
                }
            } else {
                try gpu.project(moe_w.gate, x, logits);
            }

            // Launch shared expert concurrently on sh_stream during local prefill (overlapped with route + routed MoE;
            // main stream makes zero cuBLASLt calls between here and ev_join so lt_workspace is exclusively owned by sh_stream).
            const overlap_shared = (local_ll != null and gpu.in_prefill and self.sh_stream != null and self.ev_fork != null and self.ev_join != null);
            var shared_in_flight = false;
            errdefer if (shared_in_flight) {
                if (self.sh_stream) |ss| ss.synchronize() catch {};
            };
            if (overlap_shared) {
                const main_stream = self.backend.stream;
                const ss = self.sh_stream.?;
                try self.ev_fork.?.record(main_stream);
                try ss.wait(self.ev_fork.?);
                self.backend.stream = ss;
                defer self.backend.stream = main_stream;
                shared_in_flight = true;
                try runSharedExpert(gpu, scratch, moe_w, x, y_shared, sh_gate);
                try self.ev_join.?.record(ss);
            }

            // 2. Exact top-K routing + BF16-rounded softmax weights
            const ids_t = try scratch.take(rows, K, .f32);
            const wts_t = try scratch.take(rows, K, .f32);
            {
                var a: C.Args = .{};
                a.add(logits.buffer.ptr + logits.offset);
                a.add(ids_t.buffer.ptr + ids_t.offset);
                a.add(wts_t.buffer.ptr + wts_t.offset);
                a.add(@as(c_int, @intCast(rows)));
                a.add(@as(c_int, @intCast(E)));
                a.add(@as(c_int, @intCast(K)));
                try C.launch.launch(self.route_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, self.backend.stream, &a);
            }

            if (local_ll) |ll| {
                // LOCAL GPU MoE path (strictly phase-keyed: decode/verify always uses decode kernel, prefill uses prompt kernel)
                const is_prompt = gpu.in_prefill;
                const act_t = try scratch.take(pairs, I, .bf16);
                const eout_t = try scratch.take(pairs, H, .bf16);
                const in_up: C.experts.Rows = .{ .x = x.buffer.ptr + x.offset, .stride = H, .slots = K };
                const in_dn: C.experts.Rows = .{ .x = act_t.buffer.ptr + act_t.offset, .stride = I, .slots = 0 };
                var used_contig_fp8 = false;
                var inv_rank_ptr: u64 = 0;

                const layer_fp8 = (ll.layer_desc.format == .fp8g);
                const use_fast_dec_fp8 = layer_fp8 and !is_prompt and
                    self.fp8_dec_up_sk4_fn != null and self.fp8_dec_up_red_fn != null and self.fp8_dec_down_sk_fn != null and
                    (H % 128 == 0) and (I % 128 == 0) and ((H / 128) >= 4) and ((I / 128) >= 4);

                if (use_fast_dec_fp8) {
                    const up_kg = H / 32;
                    const up_nb = I / 32;
                    const dn_kg = I / 32;
                    const dn_nb = H / 32;
                    var items_ptr: u64 = 0;
                    var counts_ptr: u64 = 0;
                    var members_ptr: u64 = ids_t.buffer.ptr + ids_t.offset;
                    var max_it: usize = K;
                    if (rows > 1) {
                        const tile: usize = 16;
                        max_it = C.grouped.maxItems(pairs, E, tile);
                        const nblk = (pairs + 1023) / 1024;
                        const members_t = try scratch.take(1, @max(pairs, 1), .f32);
                        const items_t = try scratch.take(1, @max(max_it * 3, 3), .f32);
                        const counts_t = try scratch.take(1, 4, .f32);
                        const rank_t = try scratch.take(1, @max(pairs, 1), .f32);
                        const hist_t = try scratch.take(1, @max(nblk * E, 1), .f32);
                        const plan: C.grouped.Plan = .{
                            .members = members_t.buffer.ptr + members_t.offset,
                            .items = items_t.buffer.ptr + items_t.offset,
                            .counts = counts_t.buffer.ptr + counts_t.offset,
                            .rank = rank_t.buffer.ptr + rank_t.offset,
                            .hist = hist_t.buffer.ptr + hist_t.offset,
                        };
                        try self.router.route(self.backend.stream, ids_t.buffer.ptr + ids_t.offset, pairs, E, tile, plan);
                        items_ptr = plan.items;
                        counts_ptr = plan.counts;
                        members_ptr = plan.members;
                    }
                    if (rows >= 3 and self.fp8_dec_up_fused_fn != null) {
                        // 0-ULP bit-identical fused UP + SwiGLU (zero part_up VRAM traffic, zero reduce launch)
                        const up_grid = @min(max_it * up_nb, @as(usize, 4096));
                        var a: C.Args = .{};
                        a.add(in_up.x);
                        a.add(@as(c_int, @intCast(in_up.stride)));
                        a.add(@as(c_int, @intCast(in_up.slots)));
                        a.add(ll.layer_desc.up);
                        a.add(ll.layer_desc.up_scale);
                        a.add(@as(c_int, @intCast(up_kg)));
                        a.add(@as(c_int, @intCast(up_nb)));
                        a.add(items_ptr);
                        a.add(counts_ptr);
                        a.add(members_ptr);
                        a.add(act_t.buffer.ptr + act_t.offset);
                        a.add(@as(c_int, @intCast(I)));
                        a.add(ll.layer_desc.limit);
                        a.add(@as(c_int, -1));
                        try C.launch.launch(self.fp8_dec_up_fused_fn.?, .{
                            .grid = .{ .x = @intCast(up_grid) },
                            .block = .{ .x = 128 },
                        }, self.backend.stream, &a);
                    } else {
                        const part_up_t = try scratch.take(4 * pairs, 2 * I, .f32);
                        const part_up_ptr = part_up_t.buffer.ptr + part_up_t.offset;
                        // 1. All-188-SM Split-K=4x4 FP8 UP (512 CTAs at B=1..2)
                        {
                            const up_grid = @min(max_it * up_nb * 4, @as(usize, 4096));
                            var a: C.Args = .{};
                            a.add(in_up.x);
                            a.add(@as(c_int, @intCast(in_up.stride)));
                            a.add(@as(c_int, @intCast(in_up.slots)));
                            a.add(ll.layer_desc.up);
                            a.add(ll.layer_desc.up_scale);
                            a.add(@as(c_int, @intCast(up_kg)));
                            a.add(@as(c_int, @intCast(up_nb)));
                            a.add(items_ptr);
                            a.add(counts_ptr);
                            a.add(members_ptr);
                            a.add(part_up_ptr);
                            a.add(@as(c_int, @intCast(I)));
                            a.add(@as(c_int, @intCast(pairs)));
                            a.add(@as(c_int, -1));
                            try C.launch.launch(self.fp8_dec_up_sk4_fn.?, .{
                                .grid = .{ .x = @intCast(up_grid) },
                                .block = .{ .x = 128 },
                            }, self.backend.stream, &a);
                        }
                        // 2. Deterministic Split-K Reduce + exact SwiGLU
                        {
                            var a: C.Args = .{};
                            a.add(part_up_ptr);
                            a.add(act_t.buffer.ptr + act_t.offset);
                            a.add(@as(c_int, @intCast(pairs)));
                            a.add(@as(c_int, @intCast(I)));
                            a.add(ll.layer_desc.limit);
                            try C.launch.launch(self.fp8_dec_up_red_fn.?, .{
                                .grid = .{ .x = @intCast((I + 127) / 128), .y = @intCast(pairs) },
                                .block = .{ .x = 128 },
                            }, self.backend.stream, &a);
                        }
                    }
                    // 3. All-188-SM Split-K FP8 DOWN (512 CTAs at B=1, zero reduce kernel!)
                    {
                        const dn_grid = @min(max_it * dn_nb, @as(usize, 4096));
                        var a: C.Args = .{};
                        a.add(in_dn.x);
                        a.add(@as(c_int, @intCast(in_dn.stride)));
                        a.add(@as(c_int, @intCast(K)));
                        a.add(ll.layer_desc.down);
                        a.add(ll.layer_desc.down_scale);
                        a.add(@as(c_int, @intCast(dn_kg)));
                        a.add(@as(c_int, @intCast(dn_nb)));
                        a.add(items_ptr);
                        a.add(counts_ptr);
                        a.add(members_ptr);
                        a.add(eout_t.buffer.ptr + eout_t.offset);
                        a.add(@as(c_int, @intCast(H)));
                        a.add(@as(c_int, -1));
                        try C.launch.launch(self.fp8_dec_down_sk_fn.?, .{
                            .grid = .{ .x = @intCast(dn_grid) },
                            .block = .{ .x = 128 },
                        }, self.backend.stream, &a);
                    }
                } else {
                    const tile: usize = if (is_prompt) 64 else 16;
                    const max_it = C.grouped.maxItems(pairs, E, tile);
                    const nblk = (pairs + 1023) / 1024;
                    const members_t = try scratch.take(1, @max(pairs, 1), .f32);
                    const items_t = try scratch.take(1, @max(max_it * 3, 3), .f32);
                    const counts_t = try scratch.take(1, 4, .f32);
                    const rank_t = try scratch.take(1, @max(pairs, 1), .f32);
                    const hist_t = try scratch.take(1, @max(nblk * E, 1), .f32);
                    const plan: C.grouped.Plan = .{
                        .members = members_t.buffer.ptr + members_t.offset,
                        .items = items_t.buffer.ptr + items_t.offset,
                        .counts = counts_t.buffer.ptr + counts_t.offset,
                        .rank = rank_t.buffer.ptr + rank_t.offset,
                        .hist = hist_t.buffer.ptr + hist_t.offset,
                    };
                    try self.router.route(self.backend.stream, ids_t.buffer.ptr + ids_t.offset, pairs, E, tile, plan);
                    inv_rank_ptr = plan.rank;

                    if (layer_fp8) {
                        const use_fast_fp8 = is_prompt and self.fp8_prompt_up_fn != null and self.fp8_prompt_down_fn != null and self.invert_members_fn != null and self.combine_add_shared_ranked_fn != null and ((H & 7) == 0) and ((I / 32) % 2 == 0) and ((H / 32) % 4 == 0);
                        if (use_fast_fp8) {
                            used_contig_fp8 = true;
                            const up_nb = I / 32;
                            const up_grid = @min(max_it * (up_nb / 2), self.fp8_prompt_up_res);
                            if (up_grid >= 1) {
                                var a: C.Args = .{};
                                a.add(in_up.x);
                                a.add(@as(i32, @intCast(in_up.stride)));
                                a.add(@as(i32, @intCast(in_up.slots)));
                                a.add(ll.layer_desc.up);
                                a.add(ll.layer_desc.up_scale);
                                a.add(@as(i32, @intCast(H / 32)));
                                a.add(@as(i32, @intCast(up_nb)));
                                for ([_]u64{ plan.items, plan.counts, plan.members, act_t.buffer.ptr + act_t.offset }) |v| a.add(v);
                                a.add(@as(i32, @intCast(I)));
                                a.add(ll.layer_desc.limit);
                                a.add(@as(i32, -1));
                                try C.launch.launch(self.fp8_prompt_up_fn.?, .{ .grid = .{ .x = @intCast(up_grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, self.backend.stream, &a);
                            }
                            const dn_nb = H / 32;
                            const dn_grid = @min(max_it * (dn_nb / 4), self.fp8_prompt_down_res);
                            if (dn_grid >= 1) {
                                var a: C.Args = .{};
                                a.add(in_dn.x);
                                a.add(@as(i32, @intCast(in_dn.stride)));
                                a.add(@as(i32, 0));
                                a.add(ll.layer_desc.down);
                                a.add(ll.layer_desc.down_scale);
                                a.add(@as(i32, @intCast(I / 32)));
                                a.add(@as(i32, @intCast(dn_nb)));
                                for ([_]u64{ plan.items, plan.counts, plan.members, eout_t.buffer.ptr + eout_t.offset }) |v| a.add(v);
                                a.add(@as(i32, @intCast(H)));
                                a.add(@as(f32, 0.0));
                                a.add(@as(i32, -1));
                                try C.launch.launch(self.fp8_prompt_down_fn.?, .{ .grid = .{ .x = @intCast(dn_grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, self.backend.stream, &a);
                            }
                            // Invert members -> rank_t for contiguous sorted eout combine (~0.004 ms/layer)
                            if (pairs > 0) {
                                var ia: C.Args = .{};
                                ia.add(plan.members);
                                ia.add(plan.rank);
                                ia.add(@as(c_int, @intCast(pairs)));
                                try C.launch.launch(self.invert_members_fn.?, .{
                                    .grid = .{ .x = @intCast((pairs + 255) / 256) },
                                    .block = .{ .x = 256 },
                                }, self.backend.stream, &ia);
                            }
                        } else {
                            try self.fp8_ex.?.run(self.backend.stream, .up, in_up, ll.layer_desc, plan, is_prompt, act_t.buffer.ptr + act_t.offset, max_it, -1);
                            try self.fp8_ex.?.run(self.backend.stream, .down_bf16, in_dn, ll.layer_desc, plan, is_prompt, eout_t.buffer.ptr + eout_t.offset, max_it, -1);
                        }
                    } else {
                        try self.bf16_ex.?.run(self.backend.stream, is_prompt, .up, in_up, ll.layer_desc, plan, act_t.buffer.ptr + act_t.offset, max_it, -1);
                        try self.bf16_ex.?.run(self.backend.stream, is_prompt, .down_bf16, in_dn, ll.layer_desc, plan, eout_t.buffer.ptr + eout_t.offset, max_it, -1);
                    }
                }

                // Shared expert on GPU (either already overlapped on sh_stream, fused gate+up+swiglu, or run serially here)
                if (overlap_shared) {
                    try self.backend.stream.wait(self.ev_join.?);
                    shared_in_flight = false;
                } else if (sh_act_fused) |sa| {
                    try gpu.project(moe_w.shared_down_proj, sa, y_shared);
                } else {
                    try runSharedExpert(gpu, scratch, moe_w, x, y_shared, sh_gate);
                }

                if (used_contig_fp8) {
                    var a: C.Args = .{};
                    a.add(eout_t.buffer.ptr + eout_t.offset);
                    a.add(inv_rank_ptr);
                    a.add(wts_t.buffer.ptr + wts_t.offset);
                    a.add(y_shared.buffer.ptr + y_shared.offset);
                    a.add(sh_gate.buffer.ptr + sh_gate.offset);
                    a.add(y_routed.buffer.ptr + y_routed.offset);
                    a.add(@as(c_int, @intCast(rows)));
                    a.add(@as(c_int, @intCast(H)));
                    a.add(@as(c_int, @intCast(K)));
                    try C.launch.launch(self.combine_add_shared_ranked_fn.?, .{
                        .grid = .{ .x = @intCast((H / 8 + 127) / 128), .y = @intCast(rows) },
                        .block = .{ .x = 128 },
                    }, self.backend.stream, &a);
                    gpu.prof.end(r_ptok);
                    _ = mark;
                    return y_routed;
                }

                // Fused uint4 0-ULP combine + sigmoid-gated shared expert add (eliminates y_routed round-trip)
                if ((H & 7) == 0) {
                    if (self.combine_add_shared_fn) |cas_fn| {
                        var a: C.Args = .{};
                        a.add(eout_t.buffer.ptr + eout_t.offset);
                        a.add(wts_t.buffer.ptr + wts_t.offset);
                        a.add(y_shared.buffer.ptr + y_shared.offset);
                        a.add(sh_gate.buffer.ptr + sh_gate.offset);
                        a.add(y_routed.buffer.ptr + y_routed.offset);
                        a.add(@as(c_int, @intCast(rows)));
                        a.add(@as(c_int, @intCast(H)));
                        a.add(@as(c_int, @intCast(K)));
                        try C.launch.launch(cas_fn, .{
                            .grid = .{ .x = @intCast((H / 8 + 127) / 128), .y = @intCast(rows) },
                            .block = .{ .x = 128 },
                        }, self.backend.stream, &a);
                        gpu.prof.end(r_ptok);
                        _ = mark;
                        return y_routed;
                    }
                }

                // Fallback: separate combine + add_shared
                {
                    var a: C.Args = .{};
                    a.add(eout_t.buffer.ptr + eout_t.offset);
                    a.add(wts_t.buffer.ptr + wts_t.offset);
                    a.add(y_routed.buffer.ptr + y_routed.offset);
                    a.add(@as(c_int, @intCast(rows)));
                    a.add(@as(c_int, @intCast(H)));
                    a.add(@as(c_int, @intCast(K)));
                    try C.launch.launch(self.combine_fn, .{ .grid = .{ .x = @intCast((H + 255) / 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.backend.stream, &a);
                }
            } else {
                // REMOTE Mac Metal 4 path using shared H5 two-lane pipeline (`afd_pipeline.zig`)
                // with per-lane pinned D2H/H2D overlap and GPU shared_expert overlap!
                // Sub-chunks automatically if `rows > max_remote_rows` so large prefill passes work at any K < 40.
                const client = self.client orelse return error.AfdWorkerRequired;
                if (self.max_remote_rows == 0) return error.Qwen4MoeRemoteRowOverflow;
                const pipe_cfg = client.pipelineConfig();
                var shared_done = false;
                var r0: usize = 0;
                while (r0 < rows) {
                    const chunk_rows = @min(self.max_remote_rows, rows - r0);
                    const chunk_pairs = chunk_rows * K;
                    const ids_bytes = chunk_pairs * 4;
                    const wts_bytes = chunk_pairs * 4;
                    const x_bytes = chunk_rows * H * 2;
                    const total_pack = ids_bytes + wts_bytes + x_bytes;
                    if (total_pack > self.host_pack_bytes.len or chunk_rows * H > self.host_y.len) return error.Qwen4MoeRemoteRowOverflow;

                    const ids_all: []u32 = @as([*]u32, @ptrCast(@alignCast(self.host_pack_bytes.ptr)))[0..chunk_pairs];
                    const wts_all: []f32 = @as([*]f32, @ptrCast(@alignCast(self.host_pack_bytes.ptr + ids_bytes)))[0..chunk_pairs];
                    const x_all: []u16 = @as([*]u16, @ptrCast(@alignCast(self.host_pack_bytes.ptr + ids_bytes + wts_bytes)))[0 .. chunk_rows * H];
                    const y_all = self.host_y[0 .. chunk_rows * H];

                    const can_pp = pipe_cfg.canInterleave(chunk_rows, gpu.in_prefill, false);
                    const ranges = afd_pipe.splitRows(chunk_rows, pipe_cfg.min_rows, can_pp);
                    var pipe = afd_pipe.TwoLanePipeline(usize).init(can_pp);

                    const Hooks = struct {
                        moe_self: *Self,
                        g: @TypeOf(gpu),
                        sc: *Scratch,
                        mw: @TypeOf(moe_w),
                        x_t: Tensor,
                        ids_dev: Tensor,
                        wts_dev: Tensor,
                        y_rt: Tensor,
                        y_sh: Tensor,
                        sh_g: Tensor,
                        ids_h: []u32,
                        wts_h: []f32,
                        x_h: []u16,
                        y_h: []u16,
                        client_ptr: *afd.Client,
                        shared_flag: *bool,
                        chunk_r0: usize,
                        n_h: usize,
                        n_k: usize,
                        use_single_pack: bool,

                        pub fn gpuPrepLane(hk: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                            const t_d2h0 = if (hk.g.prof.active) prof.nowNs() else 0;
                            const abs_r0 = hk.chunk_r0 + lane.row0;
                            const l_pairs = lane.rows * hk.n_k;
                            const l_ids_b = l_pairs * 4;
                            const l_wts_b = l_pairs * 4;
                            const l_x_b = lane.rows * hk.n_h * 2;
                            const l_ids_dev_off = hk.ids_dev.offset + abs_r0 * hk.n_k * 4;
                            const l_wts_dev_off = hk.wts_dev.offset + abs_r0 * hk.n_k * 4;
                            const l_x_dev_off = hk.x_t.offset + abs_r0 * hk.n_h * 2;

                            if (hk.use_single_pack and hk.moe_self.pack_remote_fn != null and hk.moe_self.dev_pack != null) {
                                const dp = hk.moe_self.dev_pack.?;
                                const l_total = l_ids_b + l_wts_b + l_x_b;
                                var a: C.Args = .{};
                                a.add(hk.ids_dev.buffer.ptr + l_ids_dev_off);
                                a.add(hk.wts_dev.buffer.ptr + l_wts_dev_off);
                                a.add(hk.x_t.buffer.ptr + l_x_dev_off);
                                a.add(dp.ptr);
                                a.add(@as(c_int, @intCast(l_pairs)));
                                a.add(@as(c_int, @intCast(lane.rows * hk.n_h)));
                                const tot_u32 = (l_total + 3) / 4;
                                try C.launch.launch(hk.moe_self.pack_remote_fn.?, .{ .grid = .{ .x = @intCast((tot_u32 + 255) / 256) }, .block = .{ .x = 256 } }, hk.moe_self.backend.stream, &a);
                                try hk.moe_self.backend.driver.check(
                                    hk.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(hk.moe_self.host_pack_bytes.ptr, dp.ptr, l_total, hk.moe_self.backend.stream.handle),
                                    "qwen4_moe pack d2h",
                                );
                            } else {
                                const ids_slice = hk.ids_h[lane.row0 * hk.n_k ..][0..l_pairs];
                                const wts_slice = hk.wts_h[lane.row0 * hk.n_k ..][0..l_pairs];
                                const x_slice = hk.x_h[lane.row0 * hk.n_h ..][0 .. lane.rows * hk.n_h];
                                try hk.moe_self.backend.driver.check(
                                    hk.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(ids_slice).ptr, hk.ids_dev.buffer.ptr + l_ids_dev_off, l_ids_b, hk.moe_self.backend.stream.handle),
                                    "qwen4_moe ids d2h",
                                );
                                try hk.moe_self.backend.driver.check(
                                    hk.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(wts_slice).ptr, hk.wts_dev.buffer.ptr + l_wts_dev_off, l_wts_b, hk.moe_self.backend.stream.handle),
                                    "qwen4_moe wts d2h",
                                );
                                try hk.moe_self.backend.driver.check(
                                    hk.moe_self.backend.driver.api.cuMemcpyDtoHAsync_v2(std.mem.sliceAsBytes(x_slice).ptr, hk.x_t.buffer.ptr + l_x_dev_off, l_x_b, hk.moe_self.backend.stream.handle),
                                    "qwen4_moe x d2h",
                                );
                            }
                            try hk.moe_self.backend.stream.synchronize();
                            if (hk.g.prof.active) hk.g.prof.addHostOnly(.moe_remote_d2h, (prof.nowNs() -| t_d2h0) / 1000);
                        }

                        pub fn sendMoe(hk: *@This(), lid: usize, lane: afd_pipe.LaneRange) !usize {
                            const l_pairs = lane.rows * hk.n_k;
                            const ids_slice = hk.ids_h[lane.row0 * hk.n_k ..][0..l_pairs];
                            const wts_slice = hk.wts_h[lane.row0 * hk.n_k ..][0..l_pairs];
                            const x_slice = hk.x_h[lane.row0 * hk.n_h ..][0 .. lane.rows * hk.n_h];
                            try hk.client_ptr.sendMoe(lid, lane.lane, lane.rows, hk.g.in_prefill, ids_slice, wts_slice, x_slice);
                            return lane.rows;
                        }

                        pub fn gpuShared(hk: *@This(), lid: usize, _: afd_pipe.LaneRange) !void {
                            if (hk.shared_flag.*) return;
                            hk.shared_flag.* = true;
                            const sh_i: usize = @intCast(hk.mw.shared_gate_proj.params.n);
                            const sg_t = try hk.sc.take(hk.x_t.rows, sh_i, .bf16);
                            const su_t = try hk.sc.take(hk.x_t.rows, sh_i, .bf16);
                            const sa_t = try hk.sc.take(hk.x_t.rows, sh_i, .bf16);
                            if (!hk.g.in_prefill and hk.x_t.rows <= 16 and !hk.g.prof.active and
                                (@hasDecl(@TypeOf(hk.g.*), "canCaptureHybridSegmentGraphs") and hk.g.canCaptureHybridSegmentGraphs(hk.moe_self.c)))
                            {
                                var sb = hk.g.segGraphBackend();
                                const ShBody = struct {
                                    g_ref: @TypeOf(hk.g),
                                    mw_ref: @TypeOf(hk.mw),
                                    x_ref: Tensor,
                                    y_ref: Tensor,
                                    sg_ref: Tensor,
                                    g0: Tensor,
                                    u0: Tensor,
                                    a0: Tensor,
                                    pub fn run(b: @This()) !void {
                                        try runSharedExpertPrealloc(b.g_ref, b.mw_ref, b.x_ref, b.y_ref, b.sg_ref, b.g0, b.u0, b.a0);
                                    }
                                };
                                const skey: seg_graph.SegmentKey = .{
                                    .layer_id = @intCast(lid),
                                    .seg_kind = .shared_expert,
                                    .batch_bucket = seg_graph.batchBucket(hk.x_t.rows),
                                    .lane_id = 0,
                                };
                                const psig = seg_graph.PointerSignature.fromPtrs(
                                    hk.x_t.buffer.ptr + hk.x_t.offset,
                                    hk.y_sh.buffer.ptr + hk.y_sh.offset,
                                    hk.sh_g.buffer.ptr + hk.sh_g.offset,
                                    sg_t.buffer.ptr + sg_t.offset,
                                    hk.mw.shared_gate.weight.ptr,
                                );
                                _ = try hk.g.seg_graphs.runOrCapture(skey, psig, 0, &sb, ShBody{
                                    .g_ref = hk.g,
                                    .mw_ref = hk.mw,
                                    .x_ref = hk.x_t,
                                    .y_ref = hk.y_sh,
                                    .sg_ref = hk.sh_g,
                                    .g0 = sg_t,
                                    .u0 = su_t,
                                    .a0 = sa_t,
                                });
                            } else {
                                try runSharedExpertPrealloc(hk.g, hk.mw, hk.x_t, hk.y_sh, hk.sh_g, sg_t, su_t, sa_t);
                            }
                        }

                        pub fn recvMoe(hk: *@This(), _: usize, lane: afd_pipe.LaneRange, n_rows: usize) !void {
                            const t_net0 = if (hk.g.prof.active) prof.nowNs() else 0;
                            const y_slice = hk.y_h[lane.row0 * hk.n_h ..][0 .. n_rows * hk.n_h];
                            try hk.client_ptr.recvMoe(lane.lane, n_rows, y_slice);
                            if (hk.g.prof.active) hk.g.prof.addHostOnly(.moe_remote_net_sh, (prof.nowNs() -| t_net0) / 1000);
                        }

                        pub fn gpuFinishLane(hk: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                            const t_h2d0 = if (hk.g.prof.active) prof.nowNs() else 0;
                            const abs_r0 = hk.chunk_r0 + lane.row0;
                            const l_y_dev_off = hk.y_rt.offset + abs_r0 * hk.n_h * 2;
                            const y_slice = hk.y_h[lane.row0 * hk.n_h ..][0 .. lane.rows * hk.n_h];
                            try hk.moe_self.backend.driver.check(
                                hk.moe_self.backend.driver.api.cuMemcpyHtoDAsync_v2(hk.y_rt.buffer.ptr + l_y_dev_off, std.mem.sliceAsBytes(y_slice).ptr, lane.rows * hk.n_h * 2, hk.moe_self.backend.stream.handle),
                                "qwen4_moe y h2d",
                            );
                            if (hk.g.prof.active) hk.g.prof.addHostOnly(.moe_remote_h2d, (prof.nowNs() -| t_h2d0) / 1000);
                        }
                    };

                    var hooks: Hooks = .{
                        .moe_self = self,
                        .g = gpu,
                        .sc = scratch,
                        .mw = moe_w,
                        .x_t = x,
                        .ids_dev = ids_t,
                        .wts_dev = wts_t,
                        .y_rt = y_routed,
                        .y_sh = y_shared,
                        .sh_g = sh_gate,
                        .ids_h = ids_all,
                        .wts_h = wts_all,
                        .x_h = x_all,
                        .y_h = y_all,
                        .client_ptr = client,
                        .shared_flag = &shared_done,
                        .chunk_r0 = r0,
                        .n_h = H,
                        .n_k = K,
                        .use_single_pack = !can_pp,
                    };
                    _ = try pipe.stepLayerTwoLane(layer, ranges, &hooks, &afd.global_stats);
                    r0 += chunk_rows;
                }
            }

            // 4. Final output: y_out = bf16(y_routed + bf16(bf16(sigmoid(sh_gate)) * y_shared))
            const y_out = try scratch.take(rows, H, .bf16);
            {
                var a: C.Args = .{};
                a.add(y_routed.buffer.ptr + y_routed.offset);
                a.add(y_shared.buffer.ptr + y_shared.offset);
                a.add(sh_gate.buffer.ptr + sh_gate.offset);
                a.add(y_out.buffer.ptr + y_out.offset);
                a.add(@as(c_int, @intCast(rows)));
                a.add(@as(c_int, @intCast(H)));
                try C.launch.launch(self.add_shared_fn, .{ .grid = .{ .x = @intCast((H + 255) / 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, self.backend.stream, &a);
            }
            if (local_ll != null) gpu.prof.end(r_ptok);
            // Copy y_out down to scratch mark so caller's scratch stays compact? No, finishLayer rewinds after writeback!
            _ = mark;
            return y_out;
        }

        fn runSharedExpertPrealloc(gpu: anytype, moe_w: anytype, x: Tensor, y_shared: Tensor, sh_gate: Tensor, sg: Tensor, su: Tensor, sa: Tensor) !void {
            try gpu.project(moe_w.shared_gate, x, sh_gate);
            try gpu.project(moe_w.shared_gate_proj, x, sg);
            try gpu.project(moe_w.shared_up_proj, x, su);
            try gpu.swiglu(sg, su, sa);
            try gpu.project(moe_w.shared_down_proj, sa, y_shared);
        }

        fn runSharedExpert(gpu: anytype, scratch: *Scratch, moe_w: anytype, x: Tensor, y_shared: Tensor, sh_gate: Tensor) !void {
            const rows = x.rows;
            const sh_inter: usize = @intCast(moe_w.shared_gate_proj.params.n);
            const sg = try scratch.take(rows, sh_inter, .bf16);
            const su = try scratch.take(rows, sh_inter, .bf16);
            const sa = try scratch.take(rows, sh_inter, .bf16);
            try runSharedExpertPrealloc(gpu, moe_w, x, y_shared, sh_gate, sg, su, sa);
        }
    };
}
