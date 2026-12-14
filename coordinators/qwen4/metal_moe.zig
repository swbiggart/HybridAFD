// SPDX-License-Identifier: Apache-2.0
//! Optimized standalone Apple Silicon Metal 4 MoE + BF16 GEMV/MMA projection engine for Qwen4-35B-A3B.
//!
//! Zero CPU-GPU syncs per layer:
//! - Decode/verify (`!in_prefill`): vectorized uint4 GEMV (r1/r2/r4/r8) + TG K-split for small-N
//!   dense/HC/router projections, plus tuned swizzled MoE (`sg=2,rps=1/2` gate_up_glu + `sg=2,rps=2`
//!   down_combine fused with shared-expert down+add).
//! - Prefill (`in_prefill`): Metal 4 NAX dense/HC/MoE GEMMs (`BM=64, BN=64/128, BK=64`) on M5+
//!   with simdgroup MMA fallback (`BM=16, BN=32, BK=64`) on earlier Apple Silicon.
//! - Loads unmodified official Hugging Face `Qwen4-35B-A3B` BF16 expert tensors directly into Metal
//!   unified shared buffers with zero conversion and zero repacking.
const std = @import("std");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const afd = @import("cuda_afd.zig");
const qwen4_fatbins = @import("qwen4_fatbins");

fn envDisableNax() bool {
    const v = std.c.getenv("HYBRIDAFD_DISABLE_NAX") orelse return false;
    const s = std.mem.span(v);
    return s.len > 0 and s[0] != '0';
}

pub fn Moe(comptime M: type) type {
    const B = @import("metal_storage.zig").Backend(M);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;

    return struct {
        const Self = @This();

        pub const GemvArgs = extern struct {
            M: u32,
            N: u32,
            K: u32,
            dst_stride: u32,
            col_off: u32,
            split_k: u32,
        };

        pub const MoeArgs = extern struct {
            rows: u32,
            hidden: u32,
            inter: u32,
            num_experts: u32,
            topk: u32,
            n_tiles: u32,
        };

        pub const MtpArgs = extern struct {
            rows: u32,
            width: u32,
            streams: u32,
            eps: f32,
        };

        pub const HcOpsArgs = extern struct {
            rows: u32,
            hidden: u32,
            streams: u32,
            cols: u32,
            flag: u32,
            gate_stride: u32,
            gate_dim: u32,
            eps: f32,
        };

        pub const GdnPrefillArgs = extern struct {
            rows: u32,
            nk: u32,
            nv: u32,
            norm_round: u32,
            conv_round: u32,
            gate_is_sigmoid: u32,
            eps: f32,
            pad: u32 = 0,
        };

        pub const QsaStoreArgs = extern struct {
            rows: u32,
            start: u32,
            proj_width: u32,
            kv_width: u32,
            val_col_off: u32,
            idx_col_off: u32,
            idx_dim: u32,
            pad: u32 = 0,
        };

        pub const QsaStorePagedArgs = extern struct {
            rows: u32,
            start: u32,
            proj_width: u32,
            kv_width: u32,
            val_col_off: u32,
            idx_col_off: u32,
            idx_dim: u32,
            pad: u32 = 0,
            page_bytes: u64,
        };

        pub const QsaPoolPagedArgs = extern struct {
            first_pool: u32,
            pool_count: u32,
            idx_dim: u32,
            ratio: u32,
            rotary: u32,
            eps: f32,
            page_bytes: u64,
        };

        pub const QsaScoresPagedArgs = extern struct {
            rows: u32,
            nb: u32,
            hi: u32,
            ratio: u32,
            top: u32,
            pad: u32 = 0,
            page_bytes: u64,
        };

        pub const QsaPartsPagedArgs = extern struct {
            rows: u32,
            heads: u32,
            kvh: u32,
            ids_stride: u32,
            parts: u32,
            scale: f32,
            page_bytes: u64,
        };

        /// A single slot's immutable table view for the active pass. All offsets
        /// are relative to the backing pool, including when page zero is unowned.
        pub const QsaPages = struct {
            backing: M.Buffer,
            layers: @import("state.zig").PagedLayerOffsets,
            table: M.Buffer,
            table_off: usize,
            page_bytes: u64,
            pool_rows: u32,
        };

        pub const QsaFlashArgs = extern struct {
            rows: u32,
            heads: u32,
            kvh: u32,
            ids_stride: u32,
            scale: f32,
            pad: [3]u32 = .{ 0, 0, 0 },
        };

        pub const IdxScoreArgs = extern struct {
            rows: u32,
            nb: u32,
            hi: u32,
            top: u32,
        };

        pub const GdnWyArgs = extern struct {
            rows: u32,
            nk: u32,
            nv: u32,
            n_chunks: u32,
            norm_round: u32,
            conv_round: u32,
            gate_is_sigmoid: u32,
            eps: f32,
        };

        pub const LocalLayer = struct {
            gate_up: M.Buffer, // [E, 2*inter, hidden] BF16 or [E, 2, inter, hidden] FP8 E4M3FN
            down: M.Buffer, // [E, hidden, inter] BF16 or FP8 E4M3FN
            gate_up_scale: ?M.Buffer = null, // [E, 2, inter/128, hidden/128] F32 (FP8 only)
            down_scale: ?M.Buffer = null, // [E, hidden/128, inter/128] F32 (FP8 only)
        };

        pub const StageOwner = struct {
            id: M.objc.Id,
            use: u32,
        };

        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        use_nax: bool,
        lib: M.Library,
        gemv: [4]M.Pipeline,
        gemv_wide: [4]M.Pipeline,
        gemv_sk: [4]M.Pipeline,
        gemv_pair_dec: M.Pipeline,
        reduce_sk: M.Pipeline,
        gemm: M.Pipeline,
        gemm_sk: M.Pipeline,
        gemm_k16: M.Pipeline,
        gemm_small_n: M.Pipeline,
        gemm_small_n_pair: M.Pipeline,
        gemm_small_n_pair_nax: ?M.Pipeline = null,
        gemm_nax_64x128: ?M.Pipeline = null,
        gemm_nax_32x64: ?M.Pipeline = null,
        gemm_nax_k16: ?M.Pipeline = null,
        dense_gu_swiglu_nax: ?M.Pipeline = null,
        hc_down_act_nax: ?M.Pipeline = null,
        hc_up_mix_nax: ?M.Pipeline = null,
        hc_wb_norm_dec: M.Pipeline,
        hc_down_act_dec: M.Pipeline,
        hc_up_mix_dec: M.Pipeline,
        shared_gu_swiglu_dec: M.Pipeline,
        shared_dn_add_dec: M.Pipeline,
        copy_u4: M.Pipeline,
        qsa_store_kv: M.Pipeline,
        qsa_store_kv_paged: M.Pipeline,
        qsa_idx_pool_paged: M.Pipeline,
        qsa_idx_scores_paged: M.Pipeline,
        qsa_attn_parts_paged: M.Pipeline,
        moe_route: M.Pipeline,
        moe_build_tiles_bm: M.Pipeline,
        moe_build_tiles_g8: M.Pipeline,
        moe_gu_dec: M.Pipeline,
        moe_dc_dec: M.Pipeline,
        moe_dc_shared_dec: M.Pipeline,
        moe_gu_grp: M.Pipeline,
        moe_dn_grp: M.Pipeline,
        moe_gu_mma: M.Pipeline,
        moe_dn_mma: M.Pipeline,
        moe_gu_nax: ?M.Pipeline = null,
        moe_dn_nax: ?M.Pipeline = null,
        moe_fp8_gu_dec: M.Pipeline,
        moe_fp8_dc_dec: M.Pipeline,
        moe_fp8_dc_shared_dec: M.Pipeline,
        moe_fp8_gu_grp: M.Pipeline,
        moe_fp8_dn_grp: M.Pipeline,
        moe_fp8_gu_mma: M.Pipeline,
        moe_fp8_dn_mma: M.Pipeline,
        moe_fp8_gu_nax: ?M.Pipeline = null,
        moe_fp8_dn_nax: ?M.Pipeline = null,
        moe_combine: M.Pipeline,
        moe_combine_f32: M.Pipeline,
        moe_add_shared: M.Pipeline,
        moe_combine_add_shared: M.Pipeline,
        mtp_rmsnorm: M.Pipeline,
        mtp_add_streams: M.Pipeline,
        mtp_argmax: M.Pipeline,
        hc_norm_fused: M.Pipeline,
        hc_wb_norm_inject: M.Pipeline,
        embed_broadcast: M.Pipeline,
        hc_act: M.Pipeline,
        hc_mix: M.Pipeline,
        hc_writeback: M.Pipeline,
        swiglu_pf: M.Pipeline,
        output_gate_pf: M.Pipeline,
        gdn_prefill: M.Pipeline,
        qsa_flash_nax: ?M.Pipeline = null,
        qsa_flash_nax_paged: ?M.Pipeline = null,
        idx_scores_nax: ?M.Pipeline = null,
        idx_scores_nax_paged: ?M.Pipeline = null,
        gdn_wy_prep: ?M.Pipeline = null,
        gdn_wy_recur: ?M.Pipeline = null,
        gdn_wy_norm_gate: ?M.Pipeline = null,
        sk_scratch: M.Buffer,
        stage_embed: M.Buffer,
        stage_ple: M.Buffer,
        stage_embed_slot: u32 = 0,
        stage_ple_slot: u32 = 0,
        stage_embed_owner: [4]?StageOwner = @splat(null),
        stage_ple_owner: [4]?StageOwner = @splat(null),
        stage_slot_bytes: usize = 0,
        grp_min_rows: usize = 2,
        gdn_wy_scratch: ?M.Buffer = null,
        gdn_wy_scratch_cap: usize = 0,
        reported_paged_flash: bool = false,
        reported_paged_index: bool = false,
        local_layers: []?LocalLayer = &.{},

        pub fn initKernels(a: std.mem.Allocator, b: *B, c: *const cfg.Config) !Self {
            const use_nax = b.device.tensorUnits() and b.device.hasMetal4() and !envDisableNax();
            const full_src = try std.mem.concat(a, u8, &.{
                if (use_nax) "#define HYBRIDAFD_USE_NAX 1\n" else "",
                qwen4_fatbins.nax_frag_metal,
                "\n",
                qwen4_fatbins.kv_pages_h,
                "\n",
                @embedFile("qwen4_metal_kernels.metal"),
            });
            defer a.free(full_src);
            const lib = try M.Library.fromSource(b.device, full_src, M.CompileOptions.mlx());
            errdefer lib.deinit();
            std.log.info("qwen4_metal_moe: prefill backend={s} (gpu_gen={d})", .{
                if (use_nax) "metal4_nax" else "simdgroup_fallback",
                b.device.generation(),
            });

            const sk_scratch = try b.allocate(4 * 1024 * 1024);
            errdefer b.release(sk_scratch);
            const stage_slot_bytes: usize = std.mem.alignForward(usize, @max(c.hidden, @max(c.ple_dim, @as(usize, 2048))) * 128 * 2, 256);
            const stage_embed = try b.allocate(stage_slot_bytes * 4);
            errdefer b.release(stage_embed);
            const stage_ple = try b.allocate(stage_slot_bytes * 4);
            errdefer b.release(stage_ple);
            const grp_min_rows: usize = blk: {
                if (std.c.getenv("AFD_METAL_GRP_MIN_ROWS")) |raw| {
                    if (std.fmt.parseInt(usize, std.mem.span(raw), 10)) |v| {
                        if (v >= 2 and v <= 64) break :blk v;
                    } else |_| {}
                }
                break :blk 16;
            };

            const gemv_names = [_][]const u8{
                "q4_metal_gemv_bf16_r1",
                "q4_metal_gemv_bf16_r2",
                "q4_metal_gemv_bf16_r4",
                "q4_metal_gemv_bf16_r8",
            };
            const gemv_wide_names = [_][]const u8{
                "q4_metal_gemv_bf16_wide_r1",
                "q4_metal_gemv_bf16_wide_r2",
                "q4_metal_gemv_bf16_wide_r4",
                "q4_metal_gemv_bf16_wide_r8",
            };
            const gemv_sk_names = [_][]const u8{
                "q4_metal_gemv_bf16_sk_r1",
                "q4_metal_gemv_bf16_sk_r2",
                "q4_metal_gemv_bf16_sk_r4",
                "q4_metal_gemv_bf16_sk_r8",
            };

            var gemv: [4]M.Pipeline = undefined;
            var gemv_wide: [4]M.Pipeline = undefined;
            var gemv_sk: [4]M.Pipeline = undefined;
            for (0..4) |i| {
                gemv[i] = try M.Pipeline.init(b.device, lib, gemv_names[i], false);
                gemv_wide[i] = try M.Pipeline.init(b.device, lib, gemv_wide_names[i], false);
                gemv_sk[i] = try M.Pipeline.init(b.device, lib, gemv_sk_names[i], false);
            }

            return .{
                .a = a,
                .backend = b,
                .c = c,
                .use_nax = use_nax,
                .lib = lib,
                .gemv = gemv,
                .gemv_wide = gemv_wide,
                .gemv_sk = gemv_sk,
                .gemv_pair_dec = try M.Pipeline.init(b.device, lib, "q4_metal_gemv_bf16_pair_dec", false),
                .reduce_sk = try M.Pipeline.init(b.device, lib, "q4_metal_reduce_sk", false),
                .gemm = try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16", false),
                .gemm_sk = try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_sk", false),
                .gemm_k16 = try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_k16", false),
                .gemm_small_n = try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_small_n", false),
                .gemm_small_n_pair = try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_small_n_pair", false),
                .gemm_small_n_pair_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_small_n_pair_nax", false) else null,
                .gemm_nax_64x128 = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_nax_64x128", false) else null,
                .gemm_nax_32x64 = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_nax_32x64", false) else null,
                .gemm_nax_k16 = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gemm_bf16_nax_k16", false) else null,
                .dense_gu_swiglu_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_dense_gu_swiglu_nax", false) else null,
                .hc_down_act_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_hc_down_act_nax", false) else null,
                .hc_up_mix_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_hc_up_mix_nax", false) else null,
                .hc_wb_norm_dec = try M.Pipeline.init(b.device, lib, "q4_metal_hc_wb_norm_dec", false),
                .hc_down_act_dec = try M.Pipeline.init(b.device, lib, "q4_metal_hc_down_act_dec", false),
                .hc_up_mix_dec = try M.Pipeline.init(b.device, lib, "q4_metal_hc_up_mix_dec", false),
                .shared_gu_swiglu_dec = try M.Pipeline.init(b.device, lib, "q4_metal_shared_gu_swiglu_dec", false),
                .shared_dn_add_dec = try M.Pipeline.init(b.device, lib, "q4_metal_shared_dn_add_dec", false),
                .copy_u4 = try M.Pipeline.init(b.device, lib, "q4_metal_copy_u4", false),
                .qsa_store_kv = try M.Pipeline.init(b.device, lib, "q4_metal_qsa_store_kv", false),
                .qsa_store_kv_paged = try M.Pipeline.init(b.device, lib, "q4_metal_qsa_store_kv_paged", false),
                .qsa_idx_pool_paged = try M.Pipeline.init(b.device, lib, "q4_metal_qsa_idx_pool_paged", false),
                .qsa_idx_scores_paged = try M.Pipeline.init(b.device, lib, "q4_metal_qsa_idx_scores_paged", false),
                .qsa_attn_parts_paged = try M.Pipeline.init(b.device, lib, "q4_metal_qsa_attn_parts_paged", false),
                .moe_route = try M.Pipeline.init(b.device, lib, "q4_metal_moe_route", false),
                .moe_build_tiles_bm = try M.Pipeline.init(b.device, lib, "q4_metal_moe_build_tiles_bm", false),
                .moe_build_tiles_g8 = try M.Pipeline.init(b.device, lib, "q4_metal_moe_build_tiles_g8", false),
                .moe_gu_dec = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_gu_decode", false),
                .moe_dc_dec = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_dc_decode", false),
                .moe_dc_shared_dec = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_dc_shared_dec", false),
                .moe_gu_grp = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_gu_grouped", false),
                .moe_dn_grp = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_dn_grouped", false),
                .moe_gu_mma = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_gu_mma", false),
                .moe_dn_mma = try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_dn_mma", false),
                .moe_gu_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_gu_nax", false) else null,
                .moe_dn_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_bf16_moe_dn_nax", false) else null,
                .moe_fp8_gu_dec = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_gu_decode", false),
                .moe_fp8_dc_dec = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_dc_decode", false),
                .moe_fp8_dc_shared_dec = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_dc_shared_dec", false),
                .moe_fp8_gu_grp = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_gu_grouped", false),
                .moe_fp8_dn_grp = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_dn_grouped", false),
                .moe_fp8_gu_mma = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_gu_mma", false),
                .moe_fp8_dn_mma = try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_dn_mma", false),
                .moe_fp8_gu_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_gu_nax", false) else null,
                .moe_fp8_dn_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_fp8_moe_dn_nax", false) else null,
                .moe_combine = try M.Pipeline.init(b.device, lib, "q4_metal_moe_combine_bf16", false),
                .moe_combine_f32 = try M.Pipeline.init(b.device, lib, "q4_metal_moe_combine_f32", false),
                .moe_add_shared = try M.Pipeline.init(b.device, lib, "q4_metal_moe_add_shared", false),
                .moe_combine_add_shared = try M.Pipeline.init(b.device, lib, "q4_metal_moe_combine_add_shared", false),
                .mtp_rmsnorm = try M.Pipeline.init(b.device, lib, "q4_metal_rmsnorm_bf16", false),
                .mtp_add_streams = try M.Pipeline.init(b.device, lib, "q4_metal_add_streams", false),
                .mtp_argmax = try M.Pipeline.init(b.device, lib, "q4_metal_argmax_bf16", false),
                .hc_norm_fused = try M.Pipeline.init(b.device, lib, "q4_metal_hc_norm_fused", false),
                .hc_wb_norm_inject = try M.Pipeline.init(b.device, lib, "q4_metal_hc_wb_norm_inject", false),
                .embed_broadcast = try M.Pipeline.init(b.device, lib, "q4_metal_embed_broadcast", false),
                .hc_act = try M.Pipeline.init(b.device, lib, "q4_metal_hc_act", false),
                .hc_mix = try M.Pipeline.init(b.device, lib, "q4_metal_hc_mix", false),
                .hc_writeback = try M.Pipeline.init(b.device, lib, "q4_metal_hc_writeback", false),
                .swiglu_pf = try M.Pipeline.init(b.device, lib, "q4_metal_swiglu", false),
                .output_gate_pf = try M.Pipeline.init(b.device, lib, "q4_metal_output_gate", false),
                .gdn_prefill = try M.Pipeline.init(b.device, lib, "q4_metal_gdn_prefill", false),
                .qsa_flash_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_qsa_flash_nax", false) else null,
                .qsa_flash_nax_paged = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_qsa_flash_nax_paged", false) else null,
                .idx_scores_nax = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_idx_scores_nax", false) else null,
                .idx_scores_nax_paged = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_idx_scores_nax_paged", false) else null,
                .gdn_wy_prep = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gdn_wy_prep", false) else null,
                .gdn_wy_recur = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gdn_wy_recur", false) else null,
                .gdn_wy_norm_gate = if (use_nax) try M.Pipeline.init(b.device, lib, "q4_metal_gdn_wy_norm_gate", false) else null,
                .sk_scratch = sk_scratch,
                .stage_embed = stage_embed,
                .stage_ple = stage_ple,
                .stage_slot_bytes = stage_slot_bytes,
                .grp_min_rows = grp_min_rows,
            };
        }

        pub fn loadLayers(self: *Self, reader: *Reader) !void {
            const c = self.c;
            if (c.num_experts == 0 or c.num_experts > 512 or c.topk == 0 or c.topk > 16 or (c.hidden % 4) != 0) {
                return error.Qwen4MoeUnsupportedGeometry;
            }
            const layers = try self.a.alloc(?LocalLayer, c.layers);
            @memset(layers, null);
            errdefer {
                for (layers) |opt| if (opt) |ll| {
                    self.backend.release(ll.gate_up);
                    self.backend.release(ll.down);
                    if (ll.gate_up_scale) |s| self.backend.release(s);
                    if (ll.down_scale) |s| self.backend.release(s);
                };
                self.a.free(layers);
            }

            const pre = reader.namespace.prefix();
            std.log.info("qwen4_metal_moe: loading {d} {s} MoE layers directly into Apple Silicon unified memory...", .{ c.layers, if (c.moe_fp8) "FP8-B128" else "BF16" });
            for (0..c.layers) |li| {
                layers[li] = if (c.moe_fp8)
                    try self.loadFp8Layer(reader, pre, li)
                else
                    try self.loadBf16Layer(reader, pre, li);
            }
            self.local_layers = layers;
            const full_mask: u64 = if (c.layers >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(c.layers)) - 1;
            const quant_mode: u32 = if (c.moe_fp8) afd.AFD_QUANT_FP8B128 else afd.AFD_QUANT_BF16;
            afd.global_stats.active.store(true, .release);
            afd.global_stats.local_layers.store(@intCast(c.layers), .release);
            afd.global_stats.remote_layers.store(0, .release);
            afd.global_stats.local_mask.store(full_mask, .release);
            afd.global_stats.quant_mode.store(quant_mode, .release);
            afd.global_stats.remote_quant_mode.store(quant_mode, .release);
            afd.global_stats.dual_quant.store(false, .release);
            afd.global_stats.execution_topology.store(2, .release);
        }

        pub fn loadMtpLayer(self: *Self, reader: *Reader) !LocalLayer {
            return if (self.c.moe_fp8)
                self.loadFp8Layer(reader, "mtp.", 0)
            else
                self.loadBf16Layer(reader, "mtp.", 0);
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

        fn loadFp8Layer(self: *Self, reader: *Reader, pre: []const u8, li: usize) !LocalLayer {
            const c = self.c;
            const E = c.num_experts;
            const H = c.hidden;
            const I = c.moe_intermediate;
            if ((H % 128) != 0 or (I % 128) != 0) return error.Qwen4MoeUnsupportedGeometry;
            const exp_w_bytes = I * H;
            const blk_gu = (I / 128) * (H / 128);
            const blk_dn = (H / 128) * (I / 128);

            const gate_up = try self.backend.allocate(E * 2 * exp_w_bytes);
            errdefer self.backend.release(gate_up);
            const down = try self.backend.allocate(E * exp_w_bytes);
            errdefer self.backend.release(down);
            const gate_up_scale = try self.backend.allocate(E * 2 * blk_gu * 4);
            errdefer self.backend.release(gate_up_scale);
            const down_scale = try self.backend.allocate(E * blk_dn * 4);
            errdefer self.backend.release(down_scale);

            const gu_dst = gate_up.contents();
            const dn_dst = down.contents();
            const gus_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, gate_up_scale.contents()[0 .. E * 2 * blk_gu * 4]));
            const dns_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, down_scale.contents()[0 .. E * blk_dn * 4]));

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

                @memcpy(gu_dst[e * 2 * exp_w_bytes ..][0..exp_w_bytes], gw.bytes);
                @memcpy(gu_dst[(e * 2 + 1) * exp_w_bytes ..][0..exp_w_bytes], uw.bytes);
                @memcpy(dn_dst[e * exp_w_bytes ..][0..exp_w_bytes], dw.bytes);

                try copyScaleF32(gs.bytes, gs.dtype, gus_dst[e * 2 * blk_gu ..][0..blk_gu]);
                try copyScaleF32(us.bytes, us.dtype, gus_dst[(e * 2 + 1) * blk_gu ..][0..blk_gu]);
                try copyScaleF32(ds.bytes, ds.dtype, dns_dst[e * blk_dn ..][0..blk_dn]);
            }

            return .{
                .gate_up = gate_up,
                .down = down,
                .gate_up_scale = gate_up_scale,
                .down_scale = down_scale,
            };
        }

        fn loadBf16Layer(self: *Self, reader: *Reader, pre: []const u8, li: usize) !LocalLayer {
            const c = self.c;
            const E = c.num_experts;
            const H = c.hidden;
            const I = c.moe_intermediate;
            var kbuf: [256]u8 = undefined;
            const gu = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.gate_up_proj", .{ pre, li }));
            const dn = try reader.get(try std.fmt.bufPrint(&kbuf, "{s}layers.{d}.mlp.experts.down_proj", .{ pre, li }));
            if (gu.dtype != .bf16 or dn.dtype != .bf16) return error.Qwen4MoeWeightDtype;
            if (gu.bytes.len != E * 2 * I * H * 2 or dn.bytes.len != E * H * I * 2) return error.Qwen4MoeWeightShape;

            const gate_up = try self.backend.upload(gu.bytes);
            errdefer self.backend.release(gate_up);
            const down = try self.backend.upload(dn.bytes);
            return .{ .gate_up = gate_up, .down = down };
        }

        pub fn freeLocalLayer(self: *Self, ll: *LocalLayer) void {
            self.backend.release(ll.gate_up);
            self.backend.release(ll.down);
            if (ll.gate_up_scale) |s| self.backend.release(s);
            if (ll.down_scale) |s| self.backend.release(s);
        }

        pub fn deinit(self: *Self) void {
            for (self.local_layers) |opt| if (opt) |ll| {
                self.backend.release(ll.gate_up);
                self.backend.release(ll.down);
                if (ll.gate_up_scale) |s| self.backend.release(s);
                if (ll.down_scale) |s| self.backend.release(s);
            };
            if (self.local_layers.len > 0) self.a.free(self.local_layers);
            for (self.gemv) |p| p.deinit();
            for (self.gemv_wide) |p| p.deinit();
            for (self.gemv_sk) |p| p.deinit();
            self.gemv_pair_dec.deinit();
            self.reduce_sk.deinit();
            self.gemm.deinit();
            self.gemm_sk.deinit();
            self.gemm_k16.deinit();
            self.gemm_small_n.deinit();
            self.gemm_small_n_pair.deinit();
            if (self.gemm_small_n_pair_nax) |p| p.deinit();
            if (self.gemm_nax_64x128) |p| p.deinit();
            if (self.gemm_nax_32x64) |p| p.deinit();
            if (self.gemm_nax_k16) |p| p.deinit();
            if (self.dense_gu_swiglu_nax) |p| p.deinit();
            if (self.hc_down_act_nax) |p| p.deinit();
            if (self.hc_up_mix_nax) |p| p.deinit();
            self.hc_wb_norm_dec.deinit();
            self.hc_down_act_dec.deinit();
            self.hc_up_mix_dec.deinit();
            self.shared_gu_swiglu_dec.deinit();
            self.shared_dn_add_dec.deinit();
            self.copy_u4.deinit();
            self.qsa_store_kv.deinit();
            self.qsa_store_kv_paged.deinit();
            self.qsa_idx_pool_paged.deinit();
            self.qsa_idx_scores_paged.deinit();
            self.qsa_attn_parts_paged.deinit();
            self.moe_route.deinit();
            self.moe_build_tiles_bm.deinit();
            self.moe_build_tiles_g8.deinit();
            self.moe_gu_dec.deinit();
            self.moe_dc_dec.deinit();
            self.moe_dc_shared_dec.deinit();
            self.moe_gu_grp.deinit();
            self.moe_dn_grp.deinit();
            self.moe_gu_mma.deinit();
            self.moe_dn_mma.deinit();
            if (self.moe_gu_nax) |p| p.deinit();
            if (self.moe_dn_nax) |p| p.deinit();
            self.moe_fp8_gu_dec.deinit();
            self.moe_fp8_dc_dec.deinit();
            self.moe_fp8_dc_shared_dec.deinit();
            self.moe_fp8_gu_grp.deinit();
            self.moe_fp8_dn_grp.deinit();
            self.moe_fp8_gu_mma.deinit();
            self.moe_fp8_dn_mma.deinit();
            if (self.moe_fp8_gu_nax) |p| p.deinit();
            if (self.moe_fp8_dn_nax) |p| p.deinit();
            self.moe_combine.deinit();
            self.moe_combine_f32.deinit();
            self.moe_add_shared.deinit();
            self.moe_combine_add_shared.deinit();
            self.mtp_rmsnorm.deinit();
            self.mtp_add_streams.deinit();
            self.mtp_argmax.deinit();
            self.hc_norm_fused.deinit();
            self.hc_wb_norm_inject.deinit();
            self.embed_broadcast.deinit();
            self.hc_act.deinit();
            self.hc_mix.deinit();
            self.hc_writeback.deinit();
            self.swiglu_pf.deinit();
            self.output_gate_pf.deinit();
            self.gdn_prefill.deinit();
            if (self.qsa_flash_nax) |p| p.deinit();
            if (self.qsa_flash_nax_paged) |p| p.deinit();
            if (self.idx_scores_nax) |p| p.deinit();
            if (self.idx_scores_nax_paged) |p| p.deinit();
            if (self.gdn_wy_prep) |p| p.deinit();
            if (self.gdn_wy_recur) |p| p.deinit();
            if (self.gdn_wy_norm_gate) |p| p.deinit();
            if (self.gdn_wy_scratch) |b| self.backend.release(b);
            self.backend.release(self.stage_ple);
            self.backend.release(self.stage_embed);
            self.backend.release(self.sk_scratch);
            self.lib.deinit();
            self.* = undefined;
        }

        /// Fast BF16 projection on Metal 4: phase-keyed (GEMV+Split-K for decode/verify/small-M,
        /// Metal 4 NAX 64x128/32x64 GEMM on M5+ or simdgroup MMA fallback for prefill).
        /// Returns exact compute launch count dispatched (0 if k_in unsupported).
        pub fn projectBf16(
            self: *const Self,
            e: M.ComputeEncoder,
            x: Tensor,
            w_buf: M.Buffer,
            y: Tensor,
            n_out: usize,
            k_in: usize,
            dst_stride: usize,
            col_off: usize,
            in_prefill: bool,
        ) !u64 {
            return self.projectBf16Opts(e, x, w_buf, y, n_out, k_in, dst_stride, col_off, in_prefill, true);
        }

        pub fn projectBf16NoBarrier(
            self: *const Self,
            e: M.ComputeEncoder,
            x: Tensor,
            w_buf: M.Buffer,
            y: Tensor,
            n_out: usize,
            k_in: usize,
            dst_stride: usize,
            col_off: usize,
            in_prefill: bool,
        ) !u64 {
            return self.projectBf16Opts(e, x, w_buf, y, n_out, k_in, dst_stride, col_off, in_prefill, false);
        }

        fn projectBf16Opts(
            self: *const Self,
            e: M.ComputeEncoder,
            x: Tensor,
            w_buf: M.Buffer,
            y: Tensor,
            n_out: usize,
            k_in: usize,
            dst_stride: usize,
            col_off: usize,
            in_prefill: bool,
            with_barrier: bool,
        ) !u64 {
            if ((k_in & 7) != 0) return 0;
            const rows = x.rows;
            if (rows == 0) return 0;

            if (in_prefill and rows > 8) {
                if (k_in == 16) {
                    const args: GemvArgs = .{
                        .M = @intCast(rows),
                        .N = @intCast(n_out),
                        .K = 16,
                        .dst_stride = @intCast(dst_stride),
                        .col_off = @intCast(col_off),
                        .split_k = 1,
                    };
                    if (self.use_nax) {
                        e.setPipeline(self.gemm_nax_k16.?);
                        e.setBuffer(x.buffer, x.offset, 0);
                        e.setBuffer(w_buf, 0, 1);
                        e.setBuffer(y.buffer, y.offset, 2);
                        e.setValue(args, 3);
                        e.dispatchGroups(M.Size.of((n_out + 127) / 128, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
                        if (with_barrier) e.barrier();
                        return 1;
                    }
                    e.setPipeline(self.gemm_k16);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(w_buf, 0, 1);
                    e.setBuffer(y.buffer, y.offset, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(M.Size.of((n_out + 127) / 128, (rows + 7) / 8, 1), M.Size.of(128, 1, 1));
                    if (with_barrier) e.barrier();
                    return 1;
                }
                if (n_out <= 48) {
                    const args: GemvArgs = .{
                        .M = @intCast(rows),
                        .N = @intCast(n_out),
                        .K = @intCast(k_in),
                        .dst_stride = @intCast(dst_stride),
                        .col_off = @intCast(col_off),
                        .split_k = 1,
                    };
                    e.setPipeline(self.gemm_small_n);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(w_buf, 0, 1);
                    e.setBuffer(y.buffer, y.offset, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(M.Size.of((n_out + 15) / 16, (rows + 3) / 4, 1), M.Size.of(128, 1, 1));
                    if (with_barrier) e.barrier();
                    return 1;
                }
                if ((k_in & 31) == 0) {
                    if (self.use_nax) {
                        const args: GemvArgs = .{
                            .M = @intCast(rows),
                            .N = @intCast(n_out),
                            .K = @intCast(k_in),
                            .dst_stride = @intCast(dst_stride),
                            .col_off = @intCast(col_off),
                            .split_k = 1,
                        };
                        if (n_out >= 512 and rows >= 64) {
                            e.setPipeline(self.gemm_nax_64x128.?);
                            e.setBuffer(x.buffer, x.offset, 0);
                            e.setBuffer(w_buf, 0, 1);
                            e.setBuffer(y.buffer, y.offset, 2);
                            e.setValue(args, 3);
                            e.dispatchGroups(M.Size.of((n_out + 127) / 128, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
                            if (with_barrier) e.barrier();
                            return 1;
                        }
                        e.setPipeline(self.gemm_nax_32x64.?);
                        e.setBuffer(x.buffer, x.offset, 0);
                        e.setBuffer(w_buf, 0, 1);
                        e.setBuffer(y.buffer, y.offset, 2);
                        e.setValue(args, 3);
                        e.dispatchGroups(M.Size.of((n_out + 63) / 64, (rows + 31) / 32, 1), M.Size.of(128, 1, 1));
                        if (with_barrier) e.barrier();
                        return 1;
                    }
                    const sk_pf: usize = if (n_out <= 512 and k_in >= 2048) @min(@as(usize, 8), k_in / 256) else 1;
                    if (sk_pf > 1 and rows * n_out * sk_pf * 4 <= self.sk_scratch.length()) {
                        const args: GemvArgs = .{
                            .M = @intCast(rows),
                            .N = @intCast(n_out),
                            .K = @intCast(k_in),
                            .dst_stride = @intCast(dst_stride),
                            .col_off = @intCast(col_off),
                            .split_k = @intCast(sk_pf),
                        };
                        e.setPipeline(self.gemm_sk);
                        e.setBuffer(x.buffer, x.offset, 0);
                        e.setBuffer(w_buf, 0, 1);
                        e.setBuffer(self.sk_scratch, 0, 2);
                        e.setValue(args, 3);
                        e.dispatchGroups(M.Size.of((n_out + 31) / 32, (rows + 31) / 32, sk_pf), M.Size.of(128, 1, 1));
                        e.barrier();

                        e.setPipeline(self.reduce_sk);
                        e.setBuffer(self.sk_scratch, 0, 0);
                        e.setBuffer(y.buffer, y.offset, 1);
                        e.setValue(args, 2);
                        e.dispatchGroups(M.Size.of((n_out + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                        // Always synchronize after reduce_sk: sk_scratch is shared at offset 0 across
                        // Split-K projections inside a concurrent encoder (e.g. non-NAX K/V in pack()).
                        e.barrier();
                        return 2;
                    }
                    const args: GemvArgs = .{
                        .M = @intCast(rows),
                        .N = @intCast(n_out),
                        .K = @intCast(k_in),
                        .dst_stride = @intCast(dst_stride),
                        .col_off = @intCast(col_off),
                        .split_k = 1,
                    };
                    e.setPipeline(self.gemm);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(w_buf, 0, 1);
                    e.setBuffer(y.buffer, y.offset, 2);
                    e.setValue(args, 3);
                    e.dispatchGroups(M.Size.of((n_out + 31) / 32, (rows + 31) / 32, 1), M.Size.of(128, 1, 1));
                    if (with_barrier) e.barrier();
                    return 1;
                }
            }

            // Decode / verify / small-M (incl. last-row lm_head): vectorized uint4 GEMV (+ Split-K only for N < 64)
            const r_idx: usize = if (rows == 1) 0 else if (rows == 2) 1 else if (rows <= 4) 2 else 3;
            const r_step: usize = switch (r_idx) {
                0 => 1,
                1 => 2,
                2 => 4,
                else => 8,
            };
            const sk_dec: usize = if (n_out < 64 and k_in >= 1024) @min(@as(usize, 16), k_in / 256) else 1;
            if (sk_dec > 1 and rows * n_out * sk_dec * 4 <= self.sk_scratch.length()) {
                const args: GemvArgs = .{
                    .M = @intCast(rows),
                    .N = @intCast(n_out),
                    .K = @intCast(k_in),
                    .dst_stride = @intCast(dst_stride),
                    .col_off = @intCast(col_off),
                    .split_k = @intCast(sk_dec),
                };
                e.setPipeline(self.gemv_sk[r_idx]);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w_buf, 0, 1);
                e.setBuffer(self.sk_scratch, 0, 2);
                e.setValue(args, 3);
                e.dispatchGroups(M.Size.of((n_out + 3) / 4, (rows + r_step - 1) / r_step, sk_dec), M.Size.of(128, 1, 1));
                e.barrier();

                e.setPipeline(self.reduce_sk);
                e.setBuffer(self.sk_scratch, 0, 0);
                e.setBuffer(y.buffer, y.offset, 1);
                e.setValue(args, 2);
                e.dispatchGroups(M.Size.of((n_out + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                // Always synchronize after reduce_sk: sk_scratch is shared at offset 0 across
                // Split-K projections inside a concurrent encoder.
                e.barrier();
                return 2;
            }

            const args: GemvArgs = .{
                .M = @intCast(rows),
                .N = @intCast(n_out),
                .K = @intCast(k_in),
                .dst_stride = @intCast(dst_stride),
                .col_off = @intCast(col_off),
                .split_k = 1,
            };
            if (n_out >= 1024) {
                e.setPipeline(self.gemv_wide[r_idx]);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w_buf, 0, 1);
                e.setBuffer(y.buffer, y.offset, 2);
                e.setValue(args, 3);
                e.dispatchGroups(M.Size.of((n_out + 7) / 8, (rows + r_step - 1) / r_step, 1), M.Size.of(128, 1, 1));
                if (with_barrier) e.barrier();
                return 1;
            }
            e.setPipeline(self.gemv[r_idx]);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of(n_out, (rows + r_step - 1) / r_step, 1), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
            return 1;
        }

        pub fn hcNormFused(self: *const Self, e: M.ComputeEncoder, norm_buf: M.Buffer, x: Tensor, y: Tensor, eps: f32) void {
            const args: HcOpsArgs = .{ .rows = @intCast(x.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = 0, .gate_stride = 0, .gate_dim = 0, .eps = eps };
            e.setPipeline(self.hc_norm_fused);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(norm_buf, 0, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of(self.c.streams, x.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcActPf(self: *const Self, e: M.ComputeEncoder, x: Tensor, y: Tensor, streams: usize, injection: bool) void {
            const args: HcOpsArgs = .{ .rows = @intCast(x.rows), .hidden = 0, .streams = @intCast(streams), .cols = @intCast(x.width), .flag = @intFromBool(injection), .gate_stride = 0, .gate_dim = 0, .eps = 0 };
            e.setPipeline(self.hc_act);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(y.buffer, y.offset, 1);
            e.setValue(args, 2);
            e.dispatchGroups(M.Size.of((x.rows * x.width + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcMixPf(self: *const Self, e: M.ComputeEncoder, up: Tensor, normed: Tensor, y: Tensor) void {
            const args: HcOpsArgs = .{ .rows = @intCast(normed.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = 0, .gate_stride = 0, .gate_dim = 0, .eps = 0 };
            const d4 = self.c.hidden / 4;
            e.setPipeline(self.hc_mix);
            e.setBuffer(up.buffer, up.offset, 0);
            e.setBuffer(normed.buffer, normed.offset, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of((d4 + 255) / 256, normed.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcWritebackPf(self: *const Self, e: M.ComputeEncoder, x: Tensor, branch: Tensor, inj: Tensor, y: Tensor, round_mid: bool) void {
            const args: HcOpsArgs = .{ .rows = @intCast(x.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = @intFromBool(round_mid), .gate_stride = 0, .gate_dim = 0, .eps = 0 };
            const d4 = self.c.hidden / 4;
            e.setPipeline(self.hc_writeback);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(branch.buffer, branch.offset, 1);
            e.setBuffer(inj.buffer, inj.offset, 2);
            e.setBuffer(y.buffer, y.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of((d4 + 255) / 256, x.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn embedBroadcast(self: *const Self, e: M.ComputeEncoder, src_buf: M.Buffer, src_off: usize, dst: Tensor) void {
            const args: HcOpsArgs = .{ .rows = @intCast(dst.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = 0, .gate_stride = 0, .gate_dim = 0, .eps = 0 };
            const d4 = self.c.hidden / 4;
            e.setPipeline(self.embed_broadcast);
            e.setBuffer(src_buf, src_off, 0);
            e.setBuffer(dst.buffer, dst.offset, 1);
            e.setValue(args, 2);
            e.dispatchGroups(M.Size.of((d4 + 255) / 256, dst.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcWbNormInject(
            self: *const Self,
            e: M.ComputeEncoder,
            h: Tensor,
            branch: ?Tensor,
            inj_prev: ?Tensor,
            norm_buf: M.Buffer,
            normed: Tensor,
            inj_w: ?M.Buffer,
            inj_out: ?Tensor,
            round_mid: bool,
            eps: f32,
        ) void {
            const has_wb = branch != null and inj_prev != null;
            const has_inj = inj_w != null and inj_out != null;
            const flag: u32 = @as(u32, @intFromBool(has_wb)) | (@as(u32, @intFromBool(round_mid)) << 1) | (@as(u32, @intFromBool(has_inj)) << 2);
            const args: HcOpsArgs = .{ .rows = @intCast(h.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = flag, .gate_stride = 0, .gate_dim = 0, .eps = eps };
            e.setPipeline(self.hc_wb_norm_inject);
            e.setBuffer(h.buffer, h.offset, 0);
            if (branch) |b| e.setBuffer(b.buffer, b.offset, 1) else e.setBuffer(h.buffer, h.offset, 1);
            if (inj_prev) |ip| e.setBuffer(ip.buffer, ip.offset, 2) else e.setBuffer(h.buffer, h.offset, 2);
            e.setBuffer(norm_buf, 0, 3);
            e.setBuffer(normed.buffer, normed.offset, 4);
            if (inj_w) |iw| e.setBuffer(iw, 0, 5) else e.setBuffer(h.buffer, h.offset, 5);
            if (inj_out) |io| e.setBuffer(io.buffer, io.offset, 6) else e.setBuffer(h.buffer, h.offset, 6);
            e.setValue(args, 7);
            e.dispatchGroups(M.Size.of(h.rows, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcWbNormDec(
            self: *const Self,
            e: M.ComputeEncoder,
            h: Tensor,
            branch: ?Tensor,
            inj_prev: ?Tensor,
            norm_buf: M.Buffer,
            normed: Tensor,
            round_mid: bool,
            eps: f32,
        ) void {
            const has_wb = branch != null and inj_prev != null;
            const flag: u32 = @as(u32, @intFromBool(has_wb)) | (@as(u32, @intFromBool(round_mid)) << 1);
            const args: HcOpsArgs = .{ .rows = @intCast(h.rows), .hidden = @intCast(self.c.hidden), .streams = @intCast(self.c.streams), .cols = 0, .flag = flag, .gate_stride = 0, .gate_dim = 0, .eps = eps };
            e.setPipeline(self.hc_wb_norm_dec);
            e.setBuffer(h.buffer, h.offset, 0);
            if (branch) |b| e.setBuffer(b.buffer, b.offset, 1) else e.setBuffer(h.buffer, h.offset, 1);
            if (inj_prev) |ip| e.setBuffer(ip.buffer, ip.offset, 2) else e.setBuffer(h.buffer, h.offset, 2);
            e.setBuffer(norm_buf, 0, 3);
            e.setBuffer(normed.buffer, normed.offset, 4);
            e.setValue(args, 5);
            e.dispatchGroups(M.Size.of(self.c.streams, h.rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcDownActDec(
            self: *const Self,
            e: M.ComputeEncoder,
            x: Tensor,
            w_buf: M.Buffer,
            y: Tensor,
            w_inj: ?M.Buffer,
            y_inj: ?Tensor,
            n_out: usize,
            k_in: usize,
            streams: usize,
        ) void {
            const has_inj = w_inj != null and y_inj != null;
            const args: GemvArgs = .{
                .M = @intCast(x.rows),
                .N = @intCast(n_out),
                .K = @intCast(k_in),
                .dst_stride = @intCast(y.width),
                .col_off = @intFromBool(has_inj),
                .split_k = @intCast(streams),
            };
            e.setPipeline(self.hc_down_act_dec);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            if (w_inj) |wi| e.setBuffer(wi, 0, 3) else e.setBuffer(w_buf, 0, 3);
            if (y_inj) |yi| e.setBuffer(yi.buffer, yi.offset, 4) else e.setBuffer(y.buffer, y.offset, 4);
            e.setValue(args, 5);
            e.dispatchGroups(M.Size.of(n_out + (if (has_inj) streams else 0), (x.rows + 3) / 4, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn hcUpMixDec(self: *const Self, e: M.ComputeEncoder, low: Tensor, w_buf: M.Buffer, normed: Tensor, mixed: Tensor, hidden: usize, lowrank: usize, streams: usize) void {
            const args: GemvArgs = .{
                .M = @intCast(low.rows),
                .N = @intCast(hidden),
                .K = @intCast(lowrank),
                .dst_stride = @intCast(mixed.width),
                .col_off = 0,
                .split_k = @intCast(streams),
            };
            e.setPipeline(self.hc_up_mix_dec);
            e.setBuffer(low.buffer, low.offset, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(normed.buffer, normed.offset, 2);
            e.setBuffer(mixed.buffer, mixed.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of((hidden + 7) / 8, (low.rows + 3) / 4, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub const StageSlice = struct {
            buffer: M.Buffer,
            offset: usize,
            bytes: []u8,
        };

        fn cbMatchesOwner(owner: StageOwner, cb: M.CommandBuffer) bool {
            return owner.id == cb.id and owner.use == cb.use;
        }

        fn isStageOwnerLive(cmds: *const M.CommandSession, owner: StageOwner) bool {
            if (cmds.active) |active| {
                if (cbMatchesOwner(owner, active)) return true;
            }
            for (cmds.pending.items) |cb| {
                if (cbMatchesOwner(owner, cb)) return true;
            }
            return false;
        }

        /// Clears staging-slot owners whose command buffers have retired from `pending`.
        /// Called while `cmds.active == null` (right before allocating the next CB) to
        /// clear completed owners early and avoid Metal 3 command-buffer pointer reuse aliasing.
        pub fn retireStageOwners(self: *Self, cmds: *const M.CommandSession) void {
            if (cmds.active != null) return;
            for (&self.stage_embed_owner) |*slot| {
                if (slot.*) |owner| {
                    if (!isStageOwnerLive(cmds, owner)) slot.* = null;
                }
            }
            for (&self.stage_ple_owner) |*slot| {
                if (slot.*) |owner| {
                    if (!isStageOwnerLive(cmds, owner)) slot.* = null;
                }
            }
        }

        fn acquireStageSlot(self: *Self, buf: M.Buffer, owners: *[4]?StageOwner, cursor: *u32, nbytes: usize) ?StageSlice {
            if (nbytes == 0 or nbytes > self.stage_slot_bytes) return null;
            const cmds = self.backend.commands orelse return null;
            if (cmds.failed) return null;
            cmds.poll() catch return null;
            const active = cmds.active orelse return null;
            const start: usize = cursor.* & 3;
            for (0..4) |step| {
                const slot = (start + step) & 3;
                if (owners[slot]) |owner| {
                    if (isStageOwnerLive(cmds, owner)) continue;
                }
                owners[slot] = .{ .id = active.id, .use = active.use };
                cursor.* = @intCast((slot + 1) & 3);
                const off = slot * self.stage_slot_bytes;
                return .{ .buffer = buf, .offset = off, .bytes = buf.contents()[off .. off + nbytes] };
            }
            return null;
        }

        pub fn nextEmbedStage(self: *Self, nbytes: usize) ?StageSlice {
            return self.acquireStageSlot(self.stage_embed, &self.stage_embed_owner, &self.stage_embed_slot, nbytes);
        }

        pub fn nextPleStage(self: *Self, nbytes: usize) ?StageSlice {
            return self.acquireStageSlot(self.stage_ple, &self.stage_ple_owner, &self.stage_ple_slot, nbytes);
        }

        pub fn copyU4NoBarrier(self: *const Self, e: M.ComputeEncoder, src_buf: M.Buffer, src_off: usize, dst_buf: M.Buffer, dst_off: usize, nbytes: usize) void {
            const n_u4 = nbytes >> 4;
            if (n_u4 == 0) return;
            const args: GemvArgs = .{ .M = @intCast(n_u4), .N = 0, .K = 0, .dst_stride = 0, .col_off = 0, .split_k = 0 };
            e.setPipeline(self.copy_u4);
            e.setBuffer(src_buf, src_off, 0);
            e.setBuffer(dst_buf, dst_off, 1);
            e.setValue(args, 2);
            e.dispatchGroups(M.Size.of((n_u4 + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
        }

        pub fn copyU4(self: *const Self, e: M.ComputeEncoder, src_buf: M.Buffer, src_off: usize, dst_buf: M.Buffer, dst_off: usize, nbytes: usize) void {
            self.copyU4NoBarrier(e, src_buf, src_off, dst_buf, dst_off, nbytes);
            e.barrier();
        }

        pub fn hcDownActNax(self: *const Self, e: M.ComputeEncoder, x: Tensor, w_buf: M.Buffer, y: Tensor, n_out: usize, k_in: usize, streams: usize) void {
            const args: GemvArgs = .{
                .M = @intCast(x.rows),
                .N = @intCast(n_out),
                .K = @intCast(k_in),
                .dst_stride = @intCast(y.width),
                .col_off = 0,
                .split_k = @intCast(streams),
            };
            e.setPipeline(self.hc_down_act_nax.?);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of((n_out + 63) / 64, (x.rows + 63) / 64, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn hcUpMixNax(self: *const Self, e: M.ComputeEncoder, low: Tensor, w_buf: M.Buffer, normed: Tensor, mixed: Tensor, hidden: usize, lowrank: usize, streams: usize) void {
            const args: GemvArgs = .{
                .M = @intCast(low.rows),
                .N = @intCast(hidden),
                .K = @intCast(lowrank),
                .dst_stride = @intCast(mixed.width),
                .col_off = 0,
                .split_k = @intCast(streams),
            };
            e.setPipeline(self.hc_up_mix_nax.?);
            e.setBuffer(low.buffer, low.offset, 0);
            e.setBuffer(w_buf, 0, 1);
            e.setBuffer(normed.buffer, normed.offset, 2);
            e.setBuffer(mixed.buffer, mixed.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of((hidden + 127) / 128, (low.rows + 63) / 64, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn denseGuSwigluNax(self: *const Self, e: M.ComputeEncoder, x: Tensor, wg: M.Buffer, wu: M.Buffer, y: Tensor, n_out: usize, k_in: usize) void {
            const args: GemvArgs = .{
                .M = @intCast(x.rows),
                .N = @intCast(n_out),
                .K = @intCast(k_in),
                .dst_stride = @intCast(y.width),
                .col_off = 0,
                .split_k = 1,
            };
            e.setPipeline(self.dense_gu_swiglu_nax.?);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(wg, 0, 1);
            e.setBuffer(wu, 0, 2);
            e.setBuffer(y.buffer, y.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of((n_out + 127) / 128, (x.rows + 63) / 64, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn projectSmallNPair(self: *const Self, e: M.ComputeEncoder, x: Tensor, w0: M.Buffer, w1: M.Buffer, y: Tensor, n_each: usize, k_in: usize, dst_stride: usize, col_off: usize, in_prefill: bool, with_barrier: bool) void {
            const args: GemvArgs = .{
                .M = @intCast(x.rows),
                .N = @intCast(n_each),
                .K = @intCast(k_in),
                .dst_stride = @intCast(dst_stride),
                .col_off = @intCast(col_off),
                .split_k = 1,
            };
            if (!in_prefill or x.rows <= 16) {
                e.setPipeline(self.gemv_pair_dec);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w0, 0, 1);
                e.setBuffer(w1, 0, 2);
                e.setBuffer(y.buffer, y.offset, 3);
                e.setValue(args, 4);
                e.dispatchGroups(M.Size.of(n_each * 2, (x.rows + 3) / 4, 1), M.Size.of(128, 1, 1));
                if (with_barrier) e.barrier();
                return;
            }
            if (self.use_nax and n_each == 32 and (k_in & 63) == 0 and x.rows >= 32) {
                e.setPipeline(self.gemm_small_n_pair_nax.?);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w0, 0, 1);
                e.setBuffer(w1, 0, 2);
                e.setBuffer(y.buffer, y.offset, 3);
                e.setValue(args, 4);
                e.dispatchGroups(M.Size.of(1, (x.rows + 63) / 64, 1), M.Size.of(128, 1, 1));
                if (with_barrier) e.barrier();
                return;
            }
            e.setPipeline(self.gemm_small_n_pair);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w0, 0, 1);
            e.setBuffer(w1, 0, 2);
            e.setBuffer(y.buffer, y.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of((n_each + 15) / 16, (x.rows + 3) / 4, 1), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
        }

        pub fn qsaStoreKv(
            self: *const Self,
            e: M.ComputeEncoder,
            proj_buf: M.Buffer,
            proj_off: usize,
            key_in_buf: M.Buffer,
            key_in_off: usize,
            kv_key_buf: M.Buffer,
            kv_key_off: usize,
            kv_val_buf: M.Buffer,
            kv_val_off: usize,
            kv_idx_buf: M.Buffer,
            kv_idx_off: usize,
            rows: usize,
            start: usize,
            proj_width: usize,
            heads: usize,
            kv: usize,
            index_heads: usize,
            index_dim: usize,
        ) void {
            const args: QsaStoreArgs = .{
                .rows = @intCast(rows),
                .start = @intCast(start),
                .proj_width = @intCast(proj_width),
                .kv_width = @intCast(kv * 256),
                .val_col_off = @intCast((2 * heads + kv) * 256),
                .idx_col_off = @intCast(2 * (heads + kv) * 256 + index_heads * index_dim),
                .idx_dim = @intCast(index_dim),
            };
            e.setPipeline(self.qsa_store_kv);
            e.setBuffer(proj_buf, proj_off, 0);
            e.setBuffer(key_in_buf, key_in_off, 1);
            e.setBuffer(kv_key_buf, kv_key_off, 2);
            e.setBuffer(kv_val_buf, kv_val_off, 3);
            e.setBuffer(kv_idx_buf, kv_idx_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn qsaStoreKvPaged(
            self: *const Self,
            e: M.ComputeEncoder,
            proj_buf: M.Buffer,
            proj_off: usize,
            key_in_buf: M.Buffer,
            key_in_off: usize,
            backing_buf: M.Buffer,
            key_off: usize,
            val_off: usize,
            idx_off: usize,
            page_table_buf: M.Buffer,
            page_table_off: usize,
            page_bytes: usize,
            rows: usize,
            start: usize,
            proj_width: usize,
            heads: usize,
            kv: usize,
            index_heads: usize,
            index_dim: usize,
        ) void {
            const args: QsaStorePagedArgs = .{
                .rows = @intCast(rows),
                .start = @intCast(start),
                .proj_width = @intCast(proj_width),
                .kv_width = @intCast(kv * 256),
                .val_col_off = @intCast((2 * heads + kv) * 256),
                .idx_col_off = @intCast(2 * (heads + kv) * 256 + index_heads * index_dim),
                .idx_dim = @intCast(index_dim),
                .page_bytes = @intCast(page_bytes),
            };
            e.setPipeline(self.qsa_store_kv_paged);
            e.setBuffer(proj_buf, proj_off, 0);
            e.setBuffer(key_in_buf, key_in_off, 1);
            e.setBuffer(backing_buf, key_off, 2);
            e.setBuffer(backing_buf, val_off, 3);
            e.setBuffer(backing_buf, idx_off, 4);
            e.setBuffer(page_table_buf, page_table_off, 5);
            e.setValue(args, 6);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn qsaIdxPoolPaged(
            self: *const Self,
            e: M.ComputeEncoder,
            backing_buf: M.Buffer,
            idx_off: usize,
            pool_off: usize,
            ikn_buf: M.Buffer,
            rope_buf: M.Buffer,
            page_table_buf: M.Buffer,
            page_table_off: usize,
            page_bytes: usize,
            first_pool: usize,
            pool_count: usize,
            idx_dim: usize,
            ratio: usize,
            rotary: usize,
            eps: f32,
        ) void {
            if (pool_count == 0) return;
            const args: QsaPoolPagedArgs = .{
                .first_pool = @intCast(first_pool),
                .pool_count = @intCast(pool_count),
                .idx_dim = @intCast(idx_dim),
                .ratio = @intCast(ratio),
                .rotary = @intCast(rotary),
                .eps = eps,
                .page_bytes = @intCast(page_bytes),
            };
            e.setPipeline(self.qsa_idx_pool_paged);
            e.setBuffer(backing_buf, idx_off, 0);
            e.setBuffer(ikn_buf, 0, 1);
            e.setBuffer(rope_buf, 0, 2);
            e.setBuffer(backing_buf, pool_off, 3);
            e.setBuffer(page_table_buf, page_table_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(M.Size.of(pool_count, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
        }

        pub fn qsaIdxScoresPaged(
            self: *const Self,
            e: M.ComputeEncoder,
            iq_buf: M.Buffer,
            iq_off: usize,
            backing_buf: M.Buffer,
            pool_off: usize,
            complete: []const i32,
            sc_buf: M.Buffer,
            sc_off: usize,
            page_table_buf: M.Buffer,
            page_table_off: usize,
            page_bytes: usize,
            rows: usize,
            nb: usize,
            hi: usize,
            ratio: usize,
            top: usize,
        ) void {
            const args: QsaScoresPagedArgs = .{
                .rows = @intCast(rows),
                .nb = @intCast(nb),
                .hi = @intCast(hi),
                .ratio = @intCast(ratio),
                .top = @intCast(top),
                .page_bytes = @intCast(page_bytes),
            };
            e.setPipeline(self.qsa_idx_scores_paged);
            e.setBuffer(iq_buf, iq_off, 0);
            e.setBuffer(backing_buf, pool_off, 1);
            e.setBytes(std.mem.sliceAsBytes(complete), 2);
            e.setBuffer(sc_buf, sc_off, 3);
            e.setBuffer(page_table_buf, page_table_off, 4);
            e.setValue(args, 5);
            e.dispatchGroups(M.Size.of((nb + 63) / 64, rows, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn qsaAttnPartsPaged(
            self: *const Self,
            e: M.ComputeEncoder,
            q_buf: M.Buffer,
            q_off: usize,
            backing_buf: M.Buffer,
            key_off: usize,
            val_off: usize,
            ids_buf: M.Buffer,
            ids_off: usize,
            nk: []const i32,
            sparse: []const i32,
            po_buf: M.Buffer,
            po_off: usize,
            pml_buf: M.Buffer,
            pml_off: usize,
            page_table_buf: M.Buffer,
            page_table_off: usize,
            page_bytes: usize,
            rows: usize,
            heads: usize,
            kvh: usize,
            ids_stride: usize,
            parts: usize,
            scale: f32,
        ) void {
            const args: QsaPartsPagedArgs = .{
                .rows = @intCast(rows),
                .heads = @intCast(heads),
                .kvh = @intCast(kvh),
                .ids_stride = @intCast(ids_stride),
                .parts = @intCast(parts),
                .scale = scale,
                .page_bytes = @intCast(page_bytes),
            };
            e.setPipeline(self.qsa_attn_parts_paged);
            e.setBuffer(q_buf, q_off, 0);
            e.setBuffer(backing_buf, key_off, 1);
            e.setBuffer(backing_buf, val_off, 2);
            e.setBuffer(ids_buf, ids_off, 3);
            e.setBytes(std.mem.sliceAsBytes(nk), 4);
            e.setBytes(std.mem.sliceAsBytes(sparse), 5);
            e.setBuffer(po_buf, po_off, 6);
            e.setBuffer(pml_buf, pml_off, 7);
            e.setBuffer(page_table_buf, page_table_off, 8);
            e.setValue(args, 9);
            e.dispatchGroups(M.Size.of(heads, rows, parts), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn swigluPf(self: *const Self, e: M.ComputeEncoder, gate: Tensor, up: Tensor, y: Tensor) void {
            const args: HcOpsArgs = .{ .rows = @intCast(gate.rows), .hidden = 0, .streams = 1, .cols = @intCast(gate.width), .flag = 0, .gate_stride = 0, .gate_dim = 0, .eps = 0 };
            const total = gate.rows * gate.width;
            e.setPipeline(self.swiglu_pf);
            e.setBuffer(gate.buffer, gate.offset, 0);
            e.setBuffer(up.buffer, up.offset, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of((total + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn outputGatePf(self: *const Self, e: M.ComputeEncoder, attn_buf: M.Buffer, attn_off: usize, gate_pack: Tensor, y: Tensor, round_mid: bool, gate_dim: usize) void {
            const args: HcOpsArgs = .{
                .rows = @intCast(y.rows),
                .hidden = @intCast(y.width),
                .streams = 1,
                .cols = 0,
                .flag = @intFromBool(round_mid),
                .gate_stride = @intCast(gate_pack.width),
                .gate_dim = @intCast(gate_dim),
                .eps = 0,
            };
            const total = y.rows * y.width;
            e.setPipeline(self.output_gate_pf);
            e.setBuffer(attn_buf, attn_off, 0);
            e.setBuffer(gate_pack.buffer, gate_pack.offset, 1);
            e.setBuffer(y.buffer, y.offset, 2);
            e.setValue(args, 3);
            e.dispatchGroups(M.Size.of((total + 255) / 256, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn gdnPrefill(
            self: *const Self,
            e: M.ComputeEncoder,
            x: Tensor,
            cs_buf: M.Buffer,
            cs_off: usize,
            sin_buf: M.Buffer,
            sin_off: usize,
            cw: M.Buffer,
            alog: M.Buffer,
            dt: M.Buffer,
            nw: M.Buffer,
            y: Tensor,
            cso_buf: M.Buffer,
            cso_off: usize,
            so_buf: M.Buffer,
            so_off: usize,
            norm_round: bool,
            conv_round: bool,
        ) void {
            const args: GdnPrefillArgs = .{
                .rows = @intCast(x.rows),
                .nk = @intCast(self.c.key_heads),
                .nv = @intCast(self.c.value_heads),
                .norm_round = @intFromBool(norm_round),
                .conv_round = @intFromBool(conv_round),
                .gate_is_sigmoid = @intFromBool(self.c.gate == .sigmoid),
                .eps = self.c.eps,
            };
            e.setPipeline(self.gdn_prefill);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(cs_buf, cs_off, 1);
            e.setBuffer(sin_buf, sin_off, 2);
            e.setBuffer(cw, 0, 3);
            e.setBuffer(alog, 0, 4);
            e.setBuffer(dt, 0, 5);
            e.setBuffer(nw, 0, 6);
            e.setBuffer(y.buffer, y.offset, 7);
            e.setBuffer(cso_buf, cso_off, 8);
            e.setBuffer(so_buf, so_off, 9);
            e.setValue(args, 10);
            e.dispatchGroups(M.Size.of(self.c.value_heads, 1, 1), M.Size.of(1024, 1, 1));
            e.barrier();
        }

        fn gdnWyScratchBytes(self: *const Self, rows: usize) usize {
            const nv = self.c.value_heads;
            const n_chunks = (rows + 63) / 64;
            const blk_128 = nv * n_chunks * 64 * 128 * 2;
            const blk_64 = nv * n_chunks * 64 * 64 * 2;
            const gend_b = std.mem.alignForward(usize, nv * n_chunks * 4, 256);
            const yraw_b = std.mem.alignForward(usize, rows * nv * 128 * 2, 256);
            return 6 * blk_128 + blk_64 + gend_b + yraw_b;
        }

        /// Pre-size the GDN WY-NAX scratch buffer outside an active command buffer so any
        /// reallocation drains in-flight GPU work before releasing the previous buffer.
        pub fn ensureGdnWyScratch(self: *Self, rows: usize) !void {
            if (!self.use_nax or rows == 0) return;
            const total = self.gdnWyScratchBytes(rows);
            if (self.gdn_wy_scratch != null and total <= self.gdn_wy_scratch_cap) return;
            if (self.gdn_wy_scratch) |old| {
                try self.backend.drain();
                self.backend.release(old);
                self.gdn_wy_scratch = null;
                self.gdn_wy_scratch_cap = 0;
            }
            self.gdn_wy_scratch = try self.backend.allocate(total);
            self.gdn_wy_scratch_cap = total;
        }

        pub fn gdnPrefillWy(
            self: *Self,
            e: M.ComputeEncoder,
            x: Tensor,
            cs_buf: M.Buffer,
            cs_off: usize,
            sin_buf: M.Buffer,
            sin_off: usize,
            cw: M.Buffer,
            alog: M.Buffer,
            dt: M.Buffer,
            nw: M.Buffer,
            y: Tensor,
            cso_buf: M.Buffer,
            cso_off: usize,
            so_buf: M.Buffer,
            so_off: usize,
            norm_round: bool,
            conv_round: bool,
        ) !u64 {
            if (self.c.key_dim != 128 or self.c.value_dim != 128 or self.c.conv != 4 or self.c.key_heads == 0 or (self.c.value_heads % self.c.key_heads) != 0 or (self.c.value_heads % 2) != 0) {
                return error.Qwen4GdnGeometry;
            }
            const rows = x.rows;
            const nv = self.c.value_heads;
            const n_chunks = (rows + 63) / 64;
            const blk_128 = nv * n_chunks * 64 * 128 * 2;
            const blk_64 = nv * n_chunks * 64 * 64 * 2;
            const gend_b = std.mem.alignForward(usize, nv * n_chunks * 4, 256);
            // Only forwardInner's pre-pass reservation may grow the buffer.
            // A drain or reallocation here would invalidate the active encoder.
            const sb = self.gdn_wy_scratch orelse return error.Qwen4GdnScratchNotReserved;
            if (self.gdnWyScratchBytes(rows) > self.gdn_wy_scratch_cap)
                return error.Qwen4GdnScratchNotReserved;
            const off_w: usize = 0;
            const off_u: usize = off_w + blk_128;
            const off_qs: usize = off_u + blk_128;
            const off_ke: usize = off_qs + blk_128;
            const off_tkv: usize = off_ke + blk_128;
            const off_qk: usize = off_tkv + 2 * blk_128;
            const off_ge: usize = off_qk + blk_64;
            const off_yr: usize = off_ge + gend_b;

            const args: GdnWyArgs = .{
                .rows = @intCast(rows),
                .nk = @intCast(self.c.key_heads),
                .nv = @intCast(nv),
                .n_chunks = @intCast(n_chunks),
                .norm_round = @intFromBool(norm_round),
                .conv_round = @intFromBool(conv_round),
                .gate_is_sigmoid = @intFromBool(self.c.gate == .sigmoid),
                .eps = self.c.eps,
            };
            // Stage 1: parallel WY prep across (n_chunks, nv)
            e.setPipeline(self.gdn_wy_prep.?);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(cs_buf, cs_off, 1);
            e.setBuffer(cw, 0, 2);
            e.setBuffer(alog, 0, 3);
            e.setBuffer(dt, 0, 4);
            e.setBuffer(cso_buf, cso_off, 5);
            e.setBuffer(sb, off_w, 6);
            e.setBuffer(sb, off_u, 7);
            e.setBuffer(sb, off_qs, 8);
            e.setBuffer(sb, off_ke, 9);
            e.setBuffer(sb, off_qk, 10);
            e.setBuffer(sb, off_ge, 11);
            e.setBuffer(sb, off_tkv, 12);
            e.setValue(args, 13);
            e.dispatchGroups(M.Size.of(n_chunks, nv, 1), M.Size.of(128, 1, 1));
            e.barrier();

            // Stage 2: 4x DV-parallel NAX chunk recurrence across (nv, 4)
            e.setPipeline(self.gdn_wy_recur.?);
            e.setBuffer(sin_buf, sin_off, 0);
            e.setBuffer(sb, off_w, 1);
            e.setBuffer(sb, off_u, 2);
            e.setBuffer(sb, off_qs, 3);
            e.setBuffer(sb, off_ke, 4);
            e.setBuffer(sb, off_qk, 5);
            e.setBuffer(sb, off_ge, 6);
            e.setBuffer(sb, off_yr, 7);
            e.setBuffer(so_buf, so_off, 8);
            e.setValue(args, 9);
            e.dispatchGroups(M.Size.of(nv, 4, 1), M.Size.of(128, 1, 1));
            e.barrier();

            // Stage 3: vectorized RMSNorm + output gate
            e.setPipeline(self.gdn_wy_norm_gate.?);
            e.setBuffer(sb, off_yr, 0);
            e.setBuffer(x.buffer, x.offset, 1);
            e.setBuffer(nw, 0, 2);
            e.setBuffer(y.buffer, y.offset, 3);
            e.setValue(args, 4);
            e.dispatchGroups(M.Size.of(nv, (rows + 3) / 4, 1), M.Size.of(128, 1, 1));
            e.barrier();
            return 3;
        }

        pub fn idxScoresNax(
            self: *Self,
            e: M.ComputeEncoder,
            iq_buf: M.Buffer,
            iq_off: usize,
            pooled_buf: M.Buffer,
            pooled_off: usize,
            complete: []const i32,
            sc_buf: M.Buffer,
            sc_off: usize,
            rows: usize,
            nb: usize,
            hi: usize,
            top: usize,
            pages: ?QsaPages,
        ) !void {
            if (self.c.index_dim != 128) return error.Qwen4AttentionGeometry;
            const args: IdxScoreArgs = .{
                .rows = @intCast(rows),
                .nb = @intCast(nb),
                .hi = @intCast(hi),
                .top = @intCast(top),
            };
            e.setPipeline(if (pages != null) self.idx_scores_nax_paged.? else self.idx_scores_nax.?);
            e.setBuffer(iq_buf, iq_off, 0);
            e.setBuffer(pooled_buf, pooled_off, 1);
            e.setBytes(std.mem.sliceAsBytes(complete), 2);
            e.setBuffer(sc_buf, sc_off, 3);
            e.setValue(args, 4);
            if (pages) |pg| {
                e.setBuffer(pg.table, pg.table_off, 5);
                e.setValue(pg.page_bytes, 6);
                e.setValue(pg.pool_rows, 7);
            }
            // Avoid launching empty tiles for the unused capacity of a growing pool.
            const live = if (pages != null) @min(nb, @as(usize, @intCast(complete[rows - 1]))) else nb;
            e.dispatchGroups(M.Size.of((live + 127) / 128, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
            e.barrier();
            if (pages != null and rows >= 512 and !self.reported_paged_index) {
                self.reported_paged_index = true;
                std.log.info("qwen4_metal_moe: paged NAX index dispatched (rows={d})", .{rows});
            }
        }

        pub fn qsaFlashNax(
            self: *Self,
            e: M.ComputeEncoder,
            q_buf: M.Buffer,
            q_off: usize,
            kc_buf: M.Buffer,
            kc_off: usize,
            vc_buf: M.Buffer,
            vc_off: usize,
            ids_buf: M.Buffer,
            ids_off: usize,
            nk: []const i32,
            sparse: []const i32,
            out_buf: M.Buffer,
            out_off: usize,
            rows: usize,
            heads: usize,
            kvh: usize,
            ids_stride: usize,
            scale: f32,
            pages: ?QsaPages,
        ) !void {
            if (kvh == 0 or (heads % kvh) != 0 or (heads / kvh) > 16 or self.c.head_dim != 256) return error.Qwen4AttentionGeometry;
            const args: QsaFlashArgs = .{
                .rows = @intCast(rows),
                .heads = @intCast(heads),
                .kvh = @intCast(kvh),
                .ids_stride = @intCast(ids_stride),
                .scale = scale,
            };
            e.setPipeline(if (pages != null) self.qsa_flash_nax_paged.? else self.qsa_flash_nax.?);
            e.setBuffer(q_buf, q_off, 0);
            e.setBuffer(kc_buf, kc_off, 1);
            e.setBuffer(vc_buf, vc_off, 2);
            e.setBuffer(ids_buf, ids_off, 3);
            e.setBytes(std.mem.sliceAsBytes(nk), 4);
            e.setBytes(std.mem.sliceAsBytes(sparse), 5);
            e.setBuffer(out_buf, out_off, 6);
            e.setValue(args, 7);
            if (pages) |pg| {
                e.setBuffer(pg.table, pg.table_off, 8);
                e.setValue(pg.page_bytes, 9);
            }
            e.dispatchGroups(M.Size.of(kvh, rows, 1), M.Size.of(64, 1, 1));
            e.barrier();
            if (pages != null and rows >= 512 and !self.reported_paged_flash) {
                self.reported_paged_flash = true;
                std.log.info("qwen4_metal_moe: paged NAX flash dispatched (rows={d})", .{rows});
            }
        }

        pub fn run(self: *const Self, gpu: anytype, scratch: *Scratch, moe_w: anytype, layer: usize, x: Tensor) !Tensor {
            const ll = if (layer < self.local_layers.len) &(self.local_layers[layer] orelse return error.Qwen4RoutedLayer) else return error.Qwen4RoutedLayer;
            return self.runLocal(gpu, scratch, ll, moe_w, x);
        }

        pub fn runLocal(self: *const Self, gpu: anytype, scratch: *Scratch, ll: *const LocalLayer, moe_w: anytype, x: Tensor) !Tensor {
            const rows = x.rows;
            const H = self.c.hidden;
            const I = self.c.moe_intermediate;
            const E = self.c.num_experts;
            const K = self.c.topk;
            const pairs = rows * K;

            const margs: MoeArgs = .{
                .rows = @intCast(rows),
                .hidden = @intCast(H),
                .inter = @intCast(I),
                .num_experts = @intCast(E),
                .topk = @intCast(K),
                .n_tiles = 0,
            };

            // 1. Router logits: [rows, H] -> [rows, E]
            const ptok_routed = if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.begin(.moe_local) else {};
            const logits = try scratch.take(rows, E, .bf16);
            try gpu.project(moe_w.gate, x, logits);

            // 2. Top-K softmax routing on GPU (concurrent with shared_gu_swiglu_dec on decode!)
            const ids_t = try scratch.take(rows, K, .f32);
            const wts_t = try scratch.take(rows, K, .f32);
            const sh_inter: usize = @intCast(moe_w.shared_gate_proj.params.n);
            const fuse_shared_dec = !gpu.in_prefill and
                moe_w.shared_gate.params.format == .bf16 and
                moe_w.shared_gate_proj.params.format == .bf16 and
                moe_w.shared_up_proj.params.format == .bf16 and
                moe_w.shared_down_proj.params.format == .bf16 and
                (H & 7) == 0 and (sh_inter & 7) == 0;
            const sh_gate = try scratch.take(rows, 1, .bf16);
            const sa = try scratch.take(rows, sh_inter, .bf16);
            const prof_active = if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.active else false;
            const overlap_shared_gu = fuse_shared_dec and !prof_active;

            const e = try gpu.encoder();
            e.setPipeline(self.moe_route);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(ids_t.buffer, ids_t.offset, 1);
            e.setBuffer(wts_t.buffer, wts_t.offset, 2);
            e.setValue(margs, 3);
            e.dispatchGroups(M.Size.of((rows + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
            if (overlap_shared_gu) {
                // Shared-expert gate + gate_proj + up_proj + SwiGLU depends only on X, so run it
                // concurrently with the 1-TG moe_route to saturate all GPU cores and hide routing!
                const gu_args: GemvArgs = .{ .M = @intCast(rows), .N = @intCast(sh_inter), .K = @intCast(H), .dst_stride = @intCast(sh_inter), .col_off = 0, .split_k = 1 };
                e.setPipeline(self.shared_gu_swiglu_dec);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(moe_w.shared_gate.weight, 0, 1);
                e.setBuffer(moe_w.shared_gate_proj.weight, 0, 2);
                e.setBuffer(moe_w.shared_up_proj.weight, 0, 3);
                e.setBuffer(sh_gate.buffer, sh_gate.offset, 4);
                e.setBuffer(sa.buffer, sa.offset, 5);
                e.setValue(gu_args, 6);
                e.dispatchGroups(M.Size.of(sh_inter + 1, (rows + 3) / 4, 1), M.Size.of(128, 1, 1));
            }
            e.barrier();
            if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(if (overlap_shared_gu) 2 else 1);

            const act_t = try scratch.take(pairs, I, .bf16);
            var y_routed: ?Tensor = null;
            var eout_pf: ?Tensor = null;
            var eout_dec_f32: ?Tensor = null;

            if (!gpu.in_prefill) {
                if (rows >= self.grp_min_rows) {
                    // 0-ULP Bit-Exact Grouped-by-Expert Decode (BM=8): parallel 256-thread tile builder
                    // + reads each active expert ONCE across up to 8 tokens!
                    const max_tiles = @min(E, pairs) + pairs / 8 + 2;
                    const tiles_t = try scratch.take(max_tiles, 4, .f32);
                    const slots_t = try scratch.take(1, @max(pairs, 1), .f32);
                    const nt_t = try scratch.take(1, 4, .f32);
                    const eout_t = try scratch.take(pairs, H, .f32);

                    var bargs = margs;
                    bargs.n_tiles = 8;
                    e.setPipeline(self.moe_build_tiles_bm);
                    e.setBuffer(ids_t.buffer, ids_t.offset, 0);
                    e.setBuffer(tiles_t.buffer, tiles_t.offset, 1);
                    e.setBuffer(slots_t.buffer, slots_t.offset, 2);
                    e.setBuffer(nt_t.buffer, nt_t.offset, 3);
                    e.setValue(bargs, 4);
                    e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(256, 1, 1));
                    e.barrier();

                    if (self.c.moe_fp8) {
                        const gus = ll.gate_up_scale orelse return error.Qwen4MoeWeightShape;
                        const dns = ll.down_scale orelse return error.Qwen4MoeWeightShape;
                        e.setPipeline(self.moe_fp8_gu_grp);
                        e.setBuffer(x.buffer, x.offset, 0);
                        e.setBuffer(ll.gate_up, 0, 1);
                        e.setBuffer(gus, 0, 2);
                        e.setBuffer(tiles_t.buffer, tiles_t.offset, 3);
                        e.setBuffer(slots_t.buffer, slots_t.offset, 4);
                        e.setBuffer(act_t.buffer, act_t.offset, 5);
                        e.setBuffer(nt_t.buffer, nt_t.offset, 6);
                        e.setValue(margs, 7);
                        e.dispatchGroups(M.Size.of((I + 1) / 2, max_tiles, 1), M.Size.of(64, 1, 1));
                        e.barrier();

                        e.setPipeline(self.moe_fp8_dn_grp);
                        e.setBuffer(act_t.buffer, act_t.offset, 0);
                        e.setBuffer(ll.down, 0, 1);
                        e.setBuffer(dns, 0, 2);
                        e.setBuffer(tiles_t.buffer, tiles_t.offset, 3);
                        e.setBuffer(slots_t.buffer, slots_t.offset, 4);
                        e.setBuffer(eout_t.buffer, eout_t.offset, 5);
                        e.setBuffer(nt_t.buffer, nt_t.offset, 6);
                        e.setValue(margs, 7);
                        e.dispatchGroups(M.Size.of((H + 1) / 2, max_tiles, 1), M.Size.of(64, 1, 1));
                        e.barrier();
                    } else {
                        e.setPipeline(self.moe_gu_grp);
                        e.setBuffer(x.buffer, x.offset, 0);
                        e.setBuffer(ll.gate_up, 0, 1);
                        e.setBuffer(tiles_t.buffer, tiles_t.offset, 2);
                        e.setBuffer(slots_t.buffer, slots_t.offset, 3);
                        e.setBuffer(act_t.buffer, act_t.offset, 4);
                        e.setBuffer(nt_t.buffer, nt_t.offset, 5);
                        e.setValue(margs, 6);
                        e.dispatchGroups(M.Size.of((I + 1) / 2, max_tiles, 1), M.Size.of(64, 1, 1));
                        e.barrier();

                        e.setPipeline(self.moe_dn_grp);
                        e.setBuffer(act_t.buffer, act_t.offset, 0);
                        e.setBuffer(ll.down, 0, 1);
                        e.setBuffer(tiles_t.buffer, tiles_t.offset, 2);
                        e.setBuffer(slots_t.buffer, slots_t.offset, 3);
                        e.setBuffer(eout_t.buffer, eout_t.offset, 4);
                        e.setBuffer(nt_t.buffer, nt_t.offset, 5);
                        e.setValue(margs, 6);
                        e.dispatchGroups(M.Size.of((H + 1) / 2, max_tiles, 1), M.Size.of(64, 1, 1));
                        e.barrier();
                    }

                    if (fuse_shared_dec) {
                        eout_dec_f32 = eout_t;
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(3);
                    } else {
                        y_routed = try scratch.take(rows, H, .bf16);
                        e.setPipeline(self.moe_combine_f32);
                        e.setBuffer(eout_t.buffer, eout_t.offset, 0);
                        e.setBuffer(wts_t.buffer, wts_t.offset, 1);
                        e.setBuffer(y_routed.?.buffer, y_routed.?.offset, 2);
                        e.setValue(margs, 3);
                        e.dispatchGroups(M.Size.of((H + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                        e.barrier();
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(4);
                    }
                } else if (self.c.moe_fp8) {
                    const gus = ll.gate_up_scale orelse return error.Qwen4MoeWeightShape;
                    const dns = ll.down_scale orelse return error.Qwen4MoeWeightShape;
                    e.setPipeline(self.moe_fp8_gu_dec);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(ll.gate_up, 0, 1);
                    e.setBuffer(gus, 0, 2);
                    e.setBuffer(ids_t.buffer, ids_t.offset, 3);
                    e.setBuffer(act_t.buffer, act_t.offset, 4);
                    e.setValue(margs, 5);
                    e.dispatchGroups(M.Size.of((I + 3) / 4, pairs, 1), M.Size.of(128, 1, 1));
                    e.barrier();

                    if (overlap_shared_gu) {
                        const y_out = try scratch.take(rows, H, .bf16);
                        var dargs = margs;
                        dargs.n_tiles = @intCast(sh_inter);
                        e.setPipeline(self.moe_fp8_dc_shared_dec);
                        e.setBuffer(act_t.buffer, act_t.offset, 0);
                        e.setBuffer(ll.down, 0, 1);
                        e.setBuffer(dns, 0, 2);
                        e.setBuffer(ids_t.buffer, ids_t.offset, 3);
                        e.setBuffer(wts_t.buffer, wts_t.offset, 4);
                        e.setBuffer(sa.buffer, sa.offset, 5);
                        e.setBuffer(moe_w.shared_down_proj.weight, 0, 6);
                        e.setBuffer(sh_gate.buffer, sh_gate.offset, 7);
                        e.setBuffer(y_out.buffer, y_out.offset, 8);
                        e.setValue(dargs, 9);
                        e.dispatchGroups(M.Size.of((H + 3) / 4, rows, 1), M.Size.of(64, 1, 1));
                        e.barrier();
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(2);
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.end(ptok_routed);
                        return y_out;
                    }

                    y_routed = try scratch.take(rows, H, .bf16);
                    e.setPipeline(self.moe_fp8_dc_dec);
                    e.setBuffer(act_t.buffer, act_t.offset, 0);
                    e.setBuffer(ll.down, 0, 1);
                    e.setBuffer(dns, 0, 2);
                    e.setBuffer(ids_t.buffer, ids_t.offset, 3);
                    e.setBuffer(wts_t.buffer, wts_t.offset, 4);
                    e.setBuffer(y_routed.?.buffer, y_routed.?.offset, 5);
                    e.setValue(margs, 6);
                    e.dispatchGroups(M.Size.of((H + 3) / 4, rows, 1), M.Size.of(64, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(2);
                } else {
                    // Decode / verify: tuned swizzled BF16 MoE (sg=4,rps=2 gate_up_glu + sg=4,rps=2 down_combine, TG=128!)
                    e.setPipeline(self.moe_gu_dec);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(ll.gate_up, 0, 1);
                    e.setBuffer(ids_t.buffer, ids_t.offset, 2);
                    e.setBuffer(act_t.buffer, act_t.offset, 3);
                    e.setValue(margs, 4);
                    e.dispatchGroups(M.Size.of((I + 7) / 8, pairs, 1), M.Size.of(128, 1, 1));
                    e.barrier();

                    if (overlap_shared_gu) {
                        const y_out = try scratch.take(rows, H, .bf16);
                        var dargs = margs;
                        dargs.n_tiles = @intCast(sh_inter);
                        e.setPipeline(self.moe_dc_shared_dec);
                        e.setBuffer(act_t.buffer, act_t.offset, 0);
                        e.setBuffer(ll.down, 0, 1);
                        e.setBuffer(ids_t.buffer, ids_t.offset, 2);
                        e.setBuffer(wts_t.buffer, wts_t.offset, 3);
                        e.setBuffer(sa.buffer, sa.offset, 4);
                        e.setBuffer(moe_w.shared_down_proj.weight, 0, 5);
                        e.setBuffer(sh_gate.buffer, sh_gate.offset, 6);
                        e.setBuffer(y_out.buffer, y_out.offset, 7);
                        e.setValue(dargs, 8);
                        e.dispatchGroups(M.Size.of((H + 7) / 8, rows, 1), M.Size.of(128, 1, 1));
                        e.barrier();
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(2);
                        if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.end(ptok_routed);
                        return y_out;
                    }

                    y_routed = try scratch.take(rows, H, .bf16);
                    e.setPipeline(self.moe_dc_dec);
                    e.setBuffer(act_t.buffer, act_t.offset, 0);
                    e.setBuffer(ll.down, 0, 1);
                    e.setBuffer(ids_t.buffer, ids_t.offset, 2);
                    e.setBuffer(wts_t.buffer, wts_t.offset, 3);
                    e.setBuffer(y_routed.?.buffer, y_routed.?.offset, 4);
                    e.setValue(margs, 5);
                    e.dispatchGroups(M.Size.of((H + 7) / 8, rows, 1), M.Size.of(128, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(2);
                }
            } else {
                // Prefill: parallel 256-thread GPU tile builder + Metal 4 NAX (BM=64, BN=64/128)
                // or simdgroup MMA fallback (BM=16, BN=32) grouped MoE!
                const tile_bm: usize = if (self.use_nax) 64 else 16;
                const bn_gu: usize = if (self.use_nax) 64 else 32;
                const bn_dn: usize = if (self.use_nax) 128 else 32;
                const tg_moe: usize = if (self.use_nax) 256 else 128;
                const max_tiles = E + pairs / tile_bm + 2;
                const tiles_t = try scratch.take(max_tiles, 4, .f32); // 16 bytes per GroupedTile
                const slots_t = try scratch.take(1, @max(pairs, 1), .f32);
                const nt_t = try scratch.take(1, 4, .f32);
                const eout_t = try scratch.take(pairs, H, .bf16);

                var bargs = margs;
                bargs.n_tiles = @intCast(tile_bm);
                e.setPipeline(self.moe_build_tiles_bm);
                e.setBuffer(ids_t.buffer, ids_t.offset, 0);
                e.setBuffer(tiles_t.buffer, tiles_t.offset, 1);
                e.setBuffer(slots_t.buffer, slots_t.offset, 2);
                e.setBuffer(nt_t.buffer, nt_t.offset, 3);
                e.setValue(bargs, 4);
                e.dispatchGroups(M.Size.of(1, 1, 1), M.Size.of(256, 1, 1));
                e.barrier();
                if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);

                if (self.c.moe_fp8) {
                    const gus = ll.gate_up_scale orelse return error.Qwen4MoeWeightShape;
                    const dns = ll.down_scale orelse return error.Qwen4MoeWeightShape;
                    e.setPipeline(if (self.use_nax) self.moe_fp8_gu_nax.? else self.moe_fp8_gu_mma);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(ll.gate_up, 0, 1);
                    e.setBuffer(gus, 0, 2);
                    e.setBuffer(tiles_t.buffer, tiles_t.offset, 3);
                    e.setBuffer(slots_t.buffer, slots_t.offset, 4);
                    e.setBuffer(act_t.buffer, act_t.offset, 5);
                    e.setBuffer(nt_t.buffer, nt_t.offset, 6);
                    e.setValue(margs, 7);
                    e.dispatchGroups(M.Size.of((I + bn_gu - 1) / bn_gu, max_tiles, 1), M.Size.of(tg_moe, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);

                    e.setPipeline(if (self.use_nax) self.moe_fp8_dn_nax.? else self.moe_fp8_dn_mma);
                    e.setBuffer(act_t.buffer, act_t.offset, 0);
                    e.setBuffer(ll.down, 0, 1);
                    e.setBuffer(dns, 0, 2);
                    e.setBuffer(tiles_t.buffer, tiles_t.offset, 3);
                    e.setBuffer(slots_t.buffer, slots_t.offset, 4);
                    e.setBuffer(eout_t.buffer, eout_t.offset, 5);
                    e.setBuffer(nt_t.buffer, nt_t.offset, 6);
                    e.setValue(margs, 7);
                    e.dispatchGroups(M.Size.of((H + bn_dn - 1) / bn_dn, max_tiles, 1), M.Size.of(tg_moe, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);
                } else {
                    e.setPipeline(if (self.use_nax) self.moe_gu_nax.? else self.moe_gu_mma);
                    e.setBuffer(x.buffer, x.offset, 0);
                    e.setBuffer(ll.gate_up, 0, 1);
                    e.setBuffer(tiles_t.buffer, tiles_t.offset, 2);
                    e.setBuffer(slots_t.buffer, slots_t.offset, 3);
                    e.setBuffer(act_t.buffer, act_t.offset, 4);
                    e.setBuffer(nt_t.buffer, nt_t.offset, 5);
                    e.setValue(margs, 6);
                    e.dispatchGroups(M.Size.of((I + bn_gu - 1) / bn_gu, max_tiles, 1), M.Size.of(tg_moe, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);

                    e.setPipeline(if (self.use_nax) self.moe_dn_nax.? else self.moe_dn_mma);
                    e.setBuffer(act_t.buffer, act_t.offset, 0);
                    e.setBuffer(ll.down, 0, 1);
                    e.setBuffer(tiles_t.buffer, tiles_t.offset, 2);
                    e.setBuffer(slots_t.buffer, slots_t.offset, 3);
                    e.setBuffer(eout_t.buffer, eout_t.offset, 4);
                    e.setBuffer(nt_t.buffer, nt_t.offset, 5);
                    e.setValue(margs, 6);
                    e.dispatchGroups(M.Size.of((H + bn_dn - 1) / bn_dn, max_tiles, 1), M.Size.of(tg_moe, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);
                }

                if ((H & 3) == 0) {
                    eout_pf = eout_t;
                } else {
                    y_routed = try scratch.take(rows, H, .bf16);
                    e.setPipeline(self.moe_combine);
                    e.setBuffer(eout_t.buffer, eout_t.offset, 0);
                    e.setBuffer(wts_t.buffer, wts_t.offset, 1);
                    e.setBuffer(y_routed.?.buffer, y_routed.?.offset, 2);
                    e.setValue(margs, 3);
                    e.dispatchGroups(M.Size.of(((H / 4) + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                    e.barrier();
                    if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);
                }
            }
            if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.end(ptok_routed);

            // 3. Shared expert
            const ptok_shared = if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.begin(.moe_shared) else {};
            defer if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.end(ptok_shared);
            if (fuse_shared_dec) {
                // Fused 2-launch decode shared expert (replaces 9 launches/layer -> 2 launches/layer,
                // and overlaps shared_gu_swiglu_dec concurrently with moe_gu_dec when unprofiled!)
                const y_out = try scratch.take(rows, H, .bf16);
                const e_sh = try gpu.encoder();
                if (!overlap_shared_gu) {
                    const gu_args: GemvArgs = .{
                        .M = @intCast(rows),
                        .N = @intCast(sh_inter),
                        .K = @intCast(H),
                        .dst_stride = @intCast(sh_inter),
                        .col_off = 0,
                        .split_k = 1,
                    };
                    e_sh.setPipeline(self.shared_gu_swiglu_dec);
                    e_sh.setBuffer(x.buffer, x.offset, 0);
                    e_sh.setBuffer(moe_w.shared_gate.weight, 0, 1);
                    e_sh.setBuffer(moe_w.shared_gate_proj.weight, 0, 2);
                    e_sh.setBuffer(moe_w.shared_up_proj.weight, 0, 3);
                    e_sh.setBuffer(sh_gate.buffer, sh_gate.offset, 4);
                    e_sh.setBuffer(sa.buffer, sa.offset, 5);
                    e_sh.setValue(gu_args, 6);
                    e_sh.dispatchGroups(M.Size.of(sh_inter + 1, (rows + 3) / 4, 1), M.Size.of(128, 1, 1));
                    e_sh.barrier();
                }

                const dn_args: GemvArgs = .{
                    .M = @intCast(rows),
                    .N = @intCast(H),
                    .K = @intCast(sh_inter),
                    .dst_stride = @intCast(H),
                    .col_off = 0,
                    .split_k = if (eout_dec_f32 != null) @intCast(K) else 0,
                };
                e_sh.setPipeline(self.shared_dn_add_dec);
                e_sh.setBuffer(sa.buffer, sa.offset, 0);
                e_sh.setBuffer(moe_w.shared_down_proj.weight, 0, 1);
                e_sh.setBuffer(sh_gate.buffer, sh_gate.offset, 2);
                if (y_routed) |yr| {
                    e_sh.setBuffer(yr.buffer, yr.offset, 3);
                } else {
                    e_sh.setBuffer(y_out.buffer, y_out.offset, 3);
                }
                if (eout_dec_f32) |ef| {
                    e_sh.setBuffer(ef.buffer, ef.offset, 4);
                } else {
                    e_sh.setBuffer(wts_t.buffer, wts_t.offset, 4);
                }
                e_sh.setBuffer(wts_t.buffer, wts_t.offset, 5);
                e_sh.setBuffer(y_out.buffer, y_out.offset, 6);
                e_sh.setValue(dn_args, 7);
                e_sh.dispatchGroups(M.Size.of((H + 3) / 4, (rows + 3) / 4, 1), M.Size.of(64, 1, 1));
                e_sh.barrier();
                if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(if (overlap_shared_gu) 1 else 2);
                return y_out;
            }
            const y_shared = try scratch.take(rows, H, .bf16);
            try gpu.project(moe_w.shared_gate, x, sh_gate);
            if (gpu.in_prefill and self.use_nax and rows > 8 and
                moe_w.shared_gate_proj.params.format == .bf16 and moe_w.shared_up_proj.params.format == .bf16 and
                (sh_inter % 128) == 0 and (H % 64) == 0)
            {
                self.denseGuSwigluNax(try gpu.encoder(), x, moe_w.shared_gate_proj.weight, moe_w.shared_up_proj.weight, sa, sh_inter, H);
                if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);
            } else {
                const sg = try scratch.take(rows, sh_inter, .bf16);
                const su = try scratch.take(rows, sh_inter, .bf16);
                try gpu.project(moe_w.shared_gate_proj, x, sg);
                try gpu.project(moe_w.shared_up_proj, x, su);
                try gpu.swiglu(sg, su, sa);
            }
            try gpu.project(moe_w.shared_down_proj, sa, y_shared);

            // 4. Final output: y_out = bf16(y_routed + bf16(bf16(sigmoid(sh_gate)) * y_shared))
            const y_out = try scratch.take(rows, H, .bf16);
            const e_sh = try gpu.encoder();
            if (eout_pf) |eout_t| {
                e_sh.setPipeline(self.moe_combine_add_shared);
                e_sh.setBuffer(eout_t.buffer, eout_t.offset, 0);
                e_sh.setBuffer(wts_t.buffer, wts_t.offset, 1);
                e_sh.setBuffer(y_shared.buffer, y_shared.offset, 2);
                e_sh.setBuffer(sh_gate.buffer, sh_gate.offset, 3);
                e_sh.setBuffer(y_out.buffer, y_out.offset, 4);
                e_sh.setValue(margs, 5);
                e_sh.dispatchGroups(M.Size.of(((H / 4) + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                e_sh.barrier();
            } else {
                e_sh.setPipeline(self.moe_add_shared);
                e_sh.setBuffer(y_routed.?.buffer, y_routed.?.offset, 0);
                e_sh.setBuffer(y_shared.buffer, y_shared.offset, 1);
                e_sh.setBuffer(sh_gate.buffer, sh_gate.offset, 2);
                e_sh.setBuffer(y_out.buffer, y_out.offset, 3);
                e_sh.setValue(margs, 4);
                e_sh.dispatchGroups(M.Size.of((H + 255) / 256, rows, 1), M.Size.of(256, 1, 1));
                e_sh.barrier();
            }
            if (comptime @hasField(@TypeOf(gpu.*), "prof")) gpu.prof.addLaunch(1);
            return y_out;
        }
    };
}
