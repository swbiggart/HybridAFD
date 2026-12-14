// SPDX-License-Identifier: Apache-2.0
// Derived from upstream TensorFold (third_party/TENSORFOLD_PIN) and modified for HybridAFD.
//! CUDA implements the same dense graph and raw weight products on the engine's own driver and inference stream.
const std = @import("std");
const cfg = @import("config.zig");
const core = @import("core");
const seg_graph = @import("afd_common").cuda_segment_graph;

extern "c" fn qwen4_afd_tuning_init(explicit_path: ?[*:0]const u8) c_int;
extern "c" fn qwen4_afd_tuning_loaded() c_int;
extern "c" fn qwen4_afd_tuning_source_path() [*:0]const u8;
extern "c" fn qwen4_afd_select_bf16_decode_nw(rows: c_int, n: c_int, k: c_int) c_int;
pub fn Gpu(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Model = @import("model.zig").Model(B);
    const Scratch = @import("arena.zig").Arena(B);
    const Tensor = Scratch.Tensor;
    const Projection = core.weight_only_cuda_adapter(core.weight_only, C);
    const Activation = core.hc_activation_cuda_adapter(core.hc_activation, C);
    const Pointwise = core.hc_pointwise_cuda_adapter(core.hc_pointwise, C);
    const Hc = @import("cuda_hc.zig").Kernels(C);
    const Gdn = @import("cuda_gdn.zig").Kernels(C);
    const Attention = @import("cuda_attention.zig").Kernels(C);
    const Ple = @import("cuda_ple.zig").Kernels(C);
    const Moe = @import("cuda_moe_afd.zig").Moe(C);
    const Mtp = @import("cuda_mtp.zig").Mtp(C);
    const DFlash2 = @import("cuda_dflash2.zig").DFlash2(C);
    return struct {
        const Self = @This();
        pub const Storage = B;
        pub const MtpType = Mtp;
        pub const DFlash2Type = DFlash2;
        pub const kind: @import("native_admission.zig").Backend = .cuda;
        pub const Images = struct { projection: []const u8, hc_scalar: []const u8, hc: []const u8, gdn: []const u8, attention: []const u8, batch: []const u8, ple: []const u8 };
        const LtKey = struct { m: u32, n: u32, k: u32, ldc: u32 };
        const LtCanonKey = struct { n: u32, k: u32, ldc: u32 };
        const LtQsaKey = struct { m: u32, n: u32 };
        const LtPlan = struct {
            desc: C.cublaslt.MatmulDesc,
            a: C.cublaslt.Layout,
            b: C.cublaslt.Layout,
            c: C.cublaslt.Layout,
            algo: C.cublaslt.Algo,
            workspace_need: usize,
        };
        const lt_workspace_bytes: usize = 32 * 1024 * 1024;
        const lt_plans_cap: usize = 512;
        const lt_qsa_plans_cap: usize = 256;
        const lt_gdn_plans_cap: usize = 128;
        const qsa_shared_bytes: u32 = (16 + 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
        const qsa_fast_shared_bytes: u32 = (16 + 64) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
        const qsa_bq4_shared_bytes: u32 = (32 + 32) * (256 + 8) * 2 + 32 * (32 + 8) * 2;
        const gdn_bv32_shared_bytes: u32 = 32 * 128 * 4 + 32 * 136 * 2 + 64 * 136 * 2 + 64 * 40 * 2 + 64 * 72 * 2 + 64 * 4;
        const PackedProj = struct {
            buf: C.DeviceBuffer,
            mat: Model.Matrix,
        };
        pub const max_graph_items: usize = 8;
        pub const max_graph_rows: usize = 64;
        pub const graph_cache_cap: usize = 128;
        pub const seg_graph_cache_cap: usize = 1024;
        pub const SegGraph = seg_graph;
        pub const SegGraphBackend = struct {
            backend: *B,
            pub fn beginCapture(self: *SegGraphBackend) !void {
                try C.graph.beginCapture(self.backend.stream, .thread_local);
            }
            pub fn endCaptureInstantiateUpload(self: *SegGraphBackend) !C.graph.Exec {
                var cg = try C.graph.endCapture(self.backend.stream);
                defer cg.deinit();
                var exec = try cg.instantiate();
                errdefer exec.deinit();
                try exec.upload(self.backend.stream);
                return exec;
            }
            pub fn abortCapture(self: *SegGraphBackend) void {
                if (C.graph.endCapture(self.backend.stream)) |cg_abort| {
                    var cg_mut = cg_abort;
                    cg_mut.deinit();
                } else |_| {}
            }
            pub fn launchExec(self: *SegGraphBackend, exec: C.graph.Exec) !void {
                try exec.launchOn(self.backend.stream);
            }
            pub fn destroyExec(self: *SegGraphBackend, exec: *C.graph.Exec) void {
                self.backend.drain() catch {};
                exec.deinit();
            }
        };
        pub const GraphKey = struct {
            n_items: u8 = 0,
            has_dflash2: bool = false,
            has_mtp: bool = false,
            slot_idx: [max_graph_items]u8 = @splat(0),
            rows: [max_graph_items]u8 = @splat(0),
            pub fn eql(a: GraphKey, b: GraphKey) bool {
                return a.n_items == b.n_items and
                    a.has_dflash2 == b.has_dflash2 and
                    a.has_mtp == b.has_mtp and
                    std.mem.eql(u8, a.slot_idx[0..a.n_items], b.slot_idx[0..b.n_items]) and
                    std.mem.eql(u8, a.rows[0..a.n_items], b.rows[0..b.n_items]);
            }
        };
        pub const GraphEntry = struct {
            used: bool = false,
            key: GraphKey = .{},
            exec: C.graph.Exec = undefined,
            logits: Tensor = undefined,
            lru: u64 = 0,
        };
        pub const CudaApi = C;
        alloc: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        rounding: core.hc_pointwise.Rounding,
        projection: ?Projection.Kernels = null,
        activation: ?Activation.Kernels = null,
        pointwise: ?Pointwise.Kernels = null,
        hc: ?Hc = null,
        gdn: ?Gdn = null,
        attention: ?Attention = null,
        lexical: ?Ple = null,
        moe: ?Moe = null,
        afd_mod: ?C.Module = null,
        fast_mod: ?C.Module = null,
        gemm_bf16_fn: ?C.Function = null,
        gemm_narrow_fn: ?C.Function = null,
        gemm_splitk_fn: ?C.Function = null,
        splitk_reduce_fn: ?C.Function = null,
        gemv_r: [5]?C.Function = @splat(null),
        gemv_nw8_r: [4]?C.Function = @splat(null),
        gemv_sk: [5]?C.Function = @splat(null),
        hc_norm_fused_fn: ?C.Function = null,
        hc_writeback_vec_fn: ?C.Function = null,
        hc_mix_vec_fn: ?C.Function = null,
        hc_activate_vec_fn: ?C.Function = null,
        hc_up_mix_fn: ?C.Function = null,
        hc_wb_norm_inject_fn: ?C.Function = null,
        hc_wb_d2048_fn: ?C.Function = null,
        hc_wb_norm_dec_fn: ?C.Function = null,
        hc_down_act_inj_dec_r: [5]?C.Function = @splat(null),
        hc_up_mix_dec_r: [5]?C.Function = @splat(null),
        swiglu_vec_fn: ?C.Function = null,
        broadcast_streams_fn: ?C.Function = null,
        qsa_relu_sum_fn: ?C.Function = null,
        qsa_scores_batch_fn: ?C.Function = null,
        qsa_select_fast_fn: ?C.Function = null,
        qsa_attn_fast_fn: ?C.Function = null,
        qsa_build_union_fn: ?C.Function = null,
        qsa_attn_bq4_fn: ?C.Function = null,
        attn_fused_fn: ?C.Function = null,
        // D26 Paged QSA kernels (upstream `flashnext_attn` + `qwen4_afd` `tf_common::Pg`).
        attn_prep_paged_fn: ?C.Function = null,
        qsa_pool_paged_fn: ?C.Function = null,
        qsa_scores_paged_fn: ?C.Function = null,
        qsa_scores_gen_paged_fn: ?C.Function = null,
        attn_chunks_paged_fn: ?C.Function = null,
        attn_fused_paged_fn: ?C.Function = null,
        qsa_attn_fast_paged_fn: ?C.Function = null,
        pack_slice_fn: ?C.Function = null,
        save_conv_fn: ?C.Function = null,
        gdn_prefill_fn: ?C.Function = null,
        gdn_prefill_prep_fn: ?C.Function = null,
        gdn_prefill_recur_fn: ?C.Function = null,
        gdn_decode_recur_fn: ?C.Function = null,
        gdn_prefill_epilogue_fn: ?C.Function = null,
        gdn_chunk_prep_fn: ?C.Function = null,
        gdn_wy_intra_fn: ?C.Function = null,
        gdn_chunk_state_fn: ?C.Function = null,
        gdn_wy_fused_fn: ?C.Function = null,
        gdn_chunk_state_bv32_fn: ?C.Function = null,
        packed_proj: [cfg.max_layers]?PackedProj = @splat(null),
        hc_wb_stash_buf: ?C.DeviceBuffer = null,
        hc_inj_stash_buf: ?C.DeviceBuffer = null,
        splitk_buf: ?C.DeviceBuffer = null,
        lt: ?C.cublaslt.Library = null,
        lt_handle: C.cublaslt.Handle = null,
        lt_workspace: ?C.DeviceBuffer = null,
        lt_plans: std.AutoHashMapUnmanaged(LtKey, LtPlan) = .empty,
        lt_plan_failed: std.AutoHashMapUnmanaged(LtKey, void) = .empty,
        lt_canon: std.AutoHashMapUnmanaged(LtCanonKey, C.cublaslt.Algo) = .empty,
        lt_gdn_plans: std.AutoHashMapUnmanaged(u32, LtPlan) = .empty,
        lt_gdn_failed: std.AutoHashMapUnmanaged(u32, void) = .empty,
        lt_gdn_canon: ?C.cublaslt.Algo = null,
        lt_qsa_plans: std.AutoHashMapUnmanaged(LtQsaKey, LtPlan) = .empty,
        lt_qsa_failed: std.AutoHashMapUnmanaged(LtQsaKey, void) = .empty,
        lt_qsa_canon: ?C.cublaslt.Algo = null,
        use_cublaslt: bool = true,
        use_gdn_fast: bool = true,
        use_gdn_chunk: bool = true,
        use_gdn_fused: bool = true,
        use_qsa_cublaslt: bool = true,
        use_qsa_fast: bool = true,
        use_qsa_bq4: bool = true,
        use_hc_fused: bool = true,
        use_packed_proj: bool = true,
        use_cuda_graphs: bool = true,
        use_segment_graphs: bool = true,
        use_pdl: bool = false,
        gdn_chunk_fallback_logged: bool = false,
        in_prefill: bool = false,
        graph_pos_ptr: u64 = 0,
        graph_seg_idx: usize = 0,
        graph_cache: [graph_cache_cap]GraphEntry = @splat(.{}),
        graph_miss_ring: [16]GraphKey = @splat(.{}),
        graph_miss_used: [16]bool = @splat(false),
        graph_miss_pos: usize = 0,
        seg_graphs: seg_graph.SegmentGraphCache(C.graph.Exec, seg_graph_cache_cap) = .{},
        graph_lru: u64 = 0,
        graph_host_buf: ?C.HostBuffer = null,
        graph_dev_buf: ?C.DeviceBuffer = null,
        graph_stage_ev: ?C.Event = null,
        graph_stage_pending: bool = false,
        graph_embed_off: usize = 64,
        graph_ple_off: usize = 64,
        graph_ple_stride: usize = 0,
        prof: @import("cuda_prof.zig").Profiler(C) = .{},
        rope: ?C.DeviceBuffer = null,
        trace: ?@import("node_trace.zig").Sink(B) = null,
        fn envFlagDefaultTrue(name: [*:0]const u8) bool {
            const env_val = std.c.getenv(name) orelse return true;
            const s = std.mem.span(env_val);
            return !(s.len > 0 and s[0] == '0');
        }
        pub fn load(a: std.mem.Allocator, b: *B, c: *const cfg.Config, p: *cfg.Problem, images: Images, rounding: core.hc_pointwise.Rounding) !Self {
            try b.enter();
            if (b.stream.d != b.driver) return error.Qwen4DeviceContext;
            _ = try @import("native_admission.zig").check(c, .cuda, p);
            var out: Self = .{
                .alloc = a,
                .backend = b,
                .c = c,
                .rounding = rounding,
                .use_cublaslt = envFlagDefaultTrue("AFD_PREFILL_CUBLASLT"),
                .use_gdn_fast = envFlagDefaultTrue("AFD_GDN_FAST"),
                .use_gdn_chunk = @import("native_admission.zig").cudaGdnChunkEnabled(),
                .use_gdn_fused = envFlagDefaultTrue("AFD_GDN_FUSED"),
                .use_qsa_cublaslt = envFlagDefaultTrue("AFD_QSA_CUBLASLT"),
                .use_qsa_fast = envFlagDefaultTrue("AFD_QSA_FAST"),
                .use_qsa_bq4 = envFlagDefaultTrue("AFD_QSA_BQ4"),
                .use_hc_fused = envFlagDefaultTrue("AFD_HC_FUSED"),
                .use_packed_proj = envFlagDefaultTrue("AFD_PACKED_PROJ"),
                .use_cuda_graphs = envFlagDefaultTrue("AFD_CUDA_GRAPHS"),
                .use_segment_graphs = seg_graph.envSegmentGraphsEnabled(),
                .prof = @import("cuda_prof.zig").Profiler(C).init(b.driver, b.stream),
            };
            const cc_major: c_int = if (b.context) |ctx| (ctx.attribute(.compute_capability_major) catch 0) else 0;
            out.use_segment_graphs = out.use_cuda_graphs and out.use_segment_graphs;
            out.use_pdl = seg_graph.envPdlEnabled() and cc_major >= 9;
            out.seg_graphs = seg_graph.SegmentGraphCache(C.graph.Exec, seg_graph_cache_cap).init(
                out.use_segment_graphs,
                out.use_pdl,
                &@import("cuda_afd.zig").global_stats,
            );
            @import("cuda_afd.zig").setCudaGraphEnabled(out.use_cuda_graphs);
            errdefer out.drop();
            out.projection = try Projection.Kernels.load(b.driver, images.projection, false);
            out.activation = try Activation.Kernels.load(b.driver, images.hc_scalar, false);
            out.pointwise = try Pointwise.Kernels.load(b.driver, images.hc_scalar, false);
            const qwen4_fatbins = @import("qwen4_fatbins");
            if (qwen4_fatbins.qwen4_afd.len > 0) {
                out.afd_mod = try C.Module.load(b.driver, qwen4_fatbins.qwen4_afd);
            }
            if (out.afd_mod) |hm| {
                try b.preparePageCheck(try hm.function("qwen4_kv_page_mismatch"));
                out.gemm_bf16_fn = hm.function("qwen4_gemm_bf16") catch null;
                out.gemm_narrow_fn = hm.function("qwen4_gemm_bf16_narrow") catch null;
                out.gemm_splitk_fn = hm.function("qwen4_gemm_bf16_splitk") catch null;
                out.splitk_reduce_fn = hm.function("qwen4_splitk_reduce") catch null;
                out.gemv_r = .{
                    hm.function("qwen4_gemv_bf16_r1") catch null,
                    hm.function("qwen4_gemv_bf16_r2") catch null,
                    hm.function("qwen4_gemv_bf16_r4") catch null,
                    hm.function("qwen4_gemv_bf16_r8") catch null,
                    hm.function("qwen4_gemv_bf16_r16") catch null,
                };
                out.gemv_nw8_r = .{
                    hm.function("qwen4_gemv_bf16_nw8_r1") catch null,
                    hm.function("qwen4_gemv_bf16_nw8_r2") catch null,
                    hm.function("qwen4_gemv_bf16_nw8_r4") catch null,
                    hm.function("qwen4_gemv_bf16_nw8_r8") catch null,
                };
                out.gemv_sk = .{
                    hm.function("qwen4_gemv_bf16_sk_r1") catch null,
                    hm.function("qwen4_gemv_bf16_sk_r2") catch null,
                    hm.function("qwen4_gemv_bf16_sk_r4") catch null,
                    hm.function("qwen4_gemv_bf16_sk_r8") catch null,
                    hm.function("qwen4_gemv_bf16_sk_r16") catch null,
                };
                out.hc_norm_fused_fn = hm.function("qwen4_hc_norm_fused") catch null;
                out.hc_writeback_vec_fn = hm.function("qwen4_hc_writeback_vec") catch null;
                out.hc_mix_vec_fn = hm.function("qwen4_hc_mix_vec") catch null;
                out.hc_activate_vec_fn = hm.function("qwen4_hc_activate_vec") catch null;
                out.swiglu_vec_fn = hm.function("qwen4_swiglu_vec") catch null;
                out.broadcast_streams_fn = hm.function("qwen4_broadcast_streams") catch null;
                out.qsa_relu_sum_fn = hm.function("qwen4_qsa_relu_sum") catch null;
                if (hm.function("qwen4_qsa_attn_fast")) |qf| {
                    if (qf.allowDynamicShared(qsa_fast_shared_bytes)) |_| {
                        out.qsa_attn_fast_fn = qf;
                    } else |err| {
                        std.log.warn("qwen4_afd: allowDynamicShared({d}) failed for qwen4_qsa_attn_fast ({s}); falling back", .{ qsa_fast_shared_bytes, @errorName(err) });
                    }
                } else |_| {}
                out.qsa_scores_gen_paged_fn = hm.function("qwen4_qsa_scores_paged") catch null;
                if (hm.function("qwen4_qsa_attn_fast_paged")) |qfp| {
                    if (qfp.allowDynamicShared(qsa_fast_shared_bytes)) |_| {
                        out.qsa_attn_fast_paged_fn = qfp;
                    } else |err| {
                        std.log.warn("qwen4_afd: allowDynamicShared({d}) failed for qwen4_qsa_attn_fast_paged ({s}); falling back", .{ qsa_fast_shared_bytes, @errorName(err) });
                    }
                } else |_| {}
                out.pack_slice_fn = hm.function("qwen4_pack_slice") catch null;
                out.save_conv_fn = hm.function("qwen4_save_conv") catch null;
                out.gdn_prefill_fn = hm.function("qwen4_gdn_prefill") catch null;
                out.gdn_prefill_prep_fn = hm.function("qwen4_gdn_prefill_prep") catch null;
                out.gdn_prefill_recur_fn = hm.function("qwen4_gdn_prefill_recur") catch null;
                out.gdn_decode_recur_fn = hm.function("qwen4_gdn_decode_recur") catch null;
                out.gdn_prefill_epilogue_fn = hm.function("qwen4_gdn_prefill_epilogue") catch null;
                out.gdn_chunk_prep_fn = hm.function("qwen4_gdn_chunk_prep") catch null;
                out.gdn_wy_intra_fn = hm.function("qwen4_gdn_wy_intra") catch null;
                out.gdn_chunk_state_fn = hm.function("qwen4_gdn_chunk_state") catch null;
            }
            if (qwen4_fatbins.qwen4_bf16_experts_swiglu.len > 0) {
                if (C.Module.load(b.driver, qwen4_fatbins.qwen4_bf16_experts_swiglu)) |fm| {
                    out.fast_mod = fm;
                    out.qsa_scores_batch_fn = fm.function("qwen4_qsa_scores_batch") catch null;
                    out.qsa_select_fast_fn = fm.function("qwen4_qsa_select_fast") catch null;
                    out.qsa_build_union_fn = fm.function("qwen4_qsa_build_union_bq4") catch null;
                    if (fm.function("qwen4_qsa_attn_bq4_union")) |qf4| {
                        if (qf4.allowDynamicShared(qsa_bq4_shared_bytes)) |_| {
                            out.qsa_attn_bq4_fn = qf4;
                        } else |err| {
                            std.log.warn("qwen4_afd: allowDynamicShared({d}) failed for qwen4_qsa_attn_bq4_union ({s}); falling back", .{ qsa_bq4_shared_bytes, @errorName(err) });
                        }
                    } else |_| {}
                    out.hc_up_mix_fn = fm.function("qwen4_hc_up_mix") catch null;
                    out.hc_wb_norm_inject_fn = fm.function("qwen4_hc_wb_norm_inject") catch null;
                    out.hc_wb_d2048_fn = fm.function("qwen4_hc_wb_norm_inject_d2048") catch null;
                    out.hc_wb_norm_dec_fn = fm.function("qwen4_hc_wb_norm_dec") catch null;
                    out.hc_down_act_inj_dec_r = .{
                        fm.function("qwen4_hc_down_act_inj_r1") catch null,
                        fm.function("qwen4_hc_down_act_inj_r2") catch null,
                        fm.function("qwen4_hc_down_act_inj_r4") catch null,
                        fm.function("qwen4_hc_down_act_inj_r8") catch null,
                        fm.function("qwen4_hc_down_act_inj_r16") catch null,
                    };
                    out.hc_up_mix_dec_r = .{
                        fm.function("qwen4_hc_up_mix_dec_r1") catch null,
                        fm.function("qwen4_hc_up_mix_dec_r2") catch null,
                        fm.function("qwen4_hc_up_mix_dec_r4") catch null,
                        fm.function("qwen4_hc_up_mix_dec_r8") catch null,
                        fm.function("qwen4_hc_up_mix_dec_r16") catch null,
                    };
                    out.gdn_wy_fused_fn = fm.function("qwen4_gdn_wy_fused") catch null;
                    if (fm.function("qwen4_gdn_chunk_state_bv32")) |cs32| {
                        if (cs32.allowDynamicShared(gdn_bv32_shared_bytes)) |_| {
                            out.gdn_chunk_state_bv32_fn = cs32;
                        } else |err| {
                            std.log.warn("qwen4_afd: allowDynamicShared({d}) failed for qwen4_gdn_chunk_state_bv32 ({s}); falling back", .{ gdn_bv32_shared_bytes, @errorName(err) });
                        }
                    } else |_| {}
                    std.log.info("qwen4_afd: Wave-2.5 + Decode kernels ready (qsa_bq4={} qsa_dec={} hc_dec={} gdn_dec={})", .{
                        out.qsa_build_union_fn != null and out.qsa_attn_bq4_fn != null,
                        out.qsa_scores_batch_fn != null and out.qsa_select_fast_fn != null,
                        out.hc_wb_norm_dec_fn != null and out.hc_down_act_inj_dec_r[0] != null and out.hc_up_mix_dec_r[0] != null,
                        out.gdn_decode_recur_fn != null,
                    });
                } else |err| {
                    std.log.warn("qwen4_afd: Wave-2 fatbin load failed ({s}); using Wave-1 kernels", .{@errorName(err)});
                }
            }
            if (out.use_cublaslt) {
                if (C.cublaslt.Library.open()) |lt_lib| {
                    out.lt = lt_lib;
                    if (C.cublaslt.createHandle(&out.lt.?)) |h| {
                        out.lt_handle = h;
                        out.lt_workspace = C.DeviceBuffer.alloc(b.driver, lt_workspace_bytes) catch (C.DeviceBuffer.alloc(b.driver, 4 * 1024 * 1024) catch null);
                        std.log.info("qwen4_afd: cuBLASLt dense prefill enabled (workspace={d} MiB)", .{if (out.lt_workspace) |ws| ws.len / (1024 * 1024) else 0});
                        if (out.use_gdn_chunk) _ = out.ltGdnPlan(@intCast(c.value_heads * 32));
                        if (out.use_qsa_cublaslt) _ = out.ltQsaPlan(2048, 2048);
                    } else |err| {
                        std.log.warn("qwen4_afd: cublasLtCreate failed ({s}); falling back to qwen4_gemm_bf16", .{@errorName(err)});
                        out.lt.?.close();
                        out.lt = null;
                    }
                } else |err| {
                    std.log.warn("qwen4_afd: libcublasLt unavailable ({s}); falling back to qwen4_gemm_bf16", .{@errorName(err)});
                }
            }
            _ = qwen4_afd_tuning_init(null);
            const tuning_loaded = qwen4_afd_tuning_loaded() != 0;
            const def_nw: u32 = @intCast(qwen4_afd_select_bf16_decode_nw(1, @intCast(c.hidden), @intCast(c.hidden)));
            @import("cuda_afd.zig").setCudaTuningState(tuning_loaded, def_nw);
            std.log.info("qwen4_afd: tuning_table.cuh init loaded={} path={s} default_gemv_bf16_nw={d}", .{
                tuning_loaded,
                std.mem.span(qwen4_afd_tuning_source_path()),
                def_nw,
            });
            if (out.gemm_splitk_fn != null and out.splitk_reduce_fn != null) {
                out.splitk_buf = C.DeviceBuffer.alloc(b.driver, 16 * 128 * 512 * 4) catch null;
            }
            out.hc = try Hc.load(b.driver, images.hc, .{ .hidden = c.hidden, .streams = c.streams });
            try out.hc.?.bindDense(try out.activation.?.module.function("qwen4_dense_act"));
            var linear = false;
            var sparse = false;
            for (c.kinds[0..c.layers]) |layer_kind| {
                linear = linear or layer_kind == .linear_attention;
                sparse = sparse or layer_kind == .indexed_attention;
            }
            if (linear) out.gdn = try Gdn.load(b.driver, images.gdn);
            if (sparse) {
                out.attention = try Attention.load(b.driver, images.attention, images.batch);
                if (out.attention.?.attention.function("fn_attn_fused")) |af| {
                    if (af.allowDynamicShared(qsa_shared_bytes)) |_| {
                        out.attn_fused_fn = af;
                    } else |err| {
                        std.log.warn("qwen4_afd: allowDynamicShared({d}) failed for fn_attn_fused ({s}); falling back", .{ qsa_shared_bytes, @errorName(err) });
                    }
                } else |_| {}
                // D26: Resolve TensorFold's upstream paged QSA kernels (`flashnext_attn.cu`, `Pg`).
                out.attn_prep_paged_fn = out.attention.?.attention.function("fn_attn_prep_paged") catch null;
                out.qsa_pool_paged_fn = out.attention.?.attention.function("fn_qsa_pool_paged") catch null;
                out.qsa_scores_paged_fn = out.attention.?.attention.function("fn_qsa_scores_paged") catch null;
                if (out.attention.?.attention.function("fn_attn_chunks_one_paged")) |acp| {
                    if (acp.allowDynamicShared(qsa_shared_bytes)) |_| {
                        out.attn_chunks_paged_fn = acp;
                    } else |_| {}
                } else |_| {}
                if (out.attention.?.attention.function("fn_attn_fused_paged")) |afp| {
                    if (afp.allowDynamicShared(qsa_shared_bytes)) |_| {
                        out.attn_fused_paged_fn = afp;
                    } else |_| {}
                } else |_| {}
                const table = try a.alloc(f32, 3 + c.rotary / 2);
                defer a.free(table);
                try @import("rotary_table.zig").fill(c.theta, c.rotary, table);
                // CUDA reads INV[i] directly; the three-word Metal prefix is not part of this buffer.
                out.rope = try b.upload(std.mem.sliceAsBytes(table[if (c.rotary == 0) 2 else 3..]));
            }
            if (c.ple_count > 0) out.lexical = try Ple.load(b.driver, images.ple, c);
            return out;
        }
        pub fn loadMoeWithContract(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, config_text: []const u8, reader: *@import("reader.zig").Reader) !void {
            if (!g.c.is_moe) return;
            const afd_m = g.afd_mod orelse return error.Qwen4AfdModuleMissing;
            g.moe = try Moe.load(a, g.backend, reader, g.c, afd_m, g.fast_mod, io, dir, config_text);
        }
        /// Allocate persistent HC writeback stash buffers independently of packed projection eligibility.
        fn prepareHcStash(g: *Self) void {
            if (g.use_hc_fused and g.hc_wb_norm_inject_fn != null and g.hc_wb_stash_buf == null) {
                const max_pf = @import("native_admission.zig").max_cuda_prefill_rows;
                const wb_b = max_pf * g.c.hidden * 2;
                const inj_b = max_pf * g.c.streams * 2;
                if (g.backend.freeDeviceBytes() >= wb_b + inj_b + 512 * 1024 * 1024) {
                    if (C.DeviceBuffer.alloc(g.backend.driver, wb_b)) |wb| {
                        if (C.DeviceBuffer.alloc(g.backend.driver, inj_b)) |ib| {
                            g.hc_wb_stash_buf = wb;
                            g.hc_inj_stash_buf = ib;
                        } else |_| {
                            var wb_m = wb;
                            wb_m.free();
                        }
                    } else |_| {}
                }
            }
        }
        const FusedPackMode = enum { auto, off, on };
        fn fusedPackMode(g: *const Self) FusedPackMode {
            if (std.c.getenv("AFD_FUSED_PACK")) |env_val| {
                const s = std.mem.span(env_val);
                if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "off")) return .off;
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "on")) return .on;
                if (std.mem.eql(u8, s, "auto")) return if (g.use_packed_proj) .auto else .off;
            }
            return if (g.use_packed_proj) .auto else .off;
        }
        /// Builds contiguous per-layer packed BF16 projection weights (`[qkv,z,b,a]` for GDN, `[q,k,v,index]` for QSA)
        /// when >= 1 GiB post-allocation VRAM headroom remains (respecting `AFD_SIM_VRAM_GIB` and symmetric drafter
        /// VRAM reserve so toggling `AFD_NO_MTP=1`/DFlash2 never flips fused pack parity). Controlled via `AFD_FUSED_PACK=auto|0|1`.
        pub fn prepareFusedPack(g: *Self, model: *const Model, draft_reserve_bytes: u64) void {
            defer g.prepareHcStash();
            const mode = g.fusedPackMode();
            if (mode == .off) return;
            var total_bytes: u64 = 0;
            var eligible_layers: usize = 0;
            for (model.layers, 0..) |layer, li| {
                if (li >= cfg.max_layers) break;
                switch (layer.mixer) {
                    .linear => |w| {
                        if (w.qkv.params.format == .bf16 and w.z.params.format == .bf16 and w.b.params.format == .bf16 and w.a.params.format == .bf16 and w.qkv.params.k == g.c.hidden) {
                            const tot_n: u64 = @as(u64, @intCast(w.qkv.params.n)) + @as(u64, @intCast(w.z.params.n)) + @as(u64, @intCast(w.b.params.n)) + @as(u64, @intCast(w.a.params.n));
                            total_bytes += tot_n * @as(u64, g.c.hidden) * 2;
                            eligible_layers += 1;
                        }
                    },
                    .indexed => |w| {
                        if (w.q.params.format == .bf16 and w.k.params.format == .bf16 and w.v.params.format == .bf16 and w.index.params.format == .bf16 and w.q.params.k == g.c.hidden) {
                            const tot_n: u64 = @as(u64, @intCast(w.q.params.n)) + @as(u64, @intCast(w.k.params.n)) + @as(u64, @intCast(w.v.params.n)) + @as(u64, @intCast(w.index.params.n));
                            total_bytes += tot_n * @as(u64, g.c.hidden) * 2;
                            eligible_layers += 1;
                        }
                    },
                }
            }
            if (eligible_layers == 0 or total_bytes == 0) return;
            // `freeDeviceBytes()` already clamps to `min(physical_free, AFD_SIM_VRAM_GIB - used)`.
            const free_b = g.backend.freeDeviceBytes();
            const headroom: u64 = 1 * 1024 * 1024 * 1024;
            if (mode == .on) {
                if (free_b < total_bytes) {
                    std.log.info("qwen4_afd: skipping fused pack projections despite AFD_FUSED_PACK=1 (need {d:.2} GiB, free={d:.2} GiB)", .{
                        @as(f64, @floatFromInt(total_bytes)) / 1073741824.0,
                        @as(f64, @floatFromInt(free_b)) / 1073741824.0,
                    });
                    return;
                }
            } else {
                const effective_free: u64 = free_b -| draft_reserve_bytes;
                if (effective_free < total_bytes + headroom) {
                    std.log.info("qwen4_afd: skipping fused pack projections (need {d:.2} GiB + 1 GiB margin, effective_free={d:.2} GiB, raw_free={d:.2} GiB, draft_reserve={d:.2} GiB)", .{
                        @as(f64, @floatFromInt(total_bytes)) / 1073741824.0,
                        @as(f64, @floatFromInt(effective_free)) / 1073741824.0,
                        @as(f64, @floatFromInt(free_b)) / 1073741824.0,
                        @as(f64, @floatFromInt(draft_reserve_bytes)) / 1073741824.0,
                    });
                    return;
                }
            }
            var built: usize = 0;
            for (model.layers, 0..) |layer, li| {
                if (li >= cfg.max_layers) break;
                const mats: [4]Model.Matrix = switch (layer.mixer) {
                    .linear => |w| .{ w.qkv, w.z, w.b, w.a },
                    .indexed => |w| .{ w.q, w.k, w.v, w.index },
                };
                if (mats[0].params.format != .bf16 or mats[1].params.format != .bf16 or mats[2].params.format != .bf16 or mats[3].params.format != .bf16) continue;
                if (mats[0].params.k != g.c.hidden) continue;
                var tot_n: usize = 0;
                for (mats) |m| tot_n += @intCast(m.params.n);
                const bytes = tot_n * g.c.hidden * 2;
                var buf = C.DeviceBuffer.alloc(g.backend.driver, bytes) catch break;
                var off: usize = 0;
                var ok = true;
                for (mats) |m| {
                    const mb = @as(usize, @intCast(m.params.n)) * g.c.hidden * 2;
                    g.backend.copy(buf, off, m.weight, 0, mb) catch {
                        ok = false;
                        break;
                    };
                    off += mb;
                }
                if (!ok) {
                    buf.free();
                    break;
                }
                var params = mats[0].params;
                params.n = @intCast(tot_n);
                g.packed_proj[li] = .{
                    .buf = buf,
                    .mat = .{
                        .weight = buf,
                        .scales = mats[0].scales,
                        .biases = mats[0].biases,
                        .params = params,
                    },
                };
                built += 1;
            }
            if (built > 0) {
                g.backend.drain() catch {};
                std.log.info("qwen4_afd: fused pack projections ready ({d}/{d} layers, {d:.2} GiB VRAM)", .{
                    built,
                    model.layers.len,
                    @as(f64, @floatFromInt(total_bytes)) / 1073741824.0,
                });
            }
        }
        pub fn packedProjBytes(g: *const Self) u64 {
            var total: u64 = 0;
            for (g.packed_proj) |opt| {
                if (opt) |pp| total += pp.buf.len;
            }
            return total;
        }
        pub fn stashPendingWb(g: *Self, branch: Tensor, injection: Tensor) !?struct { branch: Tensor, injection: Tensor } {
            const wb = g.hc_wb_stash_buf orelse return null;
            const ib = g.hc_inj_stash_buf orelse return null;
            const b_bytes = try branch.bytes();
            const i_bytes = try injection.bytes();
            if (b_bytes > wb.len or i_bytes > ib.len) return null;
            try g.backend.copy(wb, 0, branch.buffer, branch.offset, b_bytes);
            try g.backend.copy(ib, 0, injection.buffer, injection.offset, i_bytes);
            return .{
                .branch = .{ .buffer = wb, .offset = 0, .rows = branch.rows, .width = branch.width, .kind = branch.kind },
                .injection = .{ .buffer = ib, .offset = 0, .rows = injection.rows, .width = injection.width, .kind = injection.kind },
            };
        }
        pub fn hasPackedProj(g: *const Self, layer: usize) bool {
            return g.trace == null and layer < cfg.max_layers and g.packed_proj[layer] != null;
        }
        pub fn projectPacked(g: *Self, layer: usize, x: Tensor, out: Tensor) !bool {
            if (g.trace != null or layer >= cfg.max_layers) return false;
            const pp = g.packed_proj[layer] orelse return false;
            if (x.width != pp.mat.params.k or out.width != pp.mat.params.n) return false;
            try g.project(pp.mat, x, out);
            return true;
        }
        pub fn routed(g: *Self, scratch: *Scratch, moe_w: Model.MoeWeights, layer: usize, x: Tensor) !Tensor {
            const m = if (g.moe) |*mv| mv else return error.Qwen4RoutedLayer;
            return m.run(g, scratch, moe_w, layer, x);
        }
        fn destroyLtPlan(lt: *const C.cublaslt.Library, pl: *const LtPlan) void {
            _ = lt.api.cublasLtMatrixLayoutDestroy(pl.c);
            _ = lt.api.cublasLtMatrixLayoutDestroy(pl.b);
            _ = lt.api.cublasLtMatrixLayoutDestroy(pl.a);
            _ = lt.api.cublasLtMatmulDescDestroy(pl.desc);
        }
        fn clearLtPlans(g: *Self, lt: *const C.cublaslt.Library) void {
            var it = g.lt_plans.valueIterator();
            while (it.next()) |pl| destroyLtPlan(lt, pl);
            g.lt_plans.clearRetainingCapacity();
        }
        fn clearLtGdnPlans(g: *Self, lt: *const C.cublaslt.Library) void {
            var it = g.lt_gdn_plans.valueIterator();
            while (it.next()) |pl| destroyLtPlan(lt, pl);
            g.lt_gdn_plans.clearRetainingCapacity();
        }
        fn clearLtQsaPlans(g: *Self, lt: *const C.cublaslt.Library) void {
            var it = g.lt_qsa_plans.valueIterator();
            while (it.next()) |pl| destroyLtPlan(lt, pl);
            g.lt_qsa_plans.clearRetainingCapacity();
        }
        pub fn allMoeLocal(g: *const Self) bool {
            if (!g.c.is_moe) return true;
            const m = g.moe orelse return false;
            if (m.client != null) return false;
            for (0..g.c.layers) |li| {
                if (m.local_layers[li] == null) return false;
            }
            return true;
        }
        pub fn canCaptureDecodeGraph(g: *const Self, c: *const cfg.Config) bool {
            return g.use_cuda_graphs and
                g.broadcast_streams_fn != null and
                (c.hidden & 7) == 0 and
                g.allMoeLocal() and
                g.qsa_scores_batch_fn != null and
                g.qsa_select_fast_fn != null and
                c.index_heads <= 4 and
                c.index_dim == 128;
        }
        /// Inter-RPC segment graphs for hybrid AFD layers where `allMoeLocal()` is false (H4 / D28).
        pub fn canCaptureHybridSegmentGraphs(g: *const Self, c: *const cfg.Config) bool {
            return g.use_cuda_graphs and
                g.use_segment_graphs and
                g.seg_graphs.enabled and
                !g.allMoeLocal() and
                (c.hidden & 7) == 0;
        }
        pub fn segGraphBackend(g: *Self) SegGraphBackend {
            return .{ .backend = g.backend };
        }
        pub fn ensureGraphBuffers(g: *Self) !void {
            if (g.graph_dev_buf != null and g.graph_host_buf != null and g.graph_stage_ev != null) return;
            const pos_bytes: usize = 64; // 8 * i32 rounded to 64B alignment
            const embed_bytes: usize = max_graph_rows * g.c.hidden * 2;
            const ple_stride: usize = max_graph_rows * g.c.ple_dim * 2;
            const ple_bytes: usize = g.c.ple_count * ple_stride;
            const total_bytes: usize = pos_bytes + embed_bytes + ple_bytes;
            var hb = try C.HostBuffer.alloc(g.backend.driver, total_bytes);
            errdefer hb.free();
            var db = try C.DeviceBuffer.alloc(g.backend.driver, total_bytes);
            errdefer db.free();
            var ev = try C.Event.init(g.backend.driver, false);
            errdefer ev.deinit();
            g.graph_host_buf = hb;
            g.graph_dev_buf = db;
            g.graph_stage_ev = ev;
            g.graph_stage_pending = false;
            g.graph_embed_off = pos_bytes;
            g.graph_ple_off = pos_bytes + embed_bytes;
            g.graph_ple_stride = ple_stride;
        }
        pub fn graphStageWait(g: *Self) !void {
            if (!g.graph_stage_pending) return;
            if (g.graph_stage_ev) |ev| {
                try ev.synchronize();
            } else {
                try g.backend.stream.synchronize();
            }
            g.graph_stage_pending = false;
        }
        pub fn graphStageUpload(g: *Self, total_bytes: usize) !void {
            const hb = g.graph_host_buf orelse return error.Qwen4GraphStageMissing;
            const db = g.graph_dev_buf orelse return error.Qwen4GraphStageMissing;
            if (total_bytes > hb.bytes.len or total_bytes > db.len) return error.Qwen4StateRange;
            try g.backend.driver.check(
                g.backend.driver.api.cuMemcpyHtoDAsync_v2(try db.at(0), hb.bytes.ptr, total_bytes, g.backend.stream.handle),
                "qwen4 graph stage upload",
            );
            if (g.graph_stage_ev) |ev| {
                try ev.record(g.backend.stream);
                g.graph_stage_pending = true;
            }
        }
        pub fn shouldCaptureGraph(g: *Self, key: GraphKey) bool {
            for (g.graph_miss_ring, g.graph_miss_used) |mk, used| {
                if (used and mk.eql(key)) return true;
            }
            g.graph_miss_ring[g.graph_miss_pos] = key;
            g.graph_miss_used[g.graph_miss_pos] = true;
            g.graph_miss_pos = (g.graph_miss_pos + 1) % g.graph_miss_ring.len;
            return false;
        }
        pub fn findGraph(g: *Self, key: GraphKey) ?*GraphEntry {
            for (&g.graph_cache) |*ent| {
                if (ent.used and ent.key.eql(key)) {
                    g.graph_lru +%= 1;
                    ent.lru = g.graph_lru;
                    return ent;
                }
            }
            return null;
        }
        pub fn insertGraph(g: *Self, key: GraphKey, exec: C.graph.Exec, logits: Tensor) *GraphEntry {
            var victim: usize = 0;
            var best_lru: u64 = std.math.maxInt(u64);
            for (&g.graph_cache, 0..) |*ent, i| {
                if (!ent.used) {
                    victim = i;
                    break;
                }
                if (ent.lru < best_lru) {
                    best_lru = ent.lru;
                    victim = i;
                }
            }
            if (g.graph_cache[victim].used) {
                g.backend.drain() catch {};
                g.graph_cache[victim].exec.deinit();
            }
            g.graph_lru +%= 1;
            g.graph_cache[victim] = .{
                .used = true,
                .key = key,
                .exec = exec,
                .logits = logits,
                .lru = g.graph_lru,
            };
            return &g.graph_cache[victim];
        }
        fn clearGraphs(g: *Self) void {
            const SegDestroy = struct {
                fn destroy(b: *SegGraphBackend, e: *C.graph.Exec) void {
                    b.destroyExec(e);
                }
            };
            var sb = g.segGraphBackend();
            g.seg_graphs.clear(&sb, SegDestroy.destroy);
            for (&g.graph_cache) |*ent| {
                if (ent.used) {
                    ent.exec.deinit();
                    ent.used = false;
                }
            }
            if (g.graph_stage_ev) |*ev| {
                ev.deinit();
                g.graph_stage_ev = null;
            }
            if (g.graph_dev_buf) |*db| {
                db.free();
                g.graph_dev_buf = null;
            }
            if (g.graph_host_buf) |*hb| {
                hb.free();
                g.graph_host_buf = null;
            }
            g.graph_stage_pending = false;
            g.graph_pos_ptr = 0;
            g.graph_seg_idx = 0;
        }
        fn drop(g: *Self) void {
            g.clearGraphs();
            g.prof.deinit();
            if (g.hc_inj_stash_buf) |*ib| {
                ib.free();
                g.hc_inj_stash_buf = null;
            }
            if (g.hc_wb_stash_buf) |*wb| {
                wb.free();
                g.hc_wb_stash_buf = null;
            }
            for (&g.packed_proj) |*opt| if (opt.*) |*pp| {
                pp.buf.free();
                opt.* = null;
            };
            if (g.lt) |*lt| {
                g.clearLtPlans(lt);
                g.clearLtGdnPlans(lt);
                g.clearLtQsaPlans(lt);
                g.lt_plans.deinit(g.alloc);
                g.lt_plan_failed.deinit(g.alloc);
                g.lt_canon.deinit(g.alloc);
                g.lt_gdn_plans.deinit(g.alloc);
                g.lt_gdn_failed.deinit(g.alloc);
                g.lt_qsa_plans.deinit(g.alloc);
                g.lt_qsa_failed.deinit(g.alloc);
                if (g.lt_workspace) |*ws| ws.free();
                if (g.lt_handle != null) _ = lt.api.cublasLtDestroy(g.lt_handle);
                lt.close();
            } else {
                g.lt_plans.deinit(g.alloc);
                g.lt_plan_failed.deinit(g.alloc);
                g.lt_canon.deinit(g.alloc);
                g.lt_gdn_plans.deinit(g.alloc);
                g.lt_gdn_failed.deinit(g.alloc);
                g.lt_qsa_plans.deinit(g.alloc);
                g.lt_qsa_failed.deinit(g.alloc);
                if (g.lt_workspace) |*ws| ws.free();
            }
            if (g.splitk_buf) |*sb| sb.free();
            if (g.moe) |*m| m.deinit();
            if (g.fast_mod) |*fm| fm.unload();
            if (g.afd_mod) |*am| am.unload();
            inline for (.{ "lexical", "gdn", "hc", "pointwise", "activation", "projection" }) |field| if (@field(g, field)) |*k| k.module.unload();
            if (g.attention) |*k| {
                k.batch.unload();
                k.attention.unload();
            }
            if (g.rope) |b| g.backend.release(b);
            g.backend.freeStage();
            g.* = undefined;
        }
        pub fn close(g: *Self) !void {
            try g.backend.drain();
            g.drop();
        }
        pub fn deinitDrained(g: *Self) void {
            g.drop();
        }
        pub fn begin(g: *Self) !void {
            try g.backend.enter();
        }
        pub fn submit(_: *Self) !void {}
        pub fn discard(_: *Self) void {}
        fn view(comptime V: type, t: *const Tensor) !V {
            return .{ .buffer = &t.buffer, .offset = t.offset, .len = try t.bytes() };
        }
        fn raw(comptime V: type, b: *const C.DeviceBuffer) V {
            return .{ .buffer = b, .len = b.len };
        }
        pub fn loadMtp(g: *Self, a: std.mem.Allocator, reader: *@import("reader.zig").Reader) !?Mtp {
            if (!@import("cuda_mtp.zig").isAvailable(reader, g.c)) return null;
            const m = if (g.moe) |*mv| mv else return null;
            const afd_m = g.afd_mod orelse return error.Qwen4AfdModuleMissing;
            return try Mtp.load(a, g.backend, reader, g.c, m, afd_m);
        }
        pub fn loadDFlash2(g: *Self, a: std.mem.Allocator, io: std.Io, dir: []const u8, model: *const Model, depth: ?u32) !DFlash2 {
            const afd_m = g.afd_mod orelse return error.Qwen4AfdModuleMissing;
            return try DFlash2.load(a, io, g.backend, dir, model, g.c, afd_m, depth);
        }
        pub fn project(g: *Self, w: Model.Matrix, x: Tensor, y: Tensor) !void {
            if (y.rows != x.rows or y.width != w.params.n) return error.Qwen4ProjectionShape;
            try g.projectStrided(w, x, y, 0);
        }
        fn ltPlan(g: *Self, m: usize, n: usize, k: usize, ldc: usize) ?*const LtPlan {
            const lt = if (g.lt) |*lib| lib else return null;
            if (g.lt_handle == null) return null;
            const key: LtKey = .{ .m = @intCast(m), .n = @intCast(n), .k = @intCast(k), .ldc = @intCast(ldc) };
            if (g.lt_plans.getPtr(key)) |existing| return existing;
            if (g.lt_plan_failed.contains(key)) return null;

            const api = lt.api;
            const ws_limit: usize = if (g.lt_workspace) |ws| ws.len else 0;
            var committed = false;
            var desc: C.cublaslt.MatmulDesc = null;
            var la: C.cublaslt.Layout = null;
            var lb: C.cublaslt.Layout = null;
            var lc: C.cublaslt.Layout = null;
            defer if (!committed) {
                if (lc != null) _ = api.cublasLtMatrixLayoutDestroy(lc);
                if (lb != null) _ = api.cublasLtMatrixLayoutDestroy(lb);
                if (la != null) _ = api.cublasLtMatrixLayoutDestroy(la);
                if (desc != null) _ = api.cublasLtMatmulDescDestroy(desc);
                if (g.lt_plan_failed.count() < lt_plans_cap) g.lt_plan_failed.put(g.alloc, key, {}) catch {};
            };

            if (api.cublasLtMatmulDescCreate(&desc, C.cublaslt.compute_32f, .f32) != 0) return null;
            const ta: c_int = @backingInt(C.cublaslt.Op.t);
            const tb: c_int = @backingInt(C.cublaslt.Op.n);
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transa, &ta, @sizeOf(c_int)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transb, &tb, @sizeOf(c_int)) != 0) return null;

            // Column-major view: D^T[N, M] = W[N, K]^T (stored K x N, transposed) * X^T[K, M]
            if (api.cublasLtMatrixLayoutCreate(&la, .bf16, k, n, @intCast(k)) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lb, .bf16, k, m, @intCast(k)) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lc, .bf16, n, m, @intCast(ldc)) != 0) return null;

            // Pick a canonical M-invariant algorithm per (N, K, ldc) from fixed M_ref=2048 that passes
            // AlgoCheck at M=1, M=64, M=4096, and current M so every pass size (64..4096) and tail chunk
            // selects the exact same deterministic cuBLASLt kernel with zero runtime timing jitter.
            const ckey: LtCanonKey = .{ .n = @intCast(n), .k = @intCast(k), .ldc = @intCast(ldc) };
            var chosen_algo: ?C.cublaslt.Algo = null;
            var chosen_ws: usize = 0;

            if (g.lt_canon.get(ckey)) |canon| {
                var chk: C.cublaslt.Heuristic = undefined;
                if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &canon, &chk) == 0 and chk.state == 0 and chk.workspace_size <= ws_limit) {
                    chosen_algo = canon;
                    chosen_ws = chk.workspace_size;
                }
            } else {
                const m_ref: u64 = 2048;
                const m_chk1: u64 = 1;
                const m_chk64: u64 = 64;
                const m_chk4096: u64 = 4096;
                var lb_ref: C.cublaslt.Layout = null;
                var lc_ref: C.cublaslt.Layout = null;
                var lb_1: C.cublaslt.Layout = null;
                var lc_1: C.cublaslt.Layout = null;
                var lb_64: C.cublaslt.Layout = null;
                var lc_64: C.cublaslt.Layout = null;
                var lb_4096: C.cublaslt.Layout = null;
                var lc_4096: C.cublaslt.Layout = null;
                var pref_ref: C.cublaslt.Preference = null;
                if (api.cublasLtMatrixLayoutCreate(&lb_ref, .bf16, k, m_ref, @intCast(k)) == 0) {
                    defer _ = api.cublasLtMatrixLayoutDestroy(lb_ref);
                    if (api.cublasLtMatrixLayoutCreate(&lc_ref, .bf16, n, m_ref, @intCast(ldc)) == 0) {
                        defer _ = api.cublasLtMatrixLayoutDestroy(lc_ref);
                        if (api.cublasLtMatrixLayoutCreate(&lb_1, .bf16, k, m_chk1, @intCast(k)) == 0) {
                            defer _ = api.cublasLtMatrixLayoutDestroy(lb_1);
                            if (api.cublasLtMatrixLayoutCreate(&lc_1, .bf16, n, m_chk1, @intCast(ldc)) == 0) {
                                defer _ = api.cublasLtMatrixLayoutDestroy(lc_1);
                                if (api.cublasLtMatrixLayoutCreate(&lb_64, .bf16, k, m_chk64, @intCast(k)) == 0) {
                                    defer _ = api.cublasLtMatrixLayoutDestroy(lb_64);
                                    if (api.cublasLtMatrixLayoutCreate(&lc_64, .bf16, n, m_chk64, @intCast(ldc)) == 0) {
                                        defer _ = api.cublasLtMatrixLayoutDestroy(lc_64);
                                        if (api.cublasLtMatrixLayoutCreate(&lb_4096, .bf16, k, m_chk4096, @intCast(k)) == 0) {
                                            defer _ = api.cublasLtMatrixLayoutDestroy(lb_4096);
                                            if (api.cublasLtMatrixLayoutCreate(&lc_4096, .bf16, n, m_chk4096, @intCast(ldc)) == 0) {
                                                defer _ = api.cublasLtMatrixLayoutDestroy(lc_4096);
                                                if (api.cublasLtMatmulPreferenceCreate(&pref_ref) == 0) {
                                                    defer _ = api.cublasLtMatmulPreferenceDestroy(pref_ref);
                                                    const lim: u64 = ws_limit;
                                                    _ = api.cublasLtMatmulPreferenceSetAttribute(pref_ref, C.cublaslt.pref_max_workspace_bytes, &lim, @sizeOf(u64));
                                                    var found: [16]C.cublaslt.Heuristic = undefined;
                                                    var cnt: c_int = 0;
                                                    if (api.cublasLtMatmulAlgoGetHeuristic(g.lt_handle, desc, la, lb_ref, lc_ref, lc_ref, pref_ref, 16, &found, &cnt) == 0 and cnt > 0) {
                                                        const allow_fixed_sk = (n <= 512 and k >= 2048);
                                                        for (found[0..@intCast(cnt)]) |h| {
                                                            if (h.state != 0 or h.workspace_size > ws_limit) continue;
                                                            var sk: c_int = 1;
                                                            _ = api.cublasLtMatmulAlgoConfigGetAttribute(&h.algo, C.cublaslt.algo_config_splitk, &sk, @sizeOf(c_int), null);
                                                            if (sk > 1 and !allow_fixed_sk) continue;
                                                            var chk1: C.cublaslt.Heuristic = undefined;
                                                            if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb_1, lc_1, lc_1, &h.algo, &chk1) != 0 or chk1.state != 0 or chk1.workspace_size > ws_limit) continue;
                                                            var chk64: C.cublaslt.Heuristic = undefined;
                                                            if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb_64, lc_64, lc_64, &h.algo, &chk64) != 0 or chk64.state != 0 or chk64.workspace_size > ws_limit) continue;
                                                            var chk4096: C.cublaslt.Heuristic = undefined;
                                                            if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb_4096, lc_4096, lc_4096, &h.algo, &chk4096) != 0 or chk4096.state != 0 or chk4096.workspace_size > ws_limit) continue;
                                                            var chk_cur: C.cublaslt.Heuristic = undefined;
                                                            if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &h.algo, &chk_cur) != 0 or chk_cur.state != 0 or chk_cur.workspace_size > ws_limit) continue;
                                                            g.lt_canon.put(g.alloc, ckey, h.algo) catch {};
                                                            chosen_algo = h.algo;
                                                            chosen_ws = chk_cur.workspace_size;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const final_algo = chosen_algo orelse return null;
            if (g.lt_plans.count() >= lt_plans_cap) {
                g.backend.drain() catch return null;
                g.clearLtPlans(lt);
            }
            const plan: LtPlan = .{ .desc = desc, .a = la, .b = lb, .c = lc, .algo = final_algo, .workspace_need = chosen_ws };
            const got = g.lt_plans.getOrPut(g.alloc, key) catch return null;
            got.value_ptr.* = plan;
            committed = true;
            return got.value_ptr;
        }
        fn ltProjectStrided(g: *Self, w: Model.Matrix, x: Tensor, dst: Tensor, col_off: usize) bool {
            const lt = if (g.lt) |*lib| lib else return false;
            if (g.lt_handle == null) return false;
            const n_usize: usize = @intCast(w.params.n);
            const k_usize: usize = @intCast(w.params.k);
            if ((k_usize & 7) != 0 or (dst.width & 7) != 0) return false;
            const x_ptr = x.buffer.at(x.offset) catch return false;
            const w_ptr = w.weight.at(0) catch return false;
            const d_ptr = dst.buffer.at(dst.offset + col_off * 2) catch return false;
            if ((x_ptr & 15) != 0 or (w_ptr & 15) != 0 or (d_ptr & 15) != 0) return false;
            const pl = g.ltPlan(x.rows, n_usize, k_usize, dst.width) orelse return false;
            const ws_ptr: C.abi.DevicePtr = if (g.lt_workspace) |ws| ws.ptr else 0;
            const ws_len: usize = if (g.lt_workspace) |ws| ws.len else 0;
            if (ws_len < pl.workspace_need) return false;
            const one: f32 = 1.0;
            const zero: f32 = 0.0;
            return lt.api.cublasLtMatmul(g.lt_handle, pl.desc, &one, w_ptr, pl.a, x_ptr, pl.b, &zero, d_ptr, pl.c, d_ptr, pl.c, &pl.algo, ws_ptr, ws_len, g.backend.stream.handle) == 0;
        }
        fn ltGdnPlan(g: *Self, batch: u32) ?*const LtPlan {
            const lt = if (g.lt) |*lib| lib else return null;
            if (g.lt_handle == null or batch == 0) return null;
            if (g.lt_gdn_plans.getPtr(batch)) |existing| return existing;
            if (g.lt_gdn_failed.contains(batch)) return null;
            const api = lt.api;
            const ws_limit: usize = if (g.lt_workspace) |ws| ws.len else 0;
            var committed = false;
            var desc: C.cublaslt.MatmulDesc = null;
            var la: C.cublaslt.Layout = null;
            var lb: C.cublaslt.Layout = null;
            var lc: C.cublaslt.Layout = null;
            defer if (!committed) {
                if (lc != null) _ = api.cublasLtMatrixLayoutDestroy(lc);
                if (lb != null) _ = api.cublasLtMatrixLayoutDestroy(lb);
                if (la != null) _ = api.cublasLtMatrixLayoutDestroy(la);
                if (desc != null) _ = api.cublasLtMatmulDescDestroy(desc);
                if (g.lt_gdn_failed.count() < lt_gdn_plans_cap) g.lt_gdn_failed.put(g.alloc, batch, {}) catch {};
            };
            if (api.cublasLtMatmulDescCreate(&desc, C.cublaslt.compute_32f, .f32) != 0) return null;
            const tn: c_int = @backingInt(C.cublaslt.Op.n);
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transa, &tn, @sizeOf(c_int)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transb, &tn, @sizeOf(c_int)) != 0) return null;

            // Row-major [64, 64] @ [64, 128] = [64, 128] <=> col-major [128, 64] @ [64, 64] = [128, 64]
            if (api.cublasLtMatrixLayoutCreate(&la, .bf16, 128, 64, 128) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lb, .bf16, 64, 64, 64) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lc, .bf16, 128, 64, 128) != 0) return null;
            if (batch > 1) {
                const bc: i32 = @intCast(batch);
                const sa: i64 = 64 * 128;
                const sb: i64 = 64 * 64;
                if (api.cublasLtMatrixLayoutSetAttribute(la, C.cublaslt.layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
                if (api.cublasLtMatrixLayoutSetAttribute(la, C.cublaslt.layout_batch_stride, &sa, @sizeOf(i64)) != 0) return null;
                if (api.cublasLtMatrixLayoutSetAttribute(lb, C.cublaslt.layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
                if (api.cublasLtMatrixLayoutSetAttribute(lb, C.cublaslt.layout_batch_stride, &sb, @sizeOf(i64)) != 0) return null;
                if (api.cublasLtMatrixLayoutSetAttribute(lc, C.cublaslt.layout_batch_count, &bc, @sizeOf(i32)) != 0) return null;
                if (api.cublasLtMatrixLayoutSetAttribute(lc, C.cublaslt.layout_batch_stride, &sa, @sizeOf(i64)) != 0) return null;
            }

            var chosen_algo: ?C.cublaslt.Algo = null;
            var chosen_ws: usize = 0;
            if (g.lt_gdn_canon) |canon| {
                var chk: C.cublaslt.Heuristic = undefined;
                if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &canon, &chk) == 0 and chk.state == 0 and chk.workspace_size <= ws_limit) {
                    chosen_algo = canon;
                    chosen_ws = chk.workspace_size;
                }
            } else {
                // Canonical reference layouts (batch_ref=1024) so algorithm selection never depends on PASS size.
                var la_ref: C.cublaslt.Layout = null;
                var lb_ref: C.cublaslt.Layout = null;
                var lc_ref: C.cublaslt.Layout = null;
                if (api.cublasLtMatrixLayoutCreate(&la_ref, .bf16, 128, 64, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(la_ref);
                if (api.cublasLtMatrixLayoutCreate(&lb_ref, .bf16, 64, 64, 64) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lb_ref);
                if (api.cublasLtMatrixLayoutCreate(&lc_ref, .bf16, 128, 64, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lc_ref);
                const bc_ref: i32 = 1024;
                const sa_ref: i64 = 64 * 128;
                const sb_ref: i64 = 64 * 64;
                _ = api.cublasLtMatrixLayoutSetAttribute(la_ref, C.cublaslt.layout_batch_count, &bc_ref, @sizeOf(i32));
                _ = api.cublasLtMatrixLayoutSetAttribute(la_ref, C.cublaslt.layout_batch_stride, &sa_ref, @sizeOf(i64));
                _ = api.cublasLtMatrixLayoutSetAttribute(lb_ref, C.cublaslt.layout_batch_count, &bc_ref, @sizeOf(i32));
                _ = api.cublasLtMatrixLayoutSetAttribute(lb_ref, C.cublaslt.layout_batch_stride, &sb_ref, @sizeOf(i64));
                _ = api.cublasLtMatrixLayoutSetAttribute(lc_ref, C.cublaslt.layout_batch_count, &bc_ref, @sizeOf(i32));
                _ = api.cublasLtMatrixLayoutSetAttribute(lc_ref, C.cublaslt.layout_batch_stride, &sa_ref, @sizeOf(i64));
                var pref: C.cublaslt.Preference = null;
                if (api.cublasLtMatmulPreferenceCreate(&pref) != 0) return null;
                defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
                const lim: u64 = ws_limit;
                _ = api.cublasLtMatmulPreferenceSetAttribute(pref, C.cublaslt.pref_max_workspace_bytes, &lim, @sizeOf(u64));
                var found: [16]C.cublaslt.Heuristic = undefined;
                var cnt: c_int = 0;
                if (api.cublasLtMatmulAlgoGetHeuristic(g.lt_handle, desc, la_ref, lb_ref, lc_ref, lc_ref, pref, 16, &found, &cnt) != 0 or cnt < 1) return null;
                for (found[0..@intCast(cnt)]) |h| {
                    if (h.state != 0 or h.workspace_size > ws_limit) continue;
                    var sk: c_int = 1;
                    _ = api.cublasLtMatmulAlgoConfigGetAttribute(&h.algo, C.cublaslt.algo_config_splitk, &sk, @sizeOf(c_int), null);
                    if (sk > 1) continue;
                    var chk_cur: C.cublaslt.Heuristic = undefined;
                    if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &h.algo, &chk_cur) != 0 or chk_cur.state != 0 or chk_cur.workspace_size > ws_limit) continue;
                    chosen_algo = h.algo;
                    chosen_ws = chk_cur.workspace_size;
                    break;
                }
                if (chosen_algo) |ca| g.lt_gdn_canon = ca;
            }
            const final_algo = chosen_algo orelse return null;
            if (g.lt_gdn_plans.count() >= lt_gdn_plans_cap) {
                g.backend.drain() catch return null;
                g.clearLtGdnPlans(lt);
            }
            const plan: LtPlan = .{ .desc = desc, .a = la, .b = lb, .c = lc, .algo = final_algo, .workspace_need = chosen_ws };
            const got = g.lt_gdn_plans.getOrPut(g.alloc, batch) catch return null;
            got.value_ptr.* = plan;
            committed = true;
            return got.value_ptr;
        }
        fn ltQsaPlan(g: *Self, m: usize, n: usize) ?*const LtPlan {
            const lt = if (g.lt) |*lib| lib else return null;
            if (g.lt_handle == null or m == 0 or n == 0) return null;
            const key: LtQsaKey = .{ .m = @intCast(m), .n = @intCast(n) };
            if (g.lt_qsa_plans.getPtr(key)) |existing| return existing;
            if (g.lt_qsa_failed.contains(key)) return null;
            const api = lt.api;
            const ws_limit: usize = if (g.lt_workspace) |ws| ws.len else 0;
            var committed = false;
            var desc: C.cublaslt.MatmulDesc = null;
            var la: C.cublaslt.Layout = null;
            var lb: C.cublaslt.Layout = null;
            var lc: C.cublaslt.Layout = null;
            defer if (!committed) {
                if (lc != null) _ = api.cublasLtMatrixLayoutDestroy(lc);
                if (lb != null) _ = api.cublasLtMatrixLayoutDestroy(lb);
                if (la != null) _ = api.cublasLtMatrixLayoutDestroy(la);
                if (desc != null) _ = api.cublasLtMatmulDescDestroy(desc);
                if (g.lt_qsa_failed.count() < lt_qsa_plans_cap) g.lt_qsa_failed.put(g.alloc, key, {}) catch {};
            };
            if (api.cublasLtMatmulDescCreate(&desc, C.cublaslt.compute_32f, .f32) != 0) return null;
            const ta: c_int = @backingInt(C.cublaslt.Op.t);
            const tb: c_int = @backingInt(C.cublaslt.Op.n);
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transa, &ta, @sizeOf(c_int)) != 0) return null;
            if (api.cublasLtMatmulDescSetAttribute(desc, C.cublaslt.desc_transb, &tb, @sizeOf(c_int)) != 0) return null;

            // Row-major DOT[n, m] = IQ[n, 128] @ POOLED[m, 128]^T <=> col-major DOT^T[m, n] = POOLED^T[128, m]^T @ IQ^T[128, n]
            if (api.cublasLtMatrixLayoutCreate(&la, .bf16, 128, m, 128) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lb, .bf16, 128, n, 128) != 0) return null;
            if (api.cublasLtMatrixLayoutCreate(&lc, .f32, m, n, @intCast(m)) != 0) return null;

            var chosen_algo: ?C.cublaslt.Algo = null;
            var chosen_ws: usize = 0;
            if (g.lt_qsa_canon) |canon| {
                var chk: C.cublaslt.Heuristic = undefined;
                if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &canon, &chk) == 0 and chk.state == 0 and chk.workspace_size <= ws_limit) {
                    chosen_algo = canon;
                    chosen_ws = chk.workspace_size;
                }
            } else {
                // Canonical reference layouts (m_ref=2048, n_ref=4096) + small-shape check (m=8, n=4) so
                // QSA indexer DOT algorithm selection is 100% invariant across all chunk/pass sizes.
                var la_ref: C.cublaslt.Layout = null;
                var lb_ref: C.cublaslt.Layout = null;
                var lc_ref: C.cublaslt.Layout = null;
                var la_sm: C.cublaslt.Layout = null;
                var lb_sm: C.cublaslt.Layout = null;
                var lc_sm: C.cublaslt.Layout = null;
                if (api.cublasLtMatrixLayoutCreate(&la_ref, .bf16, 128, 2048, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(la_ref);
                if (api.cublasLtMatrixLayoutCreate(&lb_ref, .bf16, 128, 4096, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lb_ref);
                if (api.cublasLtMatrixLayoutCreate(&lc_ref, .f32, 2048, 4096, 2048) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lc_ref);
                if (api.cublasLtMatrixLayoutCreate(&la_sm, .bf16, 128, 8, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(la_sm);
                if (api.cublasLtMatrixLayoutCreate(&lb_sm, .bf16, 128, 4, 128) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lb_sm);
                if (api.cublasLtMatrixLayoutCreate(&lc_sm, .f32, 8, 4, 8) != 0) return null;
                defer _ = api.cublasLtMatrixLayoutDestroy(lc_sm);
                var pref: C.cublaslt.Preference = null;
                if (api.cublasLtMatmulPreferenceCreate(&pref) != 0) return null;
                defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
                const lim: u64 = ws_limit;
                _ = api.cublasLtMatmulPreferenceSetAttribute(pref, C.cublaslt.pref_max_workspace_bytes, &lim, @sizeOf(u64));
                var found: [16]C.cublaslt.Heuristic = undefined;
                var cnt: c_int = 0;
                if (api.cublasLtMatmulAlgoGetHeuristic(g.lt_handle, desc, la_ref, lb_ref, lc_ref, lc_ref, pref, 16, &found, &cnt) != 0 or cnt < 1) return null;
                for (found[0..@intCast(cnt)]) |h| {
                    if (h.state != 0 or h.workspace_size > ws_limit) continue;
                    var sk: c_int = 1;
                    _ = api.cublasLtMatmulAlgoConfigGetAttribute(&h.algo, C.cublaslt.algo_config_splitk, &sk, @sizeOf(c_int), null);
                    if (sk > 1) continue;
                    var chk_sm: C.cublaslt.Heuristic = undefined;
                    if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la_sm, lb_sm, lc_sm, lc_sm, &h.algo, &chk_sm) != 0 or chk_sm.state != 0 or chk_sm.workspace_size > ws_limit) continue;
                    var chk_cur: C.cublaslt.Heuristic = undefined;
                    if (api.cublasLtMatmulAlgoCheck(g.lt_handle, desc, la, lb, lc, lc, &h.algo, &chk_cur) != 0 or chk_cur.state != 0 or chk_cur.workspace_size > ws_limit) continue;
                    chosen_algo = h.algo;
                    chosen_ws = chk_cur.workspace_size;
                    break;
                }
                if (chosen_algo) |ca| g.lt_qsa_canon = ca;
            }
            const final_algo = chosen_algo orelse return null;
            if (g.lt_qsa_plans.count() >= lt_qsa_plans_cap) {
                g.backend.drain() catch return null;
                g.clearLtQsaPlans(lt);
            }
            const plan: LtPlan = .{ .desc = desc, .a = la, .b = lb, .c = lc, .algo = final_algo, .workspace_need = chosen_ws };
            const got = g.lt_qsa_plans.getOrPut(g.alloc, key) catch return null;
            got.value_ptr.* = plan;
            committed = true;
            return got.value_ptr;
        }
        /// Phase-keyed BF16 projection:
        /// - Prefill (`g.in_prefill`): uses `qwen4_gemm_bf16_narrow` for `N <= 8`, cuBLASLt Tensor-Core GEMM
        ///   (canonical non-split-K algo per `(N, K, ldc)` for chunk invariance), with `qwen4_gemm_bf16` fallback.
        /// - Decode/Verify (`!g.in_prefill`): always uses `0-ULP` exact GEMV (Split-K for narrow-N/large-K
        ///   matrices to saturate all SMs, specialized `r1/r2/r4/r8` for wide-N matrices) with direct strided write.
        pub fn projectStrided(g: *Self, w: Model.Matrix, x: Tensor, dst: Tensor, col_off: usize) !void {
            var p = w.params;
            p.rows = @intCast(x.rows);
            const n_usize: usize = @intCast(w.params.n);
            const k_usize: usize = @intCast(w.params.k);
            if (dst.rows != x.rows or col_off + n_usize > dst.width) return error.Qwen4ProjectionShape;
            if (w.params.format == .bf16) {
                if (g.in_prefill) {
                    if (n_usize <= 8 and (k_usize & 7) == 0) {
                        if (g.gemm_narrow_fn) |nf| {
                            var args: C.Args = .{};
                            args.add(try x.buffer.at(x.offset));
                            args.add(try w.weight.at(0));
                            args.add(try dst.buffer.at(dst.offset));
                            args.add(@as(c_int, @intCast(x.rows)));
                            args.add(@as(c_int, w.params.n));
                            args.add(@as(c_int, w.params.k));
                            args.add(@as(c_int, @intCast(dst.width)));
                            args.add(@as(c_int, @intCast(col_off)));
                            try C.launch.launch(nf, .{
                                .grid = .{ .x = @intCast(x.rows) },
                                .block = .{ .x = 256 },
                            }, g.backend.stream, &args);
                            return;
                        }
                    }
                    if (g.use_cublaslt and g.ltProjectStrided(w, x, dst, col_off)) return;
                    const split_k: usize = if (n_usize <= 512 and k_usize >= 4096 and (k_usize % 32) == 0)
                        16
                    else if (n_usize <= 512 and k_usize >= 2048 and (k_usize % 32) == 0)
                        8
                    else
                        1;
                    if (split_k > 1) {
                        if (g.gemm_splitk_fn) |sk_fn| if (g.splitk_reduce_fn) |red_fn| if (g.splitk_buf) |sb| {
                            var r0: usize = 0;
                            while (r0 < x.rows) {
                                const chunk = @min(@as(usize, 128), x.rows - r0);
                                var a1: C.Args = .{};
                                a1.add(try x.buffer.at(x.offset + r0 * k_usize * 2));
                                a1.add(try w.weight.at(0));
                                a1.add(try sb.at(0));
                                a1.add(@as(c_int, @intCast(chunk)));
                                a1.add(@as(c_int, w.params.n));
                                a1.add(@as(c_int, w.params.k));
                                a1.add(@as(c_int, @intCast(split_k)));
                                try C.launch.launch(sk_fn, .{
                                    .grid = .{ .x = @intCast((n_usize + 63) / 64), .y = @intCast((chunk + 31) / 32), .z = @intCast(split_k) },
                                    .block = .{ .x = 128 },
                                }, g.backend.stream, &a1);

                                var a2: C.Args = .{};
                                a2.add(try sb.at(0));
                                a2.add(try dst.buffer.at(dst.offset + r0 * dst.width * 2));
                                a2.add(@as(c_int, @intCast(chunk)));
                                a2.add(@as(c_int, w.params.n));
                                a2.add(@as(c_int, @intCast(split_k)));
                                a2.add(@as(c_int, @intCast(dst.width)));
                                a2.add(@as(c_int, @intCast(col_off)));
                                try C.launch.launch(red_fn, .{
                                    .grid = .{ .x = @intCast((n_usize + 255) / 256), .y = @intCast(chunk) },
                                    .block = .{ .x = 256 },
                                }, g.backend.stream, &a2);
                                r0 += chunk;
                            }
                            return;
                        };
                    }
                    if (g.gemm_bf16_fn) |gemm_fn| {
                        var args: C.Args = .{};
                        args.add(try x.buffer.at(x.offset));
                        args.add(try w.weight.at(0));
                        args.add(try dst.buffer.at(dst.offset));
                        args.add(@as(c_int, @intCast(x.rows)));
                        args.add(@as(c_int, w.params.n));
                        args.add(@as(c_int, w.params.k));
                        args.add(@as(c_int, @intCast(dst.width)));
                        args.add(@as(c_int, @intCast(col_off)));
                        try C.launch.launch(gemm_fn, .{
                            .grid = .{ .x = @intCast((n_usize + 63) / 64), .y = @intCast((x.rows + 31) / 32) },
                            .block = .{ .x = 128 },
                        }, g.backend.stream, &args);
                        return;
                    }
                } else {
                    const use_sk = (n_usize <= 512 and k_usize >= 512 and k_usize <= 8192 and (k_usize % 64) == 0 and w.params.group == 64);
                    var r0: usize = 0;
                    var handled = true;
                    while (r0 < x.rows) : (r0 += 16) {
                        const chunk = @min(@as(usize, 16), x.rows - r0);
                        const idx: usize = if (chunk == 1) 0 else if (chunk == 2) 1 else if (chunk <= 4) 2 else if (chunk <= 8) 3 else 4;
                        if (use_sk) {
                            if (g.gemv_sk[idx]) |sk_fn| {
                                var args: C.Args = .{};
                                args.add(try x.buffer.at(x.offset + r0 * k_usize * 2));
                                args.add(try w.weight.at(0));
                                args.add(try dst.buffer.at(dst.offset + r0 * dst.width * 2));
                                args.add(@as(c_int, @intCast(chunk)));
                                args.add(@as(c_int, w.params.n));
                                args.add(@as(c_int, w.params.k));
                                args.add(@as(c_int, @intCast(dst.width)));
                                args.add(@as(c_int, @intCast(col_off)));
                                try C.launch.launch(sk_fn, .{
                                    .grid = .{ .x = @intCast(n_usize) },
                                    .block = .{ .x = 256 },
                                }, g.backend.stream, &args);
                                continue;
                            }
                        }
                        const nw = qwen4_afd_select_bf16_decode_nw(@intCast(chunk), @as(c_int, w.params.n), @as(c_int, w.params.k));
                        const use_nw8 = (nw == 8 and idx < g.gemv_nw8_r.len and g.gemv_nw8_r[idx] != null);
                        const chosen_fn = if (use_nw8) g.gemv_nw8_r[idx] else g.gemv_r[idx];
                        if (chosen_fn) |gemv_fn| {
                            const eff_nw: usize = if (use_nw8) 8 else 4;
                            var args: C.Args = .{};
                            args.add(try x.buffer.at(x.offset + r0 * k_usize * 2));
                            args.add(try w.weight.at(0));
                            args.add(try dst.buffer.at(dst.offset + r0 * dst.width * 2));
                            args.add(@as(c_int, @intCast(chunk)));
                            args.add(@as(c_int, w.params.n));
                            args.add(@as(c_int, w.params.k));
                            args.add(@as(c_int, w.params.group));
                            args.add(@as(c_int, @intCast(dst.width)));
                            args.add(@as(c_int, @intCast(col_off)));
                            try C.launch.launch(gemv_fn, .{
                                .grid = .{ .x = @intCast((n_usize + eff_nw - 1) / eff_nw) },
                                .block = .{ .x = @intCast(eff_nw * 32) },
                            }, g.backend.stream, &args);
                        } else {
                            handled = false;
                            break;
                        }
                    }
                    if (handled) return;
                }
            }
            if (dst.width != n_usize or col_off != 0) return error.Qwen4ProjectionShape;
            try g.projection.?.encode(g.backend.stream, p, try view(Projection.View, &x), raw(Projection.View, &w.weight), raw(Projection.View, &w.scales), raw(Projection.View, &w.biases), try view(Projection.View, &dst));
        }
        pub fn broadcastStreams(g: *Self, src: Tensor, dst: Tensor, streams: usize) !bool {
            const bf = g.broadcast_streams_fn orelse return false;
            if ((src.width & 7) != 0 or dst.rows != src.rows or dst.width != src.width * streams) return false;
            var args: C.Args = .{};
            args.add(try src.buffer.at(src.offset));
            args.add(try dst.buffer.at(dst.offset));
            args.add(@as(c_int, @intCast(src.rows)));
            args.add(@as(c_int, @intCast(src.width)));
            args.add(@as(c_int, @intCast(streams)));
            try C.launch.launch(bf, .{
                .grid = .{ .x = @intCast((src.width / 8 + 127) / 128), .y = @intCast(src.rows) },
                .block = .{ .x = 128 },
            }, g.backend.stream, &args);
            return true;
        }
        pub fn packSlice(g: *Self, src: Tensor, dst: Tensor, col_off: usize) !void {
            if (g.pack_slice_fn) |pack_fn| {
                var args: C.Args = .{};
                args.add(try src.buffer.at(src.offset));
                args.add(try dst.buffer.at(dst.offset));
                args.add(@as(c_int, @intCast(src.rows)));
                args.add(@as(c_int, @intCast(src.width)));
                args.add(@as(c_int, @intCast(dst.width)));
                args.add(@as(c_int, @intCast(col_off)));
                try C.launch.launch(pack_fn, .{
                    .grid = .{ .x = @intCast((src.width + 255) / 256), .y = @intCast(src.rows) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &args);
                return;
            }
            for (0..src.rows) |r| try g.backend.copy(dst.buffer, dst.offset + (r * dst.width + col_off) * 2, src.buffer, src.offset + r * src.width * 2, src.width * 2);
        }
        pub fn hcUpMix(g: *Self, in_low: Tensor, w_up: Model.Matrix, normed: Tensor, out: Tensor) !bool {
            const um_fn = g.hc_up_mix_fn orelse return false;
            if (!g.use_hc_fused or g.c.lowrank != 256 or w_up.params.format != .bf16 or (g.c.hidden & 7) != 0) return false;
            var args: C.Args = .{};
            args.add(try in_low.buffer.at(in_low.offset));
            args.add(try w_up.weight.at(0));
            args.add(try normed.buffer.at(normed.offset));
            args.add(try out.buffer.at(out.offset));
            args.add(@as(c_int, @intCast(normed.rows)));
            args.add(@as(c_int, @intCast(g.c.hidden)));
            args.add(@as(c_int, @intCast(g.c.streams)));
            try C.launch.launch(um_fn, .{
                .grid = .{ .x = @intCast((g.c.hidden + 63) / 64), .y = @intCast((normed.rows + 63) / 64) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &args);
            return true;
        }
        pub fn hcWbNormInject(
            g: *Self,
            h: Tensor,
            branch_opt: ?Tensor,
            prev_inj_opt: ?Tensor,
            n: Model.Norm,
            w_inj_opt: ?Model.Matrix,
            out: Tensor,
            next_inj_opt: ?Tensor,
            eps: f32,
            activate_inj: bool,
        ) !bool {
            const fn_wb = if (g.c.hidden <= 2048 and g.c.streams <= 4 and g.hc_wb_d2048_fn != null)
                g.hc_wb_d2048_fn.?
            else
                (g.hc_wb_norm_inject_fn orelse return false);
            if (!g.use_hc_fused or !n.prepared or g.c.hidden > 4096 or (g.c.hidden & 7) != 0 or g.c.streams > 8) return false;
            const branch_ptr: C.abi.DevicePtr = if (branch_opt) |b| try b.buffer.at(b.offset) else 0;
            const prev_inj_ptr: C.abi.DevicePtr = if (prev_inj_opt) |pi| try pi.buffer.at(pi.offset) else 0;
            const w_inj_ptr: C.abi.DevicePtr = if (w_inj_opt) |wi| try wi.weight.at(0) else 0;
            const next_inj_ptr: C.abi.DevicePtr = if (next_inj_opt) |ni| try ni.buffer.at(ni.offset) else 0;
            var args: C.Args = .{};
            args.add(try h.buffer.at(h.offset));
            args.add(branch_ptr);
            args.add(prev_inj_ptr);
            args.add(try n.buffer.at(0));
            args.add(w_inj_ptr);
            args.add(try out.buffer.at(out.offset));
            args.add(next_inj_ptr);
            args.add(eps);
            args.add(@as(c_int, @intCast(g.c.hidden)));
            args.add(@as(c_int, @intCast(g.c.streams)));
            args.add(@as(c_int, @backingInt(g.rounding)));
            args.add(@as(c_int, @intFromBool(activate_inj)));
            try C.launch.launch(fn_wb, .{
                .grid = .{ .x = @intCast(h.rows) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &args);
            return true;
        }
        pub fn hcWbNormDec(
            g: *Self,
            h: Tensor,
            branch_opt: ?Tensor,
            prev_inj_opt: ?Tensor,
            n: Model.Norm,
            out: Tensor,
            eps: f32,
        ) !bool {
            const fn_wb = g.hc_wb_norm_dec_fn orelse return false;
            if (!g.use_hc_fused or !n.prepared or g.c.hidden > 4096 or (g.c.hidden & 7) != 0) return false;
            const branch_ptr: C.abi.DevicePtr = if (branch_opt) |b| try b.buffer.at(b.offset) else 0;
            const prev_inj_ptr: C.abi.DevicePtr = if (prev_inj_opt) |pi| try pi.buffer.at(pi.offset) else 0;
            var args: C.Args = .{};
            args.add(try h.buffer.at(h.offset));
            args.add(branch_ptr);
            args.add(prev_inj_ptr);
            args.add(try n.buffer.at(0));
            args.add(try out.buffer.at(out.offset));
            args.add(eps);
            args.add(@as(c_int, @intCast(g.c.hidden)));
            args.add(@as(c_int, @intCast(g.c.streams)));
            args.add(@as(c_int, @backingInt(g.rounding)));
            try C.launch.launch(fn_wb, .{
                .grid = .{ .x = @intCast(h.rows), .y = @intCast(g.c.streams) },
                .block = .{ .x = 256 },
            }, g.backend.stream, &args);
            return true;
        }
        pub fn hcDownActInjDec(
            g: *Self,
            normed: Tensor,
            w_down: Model.Matrix,
            w_inj_opt: ?Model.Matrix,
            out_low_act: Tensor,
            out_inj_act_opt: ?Tensor,
        ) !bool {
            if (!g.use_hc_fused or w_down.params.format != .bf16 or (normed.width & 7) != 0) return false;
            if (w_inj_opt) |wi| if (wi.params.format != .bf16) return false;
            const lowrank: usize = @intCast(w_down.params.n);
            const has_inj = (w_inj_opt != null and out_inj_act_opt != null);
            const grid_x = lowrank + (if (has_inj) g.c.streams else 0);
            var r0: usize = 0;
            while (r0 < normed.rows) : (r0 += 16) {
                const chunk = @min(@as(usize, 16), normed.rows - r0);
                const idx: usize = if (chunk == 1) 0 else if (chunk == 2) 1 else if (chunk <= 4) 2 else if (chunk <= 8) 3 else 4;
                const fn_dai = g.hc_down_act_inj_dec_r[idx] orelse return false;
                const w_inj_ptr: C.abi.DevicePtr = if (has_inj) try w_inj_opt.?.weight.at(0) else 0;
                const out_inj_ptr: C.abi.DevicePtr = if (has_inj) try out_inj_act_opt.?.buffer.at(out_inj_act_opt.?.offset + r0 * g.c.streams * 2) else 0;
                var args: C.Args = .{};
                args.add(try normed.buffer.at(normed.offset + r0 * normed.width * 2));
                args.add(try w_down.weight.at(0));
                args.add(w_inj_ptr);
                args.add(try out_low_act.buffer.at(out_low_act.offset + r0 * lowrank * 2));
                args.add(out_inj_ptr);
                args.add(@as(c_int, @intCast(chunk)));
                args.add(@as(c_int, @intCast(normed.width)));
                args.add(@as(c_int, @intCast(lowrank)));
                args.add(@as(c_int, @intCast(g.c.streams)));
                try C.launch.launch(fn_dai, .{
                    .grid = .{ .x = @intCast(grid_x) },
                    .block = .{ .x = 128 },
                }, g.backend.stream, &args);
            }
            return true;
        }
        pub fn hcUpMixDec(g: *Self, low_act: Tensor, w_up: Model.Matrix, normed: Tensor, out: Tensor) !bool {
            if (!g.use_hc_fused or g.c.lowrank != 256 or w_up.params.format != .bf16) return false;
            var r0: usize = 0;
            while (r0 < normed.rows) : (r0 += 16) {
                const chunk = @min(@as(usize, 16), normed.rows - r0);
                const idx: usize = if (chunk == 1) 0 else if (chunk == 2) 1 else if (chunk <= 4) 2 else if (chunk <= 8) 3 else 4;
                const fn_um = g.hc_up_mix_dec_r[idx] orelse return false;
                var args: C.Args = .{};
                args.add(try low_act.buffer.at(low_act.offset + r0 * g.c.lowrank * 2));
                args.add(try w_up.weight.at(0));
                args.add(try normed.buffer.at(normed.offset + r0 * normed.width * 2));
                args.add(try out.buffer.at(out.offset + r0 * g.c.hidden * 2));
                args.add(@as(c_int, @intCast(chunk)));
                args.add(@as(c_int, @intCast(g.c.hidden)));
                args.add(@as(c_int, @intCast(g.c.streams)));
                try C.launch.launch(fn_um, .{
                    .grid = .{ .x = @intCast((g.c.hidden + 3) / 4) },
                    .block = .{ .x = 128 },
                }, g.backend.stream, &args);
            }
            return true;
        }
        pub fn hcNorm(g: *Self, n: Model.Norm, x: Tensor, sums: Tensor, y: Tensor, eps: f32) !void {
            if (!n.prepared) return error.Qwen4NormNotPrepared;
            if (g.trace == null and g.c.hidden <= 4096 and (g.c.hidden % 256) == 0) {
                if (g.hc_norm_fused_fn) |nf| {
                    var args: C.Args = .{};
                    args.add(try x.buffer.at(x.offset));
                    args.add(try n.buffer.at(0));
                    args.add(try y.buffer.at(y.offset));
                    args.add(eps);
                    args.add(@as(c_int, @intCast(g.c.hidden)));
                    args.add(@as(c_int, @intCast(g.c.streams)));
                    try C.launch.launch(nf, .{
                        .grid = .{ .x = @intCast(x.rows), .y = @intCast(g.c.streams) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            const p: @import("hc_layout.zig").Call = .{ .rows = x.rows, .eps = eps };
            try g.hc.?.encode(g.backend.stream, .sum, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums) });
            try g.hc.?.encode(g.backend.stream, .norm, p, &.{ try view(Hc.View, &x), try view(Hc.View, &sums), raw(Hc.View, &n.buffer), try view(Hc.View, &y) });
        }
        pub fn hcActivation(g: *Self, x: Tensor, y: Tensor, streams: usize, injection: bool) !void {
            if (!injection and x.rows >= 16 and (x.width & 7) == 0) {
                if (g.hc_activate_vec_fn) |af| {
                    var args: C.Args = .{};
                    args.add(try x.buffer.at(x.offset));
                    args.add(try y.buffer.at(y.offset));
                    args.add(@as(c_int, @intCast(x.rows)));
                    args.add(@as(c_int, @intCast(x.width)));
                    args.add(@as(c_int, @intCast(streams)));
                    try C.launch.launch(af, .{
                        .grid = .{ .x = @intCast((x.width / 8 + 127) / 128), .y = @intCast(x.rows) },
                        .block = .{ .x = 128 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            if (x.rows > 128) {
                const n = try std.math.mul(usize, x.rows, x.width);
                var args: C.Args = .{};
                args.add(try x.buffer.at(x.offset));
                args.add(try y.buffer.at(y.offset));
                args.add(@as(c_int, @intCast(x.rows)));
                args.add(@as(c_int, @intCast(x.width)));
                args.add(@as(c_int, @intCast(streams)));
                args.add(@as(c_int, @intFromBool(injection)));
                args.add(@as(c_int, 0));
                try C.launch.launch(g.activation.?.fns[0], .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
                return;
            }
            try g.activation.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .cols = @intCast(x.width), .streams = @intCast(streams), .injection = @intFromBool(injection) }, try view(Activation.View, &x), try view(Activation.View, &y));
        }
        pub fn hcMix(g: *Self, up: Tensor, x: Tensor, y: Tensor, sums: Tensor) !void {
            if (g.trace == null and x.rows >= 16 and (g.c.hidden & 7) == 0 and g.c.streams <= 8) {
                if (g.hc_mix_vec_fn) |mv| {
                    var args: C.Args = .{};
                    args.add(try up.buffer.at(up.offset));
                    args.add(try x.buffer.at(x.offset));
                    args.add(try y.buffer.at(y.offset));
                    args.add(@as(c_int, @intCast(x.rows)));
                    args.add(@as(c_int, @intCast(g.c.hidden)));
                    args.add(@as(c_int, @intCast(g.c.streams)));
                    try C.launch.launch(mv, .{
                        .grid = .{ .x = @intCast((g.c.hidden / 8 + 127) / 128), .y = @intCast(x.rows) },
                        .block = .{ .x = 128 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            if (x.rows > 128) {
                var args: C.Args = .{};
                args.add(try up.buffer.at(up.offset));
                args.add(try x.buffer.at(x.offset));
                args.add(try y.buffer.at(y.offset));
                args.add(try sums.buffer.at(sums.offset));
                args.add(@as(c_int, @intCast(g.c.hidden)));
                args.add(@as(c_int, @intCast(g.c.streams)));
                try C.launch.launch(g.hc.?.f[2], .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast((g.c.hidden / 32 + 7) / 8) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &args);
                return;
            }
            try g.hc.?.encode(g.backend.stream, .mix, .{ .rows = x.rows }, &.{ try view(Hc.View, &up), try view(Hc.View, &x), try view(Hc.View, &y), try view(Hc.View, &sums) });
        }
        pub fn writeback(g: *Self, x: Tensor, branch: Tensor, injection: Tensor, y: Tensor) !void {
            if (x.rows >= 16 and (g.c.hidden & 7) == 0 and g.c.streams <= 8) {
                if (g.hc_writeback_vec_fn) |wb| {
                    var args: C.Args = .{};
                    args.add(try x.buffer.at(x.offset));
                    args.add(try branch.buffer.at(branch.offset));
                    args.add(try injection.buffer.at(injection.offset));
                    args.add(try y.buffer.at(y.offset));
                    args.add(@as(c_int, @intCast(x.rows)));
                    args.add(@as(c_int, @intCast(g.c.hidden)));
                    args.add(@as(c_int, @intCast(g.c.streams)));
                    args.add(@as(c_int, @backingInt(g.rounding)));
                    try C.launch.launch(wb, .{
                        .grid = .{ .x = @intCast((g.c.hidden / 8 + 127) / 128), .y = @intCast(x.rows) },
                        .block = .{ .x = 128 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            if (x.rows > 128) {
                const n = try std.math.mul(usize, try std.math.mul(usize, x.rows, g.c.hidden), g.c.streams);
                var args: C.Args = .{};
                args.add(try x.buffer.at(x.offset));
                args.add(try branch.buffer.at(branch.offset));
                args.add(try injection.buffer.at(injection.offset));
                args.add(try y.buffer.at(y.offset));
                args.add(@as(c_int, @intCast(x.rows)));
                args.add(@as(c_int, @intCast(g.c.hidden)));
                args.add(@as(c_int, @intCast(g.c.streams)));
                args.add(@as(c_int, 0)); // op = .branch
                args.add(@as(c_int, @backingInt(g.rounding)));
                args.add(@as(c_int, 0));
                args.add(@as(c_int, 0));
                args.add(@as(c_int, 0));
                try C.launch.launch(g.pointwise.?.f[0], .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
                return;
            }
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(g.c.hidden), .streams = @intCast(g.c.streams), .op = .branch, .round_mid = g.rounding }, .{ try view(Pointwise.View, &x), try view(Pointwise.View, &branch), try view(Pointwise.View, &injection), try view(Pointwise.View, &y) });
        }
        pub fn swiglu(g: *Self, gate: Tensor, up: Tensor, y: Tensor) !void {
            if (gate.rows >= 16 and (gate.width & 7) == 0) {
                if (g.swiglu_vec_fn) |sv| {
                    var args: C.Args = .{};
                    args.add(try gate.buffer.at(gate.offset));
                    args.add(try up.buffer.at(up.offset));
                    args.add(try y.buffer.at(y.offset));
                    args.add(@as(c_int, @intCast(gate.rows)));
                    args.add(@as(c_int, @intCast(gate.width)));
                    try C.launch.launch(sv, .{
                        .grid = .{ .x = @intCast((gate.width / 8 + 127) / 128), .y = @intCast(gate.rows) },
                        .block = .{ .x = 128 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            if (gate.rows > 128) {
                var args: C.Args = .{};
                args.add(try gate.buffer.at(gate.offset));
                args.add(try up.buffer.at(up.offset));
                args.add(try y.buffer.at(y.offset));
                args.add(@as(c_int, @intCast(gate.width)));
                if (g.hc.?.dense_bound) args.add(g.hc.?.dense_repeat);
                try C.launch.launch(g.hc.?.f[3], .{
                    .grid = .{ .x = @intCast(gate.rows), .y = @intCast((gate.width + 255) / 256) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &args);
                return;
            }
            try g.hc.?.encode(g.backend.stream, .act, .{ .rows = gate.rows, .width = gate.width }, &.{ try view(Hc.View, &gate), try view(Hc.View, &up), try view(Hc.View, &y) });
        }
        fn range(g: *Self, b: C.DeviceBuffer, offset: usize, len: usize) !core.weight_only.Range {
            if (b.d != g.backend.driver) return error.Qwen4DeviceContext;
            if (offset > b.len or len > b.len - offset) return error.Qwen4StateRange;
            return .{ .address = try std.math.add(usize, @intCast(b.ptr), offset), .len = len };
        }
        fn note(g: *Self, layer: usize, scope: []const u8, node: []const u8, v: anytype, rows: usize, width: usize, element: @import("node_trace.zig").Kind, first: usize) !void {
            const sink = g.trace orelse return;
            var key: [192]u8 = undefined;
            const buffer = if (@TypeOf(v.buffer) == C.DeviceBuffer) v.buffer else v.buffer.*;
            try sink.view(try @import("node_trace.zig").label(&key, layer, scope, node), .{ .buffer = buffer, .offset = v.offset }, rows, width, element, first);
        }
        fn launchSaveConv(g: *Self, p: @import("cuda_gdn.zig").Params, dest: anytype, projection: anytype, prior: anytype, last_only: bool) !void {
            const channels = p.keys * 256 + p.values * 128;
            const width_bytes = channels * 2;
            const conv_state_bytes = width_bytes * 3;
            const proj_stride_bytes = (channels + p.values * 130) * 2;
            const dest_stride_bytes = if (p.row_stride == 0) conv_state_bytes else p.row_stride;
            if (g.save_conv_fn) |sc_fn| {
                if ((width_bytes & 3) == 0 and (proj_stride_bytes & 3) == 0 and (dest_stride_bytes & 3) == 0) {
                    const width_u32 = width_bytes / 4;
                    const out_rows: usize = if (last_only) 1 else p.rows;
                    var args: C.Args = .{};
                    args.add(try prior.buffer.at(prior.offset));
                    args.add(try projection.buffer.at(projection.offset));
                    args.add(try dest.buffer.at(dest.offset));
                    args.add(@as(c_int, @intCast(p.rows)));
                    args.add(@as(c_int, @intCast(width_u32)));
                    args.add(@as(c_int, @intCast(proj_stride_bytes / 4)));
                    args.add(@as(c_int, @intCast(dest_stride_bytes / 4)));
                    args.add(@as(c_int, @intFromBool(last_only)));
                    try C.launch.launch(sc_fn, .{
                        .grid = .{ .x = @intCast((width_u32 + 255) / 256), .y = @intCast(out_rows * 3) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &args);
                    return;
                }
            }
            if (last_only) {
                const width = width_bytes;
                const input_stride = proj_stride_bytes;
                if (dest.len < conv_state_bytes or projection.len < p.rows * input_stride or prior.len < conv_state_bytes) return error.Qwen4GdnBuffer;
                const r = p.rows - 1;
                for (0..3) |tap| {
                    const at = r + tap + 1;
                    if (at < 3) try g.backend.copy(dest.buffer, dest.offset + tap * width, prior.buffer, prior.offset + at * width, width) else try g.backend.copy(dest.buffer, dest.offset + tap * width, projection.buffer, projection.offset + (at - 3) * input_stride, width);
                }
            } else {
                try @import("cuda_gdn.zig").saveConv(g.backend, p, dest, projection, prior);
            }
        }
        pub fn deltaScratch(g: *Self, scratch: *Scratch, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            if (state.prefill_last_only and g.use_gdn_chunk and x.rows >= 1) {
                // Wave-2 Fused WY + BV=32 Chunked GDN (eliminates T/Kt/Vt scratch + 60 cuBLASLt launches + wave-2 tail!)
                if (g.use_gdn_fused) {
                    if (g.gdn_chunk_prep_fn) |cprep_fn| if (g.gdn_wy_fused_fn) |wyf_fn| if (g.gdn_chunk_state_bv32_fn) |cs32_fn| if (g.gdn_prefill_epilogue_fn) |epi_fn| {
                        const ch: usize = 64;
                        const nc: usize = (x.rows + ch - 1) / ch;
                        const rows_pad: usize = nc * ch;
                        const l = state.layout.layers[layer];
                        const cs = try state.current(l.conv);
                        const input = try state.current(l.recurrent);
                        const out_last = try state.row(0, l.recurrent);
                        const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
                        const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = wf };
                        const mark = scratch.used;
                        defer scratch.rewind(mark) catch unreachable;

                        const q_h = try scratch.take(p.keys, rows_pad * 128, .bf16);
                        const k_h = try scratch.take(p.keys, rows_pad * 128, .bf16);
                        const v_h = try scratch.take(p.values, rows_pad * 128, .bf16);
                        const g_log_h = try scratch.take(p.values, rows_pad, .f32);
                        const beta_h = try scratch.take(p.values, rows_pad, .f32);
                        const m_buf = try scratch.take(p.values * nc, ch * ch, .bf16);
                        const kh_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const g_cum_buf = try scratch.take(p.values * nc, ch, .f32);
                        const w_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const u_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const y_buf = try scratch.take(x.rows, p.values * 128, .bf16);

                        {
                            var a: C.Args = .{};
                            a.add(try x.buffer.at(x.offset));
                            a.add(try cs.buffer.at(cs.offset));
                            a.add(try w.conv.at(0));
                            a.add(try w.alog.at(0));
                            a.add(try w.dt.at(0));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(@as(c_int, p.weight_flags));
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(try k_h.buffer.at(k_h.offset));
                            a.add(try v_h.buffer.at(v_h.offset));
                            a.add(try g_log_h.buffer.at(g_log_h.offset));
                            a.add(try beta_h.buffer.at(beta_h.offset));
                            try C.launch.launch(cprep_fn, .{
                                .grid = .{ .x = @intCast(rows_pad), .y = @intCast((2 * p.keys + p.values + 3) / 4) },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        {
                            var a: C.Args = .{};
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(try k_h.buffer.at(k_h.offset));
                            a.add(try v_h.buffer.at(v_h.offset));
                            a.add(try g_log_h.buffer.at(g_log_h.offset));
                            a.add(try beta_h.buffer.at(beta_h.offset));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(nc)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(try m_buf.buffer.at(m_buf.offset));
                            a.add(try w_buf.buffer.at(w_buf.offset));
                            a.add(try u_buf.buffer.at(u_buf.offset));
                            a.add(try kh_buf.buffer.at(kh_buf.offset));
                            a.add(try g_cum_buf.buffer.at(g_cum_buf.offset));
                            try C.launch.launch(wyf_fn, .{
                                .grid = .{ .x = @intCast(nc), .y = @intCast(p.values) },
                                .block = .{ .x = 256 },
                            }, g.backend.stream, &a);
                        }
                        {
                            var a: C.Args = .{};
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(try w_buf.buffer.at(w_buf.offset));
                            a.add(try u_buf.buffer.at(u_buf.offset));
                            a.add(try m_buf.buffer.at(m_buf.offset));
                            a.add(try kh_buf.buffer.at(kh_buf.offset));
                            a.add(try g_cum_buf.buffer.at(g_cum_buf.offset));
                            a.add(try input.buffer.at(input.offset));
                            a.add(try y_buf.buffer.at(y_buf.offset));
                            a.add(try out_last.buffer.at(out_last.offset));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(nc)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            try C.launch.launch(cs32_fn, .{
                                .grid = .{ .x = @intCast(p.values), .y = 4 },
                                .block = .{ .x = 256 },
                                .shared = gdn_bv32_shared_bytes,
                            }, g.backend.stream, &a);
                        }
                        {
                            var a: C.Args = .{};
                            a.add(try x.buffer.at(x.offset));
                            a.add(try y_buf.buffer.at(y_buf.offset));
                            a.add(try w.norm.buffer.at(0));
                            a.add(p.eps);
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(try y.buffer.at(y.offset));
                            a.add(try sums.buffer.at(sums.offset));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(@as(c_int, @backingInt(p.gate)));
                            a.add(@as(c_int, p.weight_flags));
                            try C.launch.launch(epi_fn, .{
                                .grid = .{ .x = @intCast(p.rows), .y = @intCast(p.values) },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        try g.launchSaveConv(p, try state.row(0, l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, true);
                        return;
                    };
                }
                if (g.lt) |*lt| if (g.gdn_chunk_prep_fn) |cprep_fn| if (g.gdn_wy_intra_fn) |wy_fn| if (g.gdn_chunk_state_fn) |cstate_fn| if (g.gdn_prefill_epilogue_fn) |epi_fn| {
                    const ch: usize = 64;
                    const nc: usize = (x.rows + ch - 1) / ch;
                    const rows_pad: usize = nc * ch;
                    const batch: u32 = @intCast(g.c.value_heads * nc);
                    const ws_ptr: C.abi.DevicePtr = if (g.lt_workspace) |ws| ws.ptr else 0;
                    const ws_len: usize = if (g.lt_workspace) |ws| ws.len else 0;
                    if (g.ltGdnPlan(batch)) |pl| if (ws_len >= pl.workspace_need) {
                        const l = state.layout.layers[layer];
                        const cs = try state.current(l.conv);
                        const input = try state.current(l.recurrent);
                        const out_last = try state.row(0, l.recurrent);
                        const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
                        const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = wf };
                        const mark = scratch.used;
                        defer scratch.rewind(mark) catch unreachable;

                        const q_h = try scratch.take(p.keys, rows_pad * 128, .bf16);
                        const k_h = try scratch.take(p.keys, rows_pad * 128, .bf16);
                        const v_h = try scratch.take(p.values, rows_pad * 128, .bf16);
                        const g_log_h = try scratch.take(p.values, rows_pad, .f32);
                        const beta_h = try scratch.take(p.values, rows_pad, .f32);
                        const m_buf = try scratch.take(p.values * nc, ch * ch, .bf16);
                        const t_buf = try scratch.take(p.values * nc, ch * ch, .bf16);
                        const kt_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const vt_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const kh_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const g_cum_buf = try scratch.take(p.values * nc, ch, .f32);
                        const w_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const u_buf = try scratch.take(p.values * nc, ch * 128, .bf16);
                        const y_buf = try scratch.take(x.rows, p.values * 128, .bf16);

                        // 1. Head-major padded prep
                        {
                            var a: C.Args = .{};
                            a.add(try x.buffer.at(x.offset));
                            a.add(try cs.buffer.at(cs.offset));
                            a.add(try w.conv.at(0));
                            a.add(try w.alog.at(0));
                            a.add(try w.dt.at(0));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(@as(c_int, p.weight_flags));
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(try k_h.buffer.at(k_h.offset));
                            a.add(try v_h.buffer.at(v_h.offset));
                            a.add(try g_log_h.buffer.at(g_log_h.offset));
                            a.add(try beta_h.buffer.at(beta_h.offset));
                            try C.launch.launch(cprep_fn, .{
                                .grid = .{ .x = @intCast(rows_pad), .y = @intCast((2 * p.keys + p.values + 3) / 4) },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        // 2. Intra-chunk WY: M=Q@K^T, A=K@K^T, T=(I+A)^-1, scaled Kt/Vt/Kh/g_cum
                        {
                            var a: C.Args = .{};
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(try k_h.buffer.at(k_h.offset));
                            a.add(try v_h.buffer.at(v_h.offset));
                            a.add(try g_log_h.buffer.at(g_log_h.offset));
                            a.add(try beta_h.buffer.at(beta_h.offset));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(nc)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(try m_buf.buffer.at(m_buf.offset));
                            a.add(try t_buf.buffer.at(t_buf.offset));
                            a.add(try kt_buf.buffer.at(kt_buf.offset));
                            a.add(try vt_buf.buffer.at(vt_buf.offset));
                            a.add(try kh_buf.buffer.at(kh_buf.offset));
                            a.add(try g_cum_buf.buffer.at(g_cum_buf.offset));
                            try C.launch.launch(wy_fn, .{
                                .grid = .{ .x = @intCast(nc), .y = @intCast(p.values) },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        // 3. Batched cuBLASLt: W = T @ Kt and U = T @ Vt
                        const one: f32 = 1.0;
                        const zero: f32 = 0.0;
                        const t_ptr = try t_buf.buffer.at(t_buf.offset);
                        const kt_ptr = try kt_buf.buffer.at(kt_buf.offset);
                        const vt_ptr = try vt_buf.buffer.at(vt_buf.offset);
                        const w_ptr = try w_buf.buffer.at(w_buf.offset);
                        const u_ptr = try u_buf.buffer.at(u_buf.offset);
                        try lt.check(lt.api.cublasLtMatmul(g.lt_handle, pl.desc, &one, kt_ptr, pl.a, t_ptr, pl.b, &zero, w_ptr, pl.c, w_ptr, pl.c, &pl.algo, ws_ptr, ws_len, g.backend.stream.handle), "gdn W=T@Kt");
                        try lt.check(lt.api.cublasLtMatmul(g.lt_handle, pl.desc, &one, vt_ptr, pl.a, t_ptr, pl.b, &zero, u_ptr, pl.c, u_ptr, pl.c, &pl.algo, ws_ptr, ws_len, g.backend.stream.handle), "gdn U=T@Vt");
                        // 4. Persistent Tensor-Core inter-chunk state + output (NV x 8 = 256 blocks, BV=16, 2 blk/SM)
                        {
                            var a: C.Args = .{};
                            a.add(try q_h.buffer.at(q_h.offset));
                            a.add(w_ptr);
                            a.add(u_ptr);
                            a.add(try m_buf.buffer.at(m_buf.offset));
                            a.add(try kh_buf.buffer.at(kh_buf.offset));
                            a.add(try g_cum_buf.buffer.at(g_cum_buf.offset));
                            a.add(try input.buffer.at(input.offset));
                            a.add(try y_buf.buffer.at(y_buf.offset));
                            a.add(try out_last.buffer.at(out_last.offset));
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(@as(c_int, @intCast(rows_pad)));
                            a.add(@as(c_int, @intCast(nc)));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            try C.launch.launch(cstate_fn, .{
                                .grid = .{ .x = @intCast(p.values), .y = 8 },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        // 5. Exact RMSNorm + Output Gate + xs
                        {
                            var a: C.Args = .{};
                            a.add(try x.buffer.at(x.offset));
                            a.add(try y_buf.buffer.at(y_buf.offset));
                            a.add(try w.norm.buffer.at(0));
                            a.add(p.eps);
                            a.add(@as(c_int, @intCast(p.rows)));
                            a.add(try y.buffer.at(y.offset));
                            a.add(try sums.buffer.at(sums.offset));
                            a.add(@as(c_int, @intCast(p.keys)));
                            a.add(@as(c_int, @intCast(p.values)));
                            a.add(@as(c_int, @backingInt(p.gate)));
                            a.add(@as(c_int, p.weight_flags));
                            try C.launch.launch(epi_fn, .{
                                .grid = .{ .x = @intCast(p.rows), .y = @intCast(p.values) },
                                .block = .{ .x = 128 },
                            }, g.backend.stream, &a);
                        }
                        try g.launchSaveConv(p, try state.row(0, l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, true);
                        return;
                    };
                };
                if (!g.gdn_chunk_fallback_logged) {
                    g.gdn_chunk_fallback_logged = true;
                    std.log.warn("qwen4_afd: chunked WY GDN unavailable for rows={d}; falling back to sequential recurrence", .{x.rows});
                }
            }
            if (state.prefill_last_only and g.use_gdn_fast and x.rows >= 16) {
                if (g.gdn_prefill_prep_fn) |prep_fn| if (g.gdn_prefill_recur_fn) |recur_fn| if (g.gdn_prefill_epilogue_fn) |epi_fn| {
                    const l = state.layout.layers[layer];
                    const cs = try state.current(l.conv);
                    const input = try state.current(l.recurrent);
                    const out_last = try state.row(0, l.recurrent);
                    const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
                    const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = wf };
                    const mark = scratch.used;
                    defer scratch.rewind(mark) catch unreachable;

                    const qk_buf = try scratch.take(x.rows, 2 * p.keys * 128, .f32);
                    const v_buf = try scratch.take(x.rows, p.values * 128, .bf16);
                    const g_buf = try scratch.take(x.rows, p.values, .f32);
                    const beta_buf = try scratch.take(x.rows, p.values, .f32);
                    const y_buf = try scratch.take(x.rows, p.values * 128, .bf16);

                    // 1. Prep: conv + SiLU + L2-norm(q,k) + gates(g,beta) across all (rows, 2*NK+NV)
                    {
                        var a: C.Args = .{};
                        a.add(try x.buffer.at(x.offset));
                        a.add(try cs.buffer.at(cs.offset));
                        a.add(try w.conv.at(0));
                        a.add(try w.alog.at(0));
                        a.add(try w.dt.at(0));
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, p.weight_flags));
                        a.add(try qk_buf.buffer.at(qk_buf.offset));
                        a.add(try v_buf.buffer.at(v_buf.offset));
                        a.add(try g_buf.buffer.at(g_buf.offset));
                        a.add(try beta_buf.buffer.at(beta_buf.offset));
                        try C.launch.launch(prep_fn, .{
                            .grid = .{ .x = @intCast(p.rows), .y = @intCast((2 * p.keys + p.values + 3) / 4) },
                            .block = .{ .x = 128 },
                        }, g.backend.stream, &a);
                    }
                    // 2. All-SM Row/Head-Parallel Exact Recurrence (NV x 16 = 512 blocks across 188 SMs)
                    {
                        var a: C.Args = .{};
                        a.add(try qk_buf.buffer.at(qk_buf.offset));
                        a.add(try v_buf.buffer.at(v_buf.offset));
                        a.add(try g_buf.buffer.at(g_buf.offset));
                        a.add(try beta_buf.buffer.at(beta_buf.offset));
                        a.add(try input.buffer.at(input.offset));
                        a.add(try y_buf.buffer.at(y_buf.offset));
                        a.add(try out_last.buffer.at(out_last.offset));
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        try C.launch.launch(recur_fn, .{
                            .grid = .{ .x = @intCast(p.values), .y = 16 },
                            .block = .{ .x = 256 },
                        }, g.backend.stream, &a);
                    }
                    // 3. Exact RMSNorm + Output Gate + xs across all (rows, NV)
                    {
                        var a: C.Args = .{};
                        a.add(try x.buffer.at(x.offset));
                        a.add(try y_buf.buffer.at(y_buf.offset));
                        a.add(try w.norm.buffer.at(0));
                        a.add(p.eps);
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(try y.buffer.at(y.offset));
                        a.add(try sums.buffer.at(sums.offset));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, @backingInt(p.gate)));
                        a.add(@as(c_int, p.weight_flags));
                        try C.launch.launch(epi_fn, .{
                            .grid = .{ .x = @intCast(p.rows), .y = @intCast(p.values) },
                            .block = .{ .x = 128 },
                        }, g.backend.stream, &a);
                    }
                    try g.launchSaveConv(p, try state.row(0, l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, true);
                    return;
                };
            }
            // All-188-SM Row/Head-Parallel GDN Decode/Verify (512 blocks, float4 coalesced per-row state_out, 0-ULP to qwen4_gdn_chain)
            if (!state.prefill_last_only and g.trace == null and g.use_gdn_fast and (state.layout.state_bytes % 16) == 0) {
                if (g.gdn_prefill_prep_fn) |prep_fn| if (g.gdn_decode_recur_fn) |drecur_fn| if (g.gdn_prefill_epilogue_fn) |epi_fn| {
                    const l = state.layout.layers[layer];
                    const cs = try state.current(l.conv);
                    const input = try state.current(l.recurrent);
                    const out_span = try state.rowSpan(l.recurrent);
                    const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
                    const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = wf };
                    const mark = scratch.used;
                    defer scratch.rewind(mark) catch unreachable;

                    const qk_buf = try scratch.take(x.rows, 2 * p.keys * 128, .f32);
                    const v_buf = try scratch.take(x.rows, p.values * 128, .bf16);
                    const g_buf = try scratch.take(x.rows, p.values, .f32);
                    const beta_buf = try scratch.take(x.rows, p.values, .f32);
                    const y_buf = try scratch.take(x.rows, p.values * 128, .bf16);

                    {
                        var a: C.Args = .{};
                        a.add(try x.buffer.at(x.offset));
                        a.add(try cs.buffer.at(cs.offset));
                        a.add(try w.conv.at(0));
                        a.add(try w.alog.at(0));
                        a.add(try w.dt.at(0));
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, p.weight_flags));
                        a.add(try qk_buf.buffer.at(qk_buf.offset));
                        a.add(try v_buf.buffer.at(v_buf.offset));
                        a.add(try g_buf.buffer.at(g_buf.offset));
                        a.add(try beta_buf.buffer.at(beta_buf.offset));
                        try C.launch.launch(prep_fn, .{
                            .grid = .{ .x = @intCast(p.rows), .y = @intCast((2 * p.keys + p.values + 3) / 4) },
                            .block = .{ .x = 128 },
                        }, g.backend.stream, &a);
                    }
                    {
                        var a: C.Args = .{};
                        a.add(try qk_buf.buffer.at(qk_buf.offset));
                        a.add(try v_buf.buffer.at(v_buf.offset));
                        a.add(try g_buf.buffer.at(g_buf.offset));
                        a.add(try beta_buf.buffer.at(beta_buf.offset));
                        a.add(try input.buffer.at(input.offset));
                        a.add(try y_buf.buffer.at(y_buf.offset));
                        a.add(try out_span.buffer.at(out_span.offset));
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(u64, @intCast(state.layout.state_bytes / 4)));
                        try C.launch.launch(drecur_fn, .{
                            .grid = .{ .x = @intCast(p.values), .y = 16 },
                            .block = .{ .x = 256 },
                        }, g.backend.stream, &a);
                    }
                    {
                        var a: C.Args = .{};
                        a.add(try x.buffer.at(x.offset));
                        a.add(try y_buf.buffer.at(y_buf.offset));
                        a.add(try w.norm.buffer.at(0));
                        a.add(p.eps);
                        a.add(@as(c_int, @intCast(p.rows)));
                        a.add(try y.buffer.at(y.offset));
                        a.add(try sums.buffer.at(sums.offset));
                        a.add(@as(c_int, @intCast(p.keys)));
                        a.add(@as(c_int, @intCast(p.values)));
                        a.add(@as(c_int, @backingInt(p.gate)));
                        a.add(@as(c_int, p.weight_flags));
                        try C.launch.launch(epi_fn, .{
                            .grid = .{ .x = @intCast(p.rows), .y = @intCast(p.values) },
                            .block = .{ .x = 128 },
                        }, g.backend.stream, &a);
                    }
                    try g.launchSaveConv(p, try state.rowSpan(l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, false);
                    return;
                };
            }
            return g.delta(w, state, layer, x, y, sums);
        }
        pub fn delta(g: *Self, w: Model.Linear, state: anytype, layer: usize, x: Tensor, y: Tensor, sums: Tensor) !void {
            const l = state.layout.layers[layer];
            const cs = try state.current(l.conv);
            const input = try state.current(l.recurrent);
            const wf = @import("cuda_gdn.zig").weightFlags(w.conv_bf16, w.norm.mid_bf16);
            const p: @import("cuda_gdn.zig").Params = .{ .rows = x.rows, .keys = g.c.key_heads, .values = g.c.value_heads, .eps = g.c.eps, .gate = if (g.c.gate == .silu) .silu else .sigmoid, .row_stride = state.layout.state_bytes, .weight_flags = wf };
            if (state.prefill_last_only) {
                if (g.gdn_prefill_fn) |pf_fn| {
                    const out_last = try state.row(0, l.recurrent);
                    var args: C.Args = .{};
                    args.add(try x.buffer.at(x.offset));
                    args.add(try cs.buffer.at(cs.offset));
                    args.add(try w.conv.at(0));
                    args.add(try input.buffer.at(input.offset));
                    args.add(try w.alog.at(0));
                    args.add(try w.dt.at(0));
                    args.add(try w.norm.buffer.at(0));
                    args.add(p.eps);
                    args.add(@as(c_int, @intCast(p.rows)));
                    args.add(try y.buffer.at(y.offset));
                    args.add(try sums.buffer.at(sums.offset));
                    args.add(try out_last.buffer.at(out_last.offset));
                    args.add(@as(c_int, @intCast(p.keys)));
                    args.add(@as(c_int, @intCast(p.values)));
                    args.add(@as(c_int, @backingInt(p.gate)));
                    args.add(@as(c_int, p.weight_flags));
                    try C.launch.launch(pf_fn, .{ .grid = .{ .x = @intCast(p.values) }, .block = .{ .x = 1024 } }, g.backend.stream, &args);
                    try g.launchSaveConv(p, try state.row(0, l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, true);
                    return;
                }
            }
            const out = try state.rowSpan(l.recurrent);
            try g.gdn.?.encode(g.backend.stream, p, .{
                try g.range(x.buffer, x.offset, try x.bytes()),          try g.range(cs.buffer, cs.offset, cs.len),    try g.range(w.conv, 0, w.conv.len),               try g.range(input.buffer, input.offset, input.len),
                try g.range(w.alog, 0, w.alog.len),                      try g.range(w.dt, 0, w.dt.len),               try g.range(w.norm.buffer, 0, w.norm.buffer.len), try g.range(y.buffer, y.offset, try y.bytes()),
                try g.range(sums.buffer, sums.offset, try sums.bytes()), try g.range(out.buffer, out.offset, out.len),
            });
            try g.launchSaveConv(p, try state.rowSpan(l.conv), .{ .buffer = x.buffer, .offset = x.offset, .len = try x.bytes() }, cs, false);
            if (g.trace != null) for (0..x.rows) |r| {
                const conv = try state.row(r, l.conv);
                const recurrent = try state.row(r, l.recurrent);
                try g.note(layer, "linear_attn", "conv_tail", conv, 1, conv.len / 2, .bf16, r);
                try g.note(layer, "linear_attn", "recurrent", recurrent, 1, recurrent.len / 4, .f32, r);
            };
        }
        fn stateView(v: anytype) Tensor {
            return .{ .buffer = v.buffer, .offset = v.offset, .rows = 1, .width = (v.len + 3) / 4, .kind = .f32 };
        }
        /// Upstream `flashnext_pages.cuh` `Pg` ABI struct.
        const FnPg = extern struct {
            pt: u64,
            ps: i64,
            ptok: c_int,
            pad: c_int = 0,
        };
        /// Upstream `common/kv_pages.cuh` `tf_common::Pg` ABI struct.
        const TfPg = extern struct {
            tab: u64,
            page: i64,
            tok: c_int,
            stride: c_int,
        };

        pub fn indexed(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, x: Tensor, y: Tensor) !void {
            if (comptime @hasDecl(@TypeOf(state.*), "isPaged")) {
                if (state.isPaged()) {
                    const chunk_max: usize = if (!g.in_prefill) 16 else 1024;
                    var off: usize = 0;
                    while (off < x.rows) {
                        const chunk = @min(chunk_max, x.rows - off);
                        try g.indexedPaged(scratch, w, state, layer, state.base_pos + off, try x.subRows(off, chunk), try y.subRows(off, chunk));
                        off += chunk;
                    }
                    return;
                }
            }
            if (!g.in_prefill and g.trace == null and x.rows <= 16 and g.qsa_scores_batch_fn != null and g.qsa_select_fast_fn != null and g.c.index_heads <= 4 and g.c.index_dim == 128) {
                try g.indexedDecodeFast(scratch, w, state, layer, state.base_pos, x, y);
                return;
            }
            const fast_ok = g.in_prefill and g.trace == null and g.use_qsa_cublaslt and g.lt != null and g.qsa_relu_sum_fn != null and g.attn_fused_fn != null;
            const end_pos = state.base_pos + x.rows;
            if (fast_ok and g.use_qsa_bq4 and g.qsa_build_union_fn != null and g.qsa_attn_bq4_fn != null and (state.base_pos & 3) == 0 and end_pos <= 147452 and g.c.index_ratio == 4 and g.c.heads / g.c.kv_heads == 8) {
                try g.indexedFastBq4All(scratch, w, state, layer, state.base_pos, x, y);
                return;
            }
            const chunk_max: usize = if (fast_ok and x.rows >= 1024 and end_pos <= 147452)
                1024
            else if (fast_ok and x.rows >= 512 and end_pos <= 147452)
                512
            else if (fast_ok and x.rows >= 256 and end_pos <= 147452)
                256
            else
                128;
            var off: usize = 0;
            while (off < x.rows) {
                const chunk = @min(chunk_max, x.rows - off);
                if (fast_ok) {
                    try g.indexedFast(scratch, w, state, layer, state.base_pos + off, try x.subRows(off, chunk), try y.subRows(off, chunk));
                } else {
                    try g.indexedChunk(scratch, w, state, layer, state.base_pos + off, try x.subRows(off, chunk), try y.subRows(off, chunk));
                }
                off += chunk;
            }
        }
        /// D26 Paged QSA Attention (CUDA): uses startup-allocated fixed backing pool + per-stream
        /// page-table base pointers (`FnPg` / `tf_common::Pg`). 100% CUDA Graph capture compatible
        /// during decode/verify (`g.graph_pos_ptr != 0`) and Tensor-Core accelerated during prefill.
        fn indexedPaged(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, base_pos: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const idw = try geometry.ids();
            const lo = state.kvLayerOffsets(layer);
            if (!lo.valid) return error.Qwen4AttentionShape;
            const prep_fn = g.attn_prep_paged_fn orelse return error.Qwen4PagedKernelMissing;
            const pool_fn = g.qsa_pool_paged_fn orelse return error.Qwen4PagedKernelMissing;

            const is_decode = !g.in_prefill and x.rows <= 16;
            const max_stride = @max(@as(usize, 1), state.layout.capacity / geometry.ratio);
            const max_complete = (base_pos + x.rows) / geometry.ratio;
            // In decode/graph mode keep score_stride position-independent for CUDA Graph capture!
            const need_scores = is_decode or (max_complete > geometry.top);
            const score_stride: usize = if (is_decode)
                ((max_stride + 3) / 4) * 4
            else if (need_scores)
                @min(max_stride, ((max_complete + 7) / 8) * 8)
            else
                1;

            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;

            const pos_buf = try scratch.take(1, 1, .f32);
            const q_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);
            const iq_buf = try scratch.take(x.rows, geometry.index_heads * geometry.index_dim, .bf16);
            const sc_buf = try scratch.take(if (need_scores) x.rows else 1, score_stride, .f32);
            const ids_buf = try scratch.take(x.rows, idw, .f32);
            const nkr_buf = try scratch.take(1, x.rows, .f32);
            const spr_buf = try scratch.take(1, x.rows, .f32);
            const out_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);

            const pos_ptr: C.abi.DevicePtr = if (is_decode and g.graph_pos_ptr != 0)
                g.graph_pos_ptr + g.graph_seg_idx * 4
            else blk: {
                const start: i32 = @intCast(base_pos);
                try g.backend.write(pos_buf.buffer, pos_buf.offset, std.mem.asBytes(&start));
                break :blk try pos_buf.buffer.at(pos_buf.offset);
            };

            const backing_ptr = try state.kvBacking().at(0);
            const tab_ptr = try state.kvTableBuffer().at(state.kvTableByteOffset());
            const kc_ptr = backing_ptr + lo.key_off;
            const vc_ptr = backing_ptr + lo.value_off;
            const ikc_ptr = backing_ptr + lo.index_off;
            const pooled_ptr = backing_ptr + lo.pooled_off;

            const fn_pg: FnPg = .{
                .pt = tab_ptr,
                .ps = @intCast(state.kvPageElemStride()),
                .ptok = @intCast(state.kvPageTokens()),
            };
            const tf_pg: TfPg = .{
                .tab = tab_ptr,
                .page = @intCast(state.kvPageElemStride()),
                .tok = @intCast(state.kvPageTokens()),
                .stride = @intCast(state.kvMaxPages()),
            };

            const p_ptr = try x.buffer.at(x.offset);
            const q_ptr = try q_buf.buffer.at(q_buf.offset);
            const iq_ptr = try iq_buf.buffer.at(iq_buf.offset);
            const sc_ptr = try sc_buf.buffer.at(sc_buf.offset);
            const ids_ptr = try ids_buf.buffer.at(ids_buf.offset);
            const nkr_ptr = try nkr_buf.buffer.at(nkr_buf.offset);
            const spr_ptr = try spr_buf.buffer.at(spr_buf.offset);
            const out_ptr = try out_buf.buffer.at(out_buf.offset);
            const attn = &g.attention.?;

            // 1. fn_attn_prep_paged
            {
                var a: C.Args = .{};
                a.add(p_ptr);
                a.add(pos_ptr);
                a.add(try w.qn.buffer.at(0));
                a.add(try w.kn.buffer.at(0));
                a.add(try w.iqn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(iq_ptr);
                a.add(ikc_ptr);
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(geometry.projectionWidth())));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.index_heads)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                a.add(fn_pg);
                try C.launch.launch(prep_fn, .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.heads + geometry.kv + geometry.index_heads + 1) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 2. fn_qsa_pool_paged
            {
                var a: C.Args = .{};
                a.add(ikc_ptr);
                a.add(pooled_ptr);
                a.add(pos_ptr);
                a.add(try w.ikn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                a.add(fn_pg);
                try C.launch.launch(pool_fn, .{
                    .grid = .{ .x = @intCast(x.rows / geometry.ratio + 2) },
                    .block = .{ .x = 128 },
                }, g.backend.stream, &a);
            }
            // 3. Paged QSA indexer scores
            if (need_scores) {
                if (geometry.index_heads == 4 and g.qsa_scores_paged_fn != null) {
                    var a: C.Args = .{};
                    a.add(iq_ptr);
                    a.add(pooled_ptr);
                    a.add(pos_ptr);
                    a.add(sc_ptr);
                    a.add(@as(c_int, @intCast(score_stride)));
                    a.add(@as(c_int, @intCast(geometry.ratio)));
                    a.add(@as(c_int, @intCast(geometry.top)));
                    a.add(@as(c_int, @intCast(x.rows)));
                    a.add(fn_pg);
                    try C.launch.launch(g.qsa_scores_paged_fn.?, .{
                        .grid = .{ .x = @intCast((x.rows + 7) / 8), .y = @intCast((score_stride + 255) / 256) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                } else if (g.qsa_scores_gen_paged_fn) |gs_fn| {
                    var a: C.Args = .{};
                    a.add(iq_ptr);
                    a.add(pooled_ptr);
                    a.add(pos_ptr);
                    a.add(sc_ptr);
                    a.add(@as(c_int, @intCast(score_stride)));
                    a.add(@as(c_int, @intCast(geometry.index_heads)));
                    a.add(@as(c_int, @intCast(geometry.ratio)));
                    a.add(@as(c_int, @intCast(geometry.top)));
                    a.add(tf_pg);
                    try C.launch.launch(gs_fn, .{
                        .grid = .{ .x = @intCast(x.rows), .y = @intCast((score_stride + 63) / 64) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                } else {
                    return error.Qwen4PagedKernelMissing;
                }
            }
            // 4. Exact Top-K Selection
            {
                var a: C.Args = .{};
                a.add(sc_ptr);
                a.add(pos_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(score_stride)));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, @intCast(geometry.top)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                if (g.qsa_select_fast_fn != null and ((score_stride & 3) == 0)) {
                    try C.launch.launch(g.qsa_select_fast_fn.?, .{
                        .grid = .{ .x = @intCast(x.rows) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                } else {
                    try C.launch.launch(attn.f[3], .{
                        .grid = .{ .x = @intCast(x.rows) },
                        .block = .{ .x = 1024 },
                    }, g.backend.stream, &a);
                }
            }
            // 5. Paged QSA Attention
            if (is_decode and g.attn_chunks_paged_fn != null) {
                const limit = geometry.top * geometry.ratio + geometry.ratio - 1;
                const dec_ch: usize = 64;
                const dec_chunks: usize = (@min(state.layout.capacity, limit) + dec_ch - 1) / dec_ch;
                const po_buf = try scratch.take(x.rows, geometry.heads * dec_chunks * 256, .f32);
                const pm_buf = try scratch.take(x.rows, geometry.heads * dec_chunks, .f32);
                const pl_buf = try scratch.take(x.rows, geometry.heads * dec_chunks, .f32);
                const po_ptr = try po_buf.buffer.at(po_buf.offset);
                const pm_ptr = try pm_buf.buffer.at(pm_buf.offset);
                const pl_ptr = try pl_buf.buffer.at(pl_buf.offset);
                {
                    var a: C.Args = .{};
                    a.add(q_ptr);
                    a.add(kc_ptr);
                    a.add(vc_ptr);
                    a.add(pos_ptr);
                    a.add(po_ptr);
                    a.add(pm_ptr);
                    a.add(pl_ptr);
                    a.add(ids_ptr);
                    a.add(nkr_ptr);
                    a.add(spr_ptr);
                    a.add(@as(c_int, @intCast(geometry.heads)));
                    a.add(@as(c_int, @intCast(geometry.kv)));
                    a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                    a.add(@as(c_int, @intCast(dec_ch)));
                    a.add(@as(c_int, @intCast(dec_chunks)));
                    a.add(@as(f32, 0.0625));
                    a.add(@as(c_int, @intCast(idw)));
                    a.add(@as(c_int, 1));
                    a.add(fn_pg);
                    try C.launch.launch(g.attn_chunks_paged_fn.?, .{
                        .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv), .z = @intCast(dec_chunks) },
                        .block = .{ .x = 128 },
                        .shared = qsa_shared_bytes,
                    }, g.backend.stream, &a);
                }
                {
                    var a: C.Args = .{};
                    a.add(po_ptr);
                    a.add(pm_ptr);
                    a.add(pl_ptr);
                    a.add(pos_ptr);
                    a.add(out_ptr);
                    a.add(nkr_ptr);
                    a.add(spr_ptr);
                    a.add(@as(c_int, @intCast(geometry.heads)));
                    a.add(@as(c_int, @intCast(geometry.kv)));
                    a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                    a.add(@as(c_int, @intCast(dec_ch)));
                    a.add(@as(c_int, @intCast(dec_chunks)));
                    a.add(@as(c_int, 1));
                    try C.launch.launch(attn.f[5], .{
                        .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.heads) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                }
            } else if (g.use_qsa_fast and g.qsa_attn_fast_paged_fn != null and geometry.heads / geometry.kv <= 8) {
                var a: C.Args = .{};
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(pos_ptr);
                a.add(out_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, 512));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(idw)));
                a.add(tf_pg);
                try C.launch.launch(g.qsa_attn_fast_paged_fn.?, .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv) },
                    .block = .{ .x = 128 },
                    .shared = qsa_fast_shared_bytes,
                }, g.backend.stream, &a);
            } else if (g.attn_fused_paged_fn) |afp| {
                var a: C.Args = .{};
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(pos_ptr);
                a.add(out_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, 512));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, 1));
                a.add(fn_pg);
                try C.launch.launch(afp, .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv) },
                    .block = .{ .x = 128 },
                    .shared = qsa_shared_bytes,
                }, g.backend.stream, &a);
            } else {
                return error.Qwen4PagedKernelMissing;
            }
            // 6. Output gate (exact 0-ULP in <=128-row slices)
            var g0: usize = 0;
            while (g0 < x.rows) {
                const gc = @min(@as(usize, 128), x.rows - g0);
                const out_slice = try out_buf.subRows(g0, gc);
                const x_slice = try x.subRows(g0, gc);
                const y_slice = try y.subRows(g0, gc);
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(gc), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &out_slice), try view(Pointwise.View, &x_slice), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y_slice) });
                g0 += gc;
            }
        }
        /// Wave-2.5 Full-Pass QSA BQ=4: tiles indexer/select/union in 1024-row chunks (bounding sc_buf <= 128 MiB at 128K),
        /// then executes ONE single 4096-row `qwen4_qsa_attn_bq4_union` launch (2048 blocks = zero wave tail!) with fused output gate!
        fn indexedFastBq4All(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, base_pos: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const idw = try geometry.ids();
            const l = state.layout.layers[layer];
            const max_stride = @max(@as(usize, 1), state.layout.capacity / geometry.ratio);

            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;

            const n_grp_all = (x.rows + 3) / 4;
            const max_u = 4 * geometry.top + 4;
            const pos_all_buf = try scratch.take(1, 1, .f32);
            const q_all = try scratch.take(x.rows, geometry.heads * 256, .bf16);
            const u_blks = try scratch.take(n_grp_all, max_u, .f32);
            const u_bmask = try scratch.take(1, (n_grp_all * max_u + 3) / 4, .f32);
            const u_cnt = try scratch.take(1, n_grp_all, .f32);
            const u_tail3 = try scratch.take(1, (n_grp_all + 3) / 4, .f32);

            const kv_key = try state.kv(l.key);
            const kv_val = try state.kv(l.value);
            const kv_idx = try state.kv(l.index);
            const kv_pooled = try state.kv(l.pooled);

            const start_all: i32 = @intCast(base_pos);
            try g.backend.write(pos_all_buf.buffer, pos_all_buf.offset, std.mem.asBytes(&start_all));

            const pos_all_ptr = try pos_all_buf.buffer.at(pos_all_buf.offset);
            const q_all_ptr = try q_all.buffer.at(q_all.offset);
            const kc_ptr = try kv_key.buffer.at(kv_key.offset);
            const vc_ptr = try kv_val.buffer.at(kv_val.offset);
            const ikc_ptr = try kv_idx.buffer.at(kv_idx.offset);
            const pooled_ptr = try kv_pooled.buffer.at(kv_pooled.offset);
            const u_blks_base = try u_blks.buffer.at(u_blks.offset);
            const u_bmask_base = try u_bmask.buffer.at(u_bmask.offset);
            const u_cnt_base = try u_cnt.buffer.at(u_cnt.offset);
            const u_tail3_base = try u_tail3.buffer.at(u_tail3.offset);
            const attn = &g.attention.?;

            const tile_rows: usize = 1024;
            var off: usize = 0;
            while (off < x.rows) {
                const chunk = @min(tile_rows, x.rows - off);
                const cur_pos = base_pos + off;
                const grp_off = off / 4;
                const n_grp_tile = (chunk + 3) / 4;
                const max_complete = (cur_pos + chunk) / geometry.ratio;
                const need_scores = max_complete > geometry.top;
                const score_stride: usize = if (need_scores) @min(max_stride, ((max_complete + 7) / 8) * 8) else 1;

                const t_mark = scratch.used;
                defer scratch.rewind(t_mark) catch unreachable;

                const pos_buf = try scratch.take(1, 1, .f32);
                const iq_buf = try scratch.take(chunk, geometry.index_heads * geometry.index_dim, .bf16);
                const sc_buf = try scratch.take(if (need_scores) chunk else 1, score_stride, .f32);
                const ids_buf = try scratch.take(chunk, idw, .f32);
                const nkr_buf = try scratch.take(1, chunk, .f32);
                const spr_buf = try scratch.take(1, chunk, .f32);

                const start_i: i32 = @intCast(cur_pos);
                try g.backend.write(pos_buf.buffer, pos_buf.offset, std.mem.asBytes(&start_i));

                const x_sub = try x.subRows(off, chunk);
                const p_ptr = try x_sub.buffer.at(x_sub.offset);
                const pos_ptr = try pos_buf.buffer.at(pos_buf.offset);
                const q_ptr = q_all_ptr + off * geometry.heads * 256 * 2;
                const iq_ptr = try iq_buf.buffer.at(iq_buf.offset);
                const sc_ptr = try sc_buf.buffer.at(sc_buf.offset);
                const ids_ptr = try ids_buf.buffer.at(ids_buf.offset);
                const nkr_ptr = try nkr_buf.buffer.at(nkr_buf.offset);
                const spr_ptr = try spr_buf.buffer.at(spr_buf.offset);

                // 1. fn_attn_prep
                {
                    var a: C.Args = .{};
                    a.add(p_ptr);
                    a.add(pos_ptr);
                    a.add(try w.qn.buffer.at(0));
                    a.add(try w.kn.buffer.at(0));
                    a.add(try w.iqn.buffer.at(0));
                    a.add(try g.rope.?.at(0));
                    a.add(q_ptr);
                    a.add(kc_ptr);
                    a.add(vc_ptr);
                    a.add(iq_ptr);
                    a.add(ikc_ptr);
                    a.add(g.c.eps);
                    a.add(@as(c_int, @intCast(geometry.projectionWidth())));
                    a.add(@as(c_int, @intCast(geometry.heads)));
                    a.add(@as(c_int, @intCast(geometry.kv)));
                    a.add(@as(c_int, @intCast(geometry.index_heads)));
                    a.add(@as(c_int, @intCast(geometry.index_dim)));
                    a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                    try C.launch.launch(attn.f[0], .{
                        .grid = .{ .x = @intCast(chunk), .y = @intCast(geometry.heads + geometry.kv + geometry.index_heads + 1) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                }
                // 2. fn_qsa_pool
                {
                    var a: C.Args = .{};
                    a.add(ikc_ptr);
                    a.add(pooled_ptr);
                    a.add(pos_ptr);
                    a.add(try w.ikn.buffer.at(0));
                    a.add(try g.rope.?.at(0));
                    a.add(g.c.eps);
                    a.add(@as(c_int, @intCast(chunk)));
                    a.add(@as(c_int, @intCast(geometry.index_dim)));
                    a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                    a.add(@as(c_int, @intCast(geometry.ratio)));
                    try C.launch.launch(attn.f[1], .{
                        .grid = .{ .x = @intCast(chunk / geometry.ratio + 2) },
                        .block = .{ .x = 128 },
                    }, g.backend.stream, &a);
                }
                // 3. QSA indexer scores via cuBLASLt + relu_sum
                if (need_scores) {
                    var scores_done = false;
                    if (g.lt) |*lt| if (g.qsa_relu_sum_fn) |rs_fn| {
                        const n_tile: usize = 2048;
                        const max_tile = @min(max_stride, @min(n_tile, ((max_complete + 7) / 8) * 8));
                        const dot_rows = chunk * geometry.index_heads;
                        const ws_ptr: C.abi.DevicePtr = if (g.lt_workspace) |ws| ws.ptr else 0;
                        const ws_len: usize = if (g.lt_workspace) |ws| ws.len else 0;
                        const dot_mark = scratch.used;
                        defer scratch.rewind(dot_mark) catch unreachable;
                        const dot_buf = try scratch.take(dot_rows, max_tile, .f32);
                        const dot_ptr = try dot_buf.buffer.at(dot_buf.offset);
                        var ok_all = true;
                        var b0: usize = 0;
                        const one: f32 = 1.0;
                        const zero: f32 = 0.0;
                        while (b0 < max_complete) : (b0 += n_tile) {
                            const rem = max_complete - b0;
                            const n_cur = @min(max_stride - b0, ((@min(n_tile, rem) + 7) / 8) * 8);
                            if (n_cur == 0 or (n_cur & 7) != 0) {
                                ok_all = false;
                                break;
                            }
                            const pl = g.ltQsaPlan(n_cur, dot_rows) orelse {
                                ok_all = false;
                                break;
                            };
                            if (ws_len < pl.workspace_need) {
                                ok_all = false;
                                break;
                            }
                            const a_ptr = try kv_pooled.buffer.at(kv_pooled.offset + b0 * geometry.index_dim * 2);
                            if (lt.api.cublasLtMatmul(g.lt_handle, pl.desc, &one, a_ptr, pl.a, iq_ptr, pl.b, &zero, dot_ptr, pl.c, dot_ptr, pl.c, &pl.algo, ws_ptr, ws_len, g.backend.stream.handle) != 0) {
                                ok_all = false;
                                break;
                            }
                            var a: C.Args = .{};
                            a.add(dot_ptr);
                            a.add(pos_ptr);
                            a.add(sc_ptr);
                            a.add(@as(c_int, @intCast(chunk)));
                            a.add(@as(c_int, @intCast(b0)));
                            a.add(@as(c_int, @intCast(n_cur)));
                            a.add(@as(c_int, @intCast(score_stride)));
                            a.add(@as(c_int, @intCast(geometry.index_heads)));
                            a.add(@as(c_int, @intCast(geometry.ratio)));
                            a.add(@as(c_int, @intCast(geometry.top)));
                            try C.launch.launch(rs_fn, .{
                                .grid = .{ .x = @intCast((n_cur + 255) / 256), .y = @intCast(chunk) },
                                .block = .{ .x = 256 },
                            }, g.backend.stream, &a);
                        }
                        scores_done = ok_all;
                    };
                    if (!scores_done) {
                        var a: C.Args = .{};
                        a.add(iq_ptr);
                        a.add(pooled_ptr);
                        a.add(pos_ptr);
                        a.add(sc_ptr);
                        a.add(@as(c_int, @intCast(score_stride)));
                        a.add(@as(c_int, @intCast(geometry.index_heads)));
                        a.add(@as(c_int, @intCast(geometry.ratio)));
                        a.add(@as(c_int, @intCast(geometry.top)));
                        try C.launch.launch(attn.f[2], .{
                            .grid = .{ .x = @intCast(chunk), .y = @intCast((score_stride + 63) / 64) },
                            .block = .{ .x = 256 },
                        }, g.backend.stream, &a);
                    }
                }
                // 4. Exact Top-K Selection (Wave-2.5 256-thread 3-pass radix select, fallback fn_qsa_select)
                {
                    var a: C.Args = .{};
                    a.add(sc_ptr);
                    a.add(pos_ptr);
                    a.add(ids_ptr);
                    a.add(nkr_ptr);
                    a.add(spr_ptr);
                    a.add(@as(c_int, @intCast(score_stride)));
                    a.add(@as(c_int, @intCast(idw)));
                    a.add(@as(c_int, @intCast(geometry.top)));
                    a.add(@as(c_int, @intCast(geometry.ratio)));
                    if (g.qsa_select_fast_fn != null and ((score_stride & 3) == 0)) {
                        try C.launch.launch(g.qsa_select_fast_fn.?, .{
                            .grid = .{ .x = @intCast(chunk) },
                            .block = .{ .x = 256 },
                        }, g.backend.stream, &a);
                    } else {
                        try C.launch.launch(attn.f[3], .{
                            .grid = .{ .x = @intCast(chunk) },
                            .block = .{ .x = 1024 },
                        }, g.backend.stream, &a);
                    }
                }
                // 5a. Build BQ=4 union directly into full-pass union arrays at grp_off
                {
                    var a: C.Args = .{};
                    a.add(ids_ptr);
                    a.add(spr_ptr);
                    a.add(pos_ptr);
                    a.add(u_blks_base + grp_off * max_u * 4);
                    a.add(u_bmask_base + grp_off * max_u);
                    a.add(u_cnt_base + grp_off * 4);
                    a.add(u_tail3_base + grp_off);
                    a.add(@as(c_int, @intCast(chunk)));
                    a.add(@as(c_int, @intCast(idw)));
                    a.add(@as(c_int, @intCast(geometry.top)));
                    a.add(@as(c_int, @intCast(max_u)));
                    try C.launch.launch(g.qsa_build_union_fn.?, .{
                        .grid = .{ .x = @intCast(n_grp_tile) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                }
                off += chunk;
            }
            // 5b. ONE single full-pass QSA BQ=4 attention + fused output_gate launch across all x.rows (2048 CTAs at 4K rows!)
            {
                var a: C.Args = .{};
                a.add(q_all_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(try x.buffer.at(x.offset));
                a.add(pos_all_ptr);
                a.add(try y.buffer.at(y.offset));
                a.add(u_blks_base);
                a.add(u_bmask_base);
                a.add(u_cnt_base);
                a.add(u_tail3_base);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(max_u)));
                a.add(@as(c_int, @intCast(x.width)));
                a.add(@as(c_int, @backingInt(g.rounding)));
                try C.launch.launch(g.qsa_attn_bq4_fn.?, .{
                    .grid = .{ .x = @intCast(n_grp_all), .y = @intCast(geometry.kv) },
                    .block = .{ .x = 256 },
                    .shared = qsa_bq4_shared_bytes,
                }, g.backend.stream, &a);
            }
        }
        fn indexedFast(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, base_pos: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const idw = try geometry.ids();
            const l = state.layout.layers[layer];
            const max_stride = @max(@as(usize, 1), state.layout.capacity / geometry.ratio);
            const max_complete = (base_pos + x.rows) / geometry.ratio;
            const need_scores = max_complete > geometry.top;
            const score_stride: usize = if (need_scores) @min(max_stride, ((max_complete + 7) / 8) * 8) else 1;

            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;

            const pos_buf = try scratch.take(1, 1, .f32);
            const q_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);
            const iq_buf = try scratch.take(x.rows, geometry.index_heads * geometry.index_dim, .bf16);
            const sc_buf = try scratch.take(if (need_scores) x.rows else 1, score_stride, .f32);
            const ids_buf = try scratch.take(x.rows, idw, .f32);
            const nkr_buf = try scratch.take(1, x.rows, .f32);
            const spr_buf = try scratch.take(1, x.rows, .f32);
            const out_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);

            const kv_key = try state.kv(l.key);
            const kv_val = try state.kv(l.value);
            const kv_idx = try state.kv(l.index);
            const kv_pooled = try state.kv(l.pooled);

            const start: i32 = @intCast(base_pos);
            try g.backend.write(pos_buf.buffer, pos_buf.offset, std.mem.asBytes(&start));

            const p_ptr = try x.buffer.at(x.offset);
            const pos_ptr = try pos_buf.buffer.at(pos_buf.offset);
            const q_ptr = try q_buf.buffer.at(q_buf.offset);
            const kc_ptr = try kv_key.buffer.at(kv_key.offset);
            const vc_ptr = try kv_val.buffer.at(kv_val.offset);
            const iq_ptr = try iq_buf.buffer.at(iq_buf.offset);
            const ikc_ptr = try kv_idx.buffer.at(kv_idx.offset);
            const pooled_ptr = try kv_pooled.buffer.at(kv_pooled.offset);
            const sc_ptr = try sc_buf.buffer.at(sc_buf.offset);
            const ids_ptr = try ids_buf.buffer.at(ids_buf.offset);
            const nkr_ptr = try nkr_buf.buffer.at(nkr_buf.offset);
            const spr_ptr = try spr_buf.buffer.at(spr_buf.offset);
            const out_ptr = try out_buf.buffer.at(out_buf.offset);

            const attn = &g.attention.?;
            // 1. fn_attn_prep
            {
                var a: C.Args = .{};
                a.add(p_ptr);
                a.add(pos_ptr);
                a.add(try w.qn.buffer.at(0));
                a.add(try w.kn.buffer.at(0));
                a.add(try w.iqn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(iq_ptr);
                a.add(ikc_ptr);
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(geometry.projectionWidth())));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.index_heads)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                try C.launch.launch(attn.f[0], .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.heads + geometry.kv + geometry.index_heads + 1) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 2. fn_qsa_pool
            {
                var a: C.Args = .{};
                a.add(ikc_ptr);
                a.add(pooled_ptr);
                a.add(pos_ptr);
                a.add(try w.ikn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                try C.launch.launch(attn.f[1], .{
                    .grid = .{ .x = @intCast(x.rows / geometry.ratio + 2) },
                    .block = .{ .x = 128 },
                }, g.backend.stream, &a);
            }
            // 3. QSA indexer scores via cuBLASLt Tensor-Core BF16->FP32 GEMM + relu_sum epilogue (skipped when dense!)
            if (need_scores) {
                var scores_done = false;
                if (g.lt) |*lt| if (g.qsa_relu_sum_fn) |rs_fn| {
                    const n_tile: usize = 2048;
                    const max_tile = @min(max_stride, @min(n_tile, ((max_complete + 7) / 8) * 8));
                    const dot_rows = x.rows * geometry.index_heads;
                    const ws_ptr: C.abi.DevicePtr = if (g.lt_workspace) |ws| ws.ptr else 0;
                    const ws_len: usize = if (g.lt_workspace) |ws| ws.len else 0;
                    const dot_mark = scratch.used;
                    defer scratch.rewind(dot_mark) catch unreachable;
                    const dot_buf = try scratch.take(dot_rows, max_tile, .f32);
                    const dot_ptr = try dot_buf.buffer.at(dot_buf.offset);
                    var ok_all = true;
                    var b0: usize = 0;
                    const one: f32 = 1.0;
                    const zero: f32 = 0.0;
                    while (b0 < max_complete) : (b0 += n_tile) {
                        const rem = max_complete - b0;
                        const n_cur = @min(max_stride - b0, ((@min(n_tile, rem) + 7) / 8) * 8);
                        if (n_cur == 0 or (n_cur & 7) != 0) {
                            ok_all = false;
                            break;
                        }
                        const pl = g.ltQsaPlan(n_cur, dot_rows) orelse {
                            ok_all = false;
                            break;
                        };
                        if (ws_len < pl.workspace_need) {
                            ok_all = false;
                            break;
                        }
                        const a_ptr = try kv_pooled.buffer.at(kv_pooled.offset + b0 * geometry.index_dim * 2);
                        if (lt.api.cublasLtMatmul(g.lt_handle, pl.desc, &one, a_ptr, pl.a, iq_ptr, pl.b, &zero, dot_ptr, pl.c, dot_ptr, pl.c, &pl.algo, ws_ptr, ws_len, g.backend.stream.handle) != 0) {
                            ok_all = false;
                            break;
                        }
                        var a: C.Args = .{};
                        a.add(dot_ptr);
                        a.add(pos_ptr);
                        a.add(sc_ptr);
                        a.add(@as(c_int, @intCast(x.rows)));
                        a.add(@as(c_int, @intCast(b0)));
                        a.add(@as(c_int, @intCast(n_cur)));
                        a.add(@as(c_int, @intCast(score_stride)));
                        a.add(@as(c_int, @intCast(geometry.index_heads)));
                        a.add(@as(c_int, @intCast(geometry.ratio)));
                        a.add(@as(c_int, @intCast(geometry.top)));
                        try C.launch.launch(rs_fn, .{
                            .grid = .{ .x = @intCast((n_cur + 255) / 256), .y = @intCast(x.rows) },
                            .block = .{ .x = 256 },
                        }, g.backend.stream, &a);
                    }
                    scores_done = ok_all;
                };
                if (!scores_done) {
                    var a: C.Args = .{};
                    a.add(iq_ptr);
                    a.add(pooled_ptr);
                    a.add(pos_ptr);
                    a.add(sc_ptr);
                    a.add(@as(c_int, @intCast(score_stride)));
                    a.add(@as(c_int, @intCast(geometry.index_heads)));
                    a.add(@as(c_int, @intCast(geometry.ratio)));
                    a.add(@as(c_int, @intCast(geometry.top)));
                    try C.launch.launch(attn.f[2], .{
                        .grid = .{ .x = @intCast(x.rows), .y = @intCast((score_stride + 63) / 64) },
                        .block = .{ .x = 256 },
                    }, g.backend.stream, &a);
                }
            }
            // 4. fn_qsa_select
            {
                var a: C.Args = .{};
                a.add(sc_ptr);
                a.add(pos_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(score_stride)));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, @intCast(geometry.top)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                try C.launch.launch(attn.f[3], .{
                    .grid = .{ .x = @intCast(x.rows) },
                    .block = .{ .x = 1024 },
                }, g.backend.stream, &a);
            }
            // 5. Wave-1 Fused QSA Attention + separate output gate (BQ=4 aligned prefill already routed to indexedFastBq4All)
            if (g.use_qsa_fast and g.qsa_attn_fast_fn != null and geometry.heads / geometry.kv <= 8) {
                var a: C.Args = .{};
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(pos_ptr);
                a.add(out_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, 512));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(idw)));
                try C.launch.launch(g.qsa_attn_fast_fn.?, .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv) },
                    .block = .{ .x = 128 },
                    .shared = qsa_fast_shared_bytes,
                }, g.backend.stream, &a);
            } else {
                var a: C.Args = .{};
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(pos_ptr);
                a.add(out_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, 512));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, 1));
                try C.launch.launch(g.attn_fused_fn.?, .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv) },
                    .block = .{ .x = 128 },
                    .shared = qsa_shared_bytes,
                }, g.backend.stream, &a);
            }
            // 6. Output gate (exact 0-ULP in <=128-row slices)
            var g0: usize = 0;
            while (g0 < x.rows) {
                const gc = @min(@as(usize, 128), x.rows - g0);
                const out_slice = try out_buf.subRows(g0, gc);
                const x_slice = try x.subRows(g0, gc);
                const y_slice = try y.subRows(g0, gc);
                try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(gc), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &out_slice), try view(Pointwise.View, &x_slice), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y_slice) });
                g0 += gc;
            }
        }
        /// Fast Decode/Verify QSA (B=1..16, 100% position-independent for CUDA Graphs, 0-ULP B=1 == B=2..16):
        /// - qwen4_qsa_scores_batch loads POOLED once across all B rows (8x less HBM at B=8 128K!)
        /// - qwen4_qsa_select_fast 256-thread 3-pass radix select (16-byte aligned score_stride)
        /// - fn_attn_chunks_one with CH=64 (33 chunks -> 66 CTAs at B=1 vs 10 CTAs!) + fn_attn_merge + output_gate
        fn indexedDecodeFast(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, base_pos: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const idw = try geometry.ids();
            const l = state.layout.layers[layer];
            const max_stride = @max(@as(usize, 1), state.layout.capacity / geometry.ratio);
            const score_stride: usize = ((max_stride + 3) / 4) * 4;
            const limit = geometry.top * geometry.ratio + geometry.ratio - 1;
            const dec_ch: usize = 64;
            const dec_chunks: usize = (@min(state.layout.capacity, limit) + dec_ch - 1) / dec_ch;

            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;

            const pos_buf = try scratch.take(1, 1, .f32);
            const q_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);
            const iq_buf = try scratch.take(x.rows, geometry.index_heads * geometry.index_dim, .bf16);
            const sc_buf = try scratch.take(x.rows, score_stride, .f32);
            const ids_buf = try scratch.take(x.rows, idw, .f32);
            const nkr_buf = try scratch.take(1, x.rows, .f32);
            const spr_buf = try scratch.take(1, x.rows, .f32);
            const po_buf = try scratch.take(x.rows, geometry.heads * dec_chunks * 256, .f32);
            const pm_buf = try scratch.take(x.rows, geometry.heads * dec_chunks, .f32);
            const pl_buf = try scratch.take(x.rows, geometry.heads * dec_chunks, .f32);
            const out_buf = try scratch.take(x.rows, geometry.heads * 256, .bf16);

            const kv_key = try state.kv(l.key);
            const kv_val = try state.kv(l.value);
            const kv_idx = try state.kv(l.index);
            const kv_pooled = try state.kv(l.pooled);

            const pos_ptr: C.abi.DevicePtr = if (g.graph_pos_ptr != 0)
                g.graph_pos_ptr + g.graph_seg_idx * 4
            else blk: {
                const start: i32 = @intCast(base_pos);
                try g.backend.write(pos_buf.buffer, pos_buf.offset, std.mem.asBytes(&start));
                break :blk try pos_buf.buffer.at(pos_buf.offset);
            };

            const p_ptr = try x.buffer.at(x.offset);
            const q_ptr = try q_buf.buffer.at(q_buf.offset);
            const kc_ptr = try kv_key.buffer.at(kv_key.offset);
            const vc_ptr = try kv_val.buffer.at(kv_val.offset);
            const iq_ptr = try iq_buf.buffer.at(iq_buf.offset);
            const ikc_ptr = try kv_idx.buffer.at(kv_idx.offset);
            const pooled_ptr = try kv_pooled.buffer.at(kv_pooled.offset);
            const sc_ptr = try sc_buf.buffer.at(sc_buf.offset);
            const ids_ptr = try ids_buf.buffer.at(ids_buf.offset);
            const nkr_ptr = try nkr_buf.buffer.at(nkr_buf.offset);
            const spr_ptr = try spr_buf.buffer.at(spr_buf.offset);
            const po_ptr = try po_buf.buffer.at(po_buf.offset);
            const pm_ptr = try pm_buf.buffer.at(pm_buf.offset);
            const pl_ptr = try pl_buf.buffer.at(pl_buf.offset);
            const out_ptr = try out_buf.buffer.at(out_buf.offset);

            const attn = &g.attention.?;
            // 1. fn_attn_prep
            {
                var a: C.Args = .{};
                a.add(p_ptr);
                a.add(pos_ptr);
                a.add(try w.qn.buffer.at(0));
                a.add(try w.kn.buffer.at(0));
                a.add(try w.iqn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(iq_ptr);
                a.add(ikc_ptr);
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(geometry.projectionWidth())));
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.index_heads)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                try C.launch.launch(attn.f[0], .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.heads + geometry.kv + geometry.index_heads + 1) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 2. fn_qsa_pool
            {
                var a: C.Args = .{};
                a.add(ikc_ptr);
                a.add(pooled_ptr);
                a.add(pos_ptr);
                a.add(try w.ikn.buffer.at(0));
                a.add(try g.rope.?.at(0));
                a.add(g.c.eps);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(geometry.index_dim)));
                a.add(@as(c_int, @intCast(geometry.rotary / 2)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                try C.launch.launch(attn.f[1], .{
                    .grid = .{ .x = @intCast(x.rows / geometry.ratio + 2) },
                    .block = .{ .x = 128 },
                }, g.backend.stream, &a);
            }
            // 3. Single-read Batched QSA Indexer Scores (100% position-independent grid!)
            {
                var a: C.Args = .{};
                a.add(iq_ptr);
                a.add(pooled_ptr);
                a.add(pos_ptr);
                a.add(sc_ptr);
                a.add(@as(c_int, @intCast(x.rows)));
                a.add(@as(c_int, @intCast(score_stride)));
                a.add(@as(c_int, @intCast(geometry.index_heads)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                a.add(@as(c_int, @intCast(geometry.top)));
                try C.launch.launch(g.qsa_scores_batch_fn.?, .{
                    .grid = .{ .x = @intCast((max_stride + 63) / 64) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 4. Fast 256-thread 3-pass Radix QSA Top-K Selection (16B-aligned score_stride)
            {
                var a: C.Args = .{};
                a.add(sc_ptr);
                a.add(pos_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(score_stride)));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, @intCast(geometry.top)));
                a.add(@as(c_int, @intCast(geometry.ratio)));
                try C.launch.launch(g.qsa_select_fast_fn.?, .{
                    .grid = .{ .x = @intCast(x.rows) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 5. High-occupancy Split-Chunk QSA Attention (CH=64 -> 66 CTAs at B=1, 528 CTAs at B=8)
            {
                var a: C.Args = .{};
                a.add(q_ptr);
                a.add(kc_ptr);
                a.add(vc_ptr);
                a.add(pos_ptr);
                a.add(po_ptr);
                a.add(pm_ptr);
                a.add(pl_ptr);
                a.add(ids_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, @intCast(dec_ch)));
                a.add(@as(c_int, @intCast(dec_chunks)));
                a.add(@as(f32, 0.0625));
                a.add(@as(c_int, @intCast(idw)));
                a.add(@as(c_int, 1));
                try C.launch.launch(attn.f[4], .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.kv), .z = @intCast(dec_chunks) },
                    .block = .{ .x = 128 },
                    .shared = qsa_shared_bytes,
                }, g.backend.stream, &a);
            }
            // 6. Merge chunks -> out_buf
            {
                var a: C.Args = .{};
                a.add(po_ptr);
                a.add(pm_ptr);
                a.add(pl_ptr);
                a.add(pos_ptr);
                a.add(out_ptr);
                a.add(nkr_ptr);
                a.add(spr_ptr);
                a.add(@as(c_int, @intCast(geometry.heads)));
                a.add(@as(c_int, @intCast(geometry.kv)));
                a.add(@as(c_int, @intCast(geometry.heads / geometry.kv)));
                a.add(@as(c_int, @intCast(dec_ch)));
                a.add(@as(c_int, @intCast(dec_chunks)));
                a.add(@as(c_int, 1));
                try C.launch.launch(attn.f[5], .{
                    .grid = .{ .x = @intCast(x.rows), .y = @intCast(geometry.heads) },
                    .block = .{ .x = 256 },
                }, g.backend.stream, &a);
            }
            // 7. Output gate
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ try view(Pointwise.View, &out_buf), try view(Pointwise.View, &x), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y) });
        }
        fn indexedChunk(g: *Self, scratch: *Scratch, w: Model.Indexed, state: anytype, layer: usize, base_pos: usize, x: Tensor, y: Tensor) !void {
            var problem: cfg.Problem = .{};
            const geometry = try @import("cuda_attention.zig").Geometry.of(g.c, &problem);
            const p: @import("cuda_attention.zig").Call = .{ .rows = x.rows, .start = base_pos, .capacity = state.layout.capacity, .eps = g.c.eps, .gate = false };
            const z = try @import("cuda_attention.zig").sizes(geometry, p);
            const l = state.layout.layers[layer];
            const mark = scratch.used;
            defer scratch.rewind(mark) catch unreachable;
            var buffers: [23]C.DeviceBuffer = undefined;
            var views: [23]Attention.View = undefined;
            for ([_]usize{ 1, 7, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 }) |i| {
                const span = try scratch.take(1, (z.bytes[i] + 3) / 4, .f32);
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = try span.bytes() };
            }
            buffers[0] = x.buffer;
            views[0] = try view(Attention.View, &x);
            buffers[2] = w.qn.buffer;
            buffers[3] = w.kn.buffer;
            buffers[4] = w.iqn.buffer;
            buffers[5] = w.ikn.buffer;
            buffers[6] = g.rope.?;
            for (2..7) |i| views[i] = raw(Attention.View, &buffers[i]);
            const kv = [_]@import("state.zig").State(B).View{ try state.kv(l.key), try state.kv(l.value), try state.kv(l.index), try state.kv(l.pooled) };
            for (kv, [_]usize{ 8, 9, 11, 12 }) |span, i| {
                buffers[i] = span.buffer;
                views[i] = .{ .buffer = &buffers[i], .offset = span.offset, .len = span.len };
            }
            const start: i32 = @intCast(base_pos);
            try g.backend.write(buffers[1], views[1].offset, std.mem.asBytes(&start));
            try g.attention.?.encode(g.backend.stream, geometry, p, views);
            if (g.trace != null) {
                try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
                try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
                try g.note(layer, "self_attn", "query", views[7], x.rows, g.c.heads * 256, .bf16, 0);
                var key = views[8];
                key.offset += base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "key", key, x.rows, g.c.kv_heads * 256, .bf16, 0);
                var value = views[9];
                value.offset += base_pos * g.c.kv_heads * 256 * 2;
                try g.note(layer, "self_attn", "value", value, x.rows, g.c.kv_heads * 256, .bf16, 0);
                try g.note(layer, "self_attn", "index_query", views[10], x.rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
                const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
                for (0..plan.pool_count) |i| {
                    var pooled = views[12];
                    pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
                    try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
                }
                for (0..x.rows) |r| if (plan.complete[r] > 0) {
                    var scores = views[13];
                    scores.offset += r * z.score_stride * 4;
                    try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
                };
                try g.note(layer, "self_attn", "parts_output", views[17], x.rows, g.c.heads * z.chunks * 256, .f32, 0);
                try g.note(layer, "self_attn", "parts_max", views[18], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "parts_denominator", views[19], x.rows, g.c.heads * z.chunks, .f32, 0);
                try g.note(layer, "self_attn", "attention", views[20], x.rows, y.width, .bf16, 0);
            }
            try g.pointwise.?.encode(g.backend.stream, .{ .rows = @intCast(x.rows), .hidden = @intCast(y.width), .streams = 1, .op = .output_gate, .round_mid = g.rounding, .gate_stride = @intCast(x.width), .gate_dim = 256 }, .{ .{ .buffer = views[20].buffer, .offset = views[20].offset, .len = views[20].len }, try view(Pointwise.View, &x), raw(Pointwise.View, &w.qn.buffer), try view(Pointwise.View, &y) });
        }
        pub fn ple(g: *Self, scratch: *Scratch, w: Model.Ple, state: anytype, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
            const l = state.layout.layers[layer];
            const tail = try state.current(l.ple);
            const kept = if (state.prefill_last_only) try state.row(0, l.ple) else try state.rowSpan(l.ple);
            const sums = try scratch.take(h.rows, g.c.streams, .f32);
            const buffers = [_]C.DeviceBuffer{ projections.buffer, h.buffer, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, gated.buffer, normed.buffer, sums.buffer, w.conv, tail.buffer, cin.buffer, kept.buffer };
            var views: [12]Ple.View = undefined;
            for (&views, &buffers) |*v, *b| v.* = raw(Ple.View, b);
            views[0] = try view(Ple.View, &projections);
            views[1] = try view(Ple.View, &h);
            views[5] = try view(Ple.View, &gated);
            views[6] = try view(Ple.View, &normed);
            views[7] = try view(Ple.View, &sums);
            views[10] = try view(Ple.View, &cin);
            views[9] = .{ .buffer = &buffers[9], .offset = tail.offset, .len = tail.len };
            views[11] = .{ .buffer = &buffers[11], .offset = kept.offset, .len = kept.len };
            if (state.prefill_last_only) {
                try g.lexical.?.encodeLast(g.backend, h.rows, views);
            } else {
                try g.lexical.?.encode(g.backend, h.rows, views, state.layout.state_bytes);
            }
        }
    };
}
