// SPDX-License-Identifier: Apache-2.0
//! Standalone Apple Silicon Metal 4 NVFP4 + Per-Tensor FP8 + BF16 engine for
//! unmodified Hugging Face ModelOpt Nemotron-3-Super-120B checkpoints.
//!
//! Zero conversion, zero repacking:
//! - Resolves every dense projection per-tensor as `DenseWeight = { bf16, fp8_tensor, nvfp4 }`
//! - Concatenates BF16 `q_proj|k_proj|v_proj` into `[4608, 4096]` so existing attention/KV works unchanged
//! - Builds zero-copy `Fp4ExpertPtrs` for all 40 LatentMoE layers (`E=512, topk=22, H_lat=1024, I=2688`)
//! - Dispatches certified `metal/kernels/nvfp4_moe.metal` consuming `metal/common/tuning.zig` +
//!   `tuning/apple_m5_max_nvfp4.json` (`shape="nemotron3_super"`) via `MTLFunctionConstantValues`
//! - Runs batched prefill (`chunk=512`) with zero-sync GPU tile building and indirect MMA LatentMoE!

const std = @import("std");
const mtl = @import("metal");
const ckpt = @import("../../core/checkpoint_metal.zig");
const frags = @import("../../core/frags.zig");
const cfg = @import("config.zig");
const wts = @import("weights.zig");
const fwd = @import("forward.zig");
const pre = @import("prefill.zig");
const metal_nvfp4_support = @import("metal_nvfp4_support");
const tuning_loader = metal_nvfp4_support.tuning_loader;
const pso_spec = metal_nvfp4_support.pso_spec;

const Allocator = std.mem.Allocator;
const Buffer = mtl.Buffer;
const Enc = fwd.Enc;
const Tensor = ckpt.Tensor;
const opts_shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

const FP4_COMMON_MSL: []const u8 = metal_nvfp4_support.FP4_COMMON_MSL;
const CODEC_NVFP4_MSL: []const u8 = metal_nvfp4_support.CODEC_NVFP4_MSL;
const ROW_STREAM_SKELETON_MSL: []const u8 = metal_nvfp4_support.ROW_STREAM_SKELETON_MSL;
const NVFP4_MOE_MSL: []const u8 = metal_nvfp4_support.NVFP4_MOE_MSL;
const DENSE_MSL: []const u8 = @embedFile("metal_nvfp4_dense.metal");

pub const MAX_PREFILL_CHUNK: usize = 512;

pub fn prefillChunk() u32 {
    if (std.c.getenv("TF_NEMOTRON_METAL_PREFILL_CHUNK")) |p| {
        const s = std.mem.span(p);
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            if (v >= 32 and v <= MAX_PREFILL_CHUNK) return v;
        } else |_| {}
    }
    return MAX_PREFILL_CHUNK;
}

fn envU32(name: [:0]const u8, default_val: u32) u32 {
    if (std.c.getenv(name)) |p| {
        const s = std.mem.span(p);
        if (std.fmt.parseInt(u32, s, 10)) |v| return v else |_| {}
    }
    return default_val;
}

pub const DenseWeight = union(enum) {
    bf16: struct { w: Buffer, off: usize, n: usize, k: usize },
    fp8_tensor: struct { w: Buffer, off: usize, scale: f32, n: usize, k: usize },
    nvfp4: struct { w: Buffer, w_off: usize, s: Buffer, s_off: usize, scale2: f32, n: usize, k: usize },

    pub fn outputs(self: DenseWeight) usize {
        return switch (self) {
            .bf16 => |x| x.n,
            .fp8_tensor => |x| x.n,
            .nvfp4 => |x| x.n,
        };
    }

    pub fn inputs(self: DenseWeight) usize {
        return switch (self) {
            .bf16 => |x| x.k,
            .fp8_tensor => |x| x.k,
            .nvfp4 => |x| x.k,
        };
    }
};

pub const MambaWeights = struct {
    in_proj: DenseWeight,
    out_proj: DenseWeight,
};

pub const AttentionWeights = struct {
    qkv: DenseWeight, // concatenated [q | k | v] BF16 [4608, 4096]
    o_proj: DenseWeight,
};

pub const MoeWeights = struct {
    gate: Tensor, // BF16 [512, 4096]
    gate_bias: Tensor, // F32 [512]
    fc1_latent: DenseWeight, // [1024, 4096]
    fc2_latent: DenseWeight, // [4096, 1024]
    shared_up: DenseWeight, // [5376, 4096]
    shared_down: DenseWeight, // [4096, 5376]
    expert_ptrs: Buffer, // [E] Fp4ExpertPtrs
    experts: usize,
    expert_width: usize,
};

pub const LayerWeights = union(cfg.Kind) {
    mamba: MambaWeights,
    moe: MoeWeights,
    attention: AttentionWeights,
};

const Fp4ExpertPtrs = pso_spec.Fp4ExpertPtrs;

const DenseArgs = extern struct {
    M: u32,
    N: u32,
    K: u32,
    scale: f32,
    act_relu2: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const RouteArgs = extern struct {
    rows: u32,
    experts: u32,
    topk: u32,
    norm_topk: u32,
    scaling: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

const GroupedArgs = pso_spec.GroupedArgs;
const FusedArgs = pso_spec.FusedArgs;

const TileBuildArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rows: u32,
    tile_bm: u32,
    act_mode: u32,
    pad0: u32 = 0,
    scale_d: f32,
    act_limit: f32,
    act_alpha: f32,
    pad1: f32 = 0.0,
};

const GroupedTile = pso_spec.GroupedTile;

const IND_GU_OFF: usize = 0;
const IND_DN_OFF: usize = 16;
const IND_GARGS_OFF: usize = 64;

pub const State = struct {
    allocator: Allocator,
    c: cfg.Config,
    embed_buf: Buffer,
    embed_off: usize,
    lm_head: DenseWeight,
    layers: [cfg.max_layers]LayerWeights = undefined,
    shard_ids: []mtl.objc.Id,

    // Tuned decode pipelines from metal/kernels/nvfp4_moe.metal
    dec_gu: tuning_loader.SpecializedTable,
    dec_dc: tuning_loader.SpecializedTable,
    // Prefill & grouped MoE pipelines
    pf_nax_gu: mtl.Pipeline,
    pf_nax_dn: mtl.Pipeline,
    pf_grp_gu: mtl.Pipeline,
    pf_grp_dn: mtl.Pipeline,
    pf_combine: mtl.Pipeline,
    // Dense & router pipelines from metal_nvfp4_dense.metal
    embed_pipe: mtl.Pipeline,
    bf16_gemv_r4: mtl.Pipeline,
    bf16_gemv_r2: mtl.Pipeline,
    bf16_gemv_m8: mtl.Pipeline,
    bf16_gemm_nax: mtl.Pipeline,
    bf16_gemm_f32_nax: mtl.Pipeline,
    fp8_gemv_r4: mtl.Pipeline,
    fp8_gemv_m8: mtl.Pipeline,
    fp8_gemm_nax: mtl.Pipeline,
    nvfp4_dense_gemv: mtl.Pipeline,
    nvfp4_dense_gemv_m4: mtl.Pipeline,
    nvfp4_dense_gemm: mtl.Pipeline,
    router_f32_gemv: mtl.Pipeline,
    router_f32_gemv_m8: mtl.Pipeline,
    route_topk: mtl.Pipeline,
    build_tiles: mtl.Pipeline,

    // Scratch buffers owned by Weights.owned (automatically resident!)
    router_f32: Buffer,
    pf_tiles: Buffer,
    pf_slots: Buffer,
    pf_ind: Buffer,
    pf_x_lat: Buffer,
    pf_eout: Buffer,
    pf_y_lat: Buffer,

    mma_min_rows: u32,
    tuning_loaded: bool,

    pub fn load(
        allocator: Allocator,
        device: mtl.Device,
        ck: *const ckpt.Checkpoint,
        c: cfg.Config,
        w: *wts.Weights,
    ) !*State {
        if (c.experts > 512 or c.top_k > 32 or c.latent == 0) return error.UnsupportedShapes;
        const self = try allocator.create(State);
        errdefer allocator.destroy(self);

        // 1. Collect shard IDs for useResources (zero-copy GPU pointer table safety)
        const shard_ids = try allocator.alloc(mtl.objc.Id, ck.shards.items.len);
        errdefer allocator.free(shard_ids);
        for (ck.shards.items, 0..) |sh, idx| shard_ids[idx] = sh.buffer.id;

        // 2. Load tuning table (respects HYBRIDAFD_TUNING_JSON, auto-discovers tuning/apple_m5_max_nvfp4.json)
        const shape_query: tuning_loader.ShapeQuery = .{
            .kernel_variant = "narrow",
            .has_gate = false,
            .exact_k = @intCast(c.latent),
            .inter = @intCast(c.expert_width),
            .topk = @intCast(c.top_k),
        };
        const tuning = tuning_loader.TuningConfig.loadEx(allocator, null, "nvfp4", "nemotron3_super", shape_query);
        try pso_spec.validateTuningBuckets(
            .nvfp4,
            .narrow,
            .ptrs_dec,
            .relu2,
            false,
            @intCast(c.latent),
            @intCast(c.expert_width),
            @intCast(c.top_k),
            tuning,
        );
        std.log.info(
            "nemotron-nvfp4: tuning loaded={} path={s} chip={s} shape={s} sha256={s} gu_buckets={d} dc_buckets={d}",
            .{ tuning.loaded, tuning.sourcePath(), tuning.tableChipSlug(), tuning.matchedShape(), tuning.sha256Hex(), tuning.gu_len, tuning.dc_len },
        );

        // 3. Compile metal/kernels/nvfp4_moe.metal (with inlined headers) and metal_nvfp4_dense.metal (with nax.h)
        const inc_entries = [_]pso_spec.IncludeEntry{
            .{ .name = "fp4_common.metal", .content = FP4_COMMON_MSL },
            .{ .name = "row_stream_moe_skeleton.metal", .content = ROW_STREAM_SKELETON_MSL },
            .{ .name = "codecs/nvfp4.metal", .content = CODEC_NVFP4_MSL },
        };
        const moe_src = try pso_spec.expandMslIncludes(allocator, NVFP4_MOE_MSL, &inc_entries);
        defer allocator.free(moe_src);
        const moe_lib = try mtl.Library.fromSource(device, moe_src, mtl.CompileOptions.mlx());
        defer moe_lib.deinit();

        const dense_src = try frags.source(device, allocator, DENSE_MSL);
        defer allocator.free(dense_src);
        const dense_lib = try mtl.Library.fromSource(device, dense_src, mtl.CompileOptions.mlx());
        defer dense_lib.deinit();

        var dec_gu = try tuning_loader.SpecializedTable.initWithConsts(device, moe_lib, "nvfp4_up_relu2_narrow_dec", &tuning, false, null, null);
        errdefer dec_gu.deinit();
        var dec_dc = try tuning_loader.SpecializedTable.initWithConsts(device, moe_lib, "nvfp4_down_combine_ptrs_dec", &tuning, true, null, null);
        errdefer dec_dc.deinit();

        const pf_nax_gu = try mtl.Pipeline.init(device, dense_lib, "nvfp4_up_relu2_nax_prefill", false);
        errdefer pf_nax_gu.deinit();
        const pf_nax_dn = try mtl.Pipeline.init(device, dense_lib, "nvfp4_down_proj_nax_prefill", false);
        errdefer pf_nax_dn.deinit();
        const pf_grp_gu = try mtl.Pipeline.init(device, moe_lib, "nvfp4_gate_up_glu_ptrs_grouped", false);
        errdefer pf_grp_gu.deinit();
        const pf_grp_dn = try mtl.Pipeline.init(device, moe_lib, "nvfp4_down_proj_ptrs_grouped", false);
        errdefer pf_grp_dn.deinit();
        const pf_combine = try mtl.Pipeline.init(device, moe_lib, "fp4_weighted_combine", false);
        errdefer pf_combine.deinit();

        const embed_pipe = try mtl.Pipeline.init(device, dense_lib, "nvfp4_embed_bf16", false);
        errdefer embed_pipe.deinit();
        const bf16_gemv_r4 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_bf16_gemv_r4", false);
        errdefer bf16_gemv_r4.deinit();
        const bf16_gemv_r2 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_bf16_gemv_r2", false);
        errdefer bf16_gemv_r2.deinit();
        const bf16_gemv_m8 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_bf16_gemv_m8", false);
        errdefer bf16_gemv_m8.deinit();
        const bf16_gemm_nax = try mtl.Pipeline.init(device, dense_lib, "nvfp4_bf16_gemm_nax", false);
        errdefer bf16_gemm_nax.deinit();
        const bf16_gemm_f32_nax = try mtl.Pipeline.init(device, dense_lib, "nvfp4_bf16_gemm_f32_nax", false);
        errdefer bf16_gemm_f32_nax.deinit();
        const fp8_gemv_r4 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_fp8_gemv_r4", false);
        errdefer fp8_gemv_r4.deinit();
        const fp8_gemv_m8 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_fp8_gemv_m8", false);
        errdefer fp8_gemv_m8.deinit();
        const fp8_gemm_nax = try mtl.Pipeline.init(device, dense_lib, "nvfp4_fp8_gemm_nax", false);
        errdefer fp8_gemm_nax.deinit();
        const nvfp4_dense_gemv = try mtl.Pipeline.init(device, dense_lib, "nvfp4_dense_gemv", false);
        errdefer nvfp4_dense_gemv.deinit();
        const nvfp4_dense_gemv_m4 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_dense_gemv_m4", false);
        errdefer nvfp4_dense_gemv_m4.deinit();
        const nvfp4_dense_gemm = try mtl.Pipeline.init(device, dense_lib, "nvfp4_dense_gemm_mma", false);
        errdefer nvfp4_dense_gemm.deinit();
        const router_f32_gemv = try mtl.Pipeline.init(device, dense_lib, "nvfp4_router_bf16_f32", false);
        errdefer router_f32_gemv.deinit();
        const router_f32_gemv_m8 = try mtl.Pipeline.init(device, dense_lib, "nvfp4_router_bf16_f32_m8", false);
        errdefer router_f32_gemv_m8.deinit();
        const route_topk = try mtl.Pipeline.init(device, dense_lib, "nvfp4_route_topk_f32", false);
        errdefer route_topk.deinit();
        const build_tiles = try mtl.Pipeline.init(device, dense_lib, "nvfp4_build_tiles_indirect", false);
        errdefer build_tiles.deinit();

        // 4. Load embeddings & lm_head
        const emb_t = try ck.get("backbone.embeddings.weight");
        if (emb_t.dtype != .bf16 or emb_t.rank != 2 or emb_t.shape[0] != c.vocab or emb_t.shape[1] != c.hidden) {
            return error.UnexpectedTensor;
        }
        const lm_head = try loadDense(allocator, device, ck, w, "lm_head", c.vocab, c.hidden);

        // 5. Load all 88 backbone layers
        var layers_arr: [cfg.max_layers]LayerWeights = undefined;
        var counts = struct { bf16: usize = 0, fp8: usize = 0, nvfp4: usize = 0, experts: usize = 0 }{};
        var name_buf: [192]u8 = undefined;

        for (0..c.layers) |i| {
            switch (c.kinds[i]) {
                .mamba => {
                    const in_p = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.in_proj", .{i}, c.projDim(), c.hidden);
                    const out_p = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.out_proj", .{i}, c.hidden, c.inner());
                    countDense(&counts, in_p);
                    countDense(&counts, out_p);
                    layers_arr[i] = .{ .mamba = .{ .in_proj = in_p, .out_proj = out_p } };
                },
                .attention => {
                    const qkv = try loadConcatQkv(allocator, device, ck, w, i, c);
                    const o_p = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.o_proj", .{i}, c.hidden, c.heads * c.head_dim);
                    countDense(&counts, qkv);
                    countDense(&counts, o_p);
                    layers_arr[i] = .{ .attention = .{ .qkv = qkv, .o_proj = o_p } };
                },
                .moe => {
                    const E = c.experts;
                    const W_e = c.expert_width;
                    const gate = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.gate.weight", .{i}));
                    if (gate.dtype != .bf16 or gate.rank != 2 or gate.shape[0] != E or gate.shape[1] != c.hidden) return error.UnexpectedTensor;
                    const gate_bias = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.gate.e_score_correction_bias", .{i}));
                    if (gate_bias.dtype != .f32 or gate_bias.rank != 1 or gate_bias.shape[0] != E) return error.UnexpectedTensor;

                    const fc1_lat = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.fc1_latent_proj", .{i}, c.latent, c.hidden);
                    const fc2_lat = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.fc2_latent_proj", .{i}, c.hidden, c.latent);
                    const sh_up = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.shared_experts.up_proj", .{i}, c.shared_width, c.hidden);
                    const sh_dn = try loadDenseFmt(allocator, device, ck, w, "backbone.layers.{d}.mixer.shared_experts.down_proj", .{i}, c.hidden, c.shared_width);
                    countDense(&counts, fc1_lat);
                    countDense(&counts, fc2_lat);
                    countDense(&counts, sh_up);
                    countDense(&counts, sh_dn);

                    const ptrs_buf = try ownBuf(allocator, device, w, E * @sizeOf(Fp4ExpertPtrs));
                    const ptrs = ptrs_buf.slice(Fp4ExpertPtrs, E);
                    for (0..E) |e_idx| {
                        const up_w = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.up_proj.weight", .{ i, e_idx }));
                        const up_s = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.up_proj.weight_scale", .{ i, e_idx }));
                        const up_s2 = try scalarF32(ck, try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.up_proj.weight_scale_2", .{ i, e_idx }));
                        const dn_w = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.down_proj.weight", .{ i, e_idx }));
                        const dn_s = try ck.get(try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.down_proj.weight_scale", .{ i, e_idx }));
                        const dn_s2 = try scalarF32(ck, try std.fmt.bufPrint(&name_buf, "backbone.layers.{d}.mixer.experts.{d}.down_proj.weight_scale_2", .{ i, e_idx }));

                        if (up_w.dtype != .u8 or up_w.rank != 2 or up_w.shape[0] != W_e or up_w.shape[1] != c.latent / 2) return error.UnexpectedTensor;
                        if (up_s.dtype != .f8_e4m3 or up_s.rank != 2 or up_s.shape[0] != W_e or up_s.shape[1] != c.latent / 16) return error.UnexpectedTensor;
                        if (dn_w.dtype != .u8 or dn_w.rank != 2 or dn_w.shape[0] != c.latent or dn_w.shape[1] != W_e / 2) return error.UnexpectedTensor;
                        if (dn_s.dtype != .f8_e4m3 or dn_s.rank != 2 or dn_s.shape[0] != c.latent or dn_s.shape[1] != W_e / 16) return error.UnexpectedTensor;
                        // nvfp4_moe.metal reads uint2 (8B) from weights and uchar2 (2B) from scales
                        if (!pso_spec.checkExpertPtrAlignment(.nvfp4, up_w.offset, up_s.offset) or
                            !pso_spec.checkExpertPtrAlignment(.nvfp4, dn_w.offset, dn_s.offset))
                        {
                            return error.MisalignedExpertTensor;
                        }
                        ptrs[e_idx] = .{
                            .wg = 0,
                            .sg = 0,
                            .wu = up_w.buffer.gpuAddress() + up_w.offset,
                            .su = up_s.buffer.gpuAddress() + up_s.offset,
                            .wd = dn_w.buffer.gpuAddress() + dn_w.offset,
                            .sd = dn_s.buffer.gpuAddress() + dn_s.offset,
                            .s2_g = 0.0,
                            .s2_u = up_s2,
                            .s2_d = dn_s2,
                        };
                    }
                    counts.experts += E;
                    layers_arr[i] = .{ .moe = .{
                        .gate = gate,
                        .gate_bias = gate_bias,
                        .fc1_latent = fc1_lat,
                        .fc2_latent = fc2_lat,
                        .shared_up = sh_up,
                        .shared_down = sh_dn,
                        .expert_ptrs = ptrs_buf,
                        .experts = E,
                        .expert_width = W_e,
                    } };
                },
            }
        }

        // 6. Allocate scratch buffers owned by Weights (resident via residency.hold)
        const max_rows = MAX_PREFILL_CHUNK;
        const max_pairs = max_rows * c.top_k;
        const router_f32 = try ownBuf(allocator, device, w, max_rows * c.experts * @sizeOf(f32));
        const pf_tiles = try ownBuf(allocator, device, w, (max_pairs + c.experts) * @sizeOf(GroupedTile));
        const pf_slots = try ownBuf(allocator, device, w, max_pairs * @sizeOf(u32));
        const pf_ind = try ownBuf(allocator, device, w, 256);
        const pf_x_lat = try ownBuf(allocator, device, w, max_rows * c.latent * 2);
        const pf_eout = try ownBuf(allocator, device, w, max_pairs * c.latent * 2);
        const pf_y_lat = try ownBuf(allocator, device, w, max_rows * c.latent * 2);

        std.log.info(
            "nemotron-nvfp4: loaded {d} layers (dense: bf16={d} fp8={d} nvfp4={d}; routed_nvfp4_experts={d}; prefill_chunk={d})",
            .{ c.layers, counts.bf16, counts.fp8, counts.nvfp4, counts.experts, prefillChunk() },
        );

        self.* = .{
            .allocator = allocator,
            .c = c,
            .embed_buf = emb_t.buffer,
            .embed_off = emb_t.offset,
            .lm_head = lm_head,
            .layers = layers_arr,
            .shard_ids = shard_ids,
            .dec_gu = dec_gu,
            .dec_dc = dec_dc,
            .pf_nax_gu = pf_nax_gu,
            .pf_nax_dn = pf_nax_dn,
            .pf_grp_gu = pf_grp_gu,
            .pf_grp_dn = pf_grp_dn,
            .pf_combine = pf_combine,
            .embed_pipe = embed_pipe,
            .bf16_gemv_r4 = bf16_gemv_r4,
            .bf16_gemv_r2 = bf16_gemv_r2,
            .bf16_gemv_m8 = bf16_gemv_m8,
            .bf16_gemm_nax = bf16_gemm_nax,
            .bf16_gemm_f32_nax = bf16_gemm_f32_nax,
            .fp8_gemv_r4 = fp8_gemv_r4,
            .fp8_gemv_m8 = fp8_gemv_m8,
            .fp8_gemm_nax = fp8_gemm_nax,
            .nvfp4_dense_gemv = nvfp4_dense_gemv,
            .nvfp4_dense_gemv_m4 = nvfp4_dense_gemv_m4,
            .nvfp4_dense_gemm = nvfp4_dense_gemm,
            .router_f32_gemv = router_f32_gemv,
            .router_f32_gemv_m8 = router_f32_gemv_m8,
            .route_topk = route_topk,
            .build_tiles = build_tiles,
            .router_f32 = router_f32,
            .pf_tiles = pf_tiles,
            .pf_slots = pf_slots,
            .pf_ind = pf_ind,
            .pf_x_lat = pf_x_lat,
            .pf_eout = pf_eout,
            .pf_y_lat = pf_y_lat,
            .mma_min_rows = envU32("TF_NEMOTRON_METAL_MMA_MIN_ROWS", 32),
            .tuning_loaded = tuning.loaded,
        };
        return self;
    }

    pub fn deinit(self: *State) void {
        self.build_tiles.deinit();
        self.route_topk.deinit();
        self.router_f32_gemv_m8.deinit();
        self.router_f32_gemv.deinit();
        self.nvfp4_dense_gemm.deinit();
        self.nvfp4_dense_gemv_m4.deinit();
        self.nvfp4_dense_gemv.deinit();
        self.fp8_gemm_nax.deinit();
        self.fp8_gemv_m8.deinit();
        self.fp8_gemv_r4.deinit();
        self.bf16_gemm_f32_nax.deinit();
        self.bf16_gemm_nax.deinit();
        self.bf16_gemv_m8.deinit();
        self.bf16_gemv_r2.deinit();
        self.bf16_gemv_r4.deinit();
        self.embed_pipe.deinit();
        self.pf_combine.deinit();
        self.pf_grp_dn.deinit();
        self.pf_grp_gu.deinit();
        self.pf_nax_dn.deinit();
        self.pf_nax_gu.deinit();
        self.dec_dc.deinit();
        self.dec_gu.deinit();
        self.allocator.free(self.shard_ids);
        self.allocator.destroy(self);
    }

    // ------------------------------------------------------------------------
    // Core Compute Primitives (Zero CPU-GPU Syncs)
    // ------------------------------------------------------------------------

    fn runGroups(e: *Enc, gx: usize, gy: usize, gz: usize, tx: usize, ty: usize, tz: usize) void {
        e.run(.{ gx * tx, gy * ty, gz * tz }, .{ tx, ty, tz });
    }

    pub fn embed(self: *const State, e: *Enc, rows: usize, ids: Buffer, ids_off: usize, out: Buffer) void {
        const d4 = self.c.hidden / 4;
        e.pipe(self.embed_pipe);
        e.buf(ids, ids_off, 0);
        e.buf(self.embed_buf, self.embed_off, 1);
        e.buf(out, 0, 2);
        e.bytes([2]u32{ @intCast(self.c.hidden), @intCast(rows) }, 3);
        e.run(.{ d4, rows, 1 }, .{ 256, 1, 1 });
    }

    pub fn dense(self: *const State, e: *Enc, dw: DenseWeight, x: Buffer, x_off: usize, y: Buffer, y_off: usize, rows: usize, relu2: bool) void {
        const act_flag: u32 = @intFromBool(relu2);
        switch (dw) {
            .bf16 => |b| {
                const args: DenseArgs = .{
                    .M = @intCast(rows),
                    .N = @intCast(b.n),
                    .K = @intCast(b.k),
                    .scale = 1.0,
                    .act_relu2 = act_flag,
                };
                if (rows > 16) {
                    e.pipe(self.bf16_gemm_nax);
                    e.buf(x, x_off, 0);
                    e.buf(b.w, b.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    // gx = M tiles, gy = N tiles -> all M tiles share W in L2!
                    runGroups(e, (rows + 63) / 64, (b.n + 127) / 128, 1, 256, 1, 1);
                } else if (rows > 1) {
                    e.pipe(self.bf16_gemv_m8);
                    e.buf(x, x_off, 0);
                    e.buf(b.w, b.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (b.n + 3) / 4, (rows + 7) / 8, 1, 128, 1, 1);
                } else if (b.n <= 1024) {
                    e.pipe(self.bf16_gemv_r2);
                    e.buf(x, x_off, 0);
                    e.buf(b.w, b.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (b.n + 7) / 8, 1, 1, 128, 1, 1);
                } else {
                    e.pipe(self.bf16_gemv_r4);
                    e.buf(x, x_off, 0);
                    e.buf(b.w, b.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (b.n + 15) / 16, 1, 1, 128, 1, 1);
                }
            },
            .fp8_tensor => |fp| {
                const args: DenseArgs = .{
                    .M = @intCast(rows),
                    .N = @intCast(fp.n),
                    .K = @intCast(fp.k),
                    .scale = fp.scale * 256.0,
                    .act_relu2 = act_flag,
                };
                if (rows > 16) {
                    e.pipe(self.fp8_gemm_nax);
                    e.buf(x, x_off, 0);
                    e.buf(fp.w, fp.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (rows + 63) / 64, (fp.n + 127) / 128, 1, 256, 1, 1);
                } else if (rows > 1) {
                    e.pipe(self.fp8_gemv_m8);
                    e.buf(x, x_off, 0);
                    e.buf(fp.w, fp.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (fp.n + 3) / 4, (rows + 7) / 8, 1, 128, 1, 1);
                } else {
                    e.pipe(self.fp8_gemv_r4);
                    e.buf(x, x_off, 0);
                    e.buf(fp.w, fp.off, 1);
                    e.buf(y, y_off, 2);
                    e.bytes(args, 3);
                    runGroups(e, (fp.n + 15) / 16, 1, 1, 128, 1, 1);
                }
            },
            .nvfp4 => |nv| {
                const args: DenseArgs = .{
                    .M = @intCast(rows),
                    .N = @intCast(nv.n),
                    .K = @intCast(nv.k),
                    .scale = nv.scale2,
                    .act_relu2 = act_flag,
                };
                if (rows > 16) {
                    e.pipe(self.nvfp4_dense_gemm);
                    e.buf(x, x_off, 0);
                    e.buf(nv.w, nv.w_off, 1);
                    e.buf(nv.s, nv.s_off, 2);
                    e.buf(y, y_off, 3);
                    e.bytes(args, 4);
                    runGroups(e, (nv.n + 31) / 32, (rows + 31) / 32, 1, 128, 1, 1);
                } else if (rows > 1) {
                    e.pipe(self.nvfp4_dense_gemv_m4);
                    e.buf(x, x_off, 0);
                    e.buf(nv.w, nv.w_off, 1);
                    e.buf(nv.s, nv.s_off, 2);
                    e.buf(y, y_off, 3);
                    e.bytes(args, 4);
                    runGroups(e, (nv.n + 7) / 8, (rows + 3) / 4, 1, 128, 1, 1);
                } else {
                    e.pipe(self.nvfp4_dense_gemv);
                    e.buf(x, x_off, 0);
                    e.buf(nv.w, nv.w_off, 1);
                    e.buf(nv.s, nv.s_off, 2);
                    e.buf(y, y_off, 3);
                    e.bytes(args, 4);
                    runGroups(e, (nv.n + 7) / 8, 1, 1, 128, 1, 1);
                }
            },
        }
    }

    pub fn denseHead(self: *const State, e: *Enc, x: Buffer, x_off: usize, logits: Buffer, rows: usize) void {
        self.dense(e, self.lm_head, x, x_off, logits, 0, rows, false);
    }

    pub fn mambaIn(self: *const State, e: *Enc, layer_idx: usize, x: Buffer, out: Buffer, rows: usize) void {
        self.dense(e, self.layers[layer_idx].mamba.in_proj, x, 0, out, 0, rows, false);
    }

    pub fn mambaOut(self: *const State, e: *Enc, layer_idx: usize, x: Buffer, out: Buffer, rows: usize) void {
        self.dense(e, self.layers[layer_idx].mamba.out_proj, x, 0, out, 0, rows, false);
    }

    pub fn attnQkv(self: *const State, e: *Enc, layer_idx: usize, x: Buffer, out: Buffer, rows: usize) void {
        self.dense(e, self.layers[layer_idx].attention.qkv, x, 0, out, 0, rows, false);
    }

    pub fn attnOut(self: *const State, e: *Enc, layer_idx: usize, x: Buffer, out: Buffer, rows: usize) void {
        self.dense(e, self.layers[layer_idx].attention.o_proj, x, 0, out, 0, rows, false);
    }

    fn routerLogits(self: *const State, e: *Enc, m: MoeWeights, x: Buffer, rows: usize) void {
        const dargs: DenseArgs = .{
            .M = @intCast(rows),
            .N = @intCast(m.experts),
            .K = @intCast(self.c.hidden),
            .scale = 1.0,
            .act_relu2 = 0,
        };
        if (rows > 16) {
            e.pipe(self.bf16_gemm_f32_nax);
            e.buf(x, 0, 0);
            e.buf(m.gate.buffer, m.gate.offset, 1);
            e.buf(self.router_f32, 0, 2);
            e.bytes(dargs, 3);
            runGroups(e, (rows + 63) / 64, (m.experts + 127) / 128, 1, 256, 1, 1);
        } else if (rows > 1) {
            e.pipe(self.router_f32_gemv_m8);
            e.buf(x, 0, 0);
            e.buf(m.gate.buffer, m.gate.offset, 1);
            e.buf(self.router_f32, 0, 2);
            e.bytes(dargs, 3);
            runGroups(e, (m.experts + 3) / 4, (rows + 7) / 8, 1, 128, 1, 1);
        } else {
            e.pipe(self.router_f32_gemv);
            e.buf(x, 0, 0);
            e.buf(m.gate.buffer, m.gate.offset, 1);
            e.buf(self.router_f32, 0, 2);
            e.bytes(dargs, 3);
            runGroups(e, (m.experts + 3) / 4, 1, 1, 128, 1, 1);
        }
    }

    fn routeTopk(self: *const State, e: *Enc, m: MoeWeights, ids_out: Buffer, wt_out: Buffer, rows: usize) void {
        const rargs: RouteArgs = .{
            .rows = @intCast(rows),
            .experts = @intCast(m.experts),
            .topk = @intCast(self.c.top_k),
            .norm_topk = @intFromBool(self.c.norm_topk),
            .scaling = self.c.routed_scaling,
        };
        e.pipe(self.route_topk);
        e.buf(self.router_f32, 0, 0);
        e.buf(m.gate_bias.buffer, m.gate_bias.offset, 1);
        e.buf(ids_out, 0, 2);
        e.buf(wt_out, 0, 3);
        e.bytes(rargs, 4);
        runGroups(e, rows, 1, 1, 32, 1, 1);
    }

    fn routedIndirect(
        self: *const State,
        e: *Enc,
        m: MoeWeights,
        x_lat: Buffer,
        ids: Buffer,
        wts_buf: Buffer,
        act_buf: Buffer,
        eout_buf: Buffer,
        y_lat_out: Buffer,
        rows: usize,
        use_nax: bool,
    ) void {
        const tile_bm: u32 = if (use_nax) 32 else 8;
        const tb: TileBuildArgs = .{
            .hidden = @intCast(self.c.latent),
            .inter = @intCast(m.expert_width),
            .experts = @intCast(m.experts),
            .topk = @intCast(self.c.top_k),
            .rows = @intCast(rows),
            .tile_bm = tile_bm,
            .act_mode = 3, // ReLU^2, no gate
            .scale_d = 1.0, // wts_buf already includes routed_scaling
            .act_limit = 0.0,
            .act_alpha = 0.0,
        };
        e.pipe(self.build_tiles);
        e.buf(ids, 0, 0);
        e.buf(self.pf_tiles, 0, 1);
        e.buf(self.pf_slots, 0, 2);
        e.buf(self.pf_ind, IND_GU_OFF, 3);
        e.buf(self.pf_ind, IND_DN_OFF, 4);
        e.buf(self.pf_ind, IND_GARGS_OFF, 5);
        e.bytes(tb, 6);
        runGroups(e, 1, 1, 1, 256, 1, 1);

        // Indirect up_proj + ReLU^2
        e.pipe(if (use_nax) self.pf_nax_gu else self.pf_grp_gu);
        e.buf(x_lat, 0, 0);
        e.buf(m.expert_ptrs, 0, 1);
        e.buf(self.pf_tiles, 0, 2);
        e.buf(self.pf_slots, 0, 3);
        e.buf(act_buf, 0, 4);
        e.buf(self.pf_ind, IND_GARGS_OFF, 5);
        e.runIndirect(self.pf_ind, IND_GU_OFF, .{ 128, 1, 1 });

        // Indirect down_proj
        e.pipe(if (use_nax) self.pf_nax_dn else self.pf_grp_dn);
        e.buf(act_buf, 0, 0);
        e.buf(m.expert_ptrs, 0, 1);
        e.buf(self.pf_tiles, 0, 2);
        e.buf(self.pf_slots, 0, 3);
        e.buf(eout_buf, 0, 4);
        e.buf(self.pf_ind, IND_GARGS_OFF, 5);
        e.runIndirect(self.pf_ind, IND_DN_OFF, .{ 128, 1, 1 });

        // Exact weighted top-k combine
        const fargs: FusedArgs = .{
            .hidden = @intCast(self.c.latent),
            .inter = @intCast(m.expert_width),
            .e_start = 0,
            .e_count = @intCast(m.experts),
            .topk = @intCast(self.c.top_k),
            .n_rows = @intCast(rows),
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = 1.0,
        };
        const comb_l = pso_spec.weightedCombineLaunch(@intCast(self.c.latent), @intCast(rows));
        e.pipe(self.pf_combine);
        e.buf(eout_buf, 0, 0);
        e.buf(ids, 0, 1);
        e.buf(wts_buf, 0, 2);
        e.buf(y_lat_out, 0, 3);
        e.bytes(fargs, 4);
        runGroups(e, comb_l.grid_x, comb_l.grid_y, 1, comb_l.tg_threads, 1, 1);
    }

    /// Decode / verify LatentMoE block (`rows <= 128`) + fused add_norm_moe_xs_bolt.
    pub fn decodeMoe(self: *const State, f: fwd.Forward, e: *Enc, layer_idx: usize, next: anytype, rows: usize, eps: f32) void {
        const c = self.c;
        const s = f.s;
        const m = self.layers[layer_idx].moe;
        e.e.useResources(self.shard_ids, mtl.ResourceUsage.read);

        // 1. Router logits, shared_up, and fc1_latent all read only s.x -> overlap concurrently!
        self.routerLogits(e, m, s.x, rows);
        e.alongside();
        self.dense(e, m.shared_up, s.x, 0, s.sh_act, 0, rows, true);
        e.alongside();
        self.dense(e, m.fc1_latent, s.x, 0, s.x_lat.?, 0, rows, false);

        // 2. Top-k routing + shared_down (disjoint inputs/outputs -> overlap concurrently!)
        self.routeTopk(e, m, s.idx, s.wt, rows);
        e.alongside();
        self.dense(e, m.shared_down, s.sh_act, 0, s.sh, 0, rows, false);

        // 3. Routed NVFP4 experts in latent space (tuned narrow decode for rows <= 16; indirect NAX/grouped above)
        if (rows <= 16) {
            const npairs: u32 = @intCast(rows * c.top_k);
            const gu = self.dec_gu.select(@intCast(rows));
            const dc = self.dec_dc.select(@intCast(rows));
            const gu_l = pso_spec.gateUpDecodeLaunch(.nvfp4, gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, @intCast(m.expert_width), npairs);
            const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, @intCast(c.latent), @intCast(c.top_k), @intCast(rows));
            const gargs: GroupedArgs = .{
                .hidden = @intCast(c.latent),
                .inter = @intCast(m.expert_width),
                .e_start = 0,
                .e_count = @intCast(m.experts),
                .topk = @intCast(c.top_k),
                .n_rows = @intCast(rows),
                .n_tiles = 0,
                .act_mode = @backingInt(pso_spec.ActMode.relu2),
                .scale_g = 1.0,
                .scale_u = 1.0,
                .scale_d = 1.0, // s.wt already scaled by routed_scaling
                .act_limit = 0.0,
                .act_alpha = 0.0,
            };

            e.pipe(gu.pipe);
            e.buf(s.x_lat.?, 0, 0);
            e.buf(m.expert_ptrs, 0, 1);
            e.buf(s.idx, 0, 2);
            e.buf(s.act, 0, 3);
            e.bytes(gargs, 4);
            if (gu_l.tg_mem_bytes > 0) e.e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
            runGroups(e, gu_l.grid_x, gu_l.grid_y, 1, gu_l.tg_threads, 1, 1);

            e.pipe(dc.pipe);
            e.buf(s.act, 0, 0);
            e.buf(m.expert_ptrs, 0, 1);
            e.buf(s.idx, 0, 2);
            e.buf(s.wt, 0, 3);
            e.buf(s.x_lat.?, 0, 4); // reuse x_lat for combined output (up already finished reading it)
            e.bytes(gargs, 5);
            if (dc_l.tg_mem_bytes > 0) e.e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
            runGroups(e, dc_l.grid_x, dc_l.grid_y, 1, dc_l.tg_threads, 1, 1);
        } else {
            const use_nax = rows >= self.mma_min_rows;
            self.routedIndirect(e, m, s.x_lat.?, s.idx, s.wt, s.act, s.ey_lat.?, s.x_lat.?, rows, use_nax);
        }

        // 4. fc2_latent: latent -> hidden
        self.dense(e, m.fc2_latent, s.x_lat.?, 0, s.delta, 0, rows, false);

        // 5. Fused residual + shared add + next RMS norm (exact Bolt 4096-hidden kernel)
        e.pipe(f.k.get("add_norm_moe_xs_bolt"));
        e.buf(s.h, 0, 0);
        e.buf(s.delta, 0, 1);
        e.buf(s.ones.?, 0, 2);
        e.buf(s.sh, 0, 3);
        e.buf(next.buffer, next.offset, 4);
        e.bytes(eps, 5);
        e.bytes(fwd.Forward.mdims(rows), 6);
        e.buf(s.h, 0, 7);
        e.buf(s.x, 0, 8);
        e.buf(s.xs, 0, 9);
        e.run(.{ 512 * fwd.Forward.mp(rows), 1, 1 }, .{ 512, 1, 1 });
    }

    /// Batched prefill LatentMoE block (`rows = 17..512`) into `x.p.s.out`.
    pub fn prefillMoe(self: *const State, x: pre.Chunk, layer_idx: usize) void {
        const c = self.c;
        const s = &x.p.s;
        const e = x.e;
        const L = x.rows;
        const m = self.layers[layer_idx].moe;
        e.e.useResources(self.shard_ids, mtl.ResourceUsage.read);

        // 1. Router logits (NAX), fc1_latent (NAX), and shared_up (NAX) all read only s.x -> overlap!
        self.routerLogits(e, m, s.x, L);
        e.alongside();
        self.dense(e, m.fc1_latent, s.x, 0, self.pf_x_lat, 0, L, false);
        e.alongside();
        self.dense(e, m.shared_up, s.x, 0, s.up, 0, L, true);

        // 2. Top-k routing + shared_down (disjoint inputs/outputs -> overlap!)
        self.routeTopk(e, m, s.ids, s.wt, L);
        e.alongside();
        self.dense(e, m.shared_down, s.up, 0, s.sh, 0, L, false);

        // 3. Zero-sync indirect M5 NAX (or BM=8 grouped for small L) routed experts
        const use_nax = L >= self.mma_min_rows;
        self.routedIndirect(e, m, self.pf_x_lat, s.ids, s.wt, s.y1, self.pf_eout, self.pf_y_lat, L, use_nax);

        // 4. fc2_latent: latent -> hidden (into s.out)
        self.dense(e, m.fc2_latent, self.pf_y_lat, 0, s.out, 0, L, false);

        // 5. s.out += s.sh
        x.add(s.out, s.sh, L * c.hidden, s.out);
    }
};

// ============================================================================
// Loading & Include-Expansion Helpers
// ============================================================================

fn ownBuf(allocator: Allocator, device: mtl.Device, w: *wts.Weights, bytes: usize) !Buffer {
    const b = try device.buffer(@max(bytes, 16), opts_shared);
    errdefer b.deinit();
    try w.owned.append(allocator, b);
    return b;
}

fn scalarF32(ck: *const ckpt.Checkpoint, name: []const u8) !f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes != 4) return error.UnexpectedTensor;
    const raw = (t.buffer.contents() + t.offset)[0..4];
    return @bitCast(std.mem.readInt(u32, raw, .little));
}

fn loadDenseFmt(
    allocator: Allocator,
    device: mtl.Device,
    ck: *const ckpt.Checkpoint,
    w: *wts.Weights,
    comptime fmt: []const u8,
    args: anytype,
    n: usize,
    k: usize,
) !DenseWeight {
    var buf: [192]u8 = undefined;
    const base = try std.fmt.bufPrint(&buf, fmt, args);
    return loadDense(allocator, device, ck, w, base, n, k);
}

fn loadDense(
    allocator: Allocator,
    device: mtl.Device,
    ck: *const ckpt.Checkpoint,
    w: *wts.Weights,
    base: []const u8,
    n: usize,
    k: usize,
) !DenseWeight {
    _ = allocator;
    _ = device;
    _ = w;
    var buf: [224]u8 = undefined;
    const wt = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
    if (wt.rank != 2) return error.UnexpectedTensor;
    switch (wt.dtype) {
        .bf16 => {
            if (wt.shape[0] != n or wt.shape[1] != k) return error.UnexpectedTensor;
            return .{ .bf16 = .{ .w = wt.buffer, .off = wt.offset, .n = n, .k = k } };
        },
        .f8_e4m3 => {
            if (wt.shape[0] != n or wt.shape[1] != k) return error.UnexpectedTensor;
            const sc = try scalarF32(ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{base}));
            return .{ .fp8_tensor = .{ .w = wt.buffer, .off = wt.offset, .scale = sc, .n = n, .k = k } };
        },
        .u8 => {
            if (wt.shape[0] != n or wt.shape[1] != k / 2) return error.UnexpectedTensor;
            const sc_t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{base}));
            if (sc_t.dtype != .f8_e4m3 or sc_t.rank != 2 or sc_t.shape[0] != n or sc_t.shape[1] != k / 16) {
                return error.UnexpectedTensor;
            }
            const sc2 = try scalarF32(ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{base}));
            return .{ .nvfp4 = .{
                .w = wt.buffer,
                .w_off = wt.offset,
                .s = sc_t.buffer,
                .s_off = sc_t.offset,
                .scale2 = sc2,
                .n = n,
                .k = k,
            } };
        },
        else => return error.UnsupportedQuantization,
    }
}

fn loadConcatQkv(
    allocator: Allocator,
    device: mtl.Device,
    ck: *const ckpt.Checkpoint,
    w: *wts.Weights,
    layer_idx: usize,
    c: cfg.Config,
) !DenseWeight {
    const q_rows = c.heads * c.head_dim;
    const kv_rows = c.kv_heads * c.head_dim;
    const total_rows = q_rows + 2 * kv_rows;
    const k = c.hidden;
    var buf: [192]u8 = undefined;
    const q_t = try ck.get(try std.fmt.bufPrint(&buf, "backbone.layers.{d}.mixer.q_proj.weight", .{layer_idx}));
    const k_t = try ck.get(try std.fmt.bufPrint(&buf, "backbone.layers.{d}.mixer.k_proj.weight", .{layer_idx}));
    const v_t = try ck.get(try std.fmt.bufPrint(&buf, "backbone.layers.{d}.mixer.v_proj.weight", .{layer_idx}));
    if (q_t.dtype != .bf16 or k_t.dtype != .bf16 or v_t.dtype != .bf16) return error.UnsupportedQuantization;
    if (q_t.shape[0] != q_rows or q_t.shape[1] != k) return error.UnexpectedTensor;
    if (k_t.shape[0] != kv_rows or k_t.shape[1] != k) return error.UnexpectedTensor;
    if (v_t.shape[0] != kv_rows or v_t.shape[1] != k) return error.UnexpectedTensor;

    const total_bytes = total_rows * k * 2;
    const out = try ownBuf(allocator, device, w, total_bytes);
    const dst = out.contents();
    const qb = q_rows * k * 2;
    const kvb = kv_rows * k * 2;
    @memcpy(dst[0..qb], (q_t.buffer.contents() + q_t.offset)[0..qb]);
    @memcpy(dst[qb .. qb + kvb], (k_t.buffer.contents() + k_t.offset)[0..kvb]);
    @memcpy(dst[qb + kvb .. qb + 2 * kvb], (v_t.buffer.contents() + v_t.offset)[0..kvb]);
    return .{ .bf16 = .{ .w = out, .off = 0, .n = total_rows, .k = k } };
}

fn countDense(counts: anytype, dw: DenseWeight) void {
    switch (dw) {
        .bf16 => counts.bf16 += 1,
        .fp8_tensor => counts.fp8 += 1,
        .nvfp4 => counts.nvfp4 += 1,
    }
}
