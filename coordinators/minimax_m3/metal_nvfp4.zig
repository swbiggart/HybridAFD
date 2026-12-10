// SPDX-License-Identifier: Apache-2.0
//! Standalone Apple Silicon Metal 4 backend for unmodified HF ModelOpt NVFP4 + MXFP8 MiniMax-M3 checkpoints.
//!
//! Architecture:
//!   - Embed & LM-head: zero-copy BF16 (`language_model.model.embed_tokens.weight`, `language_model.lm_head.weight`)
//!   - Dense projections (attention qkv/o, L0..L2 dense MLP, L3..L59 shared experts): MXFP8 g32
//!     (`F8_E4M3` `.weight` + per-row `U8` UE8M0 `.weight_scale_inv`); concatenated `q|k|v|iq|ik` & `gate|up`
//!     so `mm_prep`, `mm_swiglu`, `mm_prompt_attention`, `mm_index_scores_nax` run intact
//!   - Routed MoE (`L3..L59`, 128 experts, topk=4, SwiGLU-OAI alpha=1.702, limit=7.0, scale=2.0):
//!     zero-copy `Fp4ExpertPtrs` GPU pointer tables dispatching certified `metal/kernels/nvfp4_moe.metal`
//!     consuming `metal/common/tuning.zig` + `tuning/apple_m5_ultra_nvfp4.json` (`shape="minimax_m3"`).
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ck = @import("../../core/checkpoint_metal.zig");
const st = @import("state.zig");
const wts = @import("weights.zig");
const metal_nvfp4_support = @import("metal_nvfp4_support");
const tuning_loader = metal_nvfp4_support.tuning_loader;
const pso_spec = metal_nvfp4_support.pso_spec;

const Allocator = std.mem.Allocator;
const TuningConfig = tuning_loader.TuningConfig;
const SpecializedTable = tuning_loader.SpecializedTable;

const PREFIX = "language_model.";
const DENSE_MSL: []const u8 = @embedFile("metal_nvfp4_dense.metal");
const FP4_COMMON_MSL: []const u8 = metal_nvfp4_support.FP4_COMMON_MSL;
const ROW_STREAM_SKELETON_MSL: []const u8 = metal_nvfp4_support.ROW_STREAM_SKELETON_MSL;
const CODEC_NVFP4_MSL: []const u8 = metal_nvfp4_support.CODEC_NVFP4_MSL;
const NVFP4_TUNED_MSL: []const u8 = metal_nvfp4_support.NVFP4_MOE_MSL;

const MAX_TILES_CAP: u32 = 2048;

pub const MxLinear = struct {
    w: mtl.Buffer,
    w_off: usize,
    s: mtl.Buffer,
    s_off: usize,
    n: u32,
    k: u32,
};

pub const Layer = struct {
    qkv: MxLinear,
    o: MxLinear,
    ffn_gu: MxLinear,
    ffn_down: MxLinear,
    expert_ptrs: ?mtl.Buffer = null, // L3..L59: Fp4ExpertPtrs[experts]
};

pub const Fp4ExpertPtrs = pso_spec.Fp4ExpertPtrs;

const DenseArgs = extern struct {
    n: u32,
    k: u32,
    r: u32,
    extra: u32 = 0,
};

const Add2Args = extern struct {
    rows: u32,
    width: u32,
    eps: f32,
    pad: u32 = 0,
};

const TileBuildArgs = extern struct {
    experts: u32,
    slots: u32,
    bm: u32,
    max_tiles: u32,
    gu_gx: u32,
    dn_gx: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

const GroupedArgs = pso_spec.GroupedArgs;
const FusedArgs = pso_spec.FusedArgs;

const DenseVecArgs = extern struct {
    rows: u32,
    pos: u32,
    heads: u32,
    groups: u32,
    topk: u32,
    scale: f32,
    sel: u32,
    all: u32,
};

pub const Nvfp4 = struct {
    gpa: Allocator,
    embed: ck.Tensor,
    head: ck.Tensor,
    layers: []Layer,
    shard_ids: []mtl.objc.Id,
    tiles_buf: mtl.Buffer,
    indirect_buf: mtl.Buffer,
    tuning: TuningConfig,
    mma_min_rows: u32,
    has_nax: bool,
    // Dense & glue pipelines
    embed_bf16: mtl.Pipeline,
    bf16_mv: [4]mtl.Pipeline, // RT = 1, 2, 4, 8
    mxfp8_mv: [4]mtl.Pipeline, // RT = 1, 2, 4, 8
    mxfp8_mma: mtl.Pipeline,
    add2_norm: mtl.Pipeline,
    add2: mtl.Pipeline,
    tiles_build: mtl.Pipeline,
    dense_bits: mtl.Pipeline,
    dense_dec_vec: mtl.Pipeline,
    // Certified NVFP4 MoE pipelines (metal/kernels/nvfp4_moe.metal)
    gu_dec: SpecializedTable,
    dc_dec: SpecializedTable,
    gu_grp: mtl.Pipeline,
    dn_grp: mtl.Pipeline,
    gu_mma: mtl.Pipeline,
    dn_mma: mtl.Pipeline,
    weighted_combine: mtl.Pipeline,

    /// Fast pre-load probe: true when `dir/config.json` names a ModelOpt NVFP4/MIXED checkpoint.
    pub fn isNvfp4Dir(gpa: Allocator, io: std.Io, dir: []const u8) bool {
        const path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return false;
        defer gpa.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22)) catch return false;
        defer gpa.free(bytes);
        return std.mem.indexOf(u8, bytes, "\"modelopt\"") != null or
            std.mem.indexOf(u8, bytes, "\"ModelOpt\"") != null or
            std.mem.indexOf(u8, bytes, "\"NVFP4\"") != null;
    }

    pub fn load(gpa: Allocator, device: mtl.Device, ckp: *ck.Checkpoint, c: *const cfg.Config, out_weights: *wts.Weights) !*Nvfp4 {
        try cfg.validate(c);
        const nv = try gpa.create(Nvfp4);
        errdefer gpa.destroy(nv);

        const h: usize = c.hidden;
        const d: usize = c.head_dim;
        const qn: usize = @as(usize, c.heads) * d;
        const kvn: usize = @as(usize, c.kv_heads) * d;

        const embed_t = try expectTensor(ckp, PREFIX ++ "model.embed_tokens.weight", .bf16, &.{ c.vocab, h });
        const head_t = try expectTensor(ckp, PREFIX ++ "lm_head.weight", .bf16, &.{ c.vocab, h });
        const norm_t = try expectTensor(ckp, PREFIX ++ "model.norm.weight", .bf16, &.{h});

        const w_layers = try gpa.alloc(wts.Layer, c.layers);
        errdefer gpa.free(w_layers);
        const nv_layers = try gpa.alloc(Layer, c.layers);
        errdefer gpa.free(nv_layers);

        var nb: [256]u8 = undefined;
        for (0..c.layers) |i| {
            const is_sparse = c.layer[i].sparse;
            const in_norm = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.input_layernorm.weight", .{i}, .bf16, &.{h});
            const post_norm = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.post_attention_layernorm.weight", .{i}, .bf16, &.{h});
            const q_norm = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.self_attn.q_norm.weight", .{i}, .bf16, &.{d});
            const k_norm = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.self_attn.k_norm.weight", .{i}, .bf16, &.{d});
            const iq_norm = if (is_sparse) try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.self_attn.index_q_norm.weight", .{i}, .bf16, &.{c.index_dim}) else q_norm;
            const ik_norm = if (is_sparse) try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.self_attn.index_k_norm.weight", .{i}, .bf16, &.{c.index_dim}) else k_norm;

            // Concatenate q|k|v (L0..2) or q|k|v|iq|ik (L3..59) MXFP8 projections so mm_prep runs intact.
            var qn_b: [160]u8 = undefined;
            var kn_b: [160]u8 = undefined;
            var vn_b: [160]u8 = undefined;
            var iqn_b: [160]u8 = undefined;
            var ikn_b: [160]u8 = undefined;
            const q_name = try std.fmt.bufPrint(&qn_b, PREFIX ++ "model.layers.{d}.self_attn.q_proj", .{i});
            const k_name = try std.fmt.bufPrint(&kn_b, PREFIX ++ "model.layers.{d}.self_attn.k_proj", .{i});
            const v_name = try std.fmt.bufPrint(&vn_b, PREFIX ++ "model.layers.{d}.self_attn.v_proj", .{i});
            const qkv_mx = if (is_sparse) blk: {
                const iq_name = try std.fmt.bufPrint(&iqn_b, PREFIX ++ "model.layers.{d}.self_attn.index_q_proj", .{i});
                const ik_name = try std.fmt.bufPrint(&ikn_b, PREFIX ++ "model.layers.{d}.self_attn.index_k_proj", .{i});
                break :blk try concatMx(device, ckp, &.{
                    .{ .base = q_name, .n = qn },
                    .{ .base = k_name, .n = kvn },
                    .{ .base = v_name, .n = kvn },
                    .{ .base = iq_name, .n = @as(usize, c.index_heads) * c.index_dim },
                    .{ .base = ik_name, .n = c.index_dim },
                }, h);
            } else try concatMx(device, ckp, &.{
                .{ .base = q_name, .n = qn },
                .{ .base = k_name, .n = kvn },
                .{ .base = v_name, .n = kvn },
            }, h);

            const o_name = try std.fmt.bufPrint(&qn_b, PREFIX ++ "model.layers.{d}.self_attn.o_proj", .{i});
            const o_mx = try singleMx(ckp, o_name, h, qn);

            var ffn_gu: MxLinear = undefined;
            var ffn_down: MxLinear = undefined;
            var expert_ptrs: ?mtl.Buffer = null;

            if (!c.layer[i].moe) {
                const g_name = try std.fmt.bufPrint(&qn_b, PREFIX ++ "model.layers.{d}.mlp.gate_proj", .{i});
                const u_name = try std.fmt.bufPrint(&kn_b, PREFIX ++ "model.layers.{d}.mlp.up_proj", .{i});
                const d_name = try std.fmt.bufPrint(&vn_b, PREFIX ++ "model.layers.{d}.mlp.down_proj", .{i});
                ffn_gu = try concatMx(device, ckp, &.{
                    .{ .base = g_name, .n = c.dense_intermediate },
                    .{ .base = u_name, .n = c.dense_intermediate },
                }, h);
                ffn_down = try singleMx(ckp, d_name, h, c.dense_intermediate);
                w_layers[i] = .{
                    .input_norm = in_norm,
                    .post_norm = post_norm,
                    .attn = .{ .qkv = undefined, .o = undefined, .q_norm = q_norm, .k_norm = k_norm, .iq_norm = iq_norm, .ik_norm = ik_norm },
                    .ffn = .{ .dense = undefined },
                };
            } else {
                const router_raw = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.gate.weight", .{i}, .f32, &.{ c.experts, h });
                const router = try alignTensor16(device, ckp, router_raw);
                const bias = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.e_score_correction_bias", .{i}, .f32, &.{c.experts});
                const g_name = try std.fmt.bufPrint(&qn_b, PREFIX ++ "model.layers.{d}.block_sparse_moe.shared_experts.gate_proj", .{i});
                const u_name = try std.fmt.bufPrint(&kn_b, PREFIX ++ "model.layers.{d}.block_sparse_moe.shared_experts.up_proj", .{i});
                const d_name = try std.fmt.bufPrint(&vn_b, PREFIX ++ "model.layers.{d}.block_sparse_moe.shared_experts.down_proj", .{i});
                ffn_gu = try concatMx(device, ckp, &.{
                    .{ .base = g_name, .n = c.shared_intermediate },
                    .{ .base = u_name, .n = c.shared_intermediate },
                }, h);
                ffn_down = try singleMx(ckp, d_name, h, c.shared_intermediate);
                expert_ptrs = try buildExpertPtrs(device, ckp, c, i);
                w_layers[i] = .{
                    .input_norm = in_norm,
                    .post_norm = post_norm,
                    .attn = .{ .qkv = undefined, .o = undefined, .q_norm = q_norm, .k_norm = k_norm, .iq_norm = iq_norm, .ik_norm = ik_norm },
                    .ffn = .{ .moe = .{ .router = router, .bias = bias, .gu = undefined, .down = undefined, .shared = undefined } },
                };
            }

            nv_layers[i] = .{
                .qkv = qkv_mx,
                .o = o_mx,
                .ffn_gu = ffn_gu,
                .ffn_down = ffn_down,
                .expert_ptrs = expert_ptrs,
            };
        }

        // Small GPU scratch buffers for prefill tile construction + indirect dispatch (owned by checkpoint).
        const tiles_bytes: usize = @as(usize, MAX_TILES_CAP) * 16;
        const tiles_buf = try device.buffer(tiles_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer tiles_buf.deinit();
        try ckp.own(tiles_buf, tiles_bytes);

        const ind_buf = try device.buffer(64, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer ind_buf.deinit();
        try ckp.own(ind_buf, 64);

        // Snapshot all shard buffer IDs for encoder useResources (guarantees GPU page residency even during warm/measure).
        const shard_ids = try gpa.alloc(mtl.objc.Id, ckp.shards.items.len);
        errdefer gpa.free(shard_ids);
        for (ckp.shards.items, 0..) |sh, idx| shard_ids[idx] = sh.buffer.id;

        // Load tuning table (honors HYBRIDAFD_TUNING_JSON, then tuning/<chip>_nvfp4.json).
        var chip_buf: [64]u8 = @splat(0);
        const host_chip = TuningConfig.detectChipSlug(&chip_buf);
        const query: tuning_loader.ShapeQuery = .{
            .kernel_variant = "ptrs_dec",
            .has_gate = true,
            .exact_k = c.hidden,
            .inter = c.moe_intermediate,
            .topk = c.topk,
        };
        const tuning = TuningConfig.loadEx(gpa, null, "nvfp4", "minimax_m3", query);
        // Validate every loaded/default bucket against certified pso_spec.
        try pso_spec.validateTuningBuckets(.nvfp4, .ptrs_dec, .ptrs_dec, .swiglu_oai, true, c.hidden, c.moe_intermediate, c.topk, tuning);

        // Compile dense MXFP8 / BF16 / NAX prefill / utility library.
        const has_nax = device.tensorUnits();
        const dense_src = if (has_nax)
            try std.mem.concat(gpa, u8, &.{ "#define MM_HAS_NAX 1\n", DENSE_MSL })
        else
            try gpa.dupe(u8, DENSE_MSL);
        defer gpa.free(dense_src);
        const dense_lib = try mtl.Library.fromSource(device, dense_src, .{
            .language = mtl.CompileOptions.mlx().language,
            .math_functions = .precise,
        });
        defer dense_lib.deinit();

        const embed_bf16 = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_embed_bf16", false);
        errdefer embed_bf16.deinit();
        const bf16_names = [_][:0]const u8{ "mm_nvfp4_bf16_mv_r1", "mm_nvfp4_bf16_mv_r2", "mm_nvfp4_bf16_mv_r4", "mm_nvfp4_bf16_mv_r8" };
        var bf16_mv: [4]mtl.Pipeline = undefined;
        var bf16_made: usize = 0;
        errdefer for (bf16_mv[0..bf16_made]) |p| p.deinit();
        for (bf16_names, 0..) |nm, idx| {
            bf16_mv[idx] = try mtl.Pipeline.init(device, dense_lib, nm, false);
            bf16_made += 1;
        }
        const mx_names = [_][:0]const u8{ "mm_nvfp4_mxfp8_mv_r1", "mm_nvfp4_mxfp8_mv_r2", "mm_nvfp4_mxfp8_mv_r4", "mm_nvfp4_mxfp8_mv_r8" };
        var mxfp8_mv: [4]mtl.Pipeline = undefined;
        var mx_made: usize = 0;
        errdefer for (mxfp8_mv[0..mx_made]) |p| p.deinit();
        for (mx_names, 0..) |nm, idx| {
            mxfp8_mv[idx] = try mtl.Pipeline.init(device, dense_lib, nm, false);
            mx_made += 1;
        }
        const mxfp8_mma = try mtl.Pipeline.init(device, dense_lib, if (has_nax) "mm_nvfp4_mxfp8_nax_prefill" else "mm_nvfp4_mxfp8_mma_prefill", false);
        errdefer mxfp8_mma.deinit();
        const add2_norm = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_add2_norm", false);
        errdefer add2_norm.deinit();
        const add2 = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_add2", false);
        errdefer add2.deinit();
        const tiles_build = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_tiles_from_offsets", false);
        errdefer tiles_build.deinit();
        const dense_bits = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_dense_bits", false);
        errdefer dense_bits.deinit();
        const dense_dec_vec = try mtl.Pipeline.init(device, dense_lib, "mm_nvfp4_dense_decode_vec", false);
        errdefer dense_dec_vec.deinit();

        // Expand & compile certified metal/kernels/nvfp4_moe.metal.
        const inc_entries = [_]pso_spec.IncludeEntry{
            .{ .name = "fp4_common.metal", .content = FP4_COMMON_MSL },
            .{ .name = "row_stream_moe_skeleton.metal", .content = ROW_STREAM_SKELETON_MSL },
            .{ .name = "codecs/nvfp4.metal", .content = CODEC_NVFP4_MSL },
        };
        const nvfp4_msl = try pso_spec.expandMslIncludes(gpa, NVFP4_TUNED_MSL, &inc_entries);
        defer gpa.free(nvfp4_msl);
        const nvfp4_lib = try mtl.Library.fromSource(device, nvfp4_msl, mtl.CompileOptions.mlx());
        defer nvfp4_lib.deinit();

        const ptrs_fcs = pso_spec.functionConstantsFor(.nvfp4, .ptrs_dec, .gate_up_glu, .swiglu_oai, true, c.swiglu_limit, c.swiglu_alpha);
        var gu_dec = try SpecializedTable.initWithConsts(device, nvfp4_lib, "nvfp4_gate_up_glu_ptrs_dec", &tuning, false, ptrs_fcs.fc4_has_gate, ptrs_fcs.fc5_act_mode);
        errdefer gu_dec.deinit();
        var dc_dec = try SpecializedTable.initWithConsts(device, nvfp4_lib, "nvfp4_down_combine_ptrs_dec", &tuning, true, null, null);
        errdefer dc_dec.deinit();
        const gu_grp = try mtl.Pipeline.init(device, nvfp4_lib, "nvfp4_gate_up_glu_ptrs_grouped", false);
        errdefer gu_grp.deinit();
        const dn_grp = try mtl.Pipeline.init(device, nvfp4_lib, "nvfp4_down_proj_ptrs_grouped", false);
        errdefer dn_grp.deinit();
        const gu_mma = try mtl.Pipeline.init(device, if (has_nax) dense_lib else nvfp4_lib, if (has_nax) "mm_nvfp4_gu_nax_prefill" else "nvfp4_gate_up_glu_mma_prefill", false);
        errdefer gu_mma.deinit();
        const dn_mma = try mtl.Pipeline.init(device, if (has_nax) dense_lib else nvfp4_lib, if (has_nax) "mm_nvfp4_dn_nax_prefill" else "nvfp4_down_proj_mma_prefill", false);
        errdefer dn_mma.deinit();
        const weighted_combine = try mtl.Pipeline.init(device, nvfp4_lib, "fp4_weighted_combine", false);
        errdefer weighted_combine.deinit();

        const mma_min_rows: u32 = blk: {
            if (std.c.getenv("TF_MINIMAX_NVFP4_MMA_MIN_ROWS")) |ev| {
                break :blk std.fmt.parseInt(u32, std.mem.span(ev), 10) catch 384;
            }
            break :blk 384;
        };

        const b1_gu = gu_dec.select(1).cfg;
        const b1_dc = dc_dec.select(1).cfg;
        if (tuning.loaded) {
            std.log.info(
                "minimax_m3 nvfp4: loaded tuning {s} (host={s}, table_chip={s}, shape={s}, gu=[sg={d},rps={d},ku={d},sx={d}], dc=[sg={d},rps={d},ku={d}], nax={}, mma_min_rows={d})",
                .{ tuning.sourcePath(), host_chip, tuning.tableChipSlug(), tuning.matchedShape(), b1_gu.sg_per_tg, b1_gu.rps, b1_gu.k_unroll, b1_gu.stage_x, b1_dc.sg_per_tg, b1_dc.rps, b1_dc.k_unroll, has_nax, mma_min_rows },
            );
        } else {
            std.log.info(
                "minimax_m3 nvfp4: using built-in nvfp4 defaults (host={s}, gu=[sg={d},rps={d}], dc=[sg={d},rps={d}], nax={}, mma_min_rows={d})",
                .{ host_chip, b1_gu.sg_per_tg, b1_gu.rps, b1_dc.sg_per_tg, b1_dc.rps, has_nax, mma_min_rows },
            );
        }

        out_weights.* = .{
            .embed = undefined,
            .head = undefined,
            .norm = norm_t,
            .layers = w_layers,
        };
        nv.* = .{
            .gpa = gpa,
            .embed = embed_t,
            .head = head_t,
            .layers = nv_layers,
            .shard_ids = shard_ids,
            .tiles_buf = tiles_buf,
            .indirect_buf = ind_buf,
            .tuning = tuning,
            .mma_min_rows = mma_min_rows,
            .has_nax = has_nax,
            .embed_bf16 = embed_bf16,
            .bf16_mv = bf16_mv,
            .mxfp8_mv = mxfp8_mv,
            .mxfp8_mma = mxfp8_mma,
            .add2_norm = add2_norm,
            .add2 = add2,
            .tiles_build = tiles_build,
            .dense_bits = dense_bits,
            .dense_dec_vec = dense_dec_vec,
            .gu_dec = gu_dec,
            .dc_dec = dc_dec,
            .gu_grp = gu_grp,
            .dn_grp = dn_grp,
            .gu_mma = gu_mma,
            .dn_mma = dn_mma,
            .weighted_combine = weighted_combine,
        };
        return nv;
    }

    pub fn deinit(nv: *Nvfp4) void {
        nv.weighted_combine.deinit();
        nv.dn_mma.deinit();
        nv.gu_mma.deinit();
        nv.dn_grp.deinit();
        nv.gu_grp.deinit();
        nv.dc_dec.deinit();
        nv.gu_dec.deinit();
        nv.dense_dec_vec.deinit();
        nv.dense_bits.deinit();
        nv.tiles_build.deinit();
        nv.add2.deinit();
        nv.add2_norm.deinit();
        nv.mxfp8_mma.deinit();
        for (nv.mxfp8_mv) |p| p.deinit();
        for (nv.bf16_mv) |p| p.deinit();
        nv.embed_bf16.deinit();
        nv.gpa.free(nv.shard_ids);
        nv.gpa.free(nv.layers);
        nv.gpa.destroy(nv);
    }

    pub fn useAllShards(nv: *const Nvfp4, e: mtl.ComputeEncoder) void {
        e.useResources(nv.shard_ids, mtl.ResourceUsage.read);
    }

    pub fn embedTokens(nv: *const Nvfp4, e: mtl.ComputeEncoder, ids_buf: mtl.Buffer, ids_off: usize, resid: mtl.Buffer, n: usize, hidden: u32, vocab: u32) void {
        const a = DenseArgs{ .n = hidden, .k = vocab, .r = @intCast(n) };
        e.setPipeline(nv.embed_bf16);
        e.setBuffer(ids_buf, ids_off, 0);
        e.setBuffer(nv.embed.buffer, nv.embed.offset, 1);
        e.setValue(a, 2);
        e.setBuffer(resid, 0, 3);
        e.dispatchThreads(mtl.Size.of(hidden / 4, n, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn projectHead(nv: *const Nvfp4, e: mtl.ComputeEncoder, x_buf: mtl.Buffer, x_off: usize, out_buf: mtl.Buffer, out_off: usize, n: usize, vocab: u32, hidden: u32) void {
        const a = DenseArgs{ .n = vocab, .k = hidden, .r = @intCast(n) };
        const sel = selectMvBucket(n);
        e.setPipeline(nv.bf16_mv[sel.idx]);
        e.setBuffer(x_buf, x_off, 0);
        e.setBuffer(nv.head.buffer, nv.head.offset, 1);
        e.setBuffer(out_buf, out_off, 2);
        e.setValue(a, 3);
        const gx = (vocab + sel.rows_per_tg - 1) / sel.rows_per_tg;
        const gy = (@as(u32, @intCast(n)) + sel.rt - 1) / sel.rt;
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(sel.tg_threads, 1, 1));
    }

    pub fn projectMx(nv: *const Nvfp4, e: mtl.ComputeEncoder, w: MxLinear, x_buf: mtl.Buffer, x_off: usize, out_buf: mtl.Buffer, out_off: usize, n: usize) void {
        const a = DenseArgs{ .n = w.n, .k = w.k, .r = @intCast(n) };
        if (n > st.batch_rows) {
            e.setPipeline(nv.mxfp8_mma);
            e.setBuffer(x_buf, x_off, 0);
            e.setBuffer(w.w, w.w_off, 1);
            e.setBuffer(w.s, w.s_off, 2);
            e.setBuffer(out_buf, out_off, 3);
            e.setValue(a, 4);
            const tg_t: usize = if (nv.has_nax) 128 else 256;
            e.dispatchGroups(mtl.Size.of((w.n + 63) / 64, (@as(u32, @intCast(n)) + 63) / 64, 1), mtl.Size.of(tg_t, 1, 1));
            return;
        }
        const sel = selectMvBucket(n);
        e.setPipeline(nv.mxfp8_mv[sel.idx]);
        e.setBuffer(x_buf, x_off, 0);
        e.setBuffer(w.w, w.w_off, 1);
        e.setBuffer(w.s, w.s_off, 2);
        e.setBuffer(out_buf, out_off, 3);
        e.setValue(a, 4);
        const gx = (w.n + sel.rows_per_tg - 1) / sel.rows_per_tg;
        const gy = (@as(u32, @intCast(n)) + sel.rt - 1) / sel.rt;
        e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(sel.tg_threads, 1, 1));
    }

    pub fn routedMoe(nv: *const Nvfp4, e: mtl.ComputeEncoder, sort_pipe: mtl.Pipeline, layer_idx: usize, s: *st.Scratch, c: *const cfg.Config, n: usize) void {
        const ptrs_buf = nv.layers[layer_idx].expert_ptrs.?;
        const nr: u32 = @intCast(n);
        const slots: u32 = nr * c.topk;
        const gargs: GroupedArgs = .{
            .hidden = c.hidden,
            .inter = c.moe_intermediate,
            .e_start = 0,
            .e_count = c.experts,
            .topk = c.topk,
            .n_rows = nr,
            .n_tiles = MAX_TILES_CAP,
            .act_mode = @backingInt(pso_spec.ActMode.swiglu_oai),
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = c.routed_scale,
            .act_limit = c.swiglu_limit,
            .act_alpha = c.swiglu_alpha,
        };

        if (n <= st.batch_rows) {
            const gu = nv.gu_dec.select(nr);
            const dc = nv.dc_dec.select(nr);
            const gu_l = pso_spec.gateUpDecodeLaunch(.nvfp4, gu.cfg.sg_per_tg, gu.cfg.rps, gu.cfg.stage_x, c.moe_intermediate, slots);
            const dc_l = pso_spec.downCombineDecodeLaunch(dc.cfg.sg_per_tg, dc.cfg.rps, c.hidden, c.topk, nr);

            e.setPipeline(gu.pipe);
            e.setBuffer(s.x, 0, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(s.pick, 0, 2);
            e.setBuffer(s.ea, 0, 3);
            e.setValue(gargs, 4);
            if (gu_l.tg_mem_bytes > 0) e.setThreadgroupMemory(gu_l.tg_mem_bytes, 0);
            e.dispatchGroups(mtl.Size.of(gu_l.grid_x, gu_l.grid_y, 1), mtl.Size.of(gu_l.tg_threads, 1, 1));

            e.setPipeline(dc.pipe);
            e.setBuffer(s.ea, 0, 0);
            e.setBuffer(ptrs_buf, 0, 1);
            e.setBuffer(s.pick, 0, 2);
            e.setBuffer(s.wts, 0, 3);
            e.setBuffer(s.y, 0, 4);
            e.setValue(gargs, 5);
            if (dc_l.tg_mem_bytes > 0) e.setThreadgroupMemory(dc_l.tg_mem_bytes, 0);
            e.dispatchGroups(mtl.Size.of(dc_l.grid_x, dc_l.grid_y, 1), mtl.Size.of(dc_l.tg_threads, 1, 1));
            return;
        }

        // Prefill (n > 32): 100% GPU-side sort -> tile build -> indirect dispatch -> weighted combine (zero CPU sync!)
        const SortArgs = extern struct { rows: u32 = 0, width: u32 = 0, heads: u32 = 0, dim: u32 = 0, pos: u32 = 0, stride: u32 = 0, bits: u32 = 0, group: u32 = 0, eps: f32 = 0, alpha: f32 = 0, limit: f32 = 0, scale: f32 = 0 };
        e.setPipeline(sort_pipe);
        e.setBuffer(s.pick, 0, 0);
        e.setValue(SortArgs{ .rows = slots, .width = c.experts }, 1);
        e.setBuffer(s.offsets, 0, 2);
        e.setBuffer(s.order, 0, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));

        const use_mma = nr >= nv.mma_min_rows;
        const bm: u32 = if (use_mma) 32 else 8;
        const mma_bn: u32 = if (nv.has_nax) 64 else 32;
        const gu_gx: u32 = if (use_mma) (c.moe_intermediate + mma_bn - 1) / mma_bn else (c.moe_intermediate + 3) / 4;
        const dn_gx: u32 = if (use_mma) (c.hidden + mma_bn - 1) / mma_bn else (c.hidden + 7) / 8;

        e.setPipeline(nv.tiles_build);
        e.setBuffer(s.offsets, 0, 0);
        e.setValue(TileBuildArgs{
            .experts = c.experts,
            .slots = slots,
            .bm = bm,
            .max_tiles = MAX_TILES_CAP,
            .gu_gx = gu_gx,
            .dn_gx = dn_gx,
        }, 1);
        e.setBuffer(nv.tiles_buf, 0, 2);
        e.setBuffer(nv.indirect_buf, 0, 3);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(128, 1, 1));

        e.setPipeline(if (use_mma) nv.gu_mma else nv.gu_grp);
        e.setBuffer(s.x, 0, 0);
        e.setBuffer(ptrs_buf, 0, 1);
        e.setBuffer(nv.tiles_buf, 0, 2);
        e.setBuffer(s.order, 0, 3);
        e.setBuffer(s.ea, 0, 4);
        e.setValue(gargs, 5);
        e.dispatchIndirect(nv.indirect_buf, 0, mtl.Size.of(128, 1, 1));

        e.setPipeline(if (use_mma) nv.dn_mma else nv.dn_grp);
        e.setBuffer(s.ea, 0, 0);
        e.setBuffer(ptrs_buf, 0, 1);
        e.setBuffer(nv.tiles_buf, 0, 2);
        e.setBuffer(s.order, 0, 3);
        e.setBuffer(s.ey, 0, 4);
        e.setValue(gargs, 5);
        e.dispatchIndirect(nv.indirect_buf, 16, mtl.Size.of(128, 1, 1));

        const fargs: FusedArgs = .{
            .hidden = c.hidden,
            .inter = c.moe_intermediate,
            .e_start = 0,
            .e_count = c.experts,
            .topk = c.topk,
            .n_rows = nr,
            .scale_g = 1.0,
            .scale_u = 1.0,
            .scale_d = c.routed_scale,
        };
        const comb_l = pso_spec.weightedCombineLaunch(c.hidden, nr);
        e.setPipeline(nv.weighted_combine);
        e.setBuffer(s.ey, 0, 0);
        e.setBuffer(s.pick, 0, 1);
        e.setBuffer(s.wts, 0, 2);
        e.setBuffer(s.y, 0, 3);
        e.setValue(fargs, 4);
        e.dispatchGroups(mtl.Size.of(comb_l.grid_x, comb_l.grid_y, 1), mtl.Size.of(comb_l.tg_threads, 1, 1));
    }

    pub fn add2Norm(nv: *const Nvfp4, e: mtl.ComputeEncoder, s: *st.Scratch, next_w: ?ck.Tensor, c: *const cfg.Config, n: usize) void {
        const a = Add2Args{ .rows = @intCast(n), .width = c.hidden, .eps = c.eps };
        if (next_w) |w| {
            e.setPipeline(nv.add2_norm);
            e.setBuffer(s.resid, 0, 0);
            e.setBuffer(s.y, 0, 1);
            e.setBuffer(s.shared, 0, 2);
            e.setBuffer(w.buffer, w.offset, 3);
            e.setValue(a, 4);
            e.setBuffer(s.x, 0, 5);
            e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(1024, 1, 1));
        } else {
            e.setPipeline(nv.add2);
            e.setBuffer(s.resid, 0, 0);
            e.setBuffer(s.y, 0, 1);
            e.setBuffer(s.shared, 0, 2);
            e.setValue(a, 3);
            e.dispatchThreads(mtl.Size.of(c.hidden, n, 1), mtl.Size.of(256, 1, 1));
        }
    }

    pub fn fillDenseBits(nv: *const Nvfp4, e: mtl.ComputeEncoder, bits_buf: mtl.Buffer, bits_off: usize, total_words: u32) void {
        e.setPipeline(nv.dense_bits);
        e.setBuffer(bits_buf, bits_off, 0);
        e.setValue(total_words, 1);
        e.dispatchThreads(mtl.Size.of(total_words, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn denseDecodeVec(nv: *const Nvfp4, e: mtl.ComputeEncoder, qn_buf: mtl.Buffer, qn_off: usize, keys_buf: mtl.Buffer, keys_off: usize, vals_buf: mtl.Buffer, vals_off: usize, s: *st.Scratch, c: *const cfg.Config, start: usize, n: usize) void {
        const va: DenseVecArgs = .{
            .rows = @intCast(n),
            .pos = @intCast(start),
            .heads = c.heads,
            .groups = c.kv_heads,
            .topk = c.topk_blocks * 4,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))),
            .sel = c.topk_blocks,
            .all = 1,
        };
        e.setPipeline(nv.dense_dec_vec);
        e.setBuffer(qn_buf, qn_off, 0);
        e.setBuffer(keys_buf, keys_off, 1);
        e.setBuffer(vals_buf, vals_off, 2);
        e.setValue(va, 3);
        e.setBuffer(s.pm, 0, 4);
        e.setBuffer(s.pl, 0, 5);
        e.setBuffer(s.po, 0, 6);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, n, c.topk_blocks * 4), mtl.Size.of(32, c.heads / c.kv_heads, 1));
    }
};

const MvBucket = struct { idx: usize, rt: u32, rows_per_tg: u32, tg_threads: u32 };
fn selectMvBucket(n: usize) MvBucket {
    if (n <= 1) return .{ .idx = 0, .rt = 1, .rows_per_tg = 1, .tg_threads = 32 };
    if (n <= 2) return .{ .idx = 1, .rt = 2, .rows_per_tg = 4, .tg_threads = 128 };
    if (n <= 4) return .{ .idx = 2, .rt = 4, .rows_per_tg = 4, .tg_threads = 128 };
    return .{ .idx = 3, .rt = 8, .rows_per_tg = 4, .tg_threads = 128 };
}

fn expectTensor(ckp: *const ck.Checkpoint, name: []const u8, dtype: ck.DType, dims: []const usize) !ck.Tensor {
    const t = try ckp.get(name);
    if (t.dtype != dtype or t.rank != dims.len or !std.mem.eql(usize, t.shape[0..t.rank], dims)) {
        std.log.err("minimax_m3 nvfp4: {s} is {s}{any}, expected {s}{any}", .{ name, @tagName(t.dtype), t.shape[0..t.rank], @tagName(dtype), dims });
        return error.UnexpectedMiniMaxTensor;
    }
    return t;
}

fn expectFmt(ckp: *const ck.Checkpoint, buf: []u8, comptime fmt: []const u8, args: anytype, dtype: ck.DType, dims: []const usize) !ck.Tensor {
    const nm = try std.fmt.bufPrint(buf, fmt, args);
    return expectTensor(ckp, nm, dtype, dims);
}

fn singleMx(ckp: *const ck.Checkpoint, base: []const u8, n: usize, k: usize) !MxLinear {
    var wb: [200]u8 = undefined;
    var sb: [200]u8 = undefined;
    const wt = try expectTensor(ckp, try std.fmt.bufPrint(&wb, "{s}.weight", .{base}), .f8_e4m3, &.{ n, k });
    const st_t = try expectTensor(ckp, try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base}), .u8, &.{ n, k / 32 });
    return .{
        .w = wt.buffer,
        .w_off = wt.offset,
        .s = st_t.buffer,
        .s_off = st_t.offset,
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

const MxPart = struct { base: []const u8, n: usize };

fn concatMx(device: mtl.Device, ckp: *ck.Checkpoint, parts: []const MxPart, k: usize) !MxLinear {
    var total_n: usize = 0;
    for (parts) |p| total_n += p.n;
    const w_bytes = total_n * k;
    const s_bytes = total_n * (k / 32);
    const s_off = std.mem.alignForward(usize, w_bytes, 256);
    const total_bytes = s_off + s_bytes;
    const buf = try device.buffer(total_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    const dst = buf.contents();

    var row_at: usize = 0;
    var wb: [200]u8 = undefined;
    var sb: [200]u8 = undefined;
    for (parts) |p| {
        const wt = try expectTensor(ckp, try std.fmt.bufPrint(&wb, "{s}.weight", .{p.base}), .f8_e4m3, &.{ p.n, k });
        const st_t = try expectTensor(ckp, try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{p.base}), .u8, &.{ p.n, k / 32 });
        const wb_n = p.n * k;
        const sb_n = p.n * (k / 32);
        @memcpy(dst[row_at * k ..][0..wb_n], (wt.buffer.contents() + wt.offset)[0..wb_n]);
        @memcpy(dst[s_off + row_at * (k / 32) ..][0..sb_n], (st_t.buffer.contents() + st_t.offset)[0..sb_n]);
        row_at += p.n;
    }
    try ckp.own(buf, total_bytes);
    return .{
        .w = buf,
        .w_off = 0,
        .s = buf,
        .s_off = s_off,
        .n = @intCast(total_n),
        .k = @intCast(k),
    };
}

fn alignTensor16(device: mtl.Device, ckp: *ck.Checkpoint, t: ck.Tensor) !ck.Tensor {
    if ((t.offset & 15) == 0) return t;
    const buf = try device.buffer(t.bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    @memcpy(buf.contents()[0..t.bytes], (t.buffer.contents() + t.offset)[0..t.bytes]);
    try ckp.own(buf, t.bytes);
    var out = t;
    out.buffer = buf;
    out.offset = 0;
    return out;
}

fn readScalarF32(t: ck.Tensor) f32 {
    const p = t.buffer.contents() + t.offset;
    return std.mem.bytesToValue(f32, p[0..4]);
}

fn buildExpertPtrs(device: mtl.Device, ckp: *ck.Checkpoint, c: *const cfg.Config, layer_idx: usize) !mtl.Buffer {
    const ne: usize = c.experts;
    const bytes = ne * @sizeOf(Fp4ExpertPtrs);
    const buf = try device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    const out = buf.slice(Fp4ExpertPtrs, ne);
    const h: usize = c.hidden;
    const inter: usize = c.moe_intermediate;
    var nb: [256]u8 = undefined;

    for (0..ne) |ei| {
        const gw = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight", .{ layer_idx, ei }, .u8, &.{ inter, h / 2 });
        const gs = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_scale", .{ layer_idx, ei }, .f8_e4m3, &.{ inter, h / 16 });
        const gs2 = try ckp.get(try std.fmt.bufPrint(&nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_scale_2", .{ layer_idx, ei }));

        const uw = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight", .{ layer_idx, ei }, .u8, &.{ inter, h / 2 });
        const us = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_scale", .{ layer_idx, ei }, .f8_e4m3, &.{ inter, h / 16 });
        const us2 = try ckp.get(try std.fmt.bufPrint(&nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_scale_2", .{ layer_idx, ei }));

        const dw = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight", .{ layer_idx, ei }, .u8, &.{ h, inter / 2 });
        const ds = try expectFmt(ckp, &nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_scale", .{ layer_idx, ei }, .f8_e4m3, &.{ h, inter / 16 });
        const ds2 = try ckp.get(try std.fmt.bufPrint(&nb, PREFIX ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_scale_2", .{ layer_idx, ei }));

        out[ei] = .{
            .wg = gw.buffer.gpuAddress() + gw.offset,
            .sg = gs.buffer.gpuAddress() + gs.offset,
            .wu = uw.buffer.gpuAddress() + uw.offset,
            .su = us.buffer.gpuAddress() + us.offset,
            .wd = dw.buffer.gpuAddress() + dw.offset,
            .sd = ds.buffer.gpuAddress() + ds.offset,
            .s2_g = readScalarF32(gs2),
            .s2_u = readScalarF32(us2),
            .s2_d = readScalarF32(ds2),
        };
    }
    try ckp.own(buf, bytes);
    return buf;
}
