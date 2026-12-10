// SPDX-License-Identifier: Apache-2.0
//! HybridAFD helper routines for MiniMax-M3 (ModelOpt MXFP8/NVFP4 loading, remote Mac MoE offload, host snapshots).
const std = @import("std");
const cuda = @import("cuda");
const afd_mod = @import("cuda_afd.zig");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const state = @import("cuda_state.zig");
const kern = @import("cuda_kernels.zig");
const fw = @import("cuda_forward.zig");

pub fn loadNvfp4Oai(d: *const cuda.Driver, sms: usize) !cuda.experts.Nvfp4Experts {
    const Nv = cuda.experts.Nvfp4Experts;
    const raw_warps = @import("sys").environment.rawText("TF_NVFP4_DECODE_WARPS");
    const warps = try Nv.decodeWarps(raw_warps);
    const img = @import("mm3_nvfp4_oai_fatbin").bytes;
    if (img.len == 0) return error.BuiltWithoutKernels;
    var mod = try cuda.Module.load(d, img);
    errdefer mod.unload();
    var e: Nv = .{ .mod = mod, .fns = undefined, .resident = undefined, .prompt_fns = undefined, .pair_fns = undefined, .fact_fns = undefined, .warps = warps };
    const wave_syms = [3][:0]const u8{
        "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
        "_ZN16tf_nvfp4_experts18nvfp4_expert_wavesILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
        "_ZN16tf_nvfp4_experts17nvfp4_expert_halfILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi",
    };
    const dec_syms = [_][:0]const u8{ Nv.symbols.gate_up, Nv.symbols.down_f32, Nv.symbols.down_bf16, Nv.symbols.up_relu2 } ++ wave_syms;
    for (dec_syms, 0..) |name, i| {
        var narrow: [256]u8 = undefined;
        const selected = if (warps == 1) blk: {
            const marker = std.mem.indexOf(u8, name, "ELi4E") orelse return error.MissingSymbol;
            @memcpy(narrow[0..name.len], name);
            narrow[marker + 3] = '1';
            narrow[name.len] = 0;
            break :blk narrow[0..name.len :0];
        } else name;
        e.fns[i] = try mod.function(selected);
        e.resident[i] = @max(1, try e.fns[i].occupancy(@intCast(warps * 32), 0)) * sms;
    }
    const stagedSmem = struct {
        fn calc(parts: usize, wn: usize, rows: usize) u32 {
            const stage: u32 = @intCast((rows * 8 + wn * 2 * parts * 36) * 16);
            const stages: u32 = if (stage * 4 <= 49152) 4 else if (stage * 3 <= 49152) 3 else 2;
            return stages * stage;
        }
    }.calc;
    for (Nv.symbols.prompt, &e.prompt_fns, [3]usize{ 1, 2, 1 }, Nv.prompt_wn) |name, *f, parts, wn| {
        f.* = try mod.function(name);
        try f.allowDynamicShared(stagedSmem(parts, wn, 64));
    }
    for (Nv.symbols.pair_prompt, &e.pair_fns, [2]usize{ 2, 1 }, Nv.pair_prompt_wn) |name, *f, parts, wn| {
        f.* = try mod.function(name);
        try f.allowDynamicShared(stagedSmem(parts, wn, 128));
    }
    for (Nv.symbols.fact, &e.fact_fns, [2]usize{ 2, 1 }, Nv.fact_wn) |name, *f, parts, wn| {
        f.* = try mod.function(name);
        try f.allowDynamicShared(stagedSmem(parts, wn, 64));
    }
    return e;
}

pub fn packPartial(fn_pack: cuda.Function, s: cuda.Stream, yr: u64, sy: u64, out: u64, rows: usize, hidden: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ yr, sy, out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(hidden)));
    try cuda.launch.launch(fn_pack, .{ .grid = .{ .x = @intCast((hidden + 255) / 256), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
}

pub fn dsparkAttn(fn_attn: cuda.Function, s: cuda.Stream, q: u64, kc: u64, vc: u64, o: u64, rows: usize, hq: usize, hk: usize, lo: usize, hi: usize, scale: f32) !void {
    if (hk == 0 or hq == 0 or hq % hk != 0) return error.UnsupportedMiniMaxAttention;
    var a: cuda.Args = .{};
    for ([_]u64{ q, kc, vc, o }) |v| a.add(v);
    for ([_]usize{ rows, hq, hk, lo, hi }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(scale);
    try cuda.launch.launch(fn_attn, .{ .grid = .{ .x = @intCast(hq), .y = @intCast(rows), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &a);
}

/// Pinned host staging + TCP client for HybridAFD remote MoE layers.
pub const AfdState = struct {
    client: *afd_mod.Client,
    hx: cuda.HostBuffer,
    hy: cuda.HostBuffer,
    hids: cuda.HostBuffer,
    hwts: cuda.HostBuffer,

    pub fn initIfEnabled(gpa: std.mem.Allocator, d: *const cuda.Driver, c: *const cfg.Config, rank: usize, max_r: usize) !?*AfdState {
        if (rank != 0) return null;
        const client = (try afd_mod.Client.initFromEnv(gpa, c.layers, c.hidden, c.topk)) orelse return null;
        errdefer client.deinit();
        const st = try gpa.create(AfdState);
        errdefer gpa.destroy(st);
        st.* = .{
            .client = client,
            .hx = try cuda.HostBuffer.alloc(d, max_r * c.hidden * 2),
            .hy = try cuda.HostBuffer.alloc(d, max_r * c.hidden * 2),
            .hids = try cuda.HostBuffer.alloc(d, max_r * c.topk * 4),
            .hwts = try cuda.HostBuffer.alloc(d, max_r * c.topk * 4),
        };
        return st;
    }

    pub fn deinit(st: *AfdState, gpa: std.mem.Allocator) void {
        st.hx.free();
        st.hy.free();
        st.hids.free();
        st.hwts.free();
        st.client.deinit();
        gpa.destroy(st);
    }
};

pub fn useHostSnaps(afd_enabled: bool) bool {
    if (std.c.getenv("TF_MINIMAX_HOST_SNAPS")) |ev| {
        const s = std.mem.span(ev);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return afd_enabled;
}

pub fn copyStateHost(e: anytype, q: anytype, host_ptr: [*]u8, at: usize, out: bool) !void {
    const hk = e.share.kv.len();
    const kvb = at * hk * e.c.head_dim * 2;
    const ikb = at * e.c.index_dim * 2;
    var off: usize = 0;
    for (0..e.c.layers) |l| {
        for ([_]u64{ q.st.keys(l), q.st.values(&e.c, l), q.st.indexKeys(&e.c, l) }, [_]usize{ kvb, kvb, ikb }) |dev_ptr, n| {
            if (out) {
                try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(host_ptr + off, dev_ptr, n, e.stream.handle), "cuMemcpyDtoHAsync");
            } else {
                try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dev_ptr, host_ptr + off, n, e.stream.handle), "cuMemcpyHtoDAsync");
            }
            off += n;
        }
    }
    const draft_layers: usize = if (e.drafter) |dr| dr.w.c.layers else 0;
    const draft_hk: usize = if (e.drafter) |dr| dr.w.c.kv_heads / e.share.world else 0;
    const d_rows = e.draftSnapRows(at);
    const d_off_bytes = (at - d_rows) * draft_hk * 128 * 2;
    if (q.draft) |*dc| if (d_rows > 0) for (0..draft_layers) |l| {
        const n = d_rows * draft_hk * 128 * 2;
        for ([_]u64{ dc.keys(l) + d_off_bytes, dc.values(l) + d_off_bytes }) |dev_ptr| {
            if (out) {
                try e.d.check(e.d.api.cuMemcpyDtoHAsync_v2(host_ptr + off, dev_ptr, n, e.stream.handle), "cuMemcpyDtoHAsync");
            } else {
                try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dev_ptr, host_ptr + off, n, e.stream.handle), "cuMemcpyHtoDAsync");
            }
            off += n;
        }
    };
    try e.stream.synchronize();
}

pub fn partBytes(lane: *const cuda.qmmf.Lane, rows: usize, w: *const weights.Weights) usize {
    const linPart = struct {
        fn f(ln: *const cuda.qmmf.Lane, r: usize, lin: weights.Linear) usize {
            return switch (lin) {
                .mx => |mxw| ln.partBytes(r, mxw),
                .exl3 => 0,
            };
        }
    }.f;
    var part: usize = @max(16, linPart(lane, rows, w.head));
    for (w.layers) |l| {
        if (l.attn.index) |idx| part = @max(part, lane.partBytes(rows, idx));
        part = @max(part, linPart(lane, rows, l.attn.q));
        part = @max(part, linPart(lane, rows, l.attn.k));
        part = @max(part, linPart(lane, rows, l.attn.v));
        part = @max(part, linPart(lane, rows, l.attn.o));
        switch (l.ffn) {
            .dense => |m| {
                part = @max(part, linPart(lane, rows, m.gate));
                part = @max(part, linPart(lane, rows, m.up));
                part = @max(part, linPart(lane, rows, m.down));
            },
            .moe => |m| {
                part = @max(part, linPart(lane, rows, m.shared.gate));
                part = @max(part, linPart(lane, rows, m.shared.up));
                part = @max(part, linPart(lane, rows, m.shared.down));
            },
        }
    }
    return part;
}

/// Parallel 16-thread ModelOpt NVFP4 routed expert loader for local GPU layers.
pub fn nvfp4Experts(L: anytype, i: u32) !cuda.experts.Layer {
    const c = &L.w.config;
    const s = L.w.share;
    const E = cuda.experts.Nvfp4Experts;
    const n = s.moe.len();
    const k: usize = c.hidden;
    const ne: usize = c.experts;
    const per_up = E.bytes(1, n, k, 2) / 4;
    const per_down = E.bytes(1, k, n, 1) / 4;

    const up_host = try L.gpa.alloc(u32, ne * per_up);
    defer L.gpa.free(up_host);
    const down_host = try L.gpa.alloc(u32, ne * per_down);
    defer L.gpa.free(down_host);
    const up_scale = try L.gpa.alloc(f32, ne * 2);
    defer L.gpa.free(up_scale);
    const down_scale = try L.gpa.alloc(f32, ne);
    defer L.gpa.free(down_scale);

    const RawExpert = struct {
        gw: []const u8,
        gs: []const u8,
        uw: []const u8,
        us: []const u8,
        dw: []const u8,
        ds: []const u8,
        g2: f32,
        u2: f32,
        d2: f32,
    };
    const raw = try L.gpa.alloc(RawExpert, ne);
    defer L.gpa.free(raw);
    for (0..ne) |e| {
        const g_w = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight", .{ i, e });
        const g_s = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_scale", .{ i, e });
        const g_g = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_scale_2", .{ i, e });
        const u_w = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight", .{ i, e });
        const u_s = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_scale", .{ i, e });
        const u_g = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_scale_2", .{ i, e });
        const d_w = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight", .{ i, e });
        const d_s = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_scale", .{ i, e });
        const d_g = try L.get(weights.prefix ++ "model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_scale_2", .{ i, e });
        raw[e] = .{
            .gw = g_w.bytes,
            .gs = g_s.bytes,
            .uw = u_w.bytes,
            .us = u_s.bytes,
            .dw = d_w.bytes,
            .ds = d_s.bytes,
            .g2 = std.mem.bytesToValue(f32, g_g.bytes[0..4]),
            .u2 = std.mem.bytesToValue(f32, u_g.bytes[0..4]),
            .d2 = std.mem.bytesToValue(f32, d_g.bytes[0..4]),
        };
    }

    const Job = struct {
        raw: []const RawExpert,
        gpa: std.mem.Allocator,
        lo: usize,
        n: usize,
        inter_full: usize,
        k: usize,
        first: usize,
        stride: usize,
        up_host: []u32,
        down_host: []u32,
        up_scale: []f32,
        down_scale: []f32,
        err: ?anyerror = null,

        fn run(j: *@This()) void {
            j.work() catch |e| {
                j.err = e;
            };
        }

        fn work(j: *@This()) !void {
            const E2 = cuda.experts.Nvfp4Experts;
            const pu = E2.bytes(1, j.n, j.k, 2) / 4;
            const pd = E2.bytes(1, j.k, j.n, 1) / 4;
            const d_codes = try j.gpa.alloc(u8, j.k * (j.n / 2));
            defer j.gpa.free(d_codes);
            const d_scales = try j.gpa.alloc(u8, j.k * (j.n / 16));
            defer j.gpa.free(d_scales);
            var e = j.first;
            while (e < j.raw.len) : (e += j.stride) {
                const re = j.raw[e];
                const cw = j.k / 2;
                const cs = j.k / 16;
                const gc = re.gw[j.lo * cw ..][0 .. j.n * cw];
                const gs = re.gs[j.lo * cs ..][0 .. j.n * cs];
                const uc = re.uw[j.lo * cw ..][0 .. j.n * cw];
                const us = re.us[j.lo * cs ..][0 .. j.n * cs];
                E2.packGateUp(j.up_host[e * pu ..][0..pu], .{ gc, gs }, .{ uc, us }, j.n, j.k);

                if (j.lo == 0 and j.n == j.inter_full) {
                    E2.packOne(j.down_host[e * pd ..][0..pd], re.dw, re.ds, j.k, j.n);
                } else {
                    const full_cw = j.inter_full / 2;
                    const full_cs = j.inter_full / 16;
                    const sub_cw = j.n / 2;
                    const sub_cs = j.n / 16;
                    for (0..j.k) |r| {
                        @memcpy(d_codes[r * sub_cw ..][0..sub_cw], re.dw[r * full_cw + j.lo / 2 ..][0..sub_cw]);
                        @memcpy(d_scales[r * sub_cs ..][0..sub_cs], re.ds[r * full_cs + j.lo / 16 ..][0..sub_cs]);
                    }
                    E2.packOne(j.down_host[e * pd ..][0..pd], d_codes, d_scales, j.k, j.n);
                }

                j.up_scale[2 * e] = re.g2;
                j.up_scale[2 * e + 1] = re.u2;
                j.down_scale[e] = re.d2;
            }
        }
    };

    const nthreads: usize = 16;
    var jobs: [nthreads]Job = undefined;
    var threads: [nthreads]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();
    for (0..nthreads) |ti| {
        jobs[ti] = .{
            .raw = raw,
            .gpa = L.gpa,
            .lo = s.moe.lo,
            .n = n,
            .inter_full = c.moe_intermediate,
            .k = k,
            .first = ti,
            .stride = nthreads,
            .up_host = up_host,
            .down_host = down_host,
            .up_scale = up_scale,
            .down_scale = down_scale,
        };
        threads[ti] = try std.Thread.spawn(.{}, Job.run, .{&jobs[ti]});
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    spawned = 0;
    for (jobs) |j| if (j.err) |e| return e;

    return .{
        .format = .nvfp4,
        .up = try L.put(std.mem.sliceAsBytes(up_host)),
        .down = try L.put(std.mem.sliceAsBytes(down_host)),
        .up_scale = try L.put(std.mem.sliceAsBytes(up_scale)),
        .down_scale = try L.put(std.mem.sliceAsBytes(down_scale)),
        .width = n,
        .dims = k,
        .experts = ne,
        .limit = -c.swiglu_limit, // negative => swigluoai (alpha=1.702, limit=7.0)
    };
}

pub fn loadHeadBf16(L: anytype, gpa: std.mem.Allocator) !weights.Linear {
    const c = &L.w.config;
    const share = L.w.share;
    const ht = try L.expect(weights.prefix ++ "lm_head.weight", .{}, .bf16, &.{ c.vocab, c.hidden });
    const vn = share.vocab.len();
    const raw_u16: [*]align(1) const u16 = @ptrCast(ht.bytes.ptr);
    const slice_u16 = try gpa.alloc(u16, vn * c.hidden);
    defer gpa.free(slice_u16);
    @memcpy(slice_u16, raw_u16[share.vocab.lo * c.hidden ..][0 .. vn * c.hidden]);
    const tiles = try gpa.alloc(u16, cuda.mxfp8.padded(vn) * c.hidden);
    defer gpa.free(tiles);
    cuda.qmmf.packBf16(tiles, slice_u16, vn, c.hidden);
    return .{ .mx = cuda.modelopt.bf16Weight(try L.put(std.mem.sliceAsBytes(tiles)), vn, c.hidden) };
}

pub fn loadAttentionMx(L: anytype, i: u32) !weights.Attention {
    const c = &L.w.config;
    const s = L.w.share;
    const h: usize = c.hidden;
    const D: usize = c.head_dim;
    const q = s.queries(c);
    const kv_lo = s.kv.lo * D;
    const kv_hi = s.kv.hi * D;
    const is_sparse = c.layer[i].sparse;
    var names: [2][96]u8 = undefined;
    const idx_w: ?weights.Mx = if (is_sparse) try L.mx(&.{
        .{ .name = try std.fmt.bufPrint(&names[0], weights.prefix ++ "model.layers.{d}.self_attn.index_q_proj", .{i}), .rows = .{ s.kv.lo * c.index_dim, s.kv.hi * c.index_dim }, .dims = .{ c.index_heads * c.index_dim, h } },
        .{ .name = try std.fmt.bufPrint(&names[1], weights.prefix ++ "model.layers.{d}.self_attn.index_k_proj", .{i}), .dims = .{ c.index_dim, h } },
    }) else null;
    return .{
        .q = .{ .mx = try L.mx(&.{.{ .name = try std.fmt.bufPrint(&names[0], weights.prefix ++ "model.layers.{d}.self_attn.q_proj", .{i}), .rows = .{ q.lo * D, q.hi * D }, .dims = .{ c.heads * D, h } }}) },
        .k = .{ .mx = try L.mx(&.{.{ .name = try std.fmt.bufPrint(&names[0], weights.prefix ++ "model.layers.{d}.self_attn.k_proj", .{i}), .rows = .{ kv_lo, kv_hi }, .dims = .{ c.kv_heads * D, h } }}) },
        .v = .{ .mx = try L.mx(&.{.{ .name = try std.fmt.bufPrint(&names[0], weights.prefix ++ "model.layers.{d}.self_attn.v_proj", .{i}), .rows = .{ kv_lo, kv_hi }, .dims = .{ c.kv_heads * D, h } }}) },
        .o = .{ .mx = try L.mx(&.{.{ .name = try std.fmt.bufPrint(&names[1], weights.prefix ++ "model.layers.{d}.self_attn.o_proj", .{i}), .cols = .{ q.lo * D, q.hi * D }, .dims = .{ h, c.heads * D } }}) },
        .index = idx_w,
        .q_norm = try L.vector(weights.prefix ++ "model.layers.{d}.self_attn.q_norm.weight", .{i}, D),
        .k_norm = try L.vector(weights.prefix ++ "model.layers.{d}.self_attn.k_norm.weight", .{i}, D),
        .iq_norm = if (is_sparse) try L.vector(weights.prefix ++ "model.layers.{d}.self_attn.index_q_norm.weight", .{i}, c.index_dim) else 0,
        .ik_norm = if (is_sparse) try L.vector(weights.prefix ++ "model.layers.{d}.self_attn.index_k_norm.weight", .{i}, c.index_dim) else 0,
    };
}

/// Remote HybridAFD routed MoE on Mac Metal with intra-layer shared-expert overlap & 2-MB ping-pong.
pub fn moeRemote(f: *const fw.Forward, layer_id: usize, m: weights.Moe, R: usize, out_slot: u64) !void {
    const b = f.b;
    const co = &f.w.config;
    const h: usize = co.hidden;
    if (f.w.share.rank != 0) {
        try f.mlp(m.shared, f.w.share.shared.len(), R, b.sy, .f32);
        try packPartial(f.m.afd_pack_partial, f.stream, 0, b.sy, out_slot, R, h);
        return;
    }
    const topk: usize = co.topk;
    const pairs = R * topk;
    const st = f.afd orelse return error.AfdNotConnected;
    const client = st.client;

    try kern.router(&f.m.k, f.stream, b.x, m.router, b.logits32, R, h, co.experts);
    try kern.route(&f.m.k, f.stream, b.logits32, m.bias, b.pick, b.wts, R, co.experts, topk);

    const x_bytes = R * h * 2;
    const ids_bytes = pairs * 4;
    try f.d.check(f.d.api.cuMemcpyDtoHAsync_v2(st.hx.bytes.ptr, b.x, x_bytes, f.stream.handle), "mm3 afd D2H x");
    try f.d.check(f.d.api.cuMemcpyDtoHAsync_v2(st.hids.bytes.ptr, b.pick, ids_bytes, f.stream.handle), "mm3 afd D2H pick");
    try f.d.check(f.d.api.cuMemcpyDtoHAsync_v2(st.hwts.bytes.ptr, b.wts, ids_bytes, f.stream.handle), "mm3 afd D2H wts");
    try f.stream.synchronize();

    const ids_ptr: [*]const i32 = @ptrCast(@alignCast(st.hids.bytes.ptr));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(st.hwts.bytes.ptr));
    const x_ptr: [*]const u16 = @ptrCast(@alignCast(st.hx.bytes.ptr));
    const y_ptr: [*]u16 = @ptrCast(@alignCast(st.hy.bytes.ptr));

    const max_chunk: usize = 2048;
    const allow_pf_pp = afd_mod.envBool("TF_AFD_PINGPONG_PREFILL", false);
    var shared_launched = false;
    var off: usize = 0;
    while (off < R) {
        const chunk = @min(max_chunk, R - off);
        const is_pf = b.prefill or (chunk > 128);
        const can_pp = client.pingpong and (!is_pf or allow_pf_pp) and chunk >= client.pingpong_min_rows and (!is_pf or !client.fp8_wire or chunk >= 2 * afd_mod.AFD_FP8_WIRE_MIN_ROWS);
        if (can_pp) {
            const half = chunk / 2;
            const rem = chunk - half;
            const t_pp0 = afd_mod.nowNs();
            const p0 = try client.sendMoe(0, @intCast(layer_id), @intCast(half), ids_ptr + off * topk, wts_ptr + off * topk, x_ptr + off * h, is_pf);
            const p1 = try client.sendMoe(1, @intCast(layer_id), @intCast(rem), ids_ptr + (off + half) * topk, wts_ptr + (off + half) * topk, x_ptr + (off + half) * h, is_pf);
            if (!shared_launched and client.overlap_shared) {
                try f.mlp(m.shared, f.w.share.shared.len(), R, b.sy, .f32);
                shared_launched = true;
            }
            const m0 = try client.recvMoe(p0, y_ptr + off * h);
            const m1 = try client.recvMoe(p1, y_ptr + (off + half) * h);
            const pp_wall_us = (afd_mod.nowNs() - t_pp0) / 1000;
            const serial_est_us: u64 = @as(u64, m0.mac_wall_us) + @as(u64, m1.mac_wall_us) + 480;
            if (serial_est_us > pp_wall_us) {
                _ = afd_mod.global_stats.total_overlap_saved_us.fetchAdd(serial_est_us - pp_wall_us, .monotonic);
            }
            _ = afd_mod.global_stats.pingpong_calls.fetchAdd(1, .monotonic);
        } else {
            const p0 = try client.sendMoe(0, @intCast(layer_id), @intCast(chunk), ids_ptr + off * topk, wts_ptr + off * topk, x_ptr + off * h, is_pf);
            if (!shared_launched and client.overlap_shared) {
                try f.mlp(m.shared, f.w.share.shared.len(), R, b.sy, .f32);
                shared_launched = true;
            }
            _ = try client.recvMoe(p0, y_ptr + off * h);
        }
        off += chunk;
    }
    if (!shared_launched) {
        try f.mlp(m.shared, f.w.share.shared.len(), R, b.sy, .f32);
    }
    try f.d.check(f.d.api.cuMemcpyHtoDAsync_v2(b.ey, st.hy.bytes.ptr, x_bytes, f.stream.handle), "mm3 afd H2D y");
    try packPartial(f.m.afd_pack_partial, f.stream, b.ey, b.sy, out_slot, R, h);
}
