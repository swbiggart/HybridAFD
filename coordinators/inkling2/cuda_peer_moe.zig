// SPDX-License-Identifier: Apache-2.0
//! Single-process peer-GPU local MoE engine for Inkling-2 (2x RTX PRO 6000 / 2x sm_120).
//!
//! Offloads a disjoint layer mask (`TF_AFD_PEER_LAYER_MASK`, e.g. `1-3,42-47`) onto a
//! second local CUDA GPU (`TF_AFD_PEER_GPU`, default `1`) inside the same coordinator
//! process. Transfers only `[rows, hidden]` BF16 activations + `[rows, topk]` routing
//! indices/weights (~37 KiB at B=4) over PCIe Gen5 P2P (`cuMemcpyPeerAsync`, with
//! automatic synchronous host-staging fallback) and runs the exact same `modelopt.run`
//! CUDA kernel bit-for-bit on GPU 1.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const modelopt = @import("modelopt.zig");
const experts = @import("experts.zig");
const afd = @import("cuda_afd.zig");

const R = cuda.abi.Result;
const DevicePtr = cuda.abi.DevicePtr;
const CtxHandle = cuda.abi.Context;
const StreamHandle = cuda.abi.Stream;

const PeerApi = struct {
    lib: std.DynLib,
    cuDeviceCanAccessPeer: *const fn (*c_int, cuda.abi.Device, cuda.abi.Device) callconv(.c) R,
    cuCtxEnablePeerAccess: *const fn (CtxHandle, c_uint) callconv(.c) R,
    cuMemcpyPeerAsync: *const fn (DevicePtr, CtxHandle, DevicePtr, CtxHandle, usize, StreamHandle) callconv(.c) R,

    fn load() ?PeerApi {
        var lib = std.DynLib.open("libcuda.so.1") catch return null;
        const can_fn = lib.lookup(*const fn (*c_int, cuda.abi.Device, cuda.abi.Device) callconv(.c) R, "cuDeviceCanAccessPeer") orelse {
            lib.close();
            return null;
        };
        const en_fn = lib.lookup(*const fn (CtxHandle, c_uint) callconv(.c) R, "cuCtxEnablePeerAccess") orelse {
            lib.close();
            return null;
        };
        const cp_fn = lib.lookup(*const fn (DevicePtr, CtxHandle, DevicePtr, CtxHandle, usize, StreamHandle) callconv(.c) R, "cuMemcpyPeerAsync") orelse {
            lib.close();
            return null;
        };
        return .{
            .lib = lib,
            .cuDeviceCanAccessPeer = can_fn,
            .cuCtxEnablePeerAccess = en_fn,
            .cuMemcpyPeerAsync = cp_fn,
        };
    }

    fn deinit(self: *PeerApi) void {
        self.lib.close();
    }
};

/// Unmanaged GPU-1 device allocation (bypasses GPU 0's `cuda.memory` budget tracker so GPU 0 KV sizing stays exact).
const RawBuf = struct {
    d: *const cuda.Driver,
    ptr: DevicePtr = 0,
    len: usize = 0,

    fn alloc(d: *const cuda.Driver, len: usize) !RawBuf {
        const bytes = @max(len, 256);
        var ptr: DevicePtr = 0;
        try d.check(d.api.cuMemAlloc_v2(&ptr, bytes), "cuMemAlloc(peer)");
        return .{ .d = d, .ptr = ptr, .len = bytes };
    }

    fn free(self: *RawBuf) void {
        if (self.ptr != 0) {
            _ = self.d.api.cuMemFree_v2(self.ptr);
            self.ptr = 0;
            self.len = 0;
        }
    }

    pub fn upload(self: *const RawBuf, off: usize, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(self.ptr + off, bytes.ptr, bytes.len), "cuMemcpyHtoD(peer)");
    }
};

const PeerLoader = struct {
    arena: RawBuf,
    used: usize = 0,

    pub fn alloc(l: *PeerLoader, len: usize) !u64 {
        const at = std.mem.alignForward(usize, l.used, 256);
        const end = try std.math.add(usize, at, len);
        if (end > l.arena.len) return error.PeerWeightsOverflow;
        l.used = end;
        return l.arena.ptr + at;
    }

    pub fn put(l: *PeerLoader, bytes: []const u8) !u64 {
        const p = try l.alloc(bytes.len);
        try l.arena.upload(p - l.arena.ptr, bytes);
        return p;
    }
};

fn peerCheckpointBytes(ck: *const core.Checkpoint, peer_mask: u128) !usize {
    var total: usize = 0;
    for (ck.files.items) |file| for (file.names.keys(), file.names.values()) |name, entry| {
        if (!std.mem.startsWith(u8, name, "model.llm.layers.")) continue;
        const rest = name["model.llm.layers.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse continue;
        if (!std.mem.startsWith(u8, rest[dot + 1 ..], "mlp.experts.")) continue;
        const li = std.fmt.parseInt(usize, rest[0..dot], 10) catch continue;
        if (!afd.isLocalLayer(li, peer_mask)) continue;
        const padded = std.mem.alignForward(usize, entry.end - entry.begin, 256);
        total = try std.math.add(usize, total, padded);
    };
    return total;
}

pub fn installRoutePlan(d: *const cuda.Driver, kernels: *modelopt.Kernels) !cuda.Module {
    var plan_mod = try cuda.Module.load(d, @import("inkling_route_fatbin").bytes);
    errdefer plan_mod.unload();
    kernels.plan = try plan_mod.function("afd_inkling_route_plan");
    return plan_mod;
}

pub const State = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    primary_ctx: cuda.Context,
    peer_ctx: cuda.Context,
    peer_ordinal: c_int,
    peer_stream: cuda.Stream,
    peer_kernels: modelopt.Kernels,
    route_mod: cuda.Module,
    peer_api: ?PeerApi = null,
    p2p_enabled: bool = false,
    peer_mask: u128,
    hidden: usize,
    topk: usize,
    max_rows: usize,
    arena: RawBuf,
    x_buf: RawBuf,
    pick_buf: RawBuf,
    wts_buf: RawBuf,
    out_buf: RawBuf,
    scratch_buf: RawBuf,
    host_stage: []u8 = &.{},
    layers: []modelopt.Layer,
    peer_vram_bytes: usize,

    pub fn init(
        gpa: std.mem.Allocator,
        primary_ctx: *const cuda.Context,
        ck: *core.Checkpoint,
        c: *const config.Config,
        p: plan_.Plan,
        peer_mask: u128,
        max_rows: usize,
    ) !*State {
        const d = primary_ctx.d;
        const ordinal_u32 = afd.envU32("TF_AFD_PEER_GPU", 1);
        if (ordinal_u32 > std.math.maxInt(c_int)) return error.InvalidPeerGpuOrdinal;
        const ordinal: c_int = @intCast(ordinal_u32);
        const total_w = try peerCheckpointBytes(ck, peer_mask);
        if (total_w == 0) return error.EmptyPeerLayerMask;

        var peer_ctx = try cuda.Context.init(d, ordinal);
        errdefer {
            primary_ctx.makeCurrent() catch {};
            peer_ctx.deinit();
        }
        // Switch back to GPU 0 on any exit path.
        defer primary_ctx.makeCurrent() catch {};
        if (peer_ctx.device == primary_ctx.device) return error.PeerGpuSameAsPrimary;

        var peer_api = PeerApi.load();
        errdefer if (peer_api) |*pa| pa.deinit();
        var p2p_ok = false;
        if (peer_api) |*pa| {
            var can01: c_int = 0;
            var can10: c_int = 0;
            if (pa.cuDeviceCanAccessPeer(&can01, primary_ctx.device, peer_ctx.device) == cuda.abi.success and
                pa.cuDeviceCanAccessPeer(&can10, peer_ctx.device, primary_ctx.device) == cuda.abi.success and
                can01 != 0 and can10 != 0)
            {
                // Enable bidirectional P2P (ignore already-enabled status code 704).
                const r10 = pa.cuCtxEnablePeerAccess(primary_ctx.handle, 0);
                try primary_ctx.makeCurrent();
                const r01 = pa.cuCtxEnablePeerAccess(peer_ctx.handle, 0);
                try peer_ctx.makeCurrent();
                if ((r10 == cuda.abi.success or r10 == 704) and
                    (r01 == cuda.abi.success or r01 == 704))
                {
                    p2p_ok = true;
                }
            }
        }

        const sms: usize = @intCast(try peer_ctx.attribute(.multiprocessor_count));
        var peer_kernels = try modelopt.Kernels.load(d, sms);
        errdefer peer_kernels.unload();
        var route_mod = try installRoutePlan(d, &peer_kernels);
        errdefer route_mod.unload();
        var peer_stream = try cuda.Stream.init(d, true);
        errdefer peer_stream.deinit();

        const h: usize = c.text.hidden;
        const topk: usize = c.text.topk;
        const scratch_len = try modelopt.scratchBytes(max_rows, topk, h, c.text.expert_inter);
        var arena = try RawBuf.alloc(d, total_w);
        errdefer arena.free();
        var x_buf = try RawBuf.alloc(d, max_rows * h * 2);
        errdefer x_buf.free();
        var pick_buf = try RawBuf.alloc(d, max_rows * topk * 4);
        errdefer pick_buf.free();
        var wts_buf = try RawBuf.alloc(d, max_rows * topk * 4);
        errdefer wts_buf.free();
        var out_buf = try RawBuf.alloc(d, max_rows * h * 2);
        errdefer out_buf.free();
        var scratch_buf = try RawBuf.alloc(d, scratch_len);
        errdefer scratch_buf.free();

        const layers = try gpa.alloc(modelopt.Layer, c.text.layers);
        errdefer gpa.free(layers);
        @memset(layers, std.mem.zeroes(modelopt.Layer));

        var loader: PeerLoader = .{ .arena = arena };
        var n_peer_layers: usize = 0;
        for (0..c.text.layers) |li| {
            if (!afd.isLocalLayer(li, peer_mask)) continue;
            const fmt: modelopt.Format = switch (p.layers[li].precision) {
                .nvfp4 => .nvfp4,
                .mxfp8 => .mxfp8,
                else => return error.UnsupportedExpertFormat,
            };
            var prefix: [96]u8 = undefined;
            layers[li] = try modelopt.load(
                &loader,
                ck,
                try std.fmt.bufPrint(&prefix, "model.llm.layers.{d}.mlp.experts.", .{li}),
                fmt,
                c.text.experts,
                c.text.hidden,
                c.text.expert_inter,
            );
            n_peer_layers += 1;
        }

        const stage_bytes = if (p2p_ok) 0 else @max(max_rows * h * 2, max_rows * topk * 4);
        const host_stage: []u8 = if (stage_bytes > 0) try gpa.alloc(u8, stage_bytes) else &.{};
        errdefer if (host_stage.len > 0) gpa.free(host_stage);

        const peer_vram = arena.len + x_buf.len + pick_buf.len + wts_buf.len + out_buf.len + scratch_buf.len;
        const st = try gpa.create(State);
        st.* = .{
            .gpa = gpa,
            .d = d,
            .primary_ctx = primary_ctx.*,
            .peer_ctx = peer_ctx,
            .peer_ordinal = ordinal,
            .peer_stream = peer_stream,
            .peer_kernels = peer_kernels,
            .route_mod = route_mod,
            .peer_api = peer_api,
            .p2p_enabled = p2p_ok,
            .peer_mask = peer_mask,
            .hidden = h,
            .topk = topk,
            .max_rows = max_rows,
            .arena = arena,
            .x_buf = x_buf,
            .pick_buf = pick_buf,
            .wts_buf = wts_buf,
            .out_buf = out_buf,
            .scratch_buf = scratch_buf,
            .host_stage = host_stage,
            .layers = layers,
            .peer_vram_bytes = peer_vram,
        };
        std.log.info(
            "[inkling2-peer] Loaded {d} peer MoE layer(s) on CUDA device {d} (mask=0x{x}, weights={d:.2} GiB, total={d:.2} GiB, p2p={any})",
            .{
                n_peer_layers,
                ordinal,
                @as(u64, @truncate(peer_mask)),
                @as(f64, @floatFromInt(arena.len)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(peer_vram)) / (1024.0 * 1024.0 * 1024.0),
                p2p_ok,
            },
        );
        return st;
    }

    pub fn deinit(self: *State) void {
        self.peer_ctx.makeCurrent() catch {};
        self.peer_stream.synchronize() catch {};
        self.scratch_buf.free();
        self.out_buf.free();
        self.wts_buf.free();
        self.pick_buf.free();
        self.x_buf.free();
        self.arena.free();
        self.peer_stream.deinit();
        self.peer_kernels.unload();
        self.route_mod.unload();
        self.peer_ctx.deinit();
        self.primary_ctx.makeCurrent() catch {};
        if (self.peer_api) |*pa| pa.deinit();
        if (self.host_stage.len > 0) self.gpa.free(self.host_stage);
        self.gpa.free(self.layers);
        const gpa = self.gpa;
        gpa.destroy(self);
    }

    pub inline fn hasLayer(self: *const State, layer_id: usize) bool {
        return afd.isLocalLayer(layer_id, self.peer_mask);
    }

    fn copyPrimaryToPeer(self: *State, dst_peer: DevicePtr, src_primary: DevicePtr, bytes: usize) !void {
        if (self.p2p_enabled) {
            const pa = &self.peer_api.?;
            try self.d.check(
                pa.cuMemcpyPeerAsync(dst_peer, self.peer_ctx.handle, src_primary, self.primary_ctx.handle, bytes, self.peer_stream.handle),
                "cuMemcpyPeerAsync(0->1)",
            );
            return;
        }
        try self.primary_ctx.makeCurrent();
        try self.d.check(self.d.api.cuMemcpyDtoH_v2(self.host_stage.ptr, src_primary, bytes), "cuMemcpyDtoH(peer)");
        try self.peer_ctx.makeCurrent();
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(dst_peer, self.host_stage.ptr, bytes), "cuMemcpyHtoD(peer)");
    }

    fn copyPeerToPrimary(self: *State, dst_primary: DevicePtr, src_peer: DevicePtr, bytes: usize) !void {
        if (self.p2p_enabled) {
            const pa = &self.peer_api.?;
            try self.d.check(
                pa.cuMemcpyPeerAsync(dst_primary, self.primary_ctx.handle, src_peer, self.peer_ctx.handle, bytes, self.peer_stream.handle),
                "cuMemcpyPeerAsync(1->0)",
            );
            return;
        }
        try self.peer_stream.synchronize();
        try self.d.check(self.d.api.cuMemcpyDtoH_v2(self.host_stage.ptr, src_peer, bytes), "cuMemcpyDtoH(peer-out)");
        try self.primary_ctx.makeCurrent();
        try self.d.check(self.d.api.cuMemcpyHtoD_v2(dst_primary, self.host_stage.ptr, bytes), "cuMemcpyHtoD(peer-out)");
    }

    pub fn runLayer(
        self: *State,
        primary_stream: cuda.Stream,
        layer_id: usize,
        caps: experts.Caps,
        x_dev: DevicePtr,
        pick_dev: DevicePtr,
        wts_dev: DevicePtr,
        out_dev: DevicePtr,
        rows: usize,
    ) !void {
        if (rows == 0 or rows > self.max_rows) return error.PeerRowsOutOfRange;
        // Wait for GPU 0 attention/router outputs before peer read.
        try primary_stream.synchronize();

        try self.peer_ctx.makeCurrent();
        defer self.primary_ctx.makeCurrent() catch {};

        const x_bytes = rows * self.hidden * 2;
        const r_bytes = rows * self.topk * 4;
        try self.copyPrimaryToPeer(self.x_buf.ptr, x_dev, x_bytes);
        try self.copyPrimaryToPeer(self.pick_buf.ptr, pick_dev, r_bytes);
        try self.copyPrimaryToPeer(self.wts_buf.ptr, wts_dev, r_bytes);

        try modelopt.run(
            &self.peer_kernels,
            self.peer_stream,
            self.layers[layer_id],
            caps,
            self.x_buf.ptr,
            self.hidden,
            self.pick_buf.ptr,
            self.wts_buf.ptr,
            rows,
            self.topk,
            self.out_buf.ptr,
            self.scratch_buf.ptr,
        );

        try self.copyPeerToPrimary(out_dev, self.out_buf.ptr, x_bytes);
        if (self.p2p_enabled) try self.peer_stream.synchronize();
    }
};
