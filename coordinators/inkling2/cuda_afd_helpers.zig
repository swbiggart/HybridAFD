// SPDX-License-Identifier: Apache-2.0
//! HybridAFD helper routines for Thinking Machines Inkling-2 remote NVFP4/MXFP8 MoE offload and host-RAM snapshots.
const std = @import("std");
const cuda = @import("cuda");
const afd_mod = @import("cuda_afd.zig");

/// Return true when backbone layer `layer_id` should execute its routed MoE remotely on Mac.
pub inline fn shouldOffloadLayer(layer_id: usize, local_mask: u128) bool {
    return !afd_mod.isLocalLayer(layer_id, local_mask);
}

/// Default to pinned Host-RAM prompt-cache snapshots under AFD so GPU VRAM stays dedicated to KV cache.
pub fn useHostSnaps(afd_active: bool) bool {
    return afd_mod.envBool("TF_INKLING2_HOST_SNAPS", afd_active);
}

/// Remote Mac Metal routed MoE offload with 2-MB ping-pong chunking (C=2..N & prefill).
///
/// Expected device buffer pointers:
///   - `x_dev`:    BF16 `[rows, hidden]` post-AttnRes/mlp_norm activations
///   - `pick_dev`: INT32 `[rows, topk]` router expert picks from `tf_ink2_topk`
///   - `wts_dev`:  FP32 `[rows, topk]` router weights (pre-scaled by `route_scale = 8.0`)
///   - `out_dev`:  BF16 `[rows, hidden]` destination buffer for combined routed-MoE output
pub fn runRemote(
    st: *afd_mod.State,
    d: *const cuda.Driver,
    s: cuda.Stream,
    layer_id: u16,
    hidden: usize,
    topk: usize,
    rows: usize,
    window_rows: usize,
    x_dev: u64,
    pick_dev: u64,
    wts_dev: u64,
    out_dev: u64,
) !void {
    if (rows == 0) return;
    if (rows > st.max_rows) return error.AfdRowsExceedBuffer;
    const afd_pipe = afd_mod.pipeline;
    const client = st.client;
    const ids_ptr: [*]const i32 = @ptrCast(@alignCast(st.hpick.bytes.ptr));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(st.hwts.bytes.ptr));
    const x_ptr: [*]const u16 = @ptrCast(@alignCast(st.hx.bytes.ptr));
    const y_ptr: [*]u16 = @ptrCast(@alignCast(st.hy.bytes.ptr));

    const pipe_cfg = client.pipelineConfig();
    var pipe = afd_pipe.TwoLanePipeline(afd_mod.PendingRpc).init(client.pingpong);

    const max_chunk: usize = 2048;
    var off: usize = 0;
    while (off < rows) {
        const chunk = @min(max_chunk, rows - off);
        const is_pf = (rows > window_rows) or (chunk > 128);
        const can_pp = pipe_cfg.canInterleave(chunk, is_pf, client.fp8_wire);
        const ranges = afd_pipe.splitRows(chunk, pipe_cfg.min_rows, can_pp);

        const Hooks = struct {
            drv: *const cuda.Driver,
            stream: cuda.Stream,
            st_ptr: *afd_mod.State,
            client_ptr: *afd_mod.Client,
            hidden_dim: usize,
            k_top: usize,
            chunk_off: usize,
            is_prefill: bool,
            x_d: u64,
            pick_d: u64,
            wts_d: u64,
            out_d: u64,
            i_ptr: [*]const i32,
            w_ptr: [*]const f32,
            x_p: [*]const u16,
            y_p: [*]u16,

            pub fn gpuPrepLane(hk: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                const abs_row = hk.chunk_off + lane.row0;
                const x_off_b = abs_row * hk.hidden_dim * 2;
                const x_b = lane.rows * hk.hidden_dim * 2;
                const pick_off_b = abs_row * hk.k_top * 4;
                const pick_b = lane.rows * hk.k_top * 4;
                try hk.drv.check(hk.drv.api.cuMemcpyDtoHAsync_v2(hk.st_ptr.hx.bytes.ptr + x_off_b, hk.x_d + x_off_b, x_b, hk.stream.handle), "inkling2 afd DtoH x");
                try hk.drv.check(hk.drv.api.cuMemcpyDtoHAsync_v2(hk.st_ptr.hpick.bytes.ptr + pick_off_b, hk.pick_d + pick_off_b, pick_b, hk.stream.handle), "inkling2 afd DtoH pick");
                try hk.drv.check(hk.drv.api.cuMemcpyDtoHAsync_v2(hk.st_ptr.hwts.bytes.ptr + pick_off_b, hk.wts_d + pick_off_b, pick_b, hk.stream.handle), "inkling2 afd DtoH wts");
                try hk.stream.synchronize();
            }

            pub fn sendMoe(hk: *@This(), lid: usize, lane: afd_pipe.LaneRange) !afd_mod.PendingRpc {
                const abs_row = hk.chunk_off + lane.row0;
                return hk.client_ptr.sendMoe(
                    lane.lane,
                    @intCast(lid),
                    @intCast(lane.rows),
                    hk.i_ptr + abs_row * hk.k_top,
                    hk.w_ptr + abs_row * hk.k_top,
                    hk.x_p + abs_row * hk.hidden_dim,
                    hk.is_prefill,
                );
            }

            pub fn gpuShared(_: *@This(), _: usize, _: afd_pipe.LaneRange) !void {}

            pub fn recvMoe(hk: *@This(), _: usize, lane: afd_pipe.LaneRange, tok: afd_mod.PendingRpc) !void {
                const abs_row = hk.chunk_off + lane.row0;
                _ = try hk.client_ptr.recvMoe(tok, hk.y_p + abs_row * hk.hidden_dim);
            }

            pub fn gpuFinishLane(hk: *@This(), _: usize, lane: afd_pipe.LaneRange) !void {
                const abs_row = hk.chunk_off + lane.row0;
                const y_off_b = abs_row * hk.hidden_dim * 2;
                const y_b = lane.rows * hk.hidden_dim * 2;
                try hk.drv.check(hk.drv.api.cuMemcpyHtoDAsync_v2(hk.out_d + y_off_b, hk.st_ptr.hy.bytes.ptr + y_off_b, y_b, hk.stream.handle), "inkling2 afd HtoD y");
            }
        };

        var hooks: Hooks = .{
            .drv = d,
            .stream = s,
            .st_ptr = st,
            .client_ptr = client,
            .hidden_dim = hidden,
            .k_top = topk,
            .chunk_off = off,
            .is_prefill = is_pf,
            .x_d = x_dev,
            .pick_d = pick_dev,
            .wts_d = wts_dev,
            .out_d = out_dev,
            .i_ptr = ids_ptr,
            .w_ptr = wts_ptr,
            .x_p = x_ptr,
            .y_p = y_ptr,
        };
        _ = try pipe.stepLayerTwoLane(layer_id, ranges, &hooks, &afd_mod.global_stats);
        off += chunk;
    }
}
