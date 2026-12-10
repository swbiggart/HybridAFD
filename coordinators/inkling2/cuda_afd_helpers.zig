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
    const client = st.client;
    const x_bytes = rows * hidden * 2;
    const pick_bytes = rows * topk * 4;
    const wts_bytes = rows * topk * 4;

    try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hx.bytes.ptr, x_dev, x_bytes, s.handle), "inkling2 afd DtoH x");
    try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hpick.bytes.ptr, pick_dev, pick_bytes, s.handle), "inkling2 afd DtoH pick");
    try d.check(d.api.cuMemcpyDtoHAsync_v2(st.hwts.bytes.ptr, wts_dev, wts_bytes, s.handle), "inkling2 afd DtoH wts");
    try s.synchronize();

    const ids_ptr: [*]const i32 = @ptrCast(@alignCast(st.hpick.bytes.ptr));
    const wts_ptr: [*]const f32 = @ptrCast(@alignCast(st.hwts.bytes.ptr));
    const x_ptr: [*]const u16 = @ptrCast(@alignCast(st.hx.bytes.ptr));
    const y_ptr: [*]u16 = @ptrCast(@alignCast(st.hy.bytes.ptr));

    const max_chunk: usize = 2048;
    var off: usize = 0;
    while (off < rows) {
        const chunk = @min(max_chunk, rows - off);
        const is_pf = (rows > window_rows) or (chunk > 128);
        const can_pp = client.pingpong and chunk >= client.pingpong_min_rows and
            (!is_pf or !client.fp8_wire or chunk >= 2 * afd_mod.AFD_FP8_WIRE_MIN_ROWS);
        if (can_pp) {
            const half = chunk / 2;
            const rem = chunk - half;
            const t_pp0 = afd_mod.nowNs();
            const p0 = try client.sendMoe(0, layer_id, @intCast(half), ids_ptr + off * topk, wts_ptr + off * topk, x_ptr + off * hidden, is_pf);
            const p1 = try client.sendMoe(1, layer_id, @intCast(rem), ids_ptr + (off + half) * topk, wts_ptr + (off + half) * topk, x_ptr + (off + half) * hidden, is_pf);
            const m0 = try client.recvMoe(p0, y_ptr + off * hidden);
            const m1 = try client.recvMoe(p1, y_ptr + (off + half) * hidden);
            const pp_wall_us = (afd_mod.nowNs() - t_pp0) / 1000;
            const serial_est_us: u64 = @as(u64, m0.mac_wall_us) + @as(u64, m1.mac_wall_us) + 480;
            if (serial_est_us > pp_wall_us) {
                _ = afd_mod.global_stats.total_overlap_saved_us.fetchAdd(serial_est_us - pp_wall_us, .monotonic);
            }
            _ = afd_mod.global_stats.pingpong_calls.fetchAdd(1, .monotonic);
        } else {
            const p0 = try client.sendMoe(0, layer_id, @intCast(chunk), ids_ptr + off * topk, wts_ptr + off * topk, x_ptr + off * hidden, is_pf);
            _ = try client.recvMoe(p0, y_ptr + off * hidden);
        }
        off += chunk;
    }

    try d.check(d.api.cuMemcpyHtoDAsync_v2(out_dev, st.hy.bytes.ptr, x_bytes, s.handle), "inkling2 afd HtoD y");
}
