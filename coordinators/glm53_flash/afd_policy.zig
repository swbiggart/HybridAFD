// SPDX-License-Identifier: Apache-2.0
//! Pure host-side HybridAFD placement, FP8-B128 config detection, and route-packing policy
//! for `zai-org/GLM-5.3-Flash` (`glm5_next` / `glm5_next_text`).
//! Zero CUDA or Metal dependency so unit tests execute on every CI host via `zig build test-common`.
const std = @import("std");

pub const TOTAL_LAYERS: usize = 45;
pub const DENSE_PREFIX_LAYERS: usize = 3; // Layers 0..2 are dense; layers 3..44 are routed MoE (layer 45 is MTP-1).
pub const DEFAULT_LOCAL_LAYERS: u32 = 4;

/// Returns true when HybridAFD remote MoE offload is enabled via `TF_AFD_REMOTE`.
pub fn isEnabled() bool {
    return std.c.getenv("TF_AFD_REMOTE") != null;
}

fn envU32(name: [:0]const u8, default_val: u32) u32 {
    const raw = std.c.getenv(name) orelse return default_val;
    return std.fmt.parseInt(u32, std.mem.span(raw), 10) catch default_val;
}

/// Configured GPU-local layer count `K` (`0..K-1` local, `K..44` remote on Mac Metal 4 worker).
/// Dense prefix layers `0..2` always stay local on GPU (`K >= 3`).
pub fn configuredLocalLayers() ?u32 {
    if (!isEnabled()) return null;
    const raw = envU32("TF_AFD_LOCAL_LAYERS", DEFAULT_LOCAL_LAYERS);
    return @max(@as(u32, DENSE_PREFIX_LAYERS), @min(raw, @as(u32, TOTAL_LAYERS)));
}

const DENSE_MASK: u64 = (@as(u64, 1) << DENSE_PREFIX_LAYERS) - 1; // 0x7 (layers 0, 1, 2)

/// Explicit 64-bit residency mask (`bit L == 1` => layer `L` routed experts resident on GPU).
/// Returns null when `TF_AFD_REMOTE` is unset (all layers local).
pub fn configuredLocalMask(total_layers: usize) ?u64 {
    if (!isEnabled()) return null;
    const cap: usize = @min(total_layers, 64);
    if (std.c.getenv("TF_AFD_LOCAL_MASK")) |ev| {
        const parsed = std.fmt.parseInt(u64, std.mem.span(ev), 0) catch 0;
        if (parsed != 0) return parsed | DENSE_MASK;
    }
    const k = @min(@as(usize, configuredLocalLayers() orelse DEFAULT_LOCAL_LAYERS), cap);
    return prefixLocalMask(cap, k);
}

pub fn prefixLocalMask(total_layers: usize, local_layers: usize) u64 {
    const cap = @min(total_layers, 64);
    const k = @max(@min(DENSE_PREFIX_LAYERS, cap), @min(local_layers, cap));
    if (k >= 64) return std.math.maxInt(u64);
    return (@as(u64, 1) << @intCast(k)) - 1;
}

pub fn remoteMaskFromLocal(total_layers: usize, local_mask: u64) u64 {
    const cap = @min(total_layers, 64);
    const all_mask: u64 = if (cap >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(cap)) - 1;
    // Dense layers 0..2 never run remote routed MoE
    return (all_mask & ~local_mask) & ~DENSE_MASK;
}

/// Returns true when layer `layer_idx` stays local on GPU.
/// Dense layers `0..2` and the MTP layer (`layer_idx >= total_layers`, i.e. 45) ALWAYS stay local
/// so the coordinator never dispatches out-of-range layer IDs to the Mac worker (`0..44`).
pub fn isLocalLayerFromMask(layer_idx: usize, total_layers: usize, local_mask: ?u64) bool {
    const mask = local_mask orelse return true;
    if (layer_idx < DENSE_PREFIX_LAYERS) return true;
    if (layer_idx >= total_layers or layer_idx >= 64) return true;
    return ((mask >> @intCast(layer_idx)) & 1) != 0;
}

pub fn isLocalLayer(layer_idx: usize) bool {
    return isLocalLayerFromMask(layer_idx, TOTAL_LAYERS, configuredLocalMask(TOTAL_LAYERS));
}

pub fn countRemoteLayers(total_layers: usize, local_mask: u64) u32 {
    return @popCount(remoteMaskFromLocal(total_layers, local_mask));
}

/// Detect Hugging Face block-128 FP8 (`quant_method: "fp8"`, `weight_block_size: [128, 128]`),
/// as shipped in official `zai-org/GLM-5.3-Flash`.
pub fn isHfFp8Config(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const Qc = struct {
        quant_method: ?[]const u8 = null,
        weight_block_size: ?[]const u32 = null,
    };
    const Root = struct {
        quantization_config: ?Qc = null,
        text_config: ?struct { quantization_config: ?Qc = null } = null,
    };
    const parsed = std.json.parseFromSlice(Root, gpa, config_json, .{ .ignore_unknown_fields = true }) catch return false;
    defer parsed.deinit();
    const qc = parsed.value.quantization_config orelse (if (parsed.value.text_config) |tc| tc.quantization_config else null) orelse return false;
    const method = qc.quant_method orelse return false;
    if (!std.ascii.eqlIgnoreCase(method, "fp8")) return false;
    const bs = qc.weight_block_size orelse return false;
    return bs.len == 2 and bs[0] == 128 and bs[1] == 128;
}

/// Pack GLM's `(top_k + 1)`-strided `(ids, wts)` buffers (where slot `top_k` is the shared expert)
/// into tight `top_k`-strided buffers for the AFD3 wire protocol.
pub fn packRoutedStrided(
    rows: usize,
    top_k: usize,
    src_ids: []const i32,
    src_wts: []const f32,
    dst_ids: []i32,
    dst_wts: []f32,
) void {
    const stride = top_k + 1;
    for (0..rows) |r| {
        @memcpy(dst_ids[r * top_k ..][0..top_k], src_ids[r * stride ..][0..top_k]);
        @memcpy(dst_wts[r * top_k ..][0..top_k], src_wts[r * stride ..][0..top_k]);
    }
}

test "glm53_flash afd_policy: dense L0..2 and MTP L45 stay local while L[K..44] offload" {
    const m3 = prefixLocalMask(45, 0);
    try std.testing.expectEqual(@as(u64, 0x7), m3);
    try std.testing.expect(isLocalLayerFromMask(0, 45, m3));
    try std.testing.expect(isLocalLayerFromMask(2, 45, m3));
    try std.testing.expect(!isLocalLayerFromMask(3, 45, m3));
    try std.testing.expect(!isLocalLayerFromMask(44, 45, m3));
    try std.testing.expect(isLocalLayerFromMask(45, 45, m3)); // MTP layer 45 stays local
    try std.testing.expectEqual(@as(u32, 42), countRemoteLayers(45, m3));

    const m10 = prefixLocalMask(45, 10);
    try std.testing.expectEqual(@as(u64, 0x3FF), m10);
    try std.testing.expect(isLocalLayerFromMask(9, 45, m10));
    try std.testing.expect(!isLocalLayerFromMask(10, 45, m10));
    try std.testing.expectEqual(@as(u32, 35), countRemoteLayers(45, m10));
}

test "glm53_flash afd_policy: detects zai-org/GLM-5.3-Flash HF FP8-B128 config.json" {
    const gpa = std.testing.allocator;
    const hf_fp8 =
        \\{"model_type": "glm5_next", "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}}
    ;
    try std.testing.expect(isHfFp8Config(gpa, hf_fp8));
    const modelopt =
        \\{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    ;
    try std.testing.expect(!isHfFp8Config(gpa, modelopt));
    const per_tensor_fp8 =
        \\{"quantization_config": {"quant_method": "fp8"}}
    ;
    try std.testing.expect(!isHfFp8Config(gpa, per_tensor_fp8));
}

test "glm53_flash afd_policy: packRoutedStrided drops shared slot top_k cleanly" {
    const src_ids = [_]i32{ 10, 20, 288, 30, 40, 288 };
    const src_wts = [_]f32{ 0.5, 1.5, 1.0, 0.25, 0.75, 1.0 };
    var dst_ids: [4]i32 = undefined;
    var dst_wts: [4]f32 = undefined;
    packRoutedStrided(2, 2, &src_ids, &src_wts, &dst_ids, &dst_wts);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40 }, &dst_ids);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 1.5, 0.25, 0.75 }, &dst_wts);
}
