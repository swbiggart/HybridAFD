// SPDX-License-Identifier: Apache-2.0
//! Pure host-side HybridAFD placement, Engram offload, and layer-routing policy for Tencent/Hy4-flash-FP8.
//! Zero CUDA or Metal dependency so unit tests execute on every CI host via `zig build test-common`.
const std = @import("std");

pub const TOTAL_LAYERS: usize = 42;
pub const DENSE_PREFIX_LAYERS: usize = 1; // Layer 0 is dense; layers 1..41 are LatentMoE.
pub const DEFAULT_LOCAL_LAYERS: u32 = 8;

pub const EngramMode = enum {
    nvme,
    resident,
};

/// Returns true when HybridAFD remote MoE offload is enabled via `TF_AFD_REMOTE`.
pub fn isEnabled() bool {
    return std.c.getenv("TF_AFD_REMOTE") != null;
}

fn envU32(name: [:0]const u8, default_val: u32) u32 {
    const raw = std.c.getenv(name) orelse return default_val;
    return std.fmt.parseInt(u32, std.mem.span(raw), 10) catch default_val;
}

/// Configured GPU-local layer count `K` (`0..K-1` local, `K..41` remote on Mac Metal 4 worker).
/// Returns null when `TF_AFD_REMOTE` is unset (standard all-local execution).
/// Dense Layer 0 always stays local on GPU (`K >= 1`).
pub fn configuredLocalLayers() ?u32 {
    if (!isEnabled()) return null;
    const raw = envU32("TF_AFD_LOCAL_LAYERS", DEFAULT_LOCAL_LAYERS);
    return @max(@as(u32, DENSE_PREFIX_LAYERS), @min(raw, @as(u32, TOTAL_LAYERS)));
}

/// Explicit 64-bit residency mask (`bit L == 1` => layer `L` routed experts resident on GPU).
/// Returns null when `TF_AFD_REMOTE` is unset (all layers local).
pub fn configuredLocalMask(total_layers: usize) ?u64 {
    if (!isEnabled()) return null;
    const cap: usize = @min(total_layers, 64);
    if (std.c.getenv("TF_AFD_LOCAL_MASK")) |ev| {
        const parsed = std.fmt.parseInt(u64, std.mem.span(ev), 0) catch 0;
        if (parsed != 0) return parsed | 0x1; // Layer 0 dense always local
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
    // Dense layer 0 never runs remote routed MoE
    return (all_mask & ~local_mask) & ~@as(u64, 0x1);
}

pub fn isLocalLayerFromMask(layer_idx: usize, local_mask: ?u64) bool {
    const mask = local_mask orelse return true;
    if (layer_idx < DENSE_PREFIX_LAYERS) return true;
    if (layer_idx >= 64) return true;
    return ((mask >> @intCast(layer_idx)) & 1) != 0;
}

pub fn isLocalLayer(layer_idx: usize) bool {
    return isLocalLayerFromMask(layer_idx, configuredLocalMask(TOTAL_LAYERS));
}

pub fn countRemoteLayers(total_layers: usize, local_mask: u64) u32 {
    return @popCount(remoteMaskFromLocal(total_layers, local_mask));
}

/// Resolve Hy4-flash Engram residency from explicit `TF_HY4_ENGRAM_MODE` ("0"/"1"/"nvme"/"resident")
/// or HybridAFD's `AFD_ENGRAM_OFFLOAD` ("auto"|"rtx_ram"|"nvme"|"l14_nvme"|"resident").
/// Explicit `TF_HY4_ENGRAM_MODE` takes precedence; default is `.nvme` (`<= 8 GiB` host RAM).
pub fn resolveEngramMode(tf_hy4_env: ?[]const u8, afd_offload_env: ?[]const u8) EngramMode {
    if (tf_hy4_env) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "resident") or std.ascii.eqlIgnoreCase(s, "ram")) {
            return .resident;
        }
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "nvme")) {
            return .nvme;
        }
    }
    if (afd_offload_env) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "rtx_ram") or std.ascii.eqlIgnoreCase(s, "resident") or std.ascii.eqlIgnoreCase(s, "ram")) {
            return .resident;
        }
        // "auto", "nvme", "l14_nvme" all default to async NVMe (zero 256 GB host RAM requirement).
        return .nvme;
    }
    return .nvme;
}

pub fn smSupported(sm: u32) bool {
    return sm == 120 or sm == 121;
}

test "hy4_flash afd_policy: prefix masks keep dense L0 local and split L1..41 cleanly" {
    const m1 = prefixLocalMask(42, 0);
    try std.testing.expectEqual(@as(u64, 0x1), m1);
    try std.testing.expect(isLocalLayerFromMask(0, m1));
    try std.testing.expect(!isLocalLayerFromMask(1, m1));
    try std.testing.expectEqual(@as(u32, 41), countRemoteLayers(42, m1));

    const m8 = prefixLocalMask(42, 8);
    try std.testing.expectEqual(@as(u64, 0xFF), m8);
    try std.testing.expect(isLocalLayerFromMask(7, m8));
    try std.testing.expect(!isLocalLayerFromMask(8, m8));
    try std.testing.expectEqual(@as(u32, 34), countRemoteLayers(42, m8));
    try std.testing.expectEqual(@as(u64, ((@as(u64, 1) << 42) - 1) & ~@as(u64, 0xFF)), remoteMaskFromLocal(42, m8));

    const m42 = prefixLocalMask(42, 42);
    try std.testing.expectEqual(@as(u32, 0), countRemoteLayers(42, m42));
}

test "hy4_flash afd_policy: Engram offload resolution honors TF_HY4_ENGRAM_MODE and AFD_ENGRAM_OFFLOAD" {
    try std.testing.expectEqual(EngramMode.nvme, resolveEngramMode(null, null));
    try std.testing.expectEqual(EngramMode.nvme, resolveEngramMode(null, "auto"));
    try std.testing.expectEqual(EngramMode.nvme, resolveEngramMode(null, "nvme"));
    try std.testing.expectEqual(EngramMode.nvme, resolveEngramMode(null, "l14_nvme"));
    try std.testing.expectEqual(EngramMode.resident, resolveEngramMode(null, "rtx_ram"));
    try std.testing.expectEqual(EngramMode.resident, resolveEngramMode("1", "nvme"));
    try std.testing.expectEqual(EngramMode.nvme, resolveEngramMode("0", "rtx_ram"));
}

test "hy4_flash afd_policy: Blackwell sm_120 and GB10 sm_121 both admitted" {
    try std.testing.expect(smSupported(120));
    try std.testing.expect(smSupported(121));
    try std.testing.expect(!smSupported(86));
    try std.testing.expect(!smSupported(89));
}
