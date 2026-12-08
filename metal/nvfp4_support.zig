// SPDX-License-Identifier: Apache-2.0
//! Clean module bridge exporting shared Metal tuning, PSO spec, and NVFP4 MSL sources
//! for coordinator Metal engines (`minimax_m3`, `nemotron`) without relative-path escapes.
pub const tuning_loader = @import("tuning_loader.zig");
pub const pso_spec = @import("common/pso_spec.zig");
pub const FP4_COMMON_MSL: []const u8 = @embedFile("kernels/fp4_common.metal");
pub const CODEC_NVFP4_MSL: []const u8 = @embedFile("kernels/codecs/nvfp4.metal");
pub const ROW_STREAM_SKELETON_MSL: []const u8 = @embedFile("kernels/row_stream_moe_skeleton.metal");
pub const NVFP4_MOE_MSL: []const u8 = @embedFile("kernels/nvfp4_moe.metal");
