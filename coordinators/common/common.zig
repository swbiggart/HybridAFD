// SPDX-License-Identifier: Apache-2.0
//! Shared backend-agnostic coordinator primitives (`afd_common` module).
pub const adaptive_draft = @import("adaptive_draft.zig");
pub const afd_client = @import("afd_client.zig");
pub const afd_codec = @import("afd_codec.zig");
pub const afd_pipeline = @import("afd_pipeline.zig");
pub const afd_worker_info = @import("afd_worker_info.zig");
pub const afd3_session = @import("afd3_session.zig");
pub const cuda_segment_graph = @import("cuda_segment_graph.zig");
pub const expert_contract = @import("expert_contract.zig");
pub const kv_paged = @import("kv_paged.zig");
pub const stats_http = @import("stats_http.zig");

test {
    @import("std").testing.refAllDecls(@This());
}
