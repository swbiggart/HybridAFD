// SPDX-License-Identifier: Apache-2.0
//! Thin re-export of shared `afd_common.adaptive_draft` for DeepSeek-V4.1-Flash DSpark.
const shared = @import("afd_common").adaptive_draft;

pub const MAX_BLOCK = shared.MAX_BLOCK;
pub const DEFAULT_BLOCK = shared.DEFAULT_BLOCK;
pub const MAX_SLOTS = shared.MAX_SLOTS;
pub const Policy = shared.Policy;
pub const Config = shared.Config;
pub const SlotState = shared.SlotState;
pub const Snapshot = shared.Snapshot;
pub const Controller = shared.Controller;
