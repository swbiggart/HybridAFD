// SPDX-License-Identifier: Apache-2.0
//! Thin re-export of shared `afd_common.adaptive_draft` for Amazon Ergo 1.1T (`Amazon-FMR/Ergo-dspark`, block=8).
const shared = @import("afd_common").adaptive_draft;

pub const MAX_BLOCK: u32 = 8;
pub const DEFAULT_BLOCK: u32 = 8;
pub const MAX_SLOTS: usize = 16;
pub const Policy = shared.Policy;
pub const Config = shared.Config;
pub const SlotState = shared.SlotState;
pub const Snapshot = shared.Snapshot;
pub const Controller = shared.Controller;
