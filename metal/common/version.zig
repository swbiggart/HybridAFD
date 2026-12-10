// SPDX-License-Identifier: Apache-2.0
//! Single-source release version string for HybridAFD native Zig workers.
//! Synchronized from repository root `VERSION` by `scripts/bootstrap.sh` and
//! intentionally excluded from `tools/affected_benchmarks.py` kernel fingerprints
//! so future version bumps never invalidate certified benchmark receipts.
pub const VERSION: []const u8 = "0.3.0";
