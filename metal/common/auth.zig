// SPDX-License-Identifier: Apache-2.0
//! Constant-time shared-secret authentication helpers for HybridAFD Metal workers (`shared_wire`).
const std = @import("std");

/// Constant-time token comparison (no early exit on byte or length mismatch).
/// Returns false if `expected` is empty or differs in length or content.
pub fn constantTimeTokenEql(expected: []const u8, got: []const u8) bool {
    if (expected.len == 0) return false;
    var diff: u8 = if (expected.len == got.len) 0 else 1;
    const n = @min(expected.len, got.len);
    for (0..n) |i| {
        diff |= expected[i] ^ got[i];
    }
    return diff == 0;
}

/// Validate an AFD_OP_HELLO payload against an optional configured shared secret.
/// When `expected_token` is null, authentication is disabled and any payload passes.
pub fn validateHelloToken(expected_token: ?[]const u8, payload: []const u8) bool {
    const exp = expected_token orelse return true;
    return constantTimeTokenEql(exp, payload);
}

test "constantTimeTokenEql rejects empty, mismatched length, and differing bytes" {
    try std.testing.expect(!constantTimeTokenEql("", ""));
    try std.testing.expect(!constantTimeTokenEql("secret", ""));
    try std.testing.expect(!constantTimeTokenEql("secret", "secre"));
    try std.testing.expect(!constantTimeTokenEql("secret", "secrex"));
    try std.testing.expect(constantTimeTokenEql("secret-token-123", "secret-token-123"));
    try std.testing.expect(validateHelloToken(null, ""));
    try std.testing.expect(!validateHelloToken("tok", "bad"));
    try std.testing.expect(validateHelloToken("tok", "tok"));
}
